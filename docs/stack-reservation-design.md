# Reservation-based in-place stack growth

*Design document for the durable fix to go-lib's goroutine stack-growth
limitations.  Follow-up to PR #57 (`spawn_with_stack`), which worked around
the limitations without removing them.  Implemented on branch
`stack-reserve-growth`.*

## 1. The problem

The historical design allocated each goroutine stack as `mmap(size + 1 guard
page)` and grew it by **relocation**: on a guard-page fault, allocate a
double-sized stack, `copystack` the live bytes, conservatively adjust
pointer-looking words and registers, free the old stack, and retry the
faulting instruction.  Two failure modes were structural, both reproduced
2026-07-09 by go-http's HTTP/2 TLS work (rustls 0.23 + ring):

1. **Unprobed multi-page frames skip the guard page.**  ring's hand-written
   assembly (`p256_point_mul`) does a large `sub rsp, N` with no stack
   probes.  The first write lands *below* the single guard page, so the
   handler sees a non-stack fault and cannot recover.  Same class:
   `getaddrinfo` (worked around by resolving on an OS thread) and
   libunwind's `unw_getcontext` (worked around by the 32 KiB initial size).
2. **Stale pointers after signal-time relocation.**  Without compiler stack
   maps, register adjustment is a heuristic.  Full-range adjustment
   corrupted heap pointers at 75k-goroutine scale (channel-buffer
   discriminant flips, PR #22/#23); the narrowed guard-page-only range left
   callee-saved registers holding caller-frame borrows (e.g. rustls's
   `&mut Vec<u8>`) pointing at the freed old stack.  With conservative
   adjustment there is **no correct setting**: any range either misses real
   stack pointers or hits heap-pointer false positives.

## 2. Directions considered

### A. In-place growth via reserved virtual address space  ← chosen

Reserve a large PROT_NONE region per stack; commit only the top pages;
on fault, `mprotect`-commit pages downward instead of relocating.

- Removes relocation entirely, so failure mode 2 vanishes **by
  construction** — there is no delta, nothing to adjust.
- Turns failure mode 1's "guard overshoot" into an ordinary recoverable
  fault: any fault inside the reservation commits pages down to it.  The
  guard is no longer one page; the *entire uncommitted reserve* is the
  guard.
- This is how OS thread stacks already work on Windows (reserve/commit) and
  effectively how pthread stacks behave under lazy physical allocation.
  Go itself moved segmented → relocating stacks, but Go has precise stack
  maps; for a runtime without compiler support, contiguous
  reserve-and-commit is the natural design point.

### B. Precise/safer register adjustment (rejected)

Quarantining the old stack (`PROT_NONE` instead of free) converts silent
corruption into loud faults but recovers nothing; the goroutine still
crashes.  DWARF/frame-pointer walking can find *frame* pointers but cannot
identify which callee-saved register or spilled word is a stack pointer
versus an integer — that requires Go-style compiler-emitted stack maps that
Rust does not provide.  And B does nothing for failure mode 1: the fault
below the guard page still cannot be attributed or recovered.  B is
strictly harder and strictly less complete than A.

### A′. Commit-everything-RW upfront (rejected variant)

`mmap` the whole 16 MiB RW and let the OS lazily allocate physical pages.
Simpler (no fault handling at all), but: Windows commit charge would be
75k × 16 MiB against RAM+pagefile (unworkable); Linux strict-overcommit
(`vm.overcommit_memory=2`) counts it the same way; and losing `stack.lo`
tracking forfeits the pool's size-classing and the RSS observability the
platform table exists to protect.  Reserve/commit keeps the accounting.

## 3. The design

```text
base ──► ┌──────────────────────────────┐
         │ hard guard page (PROT_NONE,  │ 1 page — never committed;
         │ never committed)             │ fault here = overflow → abort
         ├──────────────────────────────┤
         │ uncommitted reserve          │ PROT_NONE; fault here = commit
         ├──────────────────────────────┤ ◄── Stack.lo (moves ↓ on growth)
         │ committed execution stack    │
         └──────────────────────────────┘ ◄── Stack.hi (fixed) = base + reserve
```

- **Reservation**: `stack_reserve_bytes()`, default 16 MiB (2× the classic
  pthread 8 MiB), env-tunable `GOLIB_STACK_RESERVE`, clamped `[4 MiB, 1 GiB]`,
  power of two, **uniform process-wide**.
- **Uniformity is load-bearing**: `base = hi − reserve` is derivable from a
  bare `Stack{lo,hi}`, so (a) the `#[repr(C)]` G prefix stays ABI-frozen —
  Windows `mcall_asm` reads `stack.lo/hi` at offsets 0/8 for TEB
  StackLimit/StackBase — and (b) the size-classed stack pool keys stay
  `(committed size → bucket)` with entries stored as bare `lo` addresses.
- **Alloc** (`stack_alloc_size`): one `mmap(reserve, PROT_NONE,
  MAP_NORESERVE on Linux)` + one `mprotect(top size, RW)`.  Windows:
  `VirtualAlloc(MEM_RESERVE)` + `VirtualAlloc(top, MEM_COMMIT)`.  Same
  syscall count as the old design.  Initial commit is capped at
  `reserve / 2` so sizes stay pool-classable powers of two.
- **Reactive growth** (`try_grow_stack_from_signal` → `newstack`): a fault
  in `[base + page, stack.lo)` of the *current* G's reservation doubles the
  commit (Go's policy) until it covers `fault + 32 KiB headroom`, capped at
  `reserve − page`.  One `mprotect` + two stores; the signal path never
  allocates, so pool-mutex async-signal-safety is moot.  A fault on the
  hard guard page is a genuine overflow: async-signal-safe report + abort.
- **The only context mutation left** is the AArch64 pre-indexed-store SP
  writeback correction (`sp_predecrement_at_pc`) — an instruction-retry
  semantics fix, unrelated to relocation.  macOS SIGBUS-vs-SIGSEGV routing
  is unchanged (both handlers call the same `try_grow_stack_from_signal`).
- **Proactive growth** (`grow_stack_if_needed`, the only mechanism on
  Windows) becomes the same in-place commit — previously it was a
  pool-alloc + full `copystack` + pool-free per growth.
- **Free** releases the whole reservation; **pool** entries retain theirs
  (committed top RW, rest PROT_NONE), reusable verbatim.
- **Deleted**: `copystack`, `update_sp_in_context`, the two-range register
  scan, the `sched.sp = 0` full-stack-live hack, `GCOPYSTACK` transitions
  (constant kept for Go state-machine parity).

## 4. Cost model — why the platform table's intent is preserved

The 32 KiB-release / 16–64 KiB-debug initial sizes exist to bound memory at
high goroutine counts (CHRONICLE, `many_goroutines` notes).  Those numbers
are unchanged — they are now the initial *commit*.

| Dimension | Old (guard page) | New (reservation) |
|---|---|---|
| RSS per idle goroutine | 32 KiB | 32 KiB (unchanged) |
| VM regions per stack | 2 (guard + RW) | 2 (PROT_NONE + RW) — macOS ~65,536-region cap parity |
| Syscalls per alloc | mmap + mprotect | mmap + mprotect (pool hit: 0, unchanged) |
| Syscalls per growth | mmap + mprotect + copy + munmap | 1 × mprotect |
| Virtual address space | size + 1 page | 16 MiB (75k × 16 MiB = 1.2 TiB vs 128 TiB user VA) |
| Linux commit charge | committed only | committed only (`MAP_NORESERVE`) |
| Windows commit charge | full stack | committed only (`MEM_RESERVE`) — *improved* |
| Max stack | 1 GiB via relocation | reserve − 1 page (default ~16 MiB); raise via env |

Measured on macOS x86-64: `many_goroutines` (75k) release max RSS ≈ 24 MB.

## 5. Behavior changes

- **Effective max stack** is `reserve − page` (default ~16 MiB), not 1 GiB.
  `spawn_with_stack` clamps to `reserve/2`.  Anything deeper needs
  `GOLIB_STACK_RESERVE`.  Rationale: 16 MiB is 2× an OS thread's default;
  a goroutine needing more is almost certainly a bug the hard guard should
  catch.
- **Fault-classification fidelity**: a wild pointer landing in the current
  G's own uncommitted reserve (a ~16 MiB window per goroutine) is silently
  treated as growth instead of crashing.  Wild pointers into other
  goroutines' reservations, unmapped memory, or the hard guard still fault
  loudly.  This is the price of recovering unprobed frames — the old design
  paid the mirror price (unrecoverable crashes) for one page of precision.
- `spawn_with_stack` is now a latency hint (skips growth faults), not a
  correctness requirement.

## 6. Validation

- go-lib suite green, debug + release + loom (`--cfg loom`), including
  `many_goroutines` at 75k and the stress examples.
- New discriminating regression tests on **default** stacks:
  - `default_stack_recovers_unprobed_multi_page_frame` — a single 512 KiB
    unprobed `sub rsp/sp, N` in inline asm (ring's shape).  **Crashes on
    main** with the documented `non-stack fault` signature; passes here.
  - `default_stack_grows_under_deep_borrowing_call_chain` — ~800 KiB of
    recursion threading a `&mut Vec<u8>` caller borrow (rustls `put_u16`
    shape).
- go-http (HTTP/2 TLS work) full suite — 266 tests, debug + release — green
  against this branch **with every `spawn_with_stack` reverted to `go!`**
  (`[patch.crates-io]` + lockfile regeneration; note the current h2_tls
  suite also passes on v0.6.3, so the discriminating evidence is the pair
  of go-lib regression tests above).
- Cross-compile checks: `x86_64-pc-windows-msvc`, `aarch64-apple-darwin`,
  `aarch64-unknown-linux-gnu`.

## 7. Staged follow-ups

1. **Windows VEH** (`AddVectoredExceptionHandler`): commit-on-access-violation
   inside a reservation gives Windows reactive growth for the first time;
   `__chkstk`'s sequential probes make it the easiest platform.  Until then
   Windows keeps proactive-only growth — no regression vs. today.
2. **Decommit-on-free**: `stack_pool_free` could `madvise(MADV_DONTNEED)` +
   re-PROT_NONE a grown entry back to the default commit and pool it in the
   32 KiB class, improving pool hit rates under bursty TLS workloads.
   Today grown entries pool under their grown class, bounded by the
   existing 64 MiB cap — identical to the old design.
3. **go-http cleanup**: once this lands, `TLS_HANDSHAKE_STACK` /
   `TLS_IO_STACK` and the `spawn_with_stack` call sites can revert to
   `go!` (or stay as latency hints for handshake-heavy servers).
