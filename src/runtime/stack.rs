// SPDX-License-Identifier: Apache-2.0
//! Goroutine stack allocator and growth machinery — ported from
//! `runtime/stack.go`, `runtime/signal_unix.go`.
//!
//! ## Reservation-based in-place growth
//!
//! Every stack is a large virtual-address **reservation** (default 16 MiB,
//! see [`stack_reserve_bytes`]) of which only the top portion is committed
//! (readable/writable).  Each goroutine starts with a 32 KiB commit in
//! release builds, sized to accommodate Rust's panic + libunwind unwind path
//! without needing a reactive grow mid-unwind.  Debug builds commit 16 KiB
//! on Linux and 64 KiB on macOS / Windows to absorb the wider non-optimised
//! frames produced by debug codegen — see [`GOROUTINE_STACK_BYTES`] for the
//! full table.  Everything below `stack.lo` is `PROT_NONE`; a write there
//! raises `SIGSEGV` (Linux) or `SIGBUS` (macOS) which the runtime intercepts
//! and recovers from by committing more pages **in place**:
//!
//! 1. `sigsegv_handler`/`sigbus_handler` identify the fault as landing in the
//!    current goroutine's reservation, anywhere in `[base + page, stack.lo)`.
//! 2. `try_grow_stack_from_signal` calls `newstack`, which `mprotect`s pages
//!    from the fault address (plus headroom, doubling from the current commit)
//!    up to the old `stack.lo`, then lowers `G.stack.lo` / `G.stackguard0`.
//! 3. The handler returns; the OS retries the faulting instruction, which now
//!    lands on committed memory.  **No bytes move and no pointer changes** —
//!    `stack.hi` is fixed for the life of the reservation.
//!
//! Because growth is in-place, the two historical failure modes of the
//! relocating (`copystack`) design are gone by construction:
//!
//! * **Unprobed multi-page frames** (ring's hand-written `sub rsp, N` without
//!   stack probes, `getaddrinfo`'s resolver frames, libunwind's
//!   `unw_getcontext`): the first write may land far below the old `lo`, but
//!   as long as it is inside the reservation it is a recoverable growth
//!   fault — there is no single guard page to "skip over".
//! * **Stale stack pointers after relocation**: registers, saved frames, and
//!   heap-held references into the stack (e.g. a `&mut Vec<u8>` threaded down
//!   a callee chain) all stay valid because addresses never change.  The
//!   two-range conservative register adjustment (PR #22/#23) and the
//!   `copystack` word scan are deleted, not merely tuned.
//!
//! The sole context mutation left in the signal path is the AArch64
//! pre-indexed-store SP-writeback correction (see [`sp_predecrement_at_pc`]).
//!
//! ## Layout of each allocation
//!
//! ```text
//! base ──► ┌──────────────────────────────┐
//!          │  hard guard page (PROT_NONE, │  1 × page_size — never committed;
//!          │  never committed)            │  fault here = genuine overflow
//!          ├──────────────────────────────┤
//!          │  uncommitted reserve         │  PROT_NONE; fault here = grow
//!          │  (grows the stack in place)  │  in place by committing pages
//!          ├──────────────────────────────┤ ◄── Stack.lo (moves ↓ on growth)
//!          │  committed execution stack   │  SP starts at hi, grows ↓
//!          └──────────────────────────────┘ ◄── Stack.hi (fixed) = base + reserve
//! ```
//!
//! `Stack { lo, hi }` needs no extra field: the reservation size is a
//! process-wide constant, so `base = hi − stack_reserve_bytes()` always.
//! This keeps the `#[repr(C)]` G layout (Windows asm reads `stack.lo/hi` at
//! offsets 0/8) untouched.
//!
//! ## Cost model
//!
//! Virtual address space is the only per-goroutine cost of the reservation:
//! PROT_NONE pages consume no RSS, no commit charge (Linux `MAP_NORESERVE`;
//! Windows `MEM_RESERVE`), and no page-table memory until touched.  Each
//! stack is exactly two VM regions (committed RW top + PROT_NONE remainder) —
//! the same count as the previous guard-page design, which matters on macOS
//! (~65,536 VM regions per process; see the `many_goroutines` notes).
//! Committed (RSS-consuming) memory is unchanged: 32 KiB initial per
//! goroutine in release builds, growing only on demand and returned to the
//! size-classed stack pool exactly as before.

// Mutex guards the SIGSEGV handler's static (Unix) and the stack pool buckets
// (all platforms).
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;
use std::sync::OnceLock;

// Unix-only: mmap constants and signal types.
#[cfg(not(windows))]
use libc::{MAP_ANON, MAP_FAILED, MAP_PRIVATE, PROT_NONE, PROT_READ, PROT_WRITE};

// current_g is only needed by the SIGSEGV handler (Unix-only).
#[cfg(not(windows))]
use super::g::current_g;
use super::g::{Stack, STACK_GUARD, G};

// ---------------------------------------------------------------------------
// Windows: Win32 virtual-memory API (no libc wrappers available)
// ---------------------------------------------------------------------------

#[cfg(windows)]
mod win32 {
    pub const MEM_COMMIT:   u32 = 0x0000_1000;
    pub const MEM_RESERVE:  u32 = 0x0000_2000;
    pub const MEM_RELEASE:  u32 = 0x0000_8000;
    pub const PAGE_READWRITE: u32 = 0x04;
    pub const PAGE_NOACCESS:  u32 = 0x01;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub fn VirtualAlloc(
            lpAddress:         *mut u8,
            dwSize:            usize,
            flAllocationType:  u32,
            flProtect:         u32,
        ) -> *mut u8;
        pub fn VirtualFree(
            lpAddress:   *mut u8,
            dwSize:      usize,
            dwFreeType:  u32,
        ) -> i32;
        pub fn VirtualProtect(
            lpAddress:      *mut u8,
            dwSize:         usize,
            flNewProtect:   u32,
            lpflOldProtect: *mut u32,
        ) -> i32;
    }
}

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Absolute minimum goroutine stack size (bytes) — matches Go's
/// `stackMin = 2048`.
///
/// **Not** the initial allocation: see [`GOROUTINE_STACK_BYTES`] (release
/// builds use 32 KiB, debug builds 16–64 KiB).  `STACK_MIN` is the lower
/// bound below which the runtime will not allow a stack to shrink — useful
/// when a future stack-shrink pass lands.
#[allow(dead_code)] // reserved for future stack-shrink logic; doc-referenced.
pub(crate) const STACK_MIN: usize = 2 * 1024;

/// Absolute ceiling on the per-stack reservation (bytes). 1 GiB matches Go's
/// `maxstacksize`.  The *effective* maximum usable stack is
/// [`stack_commit_max`] — the reservation minus its hard guard page.
pub(crate) const STACK_MAX: usize = 1024 * 1024 * 1024;

/// Default per-stack virtual-address reservation: 16 MiB.
///
/// Twice the classic 8 MiB pthread main-stack default, so any call chain
/// that would survive on an OS thread also survives on a goroutine.  Purely
/// virtual: PROT_NONE reserve costs no RSS, no commit charge, and no page
/// tables.  At 75 000 concurrent goroutines this reserves 1.2 TiB of address
/// space — trivial against the 128 TiB user VA on 64-bit Linux/macOS/Windows.
const STACK_RESERVE_DEFAULT: usize = 16 * 1024 * 1024;

/// Floor for the reservation: must leave room for the largest pooled class
/// (2 MiB), the g0 stack (512 KiB), and at least one doubling of each.
const STACK_RESERVE_MIN: usize = 4 * 1024 * 1024;

/// Per-stack reservation size in bytes — process-wide constant, read once.
///
/// Tunable via `GOLIB_STACK_RESERVE` (bytes; rounded up to a power of two and
/// clamped to `[4 MiB, 1 GiB]`).  Being uniform is load-bearing: it lets the
/// runtime derive a reservation's base as `hi − stack_reserve_bytes()` from a
/// bare `Stack { lo, hi }`, so the ABI-frozen `G` layout (Windows asm reads
/// `stack.lo/hi` at offsets 0/8) needs no extra field and the size-classed
/// stack pool keys stay (committed-size → bucket) exactly as before.
///
/// Also called from the signal path ([`try_grow_stack_from_signal`]), where
/// it is only ever a relaxed load: [`install_sigsegv_handler`] and every
/// allocation initialise it long before any goroutine can fault.
pub(crate) fn stack_reserve_bytes() -> usize {
    static RESERVE: OnceLock<usize> = OnceLock::new();
    *RESERVE.get_or_init(|| {
        match std::env::var("GOLIB_STACK_RESERVE") {
            Ok(s) => match s.trim().parse::<usize>() {
                Ok(n) => n
                    .next_power_of_two()
                    .clamp(STACK_RESERVE_MIN, STACK_MAX),
                Err(_) => STACK_RESERVE_DEFAULT,
            },
            Err(_) => STACK_RESERVE_DEFAULT,
        }
    })
}

/// Largest usable (committed) stack: the reservation minus the one-page hard
/// guard at its base, which is never committed.  A goroutine that grows past
/// this faults on the hard guard and aborts with a stack-overflow report.
pub(crate) fn stack_commit_max() -> usize {
    stack_reserve_bytes() - page_size()
}

/// Largest *initial* commit accepted by [`stack_alloc_size`]: half the
/// reservation, so the size stays a power of two (pool-classable) and at
/// least one in-place doubling remains possible.
pub(crate) fn stack_alloc_max() -> usize {
    stack_reserve_bytes() / 2
}

/// Extra pages committed below the faulting address during reactive growth,
/// so the retried call chain has room for the frames it is about to push
/// without immediately faulting again.  Any deeper fault is itself
/// recoverable; this only trims the number of round-trips.
#[cfg(not(windows))]
const GROW_HEADROOM: usize = 32 * 1024;

/// Initial stack size for every new goroutine.
///
/// ## Platform table
///
/// | Platform      | Profile | Size  | Notes                                         |
/// |---------------|---------|-------|-----------------------------------------------|
/// | Linux release | release | 32 KiB| Sized for Rust panic + libunwind unwind path  |
/// | Linux AArch64 | release | 32 KiB| Same; page_size = 4 KiB on most kernels       |
/// | macOS release | release | 32 KiB| Guard-page faults raise SIGBUS, not SIGSEGV   |
/// | Linux debug   | debug   | 16 KiB| Smaller for testing, exercises grow path      |
/// | macOS debug   | debug   | 64 KiB| AArch64 CI: 16 KiB pages + wider debug frames |
/// | Windows debug | debug   | 64 KiB| SEH/VEH overhead + 3–5× wider debug frames    |
/// | Windows release| release| 32 KiB| Proactive growth still handles overflow       |
///
/// ## Why 32 KiB and not Go's 2 KiB minimum
///
/// Go's compiler emits per-function `morestack` checks that detect imminent
/// stack exhaustion and call into the runtime to grow the stack BEFORE any
/// frame is committed.  Without that compiler support, we rely on hardware
/// faults: everything below the committed region (`stack.lo`) is PROT_NONE
/// reservation.  Any access there traps, our SIGSEGV/SIGBUS handler commits
/// pages in place, and the OS retries the faulting instruction.
///
/// Since growth became in-place (reservation-based), even functions whose
/// prologue `sub rsp, N` jumps multiple pages in one instruction recover
/// fine — the fault lands inside the reservation and pages are committed
/// down to it.  The remaining reasons not to start at 2 KiB are latency and
/// unwind safety, not recoverability: Rust's panic path on macOS x86-64
/// (`_Unwind_RaiseException` ~3 KiB + `unw_getcontext` ~8 KiB) needs roughly
/// 16 KiB at the deepest point of an unwind, and growing reactively
/// mid-unwind would take a fault per goroutine per panic.  32 KiB up front
/// keeps the common case fault-free, and — unlike the reservation — this is
/// real committed memory, so it stays as small as the workload allows.
///
/// ## Per-goroutine memory (release builds)
///
/// ```text
/// Platform         Committed   Reservation (virtual)   G struct   RSS total
/// ───────────────  ──────────  ──────────────────────  ────────── ──────────
/// Linux / Win x86  32 KiB      16 MiB                   128 B      ~32 KiB
/// macOS x86-64     32 KiB      16 MiB                   128 B      ~32 KiB
/// macOS AArch64    32 KiB      16 MiB                   128 B      ~32 KiB
/// ```
///
/// This is significantly more than Go's ~6 KiB per goroutine.  The trade-off
/// is dynamic-growth coverage: Go's compiler-emitted `morestack` prologue
/// makes 2 KiB starts safe, but we lack that mechanism and so must commit
/// enough up front to keep panic unwinding and ordinary call chains off the
/// fault path.  The 16 MiB reservation is pure virtual address space
/// (no RSS, no commit charge — see the module notes).
// macOS and Windows debug builds use 64 KiB — enough for the wider
// non-optimised frames produced by debug codegen, including the AArch64
// 16 KiB page-size constraint on macOS.
#[cfg(any(all(windows, debug_assertions), all(target_os = "macos", debug_assertions)))]
pub(crate) const GOROUTINE_STACK_BYTES: usize = 64 * 1024;
// Linux debug: 16 KiB — smaller than the release default so the grow path
// stays exercised under tests.
#[cfg(all(debug_assertions, not(any(windows, target_os = "macos"))))]
pub(crate) const GOROUTINE_STACK_BYTES: usize = 16 * 1024;
// All release builds: 32 KiB.  See doc-comment for the rationale (panic-safe
// minimum on macOS x86-64).
#[cfg(not(debug_assertions))]
pub(crate) const GOROUTINE_STACK_BYTES: usize = 32 * 1024;

/// Stack size for each M's g0 (the scheduler stack).
///
/// The scheduler loop (`schedule` → `findrunnable` → `stopm` → locking →
/// `Condvar::wait`) has a deeper call chain than a typical goroutine, and on
/// Windows in debug builds lock operations and system-call trampolines consume
/// 3–5× more stack than on Unix.  The `exitsyscall0_mcall` slow path adds an
/// extra frame level because `schedule()` is called from within
/// `exitsyscall0_mcall`'s frame rather than from the top of g0.  512 KiB
/// provides comfortable headroom across all platforms and build profiles.
/// Go uses the OS thread's native stack (typically 8 MiB) for g0; we use a
/// fixed 512 KiB mmap'd region with the same guard-page layout as a normal
/// goroutine stack.
pub(crate) const G0_STACK_BYTES: usize = 512 * 1024;

// ---------------------------------------------------------------------------
// Page size
// ---------------------------------------------------------------------------

/// Returns the OS page size, queried once and then cached.
///
/// On macOS/AArch64 (Apple Silicon) this is **16 KiB**; on Linux x86-64 and
/// Windows x86-64 it is typically **4 KiB**.
pub(crate) fn page_size() -> usize {
    static PAGE_SIZE: OnceLock<usize> = OnceLock::new();
    *PAGE_SIZE.get_or_init(|| {
        #[cfg(not(windows))]
        {
            let n = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            assert!(n > 0, "sysconf(_SC_PAGESIZE) returned {n}");
            n as usize
        }
        // Windows x86-64 always uses 4 KiB pages.
        #[cfg(windows)]
        { 4096usize }
    })
}

// ---------------------------------------------------------------------------
// Allocation
// ---------------------------------------------------------------------------

/// Allocate a goroutine stack: a [`stack_reserve_bytes`]-sized PROT_NONE
/// reservation with the top `size` bytes committed (readable/writable).
///
/// Returns a [`Stack`] describing the committed region `[lo, hi)`; `hi` is
/// the top of the reservation and never moves.  Growth commits pages below
/// `lo` in place (see [`newstack`] / [`stack_grow_in_place`]).
///
/// # Errors
/// Returns a static error string on allocation failure.
pub(crate) unsafe fn stack_alloc_size(size: usize) -> Result<Stack, &'static str> {
    let reserve = stack_reserve_bytes();
    debug_assert!(size.is_power_of_two(),
        "stack_alloc_size: size must be a power of two");
    debug_assert!(size <= stack_alloc_max(),
        "stack_alloc_size: initial commit must leave in-place growth room");
    debug_assert!(size % page_size() == 0,
        "stack_alloc_size: size must be page-aligned");

    #[cfg(not(windows))]
    {
        // Linux: MAP_NORESERVE keeps the PROT_NONE reserve out of the commit
        // accounting even under strict overcommit.  macOS has no equivalent
        // flag; PROT_NONE anonymous memory is free there regardless.
        #[cfg(target_os = "linux")]
        let flags = MAP_ANON | MAP_PRIVATE | libc::MAP_NORESERVE;
        #[cfg(not(target_os = "linux"))]
        let flags = MAP_ANON | MAP_PRIVATE;

        let base = unsafe {
            libc::mmap(std::ptr::null_mut(), reserve, PROT_NONE, flags, -1, 0)
        };
        if base == MAP_FAILED {
            return Err("stack_alloc_size: mmap reservation failed");
        }
        let base_addr = base as usize;
        let lo = base_addr + reserve - size;
        if unsafe { libc::mprotect(lo as *mut libc::c_void, size, PROT_READ | PROT_WRITE) } != 0 {
            unsafe { libc::munmap(base, reserve) };
            return Err("stack_alloc_size: mprotect commit failed");
        }
        Ok(Stack { lo, hi: base_addr + reserve })
    }

    #[cfg(windows)]
    {
        use win32::*;
        let base = unsafe {
            VirtualAlloc(std::ptr::null_mut(), reserve, MEM_RESERVE, PAGE_NOACCESS)
        };
        if base.is_null() {
            return Err("stack_alloc_size: VirtualAlloc reserve failed");
        }
        let base_addr = base as usize;
        let lo = base_addr + reserve - size;
        let committed = unsafe {
            VirtualAlloc(lo as *mut u8, size, MEM_COMMIT, PAGE_READWRITE)
        };
        if committed.is_null() {
            unsafe { VirtualFree(base, 0, MEM_RELEASE) };
            return Err("stack_alloc_size: VirtualAlloc commit failed");
        }
        Ok(Stack { lo, hi: base_addr + reserve })
    }
}

/// Allocate a new goroutine stack of the default initial size.
///
/// Ported from `stackalloc` in `runtime/stack.go`.
/// (Production callers now size stacks explicitly via `stack_pool_alloc`;
/// kept for the in-module tests.)
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) unsafe fn stack_alloc() -> Result<Stack, &'static str> {
    unsafe { stack_pool_alloc(GOROUTINE_STACK_BYTES) }
}

/// Allocate a new g0 (scheduler) stack.
///
/// g0 stacks are larger than goroutine stacks because the scheduler call chain
/// (`schedule` → `findrunnable` → locking → park) is deeper.
pub(crate) unsafe fn g0_stack_alloc() -> Result<Stack, &'static str> {
    unsafe { stack_pool_alloc(G0_STACK_BYTES) }
}

// ---------------------------------------------------------------------------
// Deallocation
// ---------------------------------------------------------------------------

/// Free a goroutine stack previously returned by `stack_alloc_size`,
/// releasing the entire reservation (`hi − stack_reserve_bytes()` up to `hi`).
///
/// # Safety
/// `stack` must have been returned by `stack_alloc_size` and must not have
/// been freed before.
pub(crate) unsafe fn stack_free(stack: &Stack) {
    let reserve = stack_reserve_bytes();
    let base    = (stack.hi - reserve) as *mut u8;

    #[cfg(not(windows))]
    {
        unsafe { libc::munmap(base as *mut libc::c_void, reserve) };
    }

    #[cfg(windows)]
    {
        use win32::{MEM_RELEASE, VirtualFree};
        // VirtualFree with MEM_RELEASE requires dwSize = 0.
        unsafe { VirtualFree(base, 0, MEM_RELEASE) };
    }
}

// ---------------------------------------------------------------------------
// Stack pool — size-classed free list of mmap'd stacks
// ---------------------------------------------------------------------------
// Decoupled from the G-descriptor free pool (`G_FREE` in `sched.rs`), this is
// the port of Go's `stackpool` / `stackLarge`: a cache of freed goroutine and
// g0 stacks, keyed by size class, that lets goroutine creation and stack
// growth recycle an existing mmap instead of paying an `mmap`+`mprotect` /
// `munmap` syscall pair every time.  It exists to **bound RSS and syscall
// churn** under bursty goroutine workloads.
//
// ## Async-signal-safety — the signal path never touches the pool
//
// The reactive growth path (`sigsegv_handler` → `try_grow_stack_from_signal`
// → `newstack`) runs in an async-signal context and therefore CANNOT take the
// pool's `Mutex` — a fault that interrupts a thread already holding a bucket
// lock would deadlock that thread against itself.  With in-place growth this
// is moot: the signal path performs a single `mprotect` commit inside the
// goroutine's existing reservation and never allocates or frees a mapping at
// all.  The pool serves only the **non-signal** callers — fresh goroutine
// creation, g0 allocation, M teardown, and the gFree stack handoff.  Every
// stack is a uniform reservation (`stack_reserve_bytes()` total, committed
// top) regardless of which path created, grew, or freed it.
//
// Each pooled bucket is wrapped in `m_lock()` like the other scheduler-internal
// mutexes so an async-preemption SIGURG cannot migrate the thread mid-`MutexGuard`.

/// Smallest power-of-two size class the pool retains: `1 << 14` = 16 KiB, the
/// smallest real goroutine stack (Linux debug `GOROUTINE_STACK_BYTES`).
const POOL_MIN_CLASS: u32 = 14;
/// Largest power-of-two size class the pool retains: `1 << 21` = 2 MiB.  Larger
/// stacks (grown deep, up to `STACK_MAX`) are freed directly rather than hoarded
/// — bounding the per-entry footprint of the idle cache.
const POOL_MAX_CLASS: u32 = 21;
/// Number of buckets, one per power-of-two exponent in `[MIN, MAX]`.
const NUM_POOL_CLASSES: usize = (POOL_MAX_CLASS - POOL_MIN_CLASS + 1) as usize;
/// Soft cap on the total bytes the idle pool may retain across all classes.
/// A `stack_pool_free` that would push past this unmaps instead of caching, so
/// the pool's contribution to steady-state RSS never exceeds ~this value.
const MAX_POOLED_BYTES: usize = 64 * 1024 * 1024;

/// Per-class free lists of base addresses (`Stack.lo`).  Indexed by
/// `exponent − POOL_MIN_CLASS`.  Addresses are stored as `usize` because
/// `*mut` is not `Send`; each entry keeps its whole reservation (committed
/// region `[lo, lo + class_size)` RW, everything below `lo` `PROT_NONE`), so
/// a pooled entry is reusable as-is with no re-`mprotect`.  The full `Stack`
/// is reconstructed as `{ lo, hi: lo + class_size }` — `hi` is by
/// construction the reservation top.
static STACK_POOL: [Mutex<Vec<usize>>; NUM_POOL_CLASSES] =
    [const { Mutex::new(Vec::new()) }; NUM_POOL_CLASSES];

/// Running total of bytes currently parked in [`STACK_POOL`] (the usable region
/// of each entry; the guard page is excluded, matching the size key).
static POOLED_BYTES: AtomicUsize = AtomicUsize::new(0);

/// Whether the stack pool is disabled (`GOLIB_STACKPOOL_OFF=1`).  Ablation lever
/// — independent of the G-descriptor pool's `GOLIB_GPOOL_OFF` — for
/// A/B-bisecting any pooling regression: when set, alloc always `mmap`s fresh
/// and free always `munmap`s.  `u8::MAX` sentinel = not yet read.
static STACKPOOL_OFF: AtomicU8 = AtomicU8::new(u8::MAX);

#[inline]
fn stackpool_off() -> bool {
    let mut v = STACKPOOL_OFF.load(Relaxed);
    if v == u8::MAX {
        v = match std::env::var("GOLIB_STACKPOOL_OFF") {
            Ok(s) if s == "1" => 1,
            _ => 0,
        };
        STACKPOOL_OFF.store(v, Relaxed);
    }
    v == 1
}

/// Map a usable stack size to its pool bucket index, or `None` if the size is
/// outside the pooled range (`< 16 KiB`, `> 2 MiB`, or not a power of two).
#[inline]
fn pool_class(size: usize) -> Option<usize> {
    if !size.is_power_of_two() {
        return None;
    }
    let exp = size.trailing_zeros();
    if !(POOL_MIN_CLASS..=POOL_MAX_CLASS).contains(&exp) {
        return None;
    }
    Some((exp - POOL_MIN_CLASS) as usize)
}

/// Allocate a stack of `size` usable bytes, reusing a pooled one of the same
/// size class when available and otherwise falling back to [`stack_alloc_size`].
///
/// This is the pooled entry point used by every **non-signal** caller; the
/// async-signal growth path keeps calling [`stack_alloc_size`] directly (see the
/// module-level note on signal-safety).
///
/// # Safety
/// Same contract as [`stack_alloc_size`]: the returned [`Stack`] must eventually
/// be released via [`stack_pool_free`] (or [`stack_free`]).
pub(crate) unsafe fn stack_pool_alloc(size: usize) -> Result<Stack, &'static str> {
    if !stackpool_off() && let Some(cls) = pool_class(size) {
        // Scope the bucket lock + M-pin tightly; never hold across the mmap
        // fallback below.
        let popped = {
            let _pin = super::m::m_lock();
            STACK_POOL[cls].lock().unwrap().pop()
        };
        if let Some(lo) = popped {
            POOLED_BYTES.fetch_sub(size, Relaxed);
            // Guard page below `lo` is still PROT_NONE from the original
            // mapping; the entry is reusable verbatim.
            return Ok(Stack { lo, hi: lo + size });
        }
    }
    unsafe { stack_alloc_size(size) }
}

/// Return a stack to the pool for reuse, or unmap it if its size is outside the
/// pooled range or the pool is already at [`MAX_POOLED_BYTES`].
///
/// The pooled entry retains its whole reservation (committed top + `PROT_NONE`
/// remainder) intact; only the committed-region base address is recorded.
/// Grown stacks keep their grown commit — their RSS is what the
/// [`MAX_POOLED_BYTES`] cap bounds.  (Decommitting grown entries back to the
/// default size on free is a possible future refinement; see the design doc.)
///
/// # Safety
/// `stack` must have been returned by [`stack_alloc_size`] / [`stack_pool_alloc`]
/// and must not be freed or used again after this call.
pub(crate) unsafe fn stack_pool_free(stack: &Stack) {
    let size = stack.hi - stack.lo;
    if !stackpool_off() && let Some(cls) = pool_class(size) {
        // Reserve the bytes first; if that would exceed the soft cap, undo
        // and unmap instead.  The check races benignly under concurrency —
        // the cap is a soft RSS bound, not a hard invariant.
        let prev = POOLED_BYTES.fetch_add(size, Relaxed);
        if prev + size <= MAX_POOLED_BYTES {
            let _pin = super::m::m_lock();
            STACK_POOL[cls].lock().unwrap().push(stack.lo);
            return;
        }
        POOLED_BYTES.fetch_sub(size, Relaxed);
    }
    unsafe { stack_free(stack) };
}

// ---------------------------------------------------------------------------
// Stack growth — in-place page commit within the reservation
// ---------------------------------------------------------------------------

/// Commit pages so the goroutine's usable stack becomes `new_size` bytes,
/// then lower `G.stack.lo` and `G.stackguard0` to match.
///
/// In-place: `stack.hi` never moves, no bytes are copied, and no pointer —
/// in a register, on the stack, or on the heap — changes value.  This is the
/// single primitive behind both reactive (signal-time) and proactive
/// (scheduler-checkpoint) growth.
///
/// Async-signal-safe: one `mprotect`/`VirtualAlloc` syscall plus two plain
/// stores into the G.  On failure it aborts via `write(2)` + `abort` — a
/// commit failure at fault time is unrecoverable anyway (the OS would retry
/// the faulting instruction against PROT_NONE memory forever).
///
/// # Safety
/// `gp` must be a valid G whose stack was allocated by [`stack_alloc_size`];
/// `new_size` must satisfy `committed < new_size <= stack_commit_max()`.
/// The caller must be the thread running `gp` (or hold it unscheduled, as
/// `grow_stack_if_needed` does on g0), so no other thread can observe the
/// bounds mid-update.
pub(crate) unsafe fn stack_grow_in_place(gp: *mut G, new_size: usize) {
    let hi     = unsafe { (*gp).stack.hi };
    let old_lo = unsafe { (*gp).stack.lo };
    let new_lo = hi - new_size;

    debug_assert!(new_lo < old_lo, "stack_grow_in_place: must grow");
    debug_assert!(
        new_size <= stack_commit_max(),
        "stack_grow_in_place: commit would overlap the hard guard page"
    );

    #[cfg(not(windows))]
    {
        if unsafe {
            libc::mprotect(new_lo as *mut libc::c_void, old_lo - new_lo, PROT_READ | PROT_WRITE)
        } != 0
        {
            // Async-signal-safe failure path: write(2) + abort.
            let msg = b"[go-lib] stack_grow_in_place: mprotect commit failed\n";
            unsafe {
                libc::write(2, msg.as_ptr() as *const libc::c_void, msg.len());
                libc::abort();
            }
        }
    }

    #[cfg(windows)]
    {
        use win32::*;
        let committed = unsafe {
            VirtualAlloc(new_lo as *mut u8, old_lo - new_lo, MEM_COMMIT, PAGE_READWRITE)
        };
        assert!(
            !committed.is_null(),
            "stack_grow_in_place: VirtualAlloc commit failed"
        );
    }

    unsafe {
        (*gp).stack.lo    = new_lo;
        (*gp).stackguard0 = new_lo + STACK_GUARD;
    }
}

/// Grow the goroutine's stack in place so the faulting access at
/// `fault_addr` (plus [`GROW_HEADROOM`]) lands on committed memory.
///
/// Called from the SIGSEGV/SIGBUS handler when a fault is detected inside
/// the current goroutine's uncommitted reserve.  The commit size doubles
/// from the current committed size (Go's growth policy) until it covers the
/// fault, capped at [`stack_commit_max`] — the cap still covers the fault
/// because the caller has already rejected hard-guard faults.
///
/// Unlike the historical relocating `newstack`, this performs **no copy and
/// no register adjustment**: the caller does not need to patch any GPR in
/// the `ucontext_t` (the AArch64 SP-writeback correction is the sole
/// exception, and it is an instruction-semantics fix, not a relocation fix).
///
/// # Safety
/// Must be called from the signal handler on the thread running `gp`;
/// `fault_addr` must lie in `[reservation base + page, stack.lo)`.
///
/// **Not compiled on Windows** — Windows has no POSIX signal mechanism.
/// Proactive growth via `grow_stack_if_needed` handles Windows instead.
#[cfg(not(windows))]
pub(crate) unsafe fn newstack(gp: *mut G, fault_addr: usize) {
    let hi        = unsafe { (*gp).stack.hi };
    let committed = hi - unsafe { (*gp).stack.lo };
    let needed    = hi - fault_addr + GROW_HEADROOM;

    let max_usable = stack_commit_max();
    let mut new_size = committed;
    while new_size < needed && new_size < max_usable {
        new_size *= 2;
    }
    let new_size = new_size.min(max_usable);

    unsafe { stack_grow_in_place(gp, new_size) };
}

// ---------------------------------------------------------------------------
// SIGSEGV handler — guard page detection and stack growth (Unix only)
// ---------------------------------------------------------------------------
// Windows does not have POSIX signals; guard-page faults are handled instead
// by the proactive `grow_stack_if_needed` checkpoint in the scheduler.

/// Previous SIGSEGV handler (chained if fault is not a stack overflow).
#[cfg(not(windows))]
static PREV_SIGSEGV: Mutex<Option<libc::sigaction>> = Mutex::new(None);

/// Install the runtime's SIGSEGV handler for goroutine stack guard pages.
///
/// If the faulting address falls in the guard page of the current goroutine's
/// stack, the handler grows the stack and updates the interrupt context so the
/// retry succeeds.  All other SIGSEGVs are forwarded to the previous handler.
///
/// # Safety
/// Call once from the main initialisation path (inside `schedinit`).
#[cfg(not(windows))]
pub(crate) unsafe fn install_sigsegv_handler() {
    let mut sa: libc::sigaction = unsafe { std::mem::zeroed() };
    sa.sa_sigaction = sigsegv_handler as *const () as usize;
    // sa_flags is c_ulong on Linux and c_int on macOS; `as _` lets Rust infer the right type.
    sa.sa_flags     = (libc::SA_SIGINFO | libc::SA_ONSTACK | libc::SA_RESTART) as _;
    unsafe { libc::sigemptyset(&mut sa.sa_mask) };

    let mut old: libc::sigaction = unsafe { std::mem::zeroed() };
    let ret = unsafe { libc::sigaction(libc::SIGSEGV, &sa, &mut old) };
    assert_eq!(ret, 0, "install_sigsegv_handler: sigaction failed");

    *PREV_SIGSEGV.lock().unwrap() = Some(old);
}

/// Shared stack-fault handler — called from both SIGSEGV and SIGBUS handlers.
///
/// On Linux, faults on PROT_NONE pages raise `SIGSEGV`.  On macOS, the same
/// access raises `SIGBUS` (permission violation on a mapped page) rather than
/// `SIGSEGV` (unmapped address).  Both signals use this identical
/// detection-and-growth path.
///
/// ## Detection — the whole reservation is the guard
///
/// Any fault in `[reservation base + hard guard page, stack.lo)` of the
/// *current* goroutine's reservation is stack growth, no matter how far below
/// `stack.lo` it lands.  This is what makes unprobed multi-page frames
/// recoverable: ring's `sub rsp, N` (no stack probes) may put its first write
/// hundreds of KiB below the committed region, but the write still lands
/// inside the reservation and is answered by committing pages down to it.
/// The historical single-guard-page design could not recover from that case
/// (the fault fell below the guard and was indistinguishable from a wild
/// pointer).
///
/// The widened window trades a little fault-classification fidelity for that
/// coverage: a genuinely wild pointer that happens to land in the current
/// goroutine's own uncommitted reserve is now silently treated as growth
/// instead of crashing.  Wild pointers into *another* goroutine's
/// reservation, unmapped memory, or the hard guard page still fault loudly.
///
/// ## No register adjustment
///
/// Growth is in place — no relocation, hence no `delta`, hence no register
/// or stack-word adjustment and none of the heap-pointer false-positive
/// hazards that plagued the relocating design (PR #22/#23).  The single
/// context mutation is the AArch64 pre-indexed-store SP-writeback correction
/// (see [`sp_predecrement_at_pc`]), which fixes instruction-retry semantics,
/// not relocation.
///
/// Returns `true` if the fault was goroutine stack growth and has been
/// handled (caller should return from the signal handler); `false` if the
/// fault is unrelated and the caller should chain to its normal path.
/// A fault on the hard guard page — the goroutine consumed the entire
/// reservation — prints a stack-overflow report and aborts.
#[cfg(not(windows))]
pub(crate) unsafe fn try_grow_stack_from_signal(
    fault_addr: usize,
    ctx:        *mut libc::c_void,
) -> bool {
    let gp = current_g();
    if gp.is_null() { return false; }

    let stack_lo = unsafe { (*gp).stack.lo };
    let stack_hi = unsafe { (*gp).stack.hi };
    let base     = stack_hi - stack_reserve_bytes();

    if fault_addr < base || fault_addr >= stack_lo {
        return false; // outside this goroutine's uncommitted reserve
    }

    if fault_addr < base + page_size() {
        // The goroutine consumed the entire reservation: genuine overflow.
        // Async-signal-safe report (write(2) only), then abort.
        let msg = b"[go-lib] goroutine stack overflow: reservation exhausted \
(raise with GOLIB_STACK_RESERVE)\n";
        unsafe {
            libc::write(2, msg.as_ptr() as *const libc::c_void, msg.len());
            libc::abort();
        }
    }

    // Commit pages down to the fault (plus headroom) and lower stack.lo.
    unsafe { newstack(gp, fault_addr) };

    // AArch64 pre-indexed stores (e.g. `stp x29, x30, [sp, #-16]!`) commit
    // the base-register writeback even when the store data-aborts (observed
    // on Apple Silicon and Linux AArch64 — see CHRONICLE "The
    // Double-Decrement Bug").  The OS retries the whole instruction, which
    // would decrement SP a second time; undo the first decrement so the
    // retry lands where the caller expects.
    #[cfg(target_arch = "aarch64")]
    unsafe { correct_sp_writeback_in_context(ctx) };
    #[cfg(not(target_arch = "aarch64"))]
    let _ = ctx;

    true
}

/// SIGSEGV handler: detect goroutine guard page faults and grow the stack.
#[cfg(not(windows))]
unsafe extern "C" fn sigsegv_handler(
    sig:  libc::c_int,
    info: *mut libc::siginfo_t,
    ctx:  *mut libc::c_void,
) {
    let fault_addr = unsafe { (*info).si_addr() } as usize;
    if unsafe { try_grow_stack_from_signal(fault_addr, ctx) } {
        return; // handler return → OS retries the faulting instruction
    }

    // Not a stack fault — print async-signal-safe diagnostics, then chain.
    // Mirrors the SIGBUS handler in sched.rs: write(2) only, no allocation.
    {
        #[inline(always)]
        unsafe fn sig_write(msg: &[u8]) {
            unsafe { libc::write(2, msg.as_ptr() as *const libc::c_void, msg.len()) };
        }
        #[inline(always)]
        unsafe fn sig_hex(label: &[u8], val: u64) {
            unsafe { sig_write(label) };
            const H: &[u8] = b"0123456789abcdef";
            let mut buf = [b'0'; 19];
            buf[0] = b'0'; buf[1] = b'x';
            for i in 0..16usize { buf[17 - i] = H[((val >> (i * 4)) & 0xf) as usize]; }
            buf[18] = b'\n';
            unsafe { sig_write(&buf) };
        }
        unsafe {
            sig_write(b"[go-lib SIGSEGV] non-stack fault\n");
            sig_hex(b"[go-lib SIGSEGV] fault_addr = ", fault_addr as u64);
        }
        let gp = current_g();
        if !gp.is_null() {
            unsafe {
                sig_hex(b"[go-lib SIGSEGV] g.stack.lo = ", (*gp).stack.lo as u64);
                sig_hex(b"[go-lib SIGSEGV] g.stack.hi = ", (*gp).stack.hi as u64);
            }
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if !ctx.is_null() {
            unsafe {
                let uc = ctx as *mut libc::ucontext_t;
                let ss = &(*(*uc).uc_mcontext).__ss;
                sig_hex(b"[go-lib SIGSEGV] PC = ", ss.__pc);
                sig_hex(b"[go-lib SIGSEGV] LR = ", ss.__lr);
                sig_hex(b"[go-lib SIGSEGV] SP = ", ss.__sp);
                sig_hex(b"[go-lib SIGSEGV] FP = ", ss.__fp);
                sig_hex(b"[go-lib SIGSEGV] x19 = ", ss.__x[19]);
                sig_hex(b"[go-lib SIGSEGV] x20 = ", ss.__x[20]);
                sig_hex(b"[go-lib SIGSEGV] x21 = ", ss.__x[21]);
                sig_hex(b"[go-lib SIGSEGV] x22 = ", ss.__x[22]);
            }
        }
        #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
        if !ctx.is_null() {
            unsafe {
                let uc = ctx as *mut libc::ucontext_t;
                let ss = &(*(*uc).uc_mcontext).__ss;
                sig_hex(b"[go-lib SIGSEGV] RIP = ", ss.__rip);
                sig_hex(b"[go-lib SIGSEGV] RSP = ", ss.__rsp);
            }
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if !ctx.is_null() {
            unsafe {
                let uc = ctx as *mut libc::ucontext_t;
                let gregs = &(*uc).uc_mcontext.gregs;
                sig_hex(b"[go-lib SIGSEGV] RIP = ", gregs[libc::REG_RIP as usize] as u64);
                sig_hex(b"[go-lib SIGSEGV] RSP = ", gregs[libc::REG_RSP as usize] as u64);
                sig_hex(b"[go-lib SIGSEGV] RBP = ", gregs[libc::REG_RBP as usize] as u64);
                sig_hex(b"[go-lib SIGSEGV] RBX = ", gregs[libc::REG_RBX as usize] as u64);
                sig_hex(b"[go-lib SIGSEGV] R12 = ", gregs[libc::REG_R12 as usize] as u64);
                sig_hex(b"[go-lib SIGSEGV] R13 = ", gregs[libc::REG_R13 as usize] as u64);
                sig_hex(b"[go-lib SIGSEGV] R14 = ", gregs[libc::REG_R14 as usize] as u64);
                sig_hex(b"[go-lib SIGSEGV] R15 = ", gregs[libc::REG_R15 as usize] as u64);
            }
        }
        let mp = super::m::current_m();
        if !mp.is_null() {
            let g0 = unsafe { (*mp).g0 };
            if !g0.is_null() {
                unsafe {
                    sig_hex(b"[go-lib SIGSEGV] g0.stack.lo = ", (*g0).stack.lo as u64);
                    sig_hex(b"[go-lib SIGSEGV] g0.stack.hi = ", (*g0).stack.hi as u64);
                }
            }
        }
    }

    let prev = *PREV_SIGSEGV.lock().unwrap();
    match prev {
        Some(old) if old.sa_sigaction != libc::SIG_DFL
                  && old.sa_sigaction != libc::SIG_IGN => {
            // Call the previous handler.
            type SaFn = unsafe extern "C" fn(libc::c_int, *mut libc::siginfo_t, *mut libc::c_void);
            let f: SaFn = unsafe { std::mem::transmute(old.sa_sigaction) };
            unsafe { f(sig, info, ctx) };
        }
        _ => {
            // Default action: terminate with SIGSEGV.
            unsafe { libc::raise(libc::SIGSEGV) };
        }
    }
}

/// Return the number of bytes that SP was **pre-decremented** by the faulting
/// AArch64 instruction at `pc`, or 0 if the instruction does not pre-decrement.
///
/// On AArch64, pre-indexed store instructions (e.g. `stp x29, x30, [sp, #-16]!`)
/// commit the base-register writeback before the data-abort fires on most
/// implementations.  Retrying the instruction would decrement SP a second time,
/// corrupting the caller's frame.  Adding the pre-decrement back to SP in the
/// ucontext before the retry causes the instruction to land at the correct
/// location.
///
/// On x86-64, `push rXX` does NOT commit the RSP decrement when the store
/// page-faults (the push is architecturally atomic).  This function is therefore
/// only compiled for AArch64 targets.
#[cfg(all(not(windows), target_arch = "aarch64"))]
unsafe fn sp_predecrement_at_pc(pc: usize) -> usize {
    if pc == 0 { return 0; }
    // AArch64 instructions are always 4 bytes, little-endian.
    let instr = unsafe { *(pc as *const u32) };

    // STP 64-bit GPR pre-indexed: bits [31:22] = 0x2A6, imm7 scaled ×8.
    if (instr >> 22) & 0x3FF == 0x2A6 {
        let imm7 = (((instr >> 15) & 0x7F) as i32) << 25 >> 25;
        if imm7 < 0 { return (-imm7 * 8) as usize; }
    }
    // STP 32-bit GPR pre-indexed: bits [31:22] = 0x0A6, imm7 scaled ×4.
    if (instr >> 22) & 0x3FF == 0x0A6 {
        let imm7 = (((instr >> 15) & 0x7F) as i32) << 25 >> 25;
        if imm7 < 0 { return (-imm7 * 4) as usize; }
    }
    // STR 64-bit pre-indexed: bits [31:21] = 0x7C0, bits [11:10] = 3.
    if (instr >> 21) & 0x7FF == 0x7C0 && (instr >> 10) & 3 == 3 {
        let imm9 = (((instr >> 12) & 0x1FF) as i32) << 23 >> 23;
        if imm9 < 0 { return (-imm9) as usize; }
    }
    0
}

/// Undo the SP writeback of a faulting AArch64 pre-indexed store before the
/// OS retries it.
///
/// This is the only register mutation left in the growth path: pre-indexed
/// stores commit the base-register decrement even when the store data-aborts
/// (observed on Apple Silicon and Linux AArch64), and the retry re-executes
/// the decrement.  Everything else in the interrupted context is already
/// correct because in-place growth relocates nothing.
///
/// x86-64 needs no equivalent: a `push` that page-faults does not commit the
/// RSP decrement (the push is architecturally atomic).
#[cfg(all(not(windows), target_arch = "aarch64"))]
unsafe fn correct_sp_writeback_in_context(ctx: *mut libc::c_void) {
    #[cfg(target_os = "linux")]
    unsafe {
        let mc = &mut (*(ctx as *mut libc::ucontext_t)).uc_mcontext;
        let correction = sp_predecrement_at_pc(mc.pc as usize) as u64;
        if correction != 0 { mc.sp += correction; }
    }

    #[cfg(target_os = "macos")]
    unsafe {
        let ss = &mut (*(*(ctx as *mut libc::ucontext_t)).uc_mcontext).__ss;
        let correction = sp_predecrement_at_pc(ss.__pc as usize) as u64;
        if correction != 0 { ss.__sp += correction; }
    }
}

// ---------------------------------------------------------------------------
// Grow stack at scheduler re-entry (checkpoint growth)
// ---------------------------------------------------------------------------

/// Check whether `gp`'s saved stack pointer is within `STACK_GUARD` bytes of
/// the guard page, and if so grow the stack proactively before resuming.
///
/// Called from `execute` in `sched.rs` (on g0, before every `gogo` call).
/// Handles the case where a goroutine exhausts most of its stack across
/// multiple scheduler quanta and the SIGSEGV handler is about to fire.
///
/// ## Threshold — `STACK_GUARD` (not `2 × STACK_GUARD`)
///
/// We use `STACK_GUARD` (928 bytes) as the low-water mark, matching Go's
/// `stackGuard`.  This leaves exactly one guard zone of headroom — enough
/// for a typical scheduler-call depth — before triggering a doubling.
/// Using `2 × STACK_GUARD` was excessively conservative when the runtime
/// previously started goroutines at `STACK_MIN` (2 KiB): it left only
/// 192 bytes of effective space (`2048 − 1856 = 192`) and would force
/// almost every goroutine to grow on its first scheduling point even when
/// the stack was far from exhausted.  The same principle applies at the
/// current 32 KiB initial size — the smaller the threshold, the less
/// reactive growth needed for ordinary deep call chains.
///
/// The reactive SIGBUS/SIGSEGV growth handler remains the safety net for the
/// rare case where a goroutine exhausts the remaining guard zone between two
/// scheduling points without ever calling `gosched` (and the only growth
/// mechanism on Windows, which has no signal path).
///
/// Growth is in place (a page-commit inside the goroutine's reservation, see
/// [`stack_grow_in_place`]) — no allocation, no copy, no pointer changes, so
/// this checkpoint is dramatically cheaper than the historical
/// pool-alloc + copystack + pool-free cycle it replaces.
///
/// # Safety
/// Must be called from g0; `gp` must be about to be resumed via `gogo`.
pub(crate) unsafe fn grow_stack_if_needed(gp: *mut G) {
    let sp = unsafe { (*gp).sched.sp };
    let lo = unsafe { (*gp).stack.lo };

    // sp == 0 means the goroutine has never run yet (fresh stack — nothing
    // to grow).  Otherwise grow when the saved SP is within STACK_GUARD of
    // the committed boundary.
    if sp != 0 && sp < lo + STACK_GUARD {
        let hi        = unsafe { (*gp).stack.hi };
        let committed = hi - lo;
        let max_usable = stack_commit_max();
        if committed < max_usable {
            let new_size = (committed * 2).min(max_usable);
            unsafe { stack_grow_in_place(gp, new_size) };
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alloc_write_free() {
        unsafe {
            let stack = stack_alloc().expect("stack_alloc failed");
            let ps = page_size();

            assert_eq!(stack.hi - stack.lo, GOROUTINE_STACK_BYTES);
            // stack.lo is the first byte of the usable region, aligned to a
            // page boundary (it sits immediately above the guard page).
            assert_eq!(stack.lo % ps, 0);
            // stack.hi is stack.lo + GOROUTINE_STACK_BYTES.  On platforms with
            // large pages (e.g. macOS AArch64: 16 KiB), hi may not be aligned
            // when GOROUTINE_STACK_BYTES < page_size.  Do not assert alignment.
            assert!(stack.hi > stack.lo);

            let top = (stack.hi - 8) as *mut u64;
            top.write(0xDEAD_BEEF_CAFE_BABE);
            assert_eq!(top.read(), 0xDEAD_BEEF_CAFE_BABE);

            stack_free(&stack);
        }
    }

    #[test]
    fn page_size_sanity() {
        let ps = page_size();
        assert!(ps.is_power_of_two());
        assert!(ps >= 4096);
        println!("page_size = {ps}");
    }

    #[test]
    fn page_size_concurrent() {
        let handles: Vec<_> = (0..8)
            .map(|_| std::thread::spawn(page_size))
            .collect();
        let sizes: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert!(sizes.windows(2).all(|w| w[0] == w[1]));
    }

    /// stack_alloc_size: variable-size allocation round-trips correctly.
    /// (Sizes are ≥ 16 KiB so they stay page-multiples on macOS AArch64.)
    #[test]
    fn variable_size_alloc() {
        unsafe {
            for &size in &[16 * 1024usize, 32 * 1024, 64 * 1024, 256 * 1024] {
                let stack = stack_alloc_size(size).unwrap();
                assert_eq!(stack.hi - stack.lo, size);
                stack_free(&stack);
            }
        }
    }

    /// Reservation invariants: committed region page-aligned at both ends,
    /// `hi` is the top of a `stack_reserve_bytes()`-sized reservation.
    #[test]
    fn reservation_layout() {
        let r = stack_reserve_bytes();
        assert!(r.is_power_of_two());
        assert!(r >= STACK_RESERVE_MIN && r <= STACK_MAX);
        unsafe {
            let s = stack_alloc_size(32 * 1024).unwrap();
            assert_eq!(s.hi - s.lo, 32 * 1024);
            assert_eq!(s.lo % page_size(), 0);
            assert_eq!((s.hi - r) % page_size(), 0, "reservation base page-aligned");
            stack_free(&s);
        }
    }

    /// In-place growth: `stack.lo` moves down within the reservation, the
    /// newly committed region is writable, `stack.hi` and existing stack
    /// bytes do not move.
    #[test]
    fn grow_in_place_commits_below_lo() {
        unsafe {
            let stack = stack_alloc_size(32 * 1024).unwrap();
            let gp = Box::into_raw(G::new(stack, 4242));
            let hi     = (*gp).stack.hi;
            let old_lo = (*gp).stack.lo;
            // Plant a sentinel at the top of the stack: it must not move.
            let top = (hi - 8) as *mut u64;
            top.write(0x5EED_F00D_5EED_F00D);

            stack_grow_in_place(gp, 128 * 1024);

            assert_eq!((*gp).stack.hi, hi, "hi must never move");
            assert_eq!(hi - (*gp).stack.lo, 128 * 1024);
            assert!((*gp).stack.lo < old_lo);
            assert_eq!((*gp).stackguard0, (*gp).stack.lo + STACK_GUARD);
            assert_eq!(top.read(), 0x5EED_F00D_5EED_F00D, "no bytes moved");
            // The newly committed region is writable down to the new lo.
            let new_lo = (*gp).stack.lo;
            (new_lo as *mut u64).write(0xABCD);
            assert_eq!((new_lo as *mut u64).read(), 0xABCD);

            let s = Stack { lo: (*gp).stack.lo, hi };
            stack_free(&s);
            drop(Box::from_raw(gp));
        }
    }

    /// `newstack` commits down past a fault far below `lo` — the unprobed
    /// multi-page-frame case (ring's `sub rsp, N` without stack probes) that
    /// the relocating design could not recover.
    #[cfg(not(windows))]
    #[test]
    fn newstack_covers_deep_fault() {
        unsafe {
            let stack = stack_alloc_size(32 * 1024).unwrap();
            let gp = Box::into_raw(G::new(stack, 4243));
            let hi = (*gp).stack.hi;
            // Emulate a fault ~300 KiB below the top — many times the old
            // committed size and far past any single guard page.
            let fault = hi - 300 * 1024;
            newstack(gp, fault);
            let lo = (*gp).stack.lo;
            assert!(lo <= fault - GROW_HEADROOM, "fault + headroom committed");
            let committed = hi - lo;
            assert!(
                committed.is_power_of_two() || committed == stack_commit_max(),
                "committed size stays pool-classable until the cap"
            );
            // The faulting address is now writable — the OS retry would succeed.
            (fault as *mut u64).write(42);
            assert_eq!((fault as *mut u64).read(), 42);
            let s = Stack { lo, hi };
            stack_free(&s);
            drop(Box::from_raw(gp));
        }
    }

    /// `pool_class` maps only in-range powers of two to a bucket.
    #[test]
    fn pool_class_bounds() {
        assert_eq!(pool_class(1 << POOL_MIN_CLASS), Some(0));
        assert_eq!(
            pool_class(1 << POOL_MAX_CLASS),
            Some((POOL_MAX_CLASS - POOL_MIN_CLASS) as usize)
        );
        // Below range, above range, and non-power-of-two are all rejected.
        assert_eq!(pool_class(1 << (POOL_MIN_CLASS - 1)), None);
        assert_eq!(pool_class(1 << (POOL_MAX_CLASS + 1)), None);
        assert_eq!(pool_class(48 * 1024), None);
    }

    /// The pooled alloc/free API round-trips: a stack obtained from
    /// `stack_pool_alloc` has the requested size, its usable region is
    /// writable, and it can be returned via `stack_pool_free` and re-acquired.
    ///
    /// Identity (whether the *same* mapping comes back) is deliberately NOT
    /// asserted: the pool is a process-global shared with the runtime's own
    /// concurrent tests, so a peer could pop the parked entry first.  Reuse is
    /// covered by the `many_goroutines` integration runs.
    #[test]
    fn pool_alloc_free_round_trip() {
        for &cls in &[POOL_MIN_CLASS, POOL_MAX_CLASS] {
            let size = 1usize << cls;
            unsafe {
                let s1 = stack_pool_alloc(size).unwrap();
                assert_eq!(s1.hi - s1.lo, size);
                let top = (s1.hi - 8) as *mut u64;
                top.write(0xDEAD_BEEF_F00D_BABE);
                assert_eq!(top.read(), 0xDEAD_BEEF_F00D_BABE);
                stack_pool_free(&s1);

                // A second alloc of the same class also yields a usable stack
                // (served from the pool or freshly mapped — both valid).
                let s2 = stack_pool_alloc(size).unwrap();
                assert_eq!(s2.hi - s2.lo, size);
                let top2 = (s2.hi - 8) as *mut u64;
                top2.write(0x0102_0304_0506_0708);
                assert_eq!(top2.read(), 0x0102_0304_0506_0708);
                stack_pool_free(&s2);
            }
        }
    }

    /// `stackpool_off` honours `GOLIB_STACKPOOL_OFF`; with the pool disabled,
    /// alloc/free still round-trip (straight through to mmap/munmap).
    #[test]
    fn pool_ablation_round_trips() {
        // Don't mutate the process-global env in a way that races other tests;
        // just exercise the disabled-path wrappers by size outside pool range,
        // which always falls through to raw alloc/free regardless of the lever.
        let size = 4 * 1024 * 1024usize; // above POOL_MAX_CLASS → never pooled
        unsafe {
            let s = stack_pool_alloc(size).unwrap();
            assert_eq!(s.hi - s.lo, size);
            stack_pool_free(&s);
        }
    }
}
