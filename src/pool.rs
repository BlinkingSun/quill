//! A persistent thread pool for the many tiny parallel regions of batch-1 decoding (a region is
//! often only tens of microseconds, so spawning or a futex wakeup per region would dominate).
//!
//! Active workers spin briefly between regions, then park; the caller unparks only the workers
//! it needs. Workers beyond the active count stay parked, so a pool sized for compute-bound
//! prefill does not slow memory-bound decode with idle spinners.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::Thread;

type Job = *const (dyn Fn(usize) + Sync);

struct Shared {
    /// Job word: `(sequence << SLOT_BITS) | participants`. One atomic word, so a worker always
    /// sees a job's sequence number together with that same job's participant count.
    gen: AtomicUsize,
    done: AtomicUsize,
    /// threads that run jobs (next job). Frozen into `job_slots` when a job starts.
    active: AtomicUsize,
    /// participant count captured at the gen bump, so set_active during a job does not
    /// pull extra workers into it or drop ones already committed.
    job_slots: AtomicUsize,
    /// workers expected to finish an in-flight `run_async` (0 when none).
    async_need: AtomicUsize,
    quit: AtomicBool,
    job: UnsafeCell<Option<Job>>,
    parked: Vec<AtomicBool>,
}

unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

pub struct Pool {
    n: usize,
    shared: Arc<Shared>,
    threads: Vec<Thread>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

fn pin(core: usize) {
    #[cfg(target_os = "linux")]
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET(core, &mut set);
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
    let _ = core;
}

/// spin iterations before a worker parks (~0.2-0.5 ms)
const SPIN: u32 = 100_000;

/// Low bits of the job word that hold the participant count (pools are far below 256 threads).
const SLOT_BITS: u32 = 8;

impl Pool {
    /// `n` threads total including the caller (thread 0). `pin_base`: pin thread t to core
    /// pin_base + t (Linux only); None leaves scheduling to the OS.
    pub fn new(n: usize, pin_base: Option<usize>) -> Pool {
        let n = n.max(1);
        let shared = Arc::new(Shared {
            gen: AtomicUsize::new(n),
            done: AtomicUsize::new(0),
            active: AtomicUsize::new(n),
            job_slots: AtomicUsize::new(n),
            async_need: AtomicUsize::new(0),
            quit: AtomicBool::new(false),
            job: UnsafeCell::new(None),
            parked: (0..n).map(|_| AtomicBool::new(false)).collect(),
        });
        if let Some(b) = pin_base {
            pin(b);
        }
        let handles: Vec<_> = (1..n)
            .map(|t| {
                let sh = shared.clone();
                std::thread::spawn(move || {
                    if let Some(b) = pin_base {
                        pin(b + t);
                    }
                    let mut seen = 0usize;
                    loop {
                        let mut spins = 0u32;
                        loop {
                            if sh.quit.load(Ordering::Relaxed) {
                                return;
                            }
                            // Sequence and participant count of ONE job (one load). With two
                            // loads (gen, then job_slots) a worker left out of job k that was
                            // preempted between them could read job k+1's count with job k's
                            // sequence, run job k+1 as "job k", then run it again as k+1.
                            let w = sh.gen.load(Ordering::Acquire);
                            let g = w >> SLOT_BITS;
                            if g != seen && t < (w & ((1 << SLOT_BITS) - 1)) {
                                seen = g;
                                break;
                            }
                            if g != seen {
                                // a job this thread is not part of: note it and keep waiting
                                seen = g;
                            }
                            spins += 1;
                            // Only workers in the active set spin: one outside it (e.g. the third
                            // thread after a 3-thread attention call inside a 2-thread decode step)
                            // parks at once, so it does not spin beside memory-bound work.
                            if spins < SPIN && t < sh.active.load(Ordering::Relaxed) {
                                std::hint::spin_loop();
                            } else {
                                sh.parked[t].store(true, Ordering::SeqCst);
                                // re-check after announcing, so a wakeup cannot be lost
                                let g2 = sh.gen.load(Ordering::SeqCst) >> SLOT_BITS;
                                if (g2 == seen || t >= sh.active.load(Ordering::Acquire)) && !sh.quit.load(Ordering::Relaxed) {
                                    std::thread::park();
                                }
                                sh.parked[t].store(false, Ordering::SeqCst);
                                spins = 0;
                            }
                        }
                        let job = unsafe { (*sh.job.get()).unwrap() };
                        unsafe { (*job)(t) };
                        sh.done.fetch_add(1, Ordering::AcqRel);
                    }
                })
            })
            .collect();
        let threads = handles.iter().map(|h| h.thread().clone()).collect();
        Pool { n, shared, threads, handles }
    }

    /// Threads that currently run jobs (partition work by this).
    pub fn threads(&self) -> usize {
        self.shared.active.load(Ordering::Relaxed)
    }

    /// Use only the first `k` threads for following jobs (memory-bound decode runs faster on
    /// fewer threads on the Pi 5; compute-bound prefill wants more).
    pub fn set_active(&self, k: usize) {
        self.shared.active.store(k.clamp(1, self.n), Ordering::Release);
    }

    /// Run `f(t)` for t in 0..active, t = 0 on the calling thread; returns when all are done.
    pub fn run<F: Fn(usize) + Sync>(&self, f: F) {
        let active = self.shared.active.load(Ordering::Relaxed);
        if self.n == 1 || active == 1 {
            f(0);
            return;
        }
        assert_eq!(self.shared.async_need.load(Ordering::Acquire), 0, "run during run_async; call wait first");
        let job: &(dyn Fn(usize) + Sync) = &f;
        // the pool waits for every thread before returning, so the borrow outlives its use
        let job: Job = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), Job>(job) };
        self.publish(job, active, 0);
        f(0);
        while self.shared.done.load(Ordering::Acquire) != active - 1 {
            std::hint::spin_loop();
        }
    }

    /// Start `f(t)` on workers `t` in `1..active` and return immediately. The caller (thread 0)
    /// does not run `f` — it is free to do network I/O. `f` must stay alive until [`Pool::wait`].
    /// Coexists with [`Pool::set_active`] and parking: workers outside the active set stay parked,
    /// and `set_active` during the job does not change who is already committed to it.
    pub fn run_async<F: Fn(usize) + Sync>(&self, f: &F) {
        let active = self.shared.active.load(Ordering::Acquire);
        if self.n == 1 || active <= 1 {
            self.shared.async_need.store(0, Ordering::Release);
            return;
        }
        assert_eq!(self.shared.async_need.load(Ordering::Acquire), 0, "run_async while one is in flight; call wait first");
        let job: &(dyn Fn(usize) + Sync) = f;
        let job: Job = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), Job>(job) };
        self.publish(job, active, active - 1);
    }

    /// Block until the workers started by [`Pool::run_async`] have finished.
    pub fn wait(&self) {
        let need = self.shared.async_need.load(Ordering::Acquire);
        if need == 0 {
            return;
        }
        while self.shared.done.load(Ordering::Acquire) != need {
            std::hint::spin_loop();
        }
        self.shared.async_need.store(0, Ordering::Release);
        unsafe { *self.shared.job.get() = None };
    }

    fn publish(&self, job: Job, active: usize, async_need: usize) {
        unsafe { *self.shared.job.get() = Some(job) };
        self.shared.done.store(0, Ordering::Release);
        self.shared.async_need.store(async_need, Ordering::Release);
        // Freeze the participant set; the job word carries it with the new sequence number.
        // Only the owning thread publishes, so load + store is not racing another writer.
        self.shared.job_slots.store(active, Ordering::Release);
        debug_assert!(active < (1 << SLOT_BITS));
        let seq = (self.shared.gen.load(Ordering::Relaxed) >> SLOT_BITS) + 1;
        self.shared.gen.store((seq << SLOT_BITS) | active, Ordering::SeqCst);
        for t in 1..active {
            if self.shared.parked[t].load(Ordering::SeqCst) {
                self.threads[t - 1].unpark();
            }
        }
    }

    /// Split 0..len into n contiguous ranges, aligned to `align`.
    pub fn range(len: usize, n: usize, t: usize, align: usize) -> (usize, usize) {
        let units = (len + align - 1) / align;
        let per = units / n;
        let rem = units % n;
        let u0 = t * per + t.min(rem);
        let u1 = u0 + per + if t < rem { 1 } else { 0 };
        ((u0 * align).min(len), (u1 * align).min(len))
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        // Finish an in-flight async job before workers observe quit, so they don't skip it
        // and leave `wait` (or this drop) spinning. The closure must still be alive.
        let need = self.shared.async_need.load(Ordering::Acquire);
        if need > 0 {
            while self.shared.done.load(Ordering::Acquire) < need {
                std::hint::spin_loop();
            }
            self.shared.async_need.store(0, Ordering::Release);
        }
        self.shared.quit.store(true, Ordering::SeqCst);
        for t in &self.threads {
            t.unpark();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// Pull `len` bytes at `ptr` into L2 and keep them there (PRFM PLDL2KEEP).
/// W3 calls this to warm the next weights while a collective is in flight.
/// No-op on non-aarch64. `len == 0` or a null `ptr` does nothing.
#[inline]
pub fn prefetch(ptr: *const u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let mut p = ptr as usize;
        let end = p.wrapping_add(len);
        while p < end {
            core::arch::asm!(
                "prfm pldl2keep, [{addr}]",
                addr = in(reg) p,
                options(nostack, preserves_flags, readonly)
            );
            p = p.wrapping_add(64);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = (ptr, len);
    }
}

/// A raw pointer that may cross threads (used for disjoint output slices).
#[derive(Clone, Copy)]
pub struct SendPtr(pub *mut f32);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

impl SendPtr {
    /// Method access makes closures capture the whole (Sync) wrapper, not the raw field.
    #[inline]
    pub fn get(self) -> *mut f32 {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    #[test]
    fn run_async_overlaps_and_respects_active() {
        let pool = Pool::new(4, None);
        // Let idle workers reach the park path so run_async must unpark them.
        std::thread::sleep(Duration::from_millis(80));
        pool.set_active(3);
        let started = Arc::new(AtomicUsize::new(0));
        let release = Arc::new(AtomicBool::new(false));
        let ran_mask = Arc::new(AtomicUsize::new(0));
        let started2 = started.clone();
        let release2 = release.clone();
        let mask2 = ran_mask.clone();
        let work = move |t: usize| {
            mask2.fetch_or(1 << t, Ordering::SeqCst);
            started2.fetch_add(1, Ordering::SeqCst);
            while !release2.load(Ordering::SeqCst) {
                std::hint::spin_loop();
            }
            // Real compute on the workers while the caller is busy elsewhere.
            let mut acc = 0u64;
            for i in 0..200_000u64 {
                acc = acc.wrapping_add(i.wrapping_mul(t as u64 + 1) ^ 0x9e3779b97f4a7c15);
            }
            std::hint::black_box(acc);
        };
        pool.run_async(&work);
        let t0 = Instant::now();
        while started.load(Ordering::SeqCst) < 2 {
            assert!(t0.elapsed() < Duration::from_secs(3), "workers did not start");
            std::hint::spin_loop();
        }
        // Caller (thread 0) is not inside `work`: only workers 1 and 2 (active == 3).
        assert_eq!(ran_mask.load(Ordering::SeqCst) & 1, 0, "caller must not run the async job");
        let mut acc = 0u64;
        for i in 0..200_000u64 {
            acc = acc.wrapping_add(i ^ 0x1234);
        }
        std::hint::black_box(acc);
        release.store(true, Ordering::SeqCst);
        pool.wait();
        assert_eq!(ran_mask.load(Ordering::SeqCst), 0b110);

        // Parking and set_active still define the next synchronous job.
        pool.set_active(2);
        let sync_mask = AtomicUsize::new(0);
        pool.run(|t| {
            sync_mask.fetch_or(1 << t, Ordering::SeqCst);
        });
        assert_eq!(sync_mask.load(Ordering::SeqCst), 0b011);

        // active == 1: no workers, wait returns without running f.
        pool.set_active(1);
        let ghost = AtomicUsize::new(0);
        let ghost_job = |t: usize| {
            ghost.fetch_or(1 << t, Ordering::SeqCst);
        };
        pool.run_async(&ghost_job);
        pool.wait();
        assert_eq!(ghost.load(Ordering::SeqCst), 0);

        pool.set_active(4);
        let nran = AtomicUsize::new(0);
        pool.run(|_| {
            nran.fetch_add(1, Ordering::SeqCst);
        });
        assert_eq!(nran.load(Ordering::SeqCst), 4);

        // A second async cycle still runs the frozen active set.
        pool.set_active(2);
        let second = Arc::new(AtomicUsize::new(0));
        let second2 = second.clone();
        let job2 = move |t: usize| {
            second2.fetch_or(1 << t, Ordering::SeqCst);
        };
        pool.run_async(&job2);
        pool.wait();
        assert_eq!(second.load(Ordering::SeqCst), 0b010);
    }

    #[test]
    fn prefetch_touches_buffer() {
        let mut buf = vec![0u8; 4096 + 64];
        for (i, b) in buf.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        let before = buf.clone();
        prefetch(buf.as_ptr(), buf.len());
        prefetch(std::ptr::null(), 32);
        prefetch(buf.as_ptr(), 0);
        assert_eq!(buf, before);
    }

    /// Every participant runs each job exactly once while the active count alternates
    /// (decode / batch / attention thread counts). With the job sequence and participant count
    /// in two separate words, a worker left out of job k and preempted between the two loads
    /// could pair k's sequence with k+1's count and run k+1 twice (the caller then returns
    /// early); reproduced on the Mac under oversubscription before the single-word fix.
    /// Short run here; `QUILL_STRESS_ITERS=3000000 cargo test --release -- --ignored
    /// pool_alternating_active_stress` (with other load on the machine) for the long one.
    #[test]
    fn pool_alternating_active_exact() {
        alternating_active(20_000);
    }

    #[test]
    #[ignore]
    fn pool_alternating_active_stress() {
        let iters = std::env::var("QUILL_STRESS_ITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(200_000);
        alternating_active(iters);
    }

    fn alternating_active(iters: usize) {
        use std::sync::atomic::AtomicU64;
        let pool = Pool::new(4, None);
        let hits: Vec<AtomicUsize> = (0..4).map(|_| AtomicUsize::new(0)).collect();
        let sink = AtomicU64::new(0);
        let mut bad = 0usize;
        for it in 0..iters {
            let k = if it % 3 == 2 { 2 } else { 3 };
            pool.set_active(k);
            for h in &hits {
                h.store(0, Ordering::SeqCst);
            }
            pool.run(|t| {
                hits[t].fetch_add(1, Ordering::SeqCst);
                let mut x = t as u64;
                for i in 0..(50 + (it % 7) * 30) {
                    x = x.wrapping_mul(6364136223846793005).wrapping_add(i as u64);
                }
                sink.fetch_add(x & 1, Ordering::Relaxed);
            });
            for (t, h) in hits.iter().enumerate() {
                let want = usize::from(t < k);
                let got = h.load(Ordering::SeqCst);
                if got != want {
                    bad += 1;
                    eprintln!("iter {it}: active {k}, thread {t} ran the job {got} times");
                }
            }
        }
        assert_eq!(bad, 0, "pool double-run or early return");
    }
}
