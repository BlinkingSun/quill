use super::ops::{clip, f16r, rms, summary, tick};
#[cfg(test)]
use super::ops::{pmm, xqs};
use super::session::Session;
use super::{Layer, Weights};
use crate::comm::{chunk_bounds, Comm};
use crate::gemm;
use crate::kernels::Xq;
use crate::mat::{Fmt, Mat};
use crate::pool::{prefetch, Pool, SendPtr};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Raw per-token element pointers for the pool (method access: closures capture the wrapper).
#[derive(Clone, Copy)]
struct SendVecs(*mut Vec<f32>);
unsafe impl Send for SendVecs {}
unsafe impl Sync for SendVecs {}
impl SendVecs {
    #[inline]
    fn get(self) -> *mut Vec<f32> {
        self.0
    }
}
#[derive(Clone, Copy)]
struct SendU16(*mut u16);
unsafe impl Send for SendU16 {}
unsafe impl Sync for SendU16 {}
impl SendU16 {
    #[inline]
    fn get(self) -> *mut u16 {
        self.0
    }
}
#[derive(Clone, Copy)]
struct SendXq(*mut Xq);
unsafe impl Send for SendXq {}
unsafe impl Sync for SendXq {}
impl SendXq {
    #[inline]
    fn get(self) -> *mut Xq {
        self.0
    }
}

/// Shortest run of consecutive tokens of one sequence that uses `attn::attend_run`
/// (`QUILL_ATTN_RUN_MIN`, default 4; `QUILL_ATTN_RUN=0` turns the run path off). Either path
/// gives the same bits; this only picks the faster schedule.
fn attn_run_min() -> usize {
    static M: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *M.get_or_init(|| {
        if std::env::var("QUILL_ATTN_RUN").map(|v| v == "0").unwrap_or(false) {
            return 0;
        }
        std::env::var("QUILL_ATTN_RUN_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(4).max(1)
    })
}

/// `QUILL_RUN_THREADS` (0 or unset: the step's thread count) for `attend_run` calls.
fn attn_run_threads() -> usize {
    static M: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *M.get_or_init(|| std::env::var("QUILL_RUN_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

#[cfg(test)]
thread_local! {
    /// Tests: force the per-token `attend` path for short runs on this (rank) thread.
    pub(crate) static TEST_SHORT_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs shorter than [`attn_run_min`] (decode, verify columns of k <= 2) go through
/// `attn::attend_short` unless `QUILL_ATTN_SHORT=0`, which restores main's per-token `attend` on
/// the step's threads (the `old` schedule). Either path gives the same bits.
fn attn_short_on() -> bool {
    #[cfg(test)]
    if TEST_SHORT_OFF.with(|c| c.get()) {
        return false;
    }
    static M: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *M.get_or_init(|| !std::env::var("QUILL_ATTN_SHORT").map(|v| v == "0").unwrap_or(false))
}

/// One short-run attention schedule (all give the same bits): the per-token `attend` (`old`)
/// or `attend_short` (`new`), the pool threads for the call (0: the step's count), and the
/// fewest keys (of the call's longest run) for which those threads are used; smaller calls keep
/// the step's count. Spelled `old`, `new`, `new3` (3 threads for every call), `new3@2048`, ...
#[derive(Clone, Copy, Debug, PartialEq)]
struct AttnVariant {
    short: bool,
    threads: usize,
    min_keys: usize,
}

impl AttnVariant {
    fn parse(v: &str) -> Option<AttnVariant> {
        let (head, min_keys) = match v.split_once('@') {
            Some((h, k)) => (h, k.parse().ok()?),
            None => (v, 0),
        };
        let (short, rest) = if let Some(r) = head.strip_prefix("new") {
            (true, r)
        } else if let Some(r) = head.strip_prefix("old") {
            (false, r)
        } else {
            return None;
        };
        let threads = if rest.is_empty() { 0 } else { rest.parse().ok()? };
        Some(AttnVariant { short, threads, min_keys })
    }

    /// Pool threads for a call whose longest run has `keys` keys (0: keep the step's count).
    fn threads_for(&self, keys: usize) -> usize {
        if keys >= self.min_keys {
            self.threads
        } else {
            0
        }
    }
}

/// Default schedule of short-run (decode) attention: attend_short on the step's threads (2 for
/// decode), and 3 threads for calls with at least 2048 keys (the full-attention passes at long
/// context). Decode attention is DRAM-bound on the Pi 5 and a third thread raises the K/V
/// bandwidth it gets (2 -> 3 threads: -22% attention time at 16K context), but waking it costs
/// about 50 us per call in the phases that follow, more than a 1024-key SWA pass gains
/// (w20-decodeattn report). A 4th thread adds 4-5% more but would share cores with the split
/// prefill's all-reduce thread. `QUILL_ATTN_SCHEDULE=<variant>` replaces this,
/// `QUILL_ATTN_THREADS=k` replaces its thread count, and `QUILL_ATTN_AB=v1,v2,..` (timing
/// experiments) cycles the listed variants over single-token steps, one generated token each.
const DEFAULT_SCHEDULE: &str = "new3@2048";

fn parse_default() -> AttnVariant {
    AttnVariant::parse(DEFAULT_SCHEDULE).expect("DEFAULT_SCHEDULE")
}

fn attn_variants() -> &'static [AttnVariant] {
    static M: std::sync::OnceLock<Vec<AttnVariant>> = std::sync::OnceLock::new();
    M.get_or_init(|| {
        let parse = |x: &str| AttnVariant::parse(x).unwrap_or_else(|| panic!("bad attention schedule {x:?}"));
        if let Ok(list) = std::env::var("QUILL_ATTN_AB") {
            let vs: Vec<AttnVariant> = list.split(',').filter(|x| !x.is_empty()).map(parse).collect();
            if !vs.is_empty() {
                return vs;
            }
        }
        let mut v = parse(&std::env::var("QUILL_ATTN_SCHEDULE").unwrap_or_else(|_| DEFAULT_SCHEDULE.to_string()));
        if let Some(k) = std::env::var("QUILL_ATTN_THREADS").ok().and_then(|v| v.parse().ok()) {
            v.threads = k;
        }
        vec![v]
    })
}

/// Decode-attention bookkeeping: the variant of the current single-token step and, with
/// `QUILL_ATTN_PROF=1`, its attention time (rank 0 prints SWA vs full passes per variant every
/// 8 tokens of each variant). Timing only.
mod aprof {
    use std::cell::RefCell;
    thread_local! {
        /// single-token attention calls so far; per variant [swa ns, full ns, swa calls, full calls]
        static ST: RefCell<(u64, Vec<[u64; 4]>)> = const { RefCell::new((0, Vec::new())) };
    }
    pub fn on() -> bool {
        static M: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *M.get_or_init(|| std::env::var("QUILL_ATTN_PROF").map(|v| v == "1").unwrap_or(false))
    }
    /// Index of the variant for the next single-token call (one token = `per_token` calls).
    pub fn variant(nvar: usize, per_token: u64) -> usize {
        ST.with(|st| ((st.borrow().0 / per_token) % nvar as u64) as usize)
    }
    /// Count one single-token call of variant `vi` (timed `ns` when profiling) and print.
    pub fn done(vi: usize, nvar: usize, swa: bool, ns: Option<u64>, per_token: u64, names: &dyn Fn(usize) -> String) {
        ST.with(|st| {
            let mut st = st.borrow_mut();
            st.0 += 1;
            let Some(ns) = ns else { return };
            if st.1.len() < nvar {
                st.1.resize(nvar, [0; 4]);
            }
            let k = if swa { 0 } else { 1 };
            st.1[vi][k] += ns;
            st.1[vi][k + 2] += 1;
            if st.0 % (8 * per_token * nvar as u64) == 0 {
                for (i, v) in st.1.iter_mut().enumerate() {
                    let ntok = ((v[2] + v[3]) as f64 / per_token as f64).max(1e-9);
                    eprintln!(
                        "attnprof {}: decode attention {:.3} ms/token = swa {:.3} ({} calls) + full {:.3} ({} calls), {} tokens",
                        names(i),
                        (v[0] + v[1]) as f64 / 1e6 / ntok,
                        v[0] as f64 / 1e6 / ntok,
                        v[2],
                        v[1] as f64 / 1e6 / ntok,
                        v[3],
                        ntok
                    );
                    *v = [0; 4];
                }
            }
        });
    }
}

/// One token of a mixed batch. `which` is its index inside that sequence's step.
pub(crate) struct AttnTok {
    pub slot: u32,
    pub pos: usize,
    pub which: usize,
}

/// Shard-major all-reduce payload. `packed` means `wire` is what `ar_finish` reduces;
/// otherwise the token-major buffer is already the collective buffer.
pub(crate) struct Pipe {
    wire: Vec<f32>,
    packed: bool,
    rows: usize,
    nrank: usize,
}

/// Flat `[a, b)` in a token-major `rows`-wide buffer, merged into
/// `(token_lo, token_hi, row_lo, row_hi)` pieces. Consecutive tokens that need the
/// same rows stay one piece so the GEMM reuses those weight rows across the panel.
fn segments(a: usize, b: usize, rows: usize) -> Vec<(usize, usize, usize, usize)> {
    let mut out: Vec<(usize, usize, usize, usize)> = Vec::new();
    let mut i = a;
    while i < b {
        let t = i / rows;
        let r0 = i % rows;
        let j = b.min((t + 1) * rows);
        let r1 = r0 + (j - i);
        if let Some(last) = out.last_mut() {
            if last.1 == t && last.2 == r0 && last.3 == r1 {
                last.1 = t + 1;
                i = j;
                continue;
            }
        }
        out.push((t, t + 1, r0, r1));
        i = j;
    }
    out
}

fn pack_shard(src: &[f32], rows: usize, r0: usize, r1: usize, dst: &mut [f32]) {
    let h = r1 - r0;
    let nt = src.len() / rows;
    assert_eq!(dst.len(), nt * h, "shard pack");
    for t in 0..nt {
        dst[t * h..(t + 1) * h].copy_from_slice(&src[t * rows + r0..t * rows + r1]);
    }
}

fn unpack_wire(wire: &[f32], rows: usize, nrank: usize, dst: &mut [f32]) {
    let len = wire.len();
    let nt = len / rows;
    assert_eq!(dst.len(), len, "unpack");
    for c in 0..nrank {
        let (a, b) = chunk_bounds(len, nrank, c);
        let (r0, r1) = chunk_bounds(rows, nrank, c);
        let h = r1 - r0;
        assert_eq!(b - a, nt * h, "shard unpack");
        for t in 0..nt {
            let s = a + t * h;
            dst[t * rows + r0..t * rows + r1].copy_from_slice(&wire[s..s + h]);
        }
    }
}

/// Start a row-parallel all-reduce. Output rows are produced in owner order
/// `(me+1, me+2, ..., me)` and each peer chunk is `ar_send`'d as soon as it is
/// complete. When `rows` divides evenly across ranks (always true for n_embd 2304
/// and 4 ranks), chunk `c` is that row shard of *every* token, so each weight row
/// is still read once. The per-row GEMM is the same kernel as a full `pmm`; only
/// the order of row shards changes. `token_major` is left holding this rank's partial.
pub(crate) fn pipe_begin_send(
    pool: &Pool,
    comm: &mut dyn Comm,
    rows: usize,
    token_major: &mut [f32],
    mut compute: impl FnMut(&Pool, &mut [f32], usize, usize, usize, usize),
) -> Pipe {
    let len = token_major.len();
    assert!(rows > 0 && len % rows == 0, "pipe length {len} rows {rows}");
    let nt = len / rows;
    let nrank = comm.size().max(1);
    let me = comm.rank();
    comm.ar_begin(len);
    if nrank == 1 {
        compute(pool, token_major, 0, nt, 0, rows);
        return Pipe { wire: Vec::new(), packed: false, rows, nrank };
    }
    // Equal row shards line up with chunk_bounds on the packed buffer:
    // block c has length nt * (rows / n) and starts at c * that.
    if rows % nrank == 0 {
        let mut wire = vec![0f32; len];
        for k in 1..=nrank {
            let c = (me + k) % nrank;
            let (r0, r1) = chunk_bounds(rows, nrank, c);
            if r0 < r1 {
                compute(pool, token_major, 0, nt, r0, r1);
            }
            let (a, b) = chunk_bounds(len, nrank, c);
            pack_shard(token_major, rows, r0, r1, &mut wire[a..b]);
            if c != me {
                comm.ar_send(c, &wire[a..b]);
            }
        }
        return Pipe { wire, packed: true, rows, nrank };
    }
    // Uneven chunks (tests, odd widths): walk the flat token-major ranges.
    // A row that straddles a chunk boundary is dotted on its own; the math per row
    // does not change.
    for k in 1..=nrank {
        let c = (me + k) % nrank;
        let (a, b) = chunk_bounds(len, nrank, c);
        for (t0, t1, r0, r1) in segments(a, b, rows) {
            compute(pool, token_major, t0, t1, r0, r1);
        }
        if c != me {
            comm.ar_send(c, &token_major[a..b]);
        }
    }
    Pipe { wire: Vec::new(), packed: false, rows, nrank }
}

/// Bytes of rows `[r0, r1)` in `m`, or `None` when the range is empty.
fn mat_span(m: &Mat, r0: usize, r1: usize) -> Option<(*const u8, usize)> {
    if r0 >= r1 || m.data.is_empty() {
        return None;
    }
    let (off, len) = match m.fmt {
        Fmt::Nv8 => {
            let gb = crate::repack::nv8_group_bytes(m.cols);
            ((r0 / 8) * gb, ((r1 + 7) / 8 - r0 / 8) * gb)
        }
        Fmt::Q8x8 => {
            let gb = crate::repack::q8x8_group_bytes(m.cols);
            ((r0 / 8) * gb, ((r1 + 7) / 8 - r0 / 8) * gb)
        }
        _ => {
            let rb = m.row_bytes();
            (r0 * rb, (r1 - r0) * rb)
        }
    };
    if off >= m.data.len() || len == 0 {
        return None;
    }
    let len = len.min(m.data.len() - off);
    Some((unsafe { m.data.as_ptr().add(off) }, len))
}

/// Warm `m`'s rows while `stop` is clear. 4 KB slices so a finished collective
/// aborts the rest within one page. Budget is the private L2 slice from research A 6.4.
fn prefetch_rows(m: &Mat, r0: usize, r1: usize, budget: &mut usize, stop: &AtomicBool) {
    let Some((ptr, len)) = mat_span(m, r0, r1) else {
        return;
    };
    let mut done = 0usize;
    while done < len && *budget > 0 {
        if stop.load(Ordering::Acquire) {
            return;
        }
        let n = (len - done).min(4096).min(*budget);
        prefetch(unsafe { ptr.add(done) }, n);
        done += n;
        *budget -= n;
    }
}

fn prefetch_partition(mats: &[&Mat], n: usize, t: usize, stop: &AtomicBool) {
    // First rows this worker will read. 384 KB fills most of an A76's 512 KB L2
    // without sweeping the whole matrix (the rest would be evicted before use).
    let mut budget = 384 * 1024;
    for m in mats {
        if budget == 0 || stop.load(Ordering::Acquire) {
            return;
        }
        if m.rows == 0 {
            continue;
        }
        let align = if m.rows % 8 == 0 { 8 } else { 1 };
        let (r0, r1) = Pool::range(m.rows, n, t, align);
        prefetch_rows(m, r0, r1, &mut budget, stop);
    }
}

/// `ar_finish`, with idle pool workers prefetching `mats` until the collective returns.
/// `QUILL_NOPREFETCH` skips the warm-up. Workers stop between 4 KB slices once
/// `ar_finish` has returned, so a short collective does not wait on the prefetch.
pub(crate) fn finish_prefetch(comm: &mut dyn Comm, pool: &Pool, mats: &[&Mat], buf: &mut [f32]) {
    let n = pool.threads();
    let on = std::env::var_os("QUILL_NOPREFETCH").is_none();
    if !on || n <= 1 || mats.is_empty() {
        comm.ar_finish(buf);
        return;
    }
    let stop = AtomicBool::new(false);
    let job = |t: usize| prefetch_partition(mats, n, t, &stop);
    pool.run_async(&job);
    comm.ar_finish(buf);
    stop.store(true, Ordering::Release);
    pool.wait();
}

pub(crate) fn pipe_finish(
    comm: &mut dyn Comm,
    pool: &Pool,
    mats: &[&Mat],
    token_major: &mut [f32],
    pipe: &mut Pipe,
    prof: &mut [u64],
    ar_phase: usize,
) {
    let mut t = std::time::Instant::now();
    if pipe.packed {
        finish_prefetch(comm, pool, mats, &mut pipe.wire);
        unpack_wire(&pipe.wire, pipe.rows, pipe.nrank, token_major);
    } else {
        finish_prefetch(comm, pool, mats, token_major);
    }
    tick(prof, ar_phase, &mut t);
}

/// Pack an already-computed token-major partial and `ar_send` every peer chunk.
/// Same bytes as [`pipe_begin_send`] after the GEMM; the row values are not recomputed.
pub(crate) fn pipe_send_ready(comm: &mut dyn Comm, rows: usize, token_major: &[f32]) -> Pipe {
    let len = token_major.len();
    assert!(rows > 0 && len % rows == 0, "pipe length {len} rows {rows}");
    let nrank = comm.size().max(1);
    let me = comm.rank();
    comm.ar_begin(len);
    if nrank == 1 {
        return Pipe { wire: Vec::new(), packed: false, rows, nrank };
    }
    if rows % nrank == 0 {
        let mut wire = vec![0f32; len];
        for k in 1..=nrank {
            let c = (me + k) % nrank;
            let (r0, r1) = chunk_bounds(rows, nrank, c);
            let (a, b) = chunk_bounds(len, nrank, c);
            if r0 < r1 {
                pack_shard(token_major, rows, r0, r1, &mut wire[a..b]);
            }
            if c != me {
                comm.ar_send(c, &wire[a..b]);
            }
        }
        return Pipe { wire, packed: true, rows, nrank };
    }
    for k in 1..=nrank {
        let c = (me + k) % nrank;
        let (a, b) = chunk_bounds(len, nrank, c);
        if c != me && a < b {
            comm.ar_send(c, &token_major[a..b]);
        }
    }
    Pipe { wire: Vec::new(), packed: false, rows, nrank }
}

thread_local! {
    /// Wire buffers of finished split-path all-reduces, reused by [`pipe_send_ready_par`] so a
    /// 1 MB payload is not allocated and zero-filled per collective (every element is
    /// overwritten by the pack).
    static WIRES: std::cell::RefCell<Vec<Vec<f32>>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn take_wire(len: usize) -> Vec<f32> {
    let mut w = WIRES.with(|c| c.borrow_mut().pop()).unwrap_or_default();
    w.resize(len, 0.0);
    w
}

fn give_wire(w: Vec<f32>) {
    if w.capacity() > 0 {
        WIRES.with(|c| {
            let mut v = c.borrow_mut();
            if v.len() < 4 {
                v.push(w);
            }
        });
    }
}

/// Copy rank chunks between the token-major buffer and the shard-major wire, one
/// (chunk, token) row piece per item on the pool (`to_wire`: pack, else unpack). The same
/// bytes as [`pack_shard`] / [`unpack_wire`].
fn wire_copy(pool: &Pool, wire: &mut [f32], token_major: &mut [f32], rows: usize, nrank: usize, to_wire: bool) {
    let len = wire.len();
    assert_eq!(token_major.len(), len, "wire copy");
    let nt = len / rows;
    let (wp, tp) = (SendPtr(wire.as_mut_ptr()), SendPtr(token_major.as_mut_ptr()));
    let one = |i: usize| {
        let (c, t) = (i / nt, i % nt);
        let (a, _) = chunk_bounds(len, nrank, c);
        let (r0, r1) = chunk_bounds(rows, nrank, c);
        let h = r1 - r0;
        // SAFETY: item (c, t) touches only its own h floats on each side.
        unsafe {
            let w = wp.get().add(a + t * h);
            let x = tp.get().add(t * rows + r0);
            if to_wire {
                std::ptr::copy_nonoverlapping(x, w, h);
            } else {
                std::ptr::copy_nonoverlapping(w, x, h);
            }
        }
    };
    let items = nrank * nt;
    if pool.threads() > 1 && items >= 16 {
        super::ops::par_tok(pool, items, &one);
    } else {
        for i in 0..items {
            one(i);
        }
    }
}

/// [`pipe_send_ready`] for the split prefill: the same wire bytes, sent in the same order, but
/// packed on the pool into a reused buffer (the pool is idle between the overlapped regions).
pub(crate) fn pipe_send_ready_par(pool: &Pool, comm: &mut dyn Comm, rows: usize, token_major: &mut [f32]) -> Pipe {
    let len = token_major.len();
    assert!(rows > 0 && len % rows == 0, "pipe length {len} rows {rows}");
    let nrank = comm.size().max(1);
    if nrank == 1 || rows % nrank != 0 {
        return pipe_send_ready(comm, rows, token_major);
    }
    let me = comm.rank();
    comm.ar_begin(len);
    let mut wire = take_wire(len);
    wire_copy(pool, &mut wire, token_major, rows, nrank, true);
    for k in 1..nrank {
        let c = (me + k) % nrank;
        let (a, b) = chunk_bounds(len, nrank, c);
        comm.ar_send(c, &wire[a..b]);
    }
    Pipe { wire, packed: true, rows, nrank }
}

/// After [`pipe_overlap`]: the reduced chunks into `token_major` (on the pool when given),
/// and the wire buffer back for reuse. No-op for an unpacked pipe.
pub(crate) fn pipe_unpack(pool: Option<&Pool>, pipe: &mut Pipe, token_major: &mut [f32]) {
    if !pipe.packed {
        return;
    }
    let mut wire = std::mem::take(&mut pipe.wire);
    match pool {
        Some(p) => wire_copy(p, &mut wire, token_major, pipe.rows, pipe.nrank, false),
        None => unpack_wire(&wire, pipe.rows, pipe.nrank, token_major),
    }
    give_wire(wire);
}

thread_local! {
    /// Wall time of the overlapped all-reduces finished on this (rank) thread: (ns, count).
    /// Timing only, read by the `QUILL_STEP_PROF` step line.
    static AR_WALL: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
}

/// (ns, count) of the overlapped all-reduces so far on this thread (see `AR_WALL`).
pub(crate) fn ar_wall() -> (u64, u64) {
    AR_WALL.with(|c| c.get())
}

/// `ar_finish` on a side thread while `work` runs here.
///
/// The regions being overlapped already call [`Pool::run`], which cannot nest under
/// [`Pool::run_async`]. Moving the collective off the caller keeps all active pool
/// threads (including the caller) on the GEMM. One collective stays in flight: `work`
/// must not touch `comm`. Returns all-reduce time not covered by `work` (0 when the
/// collective finished first). A single rank runs both steps on this thread.
pub(crate) fn pipe_finish_overlap(comm: &mut dyn Comm, token_major: &mut [f32], pipe: &mut Pipe, work: impl FnOnce()) -> u64 {
    let exposed = pipe_overlap(comm, token_major, pipe, work);
    pipe_unpack(None, pipe, token_major);
    exposed
}

/// [`pipe_finish_overlap`] without the final unpack of a packed pipe: the caller runs
/// [`pipe_unpack`] (with the pool, which `work` may have borrowed).
pub(crate) fn pipe_overlap(comm: &mut dyn Comm, token_major: &mut [f32], pipe: &mut Pipe, work: impl FnOnce()) -> u64 {
    if pipe.nrank <= 1 {
        if pipe.packed {
            comm.ar_finish(&mut pipe.wire);
        } else {
            comm.ar_finish(token_major);
        }
        work();
        return 0;
    }
    // Two scopes: the packed path finishes the wire (the caller unpacks it after the join);
    // the unpacked path moves `token_major` into its closure.
    let packed = pipe.packed;
    let (ar_ns, work_ns) = if packed {
        let ar_ns = AtomicU64::new(0);
        let work_ns = AtomicU64::new(0);
        std::thread::scope(|scope| {
            let wire = &mut pipe.wire;
            let ar_ns = &ar_ns;
            scope.spawn(move || {
                let t0 = std::time::Instant::now();
                comm.ar_finish(wire);
                ar_ns.store(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            });
            let t0 = std::time::Instant::now();
            work();
            work_ns.store(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        });
        (ar_ns.load(Ordering::Relaxed), work_ns.load(Ordering::Relaxed))
    } else {
        let ar_ns = AtomicU64::new(0);
        let work_ns = AtomicU64::new(0);
        std::thread::scope(|scope| {
            let ar_ns = &ar_ns;
            scope.spawn(move || {
                let t0 = std::time::Instant::now();
                comm.ar_finish(token_major);
                ar_ns.store(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            });
            let t0 = std::time::Instant::now();
            work();
            work_ns.store(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        });
        (ar_ns.load(Ordering::Relaxed), work_ns.load(Ordering::Relaxed))
    };
    AR_WALL.with(|c| {
        let (t, n) = c.get();
        c.set((t + ar_ns, n + 1));
    });
    ar_ns.saturating_sub(work_ns)
}

fn group_fmt(fmt: Fmt) -> bool {
    matches!(fmt, Fmt::Nv8 | Fmt::Q8x8)
}

/// Rows `[r0, r1)` of `xs` into token-major `out` (stride `w.rows`), absolute token `t0`
/// at local token 0. Group formats with a ragged range go through an aligned temporary;
/// the stored rows are still the same dots.
fn write_rows(w: &Mat, xs: &[Xq], base: *mut f32, t0: usize, r0: usize, r1: usize) {
    if r0 >= r1 || xs.is_empty() {
        return;
    }
    let stride = w.rows;
    if !group_fmt(w.fmt) || (r0 % 8 == 0 && r1 % 8 == 0) {
        unsafe {
            gemm::gemm_range(w, xs, base.add(t0 * stride + r0), stride, r0, r1);
        }
        return;
    }
    let a = r0 & !7;
    let b = (r1 + 7) & !7;
    let span = b - a;
    let nt = xs.len();
    let mut tmp = vec![0f32; nt * span];
    gemm::gemm_range(w, xs, tmp.as_mut_ptr(), span, a, b);
    for t in 0..nt {
        unsafe {
            std::ptr::copy_nonoverlapping(
                tmp.as_ptr().add(t * span + (r0 - a)),
                base.add((t0 + t) * stride + r0),
                r1 - r0,
            );
        }
    }
}

fn gemm_piece(pool: &Pool, w: &Mat, xs: &[Xq], out: &mut [f32], t0: usize, r0: usize, r1: usize) {
    let height = r1 - r0;
    if height == 0 || xs.is_empty() {
        return;
    }
    let n = pool.threads();
    let aligned = !group_fmt(w.fmt) || (r0 % 8 == 0 && r1 % 8 == 0);
    let split = n > 1 && height >= 16 && aligned;
    let base = out.as_mut_ptr();
    if !split {
        write_rows(w, xs, base, t0, r0, r1);
        return;
    }
    let align = if height % 8 == 0 { 8 } else { 1 };
    let op = SendPtr(base);
    pool.run(move |th| {
        let (u0, u1) = Pool::range(height, n, th, align);
        let a = r0 + u0;
        let b = r0 + u1;
        if a < b {
            write_rows(w, xs, op.get(), t0, a, b);
        }
    });
}

fn inputs_identical(inputs: &[[Vec<f32>; 3]]) -> bool {
    inputs.iter().all(|i| i[0] == i[1] && i[1] == i[2])
}

/// Outputs of the attention input projections, token-major (see [`Weights::attn_proj`]).
pub(crate) struct Proj {
    pub qgr: Vec<f32>,
    pub sink: Vec<f32>,
    pub kraw: Vec<f32>,
    pub vraw: Vec<f32>,
    pub dk: Option<Vec<f32>>,
    pub dv: Option<Vec<f32>>,
}

/// `xs[k][t]` = input `k` of token `t` with every format in `fmts[k]` prepared. Steps of
/// several tokens prepare on the pool, one (input, token) per item (the same `Xq::set` and
/// `Xq::prepare` per vector as a serial loop, so the same bits); short steps stay inline.
pub(crate) fn prep_inputs(pool: &Pool, nt: usize, src: &(dyn Fn(usize, usize) -> *const [f32] + Sync), fmts: &[Vec<Fmt>]) -> Vec<Vec<Xq>> {
    let nin = fmts.len();
    let mut xs: Vec<Vec<Xq>> = (0..nin).map(|_| (0..nt).map(|_| Xq::new()).collect()).collect();
    let ptrs: Vec<SendXq> = xs.iter_mut().map(|v| SendXq(v.as_mut_ptr())).collect();
    let one = |i: usize| {
        let (k, t) = (i / nt, i % nt);
        // SAFETY: item (k, t) is the only writer of xs[k][t]; `src` points into live inputs.
        unsafe {
            let x = &mut *ptrs[k].get().add(t);
            x.set(&*src(k, t));
            for &f in &fmts[k] {
                x.prepare(f);
            }
        }
    };
    // One quantization is ~1 us; below ~16 vectors a pool dispatch costs about what it saves.
    let items = nin * nt;
    if pool.threads() > 1 && items >= 16 {
        super::ops::par_tok(pool, items, &one);
    } else {
        for i in 0..items {
            one(i);
        }
    }
    xs
}

/// One GEMM of a fused dispatch: matrix, prepared inputs, token-major output (stride `w.rows`).
pub(crate) struct ProjJob<'a> {
    pub w: &'a Mat,
    pub xs: &'a [Xq],
    pub out: SendPtr,
}

/// Every job in ONE pool dispatch. A job is split by rows exactly as [`pmm`] splits it
/// (aligned to 8 when the row count allows) unless it is small or BF16 with several tokens:
/// then it is split by tokens (a matrix under 16 rows otherwise runs on thread 0 alone, as in
/// `pmm`, and BF16 panels transpose their tokens' activations once per thread). Each
/// (row, token) value is the same kernel on the same activation in every split (`gemm_range`
/// is row- and batch-invariant), so the outputs equal separate `pmm` calls bit for bit.
pub(crate) fn proj_run(pool: &Pool, jobs: &[ProjJob]) {
    let n = pool.threads();
    let work = |th: usize| {
        for j in jobs {
            let nt = j.xs.len();
            if nt == 0 || j.w.rows == 0 {
                continue;
            }
            let rows = j.w.rows;
            let by_tok = rows < 16 || (j.w.fmt == Fmt::BF16 && nt >= 2);
            if by_tok {
                let (t0, t1) = Pool::range(nt, n, th, 1);
                if t0 < t1 {
                    unsafe { gemm::gemm_range(j.w, &j.xs[t0..t1], j.out.get().add(t0 * rows), rows, 0, rows) };
                }
            } else {
                let align = if rows % 8 == 0 { 8 } else { 1 };
                let (r0, r1) = Pool::range(rows, n, th, align);
                if r0 < r1 {
                    unsafe { gemm::gemm_range(j.w, j.xs, j.out.get().add(r0), rows, r0, r1) };
                }
            }
        }
    };
    if n <= 1 {
        work(0);
    } else {
        pool.run(work);
    }
}

impl Weights {
    /// The attention input projections of a batch: Q/gate/rel rows (`wqgr`), the sink, K and V,
    /// and the dynamic conv-tap projections of K and V where the layer has them. Input 0 feeds
    /// `wqgr` and the sink, input 1 K, input 2 V (one shared input when the three are equal,
    /// SWA outside loop passes 2-3). Activations are prepared per token on the pool, then every
    /// projection runs in one dispatch ([`proj_run`]); the values are those of separate `pmm`
    /// calls on serially prepared inputs, bit for bit.
    pub(crate) fn attn_proj(&self, l: &Layer, inputs: &[[Vec<f32>; 3]], pool: &Pool) -> Proj {
        let (hl, kvl) = self.heads_local();
        let hd = self.cfg.head_dim;
        let nt = inputs.len();
        let nq = l.wqgr.rows;
        let kvc = kvl * hd;
        let ndyn = l.k_conv_proj.as_ref().map(|m| m.rows).unwrap_or(0);
        let mut p = Proj {
            qgr: vec![0f32; nt * nq],
            sink: vec![0f32; nt * hl],
            kraw: vec![0f32; nt * kvc],
            vraw: vec![0f32; nt * kvc],
            dk: if ndyn == 0 { None } else { Some(vec![0f32; nt * ndyn]) },
            dv: if ndyn == 0 { None } else { Some(vec![0f32; nt * ndyn]) },
        };
        let same = inputs_identical(inputs);
        // (matrix, input index, output) in a fixed order.
        let mut mats: Vec<(&Mat, usize, SendPtr)> = vec![
            (&l.wqgr, 0, SendPtr(p.qgr.as_mut_ptr())),
            (&l.wsink, 0, SendPtr(p.sink.as_mut_ptr())),
            (&l.wk, 1, SendPtr(p.kraw.as_mut_ptr())),
            (&l.wv, 2, SendPtr(p.vraw.as_mut_ptr())),
        ];
        if let (Some(m), Some(buf)) = (l.k_conv_proj.as_ref(), p.dk.as_mut()) {
            mats.push((m, 1, SendPtr(buf.as_mut_ptr())));
        }
        if let (Some(m), Some(buf)) = (l.v_conv_proj.as_ref(), p.dv.as_mut()) {
            mats.push((m, 2, SendPtr(buf.as_mut_ptr())));
        }
        if same {
            for m in mats.iter_mut() {
                m.1 = 0;
            }
        }
        let nin = if same { 1 } else { 3 };
        let mut fmts: Vec<Vec<Fmt>> = vec![Vec::new(); nin];
        for &(m, k, _) in &mats {
            assert!(inputs.iter().all(|i| i[k].len() == m.cols), "attn proj {}x{} vs input", m.rows, m.cols);
            if !fmts[k].contains(&m.fmt) {
                fmts[k].push(m.fmt);
            }
        }
        let src = |k: usize, t: usize| -> *const [f32] { inputs[t][k].as_slice() as *const [f32] };
        let xs = prep_inputs(pool, nt, &src, &fmts);
        let jobs: Vec<ProjJob> = mats.iter().map(|&(w, k, out)| ProjJob { w, xs: &xs[k], out }).collect();
        proj_run(pool, &jobs);
        p
    }

    /// The decode-attention schedule of a step of `nt` tokens and its index in
    /// [`attn_variants`] (QUILL_ATTN_AB cycles them over single-token steps; multi-token steps of
    /// an A/B run keep the default schedule).
    fn attn_variant(&self, nt: usize) -> (usize, AttnVariant) {
        if !attn_short_on() {
            return (0, AttnVariant { short: false, threads: 0, min_keys: 0 });
        }
        let variants = attn_variants();
        let vi = if nt == 1 && variants.len() > 1 { aprof::variant(variants.len(), self.cfg.n_layer as u64) } else { 0 };
        let var = if nt == 1 || variants.len() == 1 { variants[vi] } else { parse_default() };
        (vi, var)
    }

    /// Attention for a mixed batch. Projections are one GEMM over every token; convolutions,
    /// cache writes and attention then run in canonical order (slot ascending, position ascending)
    /// so each token sees exactly the keys of its own sequence up to itself.
    ///
    /// Returns the all-reduced attention output, T x n_embd. `wo` is row-parallel: its rows
    /// are computed in all-reduce owner order and peer chunks are sent as they finish.
    pub(crate) fn attention_batch(
        &self,
        il: usize,
        l: &Layer,
        inputs: &[[Vec<f32>; 3]],
        meta: &[AttnTok],
        s: &mut Session,
        comm: &mut dyn Comm,
    ) -> Vec<f32> {
        let c = &self.cfg;
        let nt = inputs.len();
        debug_assert_eq!(nt, meta.len());
        let dump = s.dump && self.rank == 0 && nt == 1;
        let mut tk0 = std::time::Instant::now();
        // Diagnostic (QUILL_RECHECK): the projections and wo again, compared bit for bit
        // (attn_core advances the K/V convolution state, so it is not repeated).
        let recheck = crate::diag::recheck_this_call(crate::diag::RC_ATTN);
        let Proj { qgr, sink, kraw, vraw, dk, dv } = self.attn_proj(l, inputs, &s.pool);
        if recheck {
            let p2 = self.attn_proj(l, inputs, &s.pool);
            let mut bad = 0;
            let mut total = 0;
            let mut first = None;
            let none: Vec<f32> = Vec::new();
            for (a, b) in [(&qgr, &p2.qgr), (&sink, &p2.sink), (&kraw, &p2.kraw), (&vraw, &p2.vraw), (dk.as_ref().unwrap_or(&none), p2.dk.as_ref().unwrap_or(&none)), (dv.as_ref().unwrap_or(&none), p2.dv.as_ref().unwrap_or(&none))] {
                let (k, f) = crate::diag::diff_bits(a, b);
                bad += k;
                total += a.len();
                first = first.or(f);
            }
            crate::diag::recheck_result(self.rank, il, nt, "attn-proj", bad, total, first);
        }
        tick(&mut s.prof, 2, &mut tk0);
        let xd = self.attn_core(il, l, &qgr, &sink, &kraw, &vraw, dk.as_deref(), dv.as_deref(), meta, s, dump);
        tick(&mut s.prof, 3, &mut tk0);
        let mut partial = vec![0f32; nt * c.n_embd];
        let wo = &l.wo;
        let rows = wo.rows;
        let mut pipe = pipe_begin_send(&s.pool, comm, rows, &mut partial, |pool, buf, t0, t1, r0, r1| {
            gemm_piece(pool, wo, &xd[t0..t1], buf, t0, r0, r1);
        });
        if recheck {
            // `partial` holds the full local wo partial until pipe_finish.
            let mut p2 = vec![0f32; nt * c.n_embd];
            let nr = comm.size().max(1);
            for ch in 0..nr {
                let (r0, r1) = chunk_bounds(rows, nr, ch);
                gemm_piece(&s.pool, wo, &xd[..nt], &mut p2, 0, r0, r1);
            }
            let (bad, first) = crate::diag::diff_bits(&partial, &p2);
            crate::diag::recheck_result(self.rank, il, nt, "attn-wo", bad, partial.len(), first);
        }
        tick(&mut s.prof, 4, &mut tk0);
        // Next consumer of the hidden state is the router. Workers prefetch their
        // row partition while this rank's main thread waits inside ar_finish.
        let router: [&Mat; 1] = [&l.router];
        pipe_finish(comm, &s.pool, &router, &mut partial, &mut pipe, &mut s.prof, 5);
        partial
    }

    /// Attention for tokens `inputs` with no all-reduce. The returned buffer is the local
    /// `wo` partial, token-major, same values [`attention_batch`] would reduce.
    /// Decode (`nt == 1`) does not call this.
    pub(crate) fn attention_local(
        &self,
        il: usize,
        l: &Layer,
        inputs: &[[Vec<f32>; 3]],
        meta: &[AttnTok],
        s: &mut Session,
    ) -> Vec<f32> {
        let c = &self.cfg;
        let nt = inputs.len();
        debug_assert_eq!(nt, meta.len());
        let dump = s.dump && self.rank == 0 && nt == 1;
        let mut tk0 = std::time::Instant::now();
        let Proj { qgr, sink, kraw, vraw, dk, dv } = self.attn_proj(l, inputs, &s.pool);
        tick(&mut s.prof, 2, &mut tk0);
        let xd = self.attn_core(il, l, &qgr, &sink, &kraw, &vraw, dk.as_deref(), dv.as_deref(), meta, s, dump);
        tick(&mut s.prof, 3, &mut tk0);
        let mut partial = vec![0f32; nt * c.n_embd];
        let wo = &l.wo;
        debug_assert_eq!(wo.rows, c.n_embd);
        gemm_piece(&s.pool, wo, &xd, &mut partial, 0, 0, wo.rows);
        tick(&mut s.prof, 4, &mut tk0);
        partial
    }

    /// The attn-core phase of a batch: K/V convolution, per-token q/k/v/rr preparation, KV
    /// writes, attention and the output gate. Returns each token's gated output as an `Xq`,
    /// already prepared for `wo`'s format.
    ///
    /// A run of one sequence's tokens at consecutive positions (prefill chunks, verify columns)
    /// of at least `QUILL_ATTN_RUN_MIN` tokens goes through [`crate::attn::attend_run`], which
    /// returns, per query, the bits the per-token path produces (write K/V, then `attend`); its
    /// K/V are written after the run. Decode, short runs, `QUILL_ATTN_RUN=0` and targets without
    /// the kernel keep the per-token path.
    #[allow(clippy::too_many_arguments)]
    fn attn_core(
        &self,
        il: usize,
        l: &Layer,
        qgr: &[f32],
        sink: &[f32],
        kraw: &[f32],
        vraw: &[f32],
        dk: Option<&[f32]>,
        dv: Option<&[f32]>,
        meta: &[AttnTok],
        s: &mut Session,
        dump: bool,
    ) -> Vec<Xq> {
        let c = &self.cfg;
        let (hl, kvl) = self.heads_local();
        let hd = c.head_dim;
        let nt = meta.len();
        let nq = l.wqgr.rows;
        let gqa = c.n_head / c.n_head_kv;
        let kvc = kvl * hd;
        let ndyn = l.k_conv_proj.as_ref().map(|m| m.rows).unwrap_or(0);
        let scale = 1.0 / (hd as f32).sqrt();
        let nrr = nq - 2 * hl * hd;
        let mut ks = vec![vec![0f32; kvc]; nt];
        let mut vs = vec![vec![0f32; kvc]; nt];
        // Slots and the pool are different fields; take the table so attend can borrow the pool.
        let mut slots = std::mem::take(&mut s.slots);
        {
            let pool = &s.pool;
            let mut t = 0;
            while t < nt {
                let slot = meta[t].slot;
                let mut t1 = t + 1;
                while t1 < nt && meta[t1].slot == slot {
                    t1 += 1;
                }
                let seq = slots[slot as usize].as_mut().unwrap();
                let k_ins: Vec<&[f32]> = (t..t1).map(|i| &kraw[i * kvc..(i + 1) * kvc]).collect();
                let v_ins: Vec<&[f32]> = (t..t1).map(|i| &vraw[i * kvc..(i + 1) * kvc]).collect();
                let dks: Vec<Option<&[f32]>> = (t..t1).map(|i| dk.map(|v| &v[i * ndyn..(i + 1) * ndyn])).collect();
                let dvs: Vec<Option<&[f32]>> = (t..t1).map(|i| dv.map(|v| &v[i * ndyn..(i + 1) * ndyn])).collect();
                seq.conv_k_batch(il, meta[t].which, &k_ins, &l.k_conv, &dks, pool, &mut ks[t..t1]);
                seq.conv_v_batch(il, meta[t].which, &v_ins, &l.v_conv, &dvs, pool, &mut vs[t..t1]);
                t = t1;
            }
        }
        // Per token: clip q and k, normalize v, clip rr, length scale (full attention), f16 q,
        // and for the run path the f16 bits write_kv will store. Tokens are independent, so a
        // batch splits them over the pool (same per-token arithmetic).
        let run_min = attn_run_min();
        // RunArgs indexes rr as [token][head][n_rel]
        let kernels = crate::attn::run_supported(hd) && nrr == hl * c.n_rel;
        let use_run = kernels && run_min > 0 && nt >= run_min;
        // Runs of at most `short_max` tokens (decode, short verifies) take attend_short
        // (QUILL_ATTN_RUN=0 sends only the longer runs back to the per-token path).
        let use_short = kernels;
        let short_max = if run_min > 0 { run_min - 1 } else { 3 };
        let need16 = use_run || use_short;
        let mut qs = vec![0f32; nt * hl * hd];
        let mut rrs = vec![0f32; nt * nrr];
        let (mut kn, mut vn) = if need16 { (vec![0u16; nt * kvc], vec![0u16; nt * kvc]) } else { (Vec::new(), Vec::new()) };
        let prep = |t: usize, q_out: &mut [f32], rr_out: &mut [f32], k: &mut [f32], v: &mut [f32], kv16: Option<(&mut [u16], &mut [u16])>| {
            let m = &meta[t];
            let row = &qgr[t * nq..(t + 1) * nq];
            let mut q = row[..hl * hd].to_vec();
            let mut rr = row[2 * hl * hd..].to_vec();
            clip(&mut q, Some(&l.q_clip), hd, c.qk_clip);
            clip(k, None, hd, c.qk_clip);
            for r in v.chunks_mut(hd) {
                let nrm = rms(r, c.eps);
                r.copy_from_slice(&nrm);
            }
            clip(&mut rr, Some(&l.rel_clip), c.n_rel, c.rel_clip);
            if !l.swa {
                let tau = 1.0 + c.log_alpha * (((m.pos + 1) as f32 / c.log_floor).max(1.0)).ln();
                q.iter_mut().for_each(|x| *x *= tau);
                rr.iter_mut().for_each(|x| *x *= tau);
            }
            if dump {
                summary("Qcur", il as isize, &q);
                summary("Kcur", il as isize, k);
                summary("Vcur", il as isize, v);
                summary("Rcur", il as isize, &rr);
            }
            for (d, &x) in q_out.iter_mut().zip(&q) {
                *d = f16r(x);
            }
            rr_out.copy_from_slice(&rr);
            if let Some((k16, v16)) = kv16 {
                for j in 0..k.len() {
                    k16[j] = half::f16::from_f32(k[j]).to_bits();
                    v16[j] = half::f16::from_f32(v[j]).to_bits();
                }
            }
        };
        let nth = s.pool.threads();
        if dump || nt < 2 * nth {
            for t in 0..nt {
                let kv16 = if need16 { Some((&mut kn[t * kvc..(t + 1) * kvc], &mut vn[t * kvc..(t + 1) * kvc])) } else { None };
                prep(t, &mut qs[t * hl * hd..(t + 1) * hl * hd], &mut rrs[t * nrr..(t + 1) * nrr], &mut ks[t], &mut vs[t], kv16);
            }
        } else {
            let (qp, rp) = (SendPtr(qs.as_mut_ptr()), SendPtr(rrs.as_mut_ptr()));
            let (kp, vp) = (SendVecs(ks.as_mut_ptr()), SendVecs(vs.as_mut_ptr()));
            let (knp, vnp) = (SendU16(kn.as_mut_ptr()), SendU16(vn.as_mut_ptr()));
            s.pool.run(|th| {
                let (t0, t1) = Pool::range(nt, nth, th, 1);
                for t in t0..t1 {
                    // SAFETY: token t's slices are disjoint from every other token's.
                    unsafe {
                        let kv16 = if need16 {
                            Some((std::slice::from_raw_parts_mut(knp.get().add(t * kvc), kvc), std::slice::from_raw_parts_mut(vnp.get().add(t * kvc), kvc)))
                        } else {
                            None
                        };
                        prep(
                            t,
                            std::slice::from_raw_parts_mut(qp.get().add(t * hl * hd), hl * hd),
                            std::slice::from_raw_parts_mut(rp.get().add(t * nrr), nrr),
                            &mut *kp.get().add(t),
                            &mut *vp.get().add(t),
                            kv16,
                        );
                    }
                }
            });
        }
        let mut outs = vec![0f32; nt * hl * hd];
        let mut t = 0;
        // Decode-attention variant (one per run unless QUILL_ATTN_AB cycles several).
        let variants = attn_variants();
        let per_token = self.cfg.n_layer as u64;
        let (vi, var) = self.attn_variant(nt);
        let use_short = use_short && var.short;
        // Pool threads for short-run attention only (attend_run keeps the step's count): the
        // schedule's count for calls whose longest run has enough keys, then back.
        let prev_threads = s.pool.threads();
        let keys_of = |pos: usize, ring: bool| if ring { (pos + 1).min(c.n_swa) } else { pos + 1 };
        let short_threads = |pool: &Pool, keys: Option<usize>| match keys.map(|k| var.threads_for(k)) {
            Some(k) if k > 0 => pool.set_active(k),
            _ => pool.set_active(prev_threads),
        };
        let prof = aprof::on() && self.rank == 0 && nt == 1;
        let tp0 = if prof { Some(std::time::Instant::now()) } else { None };
        // Short runs [t, t1) (one per sequence in batched decode) share one attend_short call.
        let mut shorts: Vec<(usize, usize)> = Vec::new();
        while t < nt {
            let slot = meta[t].slot;
            let mut t1 = t + 1;
            while t1 < nt && meta[t1].slot == slot && meta[t1].pos == meta[t1 - 1].pos + 1 {
                t1 += 1;
            }
            let seq = slots[slot as usize].as_mut().unwrap();
            if use_short && t1 - t <= short_max && !(use_run && t1 - t >= run_min) {
                shorts.push((t, t1));
            } else if use_run && t1 - t >= run_min {
                let n = t1 - t;
                {
                    let view = seq.cache(il);
                    let args = crate::attn::RunArgs {
                        q: &qs[t * hl * hd..t1 * hl * hd],
                        rr: &rrs[t * nrr..t1 * nrr],
                        sink: &sink[t * hl..t1 * hl],
                        rel_bias: &l.rel_bias,
                        extent: l.extent,
                        n_rel: c.n_rel,
                        k: view.k,
                        v: view.v,
                        kn: &kn[t * kvc..t1 * kvc],
                        vn: &vn[t * kvc..t1 * kvc],
                        ring: view.ring,
                        cap: view.cap,
                        window: c.n_swa,
                        hl,
                        kvl,
                        hd,
                        rank: self.rank,
                        gqa,
                        pos0: meta[t].pos,
                        n,
                        scale,
                    };
                    // QUILL_RUN_THREADS=k: pool threads for this call only (timing experiments;
                    // attend_run's results do not depend on the thread count).
                    let rt = attn_run_threads();
                    if rt > 0 {
                        s.pool.set_active(rt);
                    }
                    let o = crate::attn::attend_run(&args, &s.pool);
                    if rt > 0 {
                        s.pool.set_active(prev_threads);
                    }
                    outs[t * hl * hd..t1 * hl * hd].copy_from_slice(&o);
                }
                // After the run: an SWA ring holds exactly n_swa positions, and writing ahead
                // would overwrite keys the run's earlier queries still read.
                for i in t..t1 {
                    seq.write_kv(il, meta[i].pos, &ks[i], &vs[i]);
                }
            } else {
                if t1 - t <= short_max {
                    short_threads(&s.pool, Some(keys_of(meta[t1 - 1].pos, seq.cache(il).ring)));
                }
                for i in t..t1 {
                    let pos = meta[i].pos;
                    seq.write_kv(il, pos, &ks[i], &vs[i]);
                    let view = seq.cache(il);
                    let p0 = if view.ring { (pos + 1).saturating_sub(c.n_swa) } else { 0 };
                    let args = crate::attn::AttnArgs {
                        q: &qs[i * hl * hd..(i + 1) * hl * hd],
                        rr: &rrs[i * nrr..(i + 1) * nrr],
                        sink: &sink[i * hl..(i + 1) * hl],
                        rel_bias: &l.rel_bias,
                        extent: l.extent,
                        n_rel: c.n_rel,
                        k: view.k,
                        v: view.v,
                        ring: view.ring,
                        cap: view.cap,
                        hl,
                        kvl,
                        hd,
                        rank: self.rank,
                        gqa,
                        pos,
                        p0,
                        scale,
                    };
                    let o = crate::attn::attend(&args, &s.pool);
                    outs[i * hl * hd..(i + 1) * hl * hd].copy_from_slice(&o);
                }
                short_threads(&s.pool, None);
            }
            t = t1;
        }
        if !shorts.is_empty() {
            let o = {
                let args: Vec<crate::attn::RunArgs> = shorts
                    .iter()
                    .map(|&(t, t1)| {
                        let view = slots[meta[t].slot as usize].as_ref().unwrap().cache(il);
                        crate::attn::RunArgs {
                            q: &qs[t * hl * hd..t1 * hl * hd],
                            rr: &rrs[t * nrr..t1 * nrr],
                            sink: &sink[t * hl..t1 * hl],
                            rel_bias: &l.rel_bias,
                            extent: l.extent,
                            n_rel: c.n_rel,
                            k: view.k,
                            v: view.v,
                            kn: &kn[t * kvc..t1 * kvc],
                            vn: &vn[t * kvc..t1 * kvc],
                            ring: view.ring,
                            cap: view.cap,
                            window: c.n_swa,
                            hl,
                            kvl,
                            hd,
                            rank: self.rank,
                            gqa,
                            pos0: meta[t].pos,
                            n: t1 - t,
                            scale,
                        }
                    })
                    .collect();
                let keys = shorts.iter().zip(&args).map(|(&(_, t1), a)| keys_of(meta[t1 - 1].pos, a.ring)).max();
                short_threads(&s.pool, keys);
                let o = crate::attn::attend_short(&args, &s.pool);
                short_threads(&s.pool, None);
                o
            };
            let mut off = 0;
            for &(t, t1) in &shorts {
                let len = (t1 - t) * hl * hd;
                outs[t * hl * hd..t1 * hl * hd].copy_from_slice(&o[off..off + len]);
                off += len;
                // After attention, as for attend_run: the run's keys came from kn/vn.
                let seq = slots[meta[t].slot as usize].as_mut().unwrap();
                for i in t..t1 {
                    seq.write_kv(il, meta[i].pos, &ks[i], &vs[i]);
                }
            }
        }
        if nt == 1 {
            let ns = tp0.map(|t0| t0.elapsed().as_nanos() as u64);
            let names = |i: usize| format!("{:?}", variants[i]);
            aprof::done(vi, variants.len(), l.swa, ns, per_token, &names);
        }
        s.slots = slots;
        // Output gate, then the activation for wo, prepared for wo's format, per token
        // (parallel over tokens; the same per-token set + prepare as a serial loop).
        let mut xd: Vec<Xq> = (0..nt).map(|_| Xq::new()).collect();
        let wo_fmt = l.wo.fmt;
        let gate_one = |t: usize, out: &mut [f32], x: &mut Xq| {
            if dump {
                summary("kqv_out", il as isize, out);
            }
            let gate = &qgr[t * nq + hl * hd..t * nq + 2 * hl * hd];
            // out[i] *= sigmoid(gate[i]) (vector exp on the cluster)
            crate::vmath::gate_sigmoid_hot(out, gate);
            x.set(out);
            x.prepare(wo_fmt);
        };
        if dump || nt < 2 * nth {
            for t in 0..nt {
                gate_one(t, &mut outs[t * hl * hd..(t + 1) * hl * hd], &mut xd[t]);
            }
        } else {
            let op = SendPtr(outs.as_mut_ptr());
            let xp = SendXq(xd.as_mut_ptr());
            s.pool.run(|th| {
                let (t0, t1) = Pool::range(nt, nth, th, 1);
                for t in t0..t1 {
                    // SAFETY: disjoint per token
                    unsafe { gate_one(t, std::slice::from_raw_parts_mut(op.get().add(t * hl * hd), hl * hd), &mut *xp.get().add(t)) };
                }
            });
        }
        xd
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::comm::{Comm, ThreadComm};
    use crate::kernels::Xq;
    use crate::mat::{Fmt, Mat};
    use crate::repack::to_nv8;
    use std::sync::{Arc, Mutex};

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn f(&mut self) -> f32 {
            (self.next() % 20001) as f32 / 10000.0 - 1.0
        }
    }

    fn f32_mat(rows: usize, cols: usize, rng: &mut Rng) -> Mat {
        let mut data = vec![0u8; rows * cols * 4];
        for i in 0..rows * cols {
            data[i * 4..i * 4 + 4].copy_from_slice(&rng.f().to_le_bytes());
        }
        Mat { fmt: Fmt::F32, rows, cols, data }
    }

    fn q8_mat(rows: usize, cols: usize, rng: &mut Rng) -> Mat {
        let rb = Fmt::Q8_0.row_bytes(cols);
        let mut data = vec![0u8; rows * rb];
        for b in data.iter_mut() {
            *b = rng.next() as u8;
        }
        for row in 0..rows {
            for blk in 0..cols / 32 {
                let s = half::f16::from_f32(0.01 + (rng.next() % 50) as f32 / 1000.0).to_bits().to_le_bytes();
                data[row * rb + blk * 34] = s[0];
                data[row * rb + blk * 34 + 1] = s[1];
            }
        }
        Mat { fmt: Fmt::Q8_0, rows, cols, data }
    }

    fn nv8_mat(rows: usize, cols: usize, rng: &mut Rng) -> Mat {
        let rb = Fmt::Nv16.row_bytes(cols);
        let mut data = vec![0u8; rows * rb];
        for b in data.iter_mut() {
            *b = rng.next() as u8;
        }
        to_nv8(&Mat { fmt: Fmt::Nv16, rows, cols, data }, None).unwrap()
    }

    fn xs_of(fmt: Fmt, cols: usize, nt: usize, rng: &mut Rng) -> Vec<Xq> {
        (0..nt)
            .map(|_| {
                let v: Vec<f32> = (0..cols).map(|_| rng.f()).collect();
                let mut x = Xq::new();
                x.set(&v);
                x.prepare(fmt);
                x
            })
            .collect()
    }

    fn pmm_ref(w: &Mat, xs: &[Xq], threads: usize) -> Vec<f32> {
        let pool = Pool::new(threads, None);
        let mut owned = xs.to_vec();
        let mut out = vec![0f32; xs.len() * w.rows];
        pmm(&pool, w, &mut owned, &mut out);
        out
    }

    fn pipe_mat(w: &Mat, xs: &[Xq], comm: &mut dyn Comm, threads: usize) -> Vec<f32> {
        let pool = Pool::new(threads, None);
        let mut owned = xs.to_vec();
        for x in owned.iter_mut() {
            x.prepare(w.fmt);
        }
        let mut out = vec![0f32; xs.len() * w.rows];
        let mut prof = [0u64; 12];
        let mut pipe = pipe_begin_send(&pool, comm, w.rows, &mut out, |pool, buf, t0, t1, r0, r1| {
            gemm_piece(pool, w, &owned[t0..t1], buf, t0, r0, r1);
        });
        // Prefetch the weight itself: exercises finish_prefetch without changing the sum.
        pipe_finish(comm, &pool, &[w], &mut out, &mut pipe, &mut prof, 5);
        out
    }

    fn assert_bits(got: &[f32], exp: &[f32], what: &str) {
        assert_eq!(got.len(), exp.len(), "{what} len");
        for (i, (g, e)) in got.iter().zip(exp).enumerate() {
            assert_eq!(g.to_bits(), e.to_bits(), "{what} [{i}] got {g} exp {e}");
        }
    }

    fn check_pipe(wts: &[Mat], xs: &[Xq], threads: usize) {
        let ranks = wts.len();
        let mut sum = vec![0f32; xs.len() * wts[0].rows];
        for w in wts {
            let part = pmm_ref(w, xs, 1);
            for (s, p) in sum.iter_mut().zip(&part) {
                *s += *p;
            }
        }
        let got = Arc::new(Mutex::new(vec![None; ranks]));
        let comms = ThreadComm::group(ranks);
        std::thread::scope(|scope| {
            for (rank, mut comm) in comms.into_iter().enumerate() {
                let got = got.clone();
                let xs = xs.to_vec();
                let w = wts[rank].clone();
                scope.spawn(move || {
                    let out = pipe_mat(&w, &xs, &mut comm, threads);
                    got.lock().unwrap()[rank] = Some(out);
                });
            }
        });
        let got = got.lock().unwrap();
        for (rank, g) in got.iter().enumerate() {
            assert_bits(g.as_ref().unwrap(), &sum, &format!("rank {rank} th {threads} {:?}", wts[0].fmt));
        }
    }

    #[test]
    fn attn_variant_names_parse() {
        let v = |s: &str| AttnVariant::parse(s);
        assert_eq!(v("old"), Some(AttnVariant { short: false, threads: 0, min_keys: 0 }));
        assert_eq!(v("new3"), Some(AttnVariant { short: true, threads: 3, min_keys: 0 }));
        assert_eq!(v("old4@100"), Some(AttnVariant { short: false, threads: 4, min_keys: 100 }));
        let d = v(DEFAULT_SCHEDULE).unwrap();
        assert_eq!(d, AttnVariant { short: true, threads: 3, min_keys: 2048 });
        // SWA passes (<= 1024 keys) keep the step's threads, long full passes get 3
        assert_eq!((d.threads_for(1024), d.threads_for(2047), d.threads_for(2048), d.threads_for(30000)), (0, 0, 3, 3));
        assert_eq!(v("fast"), None);
        assert_eq!(v("new-x"), None);
        assert_eq!(v("new3@x"), None);
    }

    #[test]
    fn pipelined_rows_match_rank_sum() {
        let mut rng = Rng(0x0E11);
        let cases: [(usize, usize, usize, usize); 6] = [
            (32, 32, 1, 1),
            (32, 16, 7, 4),
            (30, 16, 1, 4),
            (24, 8, 5, 4),
            (40, 32, 3, 4),
            (64, 32, 8, 2),
        ];
        for (rows, cols, nt, ranks) in cases {
            let wts: Vec<Mat> = (0..ranks).map(|_| f32_mat(rows, cols, &mut rng)).collect();
            let xs = xs_of(Fmt::F32, cols, nt, &mut rng);
            check_pipe(&wts, &xs, 1);
            check_pipe(&wts, &xs, 3);
        }
        let q8: Vec<Mat> = (0..4).map(|_| q8_mat(64, 64, &mut rng)).collect();
        let xs = xs_of(Fmt::Q8_0, 64, 5, &mut rng);
        check_pipe(&q8, &xs, 1);
        check_pipe(&q8, &xs, 3);
        let nv: Vec<Mat> = (0..4).map(|_| nv8_mat(64, 64, &mut rng)).collect();
        let xs = xs_of(Fmt::Nv8, 64, 1, &mut rng);
        check_pipe(&nv, &xs, 3);
        let nv_ragged: Vec<Mat> = (0..4).map(|_| nv8_mat(40, 32, &mut rng)).collect();
        let xs = xs_of(Fmt::Nv8, 32, 3, &mut rng);
        check_pipe(&nv_ragged, &xs, 3);
    }

    fn bf16_mat(rows: usize, cols: usize, rng: &mut Rng) -> Mat {
        let mut data = vec![0u8; rows * cols * 2];
        for i in 0..rows * cols {
            let b = (rng.f().to_bits() >> 16) as u16;
            data[i * 2..i * 2 + 2].copy_from_slice(&b.to_le_bytes());
        }
        Mat { fmt: Fmt::BF16, rows, cols, data }
    }

    /// prep_inputs + proj_run (one dispatch, row or token splits, inputs prepared on the pool)
    /// equal one serial `pmm` per matrix on serially prepared inputs, bit for bit: Q8_0 above and
    /// below the 16-row cutoff, BF16 of 6 and 32 rows, three different inputs, 1-4 threads,
    /// token counts from decode (1) through ragged multi-panel prefill (130).
    #[test]
    fn fused_proj_matches_separate_pmm() {
        let mut rng = Rng(0xF05E);
        let cols = 96;
        let mats = [
            (q8_mat(48, cols, &mut rng), 0usize),
            (bf16_mat(6, cols, &mut rng), 0), // the sink: under 16 rows
            (q8_mat(8, cols, &mut rng), 1),   // Q8_0 under 16 rows
            (q8_mat(40, cols, &mut rng), 1),
            (bf16_mat(32, cols, &mut rng), 1), // conv-tap projections
            (q8_mat(24, cols, &mut rng), 2),
            (bf16_mat(32, cols, &mut rng), 2),
        ];
        for nt in [1usize, 2, 5, 9, 17, 130] {
            let raw: Vec<Vec<Vec<f32>>> = (0..3).map(|_| (0..nt).map(|_| (0..cols).map(|_| rng.f() * 3.0).collect()).collect()).collect();
            let mut fmts: Vec<Vec<Fmt>> = vec![Vec::new(); 3];
            for (m, k) in &mats {
                if !fmts[*k].contains(&m.fmt) {
                    fmts[*k].push(m.fmt);
                }
            }
            let separate: Vec<Vec<f32>> = mats
                .iter()
                .map(|(m, k)| {
                    let mut x2 = xqs(raw[*k].iter());
                    let mut out = vec![0f32; nt * m.rows];
                    pmm(&Pool::new(1, None), m, &mut x2, &mut out);
                    out
                })
                .collect();
            for threads in 1..=4 {
                let pool = Pool::new(threads, None);
                let src = |k: usize, t: usize| -> *const [f32] { raw[k][t].as_slice() as *const [f32] };
                let xs = prep_inputs(&pool, nt, &src, &fmts);
                let mut fused: Vec<Vec<f32>> = mats.iter().map(|(m, _)| vec![f32::NAN; nt * m.rows]).collect();
                let jobs: Vec<ProjJob> = mats
                    .iter()
                    .zip(fused.iter_mut())
                    .map(|((m, k), o)| ProjJob { w: m, xs: &xs[*k], out: SendPtr(o.as_mut_ptr()) })
                    .collect();
                proj_run(&pool, &jobs);
                for (i, (g, e)) in fused.iter().zip(separate.iter()).enumerate() {
                    assert_bits(g, e, &format!("fused mat {i} threads {threads} nt {nt}"));
                }
            }
        }
    }

    #[test]
    fn segments_cover_flat_range() {
        let rows = 32;
        let len = 7 * rows;
        let mut seen = vec![0u8; len];
        for c in 0..4 {
            let (a, b) = chunk_bounds(len, 4, c);
            for (t0, t1, r0, r1) in segments(a, b, rows) {
                for t in t0..t1 {
                    for r in r0..r1 {
                        seen[t * rows + r] += 1;
                    }
                }
            }
        }
        assert!(seen.iter().all(|&n| n == 1));
    }

    fn fill_partial(rows: usize, nt: usize, rank: usize, scale: f32) -> Vec<f32> {
        let mut v = vec![0f32; nt * rows];
        for (i, x) in v.iter_mut().enumerate() {
            *x = ((i * 3 + rank * 17) % 64) as f32 * scale;
        }
        v
    }

    /// Two micro-batch all-reduces, the second computed while the first finishes,
    /// match one rank-order sum of the whole buffer.
    #[test]
    fn overlapped_microbatch_matches_rank_sum() {
        for &(ranks, rows, nt) in &[(4usize, 32usize, 16usize), (4, 30, 8), (2, 32, 32), (1, 16, 8)] {
            let len = nt * rows;
            let parts: Vec<Vec<f32>> = (0..ranks).map(|r| fill_partial(rows, nt, r, 0.25)).collect();
            let mut expect = vec![0f32; len];
            for p in &parts {
                for (e, v) in expect.iter_mut().zip(p.iter()) {
                    *e += *v;
                }
            }
            let got = Arc::new(Mutex::new(vec![None; ranks]));
            let comms = ThreadComm::group(ranks);
            std::thread::scope(|scope| {
                for (rank, mut comm) in comms.into_iter().enumerate() {
                    let got = got.clone();
                    let mine = parts[rank].clone();
                    let expect = expect.clone();
                    scope.spawn(move || {
                        let mid = nt / 2;
                        let mut a = mine[..mid * rows].to_vec();
                        let b_src = mine[mid * rows..].to_vec();
                        let mut pipe = pipe_send_ready(&mut comm, rows, &a);
                        let mut b = vec![0f32; b_src.len()];
                        pipe_finish_overlap(&mut comm, &mut a, &mut pipe, || {
                            // Stand-in for the other micro-batch's GEMM: copy, then burn a little CPU.
                            b.copy_from_slice(&b_src);
                            let mut acc = 0u64;
                            for i in 0..50_000u64 {
                                acc = acc.wrapping_add(i ^ rank as u64);
                            }
                            std::hint::black_box(acc);
                        });
                        let mut pipe_b = pipe_send_ready(&mut comm, rows, &b);
                        pipe_finish_overlap(&mut comm, &mut b, &mut pipe_b, || {});
                        let mut out = a;
                        out.extend_from_slice(&b);
                        for (i, (g, e)) in out.iter().zip(expect.iter()).enumerate() {
                            assert_eq!(g.to_bits(), e.to_bits(), "r{rank} ranks {ranks} rows {rows} nt {nt} [{i}]");
                        }
                        got.lock().unwrap()[rank] = Some(());
                    });
                }
            });
            assert!(got.lock().unwrap().iter().all(|g| g.is_some()), "ranks {ranks} rows {rows}");
        }
    }

    /// The split-path variant (pack on the pool into a reused wire, overlap, unpack on the
    /// pool) gives the same rank-order sums, over several rounds so reused wires of a
    /// different length are exercised, and with 1-3 pool threads.
    #[test]
    fn pooled_pack_overlap_matches_rank_sum() {
        for &(ranks, rows, nt) in &[(4usize, 32usize, 16usize), (4, 2304, 9), (2, 32, 32), (4, 30, 8), (1, 16, 8)] {
            for threads in 1..=3 {
                let comms = ThreadComm::group(ranks);
                std::thread::scope(|scope| {
                    for (rank, mut comm) in comms.into_iter().enumerate() {
                        scope.spawn(move || {
                            let pool = Pool::new(threads, None);
                            for round in 0..3usize {
                                let n = nt + round; // a different payload length every round
                                let parts: Vec<Vec<f32>> = (0..ranks).map(|r| fill_partial(rows, n, r + round, 0.125)).collect();
                                let mut expect = vec![0f32; n * rows];
                                for p in &parts {
                                    for (e, v) in expect.iter_mut().zip(p.iter()) {
                                        *e += *v;
                                    }
                                }
                                let mut a = parts[rank].clone();
                                let mut pipe = pipe_send_ready_par(&pool, &mut comm, rows, &mut a);
                                let mut burn = 0u64;
                                pipe_overlap(&mut comm, &mut a, &mut pipe, || {
                                    for i in 0..20_000u64 {
                                        burn = burn.wrapping_add(i ^ rank as u64);
                                    }
                                });
                                std::hint::black_box(burn);
                                pipe_unpack(Some(&pool), &mut pipe, &mut a);
                                for (i, (g, e)) in a.iter().zip(expect.iter()).enumerate() {
                                    assert_eq!(g.to_bits(), e.to_bits(), "r{rank} ranks {ranks} rows {rows} nt {n} threads {threads} [{i}]");
                                }
                            }
                        });
                    }
                });
            }
        }
    }
}
