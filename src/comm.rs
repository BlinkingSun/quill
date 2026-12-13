//! Collective communication between tensor-parallel ranks.
//!
//! Every all-reduce must give bit-identical results on every rank (the hidden state is
//! replicated and later ops branch on it, e.g. expert routing), so partial sums are always
//! added in rank order 0, 1, ..., N-1 — never in arrival order.

use std::sync::{Arc, Barrier, Condvar, Mutex};

/// Chunk `c` of a `len`-element vector split across `n` ranks.
/// Bounds are `c * len / n .. (c + 1) * len / n` (the owner of `c` reduces that range).
#[inline]
pub fn chunk_bounds(len: usize, n: usize, c: usize) -> (usize, usize) {
    (c * len / n, (c + 1) * len / n)
}

pub trait Comm: Send {
    fn rank(&self) -> usize;
    fn size(&self) -> usize;
    /// Sum `buf` element-wise across ranks; every rank ends with the same result.
    fn all_reduce(&mut self, buf: &mut [f32]);
    /// Concatenate every rank's `mine` (all the same length) in rank order.
    fn all_gather(&mut self, mine: &[f32], out: &mut Vec<f32>);
    /// Bytes and calls so far (for profiling).
    fn stats(&self) -> (u64, u64) {
        (0, 0)
    }

    /// Start an all-reduce of a `len`-float vector. One collective is in flight per comm.
    /// Chunk `c` covers `[c * len / n, (c + 1) * len / n)`.
    fn ar_begin(&mut self, len: usize);
    /// Post my partial for owner chunk `c` (`c != rank`). Callable in any order, as soon as
    /// that chunk has been computed. `data.len()` must equal the chunk length.
    fn ar_send(&mut self, c: usize, data: &[f32]);
    /// `buf` holds my full partial (at least my own chunk). Receives peers' partials of my
    /// chunk, sums them in rank order 0..n-1, all-gathers, and leaves the full reduced vector
    /// in `buf`. Bit-identical to [`Comm::all_reduce`].
    fn ar_finish(&mut self, buf: &mut [f32]);
    /// Digests of this step's collectives for the cross-rank check (`QUILL_XRANK_HASH`), then
    /// reset. Empty when the switch is off or the comm keeps none.
    fn diag_take(&mut self) -> String {
        String::new()
    }
}

/// Single rank: nothing to exchange.
pub struct Solo;

impl Comm for Solo {
    fn rank(&self) -> usize {
        0
    }
    fn size(&self) -> usize {
        1
    }
    fn all_reduce(&mut self, buf: &mut [f32]) {
        let len = buf.len();
        self.ar_begin(len);
        self.ar_finish(buf);
    }
    fn all_gather(&mut self, mine: &[f32], out: &mut Vec<f32>) {
        out.clear();
        out.extend_from_slice(mine);
    }
    fn ar_begin(&mut self, _len: usize) {}
    fn ar_send(&mut self, _c: usize, _data: &[f32]) {}
    fn ar_finish(&mut self, _buf: &mut [f32]) {}
}

/// In-process ranks on threads (simulation and correctness testing).
pub struct ThreadComm {
    rank: usize,
    size: usize,
    shared: Arc<ThreadShared>,
    ar_len: usize,
    diag: Option<Box<crate::diag::ArDigest>>,
}

struct PipeState {
    rs: Vec<Vec<Option<Vec<f32>>>>,
    ag: Vec<Option<Vec<f32>>>,
}

struct ThreadShared {
    slots: Vec<Mutex<Vec<f32>>>,
    barrier: Barrier,
    pipe: Mutex<PipeState>,
    cv: Condvar,
}

impl ThreadComm {
    pub fn group(n: usize) -> Vec<ThreadComm> {
        let pipe = PipeState {
            rs: (0..n).map(|_| (0..n).map(|_| None).collect()).collect(),
            ag: (0..n).map(|_| None).collect(),
        };
        let shared = Arc::new(ThreadShared {
            slots: (0..n).map(|_| Mutex::new(Vec::new())).collect(),
            barrier: Barrier::new(n),
            pipe: Mutex::new(pipe),
            cv: Condvar::new(),
        });
        (0..n)
            .map(|rank| ThreadComm { rank, size: n, shared: shared.clone(), ar_len: 0, diag: crate::diag::ArDigest::new_if_on(n) })
            .collect()
    }
}

impl Comm for ThreadComm {
    fn rank(&self) -> usize {
        self.rank
    }
    fn size(&self) -> usize {
        self.size
    }
    fn all_reduce(&mut self, buf: &mut [f32]) {
        let len = buf.len();
        let n = self.size;
        let me = self.rank;
        self.ar_begin(len);
        for k in 1..n {
            let c = (me + k) % n;
            let (a, b) = chunk_bounds(len, n, c);
            self.ar_send(c, &buf[a..b]);
        }
        self.ar_finish(buf);
    }
    fn all_gather(&mut self, mine: &[f32], out: &mut Vec<f32>) {
        {
            let mut s = self.shared.slots[self.rank].lock().unwrap();
            s.clear();
            s.extend_from_slice(mine);
        }
        self.shared.barrier.wait();
        out.clear();
        for r in 0..self.size {
            out.extend_from_slice(&self.shared.slots[r].lock().unwrap());
        }
        self.shared.barrier.wait();
        if let Some(d) = self.diag.as_mut() {
            d.out(out);
        }
    }
    fn ar_begin(&mut self, len: usize) {
        // Two barriers: everyone has left the previous collective, then rank 0 clears the
        // slots, then everyone may send. Sends that raced ahead of a clear would be lost.
        self.shared.barrier.wait();
        if self.rank == 0 {
            let mut st = self.shared.pipe.lock().unwrap();
            let n = self.size;
            for row in &mut st.rs {
                for cell in row.iter_mut() {
                    *cell = None;
                }
            }
            for cell in &mut st.ag {
                *cell = None;
            }
            // Empty chunks have nothing to send. Publish them up front so an owner does not
            // wait for a zero-length message, and so TCP/UDP (which also skip empty writes)
            // stay in lockstep with this path.
            for c in 0..n {
                let (a, b) = chunk_bounds(len, n, c);
                if a == b {
                    for sender in 0..n {
                        st.rs[sender][c] = Some(Vec::new());
                    }
                    st.ag[c] = Some(Vec::new());
                }
            }
        }
        self.shared.barrier.wait();
        self.ar_len = len;
    }
    fn ar_send(&mut self, c: usize, data: &[f32]) {
        assert!(c != self.rank, "ar_send of own chunk");
        let (a, b) = chunk_bounds(self.ar_len, self.size, c);
        assert_eq!(data.len(), b - a, "ar_send length");
        // Empty chunks still publish: the owner waits until every rank has posted, and a
        // zero-length TCP/UDP write is not a message the other side can wait on. Here the
        // slot itself is the message, including the empty one.
        {
            let mut st = self.shared.pipe.lock().unwrap();
            st.rs[self.rank][c] = Some(data.to_vec());
        }
        self.shared.cv.notify_all();
        if let Some(d) = self.diag.as_mut() {
            d.rs_sent(c, crate::diag::f32_bytes(data));
        }
    }
    fn ar_finish(&mut self, buf: &mut [f32]) {
        let n = self.size;
        let me = self.rank;
        let len = self.ar_len;
        assert_eq!(buf.len(), len, "ar_finish length");
        let (a, b) = chunk_bounds(len, n, me);
        {
            let mut st = self.shared.pipe.lock().unwrap();
            st.rs[me][me] = Some(buf[a..b].to_vec());
        }
        self.shared.cv.notify_all();
        // Sum in rank order once every sender has posted this chunk (arrival order ignored).
        let partials: Vec<Vec<f32>> = {
            let mut st = self.shared.pipe.lock().unwrap();
            while (0..n).any(|r| st.rs[r][me].is_none()) {
                st = self.shared.cv.wait(st).unwrap();
            }
            (0..n).map(|r| st.rs[r][me].take().unwrap()).collect()
        };
        if let Some(d) = self.diag.as_mut() {
            for r in 0..n {
                if r != me && !partials[r].is_empty() {
                    d.rs_recv(r, crate::diag::f32_bytes(&partials[r]));
                }
            }
        }
        for i in 0..(b - a) {
            let mut acc = partials[0][i];
            for r in 1..n {
                acc += partials[r][i];
            }
            buf[a + i] = acc;
        }
        {
            let mut st = self.shared.pipe.lock().unwrap();
            st.ag[me] = Some(buf[a..b].to_vec());
        }
        if let Some(d) = self.diag.as_mut() {
            if b > a {
                d.ag_sent(crate::diag::f32_bytes(&buf[a..b]));
            }
        }
        self.shared.cv.notify_all();
        {
            let mut st = self.shared.pipe.lock().unwrap();
            while (0..n).any(|c| st.ag[c].is_none()) {
                st = self.shared.cv.wait(st).unwrap();
            }
            for c in 0..n {
                if c == me {
                    continue;
                }
                let (ca, cb) = chunk_bounds(len, n, c);
                buf[ca..cb].copy_from_slice(st.ag[c].as_ref().unwrap());
                if let Some(d) = self.diag.as_mut() {
                    if cb > ca {
                        d.ag_recv(c, crate::diag::f32_bytes(&buf[ca..cb]));
                    }
                }
            }
        }
        if let Some(d) = self.diag.as_mut() {
            d.out(buf);
        }
        // Publish barrier: the next ar_begin must not clear slots still being read.
        self.shared.barrier.wait();
    }
    fn diag_take(&mut self) -> String {
        self.diag.as_mut().map(|d| d.take()).unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn lcg(seed: u64) -> impl FnMut() -> f32 {
        let mut rng = seed;
        move || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            // Dyadic values so the rank-order sum is exact in f32.
            ((rng >> 33) % 8192) as f32 / 8.0 - 512.0
        }
    }

    fn reference(parts: &[Vec<f32>]) -> Vec<f32> {
        let mut acc = parts[0].clone();
        for p in &parts[1..] {
            for (a, v) in acc.iter_mut().zip(p.iter()) {
                *a += *v;
            }
        }
        acc
    }

    fn cases(n: usize, lens: &[usize]) -> Vec<(Vec<Vec<f32>>, Vec<f32>)> {
        lens.iter()
            .enumerate()
            .map(|(i, &len)| {
                let mut next = lcg(0xC0FFEE + (i as u64 + 1) * 17 + n as u64);
                let parts: Vec<Vec<f32>> = (0..n).map(|_| (0..len).map(|_| next()).collect()).collect();
                let exp = reference(&parts);
                (parts, exp)
            })
            .collect()
    }

    fn run_group(n: usize, lens: &[usize]) {
        let cases = Arc::new(cases(n, lens));
        let comms = ThreadComm::group(n);
        std::thread::scope(|scope| {
            for (rank, mut comm) in comms.into_iter().enumerate() {
                let cases = cases.clone();
                scope.spawn(move || {
                    for (ci, (parts, exp)) in cases.iter().enumerate() {
                        let mut buf = parts[rank].clone();
                        let len = buf.len();
                        let me = comm.rank();
                        if ci % 2 == 0 {
                            comm.all_reduce(&mut buf);
                        } else {
                            comm.ar_begin(len);
                            let mut order: Vec<usize> = (0..n).filter(|&c| c != me).collect();
                            if !order.is_empty() {
                                let rot = (ci + rank) % order.len();
                                order.rotate_left(rot);
                                // Reverse on odd ranks so arrival order at the owner is mixed.
                                if rank % 2 == 1 {
                                    order.reverse();
                                }
                            }
                            for c in order {
                                for _ in 0..(rank * 200 + c * 50) {
                                    std::hint::spin_loop();
                                }
                                let (a, b) = chunk_bounds(len, n, c);
                                comm.ar_send(c, &buf[a..b]);
                            }
                            comm.ar_finish(&mut buf);
                        }
                        assert_eq!(buf, *exp, "threadcomm rank {rank} call {ci} len {len}");
                    }
                });
            }
        });
    }

    #[test]
    fn threadcomm_pipeline_bit_identical() {
        let lens = [1usize, 2, 3, 4, 5, 7, 17, 128, 2304, 2305, 4096];
        // Repeat the set so many calls run back-to-back, alternating all_reduce and pipeline.
        let mut many = Vec::new();
        for _ in 0..3 {
            many.extend_from_slice(&lens);
        }
        run_group(4, &many);
        run_group(3, &lens);
        run_group(1, &[8, 1, 2304]);
    }

    #[test]
    fn solo_pipeline_is_identity() {
        let mut s = Solo;
        let mut buf = vec![1.25f32, -2.0, 3.5, 0.0];
        let orig = buf.clone();
        s.all_reduce(&mut buf);
        assert_eq!(buf, orig);
        s.ar_begin(buf.len());
        s.ar_finish(&mut buf);
        assert_eq!(buf, orig);
        let mut out = Vec::new();
        s.all_gather(&buf, &mut out);
        assert_eq!(out, buf);
    }

    #[test]
    fn threadcomm_all_gather_still_works() {
        let comms = ThreadComm::group(4);
        std::thread::scope(|scope| {
            for (rank, mut comm) in comms.into_iter().enumerate() {
                scope.spawn(move || {
                    let mine: Vec<f32> = (0..5).map(|i| (rank * 10 + i) as f32).collect();
                    let mut out = Vec::new();
                    comm.all_gather(&mine, &mut out);
                    let mut expect = Vec::new();
                    for r in 0..4 {
                        for i in 0..5 {
                            expect.push((r * 10 + i) as f32);
                        }
                    }
                    assert_eq!(out, expect);
                    // Pipeline still works after an all-gather on the same barrier.
                    let mut buf = vec![rank as f32; 8];
                    comm.all_reduce(&mut buf);
                    assert_eq!(buf, vec![0.0 + 1.0 + 2.0 + 3.0; 8]);
                });
            }
        });
    }
}
