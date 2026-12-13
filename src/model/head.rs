use super::ops::{head_span, mix, pmm, pmm_prefix, pmm_prefix_then, rms_w, sub, summary, tick, xqs};
use super::session::Session;
use super::Weights;
use super::{StepOut, Tok};
use crate::comm::Comm;
use crate::pool::Pool;

/// Raw pointer the pool threads share; each thread touches only its own disjoint ranges.
#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}
impl SendPtr {
    #[inline]
    fn get(self) -> *mut f32 {
        self.0
    }
}

/// Per-thread best slots for the head scan (each pool thread writes only its own index).
#[derive(Clone, Copy)]
struct BestPtr(*mut (f32, u32));
unsafe impl Send for BestPtr {}
unsafe impl Sync for BestPtr {}
impl BestPtr {
    #[inline]
    fn get(self) -> *mut (f32, u32) {
        self.0
    }
}

pub(crate) struct HeadOut {
    pub best: (f32, u32),
    pub cands: Vec<(f32, u32)>,
    pub local_logits: Vec<f32>,
}

impl Weights {
    /// Log-probabilities of the next tokens: every rank scores its vocabulary slice
    /// (log-sum-exp and the target's logit if it owns it); the pieces are gathered.
    pub(crate) fn score(&self, toks: &[Tok], targets: &[u32], s: &mut Session, comm: &mut dyn Comm) -> StepOut {
        let c = &self.cfg;
        let nt = toks.len();
        let mut xs = xqs(toks.iter().map(|tk| {
            let xo = mix(&tk.blocks, &tk.cur, &self.output_res_query, 1).pop().unwrap();
            rms_w(&xo, &self.output_norm, c.eps)
        }));
        let vpr = self.output.rows;
        let base = self.rank * vpr;
        let mut lg = vec![0f32; nt * vpr];
        pmm(&s.pool, &self.output, &mut xs, &mut lg);
        let mut mine: Vec<f32> = Vec::with_capacity(nt * 3);
        for t in 0..nt {
            let row = &mut lg[t * vpr..(t + 1) * vpr];
            let mut mx = f32::NEG_INFINITY;
            for (i, v) in row.iter_mut().enumerate() {
                if c.softcap != 0.0 {
                    *v = c.softcap * (*v / c.softcap).tanh();
                }
                if base + i >= c.vocab {
                    *v = f32::NEG_INFINITY;
                }
                mx = mx.max(*v);
            }
            let z: f64 = row.iter().map(|&v| ((v - mx) as f64).exp()).sum();
            let tgt = targets[t];
            let tl = if tgt != u32::MAX && (tgt as usize) >= base && (tgt as usize) < base + vpr { row[tgt as usize - base] } else { f32::NEG_INFINITY };
            mine.push(mx);
            mine.push(z as f32);
            mine.push(tl);
        }
        let mut all = Vec::new();
        comm.all_gather(&mine, &mut all);
        let n = comm.size();
        let mut logps = vec![f64::NAN; nt];
        for t in 0..nt {
            if targets[t] == u32::MAX {
                continue;
            }
            let (mut gm, mut tl) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
            for r in 0..n {
                let o = (r * nt + t) * 3;
                gm = gm.max(all[o]);
                tl = tl.max(all[o + 2]);
            }
            let mut z = 0f64;
            for r in 0..n {
                let o = (r * nt + t) * 3;
                z += all[o + 1] as f64 * ((all[o] - gm) as f64).exp();
            }
            logps[t] = (tl - gm) as f64 - z.ln();
        }
        StepOut { best: (0.0, 0), cands: Vec::new(), logps, local_logits: Vec::new(), per_seq: Vec::new() }
    }

    /// Softcapped logits and gathered top-K for the last token of a batch.
    /// `greedy` scans the real rows with the softcap applied on the fly (monotone, so the
    /// argmax matches a full softcap) and gathers two floats. It does not return a logit row.
    pub(crate) fn logits(&self, toks: &[Tok], s: &mut Session, comm: &mut dyn Comm, dump: bool, mut tk0: std::time::Instant, greedy: bool) -> StepOut {
        let c = &self.cfg;
        let mut st = sub::start();
        let last = toks.last().unwrap();
        let xo = mix(&last.blocks, &last.cur, &self.output_res_query, 1).pop().unwrap();
        let xn = rms_w(&xo, &self.output_norm, c.eps);
        sub::lap(&mut st, sub::HEAD_MIX);
        if dump {
            summary("result_norm", -1, &xn);
        }
        let vpr = self.output.rows;
        let base = self.rank * vpr;
        let real_rows = c.vocab.saturating_sub(base).min(vpr);
        let nrows = head_span(self.output.fmt, vpr, real_rows);
        let mut lg = vec![0f32; vpr];
        s.xa.set(&xn);
        let softcap = c.softcap;
        if greedy {
            // Each thread scans the rows it just computed (softcap applied on the fly) for
            // its first maximum; the threads' row ranges ascend, so merging their results in
            // thread order with a strict `>` keeps the lowest index of the global maximum,
            // which is what the sequential scan over 0..real_rows returns.
            let nth = s.pool.threads().max(1);
            let mut bests = vec![(f32::NEG_INFINITY, 0u32); nth];
            let bp = BestPtr(bests.as_mut_ptr());
            pmm_prefix_then(&s.pool, &self.output, &mut s.xa, &mut lg, nrows, &|t, r0, r1, out| {
                let mut best = (f32::NEG_INFINITY, 0u32);
                for i in r0..r1.min(real_rows) {
                    let mut sc = unsafe { *out.add(i) };
                    if softcap != 0.0 {
                        sc = softcap * (sc / softcap).tanh();
                    }
                    if sc > best.0 {
                        best = (sc, (base + i) as u32);
                    }
                }
                unsafe { *bp.get().add(t) = best };
            });
            sub::lap(&mut st, sub::HEAD_GEMV);
            let mut best = (f32::NEG_INFINITY, 0u32);
            for &b in &bests {
                if b.0 > best.0 {
                    best = b;
                }
            }
            let mine = [best.0, best.1 as f32];
            sub::lap(&mut st, sub::HEAD_SCAN);
            let mut all = Vec::new();
            comm.all_gather(&mine, &mut all);
            sub::lap(&mut st, sub::HEAD_GATHER);
            let mut g = (f32::NEG_INFINITY, 0u32);
            for r in 0..comm.size() {
                let lo = all[r * 2];
                let id = all[r * 2 + 1] as u32;
                // Strict greater: a tie keeps the lower rank, which owns the lower ids.
                if lo > g.0 {
                    g = (lo, id);
                }
            }
            tick(&mut s.prof, 11, &mut tk0);
            let cands = if g.0.is_finite() { vec![g] } else { Vec::new() };
            return StepOut { best: g, cands, logps: Vec::new(), local_logits: Vec::new(), per_seq: Vec::new() };
        }
        // Softcap each row in place on the thread that computed it (elementwise, same bits).
        pmm_prefix_then(&s.pool, &self.output, &mut s.xa, &mut lg, nrows, &|_, r0, r1, out| {
            if softcap != 0.0 {
                for i in r0..r1.min(real_rows) {
                    unsafe {
                        let v = out.add(i);
                        *v = softcap * (*v / softcap).tanh();
                    }
                }
            }
        });
        sub::lap(&mut st, sub::HEAD_GEMV);
        for v in lg.iter_mut().skip(real_rows) {
            *v = f32::NEG_INFINITY;
        }
        const K: usize = 40;
        let mut idx: Vec<usize> = (0..real_rows).collect();
        let kk = K.min(real_rows);
        let mut mine: Vec<f32> = Vec::with_capacity(2 * K);
        if kk > 0 {
            idx.select_nth_unstable_by(kk - 1, |&a, &b| lg[b].partial_cmp(&lg[a]).unwrap_or(std::cmp::Ordering::Equal));
            for &i in &idx[..kk] {
                mine.push(lg[i]);
                mine.push((base + i) as f32);
            }
        }
        mine.resize(2 * K, f32::NEG_INFINITY);
        sub::lap(&mut st, sub::HEAD_SCAN);
        let mut all = Vec::new();
        comm.all_gather(&mine, &mut all);
        sub::lap(&mut st, sub::HEAD_GATHER);
        let mut cands: Vec<(f32, u32)> = all.chunks(2).filter(|c| c[0].is_finite()).map(|c| (c[0], c[1] as u32)).collect();
        cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
        let g = cands.first().copied().unwrap_or((f32::NEG_INFINITY, 0));
        tick(&mut s.prof, 11, &mut tk0);
        StepOut { best: g, cands, logps: Vec::new(), local_logits: lg, per_seq: Vec::new() }
    }

    /// Softcapped logits and gathered top-K for several tokens at once (one per sequence).
    /// Each token's row is an independent matvec, same as `logits` on that token alone.
    pub(crate) fn logits_many(&self, picked: &[&Tok], s: &mut Session, comm: &mut dyn Comm, mut tk0: std::time::Instant) -> Vec<HeadOut> {
        let c = &self.cfg;
        let nt = picked.len();
        let mut xs = xqs(picked.iter().map(|tk| {
            let xo = mix(&tk.blocks, &tk.cur, &self.output_res_query, 1).pop().unwrap();
            rms_w(&xo, &self.output_norm, c.eps)
        }));
        let vpr = self.output.rows;
        let base = self.rank * vpr;
        let real_rows = c.vocab.saturating_sub(base).min(vpr);
        let nrows = head_span(self.output.fmt, vpr, real_rows);
        let mut lg = vec![0f32; nt * vpr];
        pmm_prefix(&s.pool, &self.output, &mut xs, &mut lg, nrows);
        const K: usize = 40;
        // Top-K is over the unpadded slice only. `real_rows < 40` used to select past the
        // index vector (vpr can still be >= 40) and panic.
        let kk = K.min(real_rows);
        let mut mine = vec![f32::NEG_INFINITY; nt * 2 * K];
        let mut rows = Vec::with_capacity(nt);
        for t in 0..nt {
            let row = &mut lg[t * vpr..(t + 1) * vpr];
            for v in row.iter_mut().take(real_rows) {
                if c.softcap != 0.0 {
                    *v = c.softcap * (*v / c.softcap).tanh();
                }
            }
            for v in row.iter_mut().skip(real_rows) {
                *v = f32::NEG_INFINITY;
            }
            if kk > 0 {
                let mut idx: Vec<usize> = (0..real_rows).collect();
                idx.select_nth_unstable_by(kk - 1, |&a, &b| row[b].partial_cmp(&row[a]).unwrap_or(std::cmp::Ordering::Equal));
                for (j, &i) in idx[..kk].iter().enumerate() {
                    mine[t * 2 * K + 2 * j] = row[i];
                    mine[t * 2 * K + 2 * j + 1] = (base + i) as f32;
                }
            }
            rows.push(row.to_vec());
        }
        let mut all = Vec::new();
        comm.all_gather(&mine, &mut all);
        let n = comm.size();
        let mut out = Vec::with_capacity(nt);
        for t in 0..nt {
            let mut cands: Vec<(f32, u32)> = Vec::new();
            for r in 0..n {
                let o = (r * nt + t) * 2 * K;
                for p in all[o..o + 2 * K].chunks(2) {
                    if p[0].is_finite() {
                        cands.push((p[0], p[1] as u32));
                    }
                }
            }
            cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
            let g = cands.first().copied().unwrap_or((f32::NEG_INFINITY, 0));
            out.push(HeadOut { best: g, cands, local_logits: rows[t].clone() });
        }
        tick(&mut s.prof, 11, &mut tk0);
        out
    }

    /// Greedy argmax after every token of a verify batch. Same softcap and tie break as
    /// the single-token `greedy` branch of [`Weights::logits`]: within a rank the lower
    /// row wins, across ranks the lower rank wins (strict `>`). One all-gather of two
    /// floats per position, not the top-40 row. The GEMM is the batched head; the scan
    /// only reads this rank's real vocabulary rows.
    ///
    /// Sampled verify positions (w18, `s.verify_sample`, set on every rank from the step's
    /// ops): the same gather also carries this rank's top-40 at those positions, built exactly
    /// as [`Weights::logits_many`] builds it (softcap in place, `select_nth_unstable_by` over
    /// the real rows, -inf padding, then all ranks' pairs sorted by logit desc, id asc), so
    /// rank 0 gets the candidate row a plain step of that token would give, bit for bit. The
    /// rows land in `s.verify_cands`. With no sampled position the collective and the scan
    /// are exactly the greedy ones.
    pub(crate) fn verify_bests(&self, picked: &[&Tok], s: &mut Session, comm: &mut dyn Comm) -> Vec<(f32, u32)> {
        let nt = picked.len();
        let mask = std::mem::take(&mut s.verify_sample);
        if nt == 0 {
            return Vec::new();
        }
        assert!(mask.is_empty() || mask.len() == nt, "verify sample mask has {} positions for {nt}", mask.len());
        let sampled: Vec<usize> = (0..mask.len()).filter(|&t| mask[t]).collect();
        let mut tk0 = std::time::Instant::now();
        let c = &self.cfg;
        let mut xs = xqs(picked.iter().map(|tk| {
            let xo = mix(&tk.blocks, &tk.cur, &self.output_res_query, 1).pop().unwrap();
            rms_w(&xo, &self.output_norm, c.eps)
        }));
        let vpr = self.output.rows;
        let base = self.rank * vpr;
        let real_rows = c.vocab.saturating_sub(base).min(vpr);
        let nrows = head_span(self.output.fmt, vpr, real_rows);
        let mut lg = vec![0f32; nt * vpr];
        pmm_prefix(&s.pool, &self.output, &mut xs, &mut lg, nrows);
        // Sampled positions: softcap their real rows in place first (the same elementwise op
        // the scan below applies on the fly, so their argmax is unchanged), then take this
        // rank's top-K like `logits_many`. Positions are independent, so the pool splits them;
        // each position's selection is the same sequential code on the same row, whatever
        // thread runs it.
        const K: usize = 40;
        let kk = K.min(real_rows);
        let ns = sampled.len();
        let mut tops = vec![f32::NEG_INFINITY; ns * 2 * K];
        if ns > 0 {
            let softcap = c.softcap;
            let lgp = SendPtr(lg.as_mut_ptr());
            let tp = SendPtr(tops.as_mut_ptr());
            let sampled_ref = &sampled;
            let nth = s.pool.threads().max(1).min(ns);
            s.pool.run(|th| {
                if th >= nth {
                    return;
                }
                let (a, b) = Pool::range(ns, nth, th, 1);
                for j in a..b {
                    let t = sampled_ref[j];
                    // SAFETY: position t's row and slot j of `tops` belong to this thread alone.
                    let row = unsafe { std::slice::from_raw_parts_mut(lgp.get().add(t * vpr), vpr) };
                    let top = unsafe { std::slice::from_raw_parts_mut(tp.get().add(j * 2 * K), 2 * K) };
                    if softcap != 0.0 {
                        for v in row.iter_mut().take(real_rows) {
                            *v = softcap * (*v / softcap).tanh();
                        }
                    }
                    if kk > 0 {
                        let mut idx: Vec<usize> = (0..real_rows).collect();
                        idx.select_nth_unstable_by(kk - 1, |&a, &b| row[b].partial_cmp(&row[a]).unwrap_or(std::cmp::Ordering::Equal));
                        for (q, &i) in idx[..kk].iter().enumerate() {
                            top[2 * q] = row[i];
                            top[2 * q + 1] = (base + i) as f32;
                        }
                    }
                }
            });
        }
        let mut is_sampled = vec![false; nt];
        for &t in &sampled {
            is_sampled[t] = true;
        }
        let mut local = vec![(f32::NEG_INFINITY, 0u32); nt];
        for t in 0..nt {
            let row = &lg[t * vpr..t * vpr + real_rows];
            let mut best = (f32::NEG_INFINITY, 0u32);
            // A sampled row already holds softcapped values.
            let cap = c.softcap != 0.0 && !is_sampled[t];
            for (i, &v) in row.iter().enumerate() {
                let mut sc = v;
                if cap {
                    sc = c.softcap * (sc / c.softcap).tanh();
                }
                if sc > best.0 {
                    best = (sc, (base + i) as u32);
                }
            }
            local[t] = best;
        }
        // One gather per verify step: [argmax pairs of every position | top-K pairs of the
        // sampled positions]. Every rank holds the same mask, so the lengths agree.
        let len = nt * 2 + ns * 2 * K;
        let mut mine = vec![0f32; len];
        for t in 0..nt {
            mine[t * 2] = local[t].0;
            mine[t * 2 + 1] = local[t].1 as f32;
        }
        mine[nt * 2..].copy_from_slice(&tops);
        let mut all = Vec::new();
        comm.all_gather(&mine, &mut all);
        let n = comm.size();
        let mut out = Vec::with_capacity(nt);
        for t in 0..nt {
            let mut g = (f32::NEG_INFINITY, 0u32);
            for r in 0..n {
                let o = r * len + t * 2;
                let lo = all[o];
                let id = all[o + 1] as u32;
                if lo > g.0 {
                    g = (lo, id);
                }
            }
            out.push(g);
        }
        let mut rows = Vec::with_capacity(ns);
        for j in 0..ns {
            let mut cands: Vec<(f32, u32)> = Vec::new();
            for r in 0..n {
                let o = r * len + nt * 2 + j * 2 * K;
                for p in all[o..o + 2 * K].chunks(2) {
                    if p[0].is_finite() {
                        cands.push((p[0], p[1] as u32));
                    }
                }
            }
            cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
            rows.push(cands);
        }
        s.verify_cands = rows;
        tick(&mut s.prof, 11, &mut tk0);
        out
    }
}
