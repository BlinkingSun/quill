use super::attention::{pipe_begin_send, pipe_finish};
use super::ops::{pmm, summary, tick};
use super::session::Session;
use super::{Layer, Weights};
use crate::comm::Comm;
use crate::gemm;
use crate::kernels::{quantize_q8_0_into, situ_act, Xq};
use crate::mat::{Fmt, Mat};
use crate::pool::Pool;
use crate::pool::SendPtr;

/// Consecutive assignments of one expert, in groups of at most 4 (asg is sorted by (expert, token)).
fn assignment_batches(asg: &[(usize, usize, f32)]) -> Vec<(usize, usize)> {
    assignment_batches_capped(asg, 4)
}

/// Same grouping as [`assignment_batches`] with a caller-chosen cap. Decode stays at 4
/// (a single token never fills it). Prefill `moe_local` uses 8 for Nv8 and Q8_0.
fn assignment_batches_capped(asg: &[(usize, usize, f32)], cap: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < asg.len() {
        let e = asg[i].0;
        let mut j = i + 1;
        while j < asg.len() && j - i < cap && asg[j].0 == e {
            j += 1;
        }
        out.push((i, j - i));
        i = j;
    }
    out
}

struct GuJob {
    expert: usize,
    tok: [usize; 8],
    nt: usize,
    gs: f32,
    dst: usize,
}

#[derive(Clone, Copy)]
struct Raw<T>(*mut T);
unsafe impl<T> Send for Raw<T> {}
unsafe impl<T> Sync for Raw<T> {}
impl<T> Raw<T> {
    fn get(self) -> *mut T {
        self.0
    }
}

/// One parallel region: gate/up GEMM, SiTU, and Q8_0 quantization of the activation.
/// Thread ranges are whole 32-value blocks. Identity layout (gate rows, then up rows).
fn fuse_gu_region(pool: &Pool, gu: &[Mat], xa: &[Xq], jobs: &[GuJob], fpr: usize, beta: f32, lb: f32, acts: &mut [Xq]) {
    if jobs.is_empty() {
        return;
    }
    assert!(fpr % 32 == 0, "fused gu fpr {fpr} is not a multiple of 32");
    for job in jobs {
        let fmt = gu[job.expert].fmt;
        if fmt == Fmt::Nv8 || fmt == Fmt::Q8x8 {
            assert!(fpr % 8 == 0, "Nv8/Q8x8 gate_up fusion needs fpr % 8 == 0 (got {fpr})");
        }
        for t in 0..job.nt {
            acts[job.dst + t].alloc_q8(fpr);
        }
    }
    let mut fp: Vec<*mut f32> = acts.iter_mut().map(|a| a.f.as_mut_ptr()).collect();
    let mut qp: Vec<*mut i8> = acts.iter_mut().map(|a| a.q8s.as_mut_ptr()).collect();
    let mut dp: Vec<*mut f32> = acts.iter_mut().map(|a| a.q8d.as_mut_ptr()).collect();
    let fp = Raw(fp.as_mut_ptr());
    let qp = Raw(qp.as_mut_ptr());
    let dp = Raw(dp.as_mut_ptr());
    let n = pool.threads();
    pool.run(move |th| {
        let (a0, a1) = Pool::range(fpr, n, th, 32);
        if a0 >= a1 {
            return;
        }
        for job in jobs {
            let m = &gu[job.expert];
            let mut qs = [std::ptr::null(); 8];
            let mut ds = [std::ptr::null(); 8];
            let mut fs = [std::ptr::null(); 8];
            for t in 0..job.nt {
                let x = &xa[job.tok[t]];
                qs[t] = x.q8s.as_ptr();
                ds[t] = x.q8d.as_ptr();
                fs[t] = x.f.as_ptr();
            }
            let nt = job.nt;
            match m.fmt {
                Fmt::Nv8 | Fmt::Q8x8 => {
                    let gb = if m.fmt == Fmt::Nv8 { crate::repack::nv8_group_bytes(m.cols) } else { crate::repack::q8x8_group_bytes(m.cols) };
                    let mut r = a0;
                    while r < a1 {
                        let mut dst = [std::ptr::null_mut(); 8];
                        for t in 0..nt {
                            dst[t] = unsafe { (*fp.get().add(job.dst + t)).add(r) };
                        }
                        let gate = unsafe { m.data.as_ptr().add((r / 8) * gb) };
                        let up = unsafe { m.data.as_ptr().add(((fpr + r) / 8) * gb) };
                        unsafe {
                            if m.fmt == Fmt::Nv8 {
                                crate::neon::nv8_gate_up_situ(gate, up, m.cols, &qs[..nt], &ds[..nt], job.gs, beta, lb, &dst[..nt]);
                            } else {
                                crate::neon::q8x8_gate_up_situ(gate, up, m.cols, &qs[..nt], &ds[..nt], job.gs, beta, lb, &dst[..nt]);
                            }
                        }
                        r += 8;
                    }
                }
                Fmt::Q8_0 => {
                    let rb = m.row_bytes();
                    let mut r = a0;
                    while r < a1 {
                        let n4 = 4;
                        let mut g = [0f32; 32];
                        let mut u = [0f32; 32];
                        let mut gp = [std::ptr::null_mut(); 8];
                        let mut up = [std::ptr::null_mut(); 8];
                        for t in 0..nt {
                            gp[t] = unsafe { g.as_mut_ptr().add(t * n4) };
                            up[t] = unsafe { u.as_mut_ptr().add(t * n4) };
                        }
                        unsafe {
                            crate::neon::gemm_q8_0_rows(m.data.as_ptr(), rb, m.cols, r, r + n4, &qs[..nt], &ds[..nt], &gp[..nt]);
                            crate::neon::gemm_q8_0_rows(m.data.as_ptr(), rb, m.cols, fpr + r, fpr + r + n4, &qs[..nt], &ds[..nt], &up[..nt]);
                            for t in 0..nt {
                                let o = (*fp.get().add(job.dst + t)).add(r);
                                crate::vmath::situ_hot(g.as_ptr().add(t * n4), u.as_ptr().add(t * n4), job.gs, beta, lb, o, n4);
                            }
                        }
                        r += n4;
                    }
                }
                Fmt::BF16W => {
                    let rb = m.row_bytes();
                    let mut r = a0;
                    while r < a1 {
                        let n4 = 4;
                        let mut g = [0f32; 32];
                        let mut u = [0f32; 32];
                        let mut gp = [std::ptr::null_mut(); 8];
                        let mut up = [std::ptr::null_mut(); 8];
                        for t in 0..nt {
                            gp[t] = unsafe { g.as_mut_ptr().add(t * n4) };
                            up[t] = unsafe { u.as_mut_ptr().add(t * n4) };
                        }
                        unsafe {
                            crate::neon::gemm_bf16w_rows(m.data.as_ptr(), rb, m.cols, r, r + n4, &fs[..nt], &gp[..nt]);
                            crate::neon::gemm_bf16w_rows(m.data.as_ptr(), rb, m.cols, fpr + r, fpr + r + n4, &fs[..nt], &up[..nt]);
                            for t in 0..nt {
                                let o = (*fp.get().add(job.dst + t)).add(r);
                                crate::vmath::situ_hot(g.as_ptr().add(t * n4), u.as_ptr().add(t * n4), job.gs, beta, lb, o, n4);
                            }
                        }
                        r += n4;
                    }
                }
                fmt => {
                    let rb = m.row_bytes();
                    let mut r = a0;
                    while r < a1 {
                        for k in 0..4 {
                            let grow = &m.data[(r + k) * rb..(r + k + 1) * rb];
                            let urow = &m.data[(fpr + r + k) * rb..(fpr + r + k + 1) * rb];
                            for t in 0..nt {
                                let gv = crate::kernels::dot_row(fmt, grow, &xa[job.tok[t]]);
                                let uv = crate::kernels::dot_row(fmt, urow, &xa[job.tok[t]]);
                                unsafe {
                                    *(*fp.get().add(job.dst + t)).add(r + k) = situ_act(gv, uv, job.gs, beta, lb);
                                }
                            }
                        }
                        r += 4;
                    }
                }
            }
            let len = a1 - a0;
            for t in 0..nt {
                unsafe {
                    let f = std::slice::from_raw_parts((*fp.get().add(job.dst + t)).add(a0), len);
                    let q = std::slice::from_raw_parts_mut((*qp.get().add(job.dst + t)).add(a0), len);
                    let d = std::slice::from_raw_parts_mut((*dp.get().add(job.dst + t)).add(a0 / 32), len / 32);
                    quantize_q8_0_into(f, q, d);
                }
            }
        }
    });
}

fn group_fmt(fmt: Fmt) -> bool {
    matches!(fmt, Fmt::Nv8 | Fmt::Q8x8)
}

/// Packed rows `[r0, r1)` for every token in `xs`. Ragged Nv8/Q8x8 ranges are dotted on an
/// aligned superset and copied back, so each stored row matches `gemm_range` on that row.
fn gemm_packed(w: &Mat, xs: &[Xq], y: &mut [f32], r0: usize, r1: usize) {
    let ylen = r1 - r0;
    if xs.is_empty() || ylen == 0 {
        return;
    }
    if !group_fmt(w.fmt) || (r0 % 8 == 0 && r1 % 8 == 0) {
        gemm::gemm_range(w, xs, y.as_mut_ptr(), ylen, r0, r1);
        return;
    }
    let a = r0 & !7;
    let b = (r1 + 7) & !7;
    let span = b - a;
    let nt = xs.len();
    let mut tmp = vec![0f32; nt * span];
    gemm::gemm_range(w, xs, tmp.as_mut_ptr(), span, a, b);
    for t in 0..nt {
        y[t * ylen..(t + 1) * ylen].copy_from_slice(&tmp[t * span + (r0 - a)..t * span + (r1 - a)]);
    }
}

/// Add expert downs into token-major rows `[r0, r1)` of tokens `[t0, t1)`.
/// Experts run in ascending id. The GEMM panel is the whole assignment batch (same tokens
/// as the unpipelined path); tokens outside the range are discarded.
fn acc_down_range(
    pool: &Pool,
    down: &[Mat],
    down_scale: Option<&[f32]>,
    acts: &[Xq],
    asg: &[(usize, usize, f32)],
    batches: &[(usize, usize)],
    acc: &mut [f32],
    d: usize,
    t0: usize,
    t1: usize,
    r0: usize,
    r1: usize,
) {
    let height = r1 - r0;
    if height == 0 || t0 >= t1 || batches.is_empty() {
        return;
    }
    let fmt = down[0].fmt;
    let n = pool.threads();
    let aligned = !group_fmt(fmt) || (r0 % 8 == 0 && height % 8 == 0);
    let split = n > 1 && height >= 16 && aligned;
    let align = if height % 8 == 0 { 8 } else { 1 };
    let ap = SendPtr(acc.as_mut_ptr());
    let go = |th: usize| {
        let (o0, o1) = if split {
            let (u0, u1) = Pool::range(height, n, th, align);
            (r0 + u0, r0 + u1)
        } else if th == 0 {
            (r0, r1)
        } else {
            return;
        };
        if o0 >= o1 {
            return;
        }
        let ylen = o1 - o0;
        // 4 matches every decode batch. A prefill group of 5..=8 widens the scratch.
        let cap = batches.iter().fold(4usize, |m, b| m.max(b.1));
        let mut y = vec![0f32; cap * ylen];
        for &(start, len) in batches {
            if len == 0 {
                continue;
            }
            let hit = (0..len).any(|t| {
                let tok = asg[start + t].1;
                tok >= t0 && tok < t1
            });
            if !hit {
                continue;
            }
            let e = asg[start].0;
            gemm_packed(&down[e], &acts[start..start + len], &mut y[..len * ylen], o0, o1);
            let ds = down_scale.map(|v| v[e]).unwrap_or(1.0);
            for t in 0..len {
                let (_, tok, w) = asg[start + t];
                if tok < t0 || tok >= t1 {
                    continue;
                }
                let out = unsafe { std::slice::from_raw_parts_mut(ap.get().add(tok * d + o0), ylen) };
                let ys = &y[t * ylen..(t + 1) * ylen];
                for i in 0..ylen {
                    out[i] += ys[i] * ds * w;
                }
            }
        }
    };
    if split {
        pool.run(go);
    } else {
        go(0);
    }
}

/// Attention projections of the next layer pass (empty after the last pass).
pub(crate) fn next_attn_mats(w: &Weights, il: usize) -> Vec<&Mat> {
    let c = &w.cfg;
    if il + 1 >= c.n_layer {
        return Vec::new();
    }
    let l = &w.layers[c.loop_layer(il + 1)];
    let mut m = vec![&l.wqgr, &l.wk, &l.wv, &l.wsink];
    if let Some(k) = l.k_conv_proj.as_ref() {
        m.push(k);
    }
    if let Some(v) = l.v_conv_proj.as_ref() {
        m.push(v);
    }
    m
}

impl Weights {
    /// Router and top-k for a batch: the activations (prepared for the router and the experts)
    /// and the (expert, token, weight) assignments sorted by (expert, token). Per token this is
    /// the reference routing: sigmoid probabilities, selection by probability plus bias with
    /// ties to the lower id, the top `n_expert_used` in that order, weights `p / sum * w_scale`
    /// with the sum taken in that order. Steps of several tokens prepare the activations and
    /// route the tokens on the pool (tokens are independent; the assignments are collected in
    /// token order, so the list and its sort are unchanged).
    pub(crate) fn route(&self, il: usize, l: &Layer, xs: &[Vec<f32>], pool: &Pool, dump: bool) -> (Vec<Xq>, Vec<(usize, usize, f32)>) {
        let c = &self.cfg;
        let nt = xs.len();
        let ne = c.n_expert;
        let k = c.n_expert_used;
        // Expert matrices of one layer share a format (one GGUF tensor per layer).
        let gfmt = l.gu[0].fmt;
        debug_assert!(l.gu.iter().all(|m| m.fmt == gfmt));
        let src = |_: usize, t: usize| -> *const [f32] { xs[t].as_slice() as *const [f32] };
        let mut xa = super::attention::prep_inputs(pool, nt, &src, &[vec![l.router.fmt, gfmt]]).pop().unwrap();
        let mut logits = vec![0f32; nt * ne];
        pmm(pool, &l.router, &mut xa, &mut logits);
        let mut top = vec![(0usize, 0f32); nt * k];
        let top_p = SendPtr(top.as_mut_ptr() as *mut f32);
        let one = |t: usize| {
            let lg = &logits[t * ne..(t + 1) * ne];
            let probs: Vec<f32> = lg.iter().map(|&v| sigmoid_of(v)).collect();
            let sel: Vec<f32> = match &l.probs_b {
                Some(b) => probs.iter().zip(b).map(|(p, b)| p + b).collect(),
                None => probs.clone(),
            };
            let mut idx: Vec<usize> = (0..ne).collect();
            idx.sort_by(|&a, &b| sel[b].partial_cmp(&sel[a]).unwrap().then(a.cmp(&b)));
            idx.truncate(k);
            let sum: f32 = idx.iter().map(|&e| probs[e]).sum::<f32>() + 1e-20;
            if dump {
                summary("ffn_moe_logits", il as isize, lg);
                summary("ffn_moe_probs", il as isize, &probs);
                eprintln!("DUMP ffn_moe_topk-{il} sum={} idx={:?}", idx.iter().sum::<usize>(), idx);
            }
            // SAFETY: token t writes only its own k entries.
            let dst = unsafe { std::slice::from_raw_parts_mut((top_p.get() as *mut (usize, f32)).add(t * k), k) };
            for (j, &e) in idx.iter().enumerate() {
                dst[j] = (e, probs[e] / sum * c.w_scale);
            }
        };
        // ~5-10 us of sigmoids and a 128-way sort per token: worth a dispatch from 4 tokens.
        if !dump && nt >= 4 && pool.threads() > 1 {
            super::ops::par_tok(pool, nt, &one);
        } else {
            for t in 0..nt {
                one(t);
            }
        }
        let mut asg: Vec<(usize, usize, f32)> = Vec::with_capacity(nt * k);
        for t in 0..nt {
            for &(e, wgt) in &top[t * k..(t + 1) * k] {
                asg.push((e, t, wgt));
            }
        }
        asg.sort_by_key(|a| (a.0, a.1));
        if crate::diag::on() {
            // Routing is replicated: every rank must pick the same experts and weights.
            for &(e, t, wgt) in &asg {
                crate::diag::fold_word(il, crate::diag::ROUTE, t, ((e as u64) << 32) | wgt.to_bits() as u64);
            }
        }
        (xa, asg)
    }

    /// MoE for a batch. Experts are grouped across tokens so each expert's weights are read once
    /// per batch. Every token accumulates its experts in ascending expert id (the same order at any
    /// batch size and thread count). The down projection's rows are produced in all-reduce owner
    /// order; peer chunks are sent as they finish. Returns the all-reduced output.
    pub(crate) fn moe_batch(&self, il: usize, l: &Layer, xs: &[Vec<f32>], s: &mut Session, comm: &mut dyn Comm) -> Vec<f32> {
        let c = &self.cfg;
        let nt = xs.len();
        let d = c.n_embd;
        let dump = s.dump && self.rank == 0 && nt == 1;
        let mut tk0 = std::time::Instant::now();
        // (expert, token, weight) assignments sorted by (expert, token)
        let (xa, asg) = self.route(il, l, xs, &s.pool, dump);
        tick(&mut s.prof, 8, &mut tk0);
        let fpr = c.n_ff / self.nranks;
        let na = asg.len();
        let batches = assignment_batches(&asg);
        let jobs: Vec<GuJob> = batches
            .iter()
            .map(|&(start, len)| {
                let e = asg[start].0;
                let mut tok = [0usize; 8];
                for t in 0..len {
                    tok[t] = asg[start + t].1;
                }
                GuJob { expert: e, tok, nt: len, gs: l.gu_scale.as_ref().map(|v| v[e]).unwrap_or(1.0), dst: start }
            })
            .collect();
        if s.acts.len() < na {
            s.acts.resize_with(na, Xq::new);
        }
        fuse_gu_region(&s.pool, &l.gu, &xa, &jobs, fpr, c.situ_beta, c.situ_lb, &mut s.acts[..na]);
        let (mut d_gu, mut d_situ) = (0f64, 0f64);
        if dump {
            let mut gu = vec![0f32; 2 * fpr];
            for (a, &(e, t, _)) in asg.iter().enumerate() {
                let gs = l.gu_scale.as_ref().map(|v| v[e]).unwrap_or(1.0);
                gemm::gemm_range(&l.gu[e], std::slice::from_ref(&xa[t]), gu.as_mut_ptr(), 2 * fpr, 0, 2 * fpr);
                for i in 0..fpr {
                    let g = gu[i] * gs;
                    let u = gu[fpr + i] * gs;
                    d_gu += (g + u) as f64;
                    d_situ += s.acts[a].f[i] as f64;
                }
            }
        }
        let mut acc = vec![0f32; nt * d];
        let acts = &s.acts[..na];
        let scale = l.down_scale.as_deref();
        let mut pipe = pipe_begin_send(&s.pool, comm, d, &mut acc, |pool, buf, t0, t1, r0, r1| {
            acc_down_range(pool, &l.down, scale, acts, &asg, &batches, buf, d, t0, t1, r0, r1);
        });
        if dump {
            eprintln!("DUMP ffn_moe_gate_up_scaled-{il} sum={d_gu:.6}\nDUMP ffn_moe_situ-{il} sum={d_situ:.6}");
            summary("ffn_moe_out", il as isize, &acc);
        }
        if crate::diag::recheck_this_call(crate::diag::RC_MOE) {
            // Diagnostic (QUILL_RECHECK): the same expert work again on fresh buffers, compared
            // bit for bit. `acc` holds the full local partial until pipe_finish.
            let mut acts2: Vec<Xq> = (0..na).map(|_| Xq::new()).collect();
            fuse_gu_region(&s.pool, &l.gu, &xa, &jobs, fpr, c.situ_beta, c.situ_lb, &mut acts2);
            let (mut bad, mut total, mut first) = (0usize, 0usize, None);
            for (a, b) in s.acts[..na].iter().zip(&acts2) {
                let (k, f) = crate::diag::diff_bits(&a.f, &b.f);
                let qd = a.q8s.iter().zip(&b.q8s).filter(|(x, y)| x != y).count();
                let (kd, fd) = crate::diag::diff_bits(&a.q8d, &b.q8d);
                if first.is_none() {
                    first = f.or(fd);
                }
                bad += k + qd + kd;
                total += a.f.len() + a.q8s.len() + a.q8d.len();
            }
            crate::diag::recheck_result(self.rank, il, nt, "gu", bad, total, first);
            let mut acc2 = vec![0f32; nt * d];
            let nr = comm.size().max(1);
            for ch in 0..nr {
                let (r0, r1) = crate::comm::chunk_bounds(d, nr, ch);
                acc_down_range(&s.pool, &l.down, scale, acts, &asg, &batches, &mut acc2, d, 0, nt, r0, r1);
            }
            let (bad, first) = crate::diag::diff_bits(&acc, &acc2);
            crate::diag::recheck_result(self.rank, il, nt, "down", bad, acc.len(), first);
        }
        tick(&mut s.prof, 9, &mut tk0);
        // After the MoE all-reduce the next layer pass's attention projections are known.
        let mats = next_attn_mats(self, il);
        pipe_finish(comm, &s.pool, &mats, &mut acc, &mut pipe, &mut s.prof, 10);
        acc
    }

    /// MoE partial for these tokens, no all-reduce. Each token still sums experts in
    /// ascending id, so a later rank-order reduce matches [`moe_batch`].
    pub(crate) fn moe_local(&self, il: usize, l: &Layer, xs: &[Vec<f32>], s: &mut Session) -> Vec<f32> {
        let c = &self.cfg;
        let nt = xs.len();
        let d = c.n_embd;
        let dump = s.dump && self.rank == 0 && nt == 1;
        let mut tk0 = std::time::Instant::now();
        let (xa, asg) = self.route(il, l, xs, &s.pool, dump);
        tick(&mut s.prof, 8, &mut tk0);
        if asg.is_empty() {
            return vec![0f32; nt * d];
        }
        let fpr = c.n_ff / self.nranks;
        let ex = Experts {
            gu: &l.gu,
            down: &l.down,
            gu_scale: l.gu_scale.as_deref(),
            down_scale: l.down_scale.as_deref(),
            fpr,
            beta: c.situ_beta,
            lb: c.situ_lb,
        };
        moe_stats_record(&asg, nt);
        let acc = if prefill_ws() { experts_ws(&s.pool, &ex, &xa, &asg, &mut s.acts, nt, d) } else { experts_capped(&s.pool, &ex, &xa, &asg, &mut s.acts, nt, d) };
        if crate::diag::recheck_this_call(crate::diag::RC_MOE) {
            // Diagnostic (QUILL_RECHECK): the whole expert partial again, compared bit for bit.
            let mut acts2 = Vec::new();
            let acc2 = if prefill_ws() { experts_ws(&s.pool, &ex, &xa, &asg, &mut acts2, nt, d) } else { experts_capped(&s.pool, &ex, &xa, &asg, &mut acts2, nt, d) };
            let (bad, first) = crate::diag::diff_bits(&acc, &acc2);
            crate::diag::recheck_result(self.rank, il, nt, "local", bad, acc.len(), first);
        }
        tick(&mut s.prof, 9, &mut tk0);
        acc
    }
}

/// Routing statistics of prefill MoE calls, collected only when QUILL_MOE_STATS is set.
static MOE_STATS: std::sync::Mutex<Option<(u64, u64, u64, u64, [u64; 33])>> = std::sync::Mutex::new(None);

fn moe_stats_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("QUILL_MOE_STATS").is_some())
}

fn moe_stats_record(asg: &[(usize, usize, f32)], nt: usize) {
    if !moe_stats_on() {
        return;
    }
    let runs = expert_runs(asg);
    let mut g = MOE_STATS.lock().unwrap();
    let st = g.get_or_insert((0, 0, 0, 0, [0; 33]));
    st.0 += 1;
    st.1 += nt as u64;
    st.2 += runs.len() as u64;
    st.3 += asg.len() as u64;
    for r in &runs {
        st.4[r.2.min(32)] += 1;
    }
}

/// One summary line of the recorded routing statistics (None when collection is off).
pub(crate) fn moe_stats_report() -> Option<String> {
    let g = MOE_STATS.lock().unwrap();
    let (calls, toks, runs, na, h) = (*g)?;
    let hist: Vec<String> = (1..33).filter(|&i| h[i] > 0).map(|i| format!("{i}:{}", h[i])).collect();
    Some(format!(
        "moe-stats: calls={calls} tokens/call={:.1} active/call={:.1} tokens/expert={:.2} runlen-hist {}",
        toks as f64 / calls as f64,
        runs as f64 / calls as f64,
        na as f64 / runs as f64,
        hist.join(" ")
    ))
}

static WS_ROTATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

/// Rotate the gate/up expert order per thread (default on; QUILL_WS_ROTATE=0 disables).
fn ws_rotate() -> bool {
    use std::sync::atomic::Ordering;
    let v = WS_ROTATE.load(Ordering::Relaxed);
    if v != 2 {
        return v == 1;
    }
    let on = std::env::var("QUILL_WS_ROTATE").map(|v| v != "0").unwrap_or(true);
    WS_ROTATE.store(on as u8, Ordering::Relaxed);
    on
}

/// Test hook: force the rotation on or off.
#[cfg(test)]
fn set_ws_rotate(on: bool) {
    WS_ROTATE.store(on as u8, std::sync::atomic::Ordering::Relaxed);
}

/// Prefill expert path selector (QUILL_PREFILL_WS=0 restores the capped path).
fn prefill_ws() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("QUILL_PREFILL_WS").map(|v| v != "0").unwrap_or(true))
}

/// One layer's expert weights and SiTU constants, as the prefill expert paths and the
/// `quill bench --moe` harness see them.
pub(crate) struct Experts<'a> {
    pub gu: &'a [Mat],
    pub down: &'a [Mat],
    pub gu_scale: Option<&'a [f32]>,
    pub down_scale: Option<&'a [f32]>,
    pub fpr: usize,
    pub beta: f32,
    pub lb: f32,
}

/// Prefill expert GEMMs as on main: assignment groups of at most 8 tokens (Nv8 and Q8_0),
/// fused gate/up + SiTU + Q8_0 per group, then the down projection per group. `xa` is
/// already prepared for the gate/up format. Returns token-major partial sums.
fn experts_capped(pool: &Pool, ex: &Experts, xa: &[Xq], asg: &[(usize, usize, f32)], acts: &mut Vec<Xq>, nt: usize, d: usize) -> Vec<f32> {
    let na = asg.len();
    // nt > 1 only (decode uses moe_batch). Nv8 and Q8_0 keep a decoded panel across 8 tokens.
    let cap = match ex.gu[asg[0].0].fmt {
        Fmt::Nv8 | Fmt::Q8_0 => 8,
        _ => 4,
    };
    let batches = assignment_batches_capped(asg, cap);
    let jobs: Vec<GuJob> = batches
        .iter()
        .map(|&(start, len)| {
            let e = asg[start].0;
            let mut tok = [0usize; 8];
            for t in 0..len {
                tok[t] = asg[start + t].1;
            }
            GuJob { expert: e, tok, nt: len, gs: ex.gu_scale.map(|v| v[e]).unwrap_or(1.0), dst: start }
        })
        .collect();
    if acts.len() < na {
        acts.resize_with(na, Xq::new);
    }
    fuse_gu_region(pool, ex.gu, xa, &jobs, ex.fpr, ex.beta, ex.lb, &mut acts[..na]);
    let mut acc = vec![0f32; nt * d];
    acc_down_range(pool, ex.down, ex.down_scale, &acts[..na], asg, &batches, &mut acc, d, 0, nt, 0, d);
    acc
}

/// Each expert's whole assignment range (asg is sorted by (expert, token)): (expert, start, len).
fn expert_runs(asg: &[(usize, usize, f32)]) -> Vec<(usize, usize, usize)> {
    assignment_batches_capped(asg, usize::MAX).into_iter().map(|(start, len)| (asg[start].0, start, len)).collect()
}

/// True when the weight-stationary path can run this call: every routed expert is Nv8 for
/// both gate/up and down, and the shapes split into whole 8-row groups and 32-value blocks.
fn ws_eligible(ex: &Experts, runs: &[(usize, usize, usize)], d: usize) -> bool {
    cfg!(target_arch = "aarch64")
        && ex.fpr % 32 == 0
        && d % 8 == 0
        && runs.iter().all(|&(e, _, _)| {
            let (g, w) = (&ex.gu[e], &ex.down[e]);
            g.fmt == Fmt::Nv8 && w.fmt == Fmt::Nv8 && g.rows == 2 * ex.fpr && g.cols % 32 == 0 && w.rows == d && w.cols == ex.fpr
        })
}

/// Split `n` tokens into near-equal panels of at most 8 (the widest prefill kernel).
fn panels8(n: usize) -> impl Iterator<Item = (usize, usize)> {
    let np = (n + 7) / 8;
    (0..np).map(move |i| {
        let a = i * n / np;
        let b = (i + 1) * n / np;
        (a, b - a)
    })
}

/// Prefill expert GEMMs, weight-stationary. Bit for bit the result of [`experts_capped`]:
///   * every expert's weights are walked ONCE per call, whatever its token count (no
///     assignment cap); its tokens are applied in near-equal panels of <= 8 while each
///     8-row group is hot in L1;
///   * the kernels are the prefill twins of the decode kernels (`nv8_gate_up_situ_chain`,
///     `gemm_nv8_groups_chain`): same decode, same float operations per (row, token), the
///     lane-indexed integer dots chained into one accumulator (an exact integer sum);
///   * gate/up threads own disjoint 32-aligned intermediate ranges (as `fuse_gu_region`, so
///     each thread quantizes whole Q8_0 blocks) and start at different experts, so a light,
///     memory-bound expert on one thread overlaps a heavy, compute-bound one on another;
///   * down threads own disjoint 8-aligned output rows and walk experts in ascending id, so
///     each output element sums its experts in the reference order with the reference
///     expression (`out += y * scale * w`).
/// Falls back to [`experts_capped`] when [`ws_eligible`] is false (the Q8_0 experts of the
/// last layers, other architectures).
fn experts_ws(pool: &Pool, ex: &Experts, xa: &[Xq], asg: &[(usize, usize, f32)], acts: &mut Vec<Xq>, nt: usize, d: usize) -> Vec<f32> {
    let runs = expert_runs(asg);
    if !ws_eligible(ex, &runs, d) {
        return experts_capped(pool, ex, xa, asg, acts, nt, d);
    }
    #[cfg(target_arch = "aarch64")]
    {
        experts_ws_nv8(pool, ex, xa, asg, &runs, acts, nt, d)
    }
    #[cfg(not(target_arch = "aarch64"))]
    unreachable!()
}

#[cfg(target_arch = "aarch64")]
fn experts_ws_nv8(pool: &Pool, ex: &Experts, xa: &[Xq], asg: &[(usize, usize, f32)], runs: &[(usize, usize, usize)], acts: &mut Vec<Xq>, nt: usize, d: usize) -> Vec<f32> {
    use crate::neon::{gemm_nv8_groups_chain, nv8_gate_up_situ_chain};
    use crate::repack::nv8_group_bytes;
    let na = asg.len();
    let fpr = ex.fpr;
    if acts.len() < na {
        acts.resize_with(na, Xq::new);
    }
    for a in acts[..na].iter_mut() {
        a.alloc_q8(fpr);
    }
    let n = pool.threads();
    let (beta, lb) = (ex.beta, ex.lb);
    let rotate = ws_rotate();
    // Gate/up + SiTU + Q8_0. The activation of assignment a lives in acts[a].
    {
        let mut fp: Vec<*mut f32> = acts[..na].iter_mut().map(|a| a.f.as_mut_ptr()).collect();
        let mut qp: Vec<*mut i8> = acts[..na].iter_mut().map(|a| a.q8s.as_mut_ptr()).collect();
        let mut dp: Vec<*mut f32> = acts[..na].iter_mut().map(|a| a.q8d.as_mut_ptr()).collect();
        let fp = Raw(fp.as_mut_ptr());
        let qp = Raw(qp.as_mut_ptr());
        let dp = Raw(dp.as_mut_ptr());
        pool.run(move |th| {
            let (a0, a1) = Pool::range(fpr, n, th, 32);
            if a0 >= a1 {
                return;
            }
            let cols = ex.gu[runs[0].0].cols;
            let gb = nv8_group_bytes(cols);
            let rot = if rotate { th * runs.len() / n } else { 0 };
            for ri in 0..runs.len() {
                let (e, start, len) = runs[(ri + rot) % runs.len()];
                let m = &ex.gu[e];
                let gs = ex.gu_scale.map(|v| v[e]).unwrap_or(1.0);
                let mut r = a0;
                while r < a1 {
                    let gate = unsafe { m.data.as_ptr().add((r / 8) * gb) };
                    let up = unsafe { m.data.as_ptr().add(((fpr + r) / 8) * gb) };
                    for (p0, k) in panels8(len) {
                        let mut qs = [std::ptr::null(); 8];
                        let mut ds = [std::ptr::null(); 8];
                        let mut dst = [std::ptr::null_mut(); 8];
                        for i in 0..k {
                            let x = &xa[asg[start + p0 + i].1];
                            qs[i] = x.q8s.as_ptr();
                            ds[i] = x.q8d.as_ptr();
                            dst[i] = unsafe { (*fp.get().add(start + p0 + i)).add(r) };
                        }
                        unsafe { nv8_gate_up_situ_chain(gate, up, cols, &qs[..k], &ds[..k], gs, beta, lb, &dst[..k]) };
                    }
                    r += 8;
                }
                let span = a1 - a0;
                for t in 0..len {
                    unsafe {
                        let a = start + t;
                        let f = std::slice::from_raw_parts((*fp.get().add(a)).add(a0), span);
                        let q = std::slice::from_raw_parts_mut((*qp.get().add(a)).add(a0), span);
                        let dd = std::slice::from_raw_parts_mut((*dp.get().add(a)).add(a0 / 32), span / 32);
                        quantize_q8_0_into(f, q, dd);
                    }
                }
            }
        });
    }
    // Down projection: thread th owns output rows [o0, o1) of every token, experts ascending.
    let mut acc = vec![0f32; nt * d];
    {
        let ap = SendPtr(acc.as_mut_ptr());
        let acts = &acts[..na];
        pool.run(move |th| {
            let (o0, o1) = Pool::range(d, n, th, 8);
            if o0 >= o1 {
                return;
            }
            let cols = ex.down[runs[0].0].cols;
            let gb = nv8_group_bytes(cols);
            // Row blocks of 8 groups (64 rows) keep each panel's outputs small and hot.
            const BG: usize = 8;
            let (g0, g1) = (o0 / 8, o1 / 8);
            let mut y = vec![0f32; 8 * BG * 8];
            for &(e, start, len) in runs {
                let m = &ex.down[e];
                let dsc = ex.down_scale.map(|v| v[e]).unwrap_or(1.0);
                let mut g = g0;
                while g < g1 {
                    let ge = (g + BG).min(g1);
                    let h = (ge - g) * 8;
                    for (p0, k) in panels8(len) {
                        let mut qs = [std::ptr::null(); 8];
                        let mut ds = [std::ptr::null(); 8];
                        let mut out = [std::ptr::null_mut(); 8];
                        for i in 0..k {
                            let x = &acts[start + p0 + i];
                            qs[i] = x.q8s.as_ptr();
                            ds[i] = x.q8d.as_ptr();
                            out[i] = unsafe { y.as_mut_ptr().add(i * h) };
                        }
                        unsafe { gemm_nv8_groups_chain(m.data.as_ptr(), cols, gb, g, ge, &qs[..k], &ds[..k], &out[..k]) };
                        for i in 0..k {
                            let (_, tok, w) = asg[start + p0 + i];
                            let o = unsafe { std::slice::from_raw_parts_mut(ap.get().add(tok * d + g * 8), h) };
                            let ys = &y[i * h..(i + 1) * h];
                            for j in 0..h {
                                // Same expression as acc_down_range: out += y * scale * w.
                                o[j] += ys[j] * dsc * w;
                            }
                        }
                    }
                    g = ge;
                }
            }
        });
    }
    acc
}

/// `quill bench --moe`: the expert GEMMs of one prefill MoE call (everything that the
/// `moe-experts` profile phase times except the activation prepare) on random experts of
/// the real per-rank shapes: gate/up 576x2304, down 2304x288, Nv8 or Q8_0. Routing is a
/// fixed pseudo-random top-k per token. `hot > 0` routes every token to experts
/// `0..hot` only, so the weights stay in cache and the run measures compute.
pub(crate) fn bench_moe(threads: usize, tokens: usize, experts: usize, topk: usize, hot: usize, iters: usize, q8: bool, path: &str, zipf: f64, alias: bool) -> anyhow::Result<()> {
    let d = 2304usize;
    let fpr = 288usize;
    let mut seed = 0x9E3779B97F4A7C15u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mk = |rows: usize, cols: usize, rnd: &mut dyn FnMut() -> u64| -> anyhow::Result<Mat> {
        if q8 {
            let rb = Fmt::Q8_0.row_bytes(cols);
            let mut data = vec![0u8; rows * rb];
            for r in 0..rows {
                for b in 0..cols / 32 {
                    let o = r * rb + b * 34;
                    let sc = half::f16::from_f32(0.002 + (rnd() % 64) as f32 * 1e-4).to_bits().to_le_bytes();
                    data[o] = sc[0];
                    data[o + 1] = sc[1];
                    for j in 0..32 {
                        data[o + 2 + j] = rnd() as u8;
                    }
                }
            }
            Ok(Mat { fmt: Fmt::Q8_0, rows, cols, data })
        } else {
            let rb = Fmt::Nv16.row_bytes(cols);
            let mut data = vec![0u8; rows * rb];
            for r in 0..rows {
                for s in 0..cols / 16 {
                    let o = r * rb + s * 9;
                    // ue4m3 scale bytes in a realistic range (no inf/NaN products).
                    data[o] = 0x28 + (rnd() % 16) as u8;
                    for j in 1..9 {
                        data[o + j] = rnd() as u8;
                    }
                }
            }
            crate::repack::to_nv8(&Mat { fmt: Fmt::Nv16, rows, cols, data }, None)
        }
    };
    let ne = if hot > 0 { hot.max(topk) } else { experts };
    let mut gu = Vec::with_capacity(ne);
    let mut down = Vec::with_capacity(ne);
    if alias {
        // Every expert id shares ONE weight buffer (cache-resident per thread slice), so the
        // run measures compute with the same routing. The aliases are forgotten, never freed.
        let g0 = mk(2 * fpr, d, &mut rnd)?;
        let d0 = mk(d, fpr, &mut rnd)?;
        for _ in 0..ne {
            let gv = unsafe { Vec::from_raw_parts(g0.data.as_ptr() as *mut u8, g0.data.len(), g0.data.capacity()) };
            let dv = unsafe { Vec::from_raw_parts(d0.data.as_ptr() as *mut u8, d0.data.len(), d0.data.capacity()) };
            gu.push(Mat { fmt: g0.fmt, rows: g0.rows, cols: g0.cols, data: gv });
            down.push(Mat { fmt: d0.fmt, rows: d0.rows, cols: d0.cols, data: dv });
        }
        std::mem::forget(g0);
        std::mem::forget(d0);
    } else {
        for _ in 0..ne {
            gu.push(mk(2 * fpr, d, &mut rnd)?);
            down.push(mk(d, fpr, &mut rnd)?);
        }
    }
    let gs: Vec<f32> = (0..ne).map(|e| 0.75 + (e % 7) as f32 * 0.05).collect();
    let dsc: Vec<f32> = (0..ne).map(|e| 0.5 + (e % 5) as f32 * 0.1).collect();
    let mut xa: Vec<Xq> = (0..tokens)
        .map(|_| {
            let v: Vec<f32> = (0..d).map(|_| (rnd() % 20001) as f32 / 10000.0 - 1.0).collect();
            let mut x = Xq::new();
            x.set(&v);
            x
        })
        .collect();
    for x in xa.iter_mut() {
        x.prepare(gu[0].fmt);
    }
    let mut asg: Vec<(usize, usize, f32)> = Vec::with_capacity(tokens * topk);
    // Expert popularity: uniform, or Zipf(s) over a fixed shuffle of the ids (real routing is
    // skewed: ~55 of 128 experts active for a 30-token micro-batch, 4.4 tokens each).
    let mut perm: Vec<usize> = (0..ne).collect();
    for i in (1..ne).rev() {
        let j = (rnd() % (i as u64 + 1)) as usize;
        perm.swap(i, j);
    }
    let pw: Vec<f64> = (0..ne).map(|e| if zipf > 0.0 { 1.0 / ((perm[e] + 1) as f64).powf(zipf) } else { 1.0 }).collect();
    for t in 0..tokens {
        let mut pick: Vec<usize> = Vec::with_capacity(topk);
        while pick.len() < topk {
            let tot: f64 = (0..ne).filter(|e| !pick.contains(e)).map(|e| pw[e]).sum();
            let mut u = (rnd() % 1_000_000_007) as f64 / 1_000_000_007.0 * tot;
            let mut e = 0;
            loop {
                if !pick.contains(&e) {
                    if u < pw[e] {
                        break;
                    }
                    u -= pw[e];
                }
                e += 1;
                if e == ne {
                    e = (0..ne).rev().find(|x| !pick.contains(x)).unwrap();
                    break;
                }
            }
            pick.push(e);
        }
        for (k, &e) in pick.iter().enumerate() {
            asg.push((e, t, 0.05 + k as f32 * 0.02));
        }
    }
    asg.sort_by_key(|a| (a.0, a.1));
    let active = {
        let mut v: Vec<usize> = asg.iter().map(|a| a.0).collect();
        v.dedup();
        v.len()
    };
    let ex = Experts { gu: &gu, down: &down, gu_scale: Some(&gs), down_scale: Some(&dsc), fpr, beta: 1.25, lb: 0.75 };
    let pool = Pool::new(threads, None);
    let mut acts: Vec<Xq> = Vec::new();
    let run = |which: &str, acts: &mut Vec<Xq>| -> Vec<f32> {
        match which {
            "old" => experts_capped(&pool, &ex, &xa, &asg, acts, tokens, d),
            "new" => experts_ws(&pool, &ex, &xa, &asg, acts, tokens, d),
            other => panic!("bench --moe path {other}"),
        }
    };
    let paths: Vec<&str> = if path == "both" { vec!["old", "new"] } else { path.split(',').collect() };
    let mut first: Option<Vec<f32>> = None;
    for p in paths {
        let out = run(p, &mut acts);
        let same = match &first {
            None => {
                first = Some(out.clone());
                "ref".to_string()
            }
            Some(r) => {
                let bad = r.iter().zip(&out).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                if bad == 0 { "bit-identical".to_string() } else { format!("MISMATCH {bad}/{}", r.len()) }
            }
        };
        let t0 = std::time::Instant::now();
        let mut sink = 0f32;
        for _ in 0..iters {
            let o = run(p, &mut acts);
            sink += o[0];
        }
        std::hint::black_box(sink);
        let dt = t0.elapsed().as_secs_f64() / iters as f64;
        let macs = asg.len() as f64 * (2 * fpr * d + d * fpr) as f64;
        println!(
            "moe {}{}{} path={p} tokens={tokens} experts={ne} active={active} tpe={:.2} threads={threads}: {:.3} ms/call, {:.1} us/expert, {:.2} ms/token@48, {:.1} GMAC/s [{same}]",
            if q8 { "q8_0" } else { "nv8" },
            if zipf > 0.0 { format!(" zipf={zipf}") } else { String::new() },
            if alias { " alias" } else { "" },
            asg.len() as f64 / active as f64,
            dt * 1e3,
            dt * 1e6 / active as f64,
            dt * 1e3 * 48.0 / tokens as f64,
            macs / dt / 1e9
        );
    }
    if alias {
        for m in gu.into_iter().chain(down.into_iter()) {
            std::mem::forget(m);
        }
    }
    Ok(())
}


fn sigmoid_of(x: f32) -> f32 {
    crate::kernels::sigmoid(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::situ_act;
    use crate::mat::{Fmt, Mat};
    use crate::model::attention::{pipe_begin_send, pipe_finish};
    use crate::repack::to_nv8;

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

    fn xq(cols: usize, rng: &mut Rng, fmt: Fmt) -> Xq {
        let v: Vec<f32> = (0..cols).map(|_| rng.f()).collect();
        let mut x = Xq::new();
        x.set(&v);
        x.prepare(fmt);
        x
    }

    fn unfused(gu: &Mat, xs: &[Xq], fpr: usize, gs: f32, beta: f32, lb: f32) -> Vec<Xq> {
        xs.iter()
            .map(|x| {
                let mut g = vec![0f32; gu.rows];
                gemm::gemm_range(gu, std::slice::from_ref(x), g.as_mut_ptr(), gu.rows, 0, gu.rows);
                let mut act = vec![0f32; fpr];
                for i in 0..fpr {
                    act[i] = situ_act(g[i], g[fpr + i], gs, beta, lb);
                }
                let mut q = Xq::new();
                q.set(&act);
                q.prepare(Fmt::Q8_0);
                q
            })
            .collect()
    }

    fn fused(gu: &Mat, xs: &[Xq], threads: usize) -> Vec<Xq> {
        let fpr = gu.rows / 2;
        let pool = Pool::new(threads, None);
        let mut jobs = Vec::new();
        let mut i = 0;
        while i < xs.len() {
            let n = (xs.len() - i).min(8);
            let mut tok = [0usize; 8];
            for t in 0..n {
                tok[t] = i + t;
            }
            jobs.push(GuJob { expert: 0, tok, nt: n, gs: 0.5, dst: i });
            i += n;
        }
        let mut acts = vec![Xq::new(); xs.len()];
        let gus = std::slice::from_ref(gu);
        fuse_gu_region(&pool, gus, xs, &jobs, fpr, 1.25, 0.75, &mut acts);
        acts
    }

    fn check(gu: &Mat, nt: usize, rng: &mut Rng) {
        let xs: Vec<Xq> = (0..nt).map(|_| xq(gu.cols, rng, gu.fmt)).collect();
        let want = unfused(gu, &xs, gu.rows / 2, 0.5, 1.25, 0.75);
        for threads in [1usize, 3] {
            let got = fused(gu, &xs, threads);
            for t in 0..nt {
                for i in 0..gu.rows / 2 {
                    assert_eq!(got[t].f[i].to_bits(), want[t].f[i].to_bits(), "{:?} th {threads} tok {t} act {i}", gu.fmt);
                }
                assert_eq!(got[t].q8s, want[t].q8s, "{:?} th {threads} tok {t} q8", gu.fmt);
                for b in 0..got[t].q8d.len() {
                    assert_eq!(got[t].q8d[b].to_bits(), want[t].q8d[b].to_bits(), "scale {b}");
                }
            }
        }
    }

    fn nv8_gu(rows: usize, cols: usize, rng: &mut Rng) -> Mat {
        let rb = Fmt::Nv16.row_bytes(cols);
        let mut data = vec![0u8; rows * rb];
        for b in data.iter_mut() {
            *b = rng.next() as u8;
        }
        to_nv8(&Mat { fmt: Fmt::Nv16, rows, cols, data }, None).unwrap()
    }

    fn q8_gu(rows: usize, cols: usize, rng: &mut Rng) -> Mat {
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

    #[test]
    fn batches_of_four() {
        let asg = vec![(0, 1, 0.1), (0, 2, 0.2), (0, 3, 0.3), (0, 4, 0.4), (0, 5, 0.5), (2, 0, 0.6)];
        assert_eq!(assignment_batches(&asg), vec![(0, 4), (4, 1), (5, 1)]);
    }

    #[test]
    fn fused_moe_gu_matches_unfused() {
        let mut rng = Rng(0xA11CE);
        check(&nv8_gu(64, 64, &mut rng), 5, &mut rng);
        check(&q8_gu(64, 64, &mut rng), 4, &mut rng);
        check(&q8_gu(64, 96, &mut rng), 1, &mut rng);
    }

    fn f32_down(rows: usize, cols: usize, rng: &mut Rng) -> Mat {
        let mut data = vec![0u8; rows * cols * 4];
        for i in 0..rows * cols {
            data[i * 4..i * 4 + 4].copy_from_slice(&rng.f().to_le_bytes());
        }
        Mat { fmt: Fmt::F32, rows, cols, data }
    }

    fn down_ref(down: &[Mat], scale: &[f32], acts: &[Xq], asg: &[(usize, usize, f32)], d: usize) -> Vec<f32> {
        let nt = asg.iter().map(|a| a.1).max().unwrap() + 1;
        let batches = assignment_batches(asg);
        let mut acc = vec![0f32; nt * d];
        let mut y = vec![0f32; 4 * d];
        for &(start, len) in &batches {
            let e = asg[start].0;
            gemm_packed(&down[e], &acts[start..start + len], &mut y[..len * d], 0, d);
            for t in 0..len {
                let (_, tok, w) = asg[start + t];
                for i in 0..d {
                    acc[tok * d + i] += y[t * d + i] * scale[e] * w;
                }
            }
        }
        acc
    }

    fn down_pipe(
        down: &[Mat],
        scale: &[f32],
        acts: &[Xq],
        asg: &[(usize, usize, f32)],
        d: usize,
        nt: usize,
        comm: &mut dyn crate::comm::Comm,
        threads: usize,
    ) -> Vec<f32> {
        let pool = Pool::new(threads, None);
        let mut acc = vec![0f32; nt * d];
        let mut prof = [0u64; 12];
        let batches = assignment_batches(asg);
        let mut pipe = pipe_begin_send(&pool, comm, d, &mut acc, |pool, buf, t0, t1, r0, r1| {
            acc_down_range(pool, down, Some(scale), acts, asg, &batches, buf, d, t0, t1, r0, r1);
        });
        pipe_finish(comm, &pool, &[], &mut acc, &mut pipe, &mut prof, 10);
        acc
    }

    fn check_down(ranks: usize, d: usize, cols: usize, nt: usize, threads: usize, nv: bool, rng: &mut Rng) {
        let nexp = 3;
        let scale: Vec<f32> = (0..nexp).map(|e| 0.25 + e as f32 * 0.1).collect();
        let mut asg = Vec::new();
        for t in 0..nt {
            asg.push((t % nexp, t, 0.2 + t as f32 * 0.05));
            if nt > 1 {
                asg.push(((t + 1) % nexp, t, 0.15));
            }
        }
        asg.sort_by_key(|a| (a.0, a.1));
        let fmt = if nv { Fmt::Nv8 } else { Fmt::F32 };
        let acts: Vec<Xq> = (0..asg.len()).map(|_| xq(cols, rng, fmt)).collect();
        let downs: Vec<Vec<Mat>> = (0..ranks)
            .map(|_| {
                (0..nexp)
                    .map(|_| if nv { nv8_gu(d, cols, rng) } else { f32_down(d, cols, rng) })
                    .collect()
            })
            .collect();
        let mut sum = vec![0f32; nt * d];
        for r in 0..ranks {
            let part = down_ref(&downs[r], &scale, &acts, &asg, d);
            for (s, p) in sum.iter_mut().zip(&part) {
                *s += *p;
            }
        }
        let got = std::sync::Arc::new(std::sync::Mutex::new(vec![None; ranks]));
        let comms = crate::comm::ThreadComm::group(ranks);
        std::thread::scope(|scope| {
            for (rank, mut comm) in comms.into_iter().enumerate() {
                let got = got.clone();
                let down = downs[rank].clone();
                let acts = acts.clone();
                let asg = asg.clone();
                let scale = scale.clone();
                let sum = sum.clone();
                scope.spawn(move || {
                    let out = down_pipe(&down, &scale, &acts, &asg, d, nt, &mut comm, threads);
                    for (i, (g, e)) in out.iter().zip(sum.iter()).enumerate() {
                        assert_eq!(g.to_bits(), e.to_bits(), "down r{rank} th {threads} [{i}]");
                    }
                    got.lock().unwrap()[rank] = Some(());
                });
            }
        });
        assert!(got.lock().unwrap().iter().all(|g| g.is_some()));
    }

    /// Weight-stationary prefill path vs the capped path: same bits for skewed routing
    /// (runs of 1, 2, 7, 8, 9, 17 and 40 tokens), any thread count, with and without rotation.
    #[test]
    fn prefill_ws_matches_capped() {
        let mut rng = Rng(0x5EED);
        let (d, fpr, ne) = (64usize, 64usize, 7usize);
        let gu: Vec<Mat> = (0..ne).map(|_| nv8_gu(2 * fpr, d, &mut rng)).collect();
        let down: Vec<Mat> = (0..ne).map(|_| nv8_gu(d, fpr, &mut rng)).collect();
        let gs: Vec<f32> = (0..ne).map(|e| 0.5 + e as f32 * 0.03).collect();
        let dsc: Vec<f32> = (0..ne).map(|e| 0.7 + e as f32 * 0.02).collect();
        let nt = 40;
        let xa: Vec<Xq> = (0..nt).map(|_| xq(d, &mut rng, Fmt::Nv8)).collect();
        let lens = [1usize, 2, 7, 8, 9, 17, 40];
        let mut asg = Vec::new();
        for (e, &n) in lens.iter().enumerate() {
            for k in 0..n {
                let t = (k * 7 + e * 3) % nt;
                if !asg.iter().any(|a: &(usize, usize, f32)| a.0 == e && a.1 == t) {
                    asg.push((e, t, 0.01 + (k % 5) as f32 * 0.07));
                }
            }
        }
        asg.sort_by_key(|a| (a.0, a.1));
        let ex = Experts { gu: &gu, down: &down, gu_scale: Some(&gs), down_scale: Some(&dsc), fpr, beta: 1.25, lb: 0.75 };
        let want = {
            let pool = Pool::new(1, None);
            let mut acts = Vec::new();
            experts_capped(&pool, &ex, &xa, &asg, &mut acts, nt, d)
        };
        for threads in [1usize, 2, 3] {
            for rotate in [false, true] {
                set_ws_rotate(rotate);
                let pool = Pool::new(threads, None);
                let mut acts = Vec::new();
                let got = experts_ws(&pool, &ex, &xa, &asg, &mut acts, nt, d);
                for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                    assert_eq!(g.to_bits(), w.to_bits(), "th {threads} rotate {rotate} [{i}]");
                }
            }
        }
        set_ws_rotate(true);
    }

    #[test]
    fn pipelined_down_matches_expert_order() {
        let mut rng = Rng(0xD0A4);
        check_down(1, 32, 16, 1, 1, false, &mut rng);
        check_down(4, 32, 16, 1, 3, false, &mut rng);
        check_down(4, 32, 16, 7, 3, false, &mut rng);
        check_down(4, 30, 16, 5, 2, false, &mut rng);
        check_down(2, 64, 32, 4, 3, false, &mut rng);
        check_down(4, 64, 32, 1, 3, true, &mut rng);
        check_down(4, 40, 32, 3, 3, true, &mut rng);
    }
}
