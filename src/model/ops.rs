use crate::gemm;
use crate::kernels::{rms_norm, Xq};
use crate::mat::{Fmt, Mat};
use crate::pool::{Pool, SendPtr};

/// Row-parallel matrix-vector product. T=1 of the multi-token GEMM.
/// The head uses [`pmm_prefix`] so it can stop at the unpadded rows.
#[allow(dead_code)]
pub(crate) fn pmv(pool: &Pool, w: &Mat, x: &mut Xq, out: &mut [f32]) {
    assert_eq!(w.cols, x.len(), "matvec: {}x{} matrix vs {}-vector", w.rows, w.cols, x.len());
    x.prepare(w.fmt);
    let rows = w.rows;
    let n = pool.threads();
    let xr: &Xq = x;
    if n == 1 || rows < 64 {
        gemm::gemm_range(w, std::slice::from_ref(xr), out.as_mut_ptr(), rows, 0, rows);
        return;
    }
    let op = SendPtr(out.as_mut_ptr());
    pool.run(|t| {
        let (r0, r1) = Pool::range(rows, n, t, 8);
        if r0 < r1 {
            gemm::gemm_range(w, std::slice::from_ref(xr), unsafe { op.get().add(r0) }, rows, r0, r1);
        }
    });
}

/// Parallel matvec for matrices with few rows (split rows 1 by 1 across threads).
fn pmv_small(pool: &Pool, w: &Mat, x: &mut Xq, out: &mut [f32]) {
    x.prepare(w.fmt);
    let rows = w.rows;
    let n = pool.threads();
    let xr: &Xq = x;
    if n == 1 {
        gemm::gemm_range(w, std::slice::from_ref(xr), out.as_mut_ptr(), rows, 0, rows);
        return;
    }
    let op = SendPtr(out.as_mut_ptr());
    pool.run(|t| {
        let (r0, r1) = Pool::range(rows, n, t, 1);
        if r0 < r1 {
            gemm::gemm_range(w, std::slice::from_ref(xr), unsafe { op.get().add(r0) }, rows, r0, r1);
        }
    });
}

/// Allocating sum. The hot path uses [`add_into`] / [`add_assign`] into reused buffers.
#[allow(dead_code)]
pub(crate) fn add(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

/// `out[i] = a[i] + b[i]`. Same pairs and the same order as [`add`].
#[allow(dead_code)]
pub(crate) fn add_into(a: &[f32], b: &[f32], out: &mut [f32]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), out.len());
    for i in 0..a.len() {
        out[i] = a[i] + b[i];
    }
}

pub(crate) fn add_assign(a: &mut [f32], b: &[f32]) {
    for (x, y) in a.iter_mut().zip(b) {
        *x += y;
    }
}

/// Per-token work. One token, or a one-thread pool, runs inline: decode must not pay a barrier
/// for a region that has nothing to split. Token `t` is only touched by one thread.
pub(crate) fn par_tok(pool: &Pool, nt: usize, f: &(dyn Fn(usize) + Sync)) {
    let n = pool.threads();
    if n <= 1 || nt < 2 {
        for t in 0..nt {
            f(t);
        }
        return;
    }
    pool.run(|th| {
        let (t0, t1) = Pool::range(nt, n, th, 1);
        for t in t0..t1 {
            f(t);
        }
    });
}

/// [`par_tok`] that also passes the pool thread running token `t` (0 inline). The token split
/// is par_tok's, so scratch indexed by `th` is never shared between threads.
pub(crate) fn par_tok_th(pool: &Pool, nt: usize, f: &(dyn Fn(usize, usize) + Sync)) {
    par_groups(pool, nt, 1, &|th, t0, _| f(th, t0));
}

/// Consecutive groups of up to `g` tokens of each thread's [`par_tok`] range:
/// `f(th, t0, t1)` for `[t0, t1)`. Same token-to-thread split as par_tok (inline for one token
/// or a one-thread pool), so per-token work is unchanged; a group lets a thread batch
/// independent per-token chains (e.g. four norms' sums of squares) while the group is in cache.
pub(crate) fn par_groups(pool: &Pool, nt: usize, g: usize, f: &(dyn Fn(usize, usize, usize) + Sync)) {
    let g = g.max(1);
    let n = pool.threads();
    let walk = |th: usize, t0: usize, t1: usize| {
        let mut t = t0;
        while t < t1 {
            let e = (t + g).min(t1);
            f(th, t, e);
            t = e;
        }
    };
    if n <= 1 || nt < 2 {
        walk(0, 0, nt);
        return;
    }
    pool.run(|th| {
        let (t0, t1) = Pool::range(nt, n, th, 1);
        walk(th, t0, t1);
    });
}

pub(crate) fn rms(x: &[f32], eps: f32) -> Vec<f32> {
    let mut o = vec![0f32; x.len()];
    rms_norm(x, None, eps, &mut o);
    o
}

pub(crate) fn rms_w(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut o = vec![0f32; x.len()];
    rms_norm(x, Some(w), eps, &mut o);
    o
}

/// Attention over depth: softmax(q . rms(s) / sqrt(d)) weighted sum of the rms-normalized states.
/// `blocks` are stored already rms-normalized (they are only ever read here); `cur` is raw.
/// `cn` is scratch of length `cur.len()` (the normalized current state). `outs[qi]` receives query qi.
pub(crate) fn mix_into(blocks: &[Vec<f32>], cur: &[f32], queries: &[f32], nq: usize, cn: &mut [f32], outs: &mut [Vec<f32>]) {
    let d = cur.len();
    debug_assert!(outs.len() >= nq);
    if nq > MIX_MAXQ {
        mix_into_ref(blocks, cur, queries, nq, cn, outs);
        return;
    }
    let qs: [&[f32]; MIX_MAXQ] = std::array::from_fn(|qi| if qi < nq { &queries[qi * d..(qi + 1) * d] } else { &[][..] });
    let mut ptrs = [std::ptr::null_mut(); MIX_MAXQ];
    for qi in 0..nq {
        let out = &mut outs[qi];
        if out.len() != d {
            out.resize(d, 0.0);
        }
        ptrs[qi] = out.as_mut_ptr();
    }
    mix_multi(blocks, cur, &qs[..nq], cn, &ptrs[..nq]);
}

/// Most queries one [`mix_multi`] call takes (the loop message mix asks for 4).
pub(crate) const MIX_MAXQ: usize = 4;

/// [`mix_into`] for up to [`MIX_MAXQ`] queries given as separate d-long slices, writing query
/// `k` to `outs[k]` (d floats each, distinct from the inputs). Per output element this is
/// the reference arithmetic exactly: the same rms_norm of `cur`, the same 8-accumulator dot
/// for each score, the same scalar softmax, and `out = ((0 + p0*s0) + p1*s1) + ...` in state
/// order with a separate multiply and add (no FMA). The NEON path only evaluates several
/// queries and four elements per instruction, and reads each state once for all queries.
pub(crate) fn mix_multi(blocks: &[Vec<f32>], cur: &[f32], queries: &[&[f32]], cn: &mut [f32], outs: &[*mut f32]) {
    let d = cur.len();
    let nq = queries.len();
    assert!(nq <= MIX_MAXQ && outs.len() == nq && cn.len() == d);
    rms_norm(cur, None, 1e-6, cn);
    // ggml concatenates each block in front: [b_last, ..., b_0, cur]
    const MAXS: usize = 16;
    let ns = blocks.len() + 1;
    if ns > MAXS {
        // Never at this depth (<= 5 states); keep the reference for anything larger.
        let mut o: Vec<Vec<f32>> = (0..nq).map(|_| vec![0f32; d]).collect();
        let flat: Vec<f32> = queries.iter().flat_map(|q| q.iter().copied()).collect();
        mix_into_ref(blocks, cur, &flat, nq, cn, &mut o);
        for (k, v) in o.iter().enumerate() {
            unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), outs[k], d) };
        }
        return;
    }
    let mut states: [&[f32]; MAXS] = [&[]; MAXS];
    for (i, b) in blocks.iter().rev().enumerate() {
        states[i] = b;
    }
    states[ns - 1] = cn;
    let states = &states[..ns];
    let scale = 1.0 / (d as f32).sqrt();
    let mut p = [[0f32; MAXS]; MIX_MAXQ];
    for qi in 0..nq {
        let q = queries[qi];
        let mut scores = [0f32; MAXS];
        for (j, st) in states.iter().enumerate() {
            scores[j] = dot8(st, q) * scale;
        }
        let scores = &scores[..ns];
        let m = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut e = [0f32; MAXS];
        for j in 0..ns {
            e[j] = (scores[j] - m).exp();
        }
        let z: f32 = e[..ns].iter().sum();
        for j in 0..ns {
            p[qi][j] = e[j] / z;
        }
    }
    unsafe { mix_accumulate(states, &p, nq, d, outs) };
}

/// `outs[q][i] = sum over states j in order of p[q][j] * states[j][i]`, starting from 0,
/// one rounded multiply and one rounded add per term (the reference loop's arithmetic).
#[cfg(target_arch = "aarch64")]
unsafe fn mix_accumulate(states: &[&[f32]], p: &[[f32; 16]; MIX_MAXQ], nq: usize, d: usize, outs: &[*mut f32]) {
    use std::arch::aarch64::*;
    let n4 = d / 4 * 4;
    let mut i = 0;
    while i < n4 {
        let mut acc = [vdupq_n_f32(0.0); MIX_MAXQ];
        for (j, st) in states.iter().enumerate() {
            let v = vld1q_f32(st.as_ptr().add(i));
            for q in 0..nq {
                acc[q] = vaddq_f32(acc[q], vmulq_f32(vdupq_n_f32(p[q][j]), v));
            }
        }
        for q in 0..nq {
            vst1q_f32(outs[q].add(i), acc[q]);
        }
        i += 4;
    }
    for i in n4..d {
        for q in 0..nq {
            let mut a = 0f32;
            for (j, st) in states.iter().enumerate() {
                a += p[q][j] * st[i];
            }
            *outs[q].add(i) = a;
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
unsafe fn mix_accumulate(states: &[&[f32]], p: &[[f32; 16]; MIX_MAXQ], nq: usize, d: usize, outs: &[*mut f32]) {
    for q in 0..nq {
        let out = std::slice::from_raw_parts_mut(outs[q], d);
        out.fill(0.0);
        for (j, st) in states.iter().enumerate() {
            let w = p[q][j];
            for i in 0..d {
                out[i] += w * st[i];
            }
        }
    }
}

/// The original scalar [`mix_into`] (reference for tests and for depths past 16 states).
pub(crate) fn mix_into_ref(blocks: &[Vec<f32>], cur: &[f32], queries: &[f32], nq: usize, cn: &mut [f32], outs: &mut [Vec<f32>]) {
    let d = cur.len();
    debug_assert_eq!(cn.len(), d);
    debug_assert!(outs.len() >= nq);
    rms_norm(cur, None, 1e-6, cn);
    // ggml concatenates each block in front: [b_last, ..., b_0, cur]
    let mut states: Vec<&[f32]> = Vec::with_capacity(blocks.len() + 1);
    for b in blocks.iter().rev() {
        states.push(b);
    }
    states.push(cn);
    let scale = 1.0 / (d as f32).sqrt();
    for qi in 0..nq {
        let q = &queries[qi * d..(qi + 1) * d];
        let scores: Vec<f32> = states.iter().map(|s| dot8_ref(s, q) * scale).collect();
        let m = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f32> = scores.iter().map(|s| (s - m).exp()).collect();
        let z: f32 = e.iter().sum();
        let out = &mut outs[qi];
        if out.len() != d {
            out.resize(d, 0.0);
        }
        out.fill(0.0);
        for (s, &w) in states.iter().zip(&e) {
            let p = w / z;
            for i in 0..d {
                out[i] += p * s[i];
            }
        }
    }
}

pub(crate) fn mix(blocks: &[Vec<f32>], cur: &[f32], queries: &[f32], nq: usize) -> Vec<Vec<f32>> {
    let d = cur.len();
    let mut cn = vec![0f32; d];
    let mut outs = vec![vec![0f32; d]; nq];
    mix_into(blocks, cur, queries, nq, &mut cn, &mut outs);
    outs
}

/// Dot product with 8 independent accumulators (fixed summation order). The NEON path holds
/// accumulators 0..4 and 4..8 in two vectors; each lane does the scalar's multiply then add.
#[cfg(target_arch = "aarch64")]
fn dot8(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    assert_eq!(a.len(), b.len());
    let n = a.len() / 8 * 8;
    unsafe {
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let mut lo = vdupq_n_f32(0.0);
        let mut hi = vdupq_n_f32(0.0);
        let mut i = 0;
        while i < n {
            lo = vaddq_f32(lo, vmulq_f32(vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i))));
            hi = vaddq_f32(hi, vmulq_f32(vld1q_f32(pa.add(i + 4)), vld1q_f32(pb.add(i + 4))));
            i += 8;
        }
        // lane k = acc[k] + acc[k + 4]
        let c = vaddq_f32(lo, hi);
        let mut s = (vgetq_lane_f32::<0>(c) + vgetq_lane_f32::<1>(c)) + (vgetq_lane_f32::<2>(c) + vgetq_lane_f32::<3>(c));
        for i in n..a.len() {
            s += a[i] * b[i];
        }
        s
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn dot8(a: &[f32], b: &[f32]) -> f32 {
    dot8_ref(a, b)
}

/// Scalar reference of [`dot8`].
#[allow(dead_code)]
fn dot8_ref(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let n = a.len() / 8 * 8;
    for i in (0..n).step_by(8) {
        for k in 0..8 {
            acc[k] += a[i + k] * b[i + k];
        }
    }
    let mut s = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for i in n..a.len() {
        s += a[i] * b[i];
    }
    s
}

/// Most taps the fast convolution path handles (the model uses 4).
const CONV_MAXK: usize = 8;

/// One token of the short convolution: `taps[k]` is the input row of tap k (0 = oldest,
/// `n_conv - 1` = the current input), `out[c] = (cur[c] + conv[c]) * scale`. Per element the
/// arithmetic is [`convolve_ref`]'s: static taps summed from 0 in tap order, then the
/// dynamic taps in lag order, then the residual, each a rounded multiply and a rounded add.
/// The NEON path (4 taps, channels and heads in multiples of 4) does four channels per
/// instruction; `vld4q_f32` de-interleaves the `[c][k]` weights into one vector per tap.
unsafe fn conv_token(taps: &[*const f32], weight: &[f32], dy: Option<&[f32]>, ch: usize, n_conv: usize, scale: f32, out: *mut f32) {
    let cur = taps[n_conv - 1];
    let cph = dy.map(|v| ch / (v.len() / n_conv)).unwrap_or(4);
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        if n_conv == 4 && ch % 4 == 0 && cph % 4 == 0 {
            let wp = weight.as_ptr();
            let sc = vdupq_n_f32(scale);
            let mut c = 0;
            while c < ch {
                let w = vld4q_f32(wp.add(c * 4));
                let x0 = vld1q_f32(taps[0].add(c));
                let x1 = vld1q_f32(taps[1].add(c));
                let x2 = vld1q_f32(taps[2].add(c));
                let x3 = vld1q_f32(taps[3].add(c));
                let mut s = vdupq_n_f32(0.0);
                s = vaddq_f32(s, vmulq_f32(x0, w.0));
                s = vaddq_f32(s, vmulq_f32(x1, w.1));
                s = vaddq_f32(s, vmulq_f32(x2, w.2));
                s = vaddq_f32(s, vmulq_f32(x3, w.3));
                if let Some(dy) = dy {
                    let h = c / cph;
                    let xs = [x3, x2, x1, x0];
                    for lag in 0..4 {
                        s = vaddq_f32(s, vmulq_f32(xs[lag], vdupq_n_f32(dy[h * 4 + lag])));
                    }
                }
                vst1q_f32(out.add(c), vmulq_f32(vaddq_f32(x3, s), sc));
                c += 4;
            }
            return;
        }
    }
    let out = std::slice::from_raw_parts_mut(out, ch);
    for c in 0..ch {
        let mut s = 0f32;
        for k in 0..n_conv {
            s += *taps[k].add(c) * weight[c * n_conv + k];
        }
        out[c] = s;
    }
    if let Some(dy) = dy {
        for lag in 0..n_conv {
            for c in 0..ch {
                let h = c / cph;
                out[c] += *taps[n_conv - 1 - lag].add(c) * dy[h * n_conv + lag];
            }
        }
    }
    for c in 0..ch {
        out[c] = (*cur.add(c) + out[c]) * scale;
    }
}

/// Causal short convolution with residual (and optional input-dependent per-head taps).
/// `hist` holds the previous n_conv-1 inputs (oldest first) and is advanced.
/// Same values as [`convolve_ref`] (see [`conv_token`]).
pub(crate) fn convolve(cur: &[f32], weight: &[f32], dynamic: Option<&[f32]>, hist: &mut [f32], n_conv: usize) -> Vec<f32> {
    let ch = cur.len();
    let nh = n_conv - 1;
    if n_conv > CONV_MAXK {
        return convolve_ref(cur, weight, dynamic, hist, n_conv);
    }
    assert!(hist.len() >= nh * ch && weight.len() >= ch * n_conv);
    // Decode: the history and weights were last touched a whole token ago and are cold.
    // Request all of it up front so the misses overlap (values unchanged).
    crate::pool::prefetch(hist.as_ptr() as *const u8, nh * ch * 4);
    crate::pool::prefetch(weight.as_ptr() as *const u8, ch * n_conv * 4);
    let mut taps = [std::ptr::null(); CONV_MAXK];
    for k in 0..nh {
        taps[k] = hist[k * ch..].as_ptr();
    }
    taps[nh] = cur.as_ptr();
    let scale = 1.0 / (((if dynamic.is_some() { 2 } else { 1 }) * n_conv + 1) as f32).sqrt();
    let mut res = vec![0f32; ch];
    unsafe { conv_token(&taps[..n_conv], weight, dynamic, ch, n_conv, scale, res.as_mut_ptr()) };
    if nh > 0 {
        hist.copy_within(ch.., 0);
        hist[(nh - 1) * ch..].copy_from_slice(cur);
    }
    res
}

/// The original scalar [`convolve`] (reference for tests and for more than 8 taps).
pub(crate) fn convolve_ref(cur: &[f32], weight: &[f32], dynamic: Option<&[f32]>, hist: &mut [f32], n_conv: usize) -> Vec<f32> {
    let ch = cur.len();
    let nh = n_conv - 1;
    let x = |k: usize, c: usize| -> f32 {
        if k < nh {
            hist[k * ch + c]
        } else {
            cur[c]
        }
    };
    let mut out = vec![0f32; ch];
    for c in 0..ch {
        let mut s = 0f32;
        for k in 0..n_conv {
            s += x(k, c) * weight[c * n_conv + k];
        }
        out[c] = s;
    }
    if let Some(dy) = dynamic {
        let n_heads = dy.len() / n_conv;
        let cph = ch / n_heads;
        for lag in 0..n_conv {
            for c in 0..ch {
                let h = c / cph;
                out[c] += x(n_conv - 1 - lag, c) * dy[h * n_conv + lag];
            }
        }
    }
    let scale = 1.0 / (((if dynamic.is_some() { 2 } else { 1 }) * n_conv + 1) as f32).sqrt();
    let res: Vec<f32> = (0..ch).map(|c| (cur[c] + out[c]) * scale).collect();
    // advance history
    if nh > 0 {
        hist.copy_within(ch.., 0);
        hist[(nh - 1) * ch..].copy_from_slice(cur);
    }
    res
}

/// Value of convolution tap `k` (0 = oldest, `n_conv-1` = current) for token `t`.
/// The window is the last `n_conv` inputs of `hist0` rows followed by `inputs[0..=t]`,
/// which is what `n_conv` sequential [`convolve`] calls leave in the history.
fn conv_tap(hist0: &[f32], inputs: &[&[f32]], t: usize, k: usize, c: usize, ch: usize, nh: usize) -> f32 {
    if k >= nh {
        return inputs[t][c];
    }
    let idx = t + k;
    if idx < nh {
        hist0[idx * ch + c]
    } else {
        inputs[idx - nh][c]
    }
}

/// Several tokens of one sequence. Each token's dot order matches [`convolve`]; tokens do not
/// share accumulators, so the pool split does not change bits. `dynamic[t] == None` is the
/// static kernel. History advances once, to the same tail `nt` serial calls would leave.
/// Same values as [`convolve_batch_ref`]: each token runs [`conv_token`] on its tap rows.
pub(crate) fn convolve_batch(
    inputs: &[&[f32]],
    weight: &[f32],
    dynamic: &[Option<&[f32]>],
    hist: &mut [f32],
    n_conv: usize,
    pool: &Pool,
    outs: &mut [Vec<f32>],
) {
    let nt = inputs.len();
    if nt == 0 {
        return;
    }
    if n_conv > CONV_MAXK {
        return convolve_batch_ref(inputs, weight, dynamic, hist, n_conv, pool, outs);
    }
    let ch = inputs[0].len();
    let nh = n_conv - 1;
    debug_assert_eq!(outs.len(), nt);
    assert!(hist.len() >= nh * ch && weight.len() >= ch * n_conv);
    for o in outs.iter_mut() {
        if o.len() != ch {
            o.resize(ch, 0.0);
        }
    }
    {
        // Outputs first, reading the old history in place; the history moves afterwards.
        let h0: &[f32] = hist;
        let ptrs: Vec<SendPtr> = outs.iter_mut().map(|o| SendPtr(o.as_mut_ptr())).collect();
        par_tok(pool, nt, &|t| {
            let mut taps = [std::ptr::null(); CONV_MAXK];
            for k in 0..n_conv {
                // conv_tap: tap k of token t is history row t + k while that is < nh,
                // then input t + k - nh (the current input when k = n_conv - 1).
                let idx = t + k;
                taps[k] = if k < nh && idx < nh { h0[idx * ch..].as_ptr() } else { inputs[idx - nh].as_ptr() };
            }
            let dy = dynamic.get(t).copied().unwrap_or(None);
            let scale = 1.0 / (((if dy.is_some() { 2 } else { 1 }) * n_conv + 1) as f32).sqrt();
            unsafe { conv_token(&taps[..n_conv], weight, dy, ch, n_conv, scale, ptrs[t].get()) };
        });
    }
    if nh > 0 {
        // Row r takes old row nt + r (later than r, so ascending order reads it unchanged)
        // or input nt + r - nh: the tail `nt` serial convolve calls leave.
        for row in 0..nh {
            let idx = nt + row;
            if idx < nh {
                hist.copy_within(idx * ch..(idx + 1) * ch, row * ch);
            } else {
                hist[row * ch..(row + 1) * ch].copy_from_slice(inputs[idx - nh]);
            }
        }
    }
}

/// The original scalar [`convolve_batch`] (reference for tests and for more than 8 taps).
pub(crate) fn convolve_batch_ref(
    inputs: &[&[f32]],
    weight: &[f32],
    dynamic: &[Option<&[f32]>],
    hist: &mut [f32],
    n_conv: usize,
    pool: &Pool,
    outs: &mut [Vec<f32>],
) {
    let nt = inputs.len();
    if nt == 0 {
        return;
    }
    let ch = inputs[0].len();
    let nh = n_conv - 1;
    debug_assert_eq!(outs.len(), nt);
    for o in outs.iter_mut() {
        if o.len() != ch {
            o.resize(ch, 0.0);
        }
    }
    let hist0 = hist.to_vec();
    let ptrs: Vec<SendPtr> = outs.iter_mut().map(|o| SendPtr(o.as_mut_ptr())).collect();
    par_tok(pool, nt, &|t| {
        let cur = inputs[t];
        let dy = dynamic.get(t).copied().unwrap_or(None);
        let scale = 1.0 / (((if dy.is_some() { 2 } else { 1 }) * n_conv + 1) as f32).sqrt();
        unsafe {
            let out = std::slice::from_raw_parts_mut(ptrs[t].get(), ch);
            for c in 0..ch {
                let mut s = 0f32;
                for k in 0..n_conv {
                    s += conv_tap(&hist0, inputs, t, k, c, ch, nh) * weight[c * n_conv + k];
                }
                out[c] = s;
            }
            if let Some(dy) = dy {
                let n_heads = dy.len() / n_conv;
                let cph = ch / n_heads;
                for lag in 0..n_conv {
                    for c in 0..ch {
                        let h = c / cph;
                        out[c] += conv_tap(&hist0, inputs, t, n_conv - 1 - lag, c, ch, nh) * dy[h * n_conv + lag];
                    }
                }
            }
            for c in 0..ch {
                out[c] = (cur[c] + out[c]) * scale;
            }
        }
    });
    if nh > 0 {
        for row in 0..nh {
            let idx = nt + row;
            let src: &[f32] = if idx < nh { &hist0[idx * ch..(idx + 1) * ch] } else { inputs[idx - nh] };
            hist[row * ch..(row + 1) * ch].copy_from_slice(src);
        }
    }
}

/// Scale each `group`-sized row to an L2 norm of at most `thr`, after an optional per-channel scale.
pub(crate) fn clip(x: &mut [f32], scale: Option<&[f32]>, group: usize, thr: f32) {
    if let Some(s) = scale {
        for (v, &g) in x.iter_mut().zip(s) {
            *v *= g;
        }
    }
    for row in x.chunks_mut(group) {
        let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt() + 1e-6;
        let f = (thr / norm).clamp(0.0, 1.0);
        for v in row.iter_mut() {
            *v *= f;
        }
    }
}

pub(crate) fn f16r(x: f32) -> f32 {
    half::f16::from_f32(x).to_f32()
}

pub(crate) fn summary(name: &str, il: isize, v: &[f32]) {
    let s: f64 = v.iter().map(|&x| x as f64).sum();
    let ss: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum();
    eprintln!("DUMP {name}-{il} sum={s:.6} l2={:.6} first=[{:.5}, {:.5}, {:.5}, {:.5}]", ss.sqrt(), v[0], v[1], v[2], v[3]);
}

/// Batched row-parallel GEMM: outs[t*rows..(t+1)*rows] = W . xs[t]. Each thread owns a row range
/// and walks it in small chunks, multiplying every token per chunk so the chunk's weights are
/// reused from cache (a weight is read from DRAM once per batch, not once per token).
pub(crate) fn pmm(pool: &Pool, w: &Mat, xs: &mut [Xq], outs: &mut [f32]) {
    let rows = w.rows;
    let nt = xs.len();
    debug_assert!(outs.len() >= nt * rows);
    for x in xs.iter_mut() {
        assert_eq!(w.cols, x.len(), "pmm: {}x{} matrix vs {}-vector", w.rows, w.cols, x.len());
        x.prepare(w.fmt);
    }
    let n = pool.threads();
    let align = if rows % 8 == 0 { 8 } else { 1 };
    // Every token count, including 1, goes through the panel kernel (panels of 4 inside gemm_range).
    if n == 1 || rows < 16 {
        gemm::gemm_range(w, xs, outs.as_mut_ptr(), rows, 0, rows);
        return;
    }
    let op = SendPtr(outs.as_mut_ptr());
    let xs: &[Xq] = xs;
    pool.run(|t| {
        let (r0, r1) = Pool::range(rows, n, t, align);
        if r0 < r1 {
            gemm::gemm_range(w, xs, unsafe { op.get().add(r0) }, rows, r0, r1);
        }
    });
}

/// Like [`pmm`], but only rows `0..nrows` are written. `outs` is still strided by `w.rows`
/// (the tail is left untouched). Grouped formats need `nrows` aligned to 8; other formats
/// accept any prefix. A row's dot does not depend on other rows, so a shorter span matches
/// the full product on the rows it does compute.
pub(crate) fn pmm_prefix(pool: &Pool, w: &Mat, xs: &mut [Xq], outs: &mut [f32], nrows: usize) {
    let rows = w.rows;
    let nt = xs.len();
    let nrows = nrows.min(rows);
    if nt == 0 || nrows == 0 {
        return;
    }
    debug_assert!(outs.len() >= nt * rows);
    for x in xs.iter_mut() {
        assert_eq!(w.cols, x.len(), "pmm: {}x{} matrix vs {}-vector", w.rows, w.cols, x.len());
        x.prepare(w.fmt);
    }
    let align = match w.fmt {
        Fmt::Nv8 | Fmt::Q8x8 => 8,
        _ => 1,
    };
    debug_assert!(align == 1 || nrows % align == 0, "grouped prefix {nrows} not aligned");
    let n = pool.threads();
    if n == 1 || nrows < 16 {
        gemm::gemm_range(w, xs, outs.as_mut_ptr(), rows, 0, nrows);
        return;
    }
    let op = SendPtr(outs.as_mut_ptr());
    let xs: &[Xq] = xs;
    pool.run(|t| {
        let (r0, r1) = Pool::range(nrows, n, t, align);
        if r0 < r1 {
            gemm::gemm_range(w, xs, unsafe { op.get().add(r0) }, rows, r0, r1);
        }
    });
}

/// [`pmm_prefix`] for one token, then `after(thread, r0, r1, out)` on the same thread right
/// after it wrote rows `[r0, r1)` (`out` is the row-0 output pointer). The row split is
/// pmm_prefix's, so every row has the same value; `after` lets the head scan or softcap its
/// own rows while they are hot, on every thread instead of thread 0 alone.
pub(crate) fn pmm_prefix_then(pool: &Pool, w: &Mat, x: &mut Xq, out: &mut [f32], nrows: usize, after: &(dyn Fn(usize, usize, usize, *mut f32) + Sync)) {
    let rows = w.rows;
    let nrows = nrows.min(rows);
    if nrows == 0 {
        return;
    }
    debug_assert!(out.len() >= rows);
    assert_eq!(w.cols, x.len(), "pmm: {}x{} matrix vs {}-vector", w.rows, w.cols, x.len());
    x.prepare(w.fmt);
    let align = match w.fmt {
        Fmt::Nv8 | Fmt::Q8x8 => 8,
        _ => 1,
    };
    let n = pool.threads();
    let xs: &[Xq] = std::slice::from_ref(x);
    let op = SendPtr(out.as_mut_ptr());
    if n == 1 || nrows < 16 {
        gemm::gemm_range(w, xs, op.get(), rows, 0, nrows);
        after(0, 0, nrows, op.get());
        return;
    }
    pool.run(|t| {
        let (r0, r1) = Pool::range(nrows, n, t, align);
        if r0 < r1 {
            gemm::gemm_range(w, xs, unsafe { op.get().add(r0) }, rows, r0, r1);
        }
        after(t, r0, r1, op.get());
    });
}

/// How many LM-head rows to materialize. Padded rows past `real` are not part of the
/// vocabulary; grouped layouts still finish the 8-row group and the caller masks them.
pub(crate) fn head_span(fmt: Fmt, vpr: usize, real: usize) -> usize {
    let real = real.min(vpr);
    match fmt {
        Fmt::Nv8 | Fmt::Q8x8 => real.div_ceil(8).saturating_mul(8).min(vpr),
        _ => real,
    }
}

/// Sub-op profile of the replicated phases (attn-prep, post-attn, ffn-prep, post-ffn, head).
/// Off unless `sub::set(true)` was called on this thread (main.rs does it for --profile /
/// --profile-prompt / --tk). Thread-local: a sim runs one rank per thread, and the layer
/// loop's timed regions all run on the rank's own thread (pool workers are not timed).
pub(crate) mod sub {
    use std::cell::Cell;
    use std::time::Instant;

    pub const NAMES: [&str; 26] = [
        "restore (loop clones)",
        "msg-mix (2+2 queries)",
        "attn-mix (plain layers)",
        "a-ctrl rms pair",
        "a-ctrl down 64x4608",
        "a-ctrl gain/forget(+tanh)",
        "a-ctrl tanh (or norm tail)",
        "attn norms",
        "post-attn conv",
        "post-attn resid/block",
        "ffn-mix",
        "f-ctrl rms pair",
        "f-ctrl down 64x4608",
        "f-ctrl gain/forget(+tanh)",
        "f-ctrl tanh (or norm tail)",
        "ffn norm",
        "post-ffn conv",
        "post-ffn add",
        "head mix+norm",
        "head gemv",
        "head scan (softcap/top)",
        "head gather",
        "alloc/meta",
        "capture",
        "attn-mix (ctrl, +swa copy)",
        "ffn-mix (ctrl layers)",
    ];
    pub const N: usize = NAMES.len();
    pub const RESTORE: usize = 0;
    pub const MSG_MIX: usize = 1;
    /// Depth mix before attention on a layer pass without loop controllers.
    pub const ATTN_MIX: usize = 2;
    /// The same mix on a loop pass with controllers (incl. the SWA slot copies).
    pub const ATTN_MIX_CTRL: usize = 24;
    /// FFN depth mix on a loop pass with controllers ([`FFN_MIX`] is the plain-layer one).
    pub const FFN_MIX_CTRL: usize = 25;
    /// Controller sub-ops: base + 0 rms pair, + 1 down, + 2 gain/forget, + 3 combine.
    pub const A_CTRL: usize = 3;
    pub const ATTN_NORM: usize = 7;
    pub const POST_ATTN_CONV: usize = 8;
    pub const POST_ATTN_RESID: usize = 9;
    pub const FFN_MIX: usize = 10;
    pub const F_CTRL: usize = 11;
    pub const FFN_NORM: usize = 15;
    pub const POST_FFN_CONV: usize = 16;
    pub const POST_FFN_ADD: usize = 17;
    pub const HEAD_MIX: usize = 18;
    pub const HEAD_GEMV: usize = 19;
    pub const HEAD_SCAN: usize = 20;
    pub const HEAD_GATHER: usize = 21;
    pub const ALLOC: usize = 22;
    pub const CAPTURE: usize = 23;

    thread_local! {
        static ON: Cell<bool> = const { Cell::new(false) };
        static NS: Cell<[u64; N]> = const { Cell::new([0; N]) };
        static CALLS: Cell<[u64; N]> = const { Cell::new([0; N]) };
        // Minor page faults of the whole process charged per sub-op (QUILL_STEP_PROF only).
        static FLT_ON: Cell<bool> = const { Cell::new(false) };
        static FLT: Cell<[u64; N]> = const { Cell::new([0; N]) };
        static FLT_LAST: Cell<u64> = const { Cell::new(0) };
    }

    pub fn set(on: bool) {
        ON.with(|c| c.set(on));
    }

    /// Also charge minor page faults (process-wide, getrusage) to each sub-op. One syscall
    /// per lap; for the per-step profile only.
    pub fn set_faults(on: bool) {
        if on && !FLT_ON.with(|c| c.get()) {
            FLT_LAST.with(|c| c.set(minflt()));
        }
        FLT_ON.with(|c| c.set(on));
    }

    /// Minor page faults of this process so far (0 where getrusage is unavailable).
    pub fn minflt() -> u64 {
        #[cfg(unix)]
        unsafe {
            let mut ru: libc::rusage = std::mem::zeroed();
            if libc::getrusage(libc::RUSAGE_SELF, &mut ru) == 0 {
                return ru.ru_minflt as u64;
            }
        }
        0
    }

    /// Minor faults per sub-op so far on this thread.
    pub fn faults() -> [u64; N] {
        FLT.with(|a| a.get())
    }

    /// A timer, or None while profiling is off (then `lap` is a branch and nothing else).
    #[inline]
    pub fn start() -> Option<Instant> {
        if ON.with(|c| c.get()) {
            // Faults between timed regions (attention, experts) are not charged to a sub-op.
            if FLT_ON.with(|c| c.get()) {
                FLT_LAST.with(|c| c.set(minflt()));
            }
            Some(Instant::now())
        } else {
            None
        }
    }

    /// Charge the time since the last lap to sub-op `i`.
    #[inline]
    pub fn lap(t: &mut Option<Instant>, i: usize) {
        if let Some(t0) = t.as_mut() {
            let now = Instant::now();
            let dt = now.duration_since(*t0).as_nanos() as u64;
            NS.with(|a| {
                let mut v = a.get();
                v[i] += dt;
                a.set(v);
            });
            CALLS.with(|a| {
                let mut v = a.get();
                v[i] += 1;
                a.set(v);
            });
            if FLT_ON.with(|c| c.get()) {
                let f = minflt();
                let df = f.saturating_sub(FLT_LAST.with(|c| c.replace(f)));
                FLT.with(|a| {
                    let mut v = a.get();
                    v[i] += df;
                    a.set(v);
                });
            }
            *t0 = now;
        }
    }

    /// (nanoseconds, calls) per sub-op so far on this thread.
    pub fn snap() -> ([u64; N], [u64; N]) {
        (NS.with(|a| a.get()), CALLS.with(|a| a.get()))
    }

    /// Lines "name: ms/token (us/call, calls/token)" for the difference `now - base`.
    pub fn report(prefix: &str, base: &([u64; N], [u64; N]), ntok: f64) -> String {
        let (ns, calls) = snap();
        let mut out = String::new();
        let mut tot = 0f64;
        for i in 0..N {
            let dn = ns[i] - base.0[i];
            let dc = calls[i] - base.1[i];
            if dc == 0 {
                continue;
            }
            let ms = dn as f64 / 1e6 / ntok;
            tot += ms;
            out.push_str(&format!(
                "  {prefix}sub {:>26}: {ms:7.3} ms/token  {:8.2} us/call  {:7.1} calls/token\n",
                NAMES[i],
                dn as f64 / 1e3 / dc as f64,
                dc as f64 / ntok
            ));
        }
        out.push_str(&format!("  {prefix}sub {:>26}: {tot:7.3} ms/token\n", "sum"));
        out
    }
}

#[inline]
pub(crate) fn tick(prof: &mut [u64], i: usize, t: &mut std::time::Instant) {
    let now = std::time::Instant::now();
    prof[i] += now.duration_since(*t).as_nanos() as u64;
    *t = now;
}

pub(crate) fn xqs(vs: impl Iterator<Item = impl AsRef<[f32]>>) -> Vec<Xq> {
    vs.map(|v| {
        let mut x = Xq::new();
        x.set(v.as_ref());
        x
    })
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rnd(n: usize, seed: u32, scale: f32) -> Vec<f32> {
        let mut st = seed | 1;
        (0..n)
            .map(|i| {
                st = st.wrapping_mul(1664525).wrapping_add(1013904223);
                let v = (((st >> 8) & 0x00ff_ffff) as f32 / 16_777_216.0 - 0.5) * scale;
                // a few signed zeros and tiny values, where add/mul order shows first
                match i % 97 {
                    13 => -0.0,
                    29 => v * 1e-30,
                    _ => v,
                }
            })
            .collect()
    }

    fn same(a: &[f32], b: &[f32], what: &str) {
        assert_eq!(a.len(), b.len(), "{what}: length");
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "{what}: element {i}: {x} vs {y}");
        }
    }

    #[test]
    fn dot8_matches_reference() {
        for n in [1usize, 7, 8, 9, 64, 2304, 2311] {
            let a = rnd(n, 3 + n as u32, 3.0);
            let b = rnd(n, 5 + n as u32, 3.0);
            assert_eq!(dot8(&a, &b).to_bits(), dot8_ref(&a, &b).to_bits(), "n={n}");
        }
    }

    #[test]
    fn mix_matches_reference() {
        for d in [32usize, 36, 2304] {
            for nb in 0..6 {
                let blocks: Vec<Vec<f32>> = (0..nb).map(|b| rnd(d, 100 + b as u32, 2.0)).collect();
                let cur = rnd(d, 7, 9.0);
                for nq in 1..=4 {
                    let q = rnd(nq * d, 50 + nq as u32, 1.5);
                    let mut cn0 = vec![0f32; d];
                    let mut want = vec![vec![0f32; d]; nq];
                    mix_into_ref(&blocks, &cur, &q, nq, &mut cn0, &mut want);
                    let mut cn1 = vec![0f32; d];
                    let mut got = vec![Vec::new(); nq];
                    mix_into(&blocks, &cur, &q, nq, &mut cn1, &mut got);
                    same(&cn0, &cn1, "cn");
                    for k in 0..nq {
                        same(&want[k], &got[k], &format!("d={d} nb={nb} nq={nq} q{k}"));
                    }
                    // mix_multi with the queries as separate slices, in a different order
                    let qs: Vec<&[f32]> = (0..nq).rev().map(|k| &q[k * d..(k + 1) * d]).collect();
                    let mut o: Vec<Vec<f32>> = vec![vec![1f32; d]; nq];
                    let ptrs: Vec<*mut f32> = o.iter_mut().map(|v| v.as_mut_ptr()).collect();
                    mix_multi(&blocks, &cur, &qs, &mut cn1, &ptrs);
                    for k in 0..nq {
                        same(&want[nq - 1 - k], &o[k], &format!("multi d={d} nb={nb} nq={nq} q{k}"));
                    }
                }
            }
        }
    }

    #[test]
    fn convolve_matches_reference() {
        for (ch, n_conv, heads) in [(2304usize, 4usize, 0usize), (256, 4, 2), (256, 4, 0), (12, 4, 3), (10, 3, 0), (16, 4, 4)] {
            let weight = rnd(ch * n_conv, 11, 0.8);
            let dy = if heads > 0 { Some(rnd(heads * n_conv, 12, 0.3)) } else { None };
            let mut h_ref = rnd((n_conv - 1) * ch, 13, 2.0);
            let mut h_new = h_ref.clone();
            for step in 0..5 {
                let cur = rnd(ch, 20 + step, 4.0);
                let a = convolve_ref(&cur, &weight, dy.as_deref(), &mut h_ref, n_conv);
                let b = convolve(&cur, &weight, dy.as_deref(), &mut h_new, n_conv);
                same(&a, &b, &format!("convolve ch={ch} k={n_conv} heads={heads} step={step}"));
                same(&h_ref, &h_new, "history");
            }
        }
    }

    #[test]
    fn convolve_batch_matches_reference() {
        let pool = Pool::new(3, None);
        for (ch, n_conv, heads) in [(2304usize, 4usize, 0usize), (256, 4, 2), (12, 4, 3), (10, 3, 0)] {
            let weight = rnd(ch * n_conv, 31, 0.8);
            for nt in 1..=6 {
                let inputs: Vec<Vec<f32>> = (0..nt).map(|t| rnd(ch, 40 + t as u32, 4.0)).collect();
                let refs: Vec<&[f32]> = inputs.iter().map(|v| v.as_slice()).collect();
                let dys: Vec<Vec<f32>> = (0..nt).map(|t| rnd(heads.max(1) * n_conv, 60 + t as u32, 0.3)).collect();
                // alternate dynamic and static tokens when the shape has heads
                let dref: Vec<Option<&[f32]>> = (0..nt).map(|t| if heads > 0 && t % 2 == 0 { Some(dys[t].as_slice()) } else { None }).collect();
                let mut h_ref = rnd((n_conv - 1) * ch, 70, 2.0);
                let mut h_new = h_ref.clone();
                let mut o_ref = vec![vec![0f32; ch]; nt];
                let mut o_new = vec![Vec::new(); nt];
                convolve_batch_ref(&refs, &weight, &dref, &mut h_ref, n_conv, &pool, &mut o_ref);
                convolve_batch(&refs, &weight, &dref, &mut h_new, n_conv, &pool, &mut o_new);
                same(&h_ref, &h_new, &format!("batch history ch={ch} nt={nt}"));
                for t in 0..nt {
                    same(&o_ref[t], &o_new[t], &format!("batch ch={ch} k={n_conv} nt={nt} t={t}"));
                }
            }
        }
    }
}
