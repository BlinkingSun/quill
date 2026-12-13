//! aarch64 NEON + dotprod kernels (Cortex-A76 and Apple M-series both have FEAT_DotProd).

#![cfg(target_arch = "aarch64")]

use std::arch::aarch64::*;

#[inline]
fn f16(b0: u8, b1: u8) -> f32 {
    half::f16::from_bits(u16::from_le_bytes([b0, b1])).to_f32()
}

/// Q8_0 weight row . Q8_0 activations. One row, one token: the T=1 case of `gemm_q8_0_rows`.
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn dot_q8_0(w: &[u8], qs: &[i8], d: &[f32]) -> f32 {
    let nb = d.len();
    debug_assert!(w.len() >= nb * 34 && qs.len() >= nb * 32);
    let mut out = 0f32;
    gemm_q8_0_rows(w.as_ptr(), w.len(), nb * 32, 0, 1, &[qs.as_ptr()], &[d.as_ptr()], &[&mut out]);
    out
}

const KV: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// NVFP4 (16-element sub-block units of 9 bytes) weight row . Q8_0 activations
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn dot_nv16(w: &[u8], qs: &[i8], d: &[f32], lut: &[f32; 256]) -> f32 {
    let ns = qs.len() / 16;
    debug_assert!(w.len() >= ns * 9);
    let kv = vld1q_s8(KV.as_ptr());
    let m4 = vdupq_n_u8(0x0F);
    let wp = w.as_ptr();
    let xp = qs.as_ptr();
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut s = 0;
    while s + 1 < ns {
        let u0 = wp.add(s * 9);
        let u1 = wp.add((s + 1) * 9);
        let b0 = vld1_u8(u0.add(1));
        let b1 = vld1_u8(u1.add(1));
        // [lo0..lo7, hi0..hi7]
        let c0 = vcombine_u8(b0, vshr_n_u8(b0, 4));
        let c1 = vcombine_u8(b1, vshr_n_u8(b1, 4));
        let i0 = vandq_u8(c0, m4);
        let i1 = vandq_u8(c1, m4);
        let q0 = vqtbl1q_s8(kv, i0);
        let q1 = vqtbl1q_s8(kv, i1);
        let s0 = vdotq_s32(vdupq_n_s32(0), q0, vld1q_s8(xp.add(s * 16)));
        let s1 = vdotq_s32(vdupq_n_s32(0), q1, vld1q_s8(xp.add((s + 1) * 16)));
        let dx = *d.get_unchecked(s / 2);
        acc0 = vfmaq_n_f32(acc0, vcvtq_f32_s32(s0), dx * *lut.get_unchecked(*u0 as usize));
        acc1 = vfmaq_n_f32(acc1, vcvtq_f32_s32(s1), dx * *lut.get_unchecked(*u1 as usize));
        s += 2;
    }
    if s < ns {
        let u0 = wp.add(s * 9);
        let b0 = vld1_u8(u0.add(1));
        let c0 = vcombine_u8(b0, vshr_n_u8(b0, 4));
        let q0 = vqtbl1q_s8(kv, vandq_u8(c0, m4));
        let s0 = vdotq_s32(vdupq_n_s32(0), q0, vld1q_s8(xp.add(s * 16)));
        acc0 = vfmaq_n_f32(acc0, vcvtq_f32_s32(s0), *d.get_unchecked(s / 2) * *lut.get_unchecked(*u0 as usize));
    }
    vaddvq_f32(vaddq_f32(acc0, acc1))
}

/// bf16 weight row . f32 activations. One row, one token: the T=1 case of `gemm_bf16w_rows`.
#[target_feature(enable = "neon")]
pub unsafe fn dot_bf16w(w: &[u8], x: &[f32]) -> f32 {
    let mut out = 0f32;
    gemm_bf16w_rows(w.as_ptr(), w.len(), x.len(), 0, 1, &[x.as_ptr()], &[&mut out]);
    out
}

/// Two Q8_0 dot-product chunks (32 weights) against one activation. `wa`/`wb` are the weight
/// bytes, already loaded by the caller so every token in the panel reuses them.
#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn q8_dots(wa: int8x16_t, wb: int8x16_t, x: *const i8) -> int32x4_t {
    vdotq_s32(vdotq_s32(vdupq_n_s32(0), wa, vld1q_s8(x)), wb, vld1q_s8(x.add(16)))
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn gemm_q8_0_rows_n<const N: usize>(data: *const u8, row_bytes: usize, cols: usize, r0: usize, r1: usize, qs: &[*const i8], ds: &[*const f32], out: &[*mut f32]) {
    let nb = cols / 32;
    for r in r0..r1 {
        let wp = data.add(r * row_bytes);
        let mut acc0 = [vdupq_n_f32(0.0); 4];
        let mut acc1 = [vdupq_n_f32(0.0); 4];
        let mut b = 0;
        while b + 1 < nb {
            let w0 = wp.add(b * 34);
            let w1 = wp.add((b + 1) * 34);
            // Weight block stays in registers across the N tokens.
            let wa0 = vld1q_s8(w0.add(2) as *const i8);
            let wb0 = vld1q_s8(w0.add(18) as *const i8);
            let wa1 = vld1q_s8(w1.add(2) as *const i8);
            let wb1 = vld1q_s8(w1.add(18) as *const i8);
            let sc0 = f16(*w0, *w0.add(1));
            let sc1 = f16(*w1, *w1.add(1));
            for t in 0..N {
                let d0 = q8_dots(wa0, wb0, qs[t].add(b * 32));
                let d1 = q8_dots(wa1, wb1, qs[t].add((b + 1) * 32));
                acc0[t] = vfmaq_n_f32(acc0[t], vcvtq_f32_s32(d0), sc0 * *ds[t].add(b));
                acc1[t] = vfmaq_n_f32(acc1[t], vcvtq_f32_s32(d1), sc1 * *ds[t].add(b + 1));
            }
            b += 2;
        }
        if b < nb {
            let w0 = wp.add(b * 34);
            let wa0 = vld1q_s8(w0.add(2) as *const i8);
            let wb0 = vld1q_s8(w0.add(18) as *const i8);
            let sc0 = f16(*w0, *w0.add(1));
            for t in 0..N {
                let d0 = q8_dots(wa0, wb0, qs[t].add(b * 32));
                acc0[t] = vfmaq_n_f32(acc0[t], vcvtq_f32_s32(d0), sc0 * *ds[t].add(b));
            }
        }
        for t in 0..N {
            *out[t].add(r - r0) = vaddvq_f32(vaddq_f32(acc0[t], acc1[t]));
        }
    }
}

/// Q8_0 rows `r0..r1`, up to 4 tokens. Each weight block is loaded once and dotted with every token.
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemm_q8_0_rows(data: *const u8, row_bytes: usize, cols: usize, r0: usize, r1: usize, qs: &[*const i8], ds: &[*const f32], out: &[*mut f32]) {
    match qs.len() {
        1 => gemm_q8_0_rows_n::<1>(data, row_bytes, cols, r0, r1, qs, ds, out),
        2 => gemm_q8_0_rows_n::<2>(data, row_bytes, cols, r0, r1, qs, ds, out),
        3 => gemm_q8_0_rows_n::<3>(data, row_bytes, cols, r0, r1, qs, ds, out),
        4 => gemm_q8_0_rows_n::<4>(data, row_bytes, cols, r0, r1, qs, ds, out),
        5 => gemm_q8_0_rows_wide::<5>(data, row_bytes, cols, r0, r1, qs, ds, out),
        6 => gemm_q8_0_rows_wide::<6>(data, row_bytes, cols, r0, r1, qs, ds, out),
        7 => gemm_q8_0_rows_wide::<7>(data, row_bytes, cols, r0, r1, qs, ds, out),
        8 => gemm_q8_0_rows_wide::<8>(data, row_bytes, cols, r0, r1, qs, ds, out),
        n => panic!("q8 panel {n}"),
    }
}

/// Q8_0 rows for 5..=8 tokens. Same dot order as [`gemm_q8_0_rows_n`]. Weight bytes are loaded
/// once per row-block and applied to every token before the next block, so the panel stays in
/// L1. Accumulators past the first four may spill; the N=1..=4 kernel is untouched.
#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn gemm_q8_0_rows_wide<const N: usize>(data: *const u8, row_bytes: usize, cols: usize, r0: usize, r1: usize, qs: &[*const i8], ds: &[*const f32], out: &[*mut f32]) {
    let nb = cols / 32;
    for r in r0..r1 {
        let wp = data.add(r * row_bytes);
        let mut acc0 = [vdupq_n_f32(0.0); 8];
        let mut acc1 = [vdupq_n_f32(0.0); 8];
        let mut b = 0;
        while b + 1 < nb {
            let w0 = wp.add(b * 34);
            let w1 = wp.add((b + 1) * 34);
            let wa0 = vld1q_s8(w0.add(2) as *const i8);
            let wb0 = vld1q_s8(w0.add(18) as *const i8);
            let wa1 = vld1q_s8(w1.add(2) as *const i8);
            let wb1 = vld1q_s8(w1.add(18) as *const i8);
            let sc0 = f16(*w0, *w0.add(1));
            let sc1 = f16(*w1, *w1.add(1));
            let mut t = 0;
            while t < N {
                let d0 = q8_dots(wa0, wb0, qs[t].add(b * 32));
                let d1 = q8_dots(wa1, wb1, qs[t].add((b + 1) * 32));
                acc0[t] = vfmaq_n_f32(acc0[t], vcvtq_f32_s32(d0), sc0 * *ds[t].add(b));
                acc1[t] = vfmaq_n_f32(acc1[t], vcvtq_f32_s32(d1), sc1 * *ds[t].add(b + 1));
                t += 1;
            }
            b += 2;
        }
        if b < nb {
            let w0 = wp.add(b * 34);
            let wa0 = vld1q_s8(w0.add(2) as *const i8);
            let wb0 = vld1q_s8(w0.add(18) as *const i8);
            let sc0 = f16(*w0, *w0.add(1));
            let mut t = 0;
            while t < N {
                let d0 = q8_dots(wa0, wb0, qs[t].add(b * 32));
                acc0[t] = vfmaq_n_f32(acc0[t], vcvtq_f32_s32(d0), sc0 * *ds[t].add(b));
                t += 1;
            }
        }
        let mut t = 0;
        while t < N {
            *out[t].add(r - r0) = vaddvq_f32(vaddq_f32(acc0[t], acc1[t]));
            t += 1;
        }
    }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn gemm_bf16w_rows_n<const N: usize>(data: *const u8, row_bytes: usize, cols: usize, r0: usize, r1: usize, xs: &[*const f32], out: &[*mut f32]) {
    for r in r0..r1 {
        let wp = data.add(r * row_bytes) as *const u16;
        let mut a0 = [vdupq_n_f32(0.0); 4];
        let mut a1 = [vdupq_n_f32(0.0); 4];
        let mut i = 0;
        while i + 8 <= cols {
            let h = vld1q_u16(wp.add(i));
            let lo = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(h)));
            let hi = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_high_u16(h)));
            for t in 0..N {
                a0[t] = vfmaq_f32(a0[t], lo, vld1q_f32(xs[t].add(i)));
                a1[t] = vfmaq_f32(a1[t], hi, vld1q_f32(xs[t].add(i + 4)));
            }
            i += 8;
        }
        let mut s = [0f32; 4];
        for t in 0..N {
            s[t] = vaddvq_f32(vaddq_f32(a0[t], a1[t]));
        }
        while i < cols {
            let wv = f32::from_bits((*wp.add(i) as u32) << 16);
            for t in 0..N {
                s[t] += wv * *xs[t].add(i);
            }
            i += 1;
        }
        for t in 0..N {
            *out[t].add(r - r0) = s[t];
        }
    }
}

/// BF16W rows, up to 4 tokens. Each widened weight vector is reused across the panel.
#[target_feature(enable = "neon")]
pub unsafe fn gemm_bf16w_rows(data: *const u8, row_bytes: usize, cols: usize, r0: usize, r1: usize, xs: &[*const f32], out: &[*mut f32]) {
    match xs.len() {
        1 => gemm_bf16w_rows_n::<1>(data, row_bytes, cols, r0, r1, xs, out),
        2 => gemm_bf16w_rows_n::<2>(data, row_bytes, cols, r0, r1, xs, out),
        3 => gemm_bf16w_rows_n::<3>(data, row_bytes, cols, r0, r1, xs, out),
        4 => gemm_bf16w_rows_n::<4>(data, row_bytes, cols, r0, r1, xs, out),
        n => panic!("bf16 panel {n}"),
    }
}

/// R BF16W rows x N tokens at once. Per (row, token) the operations are exactly
/// `gemm_bf16w_rows_n`'s: two FMA accumulators over 8-column chunks in column order, then
/// `vaddvq(a0 + a1)`, then the scalar tail. Only the schedule changes: R rows' independent
/// chains are in flight together and every activation load feeds R rows, which halves (R = 2)
/// or quarters (R = 4) the activation traffic and hides the FMA latency of short rows.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn gemm_bf16w_tile<const R: usize, const N: usize>(data: *const u8, row_bytes: usize, cols: usize, r: usize, xs: &[*const f32], out: &[*mut f32]) {
    let mut wp = [std::ptr::null::<u16>(); R];
    for j in 0..R {
        wp[j] = data.add((r + j) * row_bytes) as *const u16;
    }
    let mut a0 = [[vdupq_n_f32(0.0); N]; R];
    let mut a1 = [[vdupq_n_f32(0.0); N]; R];
    let mut i = 0;
    while i + 8 <= cols {
        let mut lo = [vdupq_n_f32(0.0); R];
        let mut hi = [vdupq_n_f32(0.0); R];
        for j in 0..R {
            let h = vld1q_u16(wp[j].add(i));
            lo[j] = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(h)));
            hi[j] = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_high_u16(h)));
        }
        for t in 0..N {
            let xl = vld1q_f32(xs[t].add(i));
            let xh = vld1q_f32(xs[t].add(i + 4));
            for j in 0..R {
                a0[j][t] = vfmaq_f32(a0[j][t], lo[j], xl);
                a1[j][t] = vfmaq_f32(a1[j][t], hi[j], xh);
            }
        }
        i += 8;
    }
    for j in 0..R {
        let mut s = [0f32; N];
        for t in 0..N {
            s[t] = vaddvq_f32(vaddq_f32(a0[j][t], a1[j][t]));
        }
        let mut k = i;
        while k < cols {
            let wv = f32::from_bits((*wp[j].add(k) as u32) << 16);
            for t in 0..N {
                s[t] += wv * *xs[t].add(k);
            }
            k += 1;
        }
        for t in 0..N {
            *out[t].add(j) = s[t];
        }
    }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn gemm_bf16w_rows_tiled_n<const R: usize, const N: usize>(data: *const u8, row_bytes: usize, cols: usize, r0: usize, r1: usize, xs: &[*const f32], out: &[*mut f32]) {
    let mut o = [std::ptr::null_mut::<f32>(); N];
    let mut r = r0;
    while r + R <= r1 {
        for t in 0..N {
            o[t] = out[t].add(r - r0);
        }
        gemm_bf16w_tile::<R, N>(data, row_bytes, cols, r, xs, &o);
        r += R;
    }
    if r < r1 {
        for t in 0..N {
            o[t] = out[t].add(r - r0);
        }
        gemm_bf16w_rows_n::<N>(data, row_bytes, cols, r, r1, xs, &o);
    }
}

/// [`gemm_bf16w_rows`] with rows processed in tiles (4 rows for 1-2 tokens, 2 rows for 3-4).
/// Same contract and bit-identical outputs: `out[t] + (r - r0)` receives row r of token t.
#[target_feature(enable = "neon")]
pub unsafe fn gemm_bf16w_rows_tiled(data: *const u8, row_bytes: usize, cols: usize, r0: usize, r1: usize, xs: &[*const f32], out: &[*mut f32]) {
    match xs.len() {
        1 => gemm_bf16w_rows_tiled_n::<4, 1>(data, row_bytes, cols, r0, r1, xs, out),
        2 => gemm_bf16w_rows_tiled_n::<4, 2>(data, row_bytes, cols, r0, r1, xs, out),
        3 => gemm_bf16w_rows_tiled_n::<2, 3>(data, row_bytes, cols, r0, r1, xs, out),
        4 => gemm_bf16w_rows_tiled_n::<2, 4>(data, row_bytes, cols, r0, r1, xs, out),
        n => panic!("bf16 tiled panel {n}"),
    }
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn nv8_sdot_token(d0l: int8x16_t, d0h: int8x16_t, d1l: int8x16_t, d1h: int8x16_t, d2l: int8x16_t, d2h: int8x16_t, d3l: int8x16_t, d3h: int8x16_t, a: int8x16_t, w0: float32x4_t, w1: float32x4_t, av: float32x4_t, mut f0: float32x4_t, mut f1: float32x4_t) -> (float32x4_t, float32x4_t) {
    // Same partial order as the original one-token group kernel: lanes 0/2 into i, lanes 1/3 into j, then i+j, one fma.
    let mut i0 = vdotq_laneq_s32::<0>(vdupq_n_s32(0), d0l, a);
    let mut i1 = vdotq_laneq_s32::<0>(vdupq_n_s32(0), d1l, a);
    let mut j0 = vdotq_laneq_s32::<1>(vdupq_n_s32(0), d2l, a);
    let mut j1 = vdotq_laneq_s32::<1>(vdupq_n_s32(0), d3l, a);
    i0 = vdotq_laneq_s32::<2>(i0, d0h, a);
    i1 = vdotq_laneq_s32::<2>(i1, d1h, a);
    j0 = vdotq_laneq_s32::<3>(j0, d2h, a);
    j1 = vdotq_laneq_s32::<3>(j1, d3h, a);
    f0 = vfmaq_f32(f0, vcvtq_f32_s32(vaddq_s32(i0, j0)), vmulq_f32(w0, av));
    f1 = vfmaq_f32(f1, vcvtq_f32_s32(vaddq_s32(i1, j1)), vmulq_f32(w1, av));
    (f0, f1)
}

/// One Nv8 row-group. Nibbles are table-decoded once per sub-block, then sdot'd against each token.
#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn nv8_group_halves_n<const N: usize>(g: *const u8, cols: usize, act: &[*const i8], ad: &[*const f32]) -> [(float32x4_t, float32x4_t); 4] {
    let nsb = cols / 16;
    let sc_bytes = (nsb * 8 + 15) / 16 * 16;
    let q = g.add(sc_bytes);
    let lut = vld1q_s8(crate::mat::KVALUES.as_ptr());
    let m4 = vdupq_n_u8(0x0F);
    let bias = vdupq_n_u16(116 << 7);
    let z = vdupq_n_u16(0);
    let mut f0 = [vdupq_n_f32(0.0); 4];
    let mut f1 = [vdupq_n_f32(0.0); 4];
    let mut s = 0;
    while s < nsb {
        let p = q.add(s * 64);
        let p0 = vld1q_u8(p);
        let p1 = vld1q_u8(p.add(16));
        let p2 = vld1q_u8(p.add(32));
        let p3 = vld1q_u8(p.add(48));
        let d0l = vqtbl1q_s8(lut, vandq_u8(p0, m4));
        let d0h = vqtbl1q_s8(lut, vshrq_n_u8::<4>(p0));
        let d1l = vqtbl1q_s8(lut, vandq_u8(p1, m4));
        let d1h = vqtbl1q_s8(lut, vshrq_n_u8::<4>(p1));
        let d2l = vqtbl1q_s8(lut, vandq_u8(p2, m4));
        let d2h = vqtbl1q_s8(lut, vshrq_n_u8::<4>(p2));
        let d3l = vqtbl1q_s8(lut, vandq_u8(p3, m4));
        let d3h = vqtbl1q_s8(lut, vshrq_n_u8::<4>(p3));
        let h = vaddq_u16(vshll_n_u8::<4>(vld1_u8(g.add(s * 8))), bias);
        let w0 = vreinterpretq_f32_u16(vzip1q_u16(z, h));
        let w1 = vreinterpretq_f32_u16(vzip2q_u16(z, h));
        for t in 0..N {
            let a = vld1q_s8(act[t].add(s * 16));
            let av = vdupq_n_f32(*ad[t].add(s >> 1));
            let (a0, a1) = nv8_sdot_token(d0l, d0h, d1l, d1h, d2l, d2h, d3l, d3h, a, w0, w1, av, f0[t], f1[t]);
            f0[t] = a0;
            f1[t] = a1;
        }
        s += 1;
    }
    let mut out = [(vdupq_n_f32(0.0), vdupq_n_f32(0.0)); 4];
    for t in 0..N {
        out[t] = (f0[t], f1[t]);
    }
    out
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn gemm_nv8_groups_n<const N: usize>(data: *const u8, cols: usize, group_bytes: usize, g0: usize, g1: usize, act: &[*const i8], ad: &[*const f32], out: &[*mut f32]) {
    for g in g0..g1 {
        let h = nv8_group_halves_n::<N>(data.add(g * group_bytes), cols, act, ad);
        for t in 0..N {
            let o = out[t].add((g - g0) * 8);
            vst1q_f32(o, h[t].0);
            vst1q_f32(o.add(4), h[t].1);
        }
    }
}

/// Nv8 groups `[g0, g1)`, up to 4 tokens. `out[t]` receives `(g1-g0)*8` floats.
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemm_nv8_groups(data: *const u8, cols: usize, group_bytes: usize, g0: usize, g1: usize, act: &[*const i8], ad: &[*const f32], out: &[*mut f32]) {
    match act.len() {
        1 => gemm_nv8_groups_n::<1>(data, cols, group_bytes, g0, g1, act, ad, out),
        2 => gemm_nv8_groups_n::<2>(data, cols, group_bytes, g0, g1, act, ad, out),
        3 => gemm_nv8_groups_n::<3>(data, cols, group_bytes, g0, g1, act, ad, out),
        4 => gemm_nv8_groups_n::<4>(data, cols, group_bytes, g0, g1, act, ad, out),
        5 => gemm_nv8_groups_wide::<5>(data, cols, group_bytes, g0, g1, act, ad, out),
        6 => gemm_nv8_groups_wide::<6>(data, cols, group_bytes, g0, g1, act, ad, out),
        7 => gemm_nv8_groups_wide::<7>(data, cols, group_bytes, g0, g1, act, ad, out),
        8 => gemm_nv8_groups_wide::<8>(data, cols, group_bytes, g0, g1, act, ad, out),
        n => panic!("nv8 panel {n}"),
    }
}

/// One Nv8 group for 5..=8 tokens. Nibbles are decoded once per sub-block, then dotted
/// with tokens 0..4 and 4..N while those vectors are still live. Same partial order as
/// [`nv8_sdot_token`].
#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn nv8_group_halves_wide<const N: usize>(g: *const u8, cols: usize, act: &[*const i8], ad: &[*const f32]) -> [(float32x4_t, float32x4_t); 8] {
    let nsb = cols / 16;
    let sc_bytes = (nsb * 8 + 15) / 16 * 16;
    let q = g.add(sc_bytes);
    let lut = vld1q_s8(crate::mat::KVALUES.as_ptr());
    let m4 = vdupq_n_u8(0x0F);
    let bias = vdupq_n_u16(116 << 7);
    let z = vdupq_n_u16(0);
    let mut f0 = [vdupq_n_f32(0.0); 8];
    let mut f1 = [vdupq_n_f32(0.0); 8];
    let mut s = 0;
    while s < nsb {
        let p = q.add(s * 64);
        let p0 = vld1q_u8(p);
        let p1 = vld1q_u8(p.add(16));
        let p2 = vld1q_u8(p.add(32));
        let p3 = vld1q_u8(p.add(48));
        let d0l = vqtbl1q_s8(lut, vandq_u8(p0, m4));
        let d0h = vqtbl1q_s8(lut, vshrq_n_u8::<4>(p0));
        let d1l = vqtbl1q_s8(lut, vandq_u8(p1, m4));
        let d1h = vqtbl1q_s8(lut, vshrq_n_u8::<4>(p1));
        let d2l = vqtbl1q_s8(lut, vandq_u8(p2, m4));
        let d2h = vqtbl1q_s8(lut, vshrq_n_u8::<4>(p2));
        let d3l = vqtbl1q_s8(lut, vandq_u8(p3, m4));
        let d3h = vqtbl1q_s8(lut, vshrq_n_u8::<4>(p3));
        let h = vaddq_u16(vshll_n_u8::<4>(vld1_u8(g.add(s * 8))), bias);
        let w0 = vreinterpretq_f32_u16(vzip1q_u16(z, h));
        let w1 = vreinterpretq_f32_u16(vzip2q_u16(z, h));
        let mut t = 0;
        while t < 4 && t < N {
            let a = vld1q_s8(act[t].add(s * 16));
            let av = vdupq_n_f32(*ad[t].add(s >> 1));
            let (a0, a1) = nv8_sdot_token(d0l, d0h, d1l, d1h, d2l, d2h, d3l, d3h, a, w0, w1, av, f0[t], f1[t]);
            f0[t] = a0;
            f1[t] = a1;
            t += 1;
        }
        while t < N {
            let a = vld1q_s8(act[t].add(s * 16));
            let av = vdupq_n_f32(*ad[t].add(s >> 1));
            let (a0, a1) = nv8_sdot_token(d0l, d0h, d1l, d1h, d2l, d2h, d3l, d3h, a, w0, w1, av, f0[t], f1[t]);
            f0[t] = a0;
            f1[t] = a1;
            t += 1;
        }
        s += 1;
    }
    let mut out = [(vdupq_n_f32(0.0), vdupq_n_f32(0.0)); 8];
    let mut t = 0;
    while t < N {
        out[t] = (f0[t], f1[t]);
        t += 1;
    }
    out
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn gemm_nv8_groups_wide<const N: usize>(data: *const u8, cols: usize, group_bytes: usize, g0: usize, g1: usize, act: &[*const i8], ad: &[*const f32], out: &[*mut f32]) {
    for g in g0..g1 {
        let h = nv8_group_halves_wide::<N>(data.add(g * group_bytes), cols, act, ad);
        let mut t = 0;
        while t < N {
            let o = out[t].add((g - g0) * 8);
            vst1q_f32(o, h[t].0);
            vst1q_f32(o.add(4), h[t].1);
            t += 1;
        }
    }
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn nv8_store_situ(gate: float32x4_t, up: float32x4_t, gs: f32, beta: f32, lb: f32, dst: *mut f32) {
    if crate::vmath::on() {
        // the cluster: the same SiTU per lane with tanh / exp ported to NEON (src/vmath.rs)
        crate::vmath::situ4_store(gate, up, gs, beta, lb, dst);
        return;
    }
    let gv = [vgetq_lane_f32::<0>(gate), vgetq_lane_f32::<1>(gate), vgetq_lane_f32::<2>(gate), vgetq_lane_f32::<3>(gate)];
    let uv = [vgetq_lane_f32::<0>(up), vgetq_lane_f32::<1>(up), vgetq_lane_f32::<2>(up), vgetq_lane_f32::<3>(up)];
    for i in 0..4 {
        *dst.add(i) = crate::kernels::situ_act(gv[i], uv[i], gs, beta, lb);
    }
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn nv8_gate_up_situ_n<const N: usize>(gate: *const u8, up: *const u8, cols: usize, act: &[*const i8], ad: &[*const f32], gs: f32, beta: f32, lb: f32, dst: &[*mut f32]) {
    let g = nv8_group_halves_n::<N>(gate, cols, act, ad);
    let u = nv8_group_halves_n::<N>(up, cols, act, ad);
    for t in 0..N {
        // f0 is rows 0-3 of the group, f1 rows 4-7. Identity layout: both groups are one side
        // (all gate, or all up). SiTU pairs lane i of gate with lane i of up.
        nv8_store_situ(g[t].0, u[t].0, gs, beta, lb, dst[t]);
        nv8_store_situ(g[t].1, u[t].1, gs, beta, lb, dst[t].add(4));
    }
}

/// Gate group and up group for the same 8 intermediate units, SiTU in the same call.
/// `dst[t]` receives 8 activation floats. Identity packing: `gate` holds gate rows, `up` holds up rows.
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn nv8_gate_up_situ(gate: *const u8, up: *const u8, cols: usize, act: &[*const i8], ad: &[*const f32], gs: f32, beta: f32, lb: f32, dst: &[*mut f32]) {
    match act.len() {
        1 => nv8_gate_up_situ_n::<1>(gate, up, cols, act, ad, gs, beta, lb, dst),
        2 => nv8_gate_up_situ_n::<2>(gate, up, cols, act, ad, gs, beta, lb, dst),
        3 => nv8_gate_up_situ_n::<3>(gate, up, cols, act, ad, gs, beta, lb, dst),
        4 => nv8_gate_up_situ_n::<4>(gate, up, cols, act, ad, gs, beta, lb, dst),
        5 => nv8_gate_up_situ_wide::<5>(gate, up, cols, act, ad, gs, beta, lb, dst),
        6 => nv8_gate_up_situ_wide::<6>(gate, up, cols, act, ad, gs, beta, lb, dst),
        7 => nv8_gate_up_situ_wide::<7>(gate, up, cols, act, ad, gs, beta, lb, dst),
        8 => nv8_gate_up_situ_wide::<8>(gate, up, cols, act, ad, gs, beta, lb, dst),
        n => panic!("nv8 situ panel {n}"),
    }
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn nv8_gate_up_situ_wide<const N: usize>(gate: *const u8, up: *const u8, cols: usize, act: &[*const i8], ad: &[*const f32], gs: f32, beta: f32, lb: f32, dst: &[*mut f32]) {
    let g = nv8_group_halves_wide::<N>(gate, cols, act, ad);
    let u = nv8_group_halves_wide::<N>(up, cols, act, ad);
    let mut t = 0;
    while t < N {
        nv8_store_situ(g[t].0, u[t].0, gs, beta, lb, dst[t]);
        nv8_store_situ(g[t].1, u[t].1, gs, beta, lb, dst[t].add(4));
        t += 1;
    }
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn sdot_panel<const N: usize, const LANE: i32>(acc: &mut [int32x4_t; 4], w: int8x16_t, act: &[*const i8], off: usize) {
    if N > 0 {
        acc[0] = vdotq_laneq_s32::<LANE>(acc[0], w, vld1q_s8(act[0].add(off)));
    }
    if N > 1 {
        acc[1] = vdotq_laneq_s32::<LANE>(acc[1], w, vld1q_s8(act[1].add(off)));
    }
    if N > 2 {
        acc[2] = vdotq_laneq_s32::<LANE>(acc[2], w, vld1q_s8(act[2].add(off)));
    }
    if N > 3 {
        acc[3] = vdotq_laneq_s32::<LANE>(acc[3], w, vld1q_s8(act[3].add(off)));
    }
}

#[inline]
#[target_feature(enable = "neon,dotprod,fp16")]
unsafe fn q8x8_group_halves_n<const N: usize>(g: *const u8, cols: usize, act: &[*const i8], ad: &[*const f32]) -> [(float32x4_t, float32x4_t); 4] {
    let nb = cols / 32;
    let qbase = g.add(nb * 16);
    let mut f0 = [vdupq_n_f32(0.0); 4];
    let mut f1 = [vdupq_n_f32(0.0); 4];
    for b in 0..nb {
        let q = qbase.add(b * 256) as *const i8;
        let z = vdupq_n_s32(0);
        let mut i0 = [z; 4];
        let mut i1 = [z; 4];
        let mut j0 = [z; 4];
        let mut j1 = [z; 4];
        let lo = b * 32;
        let hi = b * 32 + 16;
        // Each of the 16 weight registers is loaded once and sdot'd against every token.
        // Partial order matches the one-token kernel: i accumulates lanes 0/2, j lanes 1/3, then i+j.
        let w = vld1q_s8(q);
        sdot_panel::<N, 0>(&mut i0, w, act, lo);
        let w = vld1q_s8(q.add(16));
        sdot_panel::<N, 0>(&mut i1, w, act, lo);
        let w = vld1q_s8(q.add(32));
        sdot_panel::<N, 1>(&mut j0, w, act, lo);
        let w = vld1q_s8(q.add(48));
        sdot_panel::<N, 1>(&mut j1, w, act, lo);
        let w = vld1q_s8(q.add(64));
        sdot_panel::<N, 2>(&mut i0, w, act, lo);
        let w = vld1q_s8(q.add(80));
        sdot_panel::<N, 2>(&mut i1, w, act, lo);
        let w = vld1q_s8(q.add(96));
        sdot_panel::<N, 3>(&mut j0, w, act, lo);
        let w = vld1q_s8(q.add(112));
        sdot_panel::<N, 3>(&mut j1, w, act, lo);
        let w = vld1q_s8(q.add(128));
        sdot_panel::<N, 0>(&mut i0, w, act, hi);
        let w = vld1q_s8(q.add(144));
        sdot_panel::<N, 0>(&mut i1, w, act, hi);
        let w = vld1q_s8(q.add(160));
        sdot_panel::<N, 1>(&mut j0, w, act, hi);
        let w = vld1q_s8(q.add(176));
        sdot_panel::<N, 1>(&mut j1, w, act, hi);
        let w = vld1q_s8(q.add(192));
        sdot_panel::<N, 2>(&mut i0, w, act, hi);
        let w = vld1q_s8(q.add(208));
        sdot_panel::<N, 2>(&mut i1, w, act, hi);
        let w = vld1q_s8(q.add(224));
        sdot_panel::<N, 3>(&mut j0, w, act, hi);
        let w = vld1q_s8(q.add(240));
        sdot_panel::<N, 3>(&mut j1, w, act, hi);
        let s = vld1q_u16(g.add(b * 16) as *const u16);
        let w0 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(s)));
        let w1 = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(s)));
        for t in 0..N {
            let av = vdupq_n_f32(*ad[t].add(b));
            f0[t] = vfmaq_f32(f0[t], vcvtq_f32_s32(vaddq_s32(i0[t], j0[t])), vmulq_f32(w0, av));
            f1[t] = vfmaq_f32(f1[t], vcvtq_f32_s32(vaddq_s32(i1[t], j1[t])), vmulq_f32(w1, av));
        }
    }
    let mut out = [(vdupq_n_f32(0.0), vdupq_n_f32(0.0)); 4];
    for t in 0..N {
        out[t] = (f0[t], f1[t]);
    }
    out
}

#[inline]
#[target_feature(enable = "neon,dotprod,fp16")]
unsafe fn gemm_q8x8_groups_n<const N: usize>(data: *const u8, cols: usize, group_bytes: usize, g0: usize, g1: usize, act: &[*const i8], ad: &[*const f32], out: &[*mut f32]) {
    for g in g0..g1 {
        let h = q8x8_group_halves_n::<N>(data.add(g * group_bytes), cols, act, ad);
        for t in 0..N {
            let o = out[t].add((g - g0) * 8);
            vst1q_f32(o, h[t].0);
            vst1q_f32(o.add(4), h[t].1);
        }
    }
}

/// Q8x8 groups `[g0, g1)`, up to 4 tokens.
#[target_feature(enable = "neon,dotprod,fp16")]
pub unsafe fn gemm_q8x8_groups(data: *const u8, cols: usize, group_bytes: usize, g0: usize, g1: usize, act: &[*const i8], ad: &[*const f32], out: &[*mut f32]) {
    match act.len() {
        1 => gemm_q8x8_groups_n::<1>(data, cols, group_bytes, g0, g1, act, ad, out),
        2 => gemm_q8x8_groups_n::<2>(data, cols, group_bytes, g0, g1, act, ad, out),
        3 => gemm_q8x8_groups_n::<3>(data, cols, group_bytes, g0, g1, act, ad, out),
        4 => gemm_q8x8_groups_n::<4>(data, cols, group_bytes, g0, g1, act, ad, out),
        n => panic!("q8x8 panel {n}"),
    }
}

#[inline]
#[target_feature(enable = "neon,dotprod,fp16")]
unsafe fn q8x8_gate_up_situ_n<const N: usize>(gate: *const u8, up: *const u8, cols: usize, act: &[*const i8], ad: &[*const f32], gs: f32, beta: f32, lb: f32, dst: &[*mut f32]) {
    let g = q8x8_group_halves_n::<N>(gate, cols, act, ad);
    let u = q8x8_group_halves_n::<N>(up, cols, act, ad);
    for t in 0..N {
        nv8_store_situ(g[t].0, u[t].0, gs, beta, lb, dst[t]);
        nv8_store_situ(g[t].1, u[t].1, gs, beta, lb, dst[t].add(4));
    }
}

/// Q8x8 gate group + up group, SiTU applied before the results leave this call.
#[target_feature(enable = "neon,dotprod,fp16")]
pub unsafe fn q8x8_gate_up_situ(gate: *const u8, up: *const u8, cols: usize, act: &[*const i8], ad: &[*const f32], gs: f32, beta: f32, lb: f32, dst: &[*mut f32]) {
    match act.len() {
        1 => q8x8_gate_up_situ_n::<1>(gate, up, cols, act, ad, gs, beta, lb, dst),
        2 => q8x8_gate_up_situ_n::<2>(gate, up, cols, act, ad, gs, beta, lb, dst),
        3 => q8x8_gate_up_situ_n::<3>(gate, up, cols, act, ad, gs, beta, lb, dst),
        4 => q8x8_gate_up_situ_n::<4>(gate, up, cols, act, ad, gs, beta, lb, dst),
        n => panic!("q8x8 situ panel {n}"),
    }
}

// ---------------------------------------------------------------------------------------
// Prefill kernels (more than one token per call; decode never calls these). Each is a twin
// of a decode kernel above with the same per-(row, token) float operations in the same
// order, so outputs are bit-identical; they only issue fewer instructions per token.
// ---------------------------------------------------------------------------------------

/// Prefill twin of `nv8_group_halves_n` / `nv8_group_halves_wide` for 1..=8 tokens: same
/// in-register decode, but the four lane-indexed sdots of each row quad are chained into one
/// accumulator (the reference keeps two and adds them; the integer sum is the same), which
/// saves two adds per token and sub-block. Float math is unchanged, so the result is
/// bit-identical.
#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn nv8_group_chain<const N: usize>(g: *const u8, cols: usize, act: &[*const i8], ad: &[*const f32]) -> ([float32x4_t; N], [float32x4_t; N]) {
    let nsb = cols / 16;
    let sc_bytes = (nsb * 8 + 15) / 16 * 16;
    let q = g.add(sc_bytes);
    let lut = vld1q_s8(crate::mat::KVALUES.as_ptr());
    let m4 = vdupq_n_u8(0x0F);
    let bias = vdupq_n_u16(116 << 7);
    let z = vdupq_n_u16(0);
    let iz = vdupq_n_s32(0);
    let mut f0 = [vdupq_n_f32(0.0); N];
    let mut f1 = [vdupq_n_f32(0.0); N];
    let mut ap = [std::ptr::null::<i8>(); N];
    let mut dp = [std::ptr::null::<f32>(); N];
    for t in 0..N {
        ap[t] = act[t];
        dp[t] = ad[t];
    }
    for s in 0..nsb {
        let p = q.add(s * 64);
        let p0 = vld1q_u8(p);
        let p1 = vld1q_u8(p.add(16));
        let p2 = vld1q_u8(p.add(32));
        let p3 = vld1q_u8(p.add(48));
        let d0l = vqtbl1q_s8(lut, vandq_u8(p0, m4));
        let d0h = vqtbl1q_s8(lut, vshrq_n_u8::<4>(p0));
        let d1l = vqtbl1q_s8(lut, vandq_u8(p1, m4));
        let d1h = vqtbl1q_s8(lut, vshrq_n_u8::<4>(p1));
        let d2l = vqtbl1q_s8(lut, vandq_u8(p2, m4));
        let d2h = vqtbl1q_s8(lut, vshrq_n_u8::<4>(p2));
        let d3l = vqtbl1q_s8(lut, vandq_u8(p3, m4));
        let d3h = vqtbl1q_s8(lut, vshrq_n_u8::<4>(p3));
        let h = vaddq_u16(vshll_n_u8::<4>(vld1_u8(g.add(s * 8))), bias);
        let w0 = vreinterpretq_f32_u16(vzip1q_u16(z, h));
        let w1 = vreinterpretq_f32_u16(vzip2q_u16(z, h));
        for t in 0..N {
            let a = vld1q_s8(ap[t].add(s * 16));
            let av = *dp[t].add(s >> 1);
            let x0 = vdotq_laneq_s32::<0>(iz, d0l, a);
            let x0 = vdotq_laneq_s32::<1>(x0, d2l, a);
            let x0 = vdotq_laneq_s32::<2>(x0, d0h, a);
            let x0 = vdotq_laneq_s32::<3>(x0, d2h, a);
            let x1 = vdotq_laneq_s32::<0>(iz, d1l, a);
            let x1 = vdotq_laneq_s32::<1>(x1, d3l, a);
            let x1 = vdotq_laneq_s32::<2>(x1, d1h, a);
            let x1 = vdotq_laneq_s32::<3>(x1, d3h, a);
            f0[t] = vfmaq_f32(f0[t], vcvtq_f32_s32(x0), vmulq_n_f32(w0, av));
            f1[t] = vfmaq_f32(f1[t], vcvtq_f32_s32(x1), vmulq_n_f32(w1, av));
        }
    }
    (f0, f1)
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn gemm_nv8_chain_n<const N: usize>(data: *const u8, cols: usize, group_bytes: usize, g0: usize, g1: usize, act: &[*const i8], ad: &[*const f32], out: &[*mut f32]) {
    for g in g0..g1 {
        let (f0, f1) = nv8_group_chain::<N>(data.add(g * group_bytes), cols, act, ad);
        for t in 0..N {
            let o = out[t].add((g - g0) * 8);
            vst1q_f32(o, f0[t]);
            vst1q_f32(o.add(4), f1[t]);
        }
    }
}

/// Prefill twin of [`gemm_nv8_groups`] (1..=8 tokens), bit-identical, chained sdots.
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemm_nv8_groups_chain(data: *const u8, cols: usize, group_bytes: usize, g0: usize, g1: usize, act: &[*const i8], ad: &[*const f32], out: &[*mut f32]) {
    match act.len() {
        1 => gemm_nv8_chain_n::<1>(data, cols, group_bytes, g0, g1, act, ad, out),
        2 => gemm_nv8_chain_n::<2>(data, cols, group_bytes, g0, g1, act, ad, out),
        3 => gemm_nv8_chain_n::<3>(data, cols, group_bytes, g0, g1, act, ad, out),
        4 => gemm_nv8_chain_n::<4>(data, cols, group_bytes, g0, g1, act, ad, out),
        5 => gemm_nv8_chain_n::<5>(data, cols, group_bytes, g0, g1, act, ad, out),
        6 => gemm_nv8_chain_n::<6>(data, cols, group_bytes, g0, g1, act, ad, out),
        7 => gemm_nv8_chain_n::<7>(data, cols, group_bytes, g0, g1, act, ad, out),
        8 => gemm_nv8_chain_n::<8>(data, cols, group_bytes, g0, g1, act, ad, out),
        n => panic!("nv8 chain panel {n}"),
    }
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn nv8_gate_up_situ_chain_n<const N: usize>(gate: *const u8, up: *const u8, cols: usize, act: &[*const i8], ad: &[*const f32], gs: f32, beta: f32, lb: f32, dst: &[*mut f32]) {
    let (g0, g1) = nv8_group_chain::<N>(gate, cols, act, ad);
    let (u0, u1) = nv8_group_chain::<N>(up, cols, act, ad);
    for t in 0..N {
        nv8_store_situ(g0[t], u0[t], gs, beta, lb, dst[t]);
        nv8_store_situ(g1[t], u1[t], gs, beta, lb, dst[t].add(4));
    }
}

/// Prefill twin of [`nv8_gate_up_situ`] (1..=8 tokens), bit-identical, chained sdots.
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn nv8_gate_up_situ_chain(gate: *const u8, up: *const u8, cols: usize, act: &[*const i8], ad: &[*const f32], gs: f32, beta: f32, lb: f32, dst: &[*mut f32]) {
    match act.len() {
        1 => nv8_gate_up_situ_chain_n::<1>(gate, up, cols, act, ad, gs, beta, lb, dst),
        2 => nv8_gate_up_situ_chain_n::<2>(gate, up, cols, act, ad, gs, beta, lb, dst),
        3 => nv8_gate_up_situ_chain_n::<3>(gate, up, cols, act, ad, gs, beta, lb, dst),
        4 => nv8_gate_up_situ_chain_n::<4>(gate, up, cols, act, ad, gs, beta, lb, dst),
        5 => nv8_gate_up_situ_chain_n::<5>(gate, up, cols, act, ad, gs, beta, lb, dst),
        6 => nv8_gate_up_situ_chain_n::<6>(gate, up, cols, act, ad, gs, beta, lb, dst),
        7 => nv8_gate_up_situ_chain_n::<7>(gate, up, cols, act, ad, gs, beta, lb, dst),
        8 => nv8_gate_up_situ_chain_n::<8>(gate, up, cols, act, ad, gs, beta, lb, dst),
        n => panic!("nv8 situ chain panel {n}"),
    }
}

#[inline(always)]
unsafe fn fma_lane(a: float32x4_t, b: float32x4_t, v: float32x4_t, lane: usize) -> float32x4_t {
    match lane {
        0 => vfmaq_laneq_f32::<0>(a, b, v),
        1 => vfmaq_laneq_f32::<1>(a, b, v),
        2 => vfmaq_laneq_f32::<2>(a, b, v),
        _ => vfmaq_laneq_f32::<3>(a, b, v),
    }
}

/// Prefill Q8_0 rows for 1..=8 tokens (multi-panel GEMMs; decode keeps `gemm_q8_0_rows`).
/// Same per-lane math as `gemm_q8_0_rows_n`: per 32-block two vector sdots into a 4-lane
/// partial, SCVTF, one FMA with (weight scale * activation scale) into the even- or
/// odd-block accumulator, one horizontal sum per row at the end. The scale products of four
/// tokens come from ONE vector multiply of the gathered activation scales `dv`
/// (`dv[b * 8 + t]` = token t's scale of block b) by the weight scale, applied with a
/// lane-indexed FMA. That is the same IEEE product and the same FMA as the reference's
/// scalar multiply plus broadcast FMA, so every output is bit-identical.
#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn gemm_q8_0_rows_pf_n<const N: usize>(data: *const u8, row_bytes: usize, cols: usize, r0: usize, r1: usize, qs: &[*const i8], dv: *const f32, out: &[*mut f32]) {
    let nb = cols / 32;
    let mut ap = [std::ptr::null::<i8>(); N];
    for t in 0..N {
        ap[t] = qs[t];
    }
    for r in r0..r1 {
        let wp = data.add(r * row_bytes);
        let mut acc0 = [vdupq_n_f32(0.0); N];
        let mut acc1 = [vdupq_n_f32(0.0); N];
        let mut b = 0;
        while b + 1 < nb {
            let w0 = wp.add(b * 34);
            let w1 = wp.add((b + 1) * 34);
            let wa0 = vld1q_s8(w0.add(2) as *const i8);
            let wb0 = vld1q_s8(w0.add(18) as *const i8);
            let wa1 = vld1q_s8(w1.add(2) as *const i8);
            let wb1 = vld1q_s8(w1.add(18) as *const i8);
            let sc0 = f16(*w0, *w0.add(1));
            let sc1 = f16(*w1, *w1.add(1));
            let m0 = vmulq_n_f32(vld1q_f32(dv.add(b * 8)), sc0);
            let m1 = vmulq_n_f32(vld1q_f32(dv.add((b + 1) * 8)), sc1);
            let (m0h, m1h) = if N > 4 { (vmulq_n_f32(vld1q_f32(dv.add(b * 8 + 4)), sc0), vmulq_n_f32(vld1q_f32(dv.add((b + 1) * 8 + 4)), sc1)) } else { (m0, m1) };
            for t in 0..N {
                let d0 = q8_dots(wa0, wb0, ap[t].add(b * 32));
                let d1 = q8_dots(wa1, wb1, ap[t].add((b + 1) * 32));
                let (ma, mb) = if t < 4 { (m0, m1) } else { (m0h, m1h) };
                acc0[t] = fma_lane(acc0[t], vcvtq_f32_s32(d0), ma, t & 3);
                acc1[t] = fma_lane(acc1[t], vcvtq_f32_s32(d1), mb, t & 3);
            }
            b += 2;
        }
        if b < nb {
            let w0 = wp.add(b * 34);
            let wa0 = vld1q_s8(w0.add(2) as *const i8);
            let wb0 = vld1q_s8(w0.add(18) as *const i8);
            let sc0 = f16(*w0, *w0.add(1));
            let m0 = vmulq_n_f32(vld1q_f32(dv.add(b * 8)), sc0);
            let m0h = if N > 4 { vmulq_n_f32(vld1q_f32(dv.add(b * 8 + 4)), sc0) } else { m0 };
            for t in 0..N {
                let d0 = q8_dots(wa0, wb0, ap[t].add(b * 32));
                let ma = if t < 4 { m0 } else { m0h };
                acc0[t] = fma_lane(acc0[t], vcvtq_f32_s32(d0), ma, t & 3);
            }
        }
        for t in 0..N {
            *out[t].add(r - r0) = vaddvq_f32(vaddq_f32(acc0[t], acc1[t]));
        }
    }
}

/// Prefill twin of [`gemm_q8_0_rows`] for 1..=8 tokens, bit-identical (see
/// `gemm_q8_0_rows_pf_n`). Gathers the activation scales once per call.
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemm_q8_0_rows_pf(data: *const u8, row_bytes: usize, cols: usize, r0: usize, r1: usize, qs: &[*const i8], ds: &[*const f32], out: &[*mut f32]) {
    let nb = cols / 32;
    let n = qs.len();
    let mut dv = vec![0f32; nb * 8];
    for b in 0..nb {
        for t in 0..n {
            dv[b * 8 + t] = *ds[t].add(b);
        }
    }
    gemm_q8_0_rows_pf_dv(data, row_bytes, cols, r0, r1, qs, dv.as_ptr(), out);
}

/// [`gemm_q8_0_rows_pf`] with the activation scales already gathered: `dv[b * 8 + t]` is
/// token t's scale of block b (`cols / 32` blocks, 8 floats each). Same bits.
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemm_q8_0_rows_pf_dv(data: *const u8, row_bytes: usize, cols: usize, r0: usize, r1: usize, qs: &[*const i8], dp: *const f32, out: &[*mut f32]) {
    match qs.len() {
        1 => gemm_q8_0_rows_pf_n::<1>(data, row_bytes, cols, r0, r1, qs, dp, out),
        2 => gemm_q8_0_rows_pf_n::<2>(data, row_bytes, cols, r0, r1, qs, dp, out),
        3 => gemm_q8_0_rows_pf_n::<3>(data, row_bytes, cols, r0, r1, qs, dp, out),
        4 => gemm_q8_0_rows_pf_n::<4>(data, row_bytes, cols, r0, r1, qs, dp, out),
        5 => gemm_q8_0_rows_pf_n::<5>(data, row_bytes, cols, r0, r1, qs, dp, out),
        6 => gemm_q8_0_rows_pf_n::<6>(data, row_bytes, cols, r0, r1, qs, dp, out),
        7 => gemm_q8_0_rows_pf_n::<7>(data, row_bytes, cols, r0, r1, qs, dp, out),
        8 => gemm_q8_0_rows_pf_n::<8>(data, row_bytes, cols, r0, r1, qs, dp, out),
        n => panic!("q8 pf panel {n}"),
    }
}

// ---------------------------------------------------------------------------------------
// BF16 weights x several tokens, tokens in lanes (w23). The reference for a BF16 row is the
// scalar chain of `kernels::dot_row_scalar`: s = +0.0, then s = s + w[i] * x[i] in column
// order, a separate multiply and add per column (Rust never fuses them). One scalar chain is
// bound by the add latency (~2 cycles per column on the A76), and the prefill projections
// (the attention sink, 6 rows per rank, and the k/v conv-tap projections, 32 rows) ran it per
// (row, token). Here lane t of an accumulator is token t's chain: per column the same IEEE
// product (multiplication commutes) and the same add, in the same order, so every output is
// bit-identical, while 4-8 tokens and 4 rows run in parallel.
// ---------------------------------------------------------------------------------------

#[inline(always)]
unsafe fn mul_lane(x: float32x4_t, w: float32x4_t, lane: usize) -> float32x4_t {
    match lane {
        0 => vmulq_laneq_f32::<0>(x, w),
        1 => vmulq_laneq_f32::<1>(x, w),
        2 => vmulq_laneq_f32::<2>(x, w),
        _ => vmulq_laneq_f32::<3>(x, w),
    }
}

/// R rows starting at `r` x Q token quads. `xt` holds the transposed activations,
/// `xt[(q * cols + i) * 4 + lane]` = token `4q + lane`, column i.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn bf16_tok_tile<const R: usize, const Q: usize>(data: *const u8, row_bytes: usize, cols: usize, r: usize, xt: *const f32, n: usize, out: &[*mut f32], ro: usize) {
    let mut wp = [std::ptr::null::<u16>(); R];
    for j in 0..R {
        wp[j] = data.add((r + j) * row_bytes) as *const u16;
    }
    let mut acc = [[vdupq_n_f32(0.0); Q]; R];
    let mut i = 0;
    while i + 4 <= cols {
        let mut w = [vdupq_n_f32(0.0); R];
        for j in 0..R {
            w[j] = vreinterpretq_f32_u32(vshll_n_u16::<16>(vld1_u16(wp[j].add(i))));
        }
        for k in 0..4 {
            for q in 0..Q {
                let xv = vld1q_f32(xt.add((q * cols + i + k) * 4));
                for j in 0..R {
                    acc[j][q] = vaddq_f32(acc[j][q], mul_lane(xv, w[j], k));
                }
            }
        }
        i += 4;
    }
    while i < cols {
        for q in 0..Q {
            let xv = vld1q_f32(xt.add((q * cols + i) * 4));
            for j in 0..R {
                let wv = vdupq_n_f32(f32::from_bits((*wp[j].add(i) as u32) << 16));
                acc[j][q] = vaddq_f32(acc[j][q], vmulq_f32(xv, wv));
            }
        }
        i += 1;
    }
    for j in 0..R {
        for q in 0..Q {
            let mut lanes = [0f32; 4];
            vst1q_f32(lanes.as_mut_ptr(), acc[j][q]);
            for l in 0..4 {
                let t = q * 4 + l;
                if t < n {
                    *out[t].add(r + j - ro) = lanes[l];
                }
            }
        }
    }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn bf16_tok_rows<const Q: usize>(data: *const u8, row_bytes: usize, cols: usize, r0: usize, r1: usize, xt: *const f32, n: usize, out: &[*mut f32]) {
    let mut r = r0;
    while r + 4 <= r1 {
        bf16_tok_tile::<4, Q>(data, row_bytes, cols, r, xt, n, out, r0);
        r += 4;
    }
    while r < r1 {
        bf16_tok_tile::<1, Q>(data, row_bytes, cols, r, xt, n, out, r0);
        r += 1;
    }
}

/// BF16 rows `r0..r1` x 1..=8 tokens, tokens in lanes; bit-identical to `dot_row_scalar`
/// (BF16) per (row, token). `xs[t]` is token t's bf16-rounded activation (`Xq::bf`, `cols`
/// floats); `out[t] + (r - r0)` receives row r of token t. Padding lanes compute zeros that
/// are never stored.
#[target_feature(enable = "neon")]
pub unsafe fn gemm_bf16_tok(data: *const u8, row_bytes: usize, cols: usize, r0: usize, r1: usize, xs: &[*const f32], out: &[*mut f32]) {
    let n = xs.len();
    assert!((1..=8).contains(&n) && out.len() >= n, "bf16 tok panel {n}");
    if r0 >= r1 {
        return;
    }
    let nq = (n + 3) / 4;
    let mut xt = vec![0f32; nq * cols * 4];
    for t in 0..n {
        let (q, l) = (t / 4, t % 4);
        let x = xs[t];
        let base = q * cols * 4 + l;
        for i in 0..cols {
            *xt.get_unchecked_mut(base + i * 4) = *x.add(i);
        }
    }
    if nq == 1 {
        bf16_tok_rows::<1>(data, row_bytes, cols, r0, r1, xt.as_ptr(), n, out);
    } else {
        bf16_tok_rows::<2>(data, row_bytes, cols, r0, r1, xt.as_ptr(), n, out);
    }
}

/// `kernels::quantize_q8_0_into` for `nb` 32-blocks, bit-identical: amax by FMAXNM over |x|
/// (max is exact in any order and ignores NaN like `f32::max`), the same scalar scale and
/// reciprocal, then per element FMUL by the reciprocal, FRINTA (round half away from zero =
/// `f32::round`), FCVTZS and two saturating narrows (= the saturating `as i8`, NaN -> 0).
#[target_feature(enable = "neon")]
pub unsafe fn quantize_q8_0_blocks(x: *const f32, nb: usize, qs: *mut i8, d: *mut f32) {
    for b in 0..nb {
        let p = x.add(b * 32);
        let mut v = [vdupq_n_f32(0.0); 8];
        for k in 0..8 {
            v[k] = vld1q_f32(p.add(4 * k));
        }
        let m01 = vmaxnmq_f32(vabsq_f32(v[0]), vabsq_f32(v[1]));
        let m23 = vmaxnmq_f32(vabsq_f32(v[2]), vabsq_f32(v[3]));
        let m45 = vmaxnmq_f32(vabsq_f32(v[4]), vabsq_f32(v[5]));
        let m67 = vmaxnmq_f32(vabsq_f32(v[6]), vabsq_f32(v[7]));
        let m = vmaxnmvq_f32(vmaxnmq_f32(vmaxnmq_f32(m01, m23), vmaxnmq_f32(m45, m67)));
        let amax = 0f32.max(m);
        let dd = amax / 127.0;
        let id = if dd != 0.0 { 1.0 / dd } else { 0.0 };
        *d.add(b) = half::f16::from_f32(dd).to_f32();
        let mut q = [vdupq_n_s32(0); 8];
        for k in 0..8 {
            q[k] = vcvtq_s32_f32(vrndaq_f32(vmulq_n_f32(v[k], id)));
        }
        let h0 = vcombine_s16(vqmovn_s32(q[0]), vqmovn_s32(q[1]));
        let h1 = vcombine_s16(vqmovn_s32(q[2]), vqmovn_s32(q[3]));
        let h2 = vcombine_s16(vqmovn_s32(q[4]), vqmovn_s32(q[5]));
        let h3 = vcombine_s16(vqmovn_s32(q[6]), vqmovn_s32(q[7]));
        let o = qs.add(b * 32);
        vst1q_s8(o, vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)));
        vst1q_s8(o.add(16), vcombine_s8(vqmovn_s16(h2), vqmovn_s16(h3)));
    }
}

/// Bench-only: instruction throughput probes. Returns a value so the loop is kept.
/// kind 0: SDOT by element, 8 independent accumulators. 1: SDOT vector form, same.
/// 2: SDOT + SCVTF + FMUL + FMLA (one token's tail per row quad), 8 independent chains.
/// 3: TBL + AND + USHR (the nibble decode), 8 independent streams.
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn probe(kind: u32, iters: usize) -> f32 {
    let a = vdupq_n_s8(3);
    let b = vdupq_n_s8(5);
    let mut acc = [vdupq_n_s32(0); 8];
    let mut f = [vdupq_n_f32(0.0); 8];
    let w = vdupq_n_f32(1.0000001);
    let mut m = [vdupq_n_f32(1e-9); 8];
    let lut = vld1q_s8(crate::mat::KVALUES.as_ptr());
    let m4 = vdupq_n_u8(0x0F);
    let mut u = [vdupq_n_u8(7); 8];
    for _ in 0..iters {
        match kind {
            0 => {
                for k in 0..8 {
                    acc[k] = vdotq_laneq_s32::<1>(acc[k], a, b);
                }
            }
            1 => {
                for k in 0..8 {
                    acc[k] = vdotq_s32(acc[k], a, b);
                }
            }
            2 => {
                for k in 0..8 {
                    acc[k] = vdotq_laneq_s32::<1>(acc[k], a, b);
                    m[k] = vmulq_f32(m[k], w);
                    f[k] = vfmaq_f32(f[k], vcvtq_f32_s32(acc[k]), m[k]);
                }
            }
            _ => {
                for k in 0..8 {
                    let x = vreinterpretq_u8_s8(vqtbl1q_s8(lut, vandq_u8(u[k], m4)));
                    u[k] = vreinterpretq_u8_s8(vqtbl1q_s8(lut, vshrq_n_u8::<4>(x)));
                }
            }
        }
    }
    let mut s = 0f32;
    for k in 0..8 {
        s += vaddvq_f32(f[k]) + vaddvq_f32(m[k]) + vaddvq_s32(acc[k]) as f32 + vaddvq_u8(u[k]) as f32;
    }
    s
}

#[cfg(test)]
pub unsafe fn dot_q8_0_legacy(w: &[u8], qs: &[i8], d: &[f32]) -> f32 {
    let nb = d.len();
    let wp = w.as_ptr();
    let xp = qs.as_ptr();
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut b = 0;
    while b + 1 < nb {
        let w0 = wp.add(b * 34);
        let w1 = wp.add((b + 1) * 34);
        let x0 = xp.add(b * 32);
        let x1 = xp.add((b + 1) * 32);
        let s0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w0.add(2) as *const i8), vld1q_s8(x0)), vld1q_s8(w0.add(18) as *const i8), vld1q_s8(x0.add(16)));
        let s1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w1.add(2) as *const i8), vld1q_s8(x1)), vld1q_s8(w1.add(18) as *const i8), vld1q_s8(x1.add(16)));
        acc0 = vfmaq_n_f32(acc0, vcvtq_f32_s32(s0), f16(*w0, *w0.add(1)) * *d.get_unchecked(b));
        acc1 = vfmaq_n_f32(acc1, vcvtq_f32_s32(s1), f16(*w1, *w1.add(1)) * *d.get_unchecked(b + 1));
        b += 2;
    }
    if b < nb {
        let w0 = wp.add(b * 34);
        let x0 = xp.add(b * 32);
        let s0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w0.add(2) as *const i8), vld1q_s8(x0)), vld1q_s8(w0.add(18) as *const i8), vld1q_s8(x0.add(16)));
        acc0 = vfmaq_n_f32(acc0, vcvtq_f32_s32(s0), f16(*w0, *w0.add(1)) * *d.get_unchecked(b));
    }
    vaddvq_f32(vaddq_f32(acc0, acc1))
}

#[cfg(test)]
pub unsafe fn dot_bf16w_legacy(w: &[u8], x: &[f32]) -> f32 {
    let n = x.len();
    let wp = w.as_ptr() as *const u16;
    let xp = x.as_ptr();
    let mut a0 = vdupq_n_f32(0.0);
    let mut a1 = vdupq_n_f32(0.0);
    let mut i = 0;
    while i + 8 <= n {
        let h = vld1q_u16(wp.add(i));
        let lo = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(h)));
        let hi = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_high_u16(h)));
        a0 = vfmaq_f32(a0, lo, vld1q_f32(xp.add(i)));
        a1 = vfmaq_f32(a1, hi, vld1q_f32(xp.add(i + 4)));
        i += 8;
    }
    let mut s = vaddvq_f32(vaddq_f32(a0, a1));
    while i < n {
        s += f32::from_bits((*wp.add(i) as u32) << 16) * *xp.add(i);
        i += 1;
    }
    s
}

#[cfg(test)]
mod tiled_tests {
    use super::*;

    /// The row-tiled BF16W kernel equals the row kernel bit for bit: 1-4 tokens, odd row
    /// ranges (tile remainders), column counts with and without an 8-column tail.
    #[test]
    fn bf16w_tiled_matches_rows() {
        let mut st = 0x1234_5678u32;
        let mut rnd = || {
            st = st.wrapping_mul(1664525).wrapping_add(1013904223);
            ((st >> 8) & 0x00ff_ffff) as f32 / 16_777_216.0 - 0.5
        };
        for (rows, cols) in [(64usize, 4608usize), (37, 64), (9, 21), (5, 8), (16, 3)] {
            let w: Vec<u16> = (0..rows * cols).map(|_| (rnd().to_bits() >> 16) as u16).collect();
            let xs: Vec<Vec<f32>> = (0..4).map(|_| (0..cols).map(|_| rnd() * 4.0).collect()).collect();
            let rb = cols * 2;
            for n in 1..=4 {
                for (r0, r1) in [(0, rows), (1, rows), (rows / 3, rows - 1), (2, 3.min(rows))] {
                    if r0 >= r1 {
                        continue;
                    }
                    let xp: Vec<*const f32> = xs[..n].iter().map(|x| x.as_ptr()).collect();
                    let mut a = vec![vec![0f32; rows]; n];
                    let mut b = vec![vec![1f32; rows]; n];
                    let ap: Vec<*mut f32> = a.iter_mut().map(|v| v.as_mut_ptr()).collect();
                    let bp: Vec<*mut f32> = b.iter_mut().map(|v| v.as_mut_ptr()).collect();
                    unsafe {
                        gemm_bf16w_rows(w.as_ptr() as *const u8, rb, cols, r0, r1, &xp, &ap);
                        gemm_bf16w_rows_tiled(w.as_ptr() as *const u8, rb, cols, r0, r1, &xp, &bp);
                    }
                    for t in 0..n {
                        for i in 0..r1 - r0 {
                            assert_eq!(a[t][i].to_bits(), b[t][i].to_bits(), "rows={rows} cols={cols} n={n} r0={r0} t={t} i={i}");
                        }
                    }
                }
            }
        }
    }
}
