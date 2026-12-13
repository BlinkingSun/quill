//! Matrix-vector kernels. Activations are prepared once per input vector in the representation
//! each weight format consumes (exactly as ggml's CPU backend does):
//!   F32 weights  -> f32 activations
//!   BF16 weights -> activations rounded to bf16
//!   F16 weights  -> activations rounded to f16
//!   Q8_0 / NVFP4 -> activations quantized to Q8_0 (32-element blocks, f16 scale)
//! The scalar code here is the reference; `neon` holds the fast aarch64 paths.

use crate::mat::{bf16_to_f32, f16_to_f32, Fmt, Mat, KVALUES};
use std::sync::OnceLock;

pub fn ue4m3_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(crate::mat::ue4m3_table)
}

/// An input vector prepared for matrix-vector products.
#[derive(Default, Clone)]
pub struct Xq {
    pub f: Vec<f32>,
    pub q8s: Vec<i8>,
    pub q8d: Vec<f32>,
    pub bf: Vec<f32>,
    pub h: Vec<f32>,
    has_q8: bool,
    has_bf: bool,
    has_h: bool,
}

impl Xq {
    pub fn new() -> Xq {
        Xq::default()
    }
    pub fn set(&mut self, x: &[f32]) {
        self.f.clear();
        self.f.extend_from_slice(x);
        self.has_q8 = false;
        self.has_bf = false;
        self.has_h = false;
    }
    pub fn len(&self) -> usize {
        self.f.len()
    }
    /// Float activation of length `n` to be written in place (old contents stay until
    /// overwritten; nothing is zero-filled when the length already matches). Clears the
    /// prepared forms like [`Xq::set`], so the next `prepare` rebuilds them.
    pub fn f_mut(&mut self, n: usize) -> &mut [f32] {
        if self.f.len() != n {
            self.f.resize(n, 0.0);
        }
        self.has_q8 = false;
        self.has_bf = false;
        self.has_h = false;
        &mut self.f
    }
    /// Make the representation needed by `fmt` available.
    /// Float activation plus its Q8_0 form, marked prepared so a later `prepare` does not requantize.
    pub fn alloc_q8(&mut self, n: usize) {
        assert!(n % 32 == 0, "Q8_0 activation length {n}");
        self.f.clear();
        self.f.resize(n, 0.0);
        self.q8s.resize(n, 0);
        self.q8d.resize(n / 32, 0.0);
        self.has_q8 = true;
        self.has_bf = false;
        self.has_h = false;
    }

    pub fn prepare(&mut self, fmt: Fmt) {
        match fmt {
            Fmt::F32 | Fmt::BF16W => {}
            Fmt::BF16 => {
                if !self.has_bf {
                    self.bf.clear();
                    self.bf.extend(self.f.iter().map(|&v| bf16_to_f32(half::bf16::from_f32(v).to_bits())));
                    self.has_bf = true;
                }
            }
            Fmt::F16 => {
                if !self.has_h {
                    self.h.clear();
                    self.h.extend(self.f.iter().map(|&v| half::f16::from_f32(v).to_f32()));
                    self.has_h = true;
                }
            }
            Fmt::Q8_0 | Fmt::Nv16 | Fmt::Nv8 | Fmt::Q8x8 => {
                if !self.has_q8 {
                    quantize_q8_0(&self.f, &mut self.q8s, &mut self.q8d);
                    self.has_q8 = true;
                }
            }
        }
    }
}

/// ggml quantize_row_q8_0_ref: d = amax/127 (stored as f16), q = round(x / d)
pub fn quantize_q8_0(x: &[f32], qs: &mut Vec<i8>, d: &mut Vec<f32>) {
    assert!(x.len() % 32 == 0, "Q8_0 activation length {} not a multiple of 32", x.len());
    qs.resize(x.len(), 0);
    d.resize(x.len() / 32, 0.0);
    quantize_q8_0_into(x, qs, d);
}

pub fn quantize_q8_0_into(x: &[f32], qs: &mut [i8], d: &mut [f32]) {
    assert!(x.len() % 32 == 0 && qs.len() >= x.len() && d.len() >= x.len() / 32, "quantize_q8_0_into");
    #[cfg(target_arch = "aarch64")]
    {
        // Same bits as the scalar loop below (see `neon::quantize_q8_0_blocks`).
        unsafe { crate::neon::quantize_q8_0_blocks(x.as_ptr(), x.len() / 32, qs.as_mut_ptr(), d.as_mut_ptr()) };
        return;
    }
    #[allow(unreachable_code)]
    quantize_q8_0_scalar(x, qs, d)
}

/// The scalar reference of [`quantize_q8_0_into`] (ggml's quantize_row_q8_0_ref).
pub fn quantize_q8_0_scalar(x: &[f32], qs: &mut [i8], d: &mut [f32]) {
    assert!(x.len() % 32 == 0 && qs.len() >= x.len() && d.len() >= x.len() / 32, "quantize_q8_0_scalar");
    let nb = x.len() / 32;
    for b in 0..nb {
        let xs = &x[b * 32..b * 32 + 32];
        let amax = xs.iter().fold(0f32, |m, &v| m.max(v.abs()));
        let dd = amax / 127.0;
        let id = if dd != 0.0 { 1.0 / dd } else { 0.0 };
        d[b] = half::f16::from_f32(dd).to_f32();
        for j in 0..32 {
            qs[b * 32 + j] = (xs[j] * id).round() as i8;
        }
    }
}

/// SiTU for one intermediate. Same operations, in the same order, as the historical expert loop:
/// scale, then `beta * tanh(g/beta) * sigmoid(g) * up` (up optionally passed through `lb * tanh(u/lb)`).
/// Not inlined into the NEON gate/up kernel: fat LTO would otherwise contract these multiplies
/// and the bits would drift from the scalar formula.
#[inline(never)]
pub fn situ_act(g_raw: f32, u_raw: f32, gs: f32, beta: f32, lb: f32) -> f32 {
    situ_act_with(g_raw, u_raw, gs, beta, lb, f32::tanh, f32::exp)
}

/// [`situ_act`]'s expression with a given tanh and exp (the tests pass the transcriptions of
/// the cluster's libm, `vmath::tanhf_ref` / `vmath::expf_ref`, to check `vmath::situ4`).
#[inline(always)]
pub fn situ_act_with(g_raw: f32, u_raw: f32, gs: f32, beta: f32, lb: f32, tanh: impl Fn(f32) -> f32, exp: impl Fn(f32) -> f32) -> f32 {
    let g = g_raw * gs;
    let u = u_raw * gs;
    let av = beta * tanh(g / beta) * crate::vmath::sigmoid_with(g, &exp);
    let uu = if lb > 0.0 { lb * tanh(u / lb) } else { u };
    av * uu
}

#[inline]
pub fn dot_row(fmt: Fmt, w: &[u8], x: &Xq) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        match fmt {
            Fmt::Q8_0 => return unsafe { crate::neon::dot_q8_0(w, &x.q8s, &x.q8d) },
            Fmt::Nv16 => return unsafe { crate::neon::dot_nv16(w, &x.q8s, &x.q8d, ue4m3_lut()) },
            Fmt::BF16W => return unsafe { crate::neon::dot_bf16w(w, &x.f) },
            _ => {}
        }
    }
    dot_row_scalar(fmt, w, x)
}

pub fn dot_row_scalar(fmt: Fmt, w: &[u8], x: &Xq) -> f32 {
    match fmt {
        Fmt::Nv8 | Fmt::Q8x8 => unreachable!("repacked formats use group kernels"),
        Fmt::F32 => {
            let mut s = 0f32;
            for (i, &xv) in x.f.iter().enumerate() {
                s += f32::from_le_bytes(w[i * 4..i * 4 + 4].try_into().unwrap()) * xv;
            }
            s
        }
        Fmt::BF16W => {
            let mut s = 0f32;
            for (i, &xv) in x.f.iter().enumerate() {
                s += bf16_to_f32(u16::from_le_bytes([w[i * 2], w[i * 2 + 1]])) * xv;
            }
            s
        }
        Fmt::BF16 => {
            let mut s = 0f32;
            for (i, &xv) in x.bf.iter().enumerate() {
                s += bf16_to_f32(u16::from_le_bytes([w[i * 2], w[i * 2 + 1]])) * xv;
            }
            s
        }
        Fmt::F16 => {
            let mut s = 0f32;
            for (i, &xv) in x.h.iter().enumerate() {
                s += f16_to_f32(u16::from_le_bytes([w[i * 2], w[i * 2 + 1]])) * xv;
            }
            s
        }
        Fmt::Q8_0 => {
            let mut s = 0f32;
            for b in 0..x.q8d.len() {
                let blk = &w[b * 34..b * 34 + 34];
                let wd = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let xs = &x.q8s[b * 32..b * 32 + 32];
                let mut si = 0i32;
                for j in 0..32 {
                    si += (blk[2 + j] as i8 as i32) * (xs[j] as i32);
                }
                s += si as f32 * (wd * x.q8d[b]);
            }
            s
        }
        Fmt::Nv16 => {
            let lut = ue4m3_lut();
            let mut s = 0f32;
            for sb in 0..x.q8s.len() / 16 {
                let u = &w[sb * 9..sb * 9 + 9];
                let xs = &x.q8s[sb * 16..sb * 16 + 16];
                let (mut lo, mut hi) = (0i32, 0i32);
                for j in 0..8 {
                    lo += KVALUES[(u[1 + j] & 0xF) as usize] as i32 * xs[j] as i32;
                    hi += KVALUES[(u[1 + j] >> 4) as usize] as i32 * xs[j + 8] as i32;
                }
                s += x.q8d[sb / 2] * lut[u[0] as usize] * (lo + hi) as f32;
            }
            s
        }
    }
}

/// out[r - r0] = W[r] . x for r in r0..r1. `x` must be prepared for `w.fmt`.
/// This is the T=1 call of the multi-token GEMM, so batch and decode share one accumulation order.
pub fn matvec_range(w: &Mat, x: &Xq, out: &mut [f32], r0: usize, r1: usize) {
    debug_assert_eq!(w.cols, x.len());
    crate::gemm::gemm_range(w, std::slice::from_ref(x), out.as_mut_ptr(), out.len().max(1), r0, r1);
}

/// Convenience: prepare and multiply the whole matrix.
pub fn matvec(w: &Mat, x: &mut Xq, out: &mut [f32]) {
    assert_eq!(w.cols, x.len(), "matvec: {}x{} matrix vs {}-vector", w.rows, w.cols, x.len());
    assert!(out.len() >= w.rows);
    x.prepare(w.fmt);
    matvec_range(w, x, &mut out[..w.rows], 0, w.rows);
}

pub fn rms_norm(x: &[f32], w: Option<&[f32]>, eps: f32, out: &mut [f32]) {
    let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let scale = 1.0 / (ss + eps).sqrt();
    match w {
        Some(w) => {
            for i in 0..x.len() {
                out[i] = x[i] * scale * w[i];
            }
        }
        None => {
            for i in 0..x.len() {
                out[i] = x[i] * scale;
            }
        }
    }
}

pub fn rms_norm_inplace(x: &mut [f32], w: Option<&[f32]>, eps: f32) {
    let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let scale = 1.0 / (ss + eps).sqrt();
    match w {
        Some(w) => x.iter_mut().zip(w).for_each(|(v, &g)| *v = *v * scale * g),
        None => x.iter_mut().for_each(|v| *v *= scale),
    }
}

// --- rms_norm in pieces (w30) --------------------------------------------------------------
// The replicated prefill phases compute a vector's rms scale where the vector is produced (in
// cache) and apply it where it is consumed, instead of a separate normalizing pass over DRAM.
// Each piece is exactly rms_norm's arithmetic: the sum of squares is ONE serial chain in
// element order (`acc + x*x`, each product and each sum rounded, no FMA: Rust never contracts
// and does not reassociate float adds), the scale is `1 / sqrt(ss / len + eps)`, and the
// application is `x * scale` (no weight) or `(x * scale) * w`. The tests compare every piece
// with rms_norm / rms_norm_inplace bit for bit.

/// rms_norm's sum of squares: one serial chain in element order.
#[inline]
pub fn sum_sq(x: &[f32]) -> f32 {
    x.iter().map(|v| v * v).sum::<f32>()
}

/// rms_norm's scale for the sum of squares `ss` of `len` elements.
#[inline]
pub fn rms_scale(ss: f32, len: usize, eps: f32) -> f32 {
    let ms = ss / len as f32;
    1.0 / (ms + eps).sqrt()
}

/// [`sum_sq`] of up to 4 vectors of `n` floats each, `out[j]` for `xs[j]`. Each chain is
/// sum_sq's, in element order; the NEON path runs the 4 chains in the 4 lanes of one
/// accumulator (a 4x4 transpose of the squares feeds lane j the squares of vector j in order),
/// so one vector's chain costs about what 4 do. A single chain is bound by the add latency
/// (~2 cycles per element on the A76), which made a d = 2304 norm ~1.6 us.
pub fn sum_sq_multi(xs: &[*const f32], n: usize, out: &mut [f32]) {
    let k = xs.len();
    assert!(k <= 4 && out.len() >= k);
    if k == 0 {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        // Missing vectors repeat vector 0; their lanes are discarded.
        let p = [xs[0], xs[if k > 1 { 1 } else { 0 }], xs[if k > 2 { 2 } else { 0 }], xs[if k > 3 { 3 } else { 0 }]];
        // -0.0: std's neutral element for f32 Sum (any +-0 start gives the same bits here,
        // because a square is never -0.0).
        let mut s = vdupq_n_f32(-0.0);
        let n4 = n / 4 * 4;
        let mut i = 0;
        while i < n4 {
            let q0 = vld1q_f32(p[0].add(i));
            let q1 = vld1q_f32(p[1].add(i));
            let q2 = vld1q_f32(p[2].add(i));
            let q3 = vld1q_f32(p[3].add(i));
            let q0 = vmulq_f32(q0, q0);
            let q1 = vmulq_f32(q1, q1);
            let q2 = vmulq_f32(q2, q2);
            let q3 = vmulq_f32(q3, q3);
            // column e = [q0[e], q1[e], q2[e], q3[e]]
            let t0 = vtrn1q_f32(q0, q1);
            let t1 = vtrn2q_f32(q0, q1);
            let t2 = vtrn1q_f32(q2, q3);
            let t3 = vtrn2q_f32(q2, q3);
            let c0 = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
            let c1 = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
            let c2 = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
            let c3 = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
            s = vaddq_f32(s, c0);
            s = vaddq_f32(s, c1);
            s = vaddq_f32(s, c2);
            s = vaddq_f32(s, c3);
            i += 4;
        }
        let mut acc = [0f32; 4];
        vst1q_f32(acc.as_mut_ptr(), s);
        for j in 0..k {
            let mut a = acc[j];
            for e in n4..n {
                let v = *xs[j].add(e);
                a += v * v;
            }
            out[j] = a;
        }
        return;
    }
    #[allow(unreachable_code)]
    for j in 0..k {
        out[j] = sum_sq(unsafe { std::slice::from_raw_parts(xs[j], n) });
    }
}

/// `out[i] = x[i] * scale`: rms_norm's application without a weight.
#[inline]
pub fn scale_into(x: &[f32], scale: f32, out: &mut [f32]) {
    let n = x.len();
    let out = &mut out[..n];
    for i in 0..n {
        out[i] = x[i] * scale;
    }
}

/// `x[i] = (x[i] * scale) * w[i]`: rms_norm_inplace's application with a weight.
#[inline]
pub fn scale_w_inplace(x: &mut [f32], scale: f32, w: &[f32]) {
    x.iter_mut().zip(w).for_each(|(v, &g)| *v = *v * scale * g);
}

/// `out[i] = (x[i] * scale) * w[i]`: rms_norm's application with a weight.
#[inline]
pub fn scale_w_into(x: &[f32], scale: f32, w: &[f32], out: &mut [f32]) {
    let n = x.len();
    let (w, out) = (&w[..n], &mut out[..n]);
    for i in 0..n {
        out[i] = x[i] * scale * w[i];
    }
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Fine-interleaved partition: thread t of n handles row groups of 8 in chunks of `k` groups,
/// round-robin (t*k, (t+n)*k, ...), so all threads stream through neighbouring DRAM pages.
/// `out` is the full output vector. Only for repacked (8-row group) formats or rows % 8 == 0.
pub fn matvec_interleaved(w: &Mat, x: &Xq, out: *mut f32, t: usize, n: usize, k: usize) {
    let groups = w.rows / 8;
    let mut g = t * k;
    while g < groups {
        let g1 = (g + k).min(groups);
        let o = unsafe { std::slice::from_raw_parts_mut(out.add(g * 8), (g1 - g) * 8) };
        matvec_range(w, x, o, g * 8, g1 * 8);
        g += n * k;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn f(&mut self) -> f32 {
            (self.next() % 2_000_001) as f32 / 1_000_000.0 - 1.0
        }
    }

    /// Blocks that exercise every branch of the quantizer: random scales over many decades,
    /// all-zero and signed-zero blocks, exact .5 ties of x * id, one huge element, NaN and
    /// infinities, subnormals.
    fn quant_cases(rng: &mut Rng) -> Vec<f32> {
        let mut v = Vec::new();
        for k in 0..64 {
            let scale = 10f32.powi((k % 13) as i32 - 6);
            for _ in 0..32 {
                v.push(rng.f() * scale);
            }
        }
        v.extend(std::iter::repeat(0.0f32).take(32));
        v.extend((0..32).map(|i| if i % 2 == 0 { -0.0f32 } else { 0.0 }));
        // amax 127 -> id 1: x = k + 0.5 rounds away from zero.
        v.extend((0..32).map(|i| if i == 0 { 127.0 } else { (i as f32 - 16.0) + 0.5 }));
        v.extend((0..32).map(|i| if i == 5 { 3.0e38 } else { rng.f() }));
        v.extend((0..32).map(|i| if i == 7 { f32::NAN } else { rng.f() * 4.0 }));
        v.extend((0..32).map(|_| f32::NAN));
        v.extend((0..32).map(|i| if i == 3 { f32::INFINITY } else if i == 9 { f32::NEG_INFINITY } else { rng.f() }));
        v.extend((0..32).map(|i| f32::from_bits(1 + i as u32 * 977) * if i % 3 == 0 { -1.0 } else { 1.0 }));
        v
    }

    /// The NEON quantizer equals ggml's scalar reference bit for bit.
    #[test]
    fn quantize_matches_scalar_reference() {
        let mut rng = Rng(0x5eed_1234);
        for _ in 0..20 {
            let x = quant_cases(&mut rng);
            let nb = x.len() / 32;
            let (mut qa, mut da) = (vec![0i8; x.len()], vec![0f32; nb]);
            let (mut qb, mut db) = (vec![1i8; x.len()], vec![1f32; nb]);
            quantize_q8_0_into(&x, &mut qa, &mut da);
            quantize_q8_0_scalar(&x, &mut qb, &mut db);
            assert_eq!(qa, qb, "q8 values");
            for b in 0..nb {
                assert_eq!(da[b].to_bits(), db[b].to_bits(), "scale of block {b}");
            }
        }
    }

    fn same(a: f32, b: f32) -> bool {
        a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
    }

    /// One vector of `n` values: random, with optional special values at fixed spots.
    fn norm_case(rng: &mut Rng, n: usize, kind: usize) -> Vec<f32> {
        let mut v: Vec<f32> = (0..n).map(|_| rng.f() * 3.0).collect();
        match kind {
            1 => v.iter_mut().for_each(|x| *x *= 1e-41), // all denormal
            2 => v.iter_mut().for_each(|x| *x = 0.0),
            3 => v.iter_mut().for_each(|x| *x = -0.0),
            4 => v[n / 2] = 2e19, // square overflows to inf -> scale 0
            5 => v[n - 1] = f32::INFINITY,
            6 => v[0] = f32::NAN,
            7 => v[n / 3] = f32::NEG_INFINITY,
            8 => v.iter_mut().for_each(|x| *x *= 1e18),
            _ => {}
        }
        v
    }

    /// The norm pieces (sum_sq, sum_sq_multi, rms_scale, scale_into, scale_w_inplace,
    /// scale_w_into) reproduce rms_norm / rms_norm_inplace bit for bit: every length 1..40,
    /// 2304 and 2311 (NEON 4-element body plus 1..3 tails), 1..4 vectors per call, random
    /// values, all-zero / -0 / denormal vectors, overflowing squares, +-Inf and NaN.
    #[test]
    fn norm_pieces_match_rms_norm() {
        let mut rng = Rng(0xa11c_e530);
        let lens: Vec<usize> = (1..=40).chain([2304, 2311]).collect();
        for &n in &lens {
            for kind in 0..9 {
                for k in 1..=4usize {
                    // Vector j gets kind (kind + j) % 9, so a call mixes special and plain chains.
                    let xs: Vec<Vec<f32>> = (0..k).map(|j| norm_case(&mut rng, n, (kind + j) % 9)).collect();
                    let w: Vec<f32> = (0..n).map(|_| rng.f() * 2.0).collect();
                    let ptrs: Vec<*const f32> = xs.iter().map(|x| x.as_ptr()).collect();
                    let mut ss = [0f32; 4];
                    sum_sq_multi(&ptrs, n, &mut ss);
                    for j in 0..k {
                        let x = &xs[j];
                        // the expression rms_norm uses, written out
                        let old_ss: f32 = x.iter().map(|v| v * v).sum::<f32>();
                        assert!(same(ss[j], old_ss) && same(sum_sq(x), old_ss), "n={n} kind={kind} k={k} j={j}: {} vs {}", ss[j], old_ss);
                        for eps in [1e-6f32, 1e-5] {
                            let scale = rms_scale(ss[j], n, eps);
                            let mut want = vec![0f32; n];
                            let mut got = vec![1f32; n];
                            rms_norm(x, None, eps, &mut want);
                            scale_into(x, scale, &mut got);
                            assert!(want.iter().zip(&got).all(|(a, b)| same(*a, *b)), "no weight n={n} kind={kind} j={j}");
                            rms_norm(x, Some(&w), eps, &mut want);
                            scale_w_into(x, scale, &w, &mut got);
                            assert!(want.iter().zip(&got).all(|(a, b)| same(*a, *b)), "weight n={n} kind={kind} j={j}");
                            let mut a = x.clone();
                            let mut b = x.clone();
                            rms_norm_inplace(&mut a, Some(&w), eps);
                            scale_w_inplace(&mut b, scale, &w);
                            assert!(a.iter().zip(&b).all(|(p, q)| same(*p, *q)), "in place n={n} kind={kind} j={j}");
                            let mut a = x.clone();
                            rms_norm_inplace(&mut a, None, eps);
                            rms_norm(x, None, eps, &mut want);
                            assert!(a.iter().zip(&want).all(|(p, q)| same(*p, *q)), "rms_norm_inplace(None) == rms_norm(None) n={n} kind={kind}");
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod bench {
    use super::*;

    /// Timing only (ignored): scalar vs NEON quantize / bf16 rounding, and the BF16 projection
    /// shapes (6 and 32 rows x 2304) for 128 tokens, one thread.
    #[test]
    #[ignore]
    fn prep_kernels_bench() {
        let x: Vec<f32> = (0..2304 * 128).map(|i| ((i * 7919) % 1000) as f32 / 333.0 - 1.5).collect();
        let t = std::time::Instant::now();
        let (mut q, mut d) = (vec![0i8; 2304], vec![0f32; 72]);
        for k in 0..128 {
            quantize_q8_0_scalar(&x[k * 2304..(k + 1) * 2304], &mut q, &mut d);
        }
        let a = t.elapsed();
        let t = std::time::Instant::now();
        for k in 0..128 {
            quantize_q8_0_into(&x[k * 2304..(k + 1) * 2304], &mut q, &mut d);
        }
        let b = t.elapsed();
        eprintln!("quantize 128 x 2304: scalar {:?} neon {:?}", a, b);
        for rows in [6usize, 32] {
            let data: Vec<u8> = (0..rows * 2304 * 2).map(|i| if i % 2 == 1 { 0x3c } else { (i * 31) as u8 }).collect();
            let m = Mat { fmt: Fmt::BF16, rows, cols: 2304, data };
            let xs: Vec<Xq> = (0..128)
                .map(|k| {
                    let mut xq = Xq::new();
                    xq.set(&x[k * 2304..(k + 1) * 2304]);
                    xq.prepare(Fmt::BF16);
                    xq
                })
                .collect();
            let mut out = vec![0f32; 128 * rows];
            let t = std::time::Instant::now();
            for (k, xq) in xs.iter().enumerate() {
                crate::gemm::gemm_range(&m, std::slice::from_ref(xq), unsafe { out.as_mut_ptr().add(k * rows) }, rows, 0, rows);
            }
            let a = t.elapsed();
            let t = std::time::Instant::now();
            crate::gemm::gemm_range(&m, &xs, out.as_mut_ptr(), rows, 0, rows);
            let b = t.elapsed();
            eprintln!("bf16 {rows}x2304 x 128 tokens: one token at a time {:?}, tokens in lanes {:?}", a, b);
        }
    }
}
