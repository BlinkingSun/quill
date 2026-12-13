//! Vector `tanhf` / `expf` that return the cluster libm's bits, for the hot loops that call
//! them once per element (loop controllers, SiTU in the experts, attention softmax, the
//! attention output gate).
//!
//! The Pis run Debian glibc 2.41-12+rpt1+deb13u2. In its libm.so.6 (aarch64):
//! - `tanhf` = `tanhf32` (0x4f560): CORE-MATH's correctly rounded tanhf (glibc 2.41
//!   sysdeps/ieee754/flt-32/s_tanhf.c). Main path: x to double, a degree-7 numerator and
//!   denominator in z = x^2 by Estrin with fused multiply-adds, z * n / d, one rounding to float.
//! - `expf` (GLIBC_2.27) = `expf32` (0x48a20): Arm optimized-routines expf (e_expf.c).
//!   Main path in double: x * 32/ln2 = k + r (frinta / fcvtas), s = 2^(k/32) from a 32-entry
//!   table plus k << 47 in the exponent, (C0 r + C1) r^2 + (C2 r + 1), times s, one rounding.
//!
//! [`tanhf_ref`] / [`expf_ref`] transcribe the machine code of those two functions operation for
//! operation, special cases included: the same constants (read from that libm.so.6 and checked
//! against the glibc sources), a fused multiply-add exactly where the binary has fmadd/fmsub and
//! separate operations where it has those, and the same roundings (frinta, fcvtas, fcvt).
//! [`tanhf4`] / [`expf4`] run the main path on 4 floats as two f64x2 halves with the same
//! operations (fcvtl, fmla, frinta, fcvtas, fcvtn: the vector forms of the same IEEE operations)
//! and hand the lanes that leave the main path to the scalar transcription (or, for the common
//! saturated cases, select the constant glibc returns).
//!
//! Proof: `quill mathcheck` compares the vector ports with the system libm (`f32::tanh` /
//! `f32::exp`, the calls the scalar loops make) for all 2^32 inputs. On the cluster the hot loops
//! use the ports ([`on`]: aarch64 Linux, unless QUILL_VMATH=0); elsewhere they keep the scalar
//! libm calls. Apple's libm is a different implementation, so the Mac stays on it and its
//! fingerprints do not move.

/// True when the hot loops use the vector ports: aarch64 Linux (the cluster), unless
/// `QUILL_VMATH=0`. Read once; a relaxed load afterwards (called once per 4 elements in places).
#[inline]
pub fn on() -> bool {
    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    {
        use std::sync::atomic::{AtomicU8, Ordering};
        static ON: AtomicU8 = AtomicU8::new(0);
        let v = ON.load(Ordering::Relaxed);
        if v != 0 {
            return v == 2;
        }
        let en = std::env::var("QUILL_VMATH").map(|s| s.trim() != "0").unwrap_or(true);
        ON.store(if en { 2 } else { 1 }, Ordering::Relaxed);
        return en;
    }
    #[allow(unreachable_code)]
    false
}

// ---------------------------------------------------------------------------------------------
// tanhf32 (CORE-MATH). Constants from libm.so.6 .rodata 0x5dc08 .. 0x5dc70, named after the
// source's cn[] (numerator) and cd[] (denominator); cn[0] = cd[0] = 1.0 (fmov #1.0).

const CN1: f64 = f64::from_bits(0x3fc30877b8b72d33); // 0x1.30877b8b72d33p-3   @0x5dc48
const CN2: f64 = f64::from_bits(0x3f7694aa09ae9e5e); // 0x1.694aa09ae9e5ep-8   @0x5dc38
const CN3: f64 = f64::from_bits(0x3f14101377abb729); // 0x1.4101377abb729p-14  @0x5dc20
const CN4: f64 = f64::from_bits(0x3e9e0392b1db0018); // 0x1.e0392b1db0018p-22  @0x5dc30
const CN5: f64 = f64::from_bits(0x3e12533756e546f7); // 0x1.2533756e546f7p-30  @0x5dc18
const CN6: f64 = f64::from_bits(0x3d6d62e5abe6ae8a); // 0x1.d62e5abe6ae8ap-41  @0x5dc10
const CN7: f64 = f64::from_bits(0x3c9b06be534182de); // 0x1.b06be534182dep-54  @0x5dc08
const CD1: f64 = f64::from_bits(0x3fded99131b0ebea); // 0x1.ed99131b0ebeap-2   @0x5dc70
const CD2: f64 = f64::from_bits(0x3fa0d27ed6c95a69); // 0x1.0d27ed6c95a69p-5   @0x5dc68
const CD3: f64 = f64::from_bits(0x3f47cbdaca0e9fcc); // 0x1.7cbdaca0e9fccp-11  @0x5dc58
const CD4: f64 = f64::from_bits(0x3edb4e60b892578e); // 0x1.b4e60b892578ep-18  @0x5dc60
const CD5: f64 = f64::from_bits(0x3e5a6f707c5c71ab); // 0x1.a6f707c5c71abp-26  @0x5dc50
const CD6: f64 = f64::from_bits(0x3dc35a8b6e2cd94c); // 0x1.35a8b6e2cd94cp-35  @0x5dc40
const CD7: f64 = f64::from_bits(0x3d0ca8230677aa01); // 0x1.ca8230677aa01p-47  @0x5dc28

/// |x| bits above this: tanhf returns +-1 (`0x82205966 < 2 * bits`, i.e. |x| > 0x1.205966p+3).
const TANH_BIG: u32 = 0x41102cb3;
/// Smallest |x| bits on the main path: biased exponent 115 (`cmp w1, #0x72; b.ls` takes <= 114).
const TANH_MAIN_LO: u32 = 115 << 23;

/// The main path of tanhf32 for |x| in [2^-12, 0x1.205966p+3], in the binary's order
/// (0x4f590 .. 0x4f650). `f64::mul_add(a, b, c)` = a*b + c fused = fmadd.
#[inline(always)]
fn tanh_main(x: f32) -> f32 {
    let z = x as f64; // fcvt d0, s0
    let z2 = z * z; // fmul d31, d0, d0
    let n6 = z2.mul_add(CN7, CN6); // fmadd d22, d31, d17, d22
    let n4 = z2.mul_add(CN5, CN4); // fmadd d26, d31, d28, d26
    let z4 = z2 * z2; // fmul d28, d31, d31
    let n2 = z2.mul_add(CN3, CN2); // fmadd d23
    let d6 = z2.mul_add(CD7, CD6); // fmadd d24
    let n4 = z4.mul_add(n6, n4); // fmadd d26, d28, d22, d26
    let n0 = z2.mul_add(CN1, 1.0); // fmadd d29, d31, d29, d30
    let d4 = z2.mul_add(CD5, CD4); // fmadd d27
    let d2 = z2.mul_add(CD3, CD2); // fmadd d25
    let z8 = z4 * z4; // fmul d21, d28, d28
    let d0 = z2.mul_add(CD1, 1.0); // fmadd d30, d31, d20, d30
    let n0 = z4.mul_add(n2, n0); // fmadd d31, d28, d23, d29
    let d4 = z4.mul_add(d6, d4); // fmadd d29, d28, d24, d27
    let d0 = z4.mul_add(d2, d0); // fmadd d30, d28, d25, d30
    let n0 = z8.mul_add(n4, n0); // fmadd d31, d21, d26, d31
    let d0 = z8.mul_add(d4, d0); // fmadd d30, d21, d29, d30
    ((z * n0) / d0) as f32 // fmul d0, d0, d31; fdiv d0, d0, d30; fcvt s0, d0
}

/// Scalar transcription of the Pi's `tanhf` (glibc 2.41 tanhf32, aarch64), every path.
pub fn tanhf_ref(x: f32) -> f32 {
    let t = x.to_bits();
    let e = (t >> 23) & 0xff;
    if e == 0xff {
        if t << 9 != 0 {
            return x + x; // NaN
        }
        return if t >> 31 == 0 { 1.0 } else { -1.0 }; // sgn[] at 0x5dc00
    }
    if e <= 0x72 {
        if e <= 0x65 {
            if t << 1 == 0 {
                return x; // +-0
            }
            // fmsub s0, s31(|x|), s0, s0: x - |x| * x, fused
            return (-x.abs()).mul_add(x, x);
        }
        // fmul s31 = x * x; fmul s31 *= -0x1.555556p-2f; fmadd s0 = s31 * x + x
        let c = f32::from_bits(0xbeaaaaab);
        let x2 = x * x;
        return (x2 * c).mul_add(x, x);
    }
    if TANH_BIG.wrapping_mul(2) < t.wrapping_shl(1) {
        // +-1 - +-0x1p-25 (rounds to +-1.0 in round-to-nearest)
        let s = t & 0x8000_0000;
        return f32::from_bits(0x3f80_0000 | s) - f32::from_bits(0x3300_0000 | s);
    }
    tanh_main(x)
}

// ---------------------------------------------------------------------------------------------
// expf32 (Arm optimized routines). Table and constants from libm.so.6 at 0x83420 (T[32]) and
// 0x83540 .. 0x83558 (InvLn2N = 32/ln2, then C0 .. C2 = the polynomial scaled by 1/32^k).

const EXP_T: [u64; 32] = [
    0x3ff0000000000000, 0x3fefd9b0d3158574, 0x3fefb5586cf9890f, 0x3fef9301d0125b51,
    0x3fef72b83c7d517b, 0x3fef54873168b9aa, 0x3fef387a6e756238, 0x3fef1e9df51fdee1,
    0x3fef06fe0a31b715, 0x3feef1a7373aa9cb, 0x3feedea64c123422, 0x3feece086061892d,
    0x3feebfdad5362a27, 0x3feeb42b569d4f82, 0x3feeab07dd485429, 0x3feea47eb03a5585,
    0x3feea09e667f3bcd, 0x3fee9f75e8ec5f74, 0x3feea11473eb0187, 0x3feea589994cce13,
    0x3feeace5422aa0db, 0x3feeb737b0cdc5e5, 0x3feec49182a3f090, 0x3feed503b23e255d,
    0x3feee89f995ad3ad, 0x3feeff76f2fb5e47, 0x3fef199bdd85529c, 0x3fef3720dcef9069,
    0x3fef5818dcfba487, 0x3fef7c97337b9b5f, 0x3fefa4afa2a490da, 0x3fefd0765b6e4540,
];
const EXP_INVLN2N: f64 = f64::from_bits(0x40471547652b82fe); // 0x1.71547652b82fep+5  [+0x120]
const EXP_C0: f64 = f64::from_bits(0x3ebc6af84b912394); // 0x1.c6af84b912394p-20 [+0x128]
const EXP_C1: f64 = f64::from_bits(0x3f2ebfce50fac4f3); // 0x1.ebfce50fac4f3p-13 [+0x130]
const EXP_C2: f64 = f64::from_bits(0x3f962e42ff0c52d6); // 0x1.62e42ff0c52d6p-6  [+0x138]

/// x > 0x1.62e42ep6 (log 2^128): overflow, +inf.
const EXP_OFLOW: u32 = 0x42b17217;
/// x < -0x1.9fe368p6 (log 2^-150): +0.
const EXP_UFLOW: u32 = 0xc2cff1b4;
/// x < -0x1.9d1d9ep6 (log 2^-149): 2^-149 (__math_may_uflowf: 0x1.4p-75f squared).
const EXP_MAY_UFLOW: u32 = 0xc2ce8ecf;

/// The main path of expf32 (0x48a38 .. 0x48a80), from x already converted to double.
#[inline(always)]
fn exp_main(xd: f64) -> f32 {
    let z = xd * EXP_INVLN2N; // fmul d31, d31, d30
    let kd = z.round(); // frinta d27, d31 (ties away from zero)
    // fcvtas x1, d31: round to nearest, ties away, saturating (Rust's `as` saturates too and
    // only differs for NaN, which never reaches the main path)
    let ki = z.round() as i64;
    let r = z - kd; // fsub d31, d31, d27
    let p = EXP_C0.mul_add(r, EXP_C1); // fmadd d30, d28, d31, d30
    let y = EXP_C2.mul_add(r, 1.0); // fmadd d0, d29, d31, d0
    let r2 = r * r; // fmul d31, d31, d31
    let t = EXP_T[(ki & 31) as usize].wrapping_add((ki as u64) << 47); // ldr; add x1, x0, x1, lsl #47
    let y = p.mul_add(r2, y); // fmadd d0, d30, d31, d0
    (y * f64::from_bits(t)) as f32 // fmul d0, d0, d31; fcvt s0, d0
}

/// Scalar transcription of the Pi's `expf` (glibc 2.41 expf32, aarch64), every path.
pub fn expf_ref(x: f32) -> f32 {
    let bits = x.to_bits();
    let abstop = (bits >> 20) & 0x7ff;
    if abstop > 0x42a {
        // |x| >= 88, or inf / NaN
        if bits == 0xff80_0000 {
            return 0.0; // -inf
        }
        if abstop > 0x7f7 {
            return x + x; // +inf, NaN
        }
        if x > f32::from_bits(EXP_OFLOW) {
            return f32::INFINITY; // __math_oflowf(0): 0x1p97f * 0x1p97f
        }
        if x < f32::from_bits(EXP_UFLOW) {
            return 0.0; // __math_uflowf(0): 0x1p-95f * 0x1p-95f
        }
        if x < f32::from_bits(EXP_MAY_UFLOW) {
            return f32::from_bits(1); // __math_may_uflowf(0): 0x1.4p-75f * 0x1.4p-75f
        }
    }
    exp_main(x as f64)
}

/// `1 / (1 + exp(-x))` with a given exp: `kernels::sigmoid`'s expression.
#[inline(always)]
pub fn sigmoid_with(x: f32, exp: impl Fn(f32) -> f32) -> f32 {
    1.0 / (1.0 + exp(-x))
}

// ---------------------------------------------------------------------------------------------
// NEON ports (4 floats per call, two f64x2 halves).

#[cfg(target_arch = "aarch64")]
pub use neon_impl::*;

#[cfg(target_arch = "aarch64")]
mod neon_impl {
    use super::*;
    use std::arch::aarch64::*;

    /// tanh_main on two doubles: the same operations, lane-wise.
    #[inline(always)]
    unsafe fn tanh_main2(z: float64x2_t) -> float64x2_t {
        let one = vdupq_n_f64(1.0);
        let z2 = vmulq_f64(z, z);
        let n6 = vfmaq_f64(vdupq_n_f64(CN6), z2, vdupq_n_f64(CN7));
        let n4 = vfmaq_f64(vdupq_n_f64(CN4), z2, vdupq_n_f64(CN5));
        let z4 = vmulq_f64(z2, z2);
        let n2 = vfmaq_f64(vdupq_n_f64(CN2), z2, vdupq_n_f64(CN3));
        let d6 = vfmaq_f64(vdupq_n_f64(CD6), z2, vdupq_n_f64(CD7));
        let n4 = vfmaq_f64(n4, z4, n6);
        let n0 = vfmaq_f64(one, z2, vdupq_n_f64(CN1));
        let d4 = vfmaq_f64(vdupq_n_f64(CD4), z2, vdupq_n_f64(CD5));
        let d2 = vfmaq_f64(vdupq_n_f64(CD2), z2, vdupq_n_f64(CD3));
        let z8 = vmulq_f64(z4, z4);
        let d0 = vfmaq_f64(one, z2, vdupq_n_f64(CD1));
        let n0 = vfmaq_f64(n0, z4, n2);
        let d4 = vfmaq_f64(d4, z4, d6);
        let d0 = vfmaq_f64(d0, z4, d2);
        let n0 = vfmaq_f64(n0, z8, n4);
        let d0 = vfmaq_f64(d0, z8, d4);
        vdivq_f64(vmulq_f64(z, n0), d0)
    }

    /// Lanes of `mask` recomputed with the scalar function (rare: inputs off the vector path).
    #[cold]
    #[inline(never)]
    unsafe fn fix_lanes(x: float32x4_t, r: float32x4_t, mask: uint32x4_t, f: fn(f32) -> f32) -> float32x4_t {
        let xs: [f32; 4] = std::mem::transmute(x);
        let mut rs: [f32; 4] = std::mem::transmute(r);
        let ms: [u32; 4] = std::mem::transmute(mask);
        for i in 0..4 {
            if ms[i] != 0 {
                rs[i] = f(xs[i]);
            }
        }
        std::mem::transmute(rs)
    }

    /// Four `tanhf`s, bit-identical to [`tanhf_ref`] (and so to the Pi's libm) on every input.
    #[inline(always)]
    pub unsafe fn tanhf4(x: float32x4_t) -> float32x4_t {
        let xi = vreinterpretq_u32_f32(x);
        let ax = vandq_u32(xi, vdupq_n_u32(0x7fff_ffff));
        let lo = tanh_main2(vcvt_f64_f32(vget_low_f32(x)));
        let hi = tanh_main2(vcvt_high_f64_f32(x));
        let r = vcvt_high_f32_f64(vcvt_f32_f64(lo), hi);
        // |x| > 0x1.205966p+3 up to inf: +-1.0 (what glibc's +-1 - +-2^-25 rounds to)
        let big = vandq_u32(vcgtq_u32(ax, vdupq_n_u32(TANH_BIG)), vcleq_u32(ax, vdupq_n_u32(0x7f80_0000)));
        let pm1 = vbslq_u32(vdupq_n_u32(0x8000_0000), xi, vdupq_n_u32(0x3f80_0000));
        let r = vbslq_f32(big, vreinterpretq_f32_u32(pm1), r);
        // main path: 2^-12 <= |x| <= TANH_BIG; anything else not `big` (tiny, zero, NaN) is scalar
        let main = vcleq_u32(vsubq_u32(ax, vdupq_n_u32(TANH_MAIN_LO)), vdupq_n_u32(TANH_BIG - TANH_MAIN_LO));
        let other = vmvnq_u32(vorrq_u32(main, big));
        if vmaxvq_u32(other) != 0 {
            return fix_lanes(x, r, other, tanhf_ref);
        }
        r
    }

    /// exp_main on two doubles: the same operations, lane-wise; the table read per lane.
    #[inline(always)]
    unsafe fn exp_main2(xd: float64x2_t) -> float64x2_t {
        let z = vmulq_f64(xd, vdupq_n_f64(EXP_INVLN2N));
        let kd = vrndaq_f64(z);
        let ki = vcvtaq_s64_f64(z);
        let r = vsubq_f64(z, kd);
        let p = vfmaq_f64(vdupq_n_f64(EXP_C1), vdupq_n_f64(EXP_C0), r);
        let y = vfmaq_f64(vdupq_n_f64(1.0), vdupq_n_f64(EXP_C2), r);
        let r2 = vmulq_f64(r, r);
        let i0 = (vgetq_lane_s64::<0>(ki) & 31) as usize;
        let i1 = (vgetq_lane_s64::<1>(ki) & 31) as usize;
        let tb = vcombine_u64(vcreate_u64(*EXP_T.get_unchecked(i0)), vcreate_u64(*EXP_T.get_unchecked(i1)));
        let t = vaddq_u64(tb, vshlq_n_u64::<47>(vreinterpretq_u64_s64(ki)));
        let y = vfmaq_f64(y, p, r2);
        vmulq_f64(y, vreinterpretq_f64_u64(t))
    }

    /// Four `expf`s, bit-identical to [`expf_ref`] (and so to the Pi's libm) on every input.
    #[inline(always)]
    pub unsafe fn expf4(x: float32x4_t) -> float32x4_t {
        let xi = vreinterpretq_u32_f32(x);
        let lo = exp_main2(vcvt_f64_f32(vget_low_f32(x)));
        let hi = exp_main2(vcvt_high_f64_f32(x));
        let r = vreinterpretq_u32_f32(vcvt_high_f32_f64(vcvt_f32_f64(lo), hi));
        // x < log 2^-149 down to -inf (bits above EXP_MAY_UFLOW up to 0xff800000): glibc returns
        // 2^-149, or +0 below log 2^-150. In [log 2^-149, -88] it takes the main path.
        let le_ninf = vcleq_u32(xi, vdupq_n_u32(0xff80_0000));
        let tiny = vandq_u32(vcgtq_u32(xi, vdupq_n_u32(EXP_MAY_UFLOW)), le_ninf);
        let zero = vandq_u32(vcgtq_u32(xi, vdupq_n_u32(EXP_UFLOW)), le_ninf);
        let r = vbslq_u32(tiny, vbicq_u32(vdupq_n_u32(1), zero), r);
        // x > log 2^128 (incl. +inf) and NaN are scalar
        let pos_big = vandq_u32(vcgtq_u32(xi, vdupq_n_u32(EXP_OFLOW)), vcltq_u32(xi, vdupq_n_u32(0x8000_0000)));
        let other = vorrq_u32(pos_big, vcgtq_u32(xi, vdupq_n_u32(0xff80_0000)));
        let r = vreinterpretq_f32_u32(r);
        if vmaxvq_u32(other) != 0 {
            return fix_lanes(x, r, other, expf_ref);
        }
        r
    }

    /// `1 / (1 + exp(-x))` on 4 lanes: [`sigmoid_with`] with the vector exp.
    #[inline(always)]
    pub unsafe fn sigmoid4(x: float32x4_t) -> float32x4_t {
        let one = vdupq_n_f32(1.0);
        vdivq_f32(one, vaddq_f32(one, expf4(vnegq_f32(x))))
    }

    /// Load `n` (< 4) floats into the low lanes of a zeroed vector.
    #[inline(always)]
    pub unsafe fn load_part(p: *const f32, n: usize) -> float32x4_t {
        let mut b = [0f32; 4];
        std::ptr::copy_nonoverlapping(p, b.as_mut_ptr(), n);
        vld1q_f32(b.as_ptr())
    }

    /// Store the low `n` (< 4) lanes.
    #[inline(always)]
    pub unsafe fn store_part(p: *mut f32, v: float32x4_t, n: usize) {
        let mut b = [0f32; 4];
        vst1q_f32(b.as_mut_ptr(), v);
        std::ptr::copy_nonoverlapping(b.as_ptr(), p, n);
    }

    /// SiTU of 4 intermediates: [`crate::kernels::situ_act`] lane-wise with the vector
    /// tanh / exp, the same f32 operations in the same order (no fused multiply-adds).
    #[inline(always)]
    pub unsafe fn situ4(g_raw: float32x4_t, u_raw: float32x4_t, gs: f32, beta: f32, lb: f32) -> float32x4_t {
        let gsv = vdupq_n_f32(gs);
        let g = vmulq_f32(g_raw, gsv);
        let u = vmulq_f32(u_raw, gsv);
        let bv = vdupq_n_f32(beta);
        // beta * tanh(g / beta) * sigmoid(g), left to right
        let av = vmulq_f32(vmulq_f32(bv, tanhf4(vdivq_f32(g, bv))), sigmoid4(g));
        let uu = if lb > 0.0 {
            let lv = vdupq_n_f32(lb);
            vmulq_f32(lv, tanhf4(vdivq_f32(u, lv)))
        } else {
            u
        };
        vmulq_f32(av, uu)
    }

    /// [`situ4`] stored to `dst[0..4]`; not inlined, so the many monomorphized expert kernels
    /// that end in a SiTU share one copy of the tanh / exp code.
    #[inline(never)]
    pub unsafe fn situ4_store(g_raw: float32x4_t, u_raw: float32x4_t, gs: f32, beta: f32, lb: f32, dst: *mut f32) {
        vst1q_f32(dst, situ4(g_raw, u_raw, gs, beta, lb));
    }

    /// `dst[k] = situ(g[k], u[k])` for k < n, 4 at a time (a zero-padded vector for the tail).
    #[inline]
    pub unsafe fn situ_vec(g: *const f32, u: *const f32, gs: f32, beta: f32, lb: f32, dst: *mut f32, n: usize) {
        let mut k = 0;
        while k + 4 <= n {
            situ4_store(vld1q_f32(g.add(k)), vld1q_f32(u.add(k)), gs, beta, lb, dst.add(k));
            k += 4;
        }
        if k < n {
            let r = n - k;
            store_part(dst.add(k), situ4(load_part(g.add(k), r), load_part(u.add(k), r), gs, beta, lb), r);
        }
    }

    /// Loop controller combine over `n` elements: `out[e] = (1 - tanh(f[e])) * c[e] + tanh(g[e]) * m[e]`,
    /// the scalar loop's separate multiplies and add. `out` may be `c` (in place).
    #[inline]
    pub unsafe fn ctrl_combine(f: *const f32, g: *const f32, c: *const f32, m: *const f32, out: *mut f32, n: usize) {
        let one = vdupq_n_f32(1.0);
        let step = |f4: float32x4_t, g4: float32x4_t, c4: float32x4_t, m4: float32x4_t| -> float32x4_t {
            vaddq_f32(vmulq_f32(vsubq_f32(one, tanhf4(f4)), c4), vmulq_f32(tanhf4(g4), m4))
        };
        let mut e = 0;
        while e + 4 <= n {
            let v = step(vld1q_f32(f.add(e)), vld1q_f32(g.add(e)), vld1q_f32(c.add(e)), vld1q_f32(m.add(e)));
            vst1q_f32(out.add(e), v);
            e += 4;
        }
        if e < n {
            let k = n - e;
            let v = step(load_part(f.add(e), k), load_part(g.add(e), k), load_part(c.add(e), k), load_part(m.add(e), k));
            store_part(out.add(e), v, k);
        }
    }

    /// `out[i] *= sigmoid(gate[i])` over `n` elements (the attention output gate).
    #[inline]
    pub unsafe fn gate_sigmoid(out: *mut f32, gate: *const f32, n: usize) {
        let mut i = 0;
        while i + 4 <= n {
            vst1q_f32(out.add(i), vmulq_f32(vld1q_f32(out.add(i)), sigmoid4(vld1q_f32(gate.add(i)))));
            i += 4;
        }
        if i < n {
            let k = n - i;
            store_part(out.add(i), vmulq_f32(load_part(out.add(i), k), sigmoid4(load_part(gate.add(i), k))), k);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Scalar loops of the changed sites, generic over the tanh / exp they call. The production
// fallback (QUILL_VMATH=0, other targets) calls them with `f32::tanh` / `f32::exp`, which makes
// them exactly the previous loops; the tests call them with the transcriptions and compare with
// the vector loops bit for bit.

/// Scalar loop controller combine (see [`ctrl_combine`]).
#[inline(always)]
pub unsafe fn ctrl_combine_scalar(f: *const f32, g: *const f32, c: *const f32, m: *const f32, out: *mut f32, n: usize, tanh: impl Fn(f32) -> f32) {
    for e in 0..n {
        *out.add(e) = (1.0 - tanh(*f.add(e))) * *c.add(e) + tanh(*g.add(e)) * *m.add(e);
    }
}

/// The controller combine on the hot path (`forward.rs`): the vector port when [`on`], else the
/// scalar loop with libm (the previous code). `out` may be `c`.
#[inline]
pub unsafe fn ctrl_combine_hot(f: *const f32, g: *const f32, c: *const f32, m: *const f32, out: *mut f32, n: usize) {
    #[cfg(target_arch = "aarch64")]
    if on() {
        return ctrl_combine(f, g, c, m, out, n);
    }
    ctrl_combine_scalar(f, g, c, m, out, n, f32::tanh)
}

/// `dst[k] = situ_act(g[k], u[k], gs, beta, lb)` for k < n on the hot path (`moe.rs`).
#[inline]
pub unsafe fn situ_hot(g: *const f32, u: *const f32, gs: f32, beta: f32, lb: f32, dst: *mut f32, n: usize) {
    #[cfg(target_arch = "aarch64")]
    if on() {
        return situ_vec(g, u, gs, beta, lb, dst, n);
    }
    for k in 0..n {
        *dst.add(k) = crate::kernels::situ_act(*g.add(k), *u.add(k), gs, beta, lb);
    }
}

/// `out[i] *= sigmoid(gate[i])` on the hot path (the attention output gate).
#[inline]
pub fn gate_sigmoid_hot(out: &mut [f32], gate: &[f32]) {
    assert!(gate.len() >= out.len());
    #[cfg(target_arch = "aarch64")]
    if on() {
        unsafe { gate_sigmoid(out.as_mut_ptr(), gate.as_ptr(), out.len()) };
        return;
    }
    gate_sigmoid_scalar(out, gate, crate::kernels::sigmoid);
}

/// Scalar output gate (see [`gate_sigmoid_hot`]).
#[inline(always)]
pub fn gate_sigmoid_scalar(out: &mut [f32], gate: &[f32], sigmoid: impl Fn(f32) -> f32) {
    for i in 0..out.len() {
        out[i] *= sigmoid(gate[i]);
    }
}

/// `quill mathcheck`: the vector ports against the system libm (`f32::tanh` / `f32::exp`) for all
/// 2^32 float bit patterns on `threads` threads, plus the scalar transcriptions against both.
/// Prints one block per function; returns the total of vector-vs-libm mismatches.
#[cfg(target_arch = "aarch64")]
pub fn mathcheck(threads: usize, which: &str) -> u64 {
    use std::arch::aarch64::*;
    use std::time::Instant;
    #[derive(Default, Clone, Copy)]
    struct Count {
        mism: u64,
        nan_both: u64,
        nan_payload: u64,
        ref_libm: u64,
        vec_ref: u64,
        first: [(u32, u32, u32); 8],
        nfirst: usize,
    }
    let mut total = 0;
    let fns: [(&str, fn(f32) -> f32, fn(f32) -> f32, fn(float32x4_t) -> float32x4_t); 2] = [
        ("tanhf", |x| x.tanh(), tanhf_ref, |v| unsafe { tanhf4(v) }),
        ("expf", |x| x.exp(), expf_ref, |v| unsafe { expf4(v) }),
    ];
    for (name, libm, rf, vf) in fns {
        if which != "all" && which != name {
            continue;
        }
        let t0 = Instant::now();
        let threads = threads.max(1);
        // 2^30 blocks of 4 consecutive bit patterns, split evenly over the threads
        let nblk: u64 = 1 << 30;
        let counts: Vec<Count> = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..threads)
                .map(|t| {
                    sc.spawn(move || {
                        let b0 = nblk * t as u64 / threads as u64;
                        let b1 = nblk * (t as u64 + 1) / threads as u64;
                        let mut c = Count::default();
                        for b in b0..b1 {
                            let base = (b * 4) as u32;
                            let bits = [base, base + 1, base + 2, base + 3];
                            let xs: [f32; 4] = bits.map(f32::from_bits);
                            let v: [f32; 4] = unsafe { std::mem::transmute(vf(std::mem::transmute::<[f32; 4], float32x4_t>(xs))) };
                            for i in 0..4 {
                                let l = libm(xs[i]);
                                let r = rf(xs[i]);
                                let (vb, lb, rb) = (v[i].to_bits(), l.to_bits(), r.to_bits());
                                if vb != lb {
                                    if v[i].is_nan() && l.is_nan() {
                                        c.nan_payload += 1;
                                    } else {
                                        c.mism += 1;
                                        if c.nfirst < c.first.len() {
                                            c.first[c.nfirst] = (bits[i], vb, lb);
                                            c.nfirst += 1;
                                        }
                                    }
                                }
                                if v[i].is_nan() && l.is_nan() {
                                    c.nan_both += 1;
                                }
                                if rb != lb && !(r.is_nan() && l.is_nan()) {
                                    c.ref_libm += 1;
                                }
                                if vb != rb {
                                    c.vec_ref += 1;
                                }
                            }
                        }
                        c
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut s = Count::default();
        let mut firsts = Vec::new();
        for c in &counts {
            s.mism += c.mism;
            s.nan_both += c.nan_both;
            s.nan_payload += c.nan_payload;
            s.ref_libm += c.ref_libm;
            s.vec_ref += c.vec_ref;
            firsts.extend_from_slice(&c.first[..c.nfirst]);
        }
        println!(
            "mathcheck {name}: 4294967296 inputs on {threads} threads, {:.1} s\n  vector vs libm: {} mismatches (NaN on both sides: {}, of which payload bits differ: {})\n  transcription vs libm: {} mismatches; vector vs transcription: {} bit differences",
            t0.elapsed().as_secs_f64(),
            s.mism,
            s.nan_both,
            s.nan_payload,
            s.ref_libm,
            s.vec_ref
        );
        for (x, v, l) in firsts.iter().take(8) {
            println!("  mismatch x={x:#010x} ({:e}): vector {v:#010x} ({:e}) libm {l:#010x} ({:e})", f32::from_bits(*x), f32::from_bits(*v), f32::from_bits(*l));
        }
        total += s.mism;
    }
    total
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
        /// A float from a mix of shapes: random bits, the activations' range, and special values.
        fn f(&mut self) -> f32 {
            let k = self.next();
            match k % 8 {
                0 => f32::from_bits((k >> 16) as u32),
                1 => [0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 1e-40, -1e-40, f32::MAX, f32::MIN, 9.0175, -9.0176, 88.72, -103.5, -104.0, 1e-5, -3e-7][(k >> 8) as usize % 16],
                2 => ((k >> 20) % 400001) as f32 / 1000.0 - 200.0,
                _ => ((k >> 20) % 200001) as f32 / 10000.0 - 10.0,
            }
        }
    }

    fn same(a: f32, b: f32) -> bool {
        a.to_bits() == b.to_bits()
    }

    /// Loop results: the same bits, or NaN on both sides. LLVM treats fadd / fmul as
    /// commutative and may swap operands in either loop, and an ARM operation on two NaNs returns
    /// the first operand's payload, so NaN payloads are not stable even between two builds of
    /// the same scalar loop. (The model never sees a NaN in these loops; a NaN in the output of a
    /// non-NaN input would be a real difference and fails this check.)
    fn same_or_nan(a: f32, b: f32) -> bool {
        a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
    }

    /// Special values of glibc's tanhf / expf (every input is compared by `quill mathcheck`).
    #[test]
    fn transcriptions_known_values() {
        assert_eq!(tanhf_ref(0.0).to_bits(), 0);
        assert_eq!(tanhf_ref(-0.0).to_bits(), 0x8000_0000);
        assert_eq!(tanhf_ref(f32::INFINITY), 1.0);
        assert_eq!(tanhf_ref(f32::NEG_INFINITY), -1.0);
        assert_eq!(tanhf_ref(20.0), 1.0);
        assert!(tanhf_ref(f32::NAN).is_nan());
        assert_eq!(expf_ref(0.0), 1.0);
        assert_eq!(expf_ref(f32::NEG_INFINITY).to_bits(), 0);
        assert_eq!(expf_ref(-200.0).to_bits(), 0);
        assert_eq!(expf_ref(-103.5).to_bits(), 1);
        assert_eq!(expf_ref(100.0), f32::INFINITY);
        assert!(expf_ref(f32::NAN).is_nan());
        // correctly rounded tanhf / faithful expf near ordinary values
        for i in -2000..2000 {
            let x = i as f32 * 0.0049;
            assert!((tanhf_ref(x) as f64 - (x as f64).tanh()).abs() <= 6e-8 * (x as f64).tanh().abs().max(1e-30), "tanh {x}");
            let e = (x as f64).exp();
            assert!((expf_ref(x) as f64 - e).abs() <= 1.2e-7 * e, "exp {x}");
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn vector_ports_equal_transcriptions() {
        use std::arch::aarch64::*;
        let mut rng = Rng(0x9e3779b97f4a7c15);
        for _ in 0..400_000 {
            let xs: [f32; 4] = std::array::from_fn(|_| rng.f());
            let (t, e): ([f32; 4], [f32; 4]) = unsafe {
                let v = vld1q_f32(xs.as_ptr());
                (std::mem::transmute(tanhf4(v)), std::mem::transmute(expf4(v)))
            };
            for i in 0..4 {
                assert!(same(t[i], tanhf_ref(xs[i])), "tanhf4({:#x})", xs[i].to_bits());
                assert!(same(e[i], expf_ref(xs[i])), "expf4({:#x})", xs[i].to_bits());
            }
        }
        // every boundary of both functions, and its neighbours
        let edges = [0u32, 1, 0x0080_0000, 0x3300_0000, 0x3380_0000, 0x3980_0000, TANH_BIG, 0x42b0_0000, EXP_OFLOW, 0x7f7f_ffff, 0x7f80_0000, 0x7f80_0001, 0x7fc0_0000, 0x8000_0000, 0x8000_0001, 0xb980_0000, 0x8000_0000 | TANH_BIG, 0xc2b0_0000, EXP_MAY_UFLOW, EXP_UFLOW, 0xff7f_ffff, 0xff80_0000, 0xff80_0001, 0xffc0_0000, 0xffff_ffff];
        for &b in &edges {
            for d in -3i64..=3 {
                let x = f32::from_bits((b as i64 + d).clamp(0, u32::MAX as i64) as u32);
                let (t, e): ([f32; 4], [f32; 4]) = unsafe {
                    let v = vdupq_n_f32(x);
                    (std::mem::transmute(tanhf4(v)), std::mem::transmute(expf4(v)))
                };
                assert!(same(t[0], tanhf_ref(x)) && same(t[3], tanhf_ref(x)), "tanhf4 edge {:#x}", x.to_bits());
                assert!(same(e[0], expf_ref(x)) && same(e[3], expf_ref(x)), "expf4 edge {:#x}", x.to_bits());
            }
        }
    }

    /// A strided sweep of all bit patterns (every 61st): vector == transcription.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn vector_ports_sweep() {
        use std::arch::aarch64::*;
        let mut b: u64 = 0;
        while b < (1u64 << 32) {
            let xs: [f32; 4] = std::array::from_fn(|i| f32::from_bits((b + i as u64 * 15) as u32));
            let (t, e): ([f32; 4], [f32; 4]) = unsafe {
                let v = vld1q_f32(xs.as_ptr());
                (std::mem::transmute(tanhf4(v)), std::mem::transmute(expf4(v)))
            };
            for i in 0..4 {
                assert!(same(t[i], tanhf_ref(xs[i])), "tanhf4({:#x})", xs[i].to_bits());
                assert!(same(e[i], expf_ref(xs[i])), "expf4({:#x})", xs[i].to_bits());
            }
            b += 61 * 4;
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn ctrl_combine_matches_scalar() {
        let mut rng = Rng(77);
        for n in (0..=19).chain([64, 65, 2304]) {
            for _ in 0..20 {
                let mk = |r: &mut Rng| (0..n).map(|_| r.f()).collect::<Vec<f32>>();
                let (f, g, c, m) = (mk(&mut rng), mk(&mut rng), mk(&mut rng), mk(&mut rng));
                let mut want = vec![0f32; n];
                let mut got = vec![0f32; n];
                unsafe {
                    ctrl_combine_scalar(f.as_ptr(), g.as_ptr(), c.as_ptr(), m.as_ptr(), want.as_mut_ptr(), n, tanhf_ref);
                    ctrl_combine(f.as_ptr(), g.as_ptr(), c.as_ptr(), m.as_ptr(), got.as_mut_ptr(), n);
                    // in place, as control_group runs it
                    let mut cc = c.clone();
                    ctrl_combine(f.as_ptr(), g.as_ptr(), cc.as_ptr(), m.as_ptr(), cc.as_mut_ptr(), n);
                    for i in 0..n {
                        assert!(same_or_nan(got[i], want[i]) && same_or_nan(cc[i], want[i]), "n={n} i={i}: {:#x} vs {:#x} (f {:#x} g {:#x} c {:#x} m {:#x})", got[i].to_bits(), want[i].to_bits(), f[i].to_bits(), g[i].to_bits(), c[i].to_bits(), m[i].to_bits());
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn situ4_matches_scalar() {
        use crate::kernels::situ_act_with;
        use std::arch::aarch64::*;
        let mut rng = Rng(1234);
        for (gs, beta, lb) in [(1.0f32, 4.0f32, 25.0f32), (0.5, 1.7, 0.3), (0.9, 1.25, 0.0), (1.3, 4.0, -1.0)] {
            for _ in 0..100_000 {
                let g: [f32; 4] = std::array::from_fn(|_| rng.f());
                let u: [f32; 4] = std::array::from_fn(|_| rng.f());
                let v: [f32; 4] = unsafe { std::mem::transmute(situ4(vld1q_f32(g.as_ptr()), vld1q_f32(u.as_ptr()), gs, beta, lb)) };
                for i in 0..4 {
                    let w = situ_act_with(g[i], u[i], gs, beta, lb, tanhf_ref, expf_ref);
                    assert!(same_or_nan(v[i], w), "situ g={} u={} gs={gs} beta={beta} lb={lb}: {} vs {}", g[i], u[i], v[i], w);
                }
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn gate_matches_scalar() {
        let mut rng = Rng(99);
        for n in (0..=13).chain([768]) {
            let gate: Vec<f32> = (0..n).map(|_| rng.f()).collect();
            let out0: Vec<f32> = (0..n).map(|_| rng.f()).collect();
            let mut got = out0.clone();
            unsafe { gate_sigmoid(got.as_mut_ptr(), gate.as_ptr(), n) };
            let mut want = out0.clone();
            gate_sigmoid_scalar(&mut want, &gate, |x| sigmoid_with(x, expf_ref));
            for i in 0..n {
                assert!(same_or_nan(got[i], want[i]), "gate n={n} i={i}");
            }
        }
    }

    /// situ_hot's vector branch (whole vectors and tails) against the scalar SiTU loop.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn situ_tails_match_scalar() {
        use crate::kernels::situ_act_with;
        let mut rng = Rng(4321);
        for n in 1..=9 {
            let g: Vec<f32> = (0..n).map(|_| rng.f()).collect();
            let u: Vec<f32> = (0..n).map(|_| rng.f()).collect();
            let mut got = vec![0f32; n];
            unsafe { situ_vec(g.as_ptr(), u.as_ptr(), 0.7, 4.0, 25.0, got.as_mut_ptr(), n) };
            for k in 0..n {
                assert!(same_or_nan(got[k], situ_act_with(g[k], u[k], 0.7, 4.0, 25.0, tanhf_ref, expf_ref)), "n={n} k={k}");
            }
        }
    }
}
