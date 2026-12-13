//! Row-interleaved weight layouts for fast GEMV (all lossless relayouts).
//!
//! Nv8 (NVFP4): rows in groups of 8, columns in 16-element sub-blocks. Per group:
//!   [scale codes: nsb x 8 B, padded to 16 B][quants: nsb x 64 B]
//! The 64 quant bytes of a sub-block are 4 registers P0..P3; with
//!   D(g,h)[4*rr + kk] = code(row 4h+rr, col 16s + 4g + kk)      (g = k-group 0..3, h = row half)
//!   P0 = D(0,0) | D(2,0)<<4, P1 = D(0,1) | D(2,1)<<4, P2 = D(1,0) | D(3,0)<<4, P3 = D(1,1) | D(3,1)<<4
//! so `sdot lane g` against the activations gives 4 rows at once. Scale bytes are re-encoded to a
//! code c with f32 bits = (c << 20) + (116 << 23) == ggml_ue4m3_to_fp32(b) exactly; a zero/NaN
//! scale zeroes the sub-block's codes instead (the product is exactly 0 either way).
//!
//! Q8x8 (Q8_0): rows in groups of 8, 32-element blocks. Per group:
//!   [scales: nblk x 8 f16][quants: nblk x 256 B], block = 16 registers ordered (g, h),
//!   g = k-group 0..7 of 4, h = row half; byte 4*rr + kk = w(row 4h+rr, col 32b + 4g + kk)

use crate::mat::{ue4m3, Fmt, Mat, KVALUES};
use anyhow::{bail, Result};

/// Runtime weight layout this binary computes with.
/// `nv8g8` is the 8-row Nv8 / Q8x8 group layout with expert gate_up still stored gate-then-up,
/// which is what `Weights::load` produces (`to_nv8(..., None)`, raw Q8_0 unless `QUILL_Q8X8`).
/// Bump to `nv8g8-pair1` only when load calls `pack_expert_gu` (that permutation is not applied here:
/// `src/model/weights.rs` belongs to w2-load). SiTU indexes the stored order.
pub const LAYOUT_TAG: &str = "nv8g8";

/// Source-row order that pairs gate and up: group i is gate rows `4i..4i+3` then up rows `4i..4i+3`.
/// `rows` is the full gate_up height (2 * intermediates) and must be a multiple of 8.
pub fn gu_pair_order(rows: usize) -> Vec<usize> {
    assert!(rows % 8 == 0 && rows > 0, "gu_pair_order rows {rows}");
    let half = rows / 2;
    let mut order = Vec::with_capacity(rows);
    let mut i = 0;
    while i < half {
        for k in 0..4 {
            order.push(i + k);
        }
        for k in 0..4 {
            order.push(half + i + k);
        }
        i += 4;
    }
    order
}

/// Where intermediate `i` sits after `gu_pair_order`: (gate row, up row) in the packed matrix.
pub fn paired_rows(i: usize) -> (usize, usize) {
    let g = i / 4;
    let k = i % 4;
    (g * 8 + k, g * 8 + 4 + k)
}

/// Scale code for a UE4M3 byte, or None when the scale decodes to zero.
pub fn encode_scale(b: u8) -> Option<u8> {
    let v = ue4m3(b);
    if v == 0.0 {
        return None;
    }
    let bits = v.to_bits();
    assert!(bits & 0xFFFFF == 0, "ue4m3 {b:#x} does not fit the 3-bit mantissa code");
    let e = (bits >> 23) as i32 - 116;
    assert!((0..32).contains(&e), "ue4m3 {b:#x} exponent out of code range");
    let c = ((e as u32) << 3 | ((bits >> 20) & 7)) as u8;
    debug_assert_eq!(f32::from_bits(((c as u32) << 20) + (116 << 23)), v);
    Some(c)
}

pub fn decode_scale(c: u8) -> f32 {
    f32::from_bits(((c as u32) << 20) + (116 << 23))
}

pub fn nv8_group_bytes(cols: usize) -> usize {
    let nsb = cols / 16;
    (nsb * 8 + 15) / 16 * 16 + nsb * 64
}

/// Repack an Nv16 matrix into Nv8. `order` gives the source row for each output row
/// (identity if None). rows must be a multiple of 8.
pub fn to_nv8(m: &Mat, order: Option<&[usize]>) -> Result<Mat> {
    if m.fmt != Fmt::Nv16 || m.rows % 8 != 0 || m.cols % 16 != 0 {
        bail!("to_nv8: need Nv16 with rows % 8 == 0 (got {:?} {}x{})", m.fmt, m.rows, m.cols);
    }
    let nsb = m.cols / 16;
    let gb = nv8_group_bytes(m.cols);
    let sc_bytes = gb - nsb * 64;
    let ng = m.rows / 8;
    let mut out = vec![0u8; ng * gb];
    let src_row = |r: usize| order.map(|o| o[r]).unwrap_or(r);
    for g in 0..ng {
        let base = g * gb;
        for s in 0..nsb {
            let mut codes = [[0u8; 16]; 8];
            for rr in 0..8 {
                let row = m.row(src_row(g * 8 + rr));
                let u = &row[s * 9..s * 9 + 9];
                match encode_scale(u[0]) {
                    Some(c) => {
                        out[base + s * 8 + rr] = c;
                        for j in 0..8 {
                            codes[rr][j] = u[1 + j] & 0xF;
                            codes[rr][j + 8] = u[1 + j] >> 4;
                        }
                    }
                    None => {
                        out[base + s * 8 + rr] = 0; // codes stay 0 -> value 0
                    }
                }
            }
            let d = |gg: usize, h: usize| -> [u8; 16] {
                let mut r = [0u8; 16];
                for rr in 0..4 {
                    for kk in 0..4 {
                        r[4 * rr + kk] = codes[4 * h + rr][4 * gg + kk];
                    }
                }
                r
            };
            let q = base + sc_bytes + s * 64;
            let pairs = [((0, 0), (2, 0)), ((0, 1), (2, 1)), ((1, 0), (3, 0)), ((1, 1), (3, 1))];
            for (pi, ((g0, h0), (g1, h1))) in pairs.iter().enumerate() {
                let lo = d(*g0, *h0);
                let hi = d(*g1, *h1);
                for i in 0..16 {
                    out[q + pi * 16 + i] = lo[i] | (hi[i] << 4);
                }
            }
        }
    }
    Ok(Mat { fmt: Fmt::Nv8, rows: m.rows, cols: m.cols, data: out })
}

pub fn q8x8_group_bytes(cols: usize) -> usize {
    cols / 32 * (16 + 256)
}

pub fn to_q8x8(m: &Mat) -> Result<Mat> {
    to_q8x8_order(m, None)
}

pub fn to_q8x8_order(m: &Mat, order: Option<&[usize]>) -> Result<Mat> {
    if m.fmt != Fmt::Q8_0 || m.rows % 8 != 0 || m.cols % 32 != 0 {
        bail!("to_q8x8: need Q8_0 with rows % 8 == 0 (got {:?} {}x{})", m.fmt, m.rows, m.cols);
    }
    let src_row = |r: usize| order.map(|o| o[r]).unwrap_or(r);
    let nb = m.cols / 32;
    let gb = q8x8_group_bytes(m.cols);
    let ng = m.rows / 8;
    let mut out = vec![0u8; ng * gb];
    for g in 0..ng {
        let base = g * gb;
        for b in 0..nb {
            for rr in 0..8 {
                let blk = &m.row(src_row(g * 8 + rr))[b * 34..b * 34 + 34];
                out[base + b * 16 + rr * 2] = blk[0];
                out[base + b * 16 + rr * 2 + 1] = blk[1];
            }
            let q = base + nb * 16 + b * 256;
            for gg in 0..8 {
                for h in 0..2 {
                    for rr in 0..4 {
                        let blk = &m.row(src_row(g * 8 + 4 * h + rr))[b * 34..b * 34 + 34];
                        for kk in 0..4 {
                            out[q + (gg * 2 + h) * 16 + 4 * rr + kk] = blk[2 + 4 * gg + kk];
                        }
                    }
                }
            }
        }
    }
    Ok(Mat { fmt: Fmt::Q8x8, rows: m.rows, cols: m.cols, data: out })
}

fn reorder_rows(m: &Mat, order: &[usize]) -> Mat {
    let rb = m.row_bytes();
    let mut data = vec![0u8; m.data.len()];
    for (i, &src) in order.iter().enumerate() {
        let s = src * rb;
        data[i * rb..(i + 1) * rb].copy_from_slice(&m.data[s..s + rb]);
    }
    Mat { fmt: m.fmt, rows: m.rows, cols: m.cols, data }
}

/// Pair gate and up rows of one expert, then repack. w2-load calls this from `Weights::load`;
/// this lane does not edit that file. Until it is called, experts stay in split (gate-then-up) order
/// and SiTU reads `row i` / `row fpr+i`.
pub fn pack_expert_gu(m: Mat) -> Result<Mat> {
    if std::env::var("QUILL_NOREPACK").is_ok() || m.rows % 8 != 0 || m.rows == 0 {
        return Ok(m);
    }
    let order = gu_pair_order(m.rows);
    match m.fmt {
        Fmt::Nv16 => to_nv8(&m, Some(&order)),
        Fmt::Q8_0 => {
            let paired = reorder_rows(&m, &order);
            if std::env::var("QUILL_Q8X8").is_ok() {
                to_q8x8(&paired)
            } else {
                Ok(paired)
            }
        }
        _ => Ok(m),
    }
}

/// out[8 per group] for groups [g0, g1). `qs`/`d`: Q8_0 activations.
/// T=1 of the multi-token Nv8 kernel.
pub fn gemv_nv8(m: &Mat, qs: &[i8], d: &[f32], out: &mut [f32], g0: usize, g1: usize) {
    let gb = nv8_group_bytes(m.cols);
    #[cfg(target_arch = "aarch64")]
    unsafe {
        crate::neon::gemm_nv8_groups(m.data.as_ptr(), m.cols, gb, g0, g1, &[qs.as_ptr()], &[d.as_ptr()], &[out.as_mut_ptr()]);
        return;
    }
    #[allow(unreachable_code)]
    for g in g0..g1 {
        let r = scalar_nv8_group(&m.data[g * gb..(g + 1) * gb], m.cols, qs, d);
        out[(g - g0) * 8..(g - g0) * 8 + 8].copy_from_slice(&r);
    }
}

pub fn gemv_q8x8(m: &Mat, qs: &[i8], d: &[f32], out: &mut [f32], g0: usize, g1: usize) {
    let gb = q8x8_group_bytes(m.cols);
    #[cfg(target_arch = "aarch64")]
    unsafe {
        crate::neon::gemm_q8x8_groups(m.data.as_ptr(), m.cols, gb, g0, g1, &[qs.as_ptr()], &[d.as_ptr()], &[out.as_mut_ptr()]);
        return;
    }
    #[allow(unreachable_code)]
    for g in g0..g1 {
        let r = scalar_q8x8_group(&m.data[g * gb..(g + 1) * gb], m.cols, qs, d);
        out[(g - g0) * 8..(g - g0) * 8 + 8].copy_from_slice(&r);
    }
}

pub fn scalar_nv8_group(gdata: &[u8], cols: usize, qs: &[i8], d: &[f32]) -> [f32; 8] {
    let nsb = cols / 16;
    let sc_bytes = nv8_group_bytes(cols) - nsb * 64;
    let mut acc = [0f32; 8];
    for s in 0..nsb {
        let q = &gdata[sc_bytes + s * 64..sc_bytes + s * 64 + 64];
        let mut isum = [0i32; 8];
        // P registers back to codes
        let pairs = [((0, 0), (2, 0)), ((0, 1), (2, 1)), ((1, 0), (3, 0)), ((1, 1), (3, 1))];
        for (pi, ((g0, h0), (g1, h1))) in pairs.iter().enumerate() {
            for i in 0..16 {
                let byte = q[pi * 16 + i];
                let (rr, kk) = (i / 4, i % 4);
                for (code, gg, h) in [(byte & 0xF, *g0, *h0), (byte >> 4, *g1, *h1)] {
                    let row = 4 * h + rr;
                    let k = s * 16 + 4 * gg + kk;
                    isum[row] += KVALUES[code as usize] as i32 * qs[k] as i32;
                }
            }
        }
        for rr in 0..8 {
            let w = decode_scale(gdata[s * 8 + rr]);
            acc[rr] += isum[rr] as f32 * (w * d[s / 2]);
        }
    }
    acc
}

pub fn scalar_q8x8_group(gdata: &[u8], cols: usize, qs: &[i8], d: &[f32]) -> [f32; 8] {
    let nb = cols / 32;
    let mut acc = [0f32; 8];
    for b in 0..nb {
        let q = &gdata[nb * 16 + b * 256..nb * 16 + b * 256 + 256];
        let mut isum = [0i32; 8];
        for gg in 0..8 {
            for h in 0..2 {
                for rr in 0..4 {
                    for kk in 0..4 {
                        isum[4 * h + rr] += (q[(gg * 2 + h) * 16 + 4 * rr + kk] as i8) as i32 * qs[b * 32 + 4 * gg + kk] as i32;
                    }
                }
            }
        }
        for rr in 0..8 {
            let w = half::f16::from_bits(u16::from_le_bytes([gdata[b * 16 + rr * 2], gdata[b * 16 + rr * 2 + 1]])).to_f32();
            acc[rr] += isum[rr] as f32 * (w * d[b]);
        }
    }
    acc
}

#[cfg(all(test, target_arch = "aarch64"))]
use std::arch::aarch64::*;

/// Pre-panel one-token kernel, kept so tests can lock the multi-token T=1 path bit-for-bit.
#[cfg(all(test, target_arch = "aarch64"))]
#[target_feature(enable = "neon,dotprod")]
pub(crate) unsafe fn neon_nv8_group_legacy(g: *const u8, cols: usize, act: *const i8, ad: *const f32) -> ([f32; 4], [f32; 4]) {
    let nsb = cols / 16;
    let sc_bytes = (nsb * 8 + 15) / 16 * 16;
    let q = g.add(sc_bytes);
    let lut = vld1q_s8(KVALUES.as_ptr());
    let m4 = vdupq_n_u8(0x0F);
    let bias = vdupq_n_u16(116 << 7);
    let z = vdupq_n_u16(0);
    let mut f0 = vdupq_n_f32(0.0);
    let mut f1 = vdupq_n_f32(0.0);
    let mut s = 0;
    while s < nsb {
        let p = q.add(s * 64);
        let a = vld1q_s8(act.add(s * 16));
        let p0 = vld1q_u8(p);
        let p1 = vld1q_u8(p.add(16));
        let p2 = vld1q_u8(p.add(32));
        let p3 = vld1q_u8(p.add(48));
        let mut i0 = vdotq_laneq_s32::<0>(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(p0, m4)), a);
        let mut i1 = vdotq_laneq_s32::<0>(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(p1, m4)), a);
        let mut j0 = vdotq_laneq_s32::<1>(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(p2, m4)), a);
        let mut j1 = vdotq_laneq_s32::<1>(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(p3, m4)), a);
        i0 = vdotq_laneq_s32::<2>(i0, vqtbl1q_s8(lut, vshrq_n_u8::<4>(p0)), a);
        i1 = vdotq_laneq_s32::<2>(i1, vqtbl1q_s8(lut, vshrq_n_u8::<4>(p1)), a);
        j0 = vdotq_laneq_s32::<3>(j0, vqtbl1q_s8(lut, vshrq_n_u8::<4>(p2)), a);
        j1 = vdotq_laneq_s32::<3>(j1, vqtbl1q_s8(lut, vshrq_n_u8::<4>(p3)), a);
        let i0 = vaddq_s32(i0, j0);
        let i1 = vaddq_s32(i1, j1);
        let h = vaddq_u16(vshll_n_u8::<4>(vld1_u8(g.add(s * 8))), bias);
        let w0 = vreinterpretq_f32_u16(vzip1q_u16(z, h));
        let w1 = vreinterpretq_f32_u16(vzip2q_u16(z, h));
        let av = vdupq_n_f32(*ad.add(s >> 1));
        f0 = vfmaq_f32(f0, vcvtq_f32_s32(i0), vmulq_f32(w0, av));
        f1 = vfmaq_f32(f1, vcvtq_f32_s32(i1), vmulq_f32(w1, av));
        s += 1;
    }
    let mut a = [0f32; 4];
    let mut b = [0f32; 4];
    vst1q_f32(a.as_mut_ptr(), f0);
    vst1q_f32(b.as_mut_ptr(), f1);
    (a, b)
}

#[cfg(all(test, target_arch = "aarch64"))]
#[target_feature(enable = "neon,dotprod,fp16")]
pub(crate) unsafe fn neon_q8x8_group_legacy(g: *const u8, cols: usize, act: *const i8, ad: *const f32) -> ([f32; 4], [f32; 4]) {
    let nb = cols / 32;
    let qbase = g.add(nb * 16);
    let mut f0 = vdupq_n_f32(0.0);
    let mut f1 = vdupq_n_f32(0.0);
    for b in 0..nb {
        let q = qbase.add(b * 256) as *const i8;
        let alo = vld1q_s8(act.add(b * 32));
        let ahi = vld1q_s8(act.add(b * 32 + 16));
        let z = vdupq_n_s32(0);
        let mut i0 = vdotq_laneq_s32::<0>(z, vld1q_s8(q), alo);
        let mut i1 = vdotq_laneq_s32::<0>(z, vld1q_s8(q.add(16)), alo);
        let mut j0 = vdotq_laneq_s32::<1>(z, vld1q_s8(q.add(32)), alo);
        let mut j1 = vdotq_laneq_s32::<1>(z, vld1q_s8(q.add(48)), alo);
        i0 = vdotq_laneq_s32::<2>(i0, vld1q_s8(q.add(64)), alo);
        i1 = vdotq_laneq_s32::<2>(i1, vld1q_s8(q.add(80)), alo);
        j0 = vdotq_laneq_s32::<3>(j0, vld1q_s8(q.add(96)), alo);
        j1 = vdotq_laneq_s32::<3>(j1, vld1q_s8(q.add(112)), alo);
        i0 = vdotq_laneq_s32::<0>(i0, vld1q_s8(q.add(128)), ahi);
        i1 = vdotq_laneq_s32::<0>(i1, vld1q_s8(q.add(144)), ahi);
        j0 = vdotq_laneq_s32::<1>(j0, vld1q_s8(q.add(160)), ahi);
        j1 = vdotq_laneq_s32::<1>(j1, vld1q_s8(q.add(176)), ahi);
        i0 = vdotq_laneq_s32::<2>(i0, vld1q_s8(q.add(192)), ahi);
        i1 = vdotq_laneq_s32::<2>(i1, vld1q_s8(q.add(208)), ahi);
        j0 = vdotq_laneq_s32::<3>(j0, vld1q_s8(q.add(224)), ahi);
        j1 = vdotq_laneq_s32::<3>(j1, vld1q_s8(q.add(240)), ahi);
        let s = vld1q_u16(g.add(b * 16) as *const u16);
        let w0 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(s)));
        let w1 = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(s)));
        let av = vdupq_n_f32(*ad.add(b));
        f0 = vfmaq_f32(f0, vcvtq_f32_s32(vaddq_s32(i0, j0)), vmulq_f32(w0, av));
        f1 = vfmaq_f32(f1, vcvtq_f32_s32(vaddq_s32(i1, j1)), vmulq_f32(w1, av));
    }
    let mut a = [0f32; 4];
    let mut b = [0f32; 4];
    vst1q_f32(a.as_mut_ptr(), f0);
    vst1q_f32(b.as_mut_ptr(), f1);
    (a, b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{matvec_range, Xq};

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

    #[test]
    fn scale_codes_exact() {
        for b in 0..=255u8 {
            if let Some(c) = encode_scale(b) {
                assert_eq!(decode_scale(c).to_bits(), ue4m3(b).to_bits(), "byte {b:#x}");
            } else {
                assert_eq!(ue4m3(b), 0.0);
            }
        }
    }

    fn check(fmt: Fmt, rows: usize, cols: usize) {
        let mut r = Rng(0x9E3779B97F4A7C15);
        let rb = fmt.row_bytes(cols);
        let mut data = vec![0u8; rows * rb];
        for x in data.iter_mut() {
            *x = r.next() as u8;
        }
        if fmt == Fmt::Q8_0 {
            for row in 0..rows {
                for b in 0..cols / 32 {
                    let s = half::f16::from_f32(0.001 + (r.next() % 1000) as f32 / 1e5).to_bits().to_le_bytes();
                    data[row * rb + b * 34] = s[0];
                    data[row * rb + b * 34 + 1] = s[1];
                }
            }
        }
        let m = Mat { fmt, rows, cols, data };
        let x: Vec<f32> = (0..cols).map(|_| r.f()).collect();
        let mut xq = Xq::new();
        xq.set(&x);
        xq.prepare(fmt);
        let mut want = vec![0f32; rows];
        matvec_range(&m, &xq, &mut want, 0, rows);
        let packed = if fmt == Fmt::Nv16 { to_nv8(&m, None).unwrap() } else { to_q8x8(&m).unwrap() };
        let mut got = vec![0f32; rows];
        if fmt == Fmt::Nv16 {
            gemv_nv8(&packed, &xq.q8s, &xq.q8d, &mut got, 0, rows / 8);
        } else {
            gemv_q8x8(&packed, &xq.q8s, &xq.q8d, &mut got, 0, rows / 8);
        }
        let mut sgot = vec![0f32; rows];
        let gb = if fmt == Fmt::Nv16 { nv8_group_bytes(cols) } else { q8x8_group_bytes(cols) };
        for g in 0..rows / 8 {
            let rr = if fmt == Fmt::Nv16 {
                scalar_nv8_group(&packed.data[g * gb..(g + 1) * gb], cols, &xq.q8s, &xq.q8d)
            } else {
                scalar_q8x8_group(&packed.data[g * gb..(g + 1) * gb], cols, &xq.q8s, &xq.q8d)
            };
            sgot[g * 8..g * 8 + 8].copy_from_slice(&rr);
        }
        for i in 0..rows {
            let tol = 1e-4 * (1.0 + want[i].abs());
            assert!((want[i] - got[i]).abs() <= tol, "{fmt:?} row {i}: want {} got {}", want[i], got[i]);
            assert!((want[i] - sgot[i]).abs() <= tol, "{fmt:?} scalar row {i}: want {} got {}", want[i], sgot[i]);
        }
    }

    #[test]
    fn nv8_matches_rowwise() {
        check(Fmt::Nv16, 64, 2304);
        check(Fmt::Nv16, 2304, 288);
    }

    #[test]
    fn q8x8_matches_rowwise() {
        check(Fmt::Q8_0, 64, 2304);
        check(Fmt::Q8_0, 2304, 768);
    }

    #[test]
    fn paired_gate_up_matches_split() {
        let mut r = Rng(11);
        let rows = 16;
        let cols = 64;
        let fpr = rows / 2;
        let rb = Fmt::Nv16.row_bytes(cols);
        let mut data = vec![0u8; rows * rb];
        for b in data.iter_mut() {
            *b = r.next() as u8;
        }
        let m = Mat { fmt: Fmt::Nv16, rows, cols, data };
        let order = gu_pair_order(rows);
        assert_eq!(LAYOUT_TAG, "nv8g8");
        assert_eq!(&order[..], &[0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15]);
        let ident = to_nv8(&m, None).unwrap();
        let paired = to_nv8(&m, Some(&order)).unwrap();
        let x: Vec<f32> = (0..cols).map(|_| r.f()).collect();
        let mut xq = Xq::new();
        xq.set(&x);
        xq.prepare(Fmt::Nv8);
        let mut yi = vec![0f32; rows];
        let mut yp = vec![0f32; rows];
        crate::gemm::gemm_range(&ident, std::slice::from_ref(&xq), yi.as_mut_ptr(), rows, 0, rows);
        crate::gemm::gemm_range(&paired, std::slice::from_ref(&xq), yp.as_mut_ptr(), rows, 0, rows);
        for i in 0..fpr {
            let (gr, ur) = paired_rows(i);
            assert_eq!(yi[i].to_bits(), yp[gr].to_bits(), "gate {i}");
            assert_eq!(yi[fpr + i].to_bits(), yp[ur].to_bits(), "up {i}");
            let a = crate::kernels::situ_act(yi[i], yi[fpr + i], 0.5, 1.7, 0.3);
            let b = crate::kernels::situ_act(yp[gr], yp[ur], 0.5, 1.7, 0.3);
            assert_eq!(a.to_bits(), b.to_bits(), "situ {i}");
        }
        let packed = pack_expert_gu(m).unwrap();
        assert_eq!(packed.data, paired.data);
    }
}
