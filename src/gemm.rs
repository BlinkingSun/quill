//! Multi-token GEMM. One implementation per format, generic over token count.
//! Panels are 1..=4 tokens, and 5..=8 for Nv8 and Q8_0 when the caller passes more than
//! four. T=1 is the 1..=4 kernel, so a decode step matches that kernel bit for bit.
//!
//! `out_base + t * stride + (r - r0)` receives row `r` of token `t`.

use crate::kernels::{dot_row, Xq};
use crate::mat::{Fmt, Mat};

pub fn gemm_range(w: &Mat, xs: &[Xq], out_base: *mut f32, stride: usize, r0: usize, r1: usize) {
    if xs.is_empty() || r0 >= r1 {
        return;
    }
    for x in xs {
        assert_eq!(w.cols, x.len(), "gemm {}x{} vs len {}", w.rows, w.cols, x.len());
    }
    // BF16 with two or more tokens: tokens in lanes (`neon::gemm_bf16_tok`), the same scalar
    // chain per (row, token) as the one-token path below, so batch-invariant bit for bit.
    #[cfg(target_arch = "aarch64")]
    if w.fmt == Fmt::BF16 && xs.len() > 1 {
        bf16_tok_range(w, xs, out_base, stride, r0, r1);
        return;
    }
    // Prefill (more than one 8-token panel): the panel loop below walks the whole row range
    // once per panel, so a range larger than the caches is re-read from DRAM once per panel.
    // Walk the rows in cache-sized blocks instead and run every panel on each block: the
    // weights stream once (measured on the Pi: Q8_0 1600x2304 at 32 tokens -4%, BF16W
    // 512x2304 at 32 tokens -24%). Each row is still computed by the same kernel on the same
    // tokens, so the output is bit-identical. Decode (1 token) and short panels never take
    // this branch.
    #[cfg(target_arch = "aarch64")]
    if xs.len() > 8 && w.fmt == Fmt::Q8_0 {
        q8_prefill_range(w, xs, out_base, stride, r0, r1);
        return;
    }
    if xs.len() > 8 {
        let blk = block_rows(w);
        if r1 - r0 > blk {
            let mut rb = r0;
            while rb < r1 {
                let re = (rb + blk).min(r1);
                gemm_range_panels(w, xs, unsafe { out_base.add(rb - r0) }, stride, rb, re);
                rb = re;
            }
            return;
        }
    }
    gemm_range_panels(w, xs, out_base, stride, r0, r1);
}

/// Q8_0 with more than one 8-token panel: the same row blocks x panels walk as the generic
/// path below (blocks outer, panels of 8 inner, the prefill kernel for every panel), with each
/// panel's activation scales gathered once per call instead of once per (block, panel).
#[cfg(target_arch = "aarch64")]
fn q8_prefill_range(w: &Mat, xs: &[Xq], out_base: *mut f32, stride: usize, r0: usize, r1: usize) {
    let nt = xs.len();
    let nb = w.cols / 32;
    let np = (nt + 7) / 8;
    let mut dv = vec![0f32; np * nb * 8];
    for (t, x) in xs.iter().enumerate() {
        assert!(x.q8s.len() >= x.len() && x.q8d.len() * 32 >= x.len(), "Q8 activation not prepared");
        let base = (t / 8) * nb * 8 + t % 8;
        for b in 0..nb {
            dv[base + b * 8] = x.q8d[b];
        }
    }
    assert!(w.data.len() >= r1 * w.row_bytes(), "q8 rows {r0}..{r1} of {}", w.rows);
    let blk = block_rows(w);
    let mut rb = r0;
    while rb < r1 {
        let re = (rb + blk).min(r1);
        for p in 0..np {
            let t0 = p * 8;
            let n = (nt - t0).min(8);
            let mut qs = [std::ptr::null(); 8];
            let mut out = [std::ptr::null_mut(); 8];
            for k in 0..n {
                qs[k] = xs[t0 + k].q8s.as_ptr();
                out[k] = unsafe { out_base.add((t0 + k) * stride + (rb - r0)) };
            }
            unsafe { crate::neon::gemm_q8_0_rows_pf_dv(w.data.as_ptr(), w.row_bytes(), w.cols, rb, re, &qs[..n], dv.as_ptr().add(p * nb * 8), &out[..n]) };
        }
        rb = re;
    }
}

/// BF16 rows `[r0, r1)` for every token, in panels of up to 8 tokens.
#[cfg(target_arch = "aarch64")]
fn bf16_tok_range(w: &Mat, xs: &[Xq], out_base: *mut f32, stride: usize, r0: usize, r1: usize) {
    assert!(w.data.len() >= r1 * w.row_bytes(), "bf16 rows {r0}..{r1} of {}", w.rows);
    let mut t = 0;
    while t < xs.len() {
        let n = (xs.len() - t).min(8);
        let mut xp = [std::ptr::null(); 8];
        let mut op = [std::ptr::null_mut(); 8];
        for k in 0..n {
            let x = &xs[t + k];
            assert!(x.bf.len() >= w.cols, "BF16 activation not prepared");
            xp[k] = x.bf.as_ptr();
            op[k] = unsafe { out_base.add((t + k) * stride) };
        }
        unsafe { crate::neon::gemm_bf16_tok(w.data.as_ptr(), w.row_bytes(), w.cols, r0, r1, &xp[..n], &op[..n]) };
        t += n;
    }
}

static BLOCK_BYTES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Weight bytes per row block of the multi-panel path (QUILL_GEMM_BLOCK, default 64 KiB).
fn block_bytes() -> usize {
    use std::sync::atomic::Ordering;
    let v = BLOCK_BYTES.load(Ordering::Relaxed);
    if v != 0 {
        return v;
    }
    let v = std::env::var("QUILL_GEMM_BLOCK").ok().and_then(|v| v.parse().ok()).filter(|&v: &usize| v > 0).unwrap_or(64 * 1024);
    BLOCK_BYTES.store(v, Ordering::Relaxed);
    v
}

/// Bench hook: override the row-block size in bytes.
pub fn set_block_bytes(bytes: usize) {
    BLOCK_BYTES.store(bytes.max(1), std::sync::atomic::Ordering::Relaxed);
}

/// Rows per block, a multiple of 8 so grouped formats keep whole groups.
fn block_rows(w: &Mat) -> usize {
    let row_bytes = match w.fmt {
        Fmt::Nv8 => crate::repack::nv8_group_bytes(w.cols) / 8,
        Fmt::Q8x8 => crate::repack::q8x8_group_bytes(w.cols) / 8,
        _ => w.row_bytes(),
    }
    .max(1);
    ((block_bytes() / row_bytes) & !7).max(8)
}

fn gemm_range_panels(w: &Mat, xs: &[Xq], out_base: *mut f32, stride: usize, r0: usize, r1: usize) {
    // More than four tokens, Nv8 or Q8_0: one panel of eight so the weight block is
    // decoded once. Every other shape stays on the 1..=4 kernel below.
    if xs.len() > 4 && matches!(w.fmt, Fmt::Nv8 | Fmt::Q8_0) {
        gemm_range_wide(w, xs, out_base, stride, r0, r1);
        return;
    }
    let mut t = 0;
    while t < xs.len() {
        let n = (xs.len() - t).min(4);
        let base = unsafe { out_base.add(t * stride) };
        gemm_panel(w, &xs[t..t + n], base, stride, r0, r1);
        t += n;
    }
}

/// Panels of 8. Nv8 and Q8_0 only, more than four tokens (prefill; decode never gets here).
/// On aarch64 every panel, the 1..=4 tail included, runs the prefill twins
/// (`gemm_nv8_groups_chain`, `gemm_q8_0_rows_pf`): fewer instructions per token, same bits.
fn gemm_range_wide(w: &Mat, xs: &[Xq], out_base: *mut f32, stride: usize, r0: usize, r1: usize) {
    let mut t = 0;
    while t < xs.len() {
        let n = (xs.len() - t).min(8);
        let base = unsafe { out_base.add(t * stride) };
        #[cfg(target_arch = "aarch64")]
        {
            panel_prefill(w, &xs[t..t + n], base, stride, r0, r1);
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            if n <= 4 {
                gemm_panel(w, &xs[t..t + n], base, stride, r0, r1);
            } else {
                gemm_panel8(w, &xs[t..t + n], base, stride, r0, r1);
            }
        }
        t += n;
    }
}

/// One prefill panel of 1..=8 tokens through the prefill kernels (Nv8 or Q8_0).
#[cfg(target_arch = "aarch64")]
fn panel_prefill(w: &Mat, xs: &[Xq], out_base: *mut f32, stride: usize, r0: usize, r1: usize) {
    let n = xs.len();
    debug_assert!((1..=8).contains(&n));
    let mut qs = [std::ptr::null(); 8];
    let mut ds = [std::ptr::null(); 8];
    let mut out = [std::ptr::null_mut(); 8];
    for (t, x) in xs.iter().enumerate() {
        assert!(x.q8s.len() >= x.len() && x.q8d.len() * 32 >= x.len(), "Q8 activation not prepared");
        qs[t] = x.q8s.as_ptr();
        ds[t] = x.q8d.as_ptr();
        out[t] = unsafe { out_base.add(t * stride) };
    }
    unsafe {
        match w.fmt {
            Fmt::Nv8 => {
                assert!(r0 % 8 == 0 && r1 % 8 == 0, "group gemm range {r0}..{r1}");
                let gb = crate::repack::nv8_group_bytes(w.cols);
                crate::neon::gemm_nv8_groups_chain(w.data.as_ptr(), w.cols, gb, r0 / 8, r1 / 8, &qs[..n], &ds[..n], &out[..n]);
            }
            Fmt::Q8_0 => crate::neon::gemm_q8_0_rows_pf(w.data.as_ptr(), w.row_bytes(), w.cols, r0, r1, &qs[..n], &ds[..n], &out[..n]),
            _ => unreachable!("prefill panel {:?}", w.fmt),
        }
    }
}

#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn gemm_panel8(w: &Mat, xs: &[Xq], out_base: *mut f32, stride: usize, r0: usize, r1: usize) {
    debug_assert!((5..=8).contains(&xs.len()));
    match w.fmt {
        Fmt::Nv8 => group8_wide(w, xs, out_base, stride, r0, r1),
        Fmt::Q8_0 => rows_q8_wide(w, xs, out_base, stride, r0, r1),
        _ => {
            // Unsupported wide format: two panels of four, same dots.
            gemm_panel(w, &xs[..4], out_base, stride, r0, r1);
            let base = unsafe { out_base.add(4 * stride) };
            gemm_panel(w, &xs[4..], base, stride, r0, r1);
        }
    }
}

#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn group8_wide(w: &Mat, xs: &[Xq], out_base: *mut f32, stride: usize, r0: usize, r1: usize) {
    assert!(r0 % 8 == 0 && r1 % 8 == 0, "group gemm range {r0}..{r1}");
    let n = xs.len();
    let mut qs = [std::ptr::null(); 8];
    let mut ds = [std::ptr::null(); 8];
    let mut out = [std::ptr::null_mut(); 8];
    for (t, x) in xs.iter().enumerate() {
        assert!(x.q8s.len() >= x.len() && x.q8d.len() * 32 >= x.len(), "Q8 activation not prepared");
        qs[t] = x.q8s.as_ptr();
        ds[t] = x.q8d.as_ptr();
        out[t] = unsafe { out_base.add(t * stride) };
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let gb = crate::repack::nv8_group_bytes(w.cols);
        crate::neon::gemm_nv8_groups(w.data.as_ptr(), w.cols, gb, r0 / 8, r1 / 8, &qs[..n], &ds[..n], &out[..n]);
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = (qs, ds, out);
        gemm_panel(w, &xs[..4], out_base, stride, r0, r1);
        let base = unsafe { out_base.add(4 * stride) };
        gemm_panel(w, &xs[4..], base, stride, r0, r1);
    }
}

#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn rows_q8_wide(w: &Mat, xs: &[Xq], out_base: *mut f32, stride: usize, r0: usize, r1: usize) {
    let n = xs.len();
    let mut qs = [std::ptr::null(); 8];
    let mut ds = [std::ptr::null(); 8];
    let mut out = [std::ptr::null_mut(); 8];
    for (t, x) in xs.iter().enumerate() {
        assert!(x.q8s.len() >= x.len() && x.q8d.len() * 32 >= x.len(), "Q8 activation not prepared");
        qs[t] = x.q8s.as_ptr();
        ds[t] = x.q8d.as_ptr();
        out[t] = unsafe { out_base.add(t * stride) };
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        crate::neon::gemm_q8_0_rows(w.data.as_ptr(), w.row_bytes(), w.cols, r0, r1, &qs[..n], &ds[..n], &out[..n]);
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = (qs, ds, out);
        gemm_panel(w, &xs[..4], out_base, stride, r0, r1);
        let base = unsafe { out_base.add(4 * stride) };
        gemm_panel(w, &xs[4..], base, stride, r0, r1);
    }
}

fn gemm_panel(w: &Mat, xs: &[Xq], out_base: *mut f32, stride: usize, r0: usize, r1: usize) {
    let n = xs.len();
    debug_assert!((1..=4).contains(&n));
    match w.fmt {
        Fmt::Nv8 => group8(w, xs, out_base, stride, r0, r1, true),
        Fmt::Q8x8 => group8(w, xs, out_base, stride, r0, r1, false),
        Fmt::Q8_0 => rows_q8(w, xs, out_base, stride, r0, r1),
        Fmt::BF16W => rows_bf16(w, xs, out_base, stride, r0, r1),
        _ => rows_dot(w, xs, out_base, stride, r0, r1),
    }
}

fn token_out(out_base: *mut f32, stride: usize, n: usize) -> [*mut f32; 4] {
    let mut o = [std::ptr::null_mut(); 4];
    for t in 0..n {
        o[t] = unsafe { out_base.add(t * stride) };
    }
    o
}

fn q8_ptrs(xs: &[Xq]) -> ([*const i8; 4], [*const f32; 4]) {
    let mut qs = [std::ptr::null(); 4];
    let mut ds = [std::ptr::null(); 4];
    for (t, x) in xs.iter().enumerate() {
        assert!(x.q8s.len() >= x.len() && x.q8d.len() * 32 >= x.len(), "Q8 activation not prepared");
        qs[t] = x.q8s.as_ptr();
        ds[t] = x.q8d.as_ptr();
    }
    (qs, ds)
}

fn group8(w: &Mat, xs: &[Xq], out_base: *mut f32, stride: usize, r0: usize, r1: usize, nv8: bool) {
    assert!(r0 % 8 == 0 && r1 % 8 == 0, "group gemm range {r0}..{r1}");
    let (qs, ds) = q8_ptrs(xs);
    let out = token_out(out_base, stride, xs.len());
    let n = xs.len();
    #[cfg(target_arch = "aarch64")]
    unsafe {
        if nv8 {
            let gb = crate::repack::nv8_group_bytes(w.cols);
            crate::neon::gemm_nv8_groups(w.data.as_ptr(), w.cols, gb, r0 / 8, r1 / 8, &qs[..n], &ds[..n], &out[..n]);
        } else {
            let gb = crate::repack::q8x8_group_bytes(w.cols);
            crate::neon::gemm_q8x8_groups(w.data.as_ptr(), w.cols, gb, r0 / 8, r1 / 8, &qs[..n], &ds[..n], &out[..n]);
        }
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let gb = if nv8 { crate::repack::nv8_group_bytes(w.cols) } else { crate::repack::q8x8_group_bytes(w.cols) };
        for g in r0 / 8..r1 / 8 {
            let rec = &w.data[g * gb..(g + 1) * gb];
            for t in 0..n {
                let row = if nv8 {
                    crate::repack::scalar_nv8_group(rec, w.cols, &xs[t].q8s, &xs[t].q8d)
                } else {
                    crate::repack::scalar_q8x8_group(rec, w.cols, &xs[t].q8s, &xs[t].q8d)
                };
                unsafe {
                    std::ptr::copy_nonoverlapping(row.as_ptr(), out[t].add((g - r0 / 8) * 8), 8);
                }
            }
        }
    }
}

fn rows_q8(w: &Mat, xs: &[Xq], out_base: *mut f32, stride: usize, r0: usize, r1: usize) {
    let (qs, ds) = q8_ptrs(xs);
    let out = token_out(out_base, stride, xs.len());
    let n = xs.len();
    #[cfg(target_arch = "aarch64")]
    unsafe {
        crate::neon::gemm_q8_0_rows(w.data.as_ptr(), w.row_bytes(), w.cols, r0, r1, &qs[..n], &ds[..n], &out[..n]);
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    rows_dot(w, xs, out_base, stride, r0, r1);
}

fn rows_bf16(w: &Mat, xs: &[Xq], out_base: *mut f32, stride: usize, r0: usize, r1: usize) {
    let mut xp = [std::ptr::null(); 4];
    for (t, x) in xs.iter().enumerate() {
        xp[t] = x.f.as_ptr();
    }
    let out = token_out(out_base, stride, xs.len());
    let n = xs.len();
    #[cfg(target_arch = "aarch64")]
    unsafe {
        crate::neon::gemm_bf16w_rows(w.data.as_ptr(), w.row_bytes(), w.cols, r0, r1, &xp[..n], &out[..n]);
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    rows_dot(w, xs, out_base, stride, r0, r1);
}

fn rows_dot(w: &Mat, xs: &[Xq], out_base: *mut f32, stride: usize, r0: usize, r1: usize) {
    let rb = w.row_bytes();
    for r in r0..r1 {
        let row = &w.data[r * rb..(r + 1) * rb];
        for (t, x) in xs.iter().enumerate() {
            unsafe {
                *out_base.add(t * stride + (r - r0)) = dot_row(w.fmt, row, x);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::Xq;
    use crate::mat::Fmt;
    use crate::repack::{to_nv8, to_q8x8};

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

    fn q8_mat(fmt_src: Fmt, rows: usize, cols: usize, rng: &mut Rng) -> Mat {
        let rb = fmt_src.row_bytes(cols);
        let mut data = vec![0u8; rows * rb];
        for x in data.iter_mut() {
            *x = rng.next() as u8;
        }
        if fmt_src == Fmt::Q8_0 {
            for row in 0..rows {
                for b in 0..cols / 32 {
                    let s = half::f16::from_f32(0.001 + (rng.next() % 1000) as f32 / 1e5).to_bits().to_le_bytes();
                    data[row * rb + b * 34] = s[0];
                    data[row * rb + b * 34 + 1] = s[1];
                }
            }
        }
        let m = Mat { fmt: fmt_src, rows, cols, data };
        if fmt_src == Fmt::Nv16 {
            to_nv8(&m, None).unwrap()
        } else if fmt_src == Fmt::Q8_0 && rows % 8 == 0 {
            // caller picks q8x8 vs raw by passing Q8_0 and then converting outside when wanted
            m
        } else {
            m
        }
    }

    fn bf16_mat(rows: usize, cols: usize, rng: &mut Rng) -> Mat {
        let mut data = vec![0u8; rows * cols * 2];
        for x in data.iter_mut() {
            *x = rng.next() as u8;
        }
        Mat { fmt: Fmt::BF16W, rows, cols, data }
    }

    fn xqs(fmt: Fmt, cols: usize, n: usize, rng: &mut Rng) -> Vec<Xq> {
        (0..n)
            .map(|_| {
                let v: Vec<f32> = (0..cols).map(|_| rng.f()).collect();
                let mut x = Xq::new();
                x.set(&v);
                x.prepare(fmt);
                x
            })
            .collect()
    }

    fn run(w: &Mat, xs: &[Xq]) -> Vec<f32> {
        let mut out = vec![0f32; xs.len() * w.rows];
        gemm_range(w, xs, out.as_mut_ptr(), w.rows, 0, w.rows);
        out
    }

    fn assert_batch(w: &Mat, cols_fmt: Fmt, cols: usize) {
        let mut rng = Rng(0xC0FFEE ^ (w.rows as u64) << 17 ^ w.cols as u64);
        let xs = xqs(cols_fmt, cols, 9, &mut rng);
        let all = run(w, &xs);
        for t in 0..9 {
            let one = run(w, &xs[t..t + 1]);
            for r in 0..w.rows {
                let got = all[t * w.rows + r];
                let want = one[r];
                assert_eq!(got.to_bits(), want.to_bits(), "{:?} {}x{} T={} row {r}", w.fmt, w.rows, w.cols, t + 1);
            }
        }
        if w.rows >= 32 && (w.fmt == Fmt::Nv8 || w.fmt == Fmt::Q8x8 || w.rows % 8 == 0) {
            let mut part = vec![0f32; xs.len() * w.rows];
            gemm_range(w, &xs, unsafe { part.as_mut_ptr().add(8) }, w.rows, 8, 24);
            for t in 0..xs.len() {
                for r in 8..24 {
                    assert_eq!(part[t * w.rows + r].to_bits(), all[t * w.rows + r].to_bits(), "partial {r}");
                }
            }
        }
    }

    #[test]
    fn batch_invariance_nv8() {
        let mut rng = Rng(1);
        let a = q8_mat(Fmt::Nv16, 64, 288, &mut rng);
        let b = q8_mat(Fmt::Nv16, 32, 64, &mut rng);
        assert_eq!(a.fmt, Fmt::Nv8);
        assert_batch(&a, Fmt::Nv8, 288);
        assert_batch(&b, Fmt::Nv8, 64);
    }

    #[test]
    fn batch_invariance_q8x8() {
        let mut rng = Rng(2);
        let raw = q8_mat(Fmt::Q8_0, 64, 256, &mut rng);
        let m = to_q8x8(&raw).unwrap();
        assert_batch(&m, Fmt::Q8x8, 256);
    }

    #[test]
    fn batch_invariance_q8_0() {
        let mut rng = Rng(3);
        let m = q8_mat(Fmt::Q8_0, 40, 96, &mut rng);
        assert_eq!(m.fmt, Fmt::Q8_0);
        assert_batch(&m, Fmt::Q8_0, 96);
        let m2 = q8_mat(Fmt::Q8_0, 17, 64, &mut rng);
        assert_batch(&m2, Fmt::Q8_0, 64);
    }

    #[test]
    fn batch_invariance_bf16w() {
        let mut rng = Rng(4);
        let m = bf16_mat(24, 20, &mut rng);
        assert_batch(&m, Fmt::BF16W, 20);
        let m2 = bf16_mat(16, 64, &mut rng);
        assert_batch(&m2, Fmt::BF16W, 64);
    }

    /// The multi-panel path walks rows in cache-sized blocks: forcing tiny blocks must not
    /// change a single bit (every row is still the same kernel on the same tokens).
    #[test]
    fn row_blocks_match_unblocked() {
        let mut rng = Rng(8);
        let mats = [q8_mat(Fmt::Nv16, 64, 288, &mut rng), q8_mat(Fmt::Q8_0, 72, 96, &mut rng), bf16_mat(40, 64, &mut rng)];
        for m in &mats {
            let xs = xqs(m.fmt, m.cols, 19, &mut rng);
            let mut one = vec![0f32; xs.len() * m.rows];
            for t in 0..xs.len() {
                gemm_range(m, &xs[t..t + 1], unsafe { one.as_mut_ptr().add(t * m.rows) }, m.rows, 0, m.rows);
            }
            set_block_bytes(1);
            let mut blk = vec![0f32; xs.len() * m.rows];
            gemm_range(m, &xs, blk.as_mut_ptr(), m.rows, 0, m.rows);
            set_block_bytes(64 * 1024);
            for (i, (a, b)) in blk.iter().zip(&one).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "{:?} [{i}]", m.fmt);
            }
        }
        // Q8_0 prefill walk (scales gathered once per call): odd row count, a sub-range that
        // starts inside a block, 130 tokens (16 full panels + a 2-token tail), tiny blocks.
        let m = q8_mat(Fmt::Q8_0, 37, 96, &mut rng);
        let xs = xqs(Fmt::Q8_0, 96, 130, &mut rng);
        let (r0, r1) = (3usize, 37usize);
        let h = r1 - r0;
        let mut one = vec![0f32; xs.len() * h];
        for t in 0..xs.len() {
            gemm_range(&m, &xs[t..t + 1], unsafe { one.as_mut_ptr().add(t * h) }, h, r0, r1);
        }
        for bytes in [1usize, 300, 64 * 1024] {
            set_block_bytes(bytes);
            let mut got = vec![f32::NAN; xs.len() * h];
            gemm_range(&m, &xs, got.as_mut_ptr(), h, r0, r1);
            for (i, (a, b)) in got.iter().zip(&one).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "q8 130 tokens block {bytes} [{i}]");
            }
        }
        set_block_bytes(64 * 1024);
    }

    /// BF16 x several tokens (tokens in lanes) equals the scalar one-token chain
    /// (`dot_row_scalar`) bit for bit: 1..=19 tokens (8-token panels plus ragged tails),
    /// row tiles of 4 plus 1-3 remainder rows, column counts with and without a 4-column
    /// tail, and row sub-ranges.
    #[test]
    fn bf16_tokens_match_scalar_chain() {
        let mut rng = Rng(9);
        for (rows, cols) in [(6usize, 2304usize), (32, 2304), (9, 37), (5, 64), (3, 6), (13, 1)] {
            let mut data = vec![0u8; rows * cols * 2];
            for k in 0..rows * cols {
                // Finite bf16 values over a wide range (random sign, exponent 100..=154).
                let e = 100 + (rng.next() % 55) as u16;
                let b = ((rng.next() & 1) as u16) << 15 | e << 7 | (rng.next() & 0x7f) as u16;
                data[k * 2..k * 2 + 2].copy_from_slice(&b.to_le_bytes());
            }
            let m = Mat { fmt: Fmt::BF16, rows, cols, data };
            let rb = m.row_bytes();
            for nt in [1usize, 2, 3, 4, 5, 7, 8, 9, 16, 19] {
                let xs = xqs(Fmt::BF16, cols, nt, &mut rng);
                for (r0, r1) in [(0, rows), (1, rows), (rows / 2, rows), (0, 1)] {
                    if r0 >= r1 {
                        continue;
                    }
                    let h = r1 - r0;
                    let mut out = vec![f32::NAN; nt * h];
                    gemm_range(&m, &xs, out.as_mut_ptr(), h, r0, r1);
                    for t in 0..nt {
                        for r in r0..r1 {
                            let want = crate::kernels::dot_row_scalar(Fmt::BF16, &m.data[r * rb..(r + 1) * rb], &xs[t]);
                            let got = out[t * h + r - r0];
                            assert_eq!(got.to_bits(), want.to_bits(), "{rows}x{cols} nt={nt} rows {r0}..{r1} t={t} r={r}");
                        }
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn q8_and_bf16_match_legacy_kernel() {
        let mut rng = Rng(5);
        let m = q8_mat(Fmt::Q8_0, 5, 96, &mut rng);
        let xs = xqs(Fmt::Q8_0, 96, 1, &mut rng);
        let got = run(&m, &xs);
        let rb = m.row_bytes();
        for r in 0..m.rows {
            let legacy = unsafe { crate::neon::dot_q8_0_legacy(&m.data[r * rb..(r + 1) * rb], &xs[0].q8s, &xs[0].q8d) };
            assert_eq!(got[r].to_bits(), legacy.to_bits(), "q8 row {r}");
        }
        let b = bf16_mat(3, 20, &mut rng);
        let xb = xqs(Fmt::BF16W, 20, 1, &mut rng);
        let gotb = run(&b, &xb);
        let rb = b.row_bytes();
        for r in 0..b.rows {
            let legacy = unsafe { crate::neon::dot_bf16w_legacy(&b.data[r * rb..(r + 1) * rb], &xb[0].f) };
            assert_eq!(gotb[r].to_bits(), legacy.to_bits(), "bf16 row {r}");
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn nv8_matches_legacy_group() {
        let mut rng = Rng(6);
        // Q8_0 activations are 32-wide, so an Nv8 row is always an even number of 16-wide sub-blocks.
        let m = q8_mat(Fmt::Nv16, 16, 96, &mut rng);
        let xs = xqs(Fmt::Nv8, 96, 1, &mut rng);
        let got = run(&m, &xs);
        let gb = crate::repack::nv8_group_bytes(m.cols);
        for g in 0..m.rows / 8 {
            let (a, b) = unsafe { crate::repack::neon_nv8_group_legacy(m.data.as_ptr().add(g * gb), m.cols, xs[0].q8s.as_ptr(), xs[0].q8d.as_ptr()) };
            for k in 0..4 {
                assert_eq!(got[g * 8 + k].to_bits(), a[k].to_bits(), "lo {g} {k}");
                assert_eq!(got[g * 8 + 4 + k].to_bits(), b[k].to_bits(), "hi {g} {k}");
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn q8x8_matches_legacy_group() {
        let mut rng = Rng(7);
        let raw = q8_mat(Fmt::Q8_0, 16, 96, &mut rng);
        let m = to_q8x8(&raw).unwrap();
        let xs = xqs(Fmt::Q8x8, 96, 1, &mut rng);
        let got = run(&m, &xs);
        let gb = crate::repack::q8x8_group_bytes(m.cols);
        for g in 0..m.rows / 8 {
            let (a, b) = unsafe { crate::repack::neon_q8x8_group_legacy(m.data.as_ptr().add(g * gb), m.cols, xs[0].q8s.as_ptr(), xs[0].q8d.as_ptr()) };
            for k in 0..4 {
                assert_eq!(got[g * 8 + k].to_bits(), a[k].to_bits(), "lo {g} {k}");
                assert_eq!(got[g * 8 + 4 + k].to_bits(), b[k].to_bits(), "hi {g} {k}");
            }
        }
    }
}
