//! Weight matrices in the formats Quill computes with, and slicing them out of a GGUF for one rank.
//!
//! Row-major: a matrix has `rows` outputs, each a contiguous run of `cols` inputs.
//! NVFP4 is repacked into 16-element sub-block units (`Nv16`) so that a rank can take any
//! column range that is a multiple of 16 (the GGUF block is 64 wide, and 1152/4 = 288 is not
//! a multiple of 64). The repack is lossless: the same scale byte and nibbles, regrouped.

use crate::gguf::{GType, Gguf};
use anyhow::{bail, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fmt {
    F32,
    F16,
    BF16,
    /// 32-element blocks: f16 scale + 32 x i8
    Q8_0,
    /// 16-element NVFP4 sub-blocks: UE4M3 scale byte + 8 bytes of E2M1 nibbles
    /// (low nibble j = element j, high nibble j = element j + 8)
    Nv16,
    /// NVFP4 repacked in 8-row groups (see repack.rs); compute-only, never stored
    Nv8,
    /// Q8_0 repacked in 8-row groups (see repack.rs); compute-only, never stored
    Q8x8,
    /// bf16 weights multiplied with f32 activations: a lossless 2x smaller form of an F32 tensor
    /// whose values are all exactly bf16 (the source checkpoint stored them in bf16)
    BF16W,
}

impl Fmt {
    pub fn block(self) -> (usize, usize) {
        match self {
            Fmt::F32 => (1, 4),
            Fmt::F16 | Fmt::BF16 | Fmt::BF16W => (1, 2),
            Fmt::Q8_0 => (32, 34),
            Fmt::Nv16 => (16, 9),
            Fmt::Nv8 | Fmt::Q8x8 => panic!("{self:?} has no per-row layout"),
        }
    }
    pub fn row_bytes(self, cols: usize) -> usize {
        let (be, bb) = self.block();
        assert!(cols % be == 0, "{cols} columns not a multiple of {be} for {self:?}");
        cols / be * bb
    }
    /// Shard tag. v1 files only used 0..=4; v2 also stores the compute formats.
    pub fn tag(self) -> u8 {
        match self {
            Fmt::F32 => 0,
            Fmt::F16 => 1,
            Fmt::BF16 => 2,
            Fmt::Q8_0 => 3,
            Fmt::Nv16 => 4,
            Fmt::Nv8 => 5,
            Fmt::Q8x8 => 6,
            Fmt::BF16W => 7,
        }
    }
    pub fn from_tag(t: u8) -> Result<Fmt> {
        Ok(match t {
            0 => Fmt::F32,
            1 => Fmt::F16,
            2 => Fmt::BF16,
            3 => Fmt::Q8_0,
            4 => Fmt::Nv16,
            5 => Fmt::Nv8,
            6 => Fmt::Q8x8,
            7 => Fmt::BF16W,
            _ => bail!("bad format tag {t}"),
        })
    }
}

#[derive(Clone)]
pub struct Mat {
    pub fmt: Fmt,
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<u8>,
}

impl Mat {
    pub fn row_bytes(&self) -> usize {
        self.fmt.row_bytes(self.cols)
    }
    pub fn row(&self, r: usize) -> &[u8] {
        let rb = self.row_bytes();
        &self.data[r * rb..(r + 1) * rb]
    }
    pub fn empty() -> Mat {
        Mat { fmt: Fmt::F32, rows: 0, cols: 0, data: Vec::new() }
    }
    pub fn is_empty(&self) -> bool {
        self.rows == 0
    }
    /// Dequantize the whole matrix to f32 (only for small tensors: norms, tables, queries).
    pub fn to_f32(&self) -> Vec<f32> {
        // Empty data is a v1-cut placeholder. The caller discards the result.
        if self.data.is_empty() {
            return vec![0f32; self.rows.saturating_mul(self.cols)];
        }
        let mut out = vec![0f32; self.rows * self.cols];
        for r in 0..self.rows {
            dequant_row(self.fmt, self.row(r), &mut out[r * self.cols..(r + 1) * self.cols]);
        }
        out
    }
}

/// Convert one GGUF row (all `n` elements) into `fmt`-encoded bytes for columns [c0, c1).
fn convert_row(src_ty: GType, src: &[u8], n: usize, c0: usize, c1: usize) -> Result<(Fmt, Vec<u8>)> {
    Ok(match src_ty {
        GType::F32 => (Fmt::F32, src[c0 * 4..c1 * 4].to_vec()),
        GType::F16 => (Fmt::F16, src[c0 * 2..c1 * 2].to_vec()),
        GType::BF16 => (Fmt::BF16, src[c0 * 2..c1 * 2].to_vec()),
        GType::Q8_0 => {
            if c0 % 32 != 0 || c1 % 32 != 0 {
                bail!("Q8_0 column slice {c0}..{c1} not block aligned");
            }
            (Fmt::Q8_0, src[c0 / 32 * 34..c1 / 32 * 34].to_vec())
        }
        GType::NVFP4 => {
            if c0 % 16 != 0 || c1 % 16 != 0 {
                bail!("NVFP4 column slice {c0}..{c1} not sub-block aligned");
            }
            let mut out = Vec::with_capacity((c1 - c0) / 16 * 9);
            for sb in c0 / 16..c1 / 16 {
                let blk = &src[(sb / 4) * 36..(sb / 4) * 36 + 36];
                let s = sb % 4;
                out.push(blk[s]);
                out.extend_from_slice(&blk[4 + s * 8..4 + s * 8 + 8]);
            }
            let _ = n;
            (Fmt::Nv16, out)
        }
        GType::Other(t) => bail!("unsupported ggml type {t}"),
    })
}

fn fmt_of(ty: GType) -> Result<Fmt> {
    Ok(match ty {
        GType::F32 => Fmt::F32,
        GType::F16 => Fmt::F16,
        GType::BF16 => Fmt::BF16,
        GType::Q8_0 => Fmt::Q8_0,
        GType::NVFP4 => Fmt::Nv16,
        GType::Other(t) => bail!("unsupported ggml type {t}"),
    })
}

/// Slice a matrix out of a GGUF tensor.
/// `name`: tensor; `expert`: index into dims[2] for 3-D expert tensors;
/// `row_ranges`: output rows to take (concatenated in order); `cols`: input column range.
/// Large row counts are converted on several threads; each thread writes a
/// disjoint row range, then the pieces are concatenated in row order.
pub fn slice(g: &Gguf, name: &str, expert: Option<usize>, row_ranges: &[(usize, usize)], cols: Option<(usize, usize)>) -> Result<Mat> {
    let t = g.info(name)?.clone();
    let n = t.dims[0];
    let total_rows = if t.dims.len() >= 2 { t.dims[1] } else { 1 };
    let src_rb = t.ty.row_bytes(n);
    let base = g.bytes(name)?;
    let ebase = match expert {
        Some(e) => {
            assert!(t.dims.len() == 3 && e < t.dims[2]);
            e * total_rows * src_rb
        }
        None => 0,
    };
    let (c0, c1) = cols.unwrap_or((0, n));
    let mut src_rows: Vec<usize> = Vec::new();
    for &(r0, r1) in row_ranges {
        assert!(r1 <= total_rows, "{name}: rows {r0}..{r1} > {total_rows}");
        src_rows.extend(r0..r1);
    }
    let rows = src_rows.len();
    if rows == 0 {
        return Ok(Mat { fmt: Fmt::F32, rows: 0, cols: c1 - c0, data: Vec::new() });
    }
    let fmt = fmt_of(t.ty)?;
    let rb = match fmt {
        Fmt::F32 => (c1 - c0) * 4,
        Fmt::F16 | Fmt::BF16 => (c1 - c0) * 2,
        Fmt::Q8_0 => (c1 - c0) / 32 * 34,
        Fmt::Nv16 => (c1 - c0) / 16 * 9,
        Fmt::Nv8 | Fmt::Q8x8 | Fmt::BF16W => bail!("gguf slice cannot produce {fmt:?}"),
    };
    let mut data = vec![0u8; rows * rb];
    let ty = t.ty;
    // `usize` keeps the worker closure Send. Each index belongs to one chunk,
    // so the byte ranges [i*rb, (i+1)*rb) never alias.
    let dst = data.as_mut_ptr() as usize;
    par_idx(rows, 128, |i0, i1| {
        for i in i0..i1 {
            let r = src_rows[i];
            let src = &base[ebase + r * src_rb..ebase + (r + 1) * src_rb];
            let (_, bytes) = convert_row(ty, src, n, c0, c1)?;
            if bytes.len() != rb {
                bail!("{name}: converted row is {} bytes, expected {rb}", bytes.len());
            }
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), (dst + i * rb) as *mut u8, rb);
            }
        }
        Ok(())
    })?;
    Ok(Mat { fmt, rows, cols: c1 - c0, data })
}

/// Whole tensor (all rows, all columns; 3-D tensors are not allowed here).
pub fn whole(g: &Gguf, name: &str) -> Result<Mat> {
    let t = g.info(name)?;
    let rows = if t.dims.len() >= 2 { t.dims[1..].iter().product() } else { 1 };
    slice(g, name, None, &[(0, rows)], None)
}

/// Optional whole tensor.
pub fn whole_opt(g: &Gguf, name: &str) -> Result<Option<Mat>> {
    if g.has(name) {
        Ok(Some(whole(g, name)?))
    } else {
        Ok(None)
    }
}

pub fn f16_to_f32(b: u16) -> f32 {
    half::f16::from_bits(b).to_f32()
}
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// E2M1 code -> value * 2 (ggml's kvalues_mxfp4)
pub const KVALUES: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// UE4M3 scale byte -> f32 * 0.5 (matching ggml_ue4m3_to_fp32, which folds in the x2 of KVALUES)
pub fn ue4m3(x: u8) -> f32 {
    if x == 0 || x == 0x7F {
        return 0.0;
    }
    let exp = ((x >> 3) & 0xF) as i32;
    let man = (x & 0x7) as f32;
    let raw = if exp == 0 { man * (2f32).powi(-9) } else { (1.0 + man / 8.0) * (2f32).powi(exp - 7) };
    raw * 0.5
}

pub fn ue4m3_table() -> [f32; 256] {
    let mut t = [0f32; 256];
    for i in 0..256 {
        t[i] = ue4m3(i as u8);
    }
    t
}

pub fn dequant_row(fmt: Fmt, row: &[u8], out: &mut [f32]) {
    match fmt {
        Fmt::F32 => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = f32::from_le_bytes(row[i * 4..i * 4 + 4].try_into().unwrap());
            }
        }
        Fmt::F16 => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = f16_to_f32(u16::from_le_bytes([row[i * 2], row[i * 2 + 1]]));
            }
        }
        Fmt::BF16 | Fmt::BF16W => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = bf16_to_f32(u16::from_le_bytes([row[i * 2], row[i * 2 + 1]]));
            }
        }
        Fmt::Q8_0 => {
            for b in 0..out.len() / 32 {
                let blk = &row[b * 34..b * 34 + 34];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for j in 0..32 {
                    out[b * 32 + j] = d * (blk[2 + j] as i8) as f32;
                }
            }
        }
        Fmt::Nv8 | Fmt::Q8x8 => panic!("dequant_row on repacked {fmt:?}"),
        Fmt::Nv16 => {
            for s in 0..out.len() / 16 {
                let u = &row[s * 9..s * 9 + 9];
                let d = ue4m3(u[0]);
                for j in 0..8 {
                    out[s * 16 + j] = KVALUES[(u[1 + j] & 0xF) as usize] as f32 * d;
                    out[s * 16 + j + 8] = KVALUES[(u[1 + j] >> 4) as usize] as f32 * d;
                }
            }
        }
    }
}

/// If every value of an F32 matrix is exactly representable in bf16, return it as BF16W.
pub fn f32_to_bf16w_lossless(m: &Mat) -> Option<Mat> {
    if m.fmt != Fmt::F32 {
        return None;
    }
    let mut data = Vec::with_capacity(m.data.len() / 2);
    for c in m.data.chunks_exact(4) {
        let bits = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        if bits & 0xFFFF != 0 {
            return None;
        }
        data.extend_from_slice(&((bits >> 16) as u16).to_le_bytes());
    }
    Some(Mat { fmt: Fmt::BF16W, rows: m.rows, cols: m.cols, data })
}

/// Nesting parallel work (experts inside a rank that is already parallel) is
/// serialized so a load does not start cores*cores threads.
static PAR_DEPTH: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

struct DepthGuard;
impl DepthGuard {
    fn enter() -> Self {
        PAR_DEPTH.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        DepthGuard
    }
}
impl Drop for DepthGuard {
    fn drop(&mut self) {
        PAR_DEPTH.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

fn thread_count(n: usize, min_n: usize) -> usize {
    if n < min_n || PAR_DEPTH.load(std::sync::atomic::Ordering::Relaxed) > 0 {
        return 1;
    }
    let avail = std::thread::available_parallelism().map(|p| p.get()).unwrap_or(4);
    avail.min(n).min(8).max(1)
}

/// Run `f(i0, i1)` over contiguous index chunks. `f` returns on the first error.
pub(crate) fn par_idx<F>(n: usize, min_n: usize, f: F) -> Result<()>
where
    F: Fn(usize, usize) -> Result<()> + Sync,
{
    let th = thread_count(n, min_n);
    if th <= 1 {
        return f(0, n);
    }
    let _guard = DepthGuard::enter();
    let chunk = (n + th - 1) / th;
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for t in 0..th {
            let a = t * chunk;
            let b = ((t + 1) * chunk).min(n);
            if a >= b {
                continue;
            }
            let f = &f;
            handles.push(scope.spawn(move || f(a, b)));
        }
        for h in handles {
            h.join().expect("row worker panicked")?;
        }
        Ok(())
    })
}

/// `f(i)` for i in 0..n, results concatenated in index order.
pub(crate) fn par_map<T, F>(n: usize, min_n: usize, f: F) -> Result<Vec<T>>
where
    T: Send,
    F: Fn(usize) -> Result<T> + Sync,
{
    let th = thread_count(n, min_n);
    if th <= 1 {
        return (0..n).map(&f).collect();
    }
    let _guard = DepthGuard::enter();
    let chunk = (n + th - 1) / th;
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for t in 0..th {
            let a = t * chunk;
            let b = ((t + 1) * chunk).min(n);
            if a >= b {
                continue;
            }
            let f = &f;
            handles.push(scope.spawn(move || -> Result<Vec<T>> {
                let mut v = Vec::with_capacity(b - a);
                for i in a..b {
                    v.push(f(i)?);
                }
                Ok(v)
            }));
        }
        let mut out = Vec::with_capacity(n);
        for h in handles {
            out.extend(h.join().expect("worker panicked")?);
        }
        Ok(out)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_tags_roundtrip() {
        for fmt in [Fmt::F32, Fmt::F16, Fmt::BF16, Fmt::Q8_0, Fmt::Nv16, Fmt::Nv8, Fmt::Q8x8, Fmt::BF16W] {
            assert_eq!(Fmt::from_tag(fmt.tag()).unwrap(), fmt);
        }
    }

    #[test]
    fn par_map_keeps_order() {
        let v = par_map(200, 4, |i| Ok::<usize, anyhow::Error>(i * 3)).unwrap();
        assert_eq!(v, (0..200).map(|i| i * 3).collect::<Vec<_>>());
    }
}
