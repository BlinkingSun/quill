//! Minimal GGUF v3 reader: metadata, tensor directory, and mmap'd tensor data.

use anyhow::{bail, Context, Result};
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

#[derive(Debug, Clone)]
pub enum Meta {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    Arr(Vec<Meta>),
}

impl Meta {
    pub fn as_u64(&self) -> Option<u64> {
        Some(match *self {
            Meta::U8(v) => v as u64,
            Meta::I8(v) => v as u64,
            Meta::U16(v) => v as u64,
            Meta::I16(v) => v as u64,
            Meta::U32(v) => v as u64,
            Meta::I32(v) => v as u64,
            Meta::U64(v) => v,
            Meta::I64(v) => v as u64,
            Meta::Bool(v) => v as u64,
            _ => return None,
        })
    }
    pub fn as_f64(&self) -> Option<f64> {
        Some(match *self {
            Meta::F32(v) => v as f64,
            Meta::F64(v) => v,
            _ => return self.as_u64().map(|v| v as f64),
        })
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Meta::Str(s) => Some(s),
            _ => None,
        }
    }
}

/// ggml tensor types this engine understands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GType {
    F32,
    F16,
    Q8_0,
    BF16,
    NVFP4,
    Other(u32),
}

impl GType {
    pub fn from_u32(v: u32) -> GType {
        match v {
            0 => GType::F32,
            1 => GType::F16,
            8 => GType::Q8_0,
            30 => GType::BF16,
            40 => GType::NVFP4,
            x => GType::Other(x),
        }
    }
    /// (elements per block, bytes per block)
    pub fn block(self) -> (usize, usize) {
        match self {
            GType::F32 => (1, 4),
            GType::F16 => (1, 2),
            GType::BF16 => (1, 2),
            GType::Q8_0 => (32, 34),
            GType::NVFP4 => (64, 36),
            GType::Other(_) => (0, 0),
        }
    }
    pub fn row_bytes(self, n: usize) -> usize {
        let (be, bb) = self.block();
        assert!(be > 0 && n % be == 0, "row of {n} elements not divisible by block {be} for {self:?}");
        n / be * bb
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// ggml order: dims[0] is the contiguous (input) dimension
    pub dims: Vec<usize>,
    pub ty: GType,
    pub offset: usize,
}

impl TensorInfo {
    pub fn n_elements(&self) -> usize {
        self.dims.iter().product()
    }
    pub fn n_bytes(&self) -> usize {
        let (be, bb) = self.ty.block();
        self.n_elements() / be * bb
    }
}

/// Parsed GGUF header: metadata and tensor directory.
pub struct Header {
    pub meta: HashMap<String, Meta>,
    pub tensors: HashMap<String, TensorInfo>,
    pub data_start: usize,
}

pub struct Gguf {
    pub mmap: Mmap,
    pub h: Header,
}

struct Cursor<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.p + n > self.b.len() {
            bail!("gguf: truncated header");
        }
        let s = &self.b[self.p..self.p + n];
        self.p += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()? as usize;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn value(&mut self, t: u32) -> Result<Meta> {
        Ok(match t {
            0 => Meta::U8(self.u8()?),
            1 => Meta::I8(self.u8()? as i8),
            2 => Meta::U16(self.u16()?),
            3 => Meta::I16(self.u16()? as i16),
            4 => Meta::U32(self.u32()?),
            5 => Meta::I32(self.u32()? as i32),
            6 => Meta::F32(f32::from_bits(self.u32()?)),
            7 => Meta::Bool(self.u8()? != 0),
            8 => Meta::Str(self.string()?),
            9 => {
                let at = self.u32()?;
                let n = self.u64()? as usize;
                let mut v = Vec::with_capacity(n.min(1 << 20));
                for _ in 0..n {
                    v.push(self.value(at)?);
                }
                Meta::Arr(v)
            }
            10 => Meta::U64(self.u64()?),
            11 => Meta::I64(self.u64()? as i64),
            12 => Meta::F64(f64::from_bits(self.u64()?)),
            x => bail!("gguf: unknown metadata type {x}"),
        })
    }
}

impl Gguf {
    pub fn open(path: &Path) -> Result<Gguf> {
        let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&f)? };
        let h = Header::parse(&mmap)?;
        Ok(Gguf { mmap, h })
    }
    pub fn info(&self, name: &str) -> Result<&TensorInfo> {
        self.h.info(name)
    }
    pub fn has(&self, name: &str) -> bool {
        self.h.has(name)
    }
    pub fn bytes(&self, name: &str) -> Result<&[u8]> {
        let t = self.h.info(name)?;
        let s = self.h.data_start + t.offset;
        Ok(&self.mmap[s..s + t.n_bytes()])
    }
}

impl Header {
    pub fn parse(bytes: &[u8]) -> Result<Header> {
        let (meta, tensors, data_start) = {
            let mut c = Cursor { b: bytes, p: 0 };
            if c.take(4)? != b"GGUF" {
                bail!("not a GGUF file");
            }
            let ver = c.u32()?;
            if ver < 2 {
                bail!("unsupported GGUF version {ver}");
            }
            let n_tensors = c.u64()? as usize;
            let n_kv = c.u64()? as usize;
            let mut meta = HashMap::new();
            for _ in 0..n_kv {
                let k = c.string()?;
                let t = c.u32()?;
                let v = c.value(t)?;
                meta.insert(k, v);
            }
            let mut tensors = HashMap::new();
            for _ in 0..n_tensors {
                let name = c.string()?;
                let nd = c.u32()? as usize;
                let mut dims = Vec::with_capacity(nd);
                for _ in 0..nd {
                    dims.push(c.u64()? as usize);
                }
                let ty = GType::from_u32(c.u32()?);
                let offset = c.u64()? as usize;
                tensors.insert(name.clone(), TensorInfo { name, dims, ty, offset });
            }
            let align = meta.get("general.alignment").and_then(|m| m.as_u64()).unwrap_or(32) as usize;
            let data_start = (c.p + align - 1) / align * align;
            (meta, tensors, data_start)
        };
        Ok(Header { meta, tensors, data_start })
    }

    pub fn u64(&self, key: &str) -> Result<u64> {
        self.meta.get(key).and_then(|m| m.as_u64()).with_context(|| format!("missing/invalid key {key}"))
    }
    pub fn f32(&self, key: &str) -> Result<f32> {
        self.meta.get(key).and_then(|m| m.as_f64()).map(|v| v as f32).with_context(|| format!("missing/invalid key {key}"))
    }
    pub fn f32_or(&self, key: &str, d: f32) -> f32 {
        self.meta.get(key).and_then(|m| m.as_f64()).map(|v| v as f32).unwrap_or(d)
    }
    pub fn arr_u64(&self, key: &str) -> Result<Vec<u64>> {
        match self.meta.get(key) {
            Some(Meta::Arr(v)) => v.iter().map(|m| m.as_u64().context("array element")).collect(),
            Some(m) => Ok(vec![m.as_u64().context("scalar")?]),
            None => bail!("missing key {key}"),
        }
    }

    pub fn info(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors.get(name).with_context(|| format!("missing tensor {name}"))
    }
    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }
}
