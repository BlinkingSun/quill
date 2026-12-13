//! Weight sources for one rank: slice from a full GGUF, or read a pre-cut shard file.
//!
//! v1 (`QUILLSHD` version 1) stores the slices `Weights::load` *requests*, and the
//! loader runs the same repack / fuse / slim path as a GGUF. Those files stay readable.
//!
//! v2 (version 2) stores the matrices `Weights::load` *returns* (Nv8, fused wqgr,
//! BF16W, whatever `repack::LAYOUT_TAG` names), plus that tag. The data region is
//! one page-aligned span. Load reads it in a few large sequential passes (4 threads
//! on disjoint ranges), then each matrix takes one copy out of that arena.
//! `Mat.data` stays a `Vec<u8>` because the kernel lane builds `Mat { data: Vec<u8> }`
//! directly; an arena borrow would break those struct literals. The arena is dropped
//! before `Shard::open` returns.
//!
//! v2 layout:
//!   "QUILLSHD" | u32 2 | u32 rank | u32 nranks
//!   | u64 dir_off | u64 data_len | u64 data_off | u64 n_mats
//!   | u32 tag_len | tag | u64 header_len | GGUF header bytes
//!   | pad to page alignment
//!   | data region (each matrix 64-byte aligned inside it)
//!   | directory: n x (u32 key_len, key, u8 fmt, u64 rows, u64 cols, u64 off, u64 len)

use crate::gguf::{Gguf, Header};
use crate::mat::{self, Fmt, Mat};
use anyhow::{bail, Context, Result};
use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub struct Shard {
    pub header: Header,
    pub rank: usize,
    pub nranks: usize,
    pub version: u32,
    /// Empty on v1. v2: the layout tag the file was cut with.
    pub layout: String,
    mats: RefCell<HashMap<String, Mat>>,
}

pub struct ShardInfo {
    pub version: u32,
    pub rank: usize,
    pub nranks: usize,
    pub layout: String,
    pub n_mats: usize,
    pub data_bytes: u64,
}

pub enum Loader<'a> {
    Full { g: &'a Gguf, record: Option<RefCell<Vec<(String, Mat)>>> },
    Shard(&'a Shard),
}

fn skey(name: &str, expert: Option<usize>, rows: &[(usize, usize)], cols: Option<(usize, usize)>) -> String {
    format!("S|{name}|{expert:?}|{rows:?}|{cols:?}")
}
fn wkey(name: &str) -> String {
    format!("W|{name}")
}

/// Tag stored in a v2 shard. Env switches change bytes, so they are part of the tag.
pub fn effective_layout_tag() -> String {
    let mut s = crate::repack::LAYOUT_TAG.to_string();
    if std::env::var_os("QUILL_Q8X8").is_some() {
        s.push_str("+q8x8");
    }
    if std::env::var_os("QUILL_NOREPACK").is_some() {
        s.push_str("+norepack");
    }
    if std::env::var_os("QUILL_NOSLIM").is_some() {
        s.push_str("+noslim");
    }
    s
}

/// A directory of `rank{R}-of-{N}.qsh` is accepted anywhere a shard path is.
pub fn resolve_model_path(path: &Path, rank: usize, nranks: usize) -> PathBuf {
    if path.is_dir() {
        path.join(format!("rank{rank}-of-{nranks}.qsh"))
    } else {
        path.to_path_buf()
    }
}

impl<'a> Loader<'a> {
    pub fn full(g: &'a Gguf) -> Loader<'a> {
        Loader::Full { g, record: None }
    }
    pub fn recording(g: &'a Gguf) -> Loader<'a> {
        Loader::Full { g, record: Some(RefCell::new(Vec::new())) }
    }
    pub fn header(&self) -> &Header {
        match self {
            Loader::Full { g, .. } => &g.h,
            Loader::Shard(s) => &s.header,
        }
    }
    pub fn version(&self) -> u32 {
        match self {
            Loader::Shard(s) => s.version,
            Loader::Full { .. } => 0,
        }
    }
    /// Remove a v2 final matrix (or a v1 request key). `None` if this loader has no such key.
    pub fn take_mat(&self, key: &str) -> Option<Mat> {
        self.take(key)
    }
    /// Record a matrix for the shard being cut. Large matrices are moved into the recording and
    /// replaced by a data-less placeholder (the Weights built while cutting are discarded), so
    /// cutting a shard needs one copy of it in memory, not two.
    fn rec(&self, key: String, m: Mat) -> Mat {
        if let Loader::Full { record: Some(r), .. } = self {
            if m.data.len() > (1 << 20) {
                let ph = Mat { fmt: m.fmt, rows: m.rows, cols: m.cols, data: Vec::new() };
                r.borrow_mut().push((key, m));
                return ph;
            }
            r.borrow_mut().push((key, m.clone()));
        }
        m
    }
    fn take(&self, key: &str) -> Option<Mat> {
        match self {
            Loader::Shard(s) => s.mats.borrow_mut().remove(key),
            _ => None,
        }
    }
    pub fn slice(&self, name: &str, expert: Option<usize>, rows: &[(usize, usize)], cols: Option<(usize, usize)>) -> Result<Mat> {
        let key = skey(name, expert, rows, cols);
        match self {
            Loader::Full { g, .. } => {
                let m = mat::slice(g, name, expert, rows, cols)?;
                Ok(self.rec(key, m))
            }
            Loader::Shard(_) => self.take(&key).with_context(|| format!("shard is missing {key}")),
        }
    }
    pub fn whole_opt(&self, name: &str) -> Result<Option<Mat>> {
        let key = wkey(name);
        match self {
            Loader::Full { g, .. } => Ok(mat::whole_opt(g, name)?.map(|m| self.rec(key, m))),
            Loader::Shard(_) => Ok(self.take(&key)),
        }
    }
    pub fn whole(&self, name: &str) -> Result<Mat> {
        self.whole_opt(name)?.with_context(|| format!("missing tensor {name}"))
    }
    pub fn f32(&self, name: &str) -> Result<Vec<f32>> {
        Ok(self.whole(name)?.to_f32())
    }
    pub fn f32_opt(&self, name: &str) -> Result<Option<Vec<f32>>> {
        Ok(self.whole_opt(name)?.map(|m| m.to_f32()))
    }
    pub fn rows_f32(&self, name: &str, r0: usize, r1: usize) -> Result<Vec<f32>> {
        Ok(self.slice(name, None, &[(r0, r1)], None)?.to_f32())
    }
    pub fn take_recording(&self) -> Vec<(String, Mat)> {
        match self {
            Loader::Full { record: Some(r), .. } => std::mem::take(&mut *r.borrow_mut()),
            _ => Vec::new(),
        }
    }
}

pub fn write_shard(path: &Path, g: &Gguf, rank: usize, nranks: usize, mats: &[(String, Mat)]) -> Result<u64> {
    let mut w = BufWriter::with_capacity(8 << 20, File::create(path).with_context(|| format!("create {}", path.display()))?);
    w.write_all(b"QUILLSHD")?;
    w.write_all(&1u32.to_le_bytes())?;
    w.write_all(&(rank as u32).to_le_bytes())?;
    w.write_all(&(nranks as u32).to_le_bytes())?;
    let hdr = &g.mmap[..g.h.data_start];
    w.write_all(&(hdr.len() as u64).to_le_bytes())?;
    w.write_all(hdr)?;
    w.write_all(&(mats.len() as u64).to_le_bytes())?;
    let mut total = 0u64;
    for (k, m) in mats {
        w.write_all(&(k.len() as u32).to_le_bytes())?;
        w.write_all(k.as_bytes())?;
        w.write_all(&[m.fmt.tag()])?;
        w.write_all(&(m.rows as u64).to_le_bytes())?;
        w.write_all(&(m.cols as u64).to_le_bytes())?;
        w.write_all(&(m.data.len() as u64).to_le_bytes())?;
        total += m.data.len() as u64;
    }
    for (_, m) in mats {
        w.write_all(&m.data)?;
    }
    w.flush()?;
    Ok(total)
}

fn rd_u32(r: &mut impl Read) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn rd_u64(r: &mut impl Read) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn page_align() -> u64 {
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) as u64 };
    page.max(64)
}

fn align_up(x: u64, a: u64) -> u64 {
    (x + a - 1) & !(a - 1)
}

struct DirEnt {
    key: String,
    fmt: u8,
    rows: u64,
    cols: u64,
    off: u64,
    len: u64,
}

/// Streams final matrices into a v2 shard. The directory is patched in at `finish`.
pub struct ShardWriter {
    w: BufWriter<File>,
    pos: u64,
    rel: u64,
    entries: Vec<DirEnt>,
}

impl ShardWriter {
    pub fn create(path: &Path, gguf_header: &[u8], rank: usize, nranks: usize, tag: &str) -> Result<Self> {
        let tag_b = tag.as_bytes();
        let mut prefix = Vec::with_capacity(256 + gguf_header.len());
        prefix.extend_from_slice(b"QUILLSHD");
        prefix.extend_from_slice(&2u32.to_le_bytes());
        prefix.extend_from_slice(&(rank as u32).to_le_bytes());
        prefix.extend_from_slice(&(nranks as u32).to_le_bytes());
        prefix.extend_from_slice(&0u64.to_le_bytes()); // dir_off @ 20
        prefix.extend_from_slice(&0u64.to_le_bytes()); // data_len @ 28
        prefix.extend_from_slice(&0u64.to_le_bytes()); // data_off @ 36
        prefix.extend_from_slice(&0u64.to_le_bytes()); // n_mats @ 44
        prefix.extend_from_slice(&(tag_b.len() as u32).to_le_bytes());
        prefix.extend_from_slice(tag_b);
        prefix.extend_from_slice(&(gguf_header.len() as u64).to_le_bytes());
        prefix.extend_from_slice(gguf_header);
        let data_off = align_up(prefix.len() as u64, page_align());
        prefix[36..44].copy_from_slice(&data_off.to_le_bytes());
        prefix.resize(data_off as usize, 0);
        let f = File::create(path).with_context(|| format!("create {}", path.display()))?;
        let mut w = BufWriter::with_capacity(8 << 20, f);
        w.write_all(&prefix)?;
        Ok(ShardWriter { w, pos: data_off, rel: 0, entries: Vec::new() })
    }

    fn write_bytes(&mut self, b: &[u8]) -> Result<()> {
        self.w.write_all(b)?;
        self.pos += b.len() as u64;
        Ok(())
    }

    pub fn write_mat(&mut self, key: &str, m: &Mat) -> Result<()> {
        let aligned = align_up(self.rel, 64);
        if aligned > self.rel {
            let pad = (aligned - self.rel) as usize;
            self.write_bytes(&vec![0u8; pad])?;
            self.rel = aligned;
        }
        self.entries.push(DirEnt {
            key: key.to_string(),
            fmt: m.fmt.tag(),
            rows: m.rows as u64,
            cols: m.cols as u64,
            off: self.rel,
            len: m.data.len() as u64,
        });
        self.write_bytes(&m.data)?;
        self.rel += m.data.len() as u64;
        Ok(())
    }

    pub fn finish(mut self) -> Result<u64> {
        self.w.flush()?;
        let dir_off = self.pos;
        let mut dir = Vec::new();
        for e in &self.entries {
            dir.extend_from_slice(&(e.key.len() as u32).to_le_bytes());
            dir.extend_from_slice(e.key.as_bytes());
            dir.push(e.fmt);
            dir.extend_from_slice(&e.rows.to_le_bytes());
            dir.extend_from_slice(&e.cols.to_le_bytes());
            dir.extend_from_slice(&e.off.to_le_bytes());
            dir.extend_from_slice(&e.len.to_le_bytes());
        }
        self.w.write_all(&dir)?;
        self.w.flush()?;
        let n = self.entries.len() as u64;
        let data_len = self.rel;
        let f = self.w.get_mut();
        f.seek(SeekFrom::Start(20))?;
        f.write_all(&dir_off.to_le_bytes())?;
        f.write_all(&data_len.to_le_bytes())?;
        f.seek(SeekFrom::Start(44))?;
        f.write_all(&n.to_le_bytes())?;
        f.flush()?;
        Ok(self.entries.iter().map(|e| e.len).sum())
    }
}

#[cfg(unix)]
fn read_exact_at(f: &File, off: u64, buf: &mut [u8]) -> Result<()> {
    use std::os::unix::fs::FileExt;
    f.read_exact_at(buf, off)?;
    Ok(())
}

#[cfg(not(unix))]
fn read_exact_at(f: &File, off: u64, buf: &mut [u8]) -> Result<()> {
    use std::os::windows::fs::FileExt;
    let mut got = 0;
    while got < buf.len() {
        let n = f.seek_read(&mut buf[got..], off + got as u64)?;
        if n == 0 {
            bail!("unexpected eof");
        }
        got += n;
    }
    Ok(())
}

/// Read `[off, off+dst.len())` with up to 4 threads, each doing 8 MiB sequential reads.
fn read_region(f: &File, off: u64, dst: &mut [u8]) -> Result<()> {
    #[cfg(target_os = "linux")]
    unsafe {
        let fd = std::os::fd::AsRawFd::as_raw_fd(f);
        libc::posix_fadvise(fd, off as i64, dst.len() as i64, libc::POSIX_FADV_SEQUENTIAL);
        libc::posix_fadvise(fd, off as i64, dst.len() as i64, libc::POSIX_FADV_WILLNEED);
    }
    if std::env::var_os("QUILL_SHARD_MMAP").is_some() {
        return read_region_mmap(f, off, dst);
    }
    let nthreads = if dst.len() >= (16 << 20) { 4 } else { 1 };
    if nthreads == 1 {
        return read_chunked(f, off, dst);
    }
    let base = dst.len() / nthreads;
    std::thread::scope(|scope| {
        let mut rest = dst;
        let mut start = off;
        let mut handles = Vec::new();
        for t in 0..nthreads {
            let len = if t + 1 == nthreads { rest.len() } else { base };
            let (part, tail) = rest.split_at_mut(len);
            rest = tail;
            let part_off = start;
            start += len as u64;
            handles.push(scope.spawn(move || read_chunked(f, part_off, part)));
        }
        for h in handles {
            h.join().expect("shard reader panicked")?;
        }
        Ok(())
    })
}

fn read_chunked(f: &File, mut off: u64, dst: &mut [u8]) -> Result<()> {
    let step = 8 << 20;
    let mut pos = 0;
    while pos < dst.len() {
        let n = (dst.len() - pos).min(step);
        read_exact_at(f, off, &mut dst[pos..pos + n])?;
        pos += n;
        off += n as u64;
    }
    Ok(())
}

fn read_region_mmap(f: &File, off: u64, dst: &mut [u8]) -> Result<()> {
    // `off` is page-aligned (the data region starts on a page).
    let mut opts = memmap2::MmapOptions::new();
    opts.offset(off).len(dst.len());
    #[cfg(target_os = "linux")]
    {
        opts.populate();
    }
    let map = unsafe { opts.map(f).context("mmap shard data")? };
    let _ = map.advise(memmap2::Advice::WillNeed);
    // One copy out of the mapping. Parallel so the copy is not single-threaded.
    let nthreads = if dst.len() >= (16 << 20) { 4 } else { 1 };
    let base = dst.len() / nthreads;
    let map = &map;
    std::thread::scope(|scope| {
        let mut rest = dst;
        let mut src_off = 0usize;
        for t in 0..nthreads {
            let len = if t + 1 == nthreads { rest.len() } else { base };
            let (part, tail) = rest.split_at_mut(len);
            rest = tail;
            let s = src_off;
            src_off += len;
            scope.spawn(move || {
                part.copy_from_slice(&map[s..s + len]);
            });
        }
    });
    Ok(())
}

fn mlock_mats(mats: &HashMap<String, Mat>) -> &'static str {
    if std::env::var_os("QUILL_MLOCK").is_none() {
        return "off";
    }
    let mut failed = false;
    for m in mats.values() {
        if m.data.is_empty() {
            continue;
        }
        let rc = unsafe { libc::mlock(m.data.as_ptr() as *const libc::c_void, m.data.len()) };
        if rc != 0 {
            failed = true;
        }
    }
    if failed {
        "failed"
    } else {
        "ok"
    }
}

struct V2Toc {
    rank: u32,
    nranks: u32,
    layout: String,
    header: Header,
    data_off: u64,
    data_len: u64,
    entries: Vec<DirEnt>,
}

fn read_v2_toc(f: &File) -> Result<V2Toc> {
    let mut fixed = [0u8; 56];
    read_exact_at(f, 0, &mut fixed)?;
    if &fixed[0..8] != b"QUILLSHD" {
        bail!("not a Quill shard");
    }
    let ver = u32::from_le_bytes(fixed[8..12].try_into().unwrap());
    if ver != 2 {
        bail!("read_v2_toc on version {ver}");
    }
    let rank = u32::from_le_bytes(fixed[12..16].try_into().unwrap());
    let nranks = u32::from_le_bytes(fixed[16..20].try_into().unwrap());
    let dir_off = u64::from_le_bytes(fixed[20..28].try_into().unwrap());
    let data_len = u64::from_le_bytes(fixed[28..36].try_into().unwrap());
    let data_off = u64::from_le_bytes(fixed[36..44].try_into().unwrap());
    let n_mats = u64::from_le_bytes(fixed[44..52].try_into().unwrap()) as usize;
    let tag_len = u32::from_le_bytes(fixed[52..56].try_into().unwrap()) as usize;
    if tag_len > 256 {
        bail!("shard layout tag is {tag_len} bytes");
    }
    if n_mats > 1_000_000 {
        bail!("shard directory claims {n_mats} matrices");
    }
    let mut tag_b = vec![0u8; tag_len];
    read_exact_at(f, 56, &mut tag_b)?;
    let layout = String::from_utf8(tag_b).context("shard layout tag")?;
    let want = effective_layout_tag();
    if layout != want {
        bail!("shard layout tag {layout:?} does not match this binary ({want}); re-cut the shards");
    }
    let mut hl_b = [0u8; 8];
    read_exact_at(f, 56 + tag_len as u64, &mut hl_b)?;
    let hl = u64::from_le_bytes(hl_b) as usize;
    let mut hdr = vec![0u8; hl];
    read_exact_at(f, 56 + tag_len as u64 + 8, &mut hdr)?;
    let header = Header::parse(&hdr)?;
    let mut off = dir_off;
    let mut entries = Vec::with_capacity(n_mats);
    for _ in 0..n_mats {
        let mut klb = [0u8; 4];
        read_exact_at(f, off, &mut klb)?;
        off += 4;
        let kl = u32::from_le_bytes(klb) as usize;
        if kl > 4096 {
            bail!("shard key is {kl} bytes");
        }
        let mut kb = vec![0u8; kl];
        read_exact_at(f, off, &mut kb)?;
        off += kl as u64;
        let mut rest = [0u8; 33];
        read_exact_at(f, off, &mut rest)?;
        off += 33;
        let key = String::from_utf8(kb).context("shard key")?;
        let _fmt = Fmt::from_tag(rest[0])?;
        entries.push(DirEnt {
            key,
            fmt: rest[0],
            rows: u64::from_le_bytes(rest[1..9].try_into().unwrap()),
            cols: u64::from_le_bytes(rest[9..17].try_into().unwrap()),
            off: u64::from_le_bytes(rest[17..25].try_into().unwrap()),
            len: u64::from_le_bytes(rest[25..33].try_into().unwrap()),
        });
    }
    if data_off % 64 != 0 {
        bail!("shard data region is not 64-byte aligned (off {data_off})");
    }
    Ok(V2Toc { rank, nranks, layout, header, data_off, data_len, entries })
}

impl Shard {
    pub fn open(path: &Path) -> Result<Shard> {
        let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mut magic = [0u8; 8];
        read_exact_at(&f, 0, &mut magic)?;
        if &magic != b"QUILLSHD" {
            bail!("{} is not a Quill shard", path.display());
        }
        let mut vb = [0u8; 4];
        read_exact_at(&f, 8, &mut vb)?;
        let ver = u32::from_le_bytes(vb);
        match ver {
            1 => open_v1(path),
            2 => open_v2(path, &f),
            _ => bail!("unsupported shard version {ver}"),
        }
    }

    pub fn probe(path: &Path) -> Result<ShardInfo> {
        let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mut magic = [0u8; 12];
        read_exact_at(&f, 0, &mut magic)?;
        if &magic[0..8] != b"QUILLSHD" {
            bail!("{} is not a Quill shard", path.display());
        }
        let ver = u32::from_le_bytes(magic[8..12].try_into().unwrap());
        if ver == 2 {
            let toc = read_v2_toc(&f)?;
            return Ok(ShardInfo {
                version: 2,
                rank: toc.rank as usize,
                nranks: toc.nranks as usize,
                layout: toc.layout,
                n_mats: toc.entries.len(),
                data_bytes: toc.entries.iter().map(|e| e.len).sum(),
            });
        }
        if ver != 1 {
            bail!("unsupported shard version {ver}");
        }
        // v1: walk the directory that sits in front of the payload. No data read.
        let mut r = BufReader::new(f);
        let mut skip = [0u8; 12];
        r.read_exact(&mut skip)?;
        let rank = rd_u32(&mut r)? as usize;
        let nranks = rd_u32(&mut r)? as usize;
        let hl = rd_u64(&mut r)? as u64;
        let mut discard = vec![0u8; hl as usize];
        r.read_exact(&mut discard)?;
        let n = rd_u64(&mut r)? as usize;
        let mut data_bytes = 0u64;
        for _ in 0..n {
            let kl = rd_u32(&mut r)? as usize;
            let mut kb = vec![0u8; kl];
            r.read_exact(&mut kb)?;
            let mut rest = [0u8; 1 + 8 + 8 + 8];
            r.read_exact(&mut rest)?;
            data_bytes += u64::from_le_bytes(rest[1 + 16..1 + 24].try_into().unwrap());
        }
        Ok(ShardInfo { version: 1, rank, nranks, layout: String::new(), n_mats: n, data_bytes })
    }
}

fn open_v1(path: &Path) -> Result<Shard> {
    let mut r = BufReader::with_capacity(8 << 20, File::open(path).with_context(|| format!("open {}", path.display()))?);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    let ver = rd_u32(&mut r)?;
    if ver != 1 {
        bail!("unsupported shard version {ver}");
    }
    let rank = rd_u32(&mut r)? as usize;
    let nranks = rd_u32(&mut r)? as usize;
    let hl = rd_u64(&mut r)? as usize;
    let mut hdr = vec![0u8; hl];
    r.read_exact(&mut hdr)?;
    let header = Header::parse(&hdr)?;
    let n = rd_u64(&mut r)? as usize;
    let mut dir = Vec::with_capacity(n);
    for _ in 0..n {
        let kl = rd_u32(&mut r)? as usize;
        let mut kb = vec![0u8; kl];
        r.read_exact(&mut kb)?;
        let mut ftag = [0u8; 1];
        r.read_exact(&mut ftag)?;
        let rows = rd_u64(&mut r)? as usize;
        let cols = rd_u64(&mut r)? as usize;
        let nb = rd_u64(&mut r)? as usize;
        dir.push((String::from_utf8(kb)?, Fmt::from_tag(ftag[0])?, rows, cols, nb));
    }
    let mut mats = HashMap::with_capacity(n);
    for (k, fmt, rows, cols, nb) in dir {
        let mut data = vec![0u8; nb];
        r.read_exact(&mut data)?;
        mats.insert(k, Mat { fmt, rows, cols, data });
    }
    Ok(Shard { header, rank, nranks, version: 1, layout: String::new(), mats: RefCell::new(mats) })
}

fn open_v2(path: &Path, f: &File) -> Result<Shard> {
    let toc = read_v2_toc(f)?;
    let t0 = Instant::now();
    let mut arena = vec![0u8; toc.data_len as usize];
    if !arena.is_empty() {
        read_region(f, toc.data_off, &mut arena)?;
    }
    let read_s = t0.elapsed().as_secs_f32();
    let mut mats = HashMap::with_capacity(toc.entries.len());
    for e in &toc.entries {
        let start = e.off as usize;
        let end = start + e.len as usize;
        if end > arena.len() {
            bail!("shard entry {} exceeds the data region", e.key);
        }
        if e.off % 64 != 0 {
            bail!("shard entry {} is not 64-byte aligned", e.key);
        }
        let mut data = vec![0u8; e.len as usize];
        data.copy_from_slice(&arena[start..end]);
        mats.insert(
            e.key.clone(),
            Mat { fmt: Fmt::from_tag(e.fmt)?, rows: e.rows as usize, cols: e.cols as usize, data },
        );
    }
    drop(arena);
    let lock = mlock_mats(&mats);
    let gb = toc.entries.iter().map(|e| e.len).sum::<u64>() as f64 / 1e9;
    let mb_s = if read_s > 0.0 { (toc.data_len as f64 / 1e6) / read_s as f64 } else { 0.0 };
    eprintln!(
        "v2 shard {}: {:.2} GB data in {:.2}s ({:.0} MB/s), mlock {lock}",
        path.display(),
        gb,
        read_s,
        mb_s
    );
    Ok(Shard {
        header: toc.header,
        rank: toc.rank as usize,
        nranks: toc.nranks as usize,
        version: 2,
        layout: toc.layout,
        mats: RefCell::new(mats),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mat::Fmt;

    fn gguf_bytes() -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        let key = b"general.alignment";
        b.extend_from_slice(&(key.len() as u64).to_le_bytes());
        b.extend_from_slice(key);
        b.extend_from_slice(&4u32.to_le_bytes());
        b.extend_from_slice(&64u32.to_le_bytes());
        // Header::parse aligns data_start past the last kv; the file must cover it.
        if b.len() < 64 {
            b.resize(64, 0);
        }
        b
    }

    fn tmp(name: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("quill-load-{}-{}", std::process::id(), name));
        let _ = std::fs::create_dir_all(&p);
        p
    }

    #[test]
    fn v1_roundtrip_and_v2_compute_mats() {
        let dir = tmp("shards");
        let gpath = dir.join("tiny.gguf");
        std::fs::write(&gpath, gguf_bytes()).unwrap();
        let g = Gguf::open(&gpath).unwrap();
        let m = Mat { fmt: Fmt::F32, rows: 2, cols: 2, data: vec![0, 0, 128, 63, 0, 0, 0, 64, 0, 0, 64, 64, 0, 0, 128, 64] };
        let v1 = dir.join("rank0-of-1.qsh");
        write_shard(&v1, &g, 0, 1, &[("S|demo|None|[(0, 2)]|None".into(), m.clone())]).unwrap();
        let sh = Shard::open(&v1).unwrap();
        assert_eq!(sh.version, 1);
        let back = sh.mats.borrow_mut().remove("S|demo|None|[(0, 2)]|None").unwrap();
        assert_eq!(back.data, m.data);
        let info = Shard::probe(&v1).unwrap();
        assert_eq!(info.version, 1);
        assert_eq!(info.n_mats, 1);

        let cols = 32;
        let rows = 8;
        let rb = Fmt::Nv16.row_bytes(cols);
        let nv16 = Mat { fmt: Fmt::Nv16, rows, cols, data: vec![0u8; rows * rb] };
        let nv8 = crate::repack::to_nv8(&nv16, None).unwrap();
        let bf = Mat { fmt: Fmt::BF16W, rows: 2, cols: 2, data: vec![0x3f, 0x80, 0x40, 0x00, 0x40, 0x40, 0xc0, 0x00] };
        let v2 = dir.join("v2.qsh");
        let hdr = &g.mmap[..g.h.data_start];
        let tag = effective_layout_tag();
        let mut w = ShardWriter::create(&v2, hdr, 1, 4, &tag).unwrap();
        w.write_mat("L0.gu.0", &nv8).unwrap();
        w.write_mat("tok_norm", &bf).unwrap();
        w.finish().unwrap();
        let sh2 = Shard::open(&v2).unwrap();
        assert_eq!(sh2.version, 2);
        assert_eq!(sh2.layout, tag);
        assert_eq!(sh2.rank, 1);
        assert_eq!(sh2.nranks, 4);
        let got = sh2.mats.borrow_mut().remove("L0.gu.0").unwrap();
        assert_eq!(got.fmt, Fmt::Nv8);
        assert_eq!(got.data, nv8.data);
        let gotb = sh2.mats.borrow_mut().remove("tok_norm").unwrap();
        assert_eq!(gotb.data, bf.data);
        let info2 = Shard::probe(&v2).unwrap();
        assert_eq!(info2.n_mats, 2);
        assert_eq!(info2.layout, tag);

        let bad = dir.join("bad.qsh");
        let mut w = ShardWriter::create(&bad, hdr, 0, 1, "not-this-binary").unwrap();
        w.write_mat("x", &bf).unwrap();
        w.finish().unwrap();
        let err = match Shard::open(&bad) {
            Ok(_) => panic!("foreign layout tag was accepted"),
            Err(e) => e.to_string(),
        };
        assert!(err.contains("re-cut"), "{err}");
    }

    #[test]
    fn resolve_directory_names_the_rank_file() {
        let dir = tmp("dir");
        let p = resolve_model_path(&dir, 2, 4);
        assert_eq!(p, dir.join("rank2-of-4.qsh"));
        let file = dir.join("rank0-of-4.qsh");
        assert_eq!(resolve_model_path(&file, 2, 4), file);
    }
}
