//! Single-query attention over the f16 KV cache, split across threads by fixed key chunks
//! (flash-decoding). Each chunk produces (max, sum, weighted V) per head; chunks are merged in
//! chunk order, so the result does not depend on the thread count.
//!
//! [`attend_run`] is the prefill schedule of the same math: a run of consecutive queries of one
//! sequence, tiled so each key chunk is loaded once per block of queries. Per query it returns
//! exactly what [`attend`] returns (see the comment above `RunArgs`). Its items run
//! `run_item_blk` (K/V widened to f32 once per item sub-block, see the comment above `Blk`);
//! the earlier per-register-block schedule stays as [`attend_run_ref`] for the tests.
//!
//! Math (per local head h, matching the reference): q is rounded to f16, logit_j =
//! (q . k_j) * scale + bias(dist_j), bias = table[dist] - sink for dist < extent else -sink,
//! softmax over the keys plus one zero "sink" logit, out = sum p_j v_j.

use crate::pool::{Pool, SendPtr};

pub const CHUNK_DEFAULT: usize = 128;

fn chunk_size() -> usize {
    static C: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("QUILL_ATTN_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(CHUNK_DEFAULT))
}

pub struct AttnArgs<'a> {
    /// local query heads, already clipped/scaled, f16-rounded (hl x hd)
    pub q: &'a [f32],
    /// per-head relative-position projection (hl x n_rel)
    pub rr: &'a [f32],
    /// per-head sink logit (hl)
    pub sink: &'a [f32],
    /// [extent][n_rel] relative bias table weights
    pub rel_bias: &'a [f32],
    pub extent: usize,
    pub n_rel: usize,
    pub k: &'a [u16],
    pub v: &'a [u16],
    /// cache slots: ring of `cap` (SWA) or linear
    pub ring: bool,
    pub cap: usize,
    pub hl: usize,
    pub kvl: usize,
    pub hd: usize,
    /// first local query head's global index / gqa ratio bookkeeping
    pub rank: usize,
    pub gqa: usize,
    pub pos: usize,
    pub p0: usize,
    pub scale: f32,
}

#[inline]
fn dot_f16(q: &[f32], k: &[u16]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        return neon_dot_f16(q, k);
    }
    #[allow(unreachable_code)]
    {
        let mut s = 0f32;
        for i in 0..q.len() {
            s += q[i] * half::f16::from_bits(k[i]).to_f32();
        }
        s
    }
}

#[inline]
fn axpy_f16(out: &mut [f32], p: f32, v: &[u16]) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        return neon_axpy_f16(out, p, v);
    }
    #[allow(unreachable_code)]
    for i in 0..out.len() {
        out[i] += p * half::f16::from_bits(v[i]).to_f32();
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,fp16")]
unsafe fn neon_dot_f16(q: &[f32], k: &[u16]) -> f32 {
    use std::arch::aarch64::*;
    let n = q.len();
    let mut a0 = vdupq_n_f32(0.0);
    let mut a1 = vdupq_n_f32(0.0);
    let mut i = 0;
    while i + 8 <= n {
        let h = vld1q_u16(k.as_ptr().add(i));
        let lo = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h)));
        let hi = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(h)));
        a0 = vfmaq_f32(a0, lo, vld1q_f32(q.as_ptr().add(i)));
        a1 = vfmaq_f32(a1, hi, vld1q_f32(q.as_ptr().add(i + 4)));
        i += 8;
    }
    let mut s = vaddvq_f32(vaddq_f32(a0, a1));
    while i < n {
        s += q[i] * half::f16::from_bits(k[i]).to_f32();
        i += 1;
    }
    s
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,fp16")]
unsafe fn neon_axpy_f16(out: &mut [f32], p: f32, v: &[u16]) {
    use std::arch::aarch64::*;
    let n = out.len();
    let pv = vdupq_n_f32(p);
    let mut i = 0;
    while i + 8 <= n {
        let h = vld1q_u16(v.as_ptr().add(i));
        let lo = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h)));
        let hi = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(h)));
        let o = out.as_mut_ptr().add(i);
        vst1q_f32(o, vfmaq_f32(vld1q_f32(o), lo, pv));
        vst1q_f32(o.add(4), vfmaq_f32(vld1q_f32(o.add(4)), hi, pv));
        i += 8;
    }
    while i < n {
        out[i] += p * half::f16::from_bits(v[i]).to_f32();
        i += 1;
    }
}

/// Partial result of one key chunk: per head (max logit, sum of exp, unnormalized output).
struct Part {
    m: Vec<f32>,
    z: Vec<f32>,
    o: Vec<f32>,
}

fn chunk(a: &AttnArgs, c0: usize, c1: usize) -> Part {
    let (hl, hd, nr) = (a.hl, a.hd, a.n_rel);
    let mut part = Part { m: vec![f32::NEG_INFINITY; hl], z: vec![0.0; hl], o: vec![0.0; hl * hd] };
    let n = c1 - c0;
    let mut lg = vec![0f32; n];
    for h in 0..hl {
        let hg = a.rank * hl + h;
        let kvh = hg / a.gqa - a.rank * a.kvl;
        let qh = &a.q[h * hd..(h + 1) * hd];
        let rh = &a.rr[h * nr..(h + 1) * nr];
        let sk = a.sink[h];
        let mut mx = f32::NEG_INFINITY;
        for j in 0..n {
            let p = a.p0 + c0 + j;
            let sl = if a.ring { p % a.cap } else { p };
            let kp = &a.k[(sl * a.kvl + kvh) * hd..(sl * a.kvl + kvh + 1) * hd];
            let dist = a.pos - p;
            let bias = if dist < a.extent {
                let b = &a.rel_bias[dist * nr..(dist + 1) * nr];
                b.iter().zip(rh).map(|(x, y)| x * y).sum::<f32>() - sk
            } else {
                -sk
            };
            let l = dot_f16(qh, kp) * a.scale + bias;
            lg[j] = l;
            mx = mx.max(l);
        }
        let oh = &mut part.o[h * hd..(h + 1) * hd];
        let mut z = 0f32;
        for j in 0..n {
            let e = (lg[j] - mx).exp();
            z += e;
            let p = a.p0 + c0 + j;
            let sl = if a.ring { p % a.cap } else { p };
            let vp = &a.v[(sl * a.kvl + kvh) * hd..(sl * a.kvl + kvh + 1) * hd];
            axpy_f16(oh, e, vp);
        }
        part.m[h] = mx;
        part.z[h] = z;
    }
    part
}

/// Attention for one query token; returns hl x hd.
pub fn attend(a: &AttnArgs, pool: &Pool) -> Vec<f32> {
    let nk = a.pos + 1 - a.p0;
    let ck = chunk_size();
    let nch = (nk + ck - 1) / ck;
    let mut parts: Vec<Option<Part>> = (0..nch).map(|_| None).collect();
    let n = pool.threads();
    if n == 1 || nch == 1 {
        for c in 0..nch {
            parts[c] = Some(chunk(a, c * ck, ((c + 1) * ck).min(nk)));
        }
    } else {
        let pp = SendPtrParts(parts.as_mut_ptr());
        pool.run(|t| {
            let mut c = t;
            while c < nch {
                let p = chunk(a, c * ck, ((c + 1) * ck).min(nk));
                unsafe { *pp.get().add(c) = Some(p) };
                c += n;
            }
        });
    }
    // merge in chunk order, with the zero sink logit
    let (hl, hd) = (a.hl, a.hd);
    let mut out = vec![0f32; hl * hd];
    for h in 0..hl {
        let mut m = 0f32; // sink logit
        for p in parts.iter() {
            m = m.max(p.as_ref().unwrap().m[h]);
        }
        let mut z = (0.0 - m).exp();
        let oh = &mut out[h * hd..(h + 1) * hd];
        for p in parts.iter() {
            let p = p.as_ref().unwrap();
            let w = (p.m[h] - m).exp();
            z += p.z[h] * w;
            let po = &p.o[h * hd..(h + 1) * hd];
            for i in 0..hd {
                oh[i] += po[i] * w;
            }
        }
        let iz = 1.0 / z;
        for x in oh.iter_mut() {
            *x *= iz;
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Prefill: a run of queries of one sequence at consecutive positions, tiled over key chunks.
//
// `attend` streams every key of a query's context once per query, so a long prefill re-reads
// the whole KV cache (8 MB per full-attention layer pass at 8K context) for every prompt token
// and spends most of its time on loads, f16 conversions and o stores. `attend_run` produces
// the SAME per-query results (bit for bit) with a different schedule:
//
// * work item = (local kv head g, chunk index c, block of up to 16 queries). The item's key
//   rows (one chunk per query, shifted by one key per query on an SWA ring) are loaded once and
//   stay in L1/L2 for every query row of the block and all q heads of g;
// * register blocks of 4 consecutive queries of one head: QK computes 4 rows x 2 keys per pass
//   with exactly `neon_dot_f16`'s per-pair arithmetic (two 4-lane FMA accumulators over the
//   head dim, then `vaddvq(lo + hi)`); PV keeps 4 rows x 16 output lanes in registers and
//   applies `o + v * e` (fused) in key order, exactly `neon_axpy_f16` per element;
// * each query keeps attend's chunking: chunk c is [p0 + c*CK, p0 + (c+1)*CK) relative to ITS
//   p0, per-chunk max/exp/sum/PV as in `chunk`, then the merge in chunk order with the zero sink
//   logit, as in `attend`. Keys of the union that are outside a row's chunk get weight exactly
//   0.0: `z + 0 = z` and `o + v * 0 = o` (o is never -0: it starts at +0 and round-to-nearest
//   only yields -0 from (-0) + (-0); v is finite), so they change no bits;
// * the relative-position bias of 4 consecutive queries at one key is 4 consecutive distances,
//   one vector per n_rel term from a transposed table, summed in the same order and from the
//   same start value as the scalar `.sum::<f32>()`; mixed-extent lanes take the scalar code.
// Thread count and item order do not matter: every (query, head, chunk) partial is computed by
// one thread with fixed arithmetic, and the merge reads them in chunk order.
//
// `run_item` / `run_block` below are this schedule as w18 built it (now the reference,
// `attend_run_ref`); production items run `run_item_blk`, which reorders the same work for the
// A76 (see the comment above `Blk`).
// ---------------------------------------------------------------------------------------------

/// Query rows per register block (consecutive positions, one head).
const RB: usize = 4;
/// Queries per merge tile: bounds the partials buffer (rows x chunks x (hd + 2) floats).
const RUN_TILE: usize = 128;
/// Keys per K/V sub-block that `run_item_blk` widens to f32 once and runs every register block
/// of the item over (32 keys = 16 KB of f32 K or V: stays in L1 with the item's q rows).
const KB: usize = 32;

/// A run of `n` queries of ONE sequence at consecutive positions `pos0 .. pos0 + n`.
///
/// Keys at positions `< pos0` come from the cache (`k`/`v`, slot layout as in [`AttnArgs`]);
/// the run's own keys come from `kn`/`vn` (n x kvl x hd f16 bits, exactly what `write_kv`
/// stores). The caller writes the run's K/V into the cache AFTER [`attend_run`]: an SWA ring
/// holds exactly `window` positions, so writing ahead would overwrite keys that earlier queries
/// of the run still need.
pub struct RunArgs<'a> {
    /// n x hl x hd: per query what `AttnArgs::q` would be (clipped, scaled, f16-rounded)
    pub q: &'a [f32],
    /// n x hl x n_rel
    pub rr: &'a [f32],
    /// n x hl
    pub sink: &'a [f32],
    pub rel_bias: &'a [f32],
    pub extent: usize,
    pub n_rel: usize,
    pub k: &'a [u16],
    pub v: &'a [u16],
    pub kn: &'a [u16],
    pub vn: &'a [u16],
    pub ring: bool,
    pub cap: usize,
    /// on a ring the query at `pos` sees keys from `(pos + 1).saturating_sub(window)` (n_swa)
    pub window: usize,
    pub hl: usize,
    pub kvl: usize,
    pub hd: usize,
    pub rank: usize,
    pub gqa: usize,
    pub pos0: usize,
    pub n: usize,
    pub scale: f32,
}

impl RunArgs<'_> {
    /// First key position of query t: the `p0` the per-token path passes to `attend`.
    #[inline]
    fn lo(&self, t: usize) -> usize {
        let pos = self.pos0 + t;
        if self.ring {
            (pos + 1).saturating_sub(self.window)
        } else {
            0
        }
    }

    /// Chunk count of query t (nondecreasing in t).
    #[inline]
    fn nch(&self, t: usize, ck: usize) -> usize {
        let nk = self.pos0 + t + 1 - self.lo(t);
        (nk + ck - 1) / ck
    }

    /// Key positions [s, e) of query t's chunk c: attend's `chunk(a, c*ck, min((c+1)*ck, nk))`.
    /// Both ends are nondecreasing in t.
    #[inline]
    fn chunk(&self, t: usize, c: usize, ck: usize) -> (usize, usize) {
        let s = self.lo(t) + c * ck;
        (s, (s + ck).min(self.pos0 + t + 1))
    }

    /// Local kv head of local q head h (attend's mapping).
    #[inline]
    fn kvh(&self, h: usize) -> usize {
        (self.rank * self.hl + h) / self.gqa - self.rank * self.kvl
    }

    /// K and V row pointers of key position `p`, kv head `g`.
    #[inline]
    unsafe fn kv_rows(&self, p: usize, g: usize) -> (*const u16, *const u16) {
        if p >= self.pos0 {
            let off = ((p - self.pos0) * self.kvl + g) * self.hd;
            (self.kn.as_ptr().add(off), self.vn.as_ptr().add(off))
        } else {
            let sl = if self.ring { p % self.cap } else { p };
            let off = (sl * self.kvl + g) * self.hd;
            (self.k.as_ptr().add(off), self.v.as_ptr().add(off))
        }
    }
}

/// True when [`attend_run`] has a kernel for this head size on this target. Otherwise the
/// caller keeps the per-token path (write K/V, then [`attend`]).
pub fn run_supported(hd: usize) -> bool {
    cfg!(target_arch = "aarch64") && hd > 0 && hd % 16 == 0
}

/// Attention for a run of queries; returns n x hl x hd, bit-identical to calling [`attend`]
/// for each query in order after writing its K/V. Requires [`run_supported`].
pub fn attend_run(a: &RunArgs, pool: &Pool) -> Vec<f32> {
    attend_run_steps::<ST_ALL>(a, pool, KB)
}

/// The previous schedule of [`attend_run`] (w18 + w28: K/V widened from f16 inside every
/// register block, one register block at a time). Same bits; kept for the tests and the bench.
#[allow(dead_code)]
pub fn attend_run_ref(a: &RunArgs, pool: &Pool) -> Vec<f32> {
    attend_run_steps::<ST_ALL>(a, pool, 0)
}

/// [`attend_run`] with only the steps in `S` (timing breakdown; `ST_ALL` = attend_run) and
/// `kb` keys per widened K/V sub-block (0 = the reference schedule, [`attend_run_ref`]).
pub fn attend_run_steps<const S: u32>(a: &RunArgs, pool: &Pool, kb: usize) -> Vec<f32> {
    assert!(run_supported(a.hd), "attend_run: unsupported head size {} on this target", a.hd);
    let mut out = vec![0f32; a.n * a.hl * a.hd];
    if a.n == 0 {
        return out;
    }
    let ck = chunk_size();
    // rel_bias transposed to [n_rel][extent]: 4 consecutive distances are one vector load
    let (nr, ext) = (a.n_rel, a.extent);
    let mut rbt = vec![0f32; nr * ext];
    for d in 0..ext {
        for r in 0..nr {
            rbt[r * ext + d] = a.rel_bias[d * nr + r];
        }
    }
    let heads: Vec<Vec<usize>> = (0..a.kvl).map(|g| (0..a.hl).filter(|&h| a.kvh(h) == g).collect()).collect();
    // Start value of f32 `Sum` (Rust moved it from 0.0 to -0.0): the bias sum must begin there.
    let init: f32 = std::iter::empty::<f32>().sum();
    let mut ta = 0;
    while ta < a.n {
        let tb = (ta + RUN_TILE).min(a.n);
        #[cfg(target_arch = "aarch64")]
        unsafe {
            run_tile::<S>(a, pool, ck, kb, ta, tb, &rbt, &heads, init, &mut out);
        }
        ta = tb;
    }
    out
}

/// Steps of the prefill kernel, for the timing breakdown of `quill bench --kern --attn`
/// (production always runs [`ST_ALL`]; a partial set computes garbage and is timing-only).
pub const ST_QK: u32 = 1;
/// logit = dot * scale + bias, and the masked running max
pub const ST_BIAS: u32 = 2;
/// softmax weights and their sum
pub const ST_SOFT: u32 = 4;
/// PV and the partial (max, sum) stores
pub const ST_PV: u32 = 8;
/// merge of the chunk partials
pub const ST_MERGE: u32 = 16;
pub const ST_ALL: u32 = 31;

thread_local! {
    /// Per-(query, head, chunk) partials of one tile: max, sum, then hd outputs. Kept per calling
    /// thread (one rank per thread in a sim) so a long prompt does not re-fault it every call.
    static RUN_PARTS: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[derive(Clone, Copy)]
struct RawF(*mut f32);
unsafe impl Send for RawF {}
unsafe impl Sync for RawF {}
impl RawF {
    /// Method access, so a closure captures the Sync wrapper rather than the raw field.
    #[inline]
    fn at(self, i: usize) -> *mut f32 {
        unsafe { self.0.add(i) }
    }
}

struct TileCtx<'a, 'b> {
    a: &'a RunArgs<'b>,
    ck: usize,
    /// keys per widened K/V sub-block of `run_item_blk` (0: the reference `run_item`)
    kb: usize,
    /// first query of the tile, queries per item block
    ta: usize,
    tb: usize,
    qbs: usize,
    nchmax: usize,
    rbt: &'a [f32],
    heads: &'a [Vec<usize>],
    init: f32,
    pm: RawF,
    pz: RawF,
    po: RawF,
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_tile<const S: u32>(a: &RunArgs, pool: &Pool, ck: usize, kb: usize, ta: usize, tb: usize, rbt: &[f32], heads: &[Vec<usize>], init: f32, out: &mut [f32]) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let (hl, hd, kvl) = (a.hl, a.hd, a.kvl);
    let nq = tb - ta;
    let nchmax = a.nch(tb - 1, ck);
    let nthreads = pool.threads();
    // Query block per item: large enough that a key chunk serves many rows, small enough to
    // leave several items per thread when the context is short.
    let mut qbs = 16;
    while qbs > RB && kvl * nchmax * ((nq + qbs - 1) / qbs) < 4 * nthreads {
        qbs /= 2;
    }
    let nqb = (nq + qbs - 1) / qbs;
    let nitems = kvl * nchmax * nqb;
    let rows = nq * hl;
    RUN_PARTS.with(|cell| {
        let mut buf = cell.borrow_mut();
        let need = rows * nchmax * (hd + 2);
        if buf.len() < need {
            buf.resize(need, 0.0);
        }
        let pm = buf.as_mut_ptr();
        let pz = pm.add(rows * nchmax);
        let po = pz.add(rows * nchmax);
        let ctx = TileCtx { a, ck, kb, ta, tb, qbs, nchmax, rbt, heads, init, pm: RawF(pm), pz: RawF(pz), po: RawF(po) };
        let next = AtomicUsize::new(0);
        // Items are ordered (g, c, block) with the block fastest, so threads working at the same
        // time share one chunk's keys in the L3.
        pool.run(|_t| {
            let mut sc = Scratch {
                lg: vec![0f32; RB * (ck + RB)],
                kp: Vec::with_capacity(ck + 16),
                vp: Vec::with_capacity(ck + 16),
                rrt: vec![0f32; a.n_rel * RB],
                kf: Vec::new(),
                blks: Vec::new(),
                dummy: vec![0f32; a.hd],
            };
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= nitems {
                    break;
                }
                let qb = i % nqb;
                let c = (i / nqb) % nchmax;
                let g = i / (nqb * nchmax);
                if kb == 0 {
                    run_item::<S>(&ctx, g, c, qb, &mut sc);
                } else {
                    run_item_blk::<S>(&ctx, g, c, qb, &mut sc);
                }
            }
        });
        if S & ST_MERGE == 0 {
            return;
        }
        // Merge in chunk order with the zero sink logit: attend's merge, row by row.
        let outp = RawF(out.as_mut_ptr());
        let ctx = &ctx;
        pool.run(|t| {
            let (r0, r1) = Pool::range(rows, nthreads, t, 1);
            for row in r0..r1 {
                let tq = ctx.ta + row / hl;
                let nch = a.nch(tq, ck);
                let base = row * nchmax;
                let pm = ctx.pm.at(base);
                let pz = ctx.pz.at(base);
                let mut m = 0f32; // sink logit
                for c in 0..nch {
                    m = m.max(*pm.add(c));
                }
                let mut z = (0.0 - m).exp();
                let oh = std::slice::from_raw_parts_mut(outp.at((ctx.ta * hl + row) * hd), hd);
                for c in 0..nch {
                    let w = (*pm.add(c) - m).exp();
                    z += *pz.add(c) * w;
                    let po = std::slice::from_raw_parts(ctx.po.at((base + c) * hd), hd);
                    for i in 0..hd {
                        oh[i] += po[i] * w;
                    }
                }
                let iz = 1.0 / z;
                for x in oh.iter_mut() {
                    *x *= iz;
                }
            }
        });
    });
}

struct Scratch {
    /// [key][RB] logits, then weights, of one register block
    lg: Vec<f32>,
    /// K / V row pointers of the item's key union
    kp: Vec<*const u16>,
    vp: Vec<*const u16>,
    /// [n_rel][RB] relative-position projections of one register block
    rrt: Vec<f32>,
    /// `run_item_blk`: one K or V sub-block widened to f32 (kb x hd)
    kf: Vec<f32>,
    /// `run_item_blk`: the item's register blocks
    blks: Vec<Blk>,
    /// `run_item_blk`: PV destination of padded rows (hd floats, never read)
    dummy: Vec<f32>,
}

/// One work item: kv head g, chunk index c, query block qb of the tile.
#[cfg(target_arch = "aarch64")]
unsafe fn run_item<const S: u32>(x: &TileCtx, g: usize, c: usize, qb: usize, sc: &mut Scratch) {
    let a = x.a;
    let ck = x.ck;
    let qa = x.ta + qb * x.qbs;
    let qe = (qa + x.qbs).min(x.tb);
    // Queries that have a chunk c form a suffix of the block (nch is nondecreasing).
    let mut tv = qa;
    while tv < qe && c >= a.nch(tv, ck) {
        tv += 1;
    }
    if tv == qe {
        return;
    }
    let us = a.chunk(tv, c, ck).0;
    let ue = a.chunk(qe - 1, c, ck).1;
    sc.kp.clear();
    sc.vp.clear();
    for p in us..ue {
        let (kr, vr) = a.kv_rows(p, g);
        sc.kp.push(kr);
        sc.vp.push(vr);
    }
    for &h in &x.heads[g] {
        let mut t0 = tv;
        while t0 < qe {
            run_block::<S>(x, h, c, t0, qe, us, sc);
            t0 += RB;
        }
    }
}

/// Register block: queries t0 .. t0+4 (clipped to qe) of head h, chunk c. Rows past qe repeat
/// the last live query and are discarded.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,fp16")]
unsafe fn run_block<const S: u32>(x: &TileCtx, h: usize, c: usize, t0: usize, qe: usize, us: usize, sc: &mut Scratch) {
    use std::arch::aarch64::*;
    let a = x.a;
    let (hl, hd, ck, nr, ext) = (a.hl, a.hd, x.ck, a.n_rel, a.extent);
    let nlive = (qe - t0).min(RB);
    let tl = t0 + nlive - 1;
    let tq = |i: usize| (t0 + i).min(tl);
    let mut s = [0usize; RB];
    let mut e = [0usize; RB];
    for i in 0..RB {
        let (si, ei) = a.chunk(tq(i), c, ck);
        s[i] = si;
        e[i] = ei;
    }
    let bu = s[0];
    let be = e[nlive - 1];
    let len = be - bu;
    let off = bu - us;
    let kp = sc.kp.as_ptr().add(off);
    let vp = sc.vp.as_ptr().add(off);
    let lg = sc.lg.as_mut_ptr();
    let qp: [*const f32; RB] = std::array::from_fn(|i| a.q.as_ptr().add((tq(i) * hl + h) * hd));
    // 1. dot products, [key][row]
    let mut j = 0;
    while S & ST_QK != 0 && j + 1 < len {
        qk4x2(&qp, *kp.add(j), *kp.add(j + 1), hd, lg.add(j * RB));
        j += 2;
    }
    if S & ST_QK != 0 && j < len {
        let mut tmp = [0f32; 2 * RB];
        qk4x2(&qp, *kp.add(j), *kp.add(j), hd, tmp.as_mut_ptr());
        std::ptr::copy_nonoverlapping(tmp.as_ptr(), lg.add(j * RB), RB);
    }
    // 2. logit = dot * scale + bias. Row i sits at position pos0 + t0 + i, so at key u the four
    // rows have distances d0 .. d0+3.
    let sk: [f32; RB] = std::array::from_fn(|i| a.sink[tq(i) * hl + h]);
    let sk4 = vld1q_f32(sk.as_ptr());
    // rr of the four rows, transposed to [n_rel][row]
    let rrt = sc.rrt.as_mut_ptr();
    for r in 0..nr {
        for i in 0..RB {
            *rrt.add(r * RB + i) = a.rr[(tq(i) * hl + h) * nr + r];
        }
    }
    let scale4 = vdupq_n_f32(a.scale);
    let pos_r0 = (a.pos0 + t0) as isize;
    // the real model has n_rel = 16: keep the four rows' rr in registers
    let rv16: [float32x4_t; 16] = if nr == 16 { std::array::from_fn(|r| vld1q_f32(rrt.add(r * RB))) } else { [vdupq_n_f32(0.0); 16] };
    // Per-row chunk ranges for a running masked max (max is exact in any order); discarded
    // rows get an empty range.
    let js4: [u32; RB] = std::array::from_fn(|i| if i < nlive { (s[i] - bu) as u32 } else { 0 });
    let je4: [u32; RB] = std::array::from_fn(|i| if i < nlive { (e[i] - bu) as u32 } else { 0 });
    let (jsv, jev) = (vld1q_u32(js4.as_ptr()), vld1q_u32(je4.as_ptr()));
    let ninf = vdupq_n_f32(f32::NEG_INFINITY);
    let mut mx4 = ninf;
    for j in 0..if S & ST_BIAS != 0 { len } else { 0 } {
        let d0 = pos_r0 - (bu + j) as isize;
        let bias4 = if d0 >= 0 && ((d0 as usize) + RB - 1) < ext {
            let mut s4 = vdupq_n_f32(x.init);
            let col = x.rbt.as_ptr().add(d0 as usize);
            if nr == 16 {
                for (r, rv) in rv16.iter().enumerate() {
                    s4 = vaddq_f32(s4, vmulq_f32(vld1q_f32(col.add(r * ext)), *rv));
                }
            } else {
                for r in 0..nr {
                    s4 = vaddq_f32(s4, vmulq_f32(vld1q_f32(col.add(r * ext)), vld1q_f32(rrt.add(r * RB))));
                }
            }
            vsubq_f32(s4, sk4)
        } else if d0 >= ext as isize {
            vnegq_f32(sk4)
        } else {
            // lanes straddle 0 or the extent: attend's scalar expression per row
            let b: [f32; RB] = std::array::from_fn(|i| {
                let d = d0 + i as isize;
                if d < 0 {
                    0.0 // a future key: outside every chunk of this row, masked below
                } else if (d as usize) < ext {
                    let d = d as usize;
                    let rb = &a.rel_bias[d * nr..(d + 1) * nr];
                    let rh = &a.rr[(tq(i) * hl + h) * nr..(tq(i) * hl + h + 1) * nr];
                    rb.iter().zip(rh).map(|(x, y)| x * y).sum::<f32>() - sk[i]
                } else {
                    -sk[i]
                }
            });
            vld1q_f32(b.as_ptr())
        };
        let p = lg.add(j * RB);
        let l4 = vaddq_f32(vmulq_f32(vld1q_f32(p), scale4), bias4);
        vst1q_f32(p, l4);
        let jv = vdupq_n_u32(j as u32);
        let live = vandq_u32(vcgeq_u32(jv, jsv), vcltq_u32(jv, jev));
        mx4 = vmaxq_f32(mx4, vbslq_f32(live, l4, ninf));
    }
    let mxs: [f32; RB] = std::mem::transmute(mx4);
    // 3. per row: weights exp(l - chunk max) summed in key order (attend's `chunk`);
    // weight 0.0 outside the row's chunk and on discarded rows.
    let (ms, zs) = if S & ST_SOFT == 0 {
        (mxs, mxs)
    } else if crate::vmath::on() {
        (mxs, std::mem::transmute::<float32x4_t, [f32; RB]>(weights4(lg, len, mx4, jsv, jev)))
    } else {
        weights_rows(lg, len, &mxs, &js4, &je4, nlive, f32::exp)
    };
    if S & ST_PV == 0 {
        std::hint::black_box((&ms, &zs, lg));
        return;
    }
    // 4. PV into this (query, head, chunk)'s partial
    let mut dst = [std::ptr::null_mut::<f32>(); RB];
    for i in 0..nlive {
        let row = (t0 + i - x.ta) * hl + h;
        let pi = row * x.nchmax + c;
        *x.pm.at(pi) = ms[i];
        *x.pz.at(pi) = zs[i];
        dst[i] = x.po.at(pi * hd);
    }
    let mut d = 0;
    while d < hd {
        pv4x16(lg, vp, len, d, &dst);
        d += 16;
    }
}

/// Step 3 of [`run_block`], scalar: per live row i (< nlive) the weights exp(l - mxs[i]) of the
/// keys j in [js[i], je[i]) of `lg` ([key][4]), summed in key order from +0 and stored over the
/// logits; every other entry becomes 0.0. Returns (max, sum) per row (0 for discarded rows).
/// Called with `f32::exp` off the cluster (the previous loop) and with the transcription of the
/// cluster's expf in the tests of [`weights4`].
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn weights_rows(lg: *mut f32, len: usize, mxs: &[f32; RB], js: &[u32; RB], je: &[u32; RB], nlive: usize, exp: impl Fn(f32) -> f32) -> ([f32; RB], [f32; RB]) {
    let mut ms = [0f32; RB];
    let mut zs = [0f32; RB];
    for i in 0..RB {
        if i >= nlive {
            for j in 0..len {
                *lg.add(j * RB + i) = 0.0;
            }
            continue;
        }
        let (js, je) = (js[i] as usize, je[i] as usize);
        let mx = mxs[i];
        let mut z = 0f32;
        for j in 0..js {
            *lg.add(j * RB + i) = 0.0;
        }
        for j in js..je {
            let p = lg.add(j * RB + i);
            let w = exp(*p - mx);
            z += w;
            *p = w;
        }
        for j in je..len {
            *lg.add(j * RB + i) = 0.0;
        }
        ms[i] = mx;
        zs[i] = z;
    }
    (ms, zs)
}

/// Step 3 with the vector exp (the cluster): the 4 rows side by side, lane i = row i. Per key j
/// in order, a lane inside [js, je) takes w = exp(l - mx) and z += w, exactly the scalar row
/// chain; a lane outside stores 0.0 and adds +0.0, which leaves z unchanged (z starts at +0 and
/// only grows by weights >= +0, so it is never -0). Outside lanes feed exp a 0 instead of their
/// logit, so they never take the scalar fallback. Returns the 4 sums.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn weights4(lg: *mut f32, len: usize, mx4: std::arch::aarch64::float32x4_t, jsv: std::arch::aarch64::uint32x4_t, jev: std::arch::aarch64::uint32x4_t) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    let zero = vdupq_n_f32(0.0);
    let mut z4 = zero;
    for j in 0..len {
        let jv = vdupq_n_u32(j as u32);
        let live = vandq_u32(vcgeq_u32(jv, jsv), vcltq_u32(jv, jev));
        let p = lg.add(j * 4);
        let x = vbslq_f32(live, vsubq_f32(vld1q_f32(p), mx4), zero);
        let w = vreinterpretq_f32_u32(vandq_u32(live, vreinterpretq_u32_f32(crate::vmath::expf4(x))));
        z4 = vaddq_f32(z4, w);
        vst1q_f32(p, w);
    }
    z4
}

/// Dot products of 4 query rows with 2 f16 keys: out[key * 4 + row]. Per pair this is
/// `neon_dot_f16` exactly (hd % 8 == 0): lo/hi 4-lane FMA accumulators, then vaddvq(lo + hi).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,fp16")]
unsafe fn qk4x2(q: &[*const f32; RB], k0: *const u16, k1: *const u16, hd: usize, out: *mut f32) {
    use std::arch::aarch64::*;
    let z = vdupq_n_f32(0.0);
    let (mut r0a, mut r0b, mut r0c, mut r0d) = (z, z, z, z);
    let (mut r1a, mut r1b, mut r1c, mut r1d) = (z, z, z, z);
    let (mut r2a, mut r2b, mut r2c, mut r2d) = (z, z, z, z);
    let (mut r3a, mut r3b, mut r3c, mut r3d) = (z, z, z, z);
    let (q0, q1, q2, q3) = (q[0], q[1], q[2], q[3]);
    let mut i = 0;
    while i < hd {
        let h0 = vld1q_u16(k0.add(i));
        let h1 = vld1q_u16(k1.add(i));
        let l0 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h0)));
        let u0 = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(h0)));
        let l1 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h1)));
        let u1 = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(h1)));
        macro_rules! row {
            ($q:ident, $a:ident, $b:ident, $c:ident, $d:ident) => {
                let ql = vld1q_f32($q.add(i));
                let qh = vld1q_f32($q.add(i + 4));
                $a = vfmaq_f32($a, l0, ql);
                $b = vfmaq_f32($b, u0, qh);
                $c = vfmaq_f32($c, l1, ql);
                $d = vfmaq_f32($d, u1, qh);
            };
        }
        row!(q0, r0a, r0b, r0c, r0d);
        row!(q1, r1a, r1b, r1c, r1d);
        row!(q2, r2a, r2b, r2c, r2d);
        row!(q3, r3a, r3b, r3c, r3d);
        i += 8;
    }
    *out = vaddvq_f32(vaddq_f32(r0a, r0b));
    *out.add(1) = vaddvq_f32(vaddq_f32(r1a, r1b));
    *out.add(2) = vaddvq_f32(vaddq_f32(r2a, r2b));
    *out.add(3) = vaddvq_f32(vaddq_f32(r3a, r3b));
    *out.add(4) = vaddvq_f32(vaddq_f32(r0c, r0d));
    *out.add(5) = vaddvq_f32(vaddq_f32(r1c, r1d));
    *out.add(6) = vaddvq_f32(vaddq_f32(r2c, r2d));
    *out.add(7) = vaddvq_f32(vaddq_f32(r3c, r3d));
}

/// o[row][d .. d+16] = sum over keys j (in order) of e[j][row] * v_j[d .. d+16], each step the
/// fused `o + v * e` of `neon_axpy_f16`, starting from +0. Null `out` rows are not stored.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,fp16")]
unsafe fn pv4x16(e: *const f32, vp: *const *const u16, len: usize, d: usize, out: &[*mut f32; RB]) {
    use std::arch::aarch64::*;
    let z = vdupq_n_f32(0.0);
    let (mut a00, mut a01, mut a02, mut a03) = (z, z, z, z);
    let (mut a10, mut a11, mut a12, mut a13) = (z, z, z, z);
    let (mut a20, mut a21, mut a22, mut a23) = (z, z, z, z);
    let (mut a30, mut a31, mut a32, mut a33) = (z, z, z, z);
    for j in 0..len {
        let p = (*vp.add(j)).add(d);
        let h0 = vld1q_u16(p);
        let h1 = vld1q_u16(p.add(8));
        let v0 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h0)));
        let v1 = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(h0)));
        let v2 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h1)));
        let v3 = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(h1)));
        let w = vld1q_f32(e.add(j * RB));
        a00 = vfmaq_laneq_f32::<0>(a00, v0, w);
        a01 = vfmaq_laneq_f32::<0>(a01, v1, w);
        a02 = vfmaq_laneq_f32::<0>(a02, v2, w);
        a03 = vfmaq_laneq_f32::<0>(a03, v3, w);
        a10 = vfmaq_laneq_f32::<1>(a10, v0, w);
        a11 = vfmaq_laneq_f32::<1>(a11, v1, w);
        a12 = vfmaq_laneq_f32::<1>(a12, v2, w);
        a13 = vfmaq_laneq_f32::<1>(a13, v3, w);
        a20 = vfmaq_laneq_f32::<2>(a20, v0, w);
        a21 = vfmaq_laneq_f32::<2>(a21, v1, w);
        a22 = vfmaq_laneq_f32::<2>(a22, v2, w);
        a23 = vfmaq_laneq_f32::<2>(a23, v3, w);
        a30 = vfmaq_laneq_f32::<3>(a30, v0, w);
        a31 = vfmaq_laneq_f32::<3>(a31, v1, w);
        a32 = vfmaq_laneq_f32::<3>(a32, v2, w);
        a33 = vfmaq_laneq_f32::<3>(a33, v3, w);
    }
    let rows = [[a00, a01, a02, a03], [a10, a11, a12, a13], [a20, a21, a22, a23], [a30, a31, a32, a33]];
    for (r, acc) in rows.iter().enumerate() {
        let o = out[r];
        if !o.is_null() {
            let o = o.add(d);
            vst1q_f32(o, acc[0]);
            vst1q_f32(o.add(4), acc[1]);
            vst1q_f32(o.add(8), acc[2]);
            vst1q_f32(o.add(12), acc[3]);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// `run_item_blk`: the same item, scheduled for the A76 (w29).
//
// Measured on a Pi 5 (`quill bench --kern --attn`): FCVTL (f16 -> f32) costs about two cycles of
// both FP pipes, so `qk4x2` / `pv4x16`, which widen every K/V vector once per register block
// (one FCVTL per 4 FMLA), run at ~33 cycles per (query, head, key) pair against ~20 for the same
// kernels on f32 rows. Here the item's K (then V) rows are widened to f32 once per sub-block of
// `KB` keys, and every register block of the item (3 heads x 4 queries x up to 4 rows) runs over
// that f32 sub-block while it is in L1:
//
//   1. per K sub-block: widen, then for every register block the dots of its keys in the
//      sub-block (`qk4x2_f32`: per pair `qk4x2`'s exact chain, on exactly widened operands);
//   2. per register block: logits, bias, masked max, softmax weights and sum (`blk_softmax`:
//      run_block's steps 2-3, op for op; four keys at a time in the bias where all four are
//      inside [0, extent), and no masking when all four rows cover the whole key range);
//   3. per V sub-block: widen, then for every register block and 16 output lanes `pv4x16_f32`,
//      which continues each row's `o + v * e` chain from the partial it stored for the previous
//      sub-block (the first sub-block of a block starts from +0).
//
// Per (row, head) every value is computed by the same operations in the same order as
// `run_block`; only the loop nesting over register blocks and keys and where the f32 copies
// live differ. `run_item` (+ `run_block`) is kept as the reference (`attend_run_ref`).
// ---------------------------------------------------------------------------------------------

/// One register block of an item: queries t0 .. t0 + nlive of q head h (rows past nlive repeat
/// the last live query and are discarded), each row's chunk [s, e), their union [bu, be).
#[derive(Clone, Copy, Default)]
struct Blk {
    h: usize,
    t0: usize,
    nlive: usize,
    s: [usize; RB],
    e: [usize; RB],
    bu: usize,
    be: usize,
}

/// One work item (kv head g, chunk c, query block qb), scheduled as described above.
#[cfg(target_arch = "aarch64")]
unsafe fn run_item_blk<const S: u32>(x: &TileCtx, g: usize, c: usize, qb: usize, sc: &mut Scratch) {
    let a = x.a;
    let (ck, hd, hl) = (x.ck, a.hd, a.hl);
    let qa = x.ta + qb * x.qbs;
    let qe = (qa + x.qbs).min(x.tb);
    // Queries that have a chunk c form a suffix of the block (nch is nondecreasing).
    let mut tv = qa;
    while tv < qe && c >= a.nch(tv, ck) {
        tv += 1;
    }
    if tv == qe {
        return;
    }
    let us = a.chunk(tv, c, ck).0;
    let ue = a.chunk(qe - 1, c, ck).1;
    let nu = ue - us;
    sc.kp.clear();
    sc.vp.clear();
    for p in us..ue {
        let (kr, vr) = a.kv_rows(p, g);
        sc.kp.push(kr);
        sc.vp.push(vr);
    }
    // register blocks in run_item's order: per q head of g, queries from tv in fours
    sc.blks.clear();
    for &h in &x.heads[g] {
        let mut t0 = tv;
        while t0 < qe {
            let nlive = (qe - t0).min(RB);
            let tl = t0 + nlive - 1;
            let mut b = Blk { h, t0, nlive, ..Default::default() };
            for i in 0..RB {
                let (si, ei) = a.chunk((t0 + i).min(tl), c, ck);
                b.s[i] = si;
                b.e[i] = ei;
            }
            b.bu = b.s[0];
            b.be = b.e[nlive - 1];
            sc.blks.push(b);
            t0 += RB;
        }
    }
    let nb = sc.blks.len();
    // logits / weights of block bi, key p: lg[bi * lstride + (p - us) * RB + row]
    let lstride = nu * RB;
    if sc.lg.len() < nb * lstride {
        sc.lg.resize(nb * lstride, 0.0);
    }
    let kb = x.kb.min(nu);
    if sc.kf.len() < kb * hd {
        sc.kf.resize(kb * hd, 0.0);
    }
    let lg = sc.lg.as_mut_ptr();
    let kf = sc.kf.as_mut_ptr();
    // 1. dot products, per widened K sub-block for every register block
    if S & ST_QK != 0 {
        let mut ks = us;
        while ks < ue {
            let ke = (ks + kb).min(ue);
            widen_rows(sc.kp.as_ptr().add(ks - us), ke - ks, hd, kf);
            for bi in 0..nb {
                let b = sc.blks[bi];
                let (j0, j1) = (ks.max(b.bu), ke.min(b.be));
                if j0 >= j1 {
                    continue;
                }
                let tl = b.t0 + b.nlive - 1;
                let qp: [*const f32; RB] = std::array::from_fn(|i| a.q.as_ptr().add(((b.t0 + i).min(tl) * hl + b.h) * hd));
                let out = lg.add(bi * lstride);
                let mut j = j0;
                while j + 1 < j1 {
                    qk4x2_f32(&qp, kf.add((j - ks) * hd), kf.add((j + 1 - ks) * hd), hd, out.add((j - us) * RB));
                    j += 2;
                }
                if j < j1 {
                    let mut tmp = [0f32; 2 * RB];
                    let k0 = kf.add((j - ks) * hd);
                    qk4x2_f32(&qp, k0, k0, hd, tmp.as_mut_ptr());
                    std::ptr::copy_nonoverlapping(tmp.as_ptr(), out.add((j - us) * RB), RB);
                }
            }
            ks = ke;
        }
    }
    // 2. logits, max, softmax per register block; (max, sum) into this item's partials
    for bi in 0..nb {
        let b = sc.blks[bi];
        let (ms, zs) = blk_softmax::<S>(x, &b, lg.add(bi * lstride + (b.bu - us) * RB), sc.rrt.as_mut_ptr());
        if S & ST_PV != 0 {
            for i in 0..b.nlive {
                let pi = ((b.t0 + i - x.ta) * hl + b.h) * x.nchmax + c;
                *x.pm.at(pi) = ms[i];
                *x.pz.at(pi) = zs[i];
            }
        }
    }
    if S & ST_PV == 0 {
        return;
    }
    // 3. PV, per widened V sub-block for every register block, into the partials
    let dummy = sc.dummy.as_mut_ptr();
    let mut ks = us;
    while ks < ue {
        let ke = (ks + kb).min(ue);
        widen_rows(sc.vp.as_ptr().add(ks - us), ke - ks, hd, kf);
        for bi in 0..nb {
            let b = sc.blks[bi];
            let (j0, j1) = (ks.max(b.bu), ke.min(b.be));
            if j0 >= j1 {
                continue;
            }
            let dst: [*mut f32; RB] = std::array::from_fn(|i| {
                if i < b.nlive {
                    x.po.at((((b.t0 + i - x.ta) * hl + b.h) * x.nchmax + c) * hd)
                } else {
                    dummy
                }
            });
            let e = lg.add(bi * lstride + (j0 - us) * RB);
            let vf = kf.add((j0 - ks) * hd);
            let mut d = 0;
            while d < hd {
                pv4x16_f32(e.cast_const(), vf.add(d), hd, j1 - j0, &dst.map(|p| p.add(d)), j0 == b.bu);
                d += 16;
            }
        }
        ks = ke;
    }
}

/// Steps 2-3 of `run_block` for register block `b` of `run_item_blk`: `lg` ([key][4], keys
/// b.bu .. b.be) holds the dots on entry and the softmax weights on return; returns per row the
/// chunk max and the sum of the weights. Every value is run_block's: logit = dot * scale + bias
/// with the bias summed over n_rel in order from `init`, then `- sink`; the max is exact in any
/// order; weights and sums through `weights4` / `weights_rows`. Two shortcuts that change no
/// bits: the keys whose four rows are all inside [0, extent) go through `logits16` (two keys per
/// pass, two independent chains, each in run_block's order), and a block whose four rows are
/// live over the whole key range skips the masks (they would select every lane).
#[cfg(target_arch = "aarch64")]
#[inline(never)]
#[target_feature(enable = "neon,fp16")]
unsafe fn blk_softmax<const S: u32>(x: &TileCtx, b: &Blk, lg: *mut f32, rrt: *mut f32) -> ([f32; RB], [f32; RB]) {
    use std::arch::aarch64::*;
    let a = x.a;
    let (hl, nr, ext) = (a.hl, a.n_rel, a.extent);
    let (h, t0, nlive, bu) = (b.h, b.t0, b.nlive, b.bu);
    let len = b.be - bu;
    let tl = t0 + nlive - 1;
    let tq = |i: usize| (t0 + i).min(tl);
    let sk: [f32; RB] = std::array::from_fn(|i| a.sink[tq(i) * hl + h]);
    let sk4 = vld1q_f32(sk.as_ptr());
    for r in 0..nr {
        for i in 0..RB {
            *rrt.add(r * RB + i) = a.rr[(tq(i) * hl + h) * nr + r];
        }
    }
    let scale4 = vdupq_n_f32(a.scale);
    let pos_r0 = (a.pos0 + t0) as isize;
    let js4: [u32; RB] = std::array::from_fn(|i| if i < nlive { (b.s[i] - bu) as u32 } else { 0 });
    let je4: [u32; RB] = std::array::from_fn(|i| if i < nlive { (b.e[i] - bu) as u32 } else { 0 });
    let uniform = nlive == RB && js4.iter().all(|&v| v == 0) && je4.iter().all(|&v| v as usize == len);
    let (jsv, jev) = (vld1q_u32(js4.as_ptr()), vld1q_u32(je4.as_ptr()));
    let ninf = vdupq_n_f32(f32::NEG_INFINITY);
    let mut mx4 = ninf;
    // keys [jv0, jv1) have all four distances in [0, ext): d0 = pos_r0 - bu - j, need
    // d0 + RB - 1 < ext and d0 >= 0
    let dtop = pos_r0 - bu as isize;
    let (jv0, jv1) = if nr == 16 {
        let lo = (dtop - (ext as isize - RB as isize)).clamp(0, len as isize) as usize;
        let hi = (dtop + 1).clamp(0, len as isize) as usize;
        (lo, hi.max(lo))
    } else {
        (0, 0)
    };
    let mut j = 0;
    while S & ST_BIAS != 0 && j < len {
        if j == jv0 && jv1 > jv0 {
            let col0 = x.rbt.as_ptr().add((dtop - j as isize) as usize);
            mx4 = if uniform {
                logits16::<false>(lg.add(j * RB), jv1 - jv0, j as u32, col0, ext, rrt, x.init, sk4, scale4, jsv, jev, mx4)
            } else {
                logits16::<true>(lg.add(j * RB), jv1 - jv0, j as u32, col0, ext, rrt, x.init, sk4, scale4, jsv, jev, mx4)
            };
            j = jv1;
            continue;
        }
        // one key: run_block's three cases
        let d0 = dtop - j as isize;
        let bias4 = if d0 >= 0 && ((d0 as usize) + RB - 1) < ext {
            let mut s4 = vdupq_n_f32(x.init);
            let col = x.rbt.as_ptr().add(d0 as usize);
            for r in 0..nr {
                s4 = vaddq_f32(s4, vmulq_f32(vld1q_f32(col.add(r * ext)), vld1q_f32(rrt.add(r * RB))));
            }
            vsubq_f32(s4, sk4)
        } else if d0 >= ext as isize {
            vnegq_f32(sk4)
        } else {
            // lanes straddle 0 or the extent: attend's scalar expression per row
            let bb: [f32; RB] = std::array::from_fn(|i| {
                let d = d0 + i as isize;
                if d < 0 {
                    0.0 // a future key: outside every chunk of this row, masked
                } else if (d as usize) < ext {
                    let d = d as usize;
                    let rb = &a.rel_bias[d * nr..(d + 1) * nr];
                    let rh = &a.rr[(tq(i) * hl + h) * nr..(tq(i) * hl + h + 1) * nr];
                    rb.iter().zip(rh).map(|(x, y)| x * y).sum::<f32>() - sk[i]
                } else {
                    -sk[i]
                }
            });
            vld1q_f32(bb.as_ptr())
        };
        let p = lg.add(j * RB);
        let l4 = vaddq_f32(vmulq_f32(vld1q_f32(p), scale4), bias4);
        vst1q_f32(p, l4);
        if uniform {
            mx4 = vmaxq_f32(mx4, l4);
        } else {
            let jv = vdupq_n_u32(j as u32);
            let live = vandq_u32(vcgeq_u32(jv, jsv), vcltq_u32(jv, jev));
            mx4 = vmaxq_f32(mx4, vbslq_f32(live, l4, ninf));
        }
        j += 1;
    }
    let mxs: [f32; RB] = std::mem::transmute(mx4);
    if S & ST_SOFT == 0 {
        std::hint::black_box(&mxs);
        (mxs, mxs)
    } else if crate::vmath::on() {
        let z4 = if uniform { weights4_all(lg, len, mx4) } else { weights4_masked(lg, len, mx4, jsv, jev) };
        (mxs, std::mem::transmute::<float32x4_t, [f32; RB]>(z4))
    } else {
        weights_rows(lg, len, &mxs, &js4, &je4, nlive, f32::exp)
    }
}

/// Logits of `n` keys of a register block whose four rows all have distances in [0, extent)
/// (n_rel = 16): key k (block key index j0 + k) is at table column `col0 - k`; per lane
/// l = dot * scale + ((((init + t0 * rr0) + t1 * rr1) + ... + t15 * rr15) - sink), run_block's
/// operations in its order. Four keys per pass (four independent chains); the rows' rr are
/// read from `rrt` inside the loop (the stores to `lg` keep them from being hoisted into 16
/// registers, which spilled on the A76 build). Stores the logits over the dots and returns the
/// running max, over the live lanes when `MASK`.
#[cfg(target_arch = "aarch64")]
#[inline(never)]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn logits16<const MASK: bool>(
    lg: *mut f32,
    n: usize,
    j0: u32,
    col0: *const f32,
    ext: usize,
    rrt: *const f32,
    init: f32,
    sk4: std::arch::aarch64::float32x4_t,
    scale4: std::arch::aarch64::float32x4_t,
    jsv: std::arch::aarch64::uint32x4_t,
    jev: std::arch::aarch64::uint32x4_t,
    mut mx4: std::arch::aarch64::float32x4_t,
) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    let init4 = vdupq_n_f32(init);
    let ninf = vdupq_n_f32(f32::NEG_INFINITY);
    let put = |k: usize, s4: float32x4_t, mx4: &mut float32x4_t| {
        let p = lg.add(k * RB);
        let l4 = vaddq_f32(vmulq_f32(vld1q_f32(p), scale4), vsubq_f32(s4, sk4));
        vst1q_f32(p, l4);
        if MASK {
            let jv = vdupq_n_u32(j0 + k as u32);
            let live = vandq_u32(vcgeq_u32(jv, jsv), vcltq_u32(jv, jev));
            *mx4 = vmaxq_f32(*mx4, vbslq_f32(live, l4, ninf));
        } else {
            *mx4 = vmaxq_f32(*mx4, l4);
        }
    };
    let mut k = 0;
    while k + 4 <= n {
        let c = col0.sub(k);
        let (mut s0, mut s1, mut s2, mut s3) = (init4, init4, init4, init4);
        for r in 0..16 {
            let v = vld1q_f32(rrt.add(r * RB));
            let cr = c.add(r * ext);
            s0 = vaddq_f32(s0, vmulq_f32(vld1q_f32(cr), v));
            s1 = vaddq_f32(s1, vmulq_f32(vld1q_f32(cr.sub(1)), v));
            s2 = vaddq_f32(s2, vmulq_f32(vld1q_f32(cr.sub(2)), v));
            s3 = vaddq_f32(s3, vmulq_f32(vld1q_f32(cr.sub(3)), v));
        }
        put(k, s0, &mut mx4);
        put(k + 1, s1, &mut mx4);
        put(k + 2, s2, &mut mx4);
        put(k + 3, s3, &mut mx4);
        k += 4;
    }
    while k < n {
        let c = col0.sub(k);
        let mut s0 = init4;
        for r in 0..16 {
            s0 = vaddq_f32(s0, vmulq_f32(vld1q_f32(c.add(r * ext)), vld1q_f32(rrt.add(r * RB))));
        }
        put(k, s0, &mut mx4);
        k += 1;
    }
    mx4
}

/// [`weights4`] as its own function (its constants stay in registers).
#[cfg(target_arch = "aarch64")]
#[inline(never)]
unsafe fn weights4_masked(lg: *mut f32, len: usize, mx4: std::arch::aarch64::float32x4_t, jsv: std::arch::aarch64::uint32x4_t, jev: std::arch::aarch64::uint32x4_t) -> std::arch::aarch64::float32x4_t {
    weights4(lg, len, mx4, jsv, jev)
}

/// [`weights4`] for a block whose four rows are live at every key: the same per-lane
/// operations without the masks (which would select every lane).
#[cfg(target_arch = "aarch64")]
#[inline(never)]
unsafe fn weights4_all(lg: *mut f32, len: usize, mx4: std::arch::aarch64::float32x4_t) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    let mut z4 = vdupq_n_f32(0.0);
    for j in 0..len {
        let p = lg.add(j * 4);
        let w = crate::vmath::expf4(vsubq_f32(vld1q_f32(p), mx4));
        z4 = vaddq_f32(z4, w);
        vst1q_f32(p, w);
    }
    z4
}

/// [`qk4x2`] with K already widened to f32 (`k0` / `k1` = hd floats). The widening f16 -> f32
/// is exact, so every pair's FMA chain sees the same operands, and the final horizontal sums are
/// the same FADDP pairs: bit-identical to `qk4x2`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn qk4x2_f32(q: &[*const f32; RB], k0: *const f32, k1: *const f32, hd: usize, out: *mut f32) {
    use std::arch::aarch64::*;
    let z = vdupq_n_f32(0.0);
    let (mut r0a, mut r0b, mut r0c, mut r0d) = (z, z, z, z);
    let (mut r1a, mut r1b, mut r1c, mut r1d) = (z, z, z, z);
    let (mut r2a, mut r2b, mut r2c, mut r2d) = (z, z, z, z);
    let (mut r3a, mut r3b, mut r3c, mut r3d) = (z, z, z, z);
    let (q0, q1, q2, q3) = (q[0], q[1], q[2], q[3]);
    let mut i = 0;
    while i < hd {
        let l0 = vld1q_f32(k0.add(i));
        let u0 = vld1q_f32(k0.add(i + 4));
        let l1 = vld1q_f32(k1.add(i));
        let u1 = vld1q_f32(k1.add(i + 4));
        macro_rules! row {
            ($q:ident, $a:ident, $b:ident, $c:ident, $d:ident) => {
                let ql = vld1q_f32($q.add(i));
                let qh = vld1q_f32($q.add(i + 4));
                $a = vfmaq_f32($a, l0, ql);
                $b = vfmaq_f32($b, u0, qh);
                $c = vfmaq_f32($c, l1, ql);
                $d = vfmaq_f32($d, u1, qh);
            };
        }
        row!(q0, r0a, r0b, r0c, r0d);
        row!(q1, r1a, r1b, r1c, r1d);
        row!(q2, r2a, r2b, r2c, r2d);
        row!(q3, r3a, r3b, r3c, r3d);
        i += 8;
    }
    // vaddvq_f32(x) is FADDP x,x then FADDP: (x0 + x1) + (x2 + x3). Two levels of FADDP over
    // the four rows' (lo + hi) vectors give the same sums, in the same operand order, as one
    // vector [row 0, row 1, row 2, row 3] per key.
    let k0 = vpaddq_f32(vpaddq_f32(vaddq_f32(r0a, r0b), vaddq_f32(r1a, r1b)), vpaddq_f32(vaddq_f32(r2a, r2b), vaddq_f32(r3a, r3b)));
    let k1 = vpaddq_f32(vpaddq_f32(vaddq_f32(r0c, r0d), vaddq_f32(r1c, r1d)), vpaddq_f32(vaddq_f32(r2c, r2d), vaddq_f32(r3c, r3d)));
    vst1q_f32(out, k0);
    vst1q_f32(out.add(4), k1);
}

/// Rows `rows[j]` (hd f16 bits each, j < n) widened to f32 into `dst + j * hd` (exact).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,fp16")]
unsafe fn widen_rows(rows: *const *const u16, n: usize, hd: usize, dst: *mut f32) {
    use std::arch::aarch64::*;
    for j in 0..n {
        let s = *rows.add(j);
        let d = dst.add(j * hd);
        let mut i = 0;
        while i < hd {
            let h0 = vld1q_u16(s.add(i));
            let h1 = vld1q_u16(s.add(i + 8));
            vst1q_f32(d.add(i), vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h0))));
            vst1q_f32(d.add(i + 4), vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(h0))));
            vst1q_f32(d.add(i + 8), vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h1))));
            vst1q_f32(d.add(i + 12), vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(h1))));
            i += 16;
        }
    }
}

/// [`pv4x16`] over f32 V rows `vf + j * ld` (keys j in 0..len): o[row][0..16] at `acc[row]`
/// continues from its stored value, or from +0 when `first`, and is stored back. Per element the
/// chain is `o + v * e` fused in key order, as in pv4x16 (a row's keys split over several calls
/// only store and reload o, which is exact). The widening f16 -> f32 is exact.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn pv4x16_f32(e: *const f32, vf: *const f32, ld: usize, len: usize, acc: &[*mut f32; RB], first: bool) {
    use std::arch::aarch64::*;
    let z = vdupq_n_f32(0.0);
    let ldq = |r: usize, k: usize| if first { z } else { vld1q_f32(acc[r].add(k * 4)) };
    let (mut a00, mut a01, mut a02, mut a03) = (ldq(0, 0), ldq(0, 1), ldq(0, 2), ldq(0, 3));
    let (mut a10, mut a11, mut a12, mut a13) = (ldq(1, 0), ldq(1, 1), ldq(1, 2), ldq(1, 3));
    let (mut a20, mut a21, mut a22, mut a23) = (ldq(2, 0), ldq(2, 1), ldq(2, 2), ldq(2, 3));
    let (mut a30, mut a31, mut a32, mut a33) = (ldq(3, 0), ldq(3, 1), ldq(3, 2), ldq(3, 3));
    for j in 0..len {
        let p = vf.add(j * ld);
        let v0 = vld1q_f32(p);
        let v1 = vld1q_f32(p.add(4));
        let v2 = vld1q_f32(p.add(8));
        let v3 = vld1q_f32(p.add(12));
        let w = vld1q_f32(e.add(j * RB));
        a00 = vfmaq_laneq_f32::<0>(a00, v0, w);
        a01 = vfmaq_laneq_f32::<0>(a01, v1, w);
        a02 = vfmaq_laneq_f32::<0>(a02, v2, w);
        a03 = vfmaq_laneq_f32::<0>(a03, v3, w);
        a10 = vfmaq_laneq_f32::<1>(a10, v0, w);
        a11 = vfmaq_laneq_f32::<1>(a11, v1, w);
        a12 = vfmaq_laneq_f32::<1>(a12, v2, w);
        a13 = vfmaq_laneq_f32::<1>(a13, v3, w);
        a20 = vfmaq_laneq_f32::<2>(a20, v0, w);
        a21 = vfmaq_laneq_f32::<2>(a21, v1, w);
        a22 = vfmaq_laneq_f32::<2>(a22, v2, w);
        a23 = vfmaq_laneq_f32::<2>(a23, v3, w);
        a30 = vfmaq_laneq_f32::<3>(a30, v0, w);
        a31 = vfmaq_laneq_f32::<3>(a31, v1, w);
        a32 = vfmaq_laneq_f32::<3>(a32, v2, w);
        a33 = vfmaq_laneq_f32::<3>(a33, v3, w);
    }
    let rows = [[a00, a01, a02, a03], [a10, a11, a12, a13], [a20, a21, a22, a23], [a30, a31, a32, a33]];
    for (r, a) in rows.iter().enumerate() {
        for (k, v) in a.iter().enumerate() {
            vst1q_f32(acc[r].add(k * 4), *v);
        }
    }
}

/// A76 issue probes (inline asm, registers only or one L1 line): kind 0 = 16 FMLA on 16
/// independent accumulators; 1 = 16 FCVTL/FCVTL2; 2 = 16 FMLA + 4 FCVTL (QK/PV mix, the
/// converted values feed the FMLAs); 3 = kind 2 + 2 K loads + 8 q loads (one qk4x2 step);
/// 4 = one qk4x2 step on f32 K (4 K loads + 8 q loads + 16 FMLA); 5 = one pv4x16 step (2 V
/// loads, 4 FCVTL, 1 weight load, 16 FMLA by element); 6 = the pv step on f32 V (4 + 1 loads).
#[cfg(target_arch = "aarch64")]
unsafe fn pipe_probe(kind: u32, iters: usize, buf: *const f32) {
    use std::arch::asm;
    match kind {
        0 => asm!(
            "movi v0.16b, #0", "movi v1.16b, #0", "movi v2.16b, #0", "movi v3.16b, #0", "movi v4.16b, #0", "movi v5.16b, #0",
            "movi v6.16b, #0", "movi v7.16b, #0", "movi v8.16b, #0", "movi v9.16b, #0", "movi v10.16b, #0", "movi v11.16b, #0",
            "movi v12.16b, #0", "movi v13.16b, #0", "movi v14.16b, #0", "movi v15.16b, #0", "ldr q16, [{p}]", "ldr q17, [{p}]",
            "ldr q24, [{p}]", "ldr q25, [{p}]", "ldr q26, [{p}]", "ldr q27, [{p}]", "ldr q28, [{p}]", "ldr q29, [{p}]",
            "ldr q30, [{p}]", "ldr q31, [{p}]",
            "1:",
            "fmla v0.4s, v16.4s, v17.4s", "fmla v1.4s, v16.4s, v17.4s", "fmla v2.4s, v16.4s, v17.4s", "fmla v3.4s, v16.4s, v17.4s",
            "fmla v4.4s, v16.4s, v17.4s", "fmla v5.4s, v16.4s, v17.4s", "fmla v6.4s, v16.4s, v17.4s", "fmla v7.4s, v16.4s, v17.4s",
            "fmla v8.4s, v16.4s, v17.4s", "fmla v9.4s, v16.4s, v17.4s", "fmla v10.4s, v16.4s, v17.4s", "fmla v11.4s, v16.4s, v17.4s",
            "fmla v12.4s, v16.4s, v17.4s", "fmla v13.4s, v16.4s, v17.4s", "fmla v14.4s, v16.4s, v17.4s", "fmla v15.4s, v16.4s, v17.4s",
            "subs {n}, {n}, #1",
            "b.ne 1b",
            n = inout(reg) iters => _,
            p = in(reg) buf,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _, out("v7") _,
            out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _, out("v13") _, out("v14") _, out("v15") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _, out("v30") _, out("v31") _,
            options(nostack, readonly),
        ),
        1 => asm!(
            "movi v0.16b, #0", "movi v1.16b, #0", "movi v2.16b, #0", "movi v3.16b, #0", "movi v4.16b, #0", "movi v5.16b, #0",
            "movi v6.16b, #0", "movi v7.16b, #0", "movi v8.16b, #0", "movi v9.16b, #0", "movi v10.16b, #0", "movi v11.16b, #0",
            "movi v12.16b, #0", "movi v13.16b, #0", "movi v14.16b, #0", "movi v15.16b, #0", "ldr q16, [{p}]", "ldr q17, [{p}]",
            "ldr q24, [{p}]", "ldr q25, [{p}]", "ldr q26, [{p}]", "ldr q27, [{p}]", "ldr q28, [{p}]", "ldr q29, [{p}]",
            "ldr q30, [{p}]", "ldr q31, [{p}]",
            "1:",
            "fcvtl v0.4s, v16.4h", "fcvtl2 v1.4s, v16.8h", "fcvtl v2.4s, v16.4h", "fcvtl2 v3.4s, v16.8h",
            "fcvtl v4.4s, v16.4h", "fcvtl2 v5.4s, v16.8h", "fcvtl v6.4s, v16.4h", "fcvtl2 v7.4s, v16.8h",
            "fcvtl v8.4s, v16.4h", "fcvtl2 v9.4s, v16.8h", "fcvtl v10.4s, v16.4h", "fcvtl2 v11.4s, v16.8h",
            "fcvtl v12.4s, v16.4h", "fcvtl2 v13.4s, v16.8h", "fcvtl v14.4s, v16.4h", "fcvtl2 v15.4s, v16.8h",
            "subs {n}, {n}, #1",
            "b.ne 1b",
            n = inout(reg) iters => _,
            p = in(reg) buf,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _, out("v7") _,
            out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _, out("v13") _, out("v14") _, out("v15") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _, out("v30") _, out("v31") _,
            options(nostack, readonly),
        ),
        2 => asm!(
            "movi v0.16b, #0", "movi v1.16b, #0", "movi v2.16b, #0", "movi v3.16b, #0", "movi v4.16b, #0", "movi v5.16b, #0",
            "movi v6.16b, #0", "movi v7.16b, #0", "movi v8.16b, #0", "movi v9.16b, #0", "movi v10.16b, #0", "movi v11.16b, #0",
            "movi v12.16b, #0", "movi v13.16b, #0", "movi v14.16b, #0", "movi v15.16b, #0", "ldr q16, [{p}]", "ldr q17, [{p}]",
            "ldr q24, [{p}]", "ldr q25, [{p}]", "ldr q26, [{p}]", "ldr q27, [{p}]", "ldr q28, [{p}]", "ldr q29, [{p}]",
            "ldr q30, [{p}]", "ldr q31, [{p}]",
            "1:",
            "fcvtl v20.4s, v16.4h", "fcvtl2 v21.4s, v16.8h", "fcvtl v22.4s, v17.4h", "fcvtl2 v23.4s, v17.8h",
            "fmla v0.4s, v20.4s, v24.4s", "fmla v1.4s, v21.4s, v25.4s", "fmla v2.4s, v22.4s, v24.4s", "fmla v3.4s, v23.4s, v25.4s",
            "fmla v4.4s, v20.4s, v26.4s", "fmla v5.4s, v21.4s, v27.4s", "fmla v6.4s, v22.4s, v26.4s", "fmla v7.4s, v23.4s, v27.4s",
            "fmla v8.4s, v20.4s, v28.4s", "fmla v9.4s, v21.4s, v29.4s", "fmla v10.4s, v22.4s, v28.4s", "fmla v11.4s, v23.4s, v29.4s",
            "fmla v12.4s, v20.4s, v30.4s", "fmla v13.4s, v21.4s, v31.4s", "fmla v14.4s, v22.4s, v30.4s", "fmla v15.4s, v23.4s, v31.4s",
            "subs {n}, {n}, #1",
            "b.ne 1b",
            n = inout(reg) iters => _,
            p = in(reg) buf,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _, out("v7") _,
            out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _, out("v13") _, out("v14") _, out("v15") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _, out("v30") _, out("v31") _,
            options(nostack, readonly),
        ),
        3 => asm!(
            "movi v0.16b, #0", "movi v1.16b, #0", "movi v2.16b, #0", "movi v3.16b, #0", "movi v4.16b, #0", "movi v5.16b, #0",
            "movi v6.16b, #0", "movi v7.16b, #0", "movi v8.16b, #0", "movi v9.16b, #0", "movi v10.16b, #0", "movi v11.16b, #0",
            "movi v12.16b, #0", "movi v13.16b, #0", "movi v14.16b, #0", "movi v15.16b, #0", "ldr q16, [{p}]", "ldr q17, [{p}]",
            "ldr q24, [{p}]", "ldr q25, [{p}]", "ldr q26, [{p}]", "ldr q27, [{p}]", "ldr q28, [{p}]", "ldr q29, [{p}]",
            "ldr q30, [{p}]", "ldr q31, [{p}]",
            "1:",
            "ldr q16, [{p}]", "ldr q17, [{p}, #16]", "fcvtl v20.4s, v16.4h", "fcvtl2 v21.4s, v16.8h",
            "fcvtl v22.4s, v17.4h", "fcvtl2 v23.4s, v17.8h", "ldr q24, [{p}, #32]", "ldr q25, [{p}, #48]",
            "fmla v0.4s, v20.4s, v24.4s", "fmla v1.4s, v21.4s, v25.4s", "fmla v2.4s, v22.4s, v24.4s", "fmla v3.4s, v23.4s, v25.4s",
            "ldr q26, [{p}, #64]", "ldr q27, [{p}, #80]", "fmla v4.4s, v20.4s, v26.4s", "fmla v5.4s, v21.4s, v27.4s",
            "fmla v6.4s, v22.4s, v26.4s", "fmla v7.4s, v23.4s, v27.4s", "ldr q28, [{p}, #96]", "ldr q29, [{p}, #112]",
            "fmla v8.4s, v20.4s, v28.4s", "fmla v9.4s, v21.4s, v29.4s", "fmla v10.4s, v22.4s, v28.4s", "fmla v11.4s, v23.4s, v29.4s",
            "ldr q30, [{p}, #128]", "ldr q31, [{p}, #144]", "fmla v12.4s, v20.4s, v30.4s", "fmla v13.4s, v21.4s, v31.4s",
            "fmla v14.4s, v22.4s, v30.4s", "fmla v15.4s, v23.4s, v31.4s",
            "subs {n}, {n}, #1",
            "b.ne 1b",
            n = inout(reg) iters => _,
            p = in(reg) buf,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _, out("v7") _,
            out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _, out("v13") _, out("v14") _, out("v15") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _, out("v30") _, out("v31") _,
            options(nostack, readonly),
        ),
        4 => asm!(
            "movi v0.16b, #0", "movi v1.16b, #0", "movi v2.16b, #0", "movi v3.16b, #0", "movi v4.16b, #0", "movi v5.16b, #0",
            "movi v6.16b, #0", "movi v7.16b, #0", "movi v8.16b, #0", "movi v9.16b, #0", "movi v10.16b, #0", "movi v11.16b, #0",
            "movi v12.16b, #0", "movi v13.16b, #0", "movi v14.16b, #0", "movi v15.16b, #0", "ldr q16, [{p}]", "ldr q17, [{p}]",
            "ldr q24, [{p}]", "ldr q25, [{p}]", "ldr q26, [{p}]", "ldr q27, [{p}]", "ldr q28, [{p}]", "ldr q29, [{p}]",
            "ldr q30, [{p}]", "ldr q31, [{p}]",
            "1:",
            "ldr q20, [{p}]", "ldr q21, [{p}, #16]", "ldr q22, [{p}, #32]", "ldr q23, [{p}, #48]",
            "ldr q24, [{p}, #64]", "ldr q25, [{p}, #80]", "fmla v0.4s, v20.4s, v24.4s", "fmla v1.4s, v21.4s, v25.4s",
            "fmla v2.4s, v22.4s, v24.4s", "fmla v3.4s, v23.4s, v25.4s", "ldr q26, [{p}, #96]", "ldr q27, [{p}, #112]",
            "fmla v4.4s, v20.4s, v26.4s", "fmla v5.4s, v21.4s, v27.4s", "fmla v6.4s, v22.4s, v26.4s", "fmla v7.4s, v23.4s, v27.4s",
            "ldr q28, [{p}, #128]", "ldr q29, [{p}, #144]", "fmla v8.4s, v20.4s, v28.4s", "fmla v9.4s, v21.4s, v29.4s",
            "fmla v10.4s, v22.4s, v28.4s", "fmla v11.4s, v23.4s, v29.4s", "ldr q30, [{p}, #160]", "ldr q31, [{p}, #176]",
            "fmla v12.4s, v20.4s, v30.4s", "fmla v13.4s, v21.4s, v31.4s", "fmla v14.4s, v22.4s, v30.4s", "fmla v15.4s, v23.4s, v31.4s",
            "subs {n}, {n}, #1",
            "b.ne 1b",
            n = inout(reg) iters => _,
            p = in(reg) buf,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _, out("v7") _,
            out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _, out("v13") _, out("v14") _, out("v15") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _, out("v30") _, out("v31") _,
            options(nostack, readonly),
        ),
        5 => asm!(
            "movi v0.16b, #0", "movi v1.16b, #0", "movi v2.16b, #0", "movi v3.16b, #0", "movi v4.16b, #0", "movi v5.16b, #0",
            "movi v6.16b, #0", "movi v7.16b, #0", "movi v8.16b, #0", "movi v9.16b, #0", "movi v10.16b, #0", "movi v11.16b, #0",
            "movi v12.16b, #0", "movi v13.16b, #0", "movi v14.16b, #0", "movi v15.16b, #0", "ldr q16, [{p}]", "ldr q17, [{p}]",
            "ldr q24, [{p}]", "ldr q25, [{p}]", "ldr q26, [{p}]", "ldr q27, [{p}]", "ldr q28, [{p}]", "ldr q29, [{p}]",
            "ldr q30, [{p}]", "ldr q31, [{p}]",
            "1:",
            "ldr q16, [{p}]", "ldr q17, [{p}, #16]", "fcvtl v20.4s, v16.4h", "fcvtl2 v21.4s, v16.8h",
            "fcvtl v22.4s, v17.4h", "fcvtl2 v23.4s, v17.8h", "ldr q24, [{p}, #64]", "fmla v0.4s, v20.4s, v24.s[0]",
            "fmla v1.4s, v21.4s, v24.s[0]", "fmla v2.4s, v22.4s, v24.s[0]", "fmla v3.4s, v23.4s, v24.s[0]", "fmla v4.4s, v20.4s, v24.s[1]",
            "fmla v5.4s, v21.4s, v24.s[1]", "fmla v6.4s, v22.4s, v24.s[1]", "fmla v7.4s, v23.4s, v24.s[1]", "fmla v8.4s, v20.4s, v24.s[2]",
            "fmla v9.4s, v21.4s, v24.s[2]", "fmla v10.4s, v22.4s, v24.s[2]", "fmla v11.4s, v23.4s, v24.s[2]", "fmla v12.4s, v20.4s, v24.s[3]",
            "fmla v13.4s, v21.4s, v24.s[3]", "fmla v14.4s, v22.4s, v24.s[3]", "fmla v15.4s, v23.4s, v24.s[3]",
            "subs {n}, {n}, #1",
            "b.ne 1b",
            n = inout(reg) iters => _,
            p = in(reg) buf,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _, out("v7") _,
            out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _, out("v13") _, out("v14") _, out("v15") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _, out("v30") _, out("v31") _,
            options(nostack, readonly),
        ),
        _ => asm!(
            "movi v0.16b, #0", "movi v1.16b, #0", "movi v2.16b, #0", "movi v3.16b, #0", "movi v4.16b, #0", "movi v5.16b, #0",
            "movi v6.16b, #0", "movi v7.16b, #0", "movi v8.16b, #0", "movi v9.16b, #0", "movi v10.16b, #0", "movi v11.16b, #0",
            "movi v12.16b, #0", "movi v13.16b, #0", "movi v14.16b, #0", "movi v15.16b, #0", "ldr q16, [{p}]", "ldr q17, [{p}]",
            "ldr q24, [{p}]", "ldr q25, [{p}]", "ldr q26, [{p}]", "ldr q27, [{p}]", "ldr q28, [{p}]", "ldr q29, [{p}]",
            "ldr q30, [{p}]", "ldr q31, [{p}]",
            "1:",
            "ldr q20, [{p}]", "ldr q21, [{p}, #16]", "ldr q22, [{p}, #32]", "ldr q23, [{p}, #48]",
            "ldr q24, [{p}, #64]", "fmla v0.4s, v20.4s, v24.s[0]", "fmla v1.4s, v21.4s, v24.s[0]", "fmla v2.4s, v22.4s, v24.s[0]",
            "fmla v3.4s, v23.4s, v24.s[0]", "fmla v4.4s, v20.4s, v24.s[1]", "fmla v5.4s, v21.4s, v24.s[1]", "fmla v6.4s, v22.4s, v24.s[1]",
            "fmla v7.4s, v23.4s, v24.s[1]", "fmla v8.4s, v20.4s, v24.s[2]", "fmla v9.4s, v21.4s, v24.s[2]", "fmla v10.4s, v22.4s, v24.s[2]",
            "fmla v11.4s, v23.4s, v24.s[2]", "fmla v12.4s, v20.4s, v24.s[3]", "fmla v13.4s, v21.4s, v24.s[3]", "fmla v14.4s, v22.4s, v24.s[3]",
            "fmla v15.4s, v23.4s, v24.s[3]",
            "subs {n}, {n}, #1",
            "b.ne 1b",
            n = inout(reg) iters => _,
            p = in(reg) buf,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _, out("v7") _,
            out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _, out("v13") _, out("v14") _, out("v15") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _, out("v30") _, out("v31") _,
            options(nostack, readonly),
        ),
    }
}


/// Owned inputs of one synthetic prefill run (timing only): the real model's per-rank shape
/// (6 q heads / 2 kv heads of 128, n_rel 16, extent 1024) or the packed variant (3 q heads on
/// 1 kv head, so one head's K/V rows are contiguous instead of every other 256 bytes).
#[cfg(target_arch = "aarch64")]
struct BenchRun {
    q: Vec<f32>,
    rr: Vec<f32>,
    sink: Vec<f32>,
    rel_bias: Vec<f32>,
    k: Vec<u16>,
    v: Vec<u16>,
    kn: Vec<u16>,
    vn: Vec<u16>,
    ring: bool,
    cap: usize,
    hl: usize,
    kvl: usize,
    pos0: usize,
    n: usize,
}

#[cfg(target_arch = "aarch64")]
impl BenchRun {
    fn new(ring: bool, packed: bool, pos0: usize, n: usize, seed: u64) -> BenchRun {
        let (hl, kvl, hd, nr, ext) = if packed { (3, 1, 128, 16, 1024) } else { (6, 2, 128, 16, 1024) };
        let mut st = seed | 1;
        let mut r = move || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            (st % 20001) as f32 / 10000.0 - 1.0
        };
        let cap = if ring { 1024 } else { pos0 };
        let kvc = kvl * hd;
        let mut f16v = |len: usize, m: f32| -> Vec<u16> { (0..len).map(|_| half::f16::from_f32(r() * m).to_bits()).collect() };
        let k = f16v(cap.max(1) * kvc, 1.0);
        let v = f16v(cap.max(1) * kvc, 1.0);
        let kn = f16v(n * kvc, 1.0);
        let vn = f16v(n * kvc, 1.0);
        let q = (0..n * hl * hd).map(|_| half::f16::from_f32(r()).to_f32()).collect();
        let rr = (0..n * hl * nr).map(|_| r()).collect();
        let sink = (0..n * hl).map(|_| r()).collect();
        let rel_bias = (0..ext * nr).map(|_| r() * 0.5).collect();
        BenchRun { q, rr, sink, rel_bias, k, v, kn, vn, ring, cap, hl, kvl, pos0, n }
    }

    fn args(&self) -> RunArgs<'_> {
        RunArgs {
            q: &self.q,
            rr: &self.rr,
            sink: &self.sink,
            rel_bias: &self.rel_bias,
            extent: 1024,
            n_rel: 16,
            k: &self.k,
            v: &self.v,
            kn: &self.kn,
            vn: &self.vn,
            ring: self.ring,
            cap: self.cap,
            window: 1024,
            hl: self.hl,
            kvl: self.kvl,
            hd: 128,
            rank: 0,
            gqa: self.hl / self.kvl,
            pos0: self.pos0,
            n: self.n,
            scale: 0.088,
        }
    }

    /// (query, local head, key) pairs of the run: what attend reads.
    fn pairs(&self) -> usize {
        let a = self.args();
        (0..a.n).map(|t| a.pos0 + t + 1 - a.lo(t)).sum::<usize>() * a.hl
    }
}

/// `quill bench --kern --attn [--ctx 8192,16384] [--reps 3] [--par 1,3] [--kb 0,32] [--steps]
/// [--probes]`: the prefill attention kernel at the real per-rank shape, one 128-query run (one
/// merge tile) at each context, full attention and SWA, plus the full-attention run with packed
/// K/V rows, for the reference schedule (kb 0) and `run_item_blk` with kb keys per sub-block.
/// Per step set it prints thread-time per (query, head, key) pair; the increments between the
/// cumulative sets are the cost of QK, bias (+ logit + masked max), softmax, PV (+ partial
/// stores) and the merge (all sets for kb 0, and for every kb with --steps). --probes adds A76
/// issue probes and the register-block kernels alone.
#[cfg(target_arch = "aarch64")]
pub fn bench_attn(ctxs: &[usize], reps: usize, pars: &[usize], kbs: &[usize], steps: bool, probes: bool) -> String {
    use std::fmt::Write;
    let mut o = String::new();
    let sets: [(&str, u32); 7] = [
        ("gather only", 0),
        ("+QK", ST_QK),
        ("+bias/max", ST_QK | ST_BIAS),
        ("+softmax", ST_QK | ST_BIAS | ST_SOFT),
        ("+PV", ST_QK | ST_BIAS | ST_SOFT | ST_PV),
        ("+merge (= attend_run)", ST_ALL),
        ("PV only", ST_PV),
    ];
    fn time<const S: u32>(a: &RunArgs, pool: &Pool, reps: usize, kb: usize) -> f64 {
        std::hint::black_box(attend_run_steps::<S>(a, pool, kb));
        let mut best = f64::INFINITY;
        for _ in 0..reps.max(1) {
            let t0 = std::time::Instant::now();
            std::hint::black_box(attend_run_steps::<S>(a, pool, kb));
            best = best.min(t0.elapsed().as_secs_f64());
        }
        best
    }
    let run_set = |s: u32, a: &RunArgs, pool: &Pool, kb: usize| -> f64 {
        match s {
            0 => time::<0>(a, pool, reps, kb),
            ST_QK => time::<ST_QK>(a, pool, reps, kb),
            3 => time::<3>(a, pool, reps, kb),
            7 => time::<7>(a, pool, reps, kb),
            15 => time::<15>(a, pool, reps, kb),
            ST_ALL => time::<ST_ALL>(a, pool, reps, kb),
            ST_PV => time::<ST_PV>(a, pool, reps, kb),
            _ => unreachable!(),
        }
    };
    let _ = writeln!(o, "attn bench: best of {reps} calls; cycles = thread-ns x 3.0 GHz per (query, head, key) pair; vmath {}", crate::vmath::on());
    // 1. issue probes (registers / one L1 line)
    let buf = vec![0.5f32; 64];
    let probes_kinds: &[u32] = if probes { &[0, 1, 2, 3, 4, 5, 6] } else { &[] };
    let it = 4_000_000usize;
    for (kind, name) in [
        (0u32, "16 fmla"),
        (1, "16 fcvtl"),
        (2, "16 fmla + 4 fcvtl"),
        (3, "qk4x2 step f16: 2+8 ld, 4 fcvtl, 16 fmla"),
        (4, "qk step f32: 4+8 ld, 16 fmla"),
        (5, "pv4x16 step f16: 2+1 ld, 4 fcvtl, 16 fmla.s"),
        (6, "pv step f32: 4+1 ld, 16 fmla.s"),
    ] {
        if !probes_kinds.contains(&kind) {
            continue;
        }
        unsafe { pipe_probe(kind, 10_000, buf.as_ptr()) };
        let t0 = std::time::Instant::now();
        unsafe { pipe_probe(kind, it, buf.as_ptr()) };
        let cyc = t0.elapsed().as_secs_f64() * 3e9 / it as f64;
        let _ = writeln!(o, "probe {name:>44}: {cyc:6.2} cycles/iter");
    }
    // 2. the register-block kernels alone, K/V of `nk` keys in L1/L2 (contiguous rows)
    if probes {
        let hd = 128usize;
        let mut st = 77u64;
        let mut r = move || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            (st % 20001) as f32 / 10000.0 - 1.0
        };
        let q: Vec<f32> = (0..RB * hd).map(|_| half::f16::from_f32(r()).to_f32()).collect();
        let qp: [*const f32; RB] = std::array::from_fn(|i| unsafe { q.as_ptr().add(i * hd) });
        for nk in [32usize, 128] {
            let k16: Vec<u16> = (0..nk * hd).map(|_| half::f16::from_f32(r()).to_bits()).collect();
            let k32: Vec<f32> = k16.iter().map(|&b| half::f16::from_bits(b).to_f32()).collect();
            let kp: Vec<*const u16> = (0..nk).map(|j| unsafe { k16.as_ptr().add(j * hd) }).collect();
            let e: Vec<f32> = (0..nk * RB).map(|_| r().abs() * 0.01).collect();
            let mut lg = vec![0f32; nk * RB];
            let mut po = vec![0f32; RB * hd];
            let mut acc = vec![0f32; RB * hd];
            let dst: [*mut f32; RB] = std::array::from_fn(|i| unsafe { po.as_mut_ptr().add(i * hd) });
            let reps = (4_000_000 / nk).max(1);
            let pairs = (reps * nk * RB) as f64;
            let mut t = |name: &str, f: &mut dyn FnMut()| {
                f();
                let t0 = std::time::Instant::now();
                for _ in 0..reps {
                    f();
                }
                let cyc = t0.elapsed().as_secs_f64() * 3e9 / pairs;
                let _ = writeln!(o, "kernel {name:>28} {nk:>3} keys: {cyc:6.2} cycles/pair");
            };
            t("qk4x2 (f16 K)", &mut || unsafe {
                for j in (0..nk).step_by(2) {
                    qk4x2(&qp, kp[j], kp[j + 1], hd, lg.as_mut_ptr().add(j * RB));
                }
                std::hint::black_box(&lg);
            });
            t("qk4x2_f32 (f32 K)", &mut || unsafe {
                for j in (0..nk).step_by(2) {
                    qk4x2_f32(&qp, k32.as_ptr().add(j * hd), k32.as_ptr().add((j + 1) * hd), hd, lg.as_mut_ptr().add(j * RB));
                }
                std::hint::black_box(&lg);
            });
            t("pv4x16 (f16 V)", &mut || unsafe {
                for d in (0..hd).step_by(16) {
                    pv4x16(e.as_ptr(), kp.as_ptr(), nk, d, &dst);
                }
                std::hint::black_box(&po);
            });
            t("pv4x16_f32 (f32 V, acc)", &mut || unsafe {
                for d in (0..hd).step_by(16) {
                    let rows: [*mut f32; RB] = std::array::from_fn(|i| acc.as_mut_ptr().add(i * hd + d));
                    pv4x16_f32(e.as_ptr(), k32.as_ptr().add(d), hd, nk, &rows, false);
                }
                std::hint::black_box(&acc);
            });
            // the n_rel = 16 bias + logit + masked max of one block's nk keys, table stride
            // 1024 (as attend_run lays it out) or padded; two kernels
            for (pad, kname) in [(0usize, "s1024"), (16, "s1040")] {
                let stride = 1024 + pad;
                let tab: Vec<f32> = (0..16 * stride).map(|_| r() * 0.1).collect();
                let rrt: Vec<f32> = (0..16 * RB).map(|_| r()).collect();
                let lg0: Vec<f32> = (0..nk * RB).map(|_| r()).collect();
                let mut lgb = lg0.clone();
                let col0 = unsafe { tab.as_ptr().add(900) };
                let (sk4, sc4) = unsafe { (std::arch::aarch64::vdupq_n_f32(0.3), std::arch::aarch64::vdupq_n_f32(0.088)) };
                let js = unsafe { std::arch::aarch64::vdupq_n_u32(0) };
                let je = unsafe { std::arch::aarch64::vdupq_n_u32(nk as u32 - 1) };
                let mx = unsafe { std::arch::aarch64::vdupq_n_f32(f32::NEG_INFINITY) };
                t(&format!("logits16 {kname}"), &mut || unsafe {
                    lgb.copy_from_slice(&lg0);
                    let v = logits16::<true>(lgb.as_mut_ptr(), nk.min(800), 0, col0, stride, rrt.as_ptr(), -0.0, sk4, sc4, js, je, mx);
                    std::hint::black_box((v, &lgb));
                });
            }
            let mut wbuf = vec![0f32; nk * hd];
            t("widen K rows f16 -> f32", &mut || unsafe {
                widen_rows(kp.as_ptr(), nk, hd, wbuf.as_mut_ptr());
                std::hint::black_box(&wbuf);
            });
        }
    }
    // 3. whole 128-query runs (one merge tile): the reference schedule (kb 0) and run_item_blk
    for &ctx in ctxs {
        for &(name, ring, packed) in &[("full", false, false), ("swa", true, false), ("full packed", false, true)] {
            let b = BenchRun::new(ring, packed, ctx.max(1024), 128, 0x9E37_79B9 ^ ctx as u64);
            let a = b.args();
            let pairs = b.pairs() as f64;
            for &np in pars {
                let pool = Pool::new(np, None);
                for &kb in kbs {
                    let mut prev = 0f64;
                    let kname = if kb == 0 { "reference".to_string() } else { format!("blk kb {kb}") };
                    let _ = writeln!(o, "attn ctx {ctx} {name} threads {np} {kname}: {:.2} M pairs per run", pairs / 1e6);
                    let all = steps || kb == 0;
                    for &(sn, s) in &sets {
                        if !all && s != ST_ALL {
                            continue;
                        }
                        let dt = run_set(s, &a, &pool, kb);
                        let cyc = dt * 1e9 * np as f64 * 3.0 / pairs;
                        let inc = if s == ST_PV || !all { String::new() } else { format!(" (step {:+.1})", cyc - prev) };
                        let _ = writeln!(o, "  {sn:>22}: {:8.2} ms/run {:6.2} ns/pair wall {:6.1} cycles/pair{inc}", dt * 1e3, dt * 1e9 / pairs, cyc);
                        if s != ST_PV {
                            prev = cyc;
                        }
                    }
                }
            }
        }
    }
    o
}

// ---------------------------------------------------------------------------------------------
// Decode and short runs: 1 .. 3 tokens per sequence, any number of sequences in one call.
//
// `attend` handles one query and walks each key chunk once per local q head: it converts every
// K/V element from f16 again for each of the q heads that share a kv head (3 for Inkling), and
// stores and reloads the o accumulator for every key (~390 A76 cycles per (head, key) pair).
// `attend_short` returns the same per-query values (bit for bit) with a different schedule:
//
// * work item = (run, chunk index c, local kv head g), taken from an atomic counter in that
//   order with g fastest, so the threads stream the same cache slots (both kv heads of a slot
//   are adjacent) at the same time. The item's key rows are gathered once;
// * register block = the q heads of g for ONE token of the run (R = 3 rows for Inkling). Every
//   row of a block has the same chunk [p0 + c*CK, ...) and the same key distances, so there is
//   no masking. QK: `qk_rows::<R>` computes R rows x 2 keys per pass with `neon_dot_f16`'s exact
//   per-pair arithmetic (two 4-lane FMA accumulators over the head dim, then vaddvq(lo + hi)).
//   PV: `pv_rows::<R>` keeps R rows x 16 output lanes in registers across the whole chunk and
//   applies `o + v * e` (fused, lane-indexed) in key order from +0, exactly `neon_axpy_f16` per
//   element. Each K/V row is loaded and widened once per token instead of once per head;
// * the relative-position bias at one key is one vector over the rows: per n_rel term the
//   table value at that distance times the rows' rr (a plain multiply, as the scalar
//   `x * y`), added in the scalar order from the start value of `.sum::<f32>()`, then `- sink`;
//   keys at distance >= extent take `-sink`. logit = dot * scale + bias (multiply, then add);
// * per (query, head, chunk) the max (exact in any order), exp(l - max) through the same libm
//   `expf` per pair, the sum in key order from +0, then attend's merge in chunk order with the
//   zero sink logit.
// Thread count and item order do not matter: each (query, head, chunk) partial is computed by
// one thread with fixed arithmetic, and the merge reads the partials in chunk order.
//
// Several runs (batched decode: one per sequence) share one pool dispatch. The merge runs in the
// same dispatch once every item is done, so a call costs one fork/join.
//
// On the Pi 5 this is DRAM-bound: a layer's KV cache is cold every token (all 48 passes stream
// through between tokens) and an item needs 64 KB of K/V for ~8 us of arithmetic, so one A76
// core reaches ~3 GB/s of K/V and three reach ~7-8 GB/s, close to what the board delivers. The
// caller adds a third pool thread for calls with >= 2048 keys (see attention.rs).
// ---------------------------------------------------------------------------------------------

/// Per-run bookkeeping of one [`attend_short`] call.
struct ShortRun {
    /// chunks of the run's last token (the most of any token of the run)
    nchmax: usize,
    /// first global work item of the run
    item0: usize,
    /// first partial entry of the run: entry = part0 + (t * hl + h) * nchmax + c
    part0: usize,
    /// first output float of the run in the returned buffer
    out0: usize,
    /// first merge row (t * hl + h) of the run, counted over all runs
    row0: usize,
}

struct ShortCtx<'a, 'b> {
    runs: &'a [RunArgs<'b>],
    info: &'a [ShortRun],
    ck: usize,
    heads: &'a [Vec<usize>],
    init: f32,
    pm: RawF,
    pz: RawF,
    po: RawF,
}

thread_local! {
    /// Partials of one [`attend_short`] call (max, sum, then hd outputs per (query, head,
    /// chunk)), kept per calling thread so decode does not re-allocate them every layer pass.
    static SHORT_PARTS: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Attention for short runs of queries (decode: one token per run), possibly of different
/// sequences. Returns, run after run, n x hl x hd per run: per query the bits [`attend`] gives
/// after the query's K/V is written. As for [`attend_run`], each run's own K/V come from
/// `kn`/`vn` and the caller writes them into the cache afterwards. Any run length is correct;
/// the kernel is built for 1 .. 3 tokens (longer runs are faster through [`attend_run`]).
/// All runs must share hl, kvl, hd, rank and gqa. Requires [`run_supported`].
pub fn attend_short(runs: &[RunArgs], pool: &Pool) -> Vec<f32> {
    let total: usize = runs.iter().map(|a| a.n * a.hl * a.hd).sum();
    let mut out = vec![0f32; total];
    if total == 0 {
        return out;
    }
    let a0 = &runs[0];
    for a in runs {
        assert!(run_supported(a.hd), "attend_short: unsupported head size {} on this target", a.hd);
        assert!(
            (a.hl, a.kvl, a.hd, a.rank, a.gqa) == (a0.hl, a0.kvl, a0.hd, a0.rank, a0.gqa),
            "attend_short: runs disagree on the head layout"
        );
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        short_all(runs, pool, &mut out);
    }
    #[cfg(not(target_arch = "aarch64"))]
    let _ = (pool, &mut out);
    out
}

#[cfg(target_arch = "aarch64")]
unsafe fn short_all(runs: &[RunArgs], pool: &Pool, out: &mut [f32]) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let ck = chunk_size();
    let a0 = &runs[0];
    let (hl, hd, kvl) = (a0.hl, a0.hd, a0.kvl);
    let heads: Vec<Vec<usize>> = (0..kvl).map(|g| (0..hl).filter(|&h| a0.kvh(h) == g).collect()).collect();
    // Start value of f32 `Sum` (Rust moved it from 0.0 to -0.0): the bias sum must begin there.
    let init: f32 = std::iter::empty::<f32>().sum();
    let mut info = Vec::with_capacity(runs.len());
    let (mut items, mut parts, mut outs, mut rows) = (0usize, 0usize, 0usize, 0usize);
    for a in runs {
        let nchmax = if a.n == 0 { 0 } else { a.nch(a.n - 1, ck) };
        info.push(ShortRun { nchmax, item0: items, part0: parts, out0: outs, row0: rows });
        items += nchmax * kvl;
        parts += a.n * hl * nchmax;
        outs += a.n * hl * hd;
        rows += a.n * hl;
    }
    let (nitems, nparts, nrows) = (items, parts, rows);
    SHORT_PARTS.with(|cell| {
        let mut buf = cell.borrow_mut();
        let need = nparts * (hd + 2);
        if buf.len() < need {
            buf.resize(need, 0.0);
        }
        let pm = buf.as_mut_ptr();
        let pz = pm.add(nparts);
        let po = pz.add(nparts);
        let x = ShortCtx { runs, info: &info, ck, heads: &heads, init, pm: RawF(pm), pz: RawF(pz), po: RawF(po) };
        let x = &x;
        let next = AtomicUsize::new(0);
        let done = AtomicUsize::new(0);
        let next_row = AtomicUsize::new(0);
        let outp = RawF(out.as_mut_ptr());
        let nr_max = runs.iter().map(|a| a.n_rel).max().unwrap_or(0);
        let job = |_t: usize| {
            let mut sc = ShortScratch {
                lg: vec![0f32; 4 * (ck + 1)],
                kp: Vec::with_capacity(ck + 8),
                vp: Vec::with_capacity(ck + 8),
                rrt: vec![0f32; 4 * nr_max],
            };
            // Items (and merge rows) come in increasing order on each thread: the run cursor
            // only moves forward.
            let mut r = 0;
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= nitems {
                    break;
                }
                while i >= x.info[r].item0 + x.info[r].nchmax * kvl {
                    r += 1;
                }
                let li = i - x.info[r].item0;
                short_item(x, r, li / kvl, li % kvl, &mut sc);
                // Release: this item's partials are visible to whoever sees the count.
                done.fetch_add(1, Ordering::Release);
            }
            // The merge needs every chunk of a row: wait until all items are written.
            while done.load(Ordering::Acquire) < nitems {
                std::hint::spin_loop();
            }
            let mut r = 0;
            loop {
                let row = next_row.fetch_add(1, Ordering::Relaxed);
                if row >= nrows {
                    break;
                }
                while row >= x.info[r].row0 + x.runs[r].n * hl {
                    r += 1;
                }
                short_merge_row(x, r, row - x.info[r].row0, outp);
            }
        };
        if nitems <= 1 || pool.threads() == 1 {
            job(0);
        } else {
            pool.run(job);
        }
    });
}

struct ShortScratch {
    /// [key][4] logits, then weights, of one register block
    lg: Vec<f32>,
    /// K / V row pointers of the item's key union
    kp: Vec<*const u16>,
    vp: Vec<*const u16>,
    /// [n_rel][4] rr of one register block (n_rel != 16)
    rrt: Vec<f32>,
}

/// K/V row pointers of key positions [us, ue) of kv head g: cache slots below pos0 (the ring
/// slot advanced without a division per key), the run's own rows from kn/vn.
#[cfg(target_arch = "aarch64")]
unsafe fn short_gather(a: &RunArgs, g: usize, us: usize, ue: usize, kp: &mut Vec<*const u16>, vp: &mut Vec<*const u16>) {
    let (kvl, hd) = (a.kvl, a.hd);
    let cend = ue.min(a.pos0);
    if us < cend {
        let mut sl = if a.ring { us % a.cap } else { us };
        for _ in us..cend {
            debug_assert!(sl < a.cap || !a.ring);
            let off = (sl * kvl + g) * hd;
            debug_assert!(off + hd <= a.k.len());
            kp.push(a.k.as_ptr().add(off));
            vp.push(a.v.as_ptr().add(off));
            sl += 1;
            if a.ring && sl == a.cap {
                sl = 0;
            }
        }
    }
    for p in us.max(a.pos0)..ue {
        let off = ((p - a.pos0) * kvl + g) * hd;
        kp.push(a.kn.as_ptr().add(off));
        vp.push(a.vn.as_ptr().add(off));
    }
}

/// One work item: run r, chunk index c, kv head g.
#[cfg(target_arch = "aarch64")]
unsafe fn short_item(x: &ShortCtx, r: usize, c: usize, g: usize, sc: &mut ShortScratch) {
    let a = &x.runs[r];
    let ck = x.ck;
    let n = a.n;
    // Tokens that have a chunk c form a suffix of the run (nch is nondecreasing).
    let mut tv = 0;
    while tv < n && c >= a.nch(tv, ck) {
        tv += 1;
    }
    if tv == n {
        return;
    }
    let us = a.chunk(tv, c, ck).0;
    let ue = a.chunk(n - 1, c, ck).1;
    sc.kp.clear();
    sc.vp.clear();
    short_gather(a, g, us, ue, &mut sc.kp, &mut sc.vp);
    let hs = &x.heads[g];
    for t in tv..n {
        let (s, e) = a.chunk(t, c, ck);
        let mut h0 = 0;
        while h0 < hs.len() {
            let h1 = (h0 + 4).min(hs.len());
            let b = &hs[h0..h1];
            match b.len() {
                1 => short_block::<1>(x, r, t, b, c, s, e - s, s - us, sc),
                2 => short_block::<2>(x, r, t, b, c, s, e - s, s - us, sc),
                3 => short_block::<3>(x, r, t, b, c, s, e - s, s - us, sc),
                _ => short_block::<4>(x, r, t, b, c, s, e - s, s - us, sc),
            }
            h0 = h1;
        }
    }
}

/// Register block: heads `hs` (R of them, one kv head) of token t of run r over the keys
/// [s, s + len) of its chunk c; `off` is s's index in the item's row-pointer union.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,fp16")]
#[allow(clippy::too_many_arguments)]
unsafe fn short_block<const R: usize>(x: &ShortCtx, r: usize, t: usize, hs: &[usize], c: usize, s: usize, len: usize, off: usize, sc: &mut ShortScratch) {
    use std::arch::aarch64::*;
    let a = &x.runs[r];
    let (hl, hd, nr, ext) = (a.hl, a.hd, a.n_rel, a.extent);
    let kp = sc.kp.as_ptr().add(off);
    let vp = sc.vp.as_ptr().add(off);
    let lg = sc.lg.as_mut_ptr();
    let qp: [*const f32; R] = std::array::from_fn(|i| a.q.as_ptr().add((t * hl + hs[i]) * hd));
    // 1. dot products, [key][4] (lanes >= R are 0)
    let mut j = 0;
    while j + 1 < len {
        qk_rows::<R>(&qp, *kp.add(j), *kp.add(j + 1), hd, lg.add(j * 4));
        j += 2;
    }
    if j < len {
        let mut tmp = [0f32; 8];
        qk_rows::<R>(&qp, *kp.add(j), *kp.add(j), hd, tmp.as_mut_ptr());
        std::ptr::copy_nonoverlapping(tmp.as_ptr(), lg.add(j * 4), 4);
    }
    // 2. logit = dot * scale + bias. Every row sits at position pos; key s + j is at distance
    // pos - s - j, which falls with j, so the keys at distance >= extent come first.
    let pos = a.pos0 + t;
    let mut sk = [0f32; 4];
    for i in 0..R {
        sk[i] = a.sink[t * hl + hs[i]];
    }
    let sk4 = vld1q_f32(sk.as_ptr());
    let nsk4 = vnegq_f32(sk4);
    let scale4 = vdupq_n_f32(a.scale);
    let mut mx4 = vdupq_n_f32(f32::NEG_INFINITY);
    let jn = if pos + 1 > ext { (pos + 1 - ext).saturating_sub(s).min(len) } else { 0 };
    for j in 0..jn {
        let p = lg.add(j * 4);
        let l4 = vaddq_f32(vmulq_f32(vld1q_f32(p), scale4), nsk4);
        vst1q_f32(p, l4);
        mx4 = vmaxq_f32(mx4, l4);
    }
    if jn < len {
        let rrp: [*const f32; R] = std::array::from_fn(|i| a.rr.as_ptr().add((t * hl + hs[i]) * nr));
        let init4 = vdupq_n_f32(x.init);
        if nr == 16 {
            // rows' rr as 16 vectors [term][row], held in registers
            let rv: [float32x4_t; 16] = std::array::from_fn(|q| {
                let mut v = [0f32; 4];
                for i in 0..R {
                    v[i] = *rrp[i].add(q);
                }
                vld1q_f32(v.as_ptr())
            });
            for j in jn..len {
                let b = a.rel_bias.as_ptr().add((pos - s - j) * 16);
                let (b0, b1, b2, b3) = (vld1q_f32(b), vld1q_f32(b.add(4)), vld1q_f32(b.add(8)), vld1q_f32(b.add(12)));
                // table[d][q] * rr[q], added in q order (the scalar `.sum()`)
                let mut s4 = init4;
                s4 = vaddq_f32(s4, vmulq_laneq_f32::<0>(rv[0], b0));
                s4 = vaddq_f32(s4, vmulq_laneq_f32::<1>(rv[1], b0));
                s4 = vaddq_f32(s4, vmulq_laneq_f32::<2>(rv[2], b0));
                s4 = vaddq_f32(s4, vmulq_laneq_f32::<3>(rv[3], b0));
                s4 = vaddq_f32(s4, vmulq_laneq_f32::<0>(rv[4], b1));
                s4 = vaddq_f32(s4, vmulq_laneq_f32::<1>(rv[5], b1));
                s4 = vaddq_f32(s4, vmulq_laneq_f32::<2>(rv[6], b1));
                s4 = vaddq_f32(s4, vmulq_laneq_f32::<3>(rv[7], b1));
                s4 = vaddq_f32(s4, vmulq_laneq_f32::<0>(rv[8], b2));
                s4 = vaddq_f32(s4, vmulq_laneq_f32::<1>(rv[9], b2));
                s4 = vaddq_f32(s4, vmulq_laneq_f32::<2>(rv[10], b2));
                s4 = vaddq_f32(s4, vmulq_laneq_f32::<3>(rv[11], b2));
                s4 = vaddq_f32(s4, vmulq_laneq_f32::<0>(rv[12], b3));
                s4 = vaddq_f32(s4, vmulq_laneq_f32::<1>(rv[13], b3));
                s4 = vaddq_f32(s4, vmulq_laneq_f32::<2>(rv[14], b3));
                s4 = vaddq_f32(s4, vmulq_laneq_f32::<3>(rv[15], b3));
                let p = lg.add(j * 4);
                let l4 = vaddq_f32(vmulq_f32(vld1q_f32(p), scale4), vsubq_f32(s4, sk4));
                vst1q_f32(p, l4);
                mx4 = vmaxq_f32(mx4, l4);
            }
        } else {
            let rrt = sc.rrt.as_mut_ptr();
            for q in 0..nr {
                for i in 0..4 {
                    *rrt.add(q * 4 + i) = if i < R { *rrp[i].add(q) } else { 0.0 };
                }
            }
            for j in jn..len {
                let b = a.rel_bias.as_ptr().add((pos - s - j) * nr);
                let mut s4 = init4;
                for q in 0..nr {
                    s4 = vaddq_f32(s4, vmulq_f32(vdupq_n_f32(*b.add(q)), vld1q_f32(rrt.add(q * 4))));
                }
                let p = lg.add(j * 4);
                let l4 = vaddq_f32(vmulq_f32(vld1q_f32(p), scale4), vsubq_f32(s4, sk4));
                vst1q_f32(p, l4);
                mx4 = vmaxq_f32(mx4, l4);
            }
        }
    }
    // 3. per row: weights exp(l - chunk max), summed in key order (attend's `chunk`)
    let mxs: [f32; 4] = std::mem::transmute(mx4);
    let mut zs = [0f32; R];
    if crate::vmath::on() {
        // every key is in the chunk of rows < R; lanes >= R (unused by pv_rows) get weight 0
        let je4: [u32; 4] = std::array::from_fn(|i| if i < R { len as u32 } else { 0 });
        let z4: [f32; 4] = std::mem::transmute(weights4(lg, len, mx4, vdupq_n_u32(0), vld1q_u32(je4.as_ptr())));
        zs.copy_from_slice(&z4[..R]);
    } else {
        for i in 0..R {
            let mx = mxs[i];
            let mut z = 0f32;
            for j in 0..len {
                let p = lg.add(j * 4 + i);
                let w = (*p - mx).exp();
                z += w;
                *p = w;
            }
            zs[i] = z;
        }
    }
    // 4. PV into this (query, head, chunk)'s partial
    let inf = &x.info[r];
    let mut dst = [std::ptr::null_mut::<f32>(); R];
    for i in 0..R {
        let e = inf.part0 + (t * hl + hs[i]) * inf.nchmax + c;
        *x.pm.at(e) = mxs[i];
        *x.pz.at(e) = zs[i];
        dst[i] = x.po.at(e * hd);
    }
    let mut d = 0;
    while d < hd {
        pv_rows::<R>(lg, vp, len, d, &dst);
        d += 16;
    }
}

/// attend's merge for row (t * hl + h) of run r: max over the chunk maxima and the zero sink
/// logit, then the sums and outputs rescaled and added in chunk order, then 1/z.
#[cfg(target_arch = "aarch64")]
unsafe fn short_merge_row(x: &ShortCtx, r: usize, lrow: usize, out: RawF) {
    let a = &x.runs[r];
    let inf = &x.info[r];
    let hd = a.hd;
    let nch = a.nch(lrow / a.hl, x.ck);
    let base = inf.part0 + lrow * inf.nchmax;
    let pm = x.pm.at(base);
    let pz = x.pz.at(base);
    let mut m = 0f32; // sink logit
    for c in 0..nch {
        m = m.max(*pm.add(c));
    }
    let mut z = (0.0 - m).exp();
    let oh = std::slice::from_raw_parts_mut(out.at(inf.out0 + lrow * hd), hd);
    for c in 0..nch {
        let w = (*pm.add(c) - m).exp();
        z += *pz.add(c) * w;
        let po = std::slice::from_raw_parts(x.po.at((base + c) * hd), hd);
        for i in 0..hd {
            oh[i] += po[i] * w;
        }
    }
    let iz = 1.0 / z;
    for v in oh.iter_mut() {
        *v *= iz;
    }
}

/// `a + b * w[lane]` (fused); `lane` is a constant after inlining into the unrolled row loops.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn fma_lane(a: std::arch::aarch64::float32x4_t, b: std::arch::aarch64::float32x4_t, w: std::arch::aarch64::float32x4_t, lane: usize) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    match lane {
        0 => vfmaq_laneq_f32::<0>(a, b, w),
        1 => vfmaq_laneq_f32::<1>(a, b, w),
        2 => vfmaq_laneq_f32::<2>(a, b, w),
        _ => vfmaq_laneq_f32::<3>(a, b, w),
    }
}

/// Dot products of R query rows with 2 f16 keys: out[key * 4 + row], rows R .. 4 set to 0.
/// Per pair this is `neon_dot_f16` exactly (hd % 8 == 0): lo/hi 4-lane FMA accumulators over
/// the head dim, then vaddvq(lo + hi).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,fp16")]
unsafe fn qk_rows<const R: usize>(q: &[*const f32; R], k0: *const u16, k1: *const u16, hd: usize, out: *mut f32) {
    use std::arch::aarch64::*;
    let z = vdupq_n_f32(0.0);
    // per row: [key 0 lo, key 0 hi, key 1 lo, key 1 hi]
    let mut acc = [[z; 4]; R];
    let mut i = 0;
    while i < hd {
        let h0 = vld1q_u16(k0.add(i));
        let h1 = vld1q_u16(k1.add(i));
        let l0 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h0)));
        let u0 = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(h0)));
        let l1 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h1)));
        let u1 = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(h1)));
        for (row, ac) in acc.iter_mut().enumerate() {
            let ql = vld1q_f32(q[row].add(i));
            let qh = vld1q_f32(q[row].add(i + 4));
            ac[0] = vfmaq_f32(ac[0], l0, ql);
            ac[1] = vfmaq_f32(ac[1], u0, qh);
            ac[2] = vfmaq_f32(ac[2], l1, ql);
            ac[3] = vfmaq_f32(ac[3], u1, qh);
        }
        i += 8;
    }
    for row in 0..4 {
        if row < R {
            *out.add(row) = vaddvq_f32(vaddq_f32(acc[row][0], acc[row][1]));
            *out.add(4 + row) = vaddvq_f32(vaddq_f32(acc[row][2], acc[row][3]));
        } else {
            *out.add(row) = 0.0;
            *out.add(4 + row) = 0.0;
        }
    }
}

/// o[row][d .. d+16] = sum over keys j (in order) of e[j][row] * v_j[d .. d+16] for R rows, each
/// step the fused `o + v * e` of `neon_axpy_f16`, starting from +0.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,fp16")]
unsafe fn pv_rows<const R: usize>(e: *const f32, vp: *const *const u16, len: usize, d: usize, out: &[*mut f32; R]) {
    use std::arch::aarch64::*;
    let z = vdupq_n_f32(0.0);
    let mut acc = [[z; 4]; R];
    for j in 0..len {
        let p = (*vp.add(j)).add(d);
        let h0 = vld1q_u16(p);
        let h1 = vld1q_u16(p.add(8));
        let v0 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h0)));
        let v1 = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(h0)));
        let v2 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h1)));
        let v3 = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(h1)));
        let w = vld1q_f32(e.add(j * 4));
        for (row, ac) in acc.iter_mut().enumerate() {
            ac[0] = fma_lane(ac[0], v0, w, row);
            ac[1] = fma_lane(ac[1], v1, w, row);
            ac[2] = fma_lane(ac[2], v2, w, row);
            ac[3] = fma_lane(ac[3], v3, w, row);
        }
    }
    for (row, ac) in acc.iter().enumerate() {
        let o = out[row].add(d);
        vst1q_f32(o, ac[0]);
        vst1q_f32(o.add(4), ac[1]);
        vst1q_f32(o.add(8), ac[2]);
        vst1q_f32(o.add(12), ac[3]);
    }
}

#[derive(Clone, Copy)]
struct SendPtrParts(*mut Option<Part>);
unsafe impl Send for SendPtrParts {}
unsafe impl Sync for SendPtrParts {}
impl SendPtrParts {
    #[inline]
    fn get(self) -> *mut Option<Part> {
        self.0
    }
}

#[allow(dead_code)]
fn _unused(_: SendPtr) {}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive(a: &AttnArgs) -> Vec<f32> {
        let (hl, hd, nr) = (a.hl, a.hd, a.n_rel);
        let nk = a.pos + 1 - a.p0;
        let mut out = vec![0f32; hl * hd];
        for h in 0..hl {
            let kvh = (a.rank * hl + h) / a.gqa - a.rank * a.kvl;
            let mut lg = vec![0f32; nk];
            for j in 0..nk {
                let p = a.p0 + j;
                let sl = if a.ring { p % a.cap } else { p };
                let mut dot = 0f32;
                for i in 0..hd {
                    dot += a.q[h * hd + i] * half::f16::from_bits(a.k[(sl * a.kvl + kvh) * hd + i]).to_f32();
                }
                let dist = a.pos - p;
                let bias = if dist < a.extent {
                    (0..nr).map(|r| a.rel_bias[dist * nr + r] * a.rr[h * nr + r]).sum::<f32>() - a.sink[h]
                } else {
                    -a.sink[h]
                };
                lg[j] = dot * a.scale + bias;
            }
            let m = lg.iter().cloned().fold(0f32, f32::max);
            let z: f32 = (0.0 - m).exp() + lg.iter().map(|l| (l - m).exp()).sum::<f32>();
            for j in 0..nk {
                let p = a.p0 + j;
                let sl = if a.ring { p % a.cap } else { p };
                let w = (lg[j] - m).exp() / z;
                for i in 0..hd {
                    out[h * hd + i] += w * half::f16::from_bits(a.v[(sl * a.kvl + kvh) * hd + i]).to_f32();
                }
            }
        }
        out
    }

    #[test]
    fn chunked_matches_naive() {
        let (hl, kvl, hd, nr, extent) = (6, 2, 128, 16, 1024);
        let pos = 546;
        let cap = 4096;
        let mut seed = 12345u64;
        let mut r = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed % 20001) as f32 / 10000.0 - 1.0)
        };
        let q: Vec<f32> = (0..hl * hd).map(|_| half::f16::from_f32(r()).to_f32()).collect();
        let rr: Vec<f32> = (0..hl * nr).map(|_| r() * 3.0).collect();
        let sink: Vec<f32> = (0..hl).map(|_| r() * 2.0).collect();
        let rel_bias: Vec<f32> = (0..extent * nr).map(|_| r()).collect();
        let k: Vec<u16> = (0..cap * kvl * hd).map(|_| half::f16::from_f32(r() * 4.0).to_bits()).collect();
        let v: Vec<u16> = (0..cap * kvl * hd).map(|_| half::f16::from_f32(r()).to_bits()).collect();
        let a = AttnArgs { q: &q, rr: &rr, sink: &sink, rel_bias: &rel_bias, extent, n_rel: nr, k: &k, v: &v, ring: false, cap, hl, kvl, hd, rank: 1, gqa: 3, pos, p0: 0, scale: 1.0 / (hd as f32).sqrt() };
        let want = naive(&a);
        for threads in [1, 3] {
            let pool = Pool::new(threads, None);
            let got = attend(&a, &pool);
            let err = want.iter().zip(&got).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            assert!(err < 1e-4, "threads {threads}: max err {err}");
        }
    }

    /// One run case: queries pos0 .. pos0+n of one sequence.
    struct RunCase {
        ring: bool,
        window: usize,
        cap: usize,
        pos0: usize,
        n: usize,
        extent: usize,
        rank: usize,
    }

    /// attend_run must equal, bit for bit, the per-token path: write each position's K/V,
    /// then attend that query (any thread count on either side).
    fn check_run(cs: &RunCase, seed: u64) {
        let (hl, kvl, hd, nr, gqa) = (6usize, 2usize, 128usize, 16usize, 3usize);
        let (n, pos0, extent) = (cs.n, cs.pos0, cs.extent);
        let total = pos0 + n;
        let kvc = kvl * hd;
        let mut st = seed | 1;
        let mut r = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            (st % 20001) as f32 / 10000.0 - 1.0
        };
        let kall: Vec<u16> = (0..total * kvc).map(|_| half::f16::from_f32(r() * 4.0).to_bits()).collect();
        let vall: Vec<u16> = (0..total * kvc).map(|_| half::f16::from_f32(r()).to_bits()).collect();
        let q: Vec<f32> = (0..n * hl * hd).map(|_| half::f16::from_f32(r() * 2.0).to_f32()).collect();
        let rr: Vec<f32> = (0..n * hl * nr).map(|_| r() * 3.0).collect();
        let sink: Vec<f32> = (0..n * hl).map(|_| r() * 2.0).collect();
        let rel_bias: Vec<f32> = (0..extent * nr).map(|_| r()).collect();
        let cap = if cs.ring { cs.cap } else { total };
        let slot = |p: usize| if cs.ring { p % cap } else { p };
        let scale = 1.0 / (hd as f32).sqrt();
        let put = |kc: &mut [u16], vc: &mut [u16], p: usize| {
            let sl = slot(p);
            kc[sl * kvc..(sl + 1) * kvc].copy_from_slice(&kall[p * kvc..(p + 1) * kvc]);
            vc[sl * kvc..(sl + 1) * kvc].copy_from_slice(&vall[p * kvc..(p + 1) * kvc]);
        };
        // reference: interleaved write + attend, one query at a time
        let (mut kc, mut vc) = (vec![0u16; cap * kvc], vec![0u16; cap * kvc]);
        let mut want = vec![0f32; n * hl * hd];
        let pool3 = Pool::new(3, None);
        for p in 0..total {
            put(&mut kc, &mut vc, p);
            if p < pos0 {
                continue;
            }
            let t = p - pos0;
            let p0 = if cs.ring { (p + 1).saturating_sub(cs.window) } else { 0 };
            let a = AttnArgs {
                q: &q[t * hl * hd..(t + 1) * hl * hd],
                rr: &rr[t * hl * nr..(t + 1) * hl * nr],
                sink: &sink[t * hl..(t + 1) * hl],
                rel_bias: &rel_bias,
                extent,
                n_rel: nr,
                k: &kc,
                v: &vc,
                ring: cs.ring,
                cap,
                hl,
                kvl,
                hd,
                rank: cs.rank,
                gqa,
                pos: p,
                p0,
                scale,
            };
            want[t * hl * hd..(t + 1) * hl * hd].copy_from_slice(&attend(&a, &pool3));
        }
        // run: the cache holds positions < pos0, the run's own keys come separately
        let (mut kc2, mut vc2) = (vec![0u16; cap * kvc], vec![0u16; cap * kvc]);
        for p in 0..pos0 {
            put(&mut kc2, &mut vc2, p);
        }
        let a = RunArgs {
            q: &q,
            rr: &rr,
            sink: &sink,
            rel_bias: &rel_bias,
            extent,
            n_rel: nr,
            k: &kc2,
            v: &vc2,
            kn: &kall[pos0 * kvc..total * kvc],
            vn: &vall[pos0 * kvc..total * kvc],
            ring: cs.ring,
            cap,
            window: cs.window,
            hl,
            kvl,
            hd,
            rank: cs.rank,
            gqa,
            pos0,
            n,
            scale,
        };
        for threads in [1, 3, 4] {
            let pool = Pool::new(threads, None);
            let got = attend_run(&a, &pool);
            assert_eq!(got.len(), want.len());
            if let Some(i) = (0..want.len()).find(|&i| got[i].to_bits() != want[i].to_bits()) {
                panic!(
                    "ring {} pos0 {pos0} n {n} extent {extent} threads {threads}: first mismatch at query {} head {} lane {}: {} vs {}",
                    cs.ring,
                    i / (hl * hd),
                    (i / hd) % hl,
                    i % hd,
                    got[i],
                    want[i]
                );
            }
        }
    }

    #[test]
    fn run_matches_per_token_swa() {
        if !run_supported(128) {
            return;
        }
        let w = 1024;
        // full window, chunk starts shifted by one key per query
        check_run(&RunCase { ring: true, window: w, cap: w, pos0: 1500, n: 37, extent: 1024, rank: 1 }, 11);
        // window still filling (p0 = 0), then crossing into the shifted regime
        check_run(&RunCase { ring: true, window: w, cap: w, pos0: 300, n: 50, extent: 1024, rank: 0 }, 12);
        check_run(&RunCase { ring: true, window: w, cap: w, pos0: 990, n: 61, extent: 1024, rank: 1 }, 13);
        // short extent: lanes at dist >= extent and lanes straddling it
        check_run(&RunCase { ring: true, window: w, cap: w, pos0: 1300, n: 45, extent: 201, rank: 1 }, 14);
        // a run longer than the ring (writes after attention must not lose keys), 3 merge tiles
        check_run(&RunCase { ring: true, window: 256, cap: 256, pos0: 400, n: 300, extent: 100, rank: 1 }, 15);
    }

    #[test]
    fn run_matches_per_token_full() {
        if !run_supported(128) {
            return;
        }
        // first chunk, causal diagonal inside it
        check_run(&RunCase { ring: false, window: 0, cap: 0, pos0: 0, n: 45, extent: 1024, rank: 1 }, 21);
        // ragged diagonal crossing the 256 chunk boundary
        check_run(&RunCase { ring: false, window: 0, cap: 0, pos0: 250, n: 70, extent: 1024, rank: 0 }, 22);
        // long context: keys beyond the bias extent
        check_run(&RunCase { ring: false, window: 0, cap: 0, pos0: 2000, n: 33, extent: 1024, rank: 1 }, 23);
        // tiny runs: padded register-block rows
        for n in 1..4 {
            check_run(&RunCase { ring: false, window: 0, cap: 0, pos0: 127, n, extent: 1024, rank: 1 }, 30 + n as u64);
            check_run(&RunCase { ring: true, window: 1024, cap: 1024, pos0: 1100, n, extent: 1024, rank: 1 }, 40 + n as u64);
        }
    }

    /// Bitwise equality, NaN == NaN: LLVM may commute the operands of an fadd / fmul in either
    /// build of a loop, and an ARM operation on two NaNs returns the first one's payload, so NaN
    /// payloads are not stable between two compilations of the same arithmetic (as in w28).
    fn same_bits(a: f32, b: f32) -> bool {
        a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
    }

    /// Special values injected into a run's inputs (`check_blk`).
    #[derive(Clone, Copy, PartialEq)]
    enum Special {
        None,
        /// K rows with +-inf / NaN elements: logits +-inf and NaN
        InfNanK,
        /// sinks of +inf (every bias -inf) for some (query, head)
        NegInfLogits,
        /// one huge rel_bias row: biases overflow to +-inf near the diagonal
        HugeBias,
    }

    /// `run_item_blk` (attend_run, and every K/V sub-block size) against the reference schedule
    /// `run_item` + `run_block` (attend_run_ref), bit for bit, at 1, 3 and 4 threads (the query
    /// block size attend_run picks depends on the thread count and the context).
    fn check_blk(cs: &RunCase, seed: u64, special: Special) {
        let (hl, kvl, hd, nr, gqa) = (6usize, 2usize, 128usize, 16usize, 3usize);
        let (n, pos0, extent) = (cs.n, cs.pos0, cs.extent);
        let total = pos0 + n;
        let kvc = kvl * hd;
        let mut st = seed | 1;
        let mut r = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            (st % 20001) as f32 / 10000.0 - 1.0
        };
        let cap = if cs.ring { cs.cap } else { total };
        let mut kall: Vec<u16> = (0..total * kvc).map(|_| half::f16::from_f32(r() * 4.0).to_bits()).collect();
        let vall: Vec<u16> = (0..total * kvc).map(|_| half::f16::from_f32(r()).to_bits()).collect();
        let q: Vec<f32> = (0..n * hl * hd).map(|_| half::f16::from_f32(r() * 2.0).to_f32()).collect();
        let rr: Vec<f32> = (0..n * hl * nr).map(|_| r() * 3.0).collect();
        let mut sink: Vec<f32> = (0..n * hl).map(|_| r() * 2.0).collect();
        let mut rel_bias: Vec<f32> = (0..extent * nr).map(|_| r()).collect();
        match special {
            Special::None => {}
            Special::InfNanK => {
                // f16 +inf, -inf, NaN in a few K rows (positions in the cache and in the run)
                for (i, bits) in [(0usize, 0x7c00u16), (1, 0xfc00), (2, 0x7e00)] {
                    for &p in &[pos0.saturating_sub(5 + i), pos0 + n / 2, total - 1 - i.min(total - 1)] {
                        if p < total {
                            for g in 0..kvl {
                                kall[(p * kvl + g) * hd + 7 * (i + 1)] = bits;
                            }
                        }
                    }
                }
            }
            Special::NegInfLogits => {
                for t in (0..n).step_by(3) {
                    sink[t * hl + t % hl] = f32::INFINITY;
                }
            }
            Special::HugeBias => {
                for v in rel_bias[3 * nr..4 * nr].iter_mut() {
                    *v = 3.0e38;
                }
            }
        }
        let slot = |p: usize| if cs.ring { p % cap } else { p };
        let (mut kc, mut vc) = (vec![0u16; cap * kvc], vec![0u16; cap * kvc]);
        for p in 0..pos0 {
            let sl = slot(p);
            kc[sl * kvc..(sl + 1) * kvc].copy_from_slice(&kall[p * kvc..(p + 1) * kvc]);
            vc[sl * kvc..(sl + 1) * kvc].copy_from_slice(&vall[p * kvc..(p + 1) * kvc]);
        }
        let a = RunArgs {
            q: &q,
            rr: &rr,
            sink: &sink,
            rel_bias: &rel_bias,
            extent,
            n_rel: nr,
            k: &kc,
            v: &vc,
            kn: &kall[pos0 * kvc..total * kvc],
            vn: &vall[pos0 * kvc..total * kvc],
            ring: cs.ring,
            cap,
            window: cs.window,
            hl,
            kvl,
            hd,
            rank: cs.rank,
            gqa,
            pos0,
            n,
            scale: 1.0 / (hd as f32).sqrt(),
        };
        let want = attend_run_ref(&a, &Pool::new(3, None));
        if special == Special::None {
            assert!(want.iter().all(|x| x.is_finite()), "finite inputs gave a non-finite output");
        }
        for threads in [1, 3, 4] {
            let pool = Pool::new(threads, None);
            for kb in [KB, 1, 2, 3, 5, 16, 33, 64, 1000] {
                let got = if kb == KB { attend_run(&a, &pool) } else { attend_run_steps::<ST_ALL>(&a, &pool, kb) };
                assert_eq!(got.len(), want.len());
                if let Some(i) = (0..want.len()).find(|&i| !same_bits(got[i], want[i])) {
                    panic!(
                        "ring {} pos0 {pos0} n {n} extent {extent} threads {threads} kb {kb}: first mismatch at query {} head {} lane {}: {} vs {}",
                        cs.ring,
                        i / (hl * hd),
                        (i / hd) % hl,
                        i % hd,
                        got[i],
                        want[i]
                    );
                }
            }
        }
    }

    /// The w29 schedule (`run_item_blk`) equals the reference schedule bit for bit: SWA windows
    /// (shifted chunks, filling, wrapping, a run longer than the ring), full attention with the
    /// causal end inside the first chunk, exact 128 / 256 chunk boundaries, keys beyond the bias
    /// extent, ragged runs of 1-3 queries, every query block size (16 / 8 / 4) and several merge
    /// tiles, and +-inf / NaN logits.
    #[test]
    fn blk_matches_reference() {
        if !run_supported(128) {
            return;
        }
        let rc = |ring: bool, window: usize, cap: usize, pos0: usize, n: usize, extent: usize, rank: usize| RunCase { ring, window, cap, pos0, n, extent, rank };
        let w = 1024;
        let cases = [
            // SWA: steady state (shifted chunks), filling, crossing, short extent, run > ring
            rc(true, w, w, 1500, 37, 1024, 1),
            rc(true, w, w, 300, 50, 1024, 0),
            rc(true, w, w, 990, 61, 1024, 1),
            rc(true, w, w, 1300, 45, 201, 1),
            rc(true, 256, 256, 400, 300, 100, 1),
            // full: causal end inside the first chunk, ragged 256 boundary, beyond the extent
            rc(false, 0, 0, 0, 45, 1024, 1),
            rc(false, 0, 0, 250, 70, 1024, 0),
            rc(false, 0, 0, 2000, 33, 1024, 1),
            // exact chunk ends: the query at 127 has 128 keys, at 255 has 256
            rc(false, 0, 0, 127, 1, 1024, 1),
            rc(false, 0, 0, 120, 140, 1024, 0),
            // query block sizes: 4 (one chunk, 20 queries), 8 (three chunks, 16 queries), 16
            rc(false, 0, 0, 0, 20, 1024, 1),
            rc(false, 0, 0, 300, 16, 1024, 1),
            rc(false, 0, 0, 1100, 128, 1024, 0),
            // two merge tiles (129 queries), SWA and full
            rc(true, w, w, 2100, 129, 1024, 1),
            rc(false, 0, 0, 900, 129, 1024, 1),
        ];
        for (i, cs) in cases.iter().enumerate() {
            check_blk(cs, 100 + i as u64, Special::None);
        }
        // ragged runs of 1-3 queries (padded register-block rows)
        for n in 1..4 {
            check_blk(&rc(false, 0, 0, 127, n, 1024, 1), 130 + n as u64, Special::None);
            check_blk(&rc(false, 0, 0, 3000, n, 1024, 0), 140 + n as u64, Special::None);
            check_blk(&rc(true, w, w, 1100, n, 1024, 1), 150 + n as u64, Special::None);
        }
        // +-inf / NaN logits
        for (i, sp) in [Special::InfNanK, Special::NegInfLogits, Special::HugeBias].into_iter().enumerate() {
            check_blk(&rc(true, w, w, 1500, 37, 1024, 1), 160 + i as u64, sp);
            check_blk(&rc(false, 0, 0, 250, 70, 1024, 0), 170 + i as u64, sp);
            check_blk(&rc(false, 0, 0, 2, 9, 1024, 1), 180 + i as u64, sp);
        }
    }

    /// The f32 register-block kernels against the f16 ones, bit for bit: `qk4x2_f32` (FADDP
    /// tree) vs `qk4x2` (vaddvq per pair), and `pv4x16_f32` with a row's keys split over several
    /// calls vs `pv4x16`, on random values plus +-0, +-inf, NaN and f16 subnormals.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn f32_kernels_match_f16_kernels() {
        let hd = 128usize;
        let mut st = 0x1234_5678_9abc_def1u64;
        let mut next = move || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st
        };
        let specials = [0x0000u16, 0x8000, 0x7c00, 0xfc00, 0x7e00, 0x0001, 0x83ff, 0x3c00];
        for trial in 0..40 {
            let nk = 1 + (next() % 70) as usize;
            let mut gen16 = |len: usize| -> Vec<u16> {
                (0..len)
                    .map(|_| {
                        let k = next();
                        if trial % 4 == 3 && k % 23 == 0 {
                            specials[(k >> 8) as usize % specials.len()]
                        } else {
                            half::f16::from_f32(((k >> 16) % 20001) as f32 / 5000.0 - 2.0).to_bits()
                        }
                    })
                    .collect()
            };
            let k16 = gen16(nk * hd);
            let v16 = gen16(nk * hd);
            let q: Vec<f32> = (0..RB * hd).map(|_| half::f16::from_f32(((next() >> 16) % 20001) as f32 / 10000.0 - 1.0).to_f32()).collect();
            let k32: Vec<f32> = k16.iter().map(|&b| half::f16::from_bits(b).to_f32()).collect();
            let v32: Vec<f32> = v16.iter().map(|&b| half::f16::from_bits(b).to_f32()).collect();
            let kp: Vec<*const u16> = (0..nk).map(|j| unsafe { k16.as_ptr().add(j * hd) }).collect();
            let vp: Vec<*const u16> = (0..nk).map(|j| unsafe { v16.as_ptr().add(j * hd) }).collect();
            let qp: [*const f32; RB] = std::array::from_fn(|i| unsafe { q.as_ptr().add(i * hd) });
            unsafe {
                // widen_rows == half's conversion
                let mut w = vec![0f32; nk * hd];
                widen_rows(kp.as_ptr(), nk, hd, w.as_mut_ptr());
                assert!(w.iter().zip(&k32).all(|(a, b)| a.to_bits() == b.to_bits()), "trial {trial}: widen_rows");
                for j in 0..nk {
                    let j1 = (j + 1).min(nk - 1);
                    let (mut a, mut b) = ([0f32; 8], [0f32; 8]);
                    qk4x2(&qp, kp[j], kp[j1], hd, a.as_mut_ptr());
                    qk4x2_f32(&qp, k32.as_ptr().add(j * hd), k32.as_ptr().add(j1 * hd), hd, b.as_mut_ptr());
                    for i in 0..8 {
                        assert!(same_bits(a[i], b[i]), "trial {trial} key {j} out {i}: {} vs {}", a[i], b[i]);
                    }
                }
                let e: Vec<f32> = (0..nk * RB)
                    .map(|_| {
                        let k = next();
                        if k % 9 == 0 {
                            0.0
                        } else {
                            ((k >> 16) % 10001) as f32 / 10000.0
                        }
                    })
                    .collect();
                let mut want = vec![0f32; RB * hd];
                let dst: [*mut f32; RB] = std::array::from_fn(|i| want.as_mut_ptr().add(i * hd));
                for d in (0..hd).step_by(16) {
                    pv4x16(e.as_ptr(), vp.as_ptr(), nk, d, &dst);
                }
                for split in [1usize, 2, 7, 32, 1000] {
                    let mut got = vec![f32::NAN; RB * hd];
                    let mut j0 = 0;
                    while j0 < nk {
                        let j1 = (j0 + split).min(nk);
                        for d in (0..hd).step_by(16) {
                            let rows: [*mut f32; RB] = std::array::from_fn(|i| got.as_mut_ptr().add(i * hd + d));
                            pv4x16_f32(e.as_ptr().add(j0 * RB), v32.as_ptr().add(j0 * hd + d), hd, j1 - j0, &rows, j0 == 0);
                        }
                        j0 = j1;
                    }
                    for i in 0..RB * hd {
                        assert!(same_bits(got[i], want[i]), "trial {trial} split {split} out {i}: {} vs {}", got[i], want[i]);
                    }
                }
            }
        }
    }

    /// `weights4_all` (no masks) equals `weights4` with every lane live, and `weights4_masked`
    /// equals `weights4`, bit for bit, on logits with -inf, NaN, +-0 and underflowing gaps.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn weights4_all_matches_masked() {
        use std::arch::aarch64::*;
        let mut st = 0x5851_f42d_4c95_7f2du64;
        let mut next = move || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st
        };
        for len in 1..=50usize {
            for trial in 0..20 {
                let lg: Vec<f32> = (0..len * RB)
                    .map(|_| {
                        let k = next();
                        match k % 16 {
                            0 => -(((k >> 8) % 3000) as f32) / 10.0,
                            1 => [f32::NEG_INFINITY, f32::NAN, 0.0, -0.0, 1e-30][(k >> 8) as usize % 5],
                            _ => ((k >> 8) % 20001) as f32 / 1000.0 - 10.0,
                        }
                    })
                    .collect();
                let mut mx = [f32::NEG_INFINITY; RB];
                for j in 0..len {
                    for i in 0..RB {
                        mx[i] = mx[i].max(lg[j * RB + i]);
                    }
                }
                if trial % 5 == 0 {
                    mx[trial % RB] = f32::NEG_INFINITY;
                }
                let (mut a, mut b, mut c) = (lg.clone(), lg.clone(), lg.clone());
                unsafe {
                    let m4 = vld1q_f32(mx.as_ptr());
                    let (js, je) = (vdupq_n_u32(0), vdupq_n_u32(len as u32));
                    let za: [f32; RB] = std::mem::transmute(weights4(a.as_mut_ptr(), len, m4, js, je));
                    let zb: [f32; RB] = std::mem::transmute(weights4_all(b.as_mut_ptr(), len, m4));
                    let zc: [f32; RB] = std::mem::transmute(weights4_masked(c.as_mut_ptr(), len, m4, js, je));
                    for i in 0..RB {
                        assert!(same_bits(za[i], zb[i]) && same_bits(za[i], zc[i]), "len {len} trial {trial} row {i}: z {} {} {}", za[i], zb[i], zc[i]);
                    }
                }
                for k in 0..len * RB {
                    assert!(same_bits(a[k], b[k]) && same_bits(a[k], c[k]), "len {len} trial {trial} entry {k}: {} {} {}", a[k], b[k], c[k]);
                }
            }
        }
    }

    /// Scalar replica of `attend`'s arithmetic on aarch64 (two 4-lane fused accumulators per dot,
    /// vaddvq's pairwise order, fused o += v * e from +0, the same bias/exp/merge order). It
    /// checks the NEON paths against plain code that spells out the order.
    fn scalar_attend(a: &AttnArgs) -> Vec<f32> {
        let (hl, hd, nr) = (a.hl, a.hd, a.n_rel);
        let nk = a.pos + 1 - a.p0;
        let ck = chunk_size();
        let nch = (nk + ck - 1) / ck;
        let f = |x: u16| half::f16::from_bits(x).to_f32();
        let mut out = vec![0f32; hl * hd];
        for h in 0..hl {
            let kvh = (a.rank * hl + h) / a.gqa - a.rank * a.kvl;
            let qh = &a.q[h * hd..(h + 1) * hd];
            let (mut ms, mut zs, mut os) = (Vec::new(), Vec::new(), Vec::new());
            for c in 0..nch {
                let (c0, c1) = (c * ck, ((c + 1) * ck).min(nk));
                let mut lg = Vec::new();
                for j in c0..c1 {
                    let p = a.p0 + j;
                    let sl = if a.ring { p % a.cap } else { p };
                    let kr = &a.k[(sl * a.kvl + kvh) * hd..(sl * a.kvl + kvh + 1) * hd];
                    let (mut lo, mut hi) = ([0f32; 4], [0f32; 4]);
                    for i in (0..hd).step_by(8) {
                        for l in 0..4 {
                            lo[l] = f(kr[i + l]).mul_add(qh[i + l], lo[l]);
                            hi[l] = f(kr[i + 4 + l]).mul_add(qh[i + 4 + l], hi[l]);
                        }
                    }
                    let v: [f32; 4] = std::array::from_fn(|l| lo[l] + hi[l]);
                    let dot = (v[0] + v[1]) + (v[2] + v[3]);
                    let dist = a.pos - p;
                    let bias = if dist < a.extent {
                        let mut s: f32 = std::iter::empty::<f32>().sum();
                        for r in 0..nr {
                            s += a.rel_bias[dist * nr + r] * a.rr[h * nr + r];
                        }
                        s - a.sink[h]
                    } else {
                        -a.sink[h]
                    };
                    lg.push(dot * a.scale + bias);
                }
                let mx = lg.iter().fold(f32::NEG_INFINITY, |m, &l| m.max(l));
                let mut z = 0f32;
                let mut o = vec![0f32; hd];
                for (jj, j) in (c0..c1).enumerate() {
                    let e = (lg[jj] - mx).exp();
                    z += e;
                    let p = a.p0 + j;
                    let sl = if a.ring { p % a.cap } else { p };
                    let vr = &a.v[(sl * a.kvl + kvh) * hd..(sl * a.kvl + kvh + 1) * hd];
                    for i in 0..hd {
                        o[i] = f(vr[i]).mul_add(e, o[i]);
                    }
                }
                ms.push(mx);
                zs.push(z);
                os.push(o);
            }
            let mut m = 0f32;
            for &x in &ms {
                m = m.max(x);
            }
            let mut z = (0.0 - m).exp();
            let oh = &mut out[h * hd..(h + 1) * hd];
            for c in 0..nch {
                let w = (ms[c] - m).exp();
                z += zs[c] * w;
                for i in 0..hd {
                    oh[i] += os[c][i] * w;
                }
            }
            let iz = 1.0 / z;
            for x in oh.iter_mut() {
                *x *= iz;
            }
        }
        out
    }

    /// One sequence's short run for [`check_short`]: queries pos0 .. pos0+n.
    #[derive(Clone, Copy)]
    struct ShortCase {
        ring: bool,
        window: usize,
        pos0: usize,
        n: usize,
        extent: usize,
    }

    fn first_diff(got: &[f32], want: &[f32]) -> Option<usize> {
        assert_eq!(got.len(), want.len());
        (0..want.len()).find(|&i| got[i].to_bits() != want[i].to_bits())
    }

    /// attend_short over all `cases` in ONE call (a mixed batch: one run per sequence) must equal,
    /// bit for bit, the per-token path of each sequence (write the position's K/V, then attend)
    /// and the scalar replica, at 1-4 threads. Head layout: hl local q heads, kvl local kv
    /// heads, gqa q heads per kv head globally, this rank's index.
    fn check_short(hl: usize, kvl: usize, gqa: usize, rank: usize, nr: usize, cases: &[ShortCase], seed: u64) {
        let hd = 128usize;
        let kvc = kvl * hd;
        let mut st = seed | 1;
        let mut r = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            (st % 20001) as f32 / 10000.0 - 1.0
        };
        struct Seq {
            kall: Vec<u16>,
            vall: Vec<u16>,
            q: Vec<f32>,
            rr: Vec<f32>,
            sink: Vec<f32>,
            rel_bias: Vec<f32>,
            kc: Vec<u16>,
            vc: Vec<u16>,
            cap: usize,
            want: Vec<f32>,
        }
        let pool3 = Pool::new(3, None);
        let scale = 1.0 / (hd as f32).sqrt();
        let mut seqs = Vec::new();
        for cs in cases {
            let total = cs.pos0 + cs.n;
            let kall: Vec<u16> = (0..total * kvc).map(|_| half::f16::from_f32(r() * 4.0).to_bits()).collect();
            let vall: Vec<u16> = (0..total * kvc).map(|_| half::f16::from_f32(r()).to_bits()).collect();
            let q: Vec<f32> = (0..cs.n * hl * hd).map(|_| half::f16::from_f32(r() * 2.0).to_f32()).collect();
            let rr: Vec<f32> = (0..cs.n * hl * nr).map(|_| r() * 3.0).collect();
            let sink: Vec<f32> = (0..cs.n * hl).map(|_| r() * 2.0).collect();
            let rel_bias: Vec<f32> = (0..cs.extent * nr).map(|_| r()).collect();
            let cap = if cs.ring { cs.window } else { total };
            let slot = |p: usize| if cs.ring { p % cap } else { p };
            let put = |kc: &mut [u16], vc: &mut [u16], p: usize| {
                let sl = slot(p);
                kc[sl * kvc..(sl + 1) * kvc].copy_from_slice(&kall[p * kvc..(p + 1) * kvc]);
                vc[sl * kvc..(sl + 1) * kvc].copy_from_slice(&vall[p * kvc..(p + 1) * kvc]);
            };
            // reference: interleaved write + attend, one query at a time (+ the scalar replica)
            let (mut kc, mut vc) = (vec![0u16; cap * kvc], vec![0u16; cap * kvc]);
            let mut want = vec![0f32; cs.n * hl * hd];
            for p in 0..total {
                put(&mut kc, &mut vc, p);
                if p < cs.pos0 {
                    continue;
                }
                let t = p - cs.pos0;
                let p0 = if cs.ring { (p + 1).saturating_sub(cs.window) } else { 0 };
                let a = AttnArgs {
                    q: &q[t * hl * hd..(t + 1) * hl * hd],
                    rr: &rr[t * hl * nr..(t + 1) * hl * nr],
                    sink: &sink[t * hl..(t + 1) * hl],
                    rel_bias: &rel_bias,
                    extent: cs.extent,
                    n_rel: nr,
                    k: &kc,
                    v: &vc,
                    ring: cs.ring,
                    cap,
                    hl,
                    kvl,
                    hd,
                    rank,
                    gqa,
                    pos: p,
                    p0,
                    scale,
                };
                let got = attend(&a, &pool3);
                let sref = scalar_attend(&a);
                if let Some(i) = first_diff(&got, &sref) {
                    panic!("attend vs scalar replica: pos {p} head {} lane {}: {} vs {}", i / hd, i % hd, got[i], sref[i]);
                }
                want[t * hl * hd..(t + 1) * hl * hd].copy_from_slice(&got);
            }
            // the run's cache: positions < pos0 only
            let (mut kc, mut vc) = (vec![0u16; cap * kvc], vec![0u16; cap * kvc]);
            for p in 0..cs.pos0 {
                put(&mut kc, &mut vc, p);
            }
            seqs.push(Seq { kall, vall, q, rr, sink, rel_bias, kc, vc, cap, want });
        }
        let runs: Vec<RunArgs> = cases
            .iter()
            .zip(&seqs)
            .map(|(cs, s)| RunArgs {
                q: &s.q,
                rr: &s.rr,
                sink: &s.sink,
                rel_bias: &s.rel_bias,
                extent: cs.extent,
                n_rel: nr,
                k: &s.kc,
                v: &s.vc,
                kn: &s.kall[cs.pos0 * kvc..(cs.pos0 + cs.n) * kvc],
                vn: &s.vall[cs.pos0 * kvc..(cs.pos0 + cs.n) * kvc],
                ring: cs.ring,
                cap: s.cap,
                window: cs.window,
                hl,
                kvl,
                hd,
                rank,
                gqa,
                pos0: cs.pos0,
                n: cs.n,
                scale,
            })
            .collect();
        let want: Vec<f32> = seqs.iter().flat_map(|s| s.want.iter().copied()).collect();
        for threads in [1, 2, 3, 4] {
            let pool = Pool::new(threads, None);
            let got = attend_short(&runs, &pool);
            if let Some(i) = first_diff(&got, &want) {
                // locate the run
                let (mut ri, mut base) = (0, 0);
                while i >= base + cases[ri].n * hl * hd {
                    base += cases[ri].n * hl * hd;
                    ri += 1;
                }
                let li = i - base;
                let cs = cases[ri];
                panic!(
                    "hl {hl} kvl {kvl} gqa {gqa} threads {threads}: run {ri} (ring {} window {} pos0 {} n {} extent {}) query {} head {} lane {}: {} vs {}",
                    cs.ring,
                    cs.window,
                    cs.pos0,
                    cs.n,
                    cs.extent,
                    li / (hl * hd),
                    (li / hd) % hl,
                    li % hd,
                    got[i],
                    want[i]
                );
            }
        }
    }

    fn lin(pos0: usize, n: usize, extent: usize) -> ShortCase {
        ShortCase { ring: false, window: 0, pos0, n, extent }
    }
    fn swa(window: usize, pos0: usize, n: usize, extent: usize) -> ShortCase {
        ShortCase { ring: true, window, pos0, n, extent }
    }

    #[test]
    fn short_matches_per_token_decode_and_verify() {
        if !run_supported(128) {
            return;
        }
        // Inkling's layout (6 local q heads, 2 kv heads, 3 per kv head), 1-3 tokens.
        for n in 1..=3 {
            let s = 100 + n as u64;
            // first chunk with the causal end inside it; exact chunk boundary; ragged tail of 1
            check_short(6, 2, 3, 1, 16, &[lin(0, n, 1024)], s);
            check_short(6, 2, 3, 1, 16, &[lin(127 - (n - 1), n, 1024)], s + 10);
            check_short(6, 2, 3, 0, 16, &[lin(128, n, 1024)], s + 20);
            check_short(6, 2, 3, 1, 16, &[lin(255, n, 1024)], s + 30);
            // SWA ring: filling, full and shifted, wrapping slot 0, run crossing the wrap
            check_short(6, 2, 3, 1, 16, &[swa(1024, 300, n, 1024)], s + 40);
            check_short(6, 2, 3, 1, 16, &[swa(1024, 1023, n, 1024)], s + 50);
            check_short(6, 2, 3, 0, 16, &[swa(1024, 1500, n, 1024)], s + 60);
            check_short(6, 2, 3, 1, 16, &[swa(1024, 2047, n, 1024)], s + 70);
            check_short(6, 2, 3, 1, 16, &[swa(256, 511, n, 100)], s + 80);
            // short extent: keys beyond it and the near/far boundary inside a chunk
            check_short(6, 2, 3, 1, 16, &[lin(700, n, 201)], s + 90);
        }
    }

    #[test]
    fn short_matches_per_token_long_full() {
        if !run_supported(128) {
            return;
        }
        // full attention at long context: 40+ chunks, most keys beyond the bias extent
        check_short(6, 2, 3, 1, 16, &[lin(5000, 1, 1024)], 201);
        check_short(6, 2, 3, 0, 16, &[lin(5119, 3, 1024)], 202);
    }

    #[test]
    fn short_matches_per_token_head_groups() {
        if !run_supported(128) {
            return;
        }
        // 1, 2, 4 and 5 q heads per kv head (blocks of 1-4 rows), other n_rel
        for n in 1..=3 {
            let s = 300 + n as u64;
            check_short(2, 2, 1, 1, 16, &[lin(300, n, 256), swa(256, 600, n, 64)], s);
            check_short(4, 2, 2, 1, 16, &[lin(300, n, 256), swa(256, 600, n, 64)], s + 10);
            check_short(8, 2, 4, 1, 16, &[lin(300, n, 256), swa(256, 600, n, 64)], s + 20);
            check_short(5, 1, 5, 0, 16, &[lin(300, n, 256), swa(256, 600, n, 64)], s + 30);
            check_short(6, 2, 3, 1, 4, &[lin(300, n, 256), swa(256, 600, n, 64)], s + 40);
            check_short(6, 2, 3, 1, 7, &[swa(256, 600, n, 64)], s + 50);
        }
    }

    #[test]
    fn short_matches_per_token_mixed_batch() {
        if !run_supported(128) {
            return;
        }
        // several sequences of different lengths and kinds in one call (batched decode/verify)
        let mix = [lin(10, 1, 1024), lin(700, 3, 1024), swa(1024, 1500, 2, 1024), lin(129, 1, 1024), swa(256, 900, 1, 100), lin(3000, 2, 1024)];
        check_short(6, 2, 3, 1, 16, &mix, 401);
        check_short(6, 2, 3, 0, 16, &mix[1..4], 402);
        // a lone sequence with a single chunk (one work item per kv head)
        check_short(6, 2, 3, 1, 16, &[lin(5, 1, 1024)], 403);
    }

    /// Timing only (`cargo test --release attn_short_bench -- --ignored --nocapture`): decode
    /// (1 token, Inkling shapes) through `attend` vs `attend_short` at several context lengths.
    #[test]
    #[ignore]
    fn attn_short_bench() {
        if !run_supported(128) {
            return;
        }
        let (hl, kvl, hd, nr, gqa) = (6usize, 2usize, 128usize, 16usize, 3usize);
        let kvc = kvl * hd;
        let mut st = 9u64;
        let mut r = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            (st % 20001) as f32 / 10000.0 - 1.0
        };
        let threads: usize = std::env::var("BENCH_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
        let pool = Pool::new(threads, None);
        for &(ring, pos) in &[(true, 4000usize), (false, 547), (false, 2048), (false, 8192), (false, 16384), (false, 32000)] {
            let cap = if ring { 1024 } else { pos + 1 };
            let k: Vec<u16> = (0..cap * kvc).map(|_| half::f16::from_f32(r()).to_bits()).collect();
            let v: Vec<u16> = (0..cap * kvc).map(|_| half::f16::from_f32(r()).to_bits()).collect();
            let q: Vec<f32> = (0..hl * hd).map(|_| half::f16::from_f32(r()).to_f32()).collect();
            let rr: Vec<f32> = (0..hl * nr).map(|_| r()).collect();
            let sink: Vec<f32> = (0..hl).map(|_| r()).collect();
            let rel_bias: Vec<f32> = (0..1024 * nr).map(|_| r()).collect();
            let p0 = if ring { (pos + 1).saturating_sub(1024) } else { 0 };
            let a = AttnArgs { q: &q, rr: &rr, sink: &sink, rel_bias: &rel_bias, extent: 1024, n_rel: nr, k: &k, v: &v, ring, cap, hl, kvl, hd, rank: 1, gqa, pos, p0, scale: 0.088 };
            let sl = if ring { pos % cap } else { pos };
            let (kn, vn) = (k[sl * kvc..(sl + 1) * kvc].to_vec(), v[sl * kvc..(sl + 1) * kvc].to_vec());
            let ra = RunArgs {
                q: &q, rr: &rr, sink: &sink, rel_bias: &rel_bias, extent: 1024, n_rel: nr, k: &k, v: &v, kn: &kn, vn: &vn,
                ring, cap, window: 1024, hl, kvl, hd, rank: 1, gqa, pos0: pos, n: 1, scale: 0.088,
            };
            let reps = (2_000_000 / (pos + 1)).clamp(5, 2000);
            let _ = attend(&a, &pool);
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                std::hint::black_box(attend(&a, &pool));
            }
            let t_old = t0.elapsed().as_secs_f64() / reps as f64;
            let _ = attend_short(std::slice::from_ref(&ra), &pool);
            let t1 = std::time::Instant::now();
            for _ in 0..reps {
                std::hint::black_box(attend_short(std::slice::from_ref(&ra), &pool));
            }
            let t_new = t1.elapsed().as_secs_f64() / reps as f64;
            assert_eq!(attend(&a, &pool), attend_short(std::slice::from_ref(&ra), &pool));
            let pairs = (pos + 1 - p0) * hl;
            eprintln!(
                "ring {ring} pos {pos} threads {threads}: attend {:.1} us, attend_short {:.1} us ({:.2}x); {:.2} / {:.2} ns per pair",
                t_old * 1e6,
                t_new * 1e6,
                t_old / t_new,
                t_old * 1e9 / pairs as f64,
                t_new * 1e9 / pairs as f64
            );
        }
    }

    /// Timing only (`cargo test --release attn_run_bench -- --ignored --nocapture`): one run of
    /// 128 queries per case through per-query `attend` vs `attend_run`, 3 threads, real shapes.
    #[test]
    #[ignore]
    fn attn_run_bench() {
        if !run_supported(128) {
            return;
        }
        let (hl, kvl, hd, nr, gqa, n) = (6usize, 2usize, 128usize, 16usize, 3usize, 128usize);
        let kvc = kvl * hd;
        let mut st = 7u64;
        let mut r = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            (st % 20001) as f32 / 10000.0 - 1.0
        };
        for &(ring, pos0) in &[(true, 4000usize), (false, 512), (false, 2048), (false, 8192), (false, 16384)] {
            let total = pos0 + n;
            let cap = if ring { 1024 } else { total };
            let k: Vec<u16> = (0..cap * kvc).map(|_| half::f16::from_f32(r()).to_bits()).collect();
            let v: Vec<u16> = (0..cap * kvc).map(|_| half::f16::from_f32(r()).to_bits()).collect();
            let kn: Vec<u16> = (0..n * kvc).map(|_| half::f16::from_f32(r()).to_bits()).collect();
            let vn = kn.clone();
            let q: Vec<f32> = (0..n * hl * hd).map(|_| half::f16::from_f32(r()).to_f32()).collect();
            let rr: Vec<f32> = (0..n * hl * nr).map(|_| r()).collect();
            let sink: Vec<f32> = (0..n * hl).map(|_| r()).collect();
            let rel_bias: Vec<f32> = (0..1024 * nr).map(|_| r()).collect();
            let pool = Pool::new(3, None);
            let a = RunArgs {
                q: &q, rr: &rr, sink: &sink, rel_bias: &rel_bias, extent: 1024, n_rel: nr, k: &k, v: &v, kn: &kn, vn: &vn,
                ring, cap, window: 1024, hl, kvl, hd, rank: 1, gqa, pos0, n, scale: 0.088,
            };
            let _ = attend_run(&a, &pool);
            let t0 = std::time::Instant::now();
            let _ = attend_run(&a, &pool);
            let t_run = t0.elapsed().as_secs_f64();
            // per-query attend over the cache (keys >= pos0 read from the cache slots: timing only)
            let t1 = std::time::Instant::now();
            for t in 0..n {
                let pos = pos0 + t;
                let p0 = if ring { (pos + 1).saturating_sub(1024) } else { 0 };
                let aa = AttnArgs {
                    q: &q[t * hl * hd..(t + 1) * hl * hd], rr: &rr[t * hl * nr..(t + 1) * hl * nr], sink: &sink[t * hl..(t + 1) * hl],
                    rel_bias: &rel_bias, extent: 1024, n_rel: nr, k: &k, v: &v, ring, cap: if ring { cap } else { total.max(cap) },
                    hl, kvl, hd, rank: 1, gqa, pos: pos.min(if ring { usize::MAX } else { cap - 1 }), p0, scale: 0.088,
                };
                let _ = attend(&aa, &pool);
            }
            let t_old = t1.elapsed().as_secs_f64();
            eprintln!(
                "ring {ring} pos0 {pos0}: per-query attend {:.2} ms, attend_run {:.2} ms ({:.2}x), {:.1} us/query",
                t_old * 1e3,
                t_run * 1e3,
                t_old / t_run,
                t_run * 1e6 / n as f64
            );
        }
    }

    /// Softmax step 3 with the vector exp (`weights4`, the cluster path of `run_block` and
    /// `short_block`) against the scalar rows with the transcription of the cluster's expf.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn weights4_matches_scalar_rows() {
        use crate::vmath::expf_ref;
        use std::arch::aarch64::*;
        let mut st = 0x2545f4914f6cdd1du64;
        let mut next = move || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st
        };
        let same = |a: f32, b: f32| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
        for len in 1..=40usize {
            for trial in 0..60 {
                let lg: Vec<f32> = (0..len * RB)
                    .map(|_| {
                        let k = next();
                        match k % 16 {
                            0 => -(((k >> 8) % 3000) as f32) / 10.0, // far below the max: exp underflows
                            1 => [f32::NEG_INFINITY, f32::NAN, 0.0, -0.0, 1e-30][(k >> 8) as usize % 5],
                            _ => ((k >> 8) % 20001) as f32 / 1000.0 - 10.0,
                        }
                    })
                    .collect();
                // run_block's shape: live rows with nested chunk ranges; short_block's: all keys, R rows
                let short = trial % 3 == 0;
                let nlive = if short { 1 + trial % 4 } else { 1 + (next() % RB as u64) as usize };
                let mut js = [0u32; RB];
                let mut je = [0u32; RB];
                for i in 0..nlive {
                    if short {
                        je[i] = len as u32;
                    } else {
                        let a = (next() % (len as u64 + 1)) as u32;
                        let b = (next() % (len as u64 + 1)) as u32;
                        js[i] = a.min(b);
                        je[i] = a.max(b);
                    }
                }
                // the masked max per row, as step 2 computes it (sometimes an arbitrary value)
                let mut mxs = [f32::NEG_INFINITY; RB];
                for i in 0..RB {
                    for j in js[i] as usize..je[i] as usize {
                        mxs[i] = mxs[i].max(lg[j * RB + i]);
                    }
                    if next() % 7 == 0 {
                        mxs[i] = ((next() % 2001) as f32 - 1000.0) / 100.0;
                    }
                }
                let mut a = lg.clone();
                let mut b = lg.clone();
                unsafe {
                    let (ms, zs) = weights_rows(a.as_mut_ptr(), len, &mxs, &js, &je, nlive, expf_ref);
                    let z4: [f32; RB] = std::mem::transmute(weights4(b.as_mut_ptr(), len, vld1q_f32(mxs.as_ptr()), vld1q_u32(js.as_ptr()), vld1q_u32(je.as_ptr())));
                    for i in 0..nlive {
                        assert!(same(zs[i], z4[i]) && ms[i].to_bits() == mxs[i].to_bits(), "len={len} trial={trial} row {i}: z {} vs {}", zs[i], z4[i]);
                    }
                }
                for k in 0..len * RB {
                    assert!(same(a[k], b[k]), "len={len} trial={trial} key {} row {}: {} vs {}", k / RB, k % RB, a[k], b[k]);
                }
            }
        }
    }
}
