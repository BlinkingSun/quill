//! Inkling2 DSpark drafter (llama.cpp `graph_inkling2` + `build_inkling2_head`).
//!
//! The target forward records layer inputs. `draft` injects those features into a
//! context K/V cache, runs one noncausal block, and samples a Markov chain on top.
//! Tensor-parallel splits match the target: row-parallel Q/K/V/gate/up/output,
//! column-parallel wo/down with one all-reduce of the partials.
//!
//! Two implementations of the block + Markov chain (see [`DraftPath`]): the reference one and
//! the fast one (default). The fast path keeps the model and changes only the drafter's own
//! rounding: a low-rank Markov correction (`W_out * hidden_out` precomputed at load), NVFP4
//! candidate scoring with exact Q8_0 rescoring of the top candidates, vectorized attention,
//! pipelined all-reduces, and a last block layer that only finishes the rows the chain reads.
//! Every proposal is verified by the target, so greedy output is unchanged either way.
//!
//! Sampled sequences (w19, [`Drafter::draft_sampled`]): instead of the argmax, each drafted
//! position samples the drafter's own candidate row (the global top [`SAMPLE_CANDIDATES`] by
//! softcapped score, sorted by score desc, id asc) with `sample_token`'s rule and the uniform the
//! verify will draw at that column (quantile coupling). The target side is unchanged, so output
//! still equals plain sampling whatever is proposed; the Markov chain conditions on the sampled
//! token's row, which rides in the gather when the token is among its owner's top
//! `sample_rows` candidates and costs one more small all-gather otherwise.

use super::ops::pmm;
use super::session::{DraftDraw, Session};
use super::spec::sample_token;
use super::Weights;
use crate::comm::Comm;
use crate::gguf::{Gguf, Header, Meta};
use crate::kernels::{rms_norm, sigmoid, Xq};
use crate::loader::{self, Loader};
use crate::mat::{dequant_row, Fmt, Mat};
use anyhow::{bail, Result};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct DraftConfig {
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_ff: usize,
    pub n_rot: usize,
    pub vocab_padded: usize,
    pub vocab_unpadded: usize,
    pub markov_rank: usize,
    pub block_size: usize,
    /// Effective SWA window. The GGUF stores one less; [`DraftConfig::from_header`] adds it.
    pub n_swa: usize,
    pub swa: Vec<bool>,
    pub target_layers: Vec<u32>,
    pub eps: f32,
    pub softcap: f32,
    pub rope_base: f32,
    pub rope_scale: f32,
    pub sample_from_anchor: bool,
    pub causal: bool,
}

fn meta_bool(h: &Header, key: &str, default: bool) -> bool {
    match h.meta.get(key) {
        None => default,
        Some(Meta::Bool(v)) => *v,
        Some(m) => match m.as_u64() {
            Some(v) => v != 0,
            None => match m.as_str() {
                Some("true") | Some("1") => true,
                Some("false") | Some("0") => false,
                _ => default,
            },
        },
    }
}

impl DraftConfig {
    pub fn from_header(h: &Header) -> Result<DraftConfig> {
        let arch = h.meta.get("general.architecture").and_then(|m| m.as_str()).unwrap_or("");
        if arch != "dflash" {
            bail!("expected architecture dflash, got {arch}");
        }
        let k = |s: &str| format!("dflash.{s}");
        let n_layer = h.u64(&k("block_count"))? as usize;
        let n_embd = h.u64(&k("embedding_length"))? as usize;
        let heads = h.arr_u64(&k("attention.head_count"))?;
        let heads_kv = h.arr_u64(&k("attention.head_count_kv"))?;
        if heads.is_empty() || heads_kv.is_empty() {
            bail!("missing head counts");
        }
        if heads.iter().any(|&x| x != heads[0]) || heads_kv.iter().any(|&x| x != heads_kv[0]) {
            bail!("non-uniform head counts are not supported");
        }
        let n_head = heads[0] as usize;
        let n_head_kv = heads_kv[0] as usize;
        let head_dim = h.u64(&k("attention.key_length"))? as usize;
        let value_dim = h.u64(&k("attention.value_length"))? as usize;
        if value_dim != head_dim || head_dim == 0 || head_dim % 2 != 0 {
            bail!("draft head dim {head_dim} / value dim {value_dim} is not a usable pair");
        }
        let n_ff = h.u64(&k("feed_forward_length"))? as usize;
        let n_swa_raw = h.u64(&k("attention.sliding_window"))? as usize;
        if n_swa_raw == 0 {
            bail!("draft sliding window is 0");
        }
        let swa: Vec<bool> = h.arr_u64(&k("attention.sliding_window_pattern"))?.iter().map(|&v| v != 0).collect();
        if swa.len() != n_layer {
            bail!("sliding window pattern length {} != {n_layer}", swa.len());
        }
        let block_size = h.u64(&k("block_size"))? as usize;
        if block_size != 8 {
            bail!("Inkling2 DSpark block_size is {block_size}, expected 8");
        }
        let markov_rank = h.u64(&k("dspark.markov_rank"))? as usize;
        if markov_rank == 0 || markov_rank > n_embd {
            bail!("invalid markov rank {markov_rank}");
        }
        let target_layers: Vec<u32> = h.arr_u64(&k("target_layers"))?.iter().map(|&v| v as u32).collect();
        if target_layers.len() < 2 || target_layers.windows(2).any(|w| w[0] >= w[1]) {
            bail!("target_layers must be strictly increasing and at least length 2");
        }
        let vocab_padded = h.u64(&k("vocab_size"))? as usize;
        let vocab_unpadded = h.u64(&k("vocab_size_unpadded"))? as usize;
        // Token ids travel through an f32 all-gather. Integers above 2^24 are not exact.
        if vocab_unpadded == 0 || vocab_unpadded > vocab_padded || vocab_unpadded > (1 << 24) {
            bail!("invalid vocab {vocab_unpadded}/{vocab_padded}");
        }
        let eps = h.f32(&k("attention.layer_norm_rms_epsilon"))?;
        let softcap = h.f32(&k("final_logit_softcapping"))?;
        if !eps.is_finite() || eps <= 0.0 || !softcap.is_finite() || softcap <= 0.0 {
            bail!("invalid rms eps {eps} or softcap {softcap}");
        }
        let n_rot = h.u64(&k("rope.dimension_count")).unwrap_or(head_dim as u64) as usize;
        if n_rot != head_dim {
            bail!("draft rope dim {n_rot} != head dim {head_dim}");
        }
        if n_head_kv == 0 || n_head % n_head_kv != 0 || n_ff == 0 || n_embd == 0 || n_layer == 0 {
            bail!("invalid draft attention dimensions");
        }
        let ntarget = target_layers.len();
        let fuse = h.info("dspark_fuse.weight")?;
        if fuse.dims.len() != 2 || fuse.dims[0] != ntarget || fuse.dims[1] != n_layer + 1 {
            bail!("dspark_fuse.weight shape {:?}, expected [{ntarget}, {}]", fuse.dims, n_layer + 1);
        }
        let joint = h.info("joint_proj.weight")?;
        let jin = 2 * markov_rank + 2 * n_embd;
        let jout = 3 * markov_rank;
        if joint.dims.len() != 2 || joint.dims[0] != jin || joint.dims[1] != jout {
            bail!("joint_proj.weight shape {:?}, expected [{jin}, {jout}]", joint.dims);
        }
        let qn = h.info("blk.0.attn_q_norm.weight")?;
        if qn.dims.iter().product::<usize>() != head_dim {
            bail!("attn_q_norm length {:?}, expected {head_dim}", qn.dims);
        }
        Ok(DraftConfig {
            n_embd,
            n_layer,
            n_head,
            n_head_kv,
            head_dim,
            n_ff,
            n_rot,
            vocab_padded,
            vocab_unpadded,
            markov_rank,
            block_size,
            n_swa: n_swa_raw + 1,
            swa,
            target_layers,
            eps,
            softcap,
            rope_base: h.f32(&k("rope.freq_base"))?,
            rope_scale: h.f32_or(&k("rope.freq_scale"), 1.0),
            sample_from_anchor: meta_bool(h, "dflash.sample_from_anchor", true),
            causal: meta_bool(h, "dflash.attention.causal", true),
        })
    }
}

/// Every tensor payload lies inside the mmap. A short download still has a readable header.
pub fn draft_body_complete(g: &Gguf) -> bool {
    let len = g.mmap.len();
    g.h.tensors.values().all(|t| {
        let (be, bb) = t.ty.block();
        if be == 0 {
            return false;
        }
        let nbytes = t.n_elements() / be * bb;
        g.h.data_start.saturating_add(t.offset).saturating_add(nbytes) <= len
    })
}

struct DraftLayer {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    dflare_norm: Vec<f32>,
    wq: Mat,
    wk: Mat,
    wv: Mat,
    wo: Mat,
    k_ctx: Mat,
    v_ctx: Mat,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    k_ctx_norm: Vec<f32>,
    ffn_gate: Mat,
    ffn_up: Mat,
    ffn_down: Mat,
}

pub struct DraftWeights {
    pub cfg: DraftConfig,
    pub rank: usize,
    pub nranks: usize,
    layers: Vec<DraftLayer>,
    mask_embd: Vec<f32>,
    output_norm: Vec<f32>,
    dspark_norm: Vec<f32>,
    /// Row-major `(n_layer + 1) * ntarget`.
    fuse: Vec<f32>,
    markov_w1: Mat,
    joint: Mat,
    joint_bias: Vec<f32>,
    hidden_out: Mat,
    hidden_bias: Vec<f32>,
}

impl DraftWeights {
    pub fn load(ld: &Loader, rank: usize, nranks: usize) -> Result<DraftWeights> {
        let cfg = DraftConfig::from_header(ld.header())?;
        if nranks == 0 || rank >= nranks {
            bail!("draft rank {rank} of {nranks}");
        }
        let gqa = cfg.n_head / cfg.n_head_kv;
        if cfg.n_head % nranks != 0 || cfg.n_head_kv % nranks != 0 || cfg.n_ff % nranks != 0 || cfg.vocab_padded % nranks != 0 {
            bail!("draft split is not divisible by {nranks} ranks");
        }
        if (cfg.n_head / nranks) % gqa != 0 {
            bail!("local query heads are not a multiple of gqa {gqa}");
        }
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            layers.push(load_layer(ld, il, &cfg, rank, nranks)?);
        }
        let ntarget = cfg.target_layers.len();
        let fuse = ld.f32("dspark_fuse.weight")?;
        if fuse.len() != (cfg.n_layer + 1) * ntarget {
            bail!("fuse len {}", fuse.len());
        }
        let mask_embd = ld.f32("mask_embd.weight")?;
        let output_norm = ld.f32("output_norm.weight")?;
        let dspark_norm = ld.f32("dspark_norm.weight")?;
        if mask_embd.len() != cfg.n_embd || output_norm.len() != cfg.n_embd || dspark_norm.len() != cfg.n_embd {
            bail!("draft norm width does not match n_embd");
        }
        let v0 = rank * cfg.vocab_padded / nranks;
        let v1 = (rank + 1) * cfg.vocab_padded / nranks;
        let markov_w1 = ld.slice("markov_w1.weight", None, &[(v0, v1)], None)?;
        if markov_w1.cols != cfg.markov_rank || markov_w1.rows != cfg.vocab_padded / nranks {
            bail!("markov_w1 is {}x{}, expected {}x{}", markov_w1.rows, markov_w1.cols, cfg.vocab_padded / nranks, cfg.markov_rank);
        }
        let joint = ld.whole("joint_proj.weight")?;
        let joint_bias = ld.f32("joint_proj.bias")?;
        let hidden_out = ld.whole("dspark_hidden_out.weight")?;
        let hidden_bias = ld.f32("dspark_hidden_out.bias")?;
        if joint.rows != 3 * cfg.markov_rank || joint.cols != 2 * cfg.markov_rank + 2 * cfg.n_embd {
            bail!("joint_proj is {}x{}", joint.rows, joint.cols);
        }
        if joint_bias.len() != 3 * cfg.markov_rank || hidden_bias.len() != cfg.n_embd {
            bail!("draft head bias width");
        }
        if hidden_out.rows != cfg.n_embd || hidden_out.cols != cfg.markov_rank {
            bail!("hidden_out is {}x{}", hidden_out.rows, hidden_out.cols);
        }
        Ok(DraftWeights {
            cfg,
            rank,
            nranks,
            layers,
            mask_embd,
            output_norm,
            dspark_norm,
            fuse,
            markov_w1,
            joint,
            joint_bias,
            hidden_out,
            hidden_bias,
        })
    }

    /// F32 test double of the loader split. `self` is the unsharded (nranks = 1) weight set.
    #[cfg(test)]
    fn sliced(&self, rank: usize, nranks: usize) -> DraftWeights {
        assert_eq!(self.nranks, 1);
        let cfg = self.cfg.clone();
        let layers = self
            .layers
            .iter()
            .map(|l| DraftLayer {
                attn_norm: l.attn_norm.clone(),
                ffn_norm: l.ffn_norm.clone(),
                dflare_norm: l.dflare_norm.clone(),
                wq: rows_of(&l.wq, rank, nranks),
                wk: rows_of(&l.wk, rank, nranks),
                wv: rows_of(&l.wv, rank, nranks),
                wo: cols_of(&l.wo, rank, nranks),
                k_ctx: rows_of(&l.k_ctx, rank, nranks),
                v_ctx: rows_of(&l.v_ctx, rank, nranks),
                q_norm: l.q_norm.clone(),
                k_norm: l.k_norm.clone(),
                k_ctx_norm: l.k_ctx_norm.clone(),
                ffn_gate: rows_of(&l.ffn_gate, rank, nranks),
                ffn_up: rows_of(&l.ffn_up, rank, nranks),
                ffn_down: cols_of(&l.ffn_down, rank, nranks),
            })
            .collect();
        DraftWeights {
            cfg,
            rank,
            nranks,
            layers,
            mask_embd: self.mask_embd.clone(),
            output_norm: self.output_norm.clone(),
            dspark_norm: self.dspark_norm.clone(),
            fuse: self.fuse.clone(),
            markov_w1: rows_of(&self.markov_w1, rank, nranks),
            joint: self.joint.clone(),
            joint_bias: self.joint_bias.clone(),
            hidden_out: self.hidden_out.clone(),
            hidden_bias: self.hidden_bias.clone(),
        }
    }
}

fn load_layer(ld: &Loader, il: usize, cfg: &DraftConfig, rank: usize, nranks: usize) -> Result<DraftLayer> {
    let p = format!("blk.{il}");
    let hd = cfg.head_dim;
    let q_rows = cfg.n_head * hd;
    let kv_rows = cfg.n_head_kv * hd;
    let q0 = rank * q_rows / nranks;
    let q1 = (rank + 1) * q_rows / nranks;
    let k0 = rank * kv_rows / nranks;
    let k1 = (rank + 1) * kv_rows / nranks;
    let f0 = rank * cfg.n_ff / nranks;
    let f1 = (rank + 1) * cfg.n_ff / nranks;
    let d = cfg.n_embd;
    let q_norm = ld.f32(&format!("{p}.attn_q_norm.weight"))?;
    let k_norm = ld.f32(&format!("{p}.attn_k_norm.weight"))?;
    let k_ctx_norm = ld.f32(&format!("{p}.attn_k_ctx_norm.weight"))?;
    if q_norm.len() != hd || k_norm.len() != hd || k_ctx_norm.len() != hd {
        bail!("{p} per-head norm is not head_dim {hd}");
    }
    Ok(DraftLayer {
        attn_norm: ld.f32(&format!("{p}.attn_norm.weight"))?,
        ffn_norm: ld.f32(&format!("{p}.ffn_norm.weight"))?,
        dflare_norm: ld.f32(&format!("{p}.dflare_norm.weight"))?,
        wq: ld.slice(&format!("{p}.attn_q.weight"), None, &[(q0, q1)], None)?,
        wk: ld.slice(&format!("{p}.attn_k.weight"), None, &[(k0, k1)], None)?,
        wv: ld.slice(&format!("{p}.attn_v.weight"), None, &[(k0, k1)], None)?,
        wo: ld.slice(&format!("{p}.attn_output.weight"), None, &[(0, d)], Some((q0, q1)))?,
        k_ctx: ld.slice(&format!("{p}.attn_k_ctx.weight"), None, &[(k0, k1)], None)?,
        v_ctx: ld.slice(&format!("{p}.attn_v_ctx.weight"), None, &[(k0, k1)], None)?,
        q_norm,
        k_norm,
        k_ctx_norm,
        ffn_gate: ld.slice(&format!("{p}.ffn_gate.weight"), None, &[(f0, f1)], None)?,
        ffn_up: ld.slice(&format!("{p}.ffn_up.weight"), None, &[(f0, f1)], None)?,
        ffn_down: ld.slice(&format!("{p}.ffn_down.weight"), None, &[(0, d)], Some((f0, f1)))?,
    })
}

pub fn write_draft_shards(g: &Gguf, nranks: usize, out: &Path, only: Option<usize>) -> Result<()> {
    std::fs::create_dir_all(out)?;
    for r in 0..nranks {
        if only.is_some_and(|o| o != r) {
            continue;
        }
        let ld = Loader::recording(g);
        drop(DraftWeights::load(&ld, r, nranks)?);
        let mats = ld.take_recording();
        let f = out.join(format!("draft-{r}-of-{nranks}.dqsh"));
        let bytes = loader::write_shard(&f, g, r, nranks, &mats)?;
        eprintln!("{}: {} matrices, {:.2} GB", f.display(), mats.len(), bytes as f64 / 1e9);
    }
    Ok(())
}

/// Target-layer inputs captured by the forward hook. Off unless [`FeatureStore::enable`] ran.
/// Positions are the token index at the start of the step (`Item.pos`). Rollback keeps `p < pos`,
/// matching `Seq::rollback`, which truncates the token list to `pos`.
///
/// w24: one row per position (every target layer of that position in one allocation, filled
/// as the forward reaches each layer) instead of a map of per-layer vectors, and
/// [`FeatureStore::prune`] drops rows no later draft can read. Reads are unchanged: a row
/// missing any layer reads as absent, exactly as a missing map entry did.
#[derive(Clone, Default)]
pub struct FeatureStore {
    capture: bool,
    ids: Vec<u32>,
    slots: Vec<BTreeMap<usize, FeatRow>>,
    /// Lowest position written or discarded since the drafter last consumed it.
    dirty: Vec<usize>,
}

/// All target layers of one position: `data` holds `ids.len()` vectors of one width, in
/// `ids` order; bit j of `have` is set once layer `ids[j]` was recorded.
#[derive(Clone)]
struct FeatRow {
    have: u32,
    width: usize,
    data: Box<[f32]>,
}

/// Bytes of one stored row besides its payload: the row struct in its B-tree node (key +
/// value, nodes about two-thirds full) and the allocator's header on the payload box.
const FEAT_ROW_OVERHEAD: usize = (8 + std::mem::size_of::<FeatRow>()) * 3 / 2 + 16;

impl FeatureStore {
    pub fn enable(&mut self, ids: &[u32]) {
        assert!(ids.len() <= 32, "feature store holds at most 32 target layers");
        self.capture = true;
        self.ids = ids.to_vec();
    }

    pub fn capture(&self) -> bool {
        self.capture
    }

    pub fn wants(&self, il: usize) -> bool {
        self.capture && self.ids.iter().any(|&id| id as usize == il)
    }

    pub fn record(&mut self, slot: u32, pos: usize, layer: usize, h: &[f32]) {
        let Some(j) = self.ids.iter().position(|&id| id as usize == layer) else {
            return;
        };
        let n = self.ids.len();
        let i = self.grow(slot);
        self.dirty[i] = self.dirty[i].min(pos);
        let row = self.slots[i].entry(pos).or_insert_with(|| FeatRow { have: 0, width: h.len(), data: vec![0f32; n * h.len()].into_boxed_slice() });
        if row.width != h.len() {
            // A different width than this row's first layer: keep only this layer (the old
            // map stored each layer separately; a mixed-width row can never be read whole).
            *row = FeatRow { have: 0, width: h.len(), data: vec![0f32; n * h.len()].into_boxed_slice() };
        }
        row.data[j * row.width..(j + 1) * row.width].copy_from_slice(h);
        row.have |= 1 << j;
    }

    /// Feature vectors in `target_layers` order. `None` when any id is missing.
    pub fn snapshot(&self, slot: u32, pos: usize) -> Option<Vec<Vec<f32>>> {
        if self.ids.is_empty() {
            return None;
        }
        let row = self.slots.get(slot as usize)?.get(&pos)?;
        let n = self.ids.len();
        if row.have != (u32::MAX >> (32 - n)) {
            return None;
        }
        Some(row.data.chunks(row.width).map(|c| c.to_vec()).collect())
    }

    pub fn rollback(&mut self, slot: u32, pos: usize) {
        let i = slot as usize;
        if let Some(m) = self.slots.get_mut(i) {
            // `split_off` drops keys `>= pos`. The token at `pos` is the first discarded one.
            m.split_off(&pos);
        }
        if i < self.dirty.len() {
            self.dirty[i] = self.dirty[i].min(pos);
        }
    }

    pub fn reset_slot(&mut self, slot: u32) {
        let i = self.grow(slot);
        self.slots[i].clear();
        self.dirty[i] = 0;
    }

    /// Drop the rows of `slot` that no later draft call can read (w24). The drafter reads a
    /// row in exactly two ways: as the anchor (`pos - 1` of the sequence when it drafts) and
    /// as catch-up context, the rows from the dirty mark (lowest position written or rolled
    /// back since its last call) up to the anchor. Rows below the dirty mark were turned into
    /// drafter K/V by an earlier call, and a rollback never brings them back: it only lowers
    /// the mark to its target, and the next call injects from there. So the rows a draft can
    /// still read are those at or above `min(keep_from, dirty)` (the caller passes the lowest
    /// anchor any reachable rollback target gives: the current end, or inside the last step)
    /// and the anchors of the remaining checkpoints, `anchors`. Everything else goes, and the
    /// drafter's reads stay exactly what they were.
    pub fn prune(&mut self, slot: u32, keep_from: usize, anchors: &[usize]) {
        let i = slot as usize;
        let Some(m) = self.slots.get_mut(i) else {
            return;
        };
        let lo = keep_from.min(self.dirty.get(i).copied().unwrap_or(0));
        let Some((&first, _)) = m.first_key_value() else {
            return;
        };
        if first >= lo {
            return;
        }
        let mut keep = m.split_off(&lo);
        for &a in anchors {
            if a < lo {
                if let Some(r) = m.remove(&a) {
                    keep.insert(a, r);
                }
            }
        }
        *m = keep;
    }

    /// w26 fork: `dst` gets the rows of `src` that a draft of a sequence forked at `pos` can
    /// read below `pos` (the rest of its rows it records itself): the anchor `pos - 1` and every
    /// row `src` has not handed to its drafter yet (from its dirty mark up). `dst`'s dirty mark
    /// is `src`'s, capped at `pos`, so the fork's first draft re-injects exactly the rows `src`'s
    /// drafter never turned into context K/V and takes the K/V below that mark from the copy of
    /// `src`'s drafter cache ([`Drafter::fork`]).
    pub fn fork(&mut self, dst: u32, src: u32, pos: usize) {
        let (d, s) = (self.grow(dst), self.grow(src));
        let sd = self.dirty[s];
        let lo = sd.min(pos.saturating_sub(1));
        let rows: BTreeMap<usize, FeatRow> = self.slots[s].range(lo..pos).map(|(&p, r)| (p, r.clone())).collect();
        self.slots[d] = rows;
        self.dirty[d] = sd.min(pos);
    }

    /// Rows [`FeatureStore::fork`] would copy from `src` at `pos` (admission estimate).
    pub fn fork_rows(&self, src: u32, pos: usize) -> usize {
        let i = src as usize;
        let sd = self.dirty.get(i).copied().unwrap_or(usize::MAX);
        self.slots.get(i).map_or(0, |m| m.range(sd.min(pos.saturating_sub(1))..pos).count())
    }

    /// Bytes held for `slot` (rows plus their map and allocator overhead).
    pub fn slot_bytes(&self, slot: u32) -> usize {
        // Rows of one store share their width (the model's hidden size), so one row's size
        // times the count is the total, without walking a long prefill's rows every step.
        self.slots.get(slot as usize).and_then(|m| m.values().next().map(|r| m.len() * (r.data.len() * 4 + FEAT_ROW_OVERHEAD))).unwrap_or(0)
    }

    /// Bytes one complete row of `width`-wide vectors takes (admission estimate).
    pub fn row_bytes(&self, width: usize) -> usize {
        self.ids.len() * width * 4 + FEAT_ROW_OVERHEAD
    }

    /// Positions held for `slot`, ascending (tests and the w24 measurement).
    pub fn positions(&self, slot: u32) -> Vec<usize> {
        self.slots.get(slot as usize).map(|m| m.keys().copied().collect()).unwrap_or_default()
    }

    pub(crate) fn take_dirty(&mut self, slot: u32) -> usize {
        let i = slot as usize;
        if i >= self.dirty.len() {
            return usize::MAX;
        }
        let d = self.dirty[i];
        self.dirty[i] = usize::MAX;
        d
    }

    fn grow(&mut self, slot: u32) -> usize {
        let i = slot as usize;
        if self.slots.len() <= i {
            self.slots.resize_with(i + 1, BTreeMap::new);
        }
        if self.dirty.len() <= i {
            self.dirty.resize(i + 1, usize::MAX);
        }
        i
    }
}

pub trait Drafter {
    fn draft(&mut self, s: &mut Session, comm: &mut dyn Comm, slot: u32, last: u32, gamma: usize) -> Vec<u32>;
    /// Draft for a sampled sequence (w19). `draw` is rank 0's peek at the request's RNG state and
    /// its sampling parameters, bit-identical on every rank. A drafter that can sample proposes
    /// position i by sampling its own distribution with the (i+1)-th draw from `draw.rng` (the
    /// draw the verify's column i consumes) and `sample_token`'s rule; it never advances the
    /// request's RNG. Every rank must return the same tokens. Default: the `draft` proposal.
    fn draft_sampled(&mut self, s: &mut Session, comm: &mut dyn Comm, slot: u32, last: u32, gamma: usize, draw: &DraftDraw) -> Vec<u32> {
        let _ = draw;
        self.draft(s, comm, slot, last, gamma)
    }
    fn accept(&mut self, slot: u32, n: usize, next: u32);
    fn reset(&mut self, slot: u32);
    /// Inject missing context rows after verify so the next `draft` does not pay catch-up.
    fn maintain_context(&mut self, _s: &Session, _comm: &mut dyn Comm, _slot: u32) {}
    fn set_bench_profile(&mut self, _on: bool) {}
    fn take_draft_cost(&mut self) -> Option<(f64, f64, u64)> {
        None
    }
    fn bench_report(&self) -> Option<String> {
        None
    }
    /// Recording hook: the drafter's score (global best softcapped logit) of each token the
    /// last `draft` call proposed, when the drafter has one. Read-only; never changes a draft.
    fn draft_scores(&self) -> Vec<f32> {
        Vec::new()
    }
    /// Sampled drafting diagnostics (w19): Markov-chain steps of sampled calls so far and those
    /// whose token's row was not carried in the gather (one extra all-gather each).
    fn sample_row_stats(&self) -> (u64, u64) {
        (0, 0)
    }
    /// The candidate row of each position of the last sampled `draft_sampled` call (w19
    /// diagnostics, `QUILL_DRAFT_CALIB`). Empty for drafters without one.
    fn draft_rows(&self) -> Vec<Vec<(f32, u32)>> {
        Vec::new()
    }
    /// Bytes of this drafter's own per-slot state (w24 accounting; DSpark: its context K/V).
    fn mem_bytes(&self, _slot: u32) -> usize {
        0
    }
    /// w26 [`StepOp::Fork`](crate::model::StepOp): `dst` starts from `src`'s state at position
    /// `pos` (`src` unchanged). Every rank calls it at the same point of the same op list.
    fn fork(&mut self, _dst: u32, _src: u32, _pos: usize) {}
}

/// Bytes of one drafter context K/V entry besides its two payload vectors: key, the pair of
/// Vec headers in a B-tree node about two-thirds full, and two allocator headers.
const CTX_ENTRY_OVERHEAD: usize = (8 + 48) * 3 / 2 + 2 * 16;

/// Sub-phases of one draft call, in milliseconds (rank-local wall time; a collective's time
/// includes waiting for the slowest rank).
pub const DRAFT_PHASES: [&str; 12] = ["qkv", "rope+kv", "attn", "wo", "ar-attn", "ffn", "ar-ffn", "head", "mk-joint", "mk-corr", "mk-argmax", "mk-comm"];
const PH_QKV: usize = 0;
const PH_ROPE: usize = 1;
const PH_ATTN: usize = 2;
const PH_WO: usize = 3;
const PH_AR1: usize = 4;
const PH_FFN: usize = 5;
const PH_AR2: usize = 6;
const PH_HEAD: usize = 7;
const PH_JOINT: usize = 8;
const PH_CORR: usize = 9;
const PH_ARGMAX: usize = 10;
const PH_COMM: usize = 11;

#[derive(Clone, Debug, Default)]
pub struct DraftCallProfile {
    pub inject_ms: f64,
    pub block_ms: f64,
    pub markov_ms: f64,
    pub inject_rows: u64,
    pub block_rows: usize,
    pub comm_calls: u64,
    pub comm_bytes: u64,
    pub ph: [f64; 12],
}

/// Which Markov/block implementation a draft call runs.
/// `Fast`: low-rank Markov correction, merged collectives, vectorized attention (default).
/// `Ref`: the original implementation (full output-head GEMV per Markov step).
/// `Check`: both on the same inputs; proposes `Fast`'s tokens and counts agreement with `Ref`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftPath {
    Fast,
    Ref,
    Check,
}

impl DraftPath {
    fn code(self) -> u32 {
        match self {
            DraftPath::Fast => 0,
            DraftPath::Ref => 1,
            DraftPath::Check => 2,
        }
    }
    fn from_code(c: u32) -> DraftPath {
        match c {
            1 => DraftPath::Ref,
            2 => DraftPath::Check,
            _ => DraftPath::Fast,
        }
    }
    /// `QUILL_DRAFT_PATH=fast|ref|check`. Rank 0's value is adopted by every rank at the first
    /// draft call (the paths run different collectives).
    fn from_env() -> DraftPath {
        match std::env::var("QUILL_DRAFT_PATH").as_deref() {
            Ok("ref") => DraftPath::Ref,
            Ok("check") => DraftPath::Check,
            _ => DraftPath::Fast,
        }
    }
}

/// Fast-vs-reference draft agreement (Check mode). A position counts until the first mismatch:
/// later proposals condition on the earlier tokens, so they are not comparable after it.
#[derive(Clone, Debug, Default)]
pub struct DraftAgreement {
    pub calls: u64,
    pub identical: u64,
    pub first_same: u64,
    pub pos_cmp: u64,
    pub pos_same: u64,
}

impl DraftAgreement {
    fn note(&mut self, reference: &[u32], fast: &[u32]) {
        self.calls += 1;
        if reference == fast {
            self.identical += 1;
        }
        if reference.first().is_some() && reference.first() == fast.first() {
            self.first_same += 1;
        }
        for (a, b) in reference.iter().zip(fast) {
            self.pos_cmp += 1;
            if a != b {
                break;
            }
            self.pos_same += 1;
        }
    }
    pub fn line(&self) -> String {
        format!(
            "draft agreement fast vs ref: calls={} identical={} ({:.1}%) first_token_same={} ({:.1}%) positions {}/{} ({:.2}%)",
            self.calls,
            self.identical,
            100.0 * self.identical as f64 / self.calls.max(1) as f64,
            self.first_same,
            100.0 * self.first_same as f64 / self.calls.max(1) as f64,
            self.pos_same,
            self.pos_cmp,
            100.0 * self.pos_same as f64 / self.pos_cmp.max(1) as f64
        )
    }
}

/// Precomputed tensors of the fast Markov head.
///
/// The Markov correction logits are `W_out * (hidden_out * latent + hidden_bias)`. With
/// `M = W_out * hidden_out` (vocab rows x markov_rank) and `c = W_out * hidden_bias`, a Markov
/// step reads M (13.7 MB as Q8_0 per rank) instead of the whole output-head slice (123 MB).
/// This only changes the drafter's rounding; every proposal is still verified by the target.
struct FastHead {
    /// `joint_proj` columns `[state, w1]`, the per-step part.
    joint_sw: Mat,
    /// `joint_proj` columns `[hidden, context]`, batched once per call over the drafted positions.
    joint_hc: Mat,
    /// `dspark_hidden_out` with f32 activations (NEON BF16W path) for the step-0 correction.
    hidden_out: Mat,
    lr_m: Mat,
    lr_c: Vec<f32>,
    /// NVFP4 (Nv8) copy of this rank's output-head rows, half the bytes of Q8_0. It only
    /// ranks candidates: the top [`HEAD_CANDIDATES`] are rescored with the exact Q8_0 rows, so
    /// the drafted token is the exact head's argmax whenever that token is among them.
    head_nv8: Option<Mat>,
    /// NVFP4 copy of M (built with `head_nv8`): ranks Markov-step candidates, which are then
    /// rescored with the Q8_0 rows of both M and the head.
    lr_nv8: Option<Mat>,
}

/// Candidates per rank rescored exactly after the NVFP4 pass.
const HEAD_CANDIDATES: usize = 64;

/// Sampled drafting (w19): the drafter's candidate row is its global top this many tokens by
/// softcapped score (each rank sends its own top this many; the merge keeps the global top).
/// Equal to [`HEAD_CANDIDATES`], so the approximate head rescores exactly the tokens it sends.
pub(crate) const SAMPLE_CANDIDATES: usize = 64;

/// Markov rows each rank carries in a sampled step's gather (its top candidates' rows): the
/// sampled token's row is then usually there; otherwise its owner sends it in one more
/// all-gather. `QUILL_DRAFT_ROWS` overrides (rank 0's value is adopted with the path).
const SAMPLE_ROWS_DEFAULT: usize = 2;

/// Fixed draw of the draft bench's sampled calls (path code bit 4): T 1.0, top_p 1.0.
const BENCH_DRAW: DraftDraw = DraftDraw { rng: 0x9e37_79b9_7f4a_7c15, temperature: 1.0, top_p: 1.0, top_k: 0, cut: 0.0 };

/// Score order of a sampled draft row, as the target orders its candidates: score desc, id asc.
fn cand_order(a: &(f32, u32), b: &(f32, u32)) -> std::cmp::Ordering {
    b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1))
}

/// One xorshift64 step, exactly as `sample_token` advances the request RNG.
fn xorshift(rng: &mut u64) {
    *rng ^= *rng << 13;
    *rng ^= *rng >> 7;
    *rng ^= *rng << 17;
}

/// The sampled proposal for one column: `sample_token` over the drafter's row with the
/// column's draw. The verify draws exactly once per column (its rows always hold several
/// candidates), so a degenerate row still consumes one draw to keep later columns aligned.
pub(crate) fn draft_pick(row: &[(f32, u32)], dr: &DraftDraw, rng: &mut u64) -> u32 {
    if row.len() <= 1 {
        xorshift(rng);
        return row.first().map_or(0, |c| c.1);
    }
    sample_token(row, dr.temperature, dr.top_p, dr.top_k as usize, rng)
}

/// Probability of `tok` under `sample_token`'s distribution over `row` at the draw's parameters
/// (the same arithmetic: softmax at the temperature over the first top_k, top_p prefix,
/// renormalised): the drafter's confidence in its proposal, read by the draw's cut. A pure
/// function of the row, so every rank gets the same value.
pub(crate) fn pick_prob(row: &[(f32, u32)], dr: &DraftDraw, tok: u32) -> f64 {
    if row.len() <= 1 {
        return 1.0;
    }
    let k = if dr.top_k > 0 { (dr.top_k as usize).min(row.len()) } else { row.len() };
    let mx = row[0].0;
    let mut probs: Vec<f64> = row[..k].iter().map(|x| (((x.0 - mx) / dr.temperature) as f64).exp()).collect();
    let z: f64 = probs.iter().sum();
    probs.iter_mut().for_each(|x| *x /= z);
    let mut keep = probs.len();
    if dr.top_p < 1.0 {
        let mut acc = 0.0;
        for (i, &q) in probs.iter().enumerate() {
            acc += q;
            if acc >= dr.top_p as f64 {
                keep = i + 1;
                break;
            }
        }
    }
    let z2: f64 = probs[..keep].iter().sum();
    row[..keep].iter().position(|c| c.1 == tok).map_or(0.0, |i| probs[i] / z2)
}

/// The merged candidate row of a sampled gather: every rank's `k` (score, id) pairs at the start
/// of its `stride`-float block, padding (non-finite scores) dropped, sorted by [`cand_order`],
/// cut to the global top `k`. A pure function of the gathered floats: the same on every rank.
fn merge_row(all: &[f32], nranks: usize, stride: usize, k: usize) -> Vec<(f32, u32)> {
    let mut row: Vec<(f32, u32)> = Vec::with_capacity(nranks * k);
    for r in 0..nranks {
        for j in 0..k {
            let sc = all[r * stride + 2 * j];
            if sc.is_finite() {
                row.push((sc, all[r * stride + 2 * j + 1] as u32));
            }
        }
    }
    row.sort_by(cand_order);
    row.truncate(k);
    row
}

/// Pool threads per draft phase (0 = leave the pool as the last forward set it). Pi 5
/// measurements (w10 draft bench, ms): block GEMMs over 8 tokens per layer 2.38 at 3 threads,
/// 2.14 at 4; the NVFP4 head is compute-bound (3 tokens: 7.16 / 5.89 / 6.25 at 2 / 3 / 4
/// threads; 5 tokens: 10.02 / 7.24 / 6.81); the Q8_0 head and the M GEMV are DRAM-bound and
/// fastest on 2 (Q8_0 head x3: 9.05 / 10.17 / 11.21; M: 0.90 / 1.14 / 1.10).
/// `QUILL_DRAFT_T=block,attn,head,head_wide,lr,lr_nv` overrides (timing only, never changes bits).
#[derive(Clone, Copy, Debug)]
struct DraftThreads {
    block: usize,
    attn: usize,
    /// Head pass over at most 4 columns / more than 4 (NVFP4 or Q8_0 head).
    head: usize,
    head_wide: usize,
    lr: usize,
    lr_nv: usize,
}

impl DraftThreads {
    fn defaults(approx_head: bool) -> DraftThreads {
        let (head, head_wide) = if approx_head { (3, 4) } else { (2, 3) };
        let mut t = DraftThreads { block: 4, attn: 4, head, head_wide, lr: 2, lr_nv: 3 };
        if let Ok(v) = std::env::var("QUILL_DRAFT_T") {
            let n: Vec<usize> = v.split(',').map(|x| x.trim().parse().unwrap_or(0)).collect();
            let get = |i: usize| n.get(i).copied().unwrap_or(0);
            t = DraftThreads { block: get(0), attn: get(1), head: get(2), head_wide: get(3), lr: get(4), lr_nv: get(5) };
        }
        t
    }
}

/// Sets the pool's active threads for a scope and restores the previous count on drop.
struct ThreadScope<'a> {
    pool: &'a crate::pool::Pool,
    prev: usize,
}

impl<'a> ThreadScope<'a> {
    fn set(pool: &'a crate::pool::Pool, k: usize) -> ThreadScope<'a> {
        let prev = pool.threads();
        if k > 0 {
            pool.set_active(k);
        }
        ThreadScope { pool, prev }
    }
}

impl Drop for ThreadScope<'_> {
    fn drop(&mut self) {
        self.pool.set_active(self.prev);
    }
}

/// Output-head logits of the drafted positions plus the step-0 correction column.
/// `approx`: `vals` are NVFP4 scores and picks rescore candidates with the Q8_0 rows.
struct HeadLogits {
    approx: bool,
    rows: usize,
    vals: Vec<f32>,
    xq: Vec<Xq>,
}

/// What is added to a head column before the argmax: another head column (the step-0
/// correction) or this rank's low-rank Markov logits.
#[derive(Clone, Copy)]
enum Bias<'a> {
    Col(usize),
    Vec(&'a [f32]),
    /// NVFP4 scores of `M * latent` and the latent prepared for the exact Q8_0 rows (plus `c`).
    Lr(&'a [f32], &'a Xq),
}

struct SlotState {
    kv: Vec<BTreeMap<usize, (Vec<f32>, Vec<f32>)>>,
    block_start: Option<usize>,
    accepted: usize,
    bonus: u32,
}

impl SlotState {
    fn new(n_layer: usize) -> SlotState {
        SlotState {
            kv: (0..n_layer).map(|_| BTreeMap::new()).collect(),
            block_start: None,
            accepted: 0,
            bonus: 0,
        }
    }
}

pub struct DSparkDrafter<'a> {
    w: DraftWeights,
    target: &'a Weights,
    n_hq: usize,
    n_hk: usize,
    gqa: usize,
    scale: f32,
    inv_freq: Vec<f64>,
    slots: Vec<SlotState>,
    /// Context rows whose K/V was computed (not served from the slot cache).
    ctx_rows: u64,
    last_profile: DraftCallProfile,
    /// Score of each token of the last fast-path draft (see [`Drafter::draft_scores`]).
    last_scores: Vec<f32>,
    bench_profile: bool,
    bench_last: Option<DraftCallProfile>,
    fast: FastHead,
    path: DraftPath,
    /// Rank 0's path has been adopted (one all-gather at the first draft call).
    path_synced: bool,
    agree: DraftAgreement,
    threads: DraftThreads,
    /// Markov rows per rank in a sampled gather (see [`SAMPLE_ROWS_DEFAULT`]); synced with `path`.
    sample_rows: usize,
    /// Draft bench only (path code bit 4): `draft` proposes by sampling with [`BENCH_DRAW`].
    bench_draw: Option<DraftDraw>,
    /// Sampled steps whose token's Markov row was not carried (one more all-gather each).
    pub(crate) row_misses: u64,
    pub(crate) row_steps: u64,
    /// Each drafted position's candidate row in the last sampled call (tests, calibration dump).
    last_rows: Vec<Vec<(f32, u32)>>,
    /// Load-time cost of the low-rank Markov head and the NVFP4 candidate head (ms).
    pub lr_build_ms: f64,
}

impl<'a> DSparkDrafter<'a> {
    pub fn new(w: DraftWeights, target: &'a Weights) -> Result<DSparkDrafter<'a>> {
        if w.rank != target.rank || w.nranks != target.nranks {
            bail!("drafter rank {}/{} does not match target {}/{}", w.rank, w.nranks, target.rank, target.nranks);
        }
        if w.cfg.n_embd != target.cfg.n_embd || target.tok_norm.len() != w.cfg.n_embd || target.output.cols != w.cfg.n_embd {
            bail!("drafter n_embd {} does not match the target", w.cfg.n_embd);
        }
        let n_hq = w.cfg.n_head / w.nranks;
        let n_hk = w.cfg.n_head_kv / w.nranks;
        let gqa = w.cfg.n_head / w.cfg.n_head_kv;
        let mut inv_freq = vec![0f64; w.cfg.n_rot / 2];
        for i in 0..inv_freq.len() {
            let exp = -2.0 * i as f64 / w.cfg.n_rot as f64;
            inv_freq[i] = (w.cfg.rope_base as f64).powf(exp) * w.cfg.rope_scale as f64;
        }
        let t0 = std::time::Instant::now();
        let fast = build_fast_head(&w, target)?;
        let lr_build_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let threads = DraftThreads::defaults(fast.head_nv8.is_some());
        Ok(DSparkDrafter {
            n_hq,
            n_hk,
            gqa,
            scale: 1.0 / (w.cfg.head_dim as f32).sqrt(),
            inv_freq,
            slots: Vec::new(),
            ctx_rows: 0,
            last_profile: DraftCallProfile::default(),
            last_scores: Vec::new(),
            bench_profile: false,
            bench_last: None,
            fast,
            path: DraftPath::from_env(),
            path_synced: false,
            agree: DraftAgreement::default(),
            threads,
            sample_rows: std::env::var("QUILL_DRAFT_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(SAMPLE_ROWS_DEFAULT),
            bench_draw: None,
            row_misses: 0,
            row_steps: 0,
            last_rows: Vec::new(),
            lr_build_ms,
            w,
            target,
        })
    }

    /// Bench/diagnostic switch. Every rank must make the same call (the draft bench sends it
    /// with the lockstep draft command). Bits 0..4: the path. Bit 4: `draft` samples with
    /// [`BENCH_DRAW`] (w19 bench). Bits 8..16: Markov rows carried per sampled gather.
    pub fn set_path_code(&mut self, code: u32) {
        self.path = DraftPath::from_code(code & 0xf);
        self.bench_draw = (code & 0x10 != 0).then_some(BENCH_DRAW);
        if code & 0x10 != 0 {
            self.sample_rows = ((code >> 8) & 0xff) as usize;
        }
        self.path_synced = true;
    }

    #[cfg(test)]
    pub fn agreement(&self) -> &DraftAgreement {
        &self.agree
    }

    /// Rank-local kernel timings for the draft bench (best of 5, ms) at 2, 3 and 4 active
    /// pool threads. No collectives: rank 0 runs it while the workers wait.
    pub fn bench_kernels(&self, pool: &crate::pool::Pool) -> String {
        let d = self.w.cfg.n_embd;
        let r = self.w.cfg.markov_rank;
        let before = pool.threads();
        let best = |f: &mut dyn FnMut()| {
            let mut b = f64::INFINITY;
            for _ in 0..5 {
                let t = std::time::Instant::now();
                f();
                b = b.min(t.elapsed().as_secs_f64() * 1000.0);
            }
            b
        };
        let xs: Vec<Vec<f32>> = (0..5).map(|i| (0..d).map(|j| ((i * 31 + j * 7) % 97) as f32 / 97.0 - 0.5).collect()).collect();
        let lat: Vec<f32> = (0..r).map(|j| ((j * 13) % 29) as f32 / 29.0 - 0.5).collect();
        let sw: Vec<f32> = (0..2 * r).map(|j| ((j * 5) % 23) as f32 / 23.0 - 0.5).collect();
        let hc: Vec<Vec<f32>> = (0..4).map(|i| (0..2 * d).map(|j| ((i + j * 3) % 41) as f32 / 41.0 - 0.5).collect()).collect();
        let mut out = String::new();
        // The M GEMV as bf16 (timing only: built from the stored M).
        let m = &self.fast.lr_m;
        let mut m_bf = Mat { fmt: Fmt::BF16W, rows: m.rows, cols: m.cols, data: vec![0u8; m.rows * m.cols * 2] };
        let mut tmp = vec![0f32; m.cols];
        for i in 0..m.rows {
            dequant_row(m.fmt, m.row(i), &mut tmp);
            pack_row(Fmt::BF16W, &tmp, &mut m_bf.data[i * m.cols * 2..(i + 1) * m.cols * 2]);
        }
        let l0 = &self.w.layers[0];
        let x8: Vec<Vec<f32>> = (0..8).map(|i| xs[i % 5].clone()).collect();
        let f8: Vec<Vec<f32>> = (0..8).map(|i| (0..l0.ffn_down.cols).map(|j| ((i * 7 + j * 11) % 53) as f32 / 53.0 - 0.5).collect()).collect();
        let a8: Vec<Vec<f32>> = (0..8).map(|i| (0..l0.wo.cols).map(|j| ((i * 5 + j * 3) % 37) as f32 / 37.0 - 0.5).collect()).collect();
        for k in [2usize, 3, 4] {
            pool.set_active(k);
            let qkv = best(&mut || drop(project_shared(pool, &[&l0.wq, &l0.wk, &l0.wv], &x8)));
            let gu = best(&mut || drop(project_shared(pool, &[&l0.ffn_gate, &l0.ffn_up], &x8)));
            let dn = best(&mut || drop(gemm(pool, &l0.ffn_down, &f8)));
            let wo = best(&mut || drop(gemm(pool, &l0.wo, &a8)));
            out.push_str(&format!("  kernels t={k}: block x8 qkv={qkv:.2} gate+up={gu:.2} down={dn:.2} wo={wo:.2}\n"));
            let (n3, n5) = match self.fast.head_nv8.as_ref() {
                Some(nv) => (best(&mut || drop(gemm(pool, nv, &xs[..3]))), best(&mut || drop(gemm(pool, nv, &xs[..5])))),
                None => (f64::NAN, f64::NAN),
            };
            let h3 = best(&mut || drop(gemm(pool, &self.target.output, &xs[..3])));
            let h5 = best(&mut || drop(gemm(pool, &self.target.output, &xs[..5])));
            let h1 = best(&mut || drop(gemm(pool, &self.target.output, &xs[..1])));
            let lq = best(&mut || drop(gemm(pool, m, std::slice::from_ref(&lat))));
            let ln = match self.fast.lr_nv8.as_ref() {
                Some(nv) => best(&mut || drop(gemm(pool, nv, std::slice::from_ref(&lat)))),
                None => f64::NAN,
            };
            let n2 = match self.fast.head_nv8.as_ref() {
                Some(nv) => best(&mut || drop(gemm(pool, nv, &xs[..2]))),
                None => f64::NAN,
            };
            let lb = best(&mut || drop(gemm(pool, &m_bf, std::slice::from_ref(&lat))));
            let js = best(&mut || drop(gemm(pool, &self.fast.joint_sw, std::slice::from_ref(&sw))));
            let jh = best(&mut || drop(gemm(pool, &self.fast.joint_hc, &hc[..2])));
            let jo = best(&mut || {
                let x: Vec<f32> = sw.iter().chain(hc[0].iter()).copied().collect();
                drop(gemm(pool, &self.w.joint, std::slice::from_ref(&x)))
            });
            let co = best(&mut || drop(self.correction(pool, &lat)));
            let cf = best(&mut || drop(self.correction_fast(pool, &lat)));
            out.push_str(&format!(
                "  kernels t={k}: head x1={h1:.2} x3={h3:.2} x5={h5:.2} nv8 x2={n2:.2} x3={n3:.2} x5={n5:.2} | lowrank {:?}={lq:.2} nv8={ln:.2} bf16={lb:.2} | joint_sw={js:.2} joint_hc x2={jh:.2} joint_old={jo:.2} | corr_old={co:.2} corr_new={cf:.2}\n",
                m.fmt
            ));
        }
        // A full pick (top-k + exact rescoring) on random scores, rank-local.
        pool.set_active(before);
        let cols: Vec<Vec<f32>> = xs[..3].to_vec();
        let h = self.head_logits(pool, &cols);
        let lrv: Vec<f32> = (0..h.rows).map(|j| ((j * 17) % 101) as f32 / 101.0).collect();
        let pk = best(&mut || {
            std::hint::black_box(self.local_pick(&h, 1, Bias::Vec(&lrv)));
        });
        let hl = best(&mut || drop(self.head_logits(pool, &cols)));
        out.push_str(&format!("  kernels head_logits x3 (approx={})={hl:.2} pick={pk:.3}\n", h.approx));
        pool.set_active(before);
        out
    }

    /// One-time adoption of rank 0's path and sampled-gather row count (both change which
    /// collectives run). Same point in the call on every rank.
    fn sync_path(&mut self, comm: &mut dyn Comm) {
        if self.path_synced {
            return;
        }
        let mut all = Vec::new();
        comm.all_gather(&[self.path.code() as f32, self.sample_rows as f32], &mut all);
        self.path = DraftPath::from_code(all.first().copied().unwrap_or(0.0) as u32);
        self.sample_rows = all.get(1).copied().unwrap_or(SAMPLE_ROWS_DEFAULT as f32) as usize;
        self.path_synced = true;
    }

    /// Sampled steps and those whose Markov row needed the extra gather (diagnostics).
    pub fn row_miss_line(&self) -> String {
        format!("draft sampled rows: steps={} misses={} rows_carried={}", self.row_steps, self.row_misses, self.sample_rows)
    }

    fn comm_snapshot(comm: &dyn Comm) -> (u64, u64) {
        comm.stats()
    }

    /// Context K/V rows computed since this drafter was built. A second call with no new
    /// committed features adds nothing: those positions are already cached.
    pub(crate) fn ctx_rows(&self) -> u64 {
        self.ctx_rows
    }

    pub fn target_ids(&self) -> &[u32] {
        &self.w.cfg.target_layers
    }

    pub(crate) fn kv_positions(&self, slot: u32, layer: usize) -> Vec<usize> {
        self.slots
            .get(slot as usize)
            .and_then(|s| s.kv.get(layer))
            .map(|m| m.keys().copied().collect())
            .unwrap_or_default()
    }

    /// Context K/V of `slot`'s `layer` at positions `>= lo`, as bits (w26 fork tests).
    #[cfg(test)]
    pub(crate) fn kv_bits(&self, slot: u32, layer: usize, lo: usize) -> Vec<(usize, Vec<u32>, Vec<u32>)> {
        self.slots.get(slot as usize).map_or(Vec::new(), |s| s.kv[layer].range(lo..).map(|(&p, (k, v))| (p, k.iter().map(|x| x.to_bits()).collect(), v.iter().map(|x| x.to_bits()).collect())).collect())
    }

    pub(crate) fn accepted(&self, slot: u32) -> (usize, u32) {
        self.slots.get(slot as usize).map(|s| (s.accepted, s.bonus)).unwrap_or((0, 0))
    }

    fn ensure(&mut self, slot: usize) {
        if self.slots.len() <= slot {
            let n = self.w.cfg.n_layer;
            self.slots.resize_with(slot + 1, || SlotState::new(n));
        }
    }
}

impl Drop for DSparkDrafter<'_> {
    fn drop(&mut self) {
        if self.w.rank == 0 && self.agree.calls > 0 {
            eprintln!("{}", self.agree.line());
        }
    }
}

impl Drafter for DSparkDrafter<'_> {
    fn set_bench_profile(&mut self, on: bool) {
        self.bench_profile = on;
    }

    fn draft_scores(&self) -> Vec<f32> {
        self.last_scores.clone()
    }

    fn sample_row_stats(&self) -> (u64, u64) {
        (self.row_steps, self.row_misses)
    }

    fn draft_rows(&self) -> Vec<Vec<(f32, u32)>> {
        self.last_rows.clone()
    }

    fn take_draft_cost(&mut self) -> Option<(f64, f64, u64)> {
        let p = std::mem::take(&mut self.last_profile);
        if p.inject_ms == 0.0 && p.block_ms == 0.0 && p.markov_ms == 0.0 {
            return None;
        }
        Some((p.block_ms + p.markov_ms, p.inject_ms, p.inject_rows))
    }

    fn bench_report(&self) -> Option<String> {
        self.bench_last.as_ref().map(|p| {
            let mut sub = String::new();
            for (name, v) in DRAFT_PHASES.iter().zip(p.ph.iter()) {
                sub.push_str(&format!(" {name}={v:.2}"));
            }
            let mut s = format!(
                "draft phases ms inject={:.2} block={:.2} markov={:.2} inj_rows={} block_w={} comm_calls={} comm_bytes={} path={:?}\n  draft sub ms{sub}",
                p.inject_ms, p.block_ms, p.markov_ms, p.inject_rows, p.block_rows, p.comm_calls, p.comm_bytes, self.path
            );
            if self.agree.calls > 0 {
                s.push_str("\n  ");
                s.push_str(&self.agree.line());
            }
            s
        })
    }

    fn draft(&mut self, s: &mut Session, comm: &mut dyn Comm, slot: u32, last: u32, gamma: usize) -> Vec<u32> {
        let bench = self.bench_draw;
        self.draft_with(s, comm, slot, last, gamma, bench.as_ref())
    }

    fn draft_sampled(&mut self, s: &mut Session, comm: &mut dyn Comm, slot: u32, last: u32, gamma: usize, draw: &DraftDraw) -> Vec<u32> {
        self.draft_with(s, comm, slot, last, gamma, Some(draw))
    }

    fn accept(&mut self, slot: u32, n: usize, next: u32) {
        let i0 = if self.w.cfg.sample_from_anchor { 0 } else { 1 };
        let Some(st) = self.slots.get_mut(slot as usize) else {
            return;
        };
        st.accepted = n;
        st.bonus = next;
        let Some(bs) = st.block_start.take() else {
            return;
        };
        // Target rollback keeps `0 .. block_start + i0 + n`: the anchor column plus the
        // n proposals that stayed in the cache. Everything at that frontier and after
        // is the rejected tail (or the gamma truncation).
        let drop_from = bs.saturating_add(i0).saturating_add(n);
        for layer in &mut st.kv {
            layer.split_off(&drop_from);
        }
    }

    fn reset(&mut self, slot: u32) {
        if let Some(st) = self.slots.get_mut(slot as usize) {
            *st = SlotState::new(self.w.cfg.n_layer);
        }
    }

    fn mem_bytes(&self, slot: u32) -> usize {
        // Every entry is one K and one V row of this rank's KV heads, each allocated at its
        // exact length (a GEMM output row), so the count times the row size is the total.
        let row = self.n_hk * self.w.cfg.head_dim * 4;
        self.slots.get(slot as usize).map_or(0, |st| st.kv.iter().map(|m| m.len()).sum::<usize>() * (2 * row + CTX_ENTRY_OVERHEAD))
    }

    /// w26: `dst`'s context K/V is `src`'s below `pos` (full layers: all of it; SWA layers: the
    /// window a draft anchored at `pos` reads, which `prepare_cache` keeps for `src`'s oldest
    /// and newest checkpoints). A context row is a function of its feature row and position
    /// only, so these are the rows a sequence that fed the same `pos` tokens computes. Rows at
    /// or above `src`'s dirty mark may be stale (a rolled-back tail, a draft block): the fork's
    /// feature store starts at that mark ([`FeatureStore::fork`]), so its first draft drops and
    /// rebuilds them.
    fn fork(&mut self, dst: u32, src: u32, pos: usize) {
        let t0 = std::time::Instant::now();
        let n_layer = self.w.cfg.n_layer;
        let n_swa = self.w.cfg.n_swa;
        let mut st = SlotState::new(n_layer);
        let mut rows = 0usize;
        if let Some(from) = self.slots.get(src as usize) {
            for il in 0..n_layer {
                let lo = if self.w.cfg.swa[il] { (pos + 1).saturating_sub(n_swa) } else { 0 };
                for (&p, kv) in from.kv[il].range(lo..pos) {
                    st.kv[il].insert(p, kv.clone());
                    rows += 1;
                }
            }
        }
        self.ensure(dst as usize);
        self.slots[dst as usize] = st;
        if self.w.rank == 0 {
            eprintln!("drafter fork slot {dst} <- {src} at {pos}: {rows} context rows in {:.2} ms", t0.elapsed().as_secs_f64() * 1e3);
        }
    }
}

impl DSparkDrafter<'_> {
    /// One draft call. `draw` with a positive temperature samples each position (w19); None (or
    /// temperature 0) proposes the argmax, bit for bit the greedy drafter.
    fn draft_with(&mut self, s: &mut Session, comm: &mut dyn Comm, slot: u32, last: u32, gamma: usize, draw: Option<&DraftDraw>) -> Vec<u32> {
        let draw = draw.filter(|d| d.temperature > 0.0).copied();
        self.last_rows.clear();
        let t_all = std::time::Instant::now();
        let (c0, b0) = Self::comm_snapshot(comm);
        self.last_profile = DraftCallProfile::default();
        self.last_scores.clear();
        let pos_of = s.pos_of(slot);
        let sample_anchor = self.w.cfg.sample_from_anchor;
        let i0 = if sample_anchor { 0 } else { 1 };
        let block_max = self.w.cfg.block_size;
        // Same early return on every rank, before any collective.
        if gamma == 0 || pos_of == 0 || block_max <= i0 {
            return Vec::new();
        }
        // Full reference width: narrower forwards change draft proposals and hurt acceptance.
        let block_w = block_max;
        let anchor_pos = pos_of - 1;
        let Some(anchor) = s.feat.snapshot(slot, anchor_pos) else {
            return Vec::new();
        };
        let d = self.w.cfg.n_embd;
        let ntarget = self.w.cfg.target_layers.len();
        if anchor.len() != ntarget || anchor.iter().any(|v| v.len() != d) {
            return Vec::new();
        }
        let n_layer = self.w.cfg.n_layer;
        let eps = self.w.cfg.eps;
        let block_start = pos_of;
        let dirty = s.feat.take_dirty(slot);
        let reinject = dirty.min(block_start);
        let mut hist = Vec::new();
        for p in reinject..block_start {
            if let Some(f) = s.feat.snapshot(slot, p) {
                if f.len() == ntarget && f.iter().all(|v| v.len() == d) {
                    hist.push((p, f));
                }
            }
        }
        let f_rnn = fuse_norm(&self.w.fuse, ntarget, n_layer, &anchor, &self.w.dspark_norm, eps);
        self.ensure(slot as usize);
        // w26: SWA context rows a draft anchored at the oldest or the newest checkpoint would
        // read are kept (and built while their features are at hand), so a fork there copies a
        // complete window. Both checkpoints survive the w24 cap, so the kept set is the same
        // with any `--ckpt-keep`. Rows outside the current window are never read by this draft.
        let ck = s.checkpoints_of(slot);
        let wins: Vec<usize> = match (ck.first(), ck.last()) {
            (Some(&a), Some(&b)) if a != b => vec![a, b],
            (Some(&a), _) => vec![a],
            _ => Vec::new(),
        };
        self.prepare_cache(slot as usize, block_start, reinject, &wins);
        let inj = self.inject_context_timed(s, slot as usize, block_start, &hist, &wins);
        self.last_profile.inject_ms = inj.0;
        self.last_profile.inject_rows = inj.1 as u64;
        self.sync_path(comm);
        let n_take = gamma.min(block_w - i0);
        let out = match self.path {
            DraftPath::Fast => self.draft_fast(s, comm, slot as usize, last, block_start, n_take, &f_rnn, draw),
            DraftPath::Ref => self.draft_ref(s, comm, slot as usize, last, block_start, n_take, &f_rnn, draw),
            DraftPath::Check => {
                // Reference first; its block K/V is overwritten by the fast block below.
                let keep = std::mem::take(&mut self.last_profile);
                let reference = self.draft_ref(s, comm, slot as usize, last, block_start, n_take, &f_rnn, draw);
                self.last_profile = keep;
                self.last_rows.clear();
                let fast = self.draft_fast(s, comm, slot as usize, last, block_start, n_take, &f_rnn, draw);
                self.agree.note(&reference, &fast);
                fast
            }
        };
        self.ensure(slot as usize);
        self.slots[slot as usize].block_start = Some(block_start);
        let keep_until = block_start.saturating_add(i0).saturating_add(out.len());
        for layer in &mut self.slots[slot as usize].kv {
            layer.split_off(&keep_until);
        }
        let (c1, b1) = Self::comm_snapshot(comm);
        self.last_profile.comm_calls = c1.saturating_sub(c0);
        self.last_profile.comm_bytes = b1.saturating_sub(b0);
        if self.bench_profile {
            let _ = t_all;
            self.bench_last = Some(self.last_profile.clone());
        }
        out
    }

    /// The original draft body: block, then a Markov chain whose every step after the first
    /// runs the full output-head slice on the correction vector.
    /// `draw`: sampled proposals (w19), each position's row gathered from the exact logits.
    #[allow(clippy::too_many_arguments)]
    fn draft_ref(&mut self, s: &mut Session, comm: &mut dyn Comm, slot: usize, last: u32, block_start: usize, n_take: usize, f_rnn: &[f32], draw: Option<DraftDraw>) -> Vec<u32> {
        let d = self.w.cfg.n_embd;
        let eps = self.w.cfg.eps;
        let softcap = self.w.cfg.softcap;
        let markov = self.w.cfg.markov_rank;
        let vocab_unpadded = self.w.cfg.vocab_unpadded;
        let block_w = self.w.cfg.block_size;
        let i0 = if self.w.cfg.sample_from_anchor { 0 } else { 1 };
        let mut hidden = vec![self.w.mask_embd.clone(); block_w];
        hidden[0] = embed_anchor(self.target, last, d);
        let t_block = std::time::Instant::now();
        self.run_block(s, comm, slot, block_start, &mut hidden);
        let out_norm = &self.w.output_norm;
        for h in &mut hidden {
            let mut n = vec![0f32; d];
            rms_norm(h, Some(out_norm), eps, &mut n);
            *h = n;
        }
        self.last_profile.block_ms = t_block.elapsed().as_secs_f64() * 1000.0;
        self.last_profile.block_rows = block_w;
        let mut state = vec![0f32; markov];
        let mut prev = last;
        let mut out = Vec::with_capacity(n_take);
        let rank = self.target.rank;
        let mut rng = draw.map_or(0, |d| d.rng);
        let t_mk = std::time::Instant::now();
        if n_take > 0 {
            let w1 = self.markov_row(comm, prev);
            let y = self.joint_forward(&s.pool, &state, &w1, &hidden[i0], f_rnn);
            let next_state = gru_state(&y, &state, markov);
            let corr = self.correction(&s.pool, &latent_of(&y, markov));
            let mut cols = hidden[i0..i0 + n_take].to_vec();
            cols.push(corr);
            let proj = gemm(&s.pool, &self.target.output, &cols);
            state = next_state;
            let cut = draw.map_or(0.0, |d| f64::from(d.cut));
            let (p0, q0) = match &draw {
                None => (argmax_logit(comm, rank, vocab_unpadded, softcap, &proj[0], &proj[n_take]), 1.0),
                Some(dr) => self.sample_logit(comm, &proj[0], &proj[n_take], dr, &mut rng),
            };
            if q0 >= cut {
                prev = p0;
                out.push(prev);
                for step in 1..n_take {
                    let w1 = self.markov_row(comm, prev);
                    let y = self.joint_forward(&s.pool, &state, &w1, &hidden[i0 + step], f_rnn);
                    state = gru_state(&y, &state, markov);
                    let corr = self.correction(&s.pool, &latent_of(&y, markov));
                    let bias = gemm(&s.pool, &self.target.output, std::slice::from_ref(&corr));
                    let (pn, qn) = match &draw {
                        None => (argmax_logit(comm, rank, vocab_unpadded, softcap, &proj[step], &bias[0]), 1.0),
                        Some(dr) => self.sample_logit(comm, &proj[step], &bias[0], dr, &mut rng),
                    };
                    if qn < cut {
                        break;
                    }
                    prev = pn;
                    out.push(prev);
                }
            }
        }
        self.last_profile.markov_ms = t_mk.elapsed().as_secs_f64() * 1000.0;
        out
    }

    /// Fast draft body. Same model, different rounding in three places (attention dot order,
    /// the split joint projection with f32 activations, the low-rank Markov correction). The
    /// last block layer only finishes the rows the Markov chain reads. Collectives per call:
    /// two all-reduces per layer (the anchor's Markov row rides in the first) and one
    /// all-gather per drafted token (argmax plus the winner's Markov row). `draw` (w19): each
    /// position samples the gathered candidate row instead (see [`DSparkDrafter::sample_gather`]).
    #[allow(clippy::too_many_arguments)]
    fn draft_fast(&mut self, s: &mut Session, comm: &mut dyn Comm, slot: usize, last: u32, block_start: usize, n_take: usize, f_rnn: &[f32], draw: Option<DraftDraw>) -> Vec<u32> {
        let d = self.w.cfg.n_embd;
        let eps = self.w.cfg.eps;
        let markov = self.w.cfg.markov_rank;
        let block_w = self.w.cfg.block_size;
        let i0 = if self.w.cfg.sample_from_anchor { 0 } else { 1 };
        let mut hidden = vec![self.w.mask_embd.clone(); block_w];
        hidden[0] = embed_anchor(self.target, last, d);
        // The anchor's Markov row: only its owner has it; summed into the first all-reduce.
        let mut w1 = vec![0f32; markov];
        self.own_markov_row(last, &mut w1);
        let t_block = std::time::Instant::now();
        let keep = i0..i0 + n_take;
        self.run_block_fast(s, comm, slot, block_start, &mut hidden, keep.clone(), &mut w1);
        self.last_profile.block_ms = t_block.elapsed().as_secs_f64() * 1000.0;
        self.last_profile.block_rows = block_w;
        let t_mk = std::time::Instant::now();
        let mut t = std::time::Instant::now();
        let lap = |ph: &mut [f64; 12], i: usize, t: &mut std::time::Instant| {
            let now = std::time::Instant::now();
            ph[i] += now.duration_since(*t).as_secs_f64() * 1000.0;
            *t = now;
        };
        let mut ph = [0f64; 12];
        let mut rng = draw.map_or(0, |d| d.rng);
        let pool = &s.pool;
        let mut normed = Vec::with_capacity(n_take);
        for i in keep.clone() {
            let mut n = vec![0f32; d];
            rms_norm(&hidden[i], Some(&self.w.output_norm), eps, &mut n);
            normed.push(n);
        }
        // Joint projection of [hidden_i, context] for every drafted position, one GEMM.
        let hc: Vec<Vec<f32>> = normed
            .iter()
            .map(|h| {
                let mut x = Vec::with_capacity(2 * d);
                x.extend_from_slice(h);
                x.extend_from_slice(f_rnn);
                x
            })
            .collect();
        let yhc = gemm(pool, &self.fast.joint_hc, &hc);
        lap(&mut ph, PH_HEAD, &mut t);
        let mut out = Vec::with_capacity(n_take);
        let mut state = vec![0f32; markov];
        let y = self.joint_step(pool, &state, &w1, &yhc[0]);
        state = gru_state(&y, &state, markov);
        let corr = self.correction_fast(pool, &latent_of(&y, markov));
        lap(&mut ph, PH_JOINT, &mut t);
        // Base logits of every drafted position plus the step-0 correction: one head pass.
        let mut cols = normed;
        cols.push(corr);
        let head = self.head_logits(pool, &cols);
        lap(&mut ph, PH_HEAD, &mut t);
        // Sampled draws with a cut stop at the first proposal the drafter gives less than
        // `cut` probability (every rank sees the same row, so every rank stops there).
        let cut = draw.map_or(0.0, |d| f64::from(d.cut));
        let (tok, row, sc, q) = match &draw {
            None => {
                let (tok, row, sc) = self.argmax_gather(comm, &head, 0, Bias::Col(n_take), n_take > 1, &mut ph, &mut t);
                (tok, row, sc, 1.0)
            }
            Some(dr) => self.sample_gather(comm, &head, 0, Bias::Col(n_take), n_take > 1, dr, &mut rng, &mut ph, &mut t),
        };
        let n_take = if q < cut { 0 } else { n_take };
        if n_take > 0 {
            out.push(tok);
            self.last_scores.push(sc);
            w1 = row;
        }
        for step in 1..n_take {
            let y = self.joint_step(pool, &state, &w1, &yhc[step]);
            state = gru_state(&y, &state, markov);
            let latent = latent_of(&y, markov);
            lap(&mut ph, PH_JOINT, &mut t);
            let (bias, xl) = self.lowrank_scores(pool, &latent, head.approx);
            lap(&mut ph, PH_CORR, &mut t);
            let b = if head.approx && self.fast.lr_nv8.is_some() { Bias::Lr(&bias, &xl) } else { Bias::Vec(&bias) };
            let (tok, row, sc, q) = match &draw {
                None => {
                    let (tok, row, sc) = self.argmax_gather(comm, &head, step, b, step + 1 < n_take, &mut ph, &mut t);
                    (tok, row, sc, 1.0)
                }
                Some(dr) => self.sample_gather(comm, &head, step, b, step + 1 < n_take, dr, &mut rng, &mut ph, &mut t),
            };
            if q < cut {
                break;
            }
            out.push(tok);
            self.last_scores.push(sc);
            w1 = row;
        }
        for (a, b) in self.last_profile.ph.iter_mut().zip(ph.iter()) {
            *a += *b;
        }
        self.last_profile.markov_ms = t_mk.elapsed().as_secs_f64() * 1000.0;
        out
    }

    /// Row `id` of this rank's markov_w1 slice into `row`, or leave it zero when another rank owns it.
    fn own_markov_row(&self, id: u32, row: &mut [f32]) {
        let rows = self.w.markov_w1.rows;
        let id0 = self.w.rank * rows;
        let id = id as usize;
        if id >= id0 && id < id0 + rows && !self.w.markov_w1.data.is_empty() {
            dequant_row(self.w.markov_w1.fmt, self.w.markov_w1.row(id - id0), row);
        }
    }

    /// `joint_sw * [state, w1] + yhc + bias`. The `[hidden, context]` part was batched.
    fn joint_step(&self, pool: &crate::pool::Pool, state: &[f32], w1: &[f32], yhc: &[f32]) -> Vec<f32> {
        let mut x = Vec::with_capacity(state.len() + w1.len());
        x.extend_from_slice(state);
        x.extend_from_slice(w1);
        let mut y = gemm(pool, &self.fast.joint_sw, std::slice::from_ref(&x)).pop().unwrap();
        for ((o, h), b) in y.iter_mut().zip(yhc).zip(&self.w.joint_bias) {
            *o = *o + *h + *b;
        }
        y
    }

    fn correction_fast(&self, pool: &crate::pool::Pool, latent: &[f32]) -> Vec<f32> {
        let mut y = gemm(pool, &self.fast.hidden_out, std::slice::from_ref(&latent.to_vec())).pop().unwrap();
        for (o, b) in y.iter_mut().zip(&self.w.hidden_bias) {
            *o += *b;
        }
        y
    }

    /// One head pass over `cols`: NVFP4 candidate scores when the approximate head exists,
    /// otherwise the exact Q8_0 logits.
    fn head_logits(&self, pool: &crate::pool::Pool, cols: &[Vec<f32>]) -> HeadLogits {
        let mut xq: Vec<Xq> = cols
            .iter()
            .map(|c| {
                let mut x = Xq::new();
                x.set(c);
                x
            })
            .collect();
        let w = self.fast.head_nv8.as_ref().unwrap_or(&self.target.output);
        let k = if cols.len() <= 4 { self.threads.head } else { self.threads.head_wide };
        let _threads = ThreadScope::set(pool, k);
        let mut vals = vec![0f32; cols.len() * w.rows];
        pmm(pool, w, &mut xq, &mut vals);
        // The exact rescoring reads the Q8 activation that pmm prepared.
        for x in xq.iter_mut() {
            x.prepare(self.target.output.fmt);
        }
        HeadLogits { approx: self.fast.head_nv8.is_some(), rows: w.rows, vals, xq }
    }

    /// This rank's best `(softcap(logit), id)` for head column `t` plus `bias`, with the tie
    /// rule of [`argmax_logit`]. Approximate scores pick [`HEAD_CANDIDATES`] rows; those are
    /// rescored with the exact Q8_0 rows (all head columns at once, the panel the exact GEMM
    /// would use) and scanned in id order.
    fn local_pick(&self, h: &HeadLogits, t: usize, bias: Bias) -> (f32, u32) {
        let rank = self.target.rank;
        let vu = self.w.cfg.vocab_unpadded;
        let cap = self.w.cfg.softcap;
        let rows = h.rows;
        let base = &h.vals[t * rows..(t + 1) * rows];
        if !h.approx {
            return match bias {
                Bias::Col(c) => local_argmax(rank, vu, cap, base, &h.vals[c * rows..(c + 1) * rows]),
                Bias::Vec(v) => local_argmax(rank, vu, cap, base, v),
                Bias::Lr(..) => unreachable!("approximate M without the approximate head"),
            };
        }
        let id0 = rank * rows;
        let n = rows.min(vu.saturating_sub(id0));
        let mut cand = match bias {
            Bias::Col(c) => {
                let b = &h.vals[c * rows..(c + 1) * rows];
                top_k(n, HEAD_CANDIDATES, |j| base[j] + b[j])
            }
            Bias::Vec(v) => top_k(n, HEAD_CANDIDATES, |j| base[j] + v[j]),
            Bias::Lr(a, _) => top_k(n, HEAD_CANDIDATES, |j| base[j] + a[j]),
        };
        cand.sort_unstable();
        let nt = h.xq.len();
        let mut exact = vec![0f32; nt];
        let mut lr1 = [0f32; 1];
        let mut best = (f32::NEG_INFINITY, 0u32);
        for j in cand {
            let sc = self.exact_score(h, t, bias, j, &mut exact, &mut lr1);
            if sc > best.0 {
                best = (sc, (id0 + j) as u32);
            }
        }
        best
    }

    /// Exact softcapped score of local row `j` at head column `t` (approximate head: the Q8_0
    /// row for every head column, the panel the exact GEMM would use, plus the exact bias).
    fn exact_score(&self, h: &HeadLogits, t: usize, bias: Bias, j: usize, exact: &mut [f32], lr1: &mut [f32; 1]) -> f32 {
        crate::gemm::gemm_range(&self.target.output, &h.xq, exact.as_mut_ptr(), 1, j, j + 1);
        let b = match bias {
            Bias::Col(c) => exact[c],
            Bias::Vec(v) => v[j],
            Bias::Lr(_, xl) => {
                crate::gemm::gemm_range(&self.fast.lr_m, std::slice::from_ref(xl), lr1.as_mut_ptr(), 1, j, j + 1);
                lr1[0] + self.fast.lr_c[j]
            }
        };
        softcap(exact[t] + b, cap_of(self))
    }

    /// This rank's top `k` `(softcapped score, id)` for head column `t` plus `bias`, sorted by
    /// [`cand_order`] (w19 sampled drafting). Exact head: the exact top `k` of this rank's rows
    /// (see [`local_top_exact`]). Approximate head: the [`HEAD_CANDIDATES`] best NVFP4 scores,
    /// rescored exactly as [`DSparkDrafter::local_pick`] rescores them.
    fn local_top(&self, h: &HeadLogits, t: usize, bias: Bias, k: usize) -> Vec<(f32, u32)> {
        let rank = self.target.rank;
        let vu = self.w.cfg.vocab_unpadded;
        let cap = self.w.cfg.softcap;
        let rows = h.rows;
        let base = &h.vals[t * rows..(t + 1) * rows];
        if !h.approx {
            return match bias {
                Bias::Col(c) => local_top_exact(rank, vu, cap, base, &h.vals[c * rows..(c + 1) * rows], k),
                Bias::Vec(v) => local_top_exact(rank, vu, cap, base, v, k),
                Bias::Lr(..) => unreachable!("approximate M without the approximate head"),
            };
        }
        let id0 = rank * rows;
        let n = rows.min(vu.saturating_sub(id0));
        let nc = HEAD_CANDIDATES.max(k);
        let mut cand = match bias {
            Bias::Col(c) => {
                let b = &h.vals[c * rows..(c + 1) * rows];
                top_k(n, nc, |j| base[j] + b[j])
            }
            Bias::Vec(v) => top_k(n, nc, |j| base[j] + v[j]),
            Bias::Lr(a, _) => top_k(n, nc, |j| base[j] + a[j]),
        };
        cand.sort_unstable();
        let mut exact = vec![0f32; h.xq.len()];
        let mut lr1 = [0f32; 1];
        let mut out: Vec<(f32, u32)> = cand.into_iter().map(|j| (self.exact_score(h, t, bias, j, &mut exact, &mut lr1), (id0 + j) as u32)).collect();
        out.sort_by(cand_order);
        out.truncate(k);
        out
    }

    /// Markov correction scores for one step: NVFP4 `M * latent` (candidate ranking only) when
    /// the approximate head is on, else the Q8_0 `M * latent + c`. Also returns the latent
    /// prepared for the exact Q8_0 rows.
    fn lowrank_scores(&self, pool: &crate::pool::Pool, latent: &[f32], approx: bool) -> (Vec<f32>, Xq) {
        let mut xq = [Xq::new()];
        xq[0].set(latent);
        match self.fast.lr_nv8.as_ref() {
            Some(m) if approx => {
                let mut out = vec![0f32; m.rows];
                let _threads = ThreadScope::set(pool, self.threads.lr_nv);
                pmm(pool, m, &mut xq, &mut out);
                for (o, c) in out.iter_mut().zip(&self.fast.lr_c) {
                    *o += *c;
                }
                xq[0].prepare(self.fast.lr_m.fmt);
                let [x] = xq;
                (out, x)
            }
            _ => {
                let out = self.lowrank_logits(pool, latent);
                xq[0].prepare(self.fast.lr_m.fmt);
                let [x] = xq;
                (out, x)
            }
        }
    }

    /// `M * latent + c`: this rank's Markov correction logits.
    fn lowrank_logits(&self, pool: &crate::pool::Pool, latent: &[f32]) -> Vec<f32> {
        let m = &self.fast.lr_m;
        let mut xq = [Xq::new()];
        xq[0].set(latent);
        let mut out = vec![0f32; m.rows];
        let _threads = ThreadScope::set(pool, self.threads.lr);
        pmm(pool, m, &mut xq, &mut out);
        for (o, c) in out.iter_mut().zip(&self.fast.lr_c) {
            *o += *c;
        }
        out
    }

    /// Global argmax of `softcap(head[col] + bias)` (same choice and tie rule as
    /// [`argmax_logit`]), gathered with the winner's Markov row when the chain needs it next.
    #[allow(clippy::too_many_arguments)]
    fn argmax_gather(&self, comm: &mut dyn Comm, head: &HeadLogits, col: usize, bias: Bias, need_row: bool, ph: &mut [f64; 12], t: &mut std::time::Instant) -> (u32, Vec<f32>, f32) {
        let (sc, id) = self.local_pick(head, col, bias);
        let width = if need_row { self.w.cfg.markov_rank } else { 0 };
        let mut mine = vec![0f32; 2 + width];
        mine[0] = sc;
        mine[1] = id as f32;
        if need_row {
            self.own_markov_row(id, &mut mine[2..]);
        }
        let now = std::time::Instant::now();
        ph[PH_ARGMAX] += now.duration_since(*t).as_secs_f64() * 1000.0;
        *t = now;
        let mut all = Vec::new();
        comm.all_gather(&mine, &mut all);
        let stride = 2 + width;
        // Rank order with a strict `>`: the same winner as `argmax_logit`. With no winner the
        // token is 0 and rank 0's payload holds row 0 (rank 0 reported id 0).
        let mut g = (f32::NEG_INFINITY, 0u32);
        let mut win = 0usize;
        for r in 0..comm.size() {
            let lo = all[r * stride];
            if lo > g.0 {
                g = (lo, all[r * stride + 1] as u32);
                win = r;
            }
        }
        let row = all[win * stride + 2..win * stride + stride].to_vec();
        let now = std::time::Instant::now();
        ph[PH_COMM] += now.duration_since(*t).as_secs_f64() * 1000.0;
        *t = now;
        (g.1, row, g.0)
    }

    /// Sampled proposal at head column `col` (w19): every rank sends its top
    /// [`SAMPLE_CANDIDATES`] `(score, id)` plus the Markov rows of its first `sample_rows` of
    /// them; every rank merges the same row ([`merge_row`]) and picks the same token with the
    /// column's draw ([`draft_pick`], advancing the local copy `rng`). When the chain needs the
    /// token's Markov row and it was not carried, the owner sends it in one more all-gather (all
    /// ranks see the same gathered ids, so all of them take that branch together).
    #[allow(clippy::too_many_arguments)]
    fn sample_gather(&mut self, comm: &mut dyn Comm, head: &HeadLogits, col: usize, bias: Bias, need_row: bool, dr: &DraftDraw, rng: &mut u64, ph: &mut [f64; 12], t: &mut std::time::Instant) -> (u32, Vec<f32>, f32, f64) {
        let k = SAMPLE_CANDIDATES;
        let r = self.w.cfg.markov_rank;
        let m = if need_row { self.sample_rows } else { 0 };
        let local = self.local_top(head, col, bias, k);
        let stride = 2 * k + m * r;
        let mut mine = vec![0f32; stride];
        for j in 0..k {
            let (sc, id) = local.get(j).copied().unwrap_or((f32::NEG_INFINITY, 0));
            mine[2 * j] = sc;
            mine[2 * j + 1] = id as f32;
        }
        for (j, c) in local.iter().take(m).enumerate() {
            self.own_markov_row(c.1, &mut mine[2 * k + j * r..2 * k + (j + 1) * r]);
        }
        let now = std::time::Instant::now();
        ph[PH_ARGMAX] += now.duration_since(*t).as_secs_f64() * 1000.0;
        *t = now;
        let mut all = Vec::new();
        comm.all_gather(&mine, &mut all);
        let nranks = comm.size();
        let row = merge_row(&all, nranks, stride, k);
        let tok = draft_pick(&row, dr, rng);
        let sc = row.iter().find(|c| c.1 == tok).map_or(f32::NEG_INFINITY, |c| c.0);
        let q = pick_prob(&row, dr, tok);
        let mut w1 = Vec::new();
        // A proposal the cut drops ends the chain: its row is not needed.
        let need_row = need_row && q >= f64::from(dr.cut);
        if need_row {
            self.row_steps += 1;
            let mut carried = None;
            'find: for rk in 0..nranks {
                for j in 0..m {
                    let b = rk * stride;
                    if all[b + 2 * j].is_finite() && all[b + 2 * j + 1] as u32 == tok {
                        carried = Some(b + 2 * k + j * r);
                        break 'find;
                    }
                }
            }
            match carried {
                Some(o) => w1 = all[o..o + r].to_vec(),
                None => {
                    self.row_misses += 1;
                    let mut own = vec![0f32; r];
                    self.own_markov_row(tok, &mut own);
                    let mut rows = Vec::new();
                    comm.all_gather(&own, &mut rows);
                    let owner = (tok as usize / self.w.markov_w1.rows.max(1)).min(nranks - 1);
                    w1 = rows[owner * r..(owner + 1) * r].to_vec();
                }
            }
        }
        let now = std::time::Instant::now();
        ph[PH_COMM] += now.duration_since(*t).as_secs_f64() * 1000.0;
        *t = now;
        self.last_rows.push(row);
        (tok, w1, sc, q)
    }

    /// Reference-path sampled proposal (w19): the same row and pick as
    /// [`DSparkDrafter::sample_gather`] from exact logits `base + bias` of this rank's rows. The
    /// caller fetches the token's Markov row with its own all-reduce, as the greedy reference does.
    fn sample_logit(&mut self, comm: &mut dyn Comm, base: &[f32], bias: &[f32], dr: &DraftDraw, rng: &mut u64) -> (u32, f64) {
        let k = SAMPLE_CANDIDATES;
        let local = local_top_exact(self.target.rank, self.w.cfg.vocab_unpadded, self.w.cfg.softcap, base, bias, k);
        let mut mine = vec![0f32; 2 * k];
        for j in 0..k {
            let (sc, id) = local.get(j).copied().unwrap_or((f32::NEG_INFINITY, 0));
            mine[2 * j] = sc;
            mine[2 * j + 1] = id as f32;
        }
        let mut all = Vec::new();
        comm.all_gather(&mine, &mut all);
        let row = merge_row(&all, comm.size(), 2 * k, k);
        let tok = draft_pick(&row, dr, rng);
        let q = pick_prob(&row, dr, tok);
        self.last_rows.push(row);
        (tok, q)
    }

    fn run_block_fast(&mut self, s: &Session, comm: &mut dyn Comm, slot: usize, block_start: usize, hidden: &mut [Vec<f32>], keep: std::ops::Range<usize>, extra: &mut Vec<f32>) {
        let n_layer = self.w.cfg.n_layer;
        let block = hidden.len();
        // RoPE angles of the block positions, shared by every layer and head (same f64 math as `rope`).
        let half = self.w.cfg.n_rot / 2;
        let mut tab = Vec::with_capacity(block * half);
        for i in 0..block {
            self.rope_angles(block_start + i, &mut tab);
        }
        for il in 0..n_layer {
            let last = il + 1 == n_layer;
            let rows = if last { keep.clone() } else { 0..block };
            // The anchor's Markov row rides in the last (smallest) all-reduce of the block.
            let ex = if last { Some(&mut *extra) } else { None };
            self.block_layer_fast(s, comm, slot, il, block_start, hidden, rows, &tab, ex);
        }
    }

    fn rope_angles(&self, pos: usize, tab: &mut Vec<(f64, f64)>) {
        let p = pos as f64;
        for &f in &self.inv_freq {
            tab.push((p * f).sin_cos());
        }
    }

    /// One block layer. K/V of all rows go to the cache; queries, wo, the FFN and both
    /// all-reduces cover `rows` only (the last layer's other rows are never read).
    #[allow(clippy::too_many_arguments)]
    fn block_layer_fast(
        &mut self,
        s: &Session,
        comm: &mut dyn Comm,
        slot: usize,
        il: usize,
        block_start: usize,
        hidden: &mut [Vec<f32>],
        rows: std::ops::Range<usize>,
        tab: &[(f64, f64)],
        extra: Option<&mut Vec<f32>>,
    ) {
        let d = self.w.cfg.n_embd;
        let hd = self.w.cfg.head_dim;
        let half = hd / 2;
        let eps = self.w.cfg.eps;
        let n_hq = self.n_hq;
        let n_hk = self.n_hk;
        let block = hidden.len();
        let pool = &s.pool;
        let _block_threads = ThreadScope::set(pool, self.threads.block);
        let mut ph = [0f64; 12];
        let mut t = std::time::Instant::now();
        let lap = |ph: &mut [f64; 12], i: usize, t: &mut std::time::Instant| {
            let now = std::time::Instant::now();
            ph[i] += now.duration_since(*t).as_secs_f64() * 1000.0;
            *t = now;
        };
        let lw = &self.w.layers[il];
        let mut normed = vec![vec![0f32; d]; block];
        for i in 0..block {
            rms_norm(&hidden[i], Some(&lw.attn_norm), eps, &mut normed[i]);
        }
        let (mut q, mut k, mut v) = project_shared(pool, &[&lw.wq, &lw.wk, &lw.wv], &normed);
        lap(&mut ph, PH_QKV, &mut t);
        for i in 0..block {
            let ang = &tab[i * half..(i + 1) * half];
            if rows.contains(&i) {
                rms_heads(&mut q[i], n_hq, hd, &lw.q_norm, eps);
                for h in 0..n_hq {
                    rope_with(&mut q[i][h * hd..(h + 1) * hd], ang);
                }
            }
            rms_heads(&mut k[i], n_hk, hd, &lw.k_norm, eps);
            for h in 0..n_hk {
                rope_with(&mut k[i][h * hd..(h + 1) * hd], ang);
            }
        }
        {
            let cache = &mut self.slots[slot].kv[il];
            for i in 0..block {
                cache.insert(block_start + i, (std::mem::take(&mut k[i]), std::mem::take(&mut v[i])));
            }
        }
        // Visible keys: the same set for every query (block-uniform SWA row); `causal` trims
        // each query to the keys at or before it.
        let swa = self.w.cfg.swa[il];
        let n_swa = self.w.cfg.n_swa;
        let lo = if swa { (block_start + 1).saturating_sub(n_swa) } else { 0 };
        let cache = &self.slots[slot].kv[il];
        // Rows by reference (each cache entry is one contiguous K or V row): no copy.
        let nk = cache.range(lo..).count();
        let mut kpos = Vec::with_capacity(nk);
        let mut kr = Vec::with_capacity(nk);
        let mut vr = Vec::with_capacity(nk);
        for (&p, (k, v)) in cache.range(lo..) {
            kpos.push(p);
            kr.push(k.as_slice());
            vr.push(v.as_slice());
        }
        lap(&mut ph, PH_ROPE, &mut t);
        let qs: Vec<&[f32]> = rows.clone().map(|i| q[i].as_slice()).collect();
        let qpos: Vec<usize> = rows.clone().map(|i| block_start + i).collect();
        let _threads = ThreadScope::set(pool, self.threads.attn);
        let attn = attend_fast(pool, &qs, &qpos, &kpos, &kr, &vr, n_hq, self.gqa, hd, self.w.cfg.causal, self.scale);
        drop(_threads);
        lap(&mut ph, PH_ATTN, &mut t);
        let nr = rows.len();
        // wo in owner-ordered row shards, each on the wire while the next computes; idle
        // workers warm the gate/up rows while the collective finishes.
        let mut reduced = vec![0f32; nr * d];
        let mut pipe = gemm_pipe_begin(pool, comm, &lw.wo, &attn, &mut reduced);
        lap(&mut ph, PH_WO, &mut t);
        let mut ns = [0u64; 1];
        super::attention::pipe_finish(comm, pool, &[&lw.ffn_gate, &lw.ffn_up], &mut reduced, &mut pipe, &mut ns, 0);
        lap(&mut ph, PH_AR1, &mut t);
        let mut residual: Vec<Vec<f32>> = Vec::with_capacity(nr);
        for (j, i) in rows.clone().enumerate() {
            let mut r = hidden[i].clone();
            for (a, b) in r.iter_mut().zip(&reduced[j * d..(j + 1) * d]) {
                *a += *b;
            }
            residual.push(r);
        }
        let mut fnorm = vec![vec![0f32; d]; nr];
        for j in 0..nr {
            rms_norm(&residual[j], Some(&lw.ffn_norm), eps, &mut fnorm[j]);
        }
        let (gate, up, _) = project_shared(pool, &[&lw.ffn_gate, &lw.ffn_up], &fnorm);
        let mut act = gate;
        // SiLU gate across the pool (one token per item; the per-element math is unchanged).
        {
            let ptrs: Vec<crate::pool::SendPtr> = act.iter_mut().map(|a| crate::pool::SendPtr(a.as_mut_ptr())).collect();
            let width = act[0].len();
            let up = &up;
            super::ops::par_tok(pool, nr, &|j| {
                let a = unsafe { std::slice::from_raw_parts_mut(ptrs[j].get(), width) };
                for (x, u) in a.iter_mut().zip(&up[j]) {
                    *x = *x * sigmoid(*x) * *u;
                }
            });
        }
        let mut summed = vec![0f32; nr * d];
        if let Some(e) = extra {
            // Last layer: a plain all-reduce with the Markov row appended (owner's row + zeros).
            let down = gemm(pool, &lw.ffn_down, &act);
            summed = flatten(&down);
            let ex_len = e.len();
            summed.extend_from_slice(e);
            lap(&mut ph, PH_FFN, &mut t);
            comm.all_reduce(&mut summed);
            e.copy_from_slice(&summed[nr * d..nr * d + ex_len]);
            summed.truncate(nr * d);
        } else {
            // The down GEMM runs shard by shard in owner order; each peer shard is on the
            // wire while the next one computes.
            let mut pipe = gemm_pipe_begin(pool, comm, &lw.ffn_down, &act, &mut summed);
            lap(&mut ph, PH_FFN, &mut t);
            let next: Vec<&Mat> = match self.w.layers.get(il + 1) {
                Some(nl) => vec![&nl.wq, &nl.wk, &nl.wv],
                None => Vec::new(),
            };
            let mut ns = [0u64; 1];
            super::attention::pipe_finish(comm, pool, &next, &mut summed, &mut pipe, &mut ns, 0);
        }
        for (j, i) in rows.enumerate() {
            for c in 0..d {
                hidden[i][c] = residual[j][c] + summed[j * d + c];
            }
        }
        lap(&mut ph, PH_AR2, &mut t);
        for (a, b) in self.last_profile.ph.iter_mut().zip(ph.iter()) {
            *a += *b;
        }
    }

    fn prepare_cache(&mut self, slot: usize, block_start: usize, reinject: usize, wins: &[usize]) {
        let n_swa = self.w.cfg.n_swa;
        let swa = self.w.cfg.swa.clone();
        let st = &mut self.slots[slot];
        let keep_below = reinject.min(block_start);
        for (il, layer) in st.kv.iter_mut().enumerate() {
            if swa[il] {
                // Drop the dirty tail even when it is still inside the window, then rebuild it.
                // Rows in a kept checkpoint window stay (w26 fork; never read by this draft).
                layer.retain(|&p, _| p < keep_below && ((block_start as i64 - p as i64) < n_swa as i64 || in_window(wins, n_swa, p)));
            } else {
                layer.split_off(&keep_below);
            }
        }
    }

    fn inject_context_timed(&mut self, s: &Session, slot: usize, block_start: usize, hist: &[(usize, Vec<Vec<f32>>)], wins: &[usize]) -> (f64, usize) {
        let t0 = std::time::Instant::now();
        let rows = self.inject_context(s, slot, block_start, hist, wins);
        (t0.elapsed().as_secs_f64() * 1000.0, rows)
    }

    /// Context K/V for the rows of `hist` this draft can see, plus (SWA layers) the rows of the
    /// kept checkpoint windows `wins` (w26). Each row's K/V depends only on its own feature row
    /// and position (the GEMM is row-independent), so extra rows change no other row.
    fn inject_context(&mut self, s: &Session, slot: usize, block_start: usize, hist: &[(usize, Vec<Vec<f32>>)], wins: &[usize]) -> usize {
        let n_layer = self.w.cfg.n_layer;
        let ntarget = self.w.cfg.target_layers.len();
        let eps = self.w.cfg.eps;
        let n_swa = self.w.cfg.n_swa;
        let hd = self.w.cfg.head_dim;
        let n_hk = self.n_hk;
        let mut new_rows = 0usize;
        for il in 0..n_layer {
            let swa = self.w.cfg.swa[il];
            let mut pos = Vec::new();
            let mut fused = Vec::new();
            for (p, feats) in hist {
                if !context_visible(swa, n_swa, block_start, *p) && !(swa && *p < block_start && in_window(wins, n_swa, *p)) {
                    continue;
                }
                if self.slots[slot].kv[il].contains_key(p) {
                    continue;
                }
                pos.push(*p);
                fused.push(fuse_norm(&self.w.fuse, ntarget, il, feats, &self.w.layers[il].dflare_norm, eps));
            }
            if pos.is_empty() {
                continue;
            }
            if il == 0 {
                new_rows = pos.len();
            }
            let mut k = gemm(&s.pool, &self.w.layers[il].k_ctx, &fused);
            let mut v = gemm(&s.pool, &self.w.layers[il].v_ctx, &fused);
            let kn = self.w.layers[il].k_ctx_norm.clone();
            for i in 0..pos.len() {
                rms_heads(&mut k[i], n_hk, hd, &kn, eps);
                for h in 0..n_hk {
                    self.rope(&mut k[i][h * hd..(h + 1) * hd], pos[i]);
                }
                self.ctx_rows += 1;
                self.slots[slot].kv[il].insert(pos[i], (std::mem::take(&mut k[i]), std::mem::take(&mut v[i])));
            }
        }
        new_rows
    }

    fn run_block(&mut self, s: &Session, comm: &mut dyn Comm, slot: usize, block_start: usize, hidden: &mut [Vec<f32>]) {
        let n_layer = self.w.cfg.n_layer;
        for il in 0..n_layer {
            self.block_layer(s, comm, slot, il, block_start, hidden);
        }
    }

    fn block_layer(&mut self, s: &Session, comm: &mut dyn Comm, slot: usize, il: usize, block_start: usize, hidden: &mut [Vec<f32>]) {
        let d = self.w.cfg.n_embd;
        let hd = self.w.cfg.head_dim;
        let eps = self.w.cfg.eps;
        let n_hq = self.n_hq;
        let n_hk = self.n_hk;
        let block = hidden.len();
        let residual0: Vec<Vec<f32>> = hidden.to_vec();
        let mut normed = vec![vec![0f32; d]; block];
        for i in 0..block {
            rms_norm(&hidden[i], Some(&self.w.layers[il].attn_norm), eps, &mut normed[i]);
        }
        // One Q8 activation for the block, then three batched GEMMs. Later mask columns
        // still ride in the same eight-wide forward.
        let (mut q, mut k, mut v) = project_shared(&s.pool, &[&self.w.layers[il].wq, &self.w.layers[il].wk, &self.w.layers[il].wv], &normed);
        let qn = self.w.layers[il].q_norm.clone();
        let kn = self.w.layers[il].k_norm.clone();
        for i in 0..block {
            let pos = block_start + i;
            rms_heads(&mut q[i], n_hq, hd, &qn, eps);
            rms_heads(&mut k[i], n_hk, hd, &kn, eps);
            for h in 0..n_hq {
                self.rope(&mut q[i][h * hd..(h + 1) * hd], pos);
            }
            for h in 0..n_hk {
                self.rope(&mut k[i][h * hd..(h + 1) * hd], pos);
            }
            // Token positions start at block_start, so this does not overwrite context K/V.
            self.slots[slot].kv[il].insert(pos, (std::mem::take(&mut k[i]), std::mem::take(&mut v[i])));
        }
        let swa = self.w.cfg.swa[il];
        let causal = self.w.cfg.causal;
        let n_swa = self.w.cfg.n_swa;
        let mut attn = Vec::with_capacity(block);
        for i in 0..block {
            attn.push(attend(
                &q[i],
                &self.slots[slot].kv[il],
                block_start,
                block_start + i,
                n_hq,
                self.gqa,
                hd,
                n_swa,
                swa,
                causal,
                self.scale,
            ));
        }
        let partial = gemm(&s.pool, &self.w.layers[il].wo, &attn);
        let mut reduced = flatten(&partial);
        comm.all_reduce(&mut reduced);
        let mut residual = residual0;
        for i in 0..block {
            for j in 0..d {
                residual[i][j] += reduced[i * d + j];
            }
        }
        let mut fnorm = vec![vec![0f32; d]; block];
        for i in 0..block {
            rms_norm(&residual[i], Some(&self.w.layers[il].ffn_norm), eps, &mut fnorm[i]);
        }
        let (gate, up, _) = project_shared(&s.pool, &[&self.w.layers[il].ffn_gate, &self.w.layers[il].ffn_up], &fnorm);
        let mut act = gate;
        for i in 0..block {
            for j in 0..act[i].len() {
                act[i][j] = act[i][j] * sigmoid(act[i][j]) * up[i][j];
            }
        }
        let down = gemm(&s.pool, &self.w.layers[il].ffn_down, &act);
        let mut summed = flatten(&down);
        comm.all_reduce(&mut summed);
        for i in 0..block {
            for j in 0..d {
                hidden[i][j] = residual[i][j] + summed[i * d + j];
            }
        }
    }

    fn rope(&self, x: &mut [f32], pos: usize) {
        let half = x.len() / 2;
        let p = pos as f64;
        for i in 0..half {
            let theta = p * self.inv_freq[i];
            let (sin, cos) = theta.sin_cos();
            let x0 = x[i];
            let x1 = x[half + i];
            x[i] = (x0 as f64 * cos - x1 as f64 * sin) as f32;
            x[half + i] = (x0 as f64 * sin + x1 as f64 * cos) as f32;
        }
    }

    fn markov_row(&self, comm: &mut dyn Comm, prev: u32) -> Vec<f32> {
        let width = self.w.cfg.markov_rank;
        let mut row = vec![0f32; width];
        let rows = self.w.markov_w1.rows;
        let id0 = self.w.rank * rows;
        let id = prev as usize;
        if id >= id0 && id < id0 + rows && !self.w.markov_w1.data.is_empty() {
            dequant_row(self.w.markov_w1.fmt, self.w.markov_w1.row(id - id0), &mut row);
        }
        comm.all_reduce(&mut row);
        row
    }

    fn joint_forward(&self, pool: &crate::pool::Pool, state: &[f32], w1: &[f32], hidden: &[f32], context: &[f32]) -> Vec<f32> {
        let mut joint = Vec::with_capacity(state.len() + w1.len() + hidden.len() + context.len());
        joint.extend_from_slice(state);
        joint.extend_from_slice(w1);
        joint.extend_from_slice(hidden);
        joint.extend_from_slice(context);
        let mut y = gemm(pool, &self.w.joint, std::slice::from_ref(&joint)).pop().unwrap();
        for (o, b) in y.iter_mut().zip(&self.w.joint_bias) {
            *o += *b;
        }
        y
    }

    fn correction(&self, pool: &crate::pool::Pool, latent: &[f32]) -> Vec<f32> {
        let row = latent.to_vec();
        let mut y = gemm(pool, &self.w.hidden_out, std::slice::from_ref(&row)).pop().unwrap();
        for (o, b) in y.iter_mut().zip(&self.w.hidden_bias) {
            *o += *b;
        }
        y
    }
}

fn embed_anchor(target: &Weights, last: u32, d: usize) -> Vec<f32> {
    let mut row = vec![0f32; d];
    dequant_row(target.tok_embd.fmt, target.tok_embd.row(last as usize), &mut row);
    let mut out = vec![0f32; d];
    rms_norm(&row, Some(&target.tok_norm), target.cfg.eps, &mut out);
    out
}

fn fuse_norm(fuse: &[f32], ntarget: usize, row: usize, feats: &[Vec<f32>], norm_w: &[f32], eps: f32) -> Vec<f32> {
    let w = &fuse[row * ntarget..(row + 1) * ntarget];
    let mixed = softmax_weighted(w, feats);
    let mut out = vec![0f32; mixed.len()];
    rms_norm(&mixed, Some(norm_w), eps, &mut out);
    out
}

fn softmax_weighted(w: &[f32], vecs: &[Vec<f32>]) -> Vec<f32> {
    let m = w.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = w.iter().map(|x| (x - m).exp()).collect();
    let z = e.iter().sum::<f32>().max(f32::MIN_POSITIVE);
    let d = vecs[0].len();
    let mut out = vec![0f32; d];
    for (v, p) in vecs.iter().zip(&e) {
        let p = p / z;
        for i in 0..d {
            out[i] += p * v[i];
        }
    }
    out
}

/// Position `p` lies in the SWA window a draft anchored at one of the checkpoints `wins`
/// reads (`c - n_swa < p < c`), w26.
fn in_window(wins: &[usize], n_swa: usize, p: usize) -> bool {
    wins.iter().any(|&c| p < c && c - p < n_swa)
}

fn context_visible(swa: bool, n_swa: usize, block_start: usize, p: usize) -> bool {
    if p >= block_start {
        return false;
    }
    if !swa {
        return true;
    }
    (block_start as i64 - p as i64) < n_swa as i64
}

fn rms_heads(x: &mut [f32], n_heads: usize, hd: usize, w: &[f32], eps: f32) {
    for h in 0..n_heads {
        let mut tmp = vec![0f32; hd];
        rms_norm(&x[h * hd..(h + 1) * hd], Some(w), eps, &mut tmp);
        x[h * hd..(h + 1) * hd].copy_from_slice(&tmp);
    }
}

/// One activation prepare, then a batched GEMM per matrix. The dots match calling [`gemm`]
/// on each matrix: `pmm` quantizes on the first call and reuses that Q8 form after.
fn project_shared(pool: &crate::pool::Pool, mats: &[&Mat], xs: &[Vec<f32>]) -> (Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<Vec<f32>>) {
    assert!(mats.len() == 2 || mats.len() == 3, "project_shared is the QKV or gate/up pair");
    let nt = xs.len();
    let mut xq = Vec::with_capacity(nt);
    for x in xs {
        let mut q = Xq::new();
        q.set(x);
        xq.push(q);
    }
    let mut run = |w: &Mat| -> Vec<Vec<f32>> {
        if nt == 0 {
            return Vec::new();
        }
        let mut out = vec![0f32; nt * w.rows];
        pmm(pool, w, &mut xq, &mut out);
        out.chunks(w.rows).map(|c| c.to_vec()).collect()
    };
    let a = run(mats[0]);
    let b = run(mats[1]);
    let c = if mats.len() == 3 { run(mats[2]) } else { Vec::new() };
    (a, b, c)
}

fn gemm(pool: &crate::pool::Pool, w: &Mat, xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let nt = xs.len();
    if nt == 0 {
        return Vec::new();
    }
    let mut xq = Vec::with_capacity(nt);
    for x in xs {
        let mut q = Xq::new();
        q.set(x);
        xq.push(q);
    }
    let mut out = vec![0f32; nt * w.rows];
    pmm(pool, w, &mut xq, &mut out);
    out.chunks(w.rows).map(|c| c.to_vec()).collect()
}

fn flatten(rows: &[Vec<f32>]) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows.len() * rows.first().map(|r| r.len()).unwrap_or(0));
    for r in rows {
        out.extend_from_slice(r);
    }
    out
}

/// `state = cand + gate * (state - cand)` with gate = sigmoid(chunk 0), cand = tanh(chunk 1).
fn gru_state(joint: &[f32], state: &[f32], rank: usize) -> Vec<f32> {
    let mut next = vec![0f32; rank];
    for i in 0..rank {
        let gate = sigmoid(joint[i]);
        let cand = joint[rank + i].tanh();
        next[i] = cand + gate * (state[i] - cand);
    }
    next
}

fn latent_of(joint: &[f32], rank: usize) -> Vec<f32> {
    (0..rank).map(|i| joint[2 * rank + i].tanh()).collect()
}

/// One softcap of `base + bias`. Strict `>` keeps the lowest id inside the rank.
fn argmax_logit(comm: &mut dyn Comm, rank: usize, vocab_unpadded: usize, cap: f32, base: &[f32], bias: &[f32]) -> u32 {
    let id0 = rank * base.len();
    let mut best = (f32::NEG_INFINITY, 0u32);
    for (j, (&b0, &b1)) in base.iter().zip(bias.iter()).enumerate() {
        let id = id0 + j;
        if id >= vocab_unpadded {
            break;
        }
        let sc = softcap(b0 + b1, cap);
        if sc > best.0 {
            best = (sc, id as u32);
        }
    }
    let mine = [best.0, best.1 as f32];
    let mut all = Vec::new();
    comm.all_gather(&mine, &mut all);
    let mut g = (f32::NEG_INFINITY, 0u32);
    for r in 0..comm.size() {
        let lo = all[r * 2];
        let id = all[r * 2 + 1] as u32;
        if lo > g.0 {
            g = (lo, id);
        }
    }
    g.1
}

fn cap_of(d: &DSparkDrafter) -> f32 {
    d.w.cfg.softcap
}

fn softcap(x: f32, cap: f32) -> f32 {
    if cap == 0.0 {
        x
    } else {
        cap * (x / cap).tanh()
    }
}

/// Noncausal block attention. Every query uses the first token's position as the SWA row
/// (`block_uniform`). Future keys in the block stay visible when `causal` is false.
fn attend(
    q: &[f32],
    cache: &BTreeMap<usize, (Vec<f32>, Vec<f32>)>,
    block_start: usize,
    query_pos: usize,
    n_hq: usize,
    gqa: usize,
    hd: usize,
    n_swa: usize,
    swa: bool,
    causal: bool,
    scale: f32,
) -> Vec<f32> {
    let p1 = block_start as i64;
    let mut keys = Vec::new();
    for &p in cache.keys() {
        let dp = p1 - p as i64;
        if swa && dp >= n_swa as i64 {
            continue;
        }
        if causal && p > query_pos {
            continue;
        }
        keys.push(p);
    }
    let mut out = vec![0f32; n_hq * hd];
    if keys.is_empty() {
        return out;
    }
    for h in 0..n_hq {
        let kvh = h / gqa;
        let qh = &q[h * hd..(h + 1) * hd];
        let mut scores = vec![0f32; keys.len()];
        for (i, &p) in keys.iter().enumerate() {
            let kh = &cache[&p].0[kvh * hd..(kvh + 1) * hd];
            let mut dot = 0f32;
            for j in 0..hd {
                dot += qh[j] * kh[j];
            }
            scores[i] = dot * scale;
        }
        let m = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut z = 0f32;
        for s in &mut scores {
            *s = (*s - m).exp();
            z += *s;
        }
        let inv = 1.0 / z;
        let oh = &mut out[h * hd..(h + 1) * hd];
        for (i, &p) in keys.iter().enumerate() {
            let vh = &cache[&p].1[kvh * hd..(kvh + 1) * hd];
            let a = scores[i] * inv;
            for j in 0..hd {
                oh[j] += a * vh[j];
            }
        }
    }
    out
}

/// Row-parallel GEMM `out = w * xs` (token-major, `w.rows` wide) feeding a pipelined
/// all-reduce: rows are computed in owner-shard order and each peer shard is `ar_send`'d as
/// soon as it is done. Every row uses the same kernel and token panel as one full GEMM, and
/// `pipe_finish` sums in rank order, so the result equals `gemm` + `all_reduce` bit for bit.
fn gemm_pipe_begin(pool: &crate::pool::Pool, comm: &mut dyn Comm, w: &Mat, xs: &[Vec<f32>], out: &mut [f32]) -> super::attention::Pipe {
    let rows = w.rows;
    let mut xq: Vec<Xq> = xs
        .iter()
        .map(|a| {
            let mut x = Xq::new();
            x.set(a);
            x.prepare(w.fmt);
            x
        })
        .collect();
    let xq: &mut [Xq] = &mut xq;
    super::attention::pipe_begin_send(pool, comm, rows, out, |pool, out, t0, t1, r0, r1| {
        let n = pool.threads();
        let op = crate::pool::SendPtr(out.as_mut_ptr());
        let xs: &[Xq] = &xq[t0..t1];
        pool.run(|th| {
            let (a, b) = crate::pool::Pool::range(r1 - r0, n, th, 1);
            if a < b {
                crate::gemm::gemm_range(w, xs, unsafe { op.get().add(t0 * rows + r0 + a) }, rows, r0 + a, r0 + b);
            }
        });
    })
}

/// [`DSparkDrafter::rope`] with precomputed `(sin, cos)` of `pos * inv_freq[i]` (bit-identical).
fn rope_with(x: &mut [f32], ang: &[(f64, f64)]) {
    let half = x.len() / 2;
    for i in 0..half {
        let (sin, cos) = ang[i];
        let x0 = x[i];
        let x1 = x[half + i];
        x[i] = (x0 as f64 * cos - x1 as f64 * sin) as f32;
        x[half + i] = (x0 as f64 * sin + x1 as f64 * cos) as f32;
    }
}

/// Dot product with eight independent accumulators in a fixed order (vectorizes).
#[inline]
fn dot8(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let ca = a.chunks_exact(8);
    let cb = b.chunks_exact(8);
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for k in 0..8 {
            acc[k] += x[k] * y[k];
        }
    }
    let mut s = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    s
}

/// Block attention over K/V rows (`kpos` ascending; each row holds the local KV heads). One work item is one query and one KV head with its `gqa` query heads, so the
/// K/V rows of that head are read once per item. Items are independent: the split across
/// threads does not change any bit. No visible key gives a zero output, like [`attend`].
#[allow(clippy::too_many_arguments)]
fn attend_fast(
    pool: &crate::pool::Pool,
    qs: &[&[f32]],
    qpos: &[usize],
    kpos: &[usize],
    kr: &[&[f32]],
    vr: &[&[f32]],
    n_hq: usize,
    gqa: usize,
    hd: usize,
    causal: bool,
    scale: f32,
) -> Vec<Vec<f32>> {
    let nq = qs.len();
    let n_hk = n_hq / gqa;
    let mut out = vec![vec![0f32; n_hq * hd]; nq];
    let ptrs: Vec<crate::pool::SendPtr> = out.iter_mut().map(|o| crate::pool::SendPtr(o.as_mut_ptr())).collect();
    let items = nq * n_hk;
    super::ops::par_tok(pool, items, &|it| {
        let qi = it / n_hk;
        let kvh = it % n_hk;
        let nk = if causal { kpos.partition_point(|&p| p <= qpos[qi]) } else { kpos.len() };
        if nk == 0 {
            return;
        }
        let q = qs[qi];
        let mut scores = vec![0f32; gqa * nk];
        for j in 0..nk {
            let k = &kr[j][kvh * hd..(kvh + 1) * hd];
            for g in 0..gqa {
                let h = kvh * gqa + g;
                scores[g * nk + j] = dot8(&q[h * hd..(h + 1) * hd], k) * scale;
            }
        }
        let mut inv = vec![0f32; gqa];
        for g in 0..gqa {
            let sc = &mut scores[g * nk..(g + 1) * nk];
            let m = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut z = 0f32;
            for x in sc.iter_mut() {
                *x = (*x - m).exp();
                z += *x;
            }
            inv[g] = 1.0 / z;
        }
        // Each item owns heads kvh*gqa .. (kvh+1)*gqa of query qi: disjoint writes.
        let o = unsafe { std::slice::from_raw_parts_mut(ptrs[qi].get().add(kvh * gqa * hd), gqa * hd) };
        for j in 0..nk {
            let v = &vr[j][kvh * hd..(kvh + 1) * hd];
            for g in 0..gqa {
                let a = scores[g * nk + j] * inv[g];
                for (x, y) in o[g * hd..(g + 1) * hd].iter_mut().zip(v) {
                    *x += a * *y;
                }
            }
        }
    });
    out
}

/// This rank's best `(softcap(base + bias), id)`: the first id of the maximum, exactly as the
/// scan in [`argmax_logit`]. The softcap is monotone, so only entries within 1.0 of the raw
/// maximum can reach the capped maximum; when `|max| <= 3 * cap` any entry further below is
/// capped at least ~9e-3 lower, far above f32 rounding, so a `tanh` per entry is not needed.
/// Outside that range (or no finite maximum) this falls back to the full scan.
fn local_argmax(rank: usize, vocab_unpadded: usize, cap: f32, base: &[f32], bias: &[f32]) -> (f32, u32) {
    let id0 = rank * base.len();
    let n = base.len().min(vocab_unpadded.saturating_sub(id0));
    let mut xmax = f32::NEG_INFINITY;
    for j in 0..n {
        let x = base[j] + bias[j];
        if x > xmax {
            xmax = x;
        }
    }
    let mut best = (f32::NEG_INFINITY, 0u32);
    let fast = cap != 0.0 && xmax.is_finite() && xmax.abs() <= 3.0 * cap;
    let floor = if fast { xmax - 1.0 } else { f32::NEG_INFINITY };
    for j in 0..n {
        let x = base[j] + bias[j];
        if fast && !(x >= floor) {
            continue;
        }
        let sc = softcap(x, cap);
        if sc > best.0 {
            best = (sc, (id0 + j) as u32);
        }
    }
    best
}

/// This rank's top `k` `(softcap(base + bias), id)` under [`cand_order`] (score desc, id asc),
/// exactly: the global top `k` of a vocab split by rank is then the merge of every rank's list.
/// The `k` largest raw sums bound the selection: with `t` the smallest of them and
/// `|t| <= 3 * cap`, any entry below `t - 1` is capped at least ~9e-3 under all `k` of them (the
/// argument of [`local_argmax`]), so only entries at or above `t - 1` are capped and sorted.
/// No cap: entries at or above `t` (raw ties included). Otherwise every entry is scored.
fn local_top_exact(rank: usize, vocab_unpadded: usize, cap: f32, base: &[f32], bias: &[f32], k: usize) -> Vec<(f32, u32)> {
    let id0 = rank * base.len();
    let n = base.len().min(vocab_unpadded.saturating_sub(id0));
    if n == 0 || k == 0 {
        return Vec::new();
    }
    let mut t = f32::INFINITY;
    for j in top_k(n, k, |j| base[j] + bias[j]) {
        let x = base[j] + bias[j];
        if x < t {
            t = x;
        }
    }
    let floor = if !t.is_finite() {
        f32::NEG_INFINITY
    } else if cap == 0.0 {
        t
    } else if t.abs() <= 3.0 * cap {
        t - 1.0
    } else {
        f32::NEG_INFINITY
    };
    let mut out: Vec<(f32, u32)> = Vec::new();
    for j in 0..n {
        let x = base[j] + bias[j];
        if x >= floor {
            out.push((softcap(x, cap), (id0 + j) as u32));
        }
    }
    out.sort_by(cand_order);
    out.truncate(k);
    out
}

/// Indices of the `k` largest `score(j)` for `j < n`, in no particular order.
fn top_k(n: usize, k: usize, score: impl Fn(usize) -> f32) -> Vec<usize> {
    let k = k.min(n);
    if k == 0 {
        return Vec::new();
    }
    let mut idx: Vec<usize> = (0..k).collect();
    let mut val: Vec<f32> = (0..k).map(&score).collect();
    let low = |val: &[f32]| {
        let mut m = 0;
        for i in 1..val.len() {
            if val[i] < val[m] || val[m].is_nan() {
                m = i;
            }
        }
        m
    };
    let mut mi = low(&val);
    for j in k..n {
        let v = score(j);
        if v > val[mi] || val[mi].is_nan() {
            idx[mi] = j;
            val[mi] = v;
            mi = low(&val);
        }
    }
    idx
}

/// UE4M3 codes 1..=0x7E in increasing value order (`ue4m3` is monotone on them).
fn ue4m3_codes() -> &'static [(f32, u8)] {
    static T: std::sync::OnceLock<Vec<(f32, u8)>> = std::sync::OnceLock::new();
    T.get_or_init(|| (1u8..=0x7E).map(|c| (crate::mat::ue4m3(c), c)).collect())
}

/// One row to Nv16 (16-element NVFP4 sub-blocks: UE4M3 scale byte, then low nibble j = element
/// j, high nibble j = element j + 8). Round-to-nearest scale and values; only used to rank
/// head candidates.
fn quantize_nv16_row(x: &[f32], dst: &mut [u8]) {
    const MAG: [f32; 8] = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0];
    let codes = ue4m3_codes();
    for (sbi, sb) in x.chunks_exact(16).enumerate() {
        let out = &mut dst[sbi * 9..sbi * 9 + 9];
        out.fill(0);
        let amax = sb.iter().fold(0f32, |m, v| m.max(v.abs()));
        if !(amax > 0.0) {
            continue;
        }
        let target = amax / 12.0;
        let i = codes.partition_point(|c| c.0 < target);
        let (scale, code) = if i == 0 {
            codes[0]
        } else if i >= codes.len() {
            codes[codes.len() - 1]
        } else if (codes[i].0 - target) < (target - codes[i - 1].0) {
            codes[i]
        } else {
            codes[i - 1]
        };
        out[0] = code;
        for (j, &v) in sb.iter().enumerate() {
            let m = (v / scale).abs();
            let mut q = 0usize;
            for (k, &g) in MAG.iter().enumerate() {
                if (g - m).abs() < (MAG[q] - m).abs() {
                    q = k;
                }
            }
            let nib = if q != 0 && v < 0.0 { q as u8 | 8 } else { q as u8 };
            if j < 8 {
                out[1 + j] |= nib;
            } else {
                out[1 + j - 8] |= nib << 4;
            }
        }
    }
}

/// Column range of a row-major matrix (block-aligned for quantized formats).
fn cols_range(m: &Mat, c0: usize, c1: usize) -> Mat {
    let (be, bb) = m.fmt.block();
    assert!(c0 % be == 0 && c1 % be == 0 && c1 <= m.cols, "column slice {c0}..{c1} of {:?}", m.fmt);
    let (b0, b1) = (c0 / be * bb, c1 / be * bb);
    let mut data = Vec::with_capacity(m.rows * (b1 - b0));
    for r in 0..m.rows {
        data.extend_from_slice(&m.row(r)[b0..b1]);
    }
    Mat { fmt: m.fmt, rows: m.rows, cols: c1 - c0, data }
}

/// BF16 weights as BF16W: the same bytes, multiplied with f32 activations on the NEON path
/// (BF16 rounds the activations to bf16 and takes the scalar path).
fn as_bf16w(m: Mat) -> Mat {
    if m.fmt == Fmt::BF16 {
        Mat { fmt: Fmt::BF16W, ..m }
    } else {
        m
    }
}

/// Storage of the low-rank Markov matrix M. `QUILL_DRAFT_MFMT=bf16` keeps it in bf16 (f32
/// activations); the default is Q8_0. Widths that are not a multiple of 32 stay f32.
fn lowrank_fmt(cols: usize) -> Fmt {
    if cols % 32 != 0 {
        return Fmt::F32;
    }
    match std::env::var("QUILL_DRAFT_MFMT").as_deref() {
        Ok("bf16") => Fmt::BF16W,
        Ok("f32") => Fmt::F32,
        _ => Fmt::Q8_0,
    }
}

fn pack_row(fmt: Fmt, x: &[f32], dst: &mut [u8]) {
    match fmt {
        Fmt::F32 => {
            for (i, v) in x.iter().enumerate() {
                dst[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        Fmt::BF16W => {
            for (i, v) in x.iter().enumerate() {
                dst[i * 2..i * 2 + 2].copy_from_slice(&half::bf16::from_f32(*v).to_bits().to_le_bytes());
            }
        }
        Fmt::Q8_0 => {
            let nb = x.len() / 32;
            let mut qs = vec![0i8; x.len()];
            let mut ds = vec![0f32; nb];
            crate::kernels::quantize_q8_0_into(x, &mut qs, &mut ds);
            for b in 0..nb {
                let blk = &mut dst[b * 34..b * 34 + 34];
                blk[0..2].copy_from_slice(&half::f16::from_f32(ds[b]).to_bits().to_le_bytes());
                for j in 0..32 {
                    blk[2 + j] = qs[b * 32 + j] as u8;
                }
            }
        }
        f => panic!("pack_row {f:?}"),
    }
}

/// Fast-path tensors, built once at load. `M = W_out * hidden_out` and `c = W_out * hidden_bias`
/// run as one multi-token GEMM over this rank's output-head rows (the `markov_rank` columns of
/// hidden_out and the bias are the tokens, prepared like any activation for W_out's format),
/// in 64-row blocks so each block of W_out is read from DRAM once.
fn build_fast_head(w: &DraftWeights, target: &Weights) -> Result<FastHead> {
    let r = w.cfg.markov_rank;
    let d = w.cfg.n_embd;
    let joint_sw = as_bf16w(cols_range(&w.joint, 0, 2 * r));
    let joint_hc = as_bf16w(cols_range(&w.joint, 2 * r, 2 * r + 2 * d));
    let hidden_out = as_bf16w(w.hidden_out.clone());
    let out_w = &target.output;
    let rows = out_w.rows;
    let fmt = lowrank_fmt(r);
    let row_bytes = fmt.row_bytes(r);
    let mut lr_m = Mat { fmt, rows, cols: r, data: vec![0u8; rows * row_bytes] };
    let mut lr_c = vec![0f32; rows];
    if out_w.data.is_empty() || rows == 0 {
        return Ok(FastHead { joint_sw, joint_hc, hidden_out, lr_m, lr_c, head_nv8: None, lr_nv8: None });
    }
    // NVFP4 candidate head: Q8_0 heads only (exact rescoring reads the Q8_0 rows).
    let approx = out_w.fmt == Fmt::Q8_0 && rows % 8 == 0 && d % 16 == 0 && std::env::var("QUILL_DRAFT_APPROX").map(|v| v != "0").unwrap_or(true);
    let nv_rb = if approx { Fmt::Nv16.row_bytes(d) } else { 0 };
    let mut nv16 = vec![0u8; if approx { rows * nv_rb } else { 0 }];
    let np = nv16.as_mut_ptr() as usize;
    let lnv_rb = if approx && r % 16 == 0 { Fmt::Nv16.row_bytes(r) } else { 0 };
    let mut lnv16 = vec![0u8; rows * lnv_rb];
    let lp = lnv16.as_mut_ptr() as usize;
    let hf = w.hidden_out.to_f32();
    let nt = r + 1;
    let mut xs: Vec<Xq> = Vec::with_capacity(nt);
    for j in 0..r {
        let col: Vec<f32> = (0..d).map(|e| hf[e * r + j]).collect();
        let mut x = Xq::new();
        x.set(&col);
        xs.push(x);
    }
    let mut xb = Xq::new();
    xb.set(&w.hidden_bias);
    xs.push(xb);
    for x in xs.iter_mut() {
        x.prepare(out_w.fmt);
    }
    let threads = std::thread::available_parallelism().map(|p| p.get()).unwrap_or(4).clamp(1, 4);
    let pool = crate::pool::Pool::new(threads, None);
    const RB: usize = 64;
    let mp = lr_m.data.as_mut_ptr() as usize;
    let cp = crate::pool::SendPtr(lr_c.as_mut_ptr());
    let xs: &[Xq] = &xs;
    pool.run(|t| {
        let (r0, r1) = crate::pool::Pool::range(rows, threads, t, 8);
        let mut buf = vec![0f32; nt * RB];
        let mut rowv = vec![0f32; r];
        let mut wrow = vec![0f32; if approx { d } else { 0 }];
        let mut rb = r0;
        while rb < r1 {
            let re = (rb + RB).min(r1);
            let n = re - rb;
            crate::gemm::gemm_range(out_w, xs, buf.as_mut_ptr(), n, rb, re);
            for i in 0..n {
                for j in 0..r {
                    rowv[j] = buf[j * n + i];
                }
                // Disjoint rows per thread.
                let dst = unsafe { std::slice::from_raw_parts_mut((mp as *mut u8).add((rb + i) * row_bytes), row_bytes) };
                pack_row(fmt, &rowv, dst);
                unsafe { *cp.get().add(rb + i) = buf[r * n + i] };
                if lnv_rb > 0 {
                    let ld = unsafe { std::slice::from_raw_parts_mut((lp as *mut u8).add((rb + i) * lnv_rb), lnv_rb) };
                    quantize_nv16_row(&rowv, ld);
                }
                if approx {
                    dequant_row(out_w.fmt, out_w.row(rb + i), &mut wrow);
                    let nd = unsafe { std::slice::from_raw_parts_mut((np as *mut u8).add((rb + i) * nv_rb), nv_rb) };
                    quantize_nv16_row(&wrow, nd);
                }
            }
            rb = re;
        }
    });
    let head_nv8 = if approx { Some(crate::repack::to_nv8(&Mat { fmt: Fmt::Nv16, rows, cols: d, data: nv16 }, None)?) } else { None };
    let lr_nv8 = if lnv_rb > 0 && fmt == Fmt::Q8_0 { Some(crate::repack::to_nv8(&Mat { fmt: Fmt::Nv16, rows, cols: r, data: lnv16 }, None)?) } else { None };
    Ok(FastHead { joint_sw, joint_hc, hidden_out, lr_m, lr_c, head_nv8, lr_nv8 })
}

#[cfg(test)]
fn rows_of(m: &Mat, rank: usize, nranks: usize) -> Mat {
    let r0 = rank * m.rows / nranks;
    let r1 = (rank + 1) * m.rows / nranks;
    let rb = m.row_bytes();
    Mat { fmt: m.fmt, rows: r1 - r0, cols: m.cols, data: m.data[r0 * rb..r1 * rb].to_vec() }
}

#[cfg(test)]
fn cols_of(m: &Mat, rank: usize, nranks: usize) -> Mat {
    assert_eq!(m.fmt, crate::mat::Fmt::F32);
    let c0 = rank * m.cols / nranks;
    let c1 = (rank + 1) * m.cols / nranks;
    let mut data = Vec::with_capacity(m.rows * (c1 - c0) * 4);
    for r in 0..m.rows {
        let row = m.row(r);
        data.extend_from_slice(&row[c0 * 4..c1 * 4]);
    }
    Mat { fmt: m.fmt, rows: m.rows, cols: c1 - c0, data }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::comm::{Solo, ThreadComm};
    use crate::config::Config;
    use crate::mat::Fmt;
    use crate::model::Layer;
    use crate::pool::Pool;

    fn f32_mat(rows: usize, cols: usize, seed: u32) -> Mat {
        let mut st = seed | 1;
        let mut data = vec![0u8; rows * cols * 4];
        for i in 0..rows * cols {
            st = st.wrapping_mul(1664525).wrapping_add(1013904223);
            let u = ((st >> 8) & 0x00ff_ffff) as f32 / 16_777_216.0;
            let v = (u - 0.5) * 0.04;
            data[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        Mat { fmt: Fmt::F32, rows, cols, data }
    }

    fn f32_vec(n: usize, seed: u32) -> Vec<f32> {
        let mut st = seed | 1;
        (0..n)
            .map(|_| {
                st = st.wrapping_mul(1664525).wrapping_add(1013904223);
                let u = ((st >> 8) & 0x00ff_ffff) as f32 / 16_777_216.0;
                (u - 0.5) * 0.2 + 0.8
            })
            .collect()
    }

    fn blank_layer(swa: bool) -> Layer {
        let e = Mat::empty();
        Layer {
            swa,
            wqgr: e.clone(),
            wk: e.clone(),
            wv: e.clone(),
            wo: e.clone(),
            wsink: e.clone(),
            k_conv_proj: None,
            v_conv_proj: None,
            q_clip: Vec::new(),
            rel_clip: Vec::new(),
            rel_bias: Vec::new(),
            extent: 1,
            k_conv: Vec::new(),
            v_conv: Vec::new(),
            attn_post_conv: Vec::new(),
            ffn_post_conv: Vec::new(),
            attn_norm: None,
            q_norm: None,
            k_norm: None,
            v_norm: None,
            attn_res_query: None,
            ffn_res_query: Vec::new(),
            ffn_norm: Vec::new(),
            router: e.clone(),
            probs_b: None,
            gu: vec![e.clone()],
            down: vec![e],
            gu_scale: None,
            down_scale: None,
            loop_down: Vec::new(),
            loop_gain: Vec::new(),
            loop_forget: Vec::new(),
        }
    }

    fn synth_cfg() -> DraftConfig {
        DraftConfig {
            n_embd: 32,
            n_layer: 2,
            n_head: 4,
            n_head_kv: 4,
            head_dim: 8,
            n_ff: 32,
            n_rot: 8,
            vocab_padded: 32,
            vocab_unpadded: 32,
            markov_rank: 4,
            block_size: 4,
            n_swa: 2,
            swa: vec![true, false],
            target_layers: vec![0, 1],
            eps: 1e-6,
            softcap: 30.0,
            rope_base: 1.0e6,
            rope_scale: 1.0,
            sample_from_anchor: false,
            causal: false,
        }
    }

    fn full_draft() -> DraftWeights {
        let cfg = synth_cfg();
        let d = cfg.n_embd;
        let hd = cfg.head_dim;
        let q = cfg.n_head * hd;
        let kv = cfg.n_head_kv * hd;
        let layers = (0..cfg.n_layer)
            .map(|il| {
                let s = 1000 + il as u32 * 50;
                DraftLayer {
                    attn_norm: f32_vec(d, s + 1),
                    ffn_norm: f32_vec(d, s + 2),
                    dflare_norm: f32_vec(d, s + 3),
                    wq: f32_mat(q, d, s + 4),
                    wk: f32_mat(kv, d, s + 5),
                    wv: f32_mat(kv, d, s + 6),
                    wo: f32_mat(d, q, s + 7),
                    k_ctx: f32_mat(kv, d, s + 8),
                    v_ctx: f32_mat(kv, d, s + 9),
                    q_norm: f32_vec(hd, s + 10),
                    k_norm: f32_vec(hd, s + 11),
                    k_ctx_norm: f32_vec(hd, s + 12),
                    ffn_gate: f32_mat(cfg.n_ff, d, s + 13),
                    ffn_up: f32_mat(cfg.n_ff, d, s + 14),
                    ffn_down: f32_mat(d, cfg.n_ff, s + 15),
                }
            })
            .collect();
        let ntarget = cfg.target_layers.len();
        DraftWeights {
            cfg,
            rank: 0,
            nranks: 1,
            layers,
            mask_embd: f32_vec(d, 20),
            output_norm: f32_vec(d, 21),
            dspark_norm: f32_vec(d, 22),
            fuse: f32_vec((2 + 1) * ntarget, 23),
            markov_w1: f32_mat(32, 4, 24),
            joint: f32_mat(12, 2 * 4 + 2 * d, 25),
            joint_bias: f32_vec(12, 26),
            hidden_out: f32_mat(d, 4, 27),
            hidden_bias: f32_vec(d, 28),
        }
    }

    /// The synthetic f32 drafter for rank `rank` of `nranks`, sliced as the loader would (shared
    /// with the server-path tests in `spec.rs`, which pair it with the tiny target).
    pub(crate) fn synth_draft(rank: usize, nranks: usize) -> DraftWeights {
        if nranks == 1 {
            full_draft()
        } else {
            full_draft().sliced(rank, nranks)
        }
    }

    fn target_weights(rank: usize, nranks: usize) -> Weights {
        let n_embd = 32;
        let vocab = 32;
        let cfg = Config {
            n_embd,
            n_layer: 1,
            n_phys: 1,
            head_dim: 8,
            n_head: 4,
            n_head_kv: 4,
            n_ff: 32,
            n_expert: 1,
            n_expert_used: 1,
            swa: vec![false],
            n_swa: 1,
            loop_start: 0,
            loop_end: 0,
            loop_passes: 1,
            gate_rank: 0,
            block_size: 1,
            n_conv: 1,
            n_rel: 1,
            rel_extent: 1,
            rel_clip: 1.0,
            qk_clip: 1.0,
            log_floor: 1.0,
            log_alpha: 0.5,
            eps: 1e-6,
            situ_beta: 1.0,
            situ_lb: 0.0,
            w_scale: 1.0,
            softcap: 30.0,
            vocab_padded: vocab,
            vocab,
            eos: 0,
        };
        let full_out = f32_mat(vocab, n_embd, 99);
        let output = if nranks == 1 { full_out } else { rows_of(&full_out, rank, nranks) };
        Weights {
            cfg,
            rank,
            nranks,
            tok_embd: f32_mat(vocab, n_embd, 7),
            tok_norm: f32_vec(n_embd, 8),
            output,
            output_norm: f32_vec(n_embd, 9),
            output_res_query: f32_vec(n_embd, 10),
            loop_res_query: Vec::new(),
            loop_kv_res_query: Vec::new(),
            layers: vec![blank_layer(false)],
        }
    }

    fn plant(s: &mut Session, ntarget_ids: &[u32]) {
        s.feat.enable(ntarget_ids);
        for p in 0..3 {
            let mut a = vec![0.01 * (p as f32 + 1.0); 32];
            let mut b = vec![-0.02 * (p as f32 + 1.0); 32];
            a[0] = 0.3 + p as f32;
            b[1] = -0.4 - p as f32;
            s.feat.record(0, p, 0, &a);
            s.feat.record(0, p, 1, &b);
        }
        s.seq_mut(0).push_tokens(&[4, 5, 6]);
    }

    fn run(rank: usize, nranks: usize, comm: &mut dyn Comm, check_cache: bool) -> Vec<u32> {
        let draft = if nranks == 1 { full_draft() } else { full_draft().sliced(rank, nranks) };
        let target = target_weights(rank, nranks);
        let mut s = Session::new(&target, 32, Pool::new(1, None));
        let ids = draft.cfg.target_layers.clone();
        plant(&mut s, &ids);
        let mut d = DSparkDrafter::new(draft, &target).unwrap();
        let toks = d.draft(&mut s, comm, 0, 6, 2);
        assert_eq!(toks.len(), 2, "rank {rank} drafted {}", toks.len());
        if check_cache {
            let swa = d.kv_positions(0, 0);
            let full = d.kv_positions(0, 1);
            assert!(swa.contains(&2) && !swa.contains(&0) && !swa.contains(&1), "swa ctx {swa:?}");
            assert!(full.contains(&0) && full.contains(&1) && full.contains(&2), "full ctx {full:?}");
            // gamma 2 truncates the cached block to the anchor plus two proposals (positions 3, 4, 5).
            for p in 3..6 {
                assert!(swa.contains(&p) && full.contains(&p), "block {p} swa {swa:?} full {full:?}");
            }
            assert!(!swa.contains(&6) && !full.contains(&6), "gamma tail swa {swa:?} full {full:?}");
            let rows = d.ctx_rows();
            assert!(rows > 0, "first draft should fill context K/V");
            let again = d.draft(&mut s, comm, 0, 6, 2);
            assert_eq!(again, toks, "cached context changed the drafts");
            assert_eq!(d.ctx_rows(), rows, "second call recomputed context rows");
            d.accept(0, 1, 9);
            assert_eq!(d.accepted(0), (1, 9));
            let swa = d.kv_positions(0, 0);
            let full = d.kv_positions(0, 1);
            assert!(swa.contains(&4) && !swa.contains(&5) && !swa.contains(&6), "accept swa {swa:?}");
            assert!(full.contains(&0) && full.contains(&4) && !full.contains(&5) && !full.contains(&6), "accept full {full:?}");
            d.reset(0);
            assert!(d.kv_positions(0, 0).is_empty() && d.kv_positions(0, 1).is_empty());
        }
        toks
    }

    #[test]
    fn drafter_sharded_matches_full() {
        let solo = run(0, 1, &mut Solo, true);
        let comms = ThreadComm::group(4);
        let mut got = vec![Vec::new(); 4];
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for (rank, mut comm) in comms.into_iter().enumerate() {
                handles.push(scope.spawn(move || run(rank, 4, &mut comm, false)));
            }
            for (rank, h) in handles.into_iter().enumerate() {
                got[rank] = h.join().unwrap();
            }
        });
        for (rank, g) in got.iter().enumerate() {
            assert_eq!(g, &solo, "rank {rank}");
        }
    }

    /// The fast path proposes the same tokens as the reference path on the synthetic drafter
    /// (f32 weights: only summation order differs), sharded or not.
    #[test]
    fn fast_path_agrees_with_reference() {
        fn go(rank: usize, nranks: usize, comm: &mut dyn Comm) -> (Vec<u32>, Vec<u32>, DraftAgreement) {
            let draft = if nranks == 1 { full_draft() } else { full_draft().sliced(rank, nranks) };
            let target = target_weights(rank, nranks);
            let mut out = Vec::new();
            for path in [1u32, 0, 2] {
                let mut s = Session::new(&target, 32, Pool::new(2, None));
                let ids = draft.cfg.target_layers.clone();
                plant(&mut s, &ids);
                let w = DraftWeights { layers: draft.layers.iter().map(clone_layer).collect(), ..clone_head(&draft) };
                let mut d = DSparkDrafter::new(w, &target).unwrap();
                d.set_path_code(path);
                let toks = d.draft(&mut s, comm, 0, 6, 3);
                out.push((toks, d.agreement().clone()));
            }
            (out[0].0.clone(), out[1].0.clone(), out[2].1.clone())
        }
        let (r, f, a) = go(0, 1, &mut Solo);
        assert_eq!(r.len(), 3);
        assert_eq!(r, f, "fast vs ref (solo)");
        assert_eq!((a.calls, a.identical), (1, 1));
        let comms = ThreadComm::group(4);
        std::thread::scope(|scope| {
            let hs: Vec<_> = comms.into_iter().enumerate().map(|(rank, mut c)| scope.spawn(move || go(rank, 4, &mut c))).collect();
            for h in hs {
                let (r4, f4, a4) = h.join().unwrap();
                assert_eq!(r4, r, "sharded ref");
                assert_eq!(f4, f, "sharded fast");
                assert_eq!(a4.identical, 1);
            }
        });
    }

    fn clone_layer(l: &DraftLayer) -> DraftLayer {
        DraftLayer {
            attn_norm: l.attn_norm.clone(),
            ffn_norm: l.ffn_norm.clone(),
            dflare_norm: l.dflare_norm.clone(),
            wq: l.wq.clone(),
            wk: l.wk.clone(),
            wv: l.wv.clone(),
            wo: l.wo.clone(),
            k_ctx: l.k_ctx.clone(),
            v_ctx: l.v_ctx.clone(),
            q_norm: l.q_norm.clone(),
            k_norm: l.k_norm.clone(),
            k_ctx_norm: l.k_ctx_norm.clone(),
            ffn_gate: l.ffn_gate.clone(),
            ffn_up: l.ffn_up.clone(),
            ffn_down: l.ffn_down.clone(),
        }
    }

    fn clone_head(w: &DraftWeights) -> DraftWeights {
        DraftWeights {
            cfg: w.cfg.clone(),
            rank: w.rank,
            nranks: w.nranks,
            layers: Vec::new(),
            mask_embd: w.mask_embd.clone(),
            output_norm: w.output_norm.clone(),
            dspark_norm: w.dspark_norm.clone(),
            fuse: w.fuse.clone(),
            markov_w1: w.markov_w1.clone(),
            joint: w.joint.clone(),
            joint_bias: w.joint_bias.clone(),
            hidden_out: w.hidden_out.clone(),
            hidden_bias: w.hidden_bias.clone(),
        }
    }

    /// `local_argmax` picks exactly what the full softcap scan picks, including ties made by
    /// the softcap, saturated logits, NaN and -inf entries, and a zero cap.
    #[test]
    fn local_argmax_matches_full_scan() {
        fn scan(rank: usize, vocab: usize, cap: f32, base: &[f32], bias: &[f32]) -> (f32, u32) {
            let id0 = rank * base.len();
            let mut best = (f32::NEG_INFINITY, 0u32);
            for (j, (&b0, &b1)) in base.iter().zip(bias.iter()).enumerate() {
                let id = id0 + j;
                if id >= vocab {
                    break;
                }
                let sc = softcap(b0 + b1, cap);
                if sc > best.0 {
                    best = (sc, id as u32);
                }
            }
            best
        }
        let mut st = 12345u32;
        let mut rnd = || {
            st = st.wrapping_mul(1664525).wrapping_add(1013904223);
            ((st >> 8) & 0x00ff_ffff) as f32 / 16_777_216.0
        };
        let n = 4096;
        for case in 0..400 {
            let spread = [1.0f32, 10.0, 40.0, 200.0, 2000.0][case % 5];
            let shift = [0.0f32, 60.0, -60.0, 95.0, -95.0, 300.0][case % 6];
            let mut base: Vec<f32> = (0..n).map(|_| (rnd() - 0.5) * spread + shift).collect();
            let mut bias: Vec<f32> = (0..n).map(|_| (rnd() - 0.5) * spread * 0.1).collect();
            if case % 7 == 0 {
                // Near-ties: copies of the maximum and values a few ulps below it.
                let m = base.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                for k in 0..8 {
                    let j = (k * 397 + case) % n;
                    base[j] = m - k as f32 * 1e-6 * m.abs().max(1.0);
                    bias[j] = 0.0;
                }
            }
            if case % 11 == 0 {
                base[case % n] = f32::NAN;
                base[(case * 3) % n] = f32::NEG_INFINITY;
            }
            if case % 13 == 0 {
                for v in base.iter_mut() {
                    *v = f32::NEG_INFINITY;
                }
            }
            let cap = if case % 17 == 0 { 0.0 } else { 30.0 };
            let rank = case % 4;
            let vocab = if case % 3 == 0 { rank * n + n / 2 } else { 4 * n };
            let a = local_argmax(rank, vocab, cap, &base, &bias);
            let b = scan(rank, vocab, cap, &base, &bias);
            assert_eq!((a.0.to_bits(), a.1), (b.0.to_bits(), b.1), "case {case}");
        }
    }

    /// The contiguous, vectorized attention equals the reference within f32 reordering.
    #[test]
    fn attend_fast_matches_reference() {
        let (n_hq, gqa, hd) = (6usize, 3usize, 16usize);
        let n_hk = n_hq / gqa;
        let kvw = n_hk * hd;
        let mut cache = BTreeMap::new();
        for p in 0..40usize {
            cache.insert(p, (f32_vec(kvw, 100 + p as u32).iter().map(|x| x - 0.8).collect::<Vec<f32>>(), f32_vec(kvw, 500 + p as u32)));
        }
        let block_start = 32usize;
        let pool = Pool::new(3, None);
        for (swa, causal) in [(false, false), (true, false), (false, true), (true, true)] {
            let n_swa = 20usize;
            let lo = if swa { (block_start + 1).saturating_sub(n_swa) } else { 0 };
            let mut kpos = Vec::new();
            let mut kc: Vec<&[f32]> = Vec::new();
            let mut vc: Vec<&[f32]> = Vec::new();
            for (&p, (k, v)) in cache.range(lo..) {
                kpos.push(p);
                kc.push(k);
                vc.push(v);
            }
            let qv: Vec<Vec<f32>> = (0..8).map(|i| f32_vec(n_hq * hd, 900 + i).iter().map(|x| (x - 0.8) * 3.0).collect()).collect();
            let qs: Vec<&[f32]> = qv.iter().map(|q| q.as_slice()).collect();
            let qpos: Vec<usize> = (0..8).map(|i| block_start + i).collect();
            let fast = attend_fast(&pool, &qs, &qpos, &kpos, &kc, &vc, n_hq, gqa, hd, causal, 0.25);
            for i in 0..8 {
                let r = attend(&qv[i], &cache, block_start, block_start + i, n_hq, gqa, hd, n_swa, swa, causal, 0.25);
                for (a, b) in fast[i].iter().zip(&r) {
                    assert!((a - b).abs() <= 1e-5 * (1.0 + b.abs()), "swa {swa} causal {causal} q {i}: {a} vs {b}");
                }
            }
        }
    }

    /// `M * latent + c` equals `W_out * (hidden_out * latent + hidden_bias)` (f32 weights).
    #[test]
    fn lowrank_head_matches_direct_correction() {
        let target = target_weights(0, 1);
        let d = DSparkDrafter::new(full_draft(), &target).unwrap();
        let latent: Vec<f32> = f32_vec(4, 77).iter().map(|x| x - 0.8).collect();
        let pool = Pool::new(2, None);
        let lr = d.lowrank_logits(&pool, &latent);
        let corr = d.correction(&pool, &latent);
        let direct = gemm(&pool, &target.output, std::slice::from_ref(&corr)).pop().unwrap();
        assert_eq!(lr.len(), direct.len());
        for (a, b) in lr.iter().zip(&direct) {
            assert!((a - b).abs() <= 1e-5 * (1.0 + b.abs()), "{a} vs {b}");
        }
    }

    /// Target stand-in with the real head shape (n_embd 2304, vocab 201024 split by rank, Q8_0
    /// random rows). Only what the drafter reads is real-sized.
    fn target_real(rank: usize, nranks: usize, n_embd: usize, vocab: usize) -> Weights {
        let mut w = target_weights(0, 1);
        w.rank = rank;
        w.nranks = nranks;
        w.cfg.n_embd = n_embd;
        w.cfg.vocab = vocab;
        w.cfg.vocab_padded = vocab;
        let vpr = vocab / nranks;
        let rb = Fmt::Q8_0.row_bytes(n_embd);
        let mut data = vec![0u8; vpr * rb];
        let mut st = 0x9e37_79b9u32 ^ (rank as u32 * 7919);
        for r in 0..vpr {
            for b in 0..n_embd / 32 {
                let blk = &mut data[r * rb + b * 34..r * rb + b * 34 + 34];
                st = st.wrapping_mul(1664525).wrapping_add(1013904223);
                let dsc = 0.002 + 0.004 * ((st >> 8) & 0xffff) as f32 / 65536.0;
                blk[0..2].copy_from_slice(&half::f16::from_f32(dsc).to_bits().to_le_bytes());
                for j in 0..32 {
                    st = st.wrapping_mul(1664525).wrapping_add(1013904223);
                    blk[2 + j] = (st >> 24) as u8;
                }
            }
        }
        w.output = Mat { fmt: Fmt::Q8_0, rows: vpr, cols: n_embd, data };
        w.tok_embd = f32_mat(1024, n_embd, 7);
        w.tok_norm = f32_vec(n_embd, 8);
        w.output_norm = f32_vec(n_embd, 9);
        w.output_res_query = f32_vec(n_embd, 10);
        w
    }

    /// The real DSpark drafter GGUF: `$QUILL_DRAFT_GGUF`, else
    /// `~/models/inkling/dspark-Inkling-2-Mini-Q8_0.gguf`. `None` (the test is skipped with a
    /// note) when the file is not there, so `cargo test` passes on a machine without the model.
    fn real_draft_path() -> Option<std::path::PathBuf> {
        let p = std::env::var("QUILL_DRAFT_GGUF").map(std::path::PathBuf::from).unwrap_or_else(|_| {
            std::path::PathBuf::from(std::env::var("HOME").unwrap_or_default()).join("models/inkling/dspark-Inkling-2-Mini-Q8_0.gguf")
        });
        if p.is_file() {
            Some(p)
        } else {
            eprintln!("skipped: drafter GGUF not found at {} (set QUILL_DRAFT_GGUF)", p.display());
            None
        }
    }

    /// Drafter-only timing on the real drafter GGUF: 4 ranks in threads, synthetic features
    /// over a 550-token context. Run: `cargo test --release draft_microbench -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn draft_microbench() {
        let Some(path) = real_draft_path() else { return };
        let g = Gguf::open(&path).unwrap();
        let nranks = 4;
        let ctx = 550usize;
        let comms = ThreadComm::group(nranks);
        std::thread::scope(|scope| {
            let g = &g;
            let hs: Vec<_> = comms
                .into_iter()
                .enumerate()
                .map(|(rank, mut comm)| {
                    scope.spawn(move || {
                        let dw = DraftWeights::load(&Loader::full(g), rank, nranks).unwrap();
                        let cfg = dw.cfg.clone();
                        let target = target_real(rank, nranks, cfg.n_embd, cfg.vocab_padded);
                        let mut d = DSparkDrafter::new(dw, &target).unwrap();
                        if rank == 0 {
                            eprintln!("low-rank head build {:.1} ms (fmt {:?})", d.lr_build_ms, d.fast.lr_m.fmt);
                        }
                        let mut s = Session::new(&target, ctx + 64, Pool::new(3, None));
                        let ids = cfg.target_layers.clone();
                        s.feat.enable(&ids);
                        for p in 0..ctx {
                            for (k, &id) in ids.iter().enumerate() {
                                let h: Vec<f32> = f32_vec(cfg.n_embd, (p * 13 + k * 101 + 3) as u32).iter().map(|x| (x - 0.8) * 4.0).collect();
                                s.feat.record(0, p, id as usize, &h);
                            }
                        }
                        let toks: Vec<u32> = (0..ctx as u32).map(|i| 100 + i % 900).collect();
                        s.seq_mut(0).push_tokens(&toks);
                        d.set_bench_profile(true);
                        for (path, gammas) in [(0u32, vec![1usize, 2, 4, 2, 4, 2, 4]), (1, vec![2, 4, 2, 4]), (2, vec![2, 4, 4, 4])] {
                            d.set_path_code(path);
                            for gamma in gammas {
                                let t = std::time::Instant::now();
                                let out = d.draft(&mut s, &mut comm, 0, 500, gamma);
                                let ms = t.elapsed().as_secs_f64() * 1000.0;
                                if rank == 0 {
                                    eprintln!("path {path} gamma {gamma}: {ms:.2} ms {out:?}");
                                    eprintln!("  {}", d.bench_report().unwrap());
                                }
                            }
                        }
                    })
                })
                .collect();
            for h in hs {
                h.join().unwrap();
            }
        });
    }

    /// w14 policy simulator premises, on the real drafter weights (Q8_0 block, BF16 joint,
    /// NVFP4 candidate head with exact Q8_0 rescoring, low-rank Markov head), 4 ranks:
    /// 1. the gamma-g draft is the prefix of the gamma-7 draft (the last layer finishes only the
    ///    kept rows and the head pass covers g + 1 columns, so this needs every kept row's bits to
    ///    be independent of how many rows ride along);
    /// 2. the draft at a position does not depend on how the context rows reached the drafter:
    ///    all at once, one row per call (the recorder), or 1 + accepted rows per call with block
    ///    rows left behind by earlier drafts (the live loop).
    #[test]
    fn real_drafter_gamma_prefix_and_inject_invariance() {
        let Some(path) = real_draft_path() else { return };
        let g = Gguf::open(&path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
        let nranks = 4;
        // 8192-row head (2048 rows per rank, a multiple of 8 so the NVFP4 candidate head is built).
        let vocab = 8192usize;
        let (c0, c1) = (40usize, 52usize);
        let comms = ThreadComm::group(nranks);
        std::thread::scope(|scope| {
            let g = &g;
            let hs: Vec<_> = comms
                .into_iter()
                .enumerate()
                .map(|(rank, mut comm)| {
                    scope.spawn(move || {
                        let dw = DraftWeights::load(&Loader::full(g), rank, nranks).unwrap();
                        let cfg = dw.cfg.clone();
                        let ids = cfg.target_layers.clone();
                        let target = target_real(rank, nranks, cfg.n_embd, vocab);
                        let mut d = DSparkDrafter::new(dw, &target).unwrap();
                        assert!(d.fast.head_nv8.is_some(), "approximate head not built");
                        let feats = |p: usize| -> Vec<Vec<f32>> { (0..ids.len()).map(|k| f32_vec(cfg.n_embd, (p * 13 + k * 101 + 3) as u32).iter().map(|x| x * 3.0).collect()).collect() };
                        let tok = |p: usize| (100 + (p * 37) % 900) as u32;
                        let advance = |s: &mut Session, upto: usize| {
                            for p in s.pos_of(0)..upto {
                                for (k, &id) in ids.iter().enumerate() {
                                    s.feat.record(0, p, id as usize, &feats(p)[k]);
                                }
                                s.seq_mut(0).push_tokens(&[tok(p)]);
                            }
                        };
                        let fresh = |s: &mut Session, upto: usize| {
                            s.feat.enable(&ids);
                            advance(s, upto);
                        };
                        // 1. Prefix property at every gamma, at two positions.
                        let mut s = Session::new(&target, 128, Pool::new(3, None));
                        fresh(&mut s, c0);
                        let mut wide_at = Vec::new();
                        for pos in [c0, c1] {
                            advance(&mut s, pos);
                            let d7 = d.draft(&mut s, &mut comm, 0, tok(pos), 7);
                            assert_eq!(d7.len(), 7);
                            for gamma in (1..=6).rev() {
                                let dg = d.draft(&mut s, &mut comm, 0, tok(pos), gamma);
                                assert_eq!(dg[..], d7[..gamma], "rank {rank} pos {pos}: gamma {gamma} is not a prefix of gamma 7");
                            }
                            assert_eq!(d.draft(&mut s, &mut comm, 0, tok(pos), 7), d7, "gamma 7 repeat");
                            d.accept(0, 0, tok(pos));
                            wide_at.push(d7);
                        }
                        // 2a. Everything injected in one call at c1.
                        let mut d_once = DSparkDrafter::new(DraftWeights::load(&Loader::full(g), rank, nranks).unwrap(), &target).unwrap();
                        let mut s1 = Session::new(&target, 128, Pool::new(3, None));
                        fresh(&mut s1, c1);
                        let once = d_once.draft(&mut s1, &mut comm, 0, tok(c1), 7);
                        assert_eq!(once, wide_at[1], "rank {rank}: one-shot context differs from the stepped context");
                        // 2b. Live-loop pattern: drafts at uneven gaps, accept(n) leaves block rows behind.
                        let mut d_live = DSparkDrafter::new(DraftWeights::load(&Loader::full(g), rank, nranks).unwrap(), &target).unwrap();
                        let mut s2 = Session::new(&target, 128, Pool::new(3, None));
                        fresh(&mut s2, c0);
                        let mut pos = c0;
                        for (gamma, kept) in [(3usize, 2usize), (5, 0), (2, 2), (7, 4)] {
                            let _ = d_live.draft(&mut s2, &mut comm, 0, tok(pos), gamma);
                            d_live.accept(0, kept, tok(pos + 1 + kept));
                            pos += 1 + kept;
                            advance(&mut s2, pos);
                        }
                        assert_eq!(pos, c1);
                        let live = d_live.draft(&mut s2, &mut comm, 0, tok(c1), 7);
                        assert_eq!(live, wide_at[1], "rank {rank}: live-loop context differs");
                        // 3. Bit level, the two width-dependent parts. (a) The last block layer
                        // finishes only the kept rows: each kept row (and the Markov row riding in
                        // the last all-reduce) has the same bits at every width.
                        let mut ref7: Option<(Vec<Vec<u32>>, Vec<u32>)> = None;
                        for gamma in [7usize, 1, 2, 3, 4, 5, 6] {
                            let mut hidden = vec![d_live.w.mask_embd.clone(); cfg.block_size];
                            hidden[0] = embed_anchor(&target, tok(c1), cfg.n_embd);
                            let mut extra = vec![0f32; cfg.markov_rank];
                            d_live.own_markov_row(tok(c1), &mut extra);
                            d_live.run_block_fast(&s2, &mut comm, 0, c1, &mut hidden, 1..1 + gamma, &mut extra);
                            let bits: Vec<Vec<u32>> = hidden.iter().map(|h| h.iter().map(|x| x.to_bits()).collect()).collect();
                            let ebits: Vec<u32> = extra.iter().map(|x| x.to_bits()).collect();
                            match &ref7 {
                                None => ref7 = Some((bits, ebits)),
                                Some((b7, e7)) => {
                                    for i in 1..1 + gamma {
                                        assert_eq!(bits[i], b7[i], "rank {rank}: block row {i} at gamma {gamma}");
                                    }
                                    assert_eq!(&ebits, e7, "rank {rank}: Markov row at gamma {gamma}");
                                }
                            }
                        }
                        // (b) The head pass covers kept rows + 1 columns: same candidate scores and
                        // the same exactly-rescored pick for every column at every width.
                        let cols: Vec<Vec<f32>> = (0..8).map(|i| f32_vec(cfg.n_embd, 500 + i as u32).iter().map(|x| x * 2.0).collect()).collect();
                        let h8 = d_live.head_logits(&s2.pool, &cols);
                        for width in 1..8 {
                            let hw = d_live.head_logits(&s2.pool, &cols[..width]);
                            let rows = hw.rows;
                            for t in 0..width {
                                let a: Vec<u32> = hw.vals[t * rows..(t + 1) * rows].iter().map(|x| x.to_bits()).collect();
                                let b: Vec<u32> = h8.vals[t * rows..(t + 1) * rows].iter().map(|x| x.to_bits()).collect();
                                assert!(a == b, "rank {rank}: head column {t} at width {width}");
                                let (pa, pb) = (d_live.local_pick(&hw, t, Bias::Col(width - 1)), d_live.local_pick(&h8, t, Bias::Col(width - 1)));
                                assert_eq!((pa.0.to_bits(), pa.1), (pb.0.to_bits(), pb.1), "rank {rank}: pick {t} at width {width}");
                            }
                        }
                    })
                })
                .collect();
            for h in hs {
                h.join().unwrap();
            }
        });
    }


    /// The column uniforms of a draw, as `sample_token` turns the request RNG into them.
    fn uniforms(rng: u64, n: usize) -> Vec<f64> {
        let mut r = rng;
        (0..n)
            .map(|_| {
                r ^= r << 13;
                r ^= r >> 7;
                r ^= r << 17;
                (r >> 11) as f64 / (1u64 << 53) as f64
            })
            .collect()
    }

    /// Scalar statement of the quantile rule (written out independently of `sample_token`):
    /// softmax at `t` over the first `top_k` candidates, keep the shortest prefix whose mass
    /// reaches `top_p`, renormalise, return the first candidate whose cumulative mass reaches `u`.
    fn scalar_quantile(row: &[(f32, u32)], t: f32, top_p: f32, top_k: usize, u: f64) -> u32 {
        let k = if top_k == 0 { row.len() } else { top_k.min(row.len()) };
        let w: Vec<f64> = row[..k].iter().map(|c| (((c.0 - row[0].0) / t) as f64).exp()).collect();
        let z: f64 = w.iter().sum();
        let p: Vec<f64> = w.iter().map(|x| x / z).collect();
        let mut keep = k;
        if top_p < 1.0 {
            let mut acc = 0.0;
            for (i, q) in p.iter().enumerate() {
                acc += q;
                if acc >= top_p as f64 {
                    keep = i + 1;
                    break;
                }
            }
        }
        let z2: f64 = p[..keep].iter().sum();
        let mut acc = 0.0;
        for i in 0..keep {
            acc += p[i] / z2;
            if acc >= u {
                return row[i].1;
            }
        }
        row[keep - 1].1
    }

    fn test_draws() -> Vec<DraftDraw> {
        let mut v = Vec::new();
        for &rng in &[1u64, 77, 12_345, 999_999_937, 0x0123_4567_89ab_cdef] {
            for &(temperature, top_p, top_k) in &[(0.7f32, 0.95f32, 0u32), (1.0, 1.0, 0), (1.0, 0.9, 5), (0.05, 1.0, 0), (0.3, 1.0, 40)] {
                v.push(DraftDraw { rng, temperature, top_p, top_k, cut: 0.0 });
            }
        }
        v
    }

    type SampledRun = Vec<(Vec<u32>, Vec<Vec<(f32, u32)>>)>;

    /// The synthetic drafter with its Markov path amplified (markov_w1 x100, joint and
    /// hidden_out x10), so the Markov row of the previous proposal moves the next row's scores
    /// by about their spread: a wrong or missing row changes later proposals.
    fn amplified_draft(rank: usize, nranks: usize) -> DraftWeights {
        fn scale(m: &mut Mat, f: f32) {
            for c in m.data.chunks_exact_mut(4) {
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]) * f;
                c.copy_from_slice(&v.to_le_bytes());
            }
        }
        let mut w = full_draft();
        scale(&mut w.markov_w1, 100.0);
        scale(&mut w.joint, 10.0);
        scale(&mut w.hidden_out, 10.0);
        if nranks == 1 {
            w
        } else {
            w.sliced(rank, nranks)
        }
    }

    /// Sampled drafts (gamma 3) of the synthetic drafter for every test draw, with each call's
    /// candidate rows; then the greedy draft and the draft for a temperature-0 draw.
    /// Also a cut run per draw: cut just under the probability of proposal `i % 3` of the uncut
    /// draft, so the cut lands at the first proposal less likely than that (0, 1, 2 or none);
    /// checked here against the uncut draft and returned for the cross-rank comparison.
    fn sampled_run(rank: usize, nranks: usize, comm: &mut dyn Comm, path: u32, rows: usize) -> (SampledRun, SampledRun, Vec<u32>, Vec<u32>, (u64, u64)) {
        let target = target_weights(rank, nranks);
        let mut s = Session::new(&target, 32, Pool::new(2, None));
        let ids = synth_cfg().target_layers.clone();
        plant(&mut s, &ids);
        let mut d = DSparkDrafter::new(amplified_draft(rank, nranks), &target).unwrap();
        d.set_path_code(path);
        d.sample_rows = rows;
        let mut out = Vec::new();
        let mut cut_out = Vec::new();
        for (i, dr) in test_draws().into_iter().enumerate() {
            let toks = d.draft_sampled(&mut s, comm, 0, 6, 3, &dr);
            assert_eq!(toks.len(), 3);
            assert_eq!(d.last_rows.len(), 3, "one candidate row per drafted position");
            let rows_full = d.last_rows.clone();
            let qs: Vec<f64> = toks.iter().zip(&rows_full).map(|(&t, r)| pick_prob(r, &dr, t)).collect();
            // Just under proposal i % 3's probability, so the fast and reference paths (whose
            // probabilities differ in the last bits) cut at the same place.
            let cut = (qs[i % 3] * 0.9999) as f32;
            let keep = qs.iter().position(|&q| q < f64::from(cut)).unwrap_or(3);
            let cdr = DraftDraw { cut, ..dr };
            let ct = d.draft_sampled(&mut s, comm, 0, 6, 3, &cdr);
            assert_eq!(ct[..], toks[..keep], "rank {rank} draw {i}: cut {cut} keeps the proposals before the first less likely one");
            assert_eq!(row_bits(&d.last_rows), row_bits(&rows_full[..(keep + 1).min(3)]), "rank {rank} draw {i}: rows up to the cut");
            cut_out.push((ct, d.last_rows.clone()));
            out.push((toks, rows_full));
        }
        let greedy = d.draft(&mut s, comm, 0, 6, 3);
        let cold = d.draft_sampled(&mut s, comm, 0, 6, 3, &DraftDraw { rng: 5, temperature: 0.0, top_p: 0.9, top_k: 3, cut: 0.0 });
        (out, cut_out, greedy, cold, (d.row_steps, d.row_misses))
    }

    fn row_bits(r: &[Vec<(f32, u32)>]) -> Vec<Vec<(u32, u32)>> {
        r.iter().map(|row| row.iter().map(|c| (c.0.to_bits(), c.1)).collect()).collect()
    }

    /// w19: sampled proposals. (1) On the unsharded drafter, each position's candidate row is the
    /// whole draft distribution sorted by score desc, id asc, and the proposal is the scalar
    /// quantile rule over it at that column's uniform (the (i+1)-th draw), on the fast and the
    /// reference path alike. (2) Sharded over 4 ThreadComm ranks, every rank proposes the same
    /// tokens from bit-identical rows, equal to the unsharded proposals, whatever number of
    /// Markov rows rides in the gather (0: every step fetches its row). (3) Temperature 0 is the
    /// greedy draft, bit for bit.
    #[test]
    fn sampled_drafts_match_full_reference_on_every_rank() {
        let draws = test_draws();
        let (full_ref, cut_ref, greedy, cold, _) = sampled_run(0, 1, &mut Solo, 1, 2);
        let (full_fast, cut_fast, greedy_f, cold_f, _) = sampled_run(0, 1, &mut Solo, 0, 2);
        let cut_lens: Vec<usize> = cut_ref.iter().map(|c| c.0.len()).collect();
        assert_eq!(cut_lens, cut_fast.iter().map(|c| c.0.len()).collect::<Vec<_>>(), "fast vs reference cuts");
        for len in 0..=3 {
            assert!(cut_lens.contains(&len), "cuts should land everywhere: {cut_lens:?}");
        }
        assert_eq!(cold, greedy, "temperature 0 must be the greedy draft");
        assert_eq!((&cold_f, &greedy_f), (&greedy_f, &greedy), "fast greedy");
        let vocab = synth_cfg().vocab_unpadded;
        let mut distinct = std::collections::BTreeSet::new();
        for (i, dr) in draws.iter().enumerate() {
            let (toks, rows) = &full_ref[i];
            assert_eq!(toks, &full_fast[i].0, "draw {i}: fast vs reference sampled drafts");
            let u = uniforms(dr.rng, 3);
            for (c, row) in rows.iter().enumerate() {
                assert_eq!(row.len(), vocab, "draw {i} col {c}: the row holds the whole distribution");
                let mut ids: Vec<u32> = row.iter().map(|x| x.1).collect();
                ids.sort_unstable();
                assert_eq!(ids, (0..vocab as u32).collect::<Vec<_>>());
                assert!(row.windows(2).all(|w| cand_order(&w[0], &w[1]) != std::cmp::Ordering::Greater), "draw {i} col {c}: row order");
                let want = scalar_quantile(row, dr.temperature, dr.top_p, dr.top_k as usize, u[c]);
                assert_eq!(toks[c], want, "draw {i} col {c}: proposal is not the quantile pick at u={}", u[c]);
                distinct.insert(toks[c]);
            }
            for (a, b) in rows.iter().zip(&full_fast[i].1) {
                let ia: Vec<u32> = a.iter().map(|x| x.1).collect();
                let ib: Vec<u32> = b.iter().map(|x| x.1).collect();
                assert_eq!(ia, ib, "draw {i}: fast vs reference row order");
            }
        }
        assert!(distinct.len() > 8, "sampled drafts should spread over the vocabulary: {distinct:?}");
        for (path, rows) in [(0u32, 0usize), (0, 1), (0, 4), (1, 2)] {
            let comms = ThreadComm::group(4);
            let got: Vec<_> = std::thread::scope(|scope| {
                let hs: Vec<_> = comms.into_iter().enumerate().map(|(rank, mut c)| scope.spawn(move || sampled_run(rank, 4, &mut c, path, rows))).collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for (rank, (run, cuts, g, cold4, stats)) in got.iter().enumerate() {
                for (i, c) in cuts.iter().enumerate() {
                    assert_eq!(c.0, got[0].1[i].0, "path {path} rows {rows} rank {rank} draw {i}: cut drafts differ between ranks");
                    assert_eq!(row_bits(&c.1), row_bits(&got[0].1[i].1), "path {path} rows {rows} rank {rank} draw {i}: cut rows differ between ranks");
                    assert_eq!(c.0, cut_ref[i].0, "path {path} rows {rows} rank {rank} draw {i}: sharded vs unsharded cut");
                }
                assert_eq!(g, &greedy, "path {path} rank {rank}: greedy draft");
                assert_eq!(cold4, &greedy, "path {path} rank {rank}: temperature 0");
                if path == 0 {
                    // Steps that need a row: positions 0 and 1 of every uncut call, and those
                    // before the cut position of every cut call.
                    let cut_steps: u64 = cut_ref.iter().map(|c| c.0.len().min(2) as u64).sum();
                    assert_eq!(stats.0, 2 * draws.len() as u64 + cut_steps, "path {path} rows {rows} rank {rank}: row steps");
                    if rows == 0 {
                        assert_eq!(stats.1, stats.0, "rows 0: every step fetches its row");
                    }
                }
                for (i, (toks, rws)) in run.iter().enumerate() {
                    assert_eq!(toks, &got[0].0[i].0, "path {path} rows {rows} rank {rank} draw {i}: tokens differ between ranks");
                    assert_eq!(row_bits(rws), row_bits(&got[0].0[i].1), "path {path} rows {rows} rank {rank} draw {i}: rows differ between ranks");
                    assert_eq!(toks, &full_ref[i].0, "path {path} rows {rows} rank {rank} draw {i}: sharded vs unsharded proposals");
                    for (a, b) in rws.iter().zip(&full_ref[i].1) {
                        assert_eq!(a.len(), b.len());
                        for (x, y) in a.iter().zip(b) {
                            assert_eq!(x.1, y.1, "draw {i}: sharded row order");
                            assert!((x.0 - y.0).abs() <= 1e-5, "draw {i}: score {} vs {}", x.0, y.0);
                        }
                    }
                }
            }
            if path == 0 && rows == 1 {
                let (steps, misses) = got[0].4;
                assert!(misses > 0 && misses < steps, "rows 1 should both carry and miss: {misses}/{steps}");
            }
        }
    }

    /// Exact local selection: the merge of per-rank top-k lists is the global top-k of the whole
    /// row under the candidate order, including raw ties, cap 0 and the full-scan fallback.
    #[test]
    fn local_top_exact_merges_to_the_global_top() {
        let n = 96usize;
        for (case, cap) in [(0u32, 30.0f32), (1, 0.0), (2, 30.0), (3, 2.0)] {
            let base: Vec<f32> = (0..n)
                .map(|j| match case {
                    // Few distinct values: many raw ties straddle every cut.
                    1 | 2 => ((j * 7) % 5) as f32 * 0.5,
                    3 => 50.0 + ((j * 13) % 17) as f32,
                    _ => ((j * 37 % 101) as f32 - 50.0) * 0.37,
                })
                .collect();
            let bias: Vec<f32> = (0..n).map(|j| if case == 0 { ((j * 11) % 7) as f32 * 0.01 } else { 0.0 }).collect();
            let mut full: Vec<(f32, u32)> = (0..n).map(|j| (softcap(base[j] + bias[j], cap), j as u32)).collect();
            full.sort_by(cand_order);
            for k in [1usize, 5, 24, 40, 96] {
                for nranks in [1usize, 2, 4] {
                    let per = n / nranks;
                    let mut all = Vec::new();
                    for r in 0..nranks {
                        let loc = local_top_exact(r, n, cap, &base[r * per..(r + 1) * per], &bias[r * per..(r + 1) * per], k);
                        assert!(loc.len() <= k);
                        for j in 0..k {
                            let (sc, id) = loc.get(j).copied().unwrap_or((f32::NEG_INFINITY, 0));
                            all.push(sc);
                            all.push(id as f32);
                        }
                    }
                    let merged = merge_row(&all, nranks, 2 * k, k);
                    let want: Vec<(u32, u32)> = full[..k].iter().map(|c| (c.0.to_bits(), c.1)).collect();
                    let got: Vec<(u32, u32)> = merged.iter().map(|c| (c.0.to_bits(), c.1)).collect();
                    assert_eq!(got, want, "case {case} k {k} nranks {nranks}");
                }
            }
        }
    }

    /// A degenerate one-candidate row still consumes the column's draw.
    #[test]
    fn draft_pick_keeps_columns_aligned() {
        let dr = DraftDraw { rng: 99, temperature: 1.0, top_p: 1.0, top_k: 0, cut: 0.0 };
        let mut a = 99u64;
        assert_eq!(draft_pick(&[(1.0, 7)], &dr, &mut a), 7);
        let mut b = 99u64;
        let _ = sample_token(&[(1.0, 7), (0.5, 8)], 1.0, 1.0, 0, &mut b);
        assert_eq!(a, b, "one draw either way");
    }

    /// w19 on the real drafter weights (NVFP4 candidate head with exact Q8_0 rescoring, low-rank
    /// Markov head, BF16 joint), 4 ranks: sampled proposals and their rows are identical on every
    /// rank; the gamma-g sampled draft is the prefix of the gamma-7 draft for the same draw (the
    /// premise the gamma policy prices with); the row's best candidate at position 0 is the
    /// greedy proposal with the same score bits (the same exact rescoring); temperature 0 is the
    /// greedy draft.
    #[test]
    fn real_drafter_sampled_ranks_agree_and_prefix() {
        let Some(path) = real_draft_path() else { return };
        let g = Gguf::open(&path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
        let nranks = 4;
        let vocab = 8192usize;
        let ctx = 48usize;
        let draws: Vec<DraftDraw> = [(3u64, 0.7f32, 0.95f32, 0u32), (0xABCD_EF01_2345_6789, 1.0, 1.0, 0), (42, 1.0, 0.9, 40), (7, 0.3, 1.0, 0)]
            .iter()
            .map(|&(rng, temperature, top_p, top_k)| DraftDraw { rng, temperature, top_p, top_k, cut: 0.0 })
            .collect();
        let comms = ThreadComm::group(nranks);
        type RankOut = (Vec<u32>, f32, Vec<Vec<u32>>, Vec<Vec<Vec<(u32, u32)>>>, Vec<u32>, (u64, u64));
        let got: Vec<RankOut> = std::thread::scope(|scope| {
            let g = &g;
            let draws = &draws;
            let hs: Vec<_> = comms
                .into_iter()
                .enumerate()
                .map(|(rank, mut comm)| {
                    scope.spawn(move || {
                        let dw = DraftWeights::load(&Loader::full(g), rank, nranks).unwrap();
                        let cfg = dw.cfg.clone();
                        let ids = cfg.target_layers.clone();
                        let target = target_real(rank, nranks, cfg.n_embd, vocab);
                        let mut d = DSparkDrafter::new(dw, &target).unwrap();
                        assert!(d.fast.head_nv8.is_some(), "approximate head not built");
                        let mut s = Session::new(&target, 128, Pool::new(3, None));
                        s.feat.enable(&ids);
                        for p in 0..ctx {
                            for (k, &id) in ids.iter().enumerate() {
                                let h: Vec<f32> = f32_vec(cfg.n_embd, (p * 13 + k * 101 + 3) as u32).iter().map(|x| x * 3.0).collect();
                                s.feat.record(0, p, id as usize, &h);
                            }
                            s.seq_mut(0).push_tokens(&[(100 + (p * 37) % 900) as u32]);
                        }
                        let anchor = 123u32;
                        let greedy = d.draft(&mut s, &mut comm, 0, anchor, 7);
                        let greedy_score = d.draft_scores()[0];
                        let mut toks = Vec::new();
                        let mut rows = Vec::new();
                        for dr in draws {
                            let d7 = d.draft_sampled(&mut s, &mut comm, 0, anchor, 7, dr);
                            assert_eq!(d7.len(), 7);
                            rows.push(row_bits(&d.last_rows));
                            let best0 = d.last_rows[0][0];
                            assert_eq!((best0.0.to_bits(), best0.1), (greedy_score.to_bits(), greedy[0]), "rank {rank}: row best at position 0 vs the greedy pick");
                            // The cut at the default threshold keeps the proposals before the
                            // first one the drafter gives less probability.
                            let qs: Vec<f64> = d7.iter().zip(d.last_rows.iter()).map(|(&t, r)| pick_prob(r, dr, t)).collect();
                            let cdr = DraftDraw { cut: crate::model::draft_cut_default(dr.temperature), ..*dr };
                            let keep = qs.iter().position(|&q| q < f64::from(cdr.cut)).unwrap_or(7);
                            let dc = d.draft_sampled(&mut s, &mut comm, 0, anchor, 7, &cdr);
                            assert_eq!(dc[..], d7[..keep], "rank {rank}: cut at the default threshold");
                            for gamma in [1usize, 3, 6] {
                                let dg = d.draft_sampled(&mut s, &mut comm, 0, anchor, gamma, dr);
                                assert_eq!(dg[..], d7[..gamma], "rank {rank}: sampled gamma {gamma} is not a prefix of gamma 7");
                            }
                            toks.push(d7);
                        }
                        let cold = d.draft_sampled(&mut s, &mut comm, 0, anchor, 7, &DraftDraw { rng: 9, temperature: 0.0, top_p: 1.0, top_k: 0, cut: 0.0 });
                        assert_eq!(cold, greedy, "rank {rank}: temperature 0");
                        (greedy, greedy_score, toks, rows, cold, (d.row_steps, d.row_misses))
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for r in 1..nranks {
            assert_eq!(got[r].0, got[0].0, "rank {r}: greedy drafts");
            assert_eq!(got[r].2, got[0].2, "rank {r}: sampled drafts differ between ranks");
            assert_eq!(got[r].3, got[0].3, "rank {r}: sampled rows differ between ranks");
            assert_eq!(got[r].5, got[0].5, "rank {r}: row fetches");
        }
        for (i, row) in got[0].3.iter().enumerate() {
            assert!(row.iter().all(|c| c.len() == SAMPLE_CANDIDATES), "draw {i}: every position's row holds {SAMPLE_CANDIDATES} candidates");
        }
        eprintln!("real drafter sampled: greedy {:?} sampled {:?} row steps/misses {:?}", got[0].0, got[0].2, got[0].5);
    }

    /// w24: pruning keeps every row at or above the dirty mark (not yet turned into drafter K/V)
    /// and at or above `keep_from`, plus the listed anchors; it drops the rest.
    #[test]
    fn feature_prune_keeps_unconsumed_rows_and_anchors() {
        let mut f = FeatureStore::default();
        f.enable(&[0, 1]);
        for p in 0..20 {
            f.record(0, p, 0, &[p as f32; 4]);
            f.record(0, p, 1, &[-(p as f32); 4]);
        }
        f.record(0, 20, 0, &[1.0; 4]);
        assert!(f.snapshot(0, 20).is_none(), "a row missing a layer reads as absent");
        // Nothing consumed yet: the dirty mark (0) keeps everything.
        f.prune(0, 15, &[4]);
        assert_eq!(f.positions(0).len(), 21);
        // The drafter consumed up to the anchor, then a verify recorded 12.. again.
        assert_eq!(f.take_dirty(0), 0);
        f.record(0, 12, 0, &[7.0; 4]);
        f.prune(0, 15, &[4, 9]);
        assert_eq!(f.positions(0), vec![4, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20]);
        assert_eq!(f.snapshot(0, 9).unwrap()[1], vec![-9.0; 4], "a kept anchor reads unchanged");
        assert_eq!(f.slot_bytes(0), 11 * f.row_bytes(4));
        f.rollback(0, 13);
        assert_eq!(f.positions(0), vec![4, 9, 12]);
    }

    #[test]
    fn draft_empty_without_anchor_features() {
        let target = target_weights(0, 1);
        let mut s = Session::new(&target, 16, Pool::new(1, None));
        let mut d = DSparkDrafter::new(full_draft(), &target).unwrap();
        assert!(d.draft(&mut s, &mut Solo, 0, 1, 2).is_empty());
        s.seq_mut(0).push_tokens(&[1]);
        assert!(d.draft(&mut s, &mut Solo, 0, 1, 2).is_empty());
        assert!(d.draft(&mut s, &mut Solo, 0, 1, 0).is_empty());
    }

    #[test]
    fn logits_from_base_and_bias() {
        let once = softcap(100.0, 30.0);
        let twice = softcap(softcap(100.0, 30.0), 30.0);
        assert_ne!(once.to_bits(), twice.to_bits());
        assert!(once > 29.0 && twice < once);
    }

    #[test]
    fn accept_drops_rejected_draft_positions() {
        // block_start is 3. accept(n=1) keeps the anchor re-feed and the first proposal, drops the rest.
        let _ = run(0, 1, &mut Solo, true);
    }

    #[test]
    fn dspark_spec_matches_plain_on_tiny() {
        use crate::model::batch_test::tiny;
        use crate::model::{generate, BatchEntry, Session};
        let w = tiny(0, 1);
        let prompt = [4u32, 5, 6, 7, 8, 9, 10, 11];
        let n_gen = 6usize;
        let step = |s: &mut Session, toks: &[u32]| {
            w.step_mixed(&[BatchEntry { slot: 0, tokens: toks.to_vec(), want_logits: true, verify: false }], s, &mut Solo).best.1
        };
        let mut plain = Session::new(&w, 64, Pool::new(1, None));
        let mut last = step(&mut plain, &prompt);
        let mut plain_toks = Vec::new();
        for _ in 0..n_gen {
            plain_toks.push(last);
            if last == w.cfg.eos {
                break;
            }
            last = step(&mut plain, &[last]);
        }
        let plain_fp = plain.state_fp(0);

        let run_spec = |tk: [f64; 6]| {
            let mut s = Session::new(&w, 64, Pool::new(1, None));
            s.spec_tk = tk;
            let mut d = DSparkDrafter::new(full_draft(), &w).unwrap();
            let ids = d.target_ids().to_vec();
            s.feat.enable(&ids);
            let first = step(&mut s, &prompt);
            let got = generate(&w, &mut s, &mut Solo, &mut d, 0, first, n_gen).unwrap();
            let pos = s.pos_of(0);
            for layer in 0..2 {
                for p in d.kv_positions(0, layer) {
                    assert!(p < pos, "drafter kv {p} survived past target pos {pos}");
                }
            }
            d.reset(0);
            assert!(d.kv_positions(0, 0).is_empty() && d.kv_positions(0, 1).is_empty());
            (got, s.state_fp(0))
        };
        // Equal t(k) picks gamma 4, so the synthetic drafter actually proposes a block.
        let (got, fp) = run_spec([0.0, 40.0, 40.0, 40.0, 40.0, 40.0]);
        assert_eq!(got, plain_toks);
        assert_eq!(fp, plain_fp);
        // Gamma 0 never calls the drafter. The path is the plain loop.
        let (got0, fp0) = run_spec([0.0; 6]);
        assert_eq!(got0, plain_toks);
        assert_eq!(fp0, plain_fp);
    }

    #[test]
    fn drafter_loads_real_gguf() {
        let Some(path) = real_draft_path() else { return };
        let g = Gguf::open(&path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
        let cfg = DraftConfig::from_header(&g.h).unwrap();
        assert_eq!(cfg.n_layer, 3);
        assert_eq!(cfg.block_size, 8);
        assert_eq!(cfg.n_swa, 1025);
        assert_eq!(cfg.swa, vec![true, false, true]);
        assert_eq!(cfg.target_layers, vec![5, 23, 41, 48]);
        assert!(!cfg.causal);
        assert!(!cfg.sample_from_anchor);
        assert_eq!(cfg.markov_rank, 256);
        assert_eq!(cfg.vocab_padded, 201024);
        assert_eq!(cfg.vocab_unpadded, 200058);
        assert!(draft_body_complete(&g), "drafter GGUF truncated: {} bytes", g.mmap.len());
        for (rank, nranks) in [(0, 1), (0, 4), (3, 4)] {
            let w = DraftWeights::load(&Loader::full(&g), rank, nranks).unwrap();
            assert_eq!(w.layers[0].wq.fmt, Fmt::Q8_0);
            assert_eq!(w.layers[0].wq.rows, cfg.n_head / nranks * cfg.head_dim);
            assert_eq!(w.layers[0].wo.rows, cfg.n_embd);
            assert_eq!(w.layers[0].wo.cols, cfg.n_head / nranks * cfg.head_dim);
            assert_eq!(w.layers[0].ffn_down.cols, cfg.n_ff / nranks);
            assert_eq!(w.layers[0].q_norm.len(), cfg.head_dim);
            assert!(!w.cfg.swa[1]);
            assert_eq!(w.markov_w1.rows, cfg.vocab_padded / nranks);
            assert_eq!(w.markov_w1.cols, cfg.markov_rank);
            assert_eq!(w.markov_w1.fmt, Fmt::BF16);
            let mut row = vec![0f32; w.markov_w1.cols];
            dequant_row(w.markov_w1.fmt, w.markov_w1.row(0), &mut row);
            assert!(row.iter().any(|v| *v != 0.0), "rank {rank} markov row is zero");
        }
    }
}
