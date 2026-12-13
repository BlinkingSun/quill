use crate::config::Config;
use crate::loader::{self, Loader, ShardWriter};
use crate::mat::{self, Fmt, Mat};
use anyhow::{bail, Context, Result};
use std::path::Path;
use std::time::Instant;

pub struct Layer {
    pub swa: bool,
    /// rows: [q (H/N*hd) | gate (H/N*hd) | rel (H/N*n_rel)] -- one pass over the shared input.
    /// The unfused wq / wgate / wrel copies are dropped once this exists.
    pub wqgr: Mat,
    pub wk: Mat,
    pub wv: Mat,
    pub wo: Mat,
    pub wsink: Mat,
    pub k_conv_proj: Option<Mat>,
    pub v_conv_proj: Option<Mat>,
    pub q_clip: Vec<f32>,
    pub rel_clip: Vec<f32>,
    /// [extent][n_rel]
    pub rel_bias: Vec<f32>,
    pub extent: usize,
    pub k_conv: Vec<f32>,
    pub v_conv: Vec<f32>,
    pub attn_post_conv: Vec<f32>,
    pub ffn_post_conv: Vec<f32>,
    pub attn_norm: Option<Vec<f32>>,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub v_norm: Option<Vec<f32>>,
    /// (number of queries, queries row-major)
    pub attn_res_query: Option<(usize, Vec<f32>)>,
    pub ffn_res_query: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub router: Mat,
    pub probs_b: Option<Vec<f32>>,
    pub gu: Vec<Mat>,
    pub down: Vec<Mat>,
    pub gu_scale: Option<Vec<f32>>,
    pub down_scale: Option<Vec<f32>>,
    pub loop_down: Vec<Mat>,
    pub loop_gain: Vec<Mat>,
    pub loop_forget: Vec<Mat>,
}

pub struct Weights {
    pub cfg: Config,
    pub rank: usize,
    pub nranks: usize,
    pub tok_embd: Mat,
    pub tok_norm: Vec<f32>,
    pub output: Mat,
    pub output_norm: Vec<f32>,
    pub output_res_query: Vec<f32>,
    pub loop_res_query: Vec<f32>,
    pub loop_kv_res_query: Vec<f32>,
    pub layers: Vec<Layer>,
}

struct Globals {
    tok_embd: Mat,
    tok_norm: Vec<f32>,
    output: Mat,
    output_norm: Vec<f32>,
    output_res_query: Vec<f32>,
    loop_res_query: Vec<f32>,
    loop_kv_res_query: Vec<f32>,
}

/// Stack matrices with the same format and width into one (rows concatenated).
fn concat_rows(ms: &[&Mat]) -> Result<Mat> {
    let f = ms[0].fmt;
    let cols = ms[0].cols;
    if ms.iter().any(|m| m.fmt != f || m.cols != cols) {
        bail!("concat_rows: mismatched formats or widths");
    }
    let mut data = Vec::with_capacity(ms.iter().map(|m| m.data.len()).sum());
    for m in ms {
        data.extend_from_slice(&m.data);
    }
    Ok(Mat { fmt: f, rows: ms.iter().map(|m| m.rows).sum(), cols, data })
}

/// Repack a matrix into its 8-row-group compute layout when it qualifies (lossless).
fn fast(m: Mat) -> Result<Mat> {
    // v1 cuts move large slices into the recording and hand back an empty
    // placeholder. Those Weights are discarded; skip the repack so `row` is
    // not indexed. A real load always has the bytes.
    if m.data.is_empty() || std::env::var("QUILL_NOREPACK").is_ok() || m.rows % 8 != 0 {
        return Ok(m);
    }
    Ok(match m.fmt {
        Fmt::Nv16 => crate::repack::to_nv8(&m, None)?,
        Fmt::Q8_0 if std::env::var("QUILL_Q8X8").is_ok() => crate::repack::to_q8x8(&m)?,
        _ => m,
    })
}

/// F32 tensors that hold bf16 values are stored as bf16 (exact) to halve their memory traffic.
fn slim(m: Mat) -> Mat {
    if std::env::var("QUILL_NOSLIM").is_ok() {
        return m;
    }
    crate::mat::f32_to_bf16w_lossless(&m).unwrap_or(m)
}

fn pack_f32(v: &[f32]) -> Mat {
    pack_shaped(v, v.len().max(1), if v.is_empty() { 0 } else { 1 })
}

fn pack_shaped(v: &[f32], rows: usize, cols: usize) -> Mat {
    debug_assert_eq!(rows * cols, v.len());
    let mut data = Vec::with_capacity(v.len() * 4);
    for x in v {
        data.extend_from_slice(&x.to_le_bytes());
    }
    Mat { fmt: Fmt::F32, rows, cols, data }
}

/// `blk.N.loop_msg_query` rows are `[attn, k, v, mlp]` (q, k, v, ffn).
/// The inkling2 globals store, for core layer i:
///   `loop_res_query` rows `[2i, 2i+1)` = (attn, mlp)
///   `loop_kv_res_query` rows `[2i, 2i+1)` = (k, v)
/// Byte-identity is checked by `prove_loop_files` (`quill info OLD --map NEW`),
/// which streams one tensor at a time. `cargo test` does not open the GGUFs.
pub(crate) fn pack_msg_queries(layers: &[Vec<f32>], d: usize) -> Result<(Vec<f32>, Vec<f32>)> {
    let mut res = Vec::with_capacity(layers.len() * 2 * d);
    let mut kv = Vec::with_capacity(layers.len() * 2 * d);
    for (i, m) in layers.iter().enumerate() {
        if m.len() != 4 * d {
            bail!("loop_msg_query layer {i}: expected {} values, got {}", 4 * d, m.len());
        }
        res.extend_from_slice(&m[0..d]);
        res.extend_from_slice(&m[3 * d..4 * d]);
        kv.extend_from_slice(&m[d..2 * d]);
        kv.extend_from_slice(&m[2 * d..3 * d]);
    }
    Ok((res, kv))
}

fn load_loop_queries(ld: &Loader, cfg: &Config) -> Result<(Vec<f32>, Vec<f32>)> {
    if cfg.loop_passes <= 1 {
        return Ok((Vec::new(), Vec::new()));
    }
    if ld.header().has("loop_res_query.weight") {
        return Ok((ld.f32("loop_res_query.weight")?, ld.f32("loop_kv_res_query.weight")?));
    }
    let d = cfg.n_embd;
    let mut rows = Vec::with_capacity(cfg.loop_end - cfg.loop_start);
    for ip in cfg.loop_start..cfg.loop_end {
        let name = format!("blk.{ip}.loop_msg_query.weight");
        rows.push(ld.f32(&name).with_context(|| format!("missing {name}"))?);
    }
    pack_msg_queries(&rows, d)
}

/// inkling2_loop renamed the loop controllers. Same bytes, different tensor name.
fn loop_weight(ld: &Loader, ip: usize, old_kind: &str, new_kind: &str, part: &str) -> Result<Mat> {
    let old = format!("blk.{ip}.loop_{old_kind}_{part}.weight");
    let new = format!("blk.{ip}.loop_{new_kind}_ctrl_{part}.weight");
    if ld.header().has(&old) {
        ld.whole(&old)
    } else if ld.header().has(&new) {
        ld.whole(&new)
    } else {
        bail!("missing loop controller {old} / {new}")
    }
}

fn build_layer(ld: &Loader, cfg: &Config, ip: usize, rank: usize, nranks: usize) -> Result<Layer> {
    let (h, kvh, hd, ff) = (cfg.n_head, cfg.n_head_kv, cfg.head_dim, cfg.n_ff);
    let (hpr, kvpr, fpr) = (h / nranks, kvh / nranks, ff / nranks);
    let r = rank;
    let p = |s: &str| format!("blk.{ip}.{s}");
    let iv = cfg.loop_visit(ip);
    let swa = cfg.swa[iv];
    let hr = (r * hpr * hd, (r + 1) * hpr * hd);
    let kr = (r * kvpr * hd, (r + 1) * kvpr * hd);
    let wq = ld.slice(&p("attn_q.weight"), None, &[hr], None)?;
    let wgate = ld.slice(&p("attn_gate.weight"), None, &[hr], None)?;
    let wk = ld.slice(&p("attn_k.weight"), None, &[kr], None)?;
    let wv = ld.slice(&p("attn_v.weight"), None, &[kr], None)?;
    let wrel = ld.slice(&p("attn_rel.weight"), None, &[(r * hpr * cfg.n_rel, (r + 1) * hpr * cfg.n_rel)], None)?;
    let wsink = ld.slice(&p("attn_sink_proj.weight"), None, &[(r * hpr, (r + 1) * hpr)], None)?;
    let wo = ld.slice(&p("attn_output.weight"), None, &[(0, cfg.n_embd)], Some(hr))?;
    let (k_conv_proj, v_conv_proj) = if !swa {
        let cr = (r * kvpr * cfg.n_conv, (r + 1) * kvpr * cfg.n_conv);
        (
            Some(ld.slice(&p("attn_k_conv_proj.weight"), None, &[cr], None)?),
            Some(ld.slice(&p("attn_v_conv_proj.weight"), None, &[cr], None)?),
        )
    } else {
        (None, None)
    };
    let q_clip = ld.rows_f32(&p("attn_q_clip.weight"), r * hpr, (r + 1) * hpr)?;
    let rel_clip = ld.rows_f32(&p("attn_rel_clip.weight"), r * hpr, (r + 1) * hpr)?;
    let rb = ld.whole(&p("attn_rel_bias.weight"))?;
    let extent = rb.rows;
    let rel_bias = rb.to_f32();
    let k_conv = ld.rows_f32(&p("attn_k_conv.weight"), kr.0, kr.1)?;
    let v_conv = ld.rows_f32(&p("attn_v_conv.weight"), kr.0, kr.1)?;
    let attn_post_conv = ld.f32(&p("attn_post_conv.weight"))?;
    let ffn_post_conv = ld.f32(&p("ffn_post_conv.weight"))?;
    let attn_res_query = match ld.whole_opt(&p("attn_res_query.weight"))? {
        Some(m) => Some((m.rows, m.to_f32())),
        None => None,
    };
    let wqgr = fast(concat_rows(&[&wq, &wgate, &wrel])?)?;
    drop((wq, wgate, wrel));
    let (wk, wv, wo) = (fast(wk)?, fast(wv)?, fast(wo)?);

    let gu_name = p("ffn_gate_up_exps.weight");
    let down_name = p("ffn_down_exps.weight");
    let gu_rows = [(r * fpr, (r + 1) * fpr), (ff + r * fpr, ff + (r + 1) * fpr)];
    let down_rows = [(0, cfg.n_embd)];
    let down_cols = (r * fpr, (r + 1) * fpr);
    let (gu, down) = if let Loader::Full { g, record: None } = ld {
        let both = mat::par_map(cfg.n_expert, 4, |e| {
            let gu = fast(mat::slice(g, &gu_name, Some(e), &gu_rows, None)?)?;
            let down = fast(mat::slice(g, &down_name, Some(e), &down_rows, Some(down_cols))?)?;
            Ok((gu, down))
        })?;
        let mut gu = Vec::with_capacity(both.len());
        let mut down = Vec::with_capacity(both.len());
        for (a, b) in both {
            gu.push(a);
            down.push(b);
        }
        (gu, down)
    } else {
        let mut gu = Vec::with_capacity(cfg.n_expert);
        let mut down = Vec::with_capacity(cfg.n_expert);
        for e in 0..cfg.n_expert {
            gu.push(fast(ld.slice(&gu_name, Some(e), &gu_rows, None)?)?);
            down.push(fast(ld.slice(&down_name, Some(e), &down_rows, Some(down_cols))?)?);
        }
        (gu, down)
    };

    let (mut loop_down, mut loop_gain, mut loop_forget) = (Vec::new(), Vec::new(), Vec::new());
    if cfg.is_core(ip) {
        // Order is the controller index the forward pass uses: attn, k, v, mlp.
        for (old_k, new_k) in [("attn", "q"), ("k", "k"), ("v", "v"), ("mlp", "ffn")] {
            loop_down.push(slim(loop_weight(ld, ip, old_k, new_k, "down")?));
            loop_gain.push(slim(loop_weight(ld, ip, old_k, new_k, "gain")?));
            loop_forget.push(slim(loop_weight(ld, ip, old_k, new_k, "forget")?));
        }
    }
    Ok(Layer {
        swa,
        wqgr,
        wk,
        wv,
        wo,
        wsink,
        k_conv_proj,
        v_conv_proj,
        q_clip,
        rel_clip,
        rel_bias,
        extent,
        k_conv,
        v_conv,
        attn_post_conv,
        ffn_post_conv,
        attn_norm: ld.f32_opt(&p("attn_norm.weight"))?,
        q_norm: ld.f32_opt(&p("attn_q_inp_norm.weight"))?,
        k_norm: ld.f32_opt(&p("attn_k_inp_norm.weight"))?,
        v_norm: ld.f32_opt(&p("attn_v_inp_norm.weight"))?,
        attn_res_query,
        ffn_res_query: ld.f32(&p("ffn_res_query.weight"))?,
        ffn_norm: ld.f32(&p("ffn_norm.weight"))?,
        router: slim(ld.whole(&p("ffn_gate_inp.weight"))?),
        probs_b: ld.f32_opt(&p("exp_probs_b.bias"))?,
        gu,
        down,
        gu_scale: ld.f32_opt(&p("ffn_gate_up_exps.scale"))?,
        down_scale: ld.f32_opt(&p("ffn_down_exps.scale"))?,
        loop_down,
        loop_gain,
        loop_forget,
    })
}

fn build_globals(ld: &Loader, cfg: &Config, rank: usize, nranks: usize) -> Result<Globals> {
    let vpr = cfg.vocab_padded / nranks;
    let (loop_res_query, loop_kv_res_query) = load_loop_queries(ld, cfg)?;
    Ok(Globals {
        tok_embd: ld.whole("token_embd.weight")?,
        tok_norm: ld.f32("token_embd_norm.weight")?,
        output: fast(ld.slice("output.weight", None, &[(rank * vpr, (rank + 1) * vpr)], None)?)?,
        output_norm: ld.f32("output_norm.weight")?,
        output_res_query: ld.f32("output_res_query.weight")?,
        loop_res_query,
        loop_kv_res_query,
    })
}

fn need(ld: &Loader, key: &str) -> Result<Mat> {
    ld.take_mat(key).with_context(|| format!("v2 shard missing {key}"))
}
fn need_f32(ld: &Loader, key: &str) -> Result<Vec<f32>> {
    Ok(need(ld, key)?.to_f32())
}
fn opt_f32(ld: &Loader, key: &str) -> Option<Vec<f32>> {
    ld.take_mat(key).map(|m| m.to_f32())
}

fn lk(ip: usize, name: &str) -> String {
    format!("L{ip}.{name}")
}

fn load_v2(ld: &Loader, rank: usize, nranks: usize) -> Result<Weights> {
    let cfg = Config::from_header(ld.header())?;
    let (h, kvh, ff) = (cfg.n_head, cfg.n_head_kv, cfg.n_ff);
    if h % nranks != 0 || kvh % nranks != 0 || ff % nranks != 0 || cfg.vocab_padded % nranks != 0 || (h / nranks) % (h / kvh) != 0 {
        bail!("model does not split {nranks} ways (heads {h}, kv heads {kvh}, ffn {ff})");
    }
    let mut layers = Vec::with_capacity(cfg.n_phys);
    for ip in 0..cfg.n_phys {
        let k = |n: &str| lk(ip, n);
        let iv = cfg.loop_visit(ip);
        let swa = cfg.swa[iv];
        let (k_conv_proj, v_conv_proj) = if swa {
            (None, None)
        } else {
            (Some(need(ld, &k("k_conv_proj"))?), Some(need(ld, &k("v_conv_proj"))?))
        };
        let rb = need(ld, &k("rel_bias"))?;
        let extent = rb.rows;
        let rel_bias = rb.to_f32();
        let attn_res_query = match ld.take_mat(&k("attn_res_query")) {
            Some(m) => Some((m.rows, m.to_f32())),
            None => None,
        };
        let mut gu = Vec::with_capacity(cfg.n_expert);
        let mut down = Vec::with_capacity(cfg.n_expert);
        for e in 0..cfg.n_expert {
            gu.push(need(ld, &format!("L{ip}.gu.{e}"))?);
            down.push(need(ld, &format!("L{ip}.down.{e}"))?);
        }
        let n_loop = if cfg.is_core(ip) { 4 } else { 0 };
        let mut loop_down = Vec::with_capacity(n_loop);
        let mut loop_gain = Vec::with_capacity(n_loop);
        let mut loop_forget = Vec::with_capacity(n_loop);
        for m in 0..n_loop {
            loop_down.push(need(ld, &format!("L{ip}.loop_down.{m}"))?);
            loop_gain.push(need(ld, &format!("L{ip}.loop_gain.{m}"))?);
            loop_forget.push(need(ld, &format!("L{ip}.loop_forget.{m}"))?);
        }
        layers.push(Layer {
            swa,
            wqgr: need(ld, &k("wqgr"))?,
            wk: need(ld, &k("wk"))?,
            wv: need(ld, &k("wv"))?,
            wo: need(ld, &k("wo"))?,
            wsink: need(ld, &k("wsink"))?,
            k_conv_proj,
            v_conv_proj,
            q_clip: need_f32(ld, &k("q_clip"))?,
            rel_clip: need_f32(ld, &k("rel_clip"))?,
            rel_bias,
            extent,
            k_conv: need_f32(ld, &k("k_conv"))?,
            v_conv: need_f32(ld, &k("v_conv"))?,
            attn_post_conv: need_f32(ld, &k("attn_post_conv"))?,
            ffn_post_conv: need_f32(ld, &k("ffn_post_conv"))?,
            attn_norm: opt_f32(ld, &k("attn_norm")),
            q_norm: opt_f32(ld, &k("q_norm")),
            k_norm: opt_f32(ld, &k("k_norm")),
            v_norm: opt_f32(ld, &k("v_norm")),
            attn_res_query,
            ffn_res_query: need_f32(ld, &k("ffn_res_query"))?,
            ffn_norm: need_f32(ld, &k("ffn_norm"))?,
            router: need(ld, &k("router"))?,
            probs_b: opt_f32(ld, &k("probs_b")),
            gu,
            down,
            gu_scale: opt_f32(ld, &k("gu_scale")),
            down_scale: opt_f32(ld, &k("down_scale")),
            loop_down,
            loop_gain,
            loop_forget,
        });
    }
    let (loop_res_query, loop_kv_res_query) = if cfg.loop_passes > 1 {
        (need_f32(ld, "loop_res_query")?, need_f32(ld, "loop_kv_res_query")?)
    } else {
        (Vec::new(), Vec::new())
    };
    Ok(Weights {
        tok_embd: need(ld, "tok_embd")?,
        tok_norm: need_f32(ld, "tok_norm")?,
        output: need(ld, "output")?,
        output_norm: need_f32(ld, "output_norm")?,
        output_res_query: need_f32(ld, "output_res_query")?,
        loop_res_query,
        loop_kv_res_query,
        layers,
        rank,
        nranks,
        cfg,
    })
}

fn put(w: &mut ShardWriter, key: &str, m: &Mat) -> Result<()> {
    w.write_mat(key, m)
}
fn put_f32(w: &mut ShardWriter, key: &str, v: &[f32]) -> Result<()> {
    w.write_mat(key, &pack_f32(v))
}
fn put_opt_f32(w: &mut ShardWriter, key: &str, v: &Option<Vec<f32>>) -> Result<()> {
    if let Some(v) = v {
        put_f32(w, key, v)?;
    }
    Ok(())
}
fn put_opt_mat(w: &mut ShardWriter, key: &str, m: &Option<Mat>) -> Result<()> {
    if let Some(m) = m {
        put(w, key, m)?;
    }
    Ok(())
}

fn emit_layer(w: &mut ShardWriter, ip: usize, l: Layer) -> Result<()> {
    let k = |n: &str| lk(ip, n);
    put(w, &k("wqgr"), &l.wqgr)?;
    put(w, &k("wk"), &l.wk)?;
    put(w, &k("wv"), &l.wv)?;
    put(w, &k("wo"), &l.wo)?;
    put(w, &k("wsink"), &l.wsink)?;
    put_opt_mat(w, &k("k_conv_proj"), &l.k_conv_proj)?;
    put_opt_mat(w, &k("v_conv_proj"), &l.v_conv_proj)?;
    put_f32(w, &k("q_clip"), &l.q_clip)?;
    put_f32(w, &k("rel_clip"), &l.rel_clip)?;
    let cols = if l.extent == 0 { 0 } else { l.rel_bias.len() / l.extent };
    put(w, &k("rel_bias"), &pack_shaped(&l.rel_bias, l.extent, cols))?;
    put_f32(w, &k("k_conv"), &l.k_conv)?;
    put_f32(w, &k("v_conv"), &l.v_conv)?;
    put_f32(w, &k("attn_post_conv"), &l.attn_post_conv)?;
    put_f32(w, &k("ffn_post_conv"), &l.ffn_post_conv)?;
    put_opt_f32(w, &k("attn_norm"), &l.attn_norm)?;
    put_opt_f32(w, &k("q_norm"), &l.q_norm)?;
    put_opt_f32(w, &k("k_norm"), &l.k_norm)?;
    put_opt_f32(w, &k("v_norm"), &l.v_norm)?;
    if let Some((nq, q)) = &l.attn_res_query {
        let cols = if *nq == 0 { 0 } else { q.len() / nq };
        put(w, &k("attn_res_query"), &pack_shaped(q, *nq, cols))?;
    }
    put_f32(w, &k("ffn_res_query"), &l.ffn_res_query)?;
    put_f32(w, &k("ffn_norm"), &l.ffn_norm)?;
    put(w, &k("router"), &l.router)?;
    put_opt_f32(w, &k("probs_b"), &l.probs_b)?;
    for (e, m) in l.gu.iter().enumerate() {
        put(w, &format!("L{ip}.gu.{e}"), m)?;
    }
    for (e, m) in l.down.iter().enumerate() {
        put(w, &format!("L{ip}.down.{e}"), m)?;
    }
    put_opt_f32(w, &k("gu_scale"), &l.gu_scale)?;
    put_opt_f32(w, &k("down_scale"), &l.down_scale)?;
    for (m, mat) in l.loop_down.iter().enumerate() {
        put(w, &format!("L{ip}.loop_down.{m}"), mat)?;
    }
    for (m, mat) in l.loop_gain.iter().enumerate() {
        put(w, &format!("L{ip}.loop_gain.{m}"), mat)?;
    }
    for (m, mat) in l.loop_forget.iter().enumerate() {
        put(w, &format!("L{ip}.loop_forget.{m}"), mat)?;
    }
    Ok(())
}

fn emit_globals(w: &mut ShardWriter, g: &Globals) -> Result<()> {
    put(w, "tok_embd", &g.tok_embd)?;
    put_f32(w, "tok_norm", &g.tok_norm)?;
    put(w, "output", &g.output)?;
    put_f32(w, "output_norm", &g.output_norm)?;
    put_f32(w, "output_res_query", &g.output_res_query)?;
    if !g.loop_res_query.is_empty() {
        put_f32(w, "loop_res_query", &g.loop_res_query)?;
        put_f32(w, "loop_kv_res_query", &g.loop_kv_res_query)?;
    }
    Ok(())
}

impl Weights {
    pub fn load(ld: &Loader, rank: usize, nranks: usize) -> Result<Weights> {
        if ld.version() == 2 {
            return load_v2(ld, rank, nranks);
        }
        let cfg = Config::from_header(ld.header())?;
        let (h, kvh, ff) = (cfg.n_head, cfg.n_head_kv, cfg.n_ff);
        if h % nranks != 0 || kvh % nranks != 0 || ff % nranks != 0 || cfg.vocab_padded % nranks != 0 || (h / nranks) % (h / kvh) != 0 {
            bail!("model does not split {nranks} ways (heads {h}, kv heads {kvh}, ffn {ff})");
        }
        let mut layers = Vec::with_capacity(cfg.n_phys);
        for ip in 0..cfg.n_phys {
            layers.push(build_layer(ld, &cfg, ip, rank, nranks)?);
        }
        let g = build_globals(ld, &cfg, rank, nranks)?;
        Ok(Weights {
            tok_embd: g.tok_embd,
            tok_norm: g.tok_norm,
            output: g.output,
            output_norm: g.output_norm,
            output_res_query: g.output_res_query,
            loop_res_query: g.loop_res_query,
            loop_kv_res_query: g.loop_kv_res_query,
            layers,
            rank,
            nranks,
            cfg,
        })
    }

    /// Cut v2 shards for every rank in one walk over the GGUF. Each matrix is
    /// written and dropped, so a rank is never resident as a whole.
    pub fn write_v2_shards(g: &crate::gguf::Gguf, nranks: usize, out_dir: &Path, only: Option<usize>) -> Result<()> {
        let cfg = Config::from_header(&g.h)?;
        let hdr = &g.mmap[..g.h.data_start];
        let tag = loader::effective_layout_tag();
        let mut writers: Vec<Option<ShardWriter>> = Vec::with_capacity(nranks);
        for r in 0..nranks {
            if only.is_some_and(|o| o != r) {
                writers.push(None);
                continue;
            }
            let path = out_dir.join(format!("rank{r}-of-{nranks}.qsh"));
            writers.push(Some(ShardWriter::create(&path, hdr, r, nranks, &tag)?));
        }
        let active: Vec<usize> = (0..nranks).filter(|&r| writers[r].is_some()).collect();
        for &r in &active {
            let ld = Loader::full(g);
            let glob = build_globals(&ld, &cfg, r, nranks)?;
            emit_globals(writers[r].as_mut().unwrap(), &glob)?;
        }
        for ip in 0..cfg.n_phys {
            let t0 = Instant::now();
            for &r in &active {
                let ld = Loader::full(g);
                let layer = build_layer(&ld, &cfg, ip, r, nranks)?;
                emit_layer(writers[r].as_mut().unwrap(), ip, layer)?;
            }
            eprintln!("shard v2 layer {ip} in {:.1}s", t0.elapsed().as_secs_f32());
        }
        for (r, w) in writers.into_iter().enumerate() {
            if let Some(w) = w {
                let bytes = w.finish()?;
                eprintln!("shard v2 rank {r}: {:.2} GB", bytes as f64 / 1e9);
            }
        }
        Ok(())
    }

    pub fn heads_local(&self) -> (usize, usize) {
        (self.cfg.n_head / self.nranks, self.cfg.n_head_kv / self.nranks)
    }

    /// FNV-1a over every weight byte, in layer order. Same weights => same hash.
    pub fn checksum(&self) -> u64 {
        let mut h = 0xcbf29ce484222325u64;
        let mixb = |h: &mut u64, b: &[u8]| {
            for &x in b {
                *h ^= x as u64;
                *h = h.wrapping_mul(0x100000001b3);
            }
        };
        let mixf = |h: &mut u64, v: &[f32]| {
            for x in v {
                mixb(h, &x.to_le_bytes());
            }
        };
        let mixm = |h: &mut u64, m: &Mat| {
            mixb(h, &[m.fmt.tag()]);
            mixb(h, &(m.rows as u64).to_le_bytes());
            mixb(h, &(m.cols as u64).to_le_bytes());
            mixb(h, &m.data);
        };
        let mixo = |h: &mut u64, v: &Option<Vec<f32>>| {
            if let Some(v) = v {
                mixf(h, v);
            }
        };
        let mixom = |h: &mut u64, m: &Option<Mat>| {
            if let Some(m) = m {
                mixm(h, m);
            }
        };
        mixm(&mut h, &self.tok_embd);
        mixf(&mut h, &self.tok_norm);
        mixm(&mut h, &self.output);
        mixf(&mut h, &self.output_norm);
        mixf(&mut h, &self.output_res_query);
        mixf(&mut h, &self.loop_res_query);
        mixf(&mut h, &self.loop_kv_res_query);
        for l in &self.layers {
            mixm(&mut h, &l.wqgr);
            mixm(&mut h, &l.wk);
            mixm(&mut h, &l.wv);
            mixm(&mut h, &l.wo);
            mixm(&mut h, &l.wsink);
            mixom(&mut h, &l.k_conv_proj);
            mixom(&mut h, &l.v_conv_proj);
            mixf(&mut h, &l.q_clip);
            mixf(&mut h, &l.rel_clip);
            mixf(&mut h, &l.rel_bias);
            mixf(&mut h, &l.k_conv);
            mixf(&mut h, &l.v_conv);
            mixf(&mut h, &l.attn_post_conv);
            mixf(&mut h, &l.ffn_post_conv);
            mixo(&mut h, &l.attn_norm);
            mixo(&mut h, &l.q_norm);
            mixo(&mut h, &l.k_norm);
            mixo(&mut h, &l.v_norm);
            if let Some((nq, q)) = &l.attn_res_query {
                mixb(&mut h, &(*nq as u64).to_le_bytes());
                mixf(&mut h, q);
            }
            mixf(&mut h, &l.ffn_res_query);
            mixf(&mut h, &l.ffn_norm);
            mixm(&mut h, &l.router);
            mixo(&mut h, &l.probs_b);
            for m in &l.gu {
                mixm(&mut h, m);
            }
            for m in &l.down {
                mixm(&mut h, m);
            }
            mixo(&mut h, &l.gu_scale);
            mixo(&mut h, &l.down_scale);
            for m in &l.loop_down {
                mixm(&mut h, m);
            }
            for m in &l.loop_gain {
                mixm(&mut h, m);
            }
            for m in &l.loop_forget {
                mixm(&mut h, m);
            }
        }
        h
    }

    pub fn nbytes(&self) -> usize {
        let mv = |m: &Mat| m.data.len();
        let fv = |v: &[f32]| v.len() * 4;
        let mut n = mv(&self.tok_embd) + fv(&self.tok_norm) + mv(&self.output) + fv(&self.output_norm) + fv(&self.output_res_query) + fv(&self.loop_res_query) + fv(&self.loop_kv_res_query);
        for l in &self.layers {
            n += mv(&l.wqgr) + mv(&l.wk) + mv(&l.wv) + mv(&l.wo) + mv(&l.wsink);
            n += l.k_conv_proj.as_ref().map(mv).unwrap_or(0) + l.v_conv_proj.as_ref().map(mv).unwrap_or(0);
            n += fv(&l.q_clip) + fv(&l.rel_clip) + fv(&l.rel_bias) + fv(&l.k_conv) + fv(&l.v_conv);
            n += fv(&l.attn_post_conv) + fv(&l.ffn_post_conv) + fv(&l.ffn_res_query) + fv(&l.ffn_norm);
            n += l.attn_norm.as_ref().map(|v| fv(v)).unwrap_or(0);
            n += l.q_norm.as_ref().map(|v| fv(v)).unwrap_or(0);
            n += l.k_norm.as_ref().map(|v| fv(v)).unwrap_or(0);
            n += l.v_norm.as_ref().map(|v| fv(v)).unwrap_or(0);
            n += l.attn_res_query.as_ref().map(|(_, q)| fv(q)).unwrap_or(0);
            n += mv(&l.router);
            n += l.probs_b.as_ref().map(|v| fv(v)).unwrap_or(0);
            n += l.gu.iter().map(mv).sum::<usize>() + l.down.iter().map(mv).sum::<usize>();
            n += l.gu_scale.as_ref().map(|v| fv(v)).unwrap_or(0) + l.down_scale.as_ref().map(|v| fv(v)).unwrap_or(0);
            n += l.loop_down.iter().map(mv).sum::<usize>();
            n += l.loop_gain.iter().map(mv).sum::<usize>();
            n += l.loop_forget.iter().map(mv).sum::<usize>();
        }
        n
    }
}

/// New-file tensor name -> old-file tensor name. `loop_msg_query` has no single
/// old tensor; the two global query tensors are assembled from it.
pub(crate) fn alias_loop_name(name: &str) -> String {
    const REPS: &[(&str, &str)] = &[
        ("loop_q_ctrl_", "loop_attn_"),
        ("loop_ffn_ctrl_", "loop_mlp_"),
        ("loop_k_ctrl_", "loop_k_"),
        ("loop_v_ctrl_", "loop_v_"),
    ];
    for (a, b) in REPS {
        if let Some(i) = name.find(a) {
            let mut s = String::with_capacity(name.len() + 4);
            s.push_str(&name[..i]);
            s.push_str(b);
            s.push_str(&name[i + a.len()..]);
            return s;
        }
    }
    name.to_string()
}

/// Current resident size, in bytes. Used to stop a compare that starts faulting
/// a whole GGUF instead of streaming.
fn rss_bytes() -> u64 {
    #[cfg(target_os = "macos")]
    {
        let mut info = std::mem::MaybeUninit::<libc::mach_task_basic_info>::uninit();
        let mut count = libc::MACH_TASK_BASIC_INFO_COUNT;
        let rc = unsafe {
            libc::task_info(
                #[allow(deprecated)]
                libc::mach_task_self(),
                libc::MACH_TASK_BASIC_INFO,
                info.as_mut_ptr() as libc::task_info_t,
                &mut count,
            )
        };
        if rc != libc::KERN_SUCCESS {
            return 0;
        }
        let info = unsafe { info.assume_init() };
        // packed(4): copy the field, do not take a reference to it
        let rss = info.resident_size;
        return rss as u64;
    }
    #[cfg(target_os = "linux")]
    {
        let Ok(s) = std::fs::read_to_string("/proc/self/statm") else { return 0 };
        let pages: u64 = s.split_whitespace().nth(1).and_then(|x| x.parse().ok()).unwrap_or(0);
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) as u64 };
        return pages.saturating_mul(page);
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        0
    }
}

fn page_size() -> usize {
    let n = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if n > 0 { n as usize } else { 4096 }
}

/// Map only the pages that cover `[start, start+len)`. The mapping is dropped
/// by the caller, which unmaps those pages. A whole-file mmap on macOS kept
/// faulted pages resident (madvise did not give them back), so the compare
/// never maps more than one chunk of each file.
fn map_window(f: &std::fs::File, start: usize, len: usize) -> Result<(memmap2::Mmap, usize)> {
    let page = page_size();
    let aligned = start & !(page - 1);
    let lead = start - aligned;
    let need = lead + len;
    let mut opts = memmap2::MmapOptions::new();
    opts.offset(aligned as u64).len(need);
    let map = unsafe { opts.map(f).with_context(|| format!("mmap window at {aligned} len {need}"))? };
    let _ = map.advise(memmap2::Advice::Random);
    Ok((map, lead))
}

/// Byte-compare `n` bytes through a 1 MiB window on each file. Returns the
/// first differing offset. Aborts if resident memory exceeds 3 GiB.
fn first_diff_files(a: &std::fs::File, a0: usize, b: &std::fs::File, b0: usize, n: usize, compared: &mut u64) -> Result<Option<usize>> {
    const CHUNK: usize = 1 << 20;
    const RSS_CAP: u64 = 3 << 30;
    let mut off = 0;
    while off < n {
        let m = (n - off).min(CHUNK);
        let (ma, la) = map_window(a, a0 + off, m)?;
        let (mb, lb) = map_window(b, b0 + off, m)?;
        let bad = ma[la..la + m].iter().zip(mb[lb..lb + m].iter()).position(|(x, y)| x != y);
        drop(ma);
        drop(mb);
        *compared += m as u64;
        if *compared / (64 << 20) != (*compared - m as u64) / (64 << 20) {
            let rss = rss_bytes();
            if rss > RSS_CAP {
                bail!("streaming compare RSS is {rss} bytes (>{RSS_CAP}); stopped so both GGUFs are not resident");
            }
        }
        if let Some(i) = bad {
            return Ok(Some(off + i));
        }
        off += m;
    }
    Ok(None)
}

fn tensor_span(g: &crate::gguf::Gguf, name: &str) -> Result<(crate::gguf::TensorInfo, usize, usize)> {
    let t = g.info(name)?.clone();
    let n = t.n_bytes();
    let s = g.h.data_start + t.offset;
    match s.checked_add(n) {
        Some(e) if e <= g.mmap.len() => {}
        _ => bail!("{name}: tensor bytes {s}..+{n} outside the file ({})", g.mmap.len()),
    }
    Ok((t, s, n))
}

/// Stream both GGUFs and prove `inkling2_loop` tensors match `inkling2`.
/// Both files are mmap'd. Each chunk is compared and then madvise'd away, so
/// the two models are not resident together.
pub fn prove_loop_files(old_path: &Path, new_path: &Path) -> Result<String> {
    // Header parse faults only the GGUF metadata. Tensor bytes are compared
    // through map_window so the two payloads are not resident together.
    let old = crate::gguf::Gguf::open(old_path)?;
    let new = crate::gguf::Gguf::open(new_path)?;
    let old_f = std::fs::File::open(old_path)?;
    let new_f = std::fs::File::open(new_path)?;
    let co = Config::from_header(&old.h)?;
    let cn = Config::from_header(&new.h)?;
    let old_arch = old.h.meta.get("general.architecture").and_then(|m| m.as_str()).unwrap_or("");
    let new_arch = new.h.meta.get("general.architecture").and_then(|m| m.as_str()).unwrap_or("");
    if old_arch != "inkling2" || new_arch != "inkling2_loop" {
        bail!("expected inkling2 -> inkling2_loop, got {old_arch} -> {new_arch}");
    }
    let same = |k: &str, a: usize, b: usize| -> Result<()> {
        if a != b {
            bail!("config {k} differs: old {a} new {b}");
        }
        Ok(())
    };
    same("n_layer", co.n_layer, cn.n_layer)?;
    same("n_phys", co.n_phys, cn.n_phys)?;
    same("n_embd", co.n_embd, cn.n_embd)?;
    same("n_head", co.n_head, cn.n_head)?;
    same("n_head_kv", co.n_head_kv, cn.n_head_kv)?;
    same("n_ff", co.n_ff, cn.n_ff)?;
    same("n_expert", co.n_expert, cn.n_expert)?;
    same("loop_start", co.loop_start, cn.loop_start)?;
    same("loop_end", co.loop_end, cn.loop_end)?;
    same("loop_passes", co.loop_passes, cn.loop_passes)?;
    same("vocab", co.vocab, cn.vocab)?;
    if co.swa != cn.swa {
        bail!("sliding-window pattern does not expand to the same effective flags");
    }
    if co.eps != cn.eps || co.w_scale != cn.w_scale {
        bail!("eps/w_scale differ");
    }

    let mut names: Vec<&String> = new.h.tensors.keys().collect();
    names.sort();
    let mut seen_old: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut n_eq = 0usize;
    let mut compared = 0u64;
    let mut msg_names: Vec<String> = Vec::new();
    for name in names {
        if name.contains("loop_msg_query") {
            msg_names.push(name.clone());
            continue;
        }
        let alias = alias_loop_name(name);
        if !seen_old.insert(alias.clone()) {
            bail!("{name} aliases to {alias}, which another tensor already claimed");
        }
        let (nt, ns, nn) = tensor_span(&new, name)?;
        let (ot, os, on) = tensor_span(&old, &alias).with_context(|| format!("old file has no {alias} (from {name})"))?;
        if nt.ty != ot.ty || nt.dims != ot.dims || nn != on {
            bail!("{name} -> {alias}: shape {:?} {:?} {nn}b vs {:?} {:?} {on}b", nt.ty, nt.dims, ot.ty, ot.dims);
        }
        if let Some(at) = first_diff_files(&new_f, ns, &old_f, os, nn, &mut compared)? {
            bail!("{name} -> {alias} differs at byte {at} of {nn}");
        }
        n_eq += 1;
    }

    let mut leftover: Vec<&String> = old.h.tensors.keys().filter(|k| !seen_old.contains(k.as_str())).collect();
    leftover.sort();
    let expect_left = ["loop_kv_res_query.weight", "loop_res_query.weight"];
    let left_names: Vec<&str> = leftover.iter().map(|s| s.as_str()).collect();
    if left_names != expect_left {
        bail!("old tensors with no new counterpart: {left_names:?} (expected the two global loop queries)");
    }

    let d = cn.n_embd;
    let n_core = cn.loop_end - cn.loop_start;
    if msg_names.len() != n_core {
        bail!("expected {n_core} loop_msg_query tensors, found {}", msg_names.len());
    }
    let (res_t, res_s, res_n) = tensor_span(&old, "loop_res_query.weight")?;
    let (kv_t, kv_s, kv_n) = tensor_span(&old, "loop_kv_res_query.weight")?;
    if res_t.ty != kv_t.ty {
        bail!("loop query tensors have different types: {:?} vs {:?}", res_t.ty, kv_t.ty);
    }
    let block = res_t.ty.row_bytes(d);
    if res_n != 2 * n_core * block || kv_n != 2 * n_core * block {
        bail!("global query size res {res_n} kv {kv_n}, expected {} each (2 * {n_core} * {block})", 2 * n_core * block);
    }
    for (i, ip) in (cn.loop_start..cn.loop_end).enumerate() {
        let name = format!("blk.{ip}.loop_msg_query.weight");
        let (mt, ms, mn) = tensor_span(&new, &name)?;
        if mt.ty != res_t.ty || mn != 4 * block {
            bail!("{name}: type {:?} bytes {mn}, expected {:?} and {}", mt.ty, res_t.ty, 4 * block);
        }
        // rows [attn, k, v, mlp] == res[2i]=attn, kv[2i]=k, kv[2i+1]=v, res[2i+1]=mlp
        let pairs = [
            (0, res_s + (2 * i) * block, "loop_res_query row attn"),
            (1, kv_s + (2 * i) * block, "loop_kv_res_query row k"),
            (2, kv_s + (2 * i + 1) * block, "loop_kv_res_query row v"),
            (3, res_s + (2 * i + 1) * block, "loop_res_query row mlp"),
        ];
        for (row, src_at, label) in pairs {
            if let Some(at) = first_diff_files(&new_f, ms + row * block, &old_f, src_at, block, &mut compared)? {
                bail!("{name} row {row} != {label} at byte {at}");
            }
        }
    }

    let rss = rss_bytes();
    Ok(format!(
        "map-proof: PASS\n\
         map-proof: arch {old_arch} -> {new_arch}\n\
         map-proof: effective layers {0} physical {1} embd {2} loop {3}..{4} x{5}\n\
         map-proof: tensors byte-identical {n_eq}\n\
         map-proof: loop_msg_query layers {n_core} row order [attn, k, v, mlp] = res(attn, mlp) + kv(k, v), all byte-identical\n\
         map-proof: bytes compared {compared}\n\
         map-proof: rss_bytes {rss}",
        cn.n_layer, cn.n_phys, cn.n_embd, cn.loop_start, cn.loop_end, cn.loop_passes
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn msg_rows_match_the_global_query_order() {
        let d = 2;
        let msg = vec![1., 1., 2., 2., 3., 3., 4., 4.];
        let (res, kv) = pack_msg_queries(&[msg], d).unwrap();
        assert_eq!(res, vec![1., 1., 4., 4.]);
        assert_eq!(kv, vec![2., 2., 3., 3.]);
    }

    #[test]
    fn alias_renames_only_the_loop_controllers() {
        assert_eq!(alias_loop_name("blk.6.loop_q_ctrl_down.weight"), "blk.6.loop_attn_down.weight");
        assert_eq!(alias_loop_name("blk.6.loop_ffn_ctrl_gain.weight"), "blk.6.loop_mlp_gain.weight");
        assert_eq!(alias_loop_name("blk.6.loop_k_ctrl_forget.weight"), "blk.6.loop_k_forget.weight");
        assert_eq!(alias_loop_name("blk.6.attn_q.weight"), "blk.6.attn_q.weight");
    }

    #[test]
    fn streamed_compare_reports_the_first_different_byte() {
        use std::io::Write;
        let dir = std::env::temp_dir().join(format!("quill-map-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let write = |name: &str, bytes: &[u8]| {
            let p = dir.join(name);
            let mut f = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(true).open(&p).unwrap();
            f.write_all(bytes).unwrap();
            f
        };
        let a = vec![1u8; 200_000];
        let mut b = a.clone();
        b[150_000] = 9;
        let fa = write("a.bin", &a);
        let fb = write("b.bin", &b);
        let mut n = 0u64;
        let at = super::first_diff_files(&fa, 0, &fb, 0, a.len(), &mut n).unwrap();
        assert_eq!(at, Some(150_000));
        // The whole chunk that contains the mismatch is counted, then the compare stops.
        assert!(n > 150_000 && n <= a.len() as u64);
        b[150_000] = 1;
        let fc = write("c.bin", &b);
        let mut n2 = 0u64;
        assert_eq!(super::first_diff_files(&fa, 0, &fc, 0, a.len(), &mut n2).unwrap(), None);
        assert_eq!(n2, a.len() as u64);
    }
}
