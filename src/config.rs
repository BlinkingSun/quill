//! Inkling 2 hyperparameters, read from the GGUF.

use crate::gguf::Header;
use anyhow::{bail, Result};

#[derive(Debug, Clone)]
pub struct Config {
    pub n_embd: usize,
    /// effective layer passes (48): the GGUF block_count counts each loop visit
    pub n_layer: usize,
    /// physical layers holding weights (24)
    pub n_phys: usize,
    pub head_dim: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub n_ff: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    /// per effective layer
    pub swa: Vec<bool>,
    pub n_swa: usize,
    pub loop_start: usize,
    pub loop_end: usize,
    pub loop_passes: usize,
    pub gate_rank: usize,
    pub block_size: usize,
    pub n_conv: usize,
    pub n_rel: usize,
    pub rel_extent: usize,
    pub rel_clip: f32,
    pub qk_clip: f32,
    pub log_floor: f32,
    pub log_alpha: f32,
    pub eps: f32,
    pub situ_beta: f32,
    pub situ_lb: f32,
    pub w_scale: f32,
    pub softcap: f32,
    pub vocab_padded: usize,
    pub vocab: usize,
    pub eos: u32,
}

/// Physical sliding-window flags -> one flag per effective pass.
/// A length that is already `n_layer` is kept. A physical-length pattern is
/// repeated across loop visits with the same index map as `Config::loop_layer`.
fn expand_swa(raw: &[bool], n_layer: usize, n_phys: usize, start: usize, end: usize, passes: usize) -> Result<Vec<bool>> {
    if raw.len() == n_layer {
        return Ok(raw.to_vec());
    }
    if raw.len() != n_phys {
        bail!("sliding window pattern length {} != physical {n_phys} or effective {n_layer}", raw.len());
    }
    let extra = if passes > 1 { (passes - 1) * (end - start) } else { 0 };
    let layer = |il: usize| -> usize {
        if passes < 2 || il < start {
            return il;
        }
        let n_core = end - start;
        if il < start + passes * n_core {
            return start + (il - start) % n_core;
        }
        il - extra
    };
    Ok((0..n_layer).map(|il| raw[layer(il)]).collect())
}

impl Config {
    pub fn from_header(g: &Header) -> Result<Config> {
        // Two GGUF schemas share one Config (effective passes, physical weights):
        //   inkling2:      block_count is effective (48); loop.core_start/end, num_loops;
        //                  per-layer arrays are length 48.
        //   inkling2_loop: block_count is physical (24); loop.start/end, loop.count;
        //                  per-layer arrays are length 24 and are expanded over the
        //                  loop visits so the rest of the engine still sees 48 passes.
        let arch = g.meta.get("general.architecture").and_then(|m| m.as_str()).unwrap_or("");
        if arch != "inkling2" && arch != "inkling2_loop" {
            bail!("expected architecture inkling2 or inkling2_loop, got {arch}");
        }
        let a = arch;
        let k = |s: &str| format!("{a}.{s}");
        let block_count = g.u64(&k("block_count"))? as usize;
        let heads = g.arr_u64(&k("attention.head_count"))?;
        let heads_kv = g.arr_u64(&k("attention.head_count_kv"))?;
        if heads.is_empty() || heads_kv.is_empty() {
            bail!("missing head counts");
        }
        if heads.iter().any(|&h| h != heads[0]) || heads_kv.iter().any(|&h| h != heads_kv[0]) {
            bail!("non-uniform head counts are not supported");
        }
        let swa_raw: Vec<bool> = g.arr_u64(&k("attention.sliding_window_pattern"))?.iter().map(|&v| v != 0).collect();
        let (loop_passes, loop_start, loop_end) = if arch == "inkling2_loop" {
            let passes = g.u64(&k("loop.count")).unwrap_or(1) as usize;
            if passes > 1 {
                (passes, g.u64(&k("loop.start"))? as usize, g.u64(&k("loop.end"))? as usize)
            } else {
                (1, 0, 0)
            }
        } else {
            let passes = g.u64(&k("num_loops")).unwrap_or(1) as usize;
            if passes > 1 {
                (passes, g.u64(&k("loop.core_start"))? as usize, g.u64(&k("loop.core_end"))? as usize)
            } else {
                (1, 0, 0)
            }
        };
        let extra = if loop_passes > 1 { (loop_passes - 1) * (loop_end - loop_start) } else { 0 };
        // inkling2_loop stores the physical block count; inkling2 stores the effective one.
        let (n_layer, n_phys) = if arch == "inkling2_loop" {
            (block_count + extra, block_count)
        } else {
            (block_count, block_count - extra)
        };
        let swa = expand_swa(&swa_raw, n_layer, n_phys, loop_start, loop_end, loop_passes)?;
        let c = Config {
            n_embd: g.u64(&k("embedding_length"))? as usize,
            n_layer,
            n_phys,
            head_dim: g.u64(&k("attention.key_length"))? as usize,
            n_head: heads[0] as usize,
            n_head_kv: heads_kv[0] as usize,
            n_ff: g.u64(&k("expert_feed_forward_length"))? as usize,
            n_expert: g.u64(&k("expert_count"))? as usize,
            n_expert_used: g.u64(&k("expert_used_count"))? as usize,
            swa,
            n_swa: g.u64(&k("attention.sliding_window"))? as usize,
            loop_start,
            loop_end,
            loop_passes,
            gate_rank: g.u64(&k("loop.gate_rank")).unwrap_or(0) as usize,
            block_size: g.u64(&k("attn_res.block_size"))? as usize,
            n_conv: g.u64(&k("shortconv.l_cache"))? as usize,
            n_rel: g.u64(&k("attention.relative_length"))? as usize,
            rel_extent: g.u64(&k("attention.relative_extent"))? as usize,
            rel_clip: g.f32(&k("attention.relative_clip"))?,
            qk_clip: g.f32(&k("attention.qk_clip"))?,
            log_floor: g.f32(&k("attention.log_scale_floor"))?,
            log_alpha: g.f32(&k("attention.log_scale_alpha"))?,
            eps: g.f32(&k("attention.layer_norm_rms_epsilon"))?,
            situ_beta: g.f32(&k("activation.situ_beta"))?,
            situ_lb: g.f32(&k("activation.situ_linear_beta"))?,
            w_scale: g.f32_or(&k("expert_weights_scale"), 1.0),
            softcap: g.f32_or(&k("final_logit_softcapping"), 0.0),
            vocab_padded: g.u64(&k("vocab_size"))? as usize,
            vocab: g.u64(&k("vocab_size_unpadded"))? as usize,
            eos: g.u64("tokenizer.ggml.eos_token_id").unwrap_or(0) as u32,
        };
        Ok(c)
    }

    pub fn loop_extra(&self) -> usize {
        if self.loop_passes > 1 {
            (self.loop_passes - 1) * (self.loop_end - self.loop_start)
        } else {
            0
        }
    }
    /// effective layer -> physical layer
    pub fn loop_layer(&self, il: usize) -> usize {
        if self.loop_passes < 2 || il < self.loop_start {
            return il;
        }
        let n_core = self.loop_end - self.loop_start;
        if il < self.loop_start + self.loop_passes * n_core {
            return self.loop_start + (il - self.loop_start) % n_core;
        }
        il - self.loop_extra()
    }
    /// physical layer -> first effective layer that visits it
    pub fn loop_visit(&self, ip: usize) -> usize {
        if ip < self.loop_end {
            ip
        } else {
            ip + self.loop_extra()
        }
    }
    pub fn is_core(&self, ip: usize) -> bool {
        self.loop_passes > 1 && ip >= self.loop_start && ip < self.loop_end
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{Header, Meta};
    use std::collections::HashMap;

    fn kv(meta: &mut HashMap<String, Meta>, k: &str, v: Meta) {
        meta.insert(k.to_string(), v);
    }
    fn u(v: u64) -> Meta {
        Meta::U64(v)
    }
    fn arr(vs: &[u64]) -> Meta {
        Meta::Arr(vs.iter().copied().map(u).collect())
    }
    fn f(v: f32) -> Meta {
        Meta::F32(v)
    }

    /// Shared hyperparameters. `phys_swa` is the 24-long physical pattern.
    fn base(arch: &str, phys_swa: &[u64]) -> Header {
        let mut meta = HashMap::new();
        kv(&mut meta, "general.architecture", Meta::Str(arch.to_string()));
        let p = arch;
        let put = |meta: &mut HashMap<String, Meta>, s: &str, v: Meta| {
            meta.insert(format!("{p}.{s}"), v);
        };
        put(&mut meta, "embedding_length", u(32));
        put(&mut meta, "attention.key_length", u(8));
        put(&mut meta, "expert_feed_forward_length", u(16));
        put(&mut meta, "expert_count", u(4));
        put(&mut meta, "expert_used_count", u(2));
        put(&mut meta, "attention.sliding_window", u(8));
        put(&mut meta, "loop.gate_rank", u(4));
        put(&mut meta, "attn_res.block_size", u(6));
        put(&mut meta, "shortconv.l_cache", u(4));
        put(&mut meta, "attention.relative_length", u(4));
        put(&mut meta, "attention.relative_extent", u(8));
        put(&mut meta, "attention.relative_clip", f(8.0));
        put(&mut meta, "attention.qk_clip", f(2.0));
        put(&mut meta, "attention.log_scale_floor", f(4.0));
        put(&mut meta, "attention.log_scale_alpha", f(0.1));
        put(&mut meta, "attention.layer_norm_rms_epsilon", f(1e-6));
        put(&mut meta, "activation.situ_beta", f(4.0));
        put(&mut meta, "activation.situ_linear_beta", f(25.0));
        put(&mut meta, "vocab_size", u(64));
        put(&mut meta, "vocab_size_unpadded", u(60));
        if arch == "inkling2_loop" {
            put(&mut meta, "block_count", u(24));
            put(&mut meta, "loop.count", u(3));
            put(&mut meta, "loop.start", u(6));
            put(&mut meta, "loop.end", u(18));
            put(&mut meta, "attention.head_count", arr(&vec![4u64; 24]));
            put(&mut meta, "attention.head_count_kv", arr(&vec![2u64; 24]));
            put(&mut meta, "attention.sliding_window_pattern", arr(phys_swa));
        } else {
            put(&mut meta, "block_count", u(48));
            put(&mut meta, "num_loops", u(3));
            put(&mut meta, "loop.core_start", u(6));
            put(&mut meta, "loop.core_end", u(18));
            put(&mut meta, "attention.head_count", arr(&vec![4u64; 48]));
            put(&mut meta, "attention.head_count_kv", arr(&vec![2u64; 48]));
            // expanded pattern, filled by the caller via phys repeated — tests pass the effective one
            put(&mut meta, "attention.sliding_window_pattern", arr(phys_swa));
        }
        Header { meta, tensors: HashMap::new(), data_start: 0 }
    }

    #[test]
    fn loop_schema_expands_to_the_same_effective_config() {
        // physical: S S S S S G, repeated 4 times (24)
        let mut phys = Vec::new();
        for _ in 0..4 {
            phys.extend_from_slice(&[1, 1, 1, 1, 1, 0]);
        }
        let new_c = Config::from_header(&base("inkling2_loop", &phys)).unwrap();
        let eff: Vec<u64> = new_c.swa.iter().map(|&s| s as u64).collect();
        let old_c = Config::from_header(&base("inkling2", &eff)).unwrap();
        assert_eq!(new_c.n_layer, 48);
        assert_eq!(new_c.n_phys, 24);
        assert_eq!(old_c.n_layer, new_c.n_layer);
        assert_eq!(old_c.n_phys, new_c.n_phys);
        assert_eq!(old_c.swa, new_c.swa);
        assert_eq!(old_c.loop_start, 6);
        assert_eq!(new_c.loop_end, 18);
        assert_eq!(new_c.loop_passes, 3);
        // three visits of physical layer 6 share the flag
        assert_eq!(new_c.swa[6], new_c.swa[18]);
        assert_eq!(new_c.swa[18], new_c.swa[30]);
        assert_eq!(new_c.loop_layer(18), 6);
        assert_eq!(new_c.loop_layer(42), 18);
        assert!(new_c.is_core(6) && !new_c.is_core(5) && !new_c.is_core(18));
    }

    #[test]
    fn unknown_architecture_is_rejected() {
        let mut h = base("inkling2_loop", &vec![1u64; 24]);
        h.meta.insert("general.architecture".into(), Meta::Str("llama".into()));
        assert!(Config::from_header(&h).is_err());
    }
}
