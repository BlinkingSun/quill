//! Inkling 2 forward pass for one tensor-parallel rank.
//!
//! Partitioning (rank r of N):
//!   attention: Q/gate/rel/sink rows of heads [r*H/N, (r+1)*H/N); K/V rows of KV heads
//!              [r*KV/N, ...); wo columns of the local heads -> partial sums, one all-reduce
//!   MoE:       every expert's gate and up rows [r*F/N, ...), down columns [r*F/N, ...)
//!              -> partial sums, one all-reduce
//!   output:    vocab rows [r*V/N, ...); argmax gathered
//! Everything that acts on the full hidden vector (depth mixing, loop controllers, norms,
//! the post-attention / post-FFN short convolutions, the router) runs replicated on every
//! rank on bit-identical inputs.

mod attention;
mod draft;
mod forward;
mod head;
mod moe;
mod ops;
pub mod policysim;
mod session;
mod spec;
mod weights;
#[cfg(test)]
pub(crate) mod batch_test;

pub use draft::{
    draft_body_complete, write_draft_shards, DraftConfig, DraftWeights, DSparkDrafter, Drafter, FeatureStore,
};
pub use session::{regime_key, step_head_len, Admit, BatchEntry, DraftDraw, Reuse, SeqMem, SeqSpec, Session, SpecCopy, StepDesc, StepOp, draft_cut_default, CKPT_KEEP_DEFAULT, KV_BUDGET_MB_DEFAULT, STEP_MAGIC};
pub use spec::{apply_step, copy_verify, execute_step, generate, parse_spec_policy, parse_spec_tk, plan_spec_for, plan_width, sample_token, sync_drafter, CopyOpts, NgramDrafter, SpecSampler, VerifyCommit};
pub use weights::{prove_loop_files, Layer, Weights};
pub(crate) use moe::{bench_moe, moe_stats_report};
pub(crate) use ops::sub;

pub const PHASES: [&str; 12] = [
    "embed", "attn-prep (mix/ctrl/norm)", "attn-proj", "attn-core", "attn-wo", "allreduce-attn",
    "post-attn", "ffn-prep", "moe-router", "moe-experts", "allreduce-moe", "post-ffn+logits",
];

pub struct StepOut {
    /// (logit, token) of the global argmax. For a mixed step this is the lowest slot that asked.
    pub best: (f32, u32),
    /// top candidates over all ranks, (softcapped logit, token), best first
    pub cands: Vec<(f32, u32)>,
    /// with targets: log p(target_t | tokens..=t) for every token of the batch (NaN = skipped)
    pub logps: Vec<f64>,
    /// this rank's softcapped logits (padded vocab slice) for `best`'s token
    pub local_logits: Vec<f32>,
    /// one entry per sequence that asked for logits, in ascending slot order
    pub per_seq: Vec<SeqLogits>,
}

/// Logits for the last token of one sequence in a mixed step.
pub struct SeqLogits {
    pub slot: u32,
    pub best: (f32, u32),
    pub cands: Vec<(f32, u32)>,
    pub local_logits: Vec<f32>,
    /// Argmax after each token of a verify entry, in feed order. Empty on a normal step.
    pub pos_best: Vec<(f32, u32)>,
}

/// Per-token state carried across the layers of one forward pass (depth mixing and the loop).
#[derive(Clone, Default)]
pub(crate) struct Tok {
    cur: Vec<f32>,
    blocks: Vec<Vec<f32>>,
    prelude_blocks: Vec<Vec<f32>>,
    prelude_cur: Vec<f32>,
    bank: Vec<Vec<f32>>,
    bank_last: Vec<f32>,
}
