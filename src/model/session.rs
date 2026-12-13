//! Per-sequence state (`Seq`) and the engine-wide scratch (`Session`).
//!
//! A sequence owns its KV cache, SWA ring, conv histories, token history and checkpoints.
//! The session owns the thread pool, activation scratch and profiler that `moe_batch` already
//! borrows, plus the slot table. Mixed steps address sequences by slot index.
//!
//! SWA rollback is a per-checkpoint journal: the first time a ring slot is overwritten after a
//! checkpoint, the old K/V is saved. Later writes to that slot are not journaled again. Restoring
//! journals from newest to oldest returns the ring to that checkpoint at any distance. The most
//! recent step also keeps every conv input and every SWA value it overwrote, so a rollback to a
//! position inside that step (speculative verify) rebuilds conv history and the ring without
//! re-feeding. Global-layer KV is not restored: positions above the target are never read.

use super::ops::{convolve, convolve_batch};
use super::PHASES;
use super::Weights;
use crate::kernels::Xq;
use crate::pool::Pool;
use anyhow::{bail, Result};

/// Wire format for one scheduler step. Header + ops + entries travel in one fixed-size buffer;
/// token ids travel in a second buffer. Both sides agree on the sizes below.
pub const STEP_MAGIC: u32 = 0x5155_0001;
pub const STEP_VERSION: u32 = 1;
pub const MAX_OPS: usize = 128;
pub const MAX_ENTRIES: usize = 64;

pub fn step_head_len() -> usize {
    5 + 3 * MAX_OPS + 3 * MAX_ENTRIES
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StepOp {
    Alloc { slot: u32 },
    Free { slot: u32 },
    Checkpoint { slot: u32 },
    Rollback { slot: u32, pos: u32 },
    Reset { slot: u32 },
    /// Rank 0 already chose `gamma`. Every rank calls the drafter, then verifies
    /// `[last] + drafts`. `keep` is the most draft tokens that may stay in the cache
    /// (length cap). `copy` carries the copy extension's data (see [`SpecCopy`]). Not a cache
    /// mutation: `apply_op` ignores it.
    ///
    /// `sample` (w18): the sequence samples (temperature > 0). Its verify head returns the
    /// plain step's candidate row at every position, rank 0 accepts drafts by coupled sampling
    /// (one RNG draw per column, exactly as plain sampling would draw them) and broadcasts the
    /// result; greedy sequences keep the argmax head and the local match. Op codes 8 / 9 are
    /// codes 6 / 7 with this bit.
    ///
    /// `draw` (w19, sampled sequences only): rank 0's peek at the request's RNG state and its
    /// sampling parameters, so DSpark proposes by sampling its own distribution with the
    /// uniforms the verify will draw (quantile coupling, see [`DraftDraw`]). None: the drafter
    /// proposes its argmax (greedy sequences, `--draft-sample off`). Op codes 10 / 11 are codes
    /// 8 / 9 with this payload ([`DRAFT_DRAW_WORDS`] words after the op's `cont` in the token
    /// payload).
    SpecDraft { slot: u32, gamma: u32, keep: u32, copy: Option<SpecCopy>, sample: bool, draw: Option<DraftDraw> },
    /// w26: create `slot` from `src`'s checkpoint at `pos` (live or idle source; `src` is not
    /// changed): tokens and full-attention K/V `[0, pos)`, the SWA rings as they were at `pos`,
    /// the checkpoint's conv histories and stored logits, the drafter features a draft can still
    /// read below `pos`, and (in [`crate::model::sync_drafter`]) the drafter's context K/V. A new
    /// conversation that shares a cached system + tools block then prefills only what follows
    /// it. Op code 12: `pos` in the low 24 bits of the arg, `src` in the high 8.
    Fork { slot: u32, src: u32, pos: u32 },
}

/// Wire limits of [`StepOp::Fork`]: 24-bit position, 8-bit source slot.
pub const FORK_MAX_POS: u32 = (1 << 24) - 1;
pub const FORK_MAX_SRC: u32 = (1 << 8) - 1;

/// What a sampled sequence's drafter needs to propose with the request's own draws (w19).
///
/// `rng` is the request's xorshift64 state when rank 0 planned the step: the verify's column i
/// consumes the (i+1)-th draw from it (one draw per emitted token, as plain sampling), so the
/// drafter's proposal for column i samples its own tempered, truncated distribution with that
/// same uniform and the same rule as [`crate::model::sample_token`]. Rank 0 only peeks: the
/// drafter runs on a copy and the job's RNG advances only through the verify's draws. The
/// parameters ride bit for bit, so every rank walks the same distribution to the same token.
///
/// `cut` (rank 0's `--draft-cut`, 0 on copy steps): the drafter stops at the first proposal
/// whose probability under its own row is below `cut` (that proposal is not verified). Every
/// rank computes the same probability from the same row, so every rank cuts at the same place.
#[derive(Clone, Copy, Debug)]
pub struct DraftDraw {
    pub rng: u64,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub cut: f32,
}

impl DraftDraw {
    fn words(&self) -> [u32; DRAFT_DRAW_WORDS] {
        [self.rng as u32, (self.rng >> 32) as u32, self.temperature.to_bits(), self.top_p.to_bits(), self.top_k, self.cut.to_bits()]
    }

    fn from_words(w: &[u32]) -> DraftDraw {
        DraftDraw { rng: u64::from(w[0]) | (u64::from(w[1]) << 32), temperature: f32::from_bits(w[2]), top_p: f32::from_bits(w[3]), top_k: w[4], cut: f32::from_bits(w[5]) }
    }
}

/// Bitwise equality (the wire carries bits; NaN parameters compare by their bits too).
impl PartialEq for DraftDraw {
    fn eq(&self, o: &DraftDraw) -> bool {
        self.words() == o.words()
    }
}

impl Eq for DraftDraw {}

/// Default `--draft-cut` for a request at `temperature` (w19): 0.9 at T <= 0.7, 0.8 at T >= 1.0,
/// linear in between. Priced offline (`tools/draft-calib.py --cut`, cluster step costs) on
/// calibration dumps of four generative prompts at T 0.7 / top_p 0.95 and T 1.0 / top_p 1.0, two
/// of them held out: the best cut was 0.9-0.95 at T 0.7 and 0.75-0.8 at T 1.0 on both sets (the
/// drafter's confidence predicts acceptance better at T 1.0, where the target is less peaked).
pub fn draft_cut_default(temperature: f32) -> f32 {
    let x = ((temperature - 0.7) / 0.3).clamp(0.0, 1.0);
    0.9 - 0.1 * x
}

/// Token-payload words of one [`DraftDraw`]: rng low, rng high, temperature bits, top_p bits,
/// top_k, cut bits.
pub const DRAFT_DRAW_WORDS: usize = 6;

/// Copy extension of one spec step, decided on rank 0 and broadcast inside the step's op.
///
/// Every rank turns its drafts into the verify tokens with [`crate::model::copy_verify`], a pure
/// function of these fields and of the drafts. The drafts are bit-identical on every rank (the
/// drafter's argmax is gathered), so the cut needs no further broadcast and a worker never
/// decides anything from its own flags (rank-0 law).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpecCopy {
    /// The base policy's gamma: the cut when no draft agrees with `cont`.
    pub base: u32,
    /// Tokens that followed the earlier occurrence of the context suffix (rank 0's lookup).
    pub cont: Vec<u32>,
    /// Verify `cont` itself and do not call the drafter (a free context draft).
    pub free: bool,
    /// When all drafted tokens agree with `cont`, also verify the rest of `cont` (longer verify).
    pub ext: bool,
    /// When only some drafts agree with `cont`, verify every draft (trust the drafter past the
    /// point where the earlier copy and this output part).
    pub trust: bool,
}

/// Wire limits of [`SpecCopy`] (op code 7): 4-bit gamma and base, 5-bit `cont` length, 16-bit keep.
pub const SPEC_COPY_MAX_CONT: usize = 31;
pub const SPEC_COPY_MAX_KEEP: u32 = (1 << 16) - 1;

#[derive(Clone, Debug)]
pub struct BatchEntry {
    pub slot: u32,
    pub tokens: Vec<u32>,
    pub want_logits: bool,
    /// Greedy argmax after every token, for a speculative verify. Bit 1 of the
    /// entry flags word. A normal step leaves this false and the head path unchanged.
    pub verify: bool,
}

/// Widest draft a gamma policy may ask for. DSpark's block is 8 rows and the anchor takes one,
/// so it proposes at most 7 tokens; the gamma-g draft is the prefix of the gamma-7 draft.
pub const SPEC_MAX_GAMMA: usize = 7;
/// Widest verify step: the pending token plus `SPEC_MAX_GAMMA` drafts.
pub const SPEC_MAX_K: usize = SPEC_MAX_GAMMA + 1;

/// Running speculative-decode counters for one sequence. The gamma policy reads these;
/// the profile sums them. Acceptance is conditional: position i is a trial only when
/// the prefix before it matched, which is what `prod a_i` in the policy assumes.
#[derive(Clone, Copy, Debug, Default)]
pub struct SeqSpec {
    pub accept_n: [u64; SPEC_MAX_GAMMA],
    pub accept_d: [u64; SPEC_MAX_GAMMA],
    pub gamma_hist: [u64; SPEC_MAX_GAMMA + 1],
    pub draft_ns: u64,
    pub verify_ns: u64,
    /// Consecutive gamma-0 decode steps; used to periodic re-probe draft width.
    pub plain_streak: u16,
    /// Running mean step time (draft+verify ms) per gamma; index g holds gamma=g steps.
    pub step_ms: [f64; SPEC_MAX_GAMMA + 1],
    pub step_n: [u64; SPEC_MAX_GAMMA + 1],
    /// Measured drafter call time. DSpark's block forward is flat in gamma, so one mean.
    pub draft_ms: f64,
    pub draft_n: u64,
    /// Block + Markov only (excludes context-row inject inside `draft`).
    pub draft_body_ms: f64,
    pub draft_body_n: u64,
    /// Context K/V built inside `draft` or `maintain_context`.
    pub inject_ms: f64,
    pub inject_rows: u64,
    /// Measured verify time for a k-token step. Index is k (0 unused).
    pub verify_ms: [f64; SPEC_MAX_K + 1],
    pub verify_n: [u64; SPEC_MAX_K + 1],
    /// Winsorized `verify_ms` (same counts): each sample is clipped to
    /// [`SPEC_CLIP_LO`, `SPEC_CLIP_HI`] x the current estimate before it is added, so one stalled
    /// step (network hiccup, a lock holder's build) moves the estimate by at most
    /// `(SPEC_CLIP_HI - 1) x estimate / n`, while a real shift still pulls it along.
    pub verify_w: [f64; SPEC_MAX_K + 1],
    /// Winsorized `inject_ms` (rows: `inject_rows`): per-row cost clipped to `SPEC_INJ_CLIP` x.
    pub inject_w: f64,
    /// Copy extension: consecutive copy steps (wide or free) whose every verified token was
    /// accepted. Any other step resets it. Rank 0's free-draft rule reads it.
    pub copy_full: u16,
    /// Copy steps that verified the earlier copy's continuation without a drafter call.
    pub free_steps: u64,
    /// Copy steps that verified more tokens than were drafted (continuation appended).
    pub ext_steps: u64,
    /// Sampling regime the acceptance counters were measured under (w18): 0 = greedy, else a
    /// key of (temperature, top_p, top_k). Rank 0 only; see [`SeqSpec::enter_regime`].
    pub regime: u64,
    /// Sampled sequences (rank 0, w18): measured cost of this sequence's plain decode step
    /// (one token, no other sequence in the step), as a winsorized moving average, and its
    /// sample count. The policy prices plain from it instead of the `--spec-tk` table.
    pub plain_ema: f64,
    pub plain_n: u64,
    /// Draft steps since the last plain step.
    pub spec_streak: u16,
    /// Sampled sequences: plain steps before the next re-probe (0: the base cadence). Doubles
    /// after a probe the policy does not follow up, so a sequence where drafting does not pay
    /// stops paying for probes.
    pub probe_gap: u16,
}

/// Longest re-probe gap a sampled sequence backs off to.
pub const SAMPLED_PROBE_MAX: u16 = 64;

/// [`SeqSpec::regime`] of a request: 0 when it is greedy (top_p / top_k do not matter then),
/// else a key that changes with any of the three sampling parameters.
pub fn regime_key(temperature: f32, top_p: f32, top_k: usize) -> u64 {
    if temperature <= 0.0 {
        return 0;
    }
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for x in [u64::from(temperature.to_bits()), u64::from(top_p.to_bits()), top_k as u64] {
        h ^= x;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h | 1
}

/// Winsorizing band for verify samples, relative to the current robust estimate.
pub const SPEC_CLIP_LO: f64 = 0.5;
pub const SPEC_CLIP_HI: f64 = 1.5;
/// Per-row inject samples above this multiple of the robust per-row mean are clipped.
pub const SPEC_INJ_CLIP: f64 = 4.0;
/// No reference at all yet (the first verify of a sequence): clip at this many ms.
pub const SPEC_CLIP_ABS_MS: f64 = 2000.0;

impl SeqSpec {
    /// Robust verify estimate for k: its winsorized mean, or the nearest measured k scaled by
    /// `1 + 0.38 (k - 1)` (verify grows by about 0.38 x t(1) per token on the Pi), or none.
    pub fn verify_ref(&self, k: usize) -> Option<f64> {
        if self.verify_n[k] > 0 {
            return Some(self.verify_w[k] / self.verify_n[k] as f64);
        }
        let shape = |k: usize| 1.0 + 0.38 * (k as f64 - 1.0);
        (1..=SPEC_MAX_K).filter(|&m| self.verify_n[m] > 0).min_by_key(|&m| m.abs_diff(k)).map(|m| self.verify_w[m] / self.verify_n[m] as f64 * shape(k) / shape(m))
    }

    /// A new request on this slot samples under `regime` ([`regime_key`]). Acceptance depends
    /// on it (a greedy drafter's token is accepted with the target's tempered probability when
    /// the request samples), and the counters are cumulative, so a slot reused across regimes
    /// (prefix cache) would price the new request with the old one's acceptance for hundreds
    /// of steps. On a change the acceptance state starts over; the cost tables (verify, draft,
    /// inject) are machine properties and stay. The same regime keeps everything (main's
    /// behaviour for greedy requests). Rank 0 only: workers never read `SeqSpec`.
    pub fn enter_regime(&mut self, regime: u64) {
        if self.regime == regime {
            return;
        }
        self.regime = regime;
        self.accept_n = [0; SPEC_MAX_GAMMA];
        self.accept_d = [0; SPEC_MAX_GAMMA];
        self.plain_streak = 0;
        self.copy_full = 0;
        self.spec_streak = 0;
        self.probe_gap = 0;
    }

    /// Rank 0, sampled sequences: one plain decode step of this sequence alone took `ms`.
    /// Winsorized against the running estimate like the verify samples, then a moving average
    /// (weight 1/4), so the estimate follows the context's growth.
    pub fn book_plain(&mut self, ms: f64) {
        if self.plain_n == 0 {
            self.plain_ema = ms.min(SPEC_CLIP_ABS_MS);
        } else {
            let r = self.plain_ema;
            self.plain_ema += 0.25 * (ms.clamp(SPEC_CLIP_LO * r, SPEC_CLIP_HI * r) - r);
        }
        self.plain_n += 1;
    }

    /// After a step: `copy` is true for a copy step (wide or free), `full` when every verified
    /// token was accepted. Booked on every rank (deterministic); only rank 0 reads it.
    pub fn book_copy(&mut self, copy: bool, full: bool, free: bool, ext: bool) {
        self.copy_full = if copy && full { self.copy_full.saturating_add(1) } else { 0 };
        self.free_steps += u64::from(free);
        self.ext_steps += u64::from(ext);
    }

    /// Catch-up inject inside `draft` is priced per row, not folded into block+Markov.
    pub fn book_draft_split(&mut self, body_ms: f64, inject_ms: f64, inject_rows: u64) {
        if body_ms <= 0.0 && inject_ms <= 0.0 && inject_rows == 0 {
            return;
        }
        if inject_ms > 0.0 {
            self.inject_ms += inject_ms;
            let clipped = if self.inject_rows > 0 && inject_rows > 0 {
                let per_row = self.inject_w / self.inject_rows as f64;
                inject_ms.min(SPEC_INJ_CLIP * per_row * inject_rows as f64 + 1.0)
            } else {
                inject_ms
            };
            self.inject_w += clipped;
        }
        if inject_rows > 0 {
            self.inject_rows += inject_rows;
        }
        if body_ms > 0.0 && inject_rows == 0 {
            self.draft_body_ms += body_ms;
            self.draft_body_n += 1;
        }
    }

    /// One finished step. `gamma` is the draft width that was requested, `observed` how many
    /// draft tokens the drafter returned, `n_accept` the matched prefix (model, not the length
    /// cap). Positions past the first miss are not trials. The policy simulator books its
    /// replayed steps through this same function.
    pub fn book(&mut self, gamma: usize, observed: usize, n_accept: usize, draft_ns: u64, verify_ns: u64) {
        let g = gamma.min(SPEC_MAX_GAMMA);
        self.gamma_hist[g] += 1;
        self.draft_ns += draft_ns;
        self.verify_ns += verify_ns;
        let ms = (draft_ns + verify_ns) as f64 / 1e6;
        self.step_ms[g] += ms;
        self.step_n[g] += 1;
        if g == 0 {
            self.plain_streak = self.plain_streak.saturating_add(1);
            self.spec_streak = 0;
        } else {
            if self.regime != 0 {
                // A draft step right at the re-probe gap was the probe: if the policy goes back
                // to plain after it, the next probe waits twice as long. A draft step the policy
                // chose on its own resets the gap.
                let gap = self.probe_gap.max(super::spec::PROBE_EVERY);
                self.probe_gap = if self.plain_streak >= gap { gap.saturating_mul(2).min(SAMPLED_PROBE_MAX) } else { 0 };
            }
            self.plain_streak = 0;
            self.spec_streak = self.spec_streak.saturating_add(1);
            self.draft_ms += draft_ns as f64 / 1e6;
            self.draft_n += 1;
        }
        // k is the target step width: a plain or empty-draft solo is 1, a verify of
        // `observed` drafts feeds 1 + observed tokens. A longer copy verify (more than
        // `SPEC_MAX_GAMMA` drafts) has no slot in the per-k tables and is not booked there;
        // the base policy prices only k <= 5.
        let k = if observed == 0 { 1 } else { (1 + observed).min(SPEC_MAX_K) };
        if verify_ns > 0 && observed <= SPEC_MAX_GAMMA {
            let v = verify_ns as f64 / 1e6;
            let clipped = match self.verify_ref(k) {
                Some(r) => v.clamp(SPEC_CLIP_LO * r, SPEC_CLIP_HI * r),
                None => v.min(SPEC_CLIP_ABS_MS),
            };
            self.verify_ms[k] += v;
            self.verify_w[k] += clipped;
            self.verify_n[k] += 1;
        }
        let seen = observed.min(SPEC_MAX_GAMMA);
        let n = n_accept.min(seen);
        for i in 0..seen {
            if i > n {
                break;
            }
            self.accept_d[i] += 1;
            if i < n {
                self.accept_n[i] += 1;
            }
        }
    }
}

/// Wall time of one rank-0 spec step, split so the pieces add up. `feat_ns` is feature-store
/// work already inside `fwd_ns` (and the drafter's own reads sit inside `draft_ns`).
#[derive(Clone, Copy, Debug, Default)]
pub struct SpecPhases {
    pub steps: u64,
    pub gamma_ns: u64,
    pub draft_ns: u64,
    pub fwd_ns: u64,
    pub head_ns: u64,
    pub rollback_ns: u64,
    pub accept_ns: u64,
    pub solo_ns: u64,
    pub feat_ns: u64,
    pub book_ns: u64,
}

pub struct StepDesc {
    pub ops: Vec<StepOp>,
    pub entries: Vec<BatchEntry>,
}

impl StepDesc {
    /// Token payload length: every entry's tokens, then per op (in op order) a copy op's `cont`
    /// followed by a sampled op's draft draw words.
    pub fn n_tokens(&self) -> usize {
        self.entries.iter().map(|e| e.tokens.len()).sum::<usize>() + self.ops.iter().map(op_payload_len).sum::<usize>()
    }

    pub fn flat_tokens(&self) -> Vec<u32> {
        let mut t = Vec::with_capacity(self.n_tokens());
        for e in &self.entries {
            t.extend_from_slice(&e.tokens);
        }
        for op in &self.ops {
            if let StepOp::SpecDraft { copy, draw, .. } = op {
                if let Some(c) = copy {
                    t.extend_from_slice(&c.cont);
                }
                if let Some(d) = draw {
                    t.extend_from_slice(&d.words());
                }
            }
        }
        t
    }

    /// Fixed-size buffer: magic, version, counts, then ops, then entries. Unused slots stay 0.
    pub fn pack_head(&self) -> Result<Vec<u32>> {
        if self.ops.len() > MAX_OPS || self.entries.len() > MAX_ENTRIES {
            bail!("step descriptor exceeds {} ops / {} entries", MAX_OPS, MAX_ENTRIES);
        }
        let mut b = vec![0u32; step_head_len()];
        b[0] = STEP_MAGIC;
        b[1] = STEP_VERSION;
        b[2] = self.ops.len() as u32;
        b[3] = self.entries.len() as u32;
        b[4] = self.n_tokens() as u32;
        for (j, op) in self.ops.iter().enumerate() {
            let i = 5 + j * 3;
            let (code, slot, arg) = match *op {
                StepOp::Alloc { slot } => (1, slot, 0),
                StepOp::Free { slot } => (2, slot, 0),
                StepOp::Checkpoint { slot } => (3, slot, 0),
                StepOp::Rollback { slot, pos } => (4, slot, pos),
                StepOp::Reset { slot } => (5, slot, 0),
                StepOp::Fork { slot, src, pos } => {
                    if pos > FORK_MAX_POS || src > FORK_MAX_SRC {
                        bail!("fork op out of range: src {src} pos {pos}");
                    }
                    (12, slot, pos | (src << 24))
                }
                // gamma is 0..7. keep is a token cap (24 bits is far past max_tokens). A sampled
                // sequence (w18) uses code 8 with the same layout, 10 when it carries a draft draw
                // (w19; the draw rides in the token payload).
                StepOp::SpecDraft { slot, gamma, keep, copy: None, sample, ref draw } => {
                    if draw.is_some() && !sample {
                        bail!("spec draft draw on a greedy sequence (slot {slot})");
                    }
                    (if draw.is_some() { 10 } else if sample { 8 } else { 6 }, slot, (gamma & 0xff) | (keep << 8))
                }
                // Copy extension: gamma | base << 4 | cont length << 8 | free << 13 | ext << 14 |
                // trust << 15 | keep << 16. `cont` rides in the token payload after the entries'
                // tokens. keep is clamped to 16 bits; a cut never exceeds the verify width (<= 32),
                // so the clamp cannot change one. A sampled sequence (w18) uses code 9, same layout,
                // 11 with a draft draw (w19).
                StepOp::SpecDraft { slot, gamma, keep, copy: Some(ref c), sample, ref draw } => {
                    if gamma > 15 || c.base > 15 || c.cont.len() > SPEC_COPY_MAX_CONT {
                        bail!("spec copy op out of range: gamma {gamma} base {} cont {}", c.base, c.cont.len());
                    }
                    if draw.is_some() && !sample {
                        bail!("spec draft draw on a greedy sequence (slot {slot})");
                    }
                    let arg = gamma | (c.base << 4) | ((c.cont.len() as u32) << 8) | (u32::from(c.free) << 13) | (u32::from(c.ext) << 14) | (u32::from(c.trust) << 15) | (keep.min(SPEC_COPY_MAX_KEEP) << 16);
                    (if draw.is_some() { 11 } else if sample { 9 } else { 7 }, slot, arg)
                }
            };
            b[i] = code;
            b[i + 1] = slot;
            b[i + 2] = arg;
        }
        for (j, e) in self.entries.iter().enumerate() {
            let i = 5 + 3 * MAX_OPS + j * 3;
            b[i] = e.slot;
            b[i + 1] = e.tokens.len() as u32;
            b[i + 2] = u32::from(e.want_logits) | (u32::from(e.verify) << 1);
        }
        Ok(b)
    }

    pub fn unpack_head(b: &[u32]) -> Result<StepDesc> {
        if b.len() < step_head_len() {
            bail!("short step header");
        }
        if b[0] != STEP_MAGIC {
            bail!("bad step magic {:#x}", b[0]);
        }
        if b[1] != STEP_VERSION {
            bail!("step version {} is not {STEP_VERSION}", b[1]);
        }
        let n_ops = b[2] as usize;
        let n_ent = b[3] as usize;
        if n_ops > MAX_OPS || n_ent > MAX_ENTRIES {
            bail!("step counts out of range");
        }
        let mut ops = Vec::with_capacity(n_ops);
        for j in 0..n_ops {
            let i = 5 + j * 3;
            let slot = b[i + 1];
            let arg = b[i + 2];
            ops.push(match b[i] {
                1 => StepOp::Alloc { slot },
                2 => StepOp::Free { slot },
                3 => StepOp::Checkpoint { slot },
                4 => StepOp::Rollback { slot, pos: arg },
                5 => StepOp::Reset { slot },
                12 => StepOp::Fork { slot, src: arg >> 24, pos: arg & FORK_MAX_POS },
                // The draw's words arrive with the token payload (`fill_tokens`); zero until then.
                6 | 8 | 10 => StepOp::SpecDraft { slot, gamma: arg & 0xff, keep: arg >> 8, copy: None, sample: b[i] >= 8, draw: (b[i] == 10).then_some(DraftDraw::from_words(&[0; DRAFT_DRAW_WORDS])) },
                7 | 9 | 11 => StepOp::SpecDraft {
                    slot,
                    gamma: arg & 0xf,
                    keep: arg >> 16,
                    copy: Some(SpecCopy { base: (arg >> 4) & 0xf, cont: vec![0; ((arg >> 8) & 0x1f) as usize], free: arg & (1 << 13) != 0, ext: arg & (1 << 14) != 0, trust: arg & (1 << 15) != 0 }),
                    sample: b[i] >= 9,
                    draw: (b[i] == 11).then_some(DraftDraw::from_words(&[0; DRAFT_DRAW_WORDS])),
                },
                c => bail!("bad step op {c}"),
            });
        }
        let mut entries = Vec::with_capacity(n_ent);
        let mut ntok: usize = ops.iter().map(op_payload_len).sum();
        for j in 0..n_ent {
            let i = 5 + 3 * MAX_OPS + j * 3;
            let n = b[i + 1] as usize;
            ntok += n;
            let flags = b[i + 2];
            entries.push(BatchEntry { slot: b[i], tokens: vec![0; n], want_logits: flags & 1 != 0, verify: flags & 2 != 0 });
        }
        if ntok != b[4] as usize {
            bail!("token count {} does not match entries {ntok}", b[4]);
        }
        Ok(StepDesc { ops, entries })
    }

    pub fn fill_tokens(&mut self, toks: &[u32]) -> Result<()> {
        if toks.len() != self.n_tokens() {
            bail!("token payload {} != {}", toks.len(), self.n_tokens());
        }
        let mut o = 0;
        for e in &mut self.entries {
            let n = e.tokens.len();
            e.tokens.copy_from_slice(&toks[o..o + n]);
            o += n;
        }
        for op in &mut self.ops {
            if let StepOp::SpecDraft { copy, draw, .. } = op {
                if let Some(c) = copy {
                    let n = c.cont.len();
                    c.cont.copy_from_slice(&toks[o..o + n]);
                    o += n;
                }
                if let Some(d) = draw {
                    *d = DraftDraw::from_words(&toks[o..o + DRAFT_DRAW_WORDS]);
                    o += DRAFT_DRAW_WORDS;
                }
            }
        }
        Ok(())
    }
}

/// An op's words in the token payload: a copy op's `cont`, then a draft draw.
fn op_payload_len(op: &StepOp) -> usize {
    match op {
        StepOp::SpecDraft { copy, draw, .. } => copy.as_ref().map_or(0, |c| c.cont.len()) + if draw.is_some() { DRAFT_DRAW_WORDS } else { 0 },
        _ => 0,
    }
}

/// What rank 0 decided for a new request. Ops are already applied on this process.
pub struct Admit {
    pub slot: u32,
    pub reuse: usize,
    pub ops: Vec<StepOp>,
    /// How the cached prefix was found (logging and tests; the ops carry the decision).
    pub kind: Reuse,
}

/// How [`Session::admit`] reused a cached prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reuse {
    /// Nothing cached: a new or reset slot.
    Fresh,
    /// An idle slot whose tokens the prompt extends.
    AtEnd,
    /// An idle slot rolled back to its newest checkpoint (its tail after that is only the last
    /// reply, which a follow-up turn without reasoning re-renders anyway).
    Rollback,
    /// A new slot forked from `src`'s checkpoint (w26); `live`: `src` was running.
    Fork { src: u32, live: bool },
}

/// Default smallest shared prefix worth a fork or a boundary checkpoint (w26). A fork copies
/// the SWA rings (~40 MiB per rank on the Pi) and a boundary checkpoint keeps a conv snapshot
/// (~3 MiB) and a journal; below this the prefill is cheaper than the bookkeeping.
pub const SHARE_MIN_DEFAULT: usize = 64;

#[derive(Clone)]
struct ConvSnap {
    k: Vec<f32>,
    v: Vec<f32>,
    attn: Vec<f32>,
    ffn: Vec<f32>,
}

#[derive(Clone, Default)]
struct ConvIn {
    k: Vec<f32>,
    v: Vec<f32>,
    attn: Vec<f32>,
    ffn: Vec<f32>,
}

struct TokConv {
    layers: Vec<ConvIn>,
}

#[derive(Clone)]
struct SwaUndo {
    il: usize,
    slot: usize,
    pos: usize,
    k: Vec<u16>,
    v: Vec<u16>,
}

struct LastStep {
    start: usize,
    conv0: Vec<ConvSnap>,
    /// The step's tokens whose conv inputs are logged are `[tok0, tok0 + toks.len())` (indices
    /// from `start`). A full log has `tok0` 0 and every token. A lean prefill log (w27, see
    /// [`Seq::begin_step`]) keeps only the inputs a rollback to the step's last position reads.
    tok0: usize,
    toks: Vec<TokConv>,
    swa: Vec<SwaUndo>,
}

/// First-write-wins images of SWA slots overwritten after one checkpoint.
///
/// w24: one flat table per layer instead of a HashMap of two small Vecs per entry. An entry is
/// (ring slot, position whose write was journaled, K image then V image); `at` maps a ring slot
/// to its entry, so a layer holds at most one image per slot (at most the ring's capacity).
/// The bytes are the same images as before; only the per-entry allocations go away, and
/// [`Journal::bytes`] can count exactly what is held.
struct Journal {
    layers: Vec<JLayer>,
}

#[derive(Default)]
struct JLayer {
    /// Ring slot -> entry index ([`JNONE`]: none). Grown on demand up to the ring's capacity.
    at: Vec<u32>,
    slot: Vec<u32>,
    pos: Vec<u32>,
    /// Entry e: K at `[2e w, 2e w + w)`, V at `[(2e + 1) w, (2e + 2) w)`, w = K/V width.
    kv: Vec<u16>,
}

const JNONE: u32 = u32::MAX;

impl JLayer {
    fn len(&self) -> usize {
        self.slot.len()
    }

    fn has(&self, slot: usize) -> bool {
        self.at.get(slot).is_some_and(|&e| e != JNONE)
    }

    fn push(&mut self, slot: usize, pos: u32, k: &[u16], v: &[u16]) {
        if self.at.len() <= slot {
            self.at.resize(slot + 1, JNONE);
        }
        self.at[slot] = self.slot.len() as u32;
        self.slot.push(slot as u32);
        self.pos.push(pos);
        self.kv.extend_from_slice(k);
        self.kv.extend_from_slice(v);
    }

    fn bytes(&self) -> usize {
        self.at.capacity() * 4 + self.slot.capacity() * 4 + self.pos.capacity() * 4 + self.kv.capacity() * 2
    }
}

impl Journal {
    fn new(n_layer: usize) -> Journal {
        Journal { layers: (0..n_layer).map(|_| JLayer::default()).collect() }
    }
    fn note(&mut self, il: usize, slot: usize, pos: usize, k: &[u16], v: &[u16]) {
        let l = &mut self.layers[il];
        if l.has(slot) {
            return;
        }
        l.push(slot, pos as u32, k, v);
    }
    /// Forget entries whose journaled write is at `pos` or later (that write is being undone,
    /// so the slot again holds the image the entry saved).
    fn drop_from(&mut self, pos: usize) {
        for l in &mut self.layers {
            if l.pos.iter().all(|&p| (p as usize) < pos) {
                continue;
            }
            let w = if l.len() == 0 { 0 } else { l.kv.len() / (2 * l.len()) };
            let mut kept = JLayer::default();
            for e in 0..l.len() {
                if (l.pos[e] as usize) < pos {
                    let off = 2 * e * w;
                    kept.push(l.slot[e] as usize, l.pos[e], &l.kv[off..off + w], &l.kv[off + w..off + 2 * w]);
                }
            }
            *l = kept;
        }
    }
    /// Empty, and give the memory back (a cleared journal refills only after new writes).
    fn clear(&mut self) {
        for l in &mut self.layers {
            *l = JLayer::default();
        }
    }
    /// Write every image back into its ring slot.
    fn restore(&self, layers: &mut [LayerState]) {
        for (il, l) in self.layers.iter().enumerate() {
            if l.len() == 0 {
                continue;
            }
            let w = l.kv.len() / (2 * l.len());
            let st = &mut layers[il];
            for e in 0..l.len() {
                let off = l.slot[e] as usize * w;
                let src = 2 * e * w;
                st.k[off..off + w].copy_from_slice(&l.kv[src..src + w]);
                st.v[off..off + w].copy_from_slice(&l.kv[src + w..src + 2 * w]);
            }
        }
    }
    /// `self` is the journal of the checkpoint just before `newer`'s, and `newer`'s checkpoint
    /// is being dropped. A slot both journaled keeps `self`'s image (first write wins): that is
    /// exactly what restoring `newer` and then `self` (newest to oldest) wrote back, so rolling
    /// back to `self`'s checkpoint, or to any earlier one, gives the same ring as before.
    fn absorb(&mut self, newer: Journal) {
        for (l, n) in self.layers.iter_mut().zip(newer.layers) {
            if n.len() == 0 {
                continue;
            }
            if l.len() == 0 {
                *l = n;
                continue;
            }
            let w = n.kv.len() / (2 * n.len());
            for e in 0..n.len() {
                let slot = n.slot[e] as usize;
                if !l.has(slot) {
                    let off = 2 * e * w;
                    l.push(slot, n.pos[e], &n.kv[off..off + w], &n.kv[off + w..off + 2 * w]);
                }
            }
        }
    }
    fn bytes(&self) -> usize {
        self.layers.iter().map(JLayer::bytes).sum::<usize>() + self.layers.capacity() * std::mem::size_of::<JLayer>()
    }
    #[cfg(test)]
    fn entries(&self) -> usize {
        self.layers.iter().map(JLayer::len).sum()
    }
}

/// Default `--ckpt-keep`: checkpoints a sequence keeps besides its oldest (w24). The agent soak
/// rolled back only to the newest checkpoint (a follow-up turn whose history drops the previous
/// reasoning: 100 of 253 turns) or reused the whole slot (the other 153); 3 keeps the two turns
/// before that for edits and regenerations, and the oldest (the conversation's first prompt:
/// system, tools, task) stays for a retry of the same task.
pub const CKPT_KEEP_DEFAULT: usize = 3;

/// Default `--kv-budget-mb` (see [`Session::kv_budget_mb`] and the w24 report for the Pi sizing).
pub const KV_BUDGET_MB_DEFAULT: usize = 6000;

/// Bytes held by one sequence, split the way `/health` and the w24 measurement report them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SeqMem {
    /// Full-attention K/V up to the highest position ever written (pages past it are never
    /// touched: the cache is allocated zeroed and grows into its reservation).
    pub kv: usize,
    /// SWA rings (allocated in full) and the live conv histories.
    pub ring: usize,
    /// Checkpoints: SWA journals.
    pub journal: usize,
    /// Checkpoints: conv snapshots and stored logits.
    pub ckpt: usize,
    /// The last step's rollback log (conv inputs per token, overwritten SWA values).
    pub step: usize,
    /// Drafter target-layer features ([`crate::model::FeatureStore`]).
    pub feat: usize,
    /// The drafter's own per-slot cache (DSpark context K/V), reported by the server.
    pub drafter: usize,
}

impl SeqMem {
    pub fn total(&self) -> usize {
        self.kv + self.ring + self.journal + self.ckpt + self.step + self.feat + self.drafter
    }

    pub fn add(&mut self, o: &SeqMem) {
        self.kv += o.kv;
        self.ring += o.ring;
        self.journal += o.journal;
        self.ckpt += o.ckpt;
        self.step += o.step;
        self.feat += o.feat;
        self.drafter += o.drafter;
    }
}

fn f32_bytes(v: &Vec<f32>) -> usize {
    v.capacity() * 4
}

fn snap_bytes(s: &Vec<ConvSnap>) -> usize {
    s.capacity() * std::mem::size_of::<ConvSnap>() + s.iter().map(|c| f32_bytes(&c.k) + f32_bytes(&c.v) + f32_bytes(&c.attn) + f32_bytes(&c.ffn)).sum::<usize>()
}

struct Ckpt {
    pos: usize,
    convs: Vec<ConvSnap>,
    journal: Journal,
    /// Logits at `pos`, so a later request that lands exactly here can sample without
    /// refeeding. The live tail is cleared at the next step.
    tail: Option<Vec<(f32, u32)>>,
}

/// KV + conv state for one effective layer.
pub(crate) struct LayerState {
    k: Vec<u16>,
    v: Vec<u16>,
    cap: usize,
    ring: bool,
    conv_k: Vec<f32>,
    conv_v: Vec<f32>,
    conv_attn: Vec<f32>,
    conv_ffn: Vec<f32>,
}

pub(crate) struct CacheView<'a> {
    pub k: &'a [u16],
    pub v: &'a [u16],
    pub ring: bool,
    pub cap: usize,
}

pub(crate) struct Seq {
    layers: Vec<LayerState>,
    pub(crate) pos: usize,
    tokens: Vec<u32>,
    n_conv: usize,
    checkpoints: Vec<Ckpt>,
    last_step: Option<LastStep>,
    /// Gathered top candidates after the last logits step. Exact prefix reuse samples these.
    tail_cands: Option<Vec<(f32, u32)>>,
    /// Rank 0 admission lock. Workers leave this false; it does not affect the math.
    live: bool,
    last_used: u64,
    spec: SeqSpec,
    /// One past the highest full-attention position ever written (w24 accounting): the resident
    /// part of the full K/V. A reset keeps it, since the pages stay mapped until the slot is freed.
    kv_hw: usize,
    /// w27: the next step of this sequence keeps a lean rollback log ([`Seq::begin_step`]).
    /// Armed by [`Session::arm_lean_log`] right before the forward, consumed by `begin_step`.
    lean_next: bool,
}

/// History advance at the tail of `convolve`. Replay uses only this, so a rollback inside the
/// last step does not re-run the convolution.
fn advance_hist(hist: &mut [f32], cur: &[f32], n_conv: usize) {
    let ch = cur.len();
    let nh = n_conv - 1;
    if nh > 0 {
        hist.copy_within(ch.., 0);
        hist[(nh - 1) * ch..].copy_from_slice(cur);
    }
}

enum ConvKind {
    K,
    V,
    Attn,
    Ffn,
}

/// Controller scratch reused across layer passes and steps. Grown to the high-water mark;
/// the hot loop fills these instead of allocating a fresh hidden vector per token per pass.
pub(crate) struct Prep {
    pub h: Vec<f32>,
    pub h64: Vec<f32>,
    pub gain: Vec<f32>,
    pub forget: Vec<f32>,
    pub hs: Vec<Xq>,
    pub hq: Vec<Xq>,
    pub cn: Vec<f32>,
    pub hold: Vec<Vec<f32>>,
    pub ctrl_out: Vec<Vec<f32>>,
}

impl Prep {
    fn new() -> Prep {
        Prep {
            h: Vec::new(),
            h64: Vec::new(),
            gain: Vec::new(),
            forget: Vec::new(),
            hs: Vec::new(),
            hq: Vec::new(),
            cn: Vec::new(),
            hold: Vec::new(),
            ctrl_out: Vec::new(),
        }
    }

    pub(crate) fn flat(buf: &mut Vec<f32>, n: usize) {
        if buf.len() < n {
            buf.resize(n, 0.0);
        }
    }

    pub(crate) fn xqs(xs: &mut Vec<Xq>, n: usize) {
        if xs.len() < n {
            xs.resize_with(n, Xq::new);
        }
    }

    pub(crate) fn vecs(buf: &mut Vec<Vec<f32>>, nt: usize, d: usize) {
        if buf.len() < nt {
            buf.resize_with(nt, Vec::new);
        }
        for row in &mut buf[..nt] {
            if row.len() != d {
                row.resize(d, 0.0);
            }
        }
    }
}

impl Seq {
    fn new(w: &Weights, max_ctx: usize) -> Seq {
        let c = &w.cfg;
        let (_, kvl) = w.heads_local();
        let kvc = kvl * c.head_dim;
        let hist = c.n_conv - 1;
        let layers = (0..c.n_layer)
            .map(|il| {
                let ring = c.swa[il];
                let cap = if ring { c.n_swa.min(max_ctx) } else { max_ctx };
                LayerState {
                    k: vec![0; cap * kvc],
                    v: vec![0; cap * kvc],
                    cap,
                    ring,
                    conv_k: vec![0.0; hist * kvc],
                    conv_v: vec![0.0; hist * kvc],
                    conv_attn: vec![0.0; hist * c.n_embd],
                    conv_ffn: vec![0.0; hist * c.n_embd],
                }
            })
            .collect();
        Seq {
            layers,
            pos: 0,
            tokens: Vec::new(),
            n_conv: c.n_conv,
            checkpoints: Vec::new(),
            last_step: None,
            tail_cands: None,
            live: false,
            last_used: 0,
            spec: SeqSpec::default(),
            kv_hw: 0,
            lean_next: false,
        }
    }

    fn reset(&mut self) {
        self.pos = 0;
        self.tokens.clear();
        self.checkpoints.clear();
        self.last_step = None;
        self.tail_cands = None;
        self.live = false;
        self.lean_next = false;
        self.spec = SeqSpec::default();
        for l in &mut self.layers {
            l.conv_k.fill(0.0);
            l.conv_v.fill(0.0);
            l.conv_attn.fill(0.0);
            l.conv_ffn.fill(0.0);
        }
    }

    fn snap(&self) -> Vec<ConvSnap> {
        self.layers
            .iter()
            .map(|l| ConvSnap { k: l.conv_k.clone(), v: l.conv_v.clone(), attn: l.conv_attn.clone(), ffn: l.conv_ffn.clone() })
            .collect()
    }

    fn restore_conv(&mut self, convs: &[ConvSnap]) {
        for (l, s) in self.layers.iter_mut().zip(convs) {
            l.conv_k.clone_from(&s.k);
            l.conv_v.clone_from(&s.v);
            l.conv_attn.clone_from(&s.attn);
            l.conv_ffn.clone_from(&s.ffn);
        }
    }

    /// Start the step's rollback log. A full log keeps the conv inputs of every token, so a
    /// rollback can land anywhere inside the step (speculative verify). A lean log (w27, armed
    /// for server prefill chunks by [`Session::arm_lean_log`]) keeps the conv inputs of the
    /// `n_conv - 1` tokens before the step's last one only: after a prefill chunk the rollback
    /// targets are the step's start (conv0) and its last position (an exact prefix hit with no
    /// stored logits refeeds the prompt's last token), and the conv history at a position is
    /// exactly the inputs of the `n_conv - 1` tokens before it ([`advance_hist`] only shifts and
    /// copies). SWA images are logged in both cases (a rollback to the start needs them all).
    /// The full log costs ~1 MB per token on the Pi (255 MB for a 256-token chunk); the lean
    /// one ~2.9 MB (conv0) + 3 MB (inputs) + 40 KB per token.
    pub(crate) fn begin_step(&mut self, ntok: usize) {
        let nl = self.layers.len();
        self.tail_cands = None;
        let (tok0, tok1) = if std::mem::take(&mut self.lean_next) { (ntok.saturating_sub(self.n_conv), ntok.saturating_sub(1)) } else { (0, ntok) };
        self.last_step = Some(LastStep {
            start: self.pos,
            conv0: self.snap(),
            tok0,
            toks: (tok0..tok1)
                .map(|_| TokConv { layers: (0..nl).map(|_| ConvIn::default()).collect() })
                .collect(),
            swa: Vec::new(),
        });
    }

    /// The log entry of the step's token `which` in layer `il`, if that token is logged.
    fn slot_in(&mut self, which: usize, il: usize) -> Option<&mut ConvIn> {
        let ls = self.last_step.as_mut().expect("step conv log");
        let i = which.checked_sub(ls.tok0)?;
        ls.toks.get_mut(i).map(|t| &mut t.layers[il])
    }

    pub(crate) fn conv_k(&mut self, il: usize, which: usize, cur: &[f32], weight: &[f32], dynamic: Option<&[f32]>) -> Vec<f32> {
        if let Some(slot) = self.slot_in(which, il) {
            slot.k = cur.to_vec();
        }
        let n = self.n_conv;
        let hist = &mut self.layers[il].conv_k;
        convolve(cur, weight, dynamic, hist, n)
    }

    pub(crate) fn conv_v(&mut self, il: usize, which: usize, cur: &[f32], weight: &[f32], dynamic: Option<&[f32]>) -> Vec<f32> {
        if let Some(slot) = self.slot_in(which, il) {
            slot.v = cur.to_vec();
        }
        let n = self.n_conv;
        let hist = &mut self.layers[il].conv_v;
        convolve(cur, weight, dynamic, hist, n)
    }

    pub(crate) fn conv_attn(&mut self, il: usize, which: usize, cur: &[f32], weight: &[f32]) -> Vec<f32> {
        if let Some(slot) = self.slot_in(which, il) {
            slot.attn = cur.to_vec();
        }
        let n = self.n_conv;
        let hist = &mut self.layers[il].conv_attn;
        convolve(cur, weight, None, hist, n)
    }

    pub(crate) fn conv_ffn(&mut self, il: usize, which: usize, cur: &[f32], weight: &[f32]) -> Vec<f32> {
        if let Some(slot) = self.slot_in(which, il) {
            slot.ffn = cur.to_vec();
        }
        let n = self.n_conv;
        let hist = &mut self.layers[il].conv_ffn;
        convolve(cur, weight, None, hist, n)
    }

    /// Record each token's conv input (rollback replay), then convolve.
    /// One token stays on [`convolve`] so decode does not enter the batched kernel.
    fn conv_batch_into(
        &mut self,
        il: usize,
        which0: usize,
        kind: ConvKind,
        curs: &[&[f32]],
        weight: &[f32],
        dyns: &[Option<&[f32]>],
        pool: &Pool,
        outs: &mut [Vec<f32>],
    ) {
        debug_assert_eq!(curs.len(), outs.len());
        // Decode is one token: the original convolve, no pool barrier.
        if curs.len() == 1 {
            let dy = dyns.first().copied().unwrap_or(None);
            outs[0] = match kind {
                ConvKind::K => self.conv_k(il, which0, curs[0], weight, dy),
                ConvKind::V => self.conv_v(il, which0, curs[0], weight, dy),
                ConvKind::Attn => self.conv_attn(il, which0, curs[0], weight),
                ConvKind::Ffn => self.conv_ffn(il, which0, curs[0], weight),
            };
            return;
        }
        for (i, cur) in curs.iter().enumerate() {
            let Some(slot) = self.slot_in(which0 + i, il) else { continue };
            match kind {
                ConvKind::K => slot.k = cur.to_vec(),
                ConvKind::V => slot.v = cur.to_vec(),
                ConvKind::Attn => slot.attn = cur.to_vec(),
                ConvKind::Ffn => slot.ffn = cur.to_vec(),
            }
        }
        let n = self.n_conv;
        let hist = match kind {
            ConvKind::K => &mut self.layers[il].conv_k,
            ConvKind::V => &mut self.layers[il].conv_v,
            ConvKind::Attn => &mut self.layers[il].conv_attn,
            ConvKind::Ffn => &mut self.layers[il].conv_ffn,
        };
        convolve_batch(curs, weight, dyns, hist, n, pool, outs);
    }

    pub(crate) fn conv_k_batch(
        &mut self,
        il: usize,
        which0: usize,
        curs: &[&[f32]],
        weight: &[f32],
        dyns: &[Option<&[f32]>],
        pool: &Pool,
        outs: &mut [Vec<f32>],
    ) {
        self.conv_batch_into(il, which0, ConvKind::K, curs, weight, dyns, pool, outs);
    }

    pub(crate) fn conv_v_batch(
        &mut self,
        il: usize,
        which0: usize,
        curs: &[&[f32]],
        weight: &[f32],
        dyns: &[Option<&[f32]>],
        pool: &Pool,
        outs: &mut [Vec<f32>],
    ) {
        self.conv_batch_into(il, which0, ConvKind::V, curs, weight, dyns, pool, outs);
    }

    pub(crate) fn conv_attn_batch(
        &mut self,
        il: usize,
        which0: usize,
        curs: &[&[f32]],
        weight: &[f32],
        pool: &Pool,
        outs: &mut [Vec<f32>],
    ) {
        self.conv_batch_into(il, which0, ConvKind::Attn, curs, weight, &[], pool, outs);
    }

    pub(crate) fn conv_ffn_batch(
        &mut self,
        il: usize,
        which0: usize,
        curs: &[&[f32]],
        weight: &[f32],
        pool: &Pool,
        outs: &mut [Vec<f32>],
    ) {
        self.conv_batch_into(il, which0, ConvKind::Ffn, curs, weight, &[], pool, outs);
    }

    pub(crate) fn write_kv(&mut self, il: usize, pos: usize, k: &[f32], v: &[f32]) {
        let kvc = k.len();
        let ring = self.layers[il].ring;
        let cap = self.layers[il].cap;
        let slot = if ring { pos % cap } else { pos };
        assert!(slot < cap, "context overflow: pos {pos} >= {cap}");
        if ring {
            let off = slot * kvc;
            let old_k = self.layers[il].k[off..off + kvc].to_vec();
            let old_v = self.layers[il].v[off..off + kvc].to_vec();
            if let Some(ls) = &mut self.last_step {
                ls.swa.push(SwaUndo { il, slot, pos, k: old_k.clone(), v: old_v.clone() });
            }
            if let Some(ck) = self.checkpoints.last_mut() {
                ck.journal.note(il, slot, pos, &old_k, &old_v);
            }
        } else if pos >= self.kv_hw {
            self.kv_hw = pos + 1;
        }
        let st = &mut self.layers[il];
        let off = slot * kvc;
        for i in 0..kvc {
            st.k[off + i] = half::f16::from_f32(k[i]).to_bits();
            st.v[off + i] = half::f16::from_f32(v[i]).to_bits();
        }
    }

    pub(crate) fn cache(&self, il: usize) -> CacheView<'_> {
        let st = &self.layers[il];
        CacheView { k: &st.k, v: &st.v, ring: st.ring, cap: st.cap }
    }

    /// Checkpoint at the current position. `keep` (w24, `--ckpt-keep`; 0 = unlimited) caps the
    /// list at the oldest checkpoint plus the newest `keep`: past that, the second oldest is
    /// dropped and its journal merged into the oldest's (first write wins, see
    /// [`Journal::absorb`]). Rolling back to any checkpoint that remains gives exactly the state
    /// it gave before the merge. Every rank applies the same ops with the same `keep`, so the
    /// lists stay identical and rank 0's rollback targets exist everywhere.
    fn checkpoint(&mut self, keep: usize) {
        let tail = self.tail_cands.clone();
        if self.checkpoints.last().is_some_and(|c| c.pos == self.pos) {
            let snap = self.snap();
            let ck = self.checkpoints.last_mut().unwrap();
            ck.convs = snap;
            ck.tail = tail;
            return;
        }
        self.checkpoints.push(Ckpt {
            pos: self.pos,
            convs: self.snap(),
            journal: Journal::new(self.layers.len()),
            tail,
        });
        if keep > 0 && self.checkpoints.len() > keep + 1 {
            let dropped = self.checkpoints.remove(1);
            self.checkpoints[0].journal.absorb(dropped.journal);
        }
    }

    /// Positions of the checkpoints, oldest first.
    pub(crate) fn checkpoint_positions(&self) -> Vec<usize> {
        self.checkpoints.iter().map(|c| c.pos).collect()
    }

    /// First position of the last step (its rollback log reaches back to here), if any.
    pub(crate) fn last_step_start(&self) -> Option<usize> {
        self.last_step.as_ref().map(|ls| ls.start)
    }

    /// Bytes this sequence holds (w24 accounting; features and the drafter cache are added by
    /// the session). Counted from capacities, so it tracks the allocations, not the payload.
    fn mem(&self) -> SeqMem {
        let mut m = SeqMem::default();
        for l in &self.layers {
            let conv = f32_bytes(&l.conv_k) + f32_bytes(&l.conv_v) + f32_bytes(&l.conv_attn) + f32_bytes(&l.conv_ffn);
            if l.ring {
                m.ring += l.k.capacity() * 2 + l.v.capacity() * 2 + conv;
            } else {
                let kvc = if l.cap == 0 { 0 } else { l.k.len() / l.cap };
                m.kv += self.kv_hw.min(l.cap) * kvc * 2 * 2;
                m.ring += conv;
            }
        }
        m.ring += self.layers.capacity() * std::mem::size_of::<LayerState>() + self.tokens.capacity() * 4;
        m.ckpt += self.checkpoints.capacity() * std::mem::size_of::<Ckpt>();
        for c in &self.checkpoints {
            m.journal += c.journal.bytes();
            m.ckpt += snap_bytes(&c.convs) + c.tail.as_ref().map_or(0, |t| t.capacity() * 8);
        }
        if let Some(ls) = &self.last_step {
            m.step += snap_bytes(&ls.conv0) + ls.toks.capacity() * std::mem::size_of::<TokConv>();
            for t in &ls.toks {
                m.step += t.layers.capacity() * std::mem::size_of::<ConvIn>();
                for c in &t.layers {
                    m.step += f32_bytes(&c.k) + f32_bytes(&c.v) + f32_bytes(&c.attn) + f32_bytes(&c.ffn);
                }
            }
            m.step += ls.swa.iter().map(|u| u.k.capacity() * 2 + u.v.capacity() * 2).sum::<usize>() + ls.swa.capacity() * std::mem::size_of::<SwaUndo>();
        }
        m.step += self.tail_cands.as_ref().map_or(0, |t| t.capacity() * 8);
        m
    }

    fn rollback(&mut self, pos: usize) -> Result<()> {
        if pos > self.pos {
            bail!("rollback {pos} past current {}", self.pos);
        }
        if pos == self.pos {
            return Ok(());
        }
        if self.last_step.as_ref().is_some_and(|ls| pos >= ls.start) {
            return self.rollback_within(pos);
        }
        if let Some(idx) = self.checkpoints.iter().rposition(|c| c.pos == pos) {
            self.rollback_ckpt(idx);
            return Ok(());
        }
        bail!("rollback target {pos} is not inside the last step and not a checkpoint");
    }

    /// Whether [`Seq::rollback`] to `pos` would succeed (w32: admission checks an exact prompt
    /// hit's refeed target before offering it). Mirrors its checks and changes nothing.
    fn can_rollback(&self, pos: usize) -> bool {
        if pos >= self.pos {
            return pos == self.pos;
        }
        if let Some(ls) = self.last_step.as_ref().filter(|ls| pos >= ls.start) {
            let nkeep = pos - ls.start;
            let from = nkeep.saturating_sub(self.n_conv.saturating_sub(1));
            return nkeep == 0 || (from >= ls.tok0 && nkeep <= ls.tok0 + ls.toks.len());
        }
        self.checkpoints.iter().any(|c| c.pos == pos)
    }

    /// Roll back to `pos` inside the last step. The conv history at `pos` is conv0 advanced by
    /// the inputs of the step's tokens before `pos`; once `n_conv - 1` of them are replayed,
    /// nothing of conv0 is left ([`advance_hist`] shifts and copies), so the replay starts at
    /// the `n_conv - 1`-th token before `pos`: the same bits as replaying from the step start,
    /// and all a lean log keeps (w27). A target whose inputs the log does not hold is an error,
    /// returned before anything changes.
    fn rollback_within(&mut self, pos: usize) -> Result<()> {
        let ls = self.last_step.as_ref().unwrap();
        let start = ls.start;
        let nkeep = pos - start;
        let from = nkeep.saturating_sub(self.n_conv.saturating_sub(1));
        let logged = ls.tok0 + ls.toks.len();
        if nkeep > 0 && (from < ls.tok0 || nkeep > logged) {
            bail!("rollback to {pos}: the last step's lean log keeps the conv inputs of positions {}..{} only (step from {start})", start + ls.tok0, start + logged);
        }
        let undos: Vec<SwaUndo> = ls.swa.iter().filter(|u| u.pos >= pos).cloned().collect();
        let conv0 = ls.conv0.clone();
        let kept: Vec<Vec<ConvIn>> = (from..nkeep).map(|i| ls.toks[i - ls.tok0].layers.clone()).collect();
        for u in undos.into_iter().rev() {
            let off = u.slot * u.k.len();
            self.layers[u.il].k[off..off + u.k.len()].copy_from_slice(&u.k);
            self.layers[u.il].v[off..off + u.v.len()].copy_from_slice(&u.v);
        }
        let n_conv = self.n_conv;
        for (il, snap) in conv0.into_iter().enumerate() {
            self.layers[il].conv_k = snap.k;
            self.layers[il].conv_v = snap.v;
            self.layers[il].conv_attn = snap.attn;
            self.layers[il].conv_ffn = snap.ffn;
            for tin in &kept {
                advance_hist(&mut self.layers[il].conv_k, &tin[il].k, n_conv);
                advance_hist(&mut self.layers[il].conv_v, &tin[il].v, n_conv);
                advance_hist(&mut self.layers[il].conv_attn, &tin[il].attn, n_conv);
                advance_hist(&mut self.layers[il].conv_ffn, &tin[il].ffn, n_conv);
            }
        }
        if nkeep == 0 {
            self.last_step = None;
        } else if let Some(ls) = &mut self.last_step {
            ls.toks.truncate(nkeep - ls.tok0);
            ls.swa.retain(|u| u.pos < pos);
        }
        for ck in &mut self.checkpoints {
            ck.journal.drop_from(pos);
        }
        self.checkpoints.retain(|c| c.pos <= pos);
        let old = self.pos;
        self.pos = pos;
        self.tokens.truncate(pos);
        // A checkpoint at `pos` keeps the logits there (w32): the step that started at a
        // checkpoint rolls back to it here rather than through [`Seq::rollback_ckpt`], and the
        // state is the same either way, so the stored logits come back as they do there. An
        // exact prompt hit after a one-step reply then samples them instead of refeeding.
        self.tail_cands = self.checkpoints.iter().rfind(|c| c.pos == pos).and_then(|c| c.tail.clone());
        // Full-attention KV is addressed by position and is not in the SWA journal.
        // Drop the rejected suffix so the cache matches a run that never fed it.
        self.zero_full_kv(pos, old);
        Ok(())
    }

    fn rollback_ckpt(&mut self, idx: usize) {
        let pos = self.checkpoints[idx].pos;
        // Newest to oldest: the oldest journal holding a slot writes last, so each slot ends
        // with its image from the first overwrite after checkpoint `idx`.
        for i in (idx..self.checkpoints.len()).rev() {
            self.checkpoints[i].journal.restore(&mut self.layers);
        }
        let convs = self.checkpoints[idx].convs.clone();
        let tail = self.checkpoints[idx].tail.clone();
        let old = self.pos;
        self.restore_conv(&convs);
        self.pos = pos;
        self.tokens.truncate(pos);
        self.checkpoints.truncate(idx + 1);
        self.checkpoints[idx].journal.clear();
        self.last_step = None;
        self.tail_cands = tail;
        self.zero_full_kv(pos, old);
    }

    /// A new sequence holding exactly this one's state at checkpoint `idx` (w26 fork). This
    /// sequence is not changed. Full-attention K/V `[0, P)` is copied into a zeroed cache (the
    /// rest stays zero, as in a sequence that only ever fed P tokens); the SWA rings are copied
    /// and then the journals of checkpoints `idx..` are written back into the copy, newest to
    /// oldest, which leaves every ring slot with its image at P (exactly what a rollback to
    /// `idx` writes into this sequence's own rings); the conv histories and stored logits are
    /// the checkpoint's. The copy holds one checkpoint, at P, with an empty journal: the state
    /// of a sequence that prefilled those P tokens and checkpointed there (older checkpoints
    /// would only serve rollbacks below P, which nothing asks of the copy).
    fn fork_at(&self, idx: usize) -> Seq {
        let ck = &self.checkpoints[idx];
        self.fork_state(ck.pos, &ck.convs, Some(idx), ck.tail.clone())
    }

    /// w27: a new sequence holding exactly this one's state at its current end (a live prefill
    /// that just ended a chunk where another request's prompt leaves it). The rings and conv
    /// histories are the live ones, so no journal is restored. The same state as checkpointing
    /// here, forking that checkpoint and dropping it again, without touching this sequence's
    /// checkpoint list (cap, journals, the drafter's checkpoint windows).
    fn fork_live(&self) -> Seq {
        self.fork_state(self.pos, &self.snap(), None, self.tail_cands.clone())
    }

    /// The forked sequence at `p` (see [`Seq::fork_at`]): conv histories `convs`, the rings
    /// rolled back by the journals of checkpoints `restore..` (None: the rings as they are).
    fn fork_state(&self, p: usize, convs: &[ConvSnap], restore: Option<usize>, tail: Option<Vec<(f32, u32)>>) -> Seq {
        let mut layers: Vec<LayerState> = self
            .layers
            .iter()
            .zip(convs)
            .map(|(l, c)| {
                let (k, v) = if l.ring {
                    (l.k.clone(), l.v.clone())
                } else {
                    let kvc = if l.cap == 0 { 0 } else { l.k.len() / l.cap };
                    let n = p.min(l.cap) * kvc;
                    // Zeroed allocation (pages past P are never touched, as in `Seq::new`).
                    let mut k = vec![0u16; l.k.len()];
                    let mut v = vec![0u16; l.v.len()];
                    k[..n].copy_from_slice(&l.k[..n]);
                    v[..n].copy_from_slice(&l.v[..n]);
                    (k, v)
                };
                LayerState { k, v, cap: l.cap, ring: l.ring, conv_k: c.k.clone(), conv_v: c.v.clone(), conv_attn: c.attn.clone(), conv_ffn: c.ffn.clone() }
            })
            .collect();
        if let Some(idx) = restore {
            for i in (idx..self.checkpoints.len()).rev() {
                self.checkpoints[i].journal.restore(&mut layers);
            }
        }
        Seq {
            layers,
            pos: p,
            tokens: self.tokens[..p].to_vec(),
            n_conv: self.n_conv,
            checkpoints: vec![Ckpt { pos: p, convs: convs.to_vec(), journal: Journal::new(self.layers.len()), tail: tail.clone() }],
            last_step: None,
            tail_cands: tail,
            live: false,
            last_used: 0,
            spec: SeqSpec::default(),
            kv_hw: p,
            lean_next: false,
        }
    }

    /// Bytes of one conv snapshot of this sequence ([`Seq::snap`] allocates exact lengths).
    fn snap_size(&self) -> usize {
        self.layers.len() * std::mem::size_of::<ConvSnap>() + self.layers.iter().map(|l| (l.conv_k.len() + l.conv_v.len() + l.conv_attn.len() + l.conv_ffn.len()) * 4).sum::<usize>()
    }

    /// Zero non-ring K/V in `[from, to)`. Ring slots are restored by the SWA journal.
    fn zero_full_kv(&mut self, from: usize, to: usize) {
        if from >= to {
            return;
        }
        for layer in &mut self.layers {
            if layer.ring || layer.cap == 0 {
                continue;
            }
            let kvc = layer.k.len() / layer.cap;
            let end = to.min(layer.cap);
            for p in from..end {
                let off = p * kvc;
                layer.k[off..off + kvc].fill(0);
                layer.v[off..off + kvc].fill(0);
            }
        }
    }

    pub(crate) fn push_tokens(&mut self, toks: &[u32]) {
        self.tokens.extend_from_slice(toks);
        self.pos += toks.len();
        debug_assert_eq!(self.pos, self.tokens.len());
    }

    pub(crate) fn set_tail(&mut self, cands: Vec<(f32, u32)>) {
        self.tail_cands = Some(cands);
    }
}

/// Engine scratch plus the slot table. `pool` / `acts` / `prof` / `dump` stay on this struct
/// because `moe_batch` borrows them by those names.
pub struct Session {
    pub(crate) slots: Vec<Option<Seq>>,
    pub max_ctx: usize,
    pub max_seqs: usize,
    /// Memory budget of the slot table in MiB (w24: everything [`SeqMem`] counts: K/V, rings,
    /// checkpoints and their journals, rollback logs, drafter features and the drafter cache).
    pub kv_budget_mb: usize,
    /// The budget in bytes instead of `kv_budget_mb` (tests on models whose slots are a few KB).
    pub kv_budget_bytes: Option<usize>,
    pub token_budget: usize,
    clock: u64,
    pub(crate) xa: Xq,
    pub dump: bool,
    pub pool: Pool,
    pub(crate) acts: Vec<Xq>,
    pub prof: [u64; PHASES.len()],
    pub threads_decode: usize,
    pub threads_batch: usize,
    /// Single-token argmax head. Off unless the caller is actually greedy: a one-candidate
    /// return collapses temperature sampling, and an empty logit row breaks `--top` / QUILL_FP.
    pub greedy_head: bool,
    /// Target-layer inputs for the drafter. Empty and off until a drafter enables it.
    pub feat: crate::model::FeatureStore,
    /// Step time in milliseconds for k = 1..=5 tokens. Index 0 is unused. A zero at k
    /// means that step size was not measured, so the gamma policy will not pick it.
    /// Rank 0 fills this from `--spec-tk`. Workers do not choose gamma.
    pub spec_tk: [f64; 6],
    /// All-reject bonus: an extra solo forward. Default off. Rank 0 decides; the spec
    /// loop broadcasts the bit so a worker never reads it from its own argv.
    pub spec_solo_bonus: bool,
    /// `--spec-record`: `generate` runs the recorder instead of the spec loop (rank 0's bit is
    /// broadcast in the generate header).
    pub spec_record: bool,
    /// Gamma policy on rank 0 (`--spec-policy`): see `spec::SpecPolicy`. Workers never read it.
    pub spec_policy: u32,
    /// Copy-extension options on rank 0 (`--spec-copy-*`). Workers never read them: each step
    /// carries rank 0's decision.
    pub spec_copy: super::spec::CopyOpts,
    /// `--spec-record-future IDS` (rank 0): a plain output of the same prompt; the recorder's
    /// timed verify feeds these tokens (k up to 16). Broadcast inside the recorder.
    pub spec_record_future: Vec<u32>,
    /// `--spec-sample on|off` (rank 0, w18): sampled requests speculate too. Workers never read
    /// it: each step's ops carry rank 0's choice.
    pub spec_sample: bool,
    /// `--draft-sample on|off` (rank 0, w19): a sampled sequence's drafter proposes by sampling
    /// with the request's draws (the op carries a [`DraftDraw`]) instead of its argmax. Workers
    /// never read it: the op's draw is rank 0's choice.
    pub draft_sample: bool,
    /// `--draft-cut P` (rank 0, w19): a sampled draw's confidence cut (see [`DraftDraw::cut`]);
    /// None: [`draft_cut_default`] of the request's temperature. Copy steps always send 0.
    pub draft_cut: Option<f32>,
    /// Per verify position of the coming step (the head's order: verify entries by ascending
    /// slot, each entry's tokens in feed order): true where the sequence samples. Set on every
    /// rank from the step's ops before the forward and consumed by the verify head, which then
    /// gathers the plain step's candidate row at those positions into `verify_cands`. Empty: the
    /// greedy verify head exactly as before.
    pub(crate) verify_sample: Vec<bool>,
    /// The verify head's candidate rows for the `verify_sample` positions, in that order.
    pub(crate) verify_cands: Vec<Vec<(f32, u32)>>,
    pub phases: SpecPhases,
    /// Set around a verify forward so the layer loop can split fwd / head / feature time.
    pub(crate) spec_time: bool,
    pub(crate) spec_fwd_ns: u64,
    pub(crate) spec_head_ns: u64,
    pub(crate) spec_feat_ns: u64,
    pub(crate) prep: Prep,
    /// `--ckpt-keep` (w24): checkpoints a sequence keeps besides its oldest (0 = all). Rank 0
    /// broadcasts it with the cache shape, so every rank merges the same checkpoints.
    pub ckpt_keep: usize,
    /// Drop drafter features no later draft can read (w24). Off keeps every row, as main did
    /// (A/B tests). Rank-local and deterministic: every rank prunes the same rows.
    pub feat_prune: bool,
    /// Rank 0: the drafter's per-slot bytes ([`crate::model::Drafter::mem_bytes`]), refreshed by
    /// the server after each step and cleared when a slot is reset or freed.
    drafter_bytes: Vec<usize>,
    /// Most tokens one step feeds a sequence (the server's prefill chunk): admission reserves
    /// that step's rollback log for a new request.
    pub step_cap: usize,
    /// Per-position bytes a new request grows by in full K/V (a feature row is added when the
    /// store captures, see `need_bytes`).
    pos_bytes: usize,
    /// Width of one feature vector (the model's hidden size).
    feat_width: usize,
    /// Rollback-log bytes per token of a step (conv inputs of every layer + SWA images).
    step_tok_bytes: usize,
    /// The SWA-image part of `step_tok_bytes` (all a lean log keeps per token, w27).
    step_swa_bytes: usize,
    /// One conv snapshot (a step log's conv0, a checkpoint's histories).
    snap0_bytes: usize,
    /// Conv inputs of one token (every layer) and the tokens a lean log keeps them for.
    conv_tok_bytes: usize,
    lean_toks: usize,
    /// Bytes of a freshly allocated sequence (SWA rings, conv histories).
    slot0_bytes: usize,
    /// w26, rank 0 only (`--prefix-share`): admission may fork a new slot from another slot's
    /// checkpoint, and the server checkpoints the end of a prompt's system + tools block. Off:
    /// main's admission (cached end or a rollback of an idle slot). Workers only apply ops.
    pub prefix_share: bool,
    /// Smallest prefix a fork or a boundary checkpoint is made for ([`SHARE_MIN_DEFAULT`]).
    pub share_min: usize,
    /// The last fork applied on this rank: (wall ns, bytes the new slot holds). Logging.
    pub last_fork: (u64, usize),
    /// w27: server prefill chunks keep a lean rollback log ([`Seq::begin_step`]). Every rank
    /// arms it from the same broadcast entries ([`crate::model::execute_step`]), so the logs
    /// match everywhere. Off: every step keeps the full log (main's behaviour).
    pub lean_step_log: bool,
    /// w27, rank 0 only (`--share-wait`): a new request whose prompt shares at least this many
    /// more tokens with a live prefill (not yet past them) than with any cached prefix waits
    /// for that prefill to reach the shared point and forks it there (0: never wait).
    pub share_wait: usize,
}

/// Default `--share-wait` (w27). Waiting costs the source one extra chunk boundary (~0.1 s on
/// the Pi: a step's fixed part) and a fork (17-72 ms); each shared token saves ~36 ms of
/// prefill. At 64 tokens the saving (~2.3 s) is ten times the cost, and it equals `share_min`,
/// below which a fork is not made at all (see the w27 report for the measured cases).
pub const SHARE_WAIT_DEFAULT: usize = 64;

/// Per-position and per-step growth of a sequence on this rank, and a new sequence's size (w24
/// admission estimate). The full K/V rows and conv-log sizes follow `Seq::new` and the forward.
struct Growth {
    pos: usize,
    step_tok: usize,
    step_swa: usize,
    conv_tok: usize,
    hist: usize,
    snap: usize,
    slot0: usize,
}

fn growth_sizes(w: &Weights, max_ctx: usize) -> Growth {
    let c = &w.cfg;
    let (_, kvl) = w.heads_local();
    let kvc = kvl * c.head_dim;
    let per = kvc * 2 * 2;
    let hist = c.n_conv.saturating_sub(1);
    let n_full = c.swa.iter().filter(|&&r| !r).count();
    let n_swa = c.n_layer - n_full;
    let conv_tok = c.n_layer * (2 * kvc + 2 * c.n_embd) * 4;
    let step_swa = n_swa * (per + std::mem::size_of::<SwaUndo>());
    let ring = n_swa * c.n_swa.min(max_ctx) * per;
    let conv = c.n_layer * hist * (2 * kvc + 2 * c.n_embd) * 4;
    Growth { pos: n_full * per, step_tok: conv_tok + step_swa, step_swa, conv_tok, hist, snap: conv + c.n_layer * std::mem::size_of::<ConvSnap>(), slot0: ring + conv }
}

impl Session {
    pub fn new(w: &Weights, max_ctx: usize, pool: Pool) -> Session {
        let max_ctx = max_ctx.max(1);
        let threads_decode = pool.threads().min(2);
        let threads_batch = pool.threads().min(3);
        let g = growth_sizes(w, max_ctx);
        Session {
            slots: vec![Some(Seq::new(w, max_ctx))],
            max_ctx,
            max_seqs: 8,
            kv_budget_mb: KV_BUDGET_MB_DEFAULT,
            kv_budget_bytes: None,
            token_budget: 64,
            clock: 0,
            xa: Xq::new(),
            dump: std::env::var("QUILL_DUMP").is_ok(),
            pool,
            acts: Vec::new(),
            prof: [0; PHASES.len()],
            threads_decode,
            threads_batch,
            greedy_head: false,
            feat: crate::model::FeatureStore::default(),
            spec_tk: [0.0; 6],
            spec_solo_bonus: false,
            spec_record: false,
            spec_policy: 0,
            spec_copy: super::spec::CopyOpts::DEFAULT,
            spec_record_future: Vec::new(),
            spec_sample: true,
            draft_sample: true,
            draft_cut: None,
            verify_sample: Vec::new(),
            verify_cands: Vec::new(),
            phases: SpecPhases::default(),
            spec_time: false,
            spec_fwd_ns: 0,
            spec_head_ns: 0,
            spec_feat_ns: 0,
            prep: Prep::new(),
            ckpt_keep: CKPT_KEEP_DEFAULT,
            feat_prune: true,
            drafter_bytes: Vec::new(),
            step_cap: 256,
            feat_width: w.cfg.n_embd,
            pos_bytes: g.pos,
            step_tok_bytes: g.step_tok,
            step_swa_bytes: g.step_swa,
            snap0_bytes: g.snap,
            conv_tok_bytes: g.conv_tok,
            lean_toks: g.hist,
            slot0_bytes: g.slot0,
            prefix_share: true,
            share_min: SHARE_MIN_DEFAULT,
            last_fork: (0, 0),
            lean_step_log: true,
            share_wait: SHARE_WAIT_DEFAULT,
        }
    }

    /// KV capacity for a t(k) measurement that warms `ctx - 1` positions and then
    /// steps k = 1..=kmax from that same position. The extra 8 is slack past the
    /// last global-layer write (`pos == ctx + kmax - 2`).
    pub fn tk_cap(ctx: usize, kmax: usize) -> usize {
        ctx.saturating_add(kmax).saturating_add(8)
    }

    /// Legacy single-sequence reset of slot 0.
    pub fn reset(&mut self) {
        if let Some(seq) = self.slots.first_mut().and_then(|s| s.as_mut()) {
            seq.reset();
        }
        self.feat.reset_slot(0);
    }

    pub fn ensure_slot0(&mut self, w: &Weights) {
        if self.slots.is_empty() {
            self.slots.push(None);
        }
        if self.slots[0].is_none() {
            self.slots[0] = Some(Seq::new(w, self.max_ctx));
        }
    }

    pub fn alloc_slot(&mut self, w: &Weights) -> u32 {
        let slot = self.slots.iter().position(|s| s.is_none()).unwrap_or(self.slots.len()) as u32;
        self.apply_op(w, &StepOp::Alloc { slot }).expect("alloc");
        slot
    }

    pub fn free_slot(&mut self, slot: u32) {
        let i = slot as usize;
        if i < self.slots.len() {
            self.slots[i] = None;
        }
        self.feat.reset_slot(slot);
        self.set_drafter_bytes(slot, 0);
    }

    pub fn apply_op(&mut self, w: &Weights, op: &StepOp) -> Result<()> {
        match *op {
            StepOp::Alloc { slot } => {
                let i = slot as usize;
                if self.slots.len() <= i {
                    self.slots.resize_with(i + 1, || None);
                }
                if self.slots[i].is_none() {
                    self.slots[i] = Some(Seq::new(w, self.max_ctx));
                }
            }
            StepOp::Free { slot } => {
                self.free_slot(slot);
                self.feat.reset_slot(slot);
            }
            StepOp::Checkpoint { slot } => {
                let keep = self.ckpt_keep;
                self.seq_mut(slot).checkpoint(keep);
            }
            StepOp::Rollback { slot, pos } => {
                self.seq_mut(slot).rollback(pos as usize)?;
                // Seq keeps tokens `0..pos`. Drop feature positions `>= pos`.
                self.feat.rollback(slot, pos as usize);
            }
            StepOp::SpecDraft { .. } => {}
            StepOp::Fork { slot, src, pos } => {
                let t0 = std::time::Instant::now();
                if slot == src {
                    bail!("fork of slot {slot} onto itself");
                }
                let Some(from) = self.slots.get(src as usize).and_then(|s| s.as_ref()) else {
                    bail!("fork from empty slot {src}");
                };
                // A checkpoint at `pos` (w26), or the source's current end (w27: a live prefill
                // that stopped its chunk where the new request's prompt leaves it).
                let seq = match from.checkpoints.iter().rposition(|c| c.pos == pos as usize) {
                    Some(idx) => from.fork_at(idx),
                    None if from.pos == pos as usize && pos > 0 => from.fork_live(),
                    None => bail!("fork source slot {src} has no checkpoint at {pos} and is at {}", from.pos),
                };
                let i = slot as usize;
                if self.slots.len() <= i {
                    self.slots.resize_with(i + 1, || None);
                }
                // Any previous occupant goes (rank 0 forks only into an empty slot).
                self.slots[i] = Some(seq);
                self.feat.fork(slot, src, pos as usize);
                self.set_drafter_bytes(slot, 0);
                let bytes = self.slot_mem(slot).total();
                self.last_fork = (t0.elapsed().as_nanos() as u64, bytes);
            }
            StepOp::Reset { slot } => {
                let i = slot as usize;
                if i >= self.slots.len() || self.slots[i].is_none() {
                    bail!("reset of empty slot {slot}");
                }
                self.slots[i].as_mut().unwrap().reset();
                self.feat.reset_slot(slot);
                self.set_drafter_bytes(slot, 0);
            }
        }
        Ok(())
    }

    /// w27: the next step of `slot` keeps a lean rollback log ([`Seq::begin_step`]). Called on
    /// every rank for the same entries right before the forward.
    pub fn arm_lean_log(&mut self, slot: u32) {
        if let Some(seq) = self.slots.get_mut(slot as usize).and_then(|s| s.as_mut()) {
            seq.lean_next = true;
        }
    }

    /// Rank 0: the drafter now holds `bytes` for `slot` (see [`crate::model::Drafter::mem_bytes`]).
    pub fn set_drafter_bytes(&mut self, slot: u32, bytes: usize) {
        let i = slot as usize;
        if self.drafter_bytes.len() <= i {
            if bytes == 0 {
                return;
            }
            self.drafter_bytes.resize(i + 1, 0);
        }
        self.drafter_bytes[i] = bytes;
    }

    /// Bytes held for `slot` (w24): the sequence's own state, its drafter features and the
    /// drafter cache the server last reported. Zero for an empty slot.
    pub fn slot_mem(&self, slot: u32) -> SeqMem {
        let Some(seq) = self.slots.get(slot as usize).and_then(|s| s.as_ref()) else {
            return SeqMem::default();
        };
        let mut m = seq.mem();
        m.feat = self.feat.slot_bytes(slot);
        m.drafter = self.drafter_bytes.get(slot as usize).copied().unwrap_or(0);
        m
    }

    /// Bytes of every slot, summed by kind (the slot table itself counts as ring/fixed).
    pub fn mem(&self) -> SeqMem {
        let mut m = SeqMem::default();
        for i in 0..self.slots.len() {
            m.add(&self.slot_mem(i as u32));
        }
        m.ring += self.slots.capacity() * std::mem::size_of::<Option<Seq>>();
        m
    }

    /// What the budget counts: [`Session::mem`]'s total.
    pub fn counted_bytes(&self) -> usize {
        self.mem().total()
    }

    /// Drop `slot`'s drafter features that no later draft can read (w24, see
    /// [`crate::model::FeatureStore::prune`]). Kept: the anchor of the current end and of every
    /// rollback target inside the last step, the anchors of the remaining checkpoints, and all
    /// rows the drafter has not consumed yet. Every rank calls this at the same point with the
    /// same state, so their stores stay identical.
    pub fn prune_features(&mut self, slot: u32) {
        if !self.feat_prune || !self.feat.capture() {
            return;
        }
        let Some(seq) = self.slots.get(slot as usize).and_then(|s| s.as_ref()) else {
            return;
        };
        let mut keep_from = seq.pos.saturating_sub(1);
        if let Some(start) = seq.last_step_start() {
            keep_from = keep_from.min(start.saturating_sub(1));
        }
        let anchors: Vec<usize> = seq.checkpoint_positions().into_iter().filter(|&c| c > 0).map(|c| c - 1).collect();
        self.feat.prune(slot, keep_from, &anchors);
    }

    pub(crate) fn seq_mut(&mut self, slot: u32) -> &mut Seq {
        self.slots[slot as usize].as_mut().unwrap_or_else(|| panic!("empty slot {slot}"))
    }

    pub fn pos_of(&self, slot: u32) -> usize {
        self.slots.get(slot as usize).and_then(|s| s.as_ref()).map(|s| s.pos).unwrap_or(0)
    }

    /// Token ids already in the cache for `slot` (does not include a sampled token that
    /// has not been fed yet).
    pub fn tokens_of(&self, slot: u32) -> Vec<u32> {
        self.slots.get(slot as usize).and_then(|s| s.as_ref()).map(|s| s.tokens.clone()).unwrap_or_default()
    }

    pub fn seq_spec(&self, slot: u32) -> SeqSpec {
        self.slots.get(slot as usize).and_then(|s| s.as_ref()).map(|s| s.spec).unwrap_or_default()
    }

    /// `gamma` is the draft width that was requested. `observed` is how many draft tokens
    /// the drafter actually returned. `n_accept` is the matched prefix (model, not the
    /// length cap). Positions past the first miss are not trials.
    pub fn note_draft_split(&mut self, slot: u32, body_ms: f64, inject_ms: f64, inject_rows: u64) {
        self.seq_mut(slot).spec.book_draft_split(body_ms, inject_ms, inject_rows);
    }

    /// See [`SeqSpec::book`].
    pub fn note_acceptance(&mut self, slot: u32, gamma: usize, observed: usize, n_accept: usize, draft_ns: u64, verify_ns: u64) {
        self.seq_mut(slot).spec.book(gamma, observed, n_accept, draft_ns, verify_ns);
    }

    /// Rank 0: the request now on `slot` samples under `regime` ([`SeqSpec::enter_regime`]).
    pub fn spec_regime(&mut self, slot: u32, regime: u64) {
        if let Some(seq) = self.slots.get_mut(slot as usize).and_then(|s| s.as_mut()) {
            seq.spec.enter_regime(regime);
        }
    }

    /// See [`SeqSpec::book_plain`] (rank 0).
    pub fn note_plain(&mut self, slot: u32, ms: f64) {
        if let Some(seq) = self.slots.get_mut(slot as usize).and_then(|s| s.as_mut()) {
            seq.spec.book_plain(ms);
        }
    }

    /// See [`SeqSpec::book_copy`].
    pub fn note_copy(&mut self, slot: u32, copy: bool, full: bool, free: bool, ext: bool) {
        self.seq_mut(slot).spec.book_copy(copy, full, free, ext);
    }

    /// Accepted-per-position, gamma histogram, draft ms, verify ms. Empty when spec never ran.
    pub fn spec_report(&self) -> String {
        let mut acc_n = [0u64; SPEC_MAX_GAMMA];
        let mut acc_d = [0u64; SPEC_MAX_GAMMA];
        let mut hist = [0u64; SPEC_MAX_GAMMA + 1];
        let mut draft = 0u64;
        let mut verify = 0u64;
        let (mut free, mut ext) = (0u64, 0u64);
        for seq in self.slots.iter().flatten() {
            free += seq.spec.free_steps;
            ext += seq.spec.ext_steps;
            for i in 0..SPEC_MAX_GAMMA {
                acc_n[i] += seq.spec.accept_n[i];
                acc_d[i] += seq.spec.accept_d[i];
            }
            for i in 0..=SPEC_MAX_GAMMA {
                hist[i] += seq.spec.gamma_hist[i];
            }
            draft += seq.spec.draft_ns;
            verify += seq.spec.verify_ns;
        }
        let steps: u64 = hist.iter().sum();
        if steps == 0 {
            return String::new();
        }
        let drafted = hist[1..].iter().sum::<u64>().max(1);
        let rate = |i: usize| if acc_d[i] == 0 { 0.0 } else { acc_n[i] as f64 / acc_d[i] as f64 };
        let ph = &self.phases;
        let n = ph.steps.max(1) as f64;
        let ms = |ns: u64| ns as f64 / 1e6;
        let per = |ns: u64| ms(ns) / n;
        use std::fmt::Write;
        let mut acc = String::new();
        for i in 0..SPEC_MAX_GAMMA {
            let _ = write!(acc, "{}p{}={:.3} ({}/{})", if i > 0 { " " } else { "" }, i + 1, rate(i), acc_n[i], acc_d[i]);
        }
        let mut gh = String::new();
        for (g, n) in hist.iter().enumerate() {
            let _ = write!(gh, "{}{g}:{n}", if g > 0 { " " } else { "" });
        }
        format!(
            "spec accept {acc}\nspec gamma {gh} free={free} ext={ext}\nspec draft {:.2} ms/draft verify {:.2} ms/verify\nspec phase ms/step gamma={:.2} draft={:.2} fwd={:.2} head={:.2} rollback={:.2} accept={:.2} solo={:.2} book={:.2} (n={}) sum={:.2}\nspec phase total ms gamma={:.1} draft={:.1} fwd={:.1} head={:.1} rollback={:.1} accept={:.1} solo={:.1} book={:.1} feat={:.1} (feat is inside fwd)",
            draft as f64 / 1e6 / drafted as f64,
            verify as f64 / 1e6 / drafted as f64,
            per(ph.gamma_ns),
            per(ph.draft_ns),
            per(ph.fwd_ns),
            per(ph.head_ns),
            per(ph.rollback_ns),
            per(ph.accept_ns),
            per(ph.solo_ns),
            per(ph.book_ns),
            ph.steps,
            per(ph.gamma_ns + ph.draft_ns + ph.fwd_ns + ph.head_ns + ph.rollback_ns + ph.accept_ns + ph.solo_ns + ph.book_ns),
            ms(ph.gamma_ns),
            ms(ph.draft_ns),
            ms(ph.fwd_ns),
            ms(ph.head_ns),
            ms(ph.rollback_ns),
            ms(ph.accept_ns),
            ms(ph.solo_ns),
            ms(ph.book_ns),
            ms(ph.feat_ns),
        )
    }

    /// Bit fingerprint of the tokens, KV cache and conv histories. Rollback tests compare this
    /// to a run that never fed the rejected tokens. Ranks differ: each holds its own shard.
    pub fn state_fp(&self, slot: u32) -> u128 {
        let Some(seq) = self.slots.get(slot as usize).and_then(|s| s.as_ref()) else {
            return 0;
        };
        let mut h = 0xcbf2_9ce4_8422_2325_0000_0000_0000_0100u128;
        let mix = |h: &mut u128, x: u128| {
            *h ^= x;
            *h = h.wrapping_mul(0x0000_0000_0100_0000_0000_0000_0000_01b3);
        };
        mix(&mut h, seq.pos as u128);
        mix(&mut h, seq.tokens.len() as u128);
        for &t in &seq.tokens {
            mix(&mut h, t as u128);
        }
        for layer in &seq.layers {
            for &k in &layer.k {
                mix(&mut h, k as u128);
            }
            for &v in &layer.v {
                mix(&mut h, v as u128);
            }
            for x in layer.conv_k.iter().chain(&layer.conv_v).chain(&layer.conv_attn).chain(&layer.conv_ffn) {
                mix(&mut h, x.to_bits() as u128);
            }
        }
        h
    }

    pub fn tail(&self, slot: u32) -> Option<Vec<(f32, u32)>> {
        self.slots.get(slot as usize).and_then(|s| s.as_ref()).and_then(|s| s.tail_cands.clone())
    }

    pub fn mark_idle(&mut self, slot: u32) {
        self.clock += 1;
        let clock = self.clock;
        if let Some(seq) = self.slots.get_mut(slot as usize).and_then(|s| s.as_mut()) {
            seq.live = false;
            seq.last_used = clock;
        }
    }

    fn set_live(&mut self, slot: u32) {
        self.clock += 1;
        let clock = self.clock;
        if let Some(seq) = self.slots.get_mut(slot as usize).and_then(|s| s.as_mut()) {
            seq.live = true;
            seq.last_used = clock;
        }
    }

    fn occupied(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }

    fn budget_bytes(&self) -> usize {
        self.kv_budget_bytes.unwrap_or_else(|| self.kv_budget_mb.saturating_mul(1024 * 1024))
    }

    /// Checkpoint positions of `slot`, oldest first.
    pub fn checkpoints_of(&self, slot: u32) -> Vec<usize> {
        self.slots.get(slot as usize).and_then(|s| s.as_ref()).map(|s| s.checkpoint_positions()).unwrap_or_default()
    }

    /// Journal entries held by `slot`'s checkpoints (tests).
    #[cfg(test)]
    pub(crate) fn journal_entries(&self, slot: u32) -> usize {
        self.slots.get(slot as usize).and_then(|s| s.as_ref()).map_or(0, |s| s.checkpoints.iter().map(|c| c.journal.entries()).sum())
    }

    /// The best reuse of a cached prefix for `prompt` (largest reuse; at equal length the cached
    /// end, then a rollback, then a fork; then the lowest slot). Per slot:
    /// - an idle slot whose tokens the prompt extends: reuse its end (nothing is lost);
    /// - else the latest checkpoint at or below the common prefix. On an idle slot whose newest
    ///   checkpoint that is, roll back: the tail after it is the slot's last reply, which only a
    ///   follow-up of the same conversation shares, and that follow-up (reasoning dropped)
    ///   rolls back there anyway. Otherwise (a live slot, or an older checkpoint of an idle
    ///   slot, whose tail holds another conversation's later turns) fork (w26), keeping the
    ///   source's cache; an idle source falls back to the rollback when the budget cannot hold
    ///   the copy. With `prefix_share` off: main's choice (idle slots only, no fork).
    /// A fork needs at least `share_min` tokens. A checkpoint at the prompt's very end counts
    /// only with stored logits (an exact hit samples them; a shared-block checkpoint has none).
    /// Likewise a cached end equal to the whole prompt counts only when the exact hit can serve
    /// it: stored logits, or a reachable refeed of the prompt's last token (w32).
    fn best_prefix(&self, prompt: &[u32]) -> Option<(u32, usize, Reuse)> {
        let rank = |r: &Reuse| match r {
            Reuse::AtEnd => 0,
            Reuse::Rollback => 1,
            _ => 2,
        };
        let mut best: Option<(u32, usize, Reuse)> = None;
        for (i, slot) in self.slots.iter().enumerate() {
            let Some(seq) = slot else { continue };
            if seq.tokens.is_empty() || (seq.live && !self.prefix_share) {
                continue;
            }
            let lcp = seq.tokens.iter().zip(prompt.iter()).take_while(|(a, b)| a == b).count();
            // `lcp == tokens.len() > 0` before the refeed check, so `lcp - 1` is a position.
            let at_end = !seq.live && lcp == seq.tokens.len();
            let cand = if at_end && (lcp < prompt.len() || seq.tail_cands.is_some() || seq.can_rollback(lcp - 1)) {
                (seq.tokens.len(), Reuse::AtEnd)
            } else {
                // A checkpoint at the prompt's end serves it only with stored logits (the exact
                // hit samples them); a shared-block checkpoint has none (w26).
                let mut ci: Option<usize> = None;
                for (k, ck) in seq.checkpoints.iter().enumerate() {
                    let usable = ck.pos > 0 && ck.pos <= lcp && (ck.pos < prompt.len() || ck.tail.is_some());
                    if usable && ci.map_or(true, |c| ck.pos > seq.checkpoints[c].pos) {
                        ci = Some(k);
                    }
                }
                let Some(ci) = ci else { continue };
                let ck = &seq.checkpoints[ci];
                let newest = seq.checkpoints.iter().all(|c| c.pos <= ck.pos);
                let forkable = self.prefix_share && ck.pos >= self.share_min.max(1);
                if !seq.live && (newest || !forkable) {
                    (ck.pos, Reuse::Rollback)
                } else if forkable {
                    (ck.pos, Reuse::Fork { src: i as u32, live: seq.live })
                } else {
                    continue;
                }
            };
            let take = match &best {
                None => true,
                Some((bs, bp, bk)) => cand.0 > *bp || (cand.0 == *bp && (rank(&cand.1) < rank(bk) || (rank(&cand.1) == rank(bk) && (i as u32) < *bs))),
            };
            if take {
                best = Some((i as u32, cand.0, cand.1));
            }
        }
        best
    }

    /// Length of the cached prefix [`Session::admit`] would reuse for `prompt` now (0: none).
    pub fn best_reuse(&self, prompt: &[u32]) -> usize {
        self.best_prefix(prompt).map_or(0, |b| b.1)
    }

    /// w27: fork the live slot `src` at its current end `pos` (a prefill that stopped its chunk
    /// where `prompt` leaves its prompt) for `prompt`, when the copy fits the budget and the
    /// slot cap (see [`Session::admit_fork`]). None, with nothing applied, otherwise.
    pub fn admit_fork_live(&mut self, w: &Weights, prompt: &[u32], src: u32, pos: usize) -> Option<Admit> {
        let ok = self.slots.get(src as usize).and_then(|s| s.as_ref()).is_some_and(|s| s.pos == pos && s.live);
        if !ok || pos == 0 || pos >= prompt.len() || self.tokens_of(src)[..] != prompt[..pos] {
            return None;
        }
        self.admit_fork(w, prompt, src, pos, true)
    }

    /// Bytes a fork of `src` at checkpoint `pos` holds (w26 admission estimate): a new slot's
    /// rings and conv histories, full K/V and tokens for `pos` positions, the checkpoint's conv
    /// snapshot and stored logits, the feature rows the fork copies, and at most the source's
    /// drafter cache (the fork copies the part below `pos`).
    pub(crate) fn fork_bytes(&self, src: u32, pos: usize) -> usize {
        let Some(seq) = self.slots.get(src as usize).and_then(|s| s.as_ref()) else {
            return 0;
        };
        // A checkpoint's snapshot and logits, or (w27, a fork at the source's live end) a new
        // snapshot of its conv histories and its current logits.
        let snap = match seq.checkpoints.iter().find(|c| c.pos == pos) {
            Some(c) => snap_bytes(&c.convs) + c.tail.as_ref().map_or(0, |t| t.capacity() * 8),
            None => seq.snap_size() + seq.tail_cands.as_ref().map_or(0, |t| t.len() * 8),
        };
        let feat = if self.feat.capture() { self.feat.fork_rows(src, pos) * self.feat.row_bytes(self.feat_width) } else { 0 };
        let drafter = self.drafter_bytes.get(src as usize).copied().unwrap_or(0);
        // The sequence's own structs: layer states, one checkpoint and its empty journal.
        let fixed = seq.layers.len() * (std::mem::size_of::<LayerState>() + std::mem::size_of::<JLayer>()) + std::mem::size_of::<Ckpt>();
        self.slot0_bytes + pos * (self.pos_bytes + 4) + snap + feat + drafter + fixed
    }

    /// Bytes a request adds (w24 admission estimate): its new positions (full K/V and, with
    /// a drafter, one feature row each; the drafter's own cache is small next to those), the
    /// rollback log of one prefill step, and for a new slot its rings and conv histories.
    pub(crate) fn need_bytes(&self, new_tokens: usize, new_slot: bool) -> usize {
        let feat = if self.feat.capture() { self.feat.row_bytes(self.feat_width) } else { 0 };
        let n = new_tokens.min(self.step_cap.max(1));
        let step = if self.lean_step_log {
            // w27 lean prefill log: conv0, the conv inputs of `n_conv - 1` tokens, SWA images.
            self.snap0_bytes + n.min(self.lean_toks) * self.conv_tok_bytes + n * self.step_swa_bytes
        } else {
            n * self.step_tok_bytes
        };
        new_tokens * (self.pos_bytes + feat) + step + if new_slot { self.slot0_bytes } else { 0 }
    }

    /// Idle slots, least recently used first, with their bytes (never `keep`).
    fn idle_lru(&self, keep: Option<u32>) -> Vec<(u32, usize)> {
        let mut idle: Vec<(u64, u32)> = Vec::new();
        for (i, slot) in self.slots.iter().enumerate() {
            if let Some(seq) = slot {
                if !seq.live && Some(i as u32) != keep {
                    idle.push((seq.last_used, i as u32));
                }
            }
        }
        idle.sort();
        idle.into_iter().map(|(_, i)| (i, self.slot_mem(i).total())).collect()
    }

    fn any_live(&self) -> bool {
        self.slots.iter().flatten().any(|s| s.live)
    }

    /// Free `slots` on this rank and append the mirroring ops.
    fn free_ops(&mut self, slots: &[u32], ops: &mut Vec<StepOp>) {
        for &slot in slots {
            self.free_slot(slot);
            ops.push(StepOp::Free { slot });
        }
    }

    /// Pick a slot for `prompt`, apply the mirroring ops on this rank, and return them.
    ///
    /// w24: the budget covers everything [`Session::mem`] counts. A request that would push the
    /// total past it frees least recently used idle slots first (their prefix caches go); when
    /// even that is not enough while another sequence is live, it waits (None) for that one to
    /// finish. A request with no other live sequence always runs. A new request reuses the
    /// least recently used idle slot (a reset, which keeps its allocations) when the slot cap
    /// is reached or the budget is short. The plan is made before any op is applied, so a
    /// request that waits leaves the table untouched.
    pub fn admit(&mut self, w: &Weights, prompt: &[u32]) -> Option<Admit> {
        let budget = self.budget_bytes();
        let total = self.counted_bytes();
        if let Some((slot, pos, kind)) = self.best_prefix(prompt) {
            if let Reuse::Fork { src, live } = kind {
                if let Some(a) = self.admit_fork(w, prompt, src, pos, live) {
                    return Some(a);
                }
                if live {
                    // The copy does not fit while other sequences run: wait for one to finish
                    // (a fresh slot would need at least as much).
                    return None;
                }
                // Idle source: roll it back instead (its later turns go, the request runs now).
            }
            let at_end = kind == Reuse::AtEnd;
            let need = self.need_bytes(prompt.len().saturating_sub(pos), false);
            let mut evict = Vec::new();
            let mut t = total;
            for (i, b) in self.idle_lru(Some(slot)) {
                if t + need <= budget {
                    break;
                }
                evict.push(i);
                t -= b;
            }
            if t + need > budget && self.any_live() {
                return None;
            }
            let mut ops = Vec::new();
            if !at_end {
                let op = StepOp::Rollback { slot, pos: pos as u32 };
                self.apply_op(w, &op).ok()?;
                ops.push(op);
            }
            self.free_ops(&evict, &mut ops);
            self.set_live(slot);
            let reuse = self.pos_of(slot);
            return Some(Admit { slot, reuse, ops, kind: if at_end { Reuse::AtEnd } else { Reuse::Rollback } });
        }
        let need = self.need_bytes(prompt.len(), true);
        let room = self.occupied() < self.max_seqs;
        if room && total + need <= budget {
            let slot = self.slots.iter().position(|s| s.is_none()).unwrap_or(self.slots.len()) as u32;
            let op = StepOp::Alloc { slot };
            self.apply_op(w, &op).ok()?;
            self.set_live(slot);
            return Some(Admit { slot, reuse: 0, ops: vec![op], kind: Reuse::Fresh });
        }
        let idle = self.idle_lru(None);
        let Some(&(reuse, reuse_bytes)) = idle.first() else {
            if room && !self.any_live() {
                // Alone and over the budget: run anyway (nothing else can be freed).
                let slot = self.slots.iter().position(|s| s.is_none()).unwrap_or(self.slots.len()) as u32;
                let op = StepOp::Alloc { slot };
                self.apply_op(w, &op).ok()?;
                self.set_live(slot);
                return Some(Admit { slot, reuse: 0, ops: vec![op], kind: Reuse::Fresh });
            }
            return None;
        };
        // Reuse the LRU idle slot: a reset keeps its rings and resident K/V pages and drops
        // the rest; then free more idle slots while the request still does not fit.
        let kept = { let m = self.slot_mem(reuse); m.kv + m.ring };
        let need = need.saturating_sub(self.slot0_bytes);
        let mut t = total - (reuse_bytes - kept.min(reuse_bytes));
        let mut evict = Vec::new();
        for &(i, b) in &idle[1..] {
            if t + need <= budget {
                break;
            }
            evict.push(i);
            t -= b;
        }
        if t + need > budget && self.any_live() {
            return None;
        }
        let op = StepOp::Reset { slot: reuse };
        self.apply_op(w, &op).ok()?;
        let mut ops = vec![op];
        self.free_ops(&evict, &mut ops);
        self.set_live(reuse);
        Some(Admit { slot: reuse, reuse: 0, ops, kind: Reuse::Fresh })
    }

    /// w26: fork `src` at its checkpoint `pos` into an empty slot for `prompt`, when the copy
    /// fits the budget and the slot cap after freeing least recently used idle slots (never
    /// `src`). None (and nothing applied) otherwise. The fork op comes first in the list (it
    /// only reads `src`), then the frees, so every rank copies before it frees; the new slot
    /// is the first empty index before the frees.
    fn admit_fork(&mut self, w: &Weights, prompt: &[u32], src: u32, pos: usize, live: bool) -> Option<Admit> {
        let budget = self.budget_bytes();
        let need = self.fork_bytes(src, pos) + self.need_bytes(prompt.len().saturating_sub(pos), false);
        let mut t = self.counted_bytes();
        let mut occ = self.occupied();
        let mut evict = Vec::new();
        for (i, b) in self.idle_lru(Some(src)) {
            if t + need <= budget && occ < self.max_seqs {
                break;
            }
            evict.push(i);
            t -= b;
            occ -= 1;
        }
        if t + need > budget || occ >= self.max_seqs {
            return None;
        }
        let slot = self.slots.iter().position(|s| s.is_none()).unwrap_or(self.slots.len()) as u32;
        let op = StepOp::Fork { slot, src, pos: pos as u32 };
        self.apply_op(w, &op).ok()?;
        let mut ops = vec![op];
        self.free_ops(&evict, &mut ops);
        self.set_live(slot);
        Some(Admit { slot, reuse: pos, ops, kind: Reuse::Fork { src, live } })
    }

    /// Step boundary on rank 0 (w24): live sequences grow while they prefill and decode, so
    /// free least recently used idle slots until the counted bytes fit the budget again (all
    /// idle slots when the live ones alone exceed it). Returns the Free ops to broadcast; they
    /// are already applied on this rank.
    pub fn evict_for_budget(&mut self) -> Vec<StepOp> {
        let budget = self.budget_bytes();
        let mut t = self.counted_bytes();
        let mut evict = Vec::new();
        if t > budget {
            for (i, b) in self.idle_lru(None) {
                if t <= budget {
                    break;
                }
                evict.push(i);
                t -= b;
            }
        }
        let mut ops = Vec::new();
        self.free_ops(&evict, &mut ops);
        ops
    }

    /// Length of the slot table (some entries may be empty).
    pub fn n_slots(&self) -> usize {
        self.slots.len()
    }

    /// Tokens held by live sequences.
    pub fn live_tokens(&self) -> usize {
        self.slots.iter().flatten().filter(|s| s.live).map(|s| s.tokens.len()).sum()
    }

    /// (active sequences, prefix-cache slots, tokens held in those slots)
    pub fn stats(&self) -> (usize, usize, usize) {
        let mut active = 0;
        let mut cached = 0;
        let mut tokens = 0;
        for seq in self.slots.iter().flatten() {
            if seq.live {
                active += 1;
            } else {
                cached += 1;
                tokens += seq.tokens.len();
            }
        }
        (active, cached, tokens)
    }
}
