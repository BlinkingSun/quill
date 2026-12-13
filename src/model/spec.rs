//! Speculative decode: draft, one verify step, accept the matching prefix, roll back the rest.
//!
//! Greedy only. A verify step feeds `[last, d1, ..., dγ]` and reads the target argmax after
//! every token. Draft i is accepted when that argmax equals it. The bonus token is the argmax
//! at the first miss (or after the last draft). KV, the SWA journal and conv state are rolled
//! back with [`StepOp::Rollback`] to the accepted prefix, so rejected tokens leave nothing behind.
//!
//! Gamma is chosen on rank 0 from the measured drafter call, the measured verify `t(k)` blended
//! with `spec_tk`, and the running per-position acceptance, then broadcast. Workers do not look
//! at their own flags: a per-process choice would change the batch shape and desynchronise the
//! collectives. The all-reject bonus is the verify step's position-0 argmax (mixed-batch == solo).
//!
//! Copy extension (w14; w16 brought it to the server and added the longer verify and free context
//! drafts): when the last [`COPY_MIN_MATCH`]+ tokens of the context occurred earlier, rank 0 plans a
//! copy step ([`plan_spec`]): a 7-token draft whose agreement with the tokens that followed that
//! earlier copy decides how many to verify ([`copy_cut`]); optionally, after full agreement, the
//! rest of that continuation too (up to [`SPEC_COPY_MAX_K`]); or, deep in a copy run, the
//! continuation itself with no drafter call. Rank 0 sends the continuation with the plan (one
//! broadcast in `generate`, inside the step's [`SpecCopy`] op on the server), and every rank cuts
//! its bit-identical drafts with [`copy_verify`]. Found offline with `quill policysim` over
//! `--spec-record` logs; see `policysim.rs`.
//! `--spec-solo-bonus` redoes that token as its own forward; rank 0 broadcasts the switch.
//!
//! Sampled sequences (w18, server path): coupled sampling, bit-identical to plain sampling for
//! the same seed. Plain sampling draws once per emitted token, in order, from the request's
//! RNG over the position's candidate row. A sampled verify returns that same row at every
//! position (the head gathers it, [`StepOp::SpecDraft`] `sample`), and rank 0 walks the columns
//! in order: `t_i = sample(row_i)` (one draw); `t_i == d_i` accepts and goes on, anything else is
//! the correction token and ends the step (no draws for later columns); after all drafts the
//! bonus column is drawn the same way. Emitted tokens and the RNG state are then exactly plain
//! sampling's, and a draft is accepted with its tempered, truncated target probability (as in
//! standard speculative sampling with a one-hot drafter). Rank 0 broadcasts the accepted count
//! and the last drawn token; every rank then cuts, rolls back and feeds the drafter from those
//! (rank-0 law: workers never sample).

use super::draft::Drafter;
use super::session::{BatchEntry, DraftDraw, Session, SpecCopy, StepDesc, StepOp, SPEC_MAX_GAMMA, SPEC_MAX_K};
use super::SeqSpec;
use super::{StepOut, Weights};
use crate::comm::Comm;
use crate::pool::Pool;
use anyhow::{bail, Context, Result};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Pseudo-counts so gamma can leave 0 before any draft has been scored.
/// Prior mean of 1/2, used only while a position has no trials.
const PRIOR_N: f64 = 1.0;
const PRIOR_D: f64 = 2.0;

/// Parse `t(1),t(2),...` milliseconds. Index 0 is unused. A 4-entry table is extended by one
/// marginal so gamma 4 (a 5-token verify) stays reachable; pass a 5th number to set t(5) directly.
pub fn parse_spec_tk(text: &str) -> [f64; 6] {
    let parts: Vec<&str> = text.split(',').map(|p| p.trim()).filter(|p| !p.is_empty()).collect();
    let mut t = [0.0; 6];
    for (i, p) in parts.iter().take(5).enumerate() {
        t[i + 1] = p.parse().unwrap_or(0.0);
    }
    if parts.len() == 4 && t[4] > 0.0 && t[3] > 0.0 {
        t[5] = t[4] + f64::max(t[4] - t[3], 0.0);
    }
    t
}

/// Prior samples mixed into a measured verify mean before the table lets go.
const VERIFY_PRIOR: f64 = 6.0;

/// `t(k)` from the table, pulled toward the measured mean as samples arrive.
/// A non-positive table entry with no samples is not a usable cost.
fn blend_verify(meas: f64, n: u64, tk: f64) -> f64 {
    if n == 0 {
        return tk;
    }
    if tk <= 0.0 {
        return meas / n as f64;
    }
    (meas + VERIFY_PRIOR * tk) / (n as f64 + VERIFY_PRIOR)
}

/// Smoothed acceptance at draft position `i`. Positions with no trials copy the deepest
/// measured rate so a high p1 (DSpark's block is one call) can reach gamma 2-4 before
/// those positions have their own counts. With no data anywhere, the mean is 1/2.
fn accept_rate(st: &SeqSpec, i: usize) -> f64 {
    let smooth = |j: usize| (st.accept_n[j] as f64 + PRIOR_N) / (st.accept_d[j] as f64 + PRIOR_D);
    if st.accept_d[i] > 0 {
        return smooth(i);
    }
    for j in (0..i).rev() {
        if st.accept_d[j] > 0 {
            return smooth(j);
        }
    }
    PRIOR_N / PRIOR_D
}

/// `--spec-policy`: which gamma policy rank 0 runs. The default is [`choose_gamma`].
pub const POLICY_DEFAULT: u32 = 0;
/// Main's policy before w14 ([`choose_gamma_main`]), kept for A/B runs and the simulator replay.
pub const POLICY_MAIN: u32 = 1;

pub fn parse_spec_policy(name: &str) -> Option<u32> {
    match name {
        "default" | "w14" => Some(POLICY_DEFAULT),
        "main" | "legacy" => Some(POLICY_MAIN),
        _ => None,
    }
}

pub fn choose_gamma_with(policy: u32, st: &SeqSpec, tk: &[f64; 6]) -> usize {
    match policy {
        POLICY_MAIN => choose_gamma_main(st, tk),
        _ => choose_gamma(st, tk),
    }
}

/// Plain steps in a row before the shipped policy probes gamma 2 again (main: 12). With w13's
/// faster plain step, main sat in plain decode for 36-84 steps of prompt 1 on the cluster. In
/// `quill policysim` (de3642c timings, 6 recordings, 20 timing seeds) cadences 2..12 are within
/// 0.4% of each other once the copy extension is on, and 2 was best (11.24 vs 11.21 tok/s mean);
/// it also bounds any plain stretch to 2 steps.
pub const PROBE_EVERY: u16 = 2;

/// The gamma policy (rank 0 decides; the spec loop broadcasts the choice). w14 kept main's
/// selection rule: in `quill policysim` no change to it beat main on held-out recordings
/// (raising the cap, per-state rates, a measured verify line, forgetting). It reads the
/// winsorized cost estimates, so a stalled step does not push it to plain decode, and re-probes
/// after [`PROBE_EVERY`] plain steps. `generate` adds the copy extension on top ([`copy_cut`]);
/// the server path uses this alone.
pub fn choose_gamma(st: &SeqSpec, tk: &[f64; 6]) -> usize {
    choose_gamma_probe(st, tk, 4, true, PROBE_EVERY)
}

/// Main's policy before w14: gamma in 0..=4 maximising expected output tokens per millisecond.
/// A gamma-g step feeds g+1 tokens. Its cost is the drafter's measured call time (flat in
/// gamma: DSpark drafts one block) plus verify `t(g+1)`, the measured k-token step blended
/// with `--spec-tk`. Expected new output tokens are `1 + sum_{k=1..g} prod_{i<k} a_i`.
/// After many plain steps, gamma 1 is probed once so acceptance can be re-learned.
/// Gamma 0 is one ordinary decode and pays no draft. A missing or non-positive verify
/// cost is not eligible. Ties keep the smaller gamma.
pub fn choose_gamma_main(st: &SeqSpec, tk: &[f64; 6]) -> usize {
    choose_gamma_capped(st, tk, 4, false)
}

/// `t(k)` for main's policy: the measured mean blended with the table; past the table's five
/// entries, the last table marginal extrapolates (so a cap above 4 has a price for every k).
/// `robust` reads the winsorized sums instead of the raw ones.
fn table_verify(st: &SeqSpec, tk: &[f64; 6], k: usize, robust: bool) -> f64 {
    let t = if k <= 5 {
        tk[k]
    } else if tk[5] > 0.0 && tk[4] > 0.0 {
        tk[5] + (k - 5) as f64 * (tk[5] - tk[4]).max(0.0)
    } else {
        0.0
    };
    let sum = if robust { st.verify_w[k] } else { st.verify_ms[k] };
    blend_verify(sum, st.verify_n[k], t)
}

/// Main's policy with the gamma cap as a parameter (`cap = 4, robust = false` is main exactly).
/// `robust` prices verify and context inject from the winsorized sums ([`SeqSpec::verify_w`]),
/// so one stalled step cannot make drafting look expensive for the rest of the sequence.
pub fn choose_gamma_capped(st: &SeqSpec, tk: &[f64; 6], cap: usize, robust: bool) -> usize {
    choose_gamma_probe(st, tk, cap, robust, 12)
}

/// Sampled sequences (w18): draft steps before the first plain-cost measurement is forced,
/// plain samples wanted before the policy stops forcing them, and after how many draft steps a
/// marginal choice (best rate under `PLAIN_MARGIN` x plain) re-measures plain.
pub const PLAIN_PROBE_AFTER: u16 = 8;
pub const PLAIN_MIN_SAMPLES: u64 = 2;
pub const PLAIN_REFRESH: u16 = 64;
pub const PLAIN_MARGIN: f64 = 1.3;
/// A sampled sequence drafts only when the best draft's expected rate is at least this many
/// times plain's. Under sampling, generative text sits at break-even (p1 ~0.6 on the cluster:
/// gamma 1 or 2 realised 7.9-8.6 tok/s against a plain 8.3-8.5), where the rate model's few
/// percent of optimism decided to draft and lost 1-4% in rounds 1-2; copy-heavy sampled requests
/// predict 1.4-1.7x and are unaffected.
pub const SAMPLED_MARGIN: f64 = 1.08;

/// [`choose_gamma_capped`] with the re-probe cadence as a parameter: after `probe_every` plain
/// steps in a row, gamma 2 is tried once so acceptance can be re-learned (main: 12).
///
/// Sampled sequences (rank 0, `SeqSpec::regime != 0`, w18) differ in three ways; greedy
/// sequences (regime 0, and every simulator replay) take exactly the rule above.
/// - Plain is priced from the sequence's measured plain step ([`SeqSpec::plain_ema`]) once
///   there is one. The `--spec-tk` t(1) is an old, shorter-context number (133.7 ms against a
///   measured 121 ms at ctx ~1000 on the cluster), and under sampling acceptance often sits near
///   break-even, where that error alone decides to draft at a loss.
/// - A plain step is forced after [`PLAIN_PROBE_AFTER`] draft steps until
///   [`PLAIN_MIN_SAMPLES`] plain costs exist, and after [`PLAIN_REFRESH`] draft steps when the
///   choice is marginal: a sequence that always drafts would otherwise never measure plain.
/// - The re-probe backs off ([`SeqSpec::probe_gap`]): at acceptance where drafting loses, a
///   gamma-2 probe every third step costs several percent.
/// - Drafting must beat plain by [`SAMPLED_MARGIN`].
pub fn choose_gamma_probe(st: &SeqSpec, tk: &[f64; 6], cap: usize, robust: bool, probe_every: u16) -> usize {
    if tk[1] <= 0.0 && st.verify_n[1] == 0 {
        return 0;
    }
    let sampled = st.regime != 0;
    let gap = if sampled { st.probe_gap.max(probe_every) } else { probe_every };
    if st.plain_streak >= gap && tk[3] > 0.0 {
        return 2;
    }
    const BODY_PRIOR_MS: f64 = 18.0;
    const BODY_PRIOR_N: f64 = 1.0;
    let body = if st.draft_body_n > 0 {
        (st.draft_body_ms + BODY_PRIOR_MS * BODY_PRIOR_N) / (st.draft_body_n as f64 + BODY_PRIOR_N)
    } else if st.draft_n > 0 {
        BODY_PRIOR_MS
    } else {
        0.0
    };
    let inj = if robust { st.inject_w } else { st.inject_ms };
    let inj_row = if st.inject_rows > 0 { inj / st.inject_rows as f64 } else { 0.0 };
    let est_rows = if st.plain_streak > 0 {
        st.plain_streak.min(16) as f64
    } else {
        0.0
    };
    let draft = body + inj_row * est_rows;
    let plain_cost = if sampled && st.plain_n > 0 { st.plain_ema } else { table_verify(st, tk, 1, robust) };
    if plain_cost <= 0.0 {
        return 0;
    }
    let mut best_g = 0usize;
    let mut best = 1.0 / plain_cost;
    for g in 1..=cap.min(SPEC_MAX_GAMMA) {
        let verify = table_verify(st, tk, g + 1, robust);
        if verify <= 0.0 {
            continue;
        }
        let cost = draft + verify;
        let mut expect = 0.0;
        let mut prefix = 1.0;
        for i in 0..g {
            prefix *= accept_rate(st, i);
            expect += prefix;
        }
        let score = (1.0 + expect) / cost;
        if score > best {
            best = score;
            best_g = g;
        }
    }
    if sampled && best_g > 0 && best < SAMPLED_MARGIN / plain_cost {
        return 0;
    }
    if sampled && best_g > 0 && st.spec_streak >= PLAIN_PROBE_AFTER {
        let marginal = st.spec_streak >= PLAIN_REFRESH && best < PLAIN_MARGIN / plain_cost;
        if st.plain_n < PLAIN_MIN_SAMPLES || marginal {
            return 0;
        }
    }
    best_g
}

/// Longest suffix of `ctx` (at most `max_n` tokens) that also occurs earlier in `ctx`, and up to
/// `k` tokens that followed its rightmost earlier occurrence. `(0, [])` when even the last token
/// never occurred before. Rank 0 only (the gamma policy's context signal); O(len * max_n).
pub fn context_lookup(ctx: &[u32], max_n: usize, k: usize) -> (usize, Vec<u32>) {
    let len = ctx.len();
    let mut best = (0usize, 0usize);
    // A match of the n-token suffix at i implies a match of the (n-1)-token suffix at i + 1, so
    // grow n while a match exists; the rightmost occurrence of each length is kept.
    for n in 1..=max_n.min(len.saturating_sub(1)) {
        let suf = &ctx[len - n..];
        let found = (0..len - n).rev().find(|&i| &ctx[i..i + n] == suf);
        match found {
            Some(i) => best = (n, i),
            None => break,
        }
    }
    if best.0 == 0 {
        return (0, Vec::new());
    }
    let from = best.1 + best.0;
    (best.0, ctx[from..(from + k).min(len)].to_vec())
}

/// Leading tokens of `drafts` equal to `cont`.
pub fn agreement(cont: &[u32], drafts: &[u32]) -> usize {
    cont.iter().zip(drafts).take_while(|(a, b)| a == b).count()
}

/// Longest suffix match of the last n tokens, n = 3, 2, 1, in this sequence. Returns the
/// tokens that followed the rightmost earlier copy, at most `gamma`. No match yields an empty draft.
pub fn ngram_propose(ctx: &[u32], gamma: usize, pool: Option<&Pool>) -> Vec<u32> {
    if gamma == 0 || ctx.is_empty() {
        return Vec::new();
    }
    let max_n = 3.min(ctx.len());
    for n in (1..=max_n).rev() {
        if let Some(at) = find_earlier(ctx, n, pool) {
            let from = at + n;
            if from >= ctx.len() {
                continue;
            }
            let take = gamma.min(ctx.len() - from);
            return ctx[from..from + take].to_vec();
        }
    }
    Vec::new()
}

fn find_earlier(ctx: &[u32], n: usize, pool: Option<&Pool>) -> Option<usize> {
    let last = ctx.len() - n;
    if last == 0 {
        return None;
    }
    let mut suf = [0u32; 3];
    suf[..n].copy_from_slice(&ctx[ctx.len() - n..]);
    let serial = || -> Option<usize> {
        for i in (0..last).rev() {
            if ctx[i..i + n] == suf[..n] {
                return Some(i);
            }
        }
        None
    };
    let Some(pool) = pool else {
        return serial();
    };
    let nth = pool.threads();
    if nth <= 1 || last < 1024 {
        return serial();
    }
    // Rightmost hit across bands. Stored as index+1 so 0 means "no hit"
    // (fetch_max against usize::MAX would never move).
    let best = AtomicUsize::new(0);
    pool.run(|t| {
        let (a, b) = Pool::range(last, nth, t, 1);
        let mut local = 0usize;
        for i in (a..b).rev() {
            if ctx[i..i + n] == suf[..n] {
                local = i + 1;
                break;
            }
        }
        if local != 0 {
            best.fetch_max(local, Ordering::Relaxed);
        }
    });
    let v = best.load(Ordering::Relaxed);
    if v == 0 {
        None
    } else {
        Some(v - 1)
    }
}

/// Prompt-lookup drafter. Stateless: the proposal is a pure function of the sequence history
/// plus `last` (sampled, not yet in the cache). No collectives, but every rank still calls it.
pub struct NgramDrafter;

impl NgramDrafter {
    pub fn new() -> NgramDrafter {
        NgramDrafter
    }
}

impl Default for NgramDrafter {
    fn default() -> Self {
        Self::new()
    }
}

impl Drafter for NgramDrafter {
    fn draft(&mut self, s: &mut Session, _comm: &mut dyn Comm, slot: u32, last: u32, gamma: usize) -> Vec<u32> {
        if gamma == 0 {
            return Vec::new();
        }
        let mut ctx = s.tokens_of(slot);
        if ctx.last().copied() != Some(last) {
            ctx.push(last);
        }
        ngram_propose(&ctx, gamma, Some(&s.pool))
    }

    fn accept(&mut self, _slot: u32, _n: usize, _next: u32) {}

    fn reset(&mut self, _slot: u32) {}
}

fn bcast_u32(comm: &mut dyn Comm, vals: &mut [u32]) {
    let n = vals.len();
    let mine: Vec<f32> = if comm.rank() == 0 { vals.iter().map(|&u| u as f32).collect() } else { vec![0.0; n] };
    let mut all = Vec::new();
    comm.all_gather(&mine, &mut all);
    for i in 0..n {
        vals[i] = all[i] as u32;
    }
}

/// `QUILL_DRAFT_CALIB=1` (rank 0, diagnostics, w19): one `spec calib` line per verified column of
/// a sampled spec step whose drafter sampled: the column's uniform, the request's parameters, the
/// drafted token, the target's candidate row and the drafter's row (`id:score` pairs, best
/// first). Offline, this prices any drafter-side rule (temperature, truncation) against the
/// target's draws without another run.
fn draft_calib() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("QUILL_DRAFT_CALIB").is_some())
}

fn calib_trace(p: &Prepared, rows: &[(u32, Vec<Vec<(f32, u32)>>)]) {
    let Some((dr, drows)) = &p.calib else {
        return;
    };
    let Some((_, trows)) = rows.iter().find(|r| r.0 == p.slot) else {
        return;
    };
    let mut rng = dr.rng;
    let fmt = |row: &[(f32, u32)]| row.iter().map(|c| format!("{}:{}", c.1, c.0)).collect::<Vec<_>>().join(",");
    for (col, drow) in drows.iter().enumerate().take(p.drafts.len().min(trows.len())) {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        let u = (rng >> 11) as f64 / (1u64 << 53) as f64;
        eprintln!(
            "spec calib slot={} pos={} col={col} u={u:.17} t={} top_p={} top_k={} draft={} target={} drow={}",
            p.slot,
            p.start,
            dr.temperature,
            dr.top_p,
            dr.top_k,
            p.drafts[col],
            fmt(&trows[col]),
            fmt(drow)
        );
    }
}

/// `QUILL_SPEC_TRACE=1`: rank 0 prints one line per verify step (diagnostics only).
fn spec_trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("QUILL_SPEC_TRACE").is_some())
}

/// Rank 0's sampler for sampled spec sequences: the server's per-request RNG and parameters.
/// `sample` must be exactly the draw a plain step of that request makes from `cands` (it
/// advances the request's RNG the same way). Workers have none: they receive rank 0's result.
pub trait SpecSampler {
    fn sample(&mut self, slot: u32, cands: &[(f32, u32)]) -> u32;
}

/// The server's sampling rule (moved here from `server.rs` so the spec path and its tests use
/// the same code): `cands` sorted by logit desc, top-k, softmax at `temperature`, top-p, then
/// one xorshift64 draw. Temperature <= 0 or a single candidate returns `cands[0]` with no draw.
pub fn sample_token(c: &[(f32, u32)], temperature: f32, top_p: f32, top_k: usize, rng: &mut u64) -> u32 {
    if temperature <= 0.0 || c.len() == 1 {
        return c[0].1;
    }
    let k = if top_k > 0 { top_k.min(c.len()) } else { c.len() };
    let mx = c[0].0;
    let mut probs: Vec<f64> = c[..k].iter().map(|x| (((x.0 - mx) / temperature) as f64).exp()).collect();
    let z: f64 = probs.iter().sum();
    probs.iter_mut().for_each(|x| *x /= z);
    let mut keep = probs.len();
    if top_p < 1.0 {
        let mut acc = 0.0;
        for (i, &q) in probs.iter().enumerate() {
            acc += q;
            if acc >= top_p as f64 {
                keep = i + 1;
                break;
            }
        }
    }
    let z2: f64 = probs[..keep].iter().sum();
    *rng ^= *rng << 13;
    *rng ^= *rng >> 7;
    *rng ^= *rng << 17;
    let mut u = (*rng >> 11) as f64 / (1u64 << 53) as f64 * z2;
    for i in 0..keep {
        u -= probs[i];
        if u <= 0.0 {
            return c[i].1;
        }
    }
    c[keep - 1].1
}

/// Coupled acceptance of one sampled verify (rank 0): `rows[i]` is the candidate row after
/// `[last, d_1..d_i]` (`rows.len() == drafts.len() + 1`). Draws column by column and stops at
/// the first draw that differs from its draft. Returns (accepted drafts, last drawn token): the
/// correction token, or the bonus when every draft was accepted.
pub fn coupled_accept(rows: &[Vec<(f32, u32)>], drafts: &[u32], mut draw: impl FnMut(&[(f32, u32)]) -> u32) -> (usize, u32) {
    for (i, row) in rows.iter().enumerate() {
        let t = draw(row);
        if i < drafts.len() && t == drafts[i] {
            continue;
        }
        return (i, t);
    }
    unreachable!("coupled_accept needs drafts.len() + 1 rows")
}

/// A context suffix match of at least this many tokens makes the step's draft wide (copy
/// extension). Chosen in `quill policysim` (3 lost up to 2.3% on a held-out recording, 4 never
/// more than 0.2%).
pub const COPY_MIN_MATCH: usize = 4;
/// Longest context suffix the copy lookup matches.
pub const COPY_LOOKUP_N: usize = 8;

/// After a wide draft: verify all 7 when they all equal the earlier copy's continuation, at
/// least the agreeing prefix when some do (offline, w14: those tokens were accepted 95-100% of
/// the time), and main's gamma otherwise. Never more than were drafted.
pub fn copy_cut(base: usize, agree: usize, drafted: usize) -> usize {
    let g = if agree >= SPEC_MAX_GAMMA {
        SPEC_MAX_GAMMA
    } else if agree > 0 {
        base.max(agree)
    } else {
        base
    };
    g.min(drafted)
}

/// Widest verify any copy step may feed (pending token included): the longer copy verify's
/// ceiling. `SpecCopy::cont` then holds at most `SPEC_COPY_MAX_K - 1` tokens.
pub const SPEC_COPY_MAX_K: usize = 16;

/// Rank 0's copy-extension options (`--spec-copy-k`, `--spec-copy-free`, `--spec-copy-free-match`).
/// Workers never read them: every per-step decision travels in the step ([`SpecCopy`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopyOpts {
    /// Widest copy verify, pending token included. `SPEC_MAX_K` (8) is w14's extension: verify at
    /// most the 7 drafts. Larger: after all 7 drafts agree with the earlier copy, verify its
    /// continuation up to this width.
    pub max_k: usize,
    /// Free context drafts: after this many consecutive fully accepted copy steps, verify the
    /// earlier copy's continuation without calling the drafter. 0 = off.
    pub free_after: u16,
    /// A free draft also needs the current copy run ([`copy_run`]) to be at least this long.
    pub free_match: usize,
    /// The longer verify also needs this many consecutive fully accepted copy steps (0: always).
    pub ext_after: u16,
    /// The longer verify also needs the current copy run to be at least this long (0: always).
    pub ext_run: usize,
    /// Partial agreement verifies every draft instead of the agreeing prefix ([`SpecCopy::trust`]).
    pub trust: bool,
}

impl CopyOpts {
    /// w14's copy extension exactly (no continuation beyond the drafts, no free drafts).
    pub const W14: CopyOpts = CopyOpts { max_k: SPEC_MAX_K, free_after: 0, free_match: COPY_LOOKUP_N, ext_after: 0, ext_run: 0, trust: false };
    /// The shipped default (w16): after all 7 drafts agree with the earlier copy, also verify the
    /// rest of its continuation up to a 16-token verify, but only once the current copy run is
    /// at least 16 tokens long. In `quill policysim` over cluster recordings of code prompts 1-6
    /// and the edit-style requests (verify measured to k = 16 with real tokens: about 45-52 ms
    /// per extra token) it gained about 7% on prompt 1 and on the edits and lost nowhere against
    /// w14; without the run gate it lost 2-4% on generative prompts. Free context drafts lost on
    /// the edits (the raw copy keeps the identifier the edit renames; DSpark does not), and
    /// trusting the drafter past a partial agreement lost everywhere, so both stay off.
    pub const DEFAULT: CopyOpts = CopyOpts { max_k: SPEC_COPY_MAX_K, free_after: 0, free_match: COPY_LOOKUP_N, ext_after: 0, ext_run: 16, trust: false };

    /// How many continuation tokens rank 0 looks up (and may send).
    pub fn cont_len(&self) -> usize {
        self.max_k.clamp(SPEC_MAX_K, SPEC_COPY_MAX_K) - 1
    }

    /// True when a rule reads the copy run (rank 0 then computes it).
    pub fn needs_run(&self) -> bool {
        self.free_after > 0 || (self.max_k > SPEC_MAX_K && self.ext_run > 0)
    }
}

/// Longest copy run [`copy_run`] measures.
pub const COPY_RUN_CAP: usize = 64;

/// How long the current verbatim copy has run: the longest suffix of `ctx` (at most `cap`
/// tokens) that also occurs earlier. Rank 0 only (a copy-extension signal); one backward scan,
/// extending each occurrence of the last token.
pub fn copy_run(ctx: &[u32], cap: usize) -> usize {
    let len = ctx.len();
    if len < 2 || cap == 0 {
        return 0;
    }
    let last = ctx[len - 1];
    let mut best = 0usize;
    for i in (0..len - 1).rev() {
        if ctx[i] != last {
            continue;
        }
        let mut n = 1;
        while n < cap && n <= i && ctx[i - n] == ctx[len - 1 - n] {
            n += 1;
        }
        if n > best {
            best = n;
            if best >= cap {
                break;
            }
        }
    }
    best
}

impl Default for CopyOpts {
    fn default() -> Self {
        CopyOpts::DEFAULT
    }
}

/// Rank 0's plan for one greedy spec step, shared by `generate`, the server and the simulator.
/// `lookup` is [`context_lookup`] of history + pending (`COPY_LOOKUP_N`, `opts.cont_len()`) and
/// `run` its [`copy_run`] (`COPY_RUN_CAP`; only read when `opts.needs_run()`); `cap` bounds the
/// drafts (length cap, token budget, context room). Returns the drafter width (0 with no copy
/// data: a plain step; 0 with copy data: a free draft) and the copy data.
pub fn plan_spec(policy: u32, st: &SeqSpec, tk: &[f64; 6], lookup: (usize, &[u32]), run: usize, cap: usize, opts: &CopyOpts) -> (usize, Option<SpecCopy>) {
    let base = choose_gamma_with(policy, st, tk).min(cap);
    if policy != POLICY_DEFAULT || !plan_uses_copy(tk) || cap == 0 || lookup.0 < COPY_MIN_MATCH || lookup.1.is_empty() {
        return (base, None);
    }
    let mut cont = lookup.1.to_vec();
    cont.truncate(opts.cont_len().min(cap));
    let free = opts.free_after > 0 && st.copy_full >= opts.free_after && run.max(lookup.0) >= opts.free_match;
    let ext = !free && cont.len() > SPEC_MAX_GAMMA && st.copy_full >= opts.ext_after && run.max(lookup.0) >= opts.ext_run;
    let gamma = if free { 0 } else { SPEC_MAX_GAMMA.min(cap) };
    (gamma, Some(SpecCopy { base: base as u32, cont, free, ext, trust: opts.trust }))
}

/// [`plan_spec`] from rank 0's session: the context lookup over the slot's history + `pending`.
/// `cap` must already hold the length cap and token budget; the context room is applied here.
pub fn plan_spec_for(s: &Session, slot: u32, pending: u32, cap: usize) -> (usize, Option<SpecCopy>) {
    // The verify writes positions pos .. pos + drafts; every one must fit the cache.
    let cap = cap.min(s.max_ctx.saturating_sub(s.pos_of(slot) + 1));
    if let Some(g) = forced_gamma() {
        return (g.min(cap), None);
    }
    let st = s.seq_spec(slot);
    if s.spec_policy == POLICY_DEFAULT && plan_uses_copy(&s.spec_tk) && cap > 0 {
        let mut ctx = s.tokens_of(slot);
        ctx.push(pending);
        let (n, cont) = context_lookup(&ctx, COPY_LOOKUP_N, s.spec_copy.cont_len());
        let run = if n >= COPY_MIN_MATCH && s.spec_copy.needs_run() { copy_run(&ctx, COPY_RUN_CAP) } else { n };
        plan_spec(s.spec_policy, &st, &s.spec_tk, (n, &cont), run, cap, &s.spec_copy)
    } else {
        plan_spec(s.spec_policy, &st, &s.spec_tk, (0, &[]), 0, cap, &s.spec_copy)
    }
}

/// `QUILL_SPEC_FORCE_GAMMA=g` (rank 0, diagnostics, w19): every planned step drafts gamma `g`
/// with no copy extension, so per-position acceptance is measured at every position whatever
/// the machine's timing (the Mac stand-in prices drafting far off the cluster). The plan rides in
/// the op as usual; output is unchanged by construction.
fn forced_gamma() -> Option<usize> {
    static G: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *G.get_or_init(|| std::env::var("QUILL_SPEC_FORCE_GAMMA").ok().and_then(|v| v.parse::<usize>().ok()).map(|g| g.min(SPEC_MAX_GAMMA)))
}

/// Every rank: the draft tokens to verify in a copy step. A pure function of broadcast data
/// (`c`) and of the drafts (bit-identical on every rank), so all ranks build the same verify
/// batch without another broadcast. Returns the tokens and the agreement (drafts equal to the
/// earlier copy's continuation; for a free draft, the whole continuation).
///
/// - free: the continuation itself (no drafter call happened);
/// - otherwise [`copy_cut`] (with `trust`, every draft once at least one agrees); and with
///   `ext`, when all drafts agree, the rest of the continuation.
pub fn copy_verify(drafts: &[u32], c: &SpecCopy) -> (Vec<u32>, usize) {
    if c.free {
        return (c.cont.clone(), c.cont.len());
    }
    let agree = agreement(&c.cont, drafts);
    let cut = if c.trust && agree > 0 { drafts.len() } else { copy_cut(c.base as usize, agree, drafts.len()) };
    let mut v = drafts[..cut].to_vec();
    if c.ext && agree >= SPEC_MAX_GAMMA && cut == drafts.len() && c.cont.len() > cut {
        v.extend_from_slice(&c.cont[cut..]);
    }
    (v, agree)
}

/// Most draft tokens a planned step can verify (the server reserves this much of its budget).
pub fn plan_width(gamma: usize, copy: &Option<SpecCopy>) -> usize {
    match copy {
        Some(c) if c.free || c.ext => gamma.max(c.cont.len()),
        _ => gamma,
    }
}

/// Rank 0 plans the step; every rank receives the drafter width and the copy data. One word
/// carries `gamma | copy << 4 | free << 5 | ext << 6 | trust << 7 | base << 8 | cont length << 16`; only a
/// copy step pays a second broadcast (its continuation, at most 15 words).
fn broadcast_plan(s: &Session, comm: &mut dyn Comm, slot: u32, pending: u32, room: usize) -> (usize, Option<SpecCopy>) {
    let mut word = 0u32;
    let mut cont = Vec::new();
    if comm.rank() == 0 {
        let (g, copy) = plan_spec_for(s, slot, pending, room);
        word = g as u32;
        if let Some(c) = copy {
            word |= 1 << 4 | u32::from(c.free) << 5 | u32::from(c.ext) << 6 | u32::from(c.trust) << 7 | (c.base & 0xff) << 8 | (c.cont.len() as u32) << 16;
            cont = c.cont;
        }
    }
    let mut v = [word];
    bcast_u32(comm, &mut v);
    let gamma = (v[0] & 0xf) as usize;
    if v[0] & (1 << 4) == 0 {
        return (gamma, None);
    }
    cont.resize((v[0] >> 16) as usize, 0);
    bcast_u32(comm, &mut cont);
    (gamma, Some(SpecCopy { base: (v[0] >> 8) & 0xff, cont, free: v[0] & (1 << 5) != 0, ext: v[0] & (1 << 6) != 0, trust: v[0] & (1 << 7) != 0 }))
}

/// The copy extension needs a usable verify price (the same condition under which the policy
/// drafts at all).
fn plan_uses_copy(tk: &[f64; 6]) -> bool {
    tk[1] > 0.0
}

fn match_prefix(pos_best: &[(f32, u32)], drafts: &[u32]) -> usize {
    let mut n = 0;
    while n < drafts.len() && pos_best.get(n).map(|p| p.1) == Some(drafts[n]) {
        n += 1;
    }
    n
}

fn one_token(slot: u32, tok: u32) -> BatchEntry {
    BatchEntry { slot, tokens: vec![tok], want_logits: true, verify: false }
}

fn elapsed_ns(t: std::time::Instant) -> u64 {
    t.elapsed().as_nanos() as u64
}

fn take_spec_split(s: &mut Session) -> (u64, u64, u64) {
    s.spec_time = false;
    let v = (s.spec_fwd_ns, s.spec_head_ns, s.spec_feat_ns);
    s.spec_fwd_ns = 0;
    s.spec_head_ns = 0;
    s.spec_feat_ns = 0;
    v
}

/// Rank 0's solo-bonus switch. Workers adopt it; they do not read their own argv.
fn broadcast_solo(s: &Session, comm: &mut dyn Comm) -> bool {
    let mut v = [if comm.rank() == 0 { u32::from(s.spec_solo_bonus) } else { 0 }];
    bcast_u32(comm, &mut v);
    v[0] != 0
}

/// Greedy generation. Every rank calls this. Rank 0's `first` / `n_gen` / gamma are broadcast;
/// the workers' arguments are ignored. Output matches the plain `step` loop, including the
/// final feed of the last emitted token and the inclusion of eos in the returned ids.
pub fn generate(w: &Weights, s: &mut Session, comm: &mut dyn Comm, drafter: &mut dyn Drafter, slot: u32, first: u32, n_gen: usize) -> Result<Vec<u32>> {
    // Rank 0's token, length, solo-bonus bit and record bit. Workers' arguments are ignored.
    let mut hdr = [0u32; 4];
    if comm.rank() == 0 {
        // Record mode: 0 off, 1 w14's recorder, 2 recorder with verify tokens from a known output.
        let rec = if !s.spec_record { 0 } else if s.spec_record_future.is_empty() { 1 } else { 2 };
        hdr = [first, n_gen as u32, u32::from(s.spec_solo_bonus), rec];
    }
    bcast_u32(comm, &mut hdr);
    let mut pending = hdr[0];
    let n_gen = hdr[1] as usize;
    let solo_bonus = hdr[2] != 0;
    if hdr[3] != 0 {
        return record(w, s, comm, drafter, slot, pending, n_gen, hdr[3] == 2);
    }
    let eos = w.cfg.eos;
    let mut out = Vec::new();
    loop {
        if out.len() >= n_gen {
            break;
        }
        out.push(pending);
        if pending == eos {
            break;
        }
        if out.len() >= n_gen {
            // The plain loop still feeds the last emitted token and discards the next logits.
            w.step_mixed(&[one_token(slot, pending)], s, comm);
            break;
        }
        s.phases.steps += 1;
        let room = n_gen - out.len();
        let t_g = std::time::Instant::now();
        let (gamma, copy) = broadcast_plan(s, comm, slot, pending, room);
        let gamma = gamma.min(room);
        let base = copy.as_ref().map(|c| c.base as usize).unwrap_or(gamma);
        let free = copy.as_ref().is_some_and(|c| c.free);
        s.phases.gamma_ns += elapsed_ns(t_g);
        if gamma == 0 && copy.is_none() {
            s.spec_time = true;
            let t_v = std::time::Instant::now();
            let o = w.step_mixed(&[one_token(slot, pending)], s, comm);
            let verify_ns = elapsed_ns(t_v);
            let (fwd, head, feat) = take_spec_split(s);
            s.phases.fwd_ns += fwd;
            s.phases.head_ns += head;
            s.phases.feat_ns += feat;
            let t_b = std::time::Instant::now();
            s.note_acceptance(slot, 0, 0, 0, 0, verify_ns);
            s.note_copy(slot, false, false, false, false);
            s.phases.book_ns += elapsed_ns(t_b);
            if comm.rank() == 0 && spec_trace() {
                eprintln!("spec trace j={} gamma=0 drafts=0 accepted=0 draft_ms=0.00 verify_ms={:.2} inj_rows=0", out.len() - 1, verify_ns as f64 / 1e6);
            }
            pending = pack_best(&o, slot)?;
            continue;
        }
        let t_d = std::time::Instant::now();
        let mut drafts = if free {
            Vec::new()
        } else {
            let mut d = drafter.draft(s, comm, slot, pending, gamma);
            d.truncate(gamma);
            d
        };
        let draft_ns = elapsed_ns(t_d);
        s.phases.draft_ns += draft_ns;
        let mut inj_rows = 0u64;
        if !free {
            if let Some((body, inj, rows)) = drafter.take_draft_cost() {
                s.note_draft_split(slot, body, inj, rows);
                inj_rows = rows;
            }
        }
        // Copy extension: every rank cuts (or extends) its drafts from the broadcast copy data;
        // the drafts are bit-identical on every rank, so the verify batches agree.
        let mut agree = 0usize;
        let mut ext_used = false;
        if let Some(c) = &copy {
            let drafted = drafts.len();
            let (v, a) = copy_verify(&drafts, c);
            ext_used = !c.free && v.len() > drafted;
            drafts = v;
            agree = a;
        }
        // A free step books as a draft step of its width (it resets the plain streak).
        let gamma = if free { drafts.len().min(SPEC_MAX_GAMMA) } else { gamma };
        let j = out.len() - 1;
        if drafts.is_empty() {
            // Nothing to verify. The bonus is an ordinary one-token step.
            let t_s = std::time::Instant::now();
            let o = w.step_mixed(&[one_token(slot, pending)], s, comm);
            let solo_ns = elapsed_ns(t_s);
            s.phases.solo_ns += solo_ns;
            let bonus = pack_best(&o, slot)?;
            let t_a = std::time::Instant::now();
            drafter.accept(slot, 0, bonus);
            s.phases.accept_ns += elapsed_ns(t_a);
            let t_b = std::time::Instant::now();
            s.note_acceptance(slot, gamma, 0, 0, draft_ns, solo_ns);
            s.note_copy(slot, copy.is_some(), false, free, false);
            s.phases.book_ns += elapsed_ns(t_b);
            if comm.rank() == 0 && spec_trace() {
                eprintln!("spec trace j={j} gamma={gamma} drafts=0 accepted=0 draft_ms={:.2} verify_ms={:.2} inj_rows={inj_rows} wide={} base={base} agree={agree} free={} ext=0", draft_ns as f64 / 1e6, solo_ns as f64 / 1e6, u8::from(copy.is_some()), u8::from(free));
            }
            pending = bonus;
            continue;
        }
        let start = s.pos_of(slot);
        let mut toks = Vec::with_capacity(1 + drafts.len());
        toks.push(pending);
        toks.extend_from_slice(&drafts);
        s.spec_time = true;
        let t_v = std::time::Instant::now();
        let o = w.step_mixed(&[BatchEntry { slot, tokens: toks, want_logits: false, verify: true }], s, comm);
        let verify_ns = elapsed_ns(t_v);
        let (fwd, head, feat) = take_spec_split(s);
        s.phases.fwd_ns += fwd;
        s.phases.head_ns += head;
        s.phases.feat_ns += feat;
        let pb = pos_best_of(&o, slot)?;
        if pb.len() != 1 + drafts.len() {
            bail!("verify head returned {} positions for {} tokens", pb.len(), 1 + drafts.len());
        }
        let n = match_prefix(pb, &drafts);
        let mut kept = 0usize;
        let mut stop = false;
        for i in 0..n {
            if out.len() >= n_gen {
                stop = true;
                break;
            }
            let t = drafts[i];
            out.push(t);
            if t == eos {
                stop = true;
                break;
            }
            kept += 1;
            if out.len() >= n_gen {
                stop = true;
                break;
            }
        }
        let t_r = std::time::Instant::now();
        let keep_pos = start + 1 + kept;
        if s.pos_of(slot) != keep_pos {
            s.apply_op(w, &StepOp::Rollback { slot, pos: keep_pos as u32 })?;
        }
        // Position 0 of the verify batch is the same argmax a solo step of `pending` would
        // return. The extra forward is only for the A/B the orchestrator runs with the flag.
        let mut next = pb[kept].1;
        if solo_bonus && n == 0 && !drafts.is_empty() {
            if s.pos_of(slot) != start {
                s.apply_op(w, &StepOp::Rollback { slot, pos: start as u32 })?;
            }
            s.phases.rollback_ns += elapsed_ns(t_r);
            let t_s = std::time::Instant::now();
            let o = w.step_mixed(&[one_token(slot, pending)], s, comm);
            s.phases.solo_ns += elapsed_ns(t_s);
            next = pack_best(&o, slot)?;
        } else {
            s.phases.rollback_ns += elapsed_ns(t_r);
        }
        let t_a = std::time::Instant::now();
        // `kept` is what the cache still holds, which can be shorter than the model match
        // when the length cap or eos stops the step. The drafter drops to that same frontier.
        drafter.accept(slot, kept, next);
        s.phases.accept_ns += elapsed_ns(t_a);
        let t_b = std::time::Instant::now();
        s.note_acceptance(slot, gamma, drafts.len(), n, draft_ns, verify_ns);
        s.note_copy(slot, copy.is_some(), n == drafts.len(), free, ext_used);
        s.phases.book_ns += elapsed_ns(t_b);
        if comm.rank() == 0 && spec_trace() {
            let st = s.seq_spec(slot);
            eprintln!(
                "spec trace j={j} gamma={gamma} drafts={} accepted={n} draft_ms={:.2} verify_ms={:.2} inj_rows={inj_rows} wide={} base={base} agree={agree} free={} ext={} rates=[{:.3},{:.3},{:.3},{:.3}]",
                drafts.len(),
                draft_ns as f64 / 1e6,
                verify_ns as f64 / 1e6,
                u8::from(copy.is_some()),
                u8::from(free),
                u8::from(ext_used),
                accept_rate(&st, 0),
                accept_rate(&st, 1),
                accept_rate(&st, 2),
                accept_rate(&st, 3)
            );
        }
        if stop {
            break;
        }
        pending = next;
    }
    Ok(out)
}

/// `--spec-record`: greedy plain decode that also records, at every position `j` of the output,
/// what any gamma policy would see there. Every rank runs it in lockstep; rank 0 prints one
/// `spec rec` line per position.
///
/// - The gamma-7 draft `d7`. A gamma-g draft is its prefix: the block is computed 8 wide
///   whatever gamma is, the Markov chain is sequential, and the trimmed last layer and the head
///   pass give each kept row the same bits (batch-invariant GEMM panels). `prefix=1` checks that
///   claim at every position with a second draft at a cycling width `gt = 1 + j % 7`, which also
///   times the drafter with no context inject (`dg_ms`, `bodyg_ms`).
/// - A verify step of `k = 1 + j % 8` tokens `[pending, d7[..k-1]]` (k = 1 is the ordinary
///   one-token step), timed like the spec loop times its verify, so `verify_ms` per k is measured
///   with real drafted tokens. Its first argmax is the plain next token (mixed batch == solo), and
///   the cache is rolled back to `pending` alone, so the output equals plain decode.
///   `vmatch` = matched drafts of that verify = min(L(j), k - 1).
///
/// The draft at `j` depends only on the committed prefix: every committed position reaches the
/// drafter's context exactly once, from the target features, whatever gamma the live loop used
/// (`take_dirty` + `prepare_cache` drop the block rows). So L(j), the number of leading `d7`
/// tokens equal to the plain continuation, replays any gamma policy exactly (`quill policysim`).
///
/// `future` (w16, `--spec-record-future IDS`): rank 0 holds the plain output of an earlier run of
/// the same prompt and broadcasts it once. The timed verify then cycles `k = 1 .. 16` and feeds
/// `[pending, future[j+1 .. j+k]]`: the tokens a fully accepted (copy) verify of width k feeds,
/// which is what a longer copy verify costs. `vsrc=fut` marks those lines.
#[allow(clippy::too_many_arguments)]
fn record(w: &Weights, s: &mut Session, comm: &mut dyn Comm, drafter: &mut dyn Drafter, slot: u32, first: u32, n_gen: usize, future: bool) -> Result<Vec<u32>> {
    let eos = w.cfg.eos;
    let rank0 = comm.rank() == 0;
    let ms = |ns: u64| ns as f64 / 1e6;
    let mut out = Vec::new();
    let mut pending = first;
    let mut j = 0usize;
    let mut bad_prefix = 0usize;
    let mut fut = Vec::new();
    let mut fut_off = 0usize;
    if future {
        fut = vec![0u32; n_gen];
        if rank0 {
            for (d, &t) in fut.iter_mut().zip(&s.spec_record_future) {
                *d = t;
            }
        }
        bcast_u32(comm, &mut fut);
    }
    if rank0 {
        eprintln!("spec rec start prompt_pos={} n_gen={n_gen} future={}", s.pos_of(slot), u8::from(future));
    }
    loop {
        if out.len() >= n_gen {
            break;
        }
        out.push(pending);
        if pending == eos {
            break;
        }
        if out.len() >= n_gen {
            let t = std::time::Instant::now();
            w.step_mixed(&[one_token(slot, pending)], s, comm);
            if rank0 {
                eprintln!("spec rec final j={j} verify_ms={:.3}", ms(elapsed_ns(t)));
            }
            break;
        }
        let start = s.pos_of(slot);
        let t = std::time::Instant::now();
        let mut d7 = drafter.draft(s, comm, slot, pending, SPEC_MAX_GAMMA);
        d7.truncate(SPEC_MAX_GAMMA);
        let d7_ns = elapsed_ns(t);
        let sc7 = drafter.draft_scores();
        let (body7, inj7, rows7) = drafter.take_draft_cost().unwrap_or((0.0, 0.0, 0));
        let gt = 1 + j % SPEC_MAX_GAMMA;
        let t = std::time::Instant::now();
        let mut dg = drafter.draft(s, comm, slot, pending, gt);
        dg.truncate(gt);
        let dg_ns = elapsed_ns(t);
        let (bodyg, injg, _) = drafter.take_draft_cost().unwrap_or((0.0, 0.0, 0));
        let prefix_ok = dg.len() == gt.min(d7.len()) && dg[..] == d7[..dg.len()];
        if !prefix_ok {
            bad_prefix += 1;
        }
        // The verify's draft tokens: d7's prefix (w14), or the known output after `pending`.
        let vtoks: Vec<u32> = if future {
            if fut[j] != pending {
                fut_off += 1;
            }
            let k = 1 + j % SPEC_COPY_MAX_K;
            fut[(j + 1).min(n_gen)..(j + k).min(n_gen)].to_vec()
        } else {
            let k = 1 + j % (SPEC_MAX_GAMMA + 1);
            d7[..(k - 1).min(d7.len())].to_vec()
        };
        let nd = vtoks.len();
        let t = std::time::Instant::now();
        let (next, vmatch) = if nd == 0 {
            let o = w.step_mixed(&[one_token(slot, pending)], s, comm);
            (pack_best(&o, slot)?, 0)
        } else {
            let mut toks = Vec::with_capacity(1 + nd);
            toks.push(pending);
            toks.extend_from_slice(&vtoks);
            let o = w.step_mixed(&[BatchEntry { slot, tokens: toks, want_logits: false, verify: true }], s, comm);
            let pb = pos_best_of(&o, slot)?;
            if pb.len() != 1 + nd {
                bail!("record verify returned {} positions for {} tokens", pb.len(), 1 + nd);
            }
            (pb[0].1, match_prefix(pb, &vtoks))
        };
        let v_ns = elapsed_ns(t);
        let t = std::time::Instant::now();
        if s.pos_of(slot) != start + 1 {
            s.apply_op(w, &StepOp::Rollback { slot, pos: (start + 1) as u32 })?;
        }
        let rb_ns = elapsed_ns(t);
        drafter.accept(slot, 0, next);
        if rank0 {
            let d7s: Vec<String> = d7.iter().map(|t| t.to_string()).collect();
            let scs: Vec<String> = sc7.iter().map(|x| format!("{x:.3}")).collect();
            eprintln!(
                "spec rec j={j} pos={start} tok={pending} d7={} d7_ms={:.3} body7_ms={body7:.3} inj_ms={inj7:.3} inj_rows={rows7} gt={gt} dg_ms={:.3} bodyg_ms={bodyg:.3} injg_ms={injg:.3} prefix={} k={} verify_ms={:.3} vmatch={vmatch} rb_ms={:.3} vsrc={} sc={}",
                d7s.join(","),
                ms(d7_ns),
                ms(dg_ns),
                u8::from(prefix_ok),
                1 + nd,
                ms(v_ns),
                ms(rb_ns),
                if future { "fut" } else { "d7" },
                scs.join(",")
            );
        }
        pending = next;
        j += 1;
    }
    if rank0 {
        eprintln!("spec rec done positions={j} prefix_mismatch={bad_prefix} future_mismatch={fut_off}");
    }
    Ok(out)
}

fn pack_best(o: &StepOut, slot: u32) -> Result<u32> {
    o.per_seq.iter().find(|p| p.slot == slot).map(|p| p.best.1).with_context(|| format!("no logits for slot {slot}"))
}

fn pos_best_of(o: &StepOut, slot: u32) -> Result<&[(f32, u32)]> {
    o.per_seq.iter().find(|p| p.slot == slot).map(|p| p.pos_best.as_slice()).with_context(|| format!("no verify logits for slot {slot}"))
}

struct Prepared {
    slot: u32,
    gamma: usize,
    keep: usize,
    last: u32,
    drafts: Vec<u32>,
    start: usize,
    draft_ns: u64,
    /// Copy step (wide or free), free draft, continuation appended past the drafts.
    copy: bool,
    free: bool,
    ext: bool,
    agree: usize,
    base: usize,
    /// The sequence samples (coupled acceptance on rank 0, see the module doc).
    sample: bool,
    /// The drafter sampled its proposals with rank 0's draw (w19).
    dsample: bool,
    /// `QUILL_DRAFT_CALIB` (rank 0): the draw and the drafter's candidate row per drafted position.
    calib: Option<(DraftDraw, Vec<Vec<(f32, u32)>>)>,
}

/// What rank 0 emits for one spec sequence after the verify step. Workers compute the same
/// struct so the rollback matches; only rank 0 turns `extra` into response text.
pub struct VerifyCommit {
    pub slot: u32,
    pub extra: Vec<u32>,
    pub bonus: u32,
    pub eos_stop: bool,
}

fn prepare_drafts(s: &mut Session, comm: &mut dyn Comm, drafter: &mut dyn Drafter, entries: &mut [BatchEntry], ops: &[StepOp]) -> Result<Vec<Prepared>> {
    let mut plans = Vec::new();
    for op in ops {
        if let StepOp::SpecDraft { slot, gamma, keep, ref copy, sample, draw } = *op {
            let entry = entries.iter().find(|e| e.slot == slot).with_context(|| format!("spec draft for missing slot {slot}"))?;
            let last = *entry.tokens.first().with_context(|| format!("spec draft slot {slot} has no token"))?;
            plans.push((slot, gamma as usize, keep as usize, last, copy.clone(), sample, draw));
        }
    }
    let mut prepared = Vec::with_capacity(plans.len());
    for (slot, gamma, keep, last, copy, sample, draw) in plans {
        let free = copy.as_ref().is_some_and(|c| c.free);
        let t0 = std::time::Instant::now();
        let mut drafts = Vec::new();
        if !free {
            // A sampled sequence's op may carry rank 0's draw (w19): the drafter then samples
            // its proposals with the request's next uniforms. Either way every rank drafts the
            // same tokens from the same broadcast inputs.
            drafts = match &draw {
                Some(dr) => drafter.draft_sampled(s, comm, slot, last, gamma, dr),
                None => drafter.draft(s, comm, slot, last, gamma),
            };
            drafts.truncate(gamma);
        }
        let draft_ns = t0.elapsed().as_nanos() as u64;
        if !free {
            if let Some((body, inj, rows)) = drafter.take_draft_cost() {
                s.note_draft_split(slot, body, inj, rows);
            }
        }
        // Copy extension: the cut (or the appended continuation) is a function of the op's
        // broadcast copy data and of the drafts, which every rank holds bit for bit.
        let (mut agree, mut ext, mut base) = (0usize, false, gamma);
        if let Some(c) = &copy {
            let drafted = drafts.len();
            let (v, a) = copy_verify(&drafts, c);
            ext = !free && v.len() > drafted;
            drafts = v;
            agree = a;
            base = c.base as usize;
        }
        // A free step books as a draft step of its width.
        let gamma = if free { drafts.len().min(SPEC_MAX_GAMMA) } else { gamma };
        let entry = entries.iter_mut().find(|e| e.slot == slot).unwrap();
        entry.tokens.truncate(1);
        if drafts.is_empty() {
            entry.verify = false;
            entry.want_logits = true;
        } else {
            entry.tokens.extend_from_slice(&drafts);
            entry.verify = true;
            entry.want_logits = false;
        }
        let calib = match draw {
            Some(dr) if !free && comm.rank() == 0 && draft_calib() => Some((dr, drafter.draft_rows())),
            _ => None,
        };
        prepared.push(Prepared { slot, gamma, keep, last, drafts, start: s.pos_of(slot), draft_ns, copy: copy.is_some(), free, ext, agree, base, sample, dsample: draw.is_some(), calib });
    }
    Ok(prepared)
}

/// Rank 0 runs coupled acceptance for every sampled sequence of the step (in `prepared` order)
/// and broadcasts `(accepted, last drawn token)` per sequence in one collective; every rank
/// returns the same list. Rank 0 needs the sampler; workers ignore theirs. `rows` holds each
/// sampled verify's candidate rows (from the verify head); a sampled sequence whose drafts all
/// came back empty fed one ordinary token and samples its plain logits row (one draw).
fn sampled_decisions(comm: &mut dyn Comm, prepared: &[Prepared], out: &StepOut, rows: &[(u32, Vec<Vec<(f32, u32)>>)], sampler: Option<&mut dyn SpecSampler>) -> Result<Vec<(usize, u32)>> {
    let ns = prepared.iter().filter(|p| p.sample).count();
    if ns == 0 {
        return Ok(Vec::new());
    }
    let mut words = vec![0u32; 2 * ns];
    let mut failed = None;
    if comm.rank() == 0 {
        let decide = || -> Result<()> {
            let sampler = sampler.context("sampled spec step on rank 0 without a sampler")?;
            for (j, p) in prepared.iter().filter(|p| p.sample).enumerate() {
                let (n, t) = if p.drafts.is_empty() {
                    let pack = out.per_seq.iter().find(|q| q.slot == p.slot).with_context(|| format!("no logits for sampled slot {}", p.slot))?;
                    (0, sampler.sample(p.slot, &pack.cands))
                } else {
                    let r = &rows.iter().find(|r| r.0 == p.slot).with_context(|| format!("no verify rows for sampled slot {}", p.slot))?.1;
                    if r.len() != p.drafts.len() + 1 {
                        bail!("sampled verify head returned {} rows for {} tokens", r.len(), p.drafts.len() + 1);
                    }
                    coupled_accept(r, &p.drafts, |row| sampler.sample(p.slot, row))
                };
                words[2 * j] = n as u32;
                words[2 * j + 1] = t;
            }
            Ok(())
        };
        if let Err(e) = decide() {
            // Still join the collective, with a marker, so the workers fail this step too
            // instead of waiting on a broadcast that never comes.
            words.fill(SAMPLE_FAILED);
            failed = Some(e);
        }
    }
    // f32 carries every word exactly: n <= 16, token ids and the marker are below 2^24 + 1.
    bcast_u32(comm, &mut words);
    if let Some(e) = failed {
        return Err(e);
    }
    if words.first() == Some(&SAMPLE_FAILED) {
        bail!("rank 0 could not sample this spec step");
    }
    Ok((0..ns).map(|j| (words[2 * j] as usize, words[2 * j + 1])).collect())
}

/// Marker rank 0 broadcasts when it cannot decide a sampled step (2^24: exact in f32, above
/// every token id and every accepted count).
const SAMPLE_FAILED: u32 = 1 << 24;

#[allow(clippy::too_many_arguments)]
fn commit_drafts(w: &Weights, s: &mut Session, comm: &mut dyn Comm, drafter: &mut dyn Drafter, prepared: &[Prepared], out: &StepOut, verify_ns: u64, solo_bonus: bool, rows: &[(u32, Vec<Vec<(f32, u32)>>)], sampler: Option<&mut dyn SpecSampler>) -> Result<Vec<VerifyCommit>> {
    let nprep = prepared.len().max(1) as u64;
    let share = verify_ns / nprep;
    let decided = sampled_decisions(comm, prepared, out, rows, sampler)?;
    if comm.rank() == 0 && draft_calib() {
        for p in prepared.iter().filter(|p| !p.drafts.is_empty()) {
            calib_trace(p, rows);
        }
    }
    let mut decided = decided.into_iter();
    let mut commits = Vec::with_capacity(prepared.len());
    for (i, p) in prepared.iter().enumerate() {
        let billed = if i + 1 == prepared.len() { verify_ns - share * (nprep - 1) } else { share };
        let sampled = if p.sample { Some(decided.next().context("sampled decision missing")?) } else { None };
        if p.drafts.is_empty() {
            let bonus = match sampled {
                Some((_, t)) => t,
                None => pack_best(out, p.slot)?,
            };
            let t_a = std::time::Instant::now();
            drafter.accept(p.slot, 0, bonus);
            s.phases.accept_ns += elapsed_ns(t_a);
            let t_b = std::time::Instant::now();
            // No verify batch: the step itself was the one-token bonus. `billed` is that time
            // when nothing in the step asked for verify, and 0 when a sibling sequence did.
            s.note_acceptance(p.slot, p.gamma, 0, 0, p.draft_ns, billed);
            s.note_copy(p.slot, p.copy, false, p.free, false);
            s.phases.book_ns += elapsed_ns(t_b);
            server_trace(s, comm, p, 0, billed, drafter.sample_row_stats());
            commits.push(VerifyCommit { slot: p.slot, extra: Vec::new(), bonus, eos_stop: bonus == w.cfg.eos });
            continue;
        }
        let pb = pos_best_of(out, p.slot)?;
        if pb.len() != 1 + p.drafts.len() {
            bail!("verify head returned {} positions for {} tokens", pb.len(), 1 + p.drafts.len());
        }
        // Greedy: the argmax match. Sampled: rank 0's coupled draws; the token drawn at column
        // `n` is the correction (or the bonus), and every earlier draw equals its draft, so
        // `drawn(cut)` below is exactly what the greedy path reads from `pb[cut]`.
        let (n, last_drawn) = match sampled {
            Some((n, t)) => {
                if n > p.drafts.len() {
                    bail!("sampled accept {n} exceeds {} drafts", p.drafts.len());
                }
                (n, t)
            }
            None => (match_prefix(pb, &p.drafts), 0),
        };
        let drawn = |k: usize| -> u32 {
            match sampled {
                Some(_) if k < n => p.drafts[k],
                Some(_) => last_drawn,
                None => pb[k].1,
            }
        };
        let mut cut = n.min(p.keep);
        let mut eos_stop = false;
        if let Some(j) = p.drafts.iter().take(cut).position(|&t| t == w.cfg.eos) {
            cut = j;
            eos_stop = true;
        }
        let mut bonus = drawn(cut);
        if cut == n && bonus == w.cfg.eos {
            eos_stop = true;
        }
        let t_r = std::time::Instant::now();
        let keep_pos = p.start + 1 + cut;
        if s.pos_of(p.slot) != keep_pos {
            s.apply_op(w, &StepOp::Rollback { slot: p.slot, pos: keep_pos as u32 })?;
        }
        // The solo-bonus A/B redo is greedy only: a sampled sequence already drew column 0
        // from a row bit-identical to the solo step's (batch invariance).
        if solo_bonus && n == 0 && !p.drafts.is_empty() && !p.sample {
            if s.pos_of(p.slot) != p.start {
                s.apply_op(w, &StepOp::Rollback { slot: p.slot, pos: p.start as u32 })?;
            }
            s.phases.rollback_ns += elapsed_ns(t_r);
            let t_s = std::time::Instant::now();
            let o = w.step_mixed(&[one_token(p.slot, p.last)], s, comm);
            s.phases.solo_ns += elapsed_ns(t_s);
            bonus = pack_best(&o, p.slot)?;
            if bonus == w.cfg.eos {
                eos_stop = true;
            }
        } else {
            s.phases.rollback_ns += elapsed_ns(t_r);
        }
        // Same frontier as the rollback above. `n` stays in the acceptance stats.
        let t_a = std::time::Instant::now();
        drafter.accept(p.slot, cut, bonus);
        s.phases.accept_ns += elapsed_ns(t_a);
        let t_b = std::time::Instant::now();
        s.note_acceptance(p.slot, p.gamma, p.drafts.len(), n, p.draft_ns, billed);
        s.note_copy(p.slot, p.copy, n == p.drafts.len(), p.free, p.ext);
        s.phases.book_ns += elapsed_ns(t_b);
        server_trace(s, comm, p, n, billed, drafter.sample_row_stats());
        commits.push(VerifyCommit { slot: p.slot, extra: p.drafts[..cut].to_vec(), bonus, eos_stop });
    }
    Ok(commits)
}

/// `QUILL_SPEC_TRACE=1` on the server path: rank 0 prints one line per spec sequence per step
/// (`verify_ms` is the sequence's share of the step).
/// `rows` (w19): the drafter's cumulative sampled Markov steps and extra row gathers.
fn server_trace(s: &Session, comm: &dyn Comm, p: &Prepared, n: usize, billed: u64, rows: (u64, u64)) {
    if comm.rank() != 0 || !spec_trace() {
        return;
    }
    eprintln!(
        "spec strace slot={} pos={} gamma={} drafts={} accepted={n} draft_ms={:.2} verify_ms={:.2} wide={} base={} agree={} free={} ext={} sample={} dsample={} rowsteps={} rowmiss={}",
        p.slot,
        p.start,
        p.gamma,
        p.drafts.len(),
        p.draft_ns as f64 / 1e6,
        billed as f64 / 1e6,
        u8::from(p.copy),
        p.base,
        p.agree,
        u8::from(p.free),
        u8::from(p.ext),
        u8::from(p.sample),
        u8::from(p.dsample),
        rows.0,
        rows.1
    );
    let _ = s;
}

/// One versioned server step on a worker (or any rank that did not build it): apply the ops,
/// then run the step. `desc` holds exactly what rank 0 broadcast; nothing here reads this
/// rank's own flags. Returns the step output when the step had entries.
/// `sampler` is for a rank 0 that replays its own descriptor this way (tests); workers pass
/// None and receive rank 0's sampled decisions.
pub fn apply_step(w: &Weights, s: &mut Session, comm: &mut dyn Comm, desc: &mut StepDesc, drafter: Option<&mut dyn Drafter>, sampler: Option<&mut dyn SpecSampler>) -> Result<Option<(StepOut, Vec<VerifyCommit>)>> {
    for op in &desc.ops {
        s.apply_op(w, op)?;
    }
    if desc.entries.is_empty() {
        // A free/reset with no tokens still has to drop that slot's drafter cache.
        if let Some(d) = drafter {
            sync_drafter(d, &desc.ops);
        }
        return Ok(None);
    }
    Ok(Some(execute_step(w, s, comm, drafter, &mut desc.entries, &desc.ops, sampler)?))
}

/// Drop drafter slot state when the target frees or resets that slot, and copy it for a fork
/// (w26). Both ranks call this with the same op list, in list order (a fork reads its source
/// before a later op of the same list frees it), so the drafter's per-slot cache stays aligned
/// with the session.
pub fn sync_drafter(drafter: &mut dyn Drafter, ops: &[StepOp]) {
    for op in ops {
        match *op {
            StepOp::Reset { slot } | StepOp::Free { slot } => drafter.reset(slot),
            StepOp::Fork { slot, src, pos } => drafter.fork(slot, src, pos as usize),
            _ => {}
        }
    }
}

/// w27: every multi-token entry that is not a verify (a server prefill chunk) keeps a lean
/// rollback log: the rollbacks a prefill chunk can see are to its start and to its last
/// position (see `Seq::begin_step` and the w27 rollback-target test). Verify entries keep the
/// full log (a rejected draft rolls back anywhere inside). Armed right before the forward on
/// every rank from the broadcast entries, so every rank keeps the same log.
fn arm_lean_logs(s: &mut Session, entries: &[BatchEntry]) {
    if !s.lean_step_log {
        return;
    }
    for e in entries {
        if !e.verify && e.tokens.len() > 1 {
            s.arm_lean_log(e.slot);
        }
    }
}

/// Verify spans in the head's order (entries by ascending slot, empty entries dropped, as
/// `forward` builds them): (slot, tokens, samples). The sampled-position mask and the split of
/// the head's candidate rows both follow it.
fn verify_spans(entries: &[BatchEntry], prepared: &[Prepared]) -> Vec<(u32, usize, bool)> {
    let mut spans: Vec<(u32, usize, bool)> = entries
        .iter()
        .filter(|e| e.verify && !e.tokens.is_empty())
        .map(|e| (e.slot, e.tokens.len(), prepared.iter().any(|p| p.slot == e.slot && p.sample)))
        .collect();
    spans.sort_by_key(|sp| sp.0);
    spans
}

/// One server/worker step. With no [`StepOp::SpecDraft`], this is `step_mixed` and nothing else.
/// Otherwise every rank drafts (lockstep), verifies, then rolls back rejected tokens.
/// `sampler`: rank 0's request samplers for sampled spec sequences (None on workers).
pub fn execute_step(w: &Weights, s: &mut Session, comm: &mut dyn Comm, mut drafter: Option<&mut dyn Drafter>, entries: &mut [BatchEntry], ops: &[StepOp], sampler: Option<&mut dyn SpecSampler>) -> Result<(StepOut, Vec<VerifyCommit>)> {
    if let Some(d) = drafter.as_deref_mut() {
        sync_drafter(d, ops);
    }
    let needs = ops.iter().any(|op| matches!(op, StepOp::SpecDraft { .. }));
    if !needs {
        arm_lean_logs(s, entries);
        let out = w.step_mixed(entries, s, comm);
        return Ok((out, Vec::new()));
    }
    let drafter = drafter.context("spec draft on a rank with no drafter")?;
    let solo_bonus = broadcast_solo(s, comm);
    s.phases.steps += 1;
    let t_d = std::time::Instant::now();
    let prepared = prepare_drafts(s, comm, drafter, entries, ops)?;
    s.phases.draft_ns += elapsed_ns(t_d);
    let any_verify = entries.iter().any(|e| e.verify);
    // Sampled verify positions get the plain candidate row from the head. Every rank builds
    // the same mask from the broadcast ops, so the head's gather has the same length everywhere.
    let spans = verify_spans(entries, &prepared);
    s.verify_cands.clear();
    s.verify_sample = if spans.iter().any(|sp| sp.2) { spans.iter().flat_map(|&(_, n, smp)| std::iter::repeat(smp).take(n)).collect() } else { Vec::new() };
    s.spec_time = any_verify;
    let t0 = std::time::Instant::now();
    arm_lean_logs(s, entries);
    let out = w.step_mixed(entries, s, comm);
    let step_ns = elapsed_ns(t0);
    // The head consumed the mask (or no verify ran); never let it reach a later step.
    s.verify_sample.clear();
    let mut flat_rows = std::mem::take(&mut s.verify_cands).into_iter();
    let mut rows: Vec<(u32, Vec<Vec<(f32, u32)>>)> = Vec::new();
    for &(slot, n, smp) in &spans {
        if smp {
            let r: Vec<Vec<(f32, u32)>> = flat_rows.by_ref().take(n).collect();
            if r.len() != n {
                bail!("verify head returned {} sampled rows for slot {slot}'s {n} tokens", r.len());
            }
            rows.push((slot, r));
        }
    }
    // One sequence: this is its verify (or its solo, when every draft came back empty).
    let verify_ns = step_ns;
    if !any_verify {
        s.phases.solo_ns += step_ns;
    }
    let (fwd, head, feat) = take_spec_split(s);
    s.phases.fwd_ns += fwd;
    s.phases.head_ns += head;
    s.phases.feat_ns += feat;
    let commits = commit_drafts(w, s, comm, drafter, &prepared, &out, verify_ns, solo_bonus, &rows, sampler)?;
    // w24: a draft call consumed each spec sequence's features up to its anchor; drop the rows
    // no later draft can read (same rule and state on every rank).
    for p in &prepared {
        s.prune_features(p.slot);
    }
    Ok((out, commits))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::comm::{Comm, Solo, ThreadComm};
    use crate::model::session::{SPEC_CLIP_HI, SPEC_MAX_GAMMA};
    use crate::model::batch_test::tiny;
    use crate::model::{BatchEntry, DraftDraw, Session, SpecCopy, StepDesc, StepOp};
    use crate::pool::Pool;

    fn session(w: &Weights, threads: usize) -> Session {
        let n = threads.max(1);
        let mut s = Session::new(w, 64, Pool::new(n, None));
        s.threads_decode = n;
        s.threads_batch = n;
        s
    }

    fn feed(w: &Weights, s: &mut Session, comm: &mut dyn Comm, slot: u32, toks: &[u32], want: bool) -> StepOut {
        w.step_mixed(&[BatchEntry { slot, tokens: toks.to_vec(), want_logits: want, verify: false }], s, comm)
    }

    fn plain(w: &Weights, prompt: &[u32], n_gen: usize, threads: usize) -> (Vec<u32>, u128) {
        let mut s = session(w, threads);
        let mut comm = Solo;
        let mut last = feed(w, &mut s, &mut comm, 0, prompt, true).best.1;
        let mut out = Vec::new();
        for _ in 0..n_gen {
            out.push(last);
            if last == w.cfg.eos {
                break;
            }
            last = feed(w, &mut s, &mut comm, 0, &[last], true).best.1;
        }
        let fp = s.state_fp(0);
        (out, fp)
    }

    fn spec_run(w: &Weights, prompt: &[u32], n_gen: usize, threads: usize, tk: [f64; 6], drafter: &mut dyn Drafter) -> (Vec<u32>, u128, String) {
        let mut s = session(w, threads);
        s.spec_tk = tk;
        let mut comm = Solo;
        let last = feed(w, &mut s, &mut comm, 0, prompt, true).best.1;
        let out = generate(w, &mut s, &mut comm, drafter, 0, last, n_gen).unwrap();
        (out, s.state_fp(0), s.spec_report())
    }

    #[test]
    fn ngram_longest_suffix_and_parallel_scan_agree() {
        let ctx = [1u32, 2, 3, 4, 1, 2, 3];
        assert_eq!(ngram_propose(&ctx, 3, None), vec![4, 1, 2]);
        assert_eq!(ngram_propose(&[1, 2, 3, 1, 2], 2, None), vec![3, 1]);
        assert_eq!(ngram_propose(&[7, 7, 7, 7], 4, None), vec![7]);
        assert!(ngram_propose(&[1, 2, 3], 2, None).is_empty());
        let mut long = Vec::new();
        for i in 0..3000u32 {
            long.push(i % 17);
        }
        long.extend_from_slice(&[4, 5, 6, 4, 5, 6]);
        let serial = ngram_propose(&long, 4, None);
        let pool = Pool::new(4, None);
        let parallel = ngram_propose(&long, 4, Some(&pool));
        assert_eq!(serial, parallel);
        assert_eq!(serial, vec![4, 5, 6]);
    }

    #[test]
    fn gamma_policy_picks_the_faster_expected_rate() {
        let st = SeqSpec::default();
        // Prior a_i = 0.5. g0 = 1/100, g1 = 1.5/130, g2 = 1.75/160. g1 wins.
        assert_eq!(choose_gamma(&st, &[0.0, 100.0, 130.0, 160.0, 190.0, 220.0]), 1);
        assert_eq!(choose_gamma(&st, &[0.0, 100.0, 100.0, 100.0, 100.0, 100.0]), 4);
        assert_eq!(choose_gamma(&st, &[0.0, 10.0, 1.0e9, 1.0e9, 1.0e9, 1.0e9]), 0);
        assert_eq!(choose_gamma(&st, &[0.0; 6]), 0);
        let mut learned = st;
        learned.accept_n = [0; 7];
        learned.accept_d = [100, 100, 100, 100, 0, 0, 0];
        assert_eq!(choose_gamma(&learned, &[0.0, 100.0, 1.0e9, 1.0e9, 1.0e9, 1.0e9]), 0);
        let mut one_miss = SeqSpec::default();
        one_miss.accept_n = [0; 7];
        one_miss.accept_d = [1, 0, 0, 0, 0, 0, 0];
        assert!(
            choose_gamma(&one_miss, &[0.0, 132.8, 165.6, 196.8, 235.7, 274.6]) >= 1,
            "smoothed policy should draft again after a single miss"
        );
        let mut stuck = SeqSpec::default();
        stuck.plain_streak = 12;
        assert_eq!(choose_gamma(&stuck, &[0.0, 100.0, 130.0, 160.0, 190.0, 220.0]), 2);
        // High DSpark acceptance, flat 15 ms draft, verify ~= t(k): gamma lands in 2..=4.
        let mut hot = SeqSpec::default();
        hot.accept_n = [80, 64, 0, 0, 0, 0, 0];
        hot.accept_d = [100, 80, 0, 0, 0, 0, 0];
        hot.draft_body_ms = 15.0 * 20.0;
        hot.draft_body_n = 20;
        let hot_g = choose_gamma(&hot, &[0.0, 132.8, 162.0, 188.0, 220.0, 250.0]);
        assert!((2..=4).contains(&hot_g), "high acceptance should draft a block, got gamma {hot_g}");
        // Drafting that is slower than the tokens it buys drops back to plain decode.
        let mut cold = SeqSpec::default();
        cold.accept_n = [0; 7];
        cold.accept_d = [40, 40, 40, 40, 0, 0, 0];
        cold.draft_ms = 40.0 * 10.0;
        cold.draft_n = 10;
        assert_eq!(choose_gamma(&cold, &[0.0, 100.0, 130.0, 160.0, 190.0, 220.0]), 0);
        let tk = parse_spec_tk("10,20,30,40");
        assert!(tk[5] > tk[4]);
        let tk5 = parse_spec_tk("10,20,30,40,55");
        assert_eq!(tk5[5], 55.0);
    }

    #[test]
    fn context_lookup_and_copy_cut() {
        // Suffix [3, 4, 5] occurred at 2..5; the continuation is what followed it.
        let ctx = [9u32, 1, 3, 4, 5, 6, 7, 8, 2, 3, 4, 5];
        assert_eq!(context_lookup(&ctx, 8, 7), (3, vec![6, 7, 8, 2, 3, 4, 5]));
        assert_eq!(context_lookup(&ctx, 2, 3), (2, vec![6, 7, 8]));
        assert_eq!(context_lookup(&[1, 2, 3], 8, 7), (0, Vec::new()));
        // The rightmost earlier copy wins.
        assert_eq!(context_lookup(&[5, 1, 5, 2, 5], 8, 1), (1, vec![2]));
        assert_eq!(agreement(&[6, 7, 8], &[6, 7, 9, 1]), 2);
        assert_eq!(agreement(&[], &[6]), 0);
        // Full agreement verifies all 7; partial at least the agreeing prefix; none: the base.
        assert_eq!(copy_cut(2, 7, 7), 7);
        assert_eq!(copy_cut(2, 5, 7), 5);
        assert_eq!(copy_cut(4, 2, 7), 4);
        assert_eq!(copy_cut(0, 0, 7), 0);
        assert_eq!(copy_cut(3, 0, 7), 3);
        assert_eq!(copy_cut(3, 7, 4), 4, "never more than drafted");
        // Copy run: the longest suffix seen earlier, any length up to the cap.
        assert_eq!(copy_run(&ctx, 64), 3);
        assert_eq!(copy_run(&ctx, 2), 2);
        assert_eq!(copy_run(&[1, 2, 3], 64), 0);
        let long: Vec<u32> = (0..40).chain(0..30).collect();
        assert_eq!(copy_run(&long, 64), 30);
        assert_eq!(copy_run(&long, 16), 16);
        // The suffix's last token at the very front of the context (an occurrence ending at 0).
        assert_eq!(copy_run(&[7, 1, 7], 64), 1);
    }

    #[test]
    fn winsorized_costs_bound_one_stall() {
        let tk = parse_spec_tk("133.7,164.8,193.3,230.5,274.5");
        let mut st = SeqSpec::default();
        st.accept_n = [60, 40, 30, 20, 0, 0, 0];
        st.accept_d = [80, 50, 35, 22, 0, 0, 0];
        for i in 0..40u64 {
            let k = (i % 4) as usize + 1;
            let ms = 130.0 + 50.0 * (k - 1) as f64;
            st.book(k - 1, k - 1, (k - 1).min(1), 22_000_000, (ms * 1e6) as u64);
        }
        let before = (choose_gamma(&st, &tk), st.verify_ref(4).unwrap());
        // One verify of 4 tokens stalls for 2 s (network hiccup, a neighbour's build).
        st.book(3, 3, 1, 22_000_000, 2_000_000_000);
        let after = st.verify_ref(4).unwrap();
        let n = st.verify_n[4] as f64;
        assert!(after - before.1 <= (SPEC_CLIP_HI - 1.0) * before.1 / n + 1e-9, "one stall moved t(4) {} -> {after}", before.1);
        assert_eq!(choose_gamma(&st, &tk), before.0, "robust policy changed its choice after one stall");
        // The raw mean (main's policy) absorbs the whole stall.
        assert!(st.verify_ms[4] / n > before.1 + 100.0);
        // A real shift still moves the estimate: 30 steps at +40% climb most of the way.
        for _ in 0..30 {
            st.book(3, 3, 1, 22_000_000, (280.0 * 1.4 * 1e6) as u64);
        }
        assert!(st.verify_ref(4).unwrap() > 280.0 * 1.25, "winsorized estimate did not follow a real shift");
    }

    #[test]
    fn copy_extension_two_ranks_matches_plain() {
        // Build a prompt whose first generated token repeats an earlier 4-gram, so the context
        // lookup fires at the first step: prepend [last 3 prompt tokens, next token] and iterate
        // until the model's next token is stable.
        let base = [1u32, 3, 5, 7, 9, 2, 4, 6, 8, 3, 5];
        let next_of = |p: &[u32]| {
            let comms = ThreadComm::group(2);
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::scope(|scope| {
                for mut comm in comms {
                    let tx = tx.clone();
                    scope.spawn(move || {
                        let w = tiny(comm.rank(), 2);
                        let mut s = session(&w, 2);
                        tx.send(feed(&w, &mut s, &mut comm, 0, p, true).best.1).unwrap();
                    });
                }
            });
            drop(tx);
            rx.recv().unwrap()
        };
        let mut prompt = base.to_vec();
        let mut f = next_of(&prompt);
        let mut stable = false;
        for _ in 0..30 {
            let n = base.len();
            prompt = [&base[n - 3..], &[f], &base[..]].concat();
            let g = next_of(&prompt);
            if g == f {
                stable = true;
                break;
            }
            f = g;
        }
        assert!(stable, "no stable prompt");
        let mut ctx = prompt.clone();
        ctx.push(f);
        assert!(context_lookup(&ctx, COPY_LOOKUP_N, SPEC_MAX_GAMMA).0 >= COPY_MIN_MATCH);
        let prompt = &prompt[..];
        let n_gen = 12usize;
        let tk = [0.0, 40.0, 40.0, 40.0, 40.0, 40.0];
        let run = |spec: bool| {
            let comms = ThreadComm::group(2);
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::scope(|scope| {
                for mut comm in comms {
                    let tx = tx.clone();
                    scope.spawn(move || {
                        let w = tiny(comm.rank(), 2);
                        let mut s = session(&w, 2);
                        s.spec_tk = tk;
                        let last = feed(&w, &mut s, &mut comm, 0, prompt, true).best.1;
                        let out = if spec {
                            let mut dr = NgramDrafter::new();
                            generate(&w, &mut s, &mut comm, &mut dr, 0, last, n_gen).unwrap()
                        } else {
                            let mut out = Vec::new();
                            let mut pending = last;
                            for _ in 0..n_gen {
                                out.push(pending);
                                if pending == w.cfg.eos {
                                    break;
                                }
                                pending = feed(&w, &mut s, &mut comm, 0, &[pending], true).best.1;
                            }
                            out
                        };
                        tx.send((comm.rank(), out, s.state_fp(0), s.seq_spec(0).gamma_hist[SPEC_MAX_GAMMA])).unwrap();
                    });
                }
            });
            drop(tx);
            let mut rows: Vec<(usize, Vec<u32>, u128, u64)> = rx.try_iter().collect();
            rows.sort_by_key(|r| r.0);
            rows
        };
        let plain = run(false);
        let spec = run(true);
        assert_eq!(spec[0].1, spec[1].1, "ranks diverged");
        assert_eq!(spec[0].1, plain[0].1, "copy extension changed the output");
        assert_eq!((spec[0].2, spec[1].2), (plain[0].2, plain[1].2), "cache state differs from plain");
        assert_eq!(spec[0].1[0], f);
        assert!(spec[0].3 > 0, "no wide (gamma 7) step was taken");
    }

    #[test]
    fn gamma0_matches_plain_tokens_and_state() {
        let w = tiny(0, 1);
        let prompt = [1u32, 2, 3, 4, 5, 6, 7, 8];
        let (a, fa) = plain(&w, &prompt, 10, 2);
        let mut dr = NgramDrafter::new();
        // t(3) unpriced: no plain-streak probe (it needs a gamma-2 price), so every step is plain.
        let tk = [0.0, 10.0, 1.0e9, 0.0, 1.0e9, 1.0e9];
        let (b, fb, report) = spec_run(&w, &prompt, 10, 2, tk, &mut dr);
        assert_eq!(a, b);
        assert_eq!(fa, fb);
        assert!(report.contains("gamma 0:"));
        assert!(report.contains(" 1:0 "));
    }

    #[test]
    fn ngram_spec_matches_plain_tokens_and_state() {
        let w = tiny(0, 1);
        let prompt = [1u32, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3];
        let (a, fa) = plain(&w, &prompt, 12, 3);
        let mut dr = NgramDrafter::new();
        let tk = [0.0, 100.0, 100.0, 100.0, 100.0, 100.0];
        let (b, fb, report) = spec_run(&w, &prompt, 12, 3, tk, &mut dr);
        assert_eq!(a, b, "spec-on tokens diverged");
        assert_eq!(fa, fb, "spec-on state diverged");
        assert!(report.contains("gamma") && !report.contains(" 1:0 2:0 3:0 4:0"), "expected a non-zero draft gamma, report:\n{report}");
    }

    #[test]
    fn verify_head_matches_solo_argmax_and_greedy_head() {
        let w = tiny(0, 1);
        let prompt = [2u32, 4, 6, 8, 1, 3, 5];
        let seeds = [3u32, 9, 11, 14];
        for threads in [1usize, 3] {
            let mut solo = session(&w, threads);
            let mut comm = Solo;
            feed(&w, &mut solo, &mut comm, 0, &prompt, false);
            let mut expect = Vec::new();
            for &t in &seeds {
                expect.push(feed(&w, &mut solo, &mut comm, 0, &[t], true).best);
            }
            let mut wide = session(&w, threads);
            let mut comm = Solo;
            feed(&w, &mut wide, &mut comm, 0, &prompt, false);
            let o = w.step_mixed(&[BatchEntry { slot: 0, tokens: seeds.to_vec(), want_logits: false, verify: true }], &mut wide, &mut comm);
            let pb = &o.per_seq[0].pos_best;
            assert_eq!(pb.len(), seeds.len());
            for (i, (got, exp)) in pb.iter().zip(&expect).enumerate() {
                assert_eq!(got.1, exp.1, "token {i} threads {threads}");
                assert_eq!(got.0.to_bits(), exp.0.to_bits(), "logit {i}");
            }
        }
        let mut greedy = session(&w, 1);
        greedy.greedy_head = true;
        let mut full = session(&w, 1);
        let mut comm = Solo;
        let g = feed(&w, &mut greedy, &mut comm, 0, &prompt, true).best;
        let mut comm = Solo;
        let f = feed(&w, &mut full, &mut comm, 0, &prompt, true).best;
        let mut v = session(&w, 1);
        let mut comm = Solo;
        let o = w.step_mixed(&[BatchEntry { slot: 0, tokens: prompt.to_vec(), want_logits: false, verify: true }], &mut v, &mut comm);
        let last = *o.per_seq[0].pos_best.last().unwrap();
        assert_eq!(g.1, f.1);
        assert_eq!(last.1, g.1);
        assert_eq!(last.0.to_bits(), g.0.to_bits());
    }

    #[test]
    fn partial_accept_rolls_back_to_the_kept_prefix() {
        let w = tiny(0, 1);
        let prompt = [1u32, 2, 3, 4, 5, 6, 7, 8, 9];
        let mut scout = session(&w, 2);
        let mut comm = Solo;
        let t0 = feed(&w, &mut scout, &mut comm, 0, &prompt, true).best.1;
        let t1 = feed(&w, &mut scout, &mut comm, 0, &[t0], true).best.1;
        let t2 = feed(&w, &mut scout, &mut comm, 0, &[t1], true).best.1;
        let bad = [0u32, 1, 2, 3].into_iter().find(|&t| t != t2).unwrap();

        let mut spec = session(&w, 2);
        let mut comm = Solo;
        feed(&w, &mut spec, &mut comm, 0, &prompt, false);
        let start = spec.pos_of(0);
        let verify = [t0, t1, bad];
        let o = w.step_mixed(&[BatchEntry { slot: 0, tokens: verify.to_vec(), want_logits: false, verify: true }], &mut spec, &mut comm);
        let pb = &o.per_seq[0].pos_best;
        assert_eq!(pb[0].1, t1);
        assert_eq!(pb[1].1, t2);
        assert_ne!(pb[1].1, bad);
        let n = match_prefix(pb, &[t1, bad]);
        assert_eq!(n, 1);
        spec.apply_op(&w, &StepOp::Rollback { slot: 0, pos: (start + 1 + n) as u32 }).unwrap();

        let mut clean = session(&w, 2);
        let mut comm = Solo;
        feed(&w, &mut clean, &mut comm, 0, &prompt, false);
        feed(&w, &mut clean, &mut comm, 0, &[t0], false);
        feed(&w, &mut clean, &mut comm, 0, &[t1], false);
        assert_eq!(spec.state_fp(0), clean.state_fp(0));
        assert_eq!(spec.tokens_of(0), clean.tokens_of(0));
        let mut comm = Solo;
        let next_s = feed(&w, &mut spec, &mut comm, 0, &[9], true).best;
        let mut comm = Solo;
        let next_c = feed(&w, &mut clean, &mut comm, 0, &[9], true).best;
        assert_eq!(next_s.1, next_c.1);
        assert_eq!(next_s.0.to_bits(), next_c.0.to_bits());
    }

    #[test]
    fn scripted_drafter_partial_and_full_accept_match_plain() {
        let w = tiny(0, 1);
        let prompt = [4u32, 5, 6, 7, 8, 9, 10, 11];
        let (plain_toks, plain_fp) = plain(&w, &prompt, 8, 2);
        struct Script {
            toks: Vec<u32>,
            saw: Vec<usize>,
        }
        impl Drafter for Script {
            fn draft(&mut self, _: &mut Session, _: &mut dyn Comm, _: u32, _: u32, gamma: usize) -> Vec<u32> {
                self.toks.iter().copied().take(gamma).collect()
            }
            fn accept(&mut self, _: u32, n: usize, _: u32) {
                self.saw.push(n);
            }
            fn reset(&mut self, _: u32) {}
        }
        let mut bad = Script { toks: vec![31, 30, 29], saw: Vec::new() };
        let tk = [0.0, 50.0, 50.0, 50.0, 50.0, 50.0];
        let (got, fp, _) = spec_run(&w, &prompt, 8, 2, tk, &mut bad);
        assert_eq!(got, plain_toks);
        assert_eq!(fp, plain_fp);
        if plain_toks.len() > 2 && plain_toks[0] != w.cfg.eos {
            assert!(!bad.saw.is_empty(), "drafter was never told the verify result");
        }

        struct Oracle {
            seq: Vec<u32>,
            cur: usize,
        }
        impl Drafter for Oracle {
            fn draft(&mut self, _: &mut Session, _: &mut dyn Comm, _: u32, _: u32, gamma: usize) -> Vec<u32> {
                let start = self.cur + 1;
                if start >= self.seq.len() {
                    return Vec::new();
                }
                let end = (start + gamma).min(self.seq.len());
                self.seq[start..end].to_vec()
            }
            fn accept(&mut self, _: u32, n: usize, _: u32) {
                self.cur += 1 + n;
            }
            fn reset(&mut self, _: u32) {}
        }
        let mut oracle = Oracle { seq: plain_toks.clone(), cur: 0 };
        let (got, fp, report) = spec_run(&w, &prompt, 8, 2, tk, &mut oracle);
        assert_eq!(got, plain_toks);
        assert_eq!(fp, plain_fp);
        assert!(report.contains("spec accept") || report.contains("gamma 0:"), "{report}");
    }

    #[test]
    fn mixed_spec_and_plain_step_matches_solo() {
        let w = tiny(0, 1);
        let a = [1u32, 2, 3, 4, 5];
        let b = [8u32, 7, 6, 5, 4];
        let mut solo_a = session(&w, 2);
        let mut comm = Solo;
        let next_a = feed(&w, &mut solo_a, &mut comm, 0, &a, true).best.1;
        let after = feed(&w, &mut solo_a, &mut comm, 0, &[next_a], true);
        let mut solo_b = session(&w, 2);
        let mut comm = Solo;
        let next_b = feed(&w, &mut solo_b, &mut comm, 0, &b, true).best.1;
        let b_pack = feed(&w, &mut solo_b, &mut comm, 0, &[next_b], true);

        let mut mixed = session(&w, 2);
        mixed.alloc_slot(&w);
        let mut comm = Solo;
        feed(&w, &mut mixed, &mut comm, 0, &a, false);
        feed(&w, &mut mixed, &mut comm, 1, &b, false);
        let mut entries = vec![
            BatchEntry { slot: 0, tokens: vec![next_a], want_logits: false, verify: true },
            BatchEntry { slot: 1, tokens: vec![next_b], want_logits: true, verify: false },
        ];
        let ops = vec![StepOp::SpecDraft { slot: 0, gamma: 2, keep: 8, copy: None, sample: false, draw: None }];
        struct Bad {
            avoid: u32,
        }
        impl Drafter for Bad {
            fn draft(&mut self, _: &mut Session, _: &mut dyn Comm, _: u32, _: u32, gamma: usize) -> Vec<u32> {
                let t = if self.avoid == 31 { 30 } else { 31 };
                vec![t; gamma]
            }
            fn accept(&mut self, _: u32, _: usize, _: u32) {}
            fn reset(&mut self, _: u32) {}
        }
        let (out, commits) = execute_step(&w, &mut mixed, &mut comm, Some(&mut Bad { avoid: after.best.1 }), &mut entries, &ops, None).unwrap();
        assert!(commits[0].extra.is_empty());
        let plain_b = out.per_seq.iter().find(|p| p.slot == 1).unwrap();
        assert_eq!(plain_b.best.1, b_pack.best.1);
        assert_eq!(plain_b.best.0.to_bits(), b_pack.best.0.to_bits());
        assert_eq!(plain_b.local_logits.len(), b_pack.local_logits.len());
        for (x, y) in plain_b.local_logits.iter().zip(&b_pack.local_logits) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
        // Slot 0 kept only next_a (the bad drafts were rolled back). Its next argmax is `after`.
        assert_eq!(commits[0].bonus, after.best.1);
        let mut cont = session(&w, 2);
        let mut comm = Solo;
        feed(&w, &mut cont, &mut comm, 0, &a, false);
        feed(&w, &mut cont, &mut comm, 0, &[next_a], false);
        assert_eq!(mixed.state_fp(0), cont.state_fp(0));
    }

    #[test]
    fn step_wire_roundtrip_keeps_verify_and_spec_draft() {
        let desc = StepDesc {
            ops: vec![StepOp::SpecDraft { slot: 3, gamma: 4, keep: 17, copy: None, sample: false, draw: None }, StepOp::Checkpoint { slot: 3 }],
            entries: vec![BatchEntry { slot: 3, tokens: vec![9], want_logits: false, verify: true }],
        };
        let head = desc.pack_head().unwrap();
        let mut back = StepDesc::unpack_head(&head).unwrap();
        back.fill_tokens(&desc.flat_tokens()).unwrap();
        assert!(matches!(back.ops[0], StepOp::SpecDraft { slot: 3, gamma: 4, keep: 17, copy: None, sample: false, draw: None }));
        assert!(back.entries[0].verify);
        assert!(!back.entries[0].want_logits);
        assert_eq!(back.entries[0].tokens, vec![9]);
    }

    /// Temperature-0 server emission: accepted drafts plus bonus (same path as `emit_piece` would see).
    fn server_emit_decode(
        w: &Weights,
        s: &mut Session,
        comm: &mut dyn Comm,
        drafter: &mut dyn Drafter,
        slot: u32,
        first: u32,
        n_gen: usize,
    ) -> Vec<u32> {
        let eos = w.cfg.eos;
        let mut out = Vec::new();
        if n_gen == 0 {
            return out;
        }
        out.push(first);
        if first == eos || out.len() >= n_gen {
            return out;
        }
        let mut next_tok = first;
        loop {
            if out.len() >= n_gen {
                break;
            }
            let room = n_gen - out.len();
            let gamma = choose_gamma(&s.seq_spec(slot), &s.spec_tk).min(room);
            if gamma == 0 {
                let o = w.step_mixed(&[one_token(slot, next_tok)], s, comm);
                s.note_acceptance(slot, 0, 0, 0, 0, 0);
                let t = pack_best(&o, slot).unwrap();
                if t == eos {
                    break;
                }
                if out.len() >= n_gen {
                    break;
                }
                out.push(t);
                next_tok = t;
                continue;
            }
            let mut entries = vec![BatchEntry { slot, tokens: vec![next_tok], want_logits: false, verify: true }];
            let ops = vec![StepOp::SpecDraft { slot, gamma: gamma as u32, keep: room as u32, copy: None, sample: false, draw: None }];
            let (_, commits) = execute_step(w, s, comm, Some(drafter), &mut entries, &ops, None).unwrap();
            let c = &commits[0];
            for &t in &c.extra {
                if out.len() >= n_gen {
                    return out;
                }
                if t == eos {
                    return out;
                }
                out.push(t);
            }
            if c.eos_stop || c.bonus == eos {
                break;
            }
            if out.len() >= n_gen {
                break;
            }
            out.push(c.bonus);
            next_tok = c.bonus;
        }
        out
    }

    #[test]
    fn verify_features_follow_the_committed_prefix() {
        let w = tiny(0, 1);
        let mut s = session(&w, 1);
        s.feat.enable(&[0, 1]);
        let mut comm = Solo;
        let prompt = [3u32, 5, 7];
        let t0 = feed(&w, &mut s, &mut comm, 0, &prompt, true).best.1;
        let start = s.pos_of(0);
        let _ = w.step_mixed(
            &[BatchEntry { slot: 0, tokens: vec![t0, t0.wrapping_add(1)], want_logits: false, verify: true }],
            &mut s,
            &mut comm,
        );
        assert!(s.feat.snapshot(0, start).is_some(), "anchor features");
        assert!(s.feat.snapshot(0, start + 1).is_some(), "accepted drafts need features or the next call is empty");
        s.apply_op(&w, &StepOp::Rollback { slot: 0, pos: (start + 1) as u32 }).unwrap();
        assert!(s.feat.snapshot(0, start).is_some(), "committed anchor stays");
        assert!(s.feat.snapshot(0, start + 1).is_none(), "rejected draft column rolls back");
    }

    #[test]
    fn solo_bonus_off_matches_on_and_plain() {
        let w = tiny(0, 1);
        let prompt = [2u32, 4, 6, 2, 4, 6, 8, 10];
        struct Echo {
            tok: u32,
        }
        impl Drafter for Echo {
            fn draft(&mut self, _: &mut Session, _: &mut dyn Comm, _: u32, _: u32, gamma: usize) -> Vec<u32> {
                vec![self.tok; gamma]
            }
            fn accept(&mut self, _: u32, _: usize, _: u32) {}
            fn reset(&mut self, _: u32) {}
        }
        let (plain_toks, plain_fp) = plain(&w, &prompt, 8, 2);
        let tk = [0.0, 80.0, 80.0, 80.0, 80.0, 80.0];
        let run = |solo: bool| {
            let mut s = session(&w, 2);
            s.feat.enable(&[0, 1]);
            s.spec_tk = tk;
            s.spec_solo_bonus = solo;
            let mut dr = Echo { tok: prompt[prompt.len() / 2] };
            let mut comm = Solo;
            let first = feed(&w, &mut s, &mut comm, 0, &prompt, true).best.1;
            let got = generate(&w, &mut s, &mut comm, &mut dr, 0, first, 8).unwrap();
            (got, s.state_fp(0))
        };
        let off = run(false);
        let on = run(true);
        assert_eq!(off.0, plain_toks, "solo off diverged from plain");
        assert_eq!(on.0, plain_toks, "solo on diverged from plain");
        assert_eq!(off.0, on.0);
        assert_eq!(off.1, plain_fp);
        assert_eq!(on.1, plain_fp);
        assert_eq!(off.1, on.1);
    }

    /// Drafter proposes prompt-echo tokens that verify might accept on a polluted wide batch;
    /// output must still match plain decode.
    #[test]
    fn adversarial_echo_drafter_matches_plain() {
        let w = tiny(0, 1);
        let prompt = [2u32, 4, 6, 2, 4, 6, 8, 10];
        let echo = prompt[prompt.len() / 2];
        struct Echo {
            tok: u32,
        }
        impl Drafter for Echo {
            fn draft(&mut self, _: &mut Session, _: &mut dyn Comm, _: u32, _: u32, gamma: usize) -> Vec<u32> {
                vec![self.tok; gamma]
            }
            fn accept(&mut self, _: u32, _: usize, _: u32) {}
            fn reset(&mut self, _: u32) {}
        }
        let (plain_toks, _) = plain(&w, &prompt, 10, 2);
        let tk = [0.0, 80.0, 80.0, 80.0, 80.0, 80.0];
        let mut s = session(&w, 2);
        s.feat.enable(&[0, 1]);
        s.spec_tk = tk;
        let mut dr = Echo { tok: echo };
        let mut comm = Solo;
        let first = feed(&w, &mut s, &mut comm, 0, &prompt, true).best.1;
        let got = generate(&w, &mut s, &mut comm, &mut dr, 0, first, 10).unwrap();
        assert_eq!(got, plain_toks);
    }

    #[test]
    fn server_emit_matches_plain_and_generate() {
        let w = tiny(0, 1);
        let prompt = [1u32, 2, 3, 1, 2, 3, 4, 5, 6, 7];
        let (plain_toks, _) = plain(&w, &prompt, 14, 2);
        let tk = parse_spec_tk("100,100,100,100");
        let mut dr = NgramDrafter::new();
        let (gen_toks, _, _) = spec_run(&w, &prompt, 14, 2, tk, &mut dr);
        assert_eq!(plain_toks, gen_toks, "generate baseline");
        let mut s = session(&w, 2);
        s.spec_tk = tk;
        let mut comm = Solo;
        let first = feed(&w, &mut s, &mut comm, 0, &prompt, true).best.1;
        let mut dr2 = NgramDrafter::new();
        let server_toks = server_emit_decode(&w, &mut s, &mut comm, &mut dr2, 0, first, 14);
        assert_eq!(plain_toks, server_toks, "server-style emission diverged");
    }

    #[test]
    fn copy_op_wire_roundtrip_and_copy_verify() {
        let copy = SpecCopy { base: 3, cont: vec![11, 12, 13, 14, 15, 16, 17, 18, 19], free: false, ext: true, trust: false };
        let desc = StepDesc {
            ops: vec![
                StepOp::SpecDraft { slot: 2, gamma: 7, keep: 300_000, copy: Some(copy.clone()), sample: false, draw: None },
                StepOp::SpecDraft { slot: 5, gamma: 0, keep: 9, copy: Some(SpecCopy { base: 0, cont: vec![4, 5], free: true, ext: false, trust: false }), sample: false, draw: None },
                StepOp::SpecDraft { slot: 6, gamma: 2, keep: 40, copy: None, sample: false, draw: None },
            ],
            entries: vec![
                BatchEntry { slot: 2, tokens: vec![9], want_logits: false, verify: true },
                BatchEntry { slot: 5, tokens: vec![8], want_logits: false, verify: true },
                BatchEntry { slot: 7, tokens: vec![1, 2, 3], want_logits: true, verify: false },
            ],
        };
        let head = desc.pack_head().unwrap();
        let toks = desc.flat_tokens();
        assert_eq!(toks.len(), 5 + 9 + 2);
        let mut back = StepDesc::unpack_head(&head).unwrap();
        back.fill_tokens(&toks).unwrap();
        // keep is clamped to 17 bits on the wire; the cut can never reach it.
        assert_eq!(back.ops[0], StepOp::SpecDraft { slot: 2, gamma: 7, keep: crate::model::session::SPEC_COPY_MAX_KEEP, copy: Some(copy.clone()), sample: false, draw: None });
        assert_eq!(back.ops[1], desc.ops[1]);
        assert_eq!(back.ops[2], desc.ops[2]);
        assert_eq!(back.entries[2].tokens, vec![1, 2, 3]);
        // Full agreement with ext appends the continuation; partial agreement cuts.
        let d7 = [11u32, 12, 13, 14, 15, 16, 17];
        assert_eq!(copy_verify(&d7, &copy), (copy.cont.clone(), 7));
        assert_eq!(copy_verify(&[11, 12, 99, 1, 1, 1, 1], &copy), (vec![11, 12, 99], 2));
        assert_eq!(copy_verify(&[11, 12, 13, 14, 15, 99, 1], &copy), (vec![11, 12, 13, 14, 15], 5));
        let w14 = SpecCopy { ext: false, ..copy.clone() };
        let trusting = SpecCopy { trust: true, ..w14.clone() };
        assert_eq!(copy_verify(&[11, 12, 99, 1, 1, 1, 1], &trusting), (vec![11, 12, 99, 1, 1, 1, 1], 2));
        assert_eq!(copy_verify(&[99, 1, 1, 1, 1, 1, 1], &trusting), (vec![99, 1, 1], 0), "no agreement: the base");
        assert_eq!(copy_verify(&d7, &w14), (d7.to_vec(), 7));
        let free = SpecCopy { base: 0, cont: vec![4, 5, 6], free: true, ext: false, trust: false };
        assert_eq!(copy_verify(&[], &free), (vec![4, 5, 6], 3));
        // Planning: no match, a wide plan, a longer plan, a free plan after full copy steps.
        let tk = [0.0, 40.0, 40.0, 40.0, 40.0, 40.0];
        let st = SeqSpec::default();
        let cont: Vec<u32> = (100..115).collect();
        let w16 = CopyOpts { max_k: 16, free_after: 2, free_match: 6, ext_after: 0, ext_run: 0, trust: false };
        assert!(plan_spec(POLICY_DEFAULT, &st, &tk, (3, &cont), 3, 20, &w16).1.is_none());
        let (g, c) = plan_spec(POLICY_DEFAULT, &st, &tk, (5, &cont), 5, 20, &CopyOpts::W14);
        assert_eq!((g, c.as_ref().unwrap().cont.len(), c.as_ref().unwrap().ext), (7, 7, false));
        let (g, c) = plan_spec(POLICY_DEFAULT, &st, &tk, (5, &cont), 5, 20, &w16);
        assert_eq!((g, c.as_ref().unwrap().cont.len(), c.as_ref().unwrap().ext), (7, 15, true));
        let (g, c) = plan_spec(POLICY_DEFAULT, &st, &tk, (5, &cont), 5, 10, &w16);
        assert_eq!((g, c.as_ref().unwrap().cont.len()), (7, 10), "cap bounds the continuation");
        let mut hot = st;
        hot.copy_full = 2;
        let (g, c) = plan_spec(POLICY_DEFAULT, &hot, &tk, (8, &cont), 8, 20, &w16);
        assert_eq!((g, c.as_ref().unwrap().free, c.as_ref().unwrap().cont.len()), (0, true, 15));
        assert!(!plan_spec(POLICY_DEFAULT, &hot, &tk, (5, &cont), 5, 20, &w16).1.unwrap().free, "free needs the longer match");
        assert!(plan_spec(POLICY_MAIN, &hot, &tk, (8, &cont), 8, 20, &w16).1.is_none(), "main's policy has no copy extension");
        assert_eq!(plan_width(7, &Some(SpecCopy { base: 1, cont: cont.clone(), free: false, ext: true, trust: false })), 15);
    }

    /// Proposes the context continuation (longest suffix up to 8 tokens, like rank 0's lookup),
    /// else the n-gram proposal. A pure function of the slot's tokens, so bit-identical on every
    /// rank; it agrees with the copy data whenever the continuation is long enough, which drives
    /// the longer-verify and free-draft paths.
    struct CtxDrafter;

    impl Drafter for CtxDrafter {
        fn draft(&mut self, s: &mut Session, _: &mut dyn Comm, slot: u32, last: u32, gamma: usize) -> Vec<u32> {
            let mut ctx = s.tokens_of(slot);
            ctx.push(last);
            let (n, cont) = context_lookup(&ctx, COPY_LOOKUP_N, gamma);
            if n >= 1 && !cont.is_empty() {
                return cont;
            }
            ngram_propose(&ctx, gamma, None)
        }
        fn accept(&mut self, _: u32, _: usize, _: u32) {}
        fn reset(&mut self, _: u32) {}
    }

    /// Greedy plain decode on `nranks` ThreadComm ranks: the first `n_gen` tokens (eos ends it).
    fn plain_ranks(nranks: usize, prompt: &[u32], n_gen: usize) -> Vec<u32> {
        let comms = ThreadComm::group(nranks);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            for mut comm in comms {
                let tx = tx.clone();
                scope.spawn(move || {
                    let w = tiny(comm.rank(), nranks);
                    let mut s = session(&w, 2);
                    let mut pending = feed(&w, &mut s, &mut comm, 0, prompt, true).best.1;
                    let mut out = Vec::new();
                    while out.len() < n_gen {
                        out.push(pending);
                        if pending == w.cfg.eos {
                            break;
                        }
                        pending = feed(&w, &mut s, &mut comm, 0, &[pending], true).best.1;
                    }
                    tx.send((comm.rank(), out)).unwrap();
                });
            }
        });
        drop(tx);
        let mut rows: Vec<(usize, Vec<u32>)> = rx.try_iter().collect();
        rows.sort_by_key(|r| r.0);
        assert!(rows.iter().all(|r| r.1 == rows[0].1), "plain ranks diverged");
        rows.swap_remove(0).1
    }

    /// A prompt whose first generated token continues an earlier 4-gram (as in the generate copy
    /// test), so the context lookup fires with an 11+-token continuation at the first step.
    fn copy_prompt(nranks: usize) -> Vec<u32> {
        let base = [1u32, 3, 5, 7, 9, 2, 4, 6, 8, 3, 5, 10, 12, 14];
        let first = |p: &[u32]| plain_ranks(nranks, p, 1)[0];
        let mut a = base.to_vec();
        let mut f = first(&a);
        for _ in 0..30 {
            let n = base.len();
            a = [&base[n - 3..], &[f], &base[..]].concat();
            let g = first(&a);
            if g == f {
                break;
            }
            f = g;
        }
        a
    }

    /// Per-rank state fingerprint after feeding `toks` one token at a time (the plain cache).
    fn plain_fp_ranks(nranks: usize, toks: &[u32]) -> Vec<u128> {
        let comms = ThreadComm::group(nranks);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            for mut comm in comms {
                let tx = tx.clone();
                scope.spawn(move || {
                    let w = tiny(comm.rank(), nranks);
                    let mut s = session(&w, 2);
                    for &t in toks {
                        feed(&w, &mut s, &mut comm, 0, &[t], false);
                    }
                    tx.send((comm.rank(), s.state_fp(0))).unwrap();
                });
            }
        });
        drop(tx);
        let mut rows: Vec<(usize, u128)> = rx.try_iter().collect();
        rows.sort_by_key(|r| r.0);
        rows.into_iter().map(|r| r.1).collect()
    }

    /// The server path with the copy extension, on 2 ranks (the tiny model's KV heads allow no
    /// more): rank 0 plans every step like `sched_loop` (`plan_spec_for`, `plan_width`, one
    /// `StepDesc` per step holding `SpecDraft` ops with copy data), runs its own descriptor, and
    /// ships the packed head + token payload to the worker, which decodes it and runs
    /// `apply_step` like `worker_once`. Mixed steps hold two greedy spec sequences, a one-token
    /// decode sequence and prefill chunks of a fourth. The worker gets different flags (no
    /// `spec_tk`, w14 copy options, main's policy, solo bonus on): any decision it took from its
    /// own state would change its collectives or its verify batch. Checks: every sequence emits
    /// exactly its plain greedy tokens; both ranks log the same commits and logits; every slot's
    /// cache equals the plain cache of the same token history on that rank; and rank 0 took
    /// wide, longer and free copy steps.
    #[test]
    fn server_steps_copy_extension_two_ranks_match_plain() {
        const NR: usize = 2;
        let n_gen = 48usize;
        let a = copy_prompt(NR);
        let prompts: Vec<Vec<u32>> = vec![a, vec![2, 4, 6, 2, 4, 6, 8, 10, 1, 3], vec![9, 8, 7, 6, 5, 4, 3, 2], vec![5, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9]];
        let spec = [true, true, false, false];
        let plains: Vec<Vec<u32>> = prompts.iter().map(|p| plain_ranks(NR, p, n_gen)).collect();
        let tk = [0.0, 40.0, 40.0, 40.0, 40.0, 40.0];
        let opts = CopyOpts { max_k: 16, free_after: 1, free_match: 4, ext_after: 0, ext_run: 0, trust: true };

        type StepLog = (Vec<(u32, Vec<u32>, u32)>, Vec<(u32, u32)>);
        let comms = ThreadComm::group(NR);
        let mut to_workers = Vec::new();
        let mut from_rank0 = Vec::new();
        for _ in 1..NR {
            let (t, r) = std::sync::mpsc::channel::<(Vec<u32>, Vec<u32>)>();
            to_workers.push(t);
            from_rank0.push(Some(r));
        }
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            for (r, mut comm) in comms.into_iter().enumerate() {
                let tx = tx.clone();
                let prompts = &prompts;
                let to_workers = if r == 0 { to_workers.clone() } else { Vec::new() };
                let inbox = if r == 0 { None } else { from_rank0[r - 1].take() };
                scope.spawn(move || {
                    let w = tiny(comm.rank(), NR);
                    let mut s = session(&w, 2);
                    for _ in 1..prompts.len() {
                        s.alloc_slot(&w);
                    }
                    if r == 0 {
                        s.spec_tk = tk;
                        s.spec_copy = opts;
                        s.spec_policy = POLICY_DEFAULT;
                    } else {
                        s.spec_tk = [0.0; 6];
                        s.spec_copy = CopyOpts::W14;
                        s.spec_policy = POLICY_MAIN;
                        s.spec_solo_bonus = true;
                    }
                    let mut dr = CtxDrafter;
                    let mut log: Vec<StepLog> = Vec::new();
                    let mut emitted: Vec<Vec<u32>> = vec![Vec::new(); prompts.len()];
                    let mut pending: Vec<Option<u32>> = vec![None; prompts.len()];
                    let mut fed = vec![0usize; prompts.len()];
                    let mut done = vec![false; prompts.len()];
                    // Prompts 0-2 are prefilled whole in the first step; prompt 3 in chunks of 3.
                    loop {
                        let mut desc = if r == 0 {
                            if done.iter().all(|&d| d) {
                                for t in &to_workers {
                                    t.send((vec![0], Vec::new())).unwrap();
                                }
                                break;
                            }
                            let mut ops = Vec::new();
                            let mut entries = Vec::new();
                            let mut left = 64usize;
                            for i in 0..prompts.len() {
                                let slot = i as u32;
                                if done[i] {
                                    continue;
                                }
                                if let Some(t) = pending[i] {
                                    let room = n_gen - emitted[i].len();
                                    let (g, copy) = if spec[i] && left > 1 { plan_spec_for(&s, slot, t, room.min(left - 1)) } else { (0, None) };
                                    if g == 0 && copy.is_none() {
                                        entries.push(BatchEntry { slot, tokens: vec![t], want_logits: true, verify: false });
                                        left -= 1;
                                    } else {
                                        left -= 1 + plan_width(g, &copy);
                                        entries.push(BatchEntry { slot, tokens: vec![t], want_logits: false, verify: true });
                                        ops.push(StepOp::SpecDraft { slot, gamma: g as u32, keep: room as u32, copy, sample: false, draw: None });
                                    }
                                } else {
                                    let chunk = if i == 3 { 3 } else { prompts[i].len() };
                                    let n = chunk.min(prompts[i].len() - fed[i]).min(left);
                                    let fin = fed[i] + n == prompts[i].len();
                                    entries.push(BatchEntry { slot, tokens: prompts[i][fed[i]..fed[i] + n].to_vec(), want_logits: fin, verify: false });
                                    fed[i] += n;
                                    left -= n;
                                }
                            }
                            let desc = StepDesc { ops, entries };
                            let head = desc.pack_head().unwrap();
                            for t in &to_workers {
                                t.send((head.clone(), desc.flat_tokens())).unwrap();
                            }
                            desc
                        } else {
                            let (head, toks) = inbox.as_ref().unwrap().recv().unwrap();
                            if head[0] == 0 {
                                break;
                            }
                            let mut d = StepDesc::unpack_head(&head).unwrap();
                            d.fill_tokens(&toks).unwrap();
                            d
                        };
                        let (out, commits) = apply_step(&w, &mut s, &mut comm, &mut desc, Some(&mut dr), None).unwrap().unwrap();
                        let cl: Vec<(u32, Vec<u32>, u32)> = commits.iter().map(|c| (c.slot, c.extra.clone(), c.bonus)).collect();
                        // Spec sequences read their commit only (an all-cut draft also leaves
                        // ordinary logits behind, as in sched_loop).
                        let bl: Vec<(u32, u32)> = out.per_seq.iter().filter(|p| p.pos_best.is_empty() && !commits.iter().any(|c| c.slot == p.slot)).map(|p| (p.slot, p.best.1)).collect();
                        log.push((cl.clone(), bl.clone()));
                        if r != 0 {
                            continue;
                        }
                        // Rank 0 emits like sched_loop: accepted drafts, then the bonus.
                        let eos = w.cfg.eos;
                        for (slot, extra, bonus) in cl {
                            let i = slot as usize;
                            let mut stop = false;
                            for t in extra.into_iter().chain(std::iter::once(bonus)) {
                                if emitted[i].len() >= n_gen {
                                    stop = true;
                                    break;
                                }
                                emitted[i].push(t);
                                if t == eos {
                                    stop = true;
                                    break;
                                }
                            }
                            done[i] = stop || emitted[i].len() >= n_gen;
                            pending[i] = Some(*emitted[i].last().unwrap());
                        }
                        for (slot, t) in bl {
                            let i = slot as usize;
                            emitted[i].push(t);
                            done[i] = t == eos || emitted[i].len() >= n_gen;
                            pending[i] = Some(t);
                        }
                    }
                    let fps: Vec<u128> = (0..prompts.len()).map(|i| s.state_fp(i as u32)).collect();
                    let hist: Vec<Vec<u32>> = (0..prompts.len()).map(|i| s.tokens_of(i as u32)).collect();
                    let st = s.seq_spec(0);
                    let st1 = s.seq_spec(1);
                    tx.send((r, log, emitted, fps, hist, (st.gamma_hist[SPEC_MAX_GAMMA] + st1.gamma_hist[SPEC_MAX_GAMMA], st.ext_steps + st1.ext_steps, st.free_steps + st1.free_steps))).unwrap();
                });
            }
        });
        drop(tx);
        let mut rows: Vec<_> = rx.try_iter().collect();
        rows.sort_by_key(|r| r.0);
        assert_eq!(rows.len(), NR);
        for i in 0..prompts.len() {
            assert_eq!(rows[0].2[i], plains[i], "sequence {i}: server spec output differs from plain");
        }
        for r in 1..NR {
            assert_eq!(rows[r].1, rows[0].1, "rank {r} logged different commits or logits than rank 0");
            assert_eq!(rows[r].4, rows[0].4, "rank {r} holds different token histories");
        }
        for i in 0..prompts.len() {
            let want = plain_fp_ranks(NR, &rows[0].4[i]);
            for r in 0..NR {
                assert_eq!(rows[r].3[i], want[r], "rank {r} slot {i}: cache differs from the plain cache of the same tokens");
            }
        }
        let (wide, ext, free) = rows[0].5;
        eprintln!("server copy test: steps {} wide {wide} ext {ext} free {free}; lengths {:?}", rows[0].1.len(), plains.iter().map(|p| p.len()).collect::<Vec<_>>());
        assert!(wide > 0 && ext > 0 && free > 0, "copy paths not covered: wide {wide} ext {ext} free {free}");
    }

    /// `generate` with the longer copy verify and free context drafts on rank 0 only (the worker
    /// keeps w14 options, no `spec_tk`, main's policy): output and caches equal plain on both
    /// ranks, and the wide, longer and free paths all ran.
    #[test]
    fn generate_copy_ext_and_free_two_ranks_match_plain() {
        const NR: usize = 2;
        let n_gen = 40usize;
        let mut cover = (0u64, 0u64, 0u64);
        for prompt in [vec![2u32, 4, 6, 2, 4, 6, 8, 10, 1, 3], copy_prompt(NR)] {
            let plain = plain_ranks(NR, &prompt, n_gen);
            let comms = ThreadComm::group(NR);
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::scope(|scope| {
                for mut comm in comms {
                    let tx = tx.clone();
                    let prompt = &prompt;
                    scope.spawn(move || {
                        let w = tiny(comm.rank(), NR);
                        let mut s = session(&w, 2);
                        if comm.rank() == 0 {
                            s.spec_tk = [0.0, 40.0, 40.0, 40.0, 40.0, 40.0];
                            s.spec_copy = CopyOpts { max_k: 16, free_after: 1, free_match: 4, ext_after: 0, ext_run: 0, trust: false };
                        } else {
                            s.spec_copy = CopyOpts::W14;
                            s.spec_policy = POLICY_MAIN;
                            s.spec_solo_bonus = true;
                        }
                        let last = feed(&w, &mut s, &mut comm, 0, prompt, true).best.1;
                        let out = generate(&w, &mut s, &mut comm, &mut CtxDrafter, 0, last, n_gen).unwrap();
                        let st = s.seq_spec(0);
                        tx.send((comm.rank(), out, s.tokens_of(0), s.state_fp(0), (st.gamma_hist[SPEC_MAX_GAMMA], st.ext_steps, st.free_steps))).unwrap();
                    });
                }
            });
            drop(tx);
            let mut rows: Vec<_> = rx.try_iter().collect();
            rows.sort_by_key(|r| r.0);
            assert_eq!(rows[0].1, plain, "copy ext/free changed the output");
            assert_eq!(rows[1].1, rows[0].1, "ranks diverged");
            assert_eq!(rows[1].2, rows[0].2);
            let want = plain_fp_ranks(NR, &rows[0].2);
            assert_eq!((rows[0].3, rows[1].3), (want[0], want[1]), "cache differs from plain");
            eprintln!("generate copy test: wide/ext/free {:?}", rows[0].4);
            cover = (cover.0 + rows[0].4 .0, cover.1 + rows[0].4 .1, cover.2 + rows[0].4 .2);
        }
        assert!(cover.0 > 0 && cover.1 > 0 && cover.2 > 0, "copy paths not covered: {cover:?}");
    }

    #[test]
    fn two_ranks_spec_matches_plain() {
        let prompt = [1u32, 3, 5, 7, 9, 2, 4, 6];
        let n_gen = 6usize;
        let tk = [0.0, 40.0, 40.0, 40.0, 40.0, 40.0];
        let plain_toks = {
            let comms = ThreadComm::group(2);
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::scope(|scope| {
                for mut comm in comms {
                    let tx = tx.clone();
                    let w = tiny(comm.rank(), 2);
                    let mut s = session(&w, 2);
                    scope.spawn(move || {
                        let last = feed(&w, &mut s, &mut comm, 0, &prompt, true).best.1;
                        let mut out = Vec::new();
                        let mut pending = last;
                        for _ in 0..n_gen {
                            out.push(pending);
                            if pending == w.cfg.eos {
                                break;
                            }
                            pending = feed(&w, &mut s, &mut comm, 0, &[pending], true).best.1;
                        }
                        tx.send((comm.rank(), out, s.state_fp(0))).unwrap();
                    });
                }
            });
            drop(tx);
            let mut rows: Vec<(usize, Vec<u32>, u128)> = rx.try_iter().collect();
            rows.sort_by_key(|r| r.0);
            assert_eq!(rows[0].1, rows[1].1);
            rows
        };
        let comms = ThreadComm::group(2);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            for mut comm in comms {
                let tx = tx.clone();
                scope.spawn(move || {
                    let w = tiny(comm.rank(), 2);
                    let mut s = session(&w, 2);
                    s.spec_tk = tk;
                    let mut dr = NgramDrafter::new();
                    let last = feed(&w, &mut s, &mut comm, 0, &prompt, true).best.1;
                    let out = generate(&w, &mut s, &mut comm, &mut dr, 0, last, n_gen).unwrap();
                    tx.send((comm.rank(), out, s.state_fp(0))).unwrap();
                });
            }
        });
        drop(tx);
        let mut spec_rows: Vec<(usize, Vec<u32>, u128)> = rx.try_iter().collect();
        spec_rows.sort_by_key(|r| r.0);
        assert_eq!(spec_rows.len(), 2);
        assert_eq!(spec_rows[0].1, spec_rows[1].1, "ranks diverged");
        assert_eq!(spec_rows[0].1, plain_toks[0].1);
        assert_eq!(spec_rows[1].1, plain_toks[1].1);
        assert_eq!(spec_rows[0].2, plain_toks[0].2);
        assert_eq!(spec_rows[1].2, plain_toks[1].2);
    }

    // ---- w18: sampled speculative decoding (coupled sampling) ----

    /// Coupled acceptance draws exactly the tokens, and leaves exactly the RNG state, of plain
    /// sampling over the same rows: one draw per column up to and including the first miss.
    #[test]
    fn coupled_accept_equals_plain_draws() {
        let row = |shift: f32| -> Vec<(f32, u32)> {
            let mut r: Vec<(f32, u32)> = (0..12u32).map(|i| (3.0 - 0.4 * i as f32 + shift * ((i * 7 % 5) as f32 - 2.0) * 0.1, i)).collect();
            r.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
            r
        };
        let rows: Vec<Vec<(f32, u32)>> = (0..6).map(|i| row(i as f32)).collect();
        let mut hits = (0usize, 0usize);
        for seed in 1..400u64 {
            for &(t, p, k) in &[(0.3f32, 1.0f32, 0usize), (0.7, 0.9, 0), (1.0, 1.0, 5), (1.0, 0.9, 40)] {
                // The plain stream for these rows.
                let mut prng = seed | 1;
                let plain: Vec<u32> = rows.iter().map(|r| sample_token(r, t, p, k, &mut prng)).collect();
                // Drafts: the plain tokens with one wrong token at a seed-dependent column.
                let bad = (seed % 7) as usize;
                let drafts: Vec<u32> = (0..5).map(|i| if i == bad { (plain[i] + 1) % 12 } else { plain[i] }).collect();
                let mut srng = seed | 1;
                let (n, last) = coupled_accept(&rows[..6], &drafts, |r| sample_token(r, t, p, k, &mut srng));
                let want_n = bad.min(5);
                assert_eq!(n, want_n, "accepted count");
                assert_eq!(last, plain[n], "correction / bonus token");
                // The RNG advanced exactly n + 1 plain draws.
                let mut check = seed | 1;
                for r in &rows[..=n] {
                    sample_token(r, t, p, k, &mut check);
                }
                assert_eq!(srng, check, "rng state after coupled acceptance");
                hits.0 += usize::from(n == 5);
                hits.1 += usize::from(n < 5);
            }
        }
        assert!(hits.0 > 0 && hits.1 > 0, "full and partial acceptance both covered: {hits:?}");
        // Temperature 0 and single-candidate rows draw nothing (the plain rule).
        let mut r0 = 99u64;
        assert_eq!(sample_token(&rows[0], 0.0, 1.0, 0, &mut r0), rows[0][0].1);
        assert_eq!(sample_token(&rows[0][..1], 0.8, 1.0, 0, &mut r0), rows[0][0].1);
        assert_eq!(r0, 99);
    }

    #[test]
    fn sampled_spec_op_wire_roundtrip() {
        let copy = SpecCopy { base: 3, cont: vec![11, 12, 13, 14, 15, 16, 17, 18, 19], free: false, ext: true, trust: false };
        let desc = StepDesc {
            ops: vec![
                StepOp::SpecDraft { slot: 1, gamma: 5, keep: 77, copy: None, sample: true, draw: None },
                StepOp::SpecDraft { slot: 2, gamma: 7, keep: 900, copy: Some(copy.clone()), sample: true, draw: None },
                StepOp::SpecDraft { slot: 3, gamma: 2, keep: 4, copy: None, sample: false, draw: None },
                StepOp::SpecDraft { slot: 4, gamma: 7, keep: 30, copy: Some(copy.clone()), sample: false, draw: None },
            ],
            entries: vec![
                BatchEntry { slot: 1, tokens: vec![9], want_logits: false, verify: true },
                BatchEntry { slot: 2, tokens: vec![8], want_logits: false, verify: true },
                BatchEntry { slot: 3, tokens: vec![7], want_logits: false, verify: true },
                BatchEntry { slot: 4, tokens: vec![6], want_logits: false, verify: true },
            ],
        };
        let head = desc.pack_head().unwrap();
        let mut back = StepDesc::unpack_head(&head).unwrap();
        back.fill_tokens(&desc.flat_tokens()).unwrap();
        assert_eq!(back.ops, desc.ops);
    }

    /// w19: the default cut by temperature (0.9 at T <= 0.7, 0.8 at T >= 1.0, linear between).
    #[test]
    fn draft_cut_default_by_temperature() {
        use crate::model::draft_cut_default;
        assert_eq!(draft_cut_default(0.3), 0.9);
        assert_eq!(draft_cut_default(0.7), 0.9);
        assert!((draft_cut_default(0.85) - 0.85).abs() < 1e-6);
        assert!((draft_cut_default(1.0) - 0.8).abs() < 1e-6);
        assert!((draft_cut_default(1.5) - 0.8).abs() < 1e-6);
    }

    /// w19: draft draws ride in the token payload (codes 10 / 11) bit for bit: the full 64-bit
    /// RNG state, temperature / top_p bits, top_k and the cut, after a copy op's `cont`; ops without a
    /// draw keep their old codes and payload; a draw on a greedy op is refused.
    #[test]
    fn draft_draw_op_wire_roundtrip() {
        let copy = SpecCopy { base: 2, cont: vec![21, 22, 23], free: false, ext: true, trust: false };
        let d1 = DraftDraw { rng: 0xFEDC_BA98_7654_3211, temperature: 0.7, top_p: 0.95, top_k: 0, cut: 0.9 };
        let d2 = DraftDraw { rng: u64::MAX, temperature: 1.0, top_p: 1.0, top_k: 40, cut: 0.0 };
        let desc = StepDesc {
            ops: vec![
                StepOp::SpecDraft { slot: 1, gamma: 5, keep: 77, copy: None, sample: true, draw: Some(d1) },
                StepOp::SpecDraft { slot: 2, gamma: 7, keep: 900, copy: Some(copy.clone()), sample: true, draw: Some(d2) },
                StepOp::SpecDraft { slot: 3, gamma: 2, keep: 4, copy: None, sample: true, draw: None },
                StepOp::SpecDraft { slot: 4, gamma: 7, keep: 30, copy: Some(copy.clone()), sample: false, draw: None },
            ],
            entries: (1..5).map(|slot| BatchEntry { slot, tokens: vec![slot + 5], want_logits: false, verify: true }).collect(),
        };
        let head = desc.pack_head().unwrap();
        let codes: Vec<u32> = (0..4).map(|j| head[5 + 3 * j]).collect();
        assert_eq!(codes, vec![10, 11, 8, 7]);
        let toks = desc.flat_tokens();
        assert_eq!(toks.len(), 4 + 6 + 3 + 6 + 3);
        assert_eq!(&toks[4..10], &[0x7654_3211, 0xFEDC_BA98, 0.7f32.to_bits(), 0.95f32.to_bits(), 0, 0.9f32.to_bits()]);
        assert_eq!(&toks[10..13], &[21, 22, 23], "cont first, then the draw");
        let mut back = StepDesc::unpack_head(&head).unwrap();
        assert_eq!(back.n_tokens(), toks.len());
        back.fill_tokens(&toks).unwrap();
        assert_eq!(back.ops, desc.ops);
        let bad = StepDesc { ops: vec![StepOp::SpecDraft { slot: 1, gamma: 2, keep: 9, copy: None, sample: false, draw: Some(d1) }], entries: Vec::new() };
        assert!(bad.pack_head().is_err());
    }

    #[test]
    fn regime_change_resets_acceptance_only() {
        let mut st = SeqSpec::default();
        st.book(3, 3, 2, 20_000_000, 200_000_000);
        st.book(0, 0, 0, 0, 120_000_000);
        st.copy_full = 3;
        let greedy = crate::model::regime_key(0.0, 0.9, 40);
        assert_eq!(greedy, 0, "greedy ignores top_p / top_k");
        st.enter_regime(greedy);
        assert_eq!(st.accept_d[0], 1, "same regime keeps the counters (main's behaviour)");
        let warm = crate::model::regime_key(0.7, 0.95, 0);
        assert_ne!(warm, 0);
        assert_ne!(warm, crate::model::regime_key(0.7, 1.0, 0));
        assert_ne!(warm, crate::model::regime_key(0.7, 0.95, 40));
        assert_ne!(warm, crate::model::regime_key(1.0, 0.95, 0));
        let (vn, vw, dn) = (st.verify_n, st.verify_w, st.draft_n);
        st.enter_regime(warm);
        assert_eq!((st.accept_n, st.accept_d, st.plain_streak, st.copy_full), ([0; SPEC_MAX_GAMMA], [0; SPEC_MAX_GAMMA], 0, 0));
        assert_eq!((st.verify_n, st.verify_w, st.draft_n), (vn, vw, dn), "cost tables stay");
        assert_eq!(st.regime, warm);
    }

    fn rows_equal(a: &[(f32, u32)], b: &[(f32, u32)]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.0.to_bits() == y.0.to_bits() && x.1 == y.1)
    }

    /// The sampled verify head gives, at every position, the candidate row a plain one-token
    /// step of that token gives (logits, ids, order and count, bit for bit), on 2 ranks, while a
    /// greedy verify entry and a prefill chunk share the step; the greedy entry's argmax is
    /// unchanged by the extra gather.
    #[test]
    fn sampled_verify_rows_equal_plain_rows_two_ranks() {
        const NR: usize = 2;
        let a = [1u32, 3, 5, 7, 9, 2];
        let b = [4u32, 4, 8, 15, 16];
        let c = [6u32, 1, 2, 9, 9, 3, 7, 30];
        let xs = [12u32, 3, 25, 7, 0, 19];
        let ys = [5u32, 17, 2];
        let comms = ThreadComm::group(NR);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            for mut comm in comms {
                let tx = tx.clone();
                scope.spawn(move || {
                    let w = tiny(comm.rank(), NR);
                    // Plain rows: the prompt, then one token at a time (the `logits` head).
                    let mut sa = session(&w, 2);
                    feed(&w, &mut sa, &mut comm, 0, &a, true);
                    let plain_a: Vec<Vec<(f32, u32)>> = xs.iter().map(|&x| feed(&w, &mut sa, &mut comm, 0, &[x], true).cands).collect();
                    let mut sb = session(&w, 2);
                    feed(&w, &mut sb, &mut comm, 0, &b, true);
                    let plain_b: Vec<u32> = ys.iter().map(|&y| feed(&w, &mut sb, &mut comm, 0, &[y], true).best.1).collect();
                    // The same rows from one mixed step: sampled verify of slot 0, greedy
                    // verify of slot 2 (higher slot, fed second in the head), prefill of slot 1.
                    let mut m = session(&w, 2);
                    m.alloc_slot(&w);
                    m.alloc_slot(&w);
                    feed(&w, &mut m, &mut comm, 0, &a, false);
                    feed(&w, &mut m, &mut comm, 2, &b, false);
                    feed(&w, &mut m, &mut comm, 1, &c[..3], false);
                    let entries = vec![
                        BatchEntry { slot: 2, tokens: ys.to_vec(), want_logits: false, verify: true },
                        BatchEntry { slot: 0, tokens: xs.to_vec(), want_logits: false, verify: true },
                        BatchEntry { slot: 1, tokens: c[3..].to_vec(), want_logits: true, verify: false },
                    ];
                    let mut mask = vec![true; xs.len()];
                    mask.extend(std::iter::repeat(false).take(ys.len()));
                    m.verify_sample = mask;
                    let out = w.step_mixed(&entries, &mut m, &mut comm);
                    assert!(m.verify_sample.is_empty(), "head consumes the mask");
                    let rows = std::mem::take(&mut m.verify_cands);
                    let pb2: Vec<u32> = out.per_seq.iter().find(|p| p.slot == 2).unwrap().pos_best.iter().map(|p| p.1).collect();
                    let pb0: Vec<u32> = out.per_seq.iter().find(|p| p.slot == 0).unwrap().pos_best.iter().map(|p| p.1).collect();
                    tx.send((comm.rank(), plain_a, rows, plain_b, pb2, pb0)).unwrap();
                });
            }
        });
        drop(tx);
        let mut got: Vec<_> = rx.try_iter().collect();
        got.sort_by_key(|g| g.0);
        for (r, plain_a, rows, plain_b, pb2, pb0) in &got {
            assert_eq!(rows.len(), xs.len(), "rank {r}: one row per sampled position");
            for (i, (p, v)) in plain_a.iter().zip(rows).enumerate() {
                assert!(!p.is_empty() && p.len() > 1, "plain row {i} is a full candidate row");
                assert!(rows_equal(p, v), "rank {r} position {i}: verify row differs from the plain step's row");
                assert_eq!(pb0[i], p[0].1, "rank {r} position {i}: argmax of a sampled position");
            }
            assert_eq!(pb2, plain_b, "rank {r}: greedy verify argmax changed");
        }
        assert!(rows_equal(&got[0].2.concat(), &got[1].2.concat()), "ranks hold different rows");
    }

    /// One sequence of the sampled server simulation.
    #[derive(Clone)]
    struct SimSeq {
        prompt: Vec<u32>,
        temp: f32,
        top_p: f32,
        top_k: usize,
        seed: u64,
        /// Drafts at all (else plain decode, as when `--spec-sample off` or spec is off).
        spec: bool,
        /// Prefill chunk (0: the whole prompt in one step).
        chunk: usize,
        /// Rank 0 replaces the plan on alternate spec steps with a copy plan built from the
        /// reference continuation (wide, longer and free verifies under sampling).
        synth_copy: bool,
        /// The drafter proposes the reference continuation with deterministic corruptions
        /// (else the n-gram proposal, which a sampled draw accepts only by chance).
        oracle: bool,
        /// w19: rank 0 attaches its RNG peek to this sequence's sampled spec ops (the drafter
        /// then samples its proposals with the request's draws).
        draw: bool,
        /// w19: the slot drafts with the synthetic DSpark drafter (sliced over the ranks) instead
        /// of the simulation drafter.
        dspark: bool,
        /// w19: the draw's confidence cut on non-copy steps (copy steps send 0, as the server).
        cut: f32,
    }

    /// The server's emission rules (`on_logits`, the spec commit in `sched_loop`): at most
    /// `n_gen` tokens; eos ends the request and is not emitted.
    #[derive(Clone, Debug, PartialEq)]
    struct Emitted {
        toks: Vec<u32>,
        eos: bool,
    }

    /// Plain sampled decode of one request on `nranks` ranks (one-token steps, the plain head),
    /// the reference every spec run must equal. Every rank draws from its identical row and
    /// identical RNG, so the ranks agree (checked).
    fn plain_sampled_ranks(nranks: usize, q: &SimSeq, n_gen: usize) -> Emitted {
        let comms = ThreadComm::group(nranks);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            for mut comm in comms {
                let tx = tx.clone();
                scope.spawn(move || {
                    let w = tiny(comm.rank(), nranks);
                    let mut s = session(&w, 2);
                    let mut rng = q.seed | 1;
                    let mut cands = feed(&w, &mut s, &mut comm, 0, &q.prompt, true).cands;
                    let mut e = Emitted { toks: Vec::new(), eos: false };
                    while e.toks.len() < n_gen {
                        let t = sample_token(&cands, q.temp, q.top_p, q.top_k, &mut rng);
                        if t == w.cfg.eos {
                            e.eos = true;
                            break;
                        }
                        e.toks.push(t);
                        cands = feed(&w, &mut s, &mut comm, 0, &[t], true).cands;
                    }
                    tx.send((comm.rank(), e)).unwrap();
                });
            }
        });
        drop(tx);
        let mut rows: Vec<(usize, Emitted)> = rx.try_iter().collect();
        rows.sort_by_key(|r| r.0);
        assert!(rows.iter().all(|r| r.1 == rows[0].1), "plain sampled ranks diverged");
        rows.swap_remove(0).1
    }

    /// Drafter for the simulation: per slot, the reference continuation with a corruption at
    /// every column where a slot/position hash says so (oracle slots), or the n-gram proposal.
    /// A pure function of the slot's tokens, so bit-identical on every rank.
    struct SimDrafter {
        refs: Vec<(usize, Vec<u32>, bool)>,
        /// Per slot: seed, temperature, top_p, top_k, cut (to check rank 0's draw on every rank).
        params: Vec<(u64, f32, f32, usize, f32)>,
        /// Sampled draft calls that carried a draw (each one checked).
        draws: u64,
        /// Stand-in drafts shortened by the draw's cut.
        cuts: u64,
    }

    impl SimDrafter {
        /// Reference token `idx` of the slot's output (eos past a stop, a filler past the end).
        fn reference(&self, slot: usize, idx: usize) -> u32 {
            let (_, toks, _) = &self.refs[slot];
            match toks.get(idx) {
                Some(&t) => t,
                None if idx == toks.len() => 0,
                None => (idx as u32 * 7) % 31 + 1,
            }
        }
    }

    impl Drafter for SimDrafter {
        fn draft(&mut self, s: &mut Session, _: &mut dyn Comm, slot: u32, last: u32, gamma: usize) -> Vec<u32> {
            let i = slot as usize;
            let (plen, _, oracle) = self.refs[i];
            let mut ctx = s.tokens_of(slot);
            ctx.push(last);
            if !oracle {
                return ngram_propose(&ctx, gamma, None);
            }
            // ctx = prompt + emitted tokens; the next reference index is the emitted count.
            let m = ctx.len() - plen;
            (0..gamma)
                .map(|k| {
                    let idx = m + k;
                    let t = self.reference(i, idx);
                    let h = (idx as u64 * 2654435761 + i as u64 * 97) % 11;
                    if h < 2 {
                        (t + 1 + (idx as u32 % 29)) % 32
                    } else {
                        t
                    }
                })
                .collect()
        }
        fn draft_sampled(&mut self, s: &mut Session, _: &mut dyn Comm, slot: u32, last: u32, gamma: usize, draw: &DraftDraw) -> Vec<u32> {
            let i = slot as usize;
            let m = self.check_draw(s, slot, draw);
            let (_, _, oracle) = self.refs[i];
            if !oracle {
                let mut ctx = s.tokens_of(slot);
                ctx.push(last);
                return ngram_propose(&ctx, gamma, None);
            }
            // A stand-in sampled drafter: column c samples a row that favours the reference
            // token with the column's draw (the (c+1)-th from the peek), as DSpark samples its
            // own row; right most of the time, wrong by chance.
            // The draw's cut stops at the first proposal the row gives less than `cut`.
            let mut rng = draw.rng;
            let mut out = Vec::new();
            for c in 0..gamma {
                let r = self.reference(i, m + c);
                let mut row: Vec<(f32, u32)> = (0..32u32).map(|t| (if t == r { 2.0 } else { -0.05 * ((t * 7) % 32) as f32 }, t)).collect();
                row.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
                let t = crate::model::draft::draft_pick(&row, draw, &mut rng);
                if crate::model::draft::pick_prob(&row, draw, t) < f64::from(draw.cut) {
                    self.cuts += 1;
                    break;
                }
                out.push(t);
            }
            out
        }
        fn accept(&mut self, _: u32, _: usize, _: u32) {}
        fn reset(&mut self, _: u32) {}
    }

    impl SimDrafter {
        /// Rank 0 peeked the request RNG at planning time: exactly one draw per emitted token
        /// after the seed (plain sampling's state), and the request's parameters, bit for bit,
        /// on every rank. Returns the emitted count.
        fn check_draw(&mut self, s: &Session, slot: u32, draw: &DraftDraw) -> usize {
            let i = slot as usize;
            let (plen, _, _) = self.refs[i];
            let m = s.tokens_of(slot).len() + 1 - plen;
            let (seed, t, p, k, cut) = self.params[i];
            let mut want = seed | 1;
            for _ in 0..m {
                want ^= want << 13;
                want ^= want >> 7;
                want ^= want << 17;
            }
            assert_eq!(draw.rng, want, "slot {slot}: draw is not the request RNG after {m} draws");
            assert_eq!((draw.temperature.to_bits(), draw.top_p.to_bits(), draw.top_k as usize), (t.to_bits(), p.to_bits(), k), "slot {slot}: draw parameters");
            assert!(draw.cut == cut || draw.cut == 0.0, "slot {slot}: draw cut {} (sequence {cut}, copy steps 0)", draw.cut);
            self.draws += 1;
            m
        }
    }

    /// The simulation drafter for most slots and the synthetic DSpark drafter (w19) for the
    /// slots flagged `dspark` (greedy, sampled with a draw, or sampled without one).
    struct MixDrafter<'a> {
        sim: SimDrafter,
        ds: Option<crate::model::DSparkDrafter<'a>>,
        ds_slots: Vec<bool>,
        last_ds: bool,
    }

    impl Drafter for MixDrafter<'_> {
        fn draft(&mut self, s: &mut Session, comm: &mut dyn Comm, slot: u32, last: u32, gamma: usize) -> Vec<u32> {
            self.last_ds = self.ds_slots[slot as usize];
            match self.ds.as_mut() {
                Some(d) if self.last_ds => d.draft(s, comm, slot, last, gamma),
                _ => self.sim.draft(s, comm, slot, last, gamma),
            }
        }
        fn draft_sampled(&mut self, s: &mut Session, comm: &mut dyn Comm, slot: u32, last: u32, gamma: usize, draw: &DraftDraw) -> Vec<u32> {
            self.last_ds = self.ds_slots[slot as usize];
            match self.ds.as_mut() {
                Some(d) if self.last_ds => {
                    self.sim.check_draw(s, slot, draw);
                    d.draft_sampled(s, comm, slot, last, gamma, draw)
                }
                _ => self.sim.draft_sampled(s, comm, slot, last, gamma, draw),
            }
        }
        fn accept(&mut self, slot: u32, n: usize, next: u32) {
            if let Some(d) = self.ds.as_mut() {
                d.accept(slot, n, next);
            }
        }
        fn reset(&mut self, slot: u32) {
            if let Some(d) = self.ds.as_mut() {
                d.reset(slot);
            }
        }
        fn take_draft_cost(&mut self) -> Option<(f64, f64, u64)> {
            match self.ds.as_mut() {
                Some(d) if self.last_ds => d.take_draft_cost(),
                _ => None,
            }
        }
    }

    struct SimSampler<'a> {
        seqs: &'a [SimSeq],
        rngs: &'a mut [u64],
    }

    impl SpecSampler for SimSampler<'_> {
        fn sample(&mut self, slot: u32, cands: &[(f32, u32)]) -> u32 {
            let q = &self.seqs[slot as usize];
            sample_token(cands, q.temp, q.top_p, q.top_k, &mut self.rngs[slot as usize])
        }
    }

    /// Coverage counters of one simulation (rank 0): sampled spec steps, sampled steps with at
    /// least one accepted draft, sampled steps with 3+ accepted drafts, sampled copy steps (wide
    /// or free), greedy spec steps; w19: sampled steps whose op carried a draw, those with an
    /// accepted draft, DSpark sampled-with-draw steps, those with an accepted draft, and draws
    /// checked by the drafters (summed over ranks).
    type SimCover = [u64; 11];

    /// The server path for a mix of requests on `nranks` ThreadComm ranks: rank 0 plans each
    /// step like `sched_loop` (spec sequences greedy or sampled, plain decodes, prefill chunks
    /// in one `StepDesc`), runs it with its request samplers, and ships the packed head + token
    /// payload to the workers, which run `apply_step` with no sampler (as `worker_once` does).
    /// The workers get different flags (no `spec_tk`, w14 copy options, main's policy, solo
    /// bonus on), so any decision taken from their own state would change their collectives.
    /// Returns rank 0's emissions; asserts the ranks logged the same commits and logits and that
    /// every slot's cache equals the plain cache of its token history on every rank.
    fn sampled_server_sim(nranks: usize, seqs: &[SimSeq], refs: &[Emitted], n_gen: usize) -> (Vec<Emitted>, SimCover) {
        let tk = [0.0, 40.0, 44.0, 48.0, 52.0, 56.0];
        type StepLog = (Vec<(u32, Vec<u32>, u32)>, Vec<(u32, u32)>);
        let comms = ThreadComm::group(nranks);
        let mut to_workers = Vec::new();
        let mut from_rank0 = Vec::new();
        for _ in 1..nranks {
            let (t, r) = std::sync::mpsc::channel::<(Vec<u32>, Vec<u32>)>();
            to_workers.push(t);
            from_rank0.push(Some(r));
        }
        let drafter_refs: Vec<(usize, Vec<u32>, bool)> = seqs.iter().zip(refs).map(|(q, e)| (q.prompt.len(), e.toks.clone(), q.oracle)).collect();
        let params: Vec<(u64, f32, f32, usize, f32)> = seqs.iter().map(|q| (q.seed, q.temp, q.top_p, q.top_k, q.cut)).collect();
        let any_ds = seqs.iter().any(|q| q.dspark);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            for (r, mut comm) in comms.into_iter().enumerate() {
                let tx = tx.clone();
                let to_workers = if r == 0 { to_workers.clone() } else { Vec::new() };
                let inbox = if r == 0 { None } else { from_rank0[r - 1].take() };
                let drafter_refs = drafter_refs.clone();
                let params = params.clone();
                scope.spawn(move || {
                    let w = tiny(comm.rank(), nranks);
                    let eos = w.cfg.eos;
                    let mut s = session(&w, 2);
                    for _ in 1..seqs.len() {
                        s.alloc_slot(&w);
                    }
                    if r == 0 {
                        s.spec_tk = tk;
                        s.spec_copy = CopyOpts::DEFAULT;
                        s.spec_policy = POLICY_DEFAULT;
                        for (i, q) in seqs.iter().enumerate() {
                            s.spec_regime(i as u32, crate::model::regime_key(q.temp, q.top_p, q.top_k));
                        }
                    } else {
                        s.spec_tk = [0.0; 6];
                        s.spec_copy = CopyOpts::W14;
                        s.spec_policy = POLICY_MAIN;
                        s.spec_solo_bonus = true;
                    }
                    let ds = if any_ds {
                        let d = crate::model::DSparkDrafter::new(crate::model::draft::tests::synth_draft(comm.rank(), nranks), &w).unwrap();
                        let ids = d.target_ids().to_vec();
                        s.feat.enable(&ids);
                        Some(d)
                    } else {
                        None
                    };
                    let mut dr = MixDrafter { sim: SimDrafter { refs: drafter_refs, params, draws: 0, cuts: 0 }, ds, ds_slots: seqs.iter().map(|q| q.dspark).collect(), last_ds: false };
                    let mut rngs: Vec<u64> = seqs.iter().map(|q| q.seed | 1).collect();
                    let mut log: Vec<StepLog> = Vec::new();
                    let mut em: Vec<Emitted> = vec![Emitted { toks: Vec::new(), eos: false }; seqs.len()];
                    let mut pending: Vec<Option<u32>> = vec![None; seqs.len()];
                    let mut fed = vec![0usize; seqs.len()];
                    let mut done = vec![false; seqs.len()];
                    let mut spec_steps = vec![0usize; seqs.len()];
                    let mut cover: SimCover = [0; 11];
                    loop {
                        let mut kinds: Vec<(usize, bool)> = Vec::new();
                        let mut desc = if r == 0 {
                            if done.iter().all(|&d| d) {
                                for t in &to_workers {
                                    t.send((vec![0], Vec::new())).unwrap();
                                }
                                break;
                            }
                            let mut ops = Vec::new();
                            let mut entries = Vec::new();
                            let mut left = 64usize;
                            for (i, q) in seqs.iter().enumerate() {
                                let slot = i as u32;
                                if done[i] || left == 0 {
                                    continue;
                                }
                                if let Some(t) = pending[i] {
                                    let room = n_gen - em[i].toks.len();
                                    let (mut g, mut copy) = if q.spec && room > 0 && left > 1 { plan_spec_for(&s, slot, t, room.min(left - 1)) } else { (0, None) };
                                    if q.spec && q.synth_copy && room > 0 && left > 1 && spec_steps[i] % 2 == 1 {
                                        // A copy plan whose continuation is the reference output.
                                        let cap = room.min(left - 1);
                                        let m = em[i].toks.len();
                                        let mut cont: Vec<u32> = (m..m + SPEC_COPY_MAX_K - 1).map(|k| dr.sim.reference(i, k)).collect();
                                        cont.truncate(cap);
                                        let free = spec_steps[i] % 4 == 3;
                                        g = if free { 0 } else { SPEC_MAX_GAMMA.min(cap) };
                                        copy = Some(SpecCopy { base: 2.min(cap) as u32, cont, free, ext: true, trust: false });
                                    }
                                    if q.dspark && q.draw && g == 0 && copy.is_none() && room > 0 && left > 1 {
                                        // The synthetic DSpark rarely wins the policy on the tiny
                                        // target; draft its full block anyway so its sampled
                                        // proposals meet the verify often.
                                        g = 3.min(room.min(left - 1));
                                    }
                                    if g == 0 && copy.is_none() {
                                        entries.push(BatchEntry { slot, tokens: vec![t], want_logits: true, verify: false });
                                        left -= 1;
                                        kinds.push((i, false));
                                    } else {
                                        left -= 1 + plan_width(g, &copy);
                                        entries.push(BatchEntry { slot, tokens: vec![t], want_logits: false, verify: true });
                                        let sampled = q.temp > 0.0;
                                        if sampled {
                                            cover[0] += 1;
                                            cover[3] += u64::from(copy.is_some());
                                        } else {
                                            cover[4] += 1;
                                        }
                                        // w19: rank 0 peeks the request RNG (not advanced here).
                                        let cut = if copy.is_some() { 0.0 } else { q.cut };
                                        let draw = (sampled && q.draw).then_some(DraftDraw { rng: rngs[i], temperature: q.temp, top_p: q.top_p, top_k: q.top_k as u32, cut });
                                        if draw.is_some() {
                                            cover[5] += 1;
                                            cover[7] += u64::from(q.dspark);
                                        }
                                        ops.push(StepOp::SpecDraft { slot, gamma: g as u32, keep: room as u32, copy, sample: sampled, draw });
                                        spec_steps[i] += 1;
                                        kinds.push((i, true));
                                    }
                                } else {
                                    let chunk = if q.chunk == 0 { q.prompt.len() } else { q.chunk };
                                    let n = chunk.min(q.prompt.len() - fed[i]).min(left);
                                    let fin = fed[i] + n == q.prompt.len();
                                    entries.push(BatchEntry { slot, tokens: q.prompt[fed[i]..fed[i] + n].to_vec(), want_logits: fin, verify: false });
                                    fed[i] += n;
                                    left -= n;
                                    if fin {
                                        kinds.push((i, false));
                                    }
                                }
                            }
                            let desc = StepDesc { ops, entries };
                            let head = desc.pack_head().unwrap();
                            for t in &to_workers {
                                t.send((head.clone(), desc.flat_tokens())).unwrap();
                            }
                            desc
                        } else {
                            let (head, toks) = inbox.as_ref().unwrap().recv().unwrap();
                            if head[0] == 0 {
                                break;
                            }
                            let mut d = StepDesc::unpack_head(&head).unwrap();
                            d.fill_tokens(&toks).unwrap();
                            d
                        };
                        let res = if r == 0 {
                            let mut smp = SimSampler { seqs, rngs: &mut rngs };
                            apply_step(&w, &mut s, &mut comm, &mut desc, Some(&mut dr), Some(&mut smp))
                        } else {
                            apply_step(&w, &mut s, &mut comm, &mut desc, Some(&mut dr), None)
                        };
                        let (out, commits) = res.unwrap().unwrap();
                        let cl: Vec<(u32, Vec<u32>, u32)> = commits.iter().map(|c| (c.slot, c.extra.clone(), c.bonus)).collect();
                        let bl: Vec<(u32, u32)> = out.per_seq.iter().filter(|p| p.pos_best.is_empty() && !commits.iter().any(|c| c.slot == p.slot)).map(|p| (p.slot, p.best.1)).collect();
                        log.push((cl, bl));
                        if r != 0 {
                            continue;
                        }
                        for (i, is_spec) in kinds {
                            let slot = i as u32;
                            let q = &seqs[i];
                            if is_spec {
                                let c = commits.iter().find(|c| c.slot == slot).unwrap();
                                if q.temp > 0.0 {
                                    cover[1] += u64::from(!c.extra.is_empty());
                                    cover[2] += u64::from(c.extra.len() >= 3);
                                    if q.draw {
                                        cover[6] += u64::from(!c.extra.is_empty());
                                        cover[8] += u64::from(!c.extra.is_empty() && q.dspark);
                                    }
                                }
                                let mut stop = false;
                                for &t in &c.extra {
                                    if em[i].toks.len() >= n_gen {
                                        break;
                                    }
                                    if t == eos {
                                        em[i].eos = true;
                                        stop = true;
                                        break;
                                    }
                                    em[i].toks.push(t);
                                }
                                if !stop {
                                    if c.eos_stop || c.bonus == eos {
                                        em[i].eos = true;
                                        stop = true;
                                    } else if em[i].toks.len() >= n_gen {
                                        stop = true;
                                    } else {
                                        em[i].toks.push(c.bonus);
                                        pending[i] = Some(c.bonus);
                                    }
                                }
                                done[i] = stop;
                            } else {
                                if em[i].toks.len() >= n_gen {
                                    done[i] = true;
                                    continue;
                                }
                                let pack = out.per_seq.iter().find(|p| p.slot == slot).unwrap();
                                let t = sample_token(&pack.cands, q.temp, q.top_p, q.top_k, &mut rngs[i]);
                                if t == eos {
                                    em[i].eos = true;
                                    done[i] = true;
                                    continue;
                                }
                                em[i].toks.push(t);
                                pending[i] = Some(t);
                            }
                        }
                        // RNG state after every step == plain sampling's: one draw per emitted
                        // token, for every sampled request still running.
                        for (i, q) in seqs.iter().enumerate() {
                            if q.temp > 0.0 && !done[i] && pending[i].is_some() {
                                let mut want = q.seed | 1;
                                for _ in 0..em[i].toks.len() {
                                    want ^= want << 13;
                                    want ^= want >> 7;
                                    want ^= want << 17;
                                }
                                assert_eq!(rngs[i], want, "seq {i}: RNG state after the step differs from plain sampling's");
                            }
                        }
                    }
                    cover[9] = dr.sim.draws;
                    cover[10] = dr.sim.cuts;
                    let fps: Vec<u128> = (0..seqs.len()).map(|i| s.state_fp(i as u32)).collect();
                    let hist: Vec<Vec<u32>> = (0..seqs.len()).map(|i| s.tokens_of(i as u32)).collect();
                    tx.send((r, log, em, fps, hist, cover)).unwrap();
                });
            }
        });
        drop(tx);
        let mut rows: Vec<_> = rx.try_iter().collect();
        rows.sort_by_key(|r| r.0);
        assert_eq!(rows.len(), nranks);
        for r in 1..nranks {
            assert_eq!(rows[r].1, rows[0].1, "rank {r} logged different commits or logits than rank 0");
            assert_eq!(rows[r].4, rows[0].4, "rank {r} holds different token histories");
        }
        for i in 0..seqs.len() {
            let want = plain_fp_ranks(nranks, &rows[0].4[i]);
            for r in 0..nranks {
                assert_eq!(rows[r].3[i], want[r], "rank {r} slot {i}: cache differs from the plain cache of the same tokens");
            }
        }
        let mut cover = rows[0].5;
        cover[9] = rows.iter().map(|r| r.5[9]).sum();
        cover[10] = rows.iter().map(|r| r.5[10]).sum();
        (rows.swap_remove(0).2, cover)
    }

    /// Sampled spec decoding through the server path equals plain sampling, token for token, on
    /// 2 ranks (the tiny model's KV heads allow no more), over many seeds and temperatures
    /// {0.3, 0.7, 1.0} x top_p {1.0, 0.9} x top_k {0, 40, 5}. Every step mixes a greedy spec
    /// sequence, sampled spec sequences (oracle and n-gram drafters, synthetic copy plans with
    /// wide, longer and free verifies), a plain sampled decode and a chunked prefill.
    #[test]
    fn sampled_server_spec_matches_plain_sampling_two_ranks() {
        const NR: usize = 2;
        let n_gen = 40usize;
        let temps = [0.3f32, 0.7, 1.0];
        let top_ps = [1.0f32, 0.9];
        let top_ks = [0usize, 40, 5];
        let prompts: [&[u32]; 6] = [&[1, 3, 5, 7, 9, 2, 4, 6], &[2, 4, 6, 2, 4, 6, 8, 10, 1, 3], &[9, 8, 7, 6, 5, 4, 3, 2], &[5, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5], &[11, 13, 17, 19, 23], &[30, 1, 29, 2, 28, 3]];
        let mut combos = Vec::new();
        for &t in &temps {
            for &p in &top_ps {
                for &k in &top_ks {
                    combos.push((t, p, k));
                }
            }
        }
        let mut total: SimCover = [0; 11];
        let mut emitted_total = 0usize;
        let rounds = 24usize;
        for round in 0..rounds {
            let mut seqs = Vec::new();
            // Greedy spec sequence (unchanged greedy path in the same steps).
            seqs.push(SimSeq { prompt: prompts[round % 6].to_vec(), temp: 0.0, top_p: 1.0, top_k: 0, seed: 1, spec: true, chunk: 0, synth_copy: false, oracle: false, draw: false, dspark: false, cut: 0.0 });
            // Three sampled spec sequences per round: 18 over the rounds, every combo once.
            for j in 0..3 {
                let (t, p, k) = combos[(round * 3 + j) % combos.len()];
                let seed = 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(round as u64 * 7 + j as u64 + 1);
                seqs.push(SimSeq { prompt: prompts[(round + j + 1) % 6].to_vec(), temp: t, top_p: p, top_k: k, seed, spec: true, chunk: 0, synth_copy: j == 1, oracle: j != 2, draw: false, dspark: false, cut: 0.0 });
            }
            // A plain sampled decode (spec off for it) and a sampled spec request whose prompt
            // arrives in chunks of 3 while the others decode.
            let (t, p, k) = combos[(round * 5 + 4) % combos.len()];
            seqs.push(SimSeq { prompt: prompts[(round + 4) % 6].to_vec(), temp: t, top_p: p, top_k: k, seed: 77 + round as u64, spec: false, chunk: 0, synth_copy: false, oracle: false, draw: false, dspark: false, cut: 0.0 });
            let long: Vec<u32> = prompts[(round + 5) % 6].iter().chain(prompts[round % 6].iter()).copied().collect();
            seqs.push(SimSeq { prompt: long, temp: t, top_p: p, top_k: k, seed: 991 + round as u64, spec: true, chunk: 3, synth_copy: false, oracle: true, draw: false, dspark: false, cut: 0.0 });
            let refs: Vec<Emitted> = seqs.iter().map(|q| plain_sampled_ranks(NR, q, n_gen)).collect();
            let (got, cover) = sampled_server_sim(NR, &seqs, &refs, n_gen);
            for (i, (g, want)) in got.iter().zip(&refs).enumerate() {
                let q = &seqs[i];
                assert_eq!(g, want, "round {round} seq {i} (T {} top_p {} top_k {} seed {:#x} spec {}): server output differs from plain sampling", q.temp, q.top_p, q.top_k, q.seed, q.spec);
                emitted_total += g.toks.len();
            }
            for k in 0..5 {
                total[k] += cover[k];
            }
        }
        eprintln!("sampled server spec test: {emitted_total} tokens; sampled spec steps {} with accepts {} with 3+ {} copy {}; greedy spec steps {}", total[0], total[1], total[2], total[3], total[4]);
        assert!(total[0] > 0 && total[1] > 0 && total[2] > 0 && total[3] > 0 && total[4] > 0, "coverage: {total:?}");
    }

    /// w19: drafters that sample their proposals with rank 0's draws, through the server path on
    /// 2 ranks. Every step mixes a greedy DSpark sequence (argmax drafts, unchanged), sampled
    /// DSpark sequences whose ops carry the draw (one with synthetic copy plans), a sampled DSpark
    /// sequence without a draw (`--draft-sample off`), a sampled stand-in drafter that samples a
    /// row favouring the reference token with the column's draw, a plain sampled decode and a
    /// chunked prefill (sampled, with draws); confidence cuts on some draws (0 on copy steps, as
    /// the server sends them), over T {0.3, 0.7, 1.0} x top_p {1.0, 0.9} x top_k
    /// {0, 40}. Output == plain sampling token for token, the RNG state after every step == plain
    /// sampling's, every draw a drafter receives (on both ranks) is the request RNG after one draw
    /// per emitted token with the request's parameters, and the ranks log identical commits.
    #[test]
    fn drafter_sampled_server_spec_matches_plain_sampling_two_ranks() {
        const NR: usize = 2;
        let n_gen = 40usize;
        let prompts: [&[u32]; 6] = [&[1, 3, 5, 7, 9, 2, 4, 6], &[2, 4, 6, 2, 4, 6, 8, 10, 1, 3], &[9, 8, 7, 6, 5, 4, 3, 2], &[5, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5], &[11, 13, 17, 19, 23], &[30, 1, 29, 2, 28, 3]];
        let mut combos = Vec::new();
        for &t in &[0.3f32, 0.7, 1.0] {
            for &p in &[1.0f32, 0.9] {
                for &k in &[0usize, 40] {
                    combos.push((t, p, k));
                }
            }
        }
        let mut total: SimCover = [0; 11];
        let mut emitted_total = 0usize;
        let rounds = 12usize;
        for round in 0..rounds {
            let c = |j: usize| combos[(round * 5 + j) % combos.len()];
            let seed = |j: usize| 0xD1B5_4A32_D192_ED03u64.wrapping_mul(round as u64 * 11 + j as u64 + 1);
            let pr = |j: usize| prompts[(round + j) % 6].to_vec();
            let mut seqs = Vec::new();
            seqs.push(SimSeq { prompt: pr(0), temp: 0.0, top_p: 1.0, top_k: 0, seed: 1, spec: true, chunk: 0, synth_copy: false, oracle: false, draw: false, dspark: true, cut: 0.0 });
            for j in 1..3 {
                let (t, p, k) = c(j);
                seqs.push(SimSeq { prompt: pr(j), temp: t, top_p: p, top_k: k, seed: seed(j), spec: true, chunk: 0, synth_copy: j == 2, oracle: false, draw: true, dspark: true, cut: if j == 2 { 0.04 } else { 0.0 } });
            }
            let (t, p, k) = c(3);
            seqs.push(SimSeq { prompt: pr(3), temp: t, top_p: p, top_k: k, seed: seed(3), spec: true, chunk: 0, synth_copy: false, oracle: false, draw: false, dspark: true, cut: 0.0 });
            let (t, p, k) = c(4);
            seqs.push(SimSeq { prompt: pr(4), temp: t, top_p: p, top_k: k, seed: seed(4), spec: true, chunk: 0, synth_copy: round % 2 == 0, oracle: true, draw: true, dspark: false, cut: 0.5 });
            let (t, p, k) = c(5);
            seqs.push(SimSeq { prompt: pr(5), temp: t, top_p: p, top_k: k, seed: seed(5), spec: false, chunk: 0, synth_copy: false, oracle: false, draw: true, dspark: false, cut: 0.0 });
            let long: Vec<u32> = pr(1).iter().chain(pr(2).iter()).copied().collect();
            let (t, p, k) = c(6);
            seqs.push(SimSeq { prompt: long, temp: t, top_p: p, top_k: k, seed: seed(6), spec: true, chunk: 3, synth_copy: false, oracle: true, draw: true, dspark: false, cut: 0.3 });
            let refs: Vec<Emitted> = seqs.iter().map(|q| plain_sampled_ranks(NR, q, n_gen)).collect();
            let (got, cover) = sampled_server_sim(NR, &seqs, &refs, n_gen);
            for (i, (g, want)) in got.iter().zip(&refs).enumerate() {
                let q = &seqs[i];
                assert_eq!(g, want, "round {round} seq {i} (T {} top_p {} top_k {} seed {:#x} draw {} dspark {}): server output differs from plain sampling", q.temp, q.top_p, q.top_k, q.seed, q.draw, q.dspark);
                emitted_total += g.toks.len();
            }
            for k in 0..11 {
                total[k] += cover[k];
            }
        }
        eprintln!(
            "drafter-sampled server test: {emitted_total} tokens; sampled spec steps {} (with accepts {}), with a draw {} (accepts {}), DSpark with a draw {} (accepts {}); greedy spec steps {}; draws checked {}; stand-in cuts {}",
            total[0], total[1], total[5], total[6], total[7], total[8], total[4], total[9], total[10]
        );
        assert!(total[5] > 0 && total[6] > 0 && total[7] > 0 && total[8] > 0 && total[4] > 0 && total[3] > 0 && total[10] > 0, "coverage: {total:?}");
        // Every draw-carrying op reached a drafter on both ranks (free copy steps do not draft).
        assert!(total[9] > 0 && total[9] <= NR as u64 * total[5], "draws checked {} vs ops {}", total[9], total[5]);
    }

    /// `--spec-sample off` semantics on the op level: a sampled request that never drafts is the
    /// plain path; and the server-path test above with spec off for every request matches too
    /// (the reference itself, through the step machinery).
    #[test]
    fn sampled_server_plain_steps_match_plain_sampling_two_ranks() {
        const NR: usize = 2;
        let n_gen = 24usize;
        let seqs: Vec<SimSeq> = (0..4)
            .map(|i| SimSeq { prompt: vec![3 + i as u32, 1, 4, 1, 5], temp: [0.3, 0.7, 1.0, 0.7][i], top_p: [1.0, 0.9, 1.0, 0.9][i], top_k: [0, 40, 5, 0][i], seed: 5 + i as u64, spec: false, chunk: if i == 3 { 2 } else { 0 }, synth_copy: false, oracle: false, draw: false, dspark: false, cut: 0.0 })
            .collect();
        let refs: Vec<Emitted> = seqs.iter().map(|q| plain_sampled_ranks(NR, q, n_gen)).collect();
        let (got, cover) = sampled_server_sim(NR, &seqs, &refs, n_gen);
        assert_eq!(got, refs);
        assert_eq!(cover[0] + cover[4], 0, "no spec steps");
    }

    /// Sampled gamma pricing (w18), with counters shaped like a T=1.0 generative request on
    /// the cluster (p1 = p2 = 0.5, verify k=2 175 ms and k=3 222 ms, draft 23 ms, plain 121 ms
    /// measured against the table's 133.7): the greedy rule (regime 0) drafts on the table's
    /// plain price, the sampled rule prices plain from its measurement and stays plain; a
    /// missing measurement is forced, a marginal choice re-measures after `PLAIN_REFRESH` draft
    /// steps, and the re-probe backs off.
    #[test]
    fn sampled_policy_prices_plain_from_its_measurement() {
        let tk = [0.0, 133.7, 164.8, 193.3, 230.5, 274.5];
        // (gamma, accepted, verify ms): p1 = 0.5 over both widths, p2 = 0.5.
        let steps: Vec<(usize, usize, u64)> = [(1, 0, 175), (1, 1, 175)].repeat(20).into_iter().chain([(2, 0, 222), (2, 0, 222), (2, 1, 222), (2, 2, 222)].repeat(5)).collect();
        let replay = |st: &mut SeqSpec| {
            for &(g, n, v) in &steps {
                st.book(g, g, n, 23_000_000, v * 1_000_000);
                st.book_draft_split(23.0, 0.0, 0);
            }
        };
        let mut st = SeqSpec::default();
        replay(&mut st);
        assert!(st.spec_streak >= PLAIN_PROBE_AFTER);
        assert_eq!(choose_gamma(&st, &tk), 1, "greedy rule: table plain 133.7 makes gamma 1 look better");
        let mut smp = SeqSpec::default();
        smp.enter_regime(crate::model::regime_key(1.0, 1.0, 0));
        replay(&mut smp);
        assert_eq!(choose_gamma(&smp, &tk), 0, "no plain measurement yet: forced plain step");
        for _ in 0..3 {
            smp.book_plain(121.0);
        }
        assert!((smp.plain_ema - 121.0).abs() < 1e-9);
        assert_eq!(choose_gamma(&smp, &tk), 0, "measured plain 121 ms: drafting at p 0.5 loses");
        let mut table = smp;
        table.plain_n = 0;
        table.plain_ema = 0.0;
        table.spec_streak = 0;
        assert_eq!(choose_gamma(&table, &tk), 0, "same counters, table price: under the sampled margin");
        // A predicted 1.05x (inside the margin) stays plain for a sampled sequence only.
        let mut edge = SeqSpec::default();
        let edge_steps: Vec<(usize, usize, u64)> = [(1, 0, 175), (1, 1, 175), (1, 1, 175)].repeat(20).into_iter().chain([(2, 0, 222), (2, 1, 222), (2, 1, 222)].repeat(10)).collect();
        for &(g, n, v) in &edge_steps {
            edge.book(g, g, n, 23_000_000, v * 1_000_000);
            edge.book_draft_split(23.0, 0.0, 0);
        }
        assert_eq!(choose_gamma(&edge, &tk), 1, "greedy: drafts at a predicted 1.13x over the table plain");
        let mut edge_s = SeqSpec::default();
        edge_s.enter_regime(crate::model::regime_key(0.7, 0.95, 0));
        for &(g, n, v) in &edge_steps {
            edge_s.book(g, g, n, 23_000_000, v * 1_000_000);
            edge_s.book_draft_split(23.0, 0.0, 0);
        }
        edge_s.book_plain(124.0);
        edge_s.book_plain(124.0);
        assert_eq!(choose_gamma(&edge_s, &tk), 0, "sampled: 1.05x over a measured 124 ms plain is inside the margin");

        // High acceptance: a measured plain does not stop drafting, and no refresh while the
        // choice is far from marginal.
        let mut hot = SeqSpec::default();
        hot.enter_regime(crate::model::regime_key(0.7, 0.95, 0));
        for _ in 0..80 {
            hot.book(4, 4, 4, 30_000_000, 280_000_000);
            hot.book_draft_split(30.0, 0.0, 0);
        }
        hot.book_plain(121.0);
        hot.book_plain(121.0);
        assert!(hot.spec_streak >= PLAIN_REFRESH);
        assert!(choose_gamma(&hot, &tk) >= 3, "high acceptance keeps drafting");
        // Marginal acceptance after PLAIN_REFRESH draft steps: re-measure plain.
        let mut marg = SeqSpec::default();
        marg.enter_regime(crate::model::regime_key(1.0, 1.0, 0));
        // p1 = 0.75 at both widths, p2 ~ 0: gamma 1 is the best draft, 1.24x a 140 ms plain.
        for (g, n, v) in [(1usize, 0usize, 175u64), (1, 1, 175), (1, 1, 175), (1, 1, 175), (2, 0, 222), (2, 1, 222), (2, 1, 222), (2, 1, 222)].repeat(10) {
            marg.book(g, g, n, 23_000_000, v * 1_000_000);
            marg.book_draft_split(23.0, 0.0, 0);
        }
        marg.book_plain(140.0);
        marg.book_plain(140.0);
        marg.spec_streak = PLAIN_REFRESH - 1;
        assert_eq!(choose_gamma(&marg, &tk), 1, "marginal but not yet due");
        marg.spec_streak = PLAIN_REFRESH;
        assert_eq!(choose_gamma(&marg, &tk), 0, "marginal and due: plain step re-measures");

        // Re-probe backoff: a failed probe doubles the gap; a free draft resets it.
        let mut cold = smp;
        cold.book(0, 0, 0, 0, 0);
        cold.book(0, 0, 0, 0, 0);
        assert_eq!(cold.plain_streak, PROBE_EVERY);
        assert_eq!(choose_gamma(&cold, &tk), 2, "first probe at the base cadence");
        cold.book(2, 2, 0, 23_000_000, 222_000_000);
        assert_eq!(cold.probe_gap, 2 * PROBE_EVERY);
        cold.book(0, 0, 0, 0, 0);
        cold.book(0, 0, 0, 0, 0);
        assert_eq!(choose_gamma(&cold, &tk), 0, "gap doubled: no probe yet");
        cold.book(0, 0, 0, 0, 0);
        cold.book(0, 0, 0, 0, 0);
        assert_eq!(choose_gamma(&cold, &tk), 2, "probe at the doubled gap");
        cold.book(2, 2, 2, 23_000_000, 222_000_000);
        assert_eq!(cold.probe_gap, 4 * PROBE_EVERY);
        cold.book(1, 1, 1, 23_000_000, 175_000_000);
        assert_eq!(cold.probe_gap, 0, "a draft the policy chose itself resets the gap");
        // Greedy sequences never back off (main's cadence).
        let mut g = st;
        g.book(0, 0, 0, 0, 0);
        g.book(0, 0, 0, 0, 0);
        g.book(2, 2, 0, 23_000_000, 222_000_000);
        assert_eq!(g.probe_gap, 0);
    }

    /// w24: a scripted agent session on the server path (rank 0 plans each step, admits through
    /// `Session::admit`, ships the packed step to the worker, which runs `apply_step`), with
    /// the synthetic DSpark drafter on every rank and a fixed gamma schedule so two runs make
    /// the same plans. `keep` / `prune` are `--ckpt-keep` / `--feat-prune`.
    struct W24Run {
        /// Rank 0's draft calls: (slot, position, pending token, gamma, proposals).
        drafts: Vec<(u32, usize, u32, usize, Vec<u32>)>,
        /// Every rank's commits per step: (slot, accepted drafts, bonus).
        commits: Vec<Vec<Vec<(u32, Vec<u32>, u32)>>>,
        /// Per turn: (slot, reused tokens, emitted tokens).
        turns: Vec<(u32, usize, Vec<u32>)>,
        /// Per rank, per slot: feature positions held, checkpoints, drafter context positions
        /// per layer, state fingerprint.
        end: Vec<Vec<(Vec<usize>, Vec<usize>, Vec<Vec<usize>>, u128)>>,
    }

    struct LogDrafter<'a> {
        d: crate::model::DSparkDrafter<'a>,
        log: Vec<(u32, usize, u32, usize, Vec<u32>)>,
    }

    impl Drafter for LogDrafter<'_> {
        fn draft(&mut self, s: &mut Session, comm: &mut dyn Comm, slot: u32, last: u32, gamma: usize) -> Vec<u32> {
            let out = self.d.draft(s, comm, slot, last, gamma);
            self.log.push((slot, s.pos_of(slot), last, gamma, out.clone()));
            out
        }
        fn draft_sampled(&mut self, s: &mut Session, comm: &mut dyn Comm, slot: u32, last: u32, gamma: usize, draw: &DraftDraw) -> Vec<u32> {
            let out = self.d.draft_sampled(s, comm, slot, last, gamma, draw);
            self.log.push((slot, s.pos_of(slot), last, gamma, out.clone()));
            out
        }
        fn accept(&mut self, slot: u32, n: usize, next: u32) {
            self.d.accept(slot, n, next);
        }
        fn reset(&mut self, slot: u32) {
            self.d.reset(slot);
        }
        fn mem_bytes(&self, slot: u32) -> usize {
            self.d.mem_bytes(slot)
        }
        fn fork(&mut self, dst: u32, src: u32, pos: usize) {
            self.d.fork(dst, src, pos);
        }
    }

    /// One request of the script: the prompt is built from earlier turns' outputs.
    #[derive(Clone)]
    struct W24Req {
        prompt: Vec<u32>,
        n_gen: usize,
        temp: f32,
        seed: u64,
    }

    struct W24Job {
        req: W24Req,
        slot: u32,
        reuse: usize,
        fed: usize,
        pending: Option<u32>,
        out: Vec<u32>,
        rng: u64,
        done: bool,
        want: bool,
        spec: bool,
        /// This step's chunk ended at the shared block: checkpoint after it (w26).
        at_block: bool,
    }

    struct W24Sampler<'a> {
        jobs: &'a mut [W24Job],
    }

    impl SpecSampler for W24Sampler<'_> {
        fn sample(&mut self, slot: u32, cands: &[(f32, u32)]) -> u32 {
            let j = self.jobs.iter_mut().find(|j| j.slot == slot && !j.done).unwrap();
            sample_token(cands, j.req.temp, 0.95, 0, &mut j.rng)
        }
    }

    const W24_GAMMAS: [usize; 7] = [3, 1, 2, 0, 3, 3, 2];

    fn w24_script(keep: usize, prune: bool, phases: &(dyn Fn(usize, &[(u32, usize, Vec<u32>)]) -> Option<Vec<W24Req>> + Sync)) -> W24Run {
        w24_script_cfg(keep, prune, (true, crate::model::session::SHARE_MIN_DEFAULT), &|_| 0, phases)
    }

    /// `w24_script` with w26 prefix sharing (`share` = (on, share_min), rank 0's admission) and
    /// a shared-block end per prompt (`block`; 0: none): the prefill stops there and
    /// checkpoints, as the server does.
    fn w24_script_cfg(keep: usize, prune: bool, share: (bool, usize), block: &(dyn Fn(&[u32]) -> usize + Sync), phases: &(dyn Fn(usize, &[(u32, usize, Vec<u32>)]) -> Option<Vec<W24Req>> + Sync)) -> W24Run {
        let nranks = 2;
        let comms = ThreadComm::group(nranks);
        let (to_w, from_r0) = std::sync::mpsc::channel::<(Vec<u32>, Vec<u32>)>();
        let mut from_r0 = Some(from_r0);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            for (r, mut comm) in comms.into_iter().enumerate() {
                let tx = tx.clone();
                let to_w = to_w.clone();
                let inbox = if r == 0 { None } else { from_r0.take() };
                scope.spawn(move || {
                    let w = tiny(r, nranks);
                    let mut s = Session::new(&w, 512, Pool::new(1, None));
                    s.threads_decode = 1;
                    s.threads_batch = 1;
                    s.free_slot(0);
                    s.ckpt_keep = keep;
                    s.feat_prune = prune;
                    (s.prefix_share, s.share_min) = share;
                    let d = crate::model::DSparkDrafter::new(crate::model::draft::tests::synth_draft(r, nranks), &w).unwrap();
                    s.feat.enable(&d.target_ids().to_vec());
                    let mut dr = LogDrafter { d, log: Vec::new() };
                    let mut commits_log: Vec<Vec<(u32, Vec<u32>, u32)>> = Vec::new();
                    let mut turns: Vec<(u32, usize, Vec<u32>)> = Vec::new();
                    if r == 0 {
                        let mut step_no = 0usize;
                        let mut phase = 0usize;
                        let mut pending_ops: Vec<StepOp> = Vec::new();
                        while let Some(reqs) = phases(phase, &turns) {
                            phase += 1;
                            let mut jobs: Vec<W24Job> = Vec::new();
                            let mut ops = std::mem::take(&mut pending_ops);
                            for q in reqs {
                                let a = s.admit(&w, &q.prompt).expect("admit");
                                ops.extend(a.ops);
                                let mut j = W24Job { slot: a.slot, reuse: a.reuse, fed: a.reuse, pending: None, out: Vec::new(), rng: q.seed | 1, done: false, want: false, spec: false, at_block: false, req: q };
                                if j.fed == j.req.prompt.len() {
                                    // Exact hit (as `sched_loop`): checkpoint the prompt and sample
                                    // the stored logits; the first draft then anchors at the
                                    // checkpoint's last position.
                                    let cands = s.tail(j.slot).expect("an exact hit at a checkpoint has its logits");
                                    let op = StepOp::Checkpoint { slot: j.slot };
                                    s.apply_op(&w, &op).unwrap();
                                    ops.push(op);
                                    let t = sample_token(&cands, j.req.temp, 0.95, 0, &mut j.rng);
                                    assert_ne!(t, w.cfg.eos, "pick a script whose exact hit does not end at once");
                                    j.out.push(t);
                                    j.pending = Some(t);
                                }
                                jobs.push(j);
                            }
                            while jobs.iter().any(|j| !j.done) {
                                let mut entries = Vec::new();
                                for j in jobs.iter_mut().filter(|j| !j.done) {
                                    j.want = false;
                                    j.spec = false;
                                    if let Some(t) = j.pending.take() {
                                        let room = j.req.n_gen - j.out.len();
                                        let g = W24_GAMMAS[(step_no + j.slot as usize) % W24_GAMMAS.len()].min(room);
                                        if g == 0 {
                                            entries.push(BatchEntry { slot: j.slot, tokens: vec![t], want_logits: true, verify: false });
                                            j.want = true;
                                        } else {
                                            let sampled = j.req.temp > 0.0;
                                            let draw = sampled.then_some(DraftDraw { rng: j.rng, temperature: j.req.temp, top_p: 0.95, top_k: 0, cut: 0.0 });
                                            ops.push(StepOp::SpecDraft { slot: j.slot, gamma: g as u32, keep: room as u32, copy: None, sample: sampled, draw });
                                            entries.push(BatchEntry { slot: j.slot, tokens: vec![t], want_logits: false, verify: true });
                                            j.spec = true;
                                        }
                                    } else {
                                        let mut n = 8.min(j.req.prompt.len() - j.fed);
                                        let b = block(&j.req.prompt);
                                        if b > j.fed && b < j.fed + n {
                                            n = b - j.fed;
                                        }
                                        let fin = j.fed + n == j.req.prompt.len();
                                        entries.push(BatchEntry { slot: j.slot, tokens: j.req.prompt[j.fed..j.fed + n].to_vec(), want_logits: fin, verify: false });
                                        j.fed += n;
                                        j.want = fin;
                                        j.at_block = b > 0 && j.fed == b;
                                    }
                                }
                                step_no += 1;
                                let desc = StepDesc { ops: std::mem::take(&mut ops), entries };
                                to_w.send((desc.pack_head().unwrap(), desc.flat_tokens())).unwrap();
                                let mut entries = desc.entries;
                                let (out, commits) = {
                                    let mut smp = W24Sampler { jobs: &mut jobs };
                                    execute_step(&w, &mut s, &mut comm, Some(&mut dr), &mut entries, &desc.ops, Some(&mut smp)).unwrap()
                                };
                                commits_log.push(commits.iter().map(|c| (c.slot, c.extra.clone(), c.bonus)).collect());
                                for slot in 0..s.n_slots() as u32 {
                                    s.set_drafter_bytes(slot, dr.mem_bytes(slot));
                                }
                                for j in jobs.iter_mut().filter(|j| !j.done) {
                                    if std::mem::take(&mut j.at_block) {
                                        // The shared block is in the cache: checkpoint it in the next step.
                                        ops.push(StepOp::Checkpoint { slot: j.slot });
                                        s.apply_op(&w, ops.last().unwrap()).unwrap();
                                    }
                                    let mut emit = |j: &mut W24Job, t: u32| -> bool {
                                        if t == w.cfg.eos || j.out.len() >= j.req.n_gen {
                                            return true;
                                        }
                                        j.out.push(t);
                                        j.out.len() >= j.req.n_gen
                                    };
                                    if j.spec {
                                        let c = commits.iter().find(|c| c.slot == j.slot).unwrap();
                                        let mut stop = false;
                                        for &t in &c.extra {
                                            if emit(j, t) {
                                                stop = true;
                                                break;
                                            }
                                        }
                                        if !stop {
                                            stop = c.eos_stop || emit(j, c.bonus);
                                        }
                                        if stop {
                                            j.done = true;
                                        } else {
                                            j.pending = Some(c.bonus);
                                        }
                                    } else if j.want {
                                        if j.fed == j.req.prompt.len() && j.out.is_empty() && j.pending.is_none() {
                                            // Prompt end: checkpoint it in the next step (as `on_logits`).
                                            ops.push(StepOp::Checkpoint { slot: j.slot });
                                            s.apply_op(&w, ops.last().unwrap()).unwrap();
                                        }
                                        let pack = out.per_seq.iter().find(|p| p.slot == j.slot).unwrap();
                                        let t = sample_token(&pack.cands, j.req.temp, 0.95, 0, &mut j.rng);
                                        if emit(j, t) {
                                            j.done = true;
                                        } else {
                                            j.pending = Some(t);
                                        }
                                    }
                                    if j.done {
                                        s.mark_idle(j.slot);
                                    }
                                }
                            }
                            pending_ops = ops;
                            for j in &jobs {
                                turns.push((j.slot, j.reuse, j.out.clone()));
                            }
                        }
                        to_w.send((vec![0], Vec::new())).unwrap();
                    } else {
                        loop {
                            let (head, toks) = inbox.as_ref().unwrap().recv().unwrap();
                            if head[0] == 0 {
                                break;
                            }
                            let mut desc = StepDesc::unpack_head(&head).unwrap();
                            desc.fill_tokens(&toks).unwrap();
                            let (_, commits) = apply_step(&w, &mut s, &mut comm, &mut desc, Some(&mut dr), None).unwrap().unwrap();
                            commits_log.push(commits.iter().map(|c| (c.slot, c.extra.clone(), c.bonus)).collect());
                        }
                    }
                    let end: Vec<(Vec<usize>, Vec<usize>, Vec<Vec<usize>>, u128)> = (0..4u32)
                        .map(|slot| (s.feat.positions(slot), s.checkpoints_of(slot), (0..2).map(|l| dr.d.kv_positions(slot, l)).collect(), s.state_fp(slot)))
                        .collect();
                    tx.send((r, dr.log, commits_log, turns, end)).unwrap();
                });
            }
        });
        drop(tx);
        let mut rows: Vec<_> = rx.try_iter().collect();
        rows.sort_by_key(|r| r.0);
        assert_eq!(rows.len(), nranks);
        assert_eq!(rows[1].1, rows[0].1, "the worker drafted differently from rank 0");
        let end = rows.iter().map(|r| r.4.clone()).collect();
        let commits = rows.iter().map(|r| r.2.clone()).collect();
        let r0 = rows.swap_remove(0);
        W24Run { drafts: r0.1, commits, turns: r0.3, end }
    }

    /// The w24 agent script: conversation A greedy, B sampled, side by side, then follow-ups
    /// that extend the whole previous turn (at-end reuse), drop the previous answer (rollback
    /// to the newest checkpoint), and enough turns to merge checkpoints; then prefix reuse at
    /// A's oldest checkpoint (its first prompt) after the merges.
    fn w24_phases(phase: usize, t: &[(u32, usize, Vec<u32>)]) -> Option<Vec<W24Req>> {
        let pa: Vec<u32> = (0..21u32).map(|i| (i * 5 + 3) % 31 + 1).collect();
        let pb: Vec<u32> = (0..15u32).map(|i| (i * 7 + 2) % 31 + 1).collect();
        let greedy = |prompt: Vec<u32>, n| W24Req { prompt, n_gen: n, temp: 0.0, seed: 0 };
        let sampled = |prompt: Vec<u32>, n, seed| W24Req { prompt, n_gen: n, temp: 0.8, seed };
        // A's prompt in turn k (phase k), rebuilt from the emitted tokens.
        let a_prompt = |k: usize| -> Vec<u32> {
            let mut p = pa.clone();
            for j in 0..k {
                p.extend(&t[a_turn(j)].2);
                p.extend([(j as u32 * 3) % 29 + 2, 17]);
            }
            p
        };
        // Turns are logged in request order: phases 0 and 1 hold A then B, later phases A only.
        fn a_turn(j: usize) -> usize {
            if j < 2 { 2 * j } else { j + 2 }
        }
        Some(match phase {
            0 => vec![greedy(pa.clone(), 10), sampled(pb.clone(), 10, 1)],
            // A extends its whole turn; B drops its answer after 3 tokens (rollback to B's
            // prompt checkpoint, the "client dropped the reasoning" turn).
            1 => {
                let mut b = pb.clone();
                let first = t[1].2.first().copied().unwrap_or(0);
                b.extend([first % 30 + 1, 9, 9]);
                vec![greedy(a_prompt(1), 9), sampled(b, 8, 11)]
            }
            2..=5 => vec![greedy(a_prompt(phase), 7)],
            // A regenerates from its newest prompt (rollback to the newest checkpoint).
            6 => {
                let mut p = a_prompt(5);
                p.push(30);
                vec![greedy(p, 6)]
            }
            // The phase-6 prompt again: an exact hit at A's newest checkpoint (its stored logits,
            // then a draft anchored at the checkpoint's last position).
            7 => {
                let mut p = a_prompt(5);
                p.push(30);
                vec![greedy(p, 6)]
            }
            // A new conversation whose first prompt is A's (prefix reuse at the oldest checkpoint).
            8 => {
                let mut p = pa.clone();
                p.extend([4, 4, 4]);
                vec![sampled(p, 9, 3)]
            }
            _ => return None,
        })
    }

    /// Feature pruning and the checkpoint cap leave DSpark's drafts, the accepted tokens and
    /// every output exactly as main's store (all features, all checkpoints) gives them, greedy
    /// and sampled, across follow-ups, rollbacks and prefix reuse at a checkpoint.
    #[test]
    fn w24_pruned_features_and_capped_checkpoints_keep_drafts() {
        let main = w24_script(0, false, &w24_phases);
        let ours = w24_script(2, true, &w24_phases);
        assert_eq!(ours.turns, main.turns, "outputs or prefix reuse changed");
        assert_eq!(ours.drafts, main.drafts, "a draft changed");
        assert_eq!(ours.commits, main.commits, "acceptance changed");
        // The script reached the paths it is about.
        let reuse: Vec<usize> = main.turns.iter().map(|t| t.1).collect();
        assert_eq!(reuse[0..2], [0, 0]);
        assert_eq!(reuse[2], 21 + main.turns[0].2.len() - 1, "A's follow-up reuses its whole turn (the last token was never fed): {reuse:?}");
        assert!(main.turns[1].2.len() >= 2, "B's first turn must leave tokens past its prompt");
        assert_eq!(reuse[3], 15, "B rolls back to its prompt checkpoint: {reuse:?}");
        // Phase 6 regenerates from A's newest prompt (phase 5's): its length is the first prompt
        // plus every earlier A turn's output and the 2 tokens each next prompt adds.
        let a_out = |j: usize| main.turns[if j < 2 { 2 * j } else { j + 2 }].2.len();
        assert_eq!(reuse[8], 21 + (0..5).map(|j| a_out(j) + 2).sum::<usize>(), "A regenerates from its newest prompt checkpoint: {reuse:?}");
        assert_eq!(reuse[9], reuse[8] + 1, "the repeated prompt is an exact hit at the newest checkpoint: {reuse:?}");
        assert_eq!(*reuse.last().unwrap(), 21, "the new conversation reuses A's first prompt: {reuse:?}");
        assert!(main.drafts.iter().filter(|d| !d.4.is_empty()).count() > 20, "too few drafts to compare");
        for r in 0..2 {
            for slot in 0..2 {
                let (ref fm, ref cm, ref km, fpm) = main.end[r][slot];
                let (ref fo, ref co, ref ko, fpo) = ours.end[r][slot];
                assert_eq!(fpm, fpo, "rank {r} slot {slot}: cache state");
                assert_eq!(km, ko, "rank {r} slot {slot}: drafter context positions");
                assert!(co.len() <= 3 && co.len() <= cm.len(), "rank {r} slot {slot}: {co:?} vs {cm:?}");
                assert!(fo.len() < fm.len() && fo.len() <= co.len() + 12, "rank {r} slot {slot}: {} feature rows kept of {}", fo.len(), fm.len());
            }
        }
    }

    /// w26: what DSpark reads after a fork is what it reads after a fresh prefill. The source
    /// prefills a shared block (checkpointed at its end, as the server does), a task, then
    /// decodes with drafts over two turns while its features are pruned (so below its dirty mark
    /// the fork can only take the drafter's context K/V from the source's drafter). A fork at
    /// the block end continued with a suffix then holds the same drafter context K/V (every
    /// layer, bit for bit), drafts the same tokens (argmax and sampled), and emits the same
    /// tokens through `generate` (same drafts, same verify outcomes) as a fresh session that
    /// fed block + suffix; the source's own drafter state is untouched.
    #[test]
    fn forked_slot_drafts_like_a_fresh_prefill() {
        let w = tiny(0, 1);
        let new_pair = || {
            let mut s = Session::new(&w, 128, Pool::new(1, None));
            s.threads_decode = 1;
            s.threads_batch = 1;
            s.spec_tk = [0.0, 40.0, 40.0, 40.0, 40.0, 40.0];
            // A 12-position SWA window: the fork's first draft (7 suffix tokens past the block)
            // reads 4 SWA rows below the block end, which the source must have kept.
            let mut dw = crate::model::draft::tests::synth_draft(0, 1);
            dw.cfg.n_swa = 12;
            let d = crate::model::DSparkDrafter::new(dw, &w).unwrap();
            s.feat.enable(&d.target_ids().to_vec());
            (s, LogDrafter { d, log: Vec::new() })
        };
        let sys: Vec<u32> = (0..13u32).map(|i| (i * 5 + 3) % 31 + 1).collect();
        let suffix = [17u32, 3, 9, 30, 2, 8, 11];
        let mut comm = Solo;
        // Source.
        let (mut s, mut d) = new_pair();
        feed(&w, &mut s, &mut comm, 0, &sys[..7], false);
        feed(&w, &mut s, &mut comm, 0, &sys[7..], false);
        s.apply_op(&w, &StepOp::Checkpoint { slot: 0 }).unwrap();
        for turn in [vec![9u32, 8, 7, 6, 5, 4], vec![2, 2, 21, 22]] {
            let first = feed(&w, &mut s, &mut comm, 0, &turn, true).best.1;
            s.apply_op(&w, &StepOp::Checkpoint { slot: 0 }).unwrap();
            generate(&w, &mut s, &mut comm, &mut d, 0, first, 12).unwrap();
            s.prune_features(0);
        }
        assert!(d.log.iter().any(|x| !x.4.is_empty()), "the source drafted");
        // Below the block end only its checkpoint's anchor row is left.
        assert_eq!(s.feat.positions(0).iter().filter(|&&p| p < sys.len()).copied().collect::<Vec<_>>(), vec![sys.len() - 1], "{:?}", s.feat.positions(0));
        let src_kv: Vec<_> = (0..2).map(|l| d.d.kv_bits(0, l, 0)).collect();
        let fork = StepOp::Fork { slot: 1, src: 0, pos: sys.len() as u32 };
        s.apply_op(&w, &fork).unwrap();
        sync_drafter(&mut d, std::slice::from_ref(&fork));
        assert_eq!((0..2).map(|l| d.d.kv_bits(0, l, 0)).collect::<Vec<_>>(), src_kv, "the fork changed the source's drafter");
        // Fresh reference.
        let (mut r, mut dr) = new_pair();
        feed(&w, &mut r, &mut comm, 0, &sys[..7], false);
        feed(&w, &mut r, &mut comm, 0, &sys[7..], false);
        r.apply_op(&w, &StepOp::Checkpoint { slot: 0 }).unwrap();
        // Both: the suffix, a prompt checkpoint, one argmax and one sampled draft, then decode.
        let mut run = |s: &mut Session, d: &mut LogDrafter, slot: u32| {
            let first = feed(&w, s, &mut comm, slot, &suffix, true).best.1;
            s.apply_op(&w, &StepOp::Checkpoint { slot }).unwrap();
            let greedy = d.draft(s, &mut comm, slot, first, 4);
            let draw = DraftDraw { rng: 0x9e37_79b9_7f4a_7c15, temperature: 0.8, top_p: 0.95, top_k: 0, cut: 0.0 };
            let sampled = d.draft_sampled(s, &mut comm, slot, first, 4, &draw);
            let kv: Vec<_> = (0..2).map(|l| d.d.kv_bits(slot, l, 0)).collect();
            d.log.clear();
            let out = generate(&w, s, &mut comm, d, slot, first, 14).unwrap();
            let drafts: Vec<_> = d.log.iter().map(|x| (x.1, x.2, x.3, x.4.clone())).collect();
            (greedy, sampled, kv, out, drafts, s.state_fp(slot))
        };
        let got = run(&mut s, &mut d, 1);
        let want = run(&mut r, &mut dr, 0);
        assert!(!want.0.is_empty() && !want.1.is_empty(), "the reference drafted");
        assert_eq!(got.0, want.0, "argmax draft");
        assert_eq!(got.1, want.1, "sampled draft");
        assert_eq!(got.2, want.2, "drafter context K/V after the first draft");
        assert_eq!(got.3, want.3, "emitted tokens");
        assert!(want.4.iter().filter(|x| !x.3.is_empty()).count() >= 3, "too few drafts to compare");
        assert_eq!(got.4, want.4, "drafts while decoding");
        assert_eq!(got.5, want.5, "cache state");
    }

    /// w27: a fork at a source's live end (no checkpoint there) drafts like a fresh prefill.
    /// The source drafted over a turn (its features pruned, its drafter holding context K/V),
    /// then prefills its next prompt and stops a chunk at P inside it, where another request's
    /// prompt leaves it. The fork, continued with a suffix, holds the same drafter context K/V,
    /// drafts the same tokens (argmax and sampled) and emits the same tokens through `generate`
    /// as a fresh session that fed the same tokens; the source's drafter is untouched.
    #[test]
    fn live_fork_drafts_like_a_fresh_prefill() {
        let w = tiny(0, 1);
        let new_pair = || {
            let mut s = Session::new(&w, 128, Pool::new(1, None));
            s.threads_decode = 1;
            s.threads_batch = 1;
            s.spec_tk = [0.0, 40.0, 40.0, 40.0, 40.0, 40.0];
            let mut dw = crate::model::draft::tests::synth_draft(0, 1);
            dw.cfg.n_swa = 12;
            let d = crate::model::DSparkDrafter::new(dw, &w).unwrap();
            s.feat.enable(&d.target_ids().to_vec());
            (s, LogDrafter { d, log: Vec::new() })
        };
        let sys: Vec<u32> = (0..13u32).map(|i| (i * 5 + 3) % 31 + 1).collect();
        let suffix = [17u32, 3, 9, 30, 2, 8, 11];
        let mut comm = Solo;
        let (mut s, mut d) = new_pair();
        feed(&w, &mut s, &mut comm, 0, &sys[..7], false);
        feed(&w, &mut s, &mut comm, 0, &sys[7..], false);
        s.apply_op(&w, &StepOp::Checkpoint { slot: 0 }).unwrap();
        let first = feed(&w, &mut s, &mut comm, 0, &[9, 8, 7, 6, 5, 4], true).best.1;
        s.apply_op(&w, &StepOp::Checkpoint { slot: 0 }).unwrap();
        generate(&w, &mut s, &mut comm, &mut d, 0, first, 12).unwrap();
        s.prune_features(0);
        assert!(d.log.iter().any(|x| !x.4.is_empty()), "the source drafted");
        // Its next prompt: two chunks, the second ending at P.
        feed(&w, &mut s, &mut comm, 0, &[2, 2, 21, 22, 23], false);
        feed(&w, &mut s, &mut comm, 0, &[24, 25, 26, 27], false);
        let p = s.pos_of(0);
        assert!(!s.checkpoints_of(0).contains(&p));
        let toks = s.tokens_of(0);
        let src_kv: Vec<_> = (0..2).map(|l| d.d.kv_bits(0, l, 0)).collect();
        let fork = StepOp::Fork { slot: 1, src: 0, pos: p as u32 };
        s.apply_op(&w, &fork).unwrap();
        sync_drafter(&mut d, std::slice::from_ref(&fork));
        assert_eq!((0..2).map(|l| d.d.kv_bits(0, l, 0)).collect::<Vec<_>>(), src_kv, "the fork changed the source's drafter");
        // The fresh reference holds a checkpoint at P too (the fork's own), so the drafter keeps
        // the same checkpoint windows; a second reference without it drafts the same tokens
        // (window rows outside the current draft's window are kept, never read).
        let fresh = |ckpt: bool, comm: &mut Solo| {
            let (mut r, dr) = new_pair();
            for ch in toks.chunks(8) {
                feed(&w, &mut r, comm, 0, ch, false);
            }
            if ckpt {
                r.apply_op(&w, &StepOp::Checkpoint { slot: 0 }).unwrap();
            }
            (r, dr)
        };
        let (mut r, mut dr) = fresh(true, &mut comm);
        let (mut r2, mut dr2) = fresh(false, &mut comm);
        let mut run = |s: &mut Session, d: &mut LogDrafter, slot: u32| {
            let first = feed(&w, s, &mut comm, slot, &suffix, true).best.1;
            s.apply_op(&w, &StepOp::Checkpoint { slot }).unwrap();
            let greedy = d.draft(s, &mut comm, slot, first, 4);
            let draw = DraftDraw { rng: 0x9e37_79b9_7f4a_7c15, temperature: 0.8, top_p: 0.95, top_k: 0, cut: 0.0 };
            let sampled = d.draft_sampled(s, &mut comm, slot, first, 4, &draw);
            let kv: Vec<_> = (0..2).map(|l| d.d.kv_bits(slot, l, 0)).collect();
            d.log.clear();
            let out = generate(&w, s, &mut comm, d, slot, first, 14).unwrap();
            let drafts: Vec<_> = d.log.iter().map(|x| (x.1, x.2, x.3, x.4.clone())).collect();
            (greedy, sampled, kv, out, drafts, s.state_fp(slot))
        };
        let got = run(&mut s, &mut d, 1);
        let want = run(&mut r, &mut dr, 0);
        let plain = run(&mut r2, &mut dr2, 0);
        assert!(!want.0.is_empty() && !want.1.is_empty(), "the reference drafted");
        assert_eq!(got.0, want.0, "argmax draft");
        assert_eq!(got.1, want.1, "sampled draft");
        assert_eq!(got.2, want.2, "drafter context K/V after the first draft");
        assert_eq!(got.3, want.3, "emitted tokens");
        assert!(want.4.iter().filter(|x| !x.3.is_empty()).count() >= 3, "too few drafts to compare");
        assert_eq!(got.4, want.4, "drafts while decoding");
        assert_eq!(got.5, want.5, "cache state");
        assert_eq!((&got.0, &got.1, &got.3, &got.4, got.5), (&plain.0, &plain.1, &plain.3, &plain.4, plain.5), "drafts and output of a fresh prefill without the checkpoint at P");
    }

    /// The w26 agent script: conversations that share a 13-token system block. A (greedy)
    /// alone; C (sampled) while A is idle; A's next turn and D (greedy) together, so D forks a
    /// running source that decodes in the same steps; E (sampled) and C's follow-up without its
    /// reply (a rollback on a forked slot) together; G (greedy).
    fn w26_phases(phase: usize, t: &[(u32, usize, Vec<u32>)]) -> Option<Vec<W24Req>> {
        let sys: Vec<u32> = (0..13u32).map(|i| (i * 5 + 3) % 31 + 1).collect();
        let with = |tail: &[u32]| -> Vec<u32> { sys.iter().chain(tail).copied().collect() };
        let greedy = |prompt: Vec<u32>, n| W24Req { prompt, n_gen: n, temp: 0.0, seed: 0 };
        let sampled = |prompt: Vec<u32>, n, seed| W24Req { prompt, n_gen: n, temp: 0.8, seed };
        let pa = with(&[9, 8, 7, 6, 5]);
        let pc = with(&[4, 4, 2, 21]);
        Some(match phase {
            0 => vec![greedy(pa, 12)],
            1 => vec![sampled(pc, 10, 5)],
            2 => {
                let mut a2 = pa.clone();
                a2.extend(&t[0].2);
                a2.extend([3, 17]);
                vec![greedy(a2, 8), greedy(with(&[30, 1, 12]), 9)]
            }
            3 => {
                let mut f = pc.clone();
                let first = t[1].2.first().copied().unwrap_or(0);
                f.extend([first % 30 + 1, 9]);
                vec![sampled(with(&[11, 22, 7, 7, 1]), 9, 9), greedy(f, 7)]
            }
            4 => vec![greedy(with(&[6, 6]), 8)],
            _ => return None,
        })
    }

    /// w26 on two ranks with DSpark, greedy and sampled: with prefix sharing every new
    /// conversation forks the shared block (from an idle source, from a running one, and after
    /// the source's ring wrapped), a follow-up rolls back a forked slot, the worker drafts
    /// exactly as rank 0, and every output equals main's admission (no block checkpoint, no
    /// fork: every new conversation prefilled in full).
    #[test]
    fn w26_forked_conversations_match_full_prefills() {
        let block = |p: &[u32]| if p.len() > 13 { 13 } else { 0 };
        let ours = w24_script_cfg(3, true, (true, 8), &block, &w26_phases);
        let main = w24_script_cfg(3, true, (false, 8), &|_| 0, &w26_phases);
        let outs = |r: &W24Run| r.turns.iter().map(|t| t.2.clone()).collect::<Vec<_>>();
        assert_eq!(outs(&ours), outs(&main), "outputs changed");
        let reuse = |r: &W24Run| r.turns.iter().map(|t| t.1).collect::<Vec<_>>();
        let (a_len, c_len) = (18, 17);
        assert_eq!(reuse(&ours), vec![0, 13, a_len + 11, 13, 13, c_len, 13], "slots {:?}", ours.turns.iter().map(|t| t.0).collect::<Vec<_>>());
        assert_eq!(reuse(&main), vec![0, 0, a_len + 11, 0, 0, c_len, 0]);
        // D (turn 3) forked A's slot while A's next turn (turn 2) ran on it.
        assert_eq!(ours.turns[2].0, ours.turns[0].0);
        assert_ne!(ours.turns[3].0, ours.turns[2].0);
        assert!(ours.drafts.iter().filter(|d| !d.4.is_empty()).count() > 20, "too few drafts");
        assert!(ours.turns.iter().all(|t| !t.2.is_empty()));
    }
}
