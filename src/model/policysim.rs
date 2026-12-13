//! Offline gamma-policy simulator over `--spec-record` logs (`quill policysim`).
//!
//! Greedy speculative decoding emits exactly the plain token sequence, and the draft at output
//! position `j` depends only on the committed prefix (see `spec::record`). One recorded gamma-7
//! draft per position therefore gives L(j), the number of its leading tokens that equal the plain
//! continuation, and any gamma policy replays exactly: at `j` choose `g`, accept `min(g, L(j))`,
//! continue at `j + accepted + 1`. Costs come from the same recording: verify ms per k measured
//! with the real drafted tokens, draft ms per gamma measured without context inject, the inject
//! cost per row, and the rollback cost.
//!
//! The replay follows `spec::generate` step for step (length cap, final feed, booking through
//! [`SeqSpec::book`]), so main's policy and the shipped policy run their real code here.

use super::session::{SeqSpec, SpecCopy, SPEC_MAX_GAMMA, SPEC_MAX_K};
use super::spec::{agreement, choose_gamma, choose_gamma_capped, choose_gamma_main, choose_gamma_probe, context_lookup, copy_cut, copy_run, copy_verify, parse_spec_tk, plan_spec, CopyOpts, COPY_LOOKUP_N, COPY_MIN_MATCH, COPY_RUN_CAP, POLICY_DEFAULT, SPEC_COPY_MAX_K};

/// Widest verify the simulator prices (the longer copy verify's ceiling, w16).
pub const SIM_MAX_K: usize = SPEC_COPY_MAX_K;
use anyhow::{bail, Context, Result};
use std::collections::HashMap;

/// One recorded output position.
#[derive(Clone, Debug, Default)]
pub struct Pos {
    pub d7: Vec<u32>,
    /// Leading `d7` tokens equal to the plain continuation (truncated at the end of the output).
    pub l: usize,
    pub d7_ms: f64,
    pub inj_ms: f64,
    pub inj_rows: u64,
    pub gt: usize,
    pub dg_ms: f64,
    pub bodyg_ms: f64,
    pub prefix: bool,
    pub k: usize,
    pub verify_ms: f64,
    pub vmatch: usize,
    pub rb_ms: f64,
    /// Drafter score (best softcapped logit) of each `d7` token, when recorded.
    pub sc: Vec<f32>,
    /// The timed verify fed the known output (`vsrc=fut`, w16), not d7's prefix.
    pub vfut: bool,
}

/// One recorded prompt.
#[derive(Clone, Debug, Default)]
pub struct Rec {
    pub name: String,
    /// Target position of output token 0 (the prompt length).
    pub prompt_len: usize,
    /// The plain output, `n_gen` tokens.
    pub out: Vec<u32>,
    /// Positions `0 .. n_gen - 1` (the last token is only fed, never drafted from).
    pub pos: Vec<Pos>,
    pub final_ms: f64,
    /// Rank-0 context signals per position (empty without the prompt ids).
    pub sig: Vec<Sig>,
    /// Costs to use instead of this recording's own (e.g. cluster costs for a Mac recording).
    pub costs: Option<Costs>,
}

/// This recording's costs, or its override.
pub fn costs_of(r: &Rec) -> Costs {
    r.costs.clone().unwrap_or_else(|| Costs::from_recs(&[r]))
}

/// What rank 0 can know at position j from the token history alone: `s`, the longest suffix of
/// prompt + output[..=j] (at most [`LOOKUP_N`] tokens) seen earlier, before drafting; and after
/// drafting, `agree`, the leading drafts equal to the tokens that followed that earlier copy.
/// `cont` is that continuation (up to `SIM_MAX_K - 1` tokens, w16) and `lcont` how many of its
/// leading tokens equal the plain output (exact: greedy spec emits the plain sequence).
#[derive(Clone, Debug, Default)]
pub struct Sig {
    pub s: usize,
    pub agree: usize,
    pub cont: Vec<u32>,
    pub lcont: usize,
    /// [`copy_run`] at this position (the live rank 0 computes it the same way).
    pub run: usize,
}

/// Longest context suffix the lookup signal matches (the live loop's).
pub const LOOKUP_N: usize = COPY_LOOKUP_N;

/// Fill [`Rec::sig`] from the prompt token ids.
pub fn add_signals(r: &mut Rec, prompt: &[u32]) {
    let mut ctx: Vec<u32> = prompt.to_vec();
    r.sig.clear();
    for (j, p) in r.pos.iter().enumerate() {
        ctx.push(r.out[j]);
        // The first 7 tokens are what w14's 7-token lookup returned (same occurrence).
        let (s, cont) = context_lookup(&ctx, LOOKUP_N, SIM_MAX_K - 1);
        let agree = if s >= 2 { agreement(&cont[..cont.len().min(SPEC_MAX_GAMMA)], &p.d7) } else { 0 };
        let lcont = agreement(&cont, &r.out[j + 1..]);
        let run = copy_run(&ctx, COPY_RUN_CAP);
        r.sig.push(Sig { s, agree, cont, lcont, run });
    }
}

fn kv(line: &str) -> HashMap<&str, &str> {
    line.split_whitespace().filter_map(|w| w.split_once('=')).collect()
}

fn num<T: std::str::FromStr + Default>(m: &HashMap<&str, &str>, k: &str) -> T {
    m.get(k).and_then(|v| v.parse().ok()).unwrap_or_default()
}

/// Parse a recorder log (rank 0's stderr, plus the `generated:` line from stdout; the cluster
/// log has both, a Mac sim needs the two files concatenated).
pub fn parse_rec(name: &str, text: &str) -> Result<Rec> {
    let mut r = Rec { name: name.to_string(), ..Default::default() };
    let mut have_start = false;
    for line in text.lines() {
        // ssh merges the remote stdout and stderr streams locally, so the `generated:` line can
        // start in the middle of a stderr line; it always runs to the end of its line.
        if let Some(at) = line.find("generated: ") {
            let rest = &line[at + "generated: ".len()..];
            r.out = rest.trim().split(',').filter(|t| !t.is_empty()).map(|t| t.parse().context("generated token")).collect::<Result<_>>()?;
        } else if let Some(rest) = line.strip_prefix("spec rec start ") {
            let m = kv(rest);
            r.prompt_len = num(&m, "prompt_pos");
            have_start = true;
        } else if let Some(rest) = line.strip_prefix("spec rec final ") {
            r.final_ms = num(&kv(rest), "verify_ms");
        } else if let Some(rest) = line.strip_prefix("spec rec j=") {
            let m = kv(line.strip_prefix("spec rec ").unwrap());
            let j: usize = rest.split_whitespace().next().unwrap_or("").parse().context("spec rec j")?;
            if j != r.pos.len() {
                bail!("{name}: spec rec j={j} out of order (expected {})", r.pos.len());
            }
            let d7 = m.get("d7").map(|v| v.split(',').filter(|t| !t.is_empty()).filter_map(|t| t.parse().ok()).collect()).unwrap_or_default();
            r.pos.push(Pos {
                d7,
                l: 0,
                d7_ms: num(&m, "d7_ms"),
                inj_ms: num(&m, "inj_ms"),
                inj_rows: num(&m, "inj_rows"),
                gt: num(&m, "gt"),
                dg_ms: num(&m, "dg_ms"),
                bodyg_ms: num(&m, "bodyg_ms"),
                prefix: num::<u32>(&m, "prefix") == 1,
                k: num(&m, "k"),
                verify_ms: num(&m, "verify_ms"),
                vmatch: num(&m, "vmatch"),
                rb_ms: num(&m, "rb_ms"),
                sc: m.get("sc").map(|v| v.split(',').filter_map(|t| t.parse().ok()).collect()).unwrap_or_default(),
                vfut: m.get("vsrc") == Some(&"fut"),
            });
        }
    }
    if !have_start || r.out.is_empty() || r.pos.is_empty() {
        bail!("{name}: not a --spec-record log (start={have_start}, generated={}, positions={})", r.out.len(), r.pos.len());
    }
    if r.pos.len() + 1 != r.out.len() {
        bail!("{name}: {} positions for {} generated tokens", r.pos.len(), r.out.len());
    }
    let out = r.out.clone();
    for (j, p) in r.pos.iter_mut().enumerate() {
        p.l = p.d7.iter().enumerate().take_while(|&(i, t)| out.get(j + 1 + i) == Some(t)).count();
    }
    Ok(r)
}

/// Recorder self-checks: every gamma-g draft was the prefix of the gamma-7 draft, and every
/// verify matched `min(L, k - 1)` drafts (where the compared drafts lie inside the output).
pub fn check_rec(r: &Rec) -> (usize, usize, usize) {
    let bad_prefix = r.pos.iter().filter(|p| !p.prefix).count();
    let mut compared = 0;
    let mut bad_verify = 0;
    for (j, p) in r.pos.iter().enumerate() {
        if p.k >= 2 && j + p.k <= r.out.len() {
            compared += 1;
            // A verify of the known output matches all of it.
            let want = if p.vfut { p.k - 1 } else { p.l.min(p.k - 1) };
            if p.vmatch != want {
                bad_verify += 1;
            }
        }
    }
    (bad_prefix, bad_verify, compared)
}

/// Step costs in milliseconds.
#[derive(Clone, Debug)]
pub struct Costs {
    /// Verify (or plain, k = 1) step time per k, real drafted tokens. k up to [`SIM_MAX_K`];
    /// a k with no samples is filled by [`Costs::fill_k`] (`verify_n` stays 0 there).
    pub verify: [f64; SIM_MAX_K + 1],
    pub verify_n: [usize; SIM_MAX_K + 1],
    /// Every measured verify per k (for the noisy replay).
    pub verify_samples: Vec<Vec<f64>>,
    /// Drafter call wall time per gamma with no context inject.
    pub draft: [f64; SPEC_MAX_GAMMA + 1],
    /// Block + Markov part of that call (what the live loop books as the draft body).
    pub body: [f64; SPEC_MAX_GAMMA + 1],
    /// Context inject: `inj1 + inj_row * (rows - 1)`.
    pub inj1: f64,
    pub inj_row: f64,
    /// Rollback after a step that rejected drafts.
    pub rollback: f64,
    /// Per-step loop overhead (gamma broadcast, booking, drafter accept) outside the timings above.
    pub ovh_plain: f64,
    pub ovh_draft: f64,
    /// One extra rank-0 broadcast (an all-gather of one word).
    pub bcast: f64,
}

fn mean(v: &[f64]) -> f64 {
    if v.is_empty() {
        0.0
    } else {
        v.iter().sum::<f64>() / v.len() as f64
    }
}

impl Costs {
    pub fn from_recs(recs: &[&Rec]) -> Costs {
        let mut vs: Vec<Vec<f64>> = vec![Vec::new(); SIM_MAX_K + 1];
        let mut ds: Vec<Vec<f64>> = vec![Vec::new(); SPEC_MAX_GAMMA + 1];
        let mut bs: Vec<Vec<f64>> = vec![Vec::new(); SPEC_MAX_GAMMA + 1];
        let mut inj1 = Vec::new();
        let mut cold = Vec::new();
        let mut rb = Vec::new();
        for r in recs {
            for (j, p) in r.pos.iter().enumerate() {
                if p.k >= 1 && p.k <= SIM_MAX_K {
                    vs[p.k].push(p.verify_ms);
                }
                if p.gt >= 1 && p.gt <= SPEC_MAX_GAMMA {
                    ds[p.gt].push(p.dg_ms);
                    bs[p.gt].push(p.bodyg_ms);
                }
                if j == 0 && p.inj_rows > 1 {
                    cold.push((p.inj_rows as f64, p.inj_ms));
                } else if p.inj_rows == 1 {
                    inj1.push(p.inj_ms);
                }
                if p.k >= 2 && p.rb_ms > 0.0 {
                    rb.push(p.rb_ms);
                }
            }
        }
        let mut c = Costs {
            verify: [0.0; SIM_MAX_K + 1],
            verify_n: [0; SIM_MAX_K + 1],
            verify_samples: vs.clone(),
            draft: [0.0; SPEC_MAX_GAMMA + 1],
            body: [0.0; SPEC_MAX_GAMMA + 1],
            inj1: mean(&inj1),
            inj_row: 0.0,
            rollback: if rb.is_empty() { 1.3 } else { mean(&rb) },
            ovh_plain: 0.05,
            ovh_draft: 0.1,
            bcast: 0.15,
        };
        for k in 1..=SIM_MAX_K {
            c.verify[k] = mean(&vs[k]);
            c.verify_n[k] = vs[k].len();
        }
        for g in 1..=SPEC_MAX_GAMMA {
            c.draft[g] = mean(&ds[g]);
            c.body[g] = mean(&bs[g]);
        }
        let slopes: Vec<f64> = cold.iter().map(|&(rows, ms)| ((ms - c.inj1) / (rows - 1.0)).max(0.0)).collect();
        c.inj_row = mean(&slopes);
        c.fill_k(None);
        c
    }

    /// Fill every k with no samples from the widest measured k below it: plus the `pooled`
    /// costs' increment over the same span when they measured k, else the last measured slope.
    pub fn fill_k(&mut self, pooled: Option<&Costs>) {
        for k in 2..=SIM_MAX_K {
            if self.verify_n[k] > 0 {
                continue;
            }
            let Some(m) = (1..k).rev().find(|&m| self.verify_n[m] > 0) else {
                continue;
            };
            self.verify[k] = match pooled {
                Some(p) if p.verify_n[k] > 0 && p.verify_n[m] > 0 => self.verify[m] + (p.verify[k] - p.verify[m]),
                _ => {
                    let slope = match (1..m).rev().find(|&q| self.verify_n[q] > 0) {
                        Some(q) => (self.verify[m] - self.verify[q]) / (m - q) as f64,
                        None => 0.0,
                    };
                    self.verify[m] + slope * (k - m) as f64
                }
            };
        }
    }

    pub fn inject(&self, rows: usize) -> f64 {
        if rows == 0 {
            0.0
        } else {
            self.inj1 + self.inj_row * (rows - 1) as f64
        }
    }

    pub fn draft_wall(&self, gamma: usize, rows: usize) -> f64 {
        self.draft[gamma.min(SPEC_MAX_GAMMA)] + self.inject(rows)
    }
}

/// Timing source for one replay: the means, or per-k samples drawn with a seeded LCG.
struct Clock<'a> {
    c: &'a Costs,
    seed: Option<u64>,
    /// (step index, ms): that step's verify (or plain step) stalls for `ms` instead.
    spike: Option<(usize, f64)>,
    step: usize,
}

impl Clock<'_> {
    fn verify(&mut self, k: usize) -> f64 {
        let step = self.step;
        self.step += 1;
        if let Some((at, ms)) = self.spike {
            if at == step {
                return ms;
            }
        }
        let k = k.clamp(1, SIM_MAX_K);
        match self.seed.as_mut() {
            Some(s) if !self.c.verify_samples[k].is_empty() => {
                *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let v = &self.c.verify_samples[k];
                v[((*s >> 33) as usize) % v.len()]
            }
            _ => self.c.verify[k],
        }
    }
}

/// A gamma policy as rank 0 runs it: it sees the booked [`SeqSpec`] and nothing else, except
/// policies that keep extra private state (w12's recency), which `observe` updates.
pub trait Policy {
    fn name(&self) -> String;
    fn choose(&mut self, st: &SeqSpec) -> usize;
    fn observe(&mut self, _gamma: usize, _drafts: usize, _n_accept: usize) {}
    /// Gamma before drafting, given the pre-draft signal (`s` only; `agree` is not known yet).
    fn choose_sig(&mut self, st: &SeqSpec, _s: usize) -> usize {
        self.choose(st)
    }
    /// After drafting `drafted` tokens: how many to verify, given the agreement signal.
    fn after_draft(&mut self, _st: &SeqSpec, _agree: usize, drafted: usize) -> usize {
        drafted
    }
    /// True when `after_draft` can cut drafts (the live loop then broadcasts a second word).
    fn truncates(&self) -> bool {
        false
    }
    /// Copy-aware plan (w16, the live `plan_spec`): the drafter width and the copy data, from
    /// the context signal at this position and the draft cap. `None`: the policy uses
    /// `choose_sig` / `after_draft` instead.
    fn plan_copy(&mut self, _st: &SeqSpec, _sig: &Sig, _cap: usize) -> Option<(usize, Option<SpecCopy>)> {
        None
    }
}

/// The live w16 policy: `choose_gamma` plus the copy extension through the same
/// [`plan_spec`] / [`copy_verify`] the live loops run, with `opts` (w14 = `CopyOpts::W14`).
pub struct W16 {
    pub tk: [f64; 6],
    pub opts: CopyOpts,
    pub label: String,
}

impl W16 {
    pub fn new(tk: [f64; 6], opts: CopyOpts) -> W16 {
        let label = if opts == CopyOpts::W14 {
            "w14 (plan_spec)".to_string()
        } else {
            format!(
                "k{}{}{}{}{}",
                opts.max_k,
                if opts.trust { "t" } else { "" },
                if opts.ext_after > 0 && opts.max_k > SPEC_MAX_K { format!("e{}", opts.ext_after) } else { String::new() },
                if opts.ext_run > 0 && opts.max_k > SPEC_MAX_K { format!("r{}", opts.ext_run) } else { String::new() },
                if opts.free_after > 0 { format!(" free{}m{}", opts.free_after, opts.free_match) } else { String::new() }
            )
        };
        W16 { tk, opts, label }
    }
}

impl Policy for W16 {
    fn name(&self) -> String {
        self.label.clone()
    }
    fn choose(&mut self, st: &SeqSpec) -> usize {
        choose_gamma(st, &self.tk)
    }
    fn plan_copy(&mut self, st: &SeqSpec, sig: &Sig, cap: usize) -> Option<(usize, Option<SpecCopy>)> {
        let run = if sig.s >= COPY_MIN_MATCH && self.opts.needs_run() { sig.run } else { sig.s };
        Some(plan_spec(POLICY_DEFAULT, st, &self.tk, (sig.s, &sig.cont), run, cap, &self.opts))
    }
}

/// Main's policy (`choose_gamma_main`) with the `--spec-tk` table.
pub struct Main {
    pub tk: [f64; 6],
}

impl Policy for Main {
    fn name(&self) -> String {
        "main".into()
    }
    fn choose(&mut self, st: &SeqSpec) -> usize {
        choose_gamma_main(st, &self.tk)
    }
}

/// Main's policy with another gamma cap.
pub struct MainCap {
    pub tk: [f64; 6],
    pub cap: usize,
}

impl Policy for MainCap {
    fn name(&self) -> String {
        format!("main-cap{}", self.cap)
    }
    fn choose(&mut self, st: &SeqSpec) -> usize {
        choose_gamma_capped(st, &self.tk, self.cap, false)
    }
}

/// The shipped default policy exactly as `generate` runs it: `choose_gamma` (main's rule on
/// winsorized costs), plus the copy extension (wide draft when the context suffix matched
/// `COPY_MIN_MATCH` tokens, then `copy_cut`).
pub struct Default_ {
    pub tk: [f64; 6],
    pub base: usize,
    pub wide: bool,
    /// Search harness only: a re-probe cadence other than the shipped one (0 = shipped).
    pub probe: u16,
    /// Search harness only: copy extension off.
    pub no_copy: bool,
}

impl Default_ {
    pub fn new(tk: [f64; 6]) -> Default_ {
        Default_ { tk, base: 0, wide: false, probe: 0, no_copy: false }
    }
    fn base_gamma(&self, st: &SeqSpec) -> usize {
        if self.probe == 0 {
            choose_gamma(st, &self.tk)
        } else {
            choose_gamma_probe(st, &self.tk, 4, true, self.probe)
        }
    }
}

impl Policy for Default_ {
    fn name(&self) -> String {
        "w14".into()
    }
    fn choose(&mut self, st: &SeqSpec) -> usize {
        choose_gamma(st, &self.tk)
    }
    fn choose_sig(&mut self, st: &SeqSpec, s: usize) -> usize {
        self.base = self.base_gamma(st);
        self.wide = !self.no_copy && self.tk[1] > 0.0 && s >= COPY_MIN_MATCH;
        if self.wide {
            SPEC_MAX_GAMMA
        } else {
            self.base
        }
    }
    fn after_draft(&mut self, _st: &SeqSpec, agree: usize, drafted: usize) -> usize {
        if self.wide {
            copy_cut(self.base, agree, drafted)
        } else {
            drafted
        }
    }
    fn truncates(&self) -> bool {
        self.wide
    }
}

/// Always the same gamma.
pub struct Fixed(pub usize);

impl Policy for Fixed {
    fn name(&self) -> String {
        format!("fixed{}", self.0)
    }
    fn choose(&mut self, _st: &SeqSpec) -> usize {
        self.0
    }
}

/// w12's policy (w12-policy e452073, not merged), ported verbatim: gamma cap 7, conditional
/// per-position rates, a position-1 recency blend, online verify t(k) with slope extrapolation.
pub struct W12 {
    tk: [f64; SPEC_MAX_K + 1],
    p1_recent_n: f64,
    p1_recent_d: f64,
}

impl W12 {
    pub fn new(tk_text: &str) -> W12 {
        // w12's parse_spec_tk: omitted high entries extrapolated from the last marginal.
        let parts: Vec<f64> = tk_text.split(',').filter_map(|p| p.trim().parse().ok()).collect();
        let mut t = [0.0; SPEC_MAX_K + 1];
        for (i, v) in parts.iter().take(SPEC_MAX_K).enumerate() {
            t[i + 1] = *v;
        }
        let last = (1..=SPEC_MAX_K).filter(|&k| t[k] > 0.0).max().unwrap_or(0);
        if last > 0 {
            for k in (last + 1)..=SPEC_MAX_K {
                let prev = t[k - 1];
                let prev2 = if k >= 2 { t[k - 2] } else { prev };
                t[k] = prev + f64::max(prev - prev2, 0.0);
            }
        }
        W12 { tk: t, p1_recent_n: 0.0, p1_recent_d: 0.0 }
    }

    fn blend(meas: f64, n: u64, tk: f64) -> f64 {
        if n == 0 {
            return tk;
        }
        let m = meas / n as f64;
        if tk <= 0.0 {
            return m;
        }
        if n < 3 {
            return 0.45 * m + 0.55 * tk;
        }
        (meas + 4.0 * tk) / (n as f64 + 4.0)
    }

    fn accept_rate(&self, st: &SeqSpec, i: usize) -> f64 {
        let smooth = |j: usize| (st.accept_n[j] as f64 + 1.0) / (st.accept_d[j] as f64 + 2.0);
        if i == 0 {
            let base = if st.accept_d[0] > 0 { smooth(0) } else { 0.5 };
            if self.p1_recent_d < 0.5 {
                return base;
            }
            let recent = self.p1_recent_n / self.p1_recent_d.max(0.25);
            let w = if recent < 0.4 { 0.58 } else { 0.38 };
            return w * recent + (1.0 - w) * base;
        }
        if st.accept_d[i] > 0 {
            return smooth(i);
        }
        if st.accept_d[i - 1] > 0 {
            return smooth(i - 1) * 0.72 + 0.5 * 0.28;
        }
        0.5
    }

    fn verify_cost(&self, st: &SeqSpec, k: usize) -> f64 {
        let tk = &self.tk;
        let k = k.min(SPEC_MAX_K);
        let blend = Self::blend(st.verify_ms[k], st.verify_n[k], tk[k]);
        if blend > 0.0 {
            return blend;
        }
        let mut anchor_k = 0usize;
        let mut anchor_t = 0.0f64;
        for j in (1..k).rev() {
            let b = Self::blend(st.verify_ms[j], st.verify_n[j], tk[j]);
            if b > 0.0 || st.verify_n[j] > 0 {
                anchor_k = j;
                anchor_t = if b > 0.0 { b } else { st.verify_ms[j] / st.verify_n[j] as f64 };
                break;
            }
        }
        if anchor_k == 0 {
            return if tk[k] > 0.0 { tk[k] } else { 0.0 };
        }
        let mut slope = 0.0f64;
        if anchor_k >= 2 {
            let t1 = Self::blend(st.verify_ms[anchor_k], st.verify_n[anchor_k], tk[anchor_k]);
            let t0 = Self::blend(st.verify_ms[anchor_k - 1], st.verify_n[anchor_k - 1], tk[anchor_k - 1]);
            if t1 > 0.0 && t0 > 0.0 {
                slope = t1 - t0;
            }
        }
        if slope <= 0.0 && anchor_k < SPEC_MAX_K {
            let (a, b) = (tk[anchor_k], tk[anchor_k + 1]);
            if a > 0.0 && b > 0.0 {
                slope = b - a;
            }
        }
        if slope <= 0.0 {
            slope = 42.0;
        }
        anchor_t + slope * (k - anchor_k) as f64
    }
}

impl Policy for W12 {
    fn name(&self) -> String {
        "w12".into()
    }
    fn choose(&mut self, st: &SeqSpec) -> usize {
        let tk = &self.tk;
        if tk[1] <= 0.0 && st.verify_n[1] == 0 {
            return 0;
        }
        if st.plain_streak >= 12 && tk[2] > 0.0 {
            return 1;
        }
        if self.p1_recent_d > 2.5 && self.p1_recent_n / self.p1_recent_d < 0.32 {
            return 0;
        }
        let draft_call = if st.draft_n > 0 {
            (st.draft_ms + 18.0) / (st.draft_n as f64 + 1.0)
        } else if st.draft_body_n > 0 {
            (st.draft_body_ms + 18.0) / (st.draft_body_n as f64 + 1.0)
        } else {
            18.0
        };
        let inj_row = if st.inject_rows > 0 { st.inject_ms / st.inject_rows as f64 } else { 0.0 };
        let est_rows = if st.inject_rows > 0 {
            1.0
        } else if st.plain_streak > 0 {
            st.plain_streak.min(16) as f64
        } else {
            0.0
        };
        let draft = draft_call + inj_row * est_rows;
        let plain_cost = self.verify_cost(st, 1);
        if plain_cost <= 0.0 {
            return 0;
        }
        let mut best_g = 0usize;
        let mut best = 1.0 / plain_cost;
        for g in 1..=SPEC_MAX_GAMMA {
            let verify = self.verify_cost(st, g + 1);
            if verify <= 0.0 {
                continue;
            }
            let mut expect = 0.0;
            let mut prefix = 1.0;
            for i in 0..g {
                prefix *= self.accept_rate(st, i);
                expect += prefix;
            }
            let score = (1.0 + expect) / (draft + verify);
            if score > best {
                best = score;
                best_g = g;
            }
        }
        best_g
    }
    fn observe(&mut self, _gamma: usize, drafts: usize, n_accept: usize) {
        let seen = drafts.min(SPEC_MAX_GAMMA);
        if seen > 0 {
            let hit = if n_accept.min(seen) > 0 { 1.0 } else { 0.0 };
            self.p1_recent_n = self.p1_recent_n * 0.65 + hit;
            self.p1_recent_d = self.p1_recent_d * 0.65 + 1.0;
        }
    }
}

/// Outcome class of the last step: 0 start, 1 plain step, 2 every draft accepted, 3 first draft
/// rejected, 4 partial accept.
pub fn outcome_state(last: Option<(usize, usize, usize)>) -> usize {
    match last {
        None => 0,
        Some((0, _, _)) => 1,
        Some((_, d, a)) if d > 0 && a >= d => 2,
        Some((_, _, 0)) => 3,
        Some(_) => 4,
    }
}

/// Gamma from a table indexed by the last step's outcome (search harness only).
pub struct Rule {
    pub table: [usize; 5],
    last: Option<(usize, usize, usize)>,
}

impl Rule {
    pub fn new(table: [usize; 5]) -> Rule {
        Rule { table, last: None }
    }
}

impl Policy for Rule {
    fn name(&self) -> String {
        format!("rule{:?}", self.table)
    }
    fn choose(&mut self, _st: &SeqSpec) -> usize {
        self.table[outcome_state(self.last)]
    }
    fn observe(&mut self, gamma: usize, drafts: usize, n_accept: usize) {
        self.last = Some((gamma, drafts, n_accept));
    }
}

/// Six outcome states: 0 start or plain, 1 all 7 accepted, 2 all of g < 7 accepted, 3 first draft
/// rejected, 4 partial with at least 3 accepted, 5 partial with 1-2 accepted.
pub fn state6(last: Option<(usize, usize, usize)>) -> usize {
    match last {
        None | Some((0, _, _)) => 0,
        Some((_, d, a)) if d > 0 && a >= d => {
            if d >= SPEC_MAX_GAMMA {
                1
            } else {
                2
            }
        }
        Some((_, _, 0)) => 3,
        Some((_, _, a)) if a >= 3 => 4,
        Some(_) => 5,
    }
}

/// Gamma from a 6-entry table indexed by [`state6`] (search harness only).
pub struct Rule6 {
    pub table: [usize; 6],
    last: Option<(usize, usize, usize)>,
}

impl Rule6 {
    pub fn new(table: [usize; 6]) -> Rule6 {
        Rule6 { table, last: None }
    }
}

impl Policy for Rule6 {
    fn name(&self) -> String {
        format!("rule6{:?}", self.table)
    }
    fn choose(&mut self, _st: &SeqSpec) -> usize {
        self.table[state6(self.last)]
    }
    fn observe(&mut self, gamma: usize, drafts: usize, n_accept: usize) {
        self.last = Some((gamma, drafts, n_accept));
    }
}

/// Exhaustive 6-state table search, fitted on all and leave-one-out.
pub fn search6(recs: &[Rec]) -> Result<String> {
    use std::fmt::Write;
    let costs: Vec<Costs> = recs.iter().map(|r| costs_of(r)).collect();
    let n = recs.len();
    let mut tables = Vec::new();
    for code in 0..8usize.pow(6) {
        let mut t = [0usize; 6];
        let mut c = code;
        for e in t.iter_mut() {
            *e = c % 8;
            c /= 8;
        }
        tables.push(t);
    }
    let score: Vec<Vec<f64>> = tables.iter().map(|t| (0..n).map(|r| simulate(&recs[r], &costs[r], &mut Rule6::new(*t), None, None).tok_s()).collect()).collect();
    let mean_excl = |row: &Vec<f64>, skip: Option<usize>| -> f64 {
        let v: Vec<f64> = row.iter().enumerate().filter(|(i, _)| Some(*i) != skip).map(|(_, x)| *x).collect();
        mean(&v)
    };
    let best = |skip: Option<usize>| -> usize { (0..score.len()).max_by(|&a, &b| mean_excl(&score[a], skip).partial_cmp(&mean_excl(&score[b], skip)).unwrap()).unwrap() };
    let mut o = String::new();
    let bt = best(None);
    writeln!(o, "## 6-state rule search [start/plain, full@7, full@<7, first-miss, partial a>=3, partial a<=2]")?;
    writeln!(o, "fitted on all: {:?} mean {:.2} tok/s; per recording {:?}", tables[bt], mean_excl(&score[bt], None), score[bt].iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>())?;
    // The top tables, to see how flat the optimum is.
    let mut idx: Vec<usize> = (0..score.len()).collect();
    idx.sort_by(|&a, &b| mean_excl(&score[b], None).partial_cmp(&mean_excl(&score[a], None)).unwrap());
    for &i in idx.iter().take(8) {
        writeln!(o, "  {:?} mean {:.2} {:?}", tables[i], mean_excl(&score[i], None), score[i].iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>())?;
    }
    if n > 1 {
        writeln!(o, "| held out | rule6 (fit on others) | table |")?;
        writeln!(o, "|---|---:|---|")?;
        for r in 0..n {
            let t = best(Some(r));
            writeln!(o, "| {} | {:.2} | {:?} |", recs[r].name, score[t][r], tables[t])?;
        }
    }
    Ok(o)
}

/// Next [`state6`] after a step with gamma g whose drafts matched `a`.
fn next6(g: usize, a: usize) -> usize {
    state6(Some((g, g, a)))
}

/// Average-reward semi-Markov plan over the 6 outcome states (see [`mdp_plan`]); `a[s][i]` are
/// per-state conditional acceptance rates. Returns gamma per state and long-run tokens per ms.
pub fn mdp_plan6(a: &[[f64; SPEC_MAX_GAMMA]; 6], step_ms: &dyn Fn(usize, f64) -> f64, cap: usize) -> ([usize; 6], f64) {
    const NS: usize = 6;
    let cap = cap.min(SPEC_MAX_GAMMA);
    let mut ge = [[0f64; SPEC_MAX_GAMMA + 2]; NS];
    for s in 0..NS {
        ge[s][0] = 1.0;
        for m in 1..=SPEC_MAX_GAMMA {
            ge[s][m] = ge[s][m - 1] * a[s][m - 1].clamp(0.0, 1.0);
        }
    }
    let model = |s: usize, g: usize| -> (f64, f64, [f64; NS]) {
        let mut p = [0f64; NS];
        if g == 0 {
            p[0] = 1.0;
            return (1.0, step_ms(0, 0.0), p);
        }
        let mut tokens = 1.0;
        for acc in 0..=g {
            // P(min(L, g) = acc)
            let pa = if acc == g { ge[s][g] } else { ge[s][acc] - ge[s][acc + 1] };
            tokens += pa * acc as f64;
            p[next6(g, acc)] += pa;
        }
        (tokens, step_ms(g, 1.0 - ge[s][g]), p)
    };
    let mut pol = [cap; NS];
    let mut rate = 0.0;
    for _ in 0..20 {
        // Unknowns [R, h1..h5], h0 = 0: R ms + h(s) - sum p h(s') = tok.
        let mut m = vec![vec![0f64; NS + 1]; NS];
        for s in 0..NS {
            let (tok, ms, p) = model(s, pol[s]);
            m[s][0] = ms;
            for t in 1..NS {
                m[s][t] = if s == t { 1.0 } else { 0.0 } - p[t];
            }
            m[s][NS] = tok;
        }
        let Some(x) = solve_n(m) else { break };
        rate = x[0];
        let mut h = [0f64; NS];
        h[1..NS].copy_from_slice(&x[1..NS]);
        let mut changed = false;
        for s in 0..NS {
            let val = |g: usize| {
                let (tok, ms, p) = model(s, g);
                tok - rate * ms + (0..NS).map(|t| p[t] * h[t]).sum::<f64>()
            };
            let mut best = pol[s];
            let mut bv = val(pol[s]);
            for g in 0..=cap {
                let v = val(g);
                if v > bv + 1e-9 {
                    bv = v;
                    best = g;
                }
            }
            if best != pol[s] {
                pol[s] = best;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    (pol, rate)
}

/// Gaussian elimination with partial pivoting; `m` is n rows of n + 1 (augmented).
fn solve_n(mut m: Vec<Vec<f64>>) -> Option<Vec<f64>> {
    let n = m.len();
    for c in 0..n {
        let p = (c..n).max_by(|&a, &b| m[a][c].abs().partial_cmp(&m[b][c].abs()).unwrap())?;
        if m[p][c].abs() < 1e-12 {
            return None;
        }
        m.swap(c, p);
        for r in 0..n {
            if r != c {
                let f = m[r][c] / m[c][c];
                for k in c..=n {
                    m[r][k] -= f * m[c][k];
                }
            }
        }
    }
    Some((0..n).map(|i| m[i][n] / m[i][i]).collect())
}

/// Uniformly random gamma each step (seeded): explores every state for the priors.
pub struct RandomG(pub u64);

impl Policy for RandomG {
    fn name(&self) -> String {
        "random".into()
    }
    fn choose(&mut self, _st: &SeqSpec) -> usize {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) % (SPEC_MAX_GAMMA as u64 + 1)) as usize
    }
}

/// Per-[`state6`] conditional acceptance counts under random-gamma replays (prior data).
pub fn state6_counts(recs: &[&Rec], seeds: u64) -> ([[f64; SPEC_MAX_GAMMA]; 6], [[f64; SPEC_MAX_GAMMA]; 6]) {
    let mut n = [[0f64; SPEC_MAX_GAMMA]; 6];
    let mut d = [[0f64; SPEC_MAX_GAMMA]; 6];
    for r in recs {
        let c = costs_of(r);
        for seed in 0..seeds {
            let s = simulate(r, &c, &mut RandomG(seed * 977 + 13), None, None);
            let mut last = None;
            for step in &s.steps {
                let st = state6(last);
                for i in 0..step.drafts.min(SPEC_MAX_GAMMA) {
                    if i > step.accepted {
                        break;
                    }
                    d[st][i] += 1.0;
                    if i < step.accepted {
                        n[st][i] += 1.0;
                    }
                }
                last = Some((step.gamma, step.drafts, step.accepted));
            }
        }
    }
    (n, d)
}

/// 6-state MDP policy: per-state rates (prior rates `prior` with weight `w`, plus online counts),
/// verify line and draft cost measured online, gamma from [`mdp_plan6`].
#[derive(Clone)]
pub struct Mdp6 {
    pub prior: [[f64; SPEC_MAX_GAMMA]; 6],
    pub w: f64,
    pub tk: [f64; 6],
    pub rollback: f64,
    pub n: [[f64; SPEC_MAX_GAMMA]; 6],
    pub d: [[f64; SPEC_MAX_GAMMA]; 6],
    pub last: Option<(usize, usize, usize)>,
    pub label: String,
}

impl Policy for Mdp6 {
    fn name(&self) -> String {
        self.label.clone()
    }
    fn choose(&mut self, st: &SeqSpec) -> usize {
        let (t1, slope) = Cand::new("", [0.5; SPEC_MAX_GAMMA], 1.0, 1.0, 7, self.tk).verify_line(st);
        let draft = if st.draft_n > 0 { (st.draft_ms + 50.0) / (st.draft_n as f64 + 2.0) } else { 25.0 };
        let mut a = [[0f64; SPEC_MAX_GAMMA]; 6];
        for s in 0..6 {
            for i in 0..SPEC_MAX_GAMMA {
                a[s][i] = (self.n[s][i] + self.w * self.prior[s][i]) / (self.d[s][i] + self.w);
            }
        }
        let rb = self.rollback;
        let step = move |g: usize, p_reject: f64| if g == 0 { t1 } else { draft + t1 + slope * g as f64 + rb * p_reject };
        mdp_plan6(&a, &step, SPEC_MAX_GAMMA).0[state6(self.last)]
    }
    fn observe(&mut self, gamma: usize, drafts: usize, n_accept: usize) {
        let s = state6(self.last);
        let acc = n_accept.min(drafts);
        for i in 0..drafts.min(SPEC_MAX_GAMMA) {
            if i > acc {
                break;
            }
            self.d[s][i] += 1.0;
            if i < acc {
                self.n[s][i] += 1.0;
            }
        }
        self.last = Some((gamma, drafts, n_accept));
    }
}

/// 6-state MDP candidates, priors from random-gamma replays of the other recordings.
pub fn mdp6_search(recs: &[Rec], tk_text: &str, seeds: u64) -> Result<String> {
    use std::fmt::Write;
    let tk = parse_spec_tk(tk_text);
    let n = recs.len();
    let mut o = String::new();
    let rates = |cnt: &([[f64; SPEC_MAX_GAMMA]; 6], [[f64; SPEC_MAX_GAMMA]; 6])| -> [[f64; SPEC_MAX_GAMMA]; 6] {
        let mut a = [[0.5; SPEC_MAX_GAMMA]; 6];
        for s in 0..6 {
            for i in 0..SPEC_MAX_GAMMA {
                a[s][i] = (cnt.0[s][i] + 1.0) / (cnt.1[s][i] + 2.0);
            }
        }
        a
    };
    let all: Vec<&Rec> = recs.iter().collect();
    let pa = rates(&state6_counts(&all, 50));
    writeln!(o, "## 6-state MDP (priors: random-gamma replays of the other recordings)")?;
    for (s, row) in pa.iter().enumerate() {
        writeln!(o, "pooled state {s} rates: {:?}", row.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>())?;
    }
    let mut head = String::from("| candidate | mean |");
    for r in recs {
        write!(head, " {} |", r.name)?;
    }
    writeln!(o, "{head}")?;
    writeln!(o, "|---|---:|{}", "---:|".repeat(n))?;
    for &w in &[2.0, 8.0, 32.0, 128.0, 1e9] {
        let mut per = Vec::new();
        let mut noisy = Vec::new();
        for r in 0..n {
            let others: Vec<&Rec> = recs.iter().enumerate().filter(|(i, _)| n == 1 || *i != r).map(|(_, x)| x).collect();
            let prior = rates(&state6_counts(&others, 50));
            let costs = costs_of(&recs[r]);
            let mk = || Mdp6 { prior, w, tk, rollback: costs.rollback, n: [[0.0; SPEC_MAX_GAMMA]; 6], d: [[0.0; SPEC_MAX_GAMMA]; 6], last: None, label: String::new() };
            per.push(simulate(&recs[r], &costs, &mut mk(), None, None).tok_s());
            let mut acc = 0.0;
            for sd in 0..seeds {
                acc += simulate(&recs[r], &costs, &mut mk(), None, Some(0x9e37 + sd * 7919)).tok_s();
            }
            noisy.push(if seeds > 0 { acc / seeds as f64 } else { f64::NAN });
        }
        let mut line = format!("| mdp6 w={} | {:.2} ({:.2}) |", if w >= 1e9 { "fixed".to_string() } else { format!("{w}") }, mean(&per), mean(&noisy));
        for (x, y) in per.iter().zip(&noisy) {
            write!(line, " {x:.2} ({y:.2}) |")?;
        }
        writeln!(o, "{line}")?;
    }
    Ok(o)
}

/// Signal class: 0 no context lookup (known before drafting), then by agreement after drafting:
/// 1 none, 2 one or two, 3 three to five, 4 six or seven.
pub const NCLASS: usize = 5;

pub fn sig_class(s: usize, agree: usize) -> usize {
    if s < 2 {
        0
    } else {
        match agree {
            0 => 1,
            1..=2 => 2,
            3..=5 => 3,
            _ => 4,
        }
    }
}

/// Per-class conditional rates from per-position statistics (prior for [`SigPolicy`]).
pub fn class_rates(recs: &[&Rec]) -> [[f64; SPEC_MAX_GAMMA]; NCLASS] {
    let mut n = [[0f64; SPEC_MAX_GAMMA]; NCLASS];
    let mut d = [[0f64; SPEC_MAX_GAMMA]; NCLASS];
    for r in recs {
        for (j, p) in r.pos.iter().enumerate() {
            let Some(sg) = r.sig.get(j) else { continue };
            let c = sig_class(sg.s, sg.agree);
            for i in 0..SPEC_MAX_GAMMA.min(p.l + 1) {
                d[c][i] += 1.0;
                if i < p.l {
                    n[c][i] += 1.0;
                }
            }
        }
    }
    let mut a = [[0.5; SPEC_MAX_GAMMA]; NCLASS];
    for c in 0..NCLASS {
        for i in 0..SPEC_MAX_GAMMA {
            a[c][i] = (n[c][i] + 1.0) / (d[c][i] + 2.0);
        }
    }
    a
}

/// Context-signal policy. Before drafting: with no context lookup, gamma for class 0; else
/// draft `wide` and decide after. After drafting: class by agreement, verify the count that
/// maximises expected tokens - R * verify ms (R: running tokens per ms; the draft is sunk).
#[derive(Clone)]
pub struct SigPolicy {
    pub prior: [[f64; SPEC_MAX_GAMMA]; NCLASS],
    pub w: f64,
    pub tk: [f64; 6],
    pub wide: usize,
    pub n: [[f64; SPEC_MAX_GAMMA]; NCLASS],
    pub d: [[f64; SPEC_MAX_GAMMA]; NCLASS],
    pub class: usize,
    pub label: String,
}

impl SigPolicy {
    pub fn new(prior: [[f64; SPEC_MAX_GAMMA]; NCLASS], w: f64, tk: [f64; 6], wide: usize, label: &str) -> SigPolicy {
        SigPolicy { prior, w, tk, wide, n: [[0.0; SPEC_MAX_GAMMA]; NCLASS], d: [[0.0; SPEC_MAX_GAMMA]; NCLASS], class: 0, label: label.into() }
    }
    fn rate(&self, c: usize, i: usize) -> f64 {
        (self.n[c][i] + self.w * self.prior[c][i]) / (self.d[c][i] + self.w)
    }
    fn rate_ms(&self, st: &SeqSpec, t1: f64) -> f64 {
        let steps: u64 = st.gamma_hist.iter().sum();
        let tokens = steps as f64 + st.accept_n.iter().sum::<u64>() as f64;
        let ms = (st.draft_ns + st.verify_ns) as f64 / 1e6;
        // Prior: 10 tokens at 1.3x the plain rate.
        let r0 = 1.3 / t1;
        (tokens + 10.0) / (ms + 10.0 / r0)
    }
    /// Best verify count in 0..=max for class c: expected tokens - R * cost(g).
    fn best(&self, c: usize, max: usize, r: f64, cost: &dyn Fn(usize) -> f64) -> usize {
        let mut best_g = 0;
        let mut best = 1.0 - r * cost(0);
        let mut expect = 0.0;
        let mut prefix = 1.0;
        for g in 1..=max.min(SPEC_MAX_GAMMA) {
            prefix *= self.rate(c, g - 1);
            expect += prefix;
            let v = 1.0 + expect - r * cost(g);
            if v > best {
                best = v;
                best_g = g;
            }
        }
        best_g
    }
}

impl Policy for SigPolicy {
    fn name(&self) -> String {
        self.label.clone()
    }
    fn choose(&mut self, st: &SeqSpec) -> usize {
        self.choose_sig(st, 0)
    }
    fn choose_sig(&mut self, st: &SeqSpec, s: usize) -> usize {
        let (t1, slope) = Cand::new("", [0.5; SPEC_MAX_GAMMA], 1.0, 1.0, 7, self.tk).verify_line(st);
        if s >= 2 {
            self.class = NCLASS; // decided after drafting
            return self.wide;
        }
        self.class = 0;
        let r = self.rate_ms(st, t1);
        let draft = |g: usize| 20.0 + 2.0 * g as f64;
        self.best(0, SPEC_MAX_GAMMA, r, &|g| if g == 0 { t1 } else { draft(g) + t1 + slope * g as f64 })
    }
    fn after_draft(&mut self, st: &SeqSpec, agree: usize, drafted: usize) -> usize {
        if self.class == 0 {
            return drafted;
        }
        let (t1, slope) = Cand::new("", [0.5; SPEC_MAX_GAMMA], 1.0, 1.0, 7, self.tk).verify_line(st);
        self.class = sig_class(2, agree);
        let r = self.rate_ms(st, t1);
        self.best(self.class, drafted, r, &|g| t1 + slope * g as f64)
    }
    fn truncates(&self) -> bool {
        true
    }
    fn observe(&mut self, _gamma: usize, drafts: usize, n_accept: usize) {
        let c = self.class.min(NCLASS - 1);
        let acc = n_accept.min(drafts);
        for i in 0..drafts.min(SPEC_MAX_GAMMA) {
            if i > acc {
                break;
            }
            self.d[c][i] += 1.0;
            if i < acc {
                self.n[c][i] += 1.0;
            }
        }
    }
}

/// Context-signal candidates, class priors from the other recordings (leave-one-out).
pub fn sig_search(recs: &[Rec], tk_text: &str, seeds: u64) -> Result<String> {
    use std::fmt::Write;
    let tk = parse_spec_tk(tk_text);
    let n = recs.len();
    let mut o = String::new();
    let all: Vec<&Rec> = recs.iter().filter(|r| !r.sig.is_empty()).collect();
    if all.is_empty() {
        return Ok("## Context-signal candidates: no prompt ids given (NAME=LOG@IDS)\n".into());
    }
    let pa = class_rates(&all);
    writeln!(o, "## Context-signal candidates (class priors from the other recordings)")?;
    for (c, row) in pa.iter().enumerate() {
        writeln!(o, "pooled class {c} rates: {:?}", row.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>())?;
    }
    let mut head = String::from("| candidate | mean |");
    for r in recs {
        write!(head, " {} |", r.name)?;
    }
    writeln!(o, "{head}")?;
    writeln!(o, "|---|---:|{}", "---:|".repeat(n))?;
    let base: Vec<f64> = recs.iter().map(|r| simulate(r, &costs_of(r), &mut Main { tk }, None, None).tok_s()).collect();
    let mut line = format!("| main | {:.2} |", mean(&base));
    for x in &base {
        write!(line, " {x:.2} |")?;
    }
    writeln!(o, "{line}")?;
    for &w in &[4.0, 16.0, 64.0, 1e9] {
        for &wide in &[5usize, 7] {
            let mut per = Vec::new();
            let mut noisy = Vec::new();
            for r in 0..n {
                let others: Vec<&Rec> = recs.iter().enumerate().filter(|(i, x)| (n == 1 || *i != r) && !x.sig.is_empty()).map(|(_, x)| x).collect();
                let prior = class_rates(&others);
                let costs = costs_of(&recs[r]);
                let mk = || SigPolicy::new(prior, w, tk, wide, "");
                per.push(simulate(&recs[r], &costs, &mut mk(), None, None).tok_s());
                let mut acc = 0.0;
                for sd in 0..seeds {
                    acc += simulate(&recs[r], &costs, &mut mk(), None, Some(0x9e37 + sd * 7919)).tok_s();
                }
                noisy.push(if seeds > 0 { acc / seeds as f64 } else { f64::NAN });
            }
            let mut line = format!("| sig w={} wide={wide} | {:.2} ({:.2}) |", if w >= 1e9 { "fixed".to_string() } else { format!("{w}") }, mean(&per), mean(&noisy));
            for (x, y) in per.iter().zip(&noisy) {
                write!(line, " {x:.2} ({y:.2}) |")?;
            }
            writeln!(o, "{line}")?;
        }
    }
    Ok(o)
}

/// Value-of-information probe (NOT causal): sees the true L(j) through a bucket map and plays a
/// fixed gamma per bucket. Tells which knowledge the oracle's advantage comes from.
pub struct Peek {
    pub l: Vec<usize>,
    pub map: [usize; SPEC_MAX_GAMMA + 1],
    pub j: usize,
    pub label: String,
}

impl Policy for Peek {
    fn name(&self) -> String {
        self.label.clone()
    }
    fn choose(&mut self, _st: &SeqSpec) -> usize {
        self.map[self.l.get(self.j).copied().unwrap_or(0).min(SPEC_MAX_GAMMA)]
    }
    fn observe(&mut self, _gamma: usize, drafts: usize, n_accept: usize) {
        self.j += 1 + n_accept.min(drafts);
    }
}

/// The step sequence (`gamma/accepted`) main's policy takes on each recording.
pub fn show_main(recs: &[Rec], tk_text: &str, seed: Option<u64>) -> String {
    let tk = parse_spec_tk(tk_text);
    let mut o = String::new();
    for r in recs {
        let s = simulate(r, &costs_of(r), &mut Main { tk }, None, seed);
        let seq: Vec<String> = s.steps.iter().map(|x| format!("{}/{}", x.gamma, x.accepted)).collect();
        o.push_str(&format!("{} main: {}\n", r.name, seq.join(" ")));
    }
    o
}

/// Stall test: one verify step takes `ms` instead of its normal time, at several points of
/// the run. Reports tok/s and plain steps in the 40 steps after the stall, with and without it.
pub fn spike_report(recs: &[Rec], tk_text: &str, ms: f64) -> Result<String> {
    use std::fmt::Write;
    let tk = parse_spec_tk(tk_text);
    let mut o = String::new();
    writeln!(o, "## Stall test: one step's verify takes {ms:.0} ms (tok/s; plain steps among the 40 steps after the stall)")?;
    writeln!(o, "| recording | stall at step | main | main plain | w14 | w14 plain |")?;
    writeln!(o, "|---|---:|---:|---:|---:|---:|")?;
    for r in recs {
        let c = costs_of(r);
        for at in [None, Some(3usize), Some(10), Some(30), Some(60)] {
            let spike = at.map(|a| (a, ms));
            let mut cells = Vec::new();
            for which in 0..2 {
                let mut p: Box<dyn Policy> = if which == 0 { Box::new(Main { tk }) } else { Box::new(Default_::new(tk)) };
                let sim = simulate_with(r, &c, p.as_mut(), None, None, spike);
                let from = at.unwrap_or(0) + 1;
                let plain = sim.steps.iter().skip(from).take(40).filter(|st| st.gamma == 0).count();
                cells.push((sim.tok_s(), plain));
            }
            let label = at.map(|a| a.to_string()).unwrap_or_else(|| "none".into());
            writeln!(o, "| {} | {label} | {:.2} | {} | {:.2} | {} |", r.name, cells[0].0, cells[0].1, cells[1].0, cells[1].1)?;
        }
    }
    Ok(o)
}

/// Re-probe cadence and the copy extension's share: the shipped policy with other probe
/// intervals, with and without the copy extension, against main (noisy means over `seeds`).
pub fn probe_report(recs: &[Rec], tk_text: &str, seeds: u64) -> Result<String> {
    use std::fmt::Write;
    let tk = parse_spec_tk(tk_text);
    let mut o = String::new();
    writeln!(o, "## Re-probe cadence (plain steps before a gamma-2 probe) and copy extension; noisy mean over {seeds} seeds; [plain steps]")?;
    let mut head = String::from("| policy | mean |");
    for r in recs {
        write!(head, " {} |", r.name)?;
    }
    writeln!(o, "{head}")?;
    writeln!(o, "|---|---:|{}", "---:|".repeat(recs.len()))?;
    let mut configs: Vec<(String, Box<dyn Fn() -> Box<dyn Policy>>)> = vec![("main".into(), Box::new(move || Box::new(Main { tk }) as Box<dyn Policy>))];
    for &probe in &[2u16, 3, 4, 6, 8, 12] {
        for &copy in &[false, true] {
            let label = format!("robust main, probe {probe}{}", if copy { " + copy" } else { "" });
            configs.push((label, Box::new(move || Box::new(Default_ { tk, base: 0, wide: false, probe, no_copy: !copy }) as Box<dyn Policy>)));
        }
    }
    for (label, mk) in &configs {
        let mut per = Vec::new();
        let mut plain = Vec::new();
        for r in recs {
            let c = costs_of(r);
            let mut acc = 0.0;
            let mut pl = 0usize;
            let n = seeds.max(1);
            for sd in 0..n {
                let sim = simulate(r, &c, mk().as_mut(), None, if seeds > 0 { Some(0x77 + sd * 7919) } else { None });
                acc += sim.tok_s();
                pl += sim.steps.iter().filter(|x| x.gamma == 0).count();
            }
            per.push(acc / n as f64);
            plain.push(pl as f64 / n as f64);
        }
        let mut line = format!("| {label} | {:.2} |", mean(&per));
        for (x, p) in per.iter().zip(&plain) {
            write!(line, " {x:.2} [{p:.0}] |")?;
        }
        writeln!(o, "{line}")?;
    }
    Ok(o)
}

pub fn peek_report(recs: &[Rec]) -> Result<String> {
    use std::fmt::Write;
    let mut o = String::new();
    writeln!(o, "## Value of information (cheating probes: gamma by true-L bucket)")?;
    let maps: Vec<(&str, [usize; 8])> = vec![
        ("knows L=0 only, else 3", [0, 3, 3, 3, 3, 3, 3, 3]),
        ("knows L=7 only, else 3", [3, 3, 3, 3, 3, 3, 3, 7]),
        ("knows L=0 and L=7, else 3", [0, 3, 3, 3, 3, 3, 3, 7]),
        ("buckets 0 / 1-2 / 3-6 / 7", [0, 2, 2, 5, 5, 5, 5, 7]),
        ("exact L", [0, 1, 2, 3, 4, 5, 6, 7]),
    ];
    let mut head = String::from("| probe | mean |");
    for r in recs {
        write!(head, " {} |", r.name)?;
    }
    writeln!(o, "{head}")?;
    writeln!(o, "|---|---:|{}", "---:|".repeat(recs.len()))?;
    for (label, map) in maps {
        let per: Vec<f64> = recs
            .iter()
            .map(|r| {
                let mut p = Peek { l: r.pos.iter().map(|p| p.l).collect(), map, j: 0, label: label.into() };
                simulate(r, &costs_of(r), &mut p, None, None).tok_s()
            })
            .collect();
        let mut line = format!("| {label} | {:.2} |", mean(&per));
        for x in &per {
            write!(line, " {x:.2} |")?;
        }
        writeln!(o, "{line}")?;
    }
    Ok(o)
}

/// Main's structure with w14's changes (search harness): gamma cap 7; a streak state (the last
/// step accepted all of at least `streak_g` drafts, or the context suffix matched at least
/// `s_copy` tokens) with its own conditional rates; online verify line; plain-streak probe.
#[derive(Clone)]
pub struct W14Cand {
    pub streak_g: usize,
    pub s_copy: usize,
    pub prior: [[f64; SPEC_MAX_GAMMA]; 2],
    pub w: f64,
    pub tk: [f64; 6],
    pub renewal: bool,
    pub n: [[f64; SPEC_MAX_GAMMA]; 2],
    pub d: [[f64; SPEC_MAX_GAMMA]; 2],
    pub last: Option<(usize, usize, usize)>,
    pub state: usize,
    pub plain_run: usize,
    pub label: String,
}

impl W14Cand {
    pub fn new(streak_g: usize, s_copy: usize, prior: [[f64; SPEC_MAX_GAMMA]; 2], w: f64, tk: [f64; 6], renewal: bool) -> W14Cand {
        W14Cand { streak_g, s_copy, prior, w, tk, renewal, n: [[0.0; SPEC_MAX_GAMMA]; 2], d: [[0.0; SPEC_MAX_GAMMA]; 2], last: None, state: 0, plain_run: 0, label: format!("w14c streak>={streak_g} copy>={s_copy} w={w} {}", if renewal { "renewal" } else { "ratio" }) }
    }
    fn rate(&self, s: usize, i: usize) -> f64 {
        (self.n[s][i] + self.w * self.prior[s][i]) / (self.d[s][i] + self.w)
    }
}

impl Policy for W14Cand {
    fn name(&self) -> String {
        self.label.clone()
    }
    fn choose(&mut self, st: &SeqSpec) -> usize {
        self.choose_sig(st, 0)
    }
    fn choose_sig(&mut self, st: &SeqSpec, sc: usize) -> usize {
        let streak = matches!(self.last, Some((_, d, a)) if d >= self.streak_g && a >= d) || (self.s_copy > 0 && sc >= self.s_copy);
        self.state = usize::from(streak);
        if self.plain_run >= 12 {
            return 2;
        }
        let (t1, slope) = Cand::new("", [0.5; SPEC_MAX_GAMMA], 1.0, 1.0, 7, self.tk).verify_line(st);
        let mean_draft = if st.draft_n > 0 { (st.draft_ms + 50.0) / (st.draft_n as f64 + 2.0) } else { 25.0 };
        let r = {
            let steps: u64 = st.gamma_hist.iter().sum();
            let tokens = steps as f64 + st.accept_n.iter().sum::<u64>() as f64;
            let ms = (st.draft_ns + st.verify_ns) as f64 / 1e6;
            (tokens + 10.0) / (ms + 10.0 * t1 / 1.3)
        };
        let s = self.state;
        let mut best_g = 0;
        let mut best = if self.renewal { 1.0 - r * t1 } else { 1.0 / t1 };
        let mut expect = 0.0;
        let mut prefix = 1.0;
        for g in 1..=SPEC_MAX_GAMMA {
            prefix *= self.rate(s, g - 1);
            expect += prefix;
            let cost = mean_draft + 2.0 * (g as f64 - 3.0) + t1 + slope * g as f64;
            let v = if self.renewal { 1.0 + expect - r * cost } else { (1.0 + expect) / cost };
            if v > best {
                best = v;
                best_g = g;
            }
        }
        best_g
    }
    fn observe(&mut self, gamma: usize, drafts: usize, n_accept: usize) {
        if gamma == 0 {
            self.plain_run += 1;
        } else {
            self.plain_run = 0;
        }
        let s = self.state;
        let acc = n_accept.min(drafts);
        for i in 0..drafts.min(SPEC_MAX_GAMMA) {
            if i > acc {
                break;
            }
            self.d[s][i] += 1.0;
            if i < acc {
                self.n[s][i] += 1.0;
            }
        }
        self.last = Some((gamma, drafts, n_accept));
    }
}

/// On-policy per-state rates of a W14Cand configuration (flat priors, online learning) over
/// `recs`: the priors for the leave-one-out runs.
pub fn w14_rates(recs: &[&Rec], streak_g: usize, s_copy: usize, tk: [f64; 6]) -> [[f64; SPEC_MAX_GAMMA]; 2] {
    let mut n = [[0f64; SPEC_MAX_GAMMA]; 2];
    let mut d = [[0f64; SPEC_MAX_GAMMA]; 2];
    for r in recs {
        let mut c = W14Cand::new(streak_g, s_copy, [[0.6; SPEC_MAX_GAMMA]; 2], 4.0, tk, false);
        let _ = simulate(r, &costs_of(r), &mut c, None, None);
        for s in 0..2 {
            for i in 0..SPEC_MAX_GAMMA {
                n[s][i] += c.n[s][i];
                d[s][i] += c.d[s][i];
            }
        }
    }
    let mut a = [[0.6; SPEC_MAX_GAMMA]; 2];
    for s in 0..2 {
        for i in 0..SPEC_MAX_GAMMA {
            a[s][i] = (n[s][i] + 0.6 * 4.0) / (d[s][i] + 4.0);
        }
    }
    a
}

pub fn w14_search(recs: &[Rec], tk_text: &str, seeds: u64) -> Result<String> {
    use std::fmt::Write;
    let tk = parse_spec_tk(tk_text);
    let n = recs.len();
    let mut o = String::new();
    writeln!(o, "## w14 candidates (priors on-policy from the other recordings; deterministic (noisy {seeds} seeds))")?;
    let mut head = String::from("| candidate | mean | min ratio vs main |");
    for r in recs {
        write!(head, " {} |", r.name)?;
    }
    writeln!(o, "{head}")?;
    writeln!(o, "|---|---:|---:|{}", "---:|".repeat(n))?;
    let base: Vec<f64> = recs.iter().map(|r| simulate(r, &costs_of(r), &mut Main { tk }, None, None).tok_s()).collect();
    let mut rows: Vec<(f64, String)> = Vec::new();
    for &streak_g in &[3usize, 4, 5, 7] {
        for &s_copy in &[0usize, 6, 8] {
            for &w in &[4.0, 16.0, 64.0] {
                for &renewal in &[false, true] {
                    let mut per = Vec::new();
                    let mut noisy = Vec::new();
                    for r in 0..n {
                        let others: Vec<&Rec> = recs.iter().enumerate().filter(|(i, _)| n == 1 || *i != r).map(|(_, x)| x).collect();
                        let prior = w14_rates(&others, streak_g, s_copy, tk);
                        let costs = costs_of(&recs[r]);
                        let mk = || W14Cand::new(streak_g, s_copy, prior, w, tk, renewal);
                        per.push(simulate(&recs[r], &costs, &mut mk(), None, None).tok_s());
                        let mut acc = 0.0;
                        for sd in 0..seeds {
                            acc += simulate(&recs[r], &costs, &mut mk(), None, Some(0x9e37 + sd * 7919)).tok_s();
                        }
                        noisy.push(if seeds > 0 { acc / seeds as f64 } else { f64::NAN });
                    }
                    let worst = per.iter().zip(&base).map(|(a, b)| a / b).fold(f64::INFINITY, f64::min);
                    let mut line = format!("| {} | {:.2} ({:.2}) | {worst:.3} |", W14Cand::new(streak_g, s_copy, [[0.0; 7]; 2], w, tk, renewal).label, mean(&per), mean(&noisy));
                    for x in &per {
                        write!(line, " {x:.2} |")?;
                    }
                    rows.push((mean(&per), line));
                }
            }
        }
    }
    let mut line = format!("| main | {:.2} | 1.000 |", mean(&base));
    for x in &base {
        write!(line, " {x:.2} |")?;
    }
    writeln!(o, "{line}")?;
    rows.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    for (_, l) in rows.iter().take(15) {
        writeln!(o, "{l}")?;
    }
    Ok(o)
}

/// Base policy plus copy extension (search harness): when the context suffix matched at least
/// `s_min` tokens, draft 7; after drafting, verify `max(base gamma, agree + extra)` (all 7 when
/// `agree >= full_at`), else the base gamma.
pub struct Ext<P: Policy> {
    pub base: P,
    pub s_min: usize,
    pub extra: usize,
    pub full_at: usize,
    pub base_g: usize,
    pub wide: bool,
    pub label: String,
    /// After a step that accepted all of at least this many drafts, verify 7 (0 = off).
    pub streak_g: usize,
    pub last: Option<(usize, usize, usize)>,
    pub streak: bool,
}

impl<P: Policy> Policy for Ext<P> {
    fn name(&self) -> String {
        self.label.clone()
    }
    fn choose(&mut self, st: &SeqSpec) -> usize {
        self.choose_sig(st, 0)
    }
    fn choose_sig(&mut self, st: &SeqSpec, s: usize) -> usize {
        self.base_g = self.base.choose_sig(st, s);
        self.streak = self.streak_g > 0 && matches!(self.last, Some((_, d, a)) if d >= self.streak_g && a >= d);
        if self.streak {
            return SPEC_MAX_GAMMA;
        }
        self.wide = s >= self.s_min;
        if self.wide {
            SPEC_MAX_GAMMA
        } else {
            self.base_g
        }
    }
    fn after_draft(&mut self, _st: &SeqSpec, agree: usize, drafted: usize) -> usize {
        if self.streak || !self.wide {
            return drafted;
        }
        let g = if agree >= self.full_at {
            SPEC_MAX_GAMMA
        } else if agree > 0 {
            self.base_g.max(agree + self.extra)
        } else {
            self.base_g
        };
        g.min(drafted)
    }
    fn truncates(&self) -> bool {
        true
    }
    fn observe(&mut self, gamma: usize, drafts: usize, n_accept: usize) {
        self.base.observe(gamma, drafts, n_accept);
        self.last = Some((gamma, drafts, n_accept));
    }
}

/// A boxed policy as a concrete [`Policy`] (to nest it in [`Ext`]).
pub struct Boxed(pub Box<dyn Policy>);

impl Policy for Boxed {
    fn name(&self) -> String {
        self.0.name()
    }
    fn choose(&mut self, st: &SeqSpec) -> usize {
        self.0.choose(st)
    }
    fn observe(&mut self, g: usize, d: usize, n: usize) {
        self.0.observe(g, d, n)
    }
    fn choose_sig(&mut self, st: &SeqSpec, s: usize) -> usize {
        self.0.choose_sig(st, s)
    }
}

/// Where a policy loses to perfect knowledge: per step, the step's cost minus what the same
/// step would have cost with gamma = L (classes: L=0 with gamma>0; L>gamma; L<gamma; exact).
pub fn loss_report(recs: &[Rec], tk_text: &str) -> String {
    let tk = parse_spec_tk(tk_text);
    let mut o = String::from("## Loss decomposition of the shipped policy (ms lost vs gamma = L at the same position; count)\n");
    for r in recs {
        let c = costs_of(r);
        let mut p = Default_::new(tk);
        let sim = simulate(r, &c, &mut p, None, None);
        let mut lost = [0f64; 4];
        let mut cnt = [0usize; 4];
        let mut toks = [0f64; 4];
        for st in &sim.steps {
            let l = r.pos.get(st.j).map(|p| p.l).unwrap_or(0);
            let ideal = if l == 0 { c.verify[1] + c.ovh_plain } else { c.draft_wall(l, 2) + c.verify[l + 1] + c.ovh_draft };
            let k = if st.gamma > 0 && l == 0 { 0 } else if l > st.drafts { 1 } else if l < st.drafts { 2 } else { 3 };
            // Per-token cost difference: this step's ms per token vs the ideal step's.
            let got = (st.kept + 1) as f64;
            let want = (l + 1) as f64;
            lost[k] += st.ms - ideal * got / want;
            cnt[k] += 1;
            toks[k] += got;
        }
        o.push_str(&format!(
            "{}: L=0 but drafted {:.0} ms ({} steps); L>verified {:.0} ms ({}); L<verified {:.0} ms ({}); exact {:.0} ms ({}); total {:.0} ms\n",
            r.name, lost[0], cnt[0], lost[1], cnt[1], lost[2], cnt[2], lost[3], cnt[3], sim.ms
        ));
    }
    o
}

pub fn ext_search(recs: &[Rec], tk_text: &str, seeds: u64) -> Result<String> {
    use std::fmt::Write;
    let tk = parse_spec_tk(tk_text);
    let n = recs.len();
    let mut o = String::new();
    writeln!(o, "## Main + copy extension (deterministic, noisy mean / min over {seeds} seeds)")?;
    let mut head = String::from("| candidate | mean | noisy mean | min ratio |");
    for r in recs {
        write!(head, " {} |", r.name)?;
    }
    writeln!(o, "{head}")?;
    writeln!(o, "|---|---:|---:|---:|{}", "---:|".repeat(n))?;
    let eval = |mk: &dyn Fn() -> Box<dyn Policy>| -> (Vec<f64>, Vec<f64>) {
        let mut det = Vec::new();
        let mut noisy = Vec::new();
        for r in recs {
            let c = costs_of(r);
            det.push(simulate(r, &c, mk().as_mut(), None, None).tok_s());
            let mut acc = 0.0;
            for sd in 0..seeds {
                acc += simulate(r, &c, mk().as_mut(), None, Some(0x51 + sd * 7919)).tok_s();
            }
            noisy.push(if seeds > 0 { acc / seeds as f64 } else { f64::NAN });
        }
        (det, noisy)
    };
    let (bd, bn) = eval(&|| Box::new(Main { tk }));
    let mut rows = vec![(mean(&bn), "main".to_string(), bd.clone(), bn.clone())];
    let all: Vec<&Rec> = recs.iter().collect();
    let pr = w14_rates(&all, 4, 0, tk);
    let pc = {
        let mut a = [0.5; SPEC_MAX_GAMMA];
        let mut st = SeqSpec::default();
        for r in recs {
            let s = simulate(r, &costs_of(r), &mut Main { tk }, None, None);
            for p in 0..SPEC_MAX_GAMMA {
                st.accept_n[p] += s.st.accept_n[p];
                st.accept_d[p] += s.st.accept_d[p];
            }
        }
        for p in 0..SPEC_MAX_GAMMA {
            if st.accept_d[p] > 0 {
                a[p] = st.accept_n[p] as f64 / st.accept_d[p] as f64;
            }
        }
        for p in 1..SPEC_MAX_GAMMA {
            if st.accept_d[p] == 0 {
                a[p] = a[p - 1];
            }
        }
        a
    };
    for base in [0usize, 1, 5, 6, 7] {
        for &s_min in &[3usize, 4] {
            for &(extra, full_at, streak_g) in &[(0usize, 7usize, 0usize), (0, 7, 5), (99, 99, 0)] {
                let bname = ["main", "w12", "cand", "w14c", "fixed3", "main-cap5", "main-cap6", "main-cap7"][base];
                let label = format!("{bname}+ext s>={s_min} extra={extra} full@{full_at} streak>={streak_g}");
                let mkb = |b: usize| -> Box<dyn Policy> {
                    match b {
                        0 => Box::new(Main { tk }),
                        1 => Box::new(W12::new(tk_text)),
                        2 => Box::new(Cand::new("", pc, 8.0, 0.85, 7, tk)),
                        3 => Box::new(W14Cand::new(4, 0, pr, 16.0, tk, false)),
                        5 => Box::new(MainCap { tk, cap: 5 }),
                        6 => Box::new(MainCap { tk, cap: 6 }),
                        7 => Box::new(MainCap { tk, cap: 7 }),
                        _ => Box::new(Fixed(3)),
                    }
                };
                let (d, nz) = eval(&|| Box::new(Ext { base: Boxed(mkb(base)), s_min, extra, full_at, base_g: 0, wide: false, label: String::new(), streak_g, last: None, streak: false }));
                rows.push((mean(&nz), label, d, nz));
            }
        }
    }
    rows.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    for (_, label, d, nz) in rows.iter().take(14) {
        let worst = nz.iter().zip(&bn).map(|(a, b)| a / b).fold(f64::INFINITY, f64::min);
        let mut line = format!("| {label} | {:.2} | {:.2} | {worst:.3} |", mean(d), mean(nz));
        for x in nz {
            write!(line, " {x:.2} |")?;
        }
        writeln!(o, "{line}")?;
    }
    Ok(o)
}

/// How much can a causal rule on the last outcome win? Brute force over every 5-entry table,
/// best fixed gamma, both fitted on all recordings and leave-one-out (fit on the others).
pub fn search(recs: &[Rec]) -> Result<String> {
    use std::fmt::Write;
    let costs: Vec<Costs> = recs.iter().map(|r| costs_of(r)).collect();
    let n = recs.len();
    let mut tables = Vec::new();
    for code in 0..8usize.pow(5) {
        let mut t = [0usize; 5];
        let mut c = code;
        for e in t.iter_mut() {
            *e = c % 8;
            c /= 8;
        }
        tables.push(t);
    }
    // score[t][r] = tok/s of table t on recording r.
    let score: Vec<Vec<f64>> = tables.iter().map(|t| (0..n).map(|r| simulate(&recs[r], &costs[r], &mut Rule::new(*t), None, None).tok_s()).collect()).collect();
    let fixed: Vec<Vec<f64>> = (0..=SPEC_MAX_GAMMA).map(|g| (0..n).map(|r| simulate(&recs[r], &costs[r], &mut Fixed(g), None, None).tok_s()).collect()).collect();
    let mean_excl = |row: &Vec<f64>, skip: Option<usize>| -> f64 {
        let v: Vec<f64> = row.iter().enumerate().filter(|(i, _)| Some(*i) != skip).map(|(_, x)| *x).collect();
        mean(&v)
    };
    let mut o = String::new();
    let best = |rows: &Vec<Vec<f64>>, skip: Option<usize>| -> usize { (0..rows.len()).max_by(|&a, &b| mean_excl(&rows[a], skip).partial_cmp(&mean_excl(&rows[b], skip)).unwrap()).unwrap() };
    let bt = best(&score, None);
    let bf = best(&fixed, None);
    writeln!(o, "## Rule search (last-outcome table [start, after plain, after full, after first-miss, after partial])")?;
    writeln!(o, "fitted on all: best table {:?} mean {:.2} tok/s; best fixed gamma {bf} mean {:.2}", tables[bt], mean_excl(&score[bt], None), mean_excl(&fixed[bf], None))?;
    writeln!(o, "| held out | rule (fit on others) | table | fixed (fit on others) | gamma |")?;
    writeln!(o, "|---|---:|---|---:|---:|")?;
    for r in 0..n {
        let t = best(&score, Some(r));
        let g = best(&fixed, Some(r));
        writeln!(o, "| {} | {:.2} | {:?} | {:.2} | {g} |", recs[r].name, score[t][r], tables[t], fixed[g][r])?;
    }
    Ok(o)
}

/// Exploration candidate (search harness only; the shipped policy lives in `spec.rs`).
/// Conditional per-position acceptance `a_i` = (n_i + w * prior_i) / (d_i + w) with counts
/// that decay by `decay` per drafted step; verify cost `t(k) = t1 + slope * (k - 1)` with both
/// terms fitted online from measured steps (prior: the `--spec-tk` table's t(1) and slope, as
/// `prior_obs` pseudo-steps); draft cost per gamma measured online (prior `draft0` ms). Gamma
/// maximises expected tokens per ms, cap `cap`.
#[derive(Clone)]
pub struct Cand {
    pub prior: [f64; SPEC_MAX_GAMMA],
    pub w: f64,
    pub decay: f64,
    pub cap: usize,
    pub tk: [f64; 6],
    pub prior_obs: f64,
    pub draft0: f64,
    pub n: [f64; SPEC_MAX_GAMMA],
    pub d: [f64; SPEC_MAX_GAMMA],
    pub label: String,
}

impl Cand {
    pub fn new(label: &str, prior: [f64; SPEC_MAX_GAMMA], w: f64, decay: f64, cap: usize, tk: [f64; 6]) -> Cand {
        Cand { prior, w, decay, cap, tk, prior_obs: 4.0, draft0: 25.0, n: [0.0; SPEC_MAX_GAMMA], d: [0.0; SPEC_MAX_GAMMA], label: label.into() }
    }

    fn rate(&self, i: usize) -> f64 {
        (self.n[i] + self.w * self.prior[i]) / (self.d[i] + self.w)
    }

    /// Least-squares line through measured (k, ms) plus prior pseudo-points from the table.
    fn verify_line(&self, st: &SeqSpec) -> (f64, f64) {
        let (mut sw, mut sx, mut sy, mut sxx, mut sxy) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let mut add = |x: f64, y: f64, w: f64| {
            sw += w;
            sx += w * x;
            sy += w * y;
            sxx += w * x * x;
            sxy += w * x * y;
        };
        for k in 1..=5 {
            if self.tk[k] > 0.0 {
                add((k - 1) as f64, self.tk[k], self.prior_obs / 5.0);
            }
        }
        for k in 1..=SPEC_MAX_K {
            if st.verify_n[k] > 0 {
                add((k - 1) as f64, st.verify_ms[k] / st.verify_n[k] as f64, st.verify_n[k] as f64);
            }
        }
        let den = sw * sxx - sx * sx;
        if sw <= 0.0 || den.abs() < 1e-9 {
            return (self.tk[1], 45.0);
        }
        let slope = (sw * sxy - sx * sy) / den;
        ((sy - slope * sx) / sw, slope)
    }
}

impl Policy for Cand {
    fn name(&self) -> String {
        self.label.clone()
    }
    fn choose(&mut self, st: &SeqSpec) -> usize {
        let (t1, slope) = self.verify_line(st);
        let draft = if st.draft_n > 0 { (st.draft_ms + self.draft0 * 2.0) / (st.draft_n as f64 + 2.0) } else { self.draft0 };
        let mut best_g = 0;
        let mut best = 1.0 / t1;
        let mut expect = 0.0;
        let mut prefix = 1.0;
        for g in 1..=self.cap.min(SPEC_MAX_GAMMA) {
            prefix *= self.rate(g - 1);
            expect += prefix;
            let score = (1.0 + expect) / (draft + t1 + slope * g as f64);
            if score > best {
                best = score;
                best_g = g;
            }
        }
        best_g
    }
    fn observe(&mut self, _gamma: usize, drafts: usize, n_accept: usize) {
        if drafts == 0 {
            return;
        }
        for i in 0..SPEC_MAX_GAMMA {
            self.n[i] *= self.decay;
            self.d[i] *= self.decay;
        }
        let n = n_accept.min(drafts);
        for i in 0..drafts.min(SPEC_MAX_GAMMA) {
            if i > n {
                break;
            }
            self.d[i] += 1.0;
            if i < n {
                self.n[i] += 1.0;
            }
        }
    }
}

/// Number of last-outcome states [`StateCand`] keeps rates for.
pub const NSTATE: usize = 4;

/// State after a step: 0 start or plain step, 1 every draft accepted, 2 first draft rejected,
/// 3 partial accept.
pub fn cand_state(last: Option<(usize, usize, usize)>) -> usize {
    match last {
        None | Some((0, _, _)) => 0,
        Some((_, d, a)) if d > 0 && a >= d => 1,
        Some((_, _, 0)) => 2,
        Some(_) => 3,
    }
}

/// Like [`Cand`], but with separate conditional rates per last-outcome state.
#[derive(Clone)]
pub struct StateCand {
    pub prior: [[f64; SPEC_MAX_GAMMA]; NSTATE],
    pub w: f64,
    pub cap: usize,
    pub tk: [f64; 6],
    pub n: [[f64; SPEC_MAX_GAMMA]; NSTATE],
    pub d: [[f64; SPEC_MAX_GAMMA]; NSTATE],
    pub last: Option<(usize, usize, usize)>,
    pub label: String,
}

impl StateCand {
    fn rate(&self, s: usize, i: usize) -> f64 {
        (self.n[s][i] + self.w * self.prior[s][i]) / (self.d[s][i] + self.w)
    }
}

impl Policy for StateCand {
    fn name(&self) -> String {
        self.label.clone()
    }
    fn choose(&mut self, st: &SeqSpec) -> usize {
        let s = cand_state(self.last);
        let line = Cand::new("", [0.5; SPEC_MAX_GAMMA], 1.0, 1.0, 7, self.tk).verify_line(st);
        let (t1, slope) = line;
        let draft = if st.draft_n > 0 { (st.draft_ms + 50.0) / (st.draft_n as f64 + 2.0) } else { 25.0 };
        let mut best_g = 0;
        let mut best = 1.0 / t1;
        let mut expect = 0.0;
        let mut prefix = 1.0;
        for g in 1..=self.cap.min(SPEC_MAX_GAMMA) {
            prefix *= self.rate(s, g - 1);
            expect += prefix;
            let score = (1.0 + expect) / (draft + t1 + slope * g as f64);
            if score > best {
                best = score;
                best_g = g;
            }
        }
        best_g
    }
    fn observe(&mut self, gamma: usize, drafts: usize, n_accept: usize) {
        let s = cand_state(self.last);
        if drafts > 0 {
            let n = n_accept.min(drafts);
            for i in 0..drafts.min(SPEC_MAX_GAMMA) {
                if i > n {
                    break;
                }
                self.d[s][i] += 1.0;
                if i < n {
                    self.n[s][i] += 1.0;
                }
            }
        }
        self.last = Some((gamma, drafts, n_accept));
    }
}

/// Average-reward semi-Markov plan over the last-outcome states: for each state, the gamma that
/// maximises long-run tokens per ms given per-state conditional rates `a[s][i]` and step costs
/// (`step_ms(g)`: g = 0 is a plain step). A step with gamma g from state s yields
/// `1 + E[min(L, g)]` tokens and lands in state 1 (all g accepted), 2 (none) or 3 (some); a plain
/// step lands in state 0. Policy iteration; returns (gamma per state, long-run tokens per ms).
pub fn mdp_plan(a: &[[f64; SPEC_MAX_GAMMA]; NSTATE], step_ms: &dyn Fn(usize, f64) -> f64, cap: usize) -> ([usize; NSTATE], f64) {
    let cap = cap.min(SPEC_MAX_GAMMA);
    // P(L >= m) per state.
    let mut ge = [[0f64; SPEC_MAX_GAMMA + 2]; NSTATE];
    for s in 0..NSTATE {
        ge[s][0] = 1.0;
        for m in 1..=SPEC_MAX_GAMMA {
            ge[s][m] = ge[s][m - 1] * a[s][m - 1].clamp(0.0, 1.0);
        }
    }
    // (tokens, ms, next-state distribution) of gamma g in state s.
    let model = |s: usize, g: usize| -> (f64, f64, [f64; NSTATE]) {
        if g == 0 {
            return (1.0, step_ms(0, 0.0), [1.0, 0.0, 0.0, 0.0]);
        }
        let tokens = 1.0 + (1..=g).map(|m| ge[s][m]).sum::<f64>();
        let full = ge[s][g];
        let none = 1.0 - ge[s][1];
        let partial = (1.0 - full - none).max(0.0);
        (tokens, step_ms(g, 1.0 - full), [0.0, full, none, partial])
    };
    let mut pol = [cap; NSTATE];
    let mut rate = 0.0;
    for _ in 0..16 {
        // Evaluate: h(0) = 0, unknowns x = [R, h1, h2, h3]:
        // h(s) = tok - R ms + sum_s' p h(s')  =>  R ms + h(s) - sum p h(s') = tok.
        let mut m = [[0f64; 5]; 4];
        for s in 0..NSTATE {
            let (tok, ms, p) = model(s, pol[s]);
            m[s][0] = ms;
            for t in 1..NSTATE {
                m[s][t] = if s == t { 1.0 } else { 0.0 } - p[t];
            }
            m[s][4] = tok;
        }
        let Some(x) = solve4(m) else { break };
        rate = x[0];
        let h = [0.0, x[1], x[2], x[3]];
        let mut changed = false;
        for s in 0..NSTATE {
            let val = |g: usize| {
                let (tok, ms, p) = model(s, g);
                tok - rate * ms + (0..NSTATE).map(|t| p[t] * h[t]).sum::<f64>()
            };
            let cur = val(pol[s]);
            let mut best = pol[s];
            let mut bv = cur;
            for g in 0..=cap {
                let v = val(g);
                if v > bv + 1e-9 {
                    bv = v;
                    best = g;
                }
            }
            if best != pol[s] {
                pol[s] = best;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    (pol, rate)
}

/// Gaussian elimination with partial pivoting on a 4x4 system (augmented column 4).
fn solve4(mut m: [[f64; 5]; 4]) -> Option<[f64; 4]> {
    for c in 0..4 {
        let p = (c..4).max_by(|&a, &b| m[a][c].abs().partial_cmp(&m[b][c].abs()).unwrap())?;
        if m[p][c].abs() < 1e-12 {
            return None;
        }
        m.swap(c, p);
        for r in 0..4 {
            if r != c {
                let f = m[r][c] / m[c][c];
                for k in c..5 {
                    m[r][k] -= f * m[c][k];
                }
            }
        }
    }
    Some([m[0][4] / m[0][0], m[1][4] / m[1][1], m[2][4] / m[2][2], m[3][4] / m[3][3]])
}

/// [`StateCand`]'s rates, gamma from [`mdp_plan`].
#[derive(Clone)]
pub struct MdpCand {
    pub inner: StateCand,
    pub rollback: f64,
}

impl Policy for MdpCand {
    fn name(&self) -> String {
        self.inner.label.clone()
    }
    fn choose(&mut self, st: &SeqSpec) -> usize {
        let c = &self.inner;
        let (t1, slope) = Cand::new("", [0.5; SPEC_MAX_GAMMA], 1.0, 1.0, 7, c.tk).verify_line(st);
        let draft = if st.draft_n > 0 { (st.draft_ms + 50.0) / (st.draft_n as f64 + 2.0) } else { 25.0 };
        let mut a = [[0f64; SPEC_MAX_GAMMA]; NSTATE];
        for s in 0..NSTATE {
            for i in 0..SPEC_MAX_GAMMA {
                a[s][i] = c.rate(s, i);
            }
        }
        let rb = self.rollback;
        let step = move |g: usize, p_reject: f64| if g == 0 { t1 } else { draft + t1 + slope * g as f64 + rb * p_reject };
        let (pol, _) = mdp_plan(&a, &step, c.cap);
        pol[cand_state(c.last)]
    }
    fn observe(&mut self, gamma: usize, drafts: usize, n_accept: usize) {
        self.inner.observe(gamma, drafts, n_accept);
    }
}

/// Per-state conditional rates from per-position L statistics (the prior for [`StateCand`]):
/// from every position j, a step with gamma > L(j) lands at j + L(j) + 1 in state 1 (L = 7),
/// 2 (L = 0) or 3 (partial); a plain step after a miss lands one further (state 0).
pub fn state_rates(recs: &[&Rec]) -> [[f64; SPEC_MAX_GAMMA]; NSTATE] {
    let mut n = [[0f64; SPEC_MAX_GAMMA]; NSTATE];
    let mut d = [[0f64; SPEC_MAX_GAMMA]; NSTATE];
    let mut add = |s: usize, l: usize| {
        for i in 0..SPEC_MAX_GAMMA.min(l + 1) {
            d[s][i] += 1.0;
            if i < l {
                n[s][i] += 1.0;
            }
        }
    };
    for r in recs {
        let len = r.pos.len();
        for j in 0..len {
            let l = r.pos[j].l;
            let next = j + l + 1;
            if next < len {
                let s = if l >= SPEC_MAX_GAMMA { 1 } else if l == 0 { 2 } else { 3 };
                add(s, r.pos[next].l);
                if l < SPEC_MAX_GAMMA && next + 1 < len {
                    add(0, r.pos[next + 1].l);
                }
            }
        }
    }
    let mut a = [[0.5; SPEC_MAX_GAMMA]; NSTATE];
    for s in 0..NSTATE {
        for i in 0..SPEC_MAX_GAMMA {
            if d[s][i] > 0.0 {
                a[s][i] = n[s][i] / d[s][i];
            }
        }
    }
    a
}

/// State-conditioned candidates, priors fitted leave-one-out.
pub fn state_search(recs: &[Rec], tk_text: &str) -> Result<String> {
    use std::fmt::Write;
    let tk = parse_spec_tk(tk_text);
    let n = recs.len();
    let mut o = String::new();
    let all: Vec<&Rec> = recs.iter().collect();
    let pr = state_rates(&all);
    writeln!(o, "## State-conditioned candidates (rates per state [plain/start, full, first-miss, partial]; prior from the other recordings)")?;
    for (s, row) in pr.iter().enumerate() {
        writeln!(o, "pooled state {s} rates: {:?}", row.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>())?;
    }
    let mut head = String::from("| candidate | mean |");
    for r in recs {
        write!(head, " {} |", r.name)?;
    }
    writeln!(o, "{head}")?;
    writeln!(o, "|---|---:|{}", "---:|".repeat(n))?;
    for &w in &[1.0, 4.0, 16.0, 64.0, 1e9] {
        for &cap in &[5usize, 7] {
            let mut per = Vec::new();
            for r in 0..n {
                let others: Vec<&Rec> = recs.iter().enumerate().filter(|(i, _)| n == 1 || *i != r).map(|(_, x)| x).collect();
                let prior = state_rates(&others);
                let mut c = StateCand { prior, w, cap, tk, n: [[0.0; SPEC_MAX_GAMMA]; NSTATE], d: [[0.0; SPEC_MAX_GAMMA]; NSTATE], last: None, label: String::new() };
                let costs = costs_of(&recs[r]);
                per.push(simulate(&recs[r], &costs, &mut c, None, None).tok_s());
            }
            let mut line = format!("| state w={} cap={cap} | {:.2} |", if w >= 1e9 { "fixed".to_string() } else { format!("{w}") }, mean(&per));
            for x in &per {
                write!(line, " {x:.2} |")?;
            }
            writeln!(o, "{line}")?;
            let mut per = Vec::new();
            for r in 0..n {
                let others: Vec<&Rec> = recs.iter().enumerate().filter(|(i, _)| n == 1 || *i != r).map(|(_, x)| x).collect();
                let prior = state_rates(&others);
                let costs = costs_of(&recs[r]);
                let inner = StateCand { prior, w, cap, tk, n: [[0.0; SPEC_MAX_GAMMA]; NSTATE], d: [[0.0; SPEC_MAX_GAMMA]; NSTATE], last: None, label: String::new() };
                let mut c = MdpCand { inner, rollback: 2.0 };
                per.push(simulate(&recs[r], &costs, &mut c, None, None).tok_s());
            }
            let mut line = format!("| mdp w={} cap={cap} | {:.2} |", if w >= 1e9 { "fixed".to_string() } else { format!("{w}") }, mean(&per));
            for x in &per {
                write!(line, " {x:.2} |")?;
            }
            writeln!(o, "{line}")?;
        }
    }
    Ok(o)
}

/// Candidate grid (search harness): every combination of prior strength, forgetting and cap,
/// with the prior rates fitted on the other recordings (leave-one-out) from the oracle-free
/// per-step statistics of a fixed gamma-7 replay.
pub fn cand_search(recs: &[Rec], tk_text: &str) -> Result<String> {
    use std::fmt::Write;
    let tk = parse_spec_tk(tk_text);
    let costs: Vec<Costs> = recs.iter().map(|r| costs_of(r)).collect();
    let n = recs.len();
    // Per-step conditional rates seen by a gamma-7 replay of each recording.
    let rates_of = |skip: Option<usize>| -> [f64; SPEC_MAX_GAMMA] {
        let mut st = SeqSpec::default();
        for (i, r) in recs.iter().enumerate() {
            if Some(i) == skip {
                continue;
            }
            let s = simulate(r, &costs[i], &mut Fixed(SPEC_MAX_GAMMA), None, None);
            for p in 0..SPEC_MAX_GAMMA {
                st.accept_n[p] += s.st.accept_n[p];
                st.accept_d[p] += s.st.accept_d[p];
            }
        }
        let mut a = [0.5; SPEC_MAX_GAMMA];
        for p in 0..SPEC_MAX_GAMMA {
            if st.accept_d[p] > 0 {
                a[p] = st.accept_n[p] as f64 / st.accept_d[p] as f64;
            }
        }
        a
    };
    let all_rates = rates_of(None);
    let mut o = String::new();
    writeln!(o, "## Candidate grid (prior rates from a gamma-7 replay of the other recordings)")?;
    writeln!(o, "pooled per-step conditional rates (all recordings): {:?}", all_rates.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>())?;
    let mut grid = Vec::new();
    for &w in &[0.0, 2.0, 8.0, 32.0, 1e9] {
        for &decay in &[1.0, 0.95, 0.85] {
            for &cap in &[4usize, 5, 6, 7] {
                grid.push((w, decay, cap));
            }
        }
    }
    let mut res: Vec<(f64, Vec<f64>, String)> = Vec::new();
    for &(w, decay, cap) in &grid {
        let mut per = Vec::new();
        for r in 0..n {
            let prior = if w == 0.0 { [0.5; SPEC_MAX_GAMMA] } else { rates_of(if n > 1 { Some(r) } else { None }) };
            let ww = if w == 0.0 { 2.0 } else { w };
            let mut c = Cand::new("", prior, ww, decay, cap, tk);
            per.push(simulate(&recs[r], &costs[r], &mut c, None, None).tok_s());
        }
        let label = format!("w={} decay={decay} cap={cap}", if w == 0.0 { "flat2".to_string() } else if w >= 1e9 { "fixed".to_string() } else { format!("{w}") });
        res.push((mean(&per), per, label));
    }
    res.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    let mut head = String::from("| candidate | mean |");
    for r in recs {
        write!(head, " {} |", r.name)?;
    }
    writeln!(o, "{head}")?;
    writeln!(o, "|---|---:|{}", "---:|".repeat(n))?;
    for (m, per, label) in res.iter().take(12) {
        let mut line = format!("| {label} | {m:.2} |");
        for x in per {
            write!(line, " {x:.2} |")?;
        }
        writeln!(o, "{line}")?;
    }
    Ok(o)
}

/// One replayed step.
#[derive(Clone, Copy, Debug)]
pub struct SimStep {
    pub j: usize,
    pub gamma: usize,
    pub drafts: usize,
    pub accepted: usize,
    pub kept: usize,
    pub ms: f64,
    pub free: bool,
    pub ext: bool,
}

#[derive(Clone, Debug)]
pub struct SimOut {
    pub ms: f64,
    pub tokens: usize,
    pub steps: Vec<SimStep>,
    pub st: SeqSpec,
}

impl SimOut {
    pub fn tok_s(&self) -> f64 {
        self.tokens as f64 * 1000.0 / self.ms
    }
}

fn ns(ms: f64) -> u64 {
    (ms * 1e6).round().max(0.0) as u64
}

/// Replay `policy` over the recording, step for step as `spec::generate` runs. `force` replays
/// a given gamma per step instead (a live trace), and `seed` draws verify times from the
/// recorded samples instead of the means.
pub fn simulate(r: &Rec, c: &Costs, policy: &mut dyn Policy, force: Option<&[usize]>, seed: Option<u64>) -> SimOut {
    simulate_with(r, c, policy, force, seed, None)
}

/// [`simulate`] with one stalled step: `spike = (step index, ms)`.
pub fn simulate_with(r: &Rec, c: &Costs, policy: &mut dyn Policy, force: Option<&[usize]>, seed: Option<u64>, spike: Option<(usize, f64)>) -> SimOut {
    let n_gen = r.out.len();
    let mut clock = Clock { c, seed, spike, step: 0 };
    let mut st = SeqSpec::default();
    let mut steps = Vec::new();
    let mut out_len = 0usize;
    let mut j = 0usize;
    let mut ms = 0.0;
    let mut last_block: Option<usize> = None;
    loop {
        if out_len >= n_gen {
            break;
        }
        out_len += 1;
        if out_len >= n_gen {
            // The plain loop still feeds the last emitted token.
            ms += clock.verify(1);
            break;
        }
        let room = n_gen - out_len;
        let sig = r.sig.get(j).cloned().unwrap_or_default();
        if force.is_none() {
            if let Some((g, copy)) = policy.plan_copy(&st, &sig, room) {
                let g = g.min(room).min(SPEC_MAX_GAMMA);
                let (ms_step, kept, stop) = copy_step(r, c, &mut clock, &mut st, &mut steps, &mut last_block, j, out_len, g, copy);
                ms += ms_step;
                out_len += kept;
                if stop {
                    break;
                }
                j += kept + 1;
                continue;
            }
        }
        let g = match force {
            Some(f) => f.get(steps.len()).copied().unwrap_or(0),
            None => policy.choose_sig(&st, sig.s),
        }
        .min(room)
        .min(SPEC_MAX_GAMMA);
        if g == 0 {
            let v = clock.verify(1);
            let step = v + c.ovh_plain;
            ms += step;
            st.book(0, 0, 0, 0, ns(v));
            st.book_copy(false, false, false, false);
            policy.observe(0, 0, 0);
            steps.push(SimStep { j, gamma: 0, drafts: 0, accepted: 0, kept: 0, ms: step, free: false, ext: false });
            j += 1;
            continue;
        }
        let p = &r.pos[j];
        let block = r.prompt_len + j;
        let rows = block - last_block.unwrap_or(0);
        last_block = Some(block);
        let mut dms = c.draft_wall(g, rows);
        st.book_draft_split(c.body[g], c.inject(rows), rows as u64);
        let mut drafts = g.min(p.d7.len());
        if force.is_none() && policy.truncates() {
            // Rank 0 broadcasts the cut: one more small all-gather.
            dms += c.bcast;
            drafts = policy.after_draft(&st, sig.agree, drafts).min(drafts);
        }
        if drafts == 0 {
            // Every draft cut: the step is the ordinary one-token step (empty-draft path).
            let v = clock.verify(1);
            let step = dms + v + c.ovh_draft;
            ms += step;
            st.book(g, 0, 0, ns(dms), ns(v));
            policy.observe(g, 0, 0);
            steps.push(SimStep { j, gamma: g, drafts: 0, accepted: 0, kept: 0, ms: step, free: false, ext: false });
            j += 1;
            continue;
        }
        let n = p.l.min(drafts);
        let mut kept = 0usize;
        let mut stop = false;
        for _ in 0..n {
            if out_len >= n_gen {
                stop = true;
                break;
            }
            out_len += 1;
            kept += 1;
            if out_len >= n_gen {
                stop = true;
                break;
            }
        }
        let v = clock.verify(drafts + 1);
        let rb = if kept < drafts { c.rollback } else { 0.0 };
        let step = dms + v + rb + c.ovh_draft;
        ms += step;
        st.book(g, drafts, n, ns(dms), ns(v));
        policy.observe(g, drafts, n);
        steps.push(SimStep { j, gamma: g, drafts, accepted: n, kept, ms: step, free: false, ext: false });
        if stop {
            break;
        }
        j += kept + 1;
    }
    SimOut { ms, tokens: n_gen, steps, st }
}

/// One step of a copy-aware plan, exactly as `generate` runs it: the drafter call (none for a
/// plain or free step), [`copy_verify`], the verify of `[pending] + tokens`, and the booking
/// (`SeqSpec::book`, `book_copy`). Acceptance is exact: the verified tokens are compared with
/// the plain output. Returns (ms, tokens kept, stop at the length cap).
#[allow(clippy::too_many_arguments)]
fn copy_step(r: &Rec, c: &Costs, clock: &mut Clock, st: &mut SeqSpec, steps: &mut Vec<SimStep>, last_block: &mut Option<usize>, j: usize, out_len: usize, g: usize, copy: Option<SpecCopy>) -> (f64, usize, bool) {
    let n_gen = r.out.len();
    if g == 0 && copy.is_none() {
        let v = clock.verify(1);
        let step = v + c.ovh_plain;
        st.book(0, 0, 0, 0, ns(v));
        st.book_copy(false, false, false, false);
        steps.push(SimStep { j, gamma: 0, drafts: 0, accepted: 0, kept: 0, ms: step, free: false, ext: false });
        return (step, 0, false);
    }
    let free = copy.as_ref().is_some_and(|c| c.free);
    let p = &r.pos[j];
    let mut dms = 0.0;
    let mut drafts: Vec<u32> = Vec::new();
    if !free {
        let block = r.prompt_len + j;
        let rows = block - last_block.unwrap_or(0);
        *last_block = Some(block);
        dms = c.draft_wall(g, rows);
        st.book_draft_split(c.body[g], c.inject(rows), rows as u64);
        drafts = p.d7[..g.min(p.d7.len())].to_vec();
    }
    let mut ext = false;
    if let Some(cp) = &copy {
        // The continuation travels with the plan: one broadcast in `generate`.
        dms += c.bcast;
        let drafted = drafts.len();
        let (v, _) = copy_verify(&drafts, cp);
        ext = !free && v.len() > drafted;
        drafts = v;
    }
    let gamma = if free { drafts.len().min(SPEC_MAX_GAMMA) } else { g };
    if drafts.is_empty() {
        let v = clock.verify(1);
        let step = dms + v + c.ovh_draft;
        st.book(gamma, 0, 0, ns(dms), ns(v));
        st.book_copy(copy.is_some(), false, free, false);
        steps.push(SimStep { j, gamma, drafts: 0, accepted: 0, kept: 0, ms: step, free, ext: false });
        return (step, 0, false);
    }
    let n = agreement(&drafts, &r.out[j + 1..]);
    let mut kept = 0usize;
    let mut out_len = out_len;
    let mut stop = false;
    for _ in 0..n {
        if out_len >= n_gen {
            stop = true;
            break;
        }
        out_len += 1;
        kept += 1;
        if out_len >= n_gen {
            stop = true;
            break;
        }
    }
    let v = clock.verify(drafts.len() + 1);
    let rb = if kept < drafts.len() { c.rollback } else { 0.0 };
    let step = dms + v + rb + c.ovh_draft;
    st.book(gamma, drafts.len(), n, ns(dms), ns(v));
    st.book_copy(copy.is_some(), n == drafts.len(), free, ext);
    steps.push(SimStep { j, gamma, drafts: drafts.len(), accepted: n, kept, ms: step, free, ext });
    (step, kept, stop)
}

/// The best any policy can do with perfect knowledge of L(j): dynamic programming over
/// (position, context rows the next draft call injects). Same costs and length rule as
/// [`simulate`] with the mean timings. Returns the time and the gamma plan.
pub fn oracle(r: &Rec, c: &Costs) -> (f64, Vec<usize>) {
    let n_gen = r.out.len();
    let rmax = r.prompt_len + n_gen + 2;
    // v[j][rows]: time to finish from pending index j (j tokens emitted so far).
    let mut v = vec![vec![0f64; rmax + 1]; n_gen + 1];
    let mut best = vec![vec![0u8; rmax + 1]; n_gen + 1];
    for j in (0..n_gen).rev() {
        let out_len = j + 1;
        for rows in 1..=rmax.min(r.prompt_len + j) {
            if out_len >= n_gen {
                v[j][rows] = c.verify[1];
                continue;
            }
            let room = n_gen - out_len;
            let mut b = c.verify[1] + c.ovh_plain + v[j + 1][(rows + 1).min(rmax)];
            let mut bg = 0u8;
            let p = &r.pos[j];
            for g in 1..=SPEC_MAX_GAMMA.min(room) {
                let drafts = g.min(p.d7.len());
                let n = p.l.min(drafts);
                let kept = n.min(room);
                let rb = if kept < drafts { c.rollback } else { 0.0 };
                let mut t = c.draft_wall(g, rows) + c.verify[drafts + 1] + rb + c.ovh_draft;
                if out_len + kept < n_gen {
                    t += v[j + kept + 1][kept + 1];
                }
                if t < b {
                    b = t;
                    bg = g as u8;
                }
            }
            v[j][rows] = b;
            best[j][rows] = bg;
        }
    }
    let mut plan = Vec::new();
    let (mut j, mut rows) = (0usize, r.prompt_len.max(1));
    while j + 1 < n_gen {
        let g = best[j][rows] as usize;
        plan.push(g);
        if g == 0 {
            j += 1;
            rows += 1;
        } else {
            let p = &r.pos[j];
            let kept = p.l.min(g.min(p.d7.len())).min(n_gen - j - 1);
            j += kept + 1;
            rows = kept + 1;
        }
    }
    (v[0][r.prompt_len.max(1)], plan)
}

/// [`oracle`] with the copy draft sources too (w16): at each position also (a) a free draft of
/// the first m tokens of the earlier copy's continuation (no drafter call, so the next draft
/// injects the rows since the last call), m = 1..15, and (b) a longer verify: when d7 equals
/// the continuation's first 7 tokens, verify its first m tokens, m = 8..15, after the drafter
/// call. The upper bound for every causal w16 policy over the same costs.
pub fn oracle_plus(r: &Rec, c: &Costs) -> f64 {
    let n_gen = r.out.len();
    let rmax = r.prompt_len + n_gen + 2;
    let mut v = vec![vec![0f64; rmax + 1]; n_gen + 1];
    for j in (0..n_gen).rev() {
        let out_len = j + 1;
        let empty = Sig::default();
        let sig = r.sig.get(j).unwrap_or(&empty);
        for rows in 1..=rmax.min(r.prompt_len + j) {
            if out_len >= n_gen {
                v[j][rows] = c.verify[1];
                continue;
            }
            let room = n_gen - out_len;
            let mut b = c.verify[1] + c.ovh_plain + v[j + 1][(rows + 1).min(rmax)];
            let p = &r.pos[j];
            // (cost before the next state, tokens verified, accepted, drafter called)
            let mut opts: Vec<(f64, usize, usize, bool)> = Vec::new();
            for g in 1..=SPEC_MAX_GAMMA.min(room) {
                let drafts = g.min(p.d7.len());
                opts.push((c.draft_wall(g, rows), drafts, p.l.min(drafts), true));
            }
            let lc = sig.lcont;
            if sig.s >= 1 {
                for m in 1..=sig.cont.len().min(room) {
                    opts.push((c.bcast, m, lc.min(m), false));
                }
                if p.d7.len() >= SPEC_MAX_GAMMA && sig.cont.len() > SPEC_MAX_GAMMA && p.d7[..SPEC_MAX_GAMMA] == sig.cont[..SPEC_MAX_GAMMA] {
                    for m in SPEC_MAX_GAMMA + 1..=sig.cont.len().min(room) {
                        opts.push((c.draft_wall(SPEC_MAX_GAMMA, rows) + c.bcast, m, lc.min(m), true));
                    }
                }
            }
            for (pre, drafts, n, called) in opts {
                if drafts == 0 {
                    continue;
                }
                let kept = n.min(room);
                let rb = if kept < drafts { c.rollback } else { 0.0 };
                let mut t = pre + c.verify[drafts + 1] + rb + c.ovh_draft;
                if out_len + kept < n_gen {
                    let next_rows = if called { kept + 1 } else { (rows + kept + 1).min(rmax) };
                    t += v[j + kept + 1][next_rows];
                }
                if t < b {
                    b = t;
                }
            }
            v[j][rows] = b;
        }
    }
    v[0][r.prompt_len.max(1)]
}

/// The w16 tables: per recording, the oracles, main, w14 and the copy variants (deterministic
/// mean costs; with `seeds`, the mean over noisy replays in parentheses), plus free/ext usage.
pub fn w16_report(recs: &[Rec], tk_text: &str, seeds: u64, variants: &[CopyOpts]) -> Result<String> {
    use std::fmt::Write;
    let tk = parse_spec_tk(tk_text);
    let mut o = String::new();
    writeln!(o, "## Verify ms per k (k = 1..16; '*' = filled, not measured)")?;
    let mut head = String::from("| recording |");
    for k in 1..=SIM_MAX_K {
        write!(head, " {k} |")?;
    }
    writeln!(o, "{head}")?;
    writeln!(o, "|---|{}", "---:|".repeat(SIM_MAX_K))?;
    for r in recs {
        let c = costs_of(r);
        let mut line = format!("| {} |", r.name);
        for k in 1..=SIM_MAX_K {
            write!(line, " {:.1}{} |", c.verify[k], if c.verify_n[k] == 0 { "*" } else { "" })?;
        }
        writeln!(o, "{line}")?;
    }
    writeln!(o, "\n## Copy signal per recording: positions with a >=4-token match; their mean continuation acceptance")?;
    for r in recs {
        let m: Vec<&Sig> = r.sig.iter().filter(|g| g.s >= COPY_MIN_MATCH).collect();
        let full7 = m.iter().filter(|g| g.lcont >= 7).count();
        let full15 = m.iter().filter(|g| g.lcont >= 15).count();
        let mean_l = m.iter().map(|g| g.lcont as f64).sum::<f64>() / m.len().max(1) as f64;
        writeln!(o, "{}: {} of {} positions matched; mean lcont {mean_l:.2}; lcont>=7 {full7}; lcont>=15 {full15}", r.name, m.len(), r.pos.len())?;
    }
    let mut pols: Vec<(String, Box<dyn Fn() -> Box<dyn Policy>>)> = Vec::new();
    pols.push(("main".into(), Box::new(move || Box::new(Main { tk }))));
    pols.push(("w14".into(), Box::new(move || Box::new(Default_::new(tk)))));
    for v in variants {
        let v = *v;
        let name = W16::new(tk, v).label;
        pols.push((name, Box::new(move || Box::new(W16::new(tk, v)))));
    }
    writeln!(o, "\n## Simulated decode tok/s (deterministic{})", if seeds > 0 { format!("; noisy mean over {seeds} seeds in parentheses") } else { String::new() })?;
    let mut head = String::from("| recording | oracle | oracle+ |");
    for (n, _) in &pols {
        write!(head, " {n} |")?;
    }
    writeln!(o, "{head}")?;
    writeln!(o, "|---|---:|---:|{}", "---:|".repeat(pols.len()))?;
    let mut sums = vec![0f64; pols.len() + 2];
    let mut usage = vec![(0usize, 0usize, 0usize); pols.len()];
    for r in recs {
        let c = costs_of(r);
        let (oms, _) = oracle(r, &c);
        let ops = oracle_plus(r, &c);
        let toks = r.out.len() as f64 * 1000.0;
        let mut line = format!("| {} | {:.2} | {:.2} |", r.name, toks / oms, toks / ops);
        sums[0] += toks / oms;
        sums[1] += toks / ops;
        for (i, (_, mk)) in pols.iter().enumerate() {
            let sim = simulate(r, &c, mk().as_mut(), None, None);
            let det = sim.tok_s();
            sums[i + 2] += det;
            usage[i].0 += sim.steps.iter().filter(|s| s.free).count();
            usage[i].1 += sim.steps.iter().filter(|s| s.ext).count();
            usage[i].2 += sim.steps.len();
            if seeds > 0 {
                let mut acc = 0.0;
                for sd in 0..seeds {
                    acc += simulate(r, &c, mk().as_mut(), None, Some(0x9e37 + sd * 7919)).tok_s();
                }
                write!(line, " {det:.2} ({:.2}) |", acc / seeds as f64)?;
            } else {
                write!(line, " {det:.2} |")?;
            }
        }
        writeln!(o, "{line}")?;
    }
    let n = recs.len().max(1) as f64;
    let mut line = String::from("| mean |");
    for x in &sums {
        write!(line, " {:.2} |", x / n)?;
    }
    writeln!(o, "{line}")?;
    // W16_STEPS=1: time per step class of every policy, summed over recordings (diagnostics).
    if std::env::var_os("W16_STEPS").is_some() {
        writeln!(o, "\n## Step classes (count, s, tokens): plain | wide full | wide ext | wide partial | wide cut-to-0 | base drafted")?;
        for (name, mk) in &pols {
            let mut acc = [(0usize, 0f64, 0usize); 6];
            for r in recs {
                let c = costs_of(r);
                let sim = simulate(r, &c, mk().as_mut(), None, None);
                for st in &sim.steps {
                    let k = if st.gamma == 0 && st.drafts == 0 && !st.free {
                        0
                    } else if st.ext {
                        2
                    } else if st.gamma == SPEC_MAX_GAMMA || st.free {
                        if st.drafts == 0 { 4 } else if st.accepted >= st.drafts { 1 } else { 3 }
                    } else {
                        5
                    };
                    acc[k].0 += 1;
                    acc[k].1 += st.ms / 1000.0;
                    acc[k].2 += st.kept + 1;
                }
            }
            let cells: Vec<String> = acc.iter().map(|(n, ms, t)| format!("{n}, {ms:.1}, {t}")).collect();
            writeln!(o, "  {name}: {}", cells.join(" | "))?;
        }
    }
    writeln!(o, "\nsteps (free / longer / all):")?;
    for ((name, _), u) in pols.iter().zip(&usage) {
        writeln!(o, "  {name}: {} / {} / {}", u.0, u.1, u.2)?;
    }
    Ok(o)
}

/// A live `QUILL_SPEC_TRACE=1` run with the copy fields (w16): per step `(j, gamma, drafts,
/// accepted, wide, base, free, draft_ms, verify_ms)`.
pub fn parse_trace16(text: &str) -> Vec<(usize, usize, usize, usize, bool, usize, bool, f64, f64)> {
    let mut v = Vec::new();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("spec trace ") {
            let m = kv(rest);
            if !m.contains_key("j") {
                continue;
            }
            v.push((num(&m, "j"), num(&m, "gamma"), num(&m, "drafts"), num(&m, "accepted"), num::<u32>(&m, "wide") == 1, num(&m, "base"), num::<u32>(&m, "free") == 1, num(&m, "draft_ms"), num(&m, "verify_ms")));
        }
    }
    v
}

/// Replays a live w16 trace's decisions (gamma, wide, base, free) over the recording with the
/// copy data rebuilt from the recording (`opts` = the live run's options) and checks that every
/// step lands on the same position with the same verified and accepted counts. Returns
/// (steps, mismatches, first mismatch, live ms, simulated ms).
pub fn replay_trace16(r: &Rec, c: &Costs, text: &str, opts: &CopyOpts) -> (usize, usize, String, f64, f64) {
    let tr = parse_trace16(text);
    let n_gen = r.out.len();
    let (mut bad, mut first) = (0usize, String::new());
    let (mut live_ms, mut sim_ms) = (0.0, 0.0);
    let mut j = 0usize;
    let mut last_block: Option<usize> = None;
    let mut used = 0usize;
    for (i, &(lj, g, ld, la, wide, base, free, dm, vm)) in tr.iter().enumerate() {
        // A live run longer than the recording: compare only the recorded positions.
        if j + 1 >= n_gen || lj + 1 >= n_gen {
            break;
        }
        used += 1;
        live_ms += dm + vm;
        let room = n_gen - (j + 1);
        let empty = Sig::default();
        let sig = r.sig.get(j).unwrap_or(&empty);
        let copy = if wide {
            let mut cont = sig.cont.clone();
            cont.truncate(opts.cont_len().min(room));
            Some(SpecCopy { base: base as u32, ext: !free && cont.len() > SPEC_MAX_GAMMA, cont, free, trust: opts.trust })
        } else {
            None
        };
        let p = &r.pos[j.min(r.pos.len() - 1)];
        let mut drafts: Vec<u32> = if free || (g == 0 && !wide) { Vec::new() } else { p.d7[..g.min(p.d7.len())].to_vec() };
        if !free && g > 0 {
            let block = r.prompt_len + j;
            sim_ms += c.draft_wall(g, block - last_block.unwrap_or(0));
            last_block = Some(block);
        }
        if let Some(cp) = &copy {
            drafts = copy_verify(&drafts, cp).0;
        }
        let n = agreement(&drafts, &r.out[(j + 1).min(n_gen)..]);
        sim_ms += c.verify[(drafts.len() + 1).min(SIM_MAX_K)];
        if lj != j || ld != drafts.len() || la != n {
            bad += 1;
            if first.is_empty() {
                first = format!("step {i}: live j={lj} drafts={ld} accepted={la} vs sim j={j} drafts={} accepted={n}", drafts.len());
            }
        }
        j = lj + la.min(ld) + 1;
    }
    (used, bad, first, live_ms, sim_ms)
}

/// A live `QUILL_SPEC_TRACE=1` run: `(j, gamma, drafts, accepted, draft_ms, verify_ms)` per step.
pub fn parse_trace(text: &str) -> Vec<(usize, usize, usize, usize, f64, f64)> {
    let mut v = Vec::new();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("spec trace ") {
            let m = kv(rest);
            if !m.contains_key("j") {
                continue;
            }
            v.push((num(&m, "j"), num(&m, "gamma"), num(&m, "drafts"), num(&m, "accepted"), num(&m, "draft_ms"), num(&m, "verify_ms")));
        }
    }
    v
}

/// Replays the live trace's gammas over the recording. Returns (steps, mismatches, first
/// mismatch description). A mismatch is a step whose position or accepted count differs.
pub fn replay_trace(r: &Rec, c: &Costs, trace: &[(usize, usize, usize, usize, f64, f64)]) -> (usize, usize, String, SimOut) {
    let gammas: Vec<usize> = trace.iter().map(|t| t.1).collect();
    let sim = simulate(r, c, &mut Fixed(0), Some(&gammas), None);
    let mut bad = 0;
    let mut first = String::new();
    for (i, t) in trace.iter().enumerate() {
        let ok = match sim.steps.get(i) {
            Some(s) => s.j == t.0 && s.gamma == t.1 && s.accepted == t.3,
            None => false,
        };
        if !ok {
            bad += 1;
            if first.is_empty() {
                first = format!("step {i}: live j={} gamma={} accepted={} vs sim {:?}", t.0, t.1, t.3, sim.steps.get(i));
            }
        }
    }
    (trace.len(), bad, first, sim)
}

/// The tables `quill policysim` prints.
pub fn report(recs: &[Rec], tk_text: &str, traces: &[(String, String)], seeds: u64) -> Result<String> {
    use std::fmt::Write;
    let tk = parse_spec_tk(tk_text);
    let mut o = String::new();
    writeln!(o, "## Recordings")?;
    for r in recs {
        let (bp, bv, cmp) = check_rec(r);
        let mut hist = [0usize; SPEC_MAX_GAMMA + 1];
        for p in &r.pos {
            hist[p.l.min(SPEC_MAX_GAMMA)] += 1;
        }
        let mean_l = r.pos.iter().map(|p| p.l as f64).sum::<f64>() / r.pos.len() as f64;
        writeln!(o, "{}: prompt {} tokens, {} generated; prefix mismatches {bp}/{}; verify vs L mismatches {bv}/{cmp}; mean L {mean_l:.2}; L histogram 0..7 {:?}", r.name, r.prompt_len, r.out.len(), r.pos.len(), hist)?;
    }
    writeln!(o, "\n## Predictability of L (per position; 'after miss' = position j + L(j) + 1, where a step at j with gamma > L(j) lands)")?;
    writeln!(o, "| recording | P(L>=1) | P(L>=3) | P(L=7) | after miss P(L>=1) | P(L>=3) | P(L=7) | after L=7 P(L=7 at j+8) | after L=0 P(L>=1 at j+1) |")?;
    writeln!(o, "|---|---:|---:|---:|---:|---:|---:|---:|---:|")?;
    for r in recs {
        let n = r.pos.len();
        let frac = |f: &dyn Fn(usize) -> bool, idx: &[usize]| -> f64 {
            if idx.is_empty() {
                return f64::NAN;
            }
            idx.iter().filter(|&&j| f(r.pos[j].l)).count() as f64 / idx.len() as f64
        };
        let all: Vec<usize> = (0..n).collect();
        let after_miss: Vec<usize> = (0..n).filter(|&j| r.pos[j].l < SPEC_MAX_GAMMA).map(|j| j + r.pos[j].l + 1).filter(|&j| j < n).collect();
        let after7: Vec<usize> = (0..n).filter(|&j| r.pos[j].l == SPEC_MAX_GAMMA && j + 8 < n).map(|j| j + 8).collect();
        let after0: Vec<usize> = (0..n).filter(|&j| r.pos[j].l == 0 && j + 1 < n).map(|j| j + 1).collect();
        writeln!(
            o,
            "| {} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} (n={}) | {:.2} (n={}) |",
            r.name,
            frac(&|l| l >= 1, &all),
            frac(&|l| l >= 3, &all),
            frac(&|l| l == 7, &all),
            frac(&|l| l >= 1, &after_miss),
            frac(&|l| l >= 3, &after_miss),
            frac(&|l| l == 7, &after_miss),
            frac(&|l| l == 7, &after7),
            after7.len(),
            frac(&|l| l >= 1, &after0),
            after0.len()
        )?;
    }
    writeln!(o, "\n## Costs (ms, per recording)")?;
    writeln!(o, "| recording | t(1) | t(2) | t(3) | t(4) | t(5) | t(6) | t(7) | t(8) | draft g1 | g2 | g3 | g4 | g5 | g6 | g7 | inj 1 row | inj/row | rollback |")?;
    writeln!(o, "|---|{}", "---:|".repeat(18))?;
    for r in recs {
        let c = costs_of(r);
        let mut row = format!("| {} |", r.name);
        for k in 1..=SPEC_MAX_K {
            write!(row, " {:.1} |", c.verify[k])?;
        }
        for g in 1..=SPEC_MAX_GAMMA {
            write!(row, " {:.1} |", c.draft[g])?;
        }
        write!(row, " {:.2} | {:.3} | {:.2} |", c.inj1, c.inj_row, c.rollback)?;
        writeln!(o, "{row}")?;
    }
    for (name, text) in traces {
        let Some(r) = recs.iter().find(|r| r.name == *name) else {
            bail!("trace for unknown recording {name}");
        };
        let c = costs_of(r);
        let tr = parse_trace(text);
        let (n, bad, first, sim) = replay_trace(r, &c, &tr);
        let live_ms: f64 = tr.iter().map(|t| t.4 + t.5).sum();
        writeln!(o, "\ntrace replay {name}: {n} live steps, {bad} mismatches {first}; live draft+verify {:.1} s vs simulated {:.1} s", live_ms / 1000.0, sim.ms / 1000.0)?;
        let mut lk = vec![Vec::new(); SPEC_MAX_K + 1];
        for t in &tr {
            let k = if t.1 == 0 { 1 } else { t.2 + 1 };
            lk[k.min(SPEC_MAX_K)].push(t.5);
        }
        let mut row = String::from("  live verify ms per k:");
        for k in 1..=SPEC_MAX_K {
            if !lk[k].is_empty() {
                write!(row, " k{k}={:.1} (n={}, rec {:.1})", mean(&lk[k]), lk[k].len(), c.verify[k])?;
            }
        }
        writeln!(o, "{row}")?;
    }
    writeln!(o, "\n## Simulated decode tok/s (own recording's costs; noisy = mean over {seeds} seeds of per-k sampled verify times)")?;
    let mut names: Vec<String> = Vec::new();
    let mut table: Vec<Vec<(f64, f64)>> = Vec::new();
    for r in recs {
        let c = costs_of(r);
        let (oms, _) = oracle(r, &c);
        let mut pols: Vec<Box<dyn Policy>> = vec![Box::new(Main { tk }), Box::new(W12::new(tk_text)), Box::new(Default_::new(tk))];
        for g in 0..=SPEC_MAX_GAMMA {
            pols.push(Box::new(Fixed(g)));
        }
        let mut row = vec![(r.out.len() as f64 * 1000.0 / oms, f64::NAN)];
        if names.is_empty() {
            names.push("oracle".into());
            names.extend(pols.iter().map(|p| p.name()));
        }
        for i in 0..pols.len() {
            let det = simulate(r, &c, pols[i].as_mut(), None, None).tok_s();
            let mut noisy = 0.0;
            for s in 0..seeds {
                let mut fresh: Box<dyn Policy> = match i {
                    0 => Box::new(Main { tk }),
                    1 => Box::new(W12::new(tk_text)),
                    2 => Box::new(Default_::new(tk)),
                    _ => Box::new(Fixed(i - 3)),
                };
                noisy += simulate(r, &c, fresh.as_mut(), None, Some(0x9e37 + s * 7919)).tok_s();
            }
            row.push((det, if seeds > 0 { noisy / seeds as f64 } else { f64::NAN }));
        }
        table.push(row);
    }
    let mut head = String::from("| recording |");
    for n in &names {
        write!(head, " {n} |")?;
    }
    writeln!(o, "{head}")?;
    writeln!(o, "|---|{}", "---:|".repeat(names.len()))?;
    for (r, row) in recs.iter().zip(&table) {
        let mut line = format!("| {} |", r.name);
        for (det, noisy) in row {
            if noisy.is_nan() {
                write!(line, " {det:.2} |")?;
            } else {
                write!(line, " {det:.2} ({noisy:.2}) |")?;
            }
        }
        writeln!(o, "{line}")?;
    }
    let mut line = String::from("| mean |");
    for i in 0..names.len() {
        let m = table.iter().map(|row| row[i].0).sum::<f64>() / table.len() as f64;
        write!(line, " {m:.2} |")?;
    }
    writeln!(o, "{line}")?;
    let mo = table.iter().map(|row| row[0].0).sum::<f64>() / table.len() as f64;
    let mm = table.iter().map(|row| row[1].0).sum::<f64>() / table.len() as f64;
    writeln!(o, "\noracle headroom over main: {:+.1}% (mean of per-recording tok/s)", 100.0 * (mo / mm - 1.0))?;
    Ok(o)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A synthetic recording: L(j) from a pattern, costs with a linear verify.
    fn synth(ls: &[usize]) -> (Rec, Costs) {
        let n_gen = ls.len() + 1;
        let out: Vec<u32> = (0..n_gen as u32).map(|i| 1000 + i).collect();
        let mut pos = Vec::new();
        for (j, &l) in ls.iter().enumerate() {
            let mut d7 = Vec::new();
            for i in 0..SPEC_MAX_GAMMA {
                let t = out.get(j + 1 + i).copied().unwrap_or(7);
                d7.push(if i < l { t } else { t + 50_000 });
            }
            pos.push(Pos { d7, k: 1 + j % 8, gt: 1 + j % 7, prefix: true, ..Default::default() });
        }
        let text = {
            let mut s = format!("spec rec start prompt_pos=20 n_gen={n_gen}\n");
            for (j, p) in pos.iter().enumerate() {
                let d7: Vec<String> = p.d7.iter().map(|t| t.to_string()).collect();
                s.push_str(&format!("spec rec j={j} pos={} tok={} d7={} d7_ms=25 inj_ms=0.5 inj_rows={} gt={} dg_ms=22 bodyg_ms=20 prefix=1 k={} verify_ms={} vmatch=0 rb_ms=1\n", 20 + j, out[j], d7.join(","), if j == 0 { 20 } else { 1 }, p.gt, p.k, 90.0 + 40.0 * p.k as f64));
            }
            s.push_str(&format!("generated: {}\n", out.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",")));
            s
        };
        let r = parse_rec("synth", &text).unwrap();
        let c = Costs::from_recs(&[&r]);
        (r, c)
    }

    #[test]
    fn parse_recovers_l_and_costs() {
        let ls = [0, 3, 7, 1, 0, 5, 2, 7, 7, 0, 4, 6, 0, 1, 2, 3];
        let (r, c) = synth(&ls);
        for (j, p) in r.pos.iter().enumerate() {
            // L is truncated where the output ends.
            assert_eq!(p.l, ls[j].min(r.out.len() - 1 - j), "j {j}");
        }
        assert_eq!(c.verify[1], 130.0);
        assert_eq!(c.verify[8], 410.0);
        assert_eq!(c.draft[3], 22.0);
        assert_eq!(c.inj1, 0.5);
    }

    #[test]
    fn oracle_bounds_every_policy_and_replay_matches_forced_gammas() {
        let ls: Vec<usize> = (0..120).map(|j| [0, 7, 7, 2, 0, 0, 5, 7, 1, 3][j % 10]).collect();
        let (r, c) = synth(&ls);
        let (oms, plan) = oracle(&r, &c);
        let tk = parse_spec_tk("130,170,210,250,290");
        let mut pols: Vec<Box<dyn Policy>> = vec![Box::new(Main { tk }), Box::new(W12::new("130,170,210,250,290")), Box::new(Default_::new(tk))];
        for g in 0..=SPEC_MAX_GAMMA {
            pols.push(Box::new(Fixed(g)));
        }
        for p in pols.iter_mut() {
            let s = simulate(&r, &c, p.as_mut(), None, None);
            assert!(s.ms >= oms - 1e-6, "{} beat the oracle: {} < {oms}", p.name(), s.ms);
            assert_eq!(s.tokens, r.out.len());
        }
        // The oracle's own plan replays to the oracle's time.
        let s = simulate(&r, &c, &mut Fixed(0), Some(&plan), None);
        assert!((s.ms - oms).abs() < 1e-6, "plan replay {} vs oracle {oms}", s.ms);
        // A live trace with those gammas and the matching accepts replays without mismatches.
        let trace: Vec<(usize, usize, usize, usize, f64, f64)> = s.steps.iter().map(|st| (st.j, st.gamma, st.drafts, st.accepted, 0.0, 0.0)).collect();
        let (n, bad, first, _) = replay_trace(&r, &c, &trace);
        assert_eq!((n, bad), (s.steps.len(), 0), "{first}");
        let mut broken = trace.clone();
        broken[3].3 += 1;
        assert_eq!(replay_trace(&r, &c, &broken).1, 1);
    }

    #[test]
    fn simulate_follows_the_length_cap_and_final_feed() {
        // Everything accepted at gamma 7: 1 + 7 tokens per step; 17 tokens = 2 steps + 1 feed.
        let (r, c) = synth(&[7; 16]);
        let s = simulate(&r, &c, &mut Fixed(7), None, None);
        let gs: Vec<(usize, usize, usize)> = s.steps.iter().map(|x| (x.j, x.gamma, x.kept)).collect();
        assert_eq!(gs, vec![(0, 7, 7), (8, 7, 7)]);
        // First draft injects the 20 prompt rows, the second the 8 rows committed since.
        let expect = c.draft_wall(7, 20) + c.draft_wall(7, 8) + 2.0 * (c.verify[8] + c.ovh_draft) + c.verify[1];
        assert!((s.ms - expect).abs() < 1e-6, "{} vs {expect}", s.ms);
    }
}
