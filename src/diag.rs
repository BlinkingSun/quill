//! Run-to-run determinism diagnostics (w31). Every switch is off by default and read once;
//! when off, each hook is one cached-bool test and changes no value.
//!
//! - `QUILL_XRANK_HASH=1`: every rank prints one `xrank` line per forward step. It holds, per
//!   layer pass, [`STAGES`] order-independent sums of per-token hashes of the replicated state
//!   (values that must be bit-identical on every rank), the hash of the final state, and the
//!   digests of the step's collectives (TCP comm: per peer, the bytes sent and received in each
//!   all-reduce phase, and every all-reduce / all-gather output). `tools/xrank-cmp.py` compares
//!   the ranks' lines: a state stage that differs on one rank localizes an error in the
//!   replicated phases; a sent digest that does not match the peer's received digest localizes
//!   a transfer error.
//! - `QUILL_RECHECK=N`: every N-th MoE call on each rank computes its expert work twice (gate /
//!   up activations, then the down partial), and every N-th attention call its projections
//!   and its `wo` partial, and compares the bits. An error inside sharded work
//!   is summed into every rank's all-reduce result, so the cross-rank hash cannot see it; this
//!   check can. A mismatch prints `RECHECK-MISMATCH`; `RECHECK-STATS` lines count the calls.
//!
//! `quill replaycheck` and `quill memcheck` (main.rs) are the node-local known-answer tests.

use crate::comm::{chunk_bounds, Comm};
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

/// Stages per layer pass of the state hash, in `xrank` line order.
pub const STAGES: usize = 14;
pub const STAGE_NAMES: [&str; STAGES] = [
    "attn-in slot0",
    "attn-in slot1",
    "attn-in slot2",
    "attn-red",
    "xn",
    "moe-red",
    "msg0",
    "msg1",
    "msg2",
    "msg3",
    "cur at layer input",
    "slot0 after mix",
    "route",
    "cur after attn",
];
pub const ATTN_IN: usize = 0;
pub const ATTN_RED: usize = 3;
pub const XN: usize = 4;
pub const MOE_RED: usize = 5;
pub const MSG: usize = 6;
pub const CUR_IN: usize = 10;
pub const MIXED0: usize = 11;
pub const ROUTE: usize = 12;
pub const CUR_ATTN: usize = 13;

thread_local! {
    /// Per-step state hash of the forward running on this thread (each rank runs its forward
    /// on one thread; the split path's side threads only run collectives).
    static ACC: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
    /// Programmatic switch for `quill replaycheck` (no environment variable needed).
    static FORCE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `QUILL_XRANK_HASH` set (any value but 0).
pub fn xrank_env() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("QUILL_XRANK_HASH").map(|v| v != "0").unwrap_or(false))
}

/// State hashing on for this thread (env switch, or forced by replaycheck).
#[inline]
pub fn on() -> bool {
    xrank_env() || FORCE.with(|f| f.get())
}

pub fn force(on: bool) {
    FORCE.with(|f| f.set(on));
}

/// FNV-1a style hash of a vector, seeded by the token index so tokens differ in the sum.
pub fn vhash(v: &[f32], t: usize) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ (t as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    for x in v {
        h ^= x.to_bits() as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

pub fn bhash(v: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &x in v {
        h ^= x as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

/// Order-dependent fold of a digest stream (the collectives of a step run in the same order on
/// every rank).
#[inline]
pub fn chain(acc: u64, h: u64) -> u64 {
    (acc.rotate_left(7) ^ h).wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

/// Start a step: `n_layer * STAGES + 1` zeroed slots (the last one is the final state).
pub fn begin_step(n_layer: usize) {
    if !on() {
        return;
    }
    ACC.with(|a| {
        let mut a = a.borrow_mut();
        a.clear();
        a.resize(n_layer * STAGES + 1, 0);
    });
}

/// Add token `t`'s vector to (layer pass `il`, `stage`). `stage == STAGES` with
/// `il == n_layer - 1` is the final-state slot.
#[inline]
pub fn fold(il: usize, stage: usize, t: usize, v: &[f32]) {
    if !on() {
        return;
    }
    let h = vhash(v, t);
    if FORCE.with(|f| f.get()) {
        // replaycheck: hash every vector twice. The vector does not change in between, so two
        // different hashes are an error in this scalar loop itself (load / xor / multiply),
        // not in the model's data.
        let h2 = vhash(std::hint::black_box(v), t);
        if h2 != h {
            let n = SELF_BAD.fetch_add(1, Ordering::Relaxed) + 1;
            eprintln!("HASH-SELF-MISMATCH layer={il} stage={} token={t} h1={h:016x} h2={h2:016x} xor={:016x} (#{n})", STAGE_NAMES.get(stage).unwrap_or(&"final"), h ^ h2);
        }
    }
    ACC.with(|a| {
        let mut a = a.borrow_mut();
        let i = il * STAGES + stage;
        if i < a.len() {
            a[i] = a[i].wrapping_add(h);
        }
    });
}

/// Fold a raw word (e.g. a routing assignment) into (il, stage).
#[inline]
pub fn fold_word(il: usize, stage: usize, t: usize, w: u64) {
    if !on() {
        return;
    }
    let h = (w ^ (t as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)).wrapping_mul(0x100_0000_01b3).rotate_left(29);
    ACC.with(|a| {
        let mut a = a.borrow_mut();
        let i = il * STAGES + stage;
        if i < a.len() {
            a[i] = a[i].wrapping_add(h);
        }
    });
}

/// The step's state hashes (empty when off or no step began). Clears the accumulator.
pub fn take_step() -> Vec<u64> {
    if !on() {
        return Vec::new();
    }
    ACC.with(|a| std::mem::take(&mut *a.borrow_mut()))
}

/// Print the `xrank` line of a step: state hashes (32-bit hex) and the comm's digests.
pub fn emit_step(rank: usize, pos0: usize, nt: usize, comm: &mut dyn Comm) {
    if !xrank_env() {
        return;
    }
    let hs = take_step();
    let st: Vec<String> = hs.iter().map(|h| format!("{:x}", h & 0xffff_ffff)).collect();
    let ar = comm.diag_take();
    eprintln!("xrank rank={rank} pos0={pos0} n={nt} h={} ar={}", st.join(","), if ar.is_empty() { "-" } else { &ar });
}

/// Per-step digests of a comm's collectives (TCP / thread comm, xrank on). Sent / received
/// digests are per peer and phase so a transfer error names its link; `out` covers every
/// all-reduce and all-gather result (must match on every rank).
pub struct ArDigest {
    n: usize,
    calls: u64,
    rs_sent: Vec<u64>,
    rs_recv: Vec<u64>,
    ag_sent: u64,
    ag_recv: Vec<u64>,
    out: u64,
}

impl ArDigest {
    pub fn new_if_on(n: usize) -> Option<Box<ArDigest>> {
        if !xrank_env() {
            return None;
        }
        Some(Box::new(ArDigest { n, calls: 0, rs_sent: vec![0; n], rs_recv: vec![0; n], ag_sent: 0, ag_recv: vec![0; n], out: 0 }))
    }

    pub fn rs_sent(&mut self, to: usize, data: &[u8]) {
        self.rs_sent[to] = chain(self.rs_sent[to], bhash(data));
    }

    pub fn rs_recv(&mut self, from: usize, data: &[u8]) {
        self.rs_recv[from] = chain(self.rs_recv[from], bhash(data));
    }

    pub fn ag_sent(&mut self, data: &[u8]) {
        self.ag_sent = chain(self.ag_sent, bhash(data));
    }

    pub fn ag_recv(&mut self, from: usize, data: &[u8]) {
        self.ag_recv[from] = chain(self.ag_recv[from], bhash(data));
    }

    pub fn out(&mut self, v: &[f32]) {
        self.calls += 1;
        self.out = chain(self.out, vhash(v, 0));
    }

    /// `c=<calls>;out=<x>;rs=<to0>/<from0>:..;ag=<sent>;agr=<from0>:..` then reset.
    pub fn take(&mut self) -> String {
        let f = |v: &[u64]| v.iter().map(|h| format!("{:x}", h & 0xffff_ffff)).collect::<Vec<_>>();
        let rs: Vec<String> = f(&self.rs_sent).iter().zip(f(&self.rs_recv)).map(|(s, r)| format!("{s}/{r}")).collect();
        let s = format!(
            "c={};out={:x};rs={};ag={:x};agr={}",
            self.calls,
            self.out & 0xffff_ffff,
            rs.join(":"),
            self.ag_sent & 0xffff_ffff,
            f(&self.ag_recv).join(":")
        );
        *self = ArDigest { n: self.n, calls: 0, rs_sent: vec![0; self.n], rs_recv: vec![0; self.n], ag_sent: 0, ag_recv: vec![0; self.n], out: 0 };
        s
    }
}

/// f32 slice as bytes (digest input).
pub fn f32_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

/// `QUILL_RECHECK=N` (0 = off): the period of the MoE recompute check.
pub fn recheck_every() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| std::env::var("QUILL_RECHECK").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

/// Calls seen per kind (`RC_ATTN`, `RC_MOE`): each kind has its own period counter, so
/// alternating attention / MoE calls do not alias with an even period.
static RECHECK_CALLS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static RECHECK_DONE: AtomicU64 = AtomicU64::new(0);
/// Double-hash disagreements seen by [`fold`] in replaycheck mode.
pub static SELF_BAD: AtomicU64 = AtomicU64::new(0);
static RECHECK_BAD: AtomicU64 = AtomicU64::new(0);
pub const RC_ATTN: usize = 0;
pub const RC_MOE: usize = 1;

/// True when this call (of `kind`) should be computed twice (counts every call while on).
pub fn recheck_this_call(kind: usize) -> bool {
    let n = recheck_every();
    if n == 0 {
        return false;
    }
    let c = RECHECK_CALLS[kind].fetch_add(1, Ordering::Relaxed);
    c % n == 0
}

/// Record one recompute comparison (`bad` differing values of `total`).
pub fn recheck_result(rank: usize, il: usize, nt: usize, what: &str, bad: usize, total: usize, first: Option<(usize, u32, u32)>) {
    let done = RECHECK_DONE.fetch_add(1, Ordering::Relaxed) + 1;
    if bad > 0 {
        let b = RECHECK_BAD.fetch_add(1, Ordering::Relaxed) + 1;
        let (i, x, y) = first.unwrap_or((0, 0, 0));
        eprintln!("RECHECK-MISMATCH rank={rank} layer={il} nt={nt} what={what} bad={bad}/{total} first_idx={i} a={x:08x} b={y:08x} xor={:08x} (mismatch #{b})", x ^ y);
    }
    if done == 1 || done % 20_000 == 0 {
        eprintln!("RECHECK-STATS rank={rank} checks={done} mismatches={}", RECHECK_BAD.load(Ordering::Relaxed));
    }
}

/// Count of differing f32 bit patterns and the first difference.
pub fn diff_bits(a: &[f32], b: &[f32]) -> (usize, Option<(usize, u32, u32)>) {
    let mut bad = 0;
    let mut first = None;
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        if x.to_bits() != y.to_bits() {
            if first.is_none() {
                first = Some((i, x.to_bits(), y.to_bits()));
            }
            bad += 1;
        }
    }
    (bad, first)
}

/// A rank alone with `size` ranks' code paths: collectives do not communicate. All-reduce
/// leaves this rank's partial (identity), all-gather repeats this rank's slice in every slot.
/// For node-local known-answer replays: the math is deterministic but not the model's.
pub struct LoopbackComm {
    rank: usize,
    size: usize,
    ar_len: usize,
}

impl LoopbackComm {
    pub fn new(rank: usize, size: usize) -> LoopbackComm {
        LoopbackComm { rank, size, ar_len: 0 }
    }
}

impl Comm for LoopbackComm {
    fn rank(&self) -> usize {
        self.rank
    }
    fn size(&self) -> usize {
        self.size
    }
    fn all_reduce(&mut self, buf: &mut [f32]) {
        self.ar_begin(buf.len());
        self.ar_finish(buf);
    }
    fn all_gather(&mut self, mine: &[f32], out: &mut Vec<f32>) {
        out.clear();
        for _ in 0..self.size {
            out.extend_from_slice(mine);
        }
    }
    fn ar_begin(&mut self, len: usize) {
        self.ar_len = len;
    }
    fn ar_send(&mut self, c: usize, data: &[f32]) {
        let (a, b) = chunk_bounds(self.ar_len, self.size, c);
        assert_eq!(data.len(), b - a, "ar_send length");
    }
    fn ar_finish(&mut self, buf: &mut [f32]) {
        assert_eq!(buf.len(), self.ar_len, "ar_finish length");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn digest_take_resets_and_chains_in_order() {
        let mut d = ArDigest { n: 2, calls: 0, rs_sent: vec![0; 2], rs_recv: vec![0; 2], ag_sent: 0, ag_recv: vec![0; 2], out: 0 };
        d.rs_sent(1, &[1, 2, 3]);
        d.rs_sent(1, &[4]);
        let a = d.take();
        d.rs_sent(1, &[4]);
        d.rs_sent(1, &[1, 2, 3]);
        let b = d.take();
        assert_ne!(a, b, "order matters");
        d.rs_sent(1, &[1, 2, 3]);
        d.rs_sent(1, &[4]);
        assert_eq!(a, d.take());
    }

    #[test]
    fn diff_bits_counts_and_locates() {
        let a = [1.0f32, 2.0, -0.0, 4.0];
        let b = [1.0f32, 2.5, 0.0, 4.0];
        let (n, first) = diff_bits(&a, &b);
        assert_eq!(n, 2, "a changed value and a sign-only (-0 vs 0) difference");
        assert_eq!(first, Some((1, 2.0f32.to_bits(), 2.5f32.to_bits())));
        assert_eq!(diff_bits(&a, &a), (0, None));
    }

    #[test]
    fn loopback_all_reduce_is_identity() {
        let mut c = LoopbackComm::new(2, 4);
        let mut v = vec![1.5f32, -2.0, 3.25, 7.0, 8.0, 9.0, 10.0, 11.0];
        let w = v.clone();
        c.ar_begin(v.len());
        c.ar_send(0, &w[0..2]);
        c.ar_finish(&mut v);
        assert_eq!(v, w);
        let mut out = Vec::new();
        c.all_gather(&[1.0, 2.0], &mut out);
        assert_eq!(out, vec![1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0]);
    }

    #[test]
    fn fold_is_order_independent_over_tokens() {
        force(true);
        begin_step(2);
        fold(1, XN, 0, &[1.0, 2.0]);
        fold(1, XN, 1, &[3.0, 4.0]);
        let a = take_step();
        begin_step(2);
        fold(1, XN, 1, &[3.0, 4.0]);
        fold(1, XN, 0, &[1.0, 2.0]);
        let b = take_step();
        force(false);
        assert_eq!(a, b);
        assert_eq!(a.len(), 2 * STAGES + 1);
        assert_ne!(a[STAGES + XN], 0);
    }
}
