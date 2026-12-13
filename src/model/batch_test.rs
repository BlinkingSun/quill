//! Invariance and rollback tests on a tiny F32 model. ThreadComm covers the multi-rank case.
//! A sequence's logits must match to the bit whether it runs alone, chunked, or beside another
//! sequence, and at 1, 2, and 3 pool threads.

use super::ops::{convolve, convolve_batch};
use super::session::{STEP_MAGIC, step_head_len};
use super::{Admit, BatchEntry, Session, StepDesc, StepOp, Weights};
use crate::comm::{Comm, Solo, ThreadComm};
use crate::config::Config;
use crate::mat::{Fmt, Mat};
use crate::model::{Layer, SeqLogits, StepOut};
use crate::pool::Pool;

fn f32_mat(rows: usize, cols: usize, seed: u32) -> Mat {
    let mut st = seed | 1;
    let mut data = vec![0u8; rows * cols * 4];
    for i in 0..rows * cols {
        st = st.wrapping_mul(1664525).wrapping_add(1013904223);
        // (0, 1) -> about +/- 0.02, small enough that two layers stay finite.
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
            (u - 0.5) * 0.04
        })
        .collect()
}

fn ones(n: usize) -> Vec<f32> {
    vec![1.0; n]
}

pub(crate) fn tiny(rank: usize, nranks: usize) -> Weights {
    tiny_hd(rank, nranks, 8)
}

/// The synthetic DSpark drafter weights for `tiny` (w27 server tests reach the drafter's test
/// module through here: `draft` is private to `model`).
pub(crate) fn synth_dspark(rank: usize, nranks: usize) -> super::DraftWeights {
    super::draft::tests::synth_draft(rank, nranks)
}

/// head_dim 16: on aarch64, runs of >= 4 consecutive tokens then take `attn::attend_run`
/// (head dims that are a multiple of 16), so the invariance tests that use it compare that
/// path with the per-token path (single-token steps, short runs) bit for bit.
fn tiny16(rank: usize, nranks: usize) -> Weights {
    tiny_hd(rank, nranks, 16)
}

fn tiny_hd(rank: usize, nranks: usize, head_dim: usize) -> Weights {
    let n_embd = 32;
    let n_head = 4;
    let n_head_kv = 2;
    let n_ff = 64; // per-rank 32 at 2 ranks: the fused MoE path needs whole 32-value activation blocks
    let n_expert = 4;
    let n_conv = 4;
    let n_rel = 4;
    let extent = 8;
    let vocab = 32;
    let hl = n_head / nranks;
    let kvl = n_head_kv / nranks;
    let fpr = n_ff / nranks;
    let cfg = Config {
        n_embd,
        n_layer: 2,
        n_phys: 2,
        head_dim,
        n_head,
        n_head_kv,
        n_ff,
        n_expert,
        n_expert_used: 2,
        swa: vec![true, false],
        n_swa: 4,
        loop_start: 0,
        loop_end: 0,
        loop_passes: 1,
        gate_rank: 0,
        block_size: 2,
        n_conv,
        n_rel,
        rel_extent: extent,
        rel_clip: 5.0,
        qk_clip: 5.0,
        log_floor: 1.0,
        log_alpha: 0.5,
        eps: 1e-6,
        situ_beta: 1.0,
        situ_lb: 0.0,
        w_scale: 1.0,
        softcap: 0.0,
        vocab_padded: vocab,
        vocab,
        eos: 0,
    };
    let kvc = kvl * head_dim;
    let mut layers = Vec::new();
    for ip in 0..2 {
        let swa = ip == 0;
        let seed = (rank as u32 + 1) * 1000 + ip as u32 * 50;
        let wqgr_rows = 2 * hl * head_dim + hl * n_rel;
        layers.push(Layer {
            swa,
            wqgr: f32_mat(wqgr_rows, n_embd, seed + 1),
            wk: f32_mat(kvc, n_embd, seed + 2),
            wv: f32_mat(kvc, n_embd, seed + 3),
            wsink: f32_mat(hl, n_embd, seed + 4),
            wo: f32_mat(n_embd, hl * head_dim, seed + 5),
            k_conv_proj: if swa { None } else { Some(f32_mat(kvl * n_conv, n_embd, seed + 6)) },
            v_conv_proj: if swa { None } else { Some(f32_mat(kvl * n_conv, n_embd, seed + 7)) },
            q_clip: ones(hl * head_dim),
            rel_clip: ones(hl * n_rel),
            rel_bias: f32_vec(extent * n_rel, seed + 8),
            extent,
            k_conv: f32_vec(kvc * n_conv, seed + 9),
            v_conv: f32_vec(kvc * n_conv, seed + 10),
            attn_post_conv: f32_vec(n_embd * n_conv, seed + 11),
            ffn_post_conv: f32_vec(n_embd * n_conv, seed + 12),
            attn_norm: if swa { Some(ones(n_embd)) } else { None },
            q_norm: if swa { None } else { Some(ones(n_embd)) },
            k_norm: if swa { None } else { Some(ones(n_embd)) },
            v_norm: if swa { None } else { Some(ones(n_embd)) },
            attn_res_query: None,
            ffn_res_query: ones(n_embd),
            ffn_norm: ones(n_embd),
            router: f32_mat(n_expert, n_embd, seed + 13),
            probs_b: None,
            gu: (0..n_expert).map(|e| f32_mat(2 * fpr, n_embd, seed + 20 + e as u32)).collect(),
            down: (0..n_expert).map(|e| f32_mat(n_embd, fpr, seed + 30 + e as u32)).collect(),
            gu_scale: None,
            down_scale: None,
            loop_down: Vec::new(),
            loop_gain: Vec::new(),
            loop_forget: Vec::new(),
        });
    }
    Weights {
        cfg,
        rank,
        nranks,
        tok_embd: f32_mat(vocab, n_embd, 7 + rank as u32),
        tok_norm: ones(n_embd),
        output: f32_mat(vocab / nranks, n_embd, 99 + rank as u32),
        output_norm: ones(n_embd),
        output_res_query: ones(n_embd),
        loop_res_query: Vec::new(),
        loop_kv_res_query: Vec::new(),
        layers,
    }
}

fn session(w: &Weights, threads: usize) -> Session {
    let n = threads.max(1);
    let mut s = Session::new(w, 64, Pool::new(n, None));
    s.threads_decode = n;
    s.threads_batch = n;
    s
}

fn step(w: &Weights, s: &mut Session, comm: &mut dyn Comm, slot: u32, toks: &[u32], want: bool) -> StepOut {
    w.step_mixed(&[BatchEntry { slot, tokens: toks.to_vec(), want_logits: want, verify: false }], s, comm)
}

fn pack_of(o: &StepOut, slot: u32) -> &SeqLogits {
    o.per_seq.iter().find(|p| p.slot == slot).unwrap_or_else(|| panic!("no logits for slot {slot}"))
}

fn assert_bits(a: &SeqLogits, b: &SeqLogits) {
    assert_eq!(a.best.1, b.best.1, "token");
    assert_eq!(a.best.0.to_bits(), b.best.0.to_bits(), "best logit");
    assert_eq!(a.cands.len(), b.cands.len(), "cand count");
    for (i, (x, y)) in a.cands.iter().zip(b.cands.iter()).enumerate() {
        assert_eq!(x.0.to_bits(), y.0.to_bits(), "cand {i} logit");
        assert_eq!(x.1, y.1, "cand {i} token");
    }
    assert_eq!(a.local_logits.len(), b.local_logits.len());
    for (i, (x, y)) in a.local_logits.iter().zip(b.local_logits.iter()).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "logit {i}");
    }
}

fn feed_chunked(w: &Weights, toks: &[u32], chunk: usize, threads: usize) -> SeqLogits {
    let mut s = session(w, threads);
    let mut comm = Solo;
    let mut last = None;
    let mut pos = 0;
    while pos < toks.len() {
        let end = (pos + chunk).min(toks.len());
        let want = end == toks.len();
        last = Some(step(w, &mut s, &mut comm, 0, &toks[pos..end], want));
        pos = end;
    }
    pack_of(last.as_ref().unwrap(), 0).clone_logits()
}

trait CloneLogits {
    fn clone_logits(&self) -> SeqLogits;
}

impl CloneLogits for SeqLogits {
    fn clone_logits(&self) -> SeqLogits {
        SeqLogits { slot: self.slot, best: self.best, cands: self.cands.clone(), local_logits: self.local_logits.clone(), pos_best: self.pos_best.clone() }
    }
}

#[test]
fn mixed_matches_solo_any_chunking_and_threads() {
    mixed_matches_solo_body(&tiny(0, 1));
    mixed_matches_solo_body(&tiny16(0, 1));
}

fn mixed_matches_solo_body(w: &Weights) {
    let a = [1u32, 2, 3, 4, 5, 6];
    let b = [7u32, 8, 9, 10];
    let solo_a = feed_chunked(&w, &a, a.len(), 2);
    let solo_b = feed_chunked(&w, &b, b.len(), 2);
    let mut s = session(&w, 2);
    s.alloc_slot(&w);
    let mut comm = Solo;
    let mixed = w.step_mixed(
        &[
            BatchEntry { slot: 1, tokens: b.to_vec(), want_logits: true, verify: false },
            BatchEntry { slot: 0, tokens: a.to_vec(), want_logits: true, verify: false },
        ],
        &mut s,
        &mut comm,
    );
    assert_bits(&solo_a, pack_of(&mixed, 0));
    assert_bits(&solo_b, pack_of(&mixed, 1));

    let one = feed_chunked(&w, &a, 1, 2);
    let two = feed_chunked(&w, &a, 2, 2);
    let all = feed_chunked(&w, &a, 6, 2);
    assert_bits(&all, &one);
    assert_bits(&all, &two);

    let t1 = feed_chunked(&w, &a, 3, 1);
    let t2 = feed_chunked(&w, &a, 3, 2);
    let t3 = feed_chunked(&w, &a, 3, 3);
    assert_bits(&t1, &t2);
    assert_bits(&t1, &t3);

    // Legacy single-sequence entry points stay on the same logits as one mixed entry.
    let mut s1 = session(&w, 2);
    let mut c1 = Solo;
    let legacy = w.step_batch(&a, &mut s1, &mut c1, true);
    assert_bits(&all, pack_of(&legacy, 0));
}

#[test]
fn two_runs_match() {
    let w = tiny(0, 1);
    let a = [1u32, 2, 3];
    let b = [4u32, 5, 6, 7];
    let run = |ckpt: bool| {
        let mut s = session(&w, 1);
        let mut c = Solo;
        step(&w, &mut s, &mut c, 0, &a, false);
        if ckpt {
            s.apply_op(&w, &StepOp::Checkpoint { slot: 0 }).unwrap();
        }
        step(&w, &mut s, &mut c, 0, &b, true)
    };
    let x = run(true);
    let y = run(true);
    assert_bits(pack_of(&x, 0), pack_of(&y, 0));
    let z = run(false);
    assert_bits(pack_of(&x, 0), pack_of(&z, 0));
}

#[test]
fn checkpoint_rollback_and_partial_inside_step() {
    checkpoint_rollback_body(&tiny(0, 1));
    checkpoint_rollback_body(&tiny16(0, 1));
}

fn checkpoint_rollback_body(w: &Weights) {
    let a = [1u32, 2, 3];
    let b = [4u32, 5, 6, 7];
    let probe = [8u32];

    let mut s = session(&w, 2);
    let mut comm = Solo;
    step(&w, &mut s, &mut comm, 0, &a, false);
    s.apply_op(&w, &StepOp::Checkpoint { slot: 0 }).unwrap();
    let once = step(&w, &mut s, &mut comm, 0, &b, true);
    let saved = pack_of(&once, 0).clone_logits();
    s.apply_op(&w, &StepOp::Rollback { slot: 0, pos: a.len() as u32 }).unwrap();
    assert_eq!(s.pos_of(0), a.len());
    let again = step(&w, &mut s, &mut comm, 0, &b, true);
    assert_bits(&saved, pack_of(&again, 0));

    // Continuing past the restored B matches an uninterrupted A+B+probe run.
    let cont = step(&w, &mut s, &mut comm, 0, &probe, true);
    let mut straight = session(&w, 2);
    let mut c2 = Solo;
    let mut whole = a.to_vec();
    whole.extend_from_slice(&b);
    step(&w, &mut straight, &mut c2, 0, &whole, false);
    let expect = step(&w, &mut straight, &mut c2, 0, &probe, true);
    assert_bits(pack_of(&expect, 0), pack_of(&cont, 0));

    // Six tokens wrap the SWA ring (n_swa = 4). Keep the first two, then probe.
    let six = [1u32, 2, 3, 4, 5, 6];
    let mut wrapped = session(&w, 2);
    let mut c3 = Solo;
    step(&w, &mut wrapped, &mut c3, 0, &six, false);
    wrapped.apply_op(&w, &StepOp::Rollback { slot: 0, pos: 2 }).unwrap();
    let got = step(&w, &mut wrapped, &mut c3, 0, &probe, true);
    let mut pref = session(&w, 2);
    let mut c4 = Solo;
    step(&w, &mut pref, &mut c4, 0, &six[..2], false);
    let exp = step(&w, &mut pref, &mut c4, 0, &probe, true);
    assert_bits(pack_of(&exp, 0), pack_of(&got, 0));

    // Checkpoint, then a 5-token step, keep 2 of that step.
    let mut mid = session(&w, 3);
    let mut c5 = Solo;
    step(&w, &mut mid, &mut c5, 0, &a, false);
    mid.apply_op(&w, &StepOp::Checkpoint { slot: 0 }).unwrap();
    step(&w, &mut mid, &mut c5, 0, &[4, 5, 6, 7, 8], false);
    mid.apply_op(&w, &StepOp::Rollback { slot: 0, pos: 5 }).unwrap();
    let got = step(&w, &mut mid, &mut c5, 0, &probe, true);
    let mut ref_s = session(&w, 3);
    let mut c6 = Solo;
    step(&w, &mut ref_s, &mut c6, 0, &[1, 2, 3, 4, 5], false);
    let exp = step(&w, &mut ref_s, &mut c6, 0, &probe, true);
    assert_bits(pack_of(&exp, 0), pack_of(&got, 0));

    // Journal across a ring wrap, then again to an older checkpoint after a later one.
    let mut jn = session(&w, 2);
    let mut c7 = Solo;
    step(&w, &mut jn, &mut c7, 0, &[1, 2], false);
    jn.apply_op(&w, &StepOp::Checkpoint { slot: 0 }).unwrap();
    step(&w, &mut jn, &mut c7, 0, &[3, 4, 5, 6, 7, 8], false);
    jn.apply_op(&w, &StepOp::Checkpoint { slot: 0 }).unwrap();
    step(&w, &mut jn, &mut c7, 0, &[9, 10, 11, 12], false);
    jn.apply_op(&w, &StepOp::Rollback { slot: 0, pos: 2 }).unwrap();
    let replay = [3u32, 4, 5, 6, 7, 8, 13];
    let got = step(&w, &mut jn, &mut c7, 0, &replay, true);
    let mut clean = session(&w, 2);
    let mut c9 = Solo;
    step(&w, &mut clean, &mut c9, 0, &[1, 2], false);
    let exp = step(&w, &mut clean, &mut c9, 0, &replay, true);
    assert_bits(pack_of(&exp, 0), pack_of(&got, 0));

    assert!(s.apply_op(&w, &StepOp::Rollback { slot: 0, pos: 10_000 }).is_err());
    let pos = s.pos_of(0);
    s.apply_op(&w, &StepOp::Rollback { slot: 0, pos: pos as u32 }).unwrap();
    assert_eq!(s.pos_of(0), pos);
}

#[test]
fn prefix_reuse_and_admission() {
    let w = tiny(0, 1);
    let prompt = [1u32, 2, 3, 4];
    let reasoning = [5u32, 6, 7];
    let suffix = [8u32, 9, 10];

    let mut cached = session(&w, 2);
    let mut comm = Solo;
    step(&w, &mut cached, &mut comm, 0, &prompt, true);
    cached.apply_op(&w, &StepOp::Checkpoint { slot: 0 }).unwrap();
    step(&w, &mut cached, &mut comm, 0, &reasoning, false);
    cached.mark_idle(0);

    let mut follow = prompt.to_vec();
    follow.extend_from_slice(&suffix);
    let adm: Admit = cached.admit(&w, &follow).unwrap();
    assert_eq!(adm.slot, 0);
    assert_eq!(adm.reuse, prompt.len(), "follow-up rolls back to the prompt checkpoint");
    assert!(adm.ops.iter().any(|op| matches!(op, StepOp::Rollback { pos, .. } if *pos == prompt.len() as u32)));
    let got = step(&w, &mut cached, &mut comm, adm.slot, &suffix, true);

    let mut fresh = session(&w, 2);
    let mut c2 = Solo;
    let exp = step(&w, &mut fresh, &mut c2, 0, &follow, true);
    assert_bits(pack_of(&exp, 0), pack_of(&got, 0));

    // Exact end of a cached sequence (no extra suffix) is a full hit, not a rollback.
    let mut exact = session(&w, 2);
    let mut c3 = Solo;
    step(&w, &mut exact, &mut c3, 0, &prompt, true);
    exact.apply_op(&w, &StepOp::Checkpoint { slot: 0 }).unwrap();
    exact.mark_idle(0);
    assert!(exact.tail(0).is_some());
    let hit = exact.admit(&w, &prompt).unwrap();
    assert_eq!(hit.reuse, prompt.len());
    assert!(hit.ops.is_empty());

    // A live slot fills the cap: the next request waits.
    let mut cap = session(&w, 1);
    cap.free_slot(0);
    cap.max_seqs = 1;
    let first = cap.admit(&w, &[1, 2, 3]).unwrap();
    assert!(cap.admit(&w, &[4, 5, 6]).is_none());
    cap.mark_idle(first.slot);
    let again = cap.admit(&w, &[4, 5, 6]).unwrap();
    assert_eq!(again.slot, first.slot);
    assert!(again.ops.iter().any(|op| matches!(op, StepOp::Reset { .. })));

    // Two idle caches: a third prompt evicts the least recently used.
    let mut lru = session(&w, 1);
    lru.free_slot(0);
    lru.max_seqs = 2;
    let a = lru.admit(&w, &[1, 2]).unwrap();
    step(&w, &mut lru, &mut Solo, a.slot, &[1, 2], false);
    lru.mark_idle(a.slot);
    let b = lru.admit(&w, &[3, 4]).unwrap();
    step(&w, &mut lru, &mut Solo, b.slot, &[3, 4], false);
    lru.mark_idle(b.slot);
    let (active, cached_n, _) = lru.stats();
    assert_eq!(active, 0);
    assert_eq!(cached_n, 2);
    let c = lru.admit(&w, &[11, 12]).unwrap();
    assert_eq!(c.slot, a.slot, "older idle slot is reset first");
    assert!(c.ops.iter().any(|op| matches!(op, StepOp::Reset { slot } if *slot == a.slot)));

    // Zero budget (w24 semantics): a request with nothing else live still runs (there is
    // nothing to free), a second one waits while the first is live (a live table cannot be
    // evicted), and once idle the slot is reused by a reset.
    let mut budget = session(&w, 1);
    budget.free_slot(0);
    budget.kv_budget_mb = 0;
    let alone = budget.admit(&w, &[1, 2]).expect("a lone request runs over the budget");
    assert!(budget.admit(&w, &[3, 4]).is_none());
    budget.mark_idle(alone.slot);
    let evict = budget.admit(&w, &[1, 2]).unwrap();
    assert!(evict.ops.iter().any(|op| matches!(op, StepOp::Reset { .. })));
    assert!(budget.admit(&w, &[3, 4]).is_none());
}

#[test]
fn checkpoint_keeps_tail_logits() {
    let w = tiny(0, 1);
    let mut s = session(&w, 1);
    let mut comm = Solo;
    step(&w, &mut s, &mut comm, 0, &[1, 2, 3, 4], true);
    s.seq_mut(0).set_tail(vec![(1.5, 9), (0.5, 8)]);
    s.apply_op(&w, &StepOp::Checkpoint { slot: 0 }).unwrap();
    step(&w, &mut s, &mut comm, 0, &[5], false);
    step(&w, &mut s, &mut comm, 0, &[6, 7], false);
    assert!(s.tail(0).is_none(), "a later step clears the live tail");
    s.apply_op(&w, &StepOp::Rollback { slot: 0, pos: 4 }).unwrap();
    let tail = s.tail(0).expect("rollback restores the checkpoint tail");
    assert_eq!(tail[0].1, 9);
    assert_eq!(tail[0].0.to_bits(), 1.5f32.to_bits());
    assert_eq!(s.pos_of(0), 4);
}

fn assert_cands(a: &[(f32, u32)], b: &[(f32, u32)], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: cand count");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!((x.0.to_bits(), x.1), (y.0.to_bits(), y.1), "{what}: cand {i}");
    }
}

/// w32: a prompt sent again after a reply that took a single step (`max_tokens` 1, or a short
/// reply that ends inside one step) is an exact hit through the prompt's checkpoint. That
/// rollback lands at the start of the reply's step, so it goes through the step log; the
/// checkpoint's stored logits must come back as they do through `rollback_ckpt` (two steps
/// after it), or the server's refeed of the prompt's last token has no target. The cluster
/// answered such a resend with "rollback target 1943 is not inside the last step and not a
/// checkpoint". The stored logits are those of a fresh prefill, bit for bit.
#[test]
fn exact_hit_after_a_one_step_reply_keeps_the_prompt_logits() {
    let w = tiny(0, 1);
    let prompt: Vec<u32> = (0..13u32).map(|i| (i * 7 + 2) % 31 + 1).collect();
    let fresh = fed(&w, &mut Solo, &prompt, 64).1.map(|o| pack_of(&o, 0).clone_logits()).unwrap();
    for lean in [true, false] {
        for reply in [vec![5u32], vec![5, 9, 4], vec![5, 9]] {
            let mut s = session(&w, 1);
            s.free_slot(0);
            s.lean_step_log = lean;
            let a = s.admit(&w, &prompt).unwrap();
            // The server's order: prefill chunks (the last one wants logits), the prompt's
            // checkpoint at the next step boundary, then the reply in one step (plus a second
            // step for the last case, which rolls back through the checkpoint as before).
            let n = prompt.len();
            chunk(&w, &mut s, &mut Solo, a.slot, &prompt[..5], false);
            let out = chunk(&w, &mut s, &mut Solo, a.slot, &prompt[5..n], true);
            assert_cands(&pack_of(&out, a.slot).cands, &fresh.cands, "prefill");
            s.apply_op(&w, &StepOp::Checkpoint { slot: a.slot }).unwrap();
            if reply.len() == 2 {
                chunk(&w, &mut s, &mut Solo, a.slot, &reply[..1], true);
                chunk(&w, &mut s, &mut Solo, a.slot, &reply[1..], true);
            } else {
                chunk(&w, &mut s, &mut Solo, a.slot, &reply, true);
            }
            s.mark_idle(a.slot);
            let again = s.admit(&w, &prompt).unwrap();
            assert_eq!((again.slot, again.reuse, again.kind), (a.slot, n, super::Reuse::Rollback), "lean {lean} reply {reply:?}");
            let tail = s.tail(again.slot).unwrap_or_else(|| panic!("lean {lean} reply {reply:?}: the prompt's logits are gone"));
            assert_cands(&tail, &fresh.cands, "stored");
            assert_eq!(s.pos_of(again.slot), n);
        }
    }
}

/// w32: a cached end equal to the whole prompt with no stored logits and no reachable refeed
/// target (here: rolled back to a checkpoint taken without logits, so no step log is left) is
/// not offered as an exact hit, which the server could only answer with an error. The prompt
/// is served another way and gets a fresh prefill's logits.
#[test]
fn exact_hit_without_logits_or_refeed_target_is_not_offered() {
    let w = tiny(0, 1);
    let toks: Vec<u32> = (0..12u32).map(|i| (i * 5 + 3) % 31 + 1).collect();
    let p = &toks[..5];
    let mut s = session(&w, 1);
    s.free_slot(0);
    let a = s.admit(&w, &toks).unwrap();
    chunk(&w, &mut s, &mut Solo, a.slot, &toks[..5], false);
    s.apply_op(&w, &StepOp::Checkpoint { slot: a.slot }).unwrap();
    chunk(&w, &mut s, &mut Solo, a.slot, &toks[5..], false);
    s.apply_op(&w, &StepOp::Rollback { slot: a.slot, pos: 5 }).unwrap();
    s.mark_idle(a.slot);
    assert!(s.tail(a.slot).is_none());
    assert_eq!(s.tokens_of(a.slot), p.to_vec());
    let b = s.admit(&w, p).unwrap();
    assert_ne!(b.kind, super::Reuse::AtEnd, "an exact hit the server cannot serve");
    let mut fed_to = b.reuse;
    if fed_to == p.len() {
        let pos = (fed_to - 1) as u32;
        s.apply_op(&w, &StepOp::Rollback { slot: b.slot, pos }).expect("the refeed target exists");
        fed_to -= 1;
    }
    let out = chunk(&w, &mut s, &mut Solo, b.slot, &p[fed_to..], true);
    let fresh = fed(&w, &mut Solo, p, 64).1.map(|o| pack_of(&o, 0).clone_logits()).unwrap();
    assert_bits(pack_of(&out, b.slot), &fresh);
}

#[test]
fn step_descriptor_roundtrip() {
    let desc = StepDesc {
        ops: vec![
            StepOp::Alloc { slot: 1 },
            StepOp::Checkpoint { slot: 1 },
            StepOp::Rollback { slot: 2, pos: 17 },
            StepOp::Free { slot: 3 },
            StepOp::Reset { slot: 4 },
        ],
        entries: vec![
            BatchEntry { slot: 2, tokens: vec![9, 8, 7], want_logits: false, verify: false },
            BatchEntry { slot: 1, tokens: vec![4], want_logits: true, verify: false },
        ],
    };
    let head = desc.pack_head().unwrap();
    assert_eq!(head.len(), step_head_len());
    assert_eq!(head[0], STEP_MAGIC);
    assert_eq!(head[4], 4);
    let mut back = StepDesc::unpack_head(&head).unwrap();
    back.fill_tokens(&desc.flat_tokens()).unwrap();
    assert_eq!(back.ops.len(), desc.ops.len());
    assert!(matches!(back.ops[2], StepOp::Rollback { slot: 2, pos: 17 }));
    assert_eq!(back.entries[0].tokens, vec![9, 8, 7]);
    assert!(!back.entries[0].want_logits);
    assert_eq!(back.entries[1].tokens, vec![4]);
    assert!(back.entries[1].want_logits);
    assert!(back.fill_tokens(&[1, 2]).is_err());
}

#[test]
fn threadcomm_mixed_matches_solo() {
    threadcomm_mixed_body(tiny);
    threadcomm_mixed_body(tiny16);
}

fn threadcomm_mixed_body(make: fn(usize, usize) -> Weights) {
    let comms = ThreadComm::group(2);
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::scope(|scope| {
        for (rank, mut comm) in comms.into_iter().enumerate() {
            let tx = tx.clone();
            scope.spawn(move || {
                let w = make(rank, 2);
                let a = [1u32, 2, 3, 4, 5];
                let b = [6u32, 7, 8, 9];
                let mut solo = session(&w, 2);
                let alone = step(&w, &mut solo, &mut comm, 0, &a, true);
                let mut mixed_s = session(&w, 2);
                // Both ranks allocate the extra slot before the step (no collective in alloc).
                mixed_s.alloc_slot(&w);
                let mixed = w.step_mixed(
                    &[
                        BatchEntry { slot: 0, tokens: a.to_vec(), want_logits: true, verify: false },
                        BatchEntry { slot: 1, tokens: b.to_vec(), want_logits: true, verify: false },
                    ],
                    &mut mixed_s,
                    &mut comm,
                );
                let s = pack_of(&alone, 0);
                let m = pack_of(&mixed, 0);
                tx.send((rank, s.local_logits.clone(), m.local_logits.clone(), s.best, m.best, s.cands.clone(), m.cands.clone())).unwrap();
            });
        }
    });
    drop(tx);
    let mut n = 0;
    for (rank, solo, mixed, sb, mb, sc, mc) in rx {
        n += 1;
        assert_eq!(sb.1, mb.1, "rank {rank} token");
        assert_eq!(sb.0.to_bits(), mb.0.to_bits(), "rank {rank} best");
        assert_eq!(sc.len(), mc.len());
        for (x, y) in sc.iter().zip(mc.iter()) {
            assert_eq!(x.0.to_bits(), y.0.to_bits(), "rank {rank} cand");
            assert_eq!(x.1, y.1);
        }
        for (i, (x, y)) in solo.iter().zip(mixed.iter()).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "rank {rank} logit {i}");
        }
    }
    assert_eq!(n, 2);
}

/// Decode and short verify runs (1-3 tokens per sequence, several sequences per step) go
/// through `attn::attend_short` on the head_dim-16 model. Every step's logits must equal the
/// per-token `attend` path's bit for bit, alone and beside other sequences, through SWA ring
/// wraps (n_swa 4), at 1-3 pool threads and on two ThreadComm ranks (2 vs 1 q heads per kv head).
#[test]
fn short_runs_match_per_token_attend() {
    fn steps(w: &Weights, comm: &mut dyn Comm, threads: usize, off: bool) -> Vec<Vec<u32>> {
        super::attention::TEST_SHORT_OFF.with(|c| c.set(off));
        let mut s = session(w, threads);
        s.alloc_slot(w);
        s.alloc_slot(w);
        let mut out = Vec::new();
        let mut keep = |o: &StepOut| {
            for p in &o.per_seq {
                let mut v = vec![p.slot, p.best.1, p.best.0.to_bits()];
                v.extend(p.local_logits.iter().map(|x| x.to_bits()));
                out.push(v);
            }
        };
        let e = |slot: u32, toks: Vec<u32>| BatchEntry { slot, tokens: toks, want_logits: true, verify: false };
        // a prefill run (attend_run) beside a 3-token and a 1-token short run
        keep(&w.step_mixed(&[e(0, vec![1, 2, 3, 4, 5]), e(1, vec![6, 7, 8]), e(2, vec![9])], &mut s, comm));
        for i in 0..12u32 {
            let t = 1 + (i * 7) % 30;
            // decode, a 2-token verify-shaped step, decode; then a lone decode step
            keep(&w.step_mixed(&[e(0, vec![t]), e(1, vec![t, (t + 3) % 31 + 1]), e(2, vec![(t + 5) % 31 + 1])], &mut s, comm));
            keep(&w.step_mixed(&[e(2, vec![(t + 11) % 31 + 1])], &mut s, comm));
        }
        super::attention::TEST_SHORT_OFF.with(|c| c.set(false));
        out
    }
    let w = tiny16(0, 1);
    for threads in [1, 2, 3] {
        let mut c = Solo;
        let old = steps(&w, &mut c, threads, true);
        let mut c = Solo;
        let new = steps(&w, &mut c, threads, false);
        assert_eq!(old.len(), new.len());
        for (i, (a, b)) in old.iter().zip(&new).enumerate() {
            assert_eq!(a, b, "threads {threads}: step output {i} differs");
        }
    }
    // two ranks (all-reduce in rank order), each with 2 local q heads on 1 kv head
    let mut runs = Vec::new();
    for off in [true, false] {
        let comms = ThreadComm::group(2);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            for (rank, mut comm) in comms.into_iter().enumerate() {
                let tx = tx.clone();
                scope.spawn(move || {
                    let w = tiny16(rank, 2);
                    tx.send((rank, steps(&w, &mut comm, 2, off))).unwrap();
                });
            }
        });
        drop(tx);
        let mut got: Vec<_> = rx.into_iter().collect();
        got.sort_by_key(|g| g.0);
        assert_eq!(got.len(), 2);
        runs.push(got);
    }
    let (old, new) = (&runs[0], &runs[1]);
    for rank in 0..2 {
        assert_eq!(old[rank].1.len(), new[rank].1.len());
        for (i, (a, b)) in old[rank].1.iter().zip(&new[rank].1).enumerate() {
            assert_eq!(a, b, "rank {rank}: step output {i} differs");
        }
    }
}

fn looped(rank: usize, nranks: usize) -> Weights {
    looped_from(tiny(rank, nranks))
}

fn looped16(rank: usize, nranks: usize) -> Weights {
    looped_from(tiny16(rank, nranks))
}

/// The real model's common loop layer: SWA, a one-query attention depth mix and attn_norm,
/// so one mixed input feeds the q / k / v controllers (the w30 shared-slot path).
fn looped_swa(rank: usize, nranks: usize) -> Weights {
    looped_swa_from(tiny(rank, nranks))
}

fn looped_swa16(rank: usize, nranks: usize) -> Weights {
    looped_swa_from(tiny16(rank, nranks))
}

fn looped_swa_from(mut w: Weights) -> Weights {
    w.cfg.n_layer = 2;
    w.cfg.n_phys = 1;
    w.cfg.loop_start = 0;
    w.cfg.loop_end = 1;
    w.cfg.loop_passes = 2;
    w.cfg.swa = vec![true, true];
    let d = w.cfg.n_embd;
    w.layers.truncate(1);
    let layer = &mut w.layers[0];
    assert!(layer.swa);
    layer.attn_res_query = Some((1, f32_vec(d, 511)));
    // a non-trivial norm weight, so the norm after the controllers is visible
    layer.attn_norm = Some(f32_vec(d, 512).iter().map(|v| 1.0 + 10.0 * v).collect());
    let g = 8;
    layer.loop_down = (0..4).map(|m| f32_mat(g, 2 * d, 610 + m)).collect();
    layer.loop_gain = (0..4).map(|m| f32_mat(d, g, 710 + m)).collect();
    layer.loop_forget = (0..4).map(|m| f32_mat(d, g, 810 + m)).collect();
    w.loop_res_query = f32_vec(2 * d, 911);
    w.loop_kv_res_query = f32_vec(2 * d, 912);
    w
}

/// Run `f` with the w30 prep path forced on or off on this thread.
fn with_w30<T>(on: bool, f: impl FnOnce() -> T) -> T {
    super::forward::W30_TEST.with(|c| c.set(Some(on)));
    let r = f();
    super::forward::W30_TEST.with(|c| c.set(None));
    r
}

/// w30 prep path == the previous code, bit for bit: looped models with an SWA loop layer
/// (shared slot 0) and a full-attention one (three mixed inputs), whose first pass is a plain
/// layer with a depth query (norms fused into the mix pass), and the non-looped tiny model
/// (query-less SWA and full layers), head dims 8 and 16, fed one
/// token at a time, in chunks of 3, 4, 7 and all at once, at 1..4 pool threads; plus batch
/// invariance of the new path itself.
#[test]
fn w30_prep_matches_previous_path() {
    let toks: Vec<u32> = (0..40).map(|i| (i * 7 % 15) as u32 + 1).collect();
    for make in [looped as fn(usize, usize) -> Weights, looped16, looped_swa, looped_swa16, tiny, tiny16] {
        let w = make(0, 1);
        let reference = with_w30(false, || feed_chunked(&w, &toks, 1, 1));
        for chunk in [1usize, 3, 4, 7, 40] {
            for threads in 1..=4 {
                let old = with_w30(false, || feed_chunked(&w, &toks, chunk, threads));
                let new = with_w30(true, || feed_chunked(&w, &toks, chunk, threads));
                assert_bits(&old, &new);
                assert_bits(&reference, &new);
            }
        }
    }
}

/// The split prefill path (two ranks, micro-batches of 18 + 19 and 32 + 32 tokens) on the
/// w30 path == the previous code == one token at a time, bit for bit.
#[test]
fn w30_split_prefill_matches_previous_path() {
    fn check(make: fn(usize, usize) -> Weights, n: usize) {
        let toks: Vec<u32> = (0..n).map(|i| (i % 13) as u32 + 2).collect();
        let comms = ThreadComm::group(2);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            for (rank, mut comm) in comms.into_iter().enumerate() {
                let tx = tx.clone();
                let toks = toks.clone();
                scope.spawn(move || {
                    let w = make(rank, 2);
                    let serial = with_w30(false, || {
                        let mut s = session(&w, 2);
                        let mut last = None;
                        for i in 0..toks.len() {
                            last = Some(step(&w, &mut s, &mut comm, 0, &toks[i..i + 1], i + 1 == toks.len()));
                        }
                        pack_of(last.as_ref().unwrap(), 0).clone_logits()
                    });
                    let mut wide = Vec::new();
                    for (on, threads) in [(false, 3), (true, 3), (true, 2), (true, 4)] {
                        let o = with_w30(on, || {
                            let mut s = session(&w, threads);
                            let b = step(&w, &mut s, &mut comm, 0, &toks, true);
                            pack_of(&b, 0).clone_logits()
                        });
                        wide.push(o);
                    }
                    tx.send((rank, serial, wide)).unwrap();
                });
            }
        });
        drop(tx);
        let mut seen = 0;
        for (_rank, serial, wide) in rx {
            seen += 1;
            for o in &wide {
                assert_bits(&serial, o);
            }
        }
        assert_eq!(seen, 2);
    }
    for n in [37usize, 64] {
        check(looped, n);
        check(looped_swa, n);
        check(looped16, n);
        check(looped_swa16, n);
        check(tiny, n);
    }
}

fn looped_from(mut w: Weights) -> Weights {
    w.cfg.n_layer = 2;
    w.cfg.n_phys = 1;
    w.cfg.loop_start = 0;
    w.cfg.loop_end = 1;
    w.cfg.loop_passes = 2;
    w.cfg.swa = vec![false, false];
    let d = w.cfg.n_embd;
    let mut layer = w.layers.pop().unwrap();
    w.layers.clear();
    layer.swa = false;
    layer.attn_res_query = Some((3, f32_vec(3 * d, 501)));
    let g = 8;
    layer.loop_down = (0..4).map(|m| f32_mat(g, 2 * d, 600 + m)).collect();
    layer.loop_gain = (0..4).map(|m| f32_mat(d, g, 700 + m)).collect();
    layer.loop_forget = (0..4).map(|m| f32_mat(d, g, 800 + m)).collect();
    w.layers.push(layer);
    w.loop_res_query = f32_vec(2 * d, 901);
    w.loop_kv_res_query = f32_vec(2 * d, 902);
    w
}

#[test]
fn convolve_batch_matches_serial_including_dynamic() {
    let ch = 8;
    let n_conv = 4;
    let mut weight = f32_vec(ch * n_conv, 3);
    for x in weight.iter_mut() {
        *x *= 0.1;
    }
    let mut dyns = Vec::new();
    for t in 0..5 {
        let mut dy = f32_vec(2 * n_conv, 20 + t);
        for x in dy.iter_mut() {
            *x *= 0.05;
        }
        dyns.push(dy);
    }
    let inputs: Vec<Vec<f32>> = (0..5).map(|t| f32_vec(ch, 40 + t)).collect();
    let mut hist_s = vec![0.1f32; (n_conv - 1) * ch];
    let mut hist_b = hist_s.clone();
    let mut serial = Vec::new();
    for (t, inp) in inputs.iter().enumerate() {
        serial.push(convolve(inp, &weight, Some(&dyns[t]), &mut hist_s, n_conv));
    }
    let refs: Vec<&[f32]> = inputs.iter().map(|v| v.as_slice()).collect();
    let dref: Vec<Option<&[f32]>> = dyns.iter().map(|v| Some(v.as_slice())).collect();
    let mut outs = vec![vec![0f32; ch]; inputs.len()];
    let pool = Pool::new(3, None);
    convolve_batch(&refs, &weight, &dref, &mut hist_b, n_conv, &pool, &mut outs);
    assert_eq!(hist_s, hist_b);
    for (a, b) in serial.iter().zip(outs.iter()) {
        for (x, y) in a.iter().zip(b.iter()) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }
    // static kernel, one token: the fast path and the batch path
    let mut h1 = vec![0.2f32; (n_conv - 1) * ch];
    let mut h2 = h1.clone();
    let one = convolve(&inputs[0], &weight, None, &mut h1, n_conv);
    let one_in: &[f32] = &inputs[0];
    let mut one_out = vec![vec![0f32; ch]];
    convolve_batch(std::slice::from_ref(&one_in), &weight, &[None], &mut h2, n_conv, &pool, &mut one_out);
    assert_eq!(h1, h2);
    for (x, y) in one.iter().zip(one_out[0].iter()) {
        assert_eq!(x.to_bits(), y.to_bits());
    }
}

#[test]
fn control_batch_is_thread_invariant() {
    let w = looped(0, 1);
    let toks = [1u32, 2, 3, 4];
    let reference = feed_chunked(&w, &toks, toks.len(), 2);
    for threads in 1..=3 {
        let got = feed_chunked(&w, &toks, toks.len(), threads);
        assert_bits(&reference, &got);
    }
    // chunked steps also hit the controller on the second pass
    let chunked = feed_chunked(&w, &toks, 2, 3);
    assert_bits(&reference, &chunked);
}

#[test]
fn greedy_head_matches_argmax_and_stays_off_for_a_batch() {
    let mut w = tiny(0, 1);
    w.cfg.softcap = 30.0;
    let mut full = session(&w, 2);
    let mut comm = Solo;
    let a = full_step(&w, &mut full, &mut comm);
    assert!(a.local_logits.len() > 1, "top-K path keeps the row");
    assert!(a.cands.len() > 1);

    let mut slim = session(&w, 2);
    slim.greedy_head = true;
    let mut comm = Solo;
    let b = w.step_batch(&[1], &mut slim, &mut comm, true);
    let pack = pack_of(&b, 0);
    assert_eq!(pack.best.1, a.best.1);
    assert_eq!(pack.best.0.to_bits(), a.best.0.to_bits());
    assert_eq!(pack.cands.len(), 1);
    assert!(pack.local_logits.is_empty());

    let mut wide = session(&w, 2);
    wide.greedy_head = true;
    let mut comm = Solo;
    let c = w.step_batch(&[1, 2, 3, 4], &mut wide, &mut comm, true);
    let pack = pack_of(&c, 0);
    assert!(pack.local_logits.len() > 1, "nt > 1 keeps the full row even if the flag is set");
    assert!(pack.cands.len() > 1);
}

/// 32-token prefill (split micro-batches, multi-rank) must match feeding those tokens
/// one at a time, and must match across thread counts.
#[test]
fn split_prefill_matches_serial_tokens() {
    fn check(make: fn(usize, usize) -> Weights) {
        let toks: Vec<u32> = (0..32).map(|i| (i % 15) as u32 + 1).collect();
        let comms = ThreadComm::group(2);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            for (rank, mut comm) in comms.into_iter().enumerate() {
                let tx = tx.clone();
                let toks = toks.clone();
                scope.spawn(move || {
                    let w = make(rank, 2);
                    let mut serial_s = session(&w, 2);
                    let mut last = None;
                    for i in 0..toks.len() {
                        let want = i + 1 == toks.len();
                        last = Some(step(&w, &mut serial_s, &mut comm, 0, &toks[i..i + 1], want));
                    }
                    let serial = pack_of(last.as_ref().unwrap(), 0).clone_logits();
                    let mut wide = session(&w, 2);
                    let batch = step(&w, &mut wide, &mut comm, 0, &toks, true);
                    let b2 = pack_of(&batch, 0).clone_logits();
                    let mut wide3 = session(&w, 3);
                    let batch3 = step(&w, &mut wide3, &mut comm, 0, &toks, true);
                    let b3 = pack_of(&batch3, 0).clone_logits();
                    tx.send((rank, serial, b2, b3)).unwrap();
                });
            }
        });
        drop(tx);
        let mut n = 0;
        for (rank, serial, b2, b3) in rx {
            n += 1;
            assert_bits(&serial, &b2);
            assert_bits(&b2, &b3);
            let _ = rank;
        }
        assert_eq!(n, 2);
    }
    check(tiny);
    check(looped);
    check(tiny16);
    check(looped16);
}

/// Feature capture on the split path (nt >= 32, multi-rank) matches one-token capture
/// bit for bit. Capture is a store write, so it does not take the step off the split path.
#[test]
fn split_prefill_features_match_serial() {
    assert!(Weights::split_layers(32, 2));
    assert!(!Weights::split_layers(31, 2));
    assert!(!Weights::split_layers(32, 1));
    fn check(make: fn(usize, usize) -> Weights) {
        let toks: Vec<u32> = (0..32).map(|i| (i % 15) as u32 + 1).collect();
        let comms = ThreadComm::group(2);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            for (rank, mut comm) in comms.into_iter().enumerate() {
                let tx = tx.clone();
                let toks = toks.clone();
                scope.spawn(move || {
                    let w = make(rank, 2);
                    let mut serial_s = session(&w, 2);
                    serial_s.feat.enable(&[0, w.cfg.n_layer as u32]);
                    for i in 0..toks.len() {
                        let want = i + 1 == toks.len();
                        step(&w, &mut serial_s, &mut comm, 0, &toks[i..i + 1], want);
                    }
                    let mut wide = session(&w, 2);
                    wide.feat.enable(&[0, w.cfg.n_layer as u32]);
                    let batch = step(&w, &mut wide, &mut comm, 0, &toks, true);
                    let mut bad = Vec::new();
                    for pos in 0..toks.len() {
                        let a = serial_s.feat.snapshot(0, pos);
                        let b = wide.feat.snapshot(0, pos);
                        match (a, b) {
                            (Some(a), Some(b)) => {
                                if a.len() != b.len() {
                                    bad.push(format!("pos {pos} layers {} vs {}", a.len(), b.len()));
                                    continue;
                                }
                                for (i, (x, y)) in a.iter().zip(&b).enumerate() {
                                    if x.len() != y.len() || x.iter().zip(y).any(|(p, q)| p.to_bits() != q.to_bits()) {
                                        bad.push(format!("rank {rank} pos {pos} layer {i}"));
                                    }
                                }
                            }
                            _ => bad.push(format!("rank {rank} pos {pos} missing serial={} wide={}", serial_s.feat.snapshot(0, pos).is_some(), wide.feat.snapshot(0, pos).is_some())),
                        }
                    }
                    tx.send((rank, bad, pack_of(&batch, 0).best.1)).unwrap();
                });
            }
        });
        drop(tx);
        let mut n = 0;
        for (rank, bad, _) in rx {
            n += 1;
            assert!(bad.is_empty(), "rank {rank}: {}", bad.join("; "));
        }
        assert_eq!(n, 2);
    }
    check(tiny);
    check(looped);
    check(tiny16);
    check(looped16);
}

fn full_step(w: &Weights, s: &mut Session, comm: &mut Solo) -> super::SeqLogits {
    let o = w.step_batch(&[1], s, comm, true);
    pack_of(&o, 0).clone_logits()
}

#[test]
fn short_unpadded_slice_does_not_panic_and_masks_pad() {
    let mut w = tiny(0, 1);
    w.cfg.vocab = 20;
    w.cfg.vocab_padded = 80;
    w.cfg.softcap = 30.0;
    w.output = f32_mat(80, w.cfg.n_embd, 99);
    let mut s = session(&w, 2);
    let mut comm = Solo;
    let o = w.step_batch(&[3], &mut s, &mut comm, true);
    let pack = pack_of(&o, 0);
    assert_eq!(pack.local_logits.len(), 80);
    assert!(pack.best.1 < 20, "argmax stays inside the real vocab");
    for v in &pack.local_logits[20..] {
        assert_eq!(*v, f32::NEG_INFINITY);
    }
    s.alloc_slot(&w);
    let many = w.step_mixed(
        &[
            BatchEntry { slot: 0, tokens: vec![1], want_logits: true, verify: false },
            BatchEntry { slot: 1, tokens: vec![2], want_logits: true, verify: false },
        ],
        &mut s,
        &mut comm,
    );
    assert_eq!(many.per_seq.len(), 2);
    for p in &many.per_seq {
        assert_eq!(p.local_logits.len(), 80);
        assert!(p.cands.len() <= 40);
        for v in &p.local_logits[20..] {
            assert_eq!(*v, f32::NEG_INFINITY);
        }
    }

    // A rank whose rows are entirely padding used to select_nth past an empty index list.
    let mut pad = tiny(1, 2);
    pad.cfg.vocab = 10;
    pad.cfg.vocab_padded = 64;
    pad.output = f32_mat(32, pad.cfg.n_embd, 77);
    let mut s = session(&pad, 1);
    let mut comm = Solo;
    let o = pad.step_batch(&[1], &mut s, &mut comm, true);
    let pack = pack_of(&o, 0);
    assert!(pack.cands.is_empty() || pack.cands.iter().all(|c| !c.0.is_finite() || (c.1 as usize) < pad.cfg.vocab as usize));
    assert!(pack.local_logits.iter().all(|v| *v == f32::NEG_INFINITY));
}

#[test]
fn tk_measurement_repeats_from_the_same_context() {
    let w = tiny(0, 1);
    let ctx = 6;
    let kmax = 4;
    let mut s = Session::new(&w, Session::tk_cap(ctx, kmax), Pool::new(2, None));
    s.threads_decode = 2;
    s.threads_batch = 2;
    let mut comm = Solo;
    let warm = ctx - 1;
    w.step_batch(&vec![1u32; warm], &mut s, &mut comm, false);
    let base = s.pos_of(0);
    assert!(s.max_ctx >= base + kmax, "cap must cover kmax tokens past the warmup");
    s.apply_op(&w, &StepOp::Checkpoint { slot: 0 }).unwrap();
    let mut first = Vec::new();
    for k in 1..=kmax {
        let o = w.step_batch(&vec![2u32; k], &mut s, &mut comm, true);
        assert_eq!(s.pos_of(0), base + k);
        first.push(pack_of(&o, 0).clone_logits());
        s.apply_op(&w, &StepOp::Rollback { slot: 0, pos: base as u32 }).unwrap();
        assert_eq!(s.pos_of(0), base);
    }
    for k in 1..=kmax {
        let o = w.step_batch(&vec![2u32; k], &mut s, &mut comm, true);
        assert_bits(&first[k - 1], pack_of(&o, 0));
        s.apply_op(&w, &StepOp::Rollback { slot: 0, pos: base as u32 }).unwrap();
    }
}

#[test]
fn feature_capture_on_is_logit_invariant() {
    let w = tiny(0, 1);
    let mut off = session(&w, 1);
    let mut on = session(&w, 1);
    // Tiny n_layer is 2, so id 2 is the post-output_norm capture.
    on.feat.enable(&[0, 2]);
    let toks = [1u32, 2, 3, 4, 5];
    let x = step(&w, &mut off, &mut Solo, 0, &toks, true);
    let y = step(&w, &mut on, &mut Solo, 0, &toks, true);
    assert_bits(pack_of(&x, 0), pack_of(&y, 0));
    assert!(off.feat.snapshot(0, 4).is_none());
    let snap = on.feat.snapshot(0, 4).expect("last token features");
    assert_eq!(snap.len(), 2);
    assert!(snap.iter().all(|v| v.len() == w.cfg.n_embd));
}

#[test]
fn feature_capture_rolls_back_with_seq() {
    let w = tiny(0, 1);
    let mut s = session(&w, 1);
    s.feat.enable(&[0, 2]);
    let mut comm = Solo;
    step(&w, &mut s, &mut comm, 0, &[1, 2, 3], true);
    assert_eq!(s.pos_of(0), 3);
    assert!(s.feat.snapshot(0, 2).is_some());
    assert!(s.feat.snapshot(0, 1).is_some());
    s.apply_op(&w, &StepOp::Rollback { slot: 0, pos: 1 }).unwrap();
    assert_eq!(s.pos_of(0), 1);
    assert!(s.feat.snapshot(0, 0).is_some());
    assert!(s.feat.snapshot(0, 1).is_none());
    s.apply_op(&w, &StepOp::Reset { slot: 0 }).unwrap();
    assert!(s.feat.snapshot(0, 0).is_none());
}

/// w24: one conversation of many turns (each a prompt chunk then a checkpoint, as the server
/// checkpoints every prompt end), with decode steps, a verify-style rollback inside the last
/// step, and the SWA ring (4 slots) wrapping in every turn. `keep` is `--ckpt-keep`. `extra`:
/// roll back to the oldest (true) or newest checkpoint (both exist capped or not), then more
/// turns.
fn many_turns(w: &Weights, keep: usize, extra: &[(bool, Vec<Vec<u32>>)]) -> Session {
    let mut s = Session::new(w, 256, Pool::new(1, None));
    s.threads_decode = 1;
    s.threads_batch = 1;
    s.ckpt_keep = keep;
    let mut comm = Solo;
    let turns: Vec<Vec<u32>> = (0..9u32).map(|t| (0..(3 + t % 5)).map(|i| (t * 7 + i * 3 + 1) % 31 + 1).collect()).collect();
    for (k, t) in turns.iter().enumerate() {
        step(w, &mut s, &mut comm, 0, t, true);
        s.apply_op(w, &StepOp::Checkpoint { slot: 0 }).unwrap();
        // Decode-sized steps after each prompt; every third turn a 4-token "verify" step keeps 2.
        step(w, &mut s, &mut comm, 0, &[(k as u32 * 5) % 29 + 2], true);
        if k % 3 == 2 {
            let p = s.pos_of(0);
            step(w, &mut s, &mut comm, 0, &[3, 1, 4, 1], false);
            s.apply_op(w, &StepOp::Rollback { slot: 0, pos: (p + 2) as u32 }).unwrap();
        }
    }
    // Later edits: roll back to a checkpoint, then more turns (more merges after a rollback).
    for (oldest, more) in extra {
        let ck = s.checkpoints_of(0);
        let target = if *oldest { ck[0] } else { ck[ck.len() - 1] };
        s.apply_op(w, &StepOp::Rollback { slot: 0, pos: target as u32 }).unwrap();
        for t in more {
            step(w, &mut s, &mut comm, 0, t, true);
            s.apply_op(w, &StepOp::Checkpoint { slot: 0 }).unwrap();
            step(w, &mut s, &mut comm, 0, &[7], true);
        }
    }
    s
}

#[test]
fn capped_checkpoints_roll_back_like_uncapped() {
    let w = tiny(0, 1);
    let extra: Vec<(bool, Vec<Vec<u32>>)> = vec![
        (false, vec![vec![9, 8, 7, 6, 5], vec![4, 4]]),
        (true, vec![vec![11, 12, 13], vec![2, 30, 1, 5, 6, 7], vec![8, 8, 9], vec![1, 2, 3, 4, 5, 6, 7, 8, 9]]),
    ];
    for keep in [1usize, 2, 3] {
        let capped = many_turns(&w, keep, &extra);
        let all = many_turns(&w, 0, &extra);
        let kept = capped.checkpoints_of(0);
        let every = all.checkpoints_of(0);
        assert_eq!(kept.len(), keep + 1, "keep {keep}: {kept:?}");
        assert!(every.len() > kept.len());
        assert_eq!(kept[0], every[0], "the oldest checkpoint stays");
        assert_eq!(&kept[1..], &every[every.len() - keep..], "the newest {keep} stay");
        assert!(capped.journal_entries(0) < all.journal_entries(0), "merging keeps one image per ring slot");
        // Both sessions stand at the same state before any rollback.
        assert_eq!(capped.state_fp(0), all.state_fp(0));
        for &c in &kept {
            let mut a = many_turns(&w, 0, &extra);
            let mut b = many_turns(&w, keep, &extra);
            a.apply_op(&w, &StepOp::Rollback { slot: 0, pos: c as u32 }).unwrap();
            b.apply_op(&w, &StepOp::Rollback { slot: 0, pos: c as u32 }).unwrap();
            assert_eq!(a.state_fp(0), b.state_fp(0), "keep {keep}: K/V, ring, conv after rollback to {c}");
            // Stored logits (none when the target is the start of the last step, whose rollback
            // log restores it instead, in both sessions alike).
            let bits = |t: Option<Vec<(f32, u32)>>| t.map(|t| t.iter().map(|x| (x.0.to_bits(), x.1)).collect::<Vec<_>>());
            assert_eq!(bits(a.tail(0)), bits(b.tail(0)), "stored logits at {c}");
            let oa = step(&w, &mut a, &mut Solo, 0, &[17, 3], true);
            let ob = step(&w, &mut b, &mut Solo, 0, &[17, 3], true);
            assert_bits(pack_of(&oa, 0), pack_of(&ob, 0));
            // And both equal a run that fed exactly those tokens.
            let toks = a.tokens_of(0);
            let mut fresh = session(&w, 1);
            let of = step(&w, &mut fresh, &mut Solo, 0, &toks, true);
            assert_bits(pack_of(&of, 0), pack_of(&ob, 0));
        }
    }
}

#[test]
fn budget_evicts_lru_idle_slots_and_counts_growth() {
    let w = tiny(0, 1);
    let fresh = || {
        let mut s = Session::new(&w, 512, Pool::new(1, None));
        s.threads_decode = 1;
        s.threads_batch = 1;
        s.free_slot(0);
        s.feat.enable(&[0, 2]);
        s
    };
    // One turn: admit, prefill what is not cached, checkpoint, six decode steps, idle.
    let convo = |s: &mut Session, p: &[u32]| -> u32 {
        let a = s.admit(&w, p).unwrap();
        step(&w, s, &mut Solo, a.slot, &p[a.reuse..], true);
        s.apply_op(&w, &StepOp::Checkpoint { slot: a.slot }).unwrap();
        for t in 0..6u32 {
            step(&w, s, &mut Solo, a.slot, &[(t * 3 + p[0]) % 30 + 1], true);
        }
        s.mark_idle(a.slot);
        a.slot
    };
    let prompts: Vec<Vec<u32>> = (0..5u32).map(|k| (0..12u32).map(|i| (k * 11 + i * 5) % 31 + 1).collect()).collect();

    // A budget one byte short of a third conversation's estimate: it reuses the least
    // recently used idle slot (a reset keeps the slot's allocations) and leaves the other.
    let mut s = fresh();
    let one = convo(&mut s, &prompts[0]);
    let two = convo(&mut s, &prompts[1]);
    s.kv_budget_bytes = Some(s.counted_bytes() + s.need_bytes(prompts[2].len(), true) - 1);
    let a3 = s.admit(&w, &prompts[2]).unwrap();
    assert_eq!(a3.ops, vec![StepOp::Reset { slot: one }], "the least recently used slot goes first");
    assert_eq!(s.tokens_of(two).len(), 18, "the newer idle slot keeps its cache");
    step(&w, &mut s, &mut Solo, a3.slot, &prompts[2], true);
    s.mark_idle(a3.slot);
    // Nothing live and almost no budget: reuse the LRU slot, free every other idle one.
    s.kv_budget_bytes = Some(1);
    let a4 = s.admit(&w, &[29, 28, 27]).unwrap();
    assert_eq!(a4.ops, vec![StepOp::Reset { slot: two }, StepOp::Free { slot: a3.slot }]);

    // Growth of a live slot past the budget frees idle slots, least recent first, at the next
    // step boundary; a new request then waits while the live one alone is over the budget.
    let mut s = fresh();
    let x = convo(&mut s, &prompts[0]);
    let y = convo(&mut s, &prompts[1]);
    let z = convo(&mut s, &prompts[2]);
    s.kv_budget_bytes = Some(s.counted_bytes() * 4);
    let mut follow = prompts[1].clone();
    follow.extend(s.tokens_of(y)[12..].iter());
    follow.extend([5u32, 6]);
    let f = s.admit(&w, &follow).unwrap();
    assert_eq!((f.slot, f.reuse, f.ops.len()), (y, prompts[1].len() + 6, 0), "a follow-up reuses its whole slot");
    s.kv_budget_bytes = Some(s.counted_bytes());
    for t in 0..300u32 {
        step(&w, &mut s, &mut Solo, y, &[t % 30 + 1], true);
    }
    assert!(s.counted_bytes() > s.kv_budget_bytes.unwrap());
    assert_eq!(s.evict_for_budget(), vec![StepOp::Free { slot: x }, StepOp::Free { slot: z }]);
    assert!(s.evict_for_budget().is_empty(), "nothing idle is left to free");
    assert!(s.admit(&w, &prompts[3]).is_none(), "waits while the live slot alone is over the budget");
    s.mark_idle(y);
    let a5 = s.admit(&w, &prompts[3]).unwrap();
    assert_eq!(a5.ops, vec![StepOp::Reset { slot: y }], "runs once nothing else is live");
}

/// Net bytes requested from the allocator by one thread while counting is on for it (w24
/// accounting test). Other threads, and other tests running in parallel, are not counted.
mod alloc_count {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    pub struct Counting;

    thread_local! {
        static ON: Cell<bool> = const { Cell::new(false) };
        static NET: Cell<isize> = const { Cell::new(0) };
    }

    fn bump(d: isize) {
        let _ = ON.try_with(|on| {
            if on.get() {
                let _ = NET.try_with(|n| n.set(n.get() + d));
            }
        });
    }

    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, l: Layout) -> *mut u8 {
            let p = System.alloc(l);
            if !p.is_null() {
                bump(l.size() as isize);
            }
            p
        }
        unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
            let p = System.alloc_zeroed(l);
            if !p.is_null() {
                bump(l.size() as isize);
            }
            p
        }
        unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
            System.dealloc(p, l);
            bump(-(l.size() as isize));
        }
        unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
            let q = System.realloc(p, l, new);
            if !q.is_null() {
                bump(new as isize - l.size() as isize);
            }
            q
        }
    }

    pub fn start() {
        NET.with(|n| n.set(0));
        ON.with(|o| o.set(true));
    }

    pub fn stop() -> isize {
        ON.with(|o| o.set(false));
        NET.with(|n| n.get())
    }
}

#[global_allocator]
static COUNTING: alloc_count::Counting = alloc_count::Counting;

#[test]
fn counted_bytes_match_allocations() {
    let w = tiny(0, 1);
    let mut s = Session::new(&w, 512, Pool::new(1, None));
    s.threads_decode = 1;
    s.threads_batch = 1;
    s.free_slot(0);
    s.feat.enable(&[0, 2]);
    s.ckpt_keep = 2;
    let prompt = |k: u32, n: u32| -> Vec<u32> { (0..n).map(|i| (k * 13 + i * 7) % 31 + 1).collect() };
    // Warm the engine scratch with the widest step this test makes, then free the slot: the
    // scratch is engine memory, not slot memory.
    let warm = s.admit(&w, &prompt(9, 40)).unwrap();
    step(&w, &mut s, &mut Solo, warm.slot, &prompt(9, 40), true);
    step(&w, &mut s, &mut Solo, warm.slot, &[3], true);
    s.apply_op(&w, &StepOp::Free { slot: warm.slot }).unwrap();
    let base = s.counted_bytes() as isize;
    assert!(base < 2048, "only the slot table is left: {base}");
    alloc_count::start();
    for k in 0..3u32 {
        let p = prompt(k, 24 + 8 * k);
        let a = s.admit(&w, &p).unwrap();
        for ch in p.chunks(16) {
            step(&w, &mut s, &mut Solo, a.slot, ch, true);
        }
        for turn in 0..5u32 {
            s.apply_op(&w, &StepOp::Checkpoint { slot: a.slot }).unwrap();
            for t in 0..(3 + turn) {
                step(&w, &mut s, &mut Solo, a.slot, &[(t + turn + k) % 30 + 1], true);
            }
            let pos = s.pos_of(a.slot);
            step(&w, &mut s, &mut Solo, a.slot, &[4, 5, 6, 7], false);
            s.apply_op(&w, &StepOp::Rollback { slot: a.slot, pos: (pos + 2) as u32 }).unwrap();
        }
        // Features the way the drafter leaves them: consumed up to the anchor, then pruned.
        let _ = s.feat.take_dirty(a.slot);
        s.prune_features(a.slot);
        s.mark_idle(a.slot);
    }
    let counted = s.counted_bytes() as isize - base;
    let net = alloc_count::stop();
    let m = s.mem();
    // The full-attention cache is reserved at the context length and counted up to the highest
    // position written (the rest of a large reservation is never touched, so not resident).
    // Add the untouched part to compare with what the allocator handed out.
    let (_, kvl) = w.heads_local();
    let full_row = kvl * w.cfg.head_dim * 2 * 2 * w.cfg.swa.iter().filter(|&&r| !r).count();
    let reserved = (3 * 512 * full_row) as isize - m.kv as isize;
    // Left out of the count: the slot table and the stores' per-slot vectors (a few hundred
    // bytes); B-tree nodes are estimated. Everything else is counted from capacities.
    let err = (counted + reserved - net).abs() as f64 / net as f64;
    eprintln!("w24 accounting: counted {counted} + untouched reservation {reserved} vs allocated {net} ({:.2}%), {m:?}", err * 100.0);
    assert!(err < 0.01, "counted {counted} + untouched {reserved} vs allocated {net} ({:.2}%), {m:?}", err * 100.0);
}

/// w26 fork source: a conversation whose shared block (11 tokens, past the 4-slot SWA ring) is
/// prefilled in two chunks and checkpointed at its end, as the server does, then a task, decode
/// steps, a verify-style step rolled back inside it, and more turns (checkpoint cap 2: merges).
fn fork_source(w: &Weights, comm: &mut dyn Comm) -> (Session, Vec<u32>) {
    let sys: Vec<u32> = (0..11u32).map(|i| (i * 5 + 3) % 31 + 1).collect();
    let mut s = session(w, 2);
    s.ckpt_keep = 2;
    step(w, &mut s, comm, 0, &sys[..7], false);
    step(w, &mut s, comm, 0, &sys[7..], false);
    s.apply_op(w, &StepOp::Checkpoint { slot: 0 }).unwrap();
    for (k, turn) in [vec![9u32, 8, 7, 6, 5], vec![4, 4, 2], vec![30, 1, 12, 13, 14, 15, 16], vec![2, 3]].iter().enumerate() {
        step(w, &mut s, comm, 0, turn, true);
        s.apply_op(w, &StepOp::Checkpoint { slot: 0 }).unwrap();
        for t in 0..3u32 {
            step(w, &mut s, comm, 0, &[(t + k as u32 * 7) % 29 + 2], true);
        }
        let p = s.pos_of(0);
        step(w, &mut s, comm, 0, &[3, 1, 4, 1], false);
        s.apply_op(w, &StepOp::Rollback { slot: 0, pos: (p + 2) as u32 }).unwrap();
    }
    (s, sys)
}

/// A session that fed exactly `toks` (in steps of `chunk`, then logits for the last one).
fn fed(w: &Weights, comm: &mut dyn Comm, toks: &[u32], chunk: usize) -> (Session, Option<StepOut>) {
    let mut s = session(w, 2);
    let mut last = None;
    for (i, ch) in toks.chunks(chunk).enumerate() {
        let fin = (i + 1) * chunk >= toks.len();
        last = Some(step(w, &mut s, comm, 0, ch, fin));
    }
    (s, last)
}

/// w26: a slot forked from another slot's checkpoint is a fresh prefill of those tokens: same
/// tokens, K/V, rings and conv state (`state_fp`), and continued with a suffix the same logits
/// and state as a fresh prefill of prefix + suffix, bit for bit. The source is unchanged. At
/// the oldest (shared block), a middle and the newest checkpoint of a source that wrapped its
/// ring past each and merged journals under the cap; a fork whose suffix shares a mixed step
/// with the source's own decode token; a fork of a fork; rollbacks on the fork (to its own
/// checkpoint and inside its last step).
fn fork_body(w: &Weights, comm: &mut dyn Comm) {
    let (src0, sys) = fork_source(w, comm);
    let ck = src0.checkpoints_of(0);
    assert_eq!(ck.len(), 3, "oldest + 2 newest: {ck:?}");
    assert_eq!(ck[0], sys.len(), "the shared block's checkpoint is the oldest and stays");
    let src_fp = src0.state_fp(0);
    let src_toks = src0.tokens_of(0);
    let suffix = [17u32, 3, 9, 30, 2, 8];
    let bits = |t: Option<Vec<(f32, u32)>>| t.map(|t| t.iter().map(|x| (x.0.to_bits(), x.1)).collect::<Vec<_>>());
    for &c in &ck {
        let (mut s, _) = fork_source(w, comm);
        s.apply_op(w, &StepOp::Fork { slot: 1, src: 0, pos: c as u32 }).unwrap();
        assert_eq!(s.state_fp(0), src_fp, "fork at {c} changed the source");
        let (prefix, _) = fed(w, comm, &src_toks[..c], 5);
        assert_eq!(s.state_fp(1), prefix.state_fp(0), "fork at {c}: tokens, K/V, rings, conv");
        assert_eq!(s.checkpoints_of(1), vec![c]);
        // Stored logits: none at the block end (its chunk asked for none), a prompt end's
        // otherwise (what a fresh prefill that ends there holds).
        if c == ck[0] {
            assert!(s.tail(1).is_none());
        } else {
            assert_eq!(bits(s.tail(1)), bits(prefix.tail(0)), "fork at {c}: stored logits");
            assert!(s.tail(1).is_some());
        }
        // The suffix on the fork beside the source's next decode token, in one mixed step.
        let t0 = 21u32;
        let out = w.step_mixed(
            &[
                BatchEntry { slot: 0, tokens: vec![t0], want_logits: true, verify: false },
                BatchEntry { slot: 1, tokens: suffix.to_vec(), want_logits: true, verify: false },
            ],
            &mut s,
            comm,
        );
        let mut whole = src_toks[..c].to_vec();
        whole.extend_from_slice(&suffix);
        let (fresh, last) = fed(w, comm, &whole, 4);
        let last = last.unwrap();
        assert_bits(pack_of(&out, 1), pack_of(&last, 0));
        assert_eq!(s.state_fp(1), fresh.state_fp(0), "fork at {c} + suffix");
        let (mut solo, _) = fork_source(w, comm);
        let alone = step(w, &mut solo, comm, 0, &[t0], true);
        assert_bits(pack_of(&out, 0), pack_of(&alone, 0));
        assert_eq!(s.state_fp(0), solo.state_fp(0), "the source's own step");

        // Rollback inside the fork's last step, then to the fork's own checkpoint.
        s.apply_op(w, &StepOp::Rollback { slot: 1, pos: (c + 2) as u32 }).unwrap();
        assert_eq!(s.state_fp(1), fed(w, comm, &whole[..c + 2], 3).0.state_fp(0), "fork at {c}: rollback inside the step");
        s.apply_op(w, &StepOp::Rollback { slot: 1, pos: c as u32 }).unwrap();
        assert_eq!(s.state_fp(1), prefix.state_fp(0), "fork at {c}: rollback to the fork point");
        let other = [5u32, 6, 7, 8, 9];
        let got = step(w, &mut s, comm, 1, &other, true);
        let mut w2 = src_toks[..c].to_vec();
        w2.extend_from_slice(&other);
        let (fresh2, last2) = fed(w, comm, &w2, 64);
        assert_bits(pack_of(&got, 1), pack_of(last2.as_ref().unwrap(), 0));
        assert_eq!(s.state_fp(1), fresh2.state_fp(0));

        // A fork of the fork, at the fork's checkpoint (the first fork has moved on).
        s.apply_op(w, &StepOp::Fork { slot: 2, src: 1, pos: c as u32 }).unwrap();
        let got = step(w, &mut s, comm, 2, &suffix, true);
        assert_bits(pack_of(&got, 2), pack_of(&last, 0));
        assert_eq!(s.state_fp(2), fresh.state_fp(0));
    }
    // A fork needs a checkpoint at the position, a different slot and an occupied source.
    let (mut s, _) = fork_source(w, comm);
    assert!(s.apply_op(w, &StepOp::Fork { slot: 1, src: 0, pos: (ck[0] + 1) as u32 }).is_err());
    assert!(s.apply_op(w, &StepOp::Fork { slot: 0, src: 0, pos: ck[0] as u32 }).is_err());
    assert!(s.apply_op(w, &StepOp::Fork { slot: 1, src: 5, pos: ck[0] as u32 }).is_err());
}

#[test]
fn fork_matches_fresh_prefill() {
    fork_body(&tiny(0, 1), &mut Solo);
    fork_body(&tiny16(0, 1), &mut Solo);
}

/// The same on two ThreadComm ranks (each rank's shard of K/V, rings and conv state).
#[test]
fn fork_matches_fresh_prefill_two_ranks() {
    let comms = ThreadComm::group(2);
    std::thread::scope(|scope| {
        for (rank, mut comm) in comms.into_iter().enumerate() {
            scope.spawn(move || fork_body(&tiny(rank, 2), &mut comm));
        }
    });
}

#[test]
fn fork_op_wire_roundtrip() {
    let desc = StepDesc { ops: vec![StepOp::Fork { slot: 3, src: 7, pos: 12_345 }, StepOp::Free { slot: 1 }, StepOp::Fork { slot: 0, src: 255, pos: (1 << 24) - 1 }], entries: Vec::new() };
    let mut back = StepDesc::unpack_head(&desc.pack_head().unwrap()).unwrap();
    back.fill_tokens(&desc.flat_tokens()).unwrap();
    assert_eq!(back.ops, desc.ops);
    for bad in [StepOp::Fork { slot: 0, src: 256, pos: 1 }, StepOp::Fork { slot: 0, src: 1, pos: 1 << 24 }] {
        assert!(StepDesc { ops: vec![bad], entries: Vec::new() }.pack_head().is_err());
    }
}

/// One server-like turn on a fresh or admitted slot: what is not cached, in chunks of 6 that
/// stop at the shared block's end (checkpointed there, as the server does), then a prompt
/// checkpoint and `gen` decode steps. Returns the prompt's last logits.
fn share_turn(w: &Weights, s: &mut Session, slot: u32, prompt: &[u32], from: usize, block: usize, gen: u32) -> SeqLogits {
    let mut fed = from;
    let mut last = None;
    while fed < prompt.len() {
        let mut n = 6.min(prompt.len() - fed);
        if block > fed && block < fed + n {
            n = block - fed;
        }
        let fin = fed + n == prompt.len();
        last = Some(step(w, s, &mut Solo, slot, &prompt[fed..fed + n], fin));
        fed += n;
        if fed == block {
            s.apply_op(w, &StepOp::Checkpoint { slot }).unwrap();
        }
    }
    s.apply_op(w, &StepOp::Checkpoint { slot }).unwrap();
    for t in 0..gen {
        step(w, s, &mut Solo, slot, &[(t * 3 + prompt[prompt.len() - 1]) % 30 + 1], true);
    }
    pack_of(last.as_ref().unwrap(), slot).clone_logits()
}

/// w26 admission: a second conversation that shares the first one's system block forks it
/// (the first keeps its whole cache) and its logits equal a fresh prefill; the first one's
/// follow-up that drops its reply still rolls back its own slot (main's choice); a running
/// source is forked; with `--prefix-share off`, or below `share_min`, admission is main's.
#[test]
fn prefix_share_admission() {
    let w = tiny(0, 1);
    let sys: Vec<u32> = (0..11u32).map(|i| (i * 5 + 3) % 31 + 1).collect();
    let with = |tail: &[u32]| -> Vec<u32> { sys.iter().chain(tail).copied().collect() };
    let (pa, pb, pd) = (with(&[9, 8, 7, 6, 5]), with(&[4, 4, 2]), with(&[30, 1, 12]));
    let fresh_logits = |p: &[u32]| fed(&w, &mut Solo, p, 64).1.map(|o| pack_of(&o, 0).clone_logits()).unwrap();
    let new_session = |share: bool, min: usize| {
        let mut s = session(&w, 1);
        s.free_slot(0);
        s.prefix_share = share;
        s.share_min = min;
        s
    };

    let mut s = new_session(true, 8);
    let a = s.admit(&w, &pa).unwrap();
    assert_eq!((a.reuse, a.kind), (0, super::Reuse::Fresh));
    share_turn(&w, &mut s, a.slot, &pa, 0, sys.len(), 4);
    s.mark_idle(a.slot);
    let a_toks = s.tokens_of(a.slot);
    assert_eq!(s.checkpoints_of(a.slot), vec![sys.len(), pa.len()]);
    let b = s.admit(&w, &pb).unwrap();
    assert_eq!(b.kind, super::Reuse::Fork { src: a.slot, live: false });
    assert_eq!(b.reuse, sys.len());
    assert_eq!(b.ops, vec![StepOp::Fork { slot: b.slot, src: a.slot, pos: sys.len() as u32 }]);
    assert_eq!(s.tokens_of(a.slot), a_toks, "the source keeps its whole cache");
    let got = share_turn(&w, &mut s, b.slot, &pb, b.reuse, sys.len(), 2);
    assert_bits(&got, &fresh_logits(&pb));
    s.mark_idle(b.slot);
    // A's next turn without its reply: rollback to A's newest checkpoint, as on main.
    let mut follow = pa.clone();
    follow.extend([5u32, 5]);
    let f = s.admit(&w, &follow).unwrap();
    assert_eq!((f.slot, f.reuse, f.kind), (a.slot, pa.len(), super::Reuse::Rollback));
    let got = share_turn(&w, &mut s, f.slot, &follow, f.reuse, sys.len(), 0);
    assert_bits(&got, &fresh_logits(&follow));
    // A is live now: a third conversation forks a source; the lowest slot at equal reuse.
    let d = s.admit(&w, &pd).unwrap();
    assert_eq!(d.kind, super::Reuse::Fork { src: a.slot, live: true });
    let got = share_turn(&w, &mut s, d.slot, &pd, d.reuse, sys.len(), 0);
    assert_bits(&got, &fresh_logits(&pd));
    // A prompt that is exactly the block: the block's checkpoint has no stored logits, so it
    // is not a candidate (a fresh slot serves it, no failing exact hit).
    let e = s.admit(&w, &sys).unwrap();
    assert_eq!(e.kind, super::Reuse::Fresh);

    // --prefix-share off: main's admission (rollback of the idle slot; nothing from a live one).
    let mut off = new_session(false, 8);
    let a = off.admit(&w, &pa).unwrap();
    share_turn(&w, &mut off, a.slot, &pa, 0, sys.len(), 4);
    off.mark_idle(a.slot);
    let b = off.admit(&w, &pb).unwrap();
    assert_eq!((b.slot, b.reuse, b.kind), (a.slot, sys.len(), super::Reuse::Rollback));
    let got = share_turn(&w, &mut off, b.slot, &pb, b.reuse, sys.len(), 0);
    assert_bits(&got, &fresh_logits(&pb));
    let d = off.admit(&w, &pd).unwrap();
    assert_eq!((d.reuse, d.kind), (0, super::Reuse::Fresh), "a live slot is not reused with sharing off");
    // Below share_min: no fork (an idle source rolls back).
    let mut small = new_session(true, 12);
    let a = small.admit(&w, &pa).unwrap();
    share_turn(&w, &mut small, a.slot, &pa, 0, sys.len(), 4);
    small.mark_idle(a.slot);
    assert_eq!(small.admit(&w, &pb).unwrap().kind, super::Reuse::Rollback);
}

/// w26: the budget counts a forked slot like any other. A fork that does not fit frees least
/// recently used idle slots (never its source; the copy comes first in the op list); when even
/// that is not enough an idle source is rolled back instead and a running one makes the
/// request wait. After every admission the counted bytes stay within the budget, and the
/// fork's counted bytes match what the allocator handed out.
#[test]
fn fork_counts_in_the_budget() {
    let w = tiny(0, 1);
    let sys: Vec<u32> = (0..11u32).map(|i| (i * 5 + 3) % 31 + 1).collect();
    let fresh = || {
        let mut s = Session::new(&w, 512, Pool::new(1, None));
        s.threads_decode = 1;
        s.threads_batch = 1;
        s.free_slot(0);
        s.feat.enable(&[0, 2]);
        s.share_min = 8;
        s
    };
    let convo = |s: &mut Session, p: &[u32]| -> u32 {
        let a = s.admit(&w, p).unwrap();
        share_turn(&w, s, a.slot, p, a.reuse, sys.len(), 6);
        let _ = s.feat.take_dirty(a.slot);
        s.prune_features(a.slot);
        s.mark_idle(a.slot);
        a.slot
    };
    let shared = |k: u32| -> Vec<u32> { sys.iter().copied().chain((0..9u32).map(|i| (k * 7 + i * 3) % 31 + 1)).collect() };
    let other = |k: u32| -> Vec<u32> { (0..20u32).map(|i| (k * 11 + i * 5) % 29 + 2).collect() };

    // Allocator count of one fork (w24 method: the untouched part of the full K/V reservation
    // is added to the count before comparing).
    let mut s = fresh();
    let src = convo(&mut s, &shared(0));
    let (_, kvl) = w.heads_local();
    let full_row = kvl * w.cfg.head_dim * 2 * 2 * w.cfg.swa.iter().filter(|&&r| !r).count();
    let before = s.counted_bytes() as isize;
    alloc_count::start();
    s.apply_op(&w, &StepOp::Fork { slot: 1, src, pos: sys.len() as u32 }).unwrap();
    let net = alloc_count::stop();
    let counted = s.counted_bytes() as isize - before;
    let reserved = (512 * full_row) as isize - s.slot_mem(1).kv as isize;
    let err = (counted + reserved - net).abs() as f64 / net as f64;
    assert!(err < 0.01, "fork counted {counted} + untouched {reserved} vs allocated {net} ({:.2}%)", err * 100.0);
    assert_eq!(s.slot_mem(1).total(), s.last_fork.1);
    assert!(s.fork_bytes(src, sys.len()) >= s.slot_mem(1).total(), "the admission estimate covers the copy: {} < {}", s.fork_bytes(src, sys.len()), s.slot_mem(1).total());

    // A budget the fork does not fit beside every idle slot: the least recently used one that
    // is not the source goes, after the copy.
    let mut s = fresh();
    let src = convo(&mut s, &shared(0));
    let x = convo(&mut s, &other(1));
    let y = convo(&mut s, &other(2));
    s.mark_idle(src); // the source is now the most recently used
    let p = shared(3);
    let need = s.fork_bytes(src, sys.len()) + s.need_bytes(p.len() - sys.len(), false);
    s.kv_budget_bytes = Some(s.counted_bytes() + need - 1);
    let a = s.admit(&w, &p).unwrap();
    assert_eq!(a.kind, super::Reuse::Fork { src, live: false });
    assert_eq!(a.ops, vec![StepOp::Fork { slot: a.slot, src, pos: sys.len() as u32 }, StepOp::Free { slot: x }]);
    assert!(s.counted_bytes() <= s.kv_budget_bytes.unwrap(), "{} > {:?}", s.counted_bytes(), s.kv_budget_bytes);
    assert_eq!(s.tokens_of(y).len(), 26, "the newer idle slot keeps its cache");
    share_turn(&w, &mut s, a.slot, &p, a.reuse, sys.len(), 0);
    s.mark_idle(a.slot);
    // The slot cap counts forks too: at max_seqs a fork frees an idle slot first.
    s.max_seqs = s.stats().1;
    s.kv_budget_bytes = None;
    let b = s.admit(&w, &shared(4)).unwrap();
    assert!(matches!(b.kind, super::Reuse::Fork { .. }) && b.ops.len() == 2 && matches!(b.ops[1], StepOp::Free { .. }), "{:?}", b.ops);
    assert!(s.stats().0 + s.stats().1 <= s.max_seqs);

    // Nothing fits but the source itself: an idle source rolls back instead (a request alone
    // always runs), a running source makes the request wait.
    let mut s = fresh();
    let src = convo(&mut s, &shared(0));
    s.kv_budget_bytes = Some(1);
    let r = s.admit(&w, &shared(5)).unwrap();
    assert_eq!((r.slot, r.reuse, r.kind), (src, sys.len(), super::Reuse::Rollback));
    assert!(s.admit(&w, &shared(6)).is_none(), "the source is running and the copy does not fit");
}

/// One prefill chunk the way the server runs it: `execute_step` (no spec op), which arms the
/// lean rollback log for a multi-token non-verify entry (w27).
fn chunk(w: &Weights, s: &mut Session, comm: &mut dyn Comm, slot: u32, toks: &[u32], want: bool) -> StepOut {
    let mut entries = [BatchEntry { slot, tokens: toks.to_vec(), want_logits: want, verify: false }];
    super::execute_step(w, s, comm, None, &mut entries, &[], None).unwrap().0
}

/// w27 rollback targets after a prefill chunk. Every producer of `StepOp::Rollback`:
/// - rank-0 admission (`Session::admit`, including the w26 fork fallback that rolls an idle
///   source back instead): a checkpoint. Checkpoints sit at step boundaries, so after a chunk
///   that is the chunk's start (`rollback_within` to the step start) or an older checkpoint
///   (journals, not the step log); a checkpoint at the chunk's end is a no-op;
/// - the server's exact hit without stored logits (`sched_loop`: refeed the prompt's last
///   token): the chunk's last position, e.g. a prompt equal to what a cancelled prefill fed
///   (a cancel itself emits no op);
/// - speculative verify (`spec.rs`: the accepted prefix, or the step start for the solo-bonus
///   redo): inside a verify step, which keeps the full log (`arm_lean_logs` skips verify
///   entries);
/// - `main.rs` (t(k) bench, the node command protocol) and the unit tests feed through
///   `step_mixed` / `step_batch`, which keep the full log.
/// Each target after a lean chunk gives the state (and next logits) of a session that fed
/// exactly the kept tokens, as the full log does; a target inside the chunk that no producer
/// makes is refused before anything changes. The lean log holds conv0, the conv inputs of
/// `n_conv - 1` tokens and the SWA images, far less than the full log.
fn lean_log_body(w: &Weights, comm: &mut dyn Comm) {
    let toks: Vec<u32> = (0..30u32).map(|i| (i * 7 + 2) % 31 + 1).collect();
    let probe = [5u32, 9];
    // [0, 3), checkpoint, [3, 8), checkpoint, then the lean chunk [8, 20).
    let build = |lean: bool, comm: &mut dyn Comm| {
        let mut s = session(w, 2);
        s.lean_step_log = lean;
        chunk(w, &mut s, comm, 0, &toks[..3], false);
        s.apply_op(w, &StepOp::Checkpoint { slot: 0 }).unwrap();
        chunk(w, &mut s, comm, 0, &toks[3..8], false);
        s.apply_op(w, &StepOp::Checkpoint { slot: 0 }).unwrap();
        chunk(w, &mut s, comm, 0, &toks[8..20], false);
        s
    };
    let fresh = |n: usize, comm: &mut dyn Comm| {
        let mut s = session(w, 2);
        s.lean_step_log = false;
        for ch in toks[..n].chunks(5) {
            step(w, &mut s, comm, 0, ch, false);
        }
        let fp = s.state_fp(0);
        let out = step(w, &mut s, comm, 0, &probe, true);
        (fp, pack_of(&out, 0).clone_logits())
    };
    let lean = build(true, comm);
    let full = build(false, comm);
    assert_eq!(lean.state_fp(0), full.state_fp(0), "the log does not change the forward");
    let (ml, mf) = (lean.slot_mem(0).step, full.slot_mem(0).step);
    assert!(ml * 2 < mf, "lean log {ml} bytes vs full {mf}");
    // Reachable targets, alone and in sequence (last position, then the start).
    for seq in [vec![20usize], vec![19], vec![8], vec![3], vec![19, 8], vec![19, 3], vec![8, 3]] {
        for lean_on in [true, false] {
            let mut s = build(lean_on, comm);
            for &t in &seq {
                s.apply_op(w, &StepOp::Rollback { slot: 0, pos: t as u32 }).unwrap_or_else(|e| panic!("lean {lean_on} {seq:?}: {e:#}"));
            }
            let t = *seq.last().unwrap();
            let (fp, logits) = fresh(t, comm);
            assert_eq!(s.state_fp(0), fp, "lean {lean_on}: rollback {seq:?}");
            let out = step(w, &mut s, comm, 0, &probe, true);
            assert_bits(pack_of(&out, 0), &logits);
        }
    }
    // Inside the chunk, where nothing rolls a prefill chunk back to: the full log can, the
    // lean log refuses and leaves the sequence as it was.
    for t in [9usize, 12, 16, 18] {
        let mut s = build(true, comm);
        let before = s.state_fp(0);
        assert!(s.apply_op(w, &StepOp::Rollback { slot: 0, pos: t as u32 }).is_err(), "lean log rolled back to {t}");
        assert_eq!(s.state_fp(0), before);
        assert_eq!(s.pos_of(0), 20);
        let mut f = build(false, comm);
        f.apply_op(w, &StepOp::Rollback { slot: 0, pos: t as u32 }).unwrap();
        assert_eq!(f.state_fp(0), fresh(t, comm).0);
    }
    // A verify entry in the same step keeps the full log (a rejected draft rolls back anywhere).
    let mut s = build(true, comm);
    s.alloc_slot(w);
    chunk(w, &mut s, comm, 1, &toks[..6], false);
    let mut entries = [
        BatchEntry { slot: 0, tokens: toks[20..26].to_vec(), want_logits: false, verify: false },
        BatchEntry { slot: 1, tokens: toks[6..11].to_vec(), want_logits: false, verify: true },
    ];
    super::execute_step(w, &mut s, comm, None, &mut entries, &[], None).unwrap();
    s.apply_op(w, &StepOp::Rollback { slot: 1, pos: 8 }).unwrap();
    let mut r = session(w, 2);
    step(w, &mut r, comm, 0, &toks[..8], false);
    assert_eq!(s.state_fp(1), r.state_fp(0), "verify rollback inside its step");
    assert!(s.apply_op(w, &StepOp::Rollback { slot: 0, pos: 23 }).is_err(), "the prefill entry of that step is lean");
}

#[test]
fn lean_prefill_log_rolls_back_to_every_reachable_target() {
    lean_log_body(&tiny(0, 1), &mut Solo);
    lean_log_body(&tiny16(0, 1), &mut Solo);
}

#[test]
fn lean_prefill_log_rolls_back_to_every_reachable_target_two_ranks() {
    let comms = ThreadComm::group(2);
    std::thread::scope(|scope| {
        for (rank, mut comm) in comms.into_iter().enumerate() {
            scope.spawn(move || lean_log_body(&tiny(rank, 2), &mut comm));
        }
    });
}

/// w27: the lean log is counted from what it allocates (the w24 counting allocator), and the
/// admission estimate covers a lean chunk.
#[test]
fn lean_log_counted_bytes_match_allocations() {
    let w = tiny(0, 1);
    let mut s = Session::new(&w, 512, Pool::new(1, None));
    s.threads_decode = 1;
    s.threads_batch = 1;
    s.free_slot(0);
    s.feat.enable(&[0, 2]);
    let prompt: Vec<u32> = (0..64u32).map(|i| (i * 11 + 3) % 31 + 1).collect();
    let warm = s.admit(&w, &prompt).unwrap();
    for ch in prompt.chunks(32) {
        chunk(&w, &mut s, &mut Solo, warm.slot, ch, true);
    }
    s.apply_op(&w, &StepOp::Free { slot: warm.slot }).unwrap();
    let base = s.counted_bytes() as isize;
    alloc_count::start();
    let a = s.admit(&w, &prompt).unwrap();
    let mut peak_step = 0;
    for ch in prompt.chunks(32) {
        chunk(&w, &mut s, &mut Solo, a.slot, ch, ch.len() < 32);
        peak_step = peak_step.max(s.slot_mem(a.slot).step);
    }
    s.apply_op(&w, &StepOp::Checkpoint { slot: a.slot }).unwrap();
    s.apply_op(&w, &StepOp::Rollback { slot: a.slot, pos: (prompt.len() - 1) as u32 }).unwrap();
    let counted = s.counted_bytes() as isize - base;
    let net = alloc_count::stop();
    let m = s.mem();
    let (_, kvl) = w.heads_local();
    let full_row = kvl * w.cfg.head_dim * 2 * 2 * w.cfg.swa.iter().filter(|&&r| !r).count();
    let reserved = (512 * full_row) as isize - m.kv as isize;
    let err = (counted + reserved - net).abs() as f64 / net as f64;
    eprintln!("w27 lean accounting: counted {counted} + untouched {reserved} vs allocated {net} ({:.2}%), {m:?}", err * 100.0);
    assert!(err < 0.01, "counted {counted} + untouched {reserved} vs allocated {net} ({:.2}%), {m:?}", err * 100.0);
    // A 32-token lean chunk: conv0 + 3 tokens of conv inputs + 32 tokens of SWA images, inside
    // what admission reserves for a new request's step.
    let est = s.need_bytes(32, false);
    assert!(peak_step > 0 && peak_step <= est, "lean step {peak_step} vs admission estimate {est}");
    s.lean_step_log = false;
    assert!(s.need_bytes(32, false) > est, "the full log's estimate is larger");
}

/// w27: a slot forked at another slot's current end (a prefill that just stopped its chunk
/// where the new prompt leaves it; no checkpoint there) is a fresh prefill of those tokens:
/// tokens, K/V, rings and conv state, then the same logits and state with a suffix (in one
/// mixed step beside the source's next chunk), a rollback to the fork point, and a fork of the
/// fork. The source, its checkpoints and its next chunk are unchanged.
fn live_fork_body(w: &Weights, comm: &mut dyn Comm) {
    let toks: Vec<u32> = (0..40u32).map(|i| (i * 5 + 3) % 31 + 1).collect();
    // The source: an 11-token block (checkpointed), a turn, decode, then its next prompt being
    // prefilled in lean chunks; it stops at P = 31 (inside that prompt, past the 4-slot ring).
    let source = |comm: &mut dyn Comm| {
        let mut s = session(w, 2);
        chunk(w, &mut s, comm, 0, &toks[..11], false);
        s.apply_op(w, &StepOp::Checkpoint { slot: 0 }).unwrap();
        chunk(w, &mut s, comm, 0, &toks[11..18], true);
        s.apply_op(w, &StepOp::Checkpoint { slot: 0 }).unwrap();
        for t in &toks[18..21] {
            chunk(w, &mut s, comm, 0, &[*t], true);
        }
        chunk(w, &mut s, comm, 0, &toks[21..26], false);
        chunk(w, &mut s, comm, 0, &toks[26..31], false);
        s
    };
    let p = 31usize;
    let mut s = source(comm);
    let (src_fp, src_ck) = (s.state_fp(0), s.checkpoints_of(0));
    s.alloc_slot(w);
    s.apply_op(w, &StepOp::Free { slot: 1 }).unwrap();
    s.apply_op(w, &StepOp::Fork { slot: 1, src: 0, pos: p as u32 }).unwrap();
    assert_eq!((s.state_fp(0), s.checkpoints_of(0)), (src_fp, src_ck.clone()), "the fork changed the source");
    let (prefix, _) = fed(w, comm, &toks[..p], 6);
    assert_eq!(s.state_fp(1), prefix.state_fp(0), "tokens, K/V, rings, conv");
    assert_eq!(s.checkpoints_of(1), vec![p]);
    assert!(s.tail(1).is_none());
    // The fork's suffix beside the source's next chunk, in one step.
    let suffix = [17u32, 3, 9, 30, 2, 8];
    let mut entries = [
        BatchEntry { slot: 0, tokens: toks[31..36].to_vec(), want_logits: true, verify: false },
        BatchEntry { slot: 1, tokens: suffix.to_vec(), want_logits: true, verify: false },
    ];
    let out = super::execute_step(w, &mut s, comm, None, &mut entries, &[], None).unwrap().0;
    let mut whole = toks[..p].to_vec();
    whole.extend_from_slice(&suffix);
    let (fresh, last) = fed(w, comm, &whole, 4);
    assert_bits(pack_of(&out, 1), pack_of(last.as_ref().unwrap(), 0));
    assert_eq!(s.state_fp(1), fresh.state_fp(0), "fork + suffix");
    let mut alone = source(comm);
    let solo = chunk(w, &mut alone, comm, 0, &toks[31..36], true);
    assert_bits(pack_of(&out, 0), pack_of(&solo, 0));
    assert_eq!(s.state_fp(0), alone.state_fp(0), "the source's own chunk");
    // Rollback to the fork point; a fork of the fork there.
    s.apply_op(w, &StepOp::Rollback { slot: 1, pos: p as u32 }).unwrap();
    assert_eq!(s.state_fp(1), prefix.state_fp(0), "rollback to the fork point");
    s.apply_op(w, &StepOp::Fork { slot: 2, src: 1, pos: p as u32 }).unwrap();
    let got = step(w, &mut s, comm, 2, &suffix, true);
    assert_bits(pack_of(&got, 2), pack_of(last.as_ref().unwrap(), 0));
    // Not at the source's end and no checkpoint there: refused.
    assert!(s.apply_op(w, &StepOp::Fork { slot: 3, src: 0, pos: 30 }).is_err());
}

#[test]
fn live_fork_matches_fresh_prefill() {
    live_fork_body(&tiny(0, 1), &mut Solo);
    live_fork_body(&tiny16(0, 1), &mut Solo);
}

#[test]
fn live_fork_matches_fresh_prefill_two_ranks() {
    let comms = ThreadComm::group(2);
    std::thread::scope(|scope| {
        for (rank, mut comm) in comms.into_iter().enumerate() {
            scope.spawn(move || live_fork_body(&tiny(rank, 2), &mut comm));
        }
    });
}
