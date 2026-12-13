use super::attention::{pipe_finish, pipe_overlap, pipe_send_ready_par, pipe_unpack, AttnTok};
use super::ops::{add_assign, mix, mix_into, mix_multi, par_groups, par_tok, par_tok_th, sub, summary, tick};
use super::session::{BatchEntry, Prep, Session};
use super::{SeqLogits, StepOut, Tok, Weights};
use crate::comm::Comm;
use crate::gemm;
use crate::kernels::{rms_norm, rms_norm_inplace, Xq};
use crate::mat::{dequant_row, Fmt};
use crate::pool::{Pool, SendPtr};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Pointer that may cross pool threads. Token ranges passed to [`par_tok`] are disjoint.
/// `Copy` is implemented by hand: `derive(Copy)` would demand `T: Copy`.
struct SendMut<T>(*mut T);
unsafe impl<T> Send for SendMut<T> {}
unsafe impl<T> Sync for SendMut<T> {}
impl<T> Copy for SendMut<T> {}
impl<T> Clone for SendMut<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> SendMut<T> {
    /// By-value access so a pool closure captures this wrapper, not the raw pointer.
    #[inline]
    fn get(self) -> *mut T {
        self.0
    }
}

/// w30 prep path (default on; `QUILL_PREP_W30=0` runs the previous code, same bits). The rms
/// scales of the loop controllers' inputs are computed by the depth mixes that produce those
/// inputs, while the outputs are in cache, and applied by the controllers' down GEMM as it
/// fills its activation panels: no separate normalizing pass over the per-token vectors and
/// no `hs` buffer (written, then read by every thread). On SWA loop passes the three attention
/// controllers read the mixed slot 0 directly instead of two copies of it. The mixes use a
/// per-thread scratch for the normalized state instead of one slot per token, and the post
/// convolutions reuse their output vectors. Every value keeps its arithmetic (see the tests).
fn w30_on() -> bool {
    #[cfg(test)]
    if let Some(v) = W30_TEST.with(|c| c.get()) {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QUILL_PREP_W30").map(|v| v != "0").unwrap_or(true))
}

#[cfg(test)]
thread_local! {
    /// Test override of [`w30_on`] for this (rank) thread.
    pub(crate) static W30_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// rms_norm's eps for the controllers' input norms (control_batch's literal).
const CTRL_EPS: f32 = 1e-6;

/// Scratch of one step's replicated phases (w30), owned by `forward_inner`.
struct StepScratch {
    w30: bool,
    /// rms scales of the controller inputs, per token: `[t * 8 + k]` the cur input of
    /// controller k (0..3 attention q / k / v inputs, 3 the FFN input `xm`), `[t * 8 + 4 + k]`
    /// its message. Written by the mixes, read when the controller io is built.
    sc: Vec<f32>,
    /// d-long vectors reused as post-convolution outputs (their old contents are never read).
    hold: Vec<Vec<f32>>,
}

impl StepScratch {
    fn new(nt: usize) -> StepScratch {
        StepScratch { w30: w30_on(), sc: vec![0f32; nt * 8], hold: Vec::new() }
    }

    /// `n` vectors of length `d` for a post-conv output (contents unspecified).
    fn take(&mut self, n: usize, d: usize) -> Vec<Vec<f32>> {
        if !self.w30 {
            return vec![vec![0f32; d]; n];
        }
        let mut v = Vec::with_capacity(n);
        while v.len() < n {
            v.push(match self.hold.pop() {
                Some(mut x) => {
                    if x.len() != d {
                        x.resize(d, 0.0);
                    }
                    x
                }
                None => vec![0f32; d],
            });
        }
        v
    }

    fn give(&mut self, v: Vec<Vec<f32>>) {
        if self.w30 {
            self.hold.extend(v.into_iter().filter(|x| x.capacity() > 0));
        }
    }
}

/// One (controller, token) of [`Weights::control_group`]. The controller reads `src` (its cur
/// input) and `msg` and writes its output to `cur`; `norm_w` (if any) then normalizes that
/// output into `norm_out` (which may be `cur`). `src == cur` except on SWA loop passes of the
/// w30 path, where all three attention controllers read the mixed slot 0. `sc` = rms_norm's
/// scales of `src` and `msg` (w30 path only; [`Weights::control_group_ref`] ignores `src` and
/// `sc` and requires `src == cur`). Raw pointers: the job writes disjoint rows from several
/// threads.
#[derive(Clone, Copy)]
struct CtrlIo<'a> {
    src: *const f32,
    cur: *mut f32,
    msg: *const f32,
    sc: [f32; 2],
    norm_w: Option<&'a [f32]>,
    norm_out: *mut f32,
}
unsafe impl Send for CtrlIo<'_> {}
unsafe impl Sync for CtrlIo<'_> {}

/// `gemm::gemm_range` for a controller matrix. BF16W runs the row-tiled twin of the BF16W
/// row kernel (`neon::gemm_bf16w_rows_tiled`: same per-row operations, so the same bits) in
/// panels of up to 4 tokens; a (row, token) value does not depend on which tokens share its
/// panel. Other formats, other targets, or QUILL_CTRL_NOTILE use gemm_range. `one_token`: the
/// whole controller call has one token (decode), which picks the row kernel for long rows.
fn ctrl_gemm(w: &crate::mat::Mat, xs: &[Xq], out_base: *mut f32, stride: usize, r0: usize, r1: usize, one_token: bool) {
    #[cfg(target_arch = "aarch64")]
    {
        static TILE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        // One token over long rows (the 64 x 4608 down matrix at decode) stays on the row
        // kernel: a tile walks R rows 9 KB apart as R DRAM streams, which measured slower
        // (144 -> 269 us per 3 matrices on the Pi). Short rows (gain / forget, 128 B) are one
        // contiguous stream either way, and several tokens make the tile compute-bound.
        let long_rows_one_token = one_token && w.row_bytes() > 1024;
        if w.fmt == Fmt::BF16W && r0 < r1 && !long_rows_one_token && *TILE.get_or_init(|| std::env::var_os("QUILL_CTRL_NOTILE").is_none()) {
            assert!(w.data.len() >= r1 * w.row_bytes());
            let mut t = 0;
            while t < xs.len() {
                let n = (xs.len() - t).min(4);
                let mut xp = [std::ptr::null(); 4];
                let mut op = [std::ptr::null_mut(); 4];
                for k in 0..n {
                    assert_eq!(xs[t + k].f.len(), w.cols);
                    xp[k] = xs[t + k].f.as_ptr();
                    op[k] = unsafe { out_base.add((t + k) * stride) };
                }
                unsafe { crate::neon::gemm_bf16w_rows_tiled(w.data.as_ptr(), w.row_bytes(), w.cols, r0, r1, &xp[..n], &op[..n]) };
                t += n;
            }
            return;
        }
    }
    let _ = one_token;
    gemm::gemm_range(w, xs, out_base, stride, r0, r1);
}

/// Rows per block of the controller's gain / forget / combine phase (see `control_group`).
/// 64 rows (16-row blocks at one token measured slower on the Pi: 5.55 vs 4.83-5.27 ms per
/// token for the attention group). Unit tests use 8 so the tiny model (d = 32) runs several
/// blocks per thread.
fn ctrl_rb(_nt: usize) -> usize {
    if cfg!(test) {
        8
    } else {
        64
    }
}

/// Tokens per cooperatively filled block of the w30 down GEMM (see `control_group`), or 0 for
/// per-thread panels. Cooperative for 8+ tokens on several threads (decode keeps the
/// per-thread panel: one token, no extra barriers). `QUILL_CTRL_FILL_TB` sets the block
/// (rounded up to a multiple of 4; 0 = per-thread panels). Either way every value is the
/// same: only who scales an activation, and when, changes.
fn ctrl_fill_block(nt: usize, n: usize) -> usize {
    #[cfg(test)]
    if let Some(v) = FILL_TB_TEST.with(|c| c.get()) {
        return v;
    }
    static TB: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let tb = *TB.get_or_init(|| std::env::var("QUILL_CTRL_FILL_TB").ok().and_then(|v| v.parse::<usize>().ok()).map(|v| v.div_ceil(4) * 4).unwrap_or(12));
    if n > 1 && nt >= 8 {
        tb
    } else {
        0
    }
}

#[cfg(test)]
thread_local! {
    /// Test override of [`ctrl_fill_block`] (any multiple of 4, or 0) for this thread.
    pub(crate) static FILL_TB_TEST: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Prefetch rows `[r0, r1)` of the gain and forget matrices of controllers `ms` into L2.
fn prefetch_ctrl_rows(l: &super::Layer, ms: &[usize], r0: usize, r1: usize) {
    if r0 >= r1 {
        return;
    }
    for &m in ms {
        for w in [&l.loop_gain[m], &l.loop_forget[m]] {
            let rb = w.row_bytes();
            if w.data.len() >= r1 * rb {
                crate::pool::prefetch(unsafe { w.data.as_ptr().add(r0 * rb) }, (r1 - r0) * rb);
            }
        }
    }
}

/// Sense-reversing spin barrier for the participants of one pool job. Every participant of
/// `Pool::run` executes the job exactly once, so `n = pool.threads()` arrivals complete it.
struct SpinBarrier {
    count: AtomicUsize,
    gen: AtomicUsize,
    n: usize,
}

impl SpinBarrier {
    fn new(n: usize) -> SpinBarrier {
        SpinBarrier { count: AtomicUsize::new(0), gen: AtomicUsize::new(0), n }
    }

    fn wait(&self) {
        if self.n <= 1 {
            return;
        }
        let g = self.gen.load(Ordering::Acquire);
        if self.count.fetch_add(1, Ordering::AcqRel) + 1 == self.n {
            // Reset before the release so the next round's arrivals count from zero.
            self.count.store(0, Ordering::Relaxed);
            self.gen.fetch_add(1, Ordering::Release);
        } else {
            while self.gen.load(Ordering::Acquire) == g {
                std::hint::spin_loop();
            }
        }
    }
}

/// Prefetch a float slice into L2 (no effect on values).
#[inline]
fn warm(v: &[f32]) {
    crate::pool::prefetch(v.as_ptr() as *const u8, v.len() * 4);
}

/// Prefetch a token's depth blocks and current state (the next token of a mix loop).
/// Tokens are read-only while the mixes run.
#[inline]
fn warm_state(tk: &Tok) {
    for b in &tk.blocks {
        warm(b);
    }
    warm(&tk.cur);
}

/// Prefetch a token's loop bank (the next token of a message-mix loop).
#[inline]
fn warm_bank(tk: &Tok) {
    for b in &tk.bank {
        warm(b);
    }
    warm(&tk.bank_last);
}

/// Block boundary after attention, tokens `start..start + produced.len()`: the token's state
/// becomes `produced`, and the previous state, rms-normalized, is pushed as a depth block
/// (the reference loop's swap-then-rms). Vectors are allocated and pushed in token order on
/// this thread; the norms run per token on the pool.
///
/// w30: the previous state is normalized in place (`rms_norm_inplace` without a weight is
/// `rms_norm`'s arithmetic) and the vector itself becomes the block, instead of a new zeroed
/// block; `produced[u]` is left empty.
fn push_blocks(pool: &Pool, toks: &mut [Tok], produced: &mut [Vec<f32>], start: usize, w30: bool) {
    let n = produced.len();
    if n == 0 {
        return;
    }
    let d = produced[0].len();
    if w30 {
        for u in 0..n {
            std::mem::swap(&mut toks[start + u].cur, &mut produced[u]);
        }
        let pp = SendMut(produced.as_mut_ptr());
        par_tok(pool, n, &|u| unsafe {
            rms_norm_inplace(&mut *pp.get().add(u), None, 1e-6);
        });
        for u in 0..n {
            toks[start + u].blocks.push(std::mem::take(&mut produced[u]));
        }
        return;
    }
    for u in 0..n {
        let tk = &mut toks[start + u];
        std::mem::swap(&mut tk.cur, &mut produced[u]);
        tk.blocks.push(vec![0f32; d]);
    }
    let tp = SendMut(toks.as_mut_ptr());
    let pp = SendMut(produced.as_ptr() as *mut Vec<f32>);
    par_tok(pool, n, &|u| unsafe {
        let tk = &mut *tp.get().add(start + u);
        let prev = &*pp.get().add(u);
        rms_norm(prev, None, 1e-6, tk.blocks.last_mut().unwrap());
    });
}

/// `cur += produced` per token, in place: the same single add per element as the reference
/// `add_into(cur, produced, hold)` followed by a swap, without the third buffer.
fn resid_add(pool: &Pool, toks: &mut [Tok], produced: &[Vec<f32>], start: usize) {
    let n = produced.len();
    let tp = SendMut(toks.as_mut_ptr());
    par_tok(pool, n, &|u| unsafe {
        add_assign(&mut (*tp.get().add(start + u)).cur, &produced[u]);
    });
}

/// `inp[1] = inp[2] = inp[0]` without a temporary.
fn copy_first(inp: &mut [Vec<f32>; 3]) {
    let (a, b) = inp.split_at_mut(1);
    b[0].copy_from_slice(&a[0]);
    b[1].copy_from_slice(&a[0]);
}

/// The loop message mix of one token: queries `qa` (attn, mlp rows) and `qk` (k, v rows)
/// over the loop bank, written as `[ma0, mk0, mk1, ma1]` (attn, k, v, mlp). One
/// [`mix_multi`] call with the four queries is the old pair of 2-query `mix_into` calls
/// (identical rms of `bank_last`, identical per-query math) without the swaps.
fn msg_mix(bank: &[Vec<f32>], bank_last: &[f32], qa: &[f32], qk: &[f32], d: usize, cn: &mut [f32], out: &mut [Vec<f32>; 4]) {
    for o in out.iter_mut() {
        if o.len() != d {
            o.resize(d, 0.0);
        }
    }
    let qs = [&qa[..d], &qk[..d], &qk[d..2 * d], &qa[d..2 * d]];
    let ptrs = [out[0].as_mut_ptr(), out[1].as_mut_ptr(), out[2].as_mut_ptr(), out[3].as_mut_ptr()];
    mix_multi(bank, bank_last, &qs, cn, &ptrs);
}

/// rms_norm scales (no weight, eps [`CTRL_EPS`]) of up to 4 d-long vectors, written to
/// `sc[idx[j]]`: rms_norm's sum-of-squares chains (run side by side) and its scale formula.
/// The vectors were just written by a mix, so this reads them from cache.
unsafe fn ctrl_scales(ptrs: &[*const f32], d: usize, sc: *mut f32, idx: &[usize]) {
    let mut ss = [0f32; 4];
    crate::kernels::sum_sq_multi(ptrs, d, &mut ss);
    for j in 0..ptrs.len() {
        *sc.add(idx[j]) = crate::kernels::rms_scale(ss[j], d, CTRL_EPS);
    }
}

struct Item {
    slot: u32,
    pos: usize,
    which: usize,
    entry: usize,
    id: u32,
}

fn empty_out() -> StepOut {
    StepOut { best: (0.0, 0), cands: Vec::new(), logps: Vec::new(), local_logits: Vec::new(), per_seq: Vec::new() }
}

impl Weights {
    /// Loop message mix of tokens `[start, end)` (pass > 0 of a core layer): `msg_buf[t]` =
    /// `[ma0, mk0, mk1, ma1]`. w30: the mix's normalized-state scratch is one per thread (not
    /// one per token), and the four messages' rms scales go to `sx.sc[t * 8 + 4 + k]`.
    #[allow(clippy::too_many_arguments)]
    fn msg_mix_range(&self, s: &mut Session, toks: &[Tok], msg_buf: &mut [[Vec<f32>; 4]], ip: usize, start: usize, end: usize, sx: &mut StepScratch) {
        let c = &self.cfg;
        let d = c.n_embd;
        let n = end - start;
        let row = 2 * (ip - c.loop_start);
        let qa = &self.loop_res_query[row * d..(row + 2) * d];
        let qk = &self.loop_kv_res_query[row * d..(row + 2) * d];
        let w30 = sx.w30;
        let pool = &s.pool;
        Prep::flat(&mut s.prep.cn, (if w30 { pool.threads() } else { n }) * d);
        let cp = SendPtr(s.prep.cn.as_mut_ptr());
        let tp = SendMut(toks.as_ptr() as *mut Tok);
        let mp = SendMut(msg_buf.as_mut_ptr());
        let scp = SendPtr(sx.sc.as_mut_ptr());
        par_tok_th(pool, n, &|th, u| unsafe {
            if u + 1 < n {
                warm_bank(&*tp.get().add(start + u + 1));
            }
            let tk = &*tp.get().add(start + u);
            let out = &mut *mp.get().add(start + u);
            let cn = std::slice::from_raw_parts_mut(cp.get().add((if w30 { th } else { u }) * d), d);
            msg_mix(&tk.bank, &tk.bank_last, qa, qk, d, cn, out);
            if w30 {
                let t = start + u;
                let ptrs = [out[0].as_ptr(), out[1].as_ptr(), out[2].as_ptr(), out[3].as_ptr()];
                ctrl_scales(&ptrs, d, scp.get(), &[t * 8 + 4, t * 8 + 5, t * 8 + 6, t * 8 + 7]);
            }
        });
    }

    /// Attention depth mix of tokens `[start, end)` into `inputs[t]`. `fused`: the w30
    /// controller group runs next (loop pass, raw-f32 controllers, w30 on); then the SWA slot
    /// copies are skipped (the controllers read slot 0 themselves) and the controller inputs'
    /// rms scales go to `sx.sc[t * 8 + k]` (only `k = 0` when slot 0 feeds all three), computed
    /// four tokens at a time while the group's outputs are in cache. On a pass without
    /// controllers the w30 path also applies the attention norms there (the serial norm
    /// block's arithmetic: rms_norm_inplace with attn_norm then the slot copies on SWA, the
    /// q / k / v norms otherwise) and returns true; the caller then skips its norm pass.
    #[allow(clippy::too_many_arguments)]
    fn attn_mix_range(&self, s: &mut Session, toks: &[Tok], inputs: &mut [[Vec<f32>; 3]], ip: usize, swa: bool, have_msg: bool, fused: bool, start: usize, end: usize, sx: &mut StepScratch) -> bool {
        let d = self.cfg.n_embd;
        let n = end - start;
        let w30 = sx.w30;
        let l = &self.layers[ip];
        let query = l.attn_res_query.as_ref();
        let shared = swa && query.is_some();
        let plain_norm = w30 && !have_msg;
        let eps = self.cfg.eps;
        let (an, qn, kn, vn) = (l.attn_norm.as_deref(), l.q_norm.as_deref(), l.k_norm.as_deref(), l.v_norm.as_deref());
        let pool = &s.pool;
        Prep::flat(&mut s.prep.cn, (if w30 { pool.threads() } else { n }) * d);
        let cp = SendPtr(s.prep.cn.as_mut_ptr());
        let tp = SendMut(toks.as_ptr() as *mut Tok);
        let iptr = SendMut(inputs.as_mut_ptr());
        let scp = SendPtr(sx.sc.as_mut_ptr());
        par_groups(pool, n, 4, &|th, u0, u1| unsafe {
            for u in u0..u1 {
                if u + 1 < n {
                    warm_state(&*tp.get().add(start + u + 1));
                }
                let tk = &*tp.get().add(start + u);
                let inp = &mut *iptr.get().add(start + u);
                let cn = std::slice::from_raw_parts_mut(cp.get().add((if w30 { th } else { u }) * d), d);
                match query {
                    Some((nq, q)) => {
                        mix_into(&tk.blocks, &tk.cur, q, *nq, cn, inp);
                        // Without controllers the norm block below rewrites slots 1-2 from the
                        // normed slot 0, so the copy is only needed for the controllers, and
                        // the fused group reads slot 0 instead.
                        if swa && have_msg && !fused {
                            copy_first(inp);
                        }
                    }
                    None => {
                        inp[0].copy_from_slice(&tk.cur);
                        inp[1].copy_from_slice(&tk.cur);
                        inp[2].copy_from_slice(&tk.cur);
                    }
                }
            }
            if fused {
                if shared {
                    let mut ptrs = [std::ptr::null(); 4];
                    let mut idx = [0usize; 4];
                    for (j, u) in (u0..u1).enumerate() {
                        let t = start + u;
                        ptrs[j] = (*iptr.get().add(t))[0].as_ptr();
                        idx[j] = t * 8;
                    }
                    ctrl_scales(&ptrs[..u1 - u0], d, scp.get(), &idx[..u1 - u0]);
                } else {
                    for u in u0..u1 {
                        let t = start + u;
                        let inp = &*iptr.get().add(t);
                        ctrl_scales(&[inp[0].as_ptr(), inp[1].as_ptr(), inp[2].as_ptr()], d, scp.get(), &[t * 8, t * 8 + 1, t * 8 + 2]);
                    }
                }
            }
            if plain_norm {
                use crate::kernels::{rms_scale, scale_w_inplace, sum_sq_multi};
                let mut ss = [0f32; 4];
                if swa {
                    let an = an.unwrap();
                    let mut ptrs = [std::ptr::null(); 4];
                    for (j, u) in (u0..u1).enumerate() {
                        ptrs[j] = (*iptr.get().add(start + u))[0].as_ptr();
                    }
                    sum_sq_multi(&ptrs[..u1 - u0], d, &mut ss);
                    for (j, u) in (u0..u1).enumerate() {
                        let inp = &mut *iptr.get().add(start + u);
                        scale_w_inplace(&mut inp[0], rms_scale(ss[j], d, eps), an);
                        copy_first(inp);
                    }
                } else {
                    let ws = [qn.unwrap(), kn.unwrap(), vn.unwrap()];
                    for u in u0..u1 {
                        let inp = &mut *iptr.get().add(start + u);
                        sum_sq_multi(&[inp[0].as_ptr(), inp[1].as_ptr(), inp[2].as_ptr()], d, &mut ss);
                        for k in 0..3 {
                            scale_w_inplace(&mut inp[k], rms_scale(ss[k], d, eps), ws[k]);
                        }
                    }
                }
            }
        });
        plain_norm
    }

    /// FFN depth mix of tokens `[start, end)` into `xm[t]`; `fused` as in
    /// [`Weights::attn_mix_range`] (the FFN controller input's scale goes to `sx.sc[t * 8 + 3]`).
    /// On a pass without controllers the w30 path also writes `xn = rms_norm(xm, ffn_norm)`
    /// while the group is in cache and returns true (the caller skips its norm pass).
    #[allow(clippy::too_many_arguments)]
    fn ffn_mix_range(&self, s: &mut Session, toks: &[Tok], xm: &mut [Vec<f32>], xn: &mut [Vec<f32>], ip: usize, have_msg: bool, fused: bool, start: usize, end: usize, sx: &mut StepScratch) -> bool {
        let d = self.cfg.n_embd;
        let n = end - start;
        let w30 = sx.w30;
        let q = self.layers[ip].ffn_res_query.as_slice();
        let plain_norm = w30 && !have_msg;
        let fw = self.layers[ip].ffn_norm.as_slice();
        let eps = self.cfg.eps;
        let np = SendMut(xn.as_mut_ptr());
        let pool = &s.pool;
        Prep::flat(&mut s.prep.cn, (if w30 { pool.threads() } else { n }) * d);
        let cp = SendPtr(s.prep.cn.as_mut_ptr());
        let tp = SendMut(toks.as_ptr() as *mut Tok);
        let xp = SendMut(xm.as_mut_ptr());
        let scp = SendPtr(sx.sc.as_mut_ptr());
        par_groups(pool, n, 4, &|th, u0, u1| unsafe {
            for u in u0..u1 {
                if u + 1 < n {
                    warm_state(&*tp.get().add(start + u + 1));
                }
                let tk = &*tp.get().add(start + u);
                let cn = std::slice::from_raw_parts_mut(cp.get().add((if w30 { th } else { u }) * d), d);
                mix_into(&tk.blocks, &tk.cur, q, 1, cn, std::slice::from_mut(&mut *xp.get().add(start + u)));
            }
            if fused {
                let mut ptrs = [std::ptr::null(); 4];
                let mut idx = [0usize; 4];
                for (j, u) in (u0..u1).enumerate() {
                    let t = start + u;
                    ptrs[j] = (*xp.get().add(t)).as_ptr();
                    idx[j] = t * 8 + 3;
                }
                ctrl_scales(&ptrs[..u1 - u0], d, scp.get(), &idx[..u1 - u0]);
            }
            if plain_norm {
                let mut ptrs = [std::ptr::null(); 4];
                for (j, u) in (u0..u1).enumerate() {
                    ptrs[j] = (*xp.get().add(start + u)).as_ptr();
                }
                let mut ss = [0f32; 4];
                crate::kernels::sum_sq_multi(&ptrs[..u1 - u0], d, &mut ss);
                for (j, u) in (u0..u1).enumerate() {
                    let scale = crate::kernels::rms_scale(ss[j], d, eps);
                    crate::kernels::scale_w_into(&*xp.get().add(start + u), scale, fw, &mut *np.get().add(start + u));
                }
            }
        });
        plain_norm
    }

    /// Loop message controller for a batch: (1 - tanh(F h)) * cur + tanh(G h) * msg,
    /// h = D [rms(cur); rms(msg)]. Writes `s.prep.ctrl_out`. Scratch stays on the session.
    fn control_batch(&self, ip: usize, curs: &[&[f32]], msgs: &[&[f32]], m: usize, s: &mut Session, sb: usize, st: &mut Option<std::time::Instant>) {
        let l = &self.layers[ip];
        let d = self.cfg.n_embd;
        let nt = curs.len();
        debug_assert_eq!(nt, msgs.len());
        let pool = &s.pool;
        let prep = &mut s.prep;
        Prep::flat(&mut prep.h, nt * 2 * d);
        let hp = SendPtr(prep.h.as_mut_ptr());
        par_tok(pool, nt, &|t| unsafe {
            let row = std::slice::from_raw_parts_mut(hp.get().add(t * 2 * d), 2 * d);
            rms_norm(curs[t], None, 1e-6, &mut row[..d]);
            rms_norm(msgs[t], None, 1e-6, &mut row[d..]);
        });
        sub::lap(st, sb);
        Prep::xqs(&mut prep.hs, nt);
        for t in 0..nt {
            prep.hs[t].set(&prep.h[t * 2 * d..(t + 1) * 2 * d]);
        }
        let r = l.loop_down[m].rows;
        Prep::flat(&mut prep.h64, nt * r);
        super::ops::pmm(pool, &l.loop_down[m], &mut prep.hs[..nt], &mut prep.h64[..nt * r]);
        sub::lap(st, sb + 1);
        Prep::xqs(&mut prep.hq, nt);
        for t in 0..nt {
            prep.hq[t].set(&prep.h64[t * r..(t + 1) * r]);
        }
        Prep::flat(&mut prep.gain, nt * d);
        Prep::flat(&mut prep.forget, nt * d);
        super::ops::pmm(pool, &l.loop_gain[m], &mut prep.hq[..nt], &mut prep.gain[..nt * d]);
        super::ops::pmm(pool, &l.loop_forget[m], &mut prep.hq[..nt], &mut prep.forget[..nt * d]);
        sub::lap(st, sb + 2);
        Prep::vecs(&mut prep.ctrl_out, nt, d);
        let gain_p = SendPtr(prep.gain.as_mut_ptr());
        let forget_p = SendPtr(prep.forget.as_mut_ptr());
        let dest_p = SendMut(prep.ctrl_out.as_mut_ptr());
        par_tok(pool, nt, &|t| unsafe {
            let row = &mut *dest_p.get().add(t);
            let forget = std::slice::from_raw_parts(forget_p.get().add(t * d), d);
            let gain = std::slice::from_raw_parts(gain_p.get().add(t * d), d);
            let c = curs[t];
            let g = msgs[t];
            assert!(row.len() >= d && c.len() >= d && g.len() >= d);
            // (1 - tanh(forget)) * c + tanh(gain) * g per element (vector tanh on the cluster)
            crate::vmath::ctrl_combine_hot(forget.as_ptr(), gain.as_ptr(), c.as_ptr(), g.as_ptr(), row.as_mut_ptr(), d);
        });
        sub::lap(st, sb + 3);
    }

    /// True when [`Weights::control_group`] can run controller `m` of layer `ip`: its matrices
    /// take raw f32 activations (F32 / BF16W, `Xq::prepare` is a no-op), which the fused job
    /// writes in place. The real model's controllers are BF16W.
    fn group_ok(&self, ip: usize, ms: &[usize]) -> bool {
        let l = &self.layers[ip];
        let raw = |f: Fmt| matches!(f, Fmt::F32 | Fmt::BF16W);
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("QUILL_CTRL_SERIAL").is_none())
            && ms.iter().all(|&m| raw(l.loop_down[m].fmt) && raw(l.loop_gain[m].fmt) && raw(l.loop_forget[m].fmt))
    }

    /// [`CtrlIo`] for the three attention controllers (k = q, k, v input) of tokens
    /// `[start, end)`, each followed by its attention norm: `attn_norm` on SWA layers,
    /// otherwise the q / k / v norms. Same norms as the serial loop's `have_msg` branch.
    /// `shared` (w30, SWA pass with a depth query): every controller reads slot 0, whose rms
    /// scale is `sc[t * 8]`; otherwise controller k reads slot k (scale `sc[t * 8 + k]`).
    /// `sc` is ignored by [`Weights::control_group_ref`].
    #[allow(clippy::too_many_arguments)]
    fn attn_ctrl_io<'a>(&'a self, ip: usize, swa: bool, shared: bool, inputs: &mut [[Vec<f32>; 3]], msg_buf: &[[Vec<f32>; 4]], sc: &[f32], start: usize, end: usize) -> Vec<CtrlIo<'a>> {
        let l = &self.layers[ip];
        let w: [&'a [f32]; 3] = if swa {
            let an = l.attn_norm.as_deref().unwrap();
            [an, an, an]
        } else {
            [l.q_norm.as_deref().unwrap(), l.k_norm.as_deref().unwrap(), l.v_norm.as_deref().unwrap()]
        };
        let mut io = Vec::with_capacity(3 * (end - start));
        for k in 0..3 {
            for t in start..end {
                let cur = inputs[t][k].as_mut_ptr();
                let (src, s0) = if shared { (inputs[t][0].as_ptr(), sc[t * 8]) } else { (cur as *const f32, sc[t * 8 + k]) };
                io.push(CtrlIo { src, cur, msg: msg_buf[t][k].as_ptr(), sc: [s0, sc[t * 8 + 4 + k]], norm_w: Some(w[k]), norm_out: cur });
            }
        }
        io
    }

    /// [`CtrlIo`] for the FFN controller of tokens `[start, end)`: `xm` in place, then
    /// `ffn_norm` into `xn`.
    #[allow(clippy::too_many_arguments)]
    fn ffn_ctrl_io<'a>(&'a self, ip: usize, xm: &mut [Vec<f32>], xn: &mut [Vec<f32>], msg_buf: &[[Vec<f32>; 4]], sc: &[f32], start: usize, end: usize) -> Vec<CtrlIo<'a>> {
        let fw = self.layers[ip].ffn_norm.as_slice();
        (start..end)
            .map(|t| {
                let cur = xm[t].as_mut_ptr();
                CtrlIo { src: cur, cur, msg: msg_buf[t][3].as_ptr(), sc: [sc[t * 8 + 3], sc[t * 8 + 7]], norm_w: Some(fw), norm_out: xn[t].as_mut_ptr() }
            })
            .collect()
    }

    /// Loop controllers `ms` of layer `ip` for `nt` tokens in ONE pool dispatch (w30 path).
    /// `io[k * nt + t]` is controller `ms[k]`, token t (see [`CtrlIo`]): it reads `src`, `msg`
    /// and their rms scales `sc`, writes `cur`, then the optional norm.
    ///
    /// Per element this is [`Weights::control_group_ref`] (and so `control_batch`): the down
    /// GEMM's activation for (k, t) is `[src * sc[0]; msg * sc[1]]`, which is exactly what
    /// `rms_norm(src)` / `rms_norm(msg)` wrote into `hs` (the scales come from rms_norm's own
    /// sum-of-squares chain and formula, computed by the mix that produced the vector), fed to
    /// the same row kernels; the gain / forget rows and the combine are unchanged; the norm is
    /// rms_norm_inplace's / rms_norm's arithmetic with four sum-of-squares chains side by side.
    /// What changes is memory traffic: no separate rms pass over every src / msg and no `hs`
    /// buffer (2d floats per item, written once and read by every thread). Each thread scales
    /// one 4-token panel at a time into its own small buffer right before the GEMM reads it.
    /// The combine visits the items of a row block in reverse, so on SWA passes the in-place
    /// controller 0 overwrites its slot-0 rows after controllers 1 and 2 have read them.
    #[allow(clippy::too_many_arguments)]
    fn control_group(&self, ip: usize, ms: &[usize], nt: usize, io: &[CtrlIo], s: &mut Session, sb: usize, st: &mut Option<std::time::Instant>) {
        let l = &self.layers[ip];
        let d = self.cfg.n_embd;
        let nk = ms.len();
        let ni = nk * nt;
        debug_assert_eq!(io.len(), ni);
        let r = l.loop_down[ms[0]].rows;
        debug_assert!(ms.iter().all(|&m| l.loop_down[m].rows == r && l.loop_gain[m].cols == r && l.loop_gain[m].rows == d));
        let n = s.pool.threads();
        let prep = &mut s.prep;
        // B's activations, each Xq one token's `[src * sc0; msg * sc1]` (2d floats): with
        // cooperative fill (tb > 0) two shared blocks of tb tokens, otherwise 4 per thread.
        let tb = ctrl_fill_block(nt, n);
        let nbuf = if tb > 0 { 2 * tb } else { 4 * n };
        Prep::xqs(&mut prep.hs, nbuf);
        let xp: Vec<SendPtr> = prep.hs[..nbuf].iter_mut().map(|x| SendPtr(x.f_mut(2 * d).as_mut_ptr())).collect();
        Prep::xqs(&mut prep.hq, ni);
        let hq_p: Vec<SendPtr> = prep.hq[..ni].iter_mut().map(|x| SendPtr(x.f_mut(r).as_mut_ptr())).collect();
        Prep::flat(&mut prep.h64, ni * r);
        let h64 = SendPtr(prep.h64.as_mut_ptr());
        // C's gain / forget block scratch, one slice per thread (reused across calls).
        let rb = ctrl_rb(nt);
        let gfl = 2 * ni * rb;
        Prep::flat(&mut prep.gain, n * gfl);
        let gfp = SendPtr(prep.gain.as_mut_ptr());
        let panels: &[Xq] = &prep.hs[..nbuf];
        let hq: &[Xq] = &prep.hq[..ni];
        let pool = &s.pool;
        let bar = SpinBarrier::new(n);
        let any_norm = io.iter().any(|x| x.norm_w.is_some());
        let eps = self.cfg.eps;
        let stp = SendMut(st as *mut Option<std::time::Instant>);
        let job = |th: usize| unsafe {
            let mut tl = if th == 0 { (*stp.get()).take() } else { None };
            // B: h64 = D [src * sc0; msg * sc1], rows split like pmm (whole matrix on thread 0
            // below 16 rows); panels of 4 tokens as in ctrl_gemm.
            let (b0, b1) = if r < 16 { if th == 0 { (0, r) } else { (0, 0) } } else { Pool::range(r, n, th, if r % 8 == 0 { 8 } else { 1 }) };
            let fill_one = |k: usize, t: usize, dst: *mut f32| {
                let x = &io[k * nt + t];
                let dst = std::slice::from_raw_parts_mut(dst, 2 * d);
                let (lo, hi) = dst.split_at_mut(d);
                crate::kernels::scale_into(std::slice::from_raw_parts(x.src, d), x.sc[0], lo);
                crate::kernels::scale_into(std::slice::from_raw_parts(x.msg, d), x.sc[1], hi);
            };
            if tb > 0 {
                // Cooperative: block g (controller g / nb, tokens [bt0, bt1)) is scaled into
                // buffer g % 2 by all threads (each its share of the tokens), so every src /
                // msg is read from DRAM once, then every thread runs its rows over the block
                // while it is in L2 / L3. Thread th fills block g + 1 after its rows of block
                // g; every thread has then passed the barrier that ended block g - 1, so buffer
                // (g + 1) % 2 is free: one barrier per block.
                let nb = nt.div_ceil(tb);
                let total = nk * nb;
                let span = |g: usize| {
                    let bt0 = (g % nb) * tb;
                    (g / nb, bt0, (bt0 + tb).min(nt), (g % 2) * tb)
                };
                let fill = |g: usize| {
                    let (k, bt0, bt1, slot) = span(g);
                    let (f0, f1) = Pool::range(bt1 - bt0, n, th, 1);
                    for j in f0..f1 {
                        fill_one(k, bt0 + j, xp[slot + j].get());
                    }
                };
                fill(0);
                bar.wait();
                for g in 0..total {
                    if b0 < b1 {
                        let (k, bt0, bt1, slot) = span(g);
                        let base = h64.get().add(k * nt * r);
                        let mut t = bt0;
                        while t < bt1 {
                            let np = (bt1 - t).min(4);
                            let p0 = slot + t - bt0;
                            ctrl_gemm(&l.loop_down[ms[k]], &panels[p0..p0 + np], base.add(t * r + b0), r, b0, b1, nt == 1);
                            t += np;
                        }
                        for t in bt0..bt1 {
                            std::ptr::copy_nonoverlapping(base.add(t * r + b0), hq_p[k * nt + t].get().add(b0), b1 - b0);
                        }
                    }
                    if g + 1 < total {
                        fill(g + 1);
                    }
                    bar.wait();
                }
            } else if b0 < b1 {
                // Per thread: each thread scales the 4-token panel it is about to use.
                let panel = &panels[th * 4..th * 4 + 4];
                for k in 0..nk {
                    let base = h64.get().add(k * nt * r);
                    let mut t = 0;
                    while t < nt {
                        let np = (nt - t).min(4);
                        for j in 0..np {
                            fill_one(k, t + j, xp[th * 4 + j].get());
                        }
                        ctrl_gemm(&l.loop_down[ms[k]], &panel[..np], base.add(t * r + b0), r, b0, b1, nt == 1);
                        t += np;
                    }
                    for t in 0..nt {
                        std::ptr::copy_nonoverlapping(base.add(t * r + b0), hq_p[k * nt + t].get().add(b0), b1 - b0);
                    }
                }
            }
            if tb == 0 {
                bar.wait();
            }
            sub::lap(&mut tl, sb + 1);
            // C: gain / forget rows in blocks, then the combine on those rows while they are
            // in cache (as control_group_ref), items in reverse within a block (see above).
            let (c0, c1) = Pool::range(d, n, th, 8);
            let gain = gfp.get().add(th * gfl);
            let forget = gain.add(ni * rb);
            let mut b0 = c0;
            if b0 < c1 {
                prefetch_ctrl_rows(l, ms, b0, (b0 + rb).min(c1));
            }
            while b0 < c1 {
                let b1 = (b0 + rb).min(c1);
                prefetch_ctrl_rows(l, ms, b1, (b1 + rb).min(c1));
                let b2 = (b1 + rb).min(c1);
                if b1 < b2 {
                    for x in io.iter() {
                        crate::pool::prefetch(x.src.add(b1) as *const u8, (b2 - b1) * 4);
                        crate::pool::prefetch(x.msg.add(b1) as *const u8, (b2 - b1) * 4);
                    }
                }
                for k in 0..nk {
                    let m = ms[k];
                    let xs = &hq[k * nt..(k + 1) * nt];
                    ctrl_gemm(&l.loop_gain[m], xs, gain.add(k * nt * rb), rb, b0, b1, nt == 1);
                    ctrl_gemm(&l.loop_forget[m], xs, forget.add(k * nt * rb), rb, b0, b1, nt == 1);
                }
                for i in (0..ni).rev() {
                    let x = &io[i];
                    // (1 - tanh(f)) * src + tanh(g) * msg into cur (vector tanh on the cluster)
                    crate::vmath::ctrl_combine_hot(forget.add(i * rb), gain.add(i * rb), x.src.add(b0), x.msg.add(b0), x.cur.add(b0), b1 - b0);
                }
                b0 = b1;
            }
            sub::lap(&mut tl, sb + 2);
            if any_norm {
                bar.wait();
                // D: the norm after the controller, items split across threads, four
                // sum-of-squares chains at a time.
                let (d0, d1) = Pool::range(ni, n, th, 1);
                let mut i = d0;
                while i < d1 {
                    let e = (i + 4).min(d1);
                    let mut ptrs = [std::ptr::null(); 4];
                    let mut idx = [0usize; 4];
                    let mut cnt = 0;
                    for j in i..e {
                        if io[j].norm_w.is_some() {
                            ptrs[cnt] = io[j].cur as *const f32;
                            idx[cnt] = j;
                            cnt += 1;
                        }
                    }
                    let mut ss = [0f32; 4];
                    crate::kernels::sum_sq_multi(&ptrs[..cnt], d, &mut ss);
                    for c in 0..cnt {
                        let x = &io[idx[c]];
                        let w = x.norm_w.unwrap();
                        let scale = crate::kernels::rms_scale(ss[c], d, eps);
                        if x.norm_out == x.cur {
                            crate::kernels::scale_w_inplace(std::slice::from_raw_parts_mut(x.cur, d), scale, w);
                        } else {
                            crate::kernels::scale_w_into(std::slice::from_raw_parts(x.cur, d), scale, w, std::slice::from_raw_parts_mut(x.norm_out, d));
                        }
                    }
                    i = e;
                }
            }
            if th == 0 {
                sub::lap(&mut tl, sb + 3);
                *stp.get() = tl;
            }
        };
        if n <= 1 {
            job(0);
        } else {
            pool.run(job);
        }
    }

    /// The previous fused controller job (w13), kept for `QUILL_PREP_W30=0` and the tests.
    /// Loop controllers `ms` of layer `ip` for `nt` tokens in ONE pool dispatch, with the
    /// result written in place over each `cur` (`src` must equal `cur`; `sc` is unused).
    /// `io[k * nt + t]` is controller `ms[k]`, token t: `cur` (read, then overwritten), `msg`,
    /// and an optional norm applied after the controller (`norm_w`, writing `norm_out`, which
    /// may be `cur` itself).
    ///
    /// Per element this is exactly [`Weights::control_batch`]: the same rms_norm calls, the
    /// same row kernels on the same activations (a row's dot does not depend on which
    /// thread computes it or which rows share its range), and the same combine expression
    /// `(1 - tanh(F h)) * cur + tanh(G h) * msg` (elementwise, so computing it in place and
    /// split by rows changes nothing). What changes is the schedule: phases are separated
    /// by spin barriers inside one job instead of 3 dispatches per controller plus inline
    /// work on thread 0, and the tanh-heavy combine runs on every active thread (at decode
    /// the old combine ran on thread 0 alone).
    #[allow(clippy::too_many_arguments)]
    fn control_group_ref(&self, ip: usize, ms: &[usize], nt: usize, io: &[CtrlIo], s: &mut Session, sb: usize, st: &mut Option<std::time::Instant>) {
        let l = &self.layers[ip];
        let d = self.cfg.n_embd;
        let nk = ms.len();
        let ni = nk * nt;
        debug_assert_eq!(io.len(), ni);
        let r = l.loop_down[ms[0]].rows;
        debug_assert!(ms.iter().all(|&m| l.loop_down[m].rows == r && l.loop_gain[m].cols == r && l.loop_gain[m].rows == d));
        let prep = &mut s.prep;
        Prep::xqs(&mut prep.hs, ni);
        Prep::xqs(&mut prep.hq, ni);
        let hs_p: Vec<SendPtr> = prep.hs[..ni].iter_mut().map(|x| SendPtr(x.f_mut(2 * d).as_mut_ptr())).collect();
        let hq_p: Vec<SendPtr> = prep.hq[..ni].iter_mut().map(|x| SendPtr(x.f_mut(r).as_mut_ptr())).collect();
        Prep::flat(&mut prep.h64, ni * r);
        let h64 = SendPtr(prep.h64.as_mut_ptr());
        let hs: &[Xq] = &prep.hs[..ni];
        let hq: &[Xq] = &prep.hq[..ni];
        let pool = &s.pool;
        let n = pool.threads();
        let bar = SpinBarrier::new(n);
        let any_norm = io.iter().any(|x| x.norm_w.is_some());
        let eps = self.cfg.eps;
        // Only thread 0 (the caller, which owns the sub-op timer) touches `st`.
        let stp = SendMut(st as *mut Option<std::time::Instant>);
        let job = |th: usize| unsafe {
            let mut tl = if th == 0 { (*stp.get()).take() } else { None };
            // A: h = [rms(cur); rms(msg)] for every (controller, token), one half per item.
            let (a0, a1) = Pool::range(ni * 2, n, th, 1);
            for it in a0..a1 {
                let (i, half) = (it / 2, it % 2);
                if it + 1 < a1 {
                    let nx = it + 1;
                    let p = if nx % 2 == 0 { io[nx / 2].cur as *const f32 } else { io[nx / 2].msg };
                    crate::pool::prefetch(p as *const u8, d * 4);
                }
                let src = if half == 0 { io[i].cur as *const f32 } else { io[i].msg };
                let dst = std::slice::from_raw_parts_mut(hs_p[i].get().add(half * d), d);
                rms_norm(std::slice::from_raw_parts(src, d), None, 1e-6, dst);
            }
            bar.wait();
            sub::lap(&mut tl, sb);
            // B: h64 = D h, rows split like pmm (whole matrix on thread 0 below 16 rows).
            let (b0, b1) = if r < 16 { if th == 0 { (0, r) } else { (0, 0) } } else { Pool::range(r, n, th, if r % 8 == 0 { 8 } else { 1 }) };
            if b0 < b1 {
                for k in 0..nk {
                    let base = h64.get().add(k * nt * r);
                    ctrl_gemm(&l.loop_down[ms[k]], &hs[k * nt..(k + 1) * nt], base.add(b0), r, b0, b1, nt == 1);
                    for t in 0..nt {
                        let i = k * nt + t;
                        std::ptr::copy_nonoverlapping(base.add(t * r + b0), hq_p[i].get().add(b0), b1 - b0);
                    }
                }
            }
            bar.wait();
            sub::lap(&mut tl, sb + 1);
            // C: gain / forget rows, then the combine on those rows while they are in cache.
            // Rows go in blocks of ctrl_rb(nt), and the next block's weight rows are
            // prefetched before this block's tanh. (Measured at decode, the tanh still mostly
            // adds to the weight stream rather than hiding under it; see the w13 report.)
            let (c0, c1) = Pool::range(d, n, th, 8);
            let rb = ctrl_rb(nt);
            // This thread's gain / forget for one block of rows, every (controller, token):
            // item i, row r at [i * rb + r - b0]. Small and reused, so it stays in cache and
            // is never written back as a whole-model-width buffer would be.
            let mut gf = vec![0f32; 2 * ni * rb];
            let (gain, forget) = gf.split_at_mut(ni * rb);
            let (gain, forget) = (gain.as_mut_ptr(), forget.as_mut_ptr());
            let mut b0 = c0;
            if b0 < c1 {
                prefetch_ctrl_rows(l, ms, b0, (b0 + rb).min(c1));
            }
            while b0 < c1 {
                let b1 = (b0 + rb).min(c1);
                prefetch_ctrl_rows(l, ms, b1, (b1 + rb).min(c1));
                let b2 = (b1 + rb).min(c1);
                if b1 < b2 {
                    // The next block's cur / msg rows of every item (strided short runs).
                    for x in io.iter() {
                        crate::pool::prefetch(x.cur.add(b1) as *const u8, (b2 - b1) * 4);
                        crate::pool::prefetch(x.msg.add(b1) as *const u8, (b2 - b1) * 4);
                    }
                }
                for k in 0..nk {
                    let m = ms[k];
                    let xs = &hq[k * nt..(k + 1) * nt];
                    ctrl_gemm(&l.loop_gain[m], xs, gain.add(k * nt * rb), rb, b0, b1, nt == 1);
                    ctrl_gemm(&l.loop_forget[m], xs, forget.add(k * nt * rb), rb, b0, b1, nt == 1);
                }
                for i in 0..ni {
                    let g = gain.add(i * rb);
                    let f = forget.add(i * rb);
                    let c = io[i].cur;
                    let msg = io[i].msg;
                    // in place over cur: (1 - tanh(f)) * cur + tanh(g) * msg (vector tanh on the cluster)
                    crate::vmath::ctrl_combine_hot(f, g, c.add(b0), msg.add(b0), c.add(b0), b1 - b0);
                }
                b0 = b1;
            }
            sub::lap(&mut tl, sb + 2);
            if any_norm {
                bar.wait();
                // D: the norm that follows the controller, one (controller, token) per item.
                let (d0, d1) = Pool::range(ni, n, th, 1);
                for i in d0..d1 {
                    if let Some(w) = io[i].norm_w {
                        let out = io[i].norm_out;
                        if out == io[i].cur {
                            rms_norm_inplace(std::slice::from_raw_parts_mut(out, d), Some(w), eps);
                        } else {
                            rms_norm(std::slice::from_raw_parts(io[i].cur, d), Some(w), eps, std::slice::from_raw_parts_mut(out, d));
                        }
                    }
                }
            }
            if th == 0 {
                sub::lap(&mut tl, sb + 3);
                *stp.get() = tl;
            }
        };
        if n <= 1 {
            job(0);
        } else {
            pool.run(job);
        }
    }

    /// Run one token of slot 0 at its current position.
    pub fn step(&self, token: u32, s: &mut Session, comm: &mut dyn Comm, want_logits: bool) -> StepOut {
        self.step_batch(&[token], s, comm, want_logits)
    }

    /// Run consecutive tokens of slot 0; logits (if wanted) are for the last token.
    /// Each layer pass costs two all-reduces for the whole batch.
    pub fn step_batch(&self, tokens: &[u32], s: &mut Session, comm: &mut dyn Comm, want_logits: bool) -> StepOut {
        self.step_batch_t(tokens, s, comm, want_logits, None)
    }

    /// As step_batch; with `targets`, also returns log p(targets[t]) after each token t
    /// (targets[t] == u32::MAX skips that position). Used for perplexity.
    pub fn step_batch_t(&self, tokens: &[u32], s: &mut Session, comm: &mut dyn Comm, want_logits: bool, targets: Option<&[u32]>) -> StepOut {
        s.ensure_slot0(self);
        self.forward(&[BatchEntry { slot: 0, tokens: tokens.to_vec(), want_logits, verify: false }], s, comm, targets)
    }

    /// One mixed step. Entries are sorted by slot; each entry is contiguous tokens of one sequence.
    /// Weight-heavy work (pmm, moe, controllers) is batched across every token. Logits are produced
    /// for the last token of each entry that asks. Two all-reduces per layer for the whole step.
    pub fn step_mixed(&self, entries: &[BatchEntry], s: &mut Session, comm: &mut dyn Comm) -> StepOut {
        self.forward(entries, s, comm, None)
    }

    /// [`Weights::forward_inner`], plus one `stepprof` line per step on every rank when
    /// `QUILL_STEP_PROF=1` (bench helper: wall ms, the phase deltas of this step and the wall
    /// time of its overlapped all-reduces, keyed by
    /// the first entry's start position, so `tools/stepprof.py` can profile any position range,
    /// e.g. new tokens appended to a cached context, on any rank's log). Timing only.
    fn forward(&self, entries_in: &[BatchEntry], s: &mut Session, comm: &mut dyn Comm, targets: Option<&[u32]>) -> StepOut {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| std::env::var("QUILL_STEP_PROF").map(|v| v == "1").unwrap_or(false));
        if !on {
            return self.forward_inner(entries_in, s, comm, targets);
        }
        let pos0 = entries_in.iter().find(|e| !e.tokens.is_empty()).map(|e| s.pos_of(e.slot)).unwrap_or(0);
        let nt: usize = entries_in.iter().map(|e| e.tokens.len()).sum();
        // w30: the sub-op laps of the replicated phases run on every rank's thread while
        // the per-step profile is on, with minor page faults charged per sub-op.
        sub::set(true);
        sub::set_faults(true);
        let p0 = s.prof;
        let ar0 = super::attention::ar_wall();
        let (sns0, scalls0) = sub::snap();
        let sf0 = sub::faults();
        let flt0 = sub::minflt();
        let t0 = std::time::Instant::now();
        let out = self.forward_inner(entries_in, s, comm, targets);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let ar1 = super::attention::ar_wall();
        let flt1 = sub::minflt();
        let (sns1, scalls1) = sub::snap();
        let sf1 = sub::faults();
        let mut line = format!("stepprof rank={} pos0={pos0} n={nt} ms={ms:.3}", self.rank);
        for i in 0..p0.len() {
            line.push_str(&format!(" p{i}={:.3}", (s.prof[i] - p0[i]) as f64 / 1e6));
        }
        // Overlapped all-reduces of the split path: their own wall time (side thread), count.
        line.push_str(&format!(" ar_ms={:.3} ar_n={}", (ar1.0 - ar0.0) as f64 / 1e6, ar1.1 - ar0.1));
        // Sub-ops (ms, calls, minor faults) and the step's minor faults (whole process).
        line.push_str(&format!(" minflt={}", flt1.saturating_sub(flt0)));
        for i in 0..sub::N {
            let c = scalls1[i] - scalls0[i];
            if c > 0 {
                line.push_str(&format!(" s{i}={:.3}/{c}/{}", (sns1[i] - sns0[i]) as f64 / 1e6, sf1[i] - sf0[i]));
            }
        }
        eprintln!("{line}");
        out
    }

    fn forward_inner(&self, entries_in: &[BatchEntry], s: &mut Session, comm: &mut dyn Comm, targets: Option<&[u32]>) -> StepOut {
        let mut entries: Vec<BatchEntry> = entries_in.iter().filter(|e| !e.tokens.is_empty()).cloned().collect();
        // Canonical order: slot ascending. Per-token math does not depend on other sequences;
        // the order is fixed so summation stays reproducible.
        entries.sort_by_key(|e| e.slot);
        if entries.is_empty() {
            return empty_out();
        }
        debug_assert!(targets.is_none() || entries.len() == 1);
        for w in entries.windows(2) {
            assert!(w[0].slot != w[1].slot, "duplicate slot {} in one step", w[0].slot);
        }
        let c = &self.cfg;
        let d = c.n_embd;
        let mut flat: Vec<Item> = Vec::new();
        for (ei, e) in entries.iter().enumerate() {
            let start = s.pos_of(e.slot);
            for (k, &id) in e.tokens.iter().enumerate() {
                flat.push(Item { slot: e.slot, pos: start + k, which: k, entry: ei, id });
            }
        }
        for e in &entries {
            s.seq_mut(e.slot).begin_step(e.tokens.len());
        }
        let nt = flat.len();
        let dump = s.dump && self.rank == 0 && nt == 1;
        crate::diag::begin_step(c.n_layer);
        s.pool.set_active(if nt == 1 { s.threads_decode } else { s.threads_batch });
        let mut tk0 = std::time::Instant::now();
        let mut toks: Vec<Tok> = (0..nt).map(|_| Tok { cur: vec![0f32; d], ..Default::default() }).collect();
        {
            Prep::flat(&mut s.prep.cn, nt * d);
            let rp = SendPtr(s.prep.cn.as_mut_ptr());
            let tp = SendMut(toks.as_mut_ptr());
            let emb = &self.tok_embd;
            let norm = &self.tok_norm;
            let eps = c.eps;
            let pool = &s.pool;
            par_tok(pool, nt, &|t| unsafe {
                let row = std::slice::from_raw_parts_mut(rp.get().add(t * d), d);
                dequant_row(emb.fmt, emb.row(flat[t].id as usize), row);
                if dump && t == 0 {
                    summary("embd", -1, row);
                }
                rms_norm(row, Some(norm), eps, &mut (*tp.get().add(t)).cur);
            });
        }
        let n_core = if c.loop_passes > 1 { c.loop_end - c.loop_start } else { 0 };
        tick(&mut s.prof, 0, &mut tk0);
        // Reused across layer passes. The controller GEMM scratch lives on `s.prep`.
        let mut inputs: Vec<[Vec<f32>; 3]> = (0..nt).map(|_| [vec![0f32; d], vec![0f32; d], vec![0f32; d]]).collect();
        let mut msg_buf: Vec<[Vec<f32>; 4]> = (0..nt).map(|_| [vec![0f32; d], vec![0f32; d], vec![0f32; d], vec![0f32; d]]).collect();
        let mut xm: Vec<Vec<f32>> = (0..nt).map(|_| vec![0f32; d]).collect();
        let mut xn: Vec<Vec<f32>> = (0..nt).map(|_| vec![0f32; d]).collect();
        // One flag read. While capture is off the layer loop only tests this bool.
        let cap_feat = s.feat.capture();
        // nt >= 32 and more than one rank: two micro-batches. A's all-reduce runs on a
        // side thread while B's GEMM uses the pool, and the reverse. Decode (nt == 1) and
        // short steps stay on the loop below, unchanged. Feature capture on the split path
        // only writes the store; the micro-batch math is the same either way.
        let mut spec_tick = s.spec_time.then(std::time::Instant::now);
        let mut sx = StepScratch::new(nt);
        if Self::split_layers(nt, comm.size()) {
            self.layers_split(s, comm, &flat, &mut toks, &mut inputs, &mut msg_buf, &mut xm, &mut xn, &mut sx);
            tk0 = std::time::Instant::now();
        } else { for il in 0..c.n_layer {
            let mut st = sub::start();
            let ip = c.loop_layer(il);
            let l = &self.layers[ip];
            let swa = c.swa[il];
            let mut have_msg = false;
            if n_core > 0 && c.is_core(ip) {
                let pass = (il - c.loop_start) / n_core;
                if ip == c.loop_start {
                    for tk in toks.iter_mut() {
                        if pass == 0 {
                            tk.prelude_blocks = tk.blocks.clone();
                            tk.prelude_cur = tk.cur.clone();
                        } else {
                            tk.bank = tk.blocks[tk.prelude_blocks.len() + 1..].to_vec();
                            tk.bank_last = std::mem::take(&mut tk.cur);
                            tk.blocks = tk.prelude_blocks.clone();
                            tk.cur = tk.prelude_cur.clone();
                        }
                    }
                }
                sub::lap(&mut st, sub::RESTORE);
                if pass > 0 {
                    have_msg = true;
                    self.msg_mix_range(s, &toks, &mut msg_buf, ip, 0, nt, &mut sx);
                    sub::lap(&mut st, sub::MSG_MIX);
                    if crate::diag::on() {
                        for t in 0..nt {
                            for k in 0..4 {
                                crate::diag::fold(il, crate::diag::MSG + k, t, &msg_buf[t][k]);
                            }
                        }
                    }
                }
            }
            // Layer input, after the loop restore and before this layer mixes or writes `cur`.
            // Visits 5, 23 and 41 are recorded here. Id `n_layer` is the post-norm state below.
            // Draft columns are recorded too: rollback drops positions that were not committed,
            // and the next DSpark anchor is the last committed token (often an accepted draft).
            self.capture_inputs(s, &flat, &toks, il, 0, nt);
            sub::lap(&mut st, sub::CAPTURE);
            if crate::diag::on() {
                for t in 0..nt {
                    crate::diag::fold(il, crate::diag::CUR_IN, t, &toks[t].cur);
                }
            }
            let grouped = have_msg && self.group_ok(ip, &[0, 1, 2]);
            let fused = grouped && sx.w30;
            // w30 plain passes: the mix pass also applies the attention norms.
            let mut normed = self.attn_mix_range(s, &toks, &mut inputs, ip, swa, have_msg, fused, 0, nt, &mut sx);
            sub::lap(&mut st, if have_msg { sub::ATTN_MIX_CTRL } else { sub::ATTN_MIX });
            if crate::diag::on() {
                for t in 0..nt {
                    crate::diag::fold(il, crate::diag::MIXED0, t, &inputs[t][0]);
                }
            }
            // On loop passes the fused controller job also applies the attention norms.
            if grouped {
                let shared = fused && swa && l.attn_res_query.is_some();
                let io = self.attn_ctrl_io(ip, swa, shared, &mut inputs, &msg_buf, &sx.sc, 0, nt);
                if fused {
                    self.control_group(ip, &[0, 1, 2], nt, &io, s, sub::A_CTRL, &mut st);
                } else {
                    self.control_group_ref(ip, &[0, 1, 2], nt, &io, s, sub::A_CTRL, &mut st);
                }
                normed = true;
            } else if have_msg {
                for j in 0..3 {
                    {
                        let curs: Vec<&[f32]> = inputs.iter().map(|i| i[j].as_slice()).collect();
                        let mref: Vec<&[f32]> = msg_buf.iter().map(|m| m[j].as_slice()).collect();
                        self.control_batch(ip, &curs, &mref, j, s, sub::A_CTRL, &mut st);
                    }
                    for t in 0..nt {
                        std::mem::swap(&mut inputs[t][j], &mut s.prep.ctrl_out[t]);
                    }
                }
            }
            if !normed {
                let eps = c.eps;
                let an = l.attn_norm.as_deref();
                let qn = l.q_norm.as_deref();
                let kn = l.k_norm.as_deref();
                let vn = l.v_norm.as_deref();
                let iptr = SendMut(inputs.as_mut_ptr());
                let pool = &s.pool;
                par_tok(pool, nt, &|t| unsafe {
                    let inp = &mut *iptr.get().add(t);
                    if swa {
                        let an = an.unwrap();
                        if have_msg {
                            for j in 0..3 {
                                rms_norm_inplace(&mut inp[j], Some(an), eps);
                            }
                        } else {
                            rms_norm_inplace(&mut inp[0], Some(an), eps);
                            copy_first(inp);
                        }
                    } else {
                        rms_norm_inplace(&mut inp[0], Some(qn.unwrap()), eps);
                        rms_norm_inplace(&mut inp[1], Some(kn.unwrap()), eps);
                        rms_norm_inplace(&mut inp[2], Some(vn.unwrap()), eps);
                    }
                });
            }
            sub::lap(&mut st, sub::ATTN_NORM);
            if dump {
                summary("attn_norm", il as isize, &inputs[0][0]);
            }
            tick(&mut s.prof, 1, &mut tk0);
            let meta: Vec<AttnTok> = flat.iter().map(|it| AttnTok { slot: it.slot, pos: it.pos, which: it.which }).collect();
            if crate::diag::on() {
                for t in 0..nt {
                    for k in 0..3 {
                        crate::diag::fold(il, crate::diag::ATTN_IN + k, t, &inputs[t][k]);
                    }
                }
            }
            // attention_batch all-reduces wo (destination-ordered ar_send, ar_finish inside).
            let attn = self.attention_batch(il, l, &inputs, &meta, s, comm);
            if crate::diag::on() {
                for t in 0..nt {
                    crate::diag::fold(il, crate::diag::ATTN_RED, t, &attn[t * d..(t + 1) * d]);
                }
            }
            tk0 = std::time::Instant::now();
            let mut st = sub::start();
            let mut produced = vec![vec![0f32; d]; nt];
            sub::lap(&mut st, sub::ALLOC);
            {
                let pool = &s.pool;
                let slots = &mut s.slots;
                let mut t = 0;
                while t < nt {
                    let slot = flat[t].slot;
                    let mut t1 = t + 1;
                    while t1 < nt && flat[t1].slot == slot {
                        t1 += 1;
                    }
                    let ins: Vec<&[f32]> = (t..t1).map(|i| &attn[i * d..(i + 1) * d]).collect();
                    let seq = slots[slot as usize].as_mut().unwrap();
                    seq.conv_attn_batch(il, flat[t].which, &ins, &l.attn_post_conv, pool, &mut produced[t..t1]);
                    t = t1;
                }
            }
            sub::lap(&mut st, sub::POST_ATTN_CONV);
            if ip % c.block_size == 0 {
                push_blocks(&s.pool, &mut toks[..], &mut produced[..], 0, sx.w30);
                if dump {
                    summary("attn_out", il as isize, &toks[0].cur);
                }
            } else {
                resid_add(&s.pool, &mut toks[..], &produced[..], 0);
                if dump {
                    summary("attn_out", il as isize, &produced[0]);
                }
            }
            sub::lap(&mut st, sub::POST_ATTN_RESID);
            if crate::diag::on() {
                for t in 0..nt {
                    crate::diag::fold(il, crate::diag::CUR_ATTN, t, &toks[t].cur);
                }
            }
            tick(&mut s.prof, 6, &mut tk0);
            let grouped = have_msg && self.group_ok(ip, &[3]);
            let fused = grouped && sx.w30;
            // w30 plain passes: the mix pass also writes `xn`.
            let mut normed = self.ffn_mix_range(s, &toks, &mut xm, &mut xn, ip, have_msg, fused, 0, nt, &mut sx);
            sub::lap(&mut st, if have_msg { sub::FFN_MIX_CTRL } else { sub::FFN_MIX });
            // On loop passes the fused controller job also writes `xn` (ffn_norm).
            if grouped {
                let io = self.ffn_ctrl_io(ip, &mut xm, &mut xn, &msg_buf, &sx.sc, 0, nt);
                if fused {
                    self.control_group(ip, &[3], nt, &io, s, sub::F_CTRL, &mut st);
                } else {
                    self.control_group_ref(ip, &[3], nt, &io, s, sub::F_CTRL, &mut st);
                }
                normed = true;
            } else if have_msg {
                {
                    let curs: Vec<&[f32]> = xm.iter().map(|x| x.as_slice()).collect();
                    let mref: Vec<&[f32]> = msg_buf.iter().map(|m| m[3].as_slice()).collect();
                    self.control_batch(ip, &curs, &mref, 3, s, sub::F_CTRL, &mut st);
                }
                for t in 0..nt {
                    std::mem::swap(&mut xm[t], &mut s.prep.ctrl_out[t]);
                }
            }
            if !normed {
                let fw = l.ffn_norm.as_slice();
                let eps = c.eps;
                let xp = SendMut(xm.as_ptr() as *mut Vec<f32>);
                let np = SendMut(xn.as_mut_ptr());
                let pool = &s.pool;
                par_tok(pool, nt, &|t| unsafe {
                    rms_norm(&*xp.get().add(t), Some(fw), eps, &mut *np.get().add(t));
                });
            }
            sub::lap(&mut st, sub::FFN_NORM);
            if dump {
                summary("ffn_inp", il as isize, &toks[0].cur);
                summary("ffn_norm", il as isize, &xn[0]);
            }
            tick(&mut s.prof, 7, &mut tk0);
            if crate::diag::on() {
                for t in 0..nt {
                    crate::diag::fold(il, crate::diag::XN, t, &xn[t]);
                }
            }
            // moe_batch all-reduces the down projection (destination-ordered ar_send, ar_finish inside).
            let moe = self.moe_batch(il, l, &xn, s, comm);
            if crate::diag::on() {
                for t in 0..nt {
                    crate::diag::fold(il, crate::diag::MOE_RED, t, &moe[t * d..(t + 1) * d]);
                }
            }
            tk0 = std::time::Instant::now();
            let mut st = sub::start();
            {
                let pool = &s.pool;
                let slots = &mut s.slots;
                let mut t = 0;
                while t < nt {
                    let slot = flat[t].slot;
                    let mut t1 = t + 1;
                    while t1 < nt && flat[t1].slot == slot {
                        t1 += 1;
                    }
                    let ins: Vec<&[f32]> = (t..t1).map(|i| &moe[i * d..(i + 1) * d]).collect();
                    let seq = slots[slot as usize].as_mut().unwrap();
                    seq.conv_ffn_batch(il, flat[t].which, &ins, &l.ffn_post_conv, pool, &mut produced[t..t1]);
                    t = t1;
                }
            }
            sub::lap(&mut st, sub::POST_FFN_CONV);
            {
                let tp = SendMut(toks.as_mut_ptr());
                let pp: Vec<&[f32]> = produced.iter().map(|r| r.as_slice()).collect();
                let pool = &s.pool;
                par_tok(pool, nt, &|t| unsafe {
                    add_assign(&mut (*tp.get().add(t)).cur, pp[t]);
                });
            }
            sub::lap(&mut st, sub::POST_FFN_ADD);
            if dump {
                summary("ffn_out", il as isize, &produced[0]);
                summary("l_out", il as isize, &toks[0].cur);
            }
        } }
        tick(&mut s.prof, 11, &mut tk0);
        if crate::diag::on() {
            for t in 0..nt {
                crate::diag::fold(c.n_layer - 1, crate::diag::STAGES, t, &toks[t].cur);
            }
            crate::diag::emit_step(self.rank, flat[0].pos, nt, comm);
        }
        // Same point as `t_layer_inp[n_layer]`: mix with output_res_query, then RMSNorm.
        // The normed vector is stored and not written back, so logits stay unchanged.
        if cap_feat && s.feat.wants(c.n_layer) {
            let q = self.output_res_query.as_slice();
            let nw = self.output_norm.as_slice();
            let eps = c.eps;
            let nlayer = c.n_layer;
            let feat_t = s.spec_time.then(std::time::Instant::now);
            for t in 0..nt {
                let xo = mix(&toks[t].blocks, &toks[t].cur, q, 1).pop().unwrap();
                let mut xn = vec![0f32; d];
                rms_norm(&xo, Some(nw), eps, &mut xn);
                s.feat.record(flat[t].slot, flat[t].pos, nlayer, &xn);
            }
            if let Some(feat_t) = feat_t {
                s.spec_feat_ns += feat_t.elapsed().as_nanos() as u64;
            }
        }
        for e in &entries {
            s.seq_mut(e.slot).push_tokens(&e.tokens);
        }
        if let Some(tg) = targets {
            return self.score(&toks, tg, s, comm);
        }
        // Verify entries want an argmax at every position. No verify flag: this block
        // does not run and does not add a collective, so a normal step is unchanged.
        // Everything up to the head is the forward; verify_bests and/or logits are the head.
        if s.spec_time && (entries.iter().any(|e| e.verify) || entries.iter().any(|e| e.want_logits)) {
            if let Some(t) = spec_tick.take() {
                s.spec_fwd_ns += t.elapsed().as_nanos() as u64;
            }
            spec_tick = Some(std::time::Instant::now());
        }
        let mut verify_pos: Vec<(u32, Vec<(f32, u32)>)> = Vec::new();
        if entries.iter().any(|e| e.verify) {
            let mut picked: Vec<&Tok> = Vec::new();
            let mut spans: Vec<(u32, usize)> = Vec::new();
            for (ei, e) in entries.iter().enumerate() {
                if !e.verify {
                    continue;
                }
                let begin = picked.len();
                for (i, it) in flat.iter().enumerate() {
                    if it.entry == ei {
                        picked.push(&toks[i]);
                    }
                }
                spans.push((e.slot, begin));
            }
            let bests = self.verify_bests(&picked, s, comm);
            for (j, span) in spans.iter().enumerate() {
                let begin = span.1;
                let end = spans.get(j + 1).map(|s| s.1).unwrap_or(picked.len());
                verify_pos.push((span.0, bests[begin..end].to_vec()));
            }
        }
        let wanted: Vec<(u32, usize)> = entries
            .iter()
            .enumerate()
            .filter(|(_, e)| e.want_logits)
            .map(|(ei, e)| {
                let idx = flat.iter().rposition(|it| it.entry == ei).unwrap();
                (e.slot, idx)
            })
            .collect();
        if wanted.is_empty() {
            if let Some(t) = spec_tick.take() {
                s.spec_head_ns += t.elapsed().as_nanos() as u64;
            }
            if verify_pos.is_empty() {
                return empty_out();
            }
            let per_seq: Vec<SeqLogits> = verify_pos
                .into_iter()
                .map(|(slot, pb)| {
                    let best = pb.last().copied().unwrap_or((f32::NEG_INFINITY, 0));
                    SeqLogits { slot, best, cands: Vec::new(), local_logits: Vec::new(), pos_best: pb }
                })
                .collect();
            let first = &per_seq[0];
            return StepOut { best: first.best, cands: first.cands.clone(), logps: Vec::new(), local_logits: first.local_logits.clone(), per_seq };
        }
        let mut per_seq = if wanted.len() == 1 {
            let (slot, idx) = wanted[0];
            let greedy = s.greedy_head && nt == 1 && targets.is_none();
            let o = self.logits(std::slice::from_ref(&toks[idx]), s, comm, dump, tk0, greedy);
            let pack = SeqLogits { slot, best: o.best, cands: o.cands.clone(), local_logits: o.local_logits.clone(), pos_best: Vec::new() };
            s.seq_mut(slot).set_tail(pack.cands.clone());
            vec![pack]
        } else {
            let picked: Vec<&Tok> = wanted.iter().map(|&(_, idx)| &toks[idx]).collect();
            let packs = self.logits_many(&picked, s, comm, tk0);
            wanted
                .iter()
                .zip(packs)
                .map(|(&(slot, _), p)| {
                    s.seq_mut(slot).set_tail(p.cands.clone());
                    SeqLogits { slot, best: p.best, cands: p.cands, local_logits: p.local_logits, pos_best: Vec::new() }
                })
                .collect()
        };
        if let Some(t) = spec_tick.take() {
            s.spec_head_ns += t.elapsed().as_nanos() as u64;
        }
        if !verify_pos.is_empty() {
            for (slot, pb) in verify_pos {
                if let Some(p) = per_seq.iter_mut().find(|p| p.slot == slot) {
                    p.pos_best = pb;
                } else {
                    let best = pb.last().copied().unwrap_or((f32::NEG_INFINITY, 0));
                    per_seq.push(SeqLogits { slot, best, cands: Vec::new(), local_logits: Vec::new(), pos_best: pb });
                }
            }
            per_seq.sort_by_key(|p| p.slot);
        }
        let first = &per_seq[0];
        StepOut { best: first.best, cands: first.cands.clone(), logps: Vec::new(), local_logits: first.local_logits.clone(), per_seq }
    }

    /// True when this logical layer consumes loop messages (pass > 0 of a core layer).
    fn have_msg_at(&self, il: usize) -> bool {
        let c = &self.cfg;
        let n_core = if c.loop_passes > 1 { c.loop_end - c.loop_start } else { 0 };
        if n_core == 0 {
            return false;
        }
        let ip = c.loop_layer(il);
        if !c.is_core(ip) {
            return false;
        }
        (il - c.loop_start) / n_core > 0
    }

/// Wide prefill (micro-batch overlap). Feature capture does not change the predicate:
/// the store write is off the math path, so a DSpark prompt stays on this path.
pub(crate) fn split_layers(nt: usize, nranks: usize) -> bool {
    nt >= 32 && nranks > 1
}

    /// Layer-input features for tokens `[start, end)`. Writes the store only; `cur` is unchanged,
    /// so a split prefill stays bit-identical to the serial loop. Rollback drops positions that
    /// the spec loop does not commit, including rejected draft columns.
    fn capture_inputs(&self, s: &mut Session, flat: &[Item], toks: &[Tok], il: usize, start: usize, end: usize) {
        if !(s.feat.capture() && s.feat.wants(il)) {
            return;
        }
        let feat_t = s.spec_time.then(std::time::Instant::now);
        for t in start..end {
            s.feat.record(flat[t].slot, flat[t].pos, il, &toks[t].cur);
        }
        if let Some(feat_t) = feat_t {
            s.spec_feat_ns += feat_t.elapsed().as_nanos() as u64;
        }
    }

    /// Loop restore, depth mix, controllers and attention norms for tokens `[start, end)`.
    /// Same per-token math as the serial layer loop. Tokens outside the range are left alone.
    #[allow(clippy::too_many_arguments)]
    fn prep_range(
        &self,
        s: &mut Session,
        toks: &mut [Tok],
        inputs: &mut [[Vec<f32>; 3]],
        msg_buf: &mut [[Vec<f32>; 4]],
        il: usize,
        start: usize,
        end: usize,
        flat: &[Item],
        sx: &mut StepScratch,
    ) {
        let c = &self.cfg;
        let n = end - start;
        let n_core = if c.loop_passes > 1 { c.loop_end - c.loop_start } else { 0 };
        let ip = c.loop_layer(il);
        let swa = c.swa[il];
        let mut have_msg = false;
        let mut st = sub::start();
        if n_core > 0 && c.is_core(ip) {
            let pass = (il - c.loop_start) / n_core;
            if ip == c.loop_start {
                for t in start..end {
                    let tk = &mut toks[t];
                    if pass == 0 {
                        tk.prelude_blocks = tk.blocks.clone();
                        tk.prelude_cur = tk.cur.clone();
                    } else {
                        tk.bank = tk.blocks[tk.prelude_blocks.len() + 1..].to_vec();
                        tk.bank_last = std::mem::take(&mut tk.cur);
                        tk.blocks = tk.prelude_blocks.clone();
                        tk.cur = tk.prelude_cur.clone();
                    }
                }
            }
            sub::lap(&mut st, sub::RESTORE);
            if pass > 0 {
                have_msg = true;
                self.msg_mix_range(s, toks, msg_buf, ip, start, end, sx);
                sub::lap(&mut st, sub::MSG_MIX);
                if crate::diag::on() {
                    for t in start..end {
                        for k in 0..4 {
                            crate::diag::fold(il, crate::diag::MSG + k, t, &msg_buf[t][k]);
                        }
                    }
                }
            }
        }
        // After the loop restore, before this range mixes or writes `cur`. Same point as the
        // serial layer loop.
        self.capture_inputs(s, flat, toks, il, start, end);
        sub::lap(&mut st, sub::CAPTURE);
        if crate::diag::on() {
            for t in start..end {
                crate::diag::fold(il, crate::diag::CUR_IN, t, &toks[t].cur);
            }
        }
        let grouped = have_msg && self.group_ok(ip, &[0, 1, 2]);
        let fused = grouped && sx.w30;
        let mut normed = self.attn_mix_range(s, toks, inputs, ip, swa, have_msg, fused, start, end, sx);
        sub::lap(&mut st, if have_msg { sub::ATTN_MIX_CTRL } else { sub::ATTN_MIX });
        if crate::diag::on() {
            for t in start..end {
                crate::diag::fold(il, crate::diag::MIXED0, t, &inputs[t][0]);
            }
        }
        if grouped {
            let shared = fused && swa && self.layers[ip].attn_res_query.is_some();
            let io = self.attn_ctrl_io(ip, swa, shared, inputs, msg_buf, &sx.sc, start, end);
            if fused {
                self.control_group(ip, &[0, 1, 2], n, &io, s, sub::A_CTRL, &mut st);
            } else {
                self.control_group_ref(ip, &[0, 1, 2], n, &io, s, sub::A_CTRL, &mut st);
            }
            normed = true;
        } else if have_msg {
            for j in 0..3 {
                let curs: Vec<&[f32]> = (start..end).map(|t| inputs[t][j].as_slice()).collect();
                let mref: Vec<&[f32]> = (start..end).map(|t| msg_buf[t][j].as_slice()).collect();
                self.control_batch(ip, &curs, &mref, j, s, sub::A_CTRL, &mut st);
                for (u, t) in (start..end).enumerate() {
                    std::mem::swap(&mut inputs[t][j], &mut s.prep.ctrl_out[u]);
                }
            }
        }
        if !normed {
            let l = &self.layers[ip];
            let eps = c.eps;
            let an = l.attn_norm.as_deref();
            let qn = l.q_norm.as_deref();
            let kn = l.k_norm.as_deref();
            let vn = l.v_norm.as_deref();
            let iptr = SendMut(inputs.as_mut_ptr());
            let pool = &s.pool;
            par_tok(pool, n, &|u| unsafe {
                let inp = &mut *iptr.get().add(start + u);
                if swa {
                    let an = an.unwrap();
                    if have_msg {
                        for j in 0..3 {
                            rms_norm_inplace(&mut inp[j], Some(an), eps);
                        }
                    } else {
                        rms_norm_inplace(&mut inp[0], Some(an), eps);
                        copy_first(inp);
                    }
                } else {
                    rms_norm_inplace(&mut inp[0], Some(qn.unwrap()), eps);
                    rms_norm_inplace(&mut inp[1], Some(kn.unwrap()), eps);
                    rms_norm_inplace(&mut inp[2], Some(vn.unwrap()), eps);
                }
            });
        }
        sub::lap(&mut st, sub::ATTN_NORM);
    }

    #[allow(clippy::too_many_arguments)]
    fn front_and_attn(
        &self,
        s: &mut Session,
        flat: &[Item],
        toks: &mut [Tok],
        inputs: &mut [[Vec<f32>; 3]],
        msg_buf: &mut [[Vec<f32>; 4]],
        il: usize,
        start: usize,
        end: usize,
        sx: &mut StepScratch,
    ) -> Vec<f32> {
        let mut tk = std::time::Instant::now();
        self.prep_range(s, toks, inputs, msg_buf, il, start, end, flat, sx);
        tick(&mut s.prof, 1, &mut tk);
        let ip = self.cfg.loop_layer(il);
        let meta: Vec<AttnTok> = flat[start..end]
            .iter()
            .map(|it| AttnTok { slot: it.slot, pos: it.pos, which: it.which })
            .collect();
        if crate::diag::on() {
            for t in start..end {
                for k in 0..3 {
                    crate::diag::fold(il, crate::diag::ATTN_IN + k, t, &inputs[t][k]);
                }
            }
        }
        let l = &self.layers[ip];
        self.attention_local(il, l, &inputs[start..end], &meta, s)
    }

    /// Post-attention conv and residual, then FFN prep. `attn` is the reduced micro-batch.
    #[allow(clippy::too_many_arguments)]
    fn absorb_attn(&self, s: &mut Session, flat: &[Item], toks: &mut [Tok], il: usize, start: usize, end: usize, attn: &[f32], sx: &mut StepScratch) {
        let c = &self.cfg;
        let d = c.n_embd;
        let n = end - start;
        let ip = c.loop_layer(il);
        let mut tk = std::time::Instant::now();
        let mut st = sub::start();
        if crate::diag::on() {
            for u in 0..n {
                crate::diag::fold(il, crate::diag::ATTN_RED, start + u, &attn[u * d..(u + 1) * d]);
            }
        }
        let mut produced = sx.take(n, d);
        sub::lap(&mut st, sub::ALLOC);
        {
            let l = &self.layers[ip];
            let pool = &s.pool;
            let slots = &mut s.slots;
            let mut u = 0;
            while u < n {
                let t = start + u;
                let slot = flat[t].slot;
                let mut u1 = u + 1;
                while u1 < n && flat[start + u1].slot == slot {
                    u1 += 1;
                }
                let ins: Vec<&[f32]> = (u..u1).map(|i| &attn[i * d..(i + 1) * d]).collect();
                let seq = slots[slot as usize].as_mut().unwrap();
                seq.conv_attn_batch(il, flat[t].which, &ins, &l.attn_post_conv, pool, &mut produced[u..u1]);
                u = u1;
            }
        }
        sub::lap(&mut st, sub::POST_ATTN_CONV);
        if ip % c.block_size == 0 {
            push_blocks(&s.pool, toks, &mut produced[..], start, sx.w30);
        } else {
            resid_add(&s.pool, toks, &produced[..], start);
        }
        sx.give(produced);
        sub::lap(&mut st, sub::POST_ATTN_RESID);
        if crate::diag::on() {
            for t in start..end {
                crate::diag::fold(il, crate::diag::CUR_ATTN, t, &toks[t].cur);
            }
        }
        tick(&mut s.prof, 6, &mut tk);
    }

    #[allow(clippy::too_many_arguments)]
    fn ffn_prep_range(
        &self,
        s: &mut Session,
        toks: &mut [Tok],
        msg_buf: &[[Vec<f32>; 4]],
        xm: &mut [Vec<f32>],
        xn: &mut [Vec<f32>],
        il: usize,
        start: usize,
        end: usize,
        sx: &mut StepScratch,
    ) {
        let c = &self.cfg;
        let n = end - start;
        let ip = c.loop_layer(il);
        let have_msg = self.have_msg_at(il);
        let mut tk = std::time::Instant::now();
        let mut st = sub::start();
        let grouped = have_msg && self.group_ok(ip, &[3]);
        let fused = grouped && sx.w30;
        let mut normed = self.ffn_mix_range(s, toks, xm, xn, ip, have_msg, fused, start, end, sx);
        sub::lap(&mut st, if have_msg { sub::FFN_MIX_CTRL } else { sub::FFN_MIX });
        if grouped {
            let io = self.ffn_ctrl_io(ip, xm, xn, msg_buf, &sx.sc, start, end);
            if fused {
                self.control_group(ip, &[3], n, &io, s, sub::F_CTRL, &mut st);
            } else {
                self.control_group_ref(ip, &[3], n, &io, s, sub::F_CTRL, &mut st);
            }
            normed = true;
        } else if have_msg {
            let curs: Vec<&[f32]> = (start..end).map(|t| xm[t].as_slice()).collect();
            let mref: Vec<&[f32]> = (start..end).map(|t| msg_buf[t][3].as_slice()).collect();
            self.control_batch(ip, &curs, &mref, 3, s, sub::F_CTRL, &mut st);
            for (u, t) in (start..end).enumerate() {
                std::mem::swap(&mut xm[t], &mut s.prep.ctrl_out[u]);
            }
        }
        if !normed {
            let fw = self.layers[ip].ffn_norm.as_slice();
            let eps = c.eps;
            let xp = SendMut(xm.as_ptr() as *mut Vec<f32>);
            let np = SendMut(xn.as_mut_ptr());
            let pool = &s.pool;
            par_tok(pool, n, &|u| unsafe {
                rms_norm(&*xp.get().add(start + u), Some(fw), eps, &mut *np.get().add(start + u));
            });
        }
        sub::lap(&mut st, sub::FFN_NORM);
        tick(&mut s.prof, 7, &mut tk);
        if crate::diag::on() {
            for t in start..end {
                crate::diag::fold(il, crate::diag::XN, t, &xn[t]);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn post_and_moe(
        &self,
        s: &mut Session,
        flat: &[Item],
        toks: &mut [Tok],
        msg_buf: &[[Vec<f32>; 4]],
        xm: &mut [Vec<f32>],
        xn: &mut [Vec<f32>],
        il: usize,
        start: usize,
        end: usize,
        attn: &[f32],
        sx: &mut StepScratch,
    ) -> Vec<f32> {
        self.absorb_attn(s, flat, toks, il, start, end, attn, sx);
        self.ffn_prep_range(s, toks, msg_buf, xm, xn, il, start, end, sx);
        let ip = self.cfg.loop_layer(il);
        let l = &self.layers[ip];
        self.moe_local(il, l, &xn[start..end], s)
    }

    #[allow(clippy::too_many_arguments)]
    fn resid_ffn(&self, s: &mut Session, flat: &[Item], toks: &mut [Tok], il: usize, start: usize, end: usize, moe: &[f32], sx: &mut StepScratch) {
        let d = self.cfg.n_embd;
        let n = end - start;
        let ip = self.cfg.loop_layer(il);
        let mut st = sub::start();
        if crate::diag::on() {
            for u in 0..n {
                crate::diag::fold(il, crate::diag::MOE_RED, start + u, &moe[u * d..(u + 1) * d]);
            }
        }
        let mut produced = sx.take(n, d);
        {
            let l = &self.layers[ip];
            let pool = &s.pool;
            let slots = &mut s.slots;
            let mut u = 0;
            while u < n {
                let t = start + u;
                let slot = flat[t].slot;
                let mut u1 = u + 1;
                while u1 < n && flat[start + u1].slot == slot {
                    u1 += 1;
                }
                let ins: Vec<&[f32]> = (u..u1).map(|i| &moe[i * d..(i + 1) * d]).collect();
                let seq = slots[slot as usize].as_mut().unwrap();
                seq.conv_ffn_batch(il, flat[t].which, &ins, &l.ffn_post_conv, pool, &mut produced[u..u1]);
                u = u1;
            }
        }
        sub::lap(&mut st, sub::POST_FFN_CONV);
        {
            let pp: Vec<&[f32]> = produced.iter().map(|r| r.as_slice()).collect();
            let tp = SendMut(toks.as_mut_ptr());
            let pool = &s.pool;
            par_tok(pool, n, &|u| unsafe {
                add_assign(&mut (*tp.get().add(start + u)).cur, pp[u]);
            });
        }
        sx.give(produced);
        sub::lap(&mut st, sub::POST_FFN_ADD);
    }

    /// Prefill layers for `nt >= 32` on more than one rank.
    ///
    /// Micro-batch A is the first half of the step, B the rest. Each all-reduce is posted
    /// with [`pipe_send_ready`], then finished on a side thread while the other micro-batch's
    /// next GEMM runs on the pool. Per-token sums stay in the serial order: attention is
    /// causal (A's KV is written before B attends), experts still accumulate in ascending
    /// id, and each all-reduce is still a rank-order sum of that element's partials.
    fn layers_split(
        &self,
        s: &mut Session,
        comm: &mut dyn Comm,
        flat: &[Item],
        toks: &mut [Tok],
        inputs: &mut [[Vec<f32>; 3]],
        msg_buf: &mut [[Vec<f32>; 4]],
        xm: &mut [Vec<f32>],
        xn: &mut [Vec<f32>],
        sx: &mut StepScratch,
    ) {
        let nt = flat.len();
        let mid = nt / 2;
        let d = self.cfg.n_embd;
        let n_layer = self.cfg.n_layer;
        let mut moe_b: Vec<f32> = Vec::new();
        let mut pending = false;
        // Profile accounting: everything on this thread outside the overlapped work is charged.
        // The all-reduce phase (5 / 10) gets the send (pack + ar_send) and the part of the
        // overlap call not covered by the work (spawn, join, unpack, any wait on the
        // collective); the post-FFN conv + residual goes to phase 11. Timing only.
        let mut ts = std::time::Instant::now();
        for il in 0..n_layer {
            let mut partial_a = if pending {
                let prev = il - 1;
                let mut pipe = pipe_send_ready_par(&s.pool, comm, d, &mut moe_b);
                let mut pa = Vec::new();
                let mut wns = 0u64;
                pipe_overlap(comm, &mut moe_b, &mut pipe, || {
                    let w0 = std::time::Instant::now();
                    pa = self.front_and_attn(s, flat, toks, inputs, msg_buf, il, 0, mid, sx);
                    wns = w0.elapsed().as_nanos() as u64;
                });
                pipe_unpack(Some(&s.pool), &mut pipe, &mut moe_b);
                s.prof[10] += (ts.elapsed().as_nanos() as u64).saturating_sub(wns);
                ts = std::time::Instant::now();
                self.resid_ffn(s, flat, toks, prev, mid, nt, &moe_b, sx);
                tick(&mut s.prof, 11, &mut ts);
                pa
            } else {
                let pa = self.front_and_attn(s, flat, toks, inputs, msg_buf, il, 0, mid, sx);
                ts = std::time::Instant::now();
                pa
            };
            let mut pipe_a = pipe_send_ready_par(&s.pool, comm, d, &mut partial_a);
            let mut partial_b = Vec::new();
            let mut wns = 0u64;
            pipe_overlap(comm, &mut partial_a, &mut pipe_a, || {
                let w0 = std::time::Instant::now();
                partial_b = self.front_and_attn(s, flat, toks, inputs, msg_buf, il, mid, nt, sx);
                wns = w0.elapsed().as_nanos() as u64;
            });
            pipe_unpack(Some(&s.pool), &mut pipe_a, &mut partial_a);
            s.prof[5] += (ts.elapsed().as_nanos() as u64).saturating_sub(wns);
            ts = std::time::Instant::now();
            let mut pipe_b = pipe_send_ready_par(&s.pool, comm, d, &mut partial_b);
            let mut moe_a = Vec::new();
            pipe_overlap(comm, &mut partial_b, &mut pipe_b, || {
                let w0 = std::time::Instant::now();
                moe_a = self.post_and_moe(s, flat, toks, msg_buf, xm, xn, il, 0, mid, &partial_a, sx);
                wns = w0.elapsed().as_nanos() as u64;
            });
            pipe_unpack(Some(&s.pool), &mut pipe_b, &mut partial_b);
            s.prof[5] += (ts.elapsed().as_nanos() as u64).saturating_sub(wns);
            ts = std::time::Instant::now();
            let mut pipe_m = pipe_send_ready_par(&s.pool, comm, d, &mut moe_a);
            pipe_overlap(comm, &mut moe_a, &mut pipe_m, || {
                let w0 = std::time::Instant::now();
                moe_b = self.post_and_moe(s, flat, toks, msg_buf, xm, xn, il, mid, nt, &partial_b, sx);
                wns = w0.elapsed().as_nanos() as u64;
            });
            pipe_unpack(Some(&s.pool), &mut pipe_m, &mut moe_a);
            s.prof[10] += (ts.elapsed().as_nanos() as u64).saturating_sub(wns);
            ts = std::time::Instant::now();
            self.resid_ffn(s, flat, toks, il, 0, mid, &moe_a, sx);
            tick(&mut s.prof, 11, &mut ts);
            pending = true;
        }
        if pending {
            let mut pipe = pipe_send_ready_par(&s.pool, comm, d, &mut moe_b);
            tick(&mut s.prof, 10, &mut ts);
            pipe_finish(comm, &s.pool, &[], &mut moe_b, &mut pipe, &mut s.prof, 10);
            ts = std::time::Instant::now();
            self.resid_ffn(s, flat, toks, n_layer - 1, mid, nt, &moe_b, sx);
            tick(&mut s.prof, 11, &mut ts);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mat::Mat;

    fn rnd(n: usize, seed: u32, scale: f32) -> Vec<f32> {
        let mut st = seed | 1;
        (0..n)
            .map(|_| {
                st = st.wrapping_mul(1664525).wrapping_add(1013904223);
                (((st >> 8) & 0x00ff_ffff) as f32 / 16_777_216.0 - 0.5) * scale
            })
            .collect()
    }

    /// F32 or BF16W matrix (values rounded to bf16 first so BF16W is exact).
    fn mat(rows: usize, cols: usize, seed: u32, bf16: bool) -> Mat {
        let v = rnd(rows * cols, seed, 0.5);
        let mut data = Vec::new();
        for x in v {
            let b = x.to_bits() & 0xFFFF_0000;
            if bf16 {
                data.extend_from_slice(&((b >> 16) as u16).to_le_bytes());
            } else {
                data.extend_from_slice(&f32::from_bits(b).to_le_bytes());
            }
        }
        Mat { fmt: if bf16 { Fmt::BF16W } else { Fmt::F32 }, rows, cols, data }
    }

    fn weights(r: usize, bf16: bool) -> Weights {
        let mut w = super::super::batch_test::tiny(0, 1);
        let d = w.cfg.n_embd;
        let l = &mut w.layers[0];
        l.loop_down = (0..4).map(|m| mat(r, 2 * d, 600 + m, bf16)).collect();
        l.loop_gain = (0..4).map(|m| mat(d, r, 700 + m, bf16)).collect();
        l.loop_forget = (0..4).map(|m| mat(d, r, 800 + m, bf16)).collect();
        w
    }

    /// Equal bits, or NaN on both sides (NaN payloads are not stable between two
    /// compilations of the same arithmetic; see w28).
    fn same_bits(a: f32, b: f32) -> bool {
        a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
    }

    /// Controller inputs with a few special values: +-0, denormals, huge values whose square
    /// overflows, and (when `specials`) an Inf / NaN in some vectors.
    fn ctrl_input(d: usize, seed: u32, specials: bool) -> Vec<f32> {
        let mut v = rnd(d, seed, 4.0);
        match seed % 7 {
            1 => v[d / 2] = -0.0,
            2 => v[1] = 1e-40,
            3 if specials => v[d - 1] = f32::INFINITY,
            4 if specials => v[0] = f32::NAN,
            5 => v[2] = 3e19,
            _ => {}
        }
        v
    }

    /// control_group (w30: producer scales, fused panels filled per thread or cooperatively in
    /// blocks, shared slot 0) and control_group_ref
    /// (w13: one dispatch, in place, fused norm) == control_batch + rms_norm, bit for bit, for
    /// F32 and BF16W controllers, small (< 16) and larger row counts, micro-batches of
    /// 1, 3, 4, 7, 64, 128 and 256 tokens (4-token panels with tails), 1..4 pool threads, in-place
    /// and separate norm outputs, and special input values.
    #[test]
    fn control_group_matches_control_batch() {
        for bf16 in [false, true] {
            for r in [8usize, 24] {
                let w = weights(r, bf16);
                let d = w.cfg.n_embd;
                let eps = w.cfg.eps;
                let nw = rnd(d, 77, 2.0);
                for nt in [1usize, 3, 4, 7, 64, 128, 256] {
                    let specials = nt == 7;
                    for (ms, seed) in [(vec![0usize, 1, 2], 10u32), (vec![3usize], 20)] {
                        let nk = ms.len();
                        let curs: Vec<Vec<f32>> = (0..nk * nt).map(|i| ctrl_input(d, seed + i as u32, specials)).collect();
                        let msgs: Vec<Vec<f32>> = (0..nk * nt).map(|i| ctrl_input(d, 100 + seed + 3 * i as u32, specials)).collect();
                        // Reference: one controller at a time on one thread, then the norm.
                        let mut want = vec![Vec::new(); nk * nt];
                        {
                            let mut s = Session::new(&w, 16, Pool::new(1, None));
                            let mut st = None;
                            for (k, &m) in ms.iter().enumerate() {
                                let cr: Vec<&[f32]> = (0..nt).map(|t| curs[k * nt + t].as_slice()).collect();
                                let mr: Vec<&[f32]> = (0..nt).map(|t| msgs[k * nt + t].as_slice()).collect();
                                w.control_batch(0, &cr, &mr, m, &mut s, 0, &mut st);
                                for t in 0..nt {
                                    let mut v = s.prep.ctrl_out[t].clone();
                                    rms_norm_inplace(&mut v, Some(&nw), eps);
                                    want[k * nt + t] = v;
                                }
                            }
                        }
                        let scale = |x: &[f32]| crate::kernels::rms_scale(crate::kernels::sum_sq(x), d, CTRL_EPS);
                        let threads: Vec<usize> = if nt >= 128 { vec![1, 3] } else { (1..=4).collect() };
                        for &threads in &threads {
                            // previous path, then the w30 path with per-thread panels, blocks
                            // of 4 and 12 (one or several blocks, tails), and the default rule
                            for (w30, tb) in [(false, None), (true, Some(0)), (true, Some(4)), (true, Some(12)), (true, None)] {
                                FILL_TB_TEST.with(|c| c.set(tb));
                                let mut s = Session::new(&w, 16, Pool::new(threads, None));
                                let mut cur = curs.clone();
                                let mut out = vec![vec![0f32; d]; nk * nt];
                                // Odd items normalize in place, even ones into a separate buffer.
                                let io: Vec<CtrlIo> = (0..nk * nt)
                                    .map(|i| {
                                        let c = cur[i].as_mut_ptr();
                                        let o = if i % 2 == 1 { c } else { out[i].as_mut_ptr() };
                                        CtrlIo { src: c, cur: c, msg: msgs[i].as_ptr(), sc: [scale(&curs[i]), scale(&msgs[i])], norm_w: Some(&nw), norm_out: o }
                                    })
                                    .collect();
                                let mut st = None;
                                if w30 {
                                    w.control_group(0, &ms, nt, &io, &mut s, 0, &mut st);
                                } else {
                                    w.control_group_ref(0, &ms, nt, &io, &mut s, 0, &mut st);
                                }
                                FILL_TB_TEST.with(|c| c.set(None));
                                for i in 0..nk * nt {
                                    let got = if i % 2 == 1 { &cur[i] } else { &out[i] };
                                    for e in 0..d {
                                        assert!(same_bits(got[e], want[i][e]), "w30={w30} tb={tb:?} bf16={bf16} r={r} nt={nt} ms={ms:?} threads={threads} item {i} elem {e}: {} vs {}", got[e], want[i][e]);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// The SWA form of the w30 group: the three attention controllers read one shared input
    /// (slot 0, rewritten in place by controller 0) and write controllers 1 and 2 to their own
    /// slots. Equal to control_batch on three copies of that input, bit for bit.
    #[test]
    fn control_group_shared_src_matches_copies() {
        for bf16 in [false, true] {
            let w = weights(24, bf16);
            let d = w.cfg.n_embd;
            let eps = w.cfg.eps;
            let nw = rnd(d, 78, 2.0);
            for nt in [1usize, 3, 4, 7, 64, 130] {
                let src: Vec<Vec<f32>> = (0..nt).map(|t| ctrl_input(d, 300 + t as u32, nt == 7)).collect();
                let msgs: Vec<Vec<f32>> = (0..3 * nt).map(|i| ctrl_input(d, 500 + 2 * i as u32, nt == 7)).collect();
                let mut want = vec![Vec::new(); 3 * nt];
                {
                    let mut s = Session::new(&w, 16, Pool::new(1, None));
                    let mut st = None;
                    for k in 0..3 {
                        let cr: Vec<&[f32]> = (0..nt).map(|t| src[t].as_slice()).collect();
                        let mr: Vec<&[f32]> = (0..nt).map(|t| msgs[k * nt + t].as_slice()).collect();
                        w.control_batch(0, &cr, &mr, k, &mut s, 0, &mut st);
                        for t in 0..nt {
                            let mut v = s.prep.ctrl_out[t].clone();
                            rms_norm_inplace(&mut v, Some(&nw), eps);
                            want[k * nt + t] = v;
                        }
                    }
                }
                let scale = |x: &[f32]| crate::kernels::rms_scale(crate::kernels::sum_sq(x), d, CTRL_EPS);
                for (threads, tb) in [(1, None), (2, None), (3, None), (4, None), (3, Some(0)), (3, Some(4)), (2, Some(8)), (4, Some(12))] {
                    FILL_TB_TEST.with(|c| c.set(tb));
                    let mut s = Session::new(&w, 16, Pool::new(threads, None));
                    // slot k of token t: slot 0 holds the input, slots 1 and 2 are stale.
                    let mut slots: Vec<[Vec<f32>; 3]> = (0..nt).map(|t| [src[t].clone(), vec![7.0; d], vec![-7.0; d]]).collect();
                    let mut io = Vec::new();
                    for k in 0..3 {
                        for t in 0..nt {
                            let s0 = slots[t][0].as_ptr();
                            let c = slots[t][k].as_mut_ptr();
                            io.push(CtrlIo { src: s0, cur: c, msg: msgs[k * nt + t].as_ptr(), sc: [scale(&src[t]), scale(&msgs[k * nt + t])], norm_w: Some(&nw), norm_out: c });
                        }
                    }
                    let mut st = None;
                    w.control_group(0, &[0, 1, 2], nt, &io, &mut s, 0, &mut st);
                    FILL_TB_TEST.with(|c| c.set(None));
                    for k in 0..3 {
                        for t in 0..nt {
                            for e in 0..d {
                                assert!(same_bits(slots[t][k][e], want[k * nt + t][e]), "bf16={bf16} nt={nt} threads={threads} tb={tb:?} k={k} t={t} elem {e}");
                            }
                        }
                    }
                }
            }
        }
    }

    /// ctrl_scales == the scale rms_norm applies, for 1..4 vectors.
    #[test]
    fn ctrl_scales_match_rms_norm() {
        let d = 2304;
        for k in 1..=4usize {
            let xs: Vec<Vec<f32>> = (0..k).map(|j| ctrl_input(d, 40 + j as u32, false)).collect();
            let ptrs: Vec<*const f32> = xs.iter().map(|x| x.as_ptr()).collect();
            let mut sc = vec![0f32; 8];
            let idx: Vec<usize> = (0..k).map(|j| 7 - j).collect();
            unsafe { ctrl_scales(&ptrs, d, sc.as_mut_ptr(), &idx) };
            for j in 0..k {
                let mut want = vec![0f32; d];
                rms_norm(&xs[j], None, CTRL_EPS, &mut want);
                let mut got = vec![0f32; d];
                crate::kernels::scale_into(&xs[j], sc[7 - j], &mut got);
                for e in 0..d {
                    assert_eq!(got[e].to_bits(), want[e].to_bits(), "k={k} j={j} e={e}");
                }
            }
        }
    }
}
