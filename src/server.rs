//! OpenAI-compatible HTTP server on rank 0.
//!
//! An accept thread takes connections; the rank-0 thread is the scheduler. Each step is one
//! mixed batch: every live decode token, then prefill chunks, up to the token budget. The same
//! step is broadcast to the workers (`StepDesc`) so their slot tables stay identical.
//!
//! Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions, POST /v1/completions.
//!
//! Chat requests may carry OpenAI `tools` / `tool_choice` (tool calls are parsed on rank 0 by
//! [`crate::toolcall`]), `stop`, and `stream_options.include_usage`. A request whose client has
//! gone is dropped at the next step boundary. /health answers from a snapshot, never waiting for
//! the scheduler.

use crate::chat::ChatTemplate;
use crate::comm::Comm;
use crate::model::{apply_step, execute_step, plan_spec_for, plan_width, regime_key, sample_token, BatchEntry, DraftDraw, Drafter, SeqMem, Session, SpecSampler, StepDesc, StepOp, VerifyCommit, Weights};
use crate::net::TcpComm;
use crate::tokenizer::Tokenizer;
use crate::toolcall::{self, Choice, Out, OutParser, ToolCall, Tools};
use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// How often a connection thread that is waiting for the scheduler checks its socket.
const CLIENT_POLL: Duration = Duration::from_millis(200);

/// The collective the scheduler needs beyond [`Comm`]: rank 0's step-descriptor broadcast.
/// TcpComm in production; the tests drive the same scheduler over ThreadComm.
pub trait StepComm: Comm {
    fn broadcast_u32(&mut self, v: &mut [u32]) -> Result<()>;
}

impl StepComm for TcpComm {
    fn broadcast_u32(&mut self, v: &mut [u32]) -> Result<()> {
        TcpComm::broadcast_u32(self, v)
    }
}

pub struct Driver<'a, C: StepComm = TcpComm> {
    pub w: &'a Weights,
    pub s: &'a mut Session,
    pub comm: &'a mut C,
    /// Token budget of one mixed step while any sequence is decoding.
    pub batch: usize,
    /// Larger prefill chunks when no sequence is in Decode (decode keeps `batch`).
    pub prefill_batch: usize,
    /// Requests draft when this is set (sampled ones too unless `--spec-sample off`). None keeps
    /// every request on the plain path.
    pub spec: Option<&'a mut dyn Drafter>,
    /// Draft only while at most this many sequences are decoding. Drafts run one sequence at a
    /// time, so with many sequences the batch already amortises the step and drafting costs more
    /// than it saves (cluster smoke: 1 seq +19%, 2 seqs +7%, 4 seqs -20%).
    pub spec_max_seqs: usize,
    /// `--mixed-prefill N` (w24): most prefill tokens a step carries while any sequence is
    /// decoding (0: no cap beyond `batch`). A decoding sequence waits for every step it shares,
    /// so a full prefill chunk beside it sets its token rate. Outputs do not change (batch
    /// invariance); only how a long prefill is spread over steps.
    pub mixed_prefill: usize,
    /// `--tool-undeclared on` (w26, default off): a well-formed call to a tool the request did
    /// not declare comes back as `tool_calls` (the name the model wrote) instead of text. Off by
    /// default: strict clients raise on a name they did not declare.
    pub tool_undeclared: bool,
}

/// Room for the reply below which a request without `max_tokens` is refused (w26). The soak's
/// 32,673-token prompt got 95 tokens and ended inside its reasoning with empty content; a 400
/// lets clients that compact on context errors react instead.
pub const MIN_REPLY_ROOM: usize = 512;

/// What `ingest` needs from the scheduler besides the session (rank 0 settings).
struct ReqOpts {
    /// Token ids of `<|message_system|>` and `<|end_message|>` when the tokenizer has them and
    /// prefix sharing is on: the end of a prompt's leading system block gets a checkpoint.
    markers: Option<(u32, u32)>,
    tool_undeclared: bool,
}

/// The special tokens that delimit a system message, as one id each (None: no such tokens).
fn share_markers(tk: &Tokenizer) -> Option<(u32, u32)> {
    let one = |text: &str| {
        let t = tk.encode(text, true);
        (t.len() == 1 && tk.is_special(t[0])).then(|| t[0])
    };
    Some((one("<|message_system|>")?, one("<|end_message|>")?))
}

pub struct Params {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub seed: u64,
}

impl Params {
    fn from(req: &Value) -> Params {
        let seed = req.get("seed").and_then(|v| v.as_u64()).unwrap_or_else(|| SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos() as u64);
        Params {
            // No cap given: the rest of the context (`ingest` clamps every cap to it). A thinking
            // model at the default effort can spend ~800 tokens reasoning before the answer.
            max_tokens: req.get("max_tokens").or(req.get("max_completion_tokens")).and_then(|v| v.as_u64()).map_or(usize::MAX, |v| v as usize),
            temperature: req.get("temperature").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
            top_p: req.get("top_p").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32,
            top_k: req.get("top_k").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
            seed: seed | 1,
        }
    }
}

/// One plain sampling draw (the rule lives in `model::sample_token`, shared with the spec path).
fn sample(c: &[(f32, u32)], p: &Params, rng: &mut u64) -> u32 {
    sample_token(c, p.temperature, p.top_p, p.top_k, rng)
}

/// Rank 0's samplers for this step's sampled spec sequences: each job's params and RNG, so a
/// coupled verify draws from the job's stream exactly as its plain steps would.
struct JobSampler<'a> {
    seqs: Vec<(u32, &'a Params, &'a mut u64)>,
}

impl SpecSampler for JobSampler<'_> {
    fn sample(&mut self, slot: u32, cands: &[(f32, u32)]) -> u32 {
        let (_, p, rng) = self.seqs.iter_mut().find(|(s, _, _)| *s == slot).expect("sampled spec slot has no job");
        sample(cands, p, rng)
    }
}

fn drain_utf8(buf: &mut Vec<u8>) -> String {
    let valid = match std::str::from_utf8(buf) {
        Ok(_) => buf.len(),
        Err(e) => e.valid_up_to(),
    };
    let s = String::from_utf8_lossy(&buf[..valid]).into_owned();
    buf.drain(..valid);
    s
}

fn read_request(stream: &mut TcpStream) -> Result<(String, String, Vec<u8>)> {
    let mut r = BufReader::new(stream.try_clone()?);
    let mut line = String::new();
    r.read_line(&mut line)?;
    let mut parts = line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("").to_string();
    let mut len = 0usize;
    loop {
        let mut h = String::new();
        if r.read_line(&mut h)? == 0 || h == "\r\n" || h == "\n" {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                len = v.trim().parse().unwrap_or(0);
            }
        }
    }
    let mut body = vec![0u8; len];
    r.read_exact(&mut body)?;
    Ok((method, path, body))
}

fn respond(stream: &mut TcpStream, code: u16, body: &Value) -> Result<()> {
    let b = body.to_string();
    let status = match code {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    };
    write!(stream, "HTTP/1.1 {code} {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}", b.len())?;
    Ok(())
}

enum Down {
    Json(u16, Value),
    SseOpen,
    Sse(Value),
    SseClose,
}

enum Req {
    /// `cancel` is set by the connection thread when its client disconnects. The scheduler
    /// drops the job at the next step boundary.
    Gen { chat: bool, body: Vec<u8>, tx: Sender<Down>, cancel: Arc<AtomicBool> },
    /// Rank-0 smoke client finished. The scheduler exits and tells the workers to stop.
    Shutdown,
}

/// What GET /health reports. The scheduler refreshes it at step boundaries and the connection
/// threads answer from it directly: a 256-token prefill step takes ~10 s on the cluster, and the
/// API server's lock holder (curl -m 5 on /health) must not read a long step as a dead server.
#[derive(Default)]
pub struct HealthSnap {
    context: AtomicUsize,
    cached_tokens: AtomicUsize,
    active: AtomicUsize,
    cached_slots: AtomicUsize,
    /// Requests the scheduler holds (queued or running).
    busy: AtomicBool,
    /// w24: bytes the KV budget counts (every slot, live and idle), by kind, and the budget.
    mem: Mutex<SeqMem>,
    budget_mb: AtomicUsize,
    /// Tokens held by live sequences (with `cached_tokens`, the positions `mem` covers).
    live_tokens: AtomicUsize,
    /// w27: prompt tokens fed by prefill chunks since the server started (a forked or cached
    /// prefix is not fed), and requests waiting for a live prefill to reach their shared prefix.
    prefill_tokens: AtomicUsize,
    waiting: AtomicUsize,
}

fn mib(b: usize) -> f64 {
    (b as f64 / (1024.0 * 1024.0) * 10.0).round() / 10.0
}

impl HealthSnap {
    fn publish(&self, s: &Session, busy: bool) {
        let (active, cached, tokens) = s.stats();
        self.context.store(s.max_ctx, Ordering::Relaxed);
        self.cached_tokens.store(tokens, Ordering::Relaxed);
        self.active.store(active, Ordering::Relaxed);
        self.cached_slots.store(cached, Ordering::Relaxed);
        self.busy.store(busy, Ordering::Relaxed);
        *self.mem.lock().unwrap() = s.mem();
        self.budget_mb.store(s.kv_budget_mb, Ordering::Relaxed);
        self.live_tokens.store(s.live_tokens(), Ordering::Relaxed);
    }

    fn json(&self) -> Value {
        let m = *self.mem.lock().unwrap();
        json!({
            "status": "ok",
            "context": self.context.load(Ordering::Relaxed),
            "cached_tokens": self.cached_tokens.load(Ordering::Relaxed),
            "active_sequences": self.active.load(Ordering::Relaxed),
            "cached_slots": self.cached_slots.load(Ordering::Relaxed),
            "busy": self.busy.load(Ordering::Relaxed),
            "live_tokens": self.live_tokens.load(Ordering::Relaxed),
            "prefill_tokens": self.prefill_tokens.load(Ordering::Relaxed),
            "waiting": self.waiting.load(Ordering::Relaxed),
            "cached_mb": mib(m.total()),
            "budget_mb": self.budget_mb.load(Ordering::Relaxed),
            "cached_detail_mb": {"kv": mib(m.kv), "ring": mib(m.ring), "journal": mib(m.journal), "ckpt": mib(m.ckpt), "step": mib(m.step), "feat": mib(m.feat), "drafter": mib(m.drafter)},
        })
    }
}

/// Pure-decode steps inside one measured window. Prefill chunks are not counted.
struct DecodeMeter {
    epoch: u64,
    t0: Option<Instant>,
    t1: Option<Instant>,
    tokens: u64,
    steps: u64,
}

impl DecodeMeter {
    fn reset(&mut self) {
        self.epoch += 1;
        self.t0 = None;
        self.t1 = None;
        self.tokens = 0;
        self.steps = 0;
    }

    fn tok_s(&self) -> f64 {
        match (self.t0, self.t1) {
            (Some(a), Some(b)) if self.tokens > 0 => self.tokens as f64 / b.duration_since(a).as_secs_f64().max(1e-9),
            _ => 0.0,
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Phase {
    Queued,
    Prefill,
    Decode,
    Done,
}

struct Job {
    id: u64,
    prompt: Vec<u32>,
    params: Params,
    raw: bool,
    stream: bool,
    tx: Sender<Down>,
    slot: Option<u32>,
    fed: usize,
    phase: Phase,
    next_tok: Option<u32>,
    pending_ops: Vec<StepOp>,
    in_step: bool,
    expect_logits: bool,
    /// This step is a speculative verify. Logits are consumed from [`VerifyCommit`], not `on_logits`.
    spec_step: bool,
    saw_prefill_logits: bool,
    rng: u64,
    /// Splits sampled tokens into reasoning / answer / tool calls and applies `stop`.
    parser: OutParser,
    /// Set by the connection thread (client gone) or by a failed send to it.
    cancel: Arc<AtomicBool>,
    /// `stream_options.include_usage`: a usage chunk before `[DONE]`.
    include_usage: bool,
    pending_utf: Vec<u8>,
    text: String,
    thinking: String,
    calls: Vec<ToolCall>,
    n_gen: usize,
    /// Emitted token ids, kept for the `QUILL_SERVE_IDS=1` log line (exactness checks).
    ids: Vec<u32>,
    n_reused: usize,
    /// Generated tokens of reasoning blocks, markers included (`<|content_thinking|>` through the
    /// `<|end_message|>` that closes it): `usage.completion_tokens_details.reasoning_tokens`.
    n_reasoning: usize,
    finish: &'static str,
    t0: Instant,
    created: u64,
    prompt_s: f64,
    t_gen: Option<Instant>,
    sse_open: bool,
    /// w26: end of the prompt's shared system + tools block (0: none). The prefill that crosses
    /// it ends a chunk there and checkpoints, so a later conversation can fork the block.
    share_end: usize,
    /// w27: this queued request waits for another job's live prefill to reach the prefix their
    /// prompts share, and then forks that slot there (see [`share_plan`]).
    wait: Option<ShareWait>,
    /// When the request started waiting (log).
    t_wait: Option<Instant>,
}

/// w27: what a waiting request waits for: job `src` (on `slot`) has fed `pos` prompt tokens.
#[derive(Clone, Copy, Debug)]
struct ShareWait {
    src: u64,
    slot: u32,
    pos: usize,
}

/// w27: the live prefill whose prompt shares the most with queued job `qi`'s, as (slot, job
/// id, fork point, at it now). P is the shared prefix, capped one short of the new prompt (it
/// must feed at least one token); a prefill that has fed past P falls back to w26 (a fork at
/// its latest checkpoint at or below P). A prefill standing exactly at P is forked at once
/// when that beats the cached prefix admission would reuse now (its chunk already ended
/// there). Otherwise the request waits for it when the fork point is at least `share_min` and
/// at least `share_wait` more than that cached prefix. The fork point is P, or the end of the
/// prefill's own system block when P is fewer than `share_wait` tokens past it: the prefill
/// checkpoints that end anyway (w26), so no extra chunk boundary is spent on those few tokens
/// (two tasks with one system block usually share a few tokens of the user message header).
fn share_plan(jobs: &[Job], qi: usize, s: &Session) -> Option<(u32, u64, usize, bool)> {
    if s.share_wait == 0 || !s.prefix_share {
        return None;
    }
    let q = &jobs[qi].prompt;
    let cap = q.len().saturating_sub(1);
    let min = s.share_min.max(1);
    let mut reuse: Option<usize> = None;
    let mut best: Option<(u32, u64, usize, bool)> = None;
    for (li, l) in jobs.iter().enumerate() {
        if li == qi || l.phase != Phase::Prefill || l.fed >= l.prompt.len() {
            continue;
        }
        let Some(slot) = l.slot else { continue };
        let p = q.iter().zip(&l.prompt).take_while(|(a, b)| a == b).count().min(cap);
        if p < min || l.fed > p {
            continue;
        }
        let now = l.fed == p && s.pos_of(slot) == p;
        let b = l.share_end;
        let at = if !now && b > l.fed && b >= min && b <= p && p - b < s.share_wait { b } else { p };
        if best.is_some_and(|x| x.2 >= at) {
            continue;
        }
        let r = *reuse.get_or_insert_with(|| s.best_reuse(q));
        if at < r + if now { 1 } else { s.share_wait } {
            continue;
        }
        best = Some((slot, l.id, at, now));
    }
    best
}

fn broadcast_desc<C: StepComm>(comm: &mut C, desc: &StepDesc) -> Result<()> {
    let mut head = desc.pack_head()?;
    comm.broadcast_u32(&mut head)?;
    let mut toks = desc.flat_tokens();
    if !toks.is_empty() {
        comm.broadcast_u32(&mut toks)?;
    }
    Ok(())
}

/// Worker side of one versioned step. `head` is the fixed-size first broadcast.
pub fn worker_once<C: StepComm>(w: &Weights, s: &mut Session, comm: &mut C, head: &[u32], drafter: &mut dyn Drafter) -> Result<bool> {
    if head[0] == 0 {
        return Ok(false);
    }
    let mut desc = StepDesc::unpack_head(head)?;
    let ntok = desc.n_tokens();
    if ntok > 0 {
        let mut toks = vec![0u32; ntok];
        comm.broadcast_u32(&mut toks)?;
        desc.fill_tokens(&toks)?;
    }
    // `desc` is owned here; the drafter borrow lives for this call only.
    let _ = apply_step(w, s, comm, &mut desc, Some(drafter), None)?;
    Ok(true)
}

/// Send to the job's connection. A failed send means the client is gone: cancel the job.
fn send_down(j: &Job, d: Down) {
    if j.tx.send(d).is_err() {
        j.cancel.store(true, Ordering::Relaxed);
    }
}

fn tool_call_json(index: usize, c: &ToolCall) -> Value {
    json!({"index": index, "id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}})
}

/// Record parser output on the job and stream it. A tool call goes out as one complete
/// `delta.tool_calls` chunk once its block has closed and parsed (a malformed call is text, and
/// text that was already streamed could not be taken back).
fn deliver(j: &mut Job, outs: Vec<Out>, model: &str) {
    for o in outs {
        // A raw completion streams reasoning and answer alike as `text` (as it always did).
        let delta = match o {
            Out::Reasoning(s) => {
                j.thinking.push_str(&s);
                if j.raw {
                    json!(s)
                } else {
                    json!({"reasoning_content": s})
                }
            }
            Out::Content(s) => {
                j.text.push_str(&s);
                if j.raw {
                    json!(s)
                } else {
                    json!({"content": s})
                }
            }
            Out::Call(c) => {
                let v = json!({"tool_calls": [tool_call_json(j.calls.len(), &c)]});
                j.calls.push(c);
                v
            }
        };
        if j.stream {
            let id = format!("quill-{}", j.id);
            let chunk = if j.raw {
                json!({"id": id, "object": "text_completion", "created": j.created, "model": model, "choices": [{"index": 0, "text": delta, "finish_reason": null}]})
            } else {
                json!({"id": id, "object": "chat.completion.chunk", "created": j.created, "model": model, "choices": [{"index": 0, "delta": delta, "finish_reason": null}]})
            };
            send_down(j, Down::Sse(chunk));
        }
    }
}

/// Feed one sampled token to the output parser. Returns true when the job must end here: a stop
/// string completed in the answer, or the single allowed tool call closed.
fn emit_piece(j: &mut Job, tk: &Tokenizer, tok: u32, model: &str) -> bool {
    let mut outs = Vec::new();
    let was_reasoning = j.parser.in_reasoning();
    if tk.is_special(tok) {
        j.parser.special(tok, &mut outs);
    } else if j.parser.wants_text() {
        // Hidden tokens never enter the UTF-8 buffer (unchanged from before tool parsing).
        j.pending_utf.extend(tk.token_bytes(tok));
        let piece = drain_utf8(&mut j.pending_utf);
        if !piece.is_empty() {
            j.parser.text(&piece, &mut outs);
        }
    }
    if was_reasoning || j.parser.in_reasoning() {
        j.n_reasoning += 1;
    }
    deliver(j, outs, model);
    j.parser.done()
}

/// `usage` of a finished job. OpenAI clients read the prefix-cache hit from
/// `prompt_tokens_details.cached_tokens` and reasoning from
/// `completion_tokens_details.reasoning_tokens`; the top-level `cached_tokens` and
/// `completion_time_s` stay for the tools that already read them.
fn usage_json(j: &Job, gen_s: f64) -> Value {
    json!({
        "prompt_tokens": j.prompt.len(),
        "completion_tokens": j.n_gen,
        "total_tokens": j.prompt.len() + j.n_gen,
        "prompt_tokens_details": {"cached_tokens": j.n_reused},
        "completion_tokens_details": {"reasoning_tokens": j.n_reasoning},
        "cached_tokens": j.n_reused,
        "completion_time_s": gen_s,
    })
}

fn finish_job(j: &mut Job, s: &mut Session, model: &str) {
    if let Some(slot) = j.slot {
        s.mark_idle(slot);
    }
    j.phase = Phase::Done;
    // Close an open tool block and release answer text held back for a stop string.
    let mut outs = Vec::new();
    j.parser.finish(&mut outs);
    deliver(j, outs, model);
    if !j.calls.is_empty() && j.finish == "stop" {
        j.finish = "tool_calls";
    }
    let gen_s = j.t_gen.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
    let usage = usage_json(j, gen_s);
    if j.stream {
        if !j.sse_open {
            send_down(j, Down::SseOpen);
            j.sse_open = true;
        }
        let id = format!("quill-{}", j.id);
        let fin = if j.raw {
            json!({"id": id, "object": "text_completion", "created": j.created, "model": model, "choices": [{"index": 0, "text": "", "finish_reason": j.finish}]})
        } else {
            json!({"id": id, "object": "chat.completion.chunk", "created": j.created, "model": model, "choices": [{"index": 0, "delta": {}, "finish_reason": j.finish}]})
        };
        send_down(j, Down::Sse(fin));
        if j.include_usage {
            let object = if j.raw { "text_completion" } else { "chat.completion.chunk" };
            send_down(j, Down::Sse(json!({"id": id, "object": object, "created": j.created, "model": model, "choices": [], "usage": usage})));
        }
        send_down(j, Down::SseClose);
    } else {
        let id = format!("quill-{}", j.id);
        let body = if j.raw {
            json!({"id": id, "object": "text_completion", "created": j.created, "model": model, "choices": [{"index": 0, "text": j.text, "finish_reason": j.finish}], "usage": usage})
        } else {
            let mut msg = json!({"role": "assistant", "content": j.text});
            if !j.thinking.is_empty() {
                msg["reasoning_content"] = json!(j.thinking);
            }
            if !j.calls.is_empty() {
                msg["tool_calls"] = Value::Array(j.calls.iter().enumerate().map(|(i, c)| {
                    let mut v = tool_call_json(i, c);
                    v.as_object_mut().unwrap().remove("index");
                    v
                }).collect());
                if j.text.is_empty() {
                    msg["content"] = Value::Null;
                }
            }
            json!({"id": id, "object": "chat.completion", "created": j.created, "model": model, "choices": [{"index": 0, "message": msg, "finish_reason": j.finish}], "usage": usage})
        };
        send_down(j, Down::Json(200, body));
    }
    eprintln!(
        "{} prompt {} (reused {}) in {:.1}s, {} generated in {:.1}s ({:.2} tok/s), {}",
        if j.raw { "completion" } else { "chat" },
        j.prompt.len(),
        j.n_reused,
        j.prompt_s,
        j.n_gen,
        gen_s,
        j.n_gen as f64 / gen_s.max(1e-9),
        j.finish
    );
    if std::env::var_os("QUILL_SERVE_IDS").is_some() {
        let ids: Vec<String> = j.ids.iter().map(|t| t.to_string()).collect();
        eprintln!("serve ids job={} prompt={} n={} finish={} ids={}", j.id, j.prompt.len(), j.ids.len(), j.finish, ids.join(","));
    }
}

/// Consume logits. Queues the sampled token, or finishes the job. A completed prefill also
/// arms a checkpoint so a later turn can roll back to the prompt.
fn on_logits(j: &mut Job, cands: &[(f32, u32)], tk: &Tokenizer, s: &mut Session, model: &str, from_prefill: bool) {
    if from_prefill && !j.saw_prefill_logits {
        j.saw_prefill_logits = true;
        j.prompt_s = j.t0.elapsed().as_secs_f64();
        j.t_gen = Some(Instant::now());
        if let Some(slot) = j.slot {
            j.pending_ops.push(StepOp::Checkpoint { slot });
        }
    }
    if j.n_gen >= j.params.max_tokens {
        j.finish = "length";
        finish_job(j, s, model);
        return;
    }
    let t = sample(cands, &j.params, &mut j.rng);
    if t == tk.eos {
        j.finish = "stop";
        finish_job(j, s, model);
        return;
    }
    j.n_gen += 1;
    j.ids.push(t);
    if emit_piece(j, tk, t, model) {
        j.finish = "stop";
        finish_job(j, s, model);
        return;
    }
    j.next_tok = Some(t);
    j.phase = Phase::Decode;
}

/// Drop a job whose client is gone. Called only at a step boundary on rank 0, before the next
/// step is planned: it emits no op (marking a slot idle is rank-0 bookkeeping), so the next
/// broadcast step simply leaves the job out and every rank stays in lockstep. The slot keeps
/// what was fed so far as an idle prefix-cache entry, like a finished job.
fn cancel_job(j: &mut Job, s: &mut Session) {
    let phase = match j.phase {
        Phase::Queued => "queued",
        Phase::Prefill => "prefill",
        Phase::Decode => "decode",
        Phase::Done => return,
    };
    if let Some(slot) = j.slot {
        s.mark_idle(slot);
    }
    j.phase = Phase::Done;
    j.finish = "cancelled";
    eprintln!(
        "cancelled job {}: client gone during {phase} (prompt {} fed {}, {} generated, {:.1}s after arrival); slot freed",
        j.id,
        j.prompt.len(),
        j.fed,
        j.n_gen,
        j.t0.elapsed().as_secs_f64()
    );
}

/// The peer closed its end (or reset). A pending request byte, or nothing to read yet, is alive.
/// Cheap: one non-blocking peek, run every [`CLIENT_POLL`] while a request waits.
fn client_gone(stream: &TcpStream) -> bool {
    if stream.set_nonblocking(true).is_err() {
        return false;
    }
    let mut b = [0u8; 1];
    let gone = match stream.peek(&mut b) {
        Ok(0) => true,
        Ok(_) => false,
        Err(e) => !matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted),
    };
    let _ = stream.set_nonblocking(false);
    gone
}

enum Wait {
    Ev(Down),
    /// The client disconnected while the request waited.
    Gone,
    /// The scheduler dropped the request without a reply.
    Closed,
}

fn wait_down(rx: &Receiver<Down>, stream: &TcpStream) -> Wait {
    loop {
        match rx.recv_timeout(CLIENT_POLL) {
            Ok(ev) => return Wait::Ev(ev),
            Err(RecvTimeoutError::Timeout) => {
                if client_gone(stream) {
                    return Wait::Gone;
                }
            }
            Err(RecvTimeoutError::Disconnected) => return Wait::Closed,
        }
    }
}

/// Seconds of silence on an open stream before the server writes an SSE comment. A fresh prompt
/// prefills at ~27 tok/s on the cluster, so the first token of a 10K-token prompt comes ~6
/// minutes after the stream opens; HTTP clients and proxies with idle-read timeouts (60-600 s
/// is common) would drop it. `QUILL_SSE_KEEPALIVE_S=0` turns the comments off.
fn sse_keepalive() -> Option<Duration> {
    let s = std::env::var("QUILL_SSE_KEEPALIVE_S").ok().and_then(|v| v.trim().parse::<f64>().ok()).unwrap_or(15.0);
    (s > 0.0).then(|| Duration::from_secs_f64(s))
}

/// `wait_down` for an open event stream: also writes `: keep-alive` (an SSE comment, which
/// clients ignore) after `every` without a write. A failed write means the client is gone.
fn wait_stream(rx: &Receiver<Down>, stream: &mut TcpStream, last_write: &mut Instant, every: Option<Duration>) -> Wait {
    loop {
        match rx.recv_timeout(CLIENT_POLL) {
            Ok(ev) => return Wait::Ev(ev),
            Err(RecvTimeoutError::Timeout) => {
                if every.is_some_and(|e| last_write.elapsed() >= e) {
                    if stream.write_all(b": keep-alive\n\n").and_then(|_| stream.flush()).is_err() {
                        return Wait::Gone;
                    }
                    *last_write = Instant::now();
                } else if client_gone(stream) {
                    return Wait::Gone;
                }
            }
            Err(RecvTimeoutError::Disconnected) => return Wait::Closed,
        }
    }
}

fn client_left(cancel: &AtomicBool, why: &str) {
    cancel.store(true, Ordering::Relaxed);
    eprintln!("client disconnected ({why}); cancelling its request at the next step boundary");
}

fn accept_loop(listener: TcpListener, tx: Sender<Req>, model: String, health: Arc<HealthSnap>, keepalive: Option<Duration>) {
    for conn in listener.incoming() {
        let mut stream = match conn {
            Ok(s) => s,
            Err(_) => continue,
        };
        let tx = tx.clone();
        let model = model.clone();
        let health = Arc::clone(&health);
        std::thread::spawn(move || {
            let _ = stream.set_nodelay(true);
            let (method, path, body) = match read_request(&mut stream) {
                Ok(x) => x,
                Err(_) => return,
            };
            let path = path.split('?').next().unwrap_or(&path).to_string();
            if method == "GET" && path == "/v1/models" {
                let _ = respond(&mut stream, 200, &json!({"object": "list", "data": [{"id": model, "object": "model", "owned_by": "local"}]}));
                return;
            }
            if method == "GET" && path == "/health" {
                let _ = respond(&mut stream, 200, &health.json());
                return;
            }
            let (reply_tx, reply_rx) = mpsc::channel();
            let cancel = Arc::new(AtomicBool::new(false));
            let req = if method == "POST" && (path == "/v1/chat/completions" || path == "/v1/completions") {
                Req::Gen { chat: path.ends_with("chat/completions"), body, tx: reply_tx, cancel: Arc::clone(&cancel) }
            } else {
                let _ = respond(&mut stream, 404, &json!({"error": {"message": "not found"}}));
                return;
            };
            if tx.send(req).is_err() {
                return;
            }
            match wait_down(&reply_rx, &stream) {
                Wait::Ev(Down::Json(code, body)) => {
                    let _ = respond(&mut stream, code, &body);
                }
                Wait::Ev(Down::SseOpen) => {
                    if write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n").is_err() {
                        client_left(&cancel, "stream header write failed");
                        return;
                    }
                    let mut last_write = Instant::now();
                    loop {
                        match wait_stream(&reply_rx, &mut stream, &mut last_write, keepalive) {
                            Wait::Ev(Down::Sse(v)) => {
                                if write!(stream, "data: {v}\n\n").is_err() || stream.flush().is_err() {
                                    client_left(&cancel, "stream write failed");
                                    return;
                                }
                                last_write = Instant::now();
                            }
                            Wait::Ev(Down::SseClose) => {
                                let _ = write!(stream, "data: [DONE]\n\n");
                                let _ = stream.flush();
                                return;
                            }
                            Wait::Ev(Down::Json(code, body)) => {
                                let _ = respond(&mut stream, code, &body);
                                return;
                            }
                            Wait::Ev(Down::SseOpen) => {}
                            Wait::Gone => {
                                client_left(&cancel, "streaming client closed the connection");
                                return;
                            }
                            Wait::Closed => return,
                        }
                    }
                }
                // A generation that failed before the stream opened.
                Wait::Ev(_) => {}
                Wait::Gone => client_left(&cancel, "client closed the connection before the reply"),
                Wait::Closed => {}
            }
        });
    }
}

pub fn serve(port: u16, d: Driver, tk: &Tokenizer, tmpl: &ChatTemplate, model_name: &str) -> Result<()> {
    let listener = TcpListener::bind(("0.0.0.0", port)).with_context(|| format!("bind :{port}"))?;
    eprintln!("serving {model_name} on http://0.0.0.0:{port}/v1 (OpenAI-compatible, continuous batching)");
    let (tx, rx) = mpsc::channel();
    let model = model_name.to_string();
    let health = Arc::new(HealthSnap::default());
    health.publish(d.s, false);
    let h = Arc::clone(&health);
    std::thread::spawn(move || accept_loop(listener, tx, model, h, sse_keepalive()));
    sched(d, tk, tmpl, model_name, rx, None, &health)
}

/// Bind on localhost, run the acceptance curls, then shut the workers down.
/// Rank 0 is started with `--serve PORT --serve-smoke`. Workers stay on the legacy
/// command loop until the empty prelude step; its magic switches them to `worker_loop`.
pub fn serve_smoke(port: u16, d: Driver, tk: &Tokenizer, tmpl: &ChatTemplate, model_name: &str, gen: usize) -> Result<()> {
    let listener = TcpListener::bind(("127.0.0.1", port)).with_context(|| format!("bind 127.0.0.1:{port}"))?;
    eprintln!("smoke serving {model_name} on http://127.0.0.1:{port}/v1");
    let (tx, rx) = mpsc::channel();
    let tx_stop = tx.clone();
    let model = model_name.to_string();
    let health = Arc::new(HealthSnap::default());
    health.publish(d.s, false);
    let h = Arc::clone(&health);
    std::thread::spawn(move || accept_loop(listener, tx, model, h, sse_keepalive()));
    // One empty step switches legacy workers (2-word commands) onto worker_loop
    // before any curl runs. A later zero header is then the same size on every rank.
    {
        let desc = StepDesc { ops: Vec::new(), entries: Vec::new() };
        let mut head = desc.pack_head()?;
        d.comm.broadcast_u32(&mut head)?;
    }
    let meter = Arc::new(Mutex::new(DecodeMeter { epoch: 0, t0: None, t1: None, tokens: 0, steps: 0 }));
    let meter_c = Arc::clone(&meter);
    let (done_tx, done_rx) = mpsc::channel();
    std::thread::spawn(move || {
        let result = smoke_curls(port, gen, meter_c.as_ref());
        let _ = tx_stop.send(Req::Shutdown);
        let _ = done_tx.send(result);
    });
    let sched_res = sched(d, tk, tmpl, model_name, rx, Some(meter), &health);
    let smoke_res = done_rx.recv().context("smoke client dropped")?;
    sched_res?;
    smoke_res
}

fn sched<C: StepComm>(mut d: Driver<C>, tk: &Tokenizer, tmpl: &ChatTemplate, model: &str, rx: Receiver<Req>, meter: Option<Arc<Mutex<DecodeMeter>>>, health: &HealthSnap) -> Result<()> {
    let loop_res = sched_loop(&mut d, tk, tmpl, model, rx, meter, health);
    let report = d.s.spec_report();
    if !report.is_empty() {
        eprintln!("{report}");
    }
    // Workers block in worker_loop until a zero header. Send it on every way out so a smoke
    // run, and a normal serve exit, do not leave quill processes on the other ranks.
    let mut head = vec![0u32; crate::model::step_head_len()];
    let stop_res = d.comm.broadcast_u32(&mut head);
    loop_res?;
    stop_res
}

fn sched_loop<C: StepComm>(d: &mut Driver<C>, tk: &Tokenizer, tmpl: &ChatTemplate, model: &str, rx: Receiver<Req>, meter: Option<Arc<Mutex<DecodeMeter>>>, health: &HealthSnap) -> Result<()> {
    // Held aside so the step loop can reborrow it. A trait object inside `Option`
    // cannot be reborrowed for a shorter lifetime (the object is invariant), so the
    // loop goes through a pointer. `spec` stays in this frame, unused after this,
    // which keeps the original borrow alive. Each step's `&mut` ends before the next.
    let mut spec = d.spec.take();
    let spec_on = spec.is_some();
    let spec_ptr: Option<*mut dyn Drafter> = spec.as_mut().map(|p| *p as *mut dyn Drafter);
    let mut jobs: Vec<Job> = Vec::new();
    let mut next_id = 1u64;
    let mut stop = false;
    let opts = ReqOpts { markers: if d.s.prefix_share { share_markers(tk) } else { None }, tool_undeclared: d.tool_undeclared };
    loop {
        let runnable = jobs.iter().any(|j| j.phase == Phase::Prefill || j.phase == Phase::Decode || j.phase == Phase::Queued);
        if !runnable {
            if stop {
                break;
            }
            // w24: the last job may have finished over the budget; free LRU idle slots before
            // waiting, in an ops-only step so the workers free the same slots.
            let ev = d.s.evict_for_budget();
            if !ev.is_empty() {
                let desc = StepDesc { ops: ev, entries: Vec::new() };
                broadcast_desc(d.comm, &desc)?;
                if let Some(p) = spec_ptr {
                    // SAFETY: `spec` still owns this reference. No other borrow of it is live.
                    crate::model::sync_drafter(unsafe { &mut *p }, &desc.ops);
                }
            }
            health.waiting.store(0, Ordering::Relaxed);
            health.publish(d.s, false);
            match rx.recv() {
                Ok(Req::Shutdown) => break,
                Ok(r) => ingest(&mut jobs, r, &mut next_id, d.s, tk, tmpl, model, &opts)?,
                Err(_) => break,
            }
        }
        while let Ok(r) = rx.try_recv() {
            match r {
                Req::Shutdown => stop = true,
                other => ingest(&mut jobs, other, &mut next_id, d.s, tk, tmpl, model, &opts)?,
            }
        }
        // Step boundary: drop jobs whose client is gone before anything of this step is planned.
        for j in jobs.iter_mut() {
            if j.phase != Phase::Done && j.cancel.load(Ordering::Relaxed) {
                cancel_job(j, d.s);
            }
        }
        if stop && !jobs.iter().any(|j| j.phase == Phase::Prefill || j.phase == Phase::Decode) {
            break;
        }

        let mut ops: Vec<StepOp> = Vec::new();
        for j in jobs.iter_mut() {
            for op in j.pending_ops.drain(..) {
                d.s.apply_op(d.w, &op)?;
                ops.push(op);
            }
        }
        jobs.retain(|j| j.phase != Phase::Done);
        // w24: live sequences grew in the last step; free LRU idle slots past the budget.
        ops.extend(d.s.evict_for_budget());

        for qi in 0..jobs.len() {
            if jobs[qi].phase != Phase::Queued {
                continue;
            }
            // w27: a request waiting for a live prefill keeps waiting while that prefill is on
            // its way to the shared prefix. Once it is there, or gone (cancelled, finished, past
            // it), the request is planned again below: fork it at P, or admit the normal way.
            // A waiting request holds nothing, so the requests after it are admitted as usual.
            if let Some(wt) = jobs[qi].wait {
                if jobs.iter().any(|l| l.id == wt.src && l.phase == Phase::Prefill && l.slot == Some(wt.slot) && l.fed < wt.pos) {
                    continue;
                }
                jobs[qi].wait = None;
            }
            let mut forked = None;
            if let Some((src, src_id, p, now)) = share_plan(&jobs, qi, d.s) {
                if now {
                    // No room for the copy: the normal admission below decides (w26).
                    forked = d.s.admit_fork_live(d.w, &jobs[qi].prompt, src, p);
                } else {
                    let j = &mut jobs[qi];
                    j.wait = Some(ShareWait { src: src_id, slot: src, pos: p });
                    j.t_wait.get_or_insert_with(Instant::now);
                    eprintln!("job {}: waits for job {src_id} (slot {src}) to prefill {p} of its {} prompt tokens shared with this one", j.id, j.prompt.len());
                    // The stream opens now so its keep-alive comments start (w23).
                    if j.stream && !j.sse_open {
                        let _ = j.tx.send(Down::SseOpen);
                        j.sse_open = true;
                    }
                    continue;
                }
            }
            let j = &mut jobs[qi];
            match forked.or_else(|| d.s.admit(d.w, &j.prompt)) {
                Some(a) => {
                    if let crate::model::Reuse::Fork { src, live } = a.kind {
                        let (ns, bytes) = d.s.last_fork;
                        eprintln!(
                            "job {}: fork slot {} <- slot {src} ({}) at {} of {} prompt tokens: copy {:.1} ms, slot holds {:.1} MiB{}",
                            j.id,
                            a.slot,
                            if live { "live" } else { "idle" },
                            a.reuse,
                            j.prompt.len(),
                            ns as f64 / 1e6,
                            mib(bytes),
                            j.t_wait.map_or(String::new(), |t| format!(", waited {:.1} s", t.elapsed().as_secs_f64()))
                        );
                    }
                    // A reused slot keeps its spec counters; acceptance restarts when this
                    // request samples under different parameters (rank 0 only).
                    d.s.spec_regime(a.slot, regime_key(j.params.temperature, j.params.top_p, j.params.top_k));
                    j.slot = Some(a.slot);
                    j.fed = a.reuse;
                    j.n_reused = a.reuse;
                    j.phase = Phase::Prefill;
                    ops.extend(a.ops);
                    if j.stream && !j.sse_open {
                        let _ = j.tx.send(Down::SseOpen);
                        j.sse_open = true;
                    }
                }
                None => {}
            }
        }

        // Exact cache hits already sit at the prompt end: sample the stored tail (or roll one
        // token back and refeed it) before this step's entries are built.
        for j in jobs.iter_mut() {
            if j.phase != Phase::Prefill || j.fed < j.prompt.len() {
                continue;
            }
            let slot = j.slot.unwrap();
            if let Some(cands) = d.s.tail(slot) {
                // Checkpoint the prompt before the continuation token is fed in this same step.
                let op = StepOp::Checkpoint { slot };
                d.s.apply_op(d.w, &op)?;
                ops.push(op);
                j.prompt_s = j.t0.elapsed().as_secs_f64();
                j.t_gen = Some(Instant::now());
                j.saw_prefill_logits = true;
                on_logits(j, &cands, tk, d.s, model, false);
            } else if j.fed > 0 {
                let pos = d.s.pos_of(slot);
                let op = StepOp::Rollback { slot, pos: (pos - 1) as u32 };
                match d.s.apply_op(d.w, &op) {
                    Ok(()) => {
                        ops.push(op);
                        j.fed = pos - 1;
                    }
                    Err(e) => {
                        let _ = j.tx.send(Down::Json(500, json!({"error": {"message": format!("prefix rollback: {e:#}")}})));
                        j.phase = Phase::Done;
                    }
                }
            } else {
                let _ = j.tx.send(Down::Json(400, json!({"error": {"message": "empty prompt"}})));
                j.phase = Phase::Done;
            }
        }

        let decoding = jobs.iter().filter(|j| j.phase == Phase::Decode).count();
        let budget = if decoding == 0 { d.prefill_batch.max(1) } else { d.batch.max(1) };
        let mut left = budget;
        let mut entries: Vec<BatchEntry> = Vec::new();
        let spec_now = spec_on && decoding <= d.spec_max_seqs;
        for j in jobs.iter_mut() {
            if left == 0 {
                break;
            }
            if j.phase != Phase::Decode {
                continue;
            }
            if let Some(t) = j.next_tok.take() {
                let slot = j.slot.unwrap();
                let room = j.params.max_tokens.saturating_sub(j.n_gen);
                // Greedy and sampled sequences both draft (sampled unless `--spec-sample off`):
                // a sampled verify accepts by coupled sampling on rank 0, which emits exactly
                // the tokens plain sampling would for the same seed. Rank 0 plans the step
                // (gamma policy plus the copy extension) exactly as `generate` does; the op
                // carries the plan, and every rank cuts its drafts from it.
                let sampled = j.params.temperature > 0.0;
                let (gamma, copy) = if room > 0 && (!sampled || d.s.spec_sample) && spec_now && left > 1 {
                    plan_spec_for(d.s, slot, t, room.min(left - 1))
                } else {
                    (0, None)
                };
                if gamma == 0 && copy.is_none() {
                    entries.push(BatchEntry { slot, tokens: vec![t], want_logits: true, verify: false });
                    j.in_step = true;
                    j.expect_logits = true;
                    j.spec_step = false;
                    left -= 1;
                } else {
                    let width = plan_width(gamma, &copy);
                    entries.push(BatchEntry { slot, tokens: vec![t], want_logits: false, verify: true });
                    // Sampled (w19, `--draft-sample on`): the op carries a peek at the job's RNG
                    // (the verify's column i draws the (i+1)-th next value) and its parameters, so
                    // the drafter samples with the same uniforms; the job's RNG is not advanced.
                    // The confidence cut applies to DSpark's own steps only: a copy step's cut and
                    // longer verify depend on every drafted token.
                    let cut = if copy.is_some() { 0.0 } else { d.s.draft_cut.unwrap_or_else(|| crate::model::draft_cut_default(j.params.temperature)) };
                    let draw = (sampled && d.s.draft_sample).then_some(DraftDraw { rng: j.rng, temperature: j.params.temperature, top_p: j.params.top_p, top_k: j.params.top_k.min(u32::MAX as usize) as u32, cut });
                    ops.push(StepOp::SpecDraft { slot, gamma: gamma as u32, keep: room as u32, copy, sample: sampled, draw });
                    j.in_step = true;
                    j.expect_logits = false;
                    j.spec_step = true;
                    left -= 1 + width;
                }
            }
        }
        // Prefill budget goes to the shortest remaining prefills first (ties: arrival order). An
        // agent's follow-up turn (tens of new tokens on a cached prefix) then starts in the next
        // step instead of waiting behind another conversation's 10K-token prefill (the soak saw
        // an 86-token turn wait 240 s). A long prefill still gets whatever the short ones leave,
        // and a short one leaves prefill after one step. Outputs do not depend on how tokens are
        // grouped into steps (batch invariance), and entries keep job order inside the step.
        let mut order: Vec<usize> = (0..jobs.len()).filter(|&i| jobs[i].phase == Phase::Prefill && jobs[i].fed < jobs[i].prompt.len()).collect();
        order.sort_by_key(|&i| jobs[i].prompt.len() - jobs[i].fed);
        if decoding > 0 && d.mixed_prefill > 0 {
            left = left.min(d.mixed_prefill);
        }
        let mut give = vec![0usize; jobs.len()];
        for &i in &order {
            if left == 0 {
                break;
            }
            let (fed, b, id) = (jobs[i].fed, jobs[i].share_end, jobs[i].id);
            let mut n = (jobs[i].prompt.len() - fed).min(left);
            // w26: a chunk that would cross the end of the shared block stops there, so the
            // block's end can be checkpointed (chunk boundaries do not change any logit).
            if b > fed && b < fed + n {
                n = b - fed;
            }
            // w27: and at the prefix a waiting request shares with this prompt, so that request
            // forks this slot right after the chunk (batch invariance: no logit changes).
            if let Some(p) = jobs.iter().filter_map(|q| q.wait.filter(|wt| wt.src == id && wt.pos > fed).map(|wt| wt.pos)).min() {
                if p < fed + n {
                    n = p - fed;
                }
            }
            give[i] = n;
            left -= n;
        }
        health.prefill_tokens.fetch_add(give.iter().sum::<usize>(), Ordering::Relaxed);
        health.waiting.store(jobs.iter().filter(|j| j.wait.is_some()).count(), Ordering::Relaxed);
        for (j, &n) in jobs.iter_mut().zip(&give) {
            if n == 0 {
                continue;
            }
            let toks = j.prompt[j.fed..j.fed + n].to_vec();
            let fin = j.fed + n == j.prompt.len();
            entries.push(BatchEntry { slot: j.slot.unwrap(), tokens: toks, want_logits: fin, verify: false });
            j.fed += n;
            j.in_step = true;
            j.expect_logits = fin;
            if j.share_end > 0 && j.fed == j.share_end {
                // Applied at the start of the next step, after this chunk is in the cache.
                j.pending_ops.push(StepOp::Checkpoint { slot: j.slot.unwrap() });
            }
        }

        let queued_only = jobs.iter().all(|j| j.phase == Phase::Queued || j.phase == Phase::Done);
        if ops.is_empty() && entries.is_empty() {
            if queued_only && jobs.iter().any(|j| j.phase == Phase::Queued) {
                for j in jobs.iter_mut().filter(|j| j.phase == Phase::Queued) {
                    let _ = j.tx.send(Down::Json(503, json!({"error": {"message": "KV budget or max sequences exceeded"}})));
                    j.phase = Phase::Done;
                }
                jobs.retain(|j| j.phase != Phase::Done);
            }
            continue;
        }

        // The snapshot /health serves while this step runs (admission above changed the counts).
        health.publish(d.s, true);
        let mut desc = StepDesc { ops, entries };
        broadcast_desc(d.comm, &desc)?;
        let pure_decode = !desc.entries.is_empty() && desc.entries.iter().all(|e| e.tokens.len() == 1);
        let epoch = meter.as_ref().map(|m| m.lock().unwrap().epoch);
        let t_step = Instant::now();
        let stepped = if desc.entries.is_empty() {
            if let Some(p) = spec_ptr {
                // SAFETY: `spec` still owns this reference. No other borrow of it is live.
                crate::model::sync_drafter(unsafe { &mut *p }, &desc.ops);
            }
            None
        } else {
            let result = {
                let drafter = match spec_ptr {
                    // SAFETY: `spec` still owns this reference and is not used again.
                    // The `&mut` lives only for this step, so iterations do not alias.
                    Some(p) => Some(unsafe { &mut *p }),
                    None => None,
                };
                let mut sampler = JobSampler { seqs: jobs.iter_mut().filter(|j| j.spec_step && j.params.temperature > 0.0).map(|j| (j.slot.unwrap(), &j.params, &mut j.rng)).collect() };
                let sampler: Option<&mut dyn SpecSampler> = if sampler.seqs.is_empty() { None } else { Some(&mut sampler) };
                execute_step(d.w, d.s, d.comm, drafter, &mut desc.entries, &desc.ops, sampler)
            };
            Some(result?)
        };
        let step_ms = t_step.elapsed().as_secs_f64() * 1e3;
        // w24: the drafter's per-slot cache counts toward the budget (rank 0 decides from it).
        if let Some(p) = spec_ptr {
            // SAFETY: as above; this shared borrow ends before the next step's `&mut`.
            let dr: &dyn Drafter = unsafe { &*p };
            for slot in 0..d.s.n_slots() as u32 {
                d.s.set_drafter_bytes(slot, dr.mem_bytes(slot));
            }
        }
        // One sequence's plain decode token and nothing else: its plain step cost (the policy
        // prices plain from it for sampled sequences).
        let solo_plain = desc.entries.len() == 1 && desc.entries[0].tokens.len() == 1 && !desc.entries[0].verify && !desc.ops.iter().any(|op| matches!(op, StepOp::SpecDraft { .. }));
        let (out, commits): (Option<crate::model::StepOut>, Vec<VerifyCommit>) = match stepped {
            None => (None, Vec::new()),
            Some((out, commits)) => (Some(out), commits),
        };
        let mut decode_emitted = 0u64;
        if let Some(out) = out {
            for j in jobs.iter_mut() {
                if !j.in_step {
                    continue;
                }
                j.in_step = false;
                if j.spec_step {
                    j.spec_step = false;
                    let slot = j.slot.unwrap();
                    let c = commits.iter().find(|c| c.slot == slot).context("missing spec commit")?;
                    let mut stopped = false;
                    for &t in &c.extra {
                        if j.n_gen >= j.params.max_tokens {
                            break;
                        }
                        if t == tk.eos {
                            j.finish = "stop";
                            finish_job(j, d.s, model);
                            stopped = true;
                            break;
                        }
                        j.n_gen += 1;
                        j.ids.push(t);
                        let ended = emit_piece(j, tk, t, model);
                        decode_emitted += 1;
                        if ended {
                            // Stop string (or the single tool call) inside the accepted run.
                            j.finish = "stop";
                            finish_job(j, d.s, model);
                            stopped = true;
                            break;
                        }
                    }
                    if stopped {
                        continue;
                    }
                    if c.eos_stop || c.bonus == tk.eos {
                        j.finish = "stop";
                        finish_job(j, d.s, model);
                    } else if j.n_gen >= j.params.max_tokens {
                        j.finish = "length";
                        finish_job(j, d.s, model);
                    } else {
                        j.n_gen += 1;
                        j.ids.push(c.bonus);
                        let ended = emit_piece(j, tk, c.bonus, model);
                        decode_emitted += 1;
                        if ended {
                            j.finish = "stop";
                            finish_job(j, d.s, model);
                        } else {
                            j.next_tok = Some(c.bonus);
                            j.phase = Phase::Decode;
                        }
                    }
                    continue;
                }
                if !j.expect_logits {
                    continue;
                }
                j.expect_logits = false;
                let slot = j.slot.unwrap();
                let pack = out.per_seq.iter().find(|p| p.slot == slot).context("missing logits for slot")?;
                let from_prefill = j.phase == Phase::Prefill;
                let before = j.n_gen;
                on_logits(j, &pack.cands, tk, d.s, model, from_prefill);
                if !from_prefill && spec_on && j.phase == Phase::Decode {
                    d.s.note_acceptance(slot, 0, 0, 0, 0, 0);
                    d.s.note_copy(slot, false, false, false, false);
                    if solo_plain && j.params.temperature > 0.0 {
                        d.s.note_plain(slot, step_ms);
                    }
                }
                if j.n_gen > before {
                    decode_emitted += (j.n_gen - before) as u64;
                }
            }
        }
        if pure_decode {
            if let Some(m) = &meter {
                let mut g = m.lock().unwrap();
                if Some(g.epoch) == epoch {
                    if g.t0.is_none() {
                        g.t0 = Some(t_step);
                    }
                    g.t1 = Some(Instant::now());
                    g.tokens += decode_emitted;
                    g.steps += 1;
                }
            }
        }
        for j in jobs.iter_mut() {
            j.in_step = false;
        }
    }
    Ok(())
}

/// Request fields this server cannot honour. A clear 400 beats silently ignoring them.
fn unsupported(req: &Value) -> Option<String> {
    if let Some(n) = req.get("n").filter(|v| !v.is_null()) {
        if n.as_u64() != Some(1) {
            return Some(format!("n = {n} is not supported (one choice per request)"));
        }
    }
    if let Some(rf) = req.get("response_format").filter(|v| !v.is_null()) {
        let ty = rf.get("type").and_then(|t| t.as_str()).unwrap_or("");
        if ty != "text" {
            return Some(format!("response_format type \"{ty}\" is not supported (no constrained decoding)"));
        }
    }
    if req.get("logprobs").and_then(|v| v.as_bool()) == Some(true) || req.get("top_logprobs").is_some_and(|v| !v.is_null()) {
        return Some("logprobs are not supported".into());
    }
    None
}

/// The prompt and output parser of a request, or a client error.
fn build_prompt(chat: bool, req: &Value, s: &Session, tk: &Tokenizer, tmpl: &ChatTemplate, id_prefix: String) -> std::result::Result<(Vec<u32>, OutParser), String> {
    if let Some(e) = unsupported(req) {
        return Err(e);
    }
    let stops = toolcall::stop_strings(req.get("stop"))?;
    if !chat {
        // OpenAI also allows a token-id array as the prompt.
        let prompt = match req.get("prompt") {
            Some(Value::String(p)) => tk.encode(p, true),
            Some(Value::Array(a)) if !a.is_empty() && a.iter().all(|x| x.as_u64().is_some_and(|t| (t as usize) < tk.n_vocab())) => {
                a.iter().map(|x| x.as_u64().unwrap() as u32).collect()
            }
            _ => return Err("prompt required (a string or an array of token ids)".into()),
        };
        return Ok((prompt, OutParser::new(false, Tools::Off, false, stops, String::new())));
    }
    let messages = req.get("messages").ok_or("messages required")?;
    let messages = crate::chat::normalize_messages(messages)?;
    let tools = req.get("tools").filter(|t| t.as_array().is_some_and(|a| !a.is_empty()));
    let names = match tools {
        Some(t) => toolcall::tool_names(t)?,
        None => Vec::new(),
    };
    let choice = toolcall::tool_choice(req.get("tool_choice"), &names)?;
    let mut extra = serde_json::Map::new();
    if let Some(e) = req.get("reasoning_effort") {
        extra.insert("reasoning_effort".into(), e.clone());
    }
    // tool_choice "none": the tools are not declared to the model at all, so it has nothing to call.
    if let (Some(t), false) = (tools, choice == Choice::None) {
        extra.insert("tools".into(), t.clone());
    }
    let mut text = tmpl.render(&messages, &Value::Object(extra)).map_err(|e| format!("{e:#}"))?;
    let parse = match (&choice, tools) {
        (_, None) => Tools::Off,
        (Choice::None, Some(_)) => Tools::AsText,
        _ => Tools::Parse(names),
    };
    // A named choice means that one call (OpenAI returns exactly it), so stop when it closes.
    let single = req.get("parallel_tool_calls").and_then(|v| v.as_bool()) == Some(false) || matches!(choice, Choice::Named(_));
    let mut parser = OutParser::new(true, parse, single, stops, id_prefix);
    if let Choice::Named(name) = &choice {
        // Forced call: the prompt ends with the call's header, as the template renders an
        // assistant tool call, and the model writes the JSON body. No reasoning block first.
        text.push_str(&toolcall::forced_opening(name));
        parser.forced(name);
    }
    let prompt = tk.encode(&text, true);
    if prompt.is_empty() || prompt.len() >= s.max_ctx {
        return Err(format!("{PAST_CONTEXT}{} tokens does not fit the {}-token context", prompt.len(), s.max_ctx));
    }
    Ok((prompt, parser))
}

/// Start of the message for a prompt past the context (it gets [`context_error`]'s code).
const PAST_CONTEXT: &str = "prompt of ";

/// The 400 body of a request whose prompt leaves too little of the context (OpenAI's
/// `context_length_exceeded` shape, which clients that compact on context errors look for).
fn context_error(msg: String) -> Value {
    json!({"error": {"message": msg, "type": "invalid_request_error", "code": "context_length_exceeded"}})
}

#[allow(clippy::too_many_arguments)]
fn ingest(jobs: &mut Vec<Job>, req: Req, next_id: &mut u64, s: &Session, tk: &Tokenizer, tmpl: &ChatTemplate, model: &str, opts: &ReqOpts) -> Result<()> {
    match req {
        Req::Shutdown => {}
        Req::Gen { chat, body, tx, cancel } => {
            let req: Value = match serde_json::from_slice(&body) {
                Ok(v) => v,
                Err(e) => {
                    let _ = tx.send(Down::Json(400, json!({"error": {"message": format!("invalid JSON body: {e}")}})));
                    return Ok(());
                }
            };
            let id = *next_id;
            let created = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs();
            // Tool-call ids: unique within this server process and unlikely to repeat across restarts.
            let id_prefix = format!("call_{:x}{id}", created & 0xffff_ffff);
            let (prompt, mut parser) = match build_prompt(chat, &req, s, tk, tmpl, id_prefix) {
                Ok(x) => x,
                Err(msg) => {
                    let code = if msg.starts_with(PAST_CONTEXT) { context_error(msg) } else { json!({"error": {"message": msg, "type": "invalid_request_error"}}) };
                    let _ = tx.send(Down::Json(400, code));
                    return Ok(());
                }
            };
            if opts.tool_undeclared {
                parser.allow_undeclared();
            }
            let mut p = Params::from(&req);
            let room = s.max_ctx - prompt.len();
            if p.max_tokens == usize::MAX && room < MIN_REPLY_ROOM {
                // No cap given and almost no room: refuse, as for a prompt past the context, so
                // the client can compact instead of getting a reply cut off inside its reasoning.
                // With max_tokens set, the cap is clamped below as before.
                let msg = format!(
                    "prompt of {} tokens leaves {room} tokens of the {}-token context for the reply (at least {MIN_REPLY_ROOM} are needed when max_tokens is not set): reduce the length of the messages or set max_tokens",
                    prompt.len(),
                    s.max_ctx
                );
                let _ = tx.send(Down::Json(400, context_error(msg)));
                return Ok(());
            }
            // Every position must fit the KV cache: the last generated token is fed at ctx - 1.
            p.max_tokens = p.max_tokens.min(room);
            let share_end = match opts.markers {
                Some((sys, end)) => {
                    let b = crate::chat::shared_prefix_end(&prompt, sys, end);
                    if b >= s.share_min { b } else { 0 }
                }
                None => 0,
            };
            let stream = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
            let include_usage = req.get("stream_options").and_then(|o| o.get("include_usage")).and_then(|v| v.as_bool()).unwrap_or(false);
            *next_id += 1;
            let _ = model;
            jobs.push(Job {
                id,
                prompt,
                rng: p.seed,
                params: p,
                raw: !chat,
                stream,
                tx,
                slot: None,
                fed: 0,
                phase: Phase::Queued,
                next_tok: None,
                pending_ops: Vec::new(),
                in_step: false,
                expect_logits: false,
                spec_step: false,
                saw_prefill_logits: false,
                parser,
                cancel,
                include_usage,
                pending_utf: Vec::new(),
                text: String::new(),
                thinking: String::new(),
                calls: Vec::new(),
                n_gen: 0,
                ids: Vec::new(),
                n_reused: 0,
                n_reasoning: 0,
                finish: "length",
                t0: Instant::now(),
                created,
                prompt_s: 0.0,
                t_gen: None,
                sse_open: false,
                share_end,
                wait: None,
                t_wait: None,
            });
        }
    }
    Ok(())
}

#[allow(dead_code)]
fn _comm_check(c: &dyn Comm) -> usize {
    c.size()
}

const SMOKE_USERS: [&str; 4] = [
    "Reply with the single word alpha.",
    "Reply with the single word beta.",
    "Reply with the single word gamma.",
    "Reply with the single word delta.",
];

fn chat_body(user: &str, max_tokens: usize, prior: Option<(&str, &str)>) -> Value {
    let mut messages = Vec::new();
    if let Some((prev_user, prev_answer)) = prior {
        messages.push(json!({"role": "user", "content": prev_user}));
        messages.push(json!({"role": "assistant", "content": prev_answer}));
    }
    messages.push(json!({"role": "user", "content": user}));
    json!({
        "model": "inkling-2-mini",
        "temperature": 0,
        "max_tokens": max_tokens,
        "messages": messages,
    })
}

fn curl_json(port: u16, path: &str, body: Option<&str>) -> Result<Value> {
    let url = format!("http://127.0.0.1:{port}{path}");
    let mut cmd = Command::new("curl");
    cmd.args(["-sS", "--max-time", "900"]);
    let _keep;
    if let Some(body) = body {
        // One file per request: concurrent smoke threads must not share a name. A timestamp is
        // not enough (macOS clocks tick in microseconds, so threads started together collided and
        // sent one request's body several times).
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let file = std::env::temp_dir().join(format!("quill-smoke-{}-{n}.json", std::process::id()));
        std::fs::write(&file, body).with_context(|| format!("write {}", file.display()))?;
        cmd.args(["-H", "Content-Type: application/json", "--data-binary"]).arg(format!("@{}", file.display()));
        _keep = Some(file);
    } else {
        _keep = None;
    }
    let out = cmd.arg(&url).output().with_context(|| format!("curl {url}"))?;
    if !out.status.success() {
        bail!("curl {url} failed: {}", String::from_utf8_lossy(&out.stderr));
    }
    serde_json::from_slice(&out.stdout).with_context(|| format!("curl {url} body: {}", String::from_utf8_lossy(&out.stdout)))
}

fn wait_health(port: u16) -> Result<Value> {
    let mut last = String::from("no attempt");
    for _ in 0..200 {
        match curl_json(port, "/health", None) {
            Ok(v) => return Ok(v),
            Err(e) => last = format!("{e:#}"),
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    bail!("server did not answer /health: {last}");
}

fn visible(v: &Value) -> Result<(String, String, String)> {
    if let Some(err) = v.get("error") {
        bail!("{err}");
    }
    let ch = v.get("choices").and_then(|c| c.get(0)).context("no choices")?;
    let msg = ch.get("message").context("no message")?;
    let content = msg.get("content").and_then(|x| x.as_str()).unwrap_or("").to_string();
    let reasoning = msg.get("reasoning_content").and_then(|x| x.as_str()).unwrap_or("").to_string();
    let finish = ch.get("finish_reason").and_then(|x| x.as_str()).unwrap_or("").to_string();
    Ok((content, reasoning, finish))
}

fn one_line(s: &str) -> String {
    let t = s.replace('\n', "\\n");
    if t.chars().count() > 180 {
        let end: String = t.chars().take(180).collect();
        format!("{end}...")
    } else {
        t
    }
}

fn meter_reset(meter: &Mutex<DecodeMeter>) {
    meter.lock().unwrap().reset();
}

fn meter_rate(meter: &Mutex<DecodeMeter>, label: &str) -> f64 {
    let g = meter.lock().unwrap();
    let rate = g.tok_s();
    let span = match (g.t0, g.t1) {
        (Some(a), Some(b)) => b.duration_since(a).as_secs_f64(),
        _ => 0.0,
    };
    eprintln!("SMOKE meter {label} steps={} tokens={} span_s={span:.3} tok_s={rate:.2}", g.steps, g.tokens);
    rate
}

fn post_chat(port: u16, body: &Value) -> Result<Value> {
    curl_json(port, "/v1/chat/completions", Some(&body.to_string()))
}

fn smoke_curls(port: u16, gen: usize, meter: &Mutex<DecodeMeter>) -> Result<()> {
    let health = wait_health(port)?;
    for k in ["status", "active_sequences", "cached_slots", "context"] {
        if health.get(k).is_none() {
            bail!("health missing {k}: {health}");
        }
    }
    eprintln!("SMOKE health {health}");

    let bodies: Vec<Value> = SMOKE_USERS.iter().map(|u| chat_body(u, gen, None)).collect();
    meter_reset(meter);
    let solo0 = post_chat(port, &bodies[0])?;
    let single = meter_rate(meter, "single");
    let mut solos = vec![solo0];
    for b in &bodies[1..] {
        solos.push(post_chat(port, b)?);
    }
    let mut fails = Vec::new();
    for (i, v) in solos.iter().enumerate() {
        match visible(v) {
            Ok((content, reasoning, finish)) => {
                let n = v["usage"]["completion_tokens"].as_u64().unwrap_or(0);
                let s = v["usage"]["completion_time_s"].as_f64().unwrap_or(0.0);
                let cached = v["usage"]["cached_tokens"].as_u64().unwrap_or(0);
                eprintln!(
                    "SMOKE solo i={i} tokens={n} decode_s={s:.3} tok_s={:.2} cached={cached} finish={finish} content={} reasoning={}",
                    n as f64 / s.max(1e-9),
                    one_line(&content),
                    one_line(&reasoning)
                );
            }
            Err(e) => fails.push(format!("solo {i}: {e:#}")),
        }
    }

    meter_reset(meter);
    let conc2 = concurrent_chat(port, &bodies[..2])?;
    let agg2 = meter_rate(meter, "agg2");
    check_match("conc2", &solos[..2], &conc2, &mut fails);

    meter_reset(meter);
    let conc4 = concurrent_chat(port, &bodies)?;
    let agg4 = meter_rate(meter, "agg4");
    check_match("conc4", &solos, &conc4, &mut fails);

    let (answer, _) = match visible(&solos[0]) {
        Ok((content, _, _)) => (content, ()),
        Err(_) => (String::new(), ()),
    };
    let follow_body = chat_body("Reply with the single word omega.", gen.min(16), Some((SMOKE_USERS[0], &answer)));
    let follow = post_chat(port, &follow_body)?;
    let prompt_n = solos[0]["usage"]["prompt_tokens"].as_u64().unwrap_or(0);
    let cached = follow["usage"]["cached_tokens"].as_u64().unwrap_or(0);
    let follow_prompt = follow["usage"]["prompt_tokens"].as_u64().unwrap_or(0);
    eprintln!("SMOKE follow cached={cached} first_prompt={prompt_n} follow_prompt={follow_prompt}");
    if cached == 0 || (prompt_n > 0 && cached + 8 < prompt_n) {
        fails.push(format!("follow-up reused {cached} tokens; first prompt was {prompt_n}"));
    }

    let health2 = curl_json(port, "/health", None)?;
    eprintln!("SMOKE health-after {health2}");
    if health2.get("cached_slots").is_none() {
        fails.push("health-after missing cached_slots".into());
    }

    let ratio = if single > 0.0 { agg4 / single } else { 0.0 };
    let perf = if ratio + 1e-9 >= 1.8 { "PASS" } else { "SHORT" };
    eprintln!("SMOKE perf single={single:.2} agg2={agg2:.2} agg4={agg4:.2} ratio={ratio:.3} target=1.8 status={perf}");
    if fails.is_empty() {
        eprintln!("SMOKE result PASS");
        Ok(())
    } else {
        for f in &fails {
            eprintln!("SMOKE FAIL {f}");
        }
        eprintln!("SMOKE result FAIL");
        bail!("{}", fails.join("; "));
    }
}

fn concurrent_chat(port: u16, bodies: &[Value]) -> Result<Vec<Value>> {
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for b in bodies {
            handles.push(scope.spawn(|| post_chat(port, b)));
        }
        handles.into_iter().map(|h| h.join().expect("curl thread")).collect()
    })
}

fn check_match(tag: &str, solos: &[Value], conc: &[Value], fails: &mut Vec<String>) {
    if solos.len() != conc.len() {
        fails.push(format!("{tag}: {} solos vs {} concurrent", solos.len(), conc.len()));
        return;
    }
    for (i, (s, c)) in solos.iter().zip(conc.iter()).enumerate() {
        match (visible(s), visible(c)) {
            (Ok(a), Ok(b)) if a == b => eprintln!("SMOKE {tag} i={i} match=1"),
            (Ok(a), Ok(b)) => {
                eprintln!("SMOKE {tag} i={i} match=0");
                fails.push(format!("{tag} {i} solo content={} reasoning={} vs conc content={} reasoning={}", one_line(&a.0), one_line(&a.1), one_line(&b.0), one_line(&b.1)));
            }
            (Err(e), _) => fails.push(format!("{tag} {i} solo unreadable: {e:#}")),
            (_, Err(e)) => fails.push(format!("{tag} {i} conc unreadable: {e:#}")),
        }
    }
}

/// Workers mirror rank 0 until a zero header (shutdown).
pub fn worker_loop<C: StepComm>(w: &Weights, s: &mut Session, comm: &mut C, drafter: &mut dyn Drafter) -> Result<()> {
    let n = crate::model::step_head_len();
    loop {
        let mut head = vec![0u32; n];
        comm.broadcast_u32(&mut head)?;
        if !worker_once(w, s, comm, &head, drafter)? {
            break;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    //! The real scheduler and worker loop on the tiny model over ThreadComm (2 ranks), plus the
    //! connection-side health snapshot and disconnect detection over real sockets.
    use super::*;
    use crate::comm::ThreadComm;
    use crate::gguf::{Header, Meta};
    use crate::model::batch_test::tiny;
    use crate::model::NgramDrafter;
    use crate::pool::Pool;
    use std::collections::HashMap;

    /// Test-only broadcast over all_gather: u32 bit patterns ride in f32 slots. ThreadComm's
    /// all_gather only copies, so the bits arrive unchanged.
    impl StepComm for ThreadComm {
        fn broadcast_u32(&mut self, v: &mut [u32]) -> Result<()> {
            let mine: Vec<f32> = v.iter().map(|&x| f32::from_bits(x)).collect();
            let mut all = Vec::new();
            self.all_gather(&mine, &mut all);
            let n = v.len();
            for (d, s) in v.iter_mut().zip(&all[..n]) {
                *d = s.to_bits();
            }
            Ok(())
        }
    }

    /// 32 one-character tokens for the tiny model's 32-token vocabulary (ASCII, so every
    /// token is one visible char). EOS is outside the vocabulary: generation ends by length.
    fn tiny_tokenizer() -> Tokenizer {
        let chars: Vec<char> = ('a'..='z').chain('0'..='5').collect();
        assert_eq!(chars.len(), 32);
        let mut meta = HashMap::new();
        meta.insert("tokenizer.ggml.tokens".to_string(), Meta::Arr(chars.iter().map(|c| Meta::Str(c.to_string())).collect()));
        meta.insert("tokenizer.ggml.merges".to_string(), Meta::Arr(Vec::new()));
        meta.insert("tokenizer.ggml.token_type".to_string(), Meta::Arr(vec![Meta::U32(1); 32]));
        meta.insert("tokenizer.ggml.eos_token_id".to_string(), Meta::U32(999));
        Tokenizer::from_header(&Header { meta, tensors: HashMap::new(), data_start: 0 }).unwrap()
    }

    const TINY_CTX: usize = 1024;

    /// Rank 0 runs `sched`, rank 1 `worker_loop`; `drive` submits requests on this thread and
    /// ends with Shutdown. Returns every slot's cached token list on each rank.
    fn serve_tiny<F: FnOnce(&Sender<Req>)>(drive: F) -> Vec<Vec<Vec<u32>>> {
        serve_tiny_budget(None, drive)
    }

    /// `serve_tiny` with the KV budget in bytes (None: 1000 MB, effectively unlimited here).
    fn serve_tiny_budget<F: FnOnce(&Sender<Req>)>(budget: Option<usize>, drive: F) -> Vec<Vec<Vec<u32>>> {
        serve_tiny_cfg(budget, 0, drive)
    }

    /// `serve_tiny` with the KV budget in bytes and `--mixed-prefill`.
    fn serve_tiny_cfg<F: FnOnce(&Sender<Req>)>(budget: Option<usize>, mixed_prefill: usize, drive: F) -> Vec<Vec<Vec<u32>>> {
        serve_tiny_opts(budget, mixed_prefill, None, drive)
    }

    /// The tiny tokenizer with ids 30 and 31 as the system-message delimiters (w26 tests).
    fn marker_tokenizer() -> Tokenizer {
        let mut toks: Vec<String> = ('a'..='z').chain('0'..='3').map(|c| c.to_string()).collect();
        toks.push("<|message_system|>".into());
        toks.push("<|end_message|>".into());
        let mut meta = HashMap::new();
        meta.insert("tokenizer.ggml.tokens".to_string(), Meta::Arr(toks.iter().map(|c| Meta::Str(c.clone())).collect()));
        meta.insert("tokenizer.ggml.merges".to_string(), Meta::Arr(Vec::new()));
        let types: Vec<Meta> = (0..32).map(|i| Meta::U32(if i >= 30 { 3 } else { 1 })).collect();
        meta.insert("tokenizer.ggml.token_type".to_string(), Meta::Arr(types));
        meta.insert("tokenizer.ggml.eos_token_id".to_string(), Meta::U32(999));
        Tokenizer::from_header(&Header { meta, tensors: HashMap::new(), data_start: 0 }).unwrap()
    }

    /// `serve_tiny_cfg` plus w26 prefix sharing: `share` = Some((on, share_min)) serves with the
    /// marker tokenizer (system blocks are found) and those settings; None keeps the defaults
    /// and the plain tiny tokenizer.
    fn serve_tiny_opts<F: FnOnce(&Sender<Req>)>(budget: Option<usize>, mixed_prefill: usize, share: Option<(bool, usize)>, drive: F) -> Vec<Vec<Vec<u32>>> {
        let comms = ThreadComm::group(2);
        let (req_tx, req_rx) = mpsc::channel();
        let mut req_rx = Some(req_rx);
        let (done_tx, done_rx) = mpsc::channel();
        std::thread::scope(|scope| {
            for (rank, mut comm) in comms.into_iter().enumerate() {
                let rx = if rank == 0 { req_rx.take() } else { None };
                let done_tx = done_tx.clone();
                scope.spawn(move || {
                    let w = tiny(rank, 2);
                    let mut s = Session::new(&w, TINY_CTX, Pool::new(2, None));
                    s.max_seqs = 4;
                    s.kv_budget_mb = 1000;
                    s.kv_budget_bytes = budget;
                    s.free_slot(0);
                    if let Some((on, min)) = share {
                        s.prefix_share = on;
                        s.share_min = min;
                    }
                    if rank == 0 {
                        let tk = if share.is_some() { marker_tokenizer() } else { tiny_tokenizer() };
                        let tmpl = ChatTemplate::new("unused").unwrap();
                        let health = HealthSnap::default();
                        let d = Driver { w: &w, s: &mut s, comm: &mut comm, batch: 8, prefill_batch: 16, spec: None, spec_max_seqs: 2, mixed_prefill, tool_undeclared: false };
                        sched(d, &tk, &tmpl, "tiny", rx.unwrap(), None, &health).unwrap();
                    } else {
                        worker_loop(&w, &mut s, &mut comm, &mut NgramDrafter::new()).unwrap();
                    }
                    let toks: Vec<Vec<u32>> = (0..8).map(|i| s.tokens_of(i)).collect();
                    done_tx.send((rank, toks)).unwrap();
                });
            }
            drive(&req_tx);
        });
        drop(done_tx);
        let mut out = vec![Vec::new(), Vec::new()];
        for (rank, toks) in done_rx {
            out[rank] = toks;
        }
        out
    }

    fn gen_req(prompt: &[u32], max_tokens: usize, stream: bool) -> (Req, Receiver<Down>, Arc<AtomicBool>) {
        let body = json!({"prompt": prompt, "max_tokens": max_tokens, "temperature": 0, "stream": stream}).to_string().into_bytes();
        let (tx, rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        (Req::Gen { chat: false, body, tx, cancel: Arc::clone(&cancel) }, rx, cancel)
    }

    fn json_text(d: Down) -> String {
        match d {
            Down::Json(200, v) => v["choices"][0]["text"].as_str().unwrap().to_string(),
            Down::Json(code, v) => panic!("HTTP {code}: {v}"),
            _ => panic!("expected a JSON reply"),
        }
    }

    /// Streamed text until `n` text chunks were seen (`n` = usize::MAX: until the channel ends).
    /// Returns the text and whether the stream closed normally ([DONE]).
    fn read_stream(rx: &Receiver<Down>, n: usize) -> (String, bool) {
        let mut text = String::new();
        let mut seen = 0;
        while seen < n {
            match rx.recv() {
                Ok(Down::Sse(v)) => {
                    if let Some(t) = v["choices"][0]["text"].as_str().filter(|t| !t.is_empty()) {
                        text.push_str(t);
                        seen += 1;
                    }
                }
                Ok(Down::SseClose) => return (text, true),
                Ok(_) => {}
                Err(_) => break,
            }
        }
        (text, false)
    }

    #[test]
    fn cancel_at_step_boundary_keeps_ranks_in_lockstep() {
        let pa = [1u32, 2, 3, 4, 5];
        let pb = [6u32, 7, 8];
        let pc = [9u32, 10, 11, 12];
        let (na, nb, nc) = (900, 120, 900);
        let solo = |p: &[u32], n: usize| {
            let mut out = String::new();
            serve_tiny(|tx| {
                let (r, rx, _) = gen_req(p, n, false);
                tx.send(r).unwrap();
                out = json_text(rx.recv().unwrap());
                tx.send(Req::Shutdown).unwrap();
            });
            out
        };
        let (sa, sb, sc) = (solo(&pa, na), solo(&pb, nb), solo(&pc, nc));
        assert_eq!((sa.len(), sb.len(), sc.len()), (na, nb, nc));

        // Together: A is cancelled by its flag (what the connection thread sets when the socket
        // closes), C by a failed send (its receiver is dropped), B must be unaffected.
        let (mut a_text, mut a_closed, mut c_text, mut b_text) = (String::new(), true, String::new(), String::new());
        let mut c_flag = None;
        let toks = serve_tiny(|tx| {
            let (ra, rxa, ca) = gen_req(&pa, na, true);
            let (rb, rxb, _) = gen_req(&pb, nb, false);
            let (rc, rxc, cc) = gen_req(&pc, nc, true);
            tx.send(ra).unwrap();
            tx.send(rb).unwrap();
            tx.send(rc).unwrap();
            let (head, _) = read_stream(&rxa, 3);
            ca.store(true, Ordering::Relaxed);
            let (c_head, _) = read_stream(&rxc, 3);
            drop(rxc);
            b_text = json_text(rxb.recv().unwrap());
            // A's channel ends without [DONE]: the scheduler dropped the job.
            let (rest, closed) = read_stream(&rxa, usize::MAX);
            a_text = head + &rest;
            a_closed = closed;
            c_text = c_head;
            c_flag = Some(cc);
            tx.send(Req::Shutdown).unwrap();
        });
        assert_eq!(b_text, sb, "B changed by the other jobs' cancellation");
        assert!(!a_closed, "A finished normally; the cancel did not take effect");
        assert!(a_text.len() < na && sa.starts_with(&a_text), "A's partial output is not a prefix of its solo output");
        assert!(sc.starts_with(&c_text));
        assert!(c_flag.unwrap().load(Ordering::Relaxed), "a failed send must cancel the job");
        // Lockstep: every slot holds the same tokens on both ranks, and both loops exited cleanly.
        assert_eq!(toks[0], toks[1]);
        let slot_len = |p: &[u32]| toks[0].iter().find(|t| t.starts_with(p)).map(|t| t.len()).unwrap();
        assert!(slot_len(&pa) < pa.len() + na, "A kept decoding after the cancel");
        assert!(slot_len(&pc) < pc.len() + nc, "C kept decoding after the failed send");
        assert_eq!(slot_len(&pb), pb.len() + nb);
    }

    #[test]
    fn stop_and_default_max_tokens_on_the_scheduler() {
        let p = [3u32, 1, 4, 1, 5];
        let mut full = String::new();
        let mut stopped = (String::new(), String::new(), String::new());
        let mut usage = Value::Null;
        serve_tiny(|tx| {
            // No max_tokens: generation runs to the end of the context.
            let (r, rx, _) = gen_req(&p, 0, false);
            let Req::Gen { chat, tx: rtx, cancel, .. } = r else { unreachable!() };
            let body = json!({"prompt": p, "temperature": 0}).to_string().into_bytes();
            tx.send(Req::Gen { chat, body, tx: rtx, cancel }).unwrap();
            let Down::Json(200, v) = rx.recv().unwrap() else { panic!() };
            full = v["choices"][0]["text"].as_str().unwrap().to_string();
            usage = v["usage"].clone();
            // A stop string taken from the middle of that output, streamed.
            let stop: String = full.chars().skip(40).take(3).collect();
            let (tx2, rx2) = mpsc::channel();
            let body = json!({"prompt": p, "temperature": 0, "stream": true, "stop": [stop.clone(), "never-there"], "stream_options": {"include_usage": true}});
            tx.send(Req::Gen { chat: false, body: body.to_string().into_bytes(), tx: tx2, cancel: Arc::new(AtomicBool::new(false)) }).unwrap();
            let mut text = String::new();
            let mut finish = String::new();
            let mut usage_chunk = false;
            while let Ok(d) = rx2.recv() {
                match d {
                    Down::Sse(v) => {
                        if let Some(t) = v["choices"][0]["text"].as_str() {
                            text.push_str(t);
                        }
                        if let Some(f) = v["choices"][0]["finish_reason"].as_str() {
                            finish = f.to_string();
                        }
                        usage_chunk |= v.get("usage").is_some();
                    }
                    Down::SseClose => break,
                    _ => {}
                }
            }
            assert!(usage_chunk, "include_usage chunk missing");
            stopped = (stop, text, finish);
            tx.send(Req::Shutdown).unwrap();
        });
        assert_eq!(full.len(), TINY_CTX - p.len(), "default max_tokens is the rest of the context");
        assert_eq!(usage["completion_tokens"].as_u64(), Some((TINY_CTX - p.len()) as u64));
        let (stop, text, finish) = stopped;
        let cut = full.find(&stop).unwrap();
        assert_eq!(text, full[..cut], "stop must trim at the first occurrence");
        assert_eq!(finish, "stop");
    }

    /// A follow-up that extends a finished request (an agent's next turn) reuses the whole
    /// cached sequence, and `usage` reports it where OpenAI clients look for it.
    #[test]
    fn usage_reports_prefix_reuse_like_openai() {
        let p = [3u32, 1, 4, 1, 5, 9, 2, 6];
        let mut usages = Vec::new();
        serve_tiny(|tx| {
            let (r, rx, _) = gen_req(&p, 20, false);
            tx.send(r).unwrap();
            let Down::Json(200, v1) = rx.recv().unwrap() else { panic!() };
            // The tiny tokenizer maps each character back to one token id.
            let chars: Vec<char> = ('a'..='z').chain('0'..='5').collect();
            let gen: Vec<u32> = v1["choices"][0]["text"].as_str().unwrap().chars().map(|c| chars.iter().position(|&x| x == c).unwrap() as u32).collect();
            assert_eq!(gen.len(), 20);
            let mut p2 = p.to_vec();
            p2.extend(&gen);
            p2.extend([7u32, 7, 7]);
            let (r, rx, _) = gen_req(&p2, 4, false);
            tx.send(r).unwrap();
            let Down::Json(200, v2) = rx.recv().unwrap() else { panic!() };
            usages = vec![v1["usage"].clone(), v2["usage"].clone()];
            tx.send(Req::Shutdown).unwrap();
        });
        let (u1, u2) = (&usages[0], &usages[1]);
        assert_eq!(u1["prompt_tokens_details"]["cached_tokens"].as_u64(), Some(0), "{u1}");
        assert_eq!(u1["completion_tokens_details"]["reasoning_tokens"].as_u64(), Some(0), "{u1}");
        assert_eq!(u2["prompt_tokens"].as_u64(), Some((p.len() + 23) as u64), "{u2}");
        // Prompt and all 20 generated tokens were fed, so the follow-up prefills only its 3 new tokens.
        assert_eq!(u2["prompt_tokens_details"]["cached_tokens"].as_u64(), Some((p.len() + 20) as u64), "{u2}");
        assert_eq!(u2["cached_tokens"], u2["prompt_tokens_details"]["cached_tokens"], "{u2}");
        assert_eq!(u2["total_tokens"].as_u64(), Some((p.len() + 23 + 4) as u64), "{u2}");
    }

    /// A short prefill queued behind a long one starts at once (shortest remaining prefill
    /// first) and finishes while the long one is still prefilling; neither output changes.
    #[test]
    fn short_prefill_is_not_stuck_behind_a_long_one() {
        let long: Vec<u32> = (0..400u32).map(|i| (i * 7 + 3) % 32).collect();
        let short = [5u32, 9, 2, 6, 1];
        let solo = |p: Vec<u32>| {
            let mut text = String::new();
            serve_tiny(|tx| {
                let (r, rx, _) = gen_req(&p, 6, false);
                tx.send(r).unwrap();
                text = json_text(rx.recv().unwrap());
                tx.send(Req::Shutdown).unwrap();
            });
            text
        };
        let (want_long, want_short) = (solo(long.clone()), solo(short.to_vec()));
        let (mut got_long, mut got_short, mut long_done_first) = (String::new(), String::new(), true);
        serve_tiny(|tx| {
            let (ra, rxa, _) = gen_req(&long, 6, false);
            let (rb, rxb, _) = gen_req(&short, 6, false);
            // Both queued before the scheduler plans: the long request arrived first.
            tx.send(ra).unwrap();
            tx.send(rb).unwrap();
            let b = rxb.recv().unwrap();
            // 400 tokens at <= 16 per step: the long prefill cannot be done yet.
            let early = rxa.try_recv();
            long_done_first = early.is_ok();
            let a = match early {
                Ok(d) => d,
                Err(_) => rxa.recv().unwrap(),
            };
            tx.send(Req::Shutdown).unwrap();
            (got_short, got_long) = (json_text(b), json_text(a));
        });
        assert!(!long_done_first, "the short request waited for the long prefill");
        assert_eq!(got_short, want_short);
        assert_eq!(got_long, want_long);
    }

    /// w24: conversations whose caches together exceed the budget, through the real scheduler
    /// and worker loop. Admission and the step-boundary eviction free least recently used idle
    /// slots (broadcast Free ops, so both ranks hold the same table), outputs equal solo runs,
    /// and a follow-up of a conversation that survived still reuses its whole slot.
    #[test]
    fn budget_evicts_idle_slots_in_lockstep() {
        let prompts: Vec<Vec<u32>> = (0..4u32).map(|k| (0..30u32).map(|i| (k * 13 + i * 7) % 32).collect()).collect();
        let solo = |p: &[u32]| {
            let mut out = String::new();
            serve_tiny(|tx| {
                let (r, rx, _) = gen_req(p, 40, false);
                tx.send(r).unwrap();
                out = json_text(rx.recv().unwrap());
                tx.send(Req::Shutdown).unwrap();
            });
            out
        };
        let want: Vec<String> = prompts.iter().map(|p| solo(p)).collect();
        // One tiny-model conversation of this size is about 14-20 KB on a rank; 40 KB holds two.
        let mut got = Vec::new();
        let mut usage = Value::Null;
        let toks = serve_tiny_budget(Some(40 << 10), |tx| {
            for p in &prompts {
                let (r, rx, _) = gen_req(p, 40, false);
                tx.send(r).unwrap();
                got.push(json_text(rx.recv().unwrap()));
            }
            // Follow-up of the last conversation: still cached, whole slot reused.
            let chars: Vec<char> = ('a'..='z').chain('0'..='5').collect();
            let mut p2 = prompts[3].clone();
            p2.extend(got[3].chars().map(|c| chars.iter().position(|&x| x == c).unwrap() as u32));
            p2.extend([1u32, 2]);
            let (r, rx, _) = gen_req(&p2, 4, false);
            tx.send(r).unwrap();
            let Down::Json(200, v) = rx.recv().unwrap() else { panic!() };
            usage = v["usage"].clone();
            tx.send(Req::Shutdown).unwrap();
        });
        assert_eq!(got, want, "eviction changed an output");
        assert_eq!(toks[0], toks[1], "ranks hold different slot tables");
        let held = toks[0].iter().filter(|t| !t.is_empty()).count();
        assert!(held < 4, "nothing was evicted: {held} conversations cached");
        assert_eq!(usage["prompt_tokens_details"]["cached_tokens"].as_u64(), Some((30 + 40) as u64), "{usage}");
    }

    /// w24 `--mixed-prefill`: while a sequence decodes, a long prefill beside it gets at most
    /// that many tokens per step. Outputs equal solo runs (batch invariance), and the prefill
    /// still completes.
    #[test]
    fn mixed_prefill_cap_keeps_outputs() {
        let long: Vec<u32> = (0..300u32).map(|i| (i * 11 + 5) % 32).collect();
        let dec = [4u32, 8, 15, 16, 23];
        let solo = |p: &[u32], n: usize| {
            let mut out = String::new();
            serve_tiny(|tx| {
                let (r, rx, _) = gen_req(p, n, false);
                tx.send(r).unwrap();
                out = json_text(rx.recv().unwrap());
                tx.send(Req::Shutdown).unwrap();
            });
            out
        };
        let (want_dec, want_long) = (solo(&dec, 120), solo(&long, 5));
        for cap in [1usize, 2, 3] {
            let (mut got_dec, mut got_long) = (String::new(), String::new());
            let toks = serve_tiny_cfg(None, cap, |tx| {
                let (ra, rxa, _) = gen_req(&dec, 120, false);
                tx.send(ra).unwrap();
                // The decoder is admitted first; the long prompt arrives while it decodes.
                std::thread::sleep(Duration::from_millis(30));
                let (rb, rxb, _) = gen_req(&long, 5, false);
                tx.send(rb).unwrap();
                got_dec = json_text(rxa.recv().unwrap());
                got_long = json_text(rxb.recv().unwrap());
                tx.send(Req::Shutdown).unwrap();
            });
            assert_eq!(got_dec, want_dec, "cap {cap}: the decoding request changed");
            assert_eq!(got_long, want_long, "cap {cap}: the prefilled request changed");
            assert_eq!(toks[0], toks[1]);
        }
    }

    #[test]
    fn rejects_what_it_cannot_honour() {
        let tk = tiny_tokenizer();
        let tmpl = ChatTemplate::new(include_str!("../tests/data/inkling2_chat_template.jinja")).unwrap();
        let w = tiny(0, 1);
        let s = Session::new(&w, 4096, Pool::new(1, None));
        let bad = |req: Value| build_prompt(true, &req, &s, &tk, &tmpl, "c".into()).err();
        let msgs = json!([{"role": "user", "content": "hi"}]);
        assert!(bad(json!({"messages": msgs, "n": 2})).unwrap().contains("n = 2"));
        assert!(bad(json!({"messages": msgs, "response_format": {"type": "json_object"}})).is_some());
        assert!(bad(json!({"messages": msgs, "logprobs": true})).is_some());
        assert!(bad(json!({"messages": msgs, "stop": 5})).is_some());
        assert!(bad(json!({"messages": [{"role": "user", "content": [{"type": "image_url"}]}]})).is_some());
        let tools = json!([{"type": "function", "function": {"name": "a"}}, {"type": "function", "function": {"name": "b"}}]);
        assert!(bad(json!({"messages": msgs, "tools": tools, "tool_choice": "required"})).unwrap().contains("exactly one tool"));
        assert!(bad(json!({"messages": msgs, "tools": tools, "tool_choice": {"type": "function", "function": {"name": "zz"}}})).is_some());
        // Accepted: n = 1, response_format text, a named tool choice.
        let ok = bad(json!({"messages": msgs, "n": 1, "response_format": {"type": "text"}, "tools": tools, "tool_choice": {"type": "function", "function": {"name": "b"}}}));
        assert!(ok.is_none(), "{ok:?}");
        assert!(build_prompt(false, &json!({"prompt": [1, 2, 99]}), &s, &tk, &tmpl, "c".into()).is_err(), "token id outside the vocabulary");
    }

    fn http(port: u16, req: &str) -> (Duration, String) {
        let t0 = Instant::now();
        let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.write_all(req.as_bytes()).unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).unwrap();
        (t0.elapsed(), out)
    }

    /// A stream whose first token is minutes away (long prefill) carries SSE comments, so idle
    /// timeouts do not fire; the events themselves are unchanged and a client that leaves
    /// mid-stream is still cancelled.
    #[test]
    fn open_stream_sends_keepalive_comments_while_silent() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let (tx, rx) = mpsc::channel();
        let health = Arc::new(HealthSnap::default());
        std::thread::spawn(move || accept_loop(listener, tx, "m".into(), health, Some(Duration::from_millis(150))));
        let body = r#"{"prompt":"x","stream":true}"#;
        let mut c = TcpStream::connect(("127.0.0.1", port)).unwrap();
        write!(c, "POST /v1/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        let Ok(Req::Gen { tx: reply, cancel, .. }) = rx.recv_timeout(Duration::from_secs(5)) else { panic!("no request") };
        reply.send(Down::SseOpen).unwrap();
        // "Prefill": nothing to send for a while.
        std::thread::sleep(Duration::from_millis(700));
        reply.send(Down::Sse(json!({"choices": [{"index": 0, "text": "hi", "finish_reason": null}]}))).unwrap();
        reply.send(Down::SseClose).unwrap();
        let mut out = String::new();
        c.read_to_string(&mut out).unwrap();
        assert!(out.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream"), "{out}");
        let first_data = out.find("data: ").unwrap();
        let comments = out[..first_data].matches(": keep-alive\n\n").count();
        assert!(comments >= 3, "{comments} keep-alive comments in 700 ms of silence: {out}");
        let data: Vec<&str> = out.lines().filter(|l| l.starts_with("data: ")).collect();
        assert_eq!(data.len(), 2, "{out}");
        assert!(data[0].contains("\"text\":\"hi\"") && data[1] == "data: [DONE]", "{out}");
        assert!(!cancel.load(Ordering::Relaxed));

        // A streaming client that hangs up during the silence is cancelled.
        let mut c = TcpStream::connect(("127.0.0.1", port)).unwrap();
        write!(c, "POST /v1/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        let Ok(Req::Gen { tx: reply, cancel, .. }) = rx.recv_timeout(Duration::from_secs(5)) else { panic!("no request") };
        reply.send(Down::SseOpen).unwrap();
        std::thread::sleep(Duration::from_millis(300));
        drop(c);
        let t0 = Instant::now();
        while !cancel.load(Ordering::Relaxed) && t0.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(cancel.load(Ordering::Relaxed), "disconnect during a silent stream not detected");
        drop(reply);
    }

    #[test]
    fn health_answers_while_the_scheduler_is_busy_and_disconnect_cancels() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let (tx, rx) = mpsc::channel();
        let health = Arc::new(HealthSnap::default());
        health.busy.store(true, Ordering::Relaxed);
        health.context.store(4096, Ordering::Relaxed);
        let h = Arc::clone(&health);
        std::thread::spawn(move || accept_loop(listener, tx, "m".into(), h, None));
        // Nobody reads `rx` here: the scheduler is "inside a long step". Health still answers.
        let (dt, out) = http(port, "GET /health HTTP/1.1\r\nHost: x\r\n\r\n");
        assert!(out.starts_with("HTTP/1.1 200"), "{out}");
        assert!(out.contains("\"busy\":true") && out.contains("\"context\":4096"), "{out}");
        assert!(dt < Duration::from_millis(500), "health took {dt:?}");

        // A non-streaming client that hangs up while its request waits: the flag is set.
        let body = r#"{"prompt":"x"}"#;
        let mut c = TcpStream::connect(("127.0.0.1", port)).unwrap();
        write!(c, "POST /v1/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        let Ok(Req::Gen { cancel, tx: reply, .. }) = rx.recv_timeout(Duration::from_secs(5)) else { panic!("no request") };
        std::thread::sleep(CLIENT_POLL * 2);
        assert!(!cancel.load(Ordering::Relaxed), "cancelled while the client was still connected");
        drop(c);
        let t0 = Instant::now();
        while !cancel.load(Ordering::Relaxed) && t0.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(cancel.load(Ordering::Relaxed), "disconnect not detected");
        assert!(t0.elapsed() < CLIENT_POLL * 5, "detection took {:?}", t0.elapsed());
        drop(reply);
    }

    /// A finished non-streamed completion: (text, usage).
    fn json_done(d: Down) -> (String, Value) {
        match d {
            Down::Json(200, v) => (v["choices"][0]["text"].as_str().unwrap().to_string(), v["usage"].clone()),
            Down::Json(code, v) => panic!("HTTP {code}: {v}"),
            _ => panic!("expected a JSON reply"),
        }
    }

    /// w26: two conversations whose prompts start with the same system block (tokens 30 .. 31,
    /// twice, as the template renders tools + system + effort). The first one's prefill stops
    /// at the block's end and checkpoints it; the second forks that checkpoint, idle and while
    /// the first is still decoding, reports the block in `prompt_tokens_details.cached_tokens`,
    /// and both outputs (whole cached token lists) equal their solo runs and the runs with
    /// prefix sharing off. Both ranks hold the same slots at the end.
    #[test]
    fn shared_system_block_is_forked_across_conversations() {
        let mut block = vec![30u32];
        block.extend((0..20u32).map(|i| (i * 7 + 3) % 30));
        block.extend([31, 30, 5, 6, 7, 31]);
        let with = |t: &[u32]| -> Vec<u32> { block.iter().chain(t).copied().collect() };
        let (pa, pb) = (with(&[8, 9, 10, 11, 12, 13, 14]), with(&[15, 16, 17]));
        let (na, nb) = (300usize, 40usize);
        let slot_of = |toks: &[Vec<u32>], p: &[u32], n: usize| toks.iter().find(|t| t.starts_with(p) && t.len() >= p.len() + n - 1).cloned().unwrap_or_default();
        let solo = |p: &[u32], n: usize| {
            let mut got = (String::new(), Value::Null);
            let toks = serve_tiny_opts(None, 0, Some((true, 8)), |tx| {
                let (r, rx, _) = gen_req(p, n, false);
                tx.send(r).unwrap();
                got = json_done(rx.recv().unwrap());
                tx.send(Req::Shutdown).unwrap();
            });
            (got.0, got.1, slot_of(&toks[0], p, n))
        };
        let (sa, sb) = (solo(&pa, na), solo(&pb, nb));
        assert_eq!(sa.1["prompt_tokens_details"]["cached_tokens"].as_u64(), Some(0));
        // A, then B once A is idle (live = false) or while A still decodes (live = true).
        let pair = |on: bool, live: bool| {
            let (mut ua, mut ub, mut ta, mut tb) = (Value::Null, Value::Null, String::new(), String::new());
            let toks = serve_tiny_opts(None, 0, Some((on, 8)), |tx| {
                let (ra, rxa, _) = gen_req(&pa, na, live);
                tx.send(ra).unwrap();
                if live {
                    let (head, _) = read_stream(&rxa, 5);
                    let (rb, rxb, _) = gen_req(&pb, nb, false);
                    tx.send(rb).unwrap();
                    (tb, ub) = json_done(rxb.recv().unwrap());
                    let (rest, closed) = read_stream(&rxa, usize::MAX);
                    assert!(closed);
                    ta = head + &rest;
                } else {
                    (ta, ua) = json_done(rxa.recv().unwrap());
                    let (rb, rxb, _) = gen_req(&pb, nb, false);
                    tx.send(rb).unwrap();
                    (tb, ub) = json_done(rxb.recv().unwrap());
                }
                tx.send(Req::Shutdown).unwrap();
            });
            assert_eq!(toks[0], toks[1], "ranks out of lockstep (on {on}, live {live})");
            (ta, tb, ua, ub, slot_of(&toks[0], &pa, na), slot_of(&toks[0], &pb, nb))
        };
        for live in [false, true] {
            let (ta, tb, ua, ub, ka, kb) = pair(true, live);
            assert_eq!((ta.as_str(), tb.as_str()), (sa.0.as_str(), sb.0.as_str()), "live {live}: text");
            assert_eq!((&ka, &kb), (&sa.2, &sb.2), "live {live}: cached tokens (prompt + output)");
            assert_eq!(ub["prompt_tokens_details"]["cached_tokens"].as_u64(), Some(block.len() as u64), "live {live}: {ub}");
            assert_eq!(ub["prompt_tokens"].as_u64(), Some(pb.len() as u64));
            if !live {
                assert_eq!(ua["prompt_tokens_details"]["cached_tokens"].as_u64(), Some(0));
            }
            let (ta, tb, _, ub, ka, kb) = pair(false, live);
            assert_eq!((ta, tb), (sa.0.clone(), sb.0.clone()), "sharing off, live {live}");
            assert_eq!((ka, kb), (sa.2.clone(), sb.2.clone()));
            assert_eq!(ub["prompt_tokens_details"]["cached_tokens"].as_u64(), Some(0), "sharing off reuses nothing here: {ub}");
        }
    }

    /// w27 test server: 2 ranks, the marker tokenizer (system blocks are found), share_min 8,
    /// `--share-wait` and the KV budget from `cfg`, and with `dspark` the synthetic DSpark
    /// drafter on both ranks (rank 0 drafts with a t(k) table, so decode steps verify drafts).
    #[derive(Clone, Copy)]
    struct W27Cfg {
        budget: Option<usize>,
        dspark: bool,
        share_wait: usize,
    }

    struct W27Out {
        /// Every slot's cached tokens on each rank.
        toks: Vec<Vec<Vec<u32>>>,
        /// Prompt tokens fed by prefill chunks (the /health counter).
        prefill: usize,
        /// Rank 0's spec report (non-empty when drafts ran).
        report: String,
    }

    fn serve_w27<F: FnOnce(&Sender<Req>, &HealthSnap)>(cfg: W27Cfg, drive: F) -> W27Out {
        let comms = ThreadComm::group(2);
        let (req_tx, req_rx) = mpsc::channel();
        let mut req_rx = Some(req_rx);
        let (done_tx, done_rx) = mpsc::channel();
        let health = HealthSnap::default();
        std::thread::scope(|scope| {
            for (rank, mut comm) in comms.into_iter().enumerate() {
                let rx = if rank == 0 { req_rx.take() } else { None };
                let done_tx = done_tx.clone();
                let health = &health;
                scope.spawn(move || {
                    let w = tiny(rank, 2);
                    let mut s = Session::new(&w, TINY_CTX, Pool::new(2, None));
                    s.max_seqs = 4;
                    s.kv_budget_mb = 1000;
                    s.kv_budget_bytes = cfg.budget;
                    s.free_slot(0);
                    s.share_min = 8;
                    s.share_wait = cfg.share_wait;
                    let mut ds = if cfg.dspark { Some(crate::model::DSparkDrafter::new(crate::model::batch_test::synth_dspark(rank, 2), &w).unwrap()) } else { None };
                    if let Some(d) = &ds {
                        s.feat.enable(&d.target_ids().to_vec());
                    }
                    let mut ng = NgramDrafter::new();
                    let mut report = String::new();
                    if rank == 0 {
                        s.spec_tk = [0.0, 100.0, 120.0, 140.0, 160.0, 180.0];
                        let tk = marker_tokenizer();
                        let tmpl = ChatTemplate::new("unused").unwrap();
                        let spec: Option<&mut dyn Drafter> = match ds.as_mut() {
                            Some(d) => Some(d),
                            None => None,
                        };
                        let d = Driver { w: &w, s: &mut s, comm: &mut comm, batch: 8, prefill_batch: 16, spec, spec_max_seqs: 3, mixed_prefill: 0, tool_undeclared: false };
                        sched(d, &tk, &tmpl, "tiny", rx.unwrap(), None, health).unwrap();
                        report = s.spec_report();
                    } else {
                        let dr: &mut dyn Drafter = match ds.as_mut() {
                            Some(d) => d,
                            None => &mut ng,
                        };
                        worker_loop(&w, &mut s, &mut comm, dr).unwrap();
                    }
                    let toks: Vec<Vec<u32>> = (0..8).map(|i| s.tokens_of(i)).collect();
                    done_tx.send((rank, toks, report)).unwrap();
                });
            }
            drive(&req_tx, &health);
        });
        drop(done_tx);
        let mut toks = vec![Vec::new(), Vec::new()];
        let mut report = String::new();
        for (rank, t, r) in done_rx {
            toks[rank] = t;
            if rank == 0 {
                report = r;
            }
        }
        W27Out { toks, prefill: health.prefill_tokens.load(Ordering::Relaxed), report }
    }

    /// A raw completion request (greedy at `temp` 0, else sampled with `seed`).
    fn req27(prompt: &[u32], max_tokens: usize, temp: f32, seed: u64, stream: bool) -> (Req, Receiver<Down>, Arc<AtomicBool>) {
        let body = json!({"prompt": prompt, "max_tokens": max_tokens, "temperature": temp, "top_p": 0.95, "seed": seed, "stream": stream}).to_string().into_bytes();
        let (tx, rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        (Req::Gen { chat: false, body, tx, cancel: Arc::clone(&cancel) }, rx, cancel)
    }

    /// The w27 tests' shared system block (two system messages, 49 tokens, as the template
    /// renders tools + system) and a deterministic "first message" of `n` tokens.
    fn block27() -> Vec<u32> {
        let mut b = vec![30u32];
        b.extend((0..42u32).map(|i| (i * 11 + 4) % 30));
        b.extend([31, 30, 5, 6, 7, 31]);
        b
    }

    fn msg27(n: usize, salt: u32) -> Vec<u32> {
        (0..n as u32).map(|i| (i * 7 + salt * 13 + 1) % 30).collect()
    }

    fn cat27(parts: &[&[u32]]) -> Vec<u32> {
        parts.iter().flat_map(|p| p.iter().copied()).collect()
    }

    /// Text, usage and slot tokens of each request run alone on a fresh server.
    fn solo27(cfg: W27Cfg, p: &[u32], n: usize, temp: f32, seed: u64) -> (String, Value, Vec<u32>) {
        let mut got = (String::new(), Value::Null);
        let out = serve_w27(cfg, |tx, _| {
            let (r, rx, _) = req27(p, n, temp, seed, false);
            tx.send(r).unwrap();
            got = json_done(rx.recv().unwrap());
            tx.send(Req::Shutdown).unwrap();
        });
        let slot = out.toks[0].iter().find(|t| t.starts_with(p)).cloned().unwrap_or_default();
        (got.0, got.1, slot)
    }

    fn cached27(u: &Value) -> usize {
        u["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap() as usize
    }

    /// w27: agents submitted together whose prompts share a system block and/or a long first
    /// message feed the shared tokens once: the first request prefills them, the others wait
    /// until its chunk ends at the shared point and fork its slot there. Two and three requests,
    /// in the same step and a few steps apart (the later one arrives while the first is still
    /// prefilling), greedy and sampled, with and without DSpark. Every output and every cached
    /// token list equals the request's solo run, `cached_tokens` reports the forked prefix, the
    /// prefill counter shows the shared tokens fed once, and both ranks hold the same slots.
    #[test]
    fn agents_submitted_together_feed_their_shared_prefix_once() {
        let blk = block27();
        let msg = msg27(60, 1);
        let long = msg27(300, 2);
        // (name, prompts, send the later ones only after the first fed this many tokens, the
        // reuse each request must report)
        let cases: Vec<(&str, Vec<Vec<u32>>, usize, Vec<usize>)> = vec![
            ("block x2, same step", vec![cat27(&[&blk, &[8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]]), cat27(&[&blk, &[20, 21, 22, 23, 24, 25, 26, 27, 28]])], 0, vec![0, blk.len()]),
            (
                "block x3, same step",
                vec![cat27(&[&blk, &[8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]]), cat27(&[&blk, &[20, 21, 22, 23, 24, 25, 26, 27, 28]]), cat27(&[&blk, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]])],
                0,
                vec![0, blk.len(), blk.len()],
            ),
            ("first message x2, same step", vec![cat27(&[&blk, &msg, &[1, 2, 3]]), cat27(&[&blk, &msg, &[4, 5]])], 0, vec![0, blk.len() + msg.len()]),
            // Three tokens of the user message past the block are shared (as "Task " in the real
            // template): fewer than share_wait, so the fork waits for the block's checkpoint.
            ("block + 3 shared tokens x2", vec![cat27(&[&blk, &[8, 9, 10, 11, 12, 13]]), cat27(&[&blk, &[8, 9, 10, 20, 21]])], 0, vec![0, blk.len()]),
            (
                "message x2 + block, same step (two fork points)",
                vec![cat27(&[&blk, &msg, &[1, 2, 3]]), cat27(&[&blk, &msg, &[4, 5]]), cat27(&[&blk, &[9, 9, 9, 9, 9]])],
                0,
                vec![0, blk.len() + msg.len(), blk.len()],
            ),
            ("identical prompts x2, same step", vec![cat27(&[&blk, &msg]), cat27(&[&blk, &msg])], 0, vec![0, blk.len() + msg.len() - 1]),
            ("long message x2, a few steps apart", vec![cat27(&[&blk, &long, &[1, 2, 3]]), cat27(&[&blk, &long, &[6, 5, 4, 3]])], 32, vec![0, blk.len() + long.len()]),
        ];
        for dspark in [false, true] {
            let cfg = W27Cfg { budget: None, dspark, share_wait: 8 };
            for (temp, seed) in [(0.0f32, 1u64), (0.8, 7)] {
                for (name, prompts, after, reuse) in &cases {
                    let n = 24usize;
                    let solos: Vec<(String, Value, Vec<u32>)> = prompts.iter().enumerate().map(|(i, p)| solo27(cfg, p, n, temp, seed + i as u64)).collect();
                    let mut got: Vec<(String, Value)> = Vec::new();
                    let out = serve_w27(cfg, |tx, health| {
                        let mut rxs = Vec::new();
                        for (i, p) in prompts.iter().enumerate() {
                            if i == 1 && *after > 0 {
                                let t0 = Instant::now();
                                while health.prefill_tokens.load(Ordering::Relaxed) < *after && t0.elapsed() < Duration::from_secs(10) {
                                    std::thread::sleep(Duration::from_micros(200));
                                }
                            }
                            let (r, rx, _) = req27(p, n, temp, seed + i as u64, false);
                            tx.send(r).unwrap();
                            rxs.push(rx);
                        }
                        got = rxs.iter().map(|rx| json_done(rx.recv().unwrap())).collect();
                        tx.send(Req::Shutdown).unwrap();
                    });
                    let tag = format!("{name} (dspark {dspark}, temp {temp})");
                    assert_eq!(out.toks[0], out.toks[1], "{tag}: ranks out of lockstep");
                    for (i, p) in prompts.iter().enumerate() {
                        assert_eq!(got[i].0, solos[i].0, "{tag}: request {i} text differs from its solo run");
                        let slot = out.toks[0].iter().find(|t| t.starts_with(p) && t.len() >= solos[i].2.len() && t[..solos[i].2.len()] == solos[i].2[..]);
                        assert!(slot.is_some(), "{tag}: request {i}'s cached tokens differ from its solo run");
                        assert_eq!(cached27(&got[i].1), reuse[i], "{tag}: request {i} usage {}", got[i].1);
                    }
                    let want: usize = prompts.iter().zip(reuse).map(|(p, r)| p.len() - r).sum();
                    assert_eq!(out.prefill, want, "{tag}: prefill tokens fed (each shared token once)");
                    if dspark {
                        assert!(out.report.contains("spec gamma"), "{tag}: DSpark never drafted");
                    }
                }
            }
        }
    }

    /// w27: a request waiting for a live prefill whose job is cancelled before it reaches the
    /// shared prefix is admitted the normal way at once (here: the cancelled slot's prefix, an
    /// idle cache entry), and its output equals its solo run; a waiter whose fork does not fit
    /// the budget is admitted the normal way too (it waits for the budget, then runs); and an
    /// unrelated request sent while another one waits is not delayed by it. Ranks stay in
    /// lockstep throughout.
    #[test]
    fn waiting_requests_never_block_or_deadlock() {
        let blk = block27();
        let long = msg27(400, 3);
        let pa = cat27(&[&blk, &long, &[1, 2, 3]]);
        let pb = cat27(&[&blk, &long, &[7, 7]]);
        let pu = vec![9u32, 8, 7, 6, 5];
        let cfg = W27Cfg { budget: None, dspark: false, share_wait: 8 };
        let (sb, _, _) = solo27(cfg, &pb, 20, 0.0, 1);
        let (sa, _, _) = solo27(cfg, &pa, 20, 0.0, 1);
        let (su, _, _) = solo27(cfg, &pu, 4, 0.0, 1);
        let wait_for = |health: &HealthSnap, what: &dyn Fn(&HealthSnap) -> bool| {
            let t0 = Instant::now();
            while !what(health) && t0.elapsed() < Duration::from_secs(10) {
                std::thread::sleep(Duration::from_micros(200));
            }
            assert!(what(health), "timed out");
        };

        // Source cancelled mid-prefill (well before the 449-token shared prefix).
        let mut b = (String::new(), Value::Null);
        let out = serve_w27(cfg, |tx, health| {
            let (ra, rxa, ca) = req27(&pa, 20, 0.0, 1, true);
            tx.send(ra).unwrap();
            wait_for(health, &|h| h.prefill_tokens.load(Ordering::Relaxed) >= 48);
            let (rb, rxb, _) = req27(&pb, 20, 0.0, 1, false);
            tx.send(rb).unwrap();
            wait_for(health, &|h| h.waiting.load(Ordering::Relaxed) == 1);
            ca.store(true, Ordering::Relaxed);
            b = json_done(rxb.recv().unwrap());
            let (_, closed) = read_stream(&rxa, usize::MAX);
            assert!(!closed, "the cancelled source finished normally");
            tx.send(Req::Shutdown).unwrap();
        });
        assert_eq!(b.0, sb, "waiter after its source was cancelled");
        let c = cached27(&b.1);
        assert!(c > 0 && c < blk.len() + long.len(), "the waiter reuses the cancelled prefill's prefix: {}", b.1);
        assert_eq!(out.toks[0], out.toks[1]);

        // The fork does not fit (budget of one byte: a request runs only alone).
        let (mut ta, mut tb) = (String::new(), String::new());
        let out = serve_w27(W27Cfg { budget: Some(1), ..cfg }, |tx, _| {
            let (ra, rxa, _) = req27(&pa, 20, 0.0, 1, false);
            let (rb, rxb, _) = req27(&pb, 20, 0.0, 1, false);
            tx.send(ra).unwrap();
            tx.send(rb).unwrap();
            ta = json_done(rxa.recv().unwrap()).0;
            tb = json_done(rxb.recv().unwrap()).0;
            tx.send(Req::Shutdown).unwrap();
        });
        assert_eq!((ta.as_str(), tb.as_str()), (sa.as_str(), sb.as_str()), "no room for the fork");
        assert_eq!(out.toks[0], out.toks[1]);

        // An unrelated request sent while B waits is admitted at once and finishes first.
        let (mut tu, mut b_done_first, mut waiting_then) = (String::new(), true, 0);
        let out = serve_w27(cfg, |tx, health| {
            let (ra, rxa, _) = req27(&pa, 20, 0.0, 1, false);
            tx.send(ra).unwrap();
            wait_for(health, &|h| h.prefill_tokens.load(Ordering::Relaxed) >= 16);
            let (rb, rxb, _) = req27(&pb, 20, 0.0, 1, false);
            tx.send(rb).unwrap();
            wait_for(health, &|h| h.waiting.load(Ordering::Relaxed) == 1);
            let (ru, rxu, _) = req27(&pu, 4, 0.0, 1, false);
            tx.send(ru).unwrap();
            tu = json_done(rxu.recv().unwrap()).0;
            waiting_then = health.waiting.load(Ordering::Relaxed);
            b_done_first = rxb.try_recv().is_ok();
            let _ = json_done(rxa.recv().unwrap());
            tx.send(Req::Shutdown).unwrap();
        });
        assert_eq!(tu, su);
        assert!(!b_done_first && waiting_then == 1, "the unrelated request waited behind the waiting one");
        assert_eq!(out.toks[0], out.toks[1]);
    }

    /// w27 `--share-wait 0`: nothing waits; requests submitted together prefill side by side
    /// as in w26 (outputs unchanged, the shared tokens fed by each).
    #[test]
    fn share_wait_off_prefills_side_by_side() {
        let blk = block27();
        let msg = msg27(60, 1);
        let (pa, pb) = (cat27(&[&blk, &msg, &[1, 2, 3]]), cat27(&[&blk, &msg, &[4, 5]]));
        let cfg = W27Cfg { budget: None, dspark: false, share_wait: 0 };
        let (sa, sb) = (solo27(cfg, &pa, 16, 0.0, 1).0, solo27(cfg, &pb, 16, 0.0, 1).0);
        let mut got = Vec::new();
        let out = serve_w27(cfg, |tx, _| {
            let (ra, rxa, _) = req27(&pa, 16, 0.0, 1, false);
            let (rb, rxb, _) = req27(&pb, 16, 0.0, 1, false);
            tx.send(ra).unwrap();
            tx.send(rb).unwrap();
            got = vec![json_done(rxa.recv().unwrap()), json_done(rxb.recv().unwrap())];
            tx.send(Req::Shutdown).unwrap();
        });
        assert_eq!((got[0].0.as_str(), got[1].0.as_str()), (sa.as_str(), sb.as_str()));
        assert_eq!(out.prefill, pa.len() + pb.len(), "both prefilled everything");
        assert_eq!(out.toks[0], out.toks[1]);
    }

    /// w26: with `max_tokens` unset, a prompt that leaves less than MIN_REPLY_ROOM tokens of the
    /// context is a 400 in the shape of a prompt past the context (code
    /// `context_length_exceeded`); with `max_tokens` set it runs (clamped as before), and with
    /// enough room the default is still the rest of the context.
    #[test]
    fn near_the_context_limit_without_max_tokens_is_refused() {
        let mk = |n: usize| -> Vec<u32> { (0..n as u32).map(|i| (i * 13 + 5) % 32).collect() };
        let send = |tx: &Sender<Req>, p: &[u32], max: Option<usize>| -> Down {
            let mut body = json!({"prompt": p, "temperature": 0});
            if let Some(m) = max {
                body["max_tokens"] = json!(m);
            }
            let (rtx, rx) = mpsc::channel();
            tx.send(Req::Gen { chat: false, body: body.to_string().into_bytes(), tx: rtx, cancel: Arc::new(AtomicBool::new(false)) }).unwrap();
            rx.recv().unwrap()
        };
        let (near, ok) = (TINY_CTX - MIN_REPLY_ROOM + 1, TINY_CTX - MIN_REPLY_ROOM);
        serve_tiny(|tx| {
            let Down::Json(400, e) = send(tx, &mk(near), None) else { panic!("near the limit without max_tokens must be a 400") };
            assert_eq!(e["error"]["code"], "context_length_exceeded", "{e}");
            assert_eq!(e["error"]["type"], "invalid_request_error");
            assert!(e["error"]["message"].as_str().unwrap().contains(&format!("leaves {} tokens", MIN_REPLY_ROOM - 1)), "{e}");
            let Down::Json(400, past) = send(tx, &mk(TINY_CTX), None) else { panic!("past the context must be a 400") };
            assert_eq!(past["error"]["code"], "context_length_exceeded", "same shape: {past}");
            assert_eq!(past["error"]["type"], "invalid_request_error");
            let (text, u) = json_done(send(tx, &mk(near), Some(5)));
            assert_eq!((text.len(), u["completion_tokens"].as_u64()), (5, Some(5)));
            let (text, _) = json_done(send(tx, &mk(TINY_CTX - 3), Some(50)));
            assert_eq!(text.len(), 3, "max_tokens is clamped to the room, as before");
            let (text, _) = json_done(send(tx, &mk(ok), None));
            assert_eq!(text.len(), MIN_REPLY_ROOM, "enough room: the default is the rest of the context");
            tx.send(Req::Shutdown).unwrap();
        });
    }
}
