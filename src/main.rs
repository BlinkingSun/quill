mod attn;
mod chat;
mod comm;
mod config;
mod diag;
mod gemm;
mod gguf;
mod kernels;
mod loader;
mod mat;
mod model;
mod net;
mod pool;
mod repack;
mod server;
mod tokenizer;
mod toolcall;
mod vmath;
#[cfg(target_arch = "aarch64")]
mod neon;

use anyhow::{bail, Context, Result};
use comm::{Comm, ThreadComm};
use model::Drafter;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

struct Args {
    pos: Vec<String>,
    kv: std::collections::HashMap<String, String>,
}

fn parse_args() -> Args {
    let mut pos = Vec::new();
    let mut kv = std::collections::HashMap::new();
    let mut it = std::env::args().skip(1).peekable();
    while let Some(a) = it.next() {
        if let Some(k) = a.strip_prefix("--") {
            let v = match it.peek() {
                Some(n) if !n.starts_with("--") => it.next().unwrap(),
                _ => "1".to_string(),
            };
            kv.insert(k.to_string(), v);
        } else {
            pos.push(a);
        }
    }
    Args { pos, kv }
}

impl Args {
    fn get<T: std::str::FromStr>(&self, k: &str, d: T) -> T {
        self.kv.get(k).and_then(|v| v.parse().ok()).unwrap_or(d)
    }
    /// Comma-separated token ids, or @path to a file holding them.
    fn tokens(&self, k: &str) -> Vec<u32> {
        let Some(v) = self.kv.get(k) else { return Vec::new() };
        let text = match v.strip_prefix('@') {
            Some(path) => std::fs::read_to_string(path).expect("read token file"),
            None => v.clone(),
        };
        text.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()).map(|s| s.parse().expect("token id")).collect()
    }
}

/// Rank-local drafters. `kind` is rank 0's broadcast: 0 off, 1 n-gram, 2 DSpark.
struct NodeDraft<'a> {
    dspark: Option<model::DSparkDrafter<'a>>,
    ngram: model::NgramDrafter,
    kind: u32,
}

impl<'a> NodeDraft<'a> {
    fn active(&mut self) -> &mut dyn model::Drafter {
        if self.kind == 2 {
            self.dspark.as_mut().expect("dspark present on every rank")
        } else {
            &mut self.ngram
        }
    }

    /// Server spec path (greedy and, unless `--spec-sample off`, sampled requests). None keeps
    /// every request on the plain step.
    fn spec(&mut self) -> Option<&mut dyn model::Drafter> {
        if self.kind == 0 { None } else { Some(self.active()) }
    }
}

/// 0 off, 1 n-gram, 2 DSpark. Only rank 0's value is broadcast after connect.
/// `--spec-policy NAME` (rank 0 only: it decides gamma). Default: the w14 policy.
fn parse_spec_policy(args: &Args) -> Result<u32> {
    match args.kv.get("spec-policy") {
        None => Ok(0),
        Some(name) => model::parse_spec_policy(name).with_context(|| format!("--spec-policy {name}: expected default or main")),
    }
}

/// Rank 0's copy-extension options: `--spec-copy-k N` (widest copy verify, 8..=16; 8 = w14),
/// `--spec-copy-free N` (free context drafts after N fully accepted copy steps; 0 = off),
/// `--spec-copy-free-match M` (and a copy run of at least M tokens), `--spec-copy-ext-after E` and
/// `--spec-copy-ext-run R` (the longer verify needs E fully accepted copy steps in a row and a copy
/// run of at least R tokens). Workers never read them.
fn parse_copy_opts(args: &Args) -> Result<model::CopyOpts> {
    let mut o = model::CopyOpts::DEFAULT;
    if let Some(v) = args.kv.get("spec-copy-k") {
        o.max_k = v.parse().with_context(|| format!("--spec-copy-k {v}"))?;
        if !(8..=16).contains(&o.max_k) {
            bail!("--spec-copy-k {v}: expected 8..=16");
        }
    }
    if let Some(v) = args.kv.get("spec-copy-free") {
        o.free_after = v.parse().with_context(|| format!("--spec-copy-free {v}"))?;
    }
    if let Some(v) = args.kv.get("spec-copy-free-match") {
        o.free_match = v.parse().with_context(|| format!("--spec-copy-free-match {v}"))?;
    }
    if let Some(v) = args.kv.get("spec-copy-ext-after") {
        o.ext_after = v.parse().with_context(|| format!("--spec-copy-ext-after {v}"))?;
    }
    if let Some(v) = args.kv.get("spec-copy-ext-run") {
        o.ext_run = v.parse().with_context(|| format!("--spec-copy-ext-run {v}"))?;
    }
    if let Some(v) = args.kv.get("spec-copy-trust") {
        o.trust = v != "0";
    }
    Ok(o)
}

/// `--spec-record-future IDS`: comma-separated token ids (a `generated:` line's list).
fn parse_record_future(args: &Args) -> Result<Vec<u32>> {
    let Some(path) = args.kv.get("spec-record-future") else {
        return Ok(Vec::new());
    };
    let text = std::fs::read_to_string(path).with_context(|| format!("read {path}"))?;
    let text = text.trim().strip_prefix("generated: ").unwrap_or(text.trim());
    text.split(',').filter(|t| !t.trim().is_empty()).map(|t| t.trim().parse::<u32>().with_context(|| format!("{path}: token id"))).collect()
}

/// `--spec-sample on|off` (rank 0, server): sampled requests speculate too (default on). Off
/// keeps them on plain decode, as before w18 (A/B and exactness runs).
/// `--NAME on|off` with a default (w26 server switches).
fn on_off(args: &Args, name: &str, default: bool) -> Result<bool> {
    match args.kv.get(name).map(|s| s.as_str()) {
        None => Ok(default),
        Some("on" | "1") => Ok(true),
        Some("off" | "0") => Ok(false),
        Some(other) => bail!("--{name} {other}: expected on or off"),
    }
}

fn parse_spec_sample(args: &Args) -> Result<bool> {
    match args.kv.get("spec-sample").map(|s| s.as_str()).unwrap_or("on") {
        "on" | "1" => Ok(true),
        "off" | "0" => Ok(false),
        other => bail!("--spec-sample {other}: expected on or off"),
    }
}

/// `--draft-sample on|off` (rank 0, server, w19): a sampled request's drafter proposes by
/// sampling its own distribution with the request's next draws (default on). Off: it proposes
/// its argmax, as in w18 (A/B runs). Output equals plain sampling either way.
fn parse_draft_sample(args: &Args) -> Result<bool> {
    match args.kv.get("draft-sample").map(|s| s.as_str()).unwrap_or("on") {
        "on" | "1" => Ok(true),
        "off" | "0" => Ok(false),
        other => bail!("--draft-sample {other}: expected on or off"),
    }
}

/// `--draft-cut P` (rank 0, server, w19): a sampled draw's drafter stops at the first proposal it
/// gives less than probability P (0 = never). Default: `model::draft_cut_default` of each
/// request's temperature (0.9 at T <= 0.7 to 0.8 at T >= 1.0). Copy steps never cut.
fn parse_draft_cut(args: &Args) -> Result<Option<f32>> {
    match args.kv.get("draft-cut") {
        None => Ok(None),
        Some(v) => {
            let p: f32 = v.parse().with_context(|| format!("--draft-cut {v}"))?;
            if !(0.0..=1.0).contains(&p) {
                bail!("--draft-cut {v}: expected 0..=1");
            }
            Ok(Some(p))
        }
    }
}

fn parse_spec_kind(args: &Args) -> Result<u32> {
    match args.kv.get("spec").map(|s| s.as_str()).unwrap_or("off") {
        "off" | "0" => Ok(0),
        "ngram" | "1" => Ok(1),
        "dspark" | "2" => Ok(2),
        other => bail!("--spec {other}: expected ngram, dspark, or off"),
    }
}

fn main() -> Result<()> {
    let args = parse_args();
    let cmd = args.pos.first().map(|s| s.as_str()).unwrap_or("help");
    match cmd {
        "info" => info(&args),
        "sim" => sim(&args),
        "policysim" => policysim(&args),
        "shard" => shard(&args),
        "node" => node(&args),
        "bench" => bench(&args),
        "mathcheck" => mathcheck(&args),
        "memcheck" => memcheck(&args),
        "replaycheck" => replaycheck(&args),
        "netbench" => netbench(&args),
        "render" => {
            let path = PathBuf::from(args.pos.get(1).context("model path")?);
            let g = gguf::Gguf::open(&path)?;
            let tmpl = chat::ChatTemplate::new(g.h.meta.get("tokenizer.chat_template").and_then(|m| m.as_str()).context("template")?)?;
            let msgs: serde_json::Value = serde_json::from_str(args.pos.get(2).context("messages json")?)?;
            let extra: serde_json::Value = args.kv.get("extra").map(|e| serde_json::from_str(e)).transpose()?.unwrap_or(serde_json::json!({}));
            let text = tmpl.render(&msgs, &extra)?;
            println!("{text}");
            let tk = tokenizer::Tokenizer::from_header(&g.h)?;
            eprintln!("{} tokens", tk.encode(&text, true).len());
            Ok(())
        }
        "tokenize" => {
            let path = PathBuf::from(args.pos.get(1).context("model path")?);
            let g = gguf::Gguf::open(&path)?;
            let tk = tokenizer::Tokenizer::from_header(&g.h)?;
            let text = match args.kv.get("file") {
                Some(f) => std::fs::read_to_string(f)?,
                None => args.pos.get(2).cloned().unwrap_or_default(),
            };
            let ids = tk.encode(&text, true);
            println!("{}", ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(","));
            eprintln!("{} tokens; round trip ok: {}", ids.len(), tk.decode(&ids) == text);
            Ok(())
        }
        _ => {
            eprintln!("usage:\n  quill info <model.gguf|shard.qsh|draft.dqsh|DIR> [--fp --rank R --ranks N]\n  quill info <old.gguf> --map <new.gguf>\n  quill sim <model.gguf> --ranks N --tokens 1,2,3 [--gen 16] [--ctx 4096] [--top 5] [--threads T] [--draft PATH] [--draft-bench] [--spec ngram|dspark|off] [--spec-tk ms,ms,ms,ms] [--spec-solo-bonus]\n  quill sim --shards DIR --ranks N --tokens 1,2,3 [--gen 16]\n  quill shard <model.gguf> --ranks N --out DIR [--only R] [--v1] [--draft]\n  quill node --rank R --peers h0:p,h1:p,.. --model <shard|dir|gguf> [--threads 4] [--pin] [--ctx 4096] [--tokens ..] [--gen N] [--top K] [--draft PATH] [--draft-bench] [--spec ngram|dspark|off] [--spec-tk ms,ms,ms,ms] [--spec-solo-bonus] [--serve PORT --spec-max-seqs 2 --spec-sample on|off --draft-sample on|off --draft-cut P --kv-budget-mb 6000 --ckpt-keep 3 --feat-prune on|off --mixed-prefill N --prefix-share on|off --share-wait N --tool-undeclared on|off]");
            Ok(())
        }
    }
}

fn info(args: &Args) -> Result<()> {
    let path = PathBuf::from(args.pos.get(1).context("model path")?);
    if let Some(new_path) = args.kv.get("map") {
        // Streams both GGUFs. Does not build Weights, so it does not hold two models in RAM.
        let report = model::prove_loop_files(&path, std::path::Path::new(new_path))?;
        println!("{report}");
        return Ok(());
    }
    if args.kv.contains_key("fp") {
        let rank: usize = args.get("rank", 0);
        let nranks: usize = args.get("ranks", 4);
        let path = loader::resolve_model_path(&path, rank, nranks);
        let t0 = Instant::now();
        let w = if path.extension().is_some_and(|e| e == "gguf") {
            let g = gguf::Gguf::open(&path)?;
            model::Weights::load(&loader::Loader::full(&g), rank, nranks)?
        } else {
            let sh = loader::Shard::open(&path)?;
            if sh.rank != rank || sh.nranks != nranks {
                bail!("shard is rank {} of {}, wanted rank {rank} of {nranks}", sh.rank, sh.nranks);
            }
            model::Weights::load(&loader::Loader::Shard(&sh), rank, nranks)?
        };
        println!(
            "fp-w: {:016x} bytes={} load_s={:.3} layers={}",
            w.checksum(),
            w.nbytes(),
            t0.elapsed().as_secs_f32(),
            w.layers.len()
        );
        return Ok(());
    }
    if path.is_dir() || path.extension().is_some_and(|e| e == "qsh" || e == "dqsh") {
        let rank: usize = args.get("rank", 0);
        let nranks: usize = args.get("ranks", 4);
        let path = loader::resolve_model_path(&path, rank, nranks);
        let info = loader::Shard::probe(&path)?;
        println!(
            "shard v{} rank {} of {} mats {} data {:.2} GB layout {}",
            info.version,
            info.rank,
            info.nranks,
            info.n_mats,
            info.data_bytes as f64 / 1e9,
            if info.layout.is_empty() { "-" } else { &info.layout }
        );
        return Ok(());
    }
    let g = gguf::Gguf::open(&path)?;
    let arch = g.h.meta.get("general.architecture").and_then(|m| m.as_str()).unwrap_or("");
    if arch == "dflash" {
        let c = model::DraftConfig::from_header(&g.h)?;
        println!("{c:#?}");
    } else {
        let c = config::Config::from_header(&g.h)?;
        println!("{c:#?}");
    }
    let mut by: std::collections::BTreeMap<String, (usize, usize)> = Default::default();
    for t in g.h.tensors.values() {
        let e = by.entry(format!("{:?}", t.ty)).or_default();
        e.0 += 1;
        e.1 += t.n_bytes();
    }
    for (k, (n, b)) in by {
        println!("{k:>8}: {n:4} tensors, {:.2} GB", b as f64 / 1e9);
    }
    Ok(())
}

/// One full-model simulation at a time per machine. A 4-rank sim holds ~19 GB of RAM; two at once
/// exhausted a 36 GB Mac on 2026-12-01 (kernel panic). An exclusive flock on a fixed file under
/// $HOME is released by the kernel when the process exits or dies, so it can never go stale.
/// A full drafter GGUF, or a `.dqsh` file / directory of `draft-{R}-of-{N}.dqsh`.
#[derive(Clone)]
enum DraftSrc {
    Gguf(Arc<gguf::Gguf>),
    Path(PathBuf),
}

/// Open a drafter path. A short GGUF fails here, before the target model is loaded.
fn open_draft(path: &str) -> Result<DraftSrc> {
    let p = PathBuf::from(path);
    if p.is_dir() || p.extension().is_some_and(|e| e == "dqsh") {
        if !p.exists() {
            bail!("draft path {} does not exist", p.display());
        }
        return Ok(DraftSrc::Path(p));
    }
    let g = gguf::Gguf::open(&p).with_context(|| format!("open draft {}", p.display()))?;
    if !model::draft_body_complete(&g) {
        bail!("draft GGUF {} is truncated ({} bytes)", p.display(), g.mmap.len());
    }
    Ok(DraftSrc::Gguf(Arc::new(g)))
}

fn load_drafter<'a>(src: &DraftSrc, target: &'a model::Weights, rank: usize, n: usize) -> Result<model::DSparkDrafter<'a>> {
    let dw = match src {
        DraftSrc::Gguf(g) => model::DraftWeights::load(&loader::Loader::full(g), rank, n)?,
        DraftSrc::Path(p) => {
            let path = if p.is_dir() { p.join(format!("draft-{rank}-of-{n}.dqsh")) } else { p.clone() };
            let sh = loader::Shard::open(&path)?;
            if sh.rank != rank || sh.nranks != n {
                bail!("draft shard {} is rank {} of {}, this is rank {rank} of {n}", path.display(), sh.rank, sh.nranks);
            }
            model::DraftWeights::load(&loader::Loader::Shard(&sh), rank, n)?
        }
    };
    model::DSparkDrafter::new(dw, target)
}

/// Draft bench path codes beyond the two paths (w19, see `DSparkDrafter::set_path_code`): the
/// fast path sampling with a fixed T 1.0 draw, carrying 0, 1, 2 or 4 Markov rows per gather.
const DRAFT_BENCH_SAMPLED: [u32; 4] = [0x10, 0x10 | (1 << 8), 0x10 | (2 << 8), 0x10 | (4 << 8)];

/// Draft bench calls as (path code, gamma): 0 fast, 1 reference, then the sampled fast codes.
/// The first call pays the cold context inject; the rest are warm repeats.
fn draft_bench_plan() -> Vec<(u32, usize)> {
    let mut v = vec![(0u32, 1usize)];
    for _ in 0..4 {
        v.push((0, 2));
        v.push((0, 4));
    }
    for _ in 0..3 {
        v.push((1, 2));
        v.push((1, 4));
    }
    for _ in 0..4 {
        for code in DRAFT_BENCH_SAMPLED {
            v.push((code, 4));
            v.push((code, 7));
        }
    }
    v
}

/// Median warm time per (path code, gamma). The first call (cold inject) is left out.
fn draft_bench_summary(times: &[(u32, usize, f64)]) -> String {
    let mut out = String::new();
    let codes = [0u32, 1].into_iter().chain(DRAFT_BENCH_SAMPLED);
    for code in codes {
        for gamma in [2usize, 4, 7] {
            let mut v: Vec<f64> = times.iter().skip(1).filter(|t| t.0 == code && t.1 == gamma).map(|t| t.2).collect();
            if v.is_empty() {
                continue;
            }
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let name = match code {
                0 => "fast".to_string(),
                1 => "ref".to_string(),
                c => format!("fast-sampled-rows{}", (c >> 8) & 0xff),
            };
            out.push_str(&format!("draft summary {name} gamma={gamma}: median {:.2} ms min {:.2} ms (n={})\n", v[v.len() / 2], v[0], v.len()));
        }
    }
    out
}

fn sim_machine_lock() -> Result<std::fs::File> {
    use std::os::unix::io::AsRawFd;
    let dir = PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| "/tmp".into())).join(".cache");
    std::fs::create_dir_all(&dir)?;
    let f = std::fs::OpenOptions::new().create(true).write(true).truncate(false).open(dir.join("quill-sim.lock"))?;
    unsafe {
        if libc::flock(f.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) != 0 {
            eprintln!("waiting for another quill sim on this machine to finish (~/.cache/quill-sim.lock)");
            if libc::flock(f.as_raw_fd(), libc::LOCK_EX) != 0 {
                bail!("could not take the quill sim lock");
            }
        }
    }
    Ok(f)
}

/// Time one batched step for k = 1..kmax at a fixed context (the caller holds the sim lock).
/// Each k starts from the same checkpoint, so the cache does not grow across the table.
/// The phase line is the step total in ms, then the marginal against k-1. It is not divided by k.
fn tk_bench(args: &Args, path: &PathBuf, n: usize, threads: usize) -> Result<()> {
    let ctx: usize = args.get("ctx", 600);
    let kmax: usize = args.get("kmax", 8);
    let pad: u32 = args.kv.get("pad-token").and_then(|v| v.parse().ok()).unwrap_or(220);
    let g = Arc::new(gguf::Gguf::open(path)?);
    let comms = ThreadComm::group(n);
    let handles: Vec<_> = comms
        .into_iter()
        .map(|mut comm| {
            let g = g.clone();
            std::thread::spawn(move || -> Result<()> {
                let rank = comm.rank();
                let w = model::Weights::load(&loader::Loader::full(&g), rank, n)?;
                let mut s = model::Session::new(&w, model::Session::tk_cap(ctx, kmax), pool::Pool::new(threads, None));
                s.threads_decode = threads.min(2);
                s.threads_batch = threads.min(3);
                s.greedy_head = false;
                let mut dummy = Vec::new();
                comm.all_gather(&[0.0], &mut dummy);
                let warm = ctx.saturating_sub(1);
                if warm > 0 {
                    let fill = vec![pad; warm];
                    for ch in fill.chunks(32) {
                        w.step_batch(ch, &mut s, &mut comm, false);
                    }
                }
                let base = s.pos_of(0);
                s.apply_op(&w, &model::StepOp::Checkpoint { slot: 0 })?;
                if rank == 0 {
                    eprintln!("tk bench: ctx~{base}, warmup {warm} tokens, cap {}", s.max_ctx);
                    println!("k\tms\tdt_ms");
                }
                let mut prev_ms = 0.0;
                let mut prev_prof = [0u64; model::PHASES.len()];
                for k in 1..=kmax {
                    let toks = vec![pad; k];
                    s.prof = [0; model::PHASES.len()];
                    let t0 = Instant::now();
                    // Logits on, same head for every k (greedy_head stays off). One head
                    // per step, so t(k)-t(k-1) is the extra token, not a head-mode change.
                    w.step_batch(&toks, &mut s, &mut comm, true);
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    if rank == 0 {
                        let dt = if k == 1 { ms } else { ms - prev_ms };
                        println!("{k}\t{ms:.1}\t{dt:.1}");
                        eprintln!("PHASES k={k} ctx~{base} (ms this step, marginal vs k-1)");
                        for (i, name) in model::PHASES.iter().enumerate() {
                            let step_ms = s.prof[i] as f64 / 1e6;
                            let marg = if k == 1 { step_ms } else { step_ms - prev_prof[i] as f64 / 1e6 };
                            eprintln!("  {name:>28}: {step_ms:7.2}  marginal {marg:7.2}");
                        }
                        prev_ms = ms;
                        prev_prof = s.prof;
                    }
                    s.apply_op(&w, &model::StepOp::Rollback { slot: 0, pos: base as u32 })?;
                }
                Ok(())
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap()?;
    }
    Ok(())
}

/// Offline gamma-policy simulator over `--spec-record` logs (no model load).
/// `quill policysim --rec NAME=LOG[+LOG],... [--trace NAME=LOG,...] [--spec-tk ms,..] [--seeds N]`
/// A Mac sim recording needs its stdout (`generated:`) and stderr joined with `+`.
fn policysim(args: &Args) -> Result<()> {
    let read = |files: &str| -> Result<String> {
        let mut text = String::new();
        for f in files.split('+') {
            text.push_str(&std::fs::read_to_string(f).with_context(|| format!("read {f}"))?);
            text.push('\n');
        }
        Ok(text)
    };
    let mut recs = Vec::new();
    for item in args.kv.get("rec").context("--rec NAME=LOG[+LOG],...")?.split(',') {
        let (name, files) = item.split_once('=').context("--rec item must be NAME=LOG")?;
        // NAME=LOG[+LOG][@PROMPT_IDS]: the prompt ids enable the context-lookup signals.
        let (files, ids) = match files.split_once('@') {
            Some((f, i)) => (f, Some(i)),
            None => (files, None),
        };
        let mut rec = model::policysim::parse_rec(name, &read(files)?)?;
        if let Some(i) = ids {
            let text = std::fs::read_to_string(i).with_context(|| format!("read {i}"))?;
            let prompt: Vec<u32> = text.trim().split(',').filter(|t| !t.is_empty()).map(|t| t.trim().parse().context("prompt id")).collect::<Result<_>>()?;
            model::policysim::add_signals(&mut rec, &prompt);
        }
        recs.push(rec);
    }
    let mut traces = Vec::new();
    if let Some(list) = args.kv.get("trace") {
        for item in list.split(',') {
            let (name, files) = item.split_once('=').context("--trace item must be NAME=LOG")?;
            traces.push((name.to_string(), read(files)?));
        }
    }
    // --costs NAME,NAME: pooled costs of those recordings for every recording (e.g. apply
    // cluster costs to Mac recordings, whose own timings are not the Pi's).
    if let Some(list) = args.kv.get("costs") {
        let names: Vec<&str> = list.split(',').collect();
        let src: Vec<&model::policysim::Rec> = recs.iter().filter(|r| names.contains(&r.name.as_str())).collect();
        if src.is_empty() {
            bail!("--costs {list}: no such recording");
        }
        let c = model::policysim::Costs::from_recs(&src);
        for r in recs.iter_mut() {
            if !names.contains(&r.name.as_str()) {
                r.costs = Some(c.clone());
            }
        }
    }
    // --kcosts NAME,NAME (w16): recordings that measured k = 9..16 lend their increments over
    // the widest k another recording measured (its own k <= 8 costs stay).
    if let Some(list) = args.kv.get("kcosts") {
        let names: Vec<&str> = list.split(',').collect();
        let src: Vec<&model::policysim::Rec> = recs.iter().filter(|r| names.contains(&r.name.as_str())).collect();
        if src.is_empty() {
            bail!("--kcosts {list}: no such recording");
        }
        let pooled = model::policysim::Costs::from_recs(&src);
        for r in recs.iter_mut() {
            let mut c = model::policysim::costs_of(r);
            if c.verify_n[model::policysim::SIM_MAX_K] == 0 {
                for k in model::policysim::SIM_MAX_K.min(9)..=model::policysim::SIM_MAX_K {
                    if c.verify_n[k] == 0 {
                        c.verify[k] = 0.0;
                    }
                }
                c.fill_k(Some(&pooled));
                r.costs = Some(c);
            }
        }
    }
    let tk = args.kv.get("spec-tk").cloned().unwrap_or_else(|| "133.7,164.8,193.3,230.5,274.5".to_string());
    if args.kv.contains_key("w16") {
        // --variants K:F:M[:E[:R]],...: --spec-copy-k K, --spec-copy-free F, --spec-copy-free-match
        // M, --spec-copy-ext-after E, --spec-copy-ext-run R, --spec-copy-trust T (0/1).
        let list = args.kv.get("variants").cloned().unwrap_or_else(|| "8:0:8,10:0:8,12:0:8,16:0:8,8:1:8,8:2:8,8:3:8,8:2:4,16:1:8,16:2:8,16:3:8,16:2:4,16:5:8".to_string());
        let mut variants = Vec::new();
        for v in list.split(',') {
            let f: Vec<usize> = v.split(':').map(|x| x.parse().context("--variants K:F:M")).collect::<Result<_>>()?;
            if !(3..=6).contains(&f.len()) {
                bail!("--variants item {v}: expected K:F:M[:E[:R[:T]]]");
            }
            variants.push(model::CopyOpts { max_k: f[0], free_after: f[1] as u16, free_match: f[2], ext_after: f.get(3).copied().unwrap_or(0) as u16, ext_run: f.get(4).copied().unwrap_or(0), trust: f.get(5).copied().unwrap_or(0) != 0 });
        }
        print!("{}", model::policysim::w16_report(&recs, &tk, args.get("seeds", 0u64), &variants)?);
        // --trace16 NAME=LOG,... with --trace-opts K:F:M (the live run's copy options).
        if let Some(list) = args.kv.get("trace16") {
            let f: Vec<usize> = args.kv.get("trace-opts").map(|s| s.as_str()).unwrap_or("8:0:8").split(':').map(|x| x.parse().unwrap_or(0)).collect();
            let opts = model::CopyOpts { max_k: f[0], free_after: f[1] as u16, free_match: f[2], ext_after: f.get(3).copied().unwrap_or(0) as u16, ext_run: f.get(4).copied().unwrap_or(0), trust: f.get(5).copied().unwrap_or(0) != 0 };
            for item in list.split(',') {
                let (name, files) = item.split_once('=').context("--trace16 item must be NAME=LOG")?;
                let r = recs.iter().find(|r| r.name == name).with_context(|| format!("trace16 for unknown recording {name}"))?;
                let (n, bad, first, live, sim) = model::policysim::replay_trace16(r, &model::policysim::costs_of(r), &read(files)?, &opts);
                println!("trace16 replay {name}: {n} live steps, {bad} mismatches {first}; live draft+verify {:.1} s vs simulated {:.1} s", live / 1000.0, sim / 1000.0);
            }
        }
        return Ok(());
    }
    print!("{}", model::policysim::report(&recs, &tk, &traces, args.get("seeds", 0u64))?);
    if args.kv.contains_key("search") {
        print!("\n{}", model::policysim::search(&recs)?);
        print!("\n{}", model::policysim::cand_search(&recs, &tk)?);
        print!("\n{}", model::policysim::state_search(&recs, &tk)?);
    }
    if args.kv.contains_key("search6") {
        print!("\n{}", model::policysim::search6(&recs)?);
    }
    if args.kv.contains_key("w14search") {
        print!("\n{}", model::policysim::w14_search(&recs, &tk, args.get("seeds", 0u64))?);
    }
    if args.kv.contains_key("show-main") {
        let seed = args.kv.get("show-seed").and_then(|v| v.parse().ok());
        print!("\n{}", model::policysim::show_main(&recs, &tk, seed));
    }
    if args.kv.contains_key("loss") {
        print!("\n{}", model::policysim::loss_report(&recs, &tk));
    }
    if args.kv.contains_key("ext") {
        print!("\n{}", model::policysim::ext_search(&recs, &tk, args.get("seeds", 0u64))?);
    }
    if args.kv.contains_key("probe") {
        print!("\n{}", model::policysim::probe_report(&recs, &tk, args.get("seeds", 0u64))?);
    }
    if let Some(ms) = args.kv.get("spike") {
        print!("\n{}", model::policysim::spike_report(&recs, &tk, ms.parse().unwrap_or(1500.0))?);
    }
    if args.kv.contains_key("peek") {
        print!("\n{}", model::policysim::peek_report(&recs)?);
    }
    if args.kv.contains_key("sig") {
        print!("\n{}", model::policysim::sig_search(&recs, &tk, args.get("seeds", 0u64))?);
    }
    if args.kv.contains_key("mdp6") {
        print!("\n{}", model::policysim::mdp6_search(&recs, &tk, args.get("seeds", 0u64))?);
    }
    Ok(())
}

/// In-process tensor parallelism: N ranks on N threads, for correctness work.
fn sim(args: &Args) -> Result<()> {
    let bench = args.kv.contains_key("draft-bench");
    // Fail a short drafter file before taking the full-model lock.
    let draft_src = match args.kv.get("draft") {
        Some(p) => Some(open_draft(p)?),
        None => None,
    };
    let _machine_lock = sim_machine_lock()?;
    let n: usize = args.get("ranks", 1);
    let threads: usize = args.get("threads", 1);
    if args.kv.contains_key("tk") {
        // sim --tk reads a GGUF (it does not take --shards).
        let path = PathBuf::from(args.pos.get(1).context("model path")?);
        return tk_bench(args, &path, n, threads);
    }
    let prompt = args.tokens("tokens");
    if prompt.is_empty() {
        bail!("--tokens required");
    }
    let n_gen: usize = args.get("gen", 8);
    let ctx: usize = args.get("ctx", 4096);
    let top: usize = args.get("top", 0);
    let spec_kind = parse_spec_kind(args)?;
    // Every sim thread sees the same argv, so they all take this branch together.
    let spec_tk = args.kv.get("spec-tk").map(|t| model::parse_spec_tk(t)).unwrap_or([0.0; 6]);
    let spec_solo = args.kv.contains_key("spec-solo-bonus");
    let spec_record = args.kv.contains_key("spec-record");
    let spec_policy = parse_spec_policy(args)?;
    let copy_opts = parse_copy_opts(args)?;
    let record_future = parse_record_future(args)?;
    let batch: usize = args.get("batch", 1);
    let shard_dir = args.kv.get("shards").cloned();
    let g = if shard_dir.is_none() {
        let path = PathBuf::from(args.pos.get(1).context("model path or --shards DIR")?);
        Some(Arc::new(gguf::Gguf::open(&path)?))
    } else {
        None
    };
    let comms = ThreadComm::group(n);
    let t0 = Instant::now();
    let handles: Vec<_> = comms
        .into_iter()
        .map(|mut comm| {
            let g = g.clone();
            let prompt = prompt.clone();
            let shard_dir = shard_dir.clone();
            let draft_src = draft_src.clone();
            let record_future = record_future.clone();
            std::thread::spawn(move || -> Result<()> {
                let rank = comm.rank();
                let w = if let Some(dir) = &shard_dir {
                    let p = loader::resolve_model_path(std::path::Path::new(dir), rank, n);
                    let sh = loader::Shard::open(&p)?;
                    if sh.rank != rank || sh.nranks != n {
                        bail!("shard {} is rank {} of {}, this thread is rank {rank} of {n}", p.display(), sh.rank, sh.nranks);
                    }
                    model::Weights::load(&loader::Loader::Shard(&sh), rank, n)?
                } else {
                    model::Weights::load(&loader::Loader::full(g.as_ref().unwrap()), rank, n)?
                };
                let mut s = model::Session::new(&w, ctx, pool::Pool::new(threads, None));
                s.spec_solo_bonus = spec_solo;
                s.spec_record = spec_record;
                s.spec_policy = spec_policy;
                // Rank 0 only, as on the cluster: workers must follow the broadcast plan, so the
                // sim gives them different (default) copy options and no recorder input.
                if rank == 0 {
                    s.spec_copy = copy_opts;
                    s.spec_record_future = record_future;
                }
                let mut drafter = if let Some(src) = draft_src.as_ref() { Some(load_drafter(src, &w, rank, n)?) } else { None };
                // Load barrier. A missing drafter is a 0 so every rank sees it before the prompt.
                let mine = [if (spec_kind == 2 || bench) && drafter.is_none() { 0.0 } else { 1.0 }];
                let mut present = Vec::new();
                comm.all_gather(&mine, &mut present);
                if present.iter().any(|v| *v == 0.0) {
                    if spec_kind == 2 {
                        bail!("--spec dspark requires --draft on every rank");
                    }
                    bail!("--draft-bench requires --draft on every rank");
                }
                if spec_kind == 2 || bench {
                    if let Some(d) = drafter.as_ref() {
                        let ids = d.target_ids().to_vec();
                        s.feat.enable(&ids);
                    }
                }
                if rank == 0 {
                    eprintln!("loaded {} ranks in {:.1}s", n, t0.elapsed().as_secs_f32());
                }
                let tp = Instant::now();
                let mut last = model::StepOut { best: (0.0, 0), cands: Vec::new(), logps: Vec::new(), local_logits: Vec::new(), per_seq: Vec::new() };
                let chunks = prompt_chunks(&prompt, batch);
                for (i, ch) in chunks.iter().enumerate() {
                    let is_last = i + 1 == chunks.len();
                    last = w.step_batch(ch, &mut s, &mut comm, is_last);
                    if top > 0 && is_last {
                        print_top(&w, &mut comm, &last, top);
                    }
                }
                if rank == 0 {
                    eprintln!("prompt: {} tokens in {:.2}s ({:.2} tok/s)", prompt.len(), tp.elapsed().as_secs_f32(), prompt.len() as f32 / tp.elapsed().as_secs_f32());
                }
                if bench {
                    let d = drafter.as_mut().context("--draft-bench requires --draft")?;
                    d.set_bench_profile(true);
                    let last_id = *prompt.last().unwrap();
                    let mut times = Vec::new();
                    for (path, gamma) in draft_bench_plan() {
                        d.set_path_code(path);
                        let t1 = Instant::now();
                        let drafted = d.draft(&mut s, &mut comm, 0, last_id, gamma);
                        let ms = t1.elapsed().as_secs_f64() * 1000.0;
                        times.push((path, gamma, ms));
                        if rank == 0 {
                            eprintln!("draft path={path} gamma={gamma}: {ms:.3} ms n={}", drafted.len());
                            if let Some(line) = d.bench_report() {
                                eprintln!("  {line}");
                            }
                        }
                    }
                    d.set_path_code(0);
                    if rank == 0 {
                        eprint!("{}", draft_bench_summary(&times));
                        eprintln!("draft low-rank head build: {:.1} ms", d.lr_build_ms);
                        eprintln!("{}", d.row_miss_line());
                        eprint!("{}", d.bench_kernels(&s.pool));
                    }
                }
                let tg = Instant::now();
                let out = if (spec_kind == 1 || spec_kind == 2) && top == 0 {
                    s.spec_tk = spec_tk;
                    if spec_kind == 2 {
                        let d = drafter.as_mut().context("--spec dspark requires --draft on every rank")?;
                        model::generate(&w, &mut s, &mut comm, d, 0, last.best.1, n_gen)?
                    } else {
                        let mut ng = model::NgramDrafter::new();
                        model::generate(&w, &mut s, &mut comm, &mut ng, 0, last.best.1, n_gen)?
                    }
                } else {
                    let mut out = Vec::new();
                    for _ in 0..n_gen {
                        let tok = last.best.1;
                        out.push(tok);
                        if tok == w.cfg.eos {
                            break;
                        }
                        last = w.step(tok, &mut s, &mut comm, true);
                        if top > 0 {
                            print_top(&w, &mut comm, &last, top);
                        }
                    }
                    out
                };
                if rank == 0 {
                    let dt = tg.elapsed().as_secs_f32();
                    println!("generated: {}", out.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","));
                    eprintln!("gen: {} tokens in {:.2}s ({:.2} tok/s)", out.len(), dt, out.len() as f32 / dt);
                    let report = s.spec_report();
                    if !report.is_empty() {
                        eprintln!("{report}");
                    }
                }
                Ok(())
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap()?;
    }
    Ok(())
}

fn print_top(w: &model::Weights, comm: &mut dyn Comm, s: &model::StepOut, k: usize) {
    // Greedy head gathers two floats and keeps no row. Every rank still has to enter
    // the collective; an empty gather must not be sliced to `vocab`.
    if s.local_logits.is_empty() {
        let mut all = Vec::new();
        comm.all_gather(&[], &mut all);
        if comm.rank() != 0 {
            return;
        }
        let parts: Vec<String> = s.cands.iter().take(k).map(|(p, id)| format!("{id}:{p:.4}")).collect();
        println!("top: {}", parts.join(" "));
        return;
    }
    let mut all = Vec::new();
    comm.all_gather(&s.local_logits, &mut all);
    if comm.rank() != 0 {
        return;
    }
    let all = &all[..w.cfg.vocab];
    let mx = all.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let z: f64 = all.iter().map(|&v| ((v - mx) as f64).exp()).sum();
    let mut idx: Vec<usize> = (0..all.len()).collect();
    idx.sort_by(|&a, &b| all[b].partial_cmp(&all[a]).unwrap());
    let parts: Vec<String> = idx[..k].iter().map(|&i| format!("{}:{:.4}", i, ((all[i] - mx) as f64).exp() / z)).collect();
    println!("top: {}", parts.join(" "));
    if std::env::var("QUILL_FP").is_ok() {
        let s1: f64 = all.iter().map(|&v| v as f64).sum();
        let s2: f64 = all.iter().map(|&v| (v as f64) * (v as f64)).sum();
        println!("fp: sum={s1:.6} l2={:.6} top_logits={:?}", s2.sqrt(), idx[..3].iter().map(|&i| all[i]).collect::<Vec<_>>());
    }
}

/// Cut per-rank shard files from a full GGUF.
fn shard(args: &Args) -> Result<()> {
    let path = PathBuf::from(args.pos.get(1).context("model path")?);
    let n: usize = args.get("ranks", 4);
    let out = PathBuf::from(args.kv.get("out").context("--out DIR")?);
    std::fs::create_dir_all(&out)?;
    let g = gguf::Gguf::open(&path)?;
    let only: Option<usize> = args.kv.get("only").map(|v| v.parse().expect("--only"));
    let arch = g.h.meta.get("general.architecture").and_then(|m| m.as_str()).unwrap_or("");
    if arch == "dflash" || args.kv.contains_key("draft") {
        if arch != "dflash" {
            bail!("--draft requires a dflash GGUF, got {arch}");
        }
        let t0 = Instant::now();
        model::write_draft_shards(&g, n, &out, only)?;
        eprintln!("draft shards done in {:.1}s", t0.elapsed().as_secs_f32());
        return Ok(());
    }
    if args.kv.contains_key("v1") {
        for r in 0..n {
            if only.is_some_and(|o| o != r) {
                continue;
            }
            let t0 = Instant::now();
            let ld = loader::Loader::recording(&g);
            drop(model::Weights::load(&ld, r, n)?);
            let mats = ld.take_recording();
            let f = out.join(format!("rank{r}-of-{n}.qsh"));
            let bytes = loader::write_shard(&f, &g, r, n, &mats)?;
            eprintln!("{}: {} matrices, {:.2} GB, {:.1}s", f.display(), mats.len(), bytes as f64 / 1e9, t0.elapsed().as_secs_f32());
        }
        return Ok(());
    }
    let t0 = Instant::now();
    model::Weights::write_v2_shards(&g, n, &out, only)?;
    eprintln!("shard v2 done in {:.1}s", t0.elapsed().as_secs_f32());
    Ok(())
}

/// One rank of a multi-node run. Rank 0 drives: it broadcasts each step's token.
fn node(args: &Args) -> Result<()> {
    let rank: usize = args.get("rank", 0);
    let peers: Vec<String> = args.kv.get("peers").context("--peers")?.split(',').map(|s| s.to_string()).collect();
    let n = peers.len();
    let model_path = PathBuf::from(args.kv.get("model").context("--model")?);
    let model_path = loader::resolve_model_path(&model_path, rank, n);
    let threads: usize = args.get("threads", 4);
    let pin = args.kv.contains_key("pin");
    let serve_port: Option<u16> = args.kv.get("serve").map(|v| v.parse().expect("--serve PORT"));
    let tk_mode = args.kv.contains_key("tk");
    let kmax_tk: usize = if tk_mode { args.get("kmax", 8) } else { 0 };
    // --seq-ctx wins. Otherwise an explicit --ctx. Serve with neither uses the long default.
    // --tk sizes the cache for the measurement context plus k = 1..kmax, not for `--ctx` alone.
    let ctx_req: usize = if args.kv.contains_key("seq-ctx") {
        args.get("seq-ctx", 16384)
    } else if args.kv.contains_key("ctx") {
        args.get("ctx", 4096)
    } else if serve_port.is_some() {
        16384
    } else {
        4096
    };
    let ctx: usize = if tk_mode { model::Session::tk_cap(ctx_req, kmax_tk) } else { ctx_req };
    let top: usize = args.get("top", 0);
    let bench = args.kv.contains_key("draft-bench");
    // A truncated drafter fails before the target weights are read.
    let draft_src = match args.kv.get("draft") {
        Some(p) => Some(open_draft(p)?),
        None => None,
    };
    let t0 = Instant::now();
    // tokenizer and chat template come from the GGUF header (shards embed it)
    let text_io = |h: &gguf::Header| -> Result<Option<(tokenizer::Tokenizer, chat::ChatTemplate)>> {
        if rank != 0 || (serve_port.is_none() && !args.kv.contains_key("ppl")) {
            return Ok(None);
        }
        let tmpl = h.meta.get("tokenizer.chat_template").and_then(|m| m.as_str()).context("no chat template")?;
        Ok(Some((tokenizer::Tokenizer::from_header(h)?, chat::ChatTemplate::new(tmpl)?)))
    };
    let (w, io) = if model_path.extension().is_some_and(|e| e == "gguf") {
        let g = gguf::Gguf::open(&model_path)?;
        let io = text_io(&g.h)?;
        (model::Weights::load(&loader::Loader::full(&g), rank, n)?, io)
    } else {
        let sh = loader::Shard::open(&model_path)?;
        if sh.rank != rank || sh.nranks != n {
            bail!("shard is rank {} of {}, but this is rank {rank} of {n}", sh.rank, sh.nranks);
        }
        let io = text_io(&sh.header)?;
        (model::Weights::load(&loader::Loader::Shard(&sh), rank, n)?, io)
    };
    eprintln!("rank {rank}: weights loaded in {:.1}s", t0.elapsed().as_secs_f32());
    // Load a drafter on every rank that was given --draft (QUILL_ARGS). Do not turn feature
    // capture on yet: rank 0 decides spec_kind after connect and the workers adopt it.
    // A bad --spec on rank 0 exits here, before connect, so the workers are not left waiting.
    let spec_kind_local = if rank == 0 { parse_spec_kind(args)? } else { 0 };
    let spec_policy_local = if rank == 0 { parse_spec_policy(args)? } else { 0 };
    let spec_sample_local = if rank == 0 { parse_spec_sample(args)? } else { true };
    let draft_sample_local = if rank == 0 { parse_draft_sample(args)? } else { true };
    let draft_cut_local = if rank == 0 { parse_draft_cut(args)? } else { None };
    let dspark = if let Some(src) = draft_src.as_ref() { Some(load_drafter(src, &w, rank, n)?) } else { None };
    let mut comm = net::TcpComm::connect(rank, &peers)?;
    eprintln!("rank {rank}: connected to {} peers", n - 1);
    // Rank 0 decides the cache shape. cluster.sh passes --ctx / --serve / --max-seqs to rank 0
    // only, so a worker's own default (ctx 4096) was smaller than rank 0's serve context, and
    // the first request past 4096 tokens overran the workers' KV caches and killed them.
    let max_seqs_local: usize = args.get("max-seqs", 8);
    let kv_budget_local: usize = args.get("kv-budget-mb", model::KV_BUDGET_MB_DEFAULT);
    // w24: checkpoints kept per sequence besides the oldest (0 = all, main's behaviour), and
    // drafter feature pruning. Both change what a rollback finds, so every rank takes rank 0's.
    let ckpt_keep_local: usize = args.get("ckpt-keep", model::CKPT_KEEP_DEFAULT);
    let feat_prune_local = match args.kv.get("feat-prune").map(String::as_str) {
        None | Some("on") => true,
        Some("off") => false,
        Some(v) => bail!("--feat-prune expects on or off, got {v}"),
    };
    let ctx_local = ctx;
    let mut shape = [ctx as u32, max_seqs_local as u32, kv_budget_local as u32, ckpt_keep_local as u32, feat_prune_local as u32];
    comm.broadcast_u32(&mut shape)?;
    let (ctx, max_seqs, kv_budget_mb) = (shape[0] as usize, shape[1] as usize, shape[2] as usize);
    let (ckpt_keep, feat_prune) = (shape[3] as usize, shape[4] != 0);
    if rank != 0 && (ctx, max_seqs, kv_budget_mb, ckpt_keep, feat_prune) != (ctx_local, max_seqs_local, kv_budget_local, ckpt_keep_local, feat_prune_local) {
        eprintln!("rank {rank}: cache shape from rank 0: ctx {ctx}, max-seqs {max_seqs}, kv-budget-mb {kv_budget_mb}, ckpt-keep {ckpt_keep}, feat-prune {feat_prune}");
    }
    let mut s = model::Session::new(&w, ctx, pool::Pool::new(threads, if pin { Some(0) } else { None }));
    s.threads_decode = args.get("threads-decode", s.threads_decode);
    s.threads_batch = args.get("threads-batch", s.threads_batch);
    // Slim argmax only when this process samples by argmax. Serve (temperature),
    // --top, QUILL_FP and the t(k) table all need the full candidate row.
    let fp = std::env::var_os("QUILL_FP").is_some();
    s.greedy_head = serve_port.is_none() && !args.kv.contains_key("ppl") && !tk_mode && top == 0 && !fp && !args.kv.contains_key("no-greedy-head");
    // Sub-op profile of the replicated phases, rank 0 only (it is the rank that prints).
    if rank == 0 && (tk_mode || args.kv.contains_key("profile-prompt") || args.kv.contains_key("profile")) {
        model::sub::set(true);
    }
    s.max_seqs = max_seqs;
    s.kv_budget_mb = kv_budget_mb;
    s.ckpt_keep = ckpt_keep;
    s.feat_prune = feat_prune;
    s.token_budget = args.get("batch", 64);
    // The slim head, the spec kind, and the draft bench all change which collectives run.
    // Workers do not see rank 0's mode flags (cluster.sh passes --serve/--tk/--top/--spec
    // to rank 0 only), so rank 0 decides and the workers adopt its choice.
    // Words: slim-head, spec kind (0 off, 1 ngram, 2 dspark), draft bench, solo-bonus.
    // Rank 0 decides. Workers do not see --spec / --spec-solo-bonus (cluster.sh keeps them
    // on rank 0); the broadcast is what the workers run.
    let mut head_mode = [
        s.greedy_head as u32,
        spec_kind_local,
        if rank == 0 { u32::from(bench) } else { 0 },
        if rank == 0 { u32::from(args.kv.contains_key("spec-solo-bonus")) } else { 0 },
    ];
    comm.broadcast_u32(&mut head_mode)?;
    s.greedy_head = head_mode[0] != 0;
    let spec_kind = head_mode[1];
    let bench = head_mode[2] != 0;
    s.spec_solo_bonus = head_mode[3] != 0;
    if rank == 0 {
        if let Some(tk) = args.kv.get("spec-tk") {
            s.spec_tk = model::parse_spec_tk(tk);
        }
        // Rank 0 only: the policy picks gamma there, and generate broadcasts the record bit.
        s.spec_policy = spec_policy_local;
        s.spec_sample = spec_sample_local;
        s.draft_sample = draft_sample_local;
        s.draft_cut = draft_cut_local;
        s.spec_record = args.kv.contains_key("spec-record");
        s.spec_copy = parse_copy_opts(args)?;
        s.spec_record_future = parse_record_future(args)?;
    }
    if spec_kind == 2 || bench {
        let mine = [if dspark.is_some() { 1.0f32 } else { 0.0 }];
        let mut present = Vec::new();
        comm.all_gather(&mine, &mut present);
        if present.iter().any(|v| *v == 0.0) {
            if spec_kind == 2 {
                bail!("--spec dspark requires --draft on every rank");
            }
            bail!("--draft-bench requires --draft on every rank");
        }
    }
    if spec_kind == 2 || bench {
        if let Some(d) = dspark.as_ref() {
            let ids = d.target_ids().to_vec();
            s.feat.enable(&ids);
        }
    }
    let mut node_draft = NodeDraft { dspark, ngram: model::NgramDrafter::new(), kind: spec_kind };
    if serve_port.is_some() {
        // The dummy slot from Session::new must not occupy the KV budget. Both ranks drop it
        // before any step, so the worker table matches rank 0 without a broadcast.
        s.free_slot(0);
        if rank != 0 {
            return server::worker_loop(&w, &mut s, &mut comm, node_draft.active());
        }
    }
    if rank != 0 {
        let mut gen_steps = 0u64;
        let (mut c0, mut w0, mut prof0) = (0u64, 0u64, s.prof);
        loop {
            let mut cmd = [0u32; 2];
            comm.broadcast_u32(&mut cmd)?;
            // Rank 0 can enter the versioned server protocol without QUILL_ARGS on the
            // workers (pi-bench only appends --extra on rank 0). The first word is the
            // step magic; the rest of that header is still in the socket.
            if cmd[0] == model::STEP_MAGIC {
                s.free_slot(0);
                let n = model::step_head_len();
                let mut head = vec![0u32; n];
                head[0] = cmd[0];
                head[1] = cmd[1];
                comm.broadcast_u32(&mut head[2..])?;
                if !server::worker_once(&w, &mut s, &mut comm, &head, node_draft.active())? {
                    return Ok(());
                }
                return server::worker_loop(&w, &mut s, &mut comm, node_draft.active());
            }
            if (cmd[0] == 1 || cmd[0] == 14) && gen_steps == 0 {
                // first generation step: start measuring the generation phase
                c0 = comm.calls;
                w0 = comm.wait_ns;
                prof0 = s.prof;
            }
            if cmd[0] == 1 {
                gen_steps += 1;
            }
            if cmd[0] == 14 {
                gen_steps = (cmd[1] as u64).max(1);
            }
            match cmd[0] {
                0 => {
                    let n = gen_steps.max(1) as f64;
                    eprintln!("rank {rank} gen profile over {gen_steps} steps:");
                    for (i, name) in model::PHASES.iter().enumerate() {
                        eprintln!("  {name:>28}: {:7.2} ms/token", (s.prof[i] - prof0[i]) as f64 / 1e6 / n);
                    }
                    let calls = (comm.calls - c0).max(1);
                    eprintln!("  all-reduce: {:.1} us each, {:.1} ms/token", (comm.wait_ns - w0) as f64 / 1e3 / calls as f64, (comm.wait_ns - w0) as f64 / 1e6 / n);
                    break;
                }
                1 => {
                    w.step(cmd[1], &mut s, &mut comm, true);
                }
                3 => {
                    w.step(cmd[1], &mut s, &mut comm, false);
                }
                2 => {
                    let o = w.step(cmd[1], &mut s, &mut comm, true);
                    print_top(&w, &mut comm, &o, top.max(1));
                }
                7 => {
                    s.reset();
                    if let Some(d) = node_draft.dspark.as_mut() {
                        d.reset(0);
                    }
                    node_draft.ngram.reset(0);
                }
                8 => {
                    let mut toks = vec![0u32; cmd[1] as usize];
                    comm.broadcast_u32(&mut toks)?;
                    let mut tg = vec![0u32; cmd[1] as usize];
                    comm.broadcast_u32(&mut tg)?;
                    w.step_batch_t(&toks, &mut s, &mut comm, false, Some(&tg));
                }
                4 | 5 | 6 => {
                    let mut toks = vec![0u32; cmd[1] as usize];
                    comm.broadcast_u32(&mut toks)?;
                    let o = w.step_batch(&toks, &mut s, &mut comm, cmd[0] != 4);
                    if cmd[0] == 6 {
                        print_top(&w, &mut comm, &o, top.max(1));
                    }
                }
                // t(k) on rank 0. Workers do not see --tk; they follow these commands.
                9 => s.apply_op(&w, &model::StepOp::Checkpoint { slot: 0 })?,
                10 => s.apply_op(&w, &model::StepOp::Rollback { slot: 0, pos: cmd[1] })?,
                // Lockstep draft bench. Rank 0 then broadcasts the anchor token id.
                12 => {
                    let Some(d) = node_draft.dspark.as_mut() else {
                        bail!("draft command 12 but this rank was started without --draft");
                    };
                    let mut last = [0u32; 1];
                    comm.broadcast_u32(&mut last)?;
                    d.set_path_code(cmd[1] >> 8);
                    let _drafted = d.draft(&mut s, &mut comm, 0, last[0], (cmd[1] & 0xff) as usize);
                    d.set_path_code(0);
                }
                // Speculative greedy generation. Rank 0's token and length ride inside generate.
                14 => {
                    let _ = model::generate(&w, &mut s, &mut comm, node_draft.active(), 0, 0, cmd[1] as usize)?;
                }
                x => bail!("bad command {x}"),
            }
        }
        return Ok(());
    }
    if let Some(file) = args.kv.get("ppl") {
        // perplexity, llama-perplexity style: independent chunks of n_ctx tokens, the second
        // half of each scored
        let (tk, _) = io.context("tokenizer")?;
        let text = std::fs::read_to_string(file)?;
        let ids = tk.encode(&text, false);
        let nctx: usize = args.get("ppl-ctx", 512);
        let max_chunks: usize = args.get("ppl-chunks", 8);
        let batch: usize = args.get("batch", 64);
        let nch = (ids.len() / nctx).min(max_chunks);
        let t0 = Instant::now();
        let (mut nll, mut cnt) = (0f64, 0usize);
        for ci in 0..nch {
            let chunk = &ids[ci * nctx..(ci + 1) * nctx];
            let mut cmd = [7u32, 0];
            comm.broadcast_u32(&mut cmd)?;
            s.reset();
            let first = nctx / 2;
            let mut pos = 0;
            while pos < nctx - 1 {
                let end = (pos + batch).min(nctx - 1);
                let toks: Vec<u32> = chunk[pos..end].to_vec();
                let tg: Vec<u32> = (pos..end).map(|i| if i >= first { chunk[i + 1] } else { u32::MAX }).collect();
                let mut cmd = [8u32, toks.len() as u32];
                comm.broadcast_u32(&mut cmd)?;
                let mut t2 = toks.clone();
                comm.broadcast_u32(&mut t2)?;
                let mut g2 = tg.clone();
                comm.broadcast_u32(&mut g2)?;
                let o = w.step_batch_t(&toks, &mut s, &mut comm, false, Some(&tg));
                for lp in o.logps.iter().filter(|x| !x.is_nan()) {
                    nll -= lp;
                    cnt += 1;
                }
                pos = end;
            }
            eprintln!("[{}] ppl so far {:.4} ({} tokens scored, {:.0}s)", ci + 1, (nll / cnt as f64).exp(), cnt, t0.elapsed().as_secs_f64());
        }
        println!("PPL = {:.4} over {} tokens ({} chunks of {})", (nll / cnt as f64).exp(), cnt, nch, nctx);
        let mut cmd = [0u32, 0];
        comm.broadcast_u32(&mut cmd)?;
        return Ok(());
    }
    if let Some(port) = serve_port {
        let (tk, tmpl) = io.context("tokenizer")?;
        let name = args.kv.get("name").cloned().unwrap_or_else(|| "inkling-2-mini".into());
        let batch = s.token_budget;
        // Temperature 0 uses this drafter per sequence (DSpark keeps its own slot state).
        let spec = node_draft.spec();
        let spec_max_seqs: usize = args.get("spec-max-seqs", 2);
        // Prefill steps take up to this many tokens while no sequence decodes (bit-identical
        // across batch sizes; w9 measured prefill 26.1 / 27.5 / 27.8 tok/s at 64 / 256 / 512).
        let prefill_batch: usize = args.get("prefill-batch", 256);
        // Admission reserves one step's rollback log for a new request (w24 budget).
        s.step_cap = prefill_batch.max(batch);
        // w24: cap on a mixed step's prefill tokens while a sequence decodes (0 = only --batch).
        let mixed_prefill: usize = args.get("mixed-prefill", 0);
        // w26 (rank 0 decisions; workers only apply the ops): fork a new conversation from
        // another slot's checkpoint and checkpoint the end of a prompt's system + tools block.
        s.prefix_share = on_off(args, "prefix-share", true)?;
        // w27 (rank 0): a request that shares at least this many more prompt tokens with a live
        // prefill than with any cached prefix waits for that prefill to reach them and forks it
        // there (0: never wait).
        s.share_wait = args.get("share-wait", s.share_wait);
        // w26: return well-formed calls to undeclared tool names as tool_calls (default off).
        let tool_undeclared = on_off(args, "tool-undeclared", false)?;
        let d = server::Driver { w: &w, s: &mut s, comm: &mut comm, batch, prefill_batch, spec, spec_max_seqs, mixed_prefill, tool_undeclared };
        if args.kv.contains_key("serve-smoke") {
            let gen: usize = args.get("smoke-gen", 32).clamp(1, 128);
            return server::serve_smoke(port, d, &tk, &tmpl, &name, gen);
        }
        return server::serve(port, d, &tk, &tmpl, &name);
    }
    if tk_mode {
        let warm = ctx_req.saturating_sub(1);
        let kmax = kmax_tk.max(1);
        let pad: u32 = args.kv.get("pad-token").and_then(|v| v.parse().ok()).unwrap_or(220);
        if warm > 0 {
            let fill = vec![pad; warm];
            for ch in fill.chunks(64) {
                let mut c = [4u32, ch.len() as u32];
                comm.broadcast_u32(&mut c)?;
                let mut t = ch.to_vec();
                comm.broadcast_u32(&mut t)?;
                w.step_batch(ch, &mut s, &mut comm, false);
            }
        }
        let base = s.pos_of(0);
        let mut c = [9u32, 0];
        comm.broadcast_u32(&mut c)?;
        s.apply_op(&w, &model::StepOp::Checkpoint { slot: 0 })?;
        eprintln!("tk bench: ctx~{base}, warmup {warm} tokens, cap {}", s.max_ctx);
        println!("k\tms\tdt_ms");
        let mut prev_ms = 0.0;
        let mut prev_prof = [0u64; model::PHASES.len()];
        for k in 1..=kmax {
            let mut toks = vec![pad; k];
            let mut c = [5u32, k as u32];
            comm.broadcast_u32(&mut c)?;
            comm.broadcast_u32(&mut toks)?;
            s.prof = [0; model::PHASES.len()];
            let sub0 = model::sub::snap();
            let t0 = Instant::now();
            w.step_batch(&toks, &mut s, &mut comm, true);
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let dt = if k == 1 { ms } else { ms - prev_ms };
            println!("{k}\t{ms:.1}\t{dt:.1}");
            eprintln!("PHASES k={k} ctx~{base} (ms this step, marginal vs k-1)");
            for (i, name) in model::PHASES.iter().enumerate() {
                let step_ms = s.prof[i] as f64 / 1e6;
                let marg = if k == 1 { step_ms } else { step_ms - prev_prof[i] as f64 / 1e6 };
                eprintln!("  {name:>28}: {step_ms:7.2}  marginal {marg:7.2}");
            }
            if k == 1 || k == kmax {
                // ms per step (ntok = 1): the whole step's sub-ops.
                eprint!("{}", model::sub::report(&format!("k={k} "), &sub0, 1.0));
            }
            prev_ms = ms;
            prev_prof = s.prof;
            let mut c = [10u32, base as u32];
            comm.broadcast_u32(&mut c)?;
            s.apply_op(&w, &model::StepOp::Rollback { slot: 0, pos: base as u32 })?;
        }
        let mut cmd = [0u32, 0];
        comm.broadcast_u32(&mut cmd)?;
        return Ok(());
    }
    let prompt = args.tokens("tokens");
    if prompt.is_empty() {
        bail!("rank 0 needs --tokens");
    }
    let n_gen: usize = args.get("gen", 16);
    let run = |tok: u32, want_top: bool, logits: bool, s: &mut model::Session, comm: &mut net::TcpComm| -> Result<model::StepOut> {
        let mut cmd = [if want_top { 2 } else if logits { 1 } else { 3 }, tok];
        comm.broadcast_u32(&mut cmd)?;
        let o = w.step(tok, s, comm, logits || want_top);
        if want_top {
            print_top(&w, comm, &o, top);
        }
        Ok(o)
    };
    let batch: usize = args.get("batch", 64);
    let pprof0 = s.prof;
    let psub0 = model::sub::snap();
    let tp = Instant::now();
    let mut last = None;
    let chunks = prompt_chunks(&prompt, batch);
    for (i, ch) in chunks.iter().enumerate() {
        let is_last = i + 1 == chunks.len();
        let op = if is_last { if top > 0 { 6 } else { 5 } } else { 4 };
        let mut cmd = [op, ch.len() as u32];
        comm.broadcast_u32(&mut cmd)?;
        let mut toks = ch.to_vec();
        comm.broadcast_u32(&mut toks)?;
        let o = w.step_batch(ch, &mut s, &mut comm, is_last);
        if op == 6 {
            print_top(&w, &mut comm, &o, top);
        }
        last = Some(o);
    }
    let dt = tp.elapsed().as_secs_f32();
    eprintln!("prompt: {} tokens in {:.2}s ({:.2} tok/s)", prompt.len(), dt, prompt.len() as f32 / dt);
    if args.kv.contains_key("profile-prompt") {
        let np = prompt.len() as f64;
        for (i, name) in model::PHASES.iter().enumerate() {
            eprintln!("  prompt {name:>28}: {:7.2} ms/token", (s.prof[i] - pprof0[i]) as f64 / 1e6 / np);
        }
        eprint!("{}", model::sub::report("prompt ", &psub0, np));
        if let Some(line) = model::moe_stats_report() {
            eprintln!("  prompt {line}");
        }
        #[cfg(target_os = "linux")]
        unsafe {
            let mut ru: libc::rusage = std::mem::zeroed();
            if libc::getrusage(libc::RUSAGE_SELF, &mut ru) == 0 {
                eprintln!("  prompt maxrss: {} MB", ru.ru_maxrss / 1024);
            }
        }
    }
    if bench {
        let d = node_draft.dspark.as_mut().context("--draft-bench requires --draft")?;
        d.set_bench_profile(true);
        let anchor = *prompt.last().unwrap();
        let mut times = Vec::new();
        // The path rides in the command word (gamma | path << 8) so every rank switches with it.
        for (path, gamma) in draft_bench_plan() {
            let mut cmd = [12u32, gamma as u32 | (path << 8)];
            comm.broadcast_u32(&mut cmd)?;
            let mut last_id = [anchor];
            comm.broadcast_u32(&mut last_id)?;
            d.set_path_code(path);
            let t1 = Instant::now();
            let drafted = d.draft(&mut s, &mut comm, 0, anchor, gamma);
            let ms = t1.elapsed().as_secs_f64() * 1000.0;
            times.push((path, gamma, ms));
            eprintln!("draft path={path} gamma={gamma}: {ms:.3} ms n={}", drafted.len());
            if let Some(line) = d.bench_report() {
                eprintln!("  {line}");
            }
        }
        d.set_path_code(0);
        eprint!("{}", draft_bench_summary(&times));
        eprintln!("draft low-rank head build: {:.1} ms", d.lr_build_ms);
        eprintln!("{}", d.row_miss_line());
        eprint!("{}", d.bench_kernels(&s.pool));
    }
    let mut last = last.unwrap();
    let (c0, w0) = (comm.calls, comm.wait_ns);
    let prof0 = s.prof;
    let gsub0 = model::sub::snap();
    let tg = Instant::now();
    // --top and QUILL_FP need the full logit row, which the verify head does not return.
    let out = if (spec_kind == 1 || spec_kind == 2) && top == 0 && !fp {
        let mut cmd = [14u32, n_gen as u32];
        comm.broadcast_u32(&mut cmd)?;
        model::generate(&w, &mut s, &mut comm, node_draft.active(), 0, last.best.1, n_gen)?
    } else {
        let mut out = Vec::new();
        for _ in 0..n_gen {
            let tok = last.best.1;
            out.push(tok);
            if tok == w.cfg.eos {
                break;
            }
            last = run(tok, top > 0, true, &mut s, &mut comm)?;
        }
        out
    };
    let dt = tg.elapsed().as_secs_f32();
    let mut cmd = [0u32, 0];
    comm.broadcast_u32(&mut cmd)?;
    println!("generated: {}", out.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","));
    let ntok = out.len().max(1) as f64;
    let mut tot = 0f64;
    for (i, name) in model::PHASES.iter().enumerate() {
        let ms = (s.prof[i] - prof0[i]) as f64 / 1e6 / ntok;
        tot += ms;
        eprintln!("  {name:>28}: {ms:7.2} ms/token");
    }
    eprintln!("  {:>28}: {tot:7.2} ms/token", "sum");
    if args.kv.contains_key("profile-prompt") || args.kv.contains_key("profile") {
        eprint!("{}", model::sub::report("gen ", &gsub0, ntok));
    }
    let calls = comm.calls - c0;
    let wait = (comm.wait_ns - w0) as f64 / 1e6;
    eprintln!(
        "gen: {} tokens in {:.2}s ({:.2} tok/s); all-reduce: {} calls, {:.1} ms total, {:.1} us each, {:.1} ms/token",
        out.len(),
        dt,
        out.len() as f32 / dt,
        calls,
        wait,
        wait * 1000.0 / calls.max(1) as f64,
        wait / out.len().max(1) as f64
    );
    let report = s.spec_report();
    if !report.is_empty() {
        eprintln!("{report}");
    }
    Ok(())
}

/// GEMM bandwidth microbenchmark on synthetic matrices shaped like the real per-rank slices.
/// --fmt nv8|nv16|q8x8|q8|bf16  --rows R --cols C --mats M (working set) --threads T --iters I --tokens N
/// GB/s counts each weight byte once per iteration (not times T). tok/s counts tokens * mats * iters.
/// `quill mathcheck [--threads 4] [--fn tanhf|expf|all]` (also `quill bench --mathcheck`, so
/// pi-bench --bench can run it under the cluster lock): the vector tanhf / expf of src/vmath.rs
/// against this machine's libm for all 2^32 inputs. On a Pi every count must be 0.
fn mathcheck(args: &Args) -> Result<()> {
    #[cfg(target_arch = "aarch64")]
    {
        let which = args.kv.get("fn").map(|s| s.as_str()).unwrap_or("all");
        let n = vmath::mathcheck(args.get("threads", 4), which);
        println!("mathcheck: {n} vector-vs-libm mismatches in total");
        return Ok(());
    }
    #[allow(unreachable_code)]
    {
        bail!("mathcheck: the vector ports are aarch64 only")
    }
}

/// Word `i` of memcheck pattern `p` (seed `s`). Patterns cycle: address hash, its complement,
/// walking one, checkerboard, address hash with another seed.
#[inline(always)]
fn mem_pattern(p: u64, s: u64, i: u64) -> u64 {
    match p % 5 {
        0 => (i ^ s).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (i >> 3),
        1 => !((i ^ s).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (i >> 3)),
        2 => 1u64.rotate_left(((i + s) & 63) as u32),
        3 => if (i ^ s) & 1 == 0 { 0xaaaa_aaaa_aaaa_aaaa } else { 0x5555_5555_5555_5555 },
        _ => (i.wrapping_add(s) ^ 0x5bd1_e995_c3a5_c85c).wrapping_mul(0xff51_afd7_ed55_8ccd) ^ (i << 7),
    }
}

/// DRAM known-answer test (w31): `quill memcheck [--gb 8] [--threads 4] [--minutes 30]
/// [--passes N] [--seed S]`. Each pass: every thread writes a pattern over its region
/// (streaming stores), then a DIFFERENT thread reads the region back and compares every
/// word (so a value also crosses cores), then each thread inverts its region in place and
/// the next thread verifies the complement. Prints per pass the bandwidth and mismatches;
/// the first mismatches of a pass with offset, expected, got and the differing bits.
fn memcheck(args: &Args) -> Result<()> {
    let gb: f64 = args.get("gb", 8.0);
    let threads: usize = args.get("threads", 4).max(1);
    let minutes: f64 = args.get("minutes", 30.0);
    let max_passes: u64 = args.get("passes", u64::MAX);
    let seed0: u64 = args.get("seed", 0x5157_3331);
    let words = ((gb * (1u64 << 30) as f64) / 8.0) as usize / threads * threads;
    let per = words / threads;
    eprintln!("memcheck: {:.2} GB, {threads} threads, {minutes} min", (words * 8) as f64 / (1u64 << 30) as f64);
    let mut buf: Vec<u64> = vec![0u64; words];
    let t_end = Instant::now() + std::time::Duration::from_secs_f64(minutes * 60.0);
    let mut total_bad = 0u64;
    let mut pass = 0u64;
    let base = pool::SendPtr(buf.as_mut_ptr() as *mut f32);
    while pass < max_passes && Instant::now() < t_end {
        let s = seed0.wrapping_add(pass.wrapping_mul(0x1000_0000_01b3));
        let p = pass;
        // Phase k: 0 write, 1 verify (by thread t+1), 2 invert in place, 3 verify complement.
        let mut secs = [0f64; 4];
        let mut bad = [0u64; 2];
        for phase in 0..4 {
            let t0 = Instant::now();
            let counts: Vec<u64> = std::thread::scope(|sc| {
                let hs: Vec<_> = (0..threads)
                    .map(|t| {
                        sc.spawn(move || {
                            let region = if phase == 1 || phase == 3 { (t + 1) % threads } else { t };
                            let lo = region * per;
                            let v = unsafe { std::slice::from_raw_parts_mut((base.get() as *mut u64).add(lo), per) };
                            let mut nbad = 0u64;
                            match phase {
                                0 => {
                                    for (j, w) in v.iter_mut().enumerate() {
                                        *w = mem_pattern(p, s, (lo + j) as u64);
                                    }
                                }
                                2 => {
                                    for w in v.iter_mut() {
                                        *w = !*w;
                                    }
                                }
                                _ => {
                                    let inv = if phase == 3 { u64::MAX } else { 0 };
                                    for (j, &w) in v.iter().enumerate() {
                                        let want = mem_pattern(p, s, (lo + j) as u64) ^ inv;
                                        if w != want {
                                            nbad += 1;
                                            if nbad <= 8 {
                                                // Re-read: a second differing read points at the cell, an
                                                // equal one at the read path.
                                                let again = unsafe { std::ptr::read_volatile(&v[j]) };
                                                eprintln!(
                                                    "MEMCHECK-MISMATCH pass={p} phase={phase} thread={t} byte_off={:#x} want={want:016x} got={w:016x} xor={:016x} reread={again:016x}",
                                                    (lo + j) * 8,
                                                    w ^ want
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                            nbad
                        })
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            secs[phase] = t0.elapsed().as_secs_f64();
            if phase == 1 || phase == 3 {
                bad[phase / 2] = counts.iter().sum();
            }
        }
        let gbs = |sec: f64| (words * 8) as f64 / sec / 1e9;
        total_bad += bad[0] + bad[1];
        println!(
            "memcheck pass {pass} pattern {} | write {:.1} GB/s verify {:.1} GB/s invert(rmw) {:.1} GB/s verify~ {:.1} GB/s | mismatches {} + {} (total {total_bad})",
            p % 5,
            gbs(secs[0]),
            gbs(secs[1]),
            gbs(secs[2]),
            gbs(secs[3]),
            bad[0],
            bad[1]
        );
        pass += 1;
    }
    println!("memcheck: {pass} passes, {total_bad} mismatches in total");
    std::hint::black_box(&buf);
    Ok(())
}

/// Node-local known-answer replay of the real model kernels (w31):
/// `quill replaycheck --model <shard|dir|gguf> --rank R [--ranks 4] [--threads 4] [--prompt 89]
/// [--steps 300] [--minutes 30] [--passes N] [--seed S] [--ctx 4096]`.
/// Loads rank R's weights and runs a fixed schedule (one prompt step, then steps of 1-5 tokens
/// like decode and verify) with collectives that do not communicate ([`diag::LoopbackComm`]:
/// all-reduce = identity), so the math is this rank's real kernels at real memory traffic but a
/// pure function of the schedule. Pass 1 is the answer; every later pass (fresh session)
/// must reproduce every step's per-layer state hashes and logits bit for bit. A mismatch names
/// the pass, step, first differing layer and stage.
fn replaycheck(args: &Args) -> Result<()> {
    let rank: usize = args.get("rank", 0);
    let n: usize = args.get("ranks", 4);
    let threads: usize = args.get("threads", 4);
    let prompt_len: usize = args.get("prompt", 89);
    let steps: usize = args.get("steps", 300);
    let minutes: f64 = args.get("minutes", 30.0);
    let max_passes: usize = args.get("passes", usize::MAX);
    let seed: u64 = args.get("seed", 7);
    let ctx: usize = args.get("ctx", 4096);
    let model_path = PathBuf::from(args.kv.get("model").context("--model")?);
    let model_path = loader::resolve_model_path(&model_path, rank, n);
    let t0 = Instant::now();
    let w = if model_path.extension().is_some_and(|e| e == "gguf") {
        let g = gguf::Gguf::open(&model_path)?;
        model::Weights::load(&loader::Loader::full(&g), rank, n)?
    } else {
        let sh = loader::Shard::open(&model_path)?;
        if sh.rank != rank || sh.nranks != n {
            bail!("shard is rank {} of {}, but this is rank {rank} of {n}", sh.rank, sh.nranks);
        }
        model::Weights::load(&loader::Loader::Shard(&sh), rank, n)?
    };
    eprintln!("replaycheck rank {rank}/{n}: weights loaded in {:.1}s", t0.elapsed().as_secs_f32());
    // Fixed schedule: token ids from a seeded LCG over the real vocabulary, step sizes cycling
    // like spec decode (plain steps and verify steps of 2-5 tokens).
    let vocab = w.cfg.vocab.max(2) as u64;
    let mut rng = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut next_id = || {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((rng >> 33) % vocab) as u32
    };
    let sizes = [1usize, 3, 1, 2, 4, 1, 1, 5, 2, 1, 3, 1];
    let mut sched: Vec<Vec<u32>> = vec![(0..prompt_len).map(|_| next_id()).collect()];
    for k in 0..steps {
        sched.push((0..sizes[k % sizes.len()]).map(|_| next_id()).collect());
    }
    let total_tokens: usize = sched.iter().map(|v| v.len()).sum();
    if total_tokens + 8 > ctx {
        bail!("schedule of {total_tokens} tokens does not fit --ctx {ctx}");
    }
    diag::force(true);
    let mut comm = diag::LoopbackComm::new(rank, n);
    let mut answer: Vec<(Vec<u64>, u64)> = Vec::new();
    let t_end = Instant::now() + std::time::Duration::from_secs_f64(minutes * 60.0);
    let mut pass = 0usize;
    let mut bad_steps = 0usize;
    let mut nan_steps = 0usize;
    let c = w.cfg.clone();
    while pass < max_passes && (pass < 2 || Instant::now() < t_end) {
        let tp = Instant::now();
        let mut s = model::Session::new(&w, ctx, pool::Pool::new(threads, None));
        s.greedy_head = false;
        let mut pass_bad = 0usize;
        for (k, toks) in sched.iter().enumerate() {
            let out = w.step_batch(toks, &mut s, &mut comm, true);
            let hs = diag::take_step();
            let mut oh = diag::vhash(&out.local_logits, 0);
            for &(v, id) in &out.cands {
                oh = diag::chain(oh, ((v.to_bits() as u64) << 32) | id as u64);
            }
            if pass == 0 {
                if out.local_logits.iter().any(|v| !v.is_finite()) {
                    nan_steps += 1;
                }
                answer.push((hs, oh));
                continue;
            }
            let (ref ah, ao) = answer[k];
            if hs != *ah || oh != ao {
                pass_bad += 1;
                let name = |i: usize| {
                    if i == c.n_layer * diag::STAGES {
                        "final state".to_string()
                    } else {
                        format!("layer {} {}", i / diag::STAGES, diag::STAGE_NAMES[i % diag::STAGES])
                    }
                };
                let diffs: Vec<usize> = hs.iter().zip(ah.iter()).enumerate().filter(|(_, (a, b))| a != b).map(|(i, _)| i).collect();
                let what = diffs.first().map(|&i| name(i)).unwrap_or_else(|| "logits only".to_string());
                let list: Vec<String> = diffs.iter().take(12).map(|&i| name(i)).collect();
                eprintln!(
                    "REPLAY-MISMATCH rank={rank} pass={pass} step={k} n={} first={what} differing_slots={} logits_differ={} slots=[{}] self_hash_errors_so_far={}",
                    toks.len(),
                    diffs.len(),
                    oh != ao,
                    list.join("; "),
                    diag::SELF_BAD.load(std::sync::atomic::Ordering::Relaxed)
                );
            }
        }
        bad_steps += pass_bad;
        println!(
            "replaycheck rank {rank} pass {pass}: {} steps ({total_tokens} tokens) in {:.1}s, mismatching steps {pass_bad} (total {bad_steps}){}",
            sched.len(),
            tp.elapsed().as_secs_f64(),
            if pass == 0 { format!(" [answer pass; non-finite logits in {nan_steps} steps]") } else { String::new() }
        );
        pass += 1;
    }
    println!(
        "replaycheck rank {rank}: {pass} passes, {bad_steps} mismatching steps in total, {} double-hash disagreements",
        diag::SELF_BAD.load(std::sync::atomic::Ordering::Relaxed)
    );
    Ok(())
}

fn bench(args: &Args) -> Result<()> {
    use mat::{Fmt, Mat};
    if args.kv.contains_key("mathcheck") {
        return mathcheck(args);
    }
    if args.kv.contains_key("kern") {
        return kern_bench(args);
    }
    if args.kv.contains_key("moe") {
        // quill bench --moe [--tokens 64] [--experts 128] [--topk 8] [--hot 0] [--threads 3]
        //   [--iters 20] [--fmt nv8|q8_0] [--path old|new|both] [--zipf S] [--alias]
        //   --tokens takes a comma list (one line per count and path).
        let path = args.kv.get("path").cloned().unwrap_or_else(|| "both".into());
        let q8 = args.kv.get("fmt").map(|f| f.starts_with("q8")).unwrap_or(false);
        let toks: Vec<usize> = args.kv.get("tokens").map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or_else(|| vec![64]);
        //   --zipf S[,S..] skews expert popularity (real prefill routing is close to S = 1.5);
        //   --alias makes every expert share one weight buffer (cache-resident: compute only).
        for t in toks.iter().copied() {
            for z in args.kv.get("zipf").map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or_else(|| vec![0.0f64]) {
                model::bench_moe(args.get("threads", 3), t.max(1), args.get("experts", 128), args.get("topk", 8), args.get("hot", 0), args.get("iters", 20), q8, &path, z, args.kv.contains_key("alias"))?;
            }
        }
        return Ok(());
    }
    let fmt_s = args.kv.get("fmt").cloned().unwrap_or_else(|| "nv8".into());
    let rows: usize = args.get("rows", 2304);
    let cols: usize = args.get("cols", 288);
    let mats: usize = args.get("mats", 512);
    let threads: usize = args.get("threads", 4);
    let iters: usize = args.get("iters", 20);
    // --tokens and --block take comma lists (one line per combination).
    let tok_list: Vec<usize> = args.kv.get("tokens").map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or_else(|| vec![1]);
    let blk_list: Vec<usize> = args.kv.get("block").map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or_default();
    let pin = args.kv.contains_key("pin");
    let inter: usize = args.get("interleave", 0);
    let base = if fmt_s.starts_with("nv") {
        Fmt::Nv16
    } else if fmt_s == "bf16" {
        Fmt::BF16W
    } else {
        Fmt::Q8_0
    };
    let mut seed = 0x2545F4914F6CDD1Du64;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let rb = base.row_bytes(cols);
    let mut ms: Vec<Mat> = Vec::with_capacity(mats);
    for _ in 0..mats {
        let mut data = vec![0u8; rows * rb];
        for x in data.iter_mut() {
            *x = rnd() as u8;
        }
        if base == Fmt::Q8_0 {
            for r in 0..rows {
                for b in 0..cols / 32 {
                    let h = half::f16::from_f32(0.01).to_bits().to_le_bytes();
                    data[r * rb + b * 34] = h[0];
                    data[r * rb + b * 34 + 1] = h[1];
                }
            }
        }
        let m = Mat { fmt: base, rows, cols, data };
        ms.push(match fmt_s.as_str() {
            "nv8" => repack::to_nv8(&m, None)?,
            "q8x8" => repack::to_q8x8(&m)?,
            "bf16" => Mat { fmt: Fmt::BF16W, ..m },
            _ => m,
        });
    }
    let bytes: usize = ms.iter().map(|m| m.data.len()).sum();
    let pool = pool::Pool::new(threads, if pin { Some(0) } else { None });
    let blks: Vec<Option<usize>> = if blk_list.is_empty() { vec![None] } else { blk_list.iter().map(|&b| Some(b)).collect() };
    for blk in blks {
    if let Some(b) = blk {
        gemm::set_block_bytes(b);
    }
    for &tokens in &tok_list {
    let tokens = tokens.max(1);
    let xqs: Vec<kernels::Xq> = (0..tokens)
        .map(|t| {
            let x: Vec<f32> = (0..cols).map(|i| ((i * 7919 + t * 17) % 200) as f32 / 100.0 - 1.0).collect();
            let mut xq = kernels::Xq::new();
            xq.set(&x);
            xq.prepare(ms[0].fmt);
            xq
        })
        .collect();
    let mut outs = vec![0f32; rows * tokens];
    let run = |outs: &mut [f32]| {
        for m in &ms {
            if inter > 0 && tokens == 1 {
                let op = pool::SendPtr(outs.as_mut_ptr());
                pool.run(|t| {
                    kernels::matvec_interleaved(m, &xqs[0], op.get(), t, threads, inter);
                });
                continue;
            }
            let op = pool::SendPtr(outs.as_mut_ptr());
            let xs = &xqs[..];
            pool.run(|t| {
                let align = if rows % 8 == 0 { 8 } else { 1 };
                let (r0, r1) = pool::Pool::range(rows, threads, t, align);
                if r0 < r1 {
                    gemm::gemm_range(m, xs, unsafe { op.get().add(r0) }, rows, r0, r1);
                }
            });
        }
    };
    run(&mut outs);
    let mut sink = 0f32;
    let t0 = Instant::now();
    for _ in 0..iters {
        run(&mut outs);
        sink += outs[0];
    }
    let dt = t0.elapsed().as_secs_f64();
    std::hint::black_box(sink);
    let tok_s = tokens as f64 * iters as f64 * mats as f64 / dt;
    println!(
        "{fmt_s} {rows}x{cols} x{mats} ({:.0} MB) threads={threads} tokens={tokens} block={} interleave={inter}: {:.2} GB/s, {tok_s:.0} tok/s, {:.1} us/matvec",
        bytes as f64 / 1e6,
        blk.map(|b| b.to_string()).unwrap_or_else(|| "default".into()),
        bytes as f64 * iters as f64 / dt / 1e9,
        dt * 1e6 / (iters * mats) as f64
    );
    }
    }
    Ok(())
}

/// `quill bench --kern [--cols 2304] [--groups 2] [--tokens 1,2,4,8] [--iters 20000]`:
/// one thread, L1/L2-resident Nv8 groups. Compares the decode-path group kernel with its
/// prefill twin and prints cycles per (8 rows x 16 columns x 1 token) unit at 3.0 GHz; the
/// twin is checked bit-for-bit. `--probe` measures A76 issue rates of the instruction mix,
/// `--situ` the SiTU and Q8_0-quantize costs, `--vmath` the scalar libm loops against the vector
/// tanhf / expf ports (`--iters` repetitions of 2304 elements), `--par 1,2,3,4` per-core scaling.
/// `--attn [--ctx 8192,16384] [--reps 3] [--par 1,3] [--kb 0,32] [--steps] [--probes]` the prefill
/// attention kernel step by step (cycles per (query, head, key) pair; see `attn::bench_attn`).
#[cfg(target_arch = "aarch64")]
fn kern_bench(args: &Args) -> Result<()> {
    use mat::{Fmt, Mat};
    let cols: usize = args.get("cols", 2304);
    let groups: usize = args.get("groups", 2);
    let iters: usize = args.get("iters", 20000);
    let toks: Vec<usize> = args.kv.get("tokens").map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or_else(|| vec![1, 2, 4, 8]);
    if args.kv.contains_key("probe") {
        // ops per iteration: kind 0/1 = 8 sdot; 2 = 8 x (sdot + scvtf + fmul + fmla); 3 = 8 x (and + tbl + ushr + tbl)
        let n = iters * 100;
        for (kind, name, ops) in [(0u32, "sdot-lane", 8.0), (1, "sdot-vec", 8.0), (2, "sdot+cvt+mul+fma", 32.0), (3, "and+tbl+shr+tbl", 32.0)] {
            unsafe { neon::probe(kind, 1000) };
            let t0 = Instant::now();
            let v = unsafe { neon::probe(kind, n) };
            let dt = t0.elapsed().as_secs_f64();
            println!("probe {name:>16}: {:.3} cycles/iter@3GHz, {:.2} ops/cycle ({v:e})", dt * 3e9 / n as f64, ops * n as f64 / (dt * 3e9));
        }
    }
    if args.kv.contains_key("attn") {
        // prefill attention (attend_run) per (query, head, key) pair, step by step
        let list = |k: &str, d: Vec<usize>| args.kv.get(k).map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or(d);
        let (steps, probes) = (args.kv.contains_key("steps"), args.kv.contains_key("probes"));
        print!("{}", attn::bench_attn(&list("ctx", vec![8192, 16384]), args.get("reps", 3), &list("par", vec![1, 3]), &list("kb", vec![0, 32]), steps, probes));
        return Ok(());
    }
    if args.kv.contains_key("vmath") {
        // scalar libm loops vs the vector ports (src/vmath.rs), per element, one thread, L1 data
        let m = 2304usize;
        let it = iters.max(1);
        let xs: Vec<f32> = (0..m).map(|i| ((i * 7919) % 20001) as f32 / 1000.0 - 10.0).collect();
        let ys: Vec<f32> = (0..m).map(|i| ((i * 104729) % 20001) as f32 / 2000.0 - 5.0).collect();
        let neg: Vec<f32> = (0..m).map(|i| -(((i * 7919) % 30001) as f32) / 1000.0).collect();
        let mut out = vec![0f32; m];
        let per = |dt: f64| (dt * 1e9 / (it * m) as f64, dt * 3e9 / (it * m) as f64);
        let mut run = |name: &str, f: &mut dyn FnMut(&mut [f32])| {
            f(&mut out);
            let t0 = Instant::now();
            for _ in 0..it {
                f(&mut out);
                std::hint::black_box(&mut out);
            }
            let (ns, cyc) = per(t0.elapsed().as_secs_f64());
            println!("vmath {name:>28}: {ns:.2} ns/element = {cyc:.1} cycles@3GHz");
        };
        run("tanhf libm", &mut |o| o.iter_mut().zip(&xs).for_each(|(o, &x)| *o = x.tanh()));
        run("tanhf4", &mut |o| unsafe {
            for i in (0..m).step_by(4) {
                std::arch::aarch64::vst1q_f32(o.as_mut_ptr().add(i), vmath::tanhf4(std::arch::aarch64::vld1q_f32(xs.as_ptr().add(i))));
            }
        });
        run("expf libm (softmax range)", &mut |o| o.iter_mut().zip(&neg).for_each(|(o, &x)| *o = x.exp()));
        run("expf4 (softmax range)", &mut |o| unsafe {
            for i in (0..m).step_by(4) {
                std::arch::aarch64::vst1q_f32(o.as_mut_ptr().add(i), vmath::expf4(std::arch::aarch64::vld1q_f32(neg.as_ptr().add(i))));
            }
        });
        run("ctrl combine libm", &mut |o| unsafe { vmath::ctrl_combine_scalar(xs.as_ptr(), ys.as_ptr(), ys.as_ptr(), xs.as_ptr(), o.as_mut_ptr(), m, f32::tanh) });
        run("ctrl combine vector", &mut |o| unsafe { vmath::ctrl_combine(xs.as_ptr(), ys.as_ptr(), ys.as_ptr(), xs.as_ptr(), o.as_mut_ptr(), m) });
        run("situ libm", &mut |o| o.iter_mut().zip(xs.iter().zip(&ys)).for_each(|(o, (&g, &u))| *o = kernels::situ_act(g, u, 0.9, 4.0, 25.0)));
        run("situ vector", &mut |o| unsafe { vmath::situ_vec(xs.as_ptr(), ys.as_ptr(), 0.9, 4.0, 25.0, o.as_mut_ptr(), m) });
        run("gate sigmoid libm", &mut |o| {
            o.copy_from_slice(&ys);
            vmath::gate_sigmoid_scalar(o, &xs, kernels::sigmoid)
        });
        run("gate sigmoid vector", &mut |o| unsafe {
            o.copy_from_slice(&ys);
            vmath::gate_sigmoid(o.as_mut_ptr(), xs.as_ptr(), m)
        });
    }
    if args.kv.contains_key("situ") {
        let n = 2_000_000usize;
        let mut acc = 0f32;
        let t0 = Instant::now();
        for i in 0..n {
            let g = ((i % 2001) as f32 - 1000.0) * 0.003;
            let u = ((i % 1777) as f32 - 888.0) * 0.004;
            acc += kernels::situ_act(g, u, 0.9, 1.25, 0.75);
        }
        let dt = t0.elapsed().as_secs_f64();
        println!("situ_act: {:.1} ns/call = {:.0} cycles@3GHz ({acc})", dt * 1e9 / n as f64, dt * 3e9 / n as f64);
        let x: Vec<f32> = (0..288).map(|i| (i as f32 * 0.37).sin()).collect();
        let mut q = vec![0i8; 288];
        let mut d = vec![0f32; 9];
        let t0 = Instant::now();
        for _ in 0..20000 {
            kernels::quantize_q8_0_into(&x, &mut q, &mut d);
            std::hint::black_box(&q);
        }
        let dt = t0.elapsed().as_secs_f64();
        println!("quantize 288: {:.2} us/call", dt * 1e6 / 20000.0);
    }
    let rows = groups * 8;
    let mut seed = 0x1234_5678_9ABC_DEF1u64;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let rb = Fmt::Nv16.row_bytes(cols);
    let mut data = vec![0u8; rows * rb];
    for r in 0..rows {
        for s in 0..cols / 16 {
            data[r * rb + s * 9] = 0x28 + (rnd() % 16) as u8;
            for j in 1..9 {
                data[r * rb + s * 9 + j] = rnd() as u8;
            }
        }
    }
    let m = repack::to_nv8(&Mat { fmt: Fmt::Nv16, rows, cols, data }, None)?;
    let gb = repack::nv8_group_bytes(cols);
    let nmax = *toks.iter().max().unwrap_or(&8);
    let xs: Vec<kernels::Xq> = (0..nmax)
        .map(|t| {
            let v: Vec<f32> = (0..cols).map(|i| ((i * 7919 + t * 104729) % 2001) as f32 / 1000.0 - 1.0).collect();
            let mut x = kernels::Xq::new();
            x.set(&v);
            x.prepare(Fmt::Nv8);
            x
        })
        .collect();
    let nsb = cols / 16;
    if let Some(par) = args.kv.get("par") {
        // Scaling check: P OS threads, each running the decode-path kernel on its own copy of
        // the (L1/L2-resident) groups. Aggregate rate vs P shows clock or shared-resource limits.
        let n = toks[0];
        for p in par.split(',').filter_map(|x| x.parse::<usize>().ok()) {
            let t0 = Instant::now();
            std::thread::scope(|sc| {
                for _ in 0..p {
                    let data = m.data.clone();
                    let xs = xs.clone();
                    sc.spawn(move || {
                        let qs: Vec<*const i8> = xs[..n].iter().map(|x| x.q8s.as_ptr()).collect();
                        let ds: Vec<*const f32> = xs[..n].iter().map(|x| x.q8d.as_ptr()).collect();
                        let mut out = vec![0f32; n * rows];
                        let o: Vec<*mut f32> = (0..n).map(|u| unsafe { out.as_mut_ptr().add(u * rows) }).collect();
                        for _ in 0..iters {
                            unsafe { neon::gemm_nv8_groups(data.as_ptr(), cols, gb, 0, groups, &qs, &ds, &o) };
                        }
                        std::hint::black_box(&out);
                    });
                }
            });
            let dt = t0.elapsed().as_secs_f64();
            let units = (groups * nsb * n * iters) as f64;
            println!("par threads={p} tokens={n}: {:.1} cycles/unit/thread@3GHz, aggregate {:.1} GMAC/s", dt * 3e9 / units, units * p as f64 * 128.0 / dt / 1e9);
        }
        return Ok(());
    }
    for n in toks {
        let qs: Vec<*const i8> = xs[..n].iter().map(|x| x.q8s.as_ptr()).collect();
        let ds: Vec<*const f32> = xs[..n].iter().map(|x| x.q8d.as_ptr()).collect();
        let mut want = vec![0f32; n * rows];
        let mut got = vec![0f32; n * rows];
        // decode-path kernel, panels of <= 8 (4 for n <= 4, else one wide panel when n <= 8)
        let refk = |out: &mut [f32]| unsafe {
            let mut t = 0;
            while t < n {
                let k = if n - t > 8 { 8 } else { n - t };
                let o: Vec<*mut f32> = (t..t + k).map(|u| out.as_mut_ptr().add(u * rows)).collect();
                neon::gemm_nv8_groups(m.data.as_ptr(), cols, gb, 0, groups, &qs[t..t + k], &ds[t..t + k], &o);
                t += k;
            }
        };
        refk(&mut want);
        let units = (groups * nsb * n * iters) as f64;
        let time = |f: &mut dyn FnMut()| {
            f();
            let t0 = Instant::now();
            for _ in 0..iters {
                f();
            }
            t0.elapsed().as_secs_f64()
        };
        let dt_ref = time(&mut || refk(&mut got));
        let mut lines = vec![("ref", dt_ref, true)];
        {
            let chk = |out: &mut [f32]| unsafe {
                let mut t = 0;
                while t < n {
                    let k = if n - t > 8 { 8 } else { n - t };
                    let o: Vec<*mut f32> = (t..t + k).map(|u| out.as_mut_ptr().add(u * rows)).collect();
                    neon::gemm_nv8_groups_chain(m.data.as_ptr(), cols, gb, 0, groups, &qs[t..t + k], &ds[t..t + k], &o);
                    t += k;
                }
            };
            chk(&mut got);
            let ok = got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits());
            let dt = time(&mut || chk(&mut got));
            lines.push(("chain", dt, ok));
        }
        for (name, dt, ok) in lines {
            println!(
                "kern cols={cols} groups={groups} tokens={n} {name:>14}: {:.2} ns/unit = {:.1} cycles@3GHz {}",
                dt * 1e9 / units,
                dt * 3e9 / units,
                if ok { "bit-identical" } else { "MISMATCH" }
            );
        }
    }
    Ok(())
}

#[cfg(not(target_arch = "aarch64"))]
fn kern_bench(_args: &Args) -> Result<()> {
    bail!("bench --kern needs aarch64")
}

/// Prompt chunks of at most `batch` tokens, near-equal in size: 547 tokens at --batch 256
/// run as 183+182+182 instead of 256+256+35, so the last chunk's MoE micro-batches are not
/// nearly empty. Logits are batch invariant, so only speed changes.
fn prompt_chunks(prompt: &[u32], batch: usize) -> Vec<&[u32]> {
    if prompt.is_empty() {
        return Vec::new();
    }
    let n = prompt.len().div_ceil(batch.max(1));
    let mut out = Vec::with_capacity(n);
    let mut a = 0;
    for i in 0..n {
        let b = (i + 1) * prompt.len() / n;
        out.push(&prompt[a..b]);
        a = b;
    }
    out
}

/// All-reduce latency microbenchmark across nodes.
/// quill netbench --rank R --peers h:p,h:p,.. [--len 2304] [--iters 2000]
///   [--transport tcp|udp] [--busy-poll US] [--spin 0|1]
/// The same flags are read from QUILL_TRANSPORT / QUILL_BUSY_POLL / QUILL_SPIN when the
/// flag is omitted, so `tools/netbench.sh` can sweep them via the environment.
fn netbench(args: &Args) -> Result<()> {
    let rank: usize = args.get("rank", 0);
    let peers: Vec<String> = args.kv.get("peers").context("--peers")?.split(',').map(|s| s.to_string()).collect();
    let len: usize = args.get("len", 2304);
    let iters: usize = args.get("iters", 2000);
    let mut opts = net::ConnectOpts::from_env();
    if let Some(v) = args.kv.get("transport") {
        opts.transport = net::Transport::parse(v)?;
    }
    if let Some(v) = args.kv.get("busy-poll") {
        opts.busy_poll_us = v.parse().context("--busy-poll")?;
    }
    if let Some(v) = args.kv.get("spin") {
        opts.spin = v != "0";
    }
    let n = peers.len();
    let mut comm = net::TcpComm::connect_with(rank, &peers, opts)?;
    let mut buf: Vec<f32> = (0..len).map(|i| (i + rank) as f32 * 0.001).collect();
    comm.all_reduce(&mut buf);
    // Same rank-order fold the collective uses. Values are not all dyadic; the order is.
    let mut expect = vec![0f32; len];
    for r in 0..n {
        for i in 0..len {
            let v = (i + r) as f32 * 0.001;
            if r == 0 {
                expect[i] = v;
            } else {
                expect[i] += v;
            }
        }
    }
    if buf != expect {
        bail!("netbench rank {rank}: all-reduce is not bit-identical to the rank-order sum");
    }
    for _ in 0..50 {
        comm.all_reduce(&mut buf);
        for v in buf.iter_mut() {
            *v *= 0.25;
        }
    }
    let snap0 = comm.snap();
    let mut lat: Vec<f64> = Vec::with_capacity(iters.max(1));
    for _ in 0..iters {
        let t = Instant::now();
        comm.all_reduce(&mut buf);
        lat.push(t.elapsed().as_secs_f64() * 1e6);
        for v in buf.iter_mut() {
            *v *= 0.25;
        }
    }
    if iters == 0 {
        return Ok(());
    }
    lat.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mean = lat.iter().sum::<f64>() / iters as f64;
    let snap1 = comm.snap();
    let calls = (snap1.calls - snap0.calls).max(1) as f64;
    let us = |ns: u64| ns as f64 / calls / 1e3;
    if rank == 0 {
        let napi = if snap1.napi_id < 0 { "n/a".to_string() } else { snap1.napi_id.to_string() };
        println!(
            "all_reduce transport={} spin={} busy_poll={} napi={napi} udp_mtu={} len={len} ({:.1} KB fp32) x{iters}: mean {:.1} us, p50 {:.1}, p90 {:.1}, p99 {:.1}, min {:.1}",
            snap1.transport.name(),
            if snap1.spin { 1 } else { 0 },
            snap1.busy_poll_us,
            snap1.udp_mtu,
            (len * 4) as f64 / 1024.0,
            mean,
            lat[iters / 2],
            lat[iters * 9 / 10],
            lat[(iters * 99 / 100).min(iters - 1)],
            lat[0]
        );
        // Timestamps are relative to "my sends finished": first/last are how long after
        // that the first and last peer chunk arrived (0 means it was already here).
        // spread is last_arrival - first_arrival, the straggler gap inside the phase.
        println!(
            "phases: rs_send {:.1} us, rs_first_after_send {:.1} us, rs_peer_wait {:.1} us, rs_spread {:.1} us, ag_send {:.1} us, ag_first_after_send {:.1} us, ag_peer_wait {:.1} us, ag_spread {:.1} us, peer_wait {:.1} us",
            us(snap1.rs_send_ns - snap0.rs_send_ns),
            us(snap1.rs_first_ns - snap0.rs_first_ns),
            us(snap1.rs_last_ns - snap0.rs_last_ns),
            us(snap1.rs_spread_ns - snap0.rs_spread_ns),
            us(snap1.ag_send_ns - snap0.ag_send_ns),
            us(snap1.ag_first_ns - snap0.ag_first_ns),
            us(snap1.ag_last_ns - snap0.ag_last_ns),
            us(snap1.ag_spread_ns - snap0.ag_spread_ns),
            us(snap1.peer_wait_ns - snap0.peer_wait_ns),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::prompt_chunks;

    #[test]
    fn prompt_chunks_are_balanced() {
        let p: Vec<u32> = (0..547).collect();
        for batch in [1usize, 7, 64, 256, 512, 1024] {
            let c = prompt_chunks(&p, batch);
            assert_eq!(c.len(), 547usize.div_ceil(batch));
            assert_eq!(c.concat(), p, "batch {batch}");
            let (lo, hi) = (c.iter().map(|x| x.len()).min().unwrap(), c.iter().map(|x| x.len()).max().unwrap());
            assert!(hi <= batch && hi - lo <= 1, "batch {batch}: {lo}..{hi}");
        }
        assert!(prompt_chunks(&[], 64).is_empty());
    }
}
