# Quill: MoE tensor parallelism on four Raspberry Pi 5s

Quill is a Rust CPU inference engine that splits **every layer of a mixture-of-experts model
across a cluster**, including every attention head and **every expert**, so all four boards work
on every token at the same time. It runs **Inkling 2 Mini** (26 B parameters, 3.4 B active,
128 experts) on four Raspberry Pi 5s at **9–17 tokens/s**. Its output **matches llama.cpp token
for token** on the same model file, and it serves an OpenAI-compatible API that coding agents can
drive.

The 4-bit model is 17.6 GB, so it does not fit in a single 16 GB Pi. llama.cpp's RPC mode across
two Pis ran it at 0.46 tokens/s. Quill on four Pis is faster than llama.cpp on a 6-core x86 mini
PC with the whole model in RAM.

| | |
|---|---|
| **Model** | Inkling 2 Mini: 26.07 B total / ~3.4 B active MoE, 128 experts (top-8), 24 layers (12 of them looped 3×) |
| **Weights** | Native NVFP4 experts as published, Q8_0 for every tensor that was 16-bit. 4.9 GB per node |
| **Cluster** | 4 × Raspberry Pi 5 (16 GB), wired Gigabit Ethernet, no GPU |
| **Output speed** | 14–17 tok/s on code edits, ~9–13 tok/s free-form, ~8.5 tok/s without speculative decoding |
| **Prompt reading** | 25–32 tok/s |
| **Accuracy** | Token-exact against llama.cpp on short prompts. Perplexity 2.5488 vs llama.cpp's 2.5439 ± 0.124 |
| **Serving** | OpenAI-compatible `/v1/chat/completions`: streaming, tool calls, reasoning, prefix cache shared across conversations, 32 K context |
| **Code** | ~41 K lines of Rust, 8 crate dependencies, NEON kernels, 196 tests |

---

## What makes it different

### 1. Tensor parallelism inside every expert

Distributed MoE inference usually uses **expert parallelism**: each machine owns whole experts,
and tokens travel to wherever their experts live. On a small cluster that has two costs. The
router decides each machine's load, so popular experts make one node the bottleneck. And tokens
shuffle all-to-all between nodes.

Quill uses **tensor parallelism inside each expert** instead. Every node holds a quarter of
*every* expert's FFN (288 of each expert's 1,152 intermediate columns) and a quarter of every
attention layer (6 of the 24 query heads and 2 of the 8 KV heads). For each token, all four
nodes compute all 8 chosen experts at once, each reading only its quarter of the weights. That
gives three properties:

- **Perfect load balance.** Every node does the same work no matter which experts the router
  picks.
- **4× the memory bandwidth on every token.** Decode is memory-bound on a Pi 5. A
  layer-pipelined setup such as llama.cpp RPC has the nodes take turns, so one request only ever
  uses one node's bandwidth at a time.
- **Tiny traffic.** After each sharded block the nodes sum their partial results with an
  all-reduce of the 2,304-value hidden state, overlapped with compute where possible: about 1.3 MB per token in total. That sits near the wire floor of
  Gigabit Ethernet, at ~200 µs per all-reduce once the NICs are tuned.

```
              token's hidden state (replicated on every node)
                                    │
     ┌──────────────┬───────────────┼───────────────┬──────────────┐
     ▼              ▼               ▼               ▼              │
  node 0         node 1          node 2          node 3            │
  Q heads 0-5    Q heads 6-11    Q heads 12-17   Q heads 18-23     │  attention:
  KV heads 0-1   KV heads 2-3    KV heads 4-5    KV heads 6-7      │  split by head
     └──────────────┴───── all-reduce (sum) ────┴──────────────┘
                                    │
     ┌──────────────┬───────────────┼───────────────┬──────────────┐
     ▼              ▼               ▼               ▼              │
  experts e1..e8 experts e1..e8  experts e1..e8  experts e1..e8    │  MoE: every expert
  cols 0-287     cols 288-575    cols 576-863    cols 864-1151     │  split by FFN column
     └──────────────┴───── all-reduce (sum) ────┴──────────────┘
                                    │
                             next layer pass
```

### 2. It is exact, and deterministic

Quill is held to llama.cpp's output on the same GGUF, not to "close enough":

- **Token-exact** against llama.cpp on short prompts (the correctness gate checks 16 generated
  tokens).
- **Perplexity 2.5488** against llama.cpp's 2.5439 ± 0.124 on the same 8 × 512-token corpus.
- **Bit-identical across batch sizes, thread counts and concurrent requests.** The all-reduce
  sums in a fixed rank order, so network timing never changes a bit. Prefill (batch 64) and
  decode (batch 1) produce the same logits.
- **Lossless speculative decoding.** Greedy output with the drafter is token-identical to plain
  decoding. Sampled requests use *coupled sampling*, which is bit-identical to plain sampling
  with the same seed.
- **Vector math that matches the system libm bit for bit.** The NEON `tanhf`/`expf` used in the
  hot loops reproduce the Pi's glibc implementations operation for operation, and
  `quill mathcheck` proves it over **all 2³² inputs**.

On long generations where the next-token distribution is nearly flat, Quill can pick a different,
equally likely token than llama.cpp. That is the same size of difference as llama.cpp's own
flash-attention on versus off (f16 rounding in the KV cache). So long outputs are judged by
perplexity, not by exact strings.

### 3. It caught a faulty board

Because every node must compute the replicated parts of the network identically, Quill can
**cross-check the nodes against each other**. Cross-rank state hashes, a sharded recompute check
and node-local known-answer tests (`quill memcheck`, `quill replaycheck`) traced a rare (~3%)
divergence in long generations to one overclocked Pi producing about one wrong low-order bit
every 35 minutes under load. Lowering that board's clock from 2.85 to 2.7 GHz gave zero errors
over a 2-hour replay test, at a cost of about 1% decode speed and 5% prefill speed.

### 4. A real agent server, not a demo loop

- OpenAI-compatible chat completions with SSE streaming and keep-alive, tool calls, separate
  `reasoning_content`, stop strings, cancel on disconnect, and `/health` with live cache
  statistics.
- **Prefix cache with checkpoints.** A follow-up turn only reads the new tokens.
- **Prefix sharing across conversations.** A new conversation whose system prompt and tools are
  already cached forks that cache in 20–70 ms. Time to first token for a 12 K-token shared prefix
  drops from 428 s to 1.6 s.
- **Shared prefill.** Agents submitted together with the same long prefix read it once (three
  agents with a 12 K block: all started at 427 s instead of 1,287 s).
- Memory-budgeted cache (about 38 KB per cached position per node) with LRU eviction,
  shortest-prefill-first scheduling and concurrent requests.
- Multi-hour soak tests with real agent clients: no crashes, flat memory.

---

## How it reaches these speeds

These are the changes that mattered, with the gain each one measured on the cluster:

| Change | Measured effect |
|---|---|
| Tensor-parallel layout above (heads + per-expert columns) | All 4 nodes' memory bandwidth on every token |
| **8-row interleaved NVFP4 repack**: 8 rows of 4-bit weights per NEON `sdot` pass | **2.1×** per thread on expert matmuls |
| **Split-K NEON attention** | Attention 42 → 8 ms per token |
| Tiled decode attention for long contexts | Decode after an 8.7 K prompt 7.3 → 8.3 tok/s |
| Threads sized to DRAM, not cores: 2 for decode, 3 for prefill (4 is slower on the Pi 5); idle workers park instead of spinning | Avoids bandwidth contention |
| NIC interrupt moderation off (`rx-usecs 0`), TCP autocorking off | **−18%** all-reduce time |
| Batched prefill with expert GEMM kernels, all-reduce overlapped with compute | Prefill ~15 → 25.8 tok/s |
| Lossless BF16 storage for F32 control tensors | Half the bytes, same values |
| **Speculative decoding** with the official DSpark drafter (a 3-layer block drafter proposing 8 tokens), itself sharded across the nodes | Greedy generation 8.4 → 10.5–13.0 tok/s |
| Draft-length policy from a measured verify-cost table, plus a copy extension that proposes spans from the context during edits | Server code edits 11.7–12.7 → 13.2–14.8 tok/s |
| Coupled sampling, so sampled requests can speculate too | Sampled edits 7.7 → 13.4–14.9 tok/s |
| NEON `tanhf`/`expf` identical to glibc | Prefill +2–4% |
| K/V widened once per 32-key block in prefill attention | Attention core −23%, prefill +5–8% |
| Fused norms, scales folded into the mixes, cooperative controller fill | Prefill +3–9% |

At the first working version (~7.9 tok/s plain decode), one token took ~130 ms: experts ~37 ms,
all-reduce ~25 ms, attention projections ~19 ms, loop controllers and mixing ~14 ms, output head
~10 ms. The decode all-reduce is now near the Gigabit wire floor and the expert kernels are
limited by the A76's instruction issue rate, so the remaining gains are a few percent each.

---

## Results

Measured on the cluster with the served build (DSpark speculative decoding on, context 16–32 K):

| Workload | Tokens/s |
|---|---|
| Code edits, greedy | 14.5–16.6 |
| Code edits, sampled (T = 0.7) | 14.1–15.8 |
| Free-form generation, sampled | 8.8–9.2 |
| Short coding question with reasoning, greedy (spot check) | 11.2 |
| Plain decoding, no speculation | ~8.5 |
| Decode after an 8.7 K-token prompt / after a 28 K-token prompt | 8.5 / 6.1 |
| Prompt reading (prefill) | 25–32 (an 8,677-token prompt in ~4.5 min) |
| Second conversation sharing a 12 K-token system prompt: time to first token | 1.6 s (was 428 s) |

Same model file (Inkling 2 Mini UD-Q4_K_XL) on other setups:

| Setup | Decode tok/s | Prefill tok/s |
|---|---|---|
| llama.cpp RPC, 2 × Pi 5 | 0.46 | — |
| llama.cpp, 1 × Pi 5 (Q3 file, 13.6 GB, memory-starved; the Q4 file does not fit) | 1.9 | — |
| llama.cpp, 6-core x86 mini PC (Ryzen 5 5500U, 62 GB RAM) | 6.5 | 14.7 |
| **Quill, 4 × Pi 5, plain** | **~8.5** | **25–32** |
| **Quill, 4 × Pi 5, speculative** | **9–17** | **25–32** |

---

## Compatibility

### Models

Quill runs one architecture today. The full lists, with the config values and split checks behind
them, are in **[docs/MODELS.md](docs/MODELS.md)** (checked against Hugging Face on 2026-12-13).

**Works today: Inkling 2 Mini** (Apache-2.0), in any GGUF whose tensors are F32, F16, BF16, Q8_0
or NVFP4:

- **Tested:** Unsloth's `UD-Q4_K_XL` (17.6 GB: native NVFP4 experts, Q8_0 elsewhere, 4.9 GB per
  node), with the DSpark drafter `dspark-Inkling-2-Mini-Q8_0_Old.gguf`.
- **Should load, not run-tested:** ggml-org's NVFP4 file (same layout), the Q8_0 files from
  ggml-org, bartowski and LM Studio (27.8 GB, ~7 GB per node, slower), Unsloth's `UD-Q8_K_XL`,
  **Inkling 2 Mini Base**, and Q8_0 fine-tunes of Inkling 2 Mini.
- **No:** Q4_0, K-quant and IQ files (unsupported tensor types), BF16 files (52 GB, over budget),
  Inkling 2 Small and first-generation Inkling (too big / a different architecture).

**Definitely workable with a model module** (standard MoE transformers that pass the 4-way split
and fit; each needs RoPE and its router, nothing exotic): Qwen3-30B-A3B and Qwen3-Coder-30B-A3B,
ERNIE-4.5-21B-A3B, SmallThinker-21BA3B, Arcee Trinity-Mini, Ling-lite-1.5, Ling-mini-2.0,
OLMoE-1B-7B, Granite Swash 3B-A600M.

**Probably workable** (one significant extra each): LFM2 / LFM2.5 MoE (short-conv blocks),
gpt-oss-20b (2 ranks or padded experts, MXFP4), Gemma 4 26B-A4B (2 ranks), Qwen3.5 / 3.6-35B-A3B
(linear-attention layers), Moonlight-16B-A3B, DeepSeek-V2-Lite, GLM-4.7-Flash and Gravity-30B-A5B
(MLA attention), Granite 4.0-H and Nemotron-3-Nano (Mamba2 layers), Phi-3.5-MoE and Mixtral-8x7B
(Q4_0 kernel; Mixtral is slow).

**Not a fit:** models over ~40 GB at 4-bit (Qwen3-Next-80B, GLM-4.5-Air, Llama 4 Scout, …),
architectures far from a transformer MoE (Qwen4-35B-A3B, Kimi-Linear), and dense models of 20 B and
up (they fit but would run at 3–4 tokens/s).

### Hardware and operating systems

| System | Status |
|---|---|
| **4 × Raspberry Pi 5 16 GB**, 64-bit Debian 13 / Raspberry Pi OS, wired Gigabit | **Tested**: the production setup |
| **Apple Silicon Mac** (macOS), 4 ranks as local processes, ~19 GB RAM | **Tested**: development and reference machine. Same tokens |
| Raspberry Pi 5 8 GB nodes | Probably, with a smaller cache budget (`--kv-budget-mb`); the shard is 4.9 GB. Untested |
| Other ARMv8.2-A Linux machines with `dotprod` + `fp16`: RK3588 boards (Orange Pi 5, Radxa Rock 5), NVIDIA Jetson Orin, Ampere Altra, AWS Graviton 2+ | Should work: same instruction set. Untested |
| Raspberry Pi 4, Pi 3 and other ARMv8.0 cores (Cortex-A72/A53) | **No.** The kernels need the ARMv8.2 `dotprod` and `fp16` instructions |
| x86-64 | **No.** The build is aarch64-only today: several kernels exist only in NEON form |
| Windows | Not supported |

- **Cluster size:** any rank count that divides the model's heads and expert columns at the
  quantization block size. For Inkling 2 Mini that is **1, 2 or 4** ranks.
- **Network:** plain TCP between nodes. Wired Gigabit is tested. All-reduce latency is on the
  critical path of every token, so Wi-Fi is not recommended.
- **Use matching nodes.** The slowest node sets the pace. Mixing operating systems (for example
  a Mac with Pis) is not recommended: the replicated math must produce identical bits on every
  node, and the glibc-exact vector math is only used on aarch64 Linux.

### Clients

The server speaks the OpenAI chat-completions protocol on rank 0.

| Client | Status |
|---|---|
| curl, OpenAI SDKs | **Tested** by `tools/api-smoke.py` (33 checks) and `tools/agent-soak.py` (multi-hour agent soaks) |
| Claude Code through an Anthropic-to-OpenAI proxy (LiteLLM) | **Tested** |
| Other OpenAI-compatible tools (Open WebUI, Continue, Aider, LangChain, LlamaIndex, …) | Compatible by protocol. Untested |

Inkling 2 Mini is a reasoning model: its thinking comes back in `reasoning_content`, so a very
small `max_tokens` can leave `content` empty.

---

## Quick start

You need a cluster of matching aarch64 nodes that can reach each other over TCP, and passwordless
SSH from rank 0 to the others (default key `~/.ssh/id_cluster`, override with `QUILL_SSH_KEY`).
The examples use four nodes named `pi0 pi1 pi2 pi3`; rank 0 is `pi0`, where you run every command.

**1. Build** (on rank 0; `cluster.sh` copies the binary to the other nodes):

```sh
RUSTFLAGS="-C target-cpu=cortex-a76" cargo build --release
```

**2. Get the model** and the speculative-decoding drafter (sizes and SHA-256 checksums are in
[docs/MODELS.md](docs/MODELS.md#files-to-download)):

```sh
hf download unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-Q4_K_XL.gguf \
    dspark-Inkling-2-Mini-Q8_0_Old.gguf --local-dir ~/models/inkling
```

Use the drafter with `_Old` in its name: the newer drafter layout at the root of that repository
is not supported yet.

**3. Cut the shards and send each node its own:**

```sh
mkdir -p ~/quill-shards
target/release/quill shard ~/models/inkling/Inkling-2-Mini-UD-Q4_K_XL.gguf \
    --ranks 4 --out ~/quill-shards 2>&1 | tee ~/quill-shards/shard.log &
tools/distribute.sh ~/quill-shards 4 pi1 pi2 pi3        # copies each shard as soon as it is cut
QUILL_DRAFT_GGUF=~/models/inkling/dspark-Inkling-2-Mini-Q8_0_Old.gguf \
tools/draft-shards.sh ~/quill-shards 4 pi1 pi2 pi3      # drafter shards
```

**4. Tune the network** (needs passwordless `sudo` for `ethtool`/`sysctl`; not persistent across
reboots):

```sh
tools/nettune.sh on "pi0 pi1 pi2 pi3"                   # QUILL_IFACE if not eth0
```

**5. Serve:**

```sh
QUILL_ARGS="--draft $HOME/quill-shards" \
tools/cluster.sh "pi0 pi1 pi2 pi3" --serve 8080 --ctx 32768 \
    --spec dspark --spec-tk 119.6,146.6,167.8,190.8,231.0
```

`--spec-tk` seeds the speculative-decoding policy with this cluster's measured verify costs
(ms for 1–5 draft tokens). The server refines them from live timings. Omit `--spec dspark` for
plain decoding.

**6. Use it:**

```sh
curl http://pi0:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "inkling-2-mini",
  "messages": [{"role": "user", "content": "Write a Python function is_prime(n)."}],
  "max_tokens": 1024
}'
```

**One machine, no cluster:** `quill sim <model.gguf> --ranks 4 --tokens 1,2,3 --gen 16` runs all
ranks in one process. That is how the correctness gate checks exactness on a single computer.

---

## Commands

```
quill info  <model.gguf|shard.qsh|draft.dqsh|DIR>        inspect a model or shard
quill shard <model.gguf> --ranks N --out DIR [--draft]   cut per-rank shards
quill node  --rank R --peers h0:p,h1:p,.. --model SHARD  run one rank (rank 0 adds --serve PORT)
quill sim   <model.gguf> --ranks N --tokens ..           all ranks in one process
quill tokenize <model.gguf> "text"                        token ids
quill render   <model.gguf> '<messages json>'             apply the chat template
quill mathcheck                                           vector math vs libm, all 2^32 inputs
quill memcheck | replaycheck                              node-local hardware checks
quill netbench --rank R --peers ..                        all-reduce latency and bit-exactness
quill bench ...                                           kernel micro-benchmarks
```

Run `quill` with no arguments for every flag. Server flags include `--kv-budget-mb` (cache
memory per node), `--prefix-share on|off`, `--share-wait N`, `--spec-max-seqs N` (speculate only
while at most N sequences decode), and `--tool-undeclared on|off` (pass calls to tools the client
did not declare as tool calls, or return them as text).

## Verifying correctness

```sh
QUILL_MODEL=~/models/inkling/Inkling-2-Mini-UD-Q4_K_XL.gguf tools/gate.sh --full
```

The gate builds, runs `cargo test --release`, checks the 16-token llama.cpp exact match, and
checks that batch 1 and batch 64 produce identical logits. `cargo test` alone runs without the
model. Tests that need the drafter GGUF skip themselves unless `QUILL_DRAFT_GGUF` points to it
(default `~/models/inkling/dspark-Inkling-2-Mini-Q8_0.gguf`).

## Limitations

- **One model today.** See [Models](#models) for what porting another one involves.
- **Long prompts take minutes.** At 25–32 tok/s, a cold 18 K-token agent system prompt takes
  about 10 minutes. After that it is cached and shared, and follow-up turns only read new tokens.
- **Rank 0 is a single point of failure.** Workers exit when rank 0 exits. Restarting is up to
  you (a watchdog that relaunches on a failed `/health` works well).
- **Overclocked boards can be marginal.** If long sampled runs differ from run to run, run
  `quill memcheck` / `quill replaycheck` on each node before blaming the software.
- About 2% of the model's own tool calls omit an argument (for example a file path). Agents
  recover on the next turn.

## Repository layout

```
src/            engine: GGUF loader, sharding, NEON kernels, attention, MoE, speculative
                decoding, mesh networking and all-reduce, OpenAI-compatible server
src/model/      Inkling 2 Mini graph, DSpark drafter, sessions and prefix cache, spec policy
tests/data/     chat template used by tests
tools/          cluster launch, shard distribution, network tuning, correctness gate,
                API and agent soak clients, profiling helpers
docs/MODELS.md  model compatibility in detail
```

## License

Apache License 2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE). Quill follows the llama.cpp
reference implementation and reproduces two glibc math functions (CORE-MATH `tanhf`, Arm
Optimized Routines `expf`); their MIT notices are in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). No model weights are included. Quill is an
independent project, not affiliated with Thinking Machines.
