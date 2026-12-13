# Model compatibility

Quill runs one model architecture today: **Inkling 2 Mini** (GGUF architecture `inkling2_loop`,
and the older `inkling2` layout). This page lists the files that work now, and the other
open-weight MoE models that fit the engine's tensor-parallel design, sorted by how much work a
port would take.

The model data below was read from each model's Hugging Face `config.json`, model card and API
metadata on **2026-12-13**. GGUF tensor types were read from the file headers themselves, not
inferred from file names.

## What a model needs

1. **It must split evenly across the ranks.** Every rank holds 1/N of each layer, so with N
   ranks: query heads, KV heads, each expert's FFN width, any dense FFN width and the (padded)
   vocabulary must all divide by N, and each rank's query heads must be whole GQA groups. Each
   rank's slice of an FFN or attention output must also be a whole number of quantization blocks:
   32 values for Q8_0, Q4_0 and MXFP4, 64 for NVFP4, 256 for K-quants.
2. **Its weights must be in a format Quill reads:** F32, F16, BF16, Q8_0 or NVFP4. Q4_0 and
   MXFP4 would be small additions; K-quants (Q4_K, Q6_K, …) and IQ formats would be larger ones.
3. **It must fit:** about **40 GB of weights across 4 × 16 GB nodes** (≈10 GB per node, leaving
   room for the OS and the KV cache), or about 20 GB on 2 nodes.
4. **For speed, few active parameters.** Decode is bound by memory bandwidth, so tokens/s scales
   with the bytes each token reads. Mixture-of-experts models with about 3 B active parameters run
   in the same range as Inkling 2 Mini. Dense models of 20 B and up read every weight for every
   token and would manage only 3–4 tokens/s on four Pis.

Two failures have cheap fixes that are not implemented yet: an FFN width that is not
block-aligned per rank can be zero-padded (exact for gated FFNs when the padded down-projection
rows are zero), and a model with fewer KV heads than ranks can replicate its KV heads (they are
small).

## Works today: the Inkling 2 Mini family

All Apache-2.0. 26.07 B parameters (GGUF tensor sum), ~3.4 B active per pass, 24 layers with 12
looped 3×, hidden size 2304, 24 query / 8 KV heads, 128 experts × 1152, top-8, vocabulary
201,024. It splits across **1, 2 or 4** ranks.

| File | Tensor types | Size | Status |
|---|---|---|---|
| `unsloth/Inkling-2-Mini-GGUF`: UD-Q4_K_XL | F32, BF16, Q8_0, NVFP4 (no K-quants despite the name) | 17.6 GB | **Tested**: the served configuration, 4.9 GB per node. The current upload passes the llama.cpp exactness check |
| `ggml-org/Inkling-2-Mini-GGUF`: NVFP4 | F32, Q8_0, NVFP4 | 17.6 GB | Same layout as above. Should load; not run-tested |
| `ggml-org`, `bartowski`, `lmstudio-community`: Q8_0 | F32, Q8_0 | 27.8 GB | Supported formats, ~7 GB per node. Not run-tested; slower (about twice the expert bytes per token) |
| `unsloth`: UD-Q8_K_XL | F32, BF16, NVFP4 | 22.9 GB | Supported formats. Not run-tested |
| BF16 files | F32, BF16 | 52.2 GB | Formats supported, but over the 4 × 16 GB budget |
| Q4_0, Q4_K_M, IQ4_NL, IQ4_XS and similar | K-quant / IQ / Q4_0 tensors | — | **No**: unsupported tensor types |
| **Inkling 2 Mini Base** (released 2026-12-11), Q8_0 | F32, Q8_0 | 27.8 GB | Same 704 tensors. Should load; not run-tested |
| Fine-tunes in Q8_0: Inkling-2-Mini-Uncensored (AtomicChat), Unbound v2.1 (nokeepai), abliterated (huihui-ai), 3D-Coder (ccore) | F32, Q8_0 | 27.8 GB | Same architecture and formats. Should load; not run-tested |
| TML-d24-varloop-research (Thinking Machines) | F32, Q8_0 / BF16 | 27.8 GB | Loads, but its `loop.varying` setting is not read: Quill runs a fixed 3 loop passes. Unverified |

Not compatible despite the name: **Inkling 2 Small** (594 B / 17 B active, far too big) and the
first-generation **Inkling** models (a different architecture).

Speculative decoding uses the DSpark drafter GGUF for Inkling 2 Mini (architecture `dflash`, Q8_0,
~400 MB). Without it, Quill decodes plainly at ~8.5 tokens/s.

### Files to download

| File (in `unsloth/Inkling-2-Mini-GGUF`) | Bytes | SHA-256 |
|---|---|---|
| `Inkling-2-Mini-UD-Q4_K_XL.gguf` | 17,629,760,736 | `e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3` |
| `dspark-Inkling-2-Mini-Q8_0_Old.gguf` (drafter) | 402,278,560 | `2ec78510da837e8fc3be54a14757a0c5fbd2d8d9e85a0d92853fafdf674f3773` |

Use the drafter file with **`_Old`** in its name (also stored as
`Old_Support/dspark-Inkling-2-Mini-Q8_0.gguf_file`). The file at the repository root,
`dspark-Inkling-2-Mini-Q8_0.gguf` (503,889,952 bytes), is a newer layout with extra Markov-context
tensors that Quill does not read yet.

Other files that should load (not run-tested):

| File (in `ggml-org/Inkling-2-Mini-GGUF`) | Bytes | SHA-256 |
|---|---|---|
| `Inkling-2-Mini-NVFP4.gguf` | 17,627,963,488 | `d4fcaf47c7f3efbbe057bcf2e516076b7a517017308284b2032c92851edfbd37` |
| `Inkling-2-Mini-Q8_0.gguf` | 27,820,099,264 | `d57542f8aea5d7639beba5fc4ae7f584754916f63ac5d5a69328c27f652f45da` |

All three model files above use the current `inkling2_loop` GGUF layout. Quill also reads the
earlier `inkling2` layout, and `quill info <old.gguf> --map <new.gguf>` proves the two hold the
same weights.

## Definitely workable: needs only a model module

Standard MoE transformers. None of these runs today. Each needs a model module: RoPE positions, a
softmax or sigmoid top-k router, and in some cases shared experts. Everything else (sharding,
kernels, networking, speculative-decoding framework, server) is reused. All of them pass the
4-rank and 2-rank split checks and fit at Q8_0 or Q4_0.

| Model | Total / active | Layers, hidden, heads/KV | Experts (× FFN, top-k) | Q8_0 / Q4_0 | Extra beyond RoPE + router | License |
|---|---|---|---|---|---|---|
| Qwen3-30B-A3B-Instruct-2507, Qwen3-Coder-30B-A3B | 30.5 B / 3.3 B | 48, 2048, 32/4 | 128 × 768, top-8 | 32.3 / 17.1 GB | — | Apache-2.0 |
| ERNIE-4.5-21B-A3B | 21 B / 3 B | 28, 2560, 20/4 | 64 × 1536, top-6, 2 shared | 23.2 / 12.3 GB | one dense layer | Apache-2.0 |
| SmallThinker-21BA3B | 21 B / 3 B | 52, 2560, 28/4 | 64 × 768, top-6 | 22.3 / 11.8 GB | sliding window, ReGLU, some layers without position encoding | Apache-2.0 |
| Trinity-Mini (Arcee) | 26 B / 3 B | 32, 2048, 32/4 | 128 × 1024, top-8, 1 shared | 27.7 / 14.6 GB | sliding window, sigmoid router | OpenMDW-1.1 |
| Ling-lite-1.5 | 16.8 B / 2.75 B | 28, 2048, 16/4 | 64 × 1408, top-6, 2 shared | 17.8 / 9.4 GB | — | MIT |
| Ling-mini-2.0 | 16.3 B / 1.4 B | 20, 2048, 16/4 | 256 × 512, top-8, 1 shared | 17.2 / 9.1 GB | half-width RoPE, grouped sigmoid router, QK-norm | MIT |
| OLMoE-1B-7B-0125 | 6.9 B / ~1.3 B | 16, 2048, 16/16 | 64 × 1024, top-8 | 7.3 / 3.9 GB | 4 K context | Apache-2.0 |
| granite-swash-3b-a600m (preview) | 3.0 B / 0.6 B | 28, 1280, 20/4 | 48 × 512, top-4, shared | 3.2 / 1.7 GB | base model only | Apache-2.0 |

## Probably workable: one significant extra

| Model | Total / active | Q8_0 / Q4_0 | What else it needs | License |
|---|---|---|---|---|
| LFM2-8B-A1B, LFM2.5-8B-A1B (Liquid AI) | 8.3 B / 1.5 B | 8.8 / 4.7 GB | LFM2's gated short-convolution block (splits by channel). The smallest extra on this list | LFM Open License 1.0 |
| LFM2.5-24B-A2B | 24 B / 2 B | 25.4 / 13.4 GB | same | LFM Open License 1.0 |
| gpt-oss-20b | 20.9 B / 3.6 B | 22.2 / 11.7 GB | 2 ranks, or experts zero-padded for 4 (2880 / 4 is not block-aligned); YaRN RoPE; MXFP4 experts (new kernel or re-quantize); clamped SwiGLU with biases. It already uses sliding windows and attention sinks, which Quill has | Apache-2.0 |
| Gemma 4 26B-A4B | 25.2 B / 3.8 B | 26.7 / 14.1 GB | 2 ranks (2 global KV heads, unaligned widths); parallel dense + MoE MLP; K = V on global layers; GELU | Apache-2.0 |
| Qwen3.5-35B-A3B, Qwen3.6-35B-A3B | 35 B / 3 B | 37.1 / 19.6 GB | Gated DeltaNet linear-attention layers, plus 2 ranks or KV-head replication | Apache-2.0 |
| Moonlight-16B-A3B, DeepSeek-V2-Lite | 16 B / 2.4–3 B | ~17 / ~9 GB | MLA (latent attention); DeepSeek-V2-Lite also needs its first dense layer padded | MIT / DeepSeek |
| GLM-4.7-Flash | 31.2 B / ~3 B | 33.1 / 17.5 GB | MLA | MIT |
| Gravity-30B-A5B-Preview | 29.6 B / 5.3 B | 31.3 / 16.6 GB | MLA | Apache-2.0 |
| granite-4.0-h-tiny / -h-small | 7 B / 1 B; 32 B / 9 B | 7.4 / 3.9; 34.1 / 18.0 GB | Mamba2 layers (no RoPE needed); h-small is slow at 9 B active | Apache-2.0 |
| Nemotron-3-Nano-30B-A3B | 30 B / 3.5 B | 33.5 / 17.7 GB | Mamba2, plus 2 ranks | NVIDIA Open Model |
| Phi-3.5-MoE | 41.9 B / 6.6 B | 44.4 / 23.4 GB | Q4_0 kernel (Q8_0 is over budget) | MIT |
| Mixtral-8x7B | 46.7 B / 12.9 B | 49.5 / 26.2 GB | Q4_0 kernel; slow at ~13 B active | Apache-2.0 |

## Not a fit

- **Too different:** Qwen4-35B-A3B (linear attention, a sparse-attention indexer, a 20 B n-gram
  embedding table, 56.8 B in total), GigaChat4-37B-A4B, Kimi-Linear-48B-A3B.
- **Too big for 4 × 16 GB even at 4-bit:** Qwen3-Next-80B-A3B, Hunyuan-A13B, GLM-4.5-Air,
  Llama 4 Scout, Mistral Small 4, Ling-3.2-air, and larger.
- **Dense models of 20 B and up:** they fit, but every token reads every weight.

## What porting a model involves

Reused as is: the GGUF reader and sharding tool, the NEON kernels for the supported formats, the
mesh network and deterministic all-reduce, the thread pool, sessions and the prefix cache, the
speculative-decoding framework and policy, and the OpenAI-compatible server (chat templates are
read from the model file).

Written per model: the config reader, the layer graph (attention variant, position encoding,
router, activation, norms), the tokenizer's pre-split rule and the tool-call format. The model is
checked against llama.cpp the same way Inkling 2 Mini was: token-exact on short prompts, and
matching perplexity. A drafter is model-specific too; without one, a new model runs with plain
decoding until one is trained or an n-gram drafter is used (`--spec ngram`).

For scale: the Inkling 2 Mini port reached token-exact output in about a day; the speed work
took the following week, and most of it carries over.
