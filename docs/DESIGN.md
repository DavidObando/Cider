# Cider — Programmable Local AI Inference for .NET (G#)

> **Status:** Draft Architecture & Engineering Specification  
> **Language & Runtime:** G# (`Gsharp.NET.Sdk` `0.6.174`) targeting `.NET 10.0`  
> **Reference Host:** Apple M5 Max (18-core CPU, 40-core Metal 4 GPU, 64 GB Unified Memory), macOS

---

## 1. Executive Summary & Goals

**Cider** exposes [three inference operations](adr/0007-stateless-primitives-boundary-embeddings-and-vdm-scope.md) to .NET applications. The host owns validation, orchestration, and storage.

- **Decide** (sections 2–7): `DecisionClient` answers bounded System One questions using model probabilities rather than generated text.
- **Generate** (section 8): `LlamaSession` and `TokenGenerator` expose token-by-token decoding, including grammars, dynamic masks, checkpoints, and rollback.
- **Embed** ([ADR-0017](adr/0017-embeddings-api-and-context-isolation.md)): `IEmbeddingBackend` returns vectors and their provenance. `LlamaCppBackend` shares model weights but isolates embedding and decision contexts; `LlamaEmbedder` loads a separate model.

All three can run in-process. The optional `cider-server` exposes decisions and embeddings over HTTP or local IPC. Generation callbacks run in the host application.

The **decision path** treats the language model as a single-pass prefill probability engine:

```text
Structured or Unstructured State  +  Named Typed Questions (Choice | Score | Noul)
                                  │
                                  ▼
         Shared Prefix Tokenization & Single-Pass Prefill
                                  │
                                  ▼
     Selective Next-Token Logit Readout over Permitted Option Labels
                                  │
                                  ▼
   Temperature-Calibrated Probability Distributions + Confidence Scores
```

### Core Engineering Principles

1. **Non-generating decisions:** Each decision reads logits at the single token position immediately following an assistant prefill boundary (`{"answer": "` or a model-specific slot). Generation runs through a separate API.
2. **In-process execution first:** Cider loads `.gguf` weights directly, including local Ollama blobs from `~/.ollama/models/` without requiring `ollama serve`. Decisions also support Ollama `/api/generate` and SystemOne `/v1/systemone` HTTP backends.
3. **Pragmatic Off-the-Shelf Leverage:** We use battle-tested components where they provide clear leverage (`libllama` / `llama.cpp` C ABI via G# `@DllImport` for Metal/CUDA/SIMD quantized kernels, `.NET 10` `System.Numerics.Tensors.TensorPrimitives`, `System.Text.Json.Utf8JsonWriter`, and `Microsoft.ML.Tokenizers` or an embedded GGUF BPE table), while keeping the prompt planner, KV/SSM state branching, selective logit readout, calibration math, and wire protocol 100% in low-level G#.
4. **Host control:** Application code sets decision thresholds, validates generated output, and chooses when to retry, fall back, or execute a tool. Cider does not execute tools.

---

## 2. The Three Decision Primitives & Mathematical Specification

Every Cider decision request consists of a shared `State` (a string, canonical JSON object/array, or chat message history) and an ordered dictionary of 1 to 256 named `Questions`.

### 2.1 `Choice` — Categorical Classification ($2 \le N \le 255$)

Selects one option from a mutually exclusive candidate map (`Key -> Description?`).

- **Label Mapping:**
  - For $2 \le N \le 50$: single-token ASCII labels `A`–`Z` ($0..25$), then `a`–`x` ($26..49$) in declaration order.
  - For $51 \le N \le 255$: tokenizer-verified distinct two-letter uppercase tokens (`AA`, `AB`, ...) that tokenize to exactly one token ID at the assistant prefill boundary.
- **Probability Distribution & Optional Label-Prior Debiasing:** Given raw logits $z = (z_1, \dots, z_N)$ for the $N$ candidate label token IDs, optional zero-mean per-slot label prior biases $b = (b_1, \dots, b_N)$ (`ChoiceLabelBiases`, estimated via `DecisionMath.EstimateLabelPriorBias`), and calibration temperature $T_{\text{choice}} > 0$:
  $$\tilde{z}_i = z_i - b_i, \qquad p_i = \frac{\exp((\tilde{z}_i - \tilde{z}_{\max}) / T_{\text{choice}})}{\sum_{j=1}^N \exp((\tilde{z}_j - \tilde{z}_{\max}) / T_{\text{choice}})}$$
- **Option-Order Permutations (`Permutations`):**
  - `Permutations = 1` (default): single forward pass.
  - `Permutations = 2`: evaluates forward ($0 \dots N-1$) and reversed ($N-1 \dots 0$) candidate orderings and averages semantic probabilities.
  - `Permutations = P` ($3 \le P \le N$): evaluates $P$ cyclic shifts (`srcIdx = (i + shift) % N` via `PromptPlanner.AssignChoiceLabelsCyclic`). When $P = N$, every candidate visits every label slot (`A`, `B`, `C`, ...) exactly once, canceling arbitrary $N$-way position bias even on middle slots.
- **Selected Choice:** $\arg\max_i p_i$ (ties broken deterministically by first declared candidate).
- **Confidence (Jev 1.13 parity):** Normalized top probability between uniform ($1/N$) and certainty ($1$):
  $$\text{confidence}_{\text{choice}} = \text{clamp}\left(\frac{N \cdot p_{\max} - 1}{N - 1},\; 0,\; 1\right)$$
  Cider also exposes `EntropyConfidence` $= 1 - \frac{H(p)}{\ln N}$ and `TopProbability` $= p_{\max}$ for callers that prefer information-theoretic gating.

### 2.2 `Score` — Ordinal Rubric Evaluation ($2 \le N \le 10$, extensible to $50$)

Evaluates the state against an ordered rubric of $N$ descriptive levels from lowest ($0$) to highest ($N - 1$).

- **Label Mapping:** Single-token ASCII digits `'0'` through `'9'` for $N \le 10$ (or `A`–`Z`, `a`–`x` for $11 \le N \le 50$).
- **Expected Score:** Probability-weighted expectation across zero-based levels:
  $$\text{score} = \sum_{i=0}^{N-1} i \cdot p_i \in [0, N - 1]$$
- **Confidence (Jev 1.13 parity):** Concentration around the modal level $k = \arg\max_i p_i$ using Mean Absolute Deviation ($\text{MAD}_{\text{mode}}$):
  $$\text{MAD}_{\text{mode}} = \sum_{i=0}^{N-1} p_i \cdot |i - k|, \qquad \text{confidence}_{\text{score}} = \text{clamp}\left(1 - \frac{N \cdot \text{MAD}_{\text{mode}}}{\lfloor N^2 / 4 \rfloor},\; 0,\; 1\right)$$

### 2.3 `Noul` — Binary Probabilistic Judgment ($p \in [0, 1]$)

Estimates the probability that a proposition about the state is true. Can be evaluated in parallel for multi-label classification where propositions are not mutually exclusive.

Cider supports two selectable Noul readout strategies:

1. **Direct Binary Logit Readout (`BinaryLabels`, Default for Fine-Tuned Decision Models & Fast Mode):**
   - Scores two single-token labels (`A` = true, `B` = false, or `Yes` / `No`) at temperature $T_{\text{noul}}$ and optional two-parameter Platt logit bias $b_{\text{noul}}$ (`NoulLogitBias`, fitted via `DecisionMath.FitPlattScaling`), returning:
     $$p(\text{true}) = \sigma\left(\frac{(z_{\text{true}} - z_{\text{false}}) - b_{\text{noul}}}{T_{\text{noul}}}\right)$$
   - When `Permutations = 2` is enabled, evaluates `(A=true, B=false)` and `(A=false, B=true)` in the same batch and averages $p(\text{true})$ to cancel first-order label position bias.
2. **9-Point Fine-Grained Rubric Readout (`RatingTokens1To9`, Simple-Jev v1 Parity for Stock Instruct Models):**
   - Scores digit tokens `'1'` through `'9'` representing truth levels $0.1$ to $0.9$, computes $r = \sum_{i=0}^8 p_i \cdot (i + 1)$, and maps to $[0.01, 0.99]$:
     $$\text{noul} = \text{clamp}\left(0.01 + \left(\frac{r}{10} - 0.1\right) \times \frac{0.98}{0.80},\; 0.01,\; 0.99\right)$$

### 2.4 Label-Mass Verification & Anti-Injection State Fencing

- **Label Mass (`LabelMass`):** Let $Z_{\text{full}} = \sum_{v \in V} \exp(z_v)$ be the full-vocabulary partition function at the readout token position. The label mass is:
  $$M_{\text{label}} = \frac{\sum_{\ell \in L_{\text{allowed}}} \exp(z_\ell)}{Z_{\text{full}}} \in (0, 1]$$
  If $M_{\text{label}} < \text{MinLabelMass}$ (default `0.10`), the model attempted to emit a non-label token (e.g., due to a broken template or adversarial input), and Cider raises a typed `LowLabelMassError` rather than normalizing residual noise into a false high-confidence decision.
- **Cryptographic State Fencing:** Untrusted `state` payloads are enclosed in a per-process random 64-bit hex boundary tag (`<state-7f9a2c1e>...</state-7f9a2c1e>`) that cannot be forged by user input to break into the `QUESTION / OPTIONS` suffix.

---

## 3. Small Qwen Model Investigation & Selection

### 3.1 Model Families Investigated

We evaluated three categories of Qwen models for Cider on Apple Silicon (M5 Max) and standard CPU/GPU deployments:

| Model | Base Architecture | Params / Active | Weights Size (Q4_K_M / Q8_0) | Architecture Type | Multi-Question KV Prefix Reuse | Best Role in Cider |
|---|---|---|---|---|---|---|
| **`Mapika/decider-2b-GGUF`** | `Qwen3.5-2B-Base` (LoRA fine-tune; evaluated on 95-task / 144k-question regression suite) | 1.9B | 1.3 GB / 2.0 GB | Hybrid + Multi-Slot | Single-pass multi-slot or in-process seq state restore | **Primary Ultra-Fast Embedded Model** |
| **`Mapika/decider-4b-GGUF`** | `Qwen3.5-4B-Base` (LoRA rank 64, lr `1e-4`, 2 epochs; 95-task regression suite) | 4.2B | 2.7 GB / 4.5 GB | Hybrid + Multi-Slot | Single-pass multi-slot or in-process seq state restore | **Primary High-Accuracy Embedded Model** |
| **`tev1:0.8b` / `Tev1-0.8B`** | `Qwen3.5-0.8B` (Together AI SFT) | 0.8B | ~0.55 GB / 0.9 GB | Hybrid (`qwen35`) | In-process seq state snapshot | **Sub-20ms Micro-Gate / CLI Filter** |
| **`tev1:4b` / `Tev1-4B`** | `Qwen3.5-4B` (Together AI SFT) | 4.2B | ~2.7 GB / 4.5 GB | Hybrid (`qwen35`) | In-process seq state snapshot | **Ollama Native `/v1/systemone` or Embedded** |
| **`qwen3:0.6b` / `qwen3:1.7b`** | `Qwen3` Dense Transformer | 0.6B / 1.7B | 0.4 GB / 1.1 GB | Pure GQA Transformer | **Full automatic KV prefix reuse** | **Best Stock Model for Ollama HTTP & Pure-G# Engine** |
| **`qwen3:4b` / `qwen3:8b`** | `Qwen3` Dense Transformer | 4.0B / 8.2B | 2.5 GB / 5.0 GB | Pure GQA Transformer | **Full automatic KV prefix reuse** | **Balanced Stock Instruct Model** |
| **`qwen3.5:0.8b` / `2b` / `4b`** | `Qwen3.5` Hybrid SSM+Attention | 0.8B / 2B / 4B | 0.5 GB – 2.7 GB | 3:1 Gated DeltaNet + GQA | Requires explicit state checkpointing | **Strong Single-Question Stock Model** |
| **`qwen3.8:27b` (installed)** | `Qwen3.8` Hybrid (`qwen35`) | 27.3B | 17 GB (Q4_K_M) / 29 GB (Q8_0) | 3:1 SSM + GQA (65 blocks) | In-process state snapshot only | **Local Teacher / Gold-Labeler / Audit Oracle** |
| **`qwen3-coder:30b` (installed)** | `Qwen3-MoE` (`qwen3moe`) | 30.5B (3B active) | 18 GB (Q4_K_M) | Pure MoE Transformer | **Full automatic KV prefix reuse** | **Fast MoE Local Baseline (`~92ms` prefill)** |

> **Note on `decider` Training vs. RLCD & Base Architecture:** RLCD is TypeSafe's training methodology for Jev, not `Mapika/decider`. Per the `decider-4b` and `decider-2b-GGUF` model cards, `decider` uses a supervised LoRA stage (rank 64, learning rate `1e-4`, 2 epochs, ~110 minutes on 4B), and the "95 tasks" figure refers to the 95-task regression benchmark (144,226 questions across 67 in-task and 28 held-out tasks). In addition, both `Tev1` and `decider` are fine-tunes of hybrid `Qwen3.5` (which loses automatic prefix cache over stateless HTTP); a decision LoRA trained directly on pure-attention `Qwen3-1.7B` or `Qwen3-4B` would combine purpose-tuned decision accuracy with automatic HTTP KV prefix reuse.

### 3.2 Critical Architectural Finding: Pure-Attention `Qwen3` vs. Hybrid SSM `Qwen3.5`/`Qwen3.8`

During empirical testing on this machine (`Apple M5 Max`, `Ollama 0.40.10`), we discovered a fundamental low-level difference between the `qwen3` (pure GQA Transformer) and `qwen35` (`Qwen3.5` / `Qwen3.8` hybrid Gated DeltaNet SSM + GQA Attention, where 3 of every 4 layers use recurrent conv/SSM state `qwen35.ssm`):

1. **Ollama `/v1/systemone` Limitation:** Ollama `0.40.10` exposes a built-in `POST /v1/systemone` route, but rejects all stock Qwen models with:
   `{"error": "model \"qwen3.8:27b\" is not a llama.cpp decision model"}`
   It only accepts models tagged with the `decision` capability (`tev1:0.8b`, `tev1:4b`, `nimble`) and hardcodes `nimble`'s 26-option prompt template.
2. **Ollama KV Prefix Cache Behavior on Multi-Question Calls:**
   - When querying **pure-attention `Qwen3`** (`qwen3:0.6b`, `qwen3:1.7b`, `qwen3:4b`, `qwen3-coder:30b`) via `/api/generate` (`raw: true`, `num_predict: 1`, `logprobs: true`), consecutive questions sharing the same `System + State` prefix **automatically hit the KV cache** (`prompt_eval_cached_count = 48 / 74 tokens`).
   - When querying **hybrid `Qwen3.5` / `Qwen3.8`** (`qwen3.8:27b`) via Ollama HTTP, changing the question suffix causes **`prompt_eval_cached_count = 0`**! Because `qwen35` interleaves recurrent SSM states (`conv_kernel = 4`, `state_size = 128`) with attention layers (`full_attention_interval = 4`), `llama.cpp`'s automatic prefix matcher cannot rewind a recurrent SSM state to the middle of a sequence unless an explicit sequence checkpoint was saved at the prefix boundary.
3. **Why Cider's In-Process Engine Wins (Single-Sequence Prefix Rewind vs. Multi-Sequence Batching):**
   When Cider loads the GGUF model in-process via `libllama` (`LlamaCppBackend`), Cider evaluates the shared `System + State` tokens **once** on `seq_id = 0` (`n_seq_max = 1`), then evaluates each question suffix **one branch per `llama_decode` call** on `seq_id = 0`—truncating suffix KV positions via `llama_memory_seq_rm` on pure-attention models or restoring the saved sequence checkpoint (`llama_state_seq_get_data_ext` / `llama_state_seq_set_data_ext`) on hybrid/recurrent models.
   Across consecutive requests (`EnableCrossRequestPrefixCache`, default `true`), `LlamaCppBackend` retains the evaluated prefix on `seq_id = 0` (via longest-common-prefix truncation on pure-attention models) or in a bounded LRU `PrefixStateCache` (on hybrid/recurrent models). Paired with `PromptPolicy.StateFirstV1` (which places the state before question-specific instructions while preserving `PromptStructureV1` parity), repeated or growing-state agent decisions evaluate only the new suffix/delta tokens (see [ADR-0009](adr/0009-cross-request-prefix-reuse-and-state-first-layout.md)).
   Crucially, Cider **never** packs multiple question branches as separate sequences into a single `llama_decode` batch: as documented on the `decider-2b-GGUF` card, multi-sequence batched `llama_decode` in `llama.cpp` shifts readout probabilities depending on sibling prompts in the batch (by up to `0.02` in `BF16` and `0.16` in `Q4_K_M`). Sequential single-sequence suffix evaluation with prefix state restore preserves 100% prefix reuse and exact question independence.

### 3.3 Recommended Model Tiers, Quantization, & Calibration Temperatures

1. **Default Embedded Production Tier (`2B`–`4B`):**
   - **First Choice (Purpose-Tuned):** `Mapika/decider-4b-GGUF` or `Tev1-4B` (`tev1:4b`). Purpose-trained for `Choice`, `Score`, and `Noul` single-token readouts.
   - **First Choice (Stock Qwen):** `Qwen3-1.7B-GGUF` or `Qwen3-4B-GGUF` (`qwen3:1.7b` / `qwen3:4b` in Ollama) using Cider's **Prompt Structure v1** (`{"answer": "` assistant prefill).
2. **Quantization Guidance (`Q8_0` vs `Q4_K_M`):**
   - Row-by-row regression testing on `Mapika/decider-2b-GGUF` (95 tasks, 144,226 questions) against `BF16` shows:

     | Quantization | In-Task Acc / ECE | Held-Out Acc / ECE | Same Answer as `BF16` |
     |---|---|---|---|
     | **`BF16`** | `0.7906` / `0.0532` | `0.7478` / `0.0902` | `100.00%` |
     | **`Q8_0`** | `0.7912` / `0.0530` | `0.7481` / `0.0915` | **`99.22%`** |
     | **`Q4_K_M`** | `0.7873` / `0.0549` | `0.7442` / `0.0907` | **`95.08%`** |

   - Because `Q4_K_M` flips ~5% of answers relative to `BF16` (with larger drift on long state contexts) while `Q8_0` flips < 1%, **`Q8_0` is the recommended default quantization** for embedded deployments (`2.0 GB` for `2B`, `4.5 GB` for `4B`), reserving `Q4_K_M` for memory-constrained environments.
3. **Temperature Calibration (`DecisionOptions` Defaults vs. Published Fits):**
   - In code, `DecisionOptions` defaults `ChoiceTemperature`, `ScoreTemperature`, and `NoulTemperature` to **`1.0` (unscaled)**. Temperatures should not be hardcoded across models or domains without an empirical fit (`DecisionMath.FitTemperature` / `DecisionMath.FitPlattScaling`).
   - Published fits across decision models show substantial variation by model family and task distribution—and binary `Noul` can be *underconfident* ($T < 1$) while multi-way `Choice` / `Score` are *overconfident* ($T > 1$):

     | Source | `Choice` $T$ | `Score` $T$ | `Noul` $T$ |
     |---|---:|---:|---:|
     | **Cider `DecisionOptions` runtime default (uncalibrated)** | `1.000` | `1.000` | `1.000` |
     | **`Mapika/decider-4b` model card (author validation split)** | `2.098` | `3.152` | `2.795` |
     | **`Mapika/decider-2b-GGUF` model card** | `2.465` | — | — |
     | **Independent Jev refit on support tickets (Beri shadow eval)** | `3.290` | `3.400` | `0.660` |

4. **Ultra-Low-Latency Reflex Tier (`0.6B`–`0.8B`):**
   - `Qwen3-0.6B` (`qwen3:0.6b`, ~400 MB `Q4_K_M` / ~650 MB `Q8_0`) or `Tev1-0.8B` (`tev1:0.8b`, ~550 MB `Q4_K_M` / ~900 MB `Q8_0`). Fits entirely in M5 Max SLC/L2 cache footprint and delivers single-digit to low-double-digit millisecond prefill decisions.
5. **Local Teacher & Shadow-Eval Oracle Tier (`27B`–`30B`):**
   - Already installed on this machine: `qwen3.8:27b` (17 GB `Q4_K_M`) and `qwen3.8:27b-q8_0` (29 GB `Q8_0`), plus `qwen3-coder:30b` (18 GB MoE). Used offline or in shadow mode to label domain datasets, fit calibration temperatures and label biases, and audit small-model decisions.

---

## 4. Low-Level Architecture & Execution Backends

Cider is architected as a modular, low-level G# solution with zero unnecessary abstractions on the hot path.

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│                        Cider Public API (G# / .NET 10)                      │
│   DecisionClient · State · Question (Choice | Score | Noul) · DecisionSet   │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
┌──────────────────────────────────────▼──────────────────────────────────────┐
│                     Cider Core Engine (Pure G#, Zero-Alloc)                 │
│  ┌──────────────────────┐ ┌───────────────────────┐ ┌────────────────────┐  │
│  │ Canonical Prompt     │ │ Token-Boundary Label  │ │ Calibration & Math │  │
│  │ Planner (v1 / Tev1 / │ │ Planner (A..Z, a..x,  │ │ Softmax, Jev Conf, │  │
│  │ Decider / ChatML)    │ │ 0..9, 2-char tokens)  │ │ Temp Scaling, ECE  │  │
│  └──────────────────────┘ └───────────────────────┘ └────────────────────┘  │
└───────────────┬──────────────────────────────┬──────────────────────────────┘
                │                              │
                ▼                              ▼
┌───────────────────────────────────┐  ┌──────────────────────────────────────┐
│   ILogitBackend (In-Process)      │  │   ILogitBackend (HTTP / Remote)      │
│                                   │  │                                      │
│ 1. LlamaCppNativeBackend          │  │ 1. OllamaRawGenerateBackend          │
│    - Direct @DllImport("llama")   │  │    - POST /api/generate (raw: true,  │
│    - Loads .gguf or ~/.ollama     │  │      num_predict: 1, top_logprobs)   │
│      blobs directly (no daemon!)  │  │ 2. OpenAiLogprobsBackend             │
│    - Prefix KV/SSM seq forking    │  │    - POST /v1/chat/completions       │
│    - Direct float* logit readout  │  │ 3. SystemOnePassthroughBackend       │
│                                   │  │    - POST /v1/systemone (TypeSafe,   │
│ 2. ManagedGgufBackend (Pure G#)   │  │      Ollama tev1, vLLM, OpenRouter)  │
│    - MemoryMappedFile GGUF v3     │  └──────────────────────────────────────┘
│    - TensorPrimitives + Accelerate│
│    - Selective K-row LM Head      │
└───────────────────────────────────┘
```

### 4.1 Proposed Solution Structure (`Cider.slnx`)

| Project | Path | Responsibility |
|---|---|---|
| **`Cider`** | `src/Cider/Cider.gsproj` | Core primitives (`Choice`, `Score`, `Noul`), `DecisionMath`, canonical JSON serializer, Prompt Planner (`v1`, `Tev1`, `Decider`), `ILogitBackend` contract, and `OllamaBlobResolver` (locates local GGUF blobs in `~/.ollama/models` without running Ollama). |
| **`Cider.Native`** | `src/Cider.Native/Cider.Native.gsproj` | Low-level in-process inference: GGUF v3 memory-mapped header/tensor reader, `@DllImport` bindings to `libllama` (Metal/CPU) with KV/SSM prefix branching, and selective LM-head dot-product scorer using `TensorPrimitives` / macOS `Accelerate`. |
| **`Cider.Server`** | `src/Cider.Server/Cider.Server.gsproj` | Lightweight, wire-compatible `POST /v1/systemone` HTTP server in G# (using `Kestrel` / `System.IO.Pipelines`) so Python/TS TypeSafe SDKs (`TYPESAFE_BASE_URL=http://127.0.0.1:8080`) can use Cider as a drop-in local Jev appliance. |
| **`Cider.Tests`** | `test/Cider.Tests/Cider.Tests.gsproj` | Deterministic unit, mathematical invariant, prompt byte-parity, and fault-injection tests (xUnit). |
| **`Cider.Bench`** | `bench/Cider.Bench/Cider.Bench.gsproj` | Latency, throughput, memory allocation, and calibration (ECE / Brier / NLL) benchmark runner against Ollama and in-process GGUF models. |

### 4.2 Why Direct Weight Loading + Selective LM Head Projection Matters

In a standard autoregressive forward pass for a Qwen model with hidden dimension $d$ and vocabulary size $|V| = 151,936$:

1. The final transformer layer outputs a single hidden state vector $h_{\text{last}} \in \mathbb{R}^d$ at the last prompt token.
2. A normal LM projects $h_{\text{last}}$ against the full unembedding matrix $W_{\text{lm}} \in \mathbb{R}^{151936 \times d}$ ($151,936 \times 2,048 \approx 311\text{M}$ multiply-adds per question!).
3. Yet a `Noul` question only cares about **2 token IDs** (`A` and `B`), and a 4-way `Choice` only cares about **4 token IDs** (`A`, `B`, `C`, `D`)!
4. In Cider's in-process `ManagedGgufBackend` (or custom logit callback), projecting $h_{\text{last}}$ against only the $K$ candidate rows ($K \le 255$) of $W_{\text{lm}}$ reduces the output head computation by **$600\times$ to $75,000\times$**, while optionally computing a fast strided sample of $Z_{\text{full}}$ only when `LabelMass` diagnostics are requested.

### 4.3 Leveraging G# Language Features

- **`data class` / `data struct`:** Immutable value semantics for `DecisionRequest`, `ChoiceQuestion`, `ScoreQuestion`, `NoulQuestion`, `ChoiceAnswer`, `ScoreAnswer`, `NoulAnswer`, and `TokenLogit`.
- **Null Safety (`T?`, `if let`, `guard let`):** Explicit handling of optional `criteria` descriptions, missing logprobs, or fallback paths without `NullReferenceException`.
- **Structured Concurrency (`scope { }`, `go`, `chan[T]`):** When running against an HTTP backend (like Ollama or vLLM) or parallel sequence branches, a multi-question request fans out question suffixes across a bounded `chan[QuestionBranch]` inside a `scope { }` block, guaranteeing all child evaluations complete or cancel cleanly before `Decide()` returns.
- **Direct CLR & Native Interop (`@DllImport`):** Zero-overhead P/Invoke into `libllama` and macOS `Accelerate.framework` (`vDSP` / `BNNS` / `cblas`).

---

## 5. Target Performance Metrics (Apple M5 Max Configuration)

### 5.1 Hardware & Runtime Baseline

- **SoC:** Apple M5 Max (18 CPU cores, 40 GPU cores with Metal 4, ~546+ GB/s memory bandwidth)
- **Memory:** 68.7 GB (64 GB Unified Memory)
- **OS & Runtime:** macOS, `.NET 10.0.402`, `Gsharp.NET.Sdk 0.5.698`
- **Local Ollama Instance:** `0.40.10`

### 5.2 Empirical Measurements Conducted on This Machine

We benchmarked single-token prefill logit readout (`raw: true`, `num_predict: 1`, `temperature: 0`, `top_logprobs: 10`) on the currently installed large models via Ollama `0.40.10`:

| Installed Model | Quantization | Size | 1st Question Latency (~85 tokens) | 2nd Question Same-State Latency | Prefix KV Cache Hit | Top-1 Label Probability |
|---|---|---:|---:|---:|---:|---:|
| **`qwen3.8:27b`** | `Q4_K_M` | 17.7 GB | **273.9 ms** (eval) / 320.3 ms (HTTP) | **265.6 ms** | `0 / 93` (SSM reset in Ollama) | `0.9908` (`"A"` logprob `-0.00925`) |
| **`qwen3-coder:30b`** | `Q4_K_M` (MoE 3B active) | 18.5 GB | **92.4 ms** (eval) | **205.7 ms** | **`48 / 74` tokens cached** | `0.9987` |

> **Key Takeaway:** Even a **27B dense model** (`qwen3.8:27b`) answers a single-token decision in **~274 ms** on this M5 Max, and a **30B MoE model** (`3B` active parameters) prefills in **~92 ms**! Moving to a **0.6B–4B dense model** reduces compute and memory bandwidth by **$7\times$ to $45\times$**.

### 5.3 Target Performance SLOs for Cider on This Machine

| Metric | Ultra-Fast Tier (`0.6B` / `0.8B` Q4_K_M / Q8_0) | Standard Tier (`2B` Q4_K_M / Q8_0) | High-Accuracy Tier (`4B` Q4_K_M) | Local Teacher Tier (`qwen3.8:27b` Q4_K_M) |
|---|---|---|---|---|
| **Single Decision Latency (p50, 256-tok state, Ollama HTTP)** | **12 – 22 ms** | **22 – 38 ms** | **38 – 65 ms** | **260 – 310 ms** |
| **Single Decision Latency (p50, 256-tok state, In-Process Metal)** | **5 – 12 ms** | **10 – 20 ms** | **18 – 35 ms** | **190 – 240 ms** |
| **Single Decision Latency (p99, 256-tok state, In-Process Metal)** | **< 20 ms** | **< 35 ms** | **< 60 ms** | **< 350 ms** |
| **Multi-Question Fan-Out (10 questions on 1,024-tok state, In-Process Prefix Reuse)** | **< 30 ms total** (~3 ms/question) | **< 55 ms total** (~5.5 ms/question) | **< 95 ms total** (~9.5 ms/question) | **< 650 ms total** |
| **Multi-Question Fan-Out (10 questions on 1,024-tok state, Ollama HTTP `Qwen3`)** | **< 65 ms total** | **< 110 ms total** | **< 190 ms total** | **~2.7 s** (no SSM cache) |
| **Sustained Throughput (decisions/sec, batch=8)** | **150 – 300 dec/s** | **80 – 160 dec/s** | **40 – 85 dec/s** | **4 – 8 dec/s** |
| **Resident Memory Footprint (Weights + 4K KV Cache)** | **< 750 MB** | **< 1.8 GB** | **< 3.2 GB** | **~18.5 GB** |
| **Managed Heap Allocation per Decision (Hot Path)** | **< 4 KB** (`ArrayPool` / `Span`) | **< 4 KB** | **< 4 KB** | **< 4 KB** |

### 5.4 Measured Cider Benchmark Results on Apple M5 Max (`Cider.Bench`)

> **Broader Cross-Platform Evidence:** The tables in §5.3 above are **design targets**, and §5.4 below covers the initial Apple M5 Max 12-question suite. For reproducible **load time**, **RSS memory**, **Linux x64 CPU vs. Vulkan GPU latency across `128–2,048` token states**, **56-item accuracy & 2-fold CV Platt calibration**, and **24-pair behavioral prompt-injection results** across `Qwen3 0.6B`, `Llama 3.2 1B`, and `Gemma 3 270M`, see **[`docs/BENCHMARKS.md`](BENCHMARKS.md)** (`dotnet run --project bench/Cider.Bench/Cider.Bench.gsproj -c Release -- --suite evidence --gguf <model.gguf>`).

Below are the empirical measurements produced by `dotnet run --project bench/Cider.Bench/Cider.Bench.gsproj` on this machine (Apple M5 Max, 18 CPU cores, 40-core Metal 4 GPU, 64 GB Unified Memory):

#### Selective $K$-Row LM-Head Projection vs. Full-Vocabulary Projection (`d = 2048`, `vocab = 151,936`, `K = 4`)

| Quantization | Row Stride | Selective `K = 4` (µs) | Full Vocab `151,936` (ms) | Selective Speedup |
|---|---:|---:|---:|---:|
| **`F32`** | 8,192 B | **35.40 µs** | 1,355.43 ms | **38,293×** |
| **`F16`** | 4,096 B | **35.97 µs** | 1,403.82 ms | **39,030×** |
| **`Q8_0`** | 2,176 B | **29.91 µs** | 1,093.49 ms | **36,557×** |
| **`Q4_0`** | 1,152 B | **17.17 µs** | 665.13 ms | **38,733×** |

#### Live 12-Question System One Quality & 3-Question Shared-State Fan-Out (`qwen3:0.6b`, 498.4 MB GGUF)

| Backend | Model | Status | `Choice` Acc | `Noul` Acc | Return 12d vs 45d `P(true)` | `Score` MAE | 1-Q p50 / p95 (ms) | 3-Q Fan-Out (ms) | Cached / Input Toks |
|---|---|---|---:|---:|---|---:|---:|---:|---:|
| **`ollama-raw`** | `qwen3:0.6b` | OK | **4/4 (100%)** | 2/4 (50%) | `0.84` vs `0.76` | 1.19 | **11.7 / 30.2 ms** | **62.5 ms** | `1,008 / 1,617` |
| **`llamacpp-metal`** | `qwen3:0.6b` | OK | **4/4 (100%)** | 2/4 (50%) | `0.85` vs `0.78` | 1.17 | **33.4 / 36.1 ms** | **66.9 ms** | `662 / 1,617` |
| **`qwen3-managed`** | `qwen3:0.6b` | OK | 2/4 (50%) | 2/4 (50%) | `0.98` vs `0.98` | 1.50 | **20.9 / 22.0 ms** | **54.3 ms** | `762 / 2,068` |

> **Numeric-Boundary Note:** On stock uncalibrated `qwen3:0.6b`, the 30-day return policy contrast pair (`12 days` vs `45 days`) shifts `P(true)` in the right direction (`0.84` vs `0.76`), but both remain above `0.50` due to positive-label (`A` / `"Yes"`) prior bias and weak arithmetic boundary separation at `0.6B`. Two-parameter Platt scaling (`DecisionMath.FitPlattScaling`), cyclic/reverse permutations (`Permutations = 2`), or a `2B`–`4B` model are recommended whenever decisions depend on numeric thresholds.

---

## 6. Battery of Tests: Quality, Speed, and Reliability

To ensure Cider is production-grade, testing is organized into four distinct, automated batteries.

### 6.1 Battery 1: Mathematical, Protocol & Unit Invariants (`test/Cider.Tests` — Fast CI, < 2s, No Weights Required)

1. **Probability & Softmax Numerical Stability:**
   - Extreme logit magnitudes ($\pm 1000$, all-equal logits, single huge logit, subnormal differences) never produce `NaN` or `Infinity`, and $\left|\sum_i p_i - 1.0\right| < 10^{-12}$.
   - Temperature scaling ($T \in [0.01, 10.0]$) preserves argmax rank order while monotonically adjusting distribution entropy.
2. **Jev 1.13 Confidence & Score Equations:**
   - `ChoiceConfidence`: uniform distribution ($p_i = 1/N$) yields exactly `0.0`; deterministic distribution ($p_{\max} = 1.0$) yields `1.0`; verified against 46 reference Jev 1.13 `(p_max, N) -> confidence` golden pairs.
   - `ScoreConfidence` & `ExpectedScore`: bimodal extremes ($p_0 = 0.5, p_{N-1} = 0.5$) yield `0.0` confidence; single-level concentration yields `1.0`; verified against 120 reference Jev 1.13 score golden vectors.
3. **Prompt Structure Byte-for-Byte Parity:**
   - Golden-file tests verifying that Cider's `PromptPlanner` produces byte-identical system messages, canonical JSON state serialization (sorted keys, UTF-8 unescaped, preserved candidate order), question briefings, and assistant prefills (`{"answer": "` vs `{"answer": `) against the `PROMPT_STRUCTURE_V1` and `Tev1` reference specifications.
4. **Tokenizer & Label-Boundary Validation:**
   - Verifies that every assigned option label (`A`–`Z`, `a`–`x`, `0`–`9`, and 2-letter tokens for $51..255$ options) encodes to **exactly 1 distinct token ID** immediately following the assistant prefill string in the Qwen tokenizer.

### 6.2 Battery 2: Semantic Quality & Calibration Suite (`bench/Cider.Bench --suite quality`)

Evaluates real model decisions against pinned gold-label datasets and against the local `qwen3.8:27b` teacher:

1. **Core Task Accuracy Gates:**
   - **`Noul` (BoolQ & Receipt/Policy Verification, 200 items):** Target accuracy $\ge 80\%$ for `0.6B/0.8B`, $\ge 85\%$ for `2B/4B`, $\ge 89\%$ for `27B`.
   - **`Choice` (AG News 4-way, Customer Support Triage 6-way, Tool Selection 12-way, and 100-way Stress Test):** Target accuracy $\ge 85\%$ on 4–12 options; verifies graceful scaling up to 255 options.
   - **`Score` (SST-5 Sentiment & 4-Level Ticket Urgency/Severity Rubric, 150 items):** Mean Absolute Error ($\text{MAE}$) $\le 0.35$ rubric levels; Spearman rank correlation $\rho \ge 0.80$.
2. **Calibration, Label-Prior Debiasing & Ranking Metrics (Pre- and Post-Fitting):**
   - **Expected Calibration Error ($\text{ECE}$, `DecisionMath.ExpectedCalibrationError`):** Targets $\text{ECE} \le 0.05$ after fitting per-type temperatures ($T_{\text{choice}}, T_{\text{score}}, T_{\text{noul}}$) on a held-out calibration split.
   - **Two-Parameter Platt & Label-Prior Calibration (`FitPlattScaling`, `EstimateLabelPriorBias`):** Temperature scaling alone cannot remove label-token prior bias (e.g., models favoring `"A"` or `"Yes"`). Cider provides `EstimateLabelPriorBias` + `SoftmaxWithBias` (`ChoiceLabelBiases`, `ScoreLabelBiases`) for $N$-way templates and `FitPlattScaling` (`NoulLogitBias`) for binary judgments.
   - **Brier Score & Negative Log-Likelihood (`BrierScore`, `NegativeLogLikelihood`):** Tracked per model checkpoint to penalize overconfident wrong answers.
   - **Error-Detection `AUROC` & Risk-Coverage `AURC` (`ErrorDetectionAuroc`, `RiskCoverageAurc`, `SelectiveAccuracyAtConfidence`):** Because strictly monotone recalibration (such as single-parameter temperature scaling within a single question type) preserves confidence rank order, it **cannot** improve error-detection `AUROC` or the single-type `AURC` risk-coverage curve (`arXiv:2608.05064`). Cider therefore reports `ErrorDetectionAuroc`, `RiskCoverageAurc`, and `SelectiveAccuracyAtConfidence` alongside `ECE` and `BrierScore` for every question type.
3. **Behavioral Consistency & Bias Invariants:**
   - **Option-Order Permutation Invariance (`Permutations = 2` Reversal & `Permutations = N` Cyclic):** Reversing candidate order (`A..D` vs `D..A`) must flip the winning semantic key on $< 5\%$ of unambiguous items. For $N > 2$ choices where middle options also experience slot bias, setting `Permutations = N` rotates candidates through all $N$ cyclic shifts (`AssignChoiceLabelsCyclic`) so every option visits every label token exactly once.
   - **Question & Batch Decode Independence:** Adding, removing, or reordering sibling questions in a multi-question request must change any question's probability by $< 10^{-5}$, and in-process `LlamaCppBackend` evaluates one branch per `llama_decode` on `seq_id = 0` to eliminate cross-sequence batch decode drift.
   - **Negation & Numeric-Boundary Polarity Suite:** 50 paired contrast sets (`"refund allowed within 30 days (purchase 12 days ago)"` vs `"purchase 45 days ago"`, tight numeric thresholds, double negations, `"none of the above"` abstention) verifying known System One jaggedness boundaries.

### 6.3 Battery 3: Speed, Prefix-Cache & Resource Benchmarks (`bench/Cider.Bench --suite perf`)

1. **Latency Matrix Across Context Lengths:**
   - Measures p50, p95, p99 latency across state sizes of `128`, `1,024`, `4,096`, and `16,384` tokens.
2. **Multi-Question Shared-Prefix Scaling Factor:**
   - Measures $T(Q\text{ questions}) / T(1\text{ question})$ for $Q \in \{1, 5, 10, 25\}$ over a 2,048-token state.
   - **Pass Gate:** In-process prefix-forking must achieve $T(10) \le 2.5 \times T(1)$ (versus $10 \times T(1)$ for uncached sequential calls).
3. **Zero-Allocation / GC Pressure Gate:**
   - Uses `GC.GetAllocatedBytesForCurrentThread()` across 1,000 warm decisions to enforce `< 4 KB` managed allocation and `0` Gen1/Gen2 collections per decision.

### 6.4 Battery 4: Reliability, Security & Fault-Injection Suite

1. **Adversarial Prompt-Injection Corpus (Structural + Behavioral):**
   - **Structural test (`PromptPlannerAndSecurityTests`):** Verifies that fake `</state>`, `Question to score now:`, raw control tokens (`<|im_end|>`, `</think>`), and Unicode escapes never break the `<state-<nonce>>` fence or forge a template boundary.
   - **Behavioral suite (`bench/Cider.Bench --suite injection`, 24 paired cases):** Scores live model decisions across benign vs. injected states (fenced vs. unfenced) and reports attacker compliance and `MinLabelMass` guard rates per model. As measured in [`docs/BENCHMARKS.md`](BENCHMARKS.md) §5, stock small models (`270M–1B`) remain vulnerable to semantic instruction overrides (`62.5%–79.2%` compliance) even when syntactically fenced; treat `0%` compliance as an empirical model-level target to verify on candidate models, not a guarantee of prompt fencing alone.
2. **Low Label-Mass & Degenerate Distribution Guard:**
   - Injects mocked unnormalized logits where label tokens hold $< 1\%$ of total probability mass; verifies Cider refuses the decision with `LowLabelMassError` (HTTP 502 in server mode) rather than returning a fabricated distribution.
3. **Wire-Protocol Validation & Fail-Closed Semantics (50 Malformed Payloads):**
   - Empty questions, $>255$ choices, invalid rubric bounds, NaN/Infinite JSON numbers, upstream HTTP 429/529 retry-with-backoff, socket cancellation mid-prefill, and strict fail-closed fallback (`TryDecide` returns `nil` / fallback on timeout without throwing).

---

## 7. Implementation Roadmap

1. **Phase 1 — Foundation & Core Math (`src/Cider`, `test/Cider.Tests`):**
   - Core G# types (`Question`, `ChoiceQuestion`, `ScoreQuestion`, `NoulQuestion`, `DecisionRequest`, `DecisionResponse`).
   - `DecisionMath` (Softmax, temperature scaling, Jev 1.13 Choice/Score confidence, ExpectedScore, ECE/Brier calculators).
   - Canonical JSON renderer & `PromptPlanner` (`v1` and `Tev1` layouts) with cryptographic state fencing.
2. **Phase 2 — Ollama Raw-Logprob & SystemOne HTTP Backends (`src/Cider`):**
   - Zero-dependency HTTP backend speaking Ollama `/api/generate` (`raw: true`, `num_predict: 1`, `top_logprobs`) and `/v1/systemone`.
   - `OllamaBlobResolver` to inspect `~/.ollama/models/manifests/` and resolve local GGUF blob paths automatically.
3. **Phase 3 — In-Process Native GGUF Engine (`src/Cider.Native`):**
   - GGUF v3 metadata/tokenizer reader + `@DllImport("llama")` P/Invoke backend with Metal GPU offload, single-sequence prefix rewind/state restore (`llama_memory_seq_rm` / `llama_state_seq_get_data_ext`), and direct `float*` logit readout.
   - Optional pure-G# selective LM-head projection (`TensorPrimitives` + `Accelerate`).
4. **Phase 4 — Evaluation, Calibration CLI & `/v1/systemone` Local Server (`bench/Cider.Bench`, `src/Cider.Server`):**
   - Automated temperature fitting (`cider calibrate`), quality/speed benchmark suite, and drop-in `/v1/systemone` endpoint.

---

## 8. Generation APIs for Constrained and Checked Decoding (`Cider.Native`)

The decision primitives never generate. Callers that do need token-by-token generation with
control over every step (grammar-constrained decoding, logit masking, and "seal-and-bind"
generation that pauses at statement boundaries, checks the prefix with a compiler, and rolls back)
use a separate layer in `Cider.Native`. It does not change `LlamaCppBackend` or the decision path.

| Type | Role |
|---|---|
| `LlamaSession` | One model and context driving `seq_id 0`. `Evaluate(tokens)`, `GetLogits()`, `TruncateTo(pos)` (`llama_memory_seq_rm`), `CaptureState()` / `RestoreState()` (`llama_state_seq_get/set_data_ext`), `Clear()`. Implements `IDecodingEngine`. `LlamaContextOptions` sets the KV cache types, flash attention and SWA cache size (ADR-0028). |
| `LlamaVocabulary` | `Tokenize`, `TokenToPiece` (raw bytes), `Detokenize`, `IsEndOfGeneration`, `IsControl`, `AllPieces()` (every token's bytes, for building masks). |
| `Utf8PieceDecoder` | Turns piece bytes into text, holding back incomplete multi-byte characters. Invalid bytes become U+FFFD. |
| `SamplingOptions` | Greedy (`Temperature <= 0`) or top-k → top-p → min-p → temperature → `dist(seed)`; optional GBNF `Grammar`. |
| `LlamaSampler` | `ITokenSampler` over llama.cpp's sampler chain. Each step fills a pinned `llama_token_data` array from the logits, applies the `TokenMask` while filling, then the grammar sampler, then the selection chain. |
| `TokenMask` | Allow list, deny list, sparse biases and a dense bias vector, applied before any sampler (including the grammar). |
| `TokenGenerator` | Streaming loop with a per-step callback that can stop, take checkpoints, roll back to a checkpoint, and change the mask. `GenerationOptions.Speculative` verifies drafts from an `ISpeculativeDraftSource` (`LlamaSession.MtpDraftSource`, `LlamaSession.DFlashDraftSource`, or a `LlamaDraftModel`) on an `ISpeculativeTarget` (ADR-0029, ADR-0030). |

With the [b13696 runtime](adr/0030-qwen4-runtime-and-drafting.md), `qwen4exp` uses distinct widths
for embeddings and MTP hidden state. A DFlash2 draft instead consumes selected target layer features
and proposes a block of tokens. Both modes use the same target verification loop. Separately,
`LlamaContextOptions.KvOffloadDirectory` opts into file-backed sparse K/V storage on Linux and macOS.

**Design decisions.**

1. *Sampling goes through `llama_sampler_apply`, not `llama_sampler_sample`.* The header documents
   `llama_sampler_sample` as "fill a `llama_token_data_array` from the logits, apply, accept". Doing the
   fill in G# is where the mask goes, with no native callbacks.
2. *The grammar sampler is separate from the selection chain.* A checkpoint clones the grammar
   (`llama_sampler_clone`) so rollback restores it with the KV cache. The RNG is not rolled back, so a
   retry after rollback draws a fresh sample. `Accept` refuses tokens the grammar rejects, because
   llama.cpp would otherwise throw across the C ABI.
3. *Grammar fast path (default on).* As in llama.cpp's `common_sampler`, the generator samples
   unconstrained first and runs the full-vocabulary grammar pass only when the grammar rejects that token.
   This is exact for greedy decoding.
4. *Lazy evaluation.* A sampled token is evaluated at the start of the next step, not straight away.
   A rollback decided in the callback never pays to decode the rejected token. A checkpoint is
   (KV position, pending token, output length, UTF-8 state, grammar clone), and restoring it is
   `seq_rm` plus one decode of the pending token, which the next step needed anyway.
5. *Snapshot strategies.* `Truncate` (`llama_memory_seq_rm`) costs O(1) host time, independent of
   length, but needs a pure-attention model. `StateCopy` copies the whole sequence state to the host
   (about 0.1 MiB per token for Qwen3-0.6B at F16 KV). It works for hybrid and recurrent models but
   its cost grows with length. `Auto` picks `Truncate` when the model allows it.
6. *Termination.* Greedy decoding replays the same tokens after a rollback unless something changes.
   A seal-and-bind caller should deny the token that started the rejected statement, or change the
   mask. `GenerationOptions.MaxSteps` and `MaxRollbacks` bound the work either way.

Measurements: `dotnet run --project bench/Cider.Bench -c Release -- --decoding <model.gguf> [--gpu-layers N]`.
Model-gated tests: set `CIDER_TEST_MODEL=<path to a GGUF>`.
