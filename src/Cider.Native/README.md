# Cider.Native

**Run local models in your .NET process to make decisions, generate text, and compute embeddings.**

`Cider.Native` loads GGUF files or existing Ollama model blobs through `llama.cpp`. Use `LlamaCppBackend` for decisions and embeddings, `LlamaSession` for step-by-step generation, or `LlamaEmbedder` for a dedicated embedding model. No inference server is required.

## Installation

Install the [runtime package for your platform](https://github.com/DavidObando/Cider/tree/main/src/Cider.Native.Runtime) at the same version as `Cider.Native`. For example, on Linux x64 (glibc):

```sh
dotnet add package Cider.Native
dotnet add package Cider.Native.Runtime.linux-x64
```

## Quick Start (G#)

Run each example independently with a local `qwen3:0.6b` model (`ollama pull qwen3:0.6b`), or replace the tag with the path to a compatible GGUF file. See the [C# examples](https://github.com/DavidObando/Cider#quick-start) in the project README.

### Decide

```gsharp
package Demo

import Cider
import Cider.Native
import System

using let backend = LlamaCppBackend("qwen3:0.6b")
let client = DecisionClient(backend, "qwen3:0.6b")
let answer = client.DecideChoice(
    "Please refund the duplicate charge on invoice #912.",
    "Which team should handle this ticket?",
    ChoiceOption("billing", "Invoices, duplicate charges, and refunds"),
    ChoiceOption("technical", "API errors and outages")
)
Console.WriteLine("${answer.SelectedChoice} (confidence: ${answer.Confidence:F2})")
```

### Generate

```gsharp
package Demo

import Cider.Native
import System

using let session = LlamaSession("qwen3:0.6b")
let grammar = `root ::= "invoice=" [0-9]+ "\n"`
using let sampler = session.CreateSampler(SamplingOptions.Greedy().WithGrammar(grammar))
let prompt = session.Tokenize("Extract the invoice number: I was charged twice for invoice #912.\n")
let result = TokenGenerator(session, sampler).Run(prompt, GenerationOptions(){MaxTokens = 32})
Console.WriteLine("${result.Reason}: ${result.Text}")
```

### Embed

```gsharp
package Demo

import Cider
import Cider.Native
import System

using let embedder = LlamaEmbedder("qwen3:0.6b")
let batch = embedder.Embed([]string{"I was charged twice.", "How to dispute a duplicate charge"})
let vectors = batch.Embeddings
Console.WriteLine(EmbeddingMath.CosineSimilarity(vectors[0], vectors[1]))
```

## Key Components

- **`LlamaCppBackend`**: Direct `@DllImport("llama")` P/Invoke backend with GPU offload (Metal on Apple silicon, Vulkan on Linux and Windows x64, CUDA when you supply it; see [GPU backends](#gpu-backends)) and CPU execution. Loads GGUF weights **once** and supports a configurable pool of `N` independent single-sequence `llama_context` slots (`maxConcurrency`, default `1`) with prefix-affinity checkout, explicit per-context thread control (`threads` / `threadsBatch`, matching llama.cpp `n_threads` / `n_threads_batch`, with automatic pool-budgeted defaults when `0`), and effective native thread reporting via `Threads`, `ThreadsBatch`, `Placement.Describe()`, and `DescribeDiagnostics()`. Implements `IModelIdentityProvider` (`GetModelHash` / `GetModelHashAsync`) reusing its bound-handle SHA-256 `BoundModelFiles` / `BoundFileHasher` identity (including multi-shard split GGUFs, without allocating the embedding context) so `CalibrationWorkflow` and `DecisionClient.LoadCalibration` verify exact loaded weights fail-closed (ADR-0018). Automatically detects the model family's `PromptLayout` (`chatml`, `llama3`, `gemma`, `phi3`, `mistral`, or `llama_chat_apply_template` probe) from GGUF `tokenizer.chat_template` / `general.architecture` (`DetectedPromptLayout`), prevents duplicate BOS tokens on BOS-prefixed layouts, validates all candidate labels as single distinct tokens at the readout prefill boundary before decode (`InvalidLabelTokenException`), evaluates the shared `System + State` prefix once on `seq_id = 0`, reuses/branches prefix KV and recurrent SSM states both within and across consecutive requests (`llama_memory_seq_rm` LCP truncation for pure-attention models and bounded LRU `PrefixStateCache` snapshots via `llama_state_seq_get/set_data_ext` for hybrid/recurrent models), implements `ITokenCountingBackend` (`ContextWindowTokens` + exact `llama_tokenize` counting) with pre-decode `StateTooLargeException` guards, implements `IEmbeddingBackend` (`Embed` / `EmbedAsync`) via a **dedicated lazily allocated `llama_context`** sharing the loaded model weights so embedding passes never disturb decision KV/SSM prefix caches (ADR-0007 / ADR-0017), and wires per-slot native `abort_callback` flags with cancellable semaphore queuing so cancelling or timing out one decision or embedding call aborts cleanly without disturbing concurrent siblings.
- **`LlamaEmbedder`**: Standalone `IEmbeddingBackend` & `ITokenCountingBackend` for dedicated contrastive/encoder embedding GGUFs (e.g., `Qwen3-Embedding-0.6B`, `EmbeddingGemma-2`, BERT/Nomic) or causal GGUFs, supporting `Auto` (model-native pooling or `Mean` fallback), `Mean`, `Last`, and `Cls` pooling, encoder-only (`llama_encode`) and decoder (`llama_decode`) models, L2 normalization, SHA-256 `ModelHash` provenance, `LlamaDeviceOptions`, `ExplicitConfiguration`, `ICiderLogger`, and native abort cancellation. Every result reports ordered per-row original/effective token counts (`RowTokens`). Setting `EmbeddingOptions.MaxSequencesPerBatch` above `1` evaluates several independent rows in one native call (`SupportsMultiSequenceEvaluation`), with a per-row fallback for recurrent and hybrid models or backends that reject it (ADR-0019). Encoder-decoder models are not supported for embeddings.

- **`SelectiveLmHead`**: Projects the final normalized hidden state $h_{\text{last}} \in \mathbb{R}^d$ **only** against the $K \le 255$ permitted option token rows (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_K`, `Q6_K`) rather than all `151,936` vocabulary rows (~`38,000×` output-head speedup).
- **`GgufFile` & `GgufTokenizer`**: Zero-dependency memory-mapped GGUF v2/v3 parser (with `GetChatTemplate()` / `DetectPromptLayout()`) and byte-level BPE tokenizer with multi-family special-token support (`chatml`, `llama3`, `gemma`, `phi3`, `mistral`) and readout-boundary single-token label validation.
- **`Qwen3ManagedBackend`**: Pure managed G# GGUF execution backend powered by `SelectiveLmHead`.
- **`LlamaSession` / `LlamaSampler` / `TokenGenerator`**: Stream tokens with UTF-8-safe text deltas, optional GBNF grammars, dynamic token masks, checkpoints, rollback, and [speculative decoding](#speculative-decoding).

### Independent packed-token capacity

For EmbeddingGemma-2 (`general.architecture = gemma-embedding2`), use the new constructor overload:

```gsharp
using let embedder = LlamaEmbedder(
    "/absolute/path/model.gguf",
    LlamaEmbeddingCapacityOptions(){TotalTokens = 8192U},
    nCtx: 2048U,
    device: LlamaDeviceOptions.ExplicitCpu()
)
let result = embedder.Embed(texts, EmbeddingOptions(){MaxSequencesPerBatch = 8})
```

`nCtx` remains the **per-input** limit; `TotalTokens` allocates independent aggregate native context,
batch and microbatch storage. Eight 900-token rows can fit one 8192-token evaluation instead of four
2048-token evaluations, without changing original/effective token counts or truncating at 8192.
`TotalTokens = 0` (default) preserves the old allocation; packing still defaults to one sequence.
Nonzero capacity must be between resolved `nCtx` and `MaxTotalTokens` (16384); invalid values throw
before loading native code. The existing constructor's binary signature remains available.

Expanded capacity is deliberately limited to the audited `gemma-embedding2` graph with absent/`none`
RoPE scaling. Unknown architectures, scaling modes, recurrent/hybrid models or missing capability
queries retain legacy allocation (`unsupported-model`). This does not resize decision contexts or
change calibration/model loading settings. Failed expanded allocations retry legacy capacity
(`allocation-fallback`); if legacy allocation also fails, construction/evaluation throws. Native
process-level OOM cannot be recovered by managed fallback. Larger allocations increase KV and graph
memory (attention scratch can grow quadratically); the token cap is not a byte-memory guarantee.

`embedder.Capacity` and `result.Capacity` report requested input/total tokens, effective per-input
ceiling, actual native context/batch/microbatch sizes, packed-token budget, sequence capacity,
packing availability, model architecture and expansion status. The result snapshot describes that
request; the embedder snapshot may change after a pooling switch, sequence-capacity growth or fallback.
Before lazy allocation its status starts with `not-allocated:`. Native padding can exceed requested
allocation; planning always uses actual native limits and the per-input ceiling separately.
For compatibility, zero-capacity legacy construction retains its existing native-rounded per-input
window; nonzero capacity explicitly bounds the per-input ceiling by requested `nCtx`.
Bind the **result capacity**, `Provenance`, request options, Cider package version and runtime/device
identity in a reader identity; do not use aggregate context as per-input context or presume the
bundled llama.cpp version identifies a user-supplied native library. Other backends can report nil capacity.

Noncausal rows and packed groups always fit a single microbatch, with independent sequence IDs and
positions starting at zero; they are never split across bidirectional-attention graphs. Backend
rejection disables multi-sequence evaluation and retains exact row accounting. Throughput depends
on tokens per row, actual budget, model, kernels and hardware: fewer native calls is not a universal
speedup guarantee. The model-gated `LlamaEmbedder_ExpandedCapacity_LongRowsScaleAtFixedInputLimit`
test uses `CIDER_TEST_EMBEDDING_MODEL` and optionally `CIDER_TEST_EMBEDDING_DEVICE` (default `cpu`,
e.g. `Vulkan1`), checks long-row scaling and parity and prints warmed interleaved measurements.

## Generation checkpoints

During `Run`, use `step.Generator.Checkpoint()` to mark an accepted prefix. If your validator rejects
a continuation, change `step.Generator.Mask` and return `StepAction.RollbackTo(checkpoint)`.
With greedy sampling, retrying without changing the mask will repeat the same choice.
See the [checked generation example](https://github.com/DavidObando/Cider#controlled-generation).

`LlamaSession.CaptureState()` still creates a full, independent sequence snapshot.
`CaptureState(SequenceStatePart.PartialOnly)` saves recurrent and sliding-window state without
copying ordinary attention KV. A partial snapshot can only be restored to the same session while
its captured prefix remains intact; clearing, branching before that prefix, or restoring a full
snapshot invalidates it. `TokenGenerator` uses partial state automatically for hybrid/recurrent
sessions with `StateCopy` or `Auto`.

On models with sliding-window attention (`LlamaSession.HasSlidingWindowAttention`), `CaptureState`
also writes the sliding-window part back into the live sequence (`NormalizeOnCapture`, on by
default). libllama restores sliding-window cells in a different cache layout than the live one, and
GPU and CPU attention kernels are not invariant to that layout. With normalization, decoding after a
restore repeats decoding after the capture exactly. A capture then changes the session's last-bit
numerics, so a replica that must match a rewinding session should capture at the same positions
(ADR-0027). After a capture or a restore, the sliding-window cache holds only that point's window,
so `TruncateTo` refuses (returns `false`) to truncate further back; restore an earlier state
instead.

To run the model-gated generation tests, set `CIDER_TEST_MODEL` to a Qwen3 GGUF and
`CIDER_TEST_HYBRID_MODEL` to a Qwen3.5 GGUF before running `dotnet test`.

Dispose a checkpoint as soon as it is no longer needed: this releases its copied state, sets
`StateBytes` to zero, and makes further rollback to it invalid. Remaining checkpoints are disposed
at the end of `Run`.

### Speculative decoding

`TokenGenerator` can verify draft tokens with the target model (ADR-0029). The session must be prepared
for drafts when it is created, and the run names the draft source:

```gsharp
// Models with an MTP head (Qwen3.5, Qwen3.6 and others): the model drafts for itself.
using let session = LlamaSession(path, nGpuLayers: -1, context: LlamaContextOptions.Mtp(3))
let opts = GenerationOptions()
opts.Speculative = SpeculativeOptions(session.MtpDraftSource!!, 3)
let result = TokenGenerator(session, sampler).Run(prompt, opts, onStep)
Console.WriteLine("drafted ${result.DraftedTokens}, accepted ${result.AcceptedDraftTokens} in ${result.DraftRounds} rounds")

// Or a smaller model with the same vocabulary (pure attention, so it can mirror the sequence).
let ctx = LlamaContextOptions()
ctx.MaxDraftTokens = 4
using let target = LlamaSession(path, nGpuLayers: -1, context: ctx)
using let small = LlamaSession(draftPath, nGpuLayers: -1)
let draftModel = LlamaDraftModel(small)
// Tokens the target evaluated before Run (here none: Run evaluates the prompt).
draftModel.Prefix = []int32{}
opts.Speculative = SpeculativeOptions(draftModel, 4)
```

- Each step evaluates the pending token and up to `MaxDraftTokens` drafts in one batch, then samples from
  the logits after each, in order, through the run's sampler, grammar and `Mask`. Every sampled token goes
  to the callback as usual. A draft token is kept while it equals the sampled token; the rest of the
  draft is dropped (`TrimVerified`). The tokens generated are the ones the target alone would sample, with
  any sampler, except that libllama's batched and single-token logits differ: by up to 0.22 on the GPU,
  and by about 1.0 with Q4_K_M weights on the CPU. A greedy run can therefore part from a run without
  drafts where two tokens are close (margins of 0.01-0.3 were seen), as llama-server's does.
- `LlamaContextOptions.MaxDraftTokens` (at most 16) makes a hybrid or recurrent model keep that many
  recurrent-state snapshots (`n_rs_seq`), so a rejected draft rolls back without a state copy.
  `MtpDraft` also loads the MTP layers (`load_mtp`) and creates the head's own context; creating the
  session fails on a model without an MTP head. The head drafts greedily, on the backend when it can
  (`llama_set_sampler`), so a draft step reads back one token. `LlamaMtpDraftSource.MinProbability` (0 by
  default, as in llama-server) ends a draft at a less likely token. `LlamaSession.MaxDraftTokens` reports
  the draft length the context can verify.
- A draft model sees the tokens `Run` evaluates. If the prompt was evaluated before `Run`, set
  `LlamaDraftModel.Prefix` to it.
- Checkpoints, rollbacks, `Stop` and the end of the run first drop the unverified rest of a draft, so
  `Checkpoint()` and the session's position look as they would without drafts. A full `CaptureState()`
  also carries the MTP head's cache, and a partial one its input, so drafting goes on after a restore. A
  full state captured without MTP turns MTP drafting off until `Clear()`.
- `GenerationResult.DraftRounds`, `DraftedTokens`, `AcceptedDraftTokens`, `DraftAcceptance` and `DraftMs`
  report the drafting. `dotnet run --project bench/Cider.Bench -c Release -- --speculative <model.gguf>
  [--draft-max 4] [--draft-model <gguf>] --gpu-layers -1` compares decode rates with and without drafts.
- Drafting pays off when drafts are accepted often and the target is large. On a 0.8B model at 25%
  acceptance it is slower than plain decoding, in llama-server as well.

### Qwen4 DFlash2 and sparse KV offload

For a `qwen4exp` target, pass an **absolute path** to a matching DFlash2 selector GGUF.
This is a separate draft model trained on intermediate target features, not an MTP sidecar.
Use the first shard of a split target. An Ollama tag stored as individual tensors rather than
a GGUF model blob cannot be loaded this way.

```csharp
using System;
using Cider.Native;

var context = new LlamaContextOptions {
    MaxDraftTokens = 7,
    DFlashModelPath = "/models/dflash-Qwen4-35B-A3B-Q8_0.gguf"
};
using var session = new LlamaSession("/models/Qwen4-35B-A3B.gguf", context: context);
using var sampler = session.CreateSampler(SamplingOptions.Greedy());
var options = new GenerationOptions {
    MaxTokens = 128,
    Speculative = new SpeculativeOptions(session.DFlashDraftSource!, 7)
};
var prompt = session.Tokenize("Complete this function:\ndef square(x):\n    return");
var result = new TokenGenerator(session, sampler).Run(prompt, options);
Console.WriteLine($"{result.Text}\nDraft acceptance: {result.DraftAcceptance:P1}");
```

The draft proposes at most `block_size - 1` tokens per round. The target verifies each proposal
with the run's sampler, grammar, masks and callbacks. Specify **either** `DFlashModelPath` **or**
`MtpDraft`, never both. Using a draft incurs extra work even during prefill; measure the trade-off
on your workload. A full snapshot restored in a different session restores the target only;
DFlash2 waits for `Clear()` before resuming there.

For larger contexts on Linux and macOS, set `context.KvOffloadDirectory` to an existing absolute
directory **before** constructing the session. This experimental option maps the sparse layers'
K/V cache to a temporary file. It trades memory pressure for potentially slower reads; it does
not enlarge `nCtx`. Incompatible models fail during context creation. It is off by default,
applies to the target and an attached MTP head, and does not apply to a separate DFlash2 draft.
See the [Qwen4 benchmark](https://github.com/DavidObando/Cider/blob/main/docs/BENCHMARKS.md)
to compare greedy, MTP, DFlash2, and offloaded sessions.

## GPU backends

`Cider.Native.Runtime.<rid>` bundles llama.cpp `b13696` (post-v1.2.0). Use matching native libraries:
the stable v1.2.0 build does not have this context ABI. llama.cpp loads each
backend module it finds next to `libllama` at startup and skips any whose driver is missing, so one package
runs on the CPU everywhere and on the GPU where it can:

| RID | Bundled backends |
| --- | --- |
| `linux-x64`, `win-x64` | CPU (runtime-selected AVX/AVX2/AVX-512 variants), Vulkan (NVIDIA, AMD and Intel GPUs; needs the GPU driver's Vulkan loader, `libvulkan.so.1` / `vulkan-1.dll`) |
| `linux-musl-x64`, `linux-musl-arm64` | CPU (runtime-selected ISA variants, built from pinned `b13696` source with `GGML_OPENMP=OFF`; runs on stock `mcr.microsoft.com/dotnet/runtime:10.0-alpine` with zero extra `apk` packages) |
| `osx-arm64` | CPU, Metal, BLAS (Accelerate) |
| `linux-arm64`, `win-arm64` | CPU |

### Choosing a device

`LlamaCppBackend`, `LlamaSession` (and so `TokenGenerator`) take `nGpuLayers` and an optional
`device: LlamaDeviceOptions`:

```gsharp
// Default: offload every layer to the best GPU (discrete before integrated; CUDA before Metal/ROCm
// before Vulkan for the same card), otherwise run on the CPU and say why.
using let auto = LlamaSession(path, nGpuLayers: -1)
Console.WriteLine(auto.Placement.Describe())   // "vulkan on Vulkan1 (NVIDIA GeForce RTX 4060 Laptop GPU), gpu layers all"

using let cpu = LlamaSession(path, device: LlamaDeviceOptions.Cpu())
using let vk = LlamaCppBackend(path, device: LlamaDeviceOptions.Gpu("vulkan"))
using let one = LlamaSession(path, device: LlamaDeviceOptions.Gpu("Vulkan1", gpuLayers: 20, requireGpu: true))
```

- `LlamaDeviceOptions.Backend`: `auto`, `cpu`, or a ggml backend name (`vulkan`, `cuda`, `metal`, ...).
  `Device`: ggml device names, comma-separated (`Vulkan1`, `CUDA0,CUDA1`). `GpuLayers`: `-1` all, `0` none.
  `RequireGpu`: throw instead of falling back to the CPU.
- With the defaults, the `CIDER_LLAMA_BACKEND` and `CIDER_LLAMA_DEVICE` environment variables choose instead
  (for example `CIDER_LLAMA_BACKEND=cpu`).
- `Placement` (on both classes) reports the devices the model was given and `FallbackReason` when a GPU was
  requested but the model runs on the CPU (no GPU device, an unknown backend or device, or a GPU load that
  failed and was retried on the CPU). Cider also writes each fallback reason to stderr once per process
  (`CIDER_LLAMA_QUIET=1` silences it). `BackendName` / `Name()` report `llamacpp-cpu`, `llamacpp-vulkan`,
  `llamacpp-cuda` or `llamacpp-metal`.
- `LlamaRuntime.Devices()`, `RegisteredBackends()`, `BackendLoadErrors()` and `Describe()` show what the
  process loaded, and why a bundled GPU module did not load. `cider-server --list-devices` prints the same.

### Loaded runtime identity

`LlamaRuntime.Identity()` reports the loaded `LlamaVersion`, `GgmlVersion` and `GgmlCommit`,
the actual `LlamaLibraryPath`, `GgmlLibraryPath` and `GgmlBaseLibraryPath`, and the registered
backend names and module paths. `ExpectedLlamaRelease` is the release expected by Cider;
`LlamaBuild` is inferred from a known ggml commit and is `nil` for unknown commits. Missing exports
or unresolved paths are also `nil`, and `BackendRegistryAvailable` distinguishes an unavailable
registry from an empty one.

Older tarball-built Alpine runtimes, including `0.1.52`, did not embed a commit and therefore
return `nil` for `GgmlCommit` and `LlamaBuild`. New bundled Alpine builds embed the pinned source
commit.

The call initializes the runtime if necessary; call `LlamaRuntime.Initialize` with explicit
configuration first when ambient runtime discovery is not allowed.

The identity is a snapshot: capture it again after loading more backends. A source commit and
library path are not a binary hash and do not prove that independently supplied libraries match;
hosts should decide whether the available identity is sufficient for persistent caches.

### Explicit-configuration mode & logging hook

Embedding hosts that forbid ambient environment variables, implicit `~/.ollama/models` discovery, silent GPU-to-CPU fallback, or `stderr` output can enable `ExplicitConfiguration = true` and attach an `ICiderLogger` (`DelegateCiderLogger`):

```gsharp
let logger = DelegateCiderLogger((level, category, msg) -> Console.WriteLine("[$level] $category: $msg"))
LlamaRuntime.Initialize(explicitConfiguration: true, logger: logger)

let opts = LlamaDeviceOptions.ExplicitCpu(logger)
using let backend = LlamaCppBackend("/abs/path/to/model.gguf", device: opts)
```

- Ignores `CIDER_LLAMA_BACKEND`, `CIDER_LLAMA_DEVICE`, `CIDER_LLAMA_QUIET`, `CIDER_LLAMA_LIB`, `NUGET_PACKAGES`, `GGML_BACKEND_PATH`, and `OLLAMA_MODELS` (use `LlamaDeviceOptions.NativeLibraryPath` / `ExtraBackendPaths` for explicit overrides).
- Rejects Ollama tags (e.g. `qwen3:0.6b`), relative paths, and `modelsRoot`; requires an explicit absolute file path (`Path.IsPathFullyQualified`).
- Never falls back silently from GPU to CPU (throws `InvalidOperationException` unless CPU was explicitly requested).
- Routes native `llama.cpp`/`ggml` logs (`llama_log_set` + `ggml_log_set`, reassembling `GGML_LOG_LEVEL_CONT` lines) and `Cider.Native` diagnostics exclusively through `ICiderLogger`, writing zero output to `stderr`.

### Thread-count control

`LlamaCppBackend` accepts optional `threads` (`llama.cpp` `n_threads`) and `threadsBatch` (`n_threads_batch`), and
`LlamaSession` accepts `nThreads` and `threadsBatch` (both default to `0`):

```gsharp
// Cap CPU threads per context slot so Cider does not starve sibling host workloads
using let backend = LlamaCppBackend(
    path,
    device: LlamaDeviceOptions.Cpu(),
    maxConcurrency: 2,
    threads: 2,
    threadsBatch: 4
)
Console.WriteLine(backend.DescribeDiagnostics()) // "cpu, threads 2, threads_batch 4 (context pool: 2, n_ctx: 8192)"
```

- `(0, 0)` (default): uses llama.cpp's default thread counts, but never more threads than available CPU cores (fairly divided across pool slots when `maxConcurrency > 1`).
- `(T > 0, 0)`: sets both `n_threads` and `n_threads_batch` to `T`.
- `(0, B > 0)`: keeps the default `n_threads` (respecting pool budget) and sets `n_threads_batch` to `B`.
- `(T > 0, B > 0)`: sets `n_threads = T` and `n_threads_batch = B` for every context slot.
- Effective native counts queried from `llama_n_threads` / `llama_n_threads_batch` are exposed via `Threads`,
  `ThreadsBatch`, `Placement.Threads`, `Placement.ThreadsBatch`, `Placement.Describe()`, and `DescribeDiagnostics()`.

### KV cache type, flash attention and SWA cache size

`LlamaSession` takes an optional `context: LlamaContextOptions` for the context settings llama-server
exposes as `--cache-type-k`, `--cache-type-v`, `--flash-attn` and `--swa-full`. The defaults are
libllama's: f16 K and V, flash attention `Auto`, and a full-size sliding-window cache.

```gsharp
// llama-server --cache-type-k q4_0 --cache-type-v q4_0 --flash-attn on
using let s = LlamaSession(path, nCtx: 65536U, nBatch: 64U,
    context: LlamaContextOptions.Quantized(LlamaCacheType.Q4_0))
Console.WriteLine(s.ContextSettings) // "n_ctx 65536, n_batch 64, K q4_0, V q4_0, flash attention on"
```

- `CacheTypeK` and `CacheTypeV` take `F32`, `F16`, `BF16`, `Q8_0`, `Q5_1`, `Q5_0`, `Q4_1`, `Q4_0` or
  `IQ4_NL`.
- A quantized V cache needs flash attention. With `FlashAttention = Disabled`, the constructor throws
  `ArgumentException` before loading the model; `Auto` turns flash attention on.
- `ContextSettings` reports the settings the context was created with; `BatchSize` is libllama's, which
  clamps it to the context size. Flash attention under `Auto` is resolved per device by libllama, which logs
  the result; `FlashAttentionResolved` stays `Auto` unless a quantized V cache forces it on, and is
  `Disabled` on Grok, which libllama runs without flash attention.
- The startup diagnostic and the error for a context that cannot be created both include these settings.
- `SwaFull = false` gives the sliding-window layers a window-sized cache, as llama-server does by default,
  which is much smaller at long contexts. Its cells are reused once they leave the window, so such a session
  cannot be rolled back by truncation: `SupportsTruncation` is `false`, `TokenGenerator`'s `Auto` strategy
  uses partial state copies, and `TruncateTo` returns `false` for a position whose window is gone. It has no
  effect on models without sliding-window attention.
- Full and partial `CaptureState`/`RestoreState` stay exact with a quantized cache, and full snapshots shrink
  with it.

### CUDA

CUDA is not bundled: llama.cpp's `ggml-cuda` module is 160–600 MB and needs NVIDIA's cuBLAS (another
~870 MB), which would exceed NuGet's package size limit and repeat in the `Cider.Server` tool. On NVIDIA
GPUs the bundled Vulkan backend works without the CUDA toolkit.

To use CUDA, download the CUDA module and matching CUDA runtime from the **same `ggml-org/llama.cpp` release**
(`LlamaRuntime.ExpectedLlamaRelease == "b13696"`, `LlamaRuntime.ExpectedGgmlBackendApiVersion == 3`; modules from
mismatched builds such as Ollama fail with undefined symbols or an ABI version mismatch):

| Platform | `ggml-cuda` archive (`b13696`) | Matching CUDA runtime archive (or installed toolkit) |
| --- | --- | --- |
| Linux x64 (CUDA 12.8) | `llama-b13696-bin-ubuntu-cuda-12.8-x64.tar.gz` (`libggml-cuda.so`) | `cudart-llama-b13696-bin-ubuntu-cuda-12.8-x64.tar.gz` (`libcudart.so.12`, `libcublas.so.12`, `libcublasLt.so.12` on `LD_LIBRARY_PATH`) |
| Linux x64 (CUDA 13.5) | `llama-b13696-bin-ubuntu-cuda-13.5-x64.tar.gz` (`libggml-cuda.so`) | `cudart-llama-b13696-bin-ubuntu-cuda-13.5-x64.tar.gz` |
| Linux ARM64 (CUDA 13.5) | `llama-b13696-bin-ubuntu-cuda-13.5-arm64.tar.gz` (`libggml-cuda.so`) | `cudart-llama-b13696-bin-ubuntu-cuda-13.5-arm64.tar.gz` |
| Windows x64 (CUDA 12.4) | `llama-b13696-bin-win-cuda-12.4-x64.zip` (`ggml-cuda.dll`) | `cudart-llama-bin-win-cuda-12.4-x64.zip` (`cudart64_*.dll`, `cublas64_*.dll`, `cublasLt64_*.dll` on `PATH`) |
| Windows x64 (CUDA 13.5) | `llama-b13696-bin-win-cuda-13.5-x64.zip` (`ggml-cuda.dll`) | `cudart-llama-bin-win-cuda-13.5-x64.zip` |
| Windows ARM64 (CUDA 13.5) | `llama-b13696-bin-win-cuda-13.5-arm64.zip` (`ggml-cuda.dll`) | `cudart-llama-bin-win-cuda-13.5-arm64.zip` |

#### Selecting CUDA explicitly through options (recommended — no `GGML_BACKEND_PATH` required)

Pass the module file path (or directory containing it) via `LlamaDeviceOptions` — works in **both** default mode and
`ExplicitConfiguration = true` mode (in explicit mode, the path must be absolute):

```gsharp
// Default mode: load explicit CUDA module (file or directory) and require CUDA offload
using let backend = LlamaCppBackend(
    "/models/qwen3-0.6b.gguf",
    device: LlamaDeviceOptions.Cuda("/opt/llama-b13696/libggml-cuda.so")
)

// Explicit-configuration mode (zero env vars, zero stderr, strict ABI check)
let opts = LlamaDeviceOptions.ExplicitCuda("/opt/llama-b13696/libggml-cuda.so", logger: logger)
using let explicitBackend = LlamaCppBackend("/models/qwen3-0.6b.gguf", device: opts)

// Or set ExtraBackendPaths directly on any LlamaDeviceOptions (or call LlamaRuntime.LoadBackendModule)
let custom = LlamaDeviceOptions.Auto(-1)
custom.ExtraBackendPaths = []string{"/opt/llama-b13696/libggml-cuda.so"}
```

When loading an explicit module, Cider probes the shared library and verifies:
1. The OS loader can open the library and resolve all dependencies (`libcudart` / `libcublas` / `libggml-base`),
2. The module exports `ggml_backend_init` (and if `ggml_backend_score` is exported, that it returns `> 0`), and
3. The registered backend matches `GGML_BACKEND_API_VERSION == 3` (`llama.cpp b13696`).

Any loader failure, missing symbol, score-0 unsupported device, or ABI mismatch throws `InvalidOperationException`
with the exact module path, underlying native error, and expected `b13696` release version.

On `cider-server`, pass `--llama-backend-path /opt/llama-b13696/libggml-cuda.so` (repeatable; also works with
`--list-devices` and `--explicit-config`). In non-explicit mode, the legacy `GGML_BACKEND_PATH` environment variable
continues to work as before; when both CUDA and Vulkan devices are present, `auto` prefers CUDA.

## NativeAOT Compatibility

`Cider.Native` is marked `<IsAotCompatible>true</IsAotCompatible>` and verified in CI under `PublishAot=true` on Linux, Windows, and macOS with zero `IL2xxx`/`IL3xxx` warnings and exact JIT/NativeAOT parity. When publishing a NativeAOT host for a target RID, include `<PackageReference Include="Cider.Native.Runtime.<rid>" Version="..." />` alongside `Cider.Native` so the prebuilt `libllama`/`ggml` shared libraries are copied next to the native executable.

## License

MIT — see [LICENSE](https://github.com/DavidObando/Cider/blob/main/LICENSE).
