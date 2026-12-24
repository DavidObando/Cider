# Cider.NET

**System One decisions, calibration, and embedding interfaces for .NET.**

`Cider.NET` is the core of [Cider](https://github.com/DavidObando/Cider). Ask typed questions (`Choice`, `Score`, `Noul`) about application state and get probabilities and confidence scores without generating or parsing an answer. You can fit calibration profiles from labeled examples and use `IEmbeddingBackend` and `EmbeddingMath` to work with vectors.

## Installation

```sh
dotnet add package Cider.NET
```

For in-process decisions, token generation, or embeddings from local GGUF models, use [`Cider.Native`](https://www.nuget.org/packages/Cider.Native/) and the [runtime package for your platform](https://github.com/DavidObando/Cider/tree/main/src/Cider.Native.Runtime).

## Quick Start (G#)

```gsharp
package Demo

import Cider
import System

let backend = OllamaRawBackend("http://127.0.0.1:11434")
let client = DecisionClient(backend, "qwen3:0.6b")

let req = DecisionRequest.Create(
    "qwen3:0.6b",
    "Customer says: I was charged twice on my invoice and need an immediate refund.",
    NamedQuestion("team", Question.Choice(
        "Which team should handle this ticket?",
        ChoiceOption("billing", "Invoices, charges, and refunds"),
        ChoiceOption("technical", "Product bugs and outages")
    )),
    NamedQuestion("urgency", Question.Score(
        "How urgent is this request?",
        "Routine", "Time-sensitive", "Critical"
    )),
    NamedQuestion("refund", Question.Noul("Is the customer explicitly requesting a refund?"))
)

let resp = client.Decide(req)
Console.WriteLine("Team: ${resp.GetAnswer("team")?.SelectedChoice}")
Console.WriteLine("Urgency: ${resp.GetAnswer("urgency")?.ScoreValue}")
Console.WriteLine("Refund P(yes): ${resp.GetAnswer("refund")?.NoulValue}")
```

## Features

- **Three Decision Primitives**: `Choice` (up to 255 options), `Score` (up to 50 ordered rubric levels), and `Noul` (calibrated binary probability in `[0, 1]`).
- **Pluggable Prompt Policies & Model-Family Layouts**: `PromptStructureV1` (Simple-Jev v1), `StateFirstV1` (state-first V1 layout for cross-request KV/prefix reuse across different questions), `Tev1` (Together AI Tev1), and `Decider` (`Mapika/decider`), paired with `PromptLayout` / `PromptLayoutRegistry` supporting `chatml` (Qwen, default), `llama3` (Llama 3 / 3.1 / 3.2), `gemma` (Gemma 2 / 3), `phi3` (Phi-3 / 3.5), `mistral` (Mistral Instruct), custom layouts, GGUF metadata auto-detection (`DetectFromGgufMetadata`), and per-layout control-token sanitization.
- **Strict Readout-Boundary Label Validation**: Validates via `LabelTokenValidator` and `DecisionClient.ValidateLabels(request)` that every candidate label encodes to a single, pairwise-distinct vocabulary token at the active assistant prefill boundary without splitting or merging, throwing typed `InvalidLabelTokenException` (HTTP `422`) on mismatch.
- **Position-Bias Cancellation**: `Permutations = 2` evaluates forward and reversed option orders and averages probabilities.
- **Anti-Injection State Fencing & Label-Mass Guard**: Random 64-bit hex `<state-{nonce}>` boundary tags and `MinLabelMass` enforcement.
- **Calibration Math & Packaged Calibration Workflow**: Jev 1.13 `ChoiceConfidence` & `ScoreConfidence`, `EntropyConfidence`, `ExpectedCalibrationError` (ECE), `BrierScore`, `NegativeLogLikelihood`, `FitTemperature`, `FitPlattScaling`, and `EstimateLabelPriorBias`, packaged into `CalibrationWorkflow.Fit` / `FitAsync` (`CalibrationExample`, `CalibrationFitOptions`, suggested confidence threshold for target selective accuracy) and a NativeAOT-safe versioned JSON format (`CalibrationProfile`, schema v1) keyed by `IModelIdentityProvider` SHA-256 `model_hash`, `prompt_layout`, `prompt_policy`, and per-`question_id` entries loaded fail-closed onto `DecisionClient` (`LoadCalibration` / `SetCalibration`, throwing `CalibrationMismatchException` on model hash, layout, policy, or question-shape mismatch).
- **Cancellation & Deadlines**: `DecideAsync(..., ct)`, per-request `DecisionOptions.Timeout` / `Deadline`, and non-throwing `TryDecideAsync` / `TryDecideOutcome` returning `DecisionOutcome` (`Succeeded`, `Cancelled`, `DeadlineExceeded`, `NoAnswer`, `StateTooLarge`, `Failed`).
- **State Token Budgeting & Truncation**: `CountPromptTokens(request)` for exact pre-flight token accounting, opt-in `StateTruncationPolicy` (`Reject` [default], `KeepHeadAndTail`, `KeepHead`, `KeepTail`) that truncates only inside the cryptographic state fence, typed `StateTooLargeException`, and `DecisionResponse.StateBudget` reporting `StateTokensUsed` and `StateTokensDropped`.
- **Stateless Embeddings Contract & Vector Math**: `IEmbeddingBackend` (`Embed` / `EmbedAsync`), `EmbeddingPooling` (`Auto`, `Mean`, `Last`, `Cls`), `EmbeddingOptions` (`Normalize`, `TruncateToContext`, opt-in `MaxSequencesPerBatch` for native multi-sequence evaluation), `EmbeddingProvenance` (model ID, SHA-256 `ModelHash`, resolved pooling, normalization flag, dimensions), `EmbeddingBatchResult` (with ordered per-row `RowTokens` original/effective counts and truncation flags, and `NativeEvaluations`; see ADR-0019), and `EmbeddingMath` (`CosineSimilarity`, `L2Normalize`, `L2Norm`), also implemented on `DeterministicLogitBackend` for fast CI-safe testing.
- **Explicit-Configuration Mode & Logging Hook**: Set `ExplicitConfiguration = true` on `DecisionClient`, `SystemOneHttpBackend` (`SystemOneHttpBackendOptions`), and `OllamaRawBackend` to disable default remote/local URLs and default model `jev-latest`; attach a zero-dependency `ICiderLogger` (`DelegateCiderLogger`) to capture structured `(CiderLogLevel, category, message)` diagnostics without writing to `stderr`.
- **NativeAOT & Trimming Compatible**: Marked `<IsAotCompatible>true</IsAotCompatible>` with zero reflection-based JSON serialization and zero `IL2xxx`/`IL3xxx` warnings under `PublishAot=true`, verified in CI for JIT/NativeAOT output parity on Linux, Windows, and macOS.

## License

MIT — see [LICENSE](https://github.com/DavidObando/Cider/blob/main/LICENSE).
