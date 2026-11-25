# ADR-0018: Packaged calibration workflow, versioned calibration file format, and fail-closed model identity verification

- **Status**: Accepted
- **Date**: 2026-11-24
- **Phase**: Core / Native / Server
- **Related**: `docs/DESIGN.md` §3.3, §6.2; issue #30; [ADR-0004](0004-calibration-debiasing-and-ranking-metrics.md); [ADR-0014](0014-native-aot-compatibility.md); [ADR-0016](0016-non-qwen-prompt-layouts-and-label-validation.md); [ADR-0017](0017-embeddings-api-and-context-isolation.md)

## Context

Per [ADR-0004](0004-calibration-debiasing-and-ranking-metrics.md), Cider intentionally keeps runtime calibration defaults unscaled (`T = 1.0`, zero biases) because empirical temperatures differ dramatically across models and tasks (`Choice` `T = 2.1–3.3`, `Score` `T = 3.2–3.4`, `Noul` `T = 0.66–2.8` with non-zero Platt logit bias). While `DecisionMath` already provided the underlying primitives (`FitTemperature`, `FitPlattScaling`, `EstimateLabelPriorBias`, `ExpectedCalibrationError`, `BrierScore`, `NegativeLogLikelihood`, `ErrorDetectionAuroc`, `RiskCoverageAurc`, and `SelectiveAccuracyAtConfidence`), embedding hosts had no repeatable workflow to:

1. Fit per-decision-point (`question_id`) calibration parameters from labeled examples and compute a suggested confidence threshold for a target selective accuracy,
2. Persist and version those fitted values in a portable, NativeAOT-safe file format keyed by model weights, prompt layout, prompt policy, and question ID,
3. Load and apply per-question calibrations on `DecisionClient` and `cider-server` while rejecting mismatched model hashes, prompt layouts, policies, or incompatible question shapes fail-closed.

## Decision

1. **Model identity contract (`IModelIdentityProvider` in `src/Cider/ILogitBackend.gs`):**
   - Introduce optional interface `IModelIdentityProvider` exposing `ModelIdentifier` (`string`), `GetModelHash(CancellationToken)` (64-character lowercase SHA-256 hex digest), and `GetModelHashAsync(CancellationToken)`.
   - Implement `IModelIdentityProvider` on:
     - `LlamaCppBackend`, delegating directly to the existing `BoundModelFiles` / `BoundFileHasher` SHA-256 infrastructure from [ADR-0017](0017-embeddings-api-and-context-isolation.md) (supporting single-file and multi-shard split GGUFs with cancellation support, lazy once-computed caching, and zero embedding-context allocation or duplicated hashing logic).
     - `DeterministicLogitBackend`, with configurable `ModelHash` (falling back to `EmbeddingModelHash` or `SHA256(ModelVersion)`) for deterministic CI tests.

2. **Versioned calibration file format (`CalibrationProfile` in `src/Cider/CalibrationProfile.gs`):**
   - Schema version `1` (`schema_version: 1`); missing, non-integer, or unsupported versions are rejected with `FormatException`.
   - Top-level JSON fields:
     - `schema_version` (`1`),
     - `model_hash` (required 64-character lowercase SHA-256 hex digest),
     - `model_id` (informational string),
     - `prompt_layout` (canonical layout name, e.g. `"chatml"`, `"llama3"`, `"gemma"`, `"phi3"`, `"mistral"`),
     - `prompt_policy` (`"v1"`, `"state_first_v1"`, `"tev1"`, `"decider"`),
     - `created_utc` (ISO-8601 UTC timestamp),
     - `entries` (object keyed by `question_id`):
       - `question_id`, `question_type` (`"choice"` | `"score"` | `"noul"`),
       - `temperature` (strictly finite positive `float64` whose reciprocal `1.0 / T` is also finite, rejecting `0`, negative, `NaN`, `Infinity`, and subnormal values),
       - `noul_logit_bias` (finite `float64`),
       - `label_biases` (optional array of finite `float64` for `choice` / `score`; rejected on `noul`),
       - `noul_strategy` (`"binary"` | `"rating_1_to_9"`),
       - `permutations` (`int32` in `[1, 255]`),
       - `suggested_confidence_threshold` (optional finite `float64` in `[0, 1]`, or `null` when no threshold achieves the target),
       - `target_selective_accuracy` (finite `float64` in `(0, 1]`),
       - `metrics` (`sample_count`, `accuracy_before`, `accuracy_after`, `ece_before`, `ece_after`, `brier_before`, `brier_after`, `nll_before`, `nll_after`, `error_detection_auroc`, `risk_coverage_aurc`, `achieved_selective_accuracy`, `selective_coverage`).
   - Serialized and deserialized exclusively with `Utf8JsonWriter` and `JsonDocument` (zero reflection, 100% NativeAOT-safe per [ADR-0014](0014-native-aot-compatibility.md)), exposing `ToJson()`, `SaveToFile(path)`, `FromJson(json)`, and `LoadFromFile(path)`.
   - Typed `CalibrationMismatchException : DecisionValidationException` (`StatusCode = 422`) with `CalibrationMismatchKind` (`ModelHash`, `MissingModelIdentity`, `PromptLayout`, `PromptPolicy`, `IncompatibleMultiQuestionPolicy`, `QuestionType`, `LabelBiasLength`, `NoulStrategy`, `MissingQuestionEntry`).

3. **Packaged fitting workflow (`CalibrationWorkflow` in `src/Cider/CalibrationWorkflow.gs`):**
   - Accepts `CalibrationExample[]` (`QuestionId`, `State`, `Question`, `ExpectedChoiceKey?` / `ExpectedScoreIndex?` / `ExpectedNoul?`) and `CalibrationFitOptions` (`TargetSelectiveAccuracy = 0.90`, `MinSelectiveCoverage = 0.0`, `FitLabelBiases = false`, `FitNoulBias = true`, `Permutations = 1`, `Policy`, `Layout`, `NoulStrategy`, `ModelHash?`, `ModelId?`).
   - Evaluates raw branch logits across all configured permutations with uncalibrated options (`T = 1.0`, zero biases, ignoring any profile already attached to `DecisionClient`), then fits per-question parameters (propagating `CancellationToken` across evaluation, optimization grids, metrics, and threshold selection):
     - `Choice` / `Score`: optional `DecisionMath.EstimateLabelPriorBias` across all slot-ordered branches (`FitLabelBiases = true`), followed by `FitTemperature` minimizing exact post-averaging NLL (applying per-branch `SoftmaxWithBias` before averaging across permutations, matching `DecisionClient.BuildAnswer` identically).
     - `Noul`: 2-parameter Platt scaling (`FitPlattScaling` / permuted Platt NLL objective when `Permutations >= 2`, clamping the initial temperature incumbent into `[MinTemperature, MaxTemperature]`) by default, 1-parameter temperature when `FitNoulBias = false`, or 1-parameter temperature over `NoulFromRatingDigits` for `RatingTokens1To9`.
   - Computes exact before/after metrics using `Answer.TopProbability` (`ECE`, `BrierScore`, `NegativeLogLikelihood`, `ErrorDetectionAuroc`, `RiskCoverageAurc`, accuracy) and runs an $O(n \log n)$ single-sort linear sweep via `CalibrationWorkflow.SuggestConfidenceThreshold` to pick the **lowest threshold** achieving selective accuracy `>= TargetSelectiveAccuracy` with `coverage > 0` and `coverage >= MinSelectiveCoverage` (returning `nil` cleanly if no threshold qualifies).

4. **Fail-closed loading & per-question application on `DecisionClient` (`src/Cider/DecisionClient.gs`):**
   - Expose `LoadCalibration(path, expectedModelHash?, ct?)`, `SetCalibration(profile, expectedModelHash?, ct?)`, `ClearCalibration()`, `Calibration`, and `RequireAllQuestionsCalibrated` on `DecisionClient` (plus `Calibration`, `RequireAllQuestionsCalibrated`, and `ExpectedModelHash` on `DecisionOptions`, preserved by `Clone()`).
   - **Fail-closed validation rules:**
     - **Model identity:** If the backend implements `IModelIdentityProvider`, `profile.ModelHash` MUST equal `GetModelHash(ct)` (throws `CalibrationMismatchException(ModelHash)` on mismatch). If the backend does **not** implement `IModelIdentityProvider`, attaching/applying a profile throws `CalibrationMismatchException(MissingModelIdentity)` unless the caller explicitly asserts a matching 64-char SHA-256 `expectedModelHash`. Client-side calibration over `SystemOneHttpBackend` passthrough throws `NotSupportedException` (calibration runs server-side via `--calibration-file`).
     - **Prompt policy, layout & multi-question prompt independence:** `profile.PromptPolicy` and `profile.PromptLayout` MUST match the effective request policy and resolved layout (including GGUF auto-detected layouts via `IPromptLayoutProvider`). Because `PromptPolicy.PromptStructureV1` embeds every sibling question's instructions into the shared prefix, applying single-question calibration profiles to multi-question (`Questions.Length > 1`) `PromptStructureV1` requests is rejected fail-closed with `CalibrationMismatchException(IncompatibleMultiQuestionPolicy)`; callers needing independent per-ID calibration on multi-question requests use a question-independent policy such as `PromptPolicy.StateFirstV1`.
     - **Per-question consistency:** For each `NamedQuestion` matching an entry in `profile.Entries`, `question_type`, `label_biases.Length` (when non-empty), and `noul_strategy` (for `Noul`) MUST match. Calibrated questions automatically honor `entry.Permutations` during prompt planning and apply their per-question `Temperature`, `LabelBiases`, and `NoulLogitBias` independently in `BuildAnswer`. Uncalibrated question IDs fall back to `DecisionOptions` defaults unless `RequireAllQuestionsCalibrated` is enabled (which throws `CalibrationMismatchException(MissingQuestionEntry)`).

5. **Packaged CLI & serving mode in `cider-server` (`src/Cider.Server/`):**
   - Add `cider-server calibrate --dataset <jsonl> --output <cal.json>` supporting `llamacpp`, `deterministic`, `managed`, and `ollama` backends, JSONL examples (text/JSON `state` or `messages`, `choice`/`score`/`noul` questions, and `label`), `--layout`, `--policy`, `--noul-strategy`, `--permutations`, `--target-selective-accuracy`, `--min-selective-coverage`, `--fit-label-biases`, `--no-noul-bias`, `--fence-nonce` (generating a per-run random 64-bit hex nonce by default to match serving mode's default state fencing, while honoring explicit `--fence-nonce none`), `--explicit-config`, and native `llama.cpp` device/thread flags; prints a concise before/after calibration metrics table with suggested confidence thresholds and writes the schema v1 JSON file.
   - Add `--calibration-file <path>`, `--model-hash <sha256>` (explicit expected hash for serving backends without `IModelIdentityProvider`, and cross-checked against `IModelIdentityProvider` when supported), and `--require-all-calibrated` to `cider-server` serving mode: loads and validates `model_hash`, `prompt_policy`, and effective `prompt_layout` fail-closed at startup before opening the listener, and applies per-question calibrations to incoming `/v1/systemone` requests.

## Consequences

Positive:

- Hosts can calibrate every decision point (`question_id`) with one command or API call, store the versioned JSON file alongside deployment config, and reproduce exact calibrated probabilities on reload across `Choice`, `Score`, and `Noul` (including multi-permutation ensembles).
- Model upgrades, quantization swaps, or prompt layout/policy drifts fail fast with a typed `CalibrationMismatchException` instead of silently applying stale temperatures.
- Zero reflection and zero `IL2xxx`/`IL3xxx` warnings under NativeAOT (`PublishAot=true`), verified in `test/Cider.AotSmoke`.

Negative:

- Calibration fitting requires running one uncalibrated evaluation pass over the labeled dataset (proportional to `examples.Length * permutations`).
- Backends that cannot report a cryptographic model hash (`OllamaRawBackend`, custom `ILogitBackend` implementations) require callers to explicitly pass `expectedModelHash` rather than bypassing model identity verification silently.

Neutral:

- Callers that do not attach a `CalibrationProfile` keep existing `DecisionOptions` behavior and unscaled `T = 1.0` defaults unchanged.

## Alternatives considered

- **Using `System.Text.Json.JsonSerializer` with reflection for the calibration file:** Rejected because reflection serialization violates [ADR-0014](0014-native-aot-compatibility.md) and breaks zero-warning NativeAOT trimming.
- **Allowing calibration profiles to load silently when a backend lacks `IModelIdentityProvider`:** Rejected because silently skipping `model_hash` verification defeats the primary safety guarantee against mismatched model weights; requiring an explicit `expectedModelHash` assertion keeps the contract fail-closed while still supporting non-GGUF backends.
- **Fitting temperatures on `Answer.RawLogits` from `DecisionClient.Decide`:** Rejected because `Answer.RawLogits` only exposes the first permutation branch (`branches[0]`), which would diverge from `DecisionClient`'s per-branch calibration + permutation averaging when `Permutations > 1`.
