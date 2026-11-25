# ADR-0016: Model-family prompt layouts, GGUF template detection, and readout-boundary label validation

- **Status**: Accepted
- **Date**: 2026-11-24
- **Phase**: Core / Native / Server
- **Related**: issue #27; [ADR-0001](0001-single-pass-logit-readout-and-primitives.md); [ADR-0009](0009-cross-request-prefix-reuse-and-state-first-layout.md); [ADR-0010](0010-state-token-budgeting-and-truncation.md); [ADR-0012](0012-cider-server-local-ipc-and-wire-hardening.md); [ADR-0014](0014-native-aot-compatibility.md)

## Context

Cider previously hard-coded Qwen ChatML delimiters (`<|im_start|>`, `<|im_end|>`, `<think>\n\n</think>\n`) inside `PromptPlanner` for `PromptStructureV1` and `StateFirstV1`, alongside fine-tune-specific `Tev1` and `Decider` policies. Embedding hosts evaluating Cider for local "system one" decision points want to select the smallest capable model permitted by their hardware and licensing constraints across non-Qwen families (Llama 3 / 3.1 / 3.2, Gemma 2 / 3, Phi-3 / 3.5, Mistral, and custom chat templates).

Running non-Qwen models safely through single-pass logit readout introduces four requirements that Qwen-only code did not address:

1. **Per-family turn framing and BOS handling:** Families differ in system-role support (Gemma and Mistral fold system instructions into the user turn) and explicit BOS markers (`<|begin_of_text|>` on Llama 3, `<bos>` on Gemma). Passing `add_special = true` to `llama_tokenize` on a prompt that already begins with the model's BOS marker causes `llama.cpp` to emit duplicate BOS tokens (`[BOS, BOS, ...]`), degrading logit calibration.
2. **Layout-aware control-token sanitization:** Escaping only `<|`, `<think>`, and `</think>` does not protect Gemma (`<bos>`, `<eos>`, `<start_of_turn>`, `<end_of_turn>`), Mistral (`[INST]`, `[/INST]`, `<s>`, `</s>`), Phi-3 (`<s>`, `</s>`), or custom layouts from prompt-boundary breakout inside untrusted `State` payloads (including after `StateBudgeter` truncation).
3. **Readout-boundary single-token label validation:** Tokenizing candidate labels (`A`..`Z`, `0`..`9`, `AA`..) in isolation misses SentencePiece space-prefixing (`▁A` vs `A`), BPE/SPM merges across the assistant prefill boundary (`{"answer": "` + `A` -> `"A`), and multi-token splits (such as two-letter labels for `Choice` > 50 on 128K vocabularies).
4. **Backwards compatibility & NativeAOT:** Existing Qwen `PromptStructureV1`, `StateFirstV1`, `Tev1`, and `Decider` prompts must preserve 100% byte-for-byte parity, and all new GGUF/template interop must remain reflection-free and 0-warning NativeAOT-compatible.

## Decision

1. **`PromptLayout` abstraction & `PromptLayoutRegistry` (`src/Cider/PromptLayout.gs`):**
   - Introduce `PromptLayout` describing `BosPrefix`, `PrefixIncludesBos`, `SupportsSystemRole`, `SystemPrefix`, `SystemSuffix`, `UserPrefix`, `SystemUserSeparator`, `UserSuffix`, `AssistantPrefix`, `ControlTokens`, and assistant readout prefills (`ChoicePrefill`, `ScoreNumericPrefill`, `ScoreLetterPrefill`, `NoulBinaryPrefill`, `NoulRatingPrefill`), supporting both `PromptStructureV1` and `StateFirstV1`.
   - Ship five built-in layouts in `PromptLayoutRegistry`:
     - `chatml` (Qwen / ChatML — default, producing byte-for-byte identical output to existing `PromptStructureV1` and `StateFirstV1`),
     - `llama3` (`<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n...<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n...<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n{"answer": "`, `PrefixIncludesBos = true`),
     - `gemma` (`<bos><start_of_turn>user\n...<end_of_turn>\n<start_of_turn>model\n{"answer": "`, system prompt folded into user turn, `PrefixIncludesBos = true`),
     - `phi3` (`<|system|>\n...<|end|>\n<|user|>\n...<|end|>\n<|assistant|>\n{"answer": "`),
     - `mistral` (`[INST] ... [/INST]{"answer": "`, system prompt folded into `[INST] ... [/INST]`).
   - Support custom layouts via direct `DecisionOptions.Layout` assignment, `PromptLayoutRegistry.Register(layout)` / `Unregister(name)`, and `PromptLayout.FromTemplateSample(...)` (extracting turn framing and automatically deriving delimiter/control tokens from the framing segments, returning `nil` if no delimiter tokens can be safely derived).
   - Provide `PromptLayoutRegistry.DetectFromChatTemplate(chatTemplate)`, `DetectFromArchitecture(architecture)`, and `DetectFromGgufMetadata(chatTemplate, architecture)`.
2. **Double-BOS prevention in `PromptPlanner`, `StateBudgeter`, and `LlamaCppBackend`:**
   - Record `PlannedPromptBatch.AddSpecialPrefixTokens = !layout.PrefixIncludesBos` for V1 policies and thread it through both `StateBudgeter` token counting and `LlamaCppBackend.TokenizeAndValidateBudget`.
   - Additionally, `LlamaCppBackend` queries `llama_vocab_bos` / `llama_vocab_get_add_bos` / `TokenToPiece` on load and suppresses `add_special` whenever `parseSpecial == true` and the input already starts with `BosTokenText`, keeping `CountTokens` and `Tokenize` exact and preventing duplicate BOS even on custom BOS-prefixed layouts.
3. **GGUF metadata detection & optional auto-selection (`IPromptLayoutProvider`):**
   - Bind blittable, NativeAOT-safe P/Invokes in `LlamaCppInterop`: `llama_model_chat_template`, `llama_model_meta_val_str`, `llama_vocab_get_add_bos`, and `llama_chat_apply_template`.
   - Expose `Architecture`, `ChatTemplate`, and `DetectedPromptLayout` on `LlamaCppBackend` using strict precedence: (1) `DetectFromChatTemplate`, (2) native `llama_chat_apply_template` probe + `PromptLayout.FromTemplateSample` for custom/Vicuna/unknown templates, and (3) `DetectFromArchitecture` only when neither template check identifies a layout. Also expose `GetChatTemplate()` / `DetectPromptLayout()` on `GgufFile` / `Qwen3ManagedBackend`.
   - When `DecisionOptions.Layout == nil` on V1 policies (`PromptStructureV1` / `StateFirstV1`), `DecisionClient` automatically uses `IPromptLayoutProvider.DetectedPromptLayout` without mutating the caller's `DecisionOptions` (Qwen GGUFs detect `chatml`, preserving byte-for-byte parity; `Tev1` and `Decider` remain unchanged).
4. **Layout-aware control-token sanitization (`CanonicalJson`, `PromptPlanner`, `StateBudgeter`):**
   - Extend `CanonicalJson` (`EscapeString`, `SanitizeControlTokens`, `SanitizeUntrustedText`, `CanonicalizeJsonText`, `FormatStringArray`) with overloads accepting `extraControlTokens[]?string` that replace the leading character of any matched control token with a JSON-valid `\uXXXX` escape (e.g., `<start_of_turn>` -> `\u003cstart_of_turn>`, `[INST]` -> `\u005bINST]`).
   - Thread `layout.ControlTokens` through `PromptPlanner` (state text/JSON/messages, briefing array, question instructions, choice keys/descriptions, Noul criteria) and `StateBudgeter` (including re-sanitizing the full joined `head + marker + tail` payload after truncation).
5. **Strict single-token label validation at the readout boundary (`LabelTokenValidator`, `InvalidLabelTokenException`):**
   - Add `InvalidLabelTokenException : DecisionValidationException` (`StatusCode = 422`) reporting `LabelToken`, `FailureKind` (`EmptyLabel`, `NotSingleToken`, `BoundaryMerge`, `DuplicateTokenId`, `OutOfVocabRange`), `ActualTokenCount`, `ActualTokenIds`, `ActualTokenPieces`, `Prefill`, `LayoutName`, and `ModelName`.
   - Validate every candidate label at the readout boundary: use the bounded compact `BoundaryPrefix` cache only when `LabelTokenValidator.IsCompactBoundaryProvenEquivalent` proves `QuestionSuffix` ends with `BoundaryPrefix` anchored by a native special/control token (identical trailing tokenization); otherwise bypass the cache and validate directly against the full `QuestionSuffix`. In both cases, `tokenize(context + label)` must equal `tokenize(context)` plus **exactly 1** token ID, with the entire prefix unchanged (no boundary merge) and all candidate IDs pairwise distinct.
   - Enforce validation in both `LlamaCppBackend` (before checking out a context slot or mutating KV memory, with a bounded 4,096-entry compact boundary cache) and `Qwen3ManagedBackend` / `GgufTokenizer`, and expose `DecisionClient.ValidateLabels(request)` (`ILabelTokenValidatingBackend`) for explicit preflight checks.
6. **Wire, CLI, and server integration:**
   - Expose `DecisionOptions.Layout` and `DecisionOptions.LayoutName` in `Cider`.
   - Add `--layout` / `--prompt-layout` (`auto | chatml | llama3 | gemma | phi3 | mistral`) to `cider-server`, per-request `"layout"` JSON validation (`422` on unknown or non-string values) in `SystemOneServer`, and `"layout"` forwarding in `SystemOneHttpBackend` whenever `DecisionOptions.Layout != nil` (including explicit `PromptLayout.ChatML` overrides against servers running another default layout, while omitting `"layout"` when `Layout == nil` to preserve minimal Jev wire payloads).

## Consequences

Positive:

- Non-Qwen model families (`llama3`, `gemma`, `phi3`, `mistral`, and custom layouts) run Cider's full decision suite (`Choice`, `Score`, `Noul`, `StateFirstV1` cross-request KV prefix reuse, and `StateBudgeter` truncation) with automatic GGUF layout detection and zero duplicate BOS tokens.
- Verified end-to-end on real native GGUF weights for both **Llama 3.2 1B** (`llama3`, label mass 0.78–0.999, 255-token cross-request KV reuse) and **Gemma 3 270M** (`gemma`, label mass 0.79–0.9999, 264-token cross-request KV reuse), alongside Qwen3-0.6B (`chatml`) with zero regressions.
- Untrusted `State` payloads (full or truncated) cannot inject turn delimiters of any supported or custom model family.
- Multi-token labels, boundary merges, and token collisions fail fast with `InvalidLabelTokenException` (HTTP `422` in `cider-server`) instead of silently scoring the wrong token.
- Zero `IL2xxx`/`IL3xxx` warnings under NativeAOT (`PublishAot=true`).

Negative:

- First-time validation of a new `(BoundaryPrefix, LabelToken)` pair invokes `llama_tokenize` once per candidate label before caching (~microseconds per label).
- Models whose tokenizer merges the prefill boundary with candidate labels require choosing a non-merging prefill on a custom `PromptLayout`.

Neutral:

- Existing `PromptStructureV1`, `StateFirstV1`, `Tev1`, and `Decider` outputs under default/ChatML options remain byte-for-byte identical.

## Alternatives considered

- **Evaluating raw Jinja2 `tokenizer.chat_template` in managed .NET:** Rejected because full Jinja2 execution adds a large dependency surface and breaks NativeAOT simplicity; combining metadata detection for major families with `llama.cpp`'s native `llama_chat_apply_template` probe covers both built-in families (with full security `ControlTokens` lists) and arbitrary llama.cpp-supported templates with zero dependencies.
- **Validating labels via standalone `llama_tokenize(label, false, false)` only:** Rejected because SentencePiece `add_space_prefix` (`▁A` vs `A`) and BPE merges across `{"answer": "` + label cannot be detected without tokenizing at the actual readout boundary.
- **Removing `<|begin_of_text|>` / `<bos>` from layout strings and relying purely on `add_special = true`:** Rejected because callers inspecting rendered prompts or sending prompts to non-`llama.cpp` backends expect canonical family strings, and guarding `add_special` via `PrefixIncludesBos` + `ResolveAddSpecial` prevents double-BOS cleanly in both native and managed paths.
