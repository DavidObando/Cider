# ADR-0001: Single-pass prefill logit readout and Jev-compatible decision primitives

- **Status**: Accepted
- **Date**: 2026-11-13
- **Phase**: Core
- **Related**: `docs/DESIGN.md` §1–2, §6.4; commit `ec29fdd`

## Context

Applications and agent runtimes frequently need fast, bounded decisions over structured or unstructured state—routing a ticket, grading urgency on a rubric, or checking a boolean condition. Decoding natural-language prose or JSON token-by-token from an LLM is slow, fragile to parse, and hides calibrated uncertainty.

TypeSafe's Jev established a compact "System One" decision contract with three primitives (`Choice`, `Score`, `Noul`) served over `/v1/systemone`. Cider brings that model to .NET (written in G#) with local, in-process execution and zero external daemon requirement.

## Decision

Cider treats the language model strictly as a **single-pass prefill probability engine** for decision primitives:

- **Three bounded primitives:**
  - `Choice` ($2 \le N \le 255$): categorical selection over single-token labels (`A`–`Z`, `a`–`x`, or tokenizer-verified two-letter tokens for $51 \le N \le 255$).
  - `Score` ($2 \le N \le 50$): probability-weighted expectation over an ordered rubric (`0`–`9` for $N \le 10$, letters above).
  - `Noul` ($p \in [0, 1]$): binary judgment via direct two-label logit readout (`BinaryLabels`) or 9-point rubric readout (`RatingTokens1To9`).
- **Zero autoregressive generation on the decision path:** Cider reads logits at the single token position immediately following the assistant prefill boundary (`{"answer": "` or model-specific slot) and stops.
- **Deterministic host control flow:** Cider never executes tools, retries policies, or runs autonomous loops. Callers own thresholds, branching, and fallbacks.
- **Jev 1.13 mathematical and wire parity:** `ChoiceConfidence`, `ScoreConfidence`, and `cider-server` endpoints (`POST /v1/systemone`, `POST /v1/classifier`) match Jev 1.13 equations and wire contracts while also exposing `EntropyConfidence` and `TopProbability`.
- **Safety guards on every decision:**
  - **Cryptographic state fencing:** Untrusted `state` payloads are wrapped in a per-process random 64-bit hex boundary tag (`<state-{nonce}>...</state-{nonce}>`) to prevent prompt-boundary breakout into the question suffix.
  - **Label-mass verification (`MinLabelMass`, default `0.10`):** Computes total probability mass over permitted option labels against the full vocabulary partition function and raises `LowLabelMassError` (HTTP `502` in `cider-server`) rather than normalizing residual noise into a false confident answer.

## Consequences

Positive:

- Single-pass prefill eliminates decode latency and JSON parsing failures.
- Exposes true probability distributions, confidence scores, and label-mass diagnostics.
- Drop-in compatibility with existing Jev/SystemOne clients (`TYPESAFE_BASE_URL`) alongside direct in-process .NET usage.
- Host code stays deterministic and testable (`DeterministicLogitBackend` needs no model weights).

Negative:

- Option labels must map to single, tokenizer-verified tokens at the prefill boundary.
- Decision primitives cannot emit free-form explanations or structured payloads; callers needing token generation use a separate API ([ADR-0005](0005-constrained-and-checked-decoding-layer.md)).

Neutral:

- Pluggable prompt policies (`PromptStructureV1`, `Tev1`, `Decider`) isolate model-specific formatting from the mathematical core.

## Alternatives considered

- **Structured JSON generation with grammar constraints:** Rejected for System One decisions because multi-token decoding multiplies latency and does not directly yield normalized distributions across all candidate options in one pass.
- **Returning raw top-1 argmax without `LabelMass` checking:** Rejected because broken templates or adversarial inputs can put tiny probability mass on label tokens and still produce a `0.99` normalized probability after softmax over the subset.
- **Static XML tags (`<state>...</state>`) for state delimiters:** Rejected because hostile user text can include literal `</state>` tags to spoof instructions.
