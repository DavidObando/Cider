# ADR-0004: Unscaled runtime defaults, cyclic permutations, label-prior debiasing, and ranking metrics

- **Status**: Accepted
- **Date**: 2026-11-16
- **Phase**: Calibration
- **Related**: `docs/DESIGN.md` §2, §3.3, §6.2; issue #7; PR #10; issue #30

## Context

Empirical evaluation of small decision models (`Qwen3`, `Tev1`, `Mapika/decider`, and Jev shadow runs) exposed four calibration pitfalls:

1. **Model- and domain-specific temperatures:** Optimal temperatures vary widely by model family and task distribution—and binary `Noul` can be *underconfident* ($T < 1$, e.g. `0.66`) while multi-way `Choice`/`Score` are *overconfident* ($T > 1$, e.g. `2.1`–`3.4`). Hardcoding one model's fitted temperatures in runtime defaults silently miscalibrates other models.
2. **Slot/position bias beyond 2-way reversal:** Reversing candidate order (`Permutations = 2`) cancels first-order bias on pairs (`A`/`B`), but on $N > 2$ options middle slots still carry asymmetric label bias.
3. **Label-token prior bias:** Temperature scaling alone cannot shift a model's baseline preference for `"A"` or `"Yes"` (seen clearly on numeric-threshold `Noul` contrast pairs on `qwen3:0.6b`).
4. **Limits of single-parameter temperature scaling:** Strictly monotone recalibration within a single question type improves `ECE` and `BrierScore` but cannot improve error-detection rank order (`AUROC` / `AURC`).

In addition, 95-task regression testing on `Mapika/decider-2b-GGUF` showed `Q4_K_M` flips ~`4.92%` of answers relative to `BF16`, whereas `Q8_0` matches `BF16` on `99.22%` of questions.

## Decision

- **Unscaled runtime defaults:** `DecisionOptions` defaults `ChoiceTemperature`, `ScoreTemperature`, and `NoulTemperature` to `1.0`. Callers fit domain/model-specific calibration explicitly via `DecisionMath.FitTemperature` and `DecisionMath.FitPlattScaling`.
- **Cyclic $N$-way option permutations:** Extend `Permutations` beyond `2` (reversal) to $3 \le P \le N$ cyclic shifts (`PromptPlanner.AssignChoiceLabelsCyclic`). When $P = N$, every candidate visits every label slot (`A`, `B`, `C`, ...) exactly once and semantic probabilities are averaged.
- **Label-prior debiasing & two-parameter Platt scaling:** Provide `DecisionMath.EstimateLabelPriorBias` + `SoftmaxWithBias` (`ChoiceLabelBiases`, `ScoreLabelBiases`) for $N$-way templates, and two-parameter `FitPlattScaling` (`NoulLogitBias` + `NoulTemperature`) for binary `Noul`.
- **Ranking and selective-prediction metrics:** Report `ErrorDetectionAuroc`, `RiskCoverageAurc`, and `SelectiveAccuracyAtConfidence` alongside `ECE`, `BrierScore`, and `NegativeLogLikelihood`.
- **Recommended embedded quantization:** Standardize documentation and guidance on `Q8_0` as the default embedded quantization, reserving `Q4_K_M` for memory-constrained environments.

## Consequences

Positive:

- Runtime defaults never silently apply another model's calibration constants to an unrelated checkpoint.
- Callers can systematically cancel slot bias on multi-way choices and shift biased binary thresholds without retraining weights.
- Evaluation suites distinguish probability calibration (`ECE`/`Brier`) from selective abstention quality (`AUROC`/`AURC`).

Negative:

- `Permutations = N` multiplies suffix evaluations by $N$ (mitigated by prefix reuse from [ADR-0002](0002-single-sequence-prefix-reuse-over-batched-decode.md)).
- Callers wanting calibrated probabilities must run a calibration fit for their model/domain (tracked for packaged workflow/file format in issue #30).

Neutral:

- Uncalibrated `T = 1.0` preserves argmax rank order for callers that only need discrete routing.

## Alternatives considered

- **Shipping hardcoded temperatures from `Mapika/decider-4b` (`2.1` / `3.15` / `2.8`) as defaults:** Rejected because independent fits show different models and tasks need materially different temperatures, including $T < 1$ on `Noul`.
- **Stopping at `Permutations = 2` (forward/reverse only):** Rejected because reversing leaves middle positions of odd/multi-option lists fixed or asymmetrically paired.
- **Reporting only `ECE` and accuracy:** Rejected because temperature scaling can lower `ECE` while masking poor confidence-based error detection.
