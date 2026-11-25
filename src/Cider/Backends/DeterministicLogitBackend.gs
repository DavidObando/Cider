package Cider

import System
import System.Collections.Generic
import System.Threading
import System.Threading.Tasks

// Programmable in-memory ILogitBackend for deterministic unit testing, calibration fitting,
// permutation-invariance testing, token budgeting tests, and low-label-mass fault injection.
public class DeterministicLogitBackend : ILogitBackend, ITokenCountingBackend {
    public var ModelVersion string = "cider-deterministic-1.0"
    public var DefaultLabelMass float64 = 0.99
    public var PositionBiasFirstSlot float64 = 0.0
    public var SlotPositionBiases[]float64 = []float64{}
    public var SimulatedSharedPrefixTokens int32 = 64
    public var SimulatedSuffixTokens int32 = 16
    // Configurable context window in tokens (0 = unbounded by default).
    private var contextWindowTokens int32 = 0
    // Optional custom token counter (text, addSpecial, parseSpecial) -> token count for deterministic tests.
    public var TokenCounter((string, bool, bool) -> int32)? = nil

    private let semanticLogits map[string, map[string, float64]] = map[string, map[string, float64]]{}
    private let questionLabelMass map[string, float64] = map[string, float64]{}
    public var LastPlannedBatch PlannedPromptBatch? = nil

    public prop ContextWindowTokens int32 {
        get -> contextWindowTokens
        set -> contextWindowTokens = if value > 0 {
            value
        } else {
            0
        }
    }

    public func Name() string -> "deterministic"

    public func CountTokens(text string, addSpecial bool = false, parseSpecial bool = true) int32 {
        if let custom = TokenCounter {
            return Math.Max(0, custom(text, addSpecial, parseSpecial))
        }
        return DeterministicLogitBackend.DefaultCountTokens(text, parseSpecial)
    }

    shared {
        private let specialTokenMarkers[]string = []string{
            "<|im_start|>",
            "<|im_end|>",
            "<|endoftext|>",
            "<think>",
            "</think>",
            "<|begin_of_text|>",
            "<|end_of_text|>",
            "<|start_header_id|>",
            "<|end_header_id|>",
            "<|eot_id|>",
            "<|eom_id|>",
            "<bos>",
            "<eos>",
            "<start_of_turn>",
            "<end_of_turn>",
            "<|system|>",
            "<|user|>",
            "<|assistant|>",
            "<|end|>",
            "[INST]",
            "[/INST]",
            "<s>",
            "</s>"
        }

        // Deterministic, allocation-free, surrogate-pair-aware token estimator:
        // counts recognized special markers as 1 token and splits other text into chunks of up to 4 Unicode scalars.
        public func DefaultCountTokens(text string, parseSpecial bool = true) int32 {
            if text.Length == 0 {
                return 0
            }
            var tokens = 0
            var i = 0
            let len = text.Length
            while i < len {
                if parseSpecial && (text[i] == '<' || text[i] == '[') {
                    var matchedLen = 0
                    for m in specialTokenMarkers {
                        if i + m.Length <= len && text.AsSpan(i, m.Length).SequenceEqual(m.AsSpan()) {
                            matchedLen = m.Length
                            break
                        }
                    }
                    if matchedLen > 0 {
                        tokens = tokens + 1
                        i = i + matchedLen
                        continue
                    }
                }

                // Consume up to 4 Unicode scalar values per token, splitting on whitespace runs or punctuation.
                let ch = text[i]
                if char.IsWhiteSpace(ch) {
                    tokens = tokens + 1
                    i = i + 1
                    var wsScalars = 1
                    while i < len && wsScalars < 4 && char.IsWhiteSpace(text[i]) {
                        i = i + 1
                        wsScalars = wsScalars + 1
                    }
                } else if char.IsLetterOrDigit(ch) {
                    tokens = tokens + 1
                    var scalars = 0
                    while i < len && scalars < 4 && char.IsLetterOrDigit(text[i]) {
                        if i + 1 < len && char.IsHighSurrogate(text[i]) && char.IsLowSurrogate(text[i + 1]) {
                            i = i + 2
                        } else {
                            i = i + 1
                        }
                        scalars = scalars + 1
                    }
                } else {
                    tokens = tokens + 1
                    if i + 1 < len && char.IsHighSurrogate(ch) && char.IsLowSurrogate(text[i + 1]) {
                        i = i + 2
                    } else {
                        i = i + 1
                    }
                }
            }
            return tokens
        }
    }

    public func SetQuestionLogits(questionId string, logitsBySemanticKey map[string, float64]) {
        semanticLogits[questionId] = logitsBySemanticKey
    }

    public func SetQuestionLabelMass(questionId string, labelMass float64) {
        questionLabelMass[questionId] = labelMass
    }

    public func ScoreBatch(batch PlannedPromptBatch, request DecisionRequest) BatchScoreResult {
        return ScoreBatch(batch, request, CancellationToken.None)
    }

    public func ScoreBatch(
        batch PlannedPromptBatch,
        request DecisionRequest,
        cancellationToken CancellationToken
    ) BatchScoreResult {
        cancellationToken.ThrowIfCancellationRequested()
        if contextWindowTokens > 0 && batch.Branches.Length > 0 {
            let prefixTok = CountTokens(batch.SharedPrefix, batch.AddSpecialPrefixTokens, true)
            var maxTotal = prefixTok
            for i in 0 ... batch.Branches.Length {
                let total = prefixTok + CountTokens(batch.Branches[i].QuestionSuffix, false, true)
                if total > maxTotal {
                    maxTotal = total
                }
            }
            if maxTotal > contextWindowTokens {
                throw StateTooLargeException(contextWindowTokens, maxTotal)
            }
        }
        LastPlannedBatch = batch
        let branchCount = batch.Branches.Length
        let results = [branchCount]BranchLogitResult

        var totalInput = 0
        var totalCached = 0

        for bIdx in 0 ... branchCount {
            cancellationToken.ThrowIfCancellationRequested()
            let branch = batch.Branches[bIdx]
            let labelCount = branch.Labels.Length
            let logits = [labelCount]float64

            var configuredMap map[string, float64]? = nil
            if semanticLogits.TryGetValue(branch.QuestionId, out let foundMap) {
                configuredMap = foundMap
            }

            for i in 0 ... labelCount {
                let binding = branch.Labels[i]
                var baseLogit = 0.0
                if let m = configuredMap {
                    if m.TryGetValue(binding.SemanticKey, out let v) {
                        baseLogit = v
                    }
                } else {
                    // Default decreasing logits by original position if not explicitly configured
                    baseLogit = float64(labelCount - i)
                }

                // Optional position bias on the first presented option slot ("A" / "0") or per-slot bias vector
                if i == 0 && PositionBiasFirstSlot != 0.0 {
                    baseLogit = baseLogit + PositionBiasFirstSlot
                }
                if i < SlotPositionBiases.Length {
                    baseLogit = baseLogit + SlotPositionBiases[i]
                }

                logits[i] = baseLogit
            }

            var mass = DefaultLabelMass
            if questionLabelMass.TryGetValue(branch.QuestionId, out let customMass) {
                mass = customMass
            }

            let inTokens = SimulatedSharedPrefixTokens + SimulatedSuffixTokens
            let cached = if bIdx == 0 {
                0
            } else {
                SimulatedSharedPrefixTokens
            }
            totalInput = totalInput + inTokens
            totalCached = totalCached + cached

            let res = BranchLogitResult()
            res.QuestionId = branch.QuestionId
            res.PermutationIndex = branch.PermutationIndex
            res.LabelLogits = logits
            res.ObservedLabelMass = mass
            res.InputTokens = inTokens
            res.CachedTokens = cached
            results[bIdx] = res
        }

        let batchRes = BatchScoreResult()
        batchRes.ModelVersion = ModelVersion
        batchRes.BranchResults = results
        batchRes.TotalInputTokens = totalInput
        batchRes.TotalCachedTokens = totalCached
        return batchRes
    }

    public func ScoreBatchAsync(
        batch PlannedPromptBatch,
        request DecisionRequest,
        cancellationToken CancellationToken = default(CancellationToken)
    ) Task[BatchScoreResult] {
        if cancellationToken.IsCancellationRequested {
            return Task.FromCanceled[BatchScoreResult](cancellationToken)
        }
        return Task.FromResult[BatchScoreResult](ScoreBatch(batch, request, cancellationToken))
    }
}
