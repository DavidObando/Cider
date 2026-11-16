package Cider

import System
import System.Collections.Generic

// Programmable in-memory ILogitBackend for deterministic unit testing, calibration fitting,
// permutation-invariance testing, and low-label-mass fault injection.
public class DeterministicLogitBackend : ILogitBackend {
    public var ModelVersion string = "cider-deterministic-1.0"
    public var DefaultLabelMass float64 = 0.99
    public var PositionBiasFirstSlot float64 = 0.0
    public var SlotPositionBiases[]float64 = []float64{}
    public var SimulatedSharedPrefixTokens int32 = 64
    public var SimulatedSuffixTokens int32 = 16

    private let semanticLogits map[string, map[string, float64]] = map[string, map[string, float64]]{}
    private let questionLabelMass map[string, float64] = map[string, float64]{}
    public var LastPlannedBatch PlannedPromptBatch? = nil

    public func (ILogitBackend) Name() string -> "deterministic"

    public func SetQuestionLogits(questionId string, logitsBySemanticKey map[string, float64]) {
        semanticLogits[questionId] = logitsBySemanticKey
    }

    public func SetQuestionLabelMass(questionId string, labelMass float64) {
        questionLabelMass[questionId] = labelMass
    }

    public func (ILogitBackend) ScoreBatch(batch PlannedPromptBatch, request DecisionRequest) BatchScoreResult {
        LastPlannedBatch = batch
        let branchCount = batch.Branches.Length
        let results = [branchCount]BranchLogitResult

        var totalInput = 0
        var totalCached = 0

        for bIdx in 0 ... branchCount {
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
}
