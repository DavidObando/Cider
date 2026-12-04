package Cider.Tests

import Cider
import System
import Xunit

public class DecisionPrimitivesTests {
    @Fact
    public func ChoiceConfidence_UniformDistribution_ReturnsZero() {
        Assert.Equal(0.0, DecisionMath.ChoiceConfidence(0.5, 2), 6)
        Assert.Equal(0.0, DecisionMath.ChoiceConfidence(0.25, 4), 6)
        Assert.Equal(0.0, DecisionMath.ChoiceConfidence(0.1, 10), 6)
        Assert.Equal(0.0, DecisionMath.ChoiceConfidence(0.05, 4), 6)
    }

    @Fact
    public func ChoiceConfidence_CertainDistribution_ReturnsOne() {
        Assert.Equal(1.0, DecisionMath.ChoiceConfidence(1.0, 1), 6)
        Assert.Equal(1.0, DecisionMath.ChoiceConfidence(1.0, 2), 6)
        Assert.Equal(1.0, DecisionMath.ChoiceConfidence(1.0, 4), 6)
    }

    @Fact
    public func ChoiceConfidence_JevReferencePairs_MatchFormula() {
        Assert.Equal(0.50, DecisionMath.ChoiceConfidence(0.75, 2), 6)
        Assert.Equal(0.55, DecisionMath.ChoiceConfidence(0.70, 3), 6)
        Assert.Equal(0.40, DecisionMath.ChoiceConfidence(0.55, 4), 6)
        Assert.Equal(0.75, DecisionMath.ChoiceConfidence(0.80, 5), 6)
    }

    @Fact
    public func Softmax_NormalizesLogitsWithTemperature() {
        let logits = []float64{2.0, 0.0}

        let probs = DecisionMath.Softmax(logits, 1.0)
        Assert.Equal(1.0, probs[0] + probs[1], 6)
        Assert.True(probs[0] > 0.88)
        Assert.True(probs[1] < 0.12)

        let cooler = DecisionMath.Softmax(logits, 0.5)
        let warmer = DecisionMath.Softmax(logits, 2.0)
        Assert.True(cooler[0] > probs[0])
        Assert.True(warmer[0] < probs[0])
    }

    @Fact
    public func Softmax_ExtremeAndEdgeCaseLogits_RemainsNumericallyStable() {
        let extreme = DecisionMath.Softmax([]float64{1000.0, -1000.0, -1000.0}, 1.0)
        Assert.Equal(3, extreme.Length)
        Assert.False(Double.IsNaN(extreme[0]))
        Assert.False(Double.IsNaN(extreme[1]))
        Assert.Equal(1.0, extreme[0], 6)
        Assert.Equal(0.0, extreme[1], 6)
        Assert.Equal(0.0, extreme[2], 6)

        let equalHigh = DecisionMath.Softmax([]float64{1000.0, 1000.0, 1000.0, 1000.0}, 1.0)
        for i in 0 ... equalHigh.Length {
            Assert.Equal(0.25, equalHigh[i], 6)
        }

        let equalLow = DecisionMath.Softmax([]float64{-1000.0, -1000.0, -1000.0, -1000.0}, 1.0)
        for i in 0 ... equalLow.Length {
            Assert.Equal(0.25, equalLow[i], 6)
        }

        let single = DecisionMath.Softmax([]float64{42.5}, 1.0)
        Assert.Equal(1, single.Length)
        Assert.Equal(1.0, single[0], 6)

        let empty = DecisionMath.Softmax([]float64{}, 1.0)
        Assert.Equal(0, empty.Length)
    }

    @Fact
    public func ExpectedScore_And_ScoreConfidence_ComputeExpectedValues() {
        let probs = []float64{0.05, 0.15, 0.80}

        let score = DecisionMath.ExpectedScore(probs)
        let conf = DecisionMath.ScoreConfidence(probs)

        Assert.Equal(1.75, score, 6)
        Assert.Equal(0.625, conf, 6)

        let bimodal2 = []float64{0.5, 0.5}
        Assert.Equal(0.5, DecisionMath.ExpectedScore(bimodal2), 6)
        Assert.Equal(0.0, DecisionMath.ScoreConfidence(bimodal2), 6)

        let bimodal4 = []float64{0.5, 0.0, 0.0, 0.5}
        Assert.Equal(1.5, DecisionMath.ExpectedScore(bimodal4), 6)
        Assert.Equal(0.0, DecisionMath.ScoreConfidence(bimodal4), 6)

        let concentrated = []float64{0.0, 0.0, 1.0, 0.0}
        Assert.Equal(2.0, DecisionMath.ExpectedScore(concentrated), 6)
        Assert.Equal(1.0, DecisionMath.ScoreConfidence(concentrated), 6)
    }

    @Fact
    public func EntropyConfidence_TopProbability_LogSumExp_And_ComputeLabelMass_WorkCorrectly() {
        let uniform = []float64{0.25, 0.25, 0.25, 0.25}
        let oneHot = []float64{0.0, 1.0, 0.0, 0.0}
        Assert.Equal(0.0, DecisionMath.EntropyConfidence(uniform), 6)
        Assert.Equal(1.0, DecisionMath.EntropyConfidence(oneHot), 6)
        Assert.Equal(1.0, DecisionMath.EntropyConfidence([]float64{1.0}), 6)

        let (bestIdx, bestProb) = DecisionMath.TopProbability([]float64{0.15, 0.65, 0.20})
        Assert.Equal(1, bestIdx)
        Assert.Equal(0.65, bestProb, 6)

        let (tieIdx, tieProb) = DecisionMath.TopProbability([]float64{0.5, 0.5})
        Assert.Equal(0, tieIdx)
        Assert.Equal(0.5, tieProb, 6)

        let lse = DecisionMath.LogSumExp([]float64{1000.0, 1000.0})
        Assert.Equal(1000.0 + Math.Log(2.0), lse, 6)
        Assert.True(Double.IsNegativeInfinity(DecisionMath.LogSumExp([]float64{})))

        let labelLogits = []float64{2.0, 1.0}
        let labelLse = DecisionMath.LogSumExp(labelLogits)
        Assert.Equal(1.0, DecisionMath.ComputeLabelMass(labelLogits, labelLse), 6)
        Assert.Equal(0.5, DecisionMath.ComputeLabelMass(labelLogits, labelLse + Math.Log(2.0)), 6)
        Assert.Equal(0.0, DecisionMath.ComputeLabelMass([]float64{}, labelLse), 6)
    }

    @Fact
    public func NoulPrimitives_Binary_Permuted_And_RatingDigits_WorkCorrectly() {
        let pEqual = DecisionMath.NoulFromBinaryLogits(1.0, 1.0, 1.0)
        Assert.Equal(0.5, pEqual, 6)

        let pTrueHigh = DecisionMath.NoulFromBinaryLogits(2.0, 0.0, 1.0)
        Assert.Equal(1.0 / (1.0 + Math.Exp(-2.0)), pTrueHigh, 6)

        let biasedForward = DecisionMath.NoulFromBinaryLogits(2.5, 1.0, 1.0)
        Assert.True(biasedForward > 0.80)
        let permutedUnbiased = DecisionMath.NoulFromPermutedLogits(2.5, 1.0, 1.0, 2.5, 1.0)
        Assert.Equal(0.5, permutedUnbiased, 6)

        let minDigits = []float64{100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}
        let midDigits = []float64{0.0, 0.0, 0.0, 0.0, 100.0, 0.0, 0.0, 0.0, 0.0}
        let maxDigits = []float64{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 100.0}

        Assert.Equal(0.01, DecisionMath.NoulFromRatingDigits(minDigits, 1.0), 6)
        Assert.Equal(0.50, DecisionMath.NoulFromRatingDigits(midDigits, 1.0), 6)
        Assert.Equal(0.99, DecisionMath.NoulFromRatingDigits(maxDigits, 1.0), 6)
    }

    @Fact
    public func CalibrationMetrics_And_FitTemperature_ImproveNllAndEceOnOverconfidentLogits() {
        Assert.Equal(0.0, DecisionMath.BrierScore([]float64{1.0, 0.0}, []bool{true, false}), 6)
        Assert.Equal(0.25, DecisionMath.BrierScore([]float64{0.5, 0.5}, []bool{true, false}), 6)

        Assert.Equal(0.0, DecisionMath.NegativeLogLikelihood([]float64{1.0, 1.0}), 6)
        Assert.Equal(Math.Log(2.0), DecisionMath.NegativeLogLikelihood([]float64{0.5, 0.5}), 6)

        let overConf = []float64{1.0, 1.0}
        let outcomes = []bool{true, false}
        Assert.Equal(0.5, DecisionMath.ExpectedCalibrationError(overConf, outcomes, 10), 6)

        let logitRows = [][]float64{
            []float64{3.0, 0.0},
            []float64{3.0, 0.0},
            []float64{3.0, 0.0},
            []float64{3.0, 0.0},
            []float64{0.0, 3.0},
            []float64{0.0, 3.0},
            []float64{0.0, 3.0},
            []float64{0.0, 3.0}
        }
        let goldIndices = []int32{0, 0, 0, 1, 1, 1, 1, 0}
        let correctFlags = []bool{true, true, true, false, true, true, true, false}

        let rawGoldProbs = [8]float64
        let rawConfs = [8]float64
        for i in 0 ... 8 {
            let p = DecisionMath.Softmax(logitRows[i], 1.0)
            rawGoldProbs[i] = p[goldIndices[i]]
            let (_, topP) = DecisionMath.TopProbability(p)
            rawConfs[i] = topP
        }
        let nllBefore = DecisionMath.NegativeLogLikelihood(rawGoldProbs)
        let eceBefore = DecisionMath.ExpectedCalibrationError(rawConfs, correctFlags, 10)

        let fittedTemp = DecisionMath.FitTemperature(logitRows, goldIndices, 0.1, 5.0, 100)
        Assert.True(fittedTemp > 1.5)

        let calGoldProbs = [8]float64
        let calConfs = [8]float64
        for i in 0 ... 8 {
            let p = DecisionMath.Softmax(logitRows[i], fittedTemp)
            calGoldProbs[i] = p[goldIndices[i]]
            let (_, topP) = DecisionMath.TopProbability(p)
            calConfs[i] = topP
        }
        let nllAfter = DecisionMath.NegativeLogLikelihood(calGoldProbs)
        let eceAfter = DecisionMath.ExpectedCalibrationError(calConfs, correctFlags, 10)

        Assert.True(nllAfter < nllBefore)
        Assert.True(eceAfter < eceBefore)
    }

    @Fact
    public func ErrorDetectionAuroc_RiskCoverageAurc_And_MonotoneTemperatureInvariance() {
        // Perfect separation: all correct items have higher confidence than incorrect items
        let perfectConfs = []float64{0.95, 0.90, 0.85, 0.40}
        let perfectCorrect = []bool{true, true, true, false}
        Assert.Equal(1.0, DecisionMath.ErrorDetectionAuroc(perfectConfs, perfectCorrect), 6)
        // Risks at coverage k=1,2,3 are 0.0; at k=4 risk is 1/4 = 0.25 -> mean AURC = 0.25 / 4 = 0.0625
        Assert.Equal(0.0625, DecisionMath.RiskCoverageAurc(perfectConfs, perfectCorrect), 6)

        let (cov80, acc80) = DecisionMath.SelectiveAccuracyAtConfidence(perfectConfs, perfectCorrect, 0.80)
        Assert.Equal(0.75, cov80, 6)
        Assert.Equal(1.0, acc80, 6)

        // Inverted separation: wrong answer is most confident
        let invertedConfs = []float64{0.99, 0.70, 0.60, 0.50}
        let invertedCorrect = []bool{false, true, true, true}
        Assert.Equal(0.0, DecisionMath.ErrorDetectionAuroc(invertedConfs, invertedCorrect), 6)
        // Risks at k=1..4: 1/1, 1/2, 1/3, 1/4 -> mean = (1 + 0.5 + 0.333333 + 0.25) / 4 = 25/48
        Assert.Equal(25.0 / 48.0, DecisionMath.RiskCoverageAurc(invertedConfs, invertedCorrect), 6)

        // Tied confidences yield 0.5 AUROC and order-independent AURC
        let tiedConfs = []float64{0.75, 0.75, 0.75, 0.75}
        let tiedCorrect = []bool{true, false, true, false}
        Assert.Equal(0.5, DecisionMath.ErrorDetectionAuroc(tiedConfs, tiedCorrect), 6)
        Assert.Equal(0.5, DecisionMath.RiskCoverageAurc(tiedConfs, tiedCorrect), 6)

        // Monotone temperature scaling invariant (Issue #7 item 5):
        // Single-parameter temperature scaling changes ECE and Brier, but cannot change AUROC or AURC
        let binaryLogits = [][]float64{
            []float64{3.2, 0.0},
            []float64{2.6, 0.0},
            []float64{2.1, 0.0},
            []float64{1.7, 0.0},
            []float64{1.2, 0.0},
            []float64{0.6, 0.0}
        }
        let outcomes = []bool{true, true, false, true, false, false}

        let confsT1 = [binaryLogits.Length]float64
        let confsT3 = [binaryLogits.Length]float64
        for i in 0 ... binaryLogits.Length {
            let (_, p1) = DecisionMath.TopProbability(DecisionMath.Softmax(binaryLogits[i], 1.0))
            let (_, p3) = DecisionMath.TopProbability(DecisionMath.Softmax(binaryLogits[i], 3.0))
            confsT1[i] = p1
            confsT3[i] = p3
        }

        let eceT1 = DecisionMath.ExpectedCalibrationError(confsT1, outcomes, 5)
        let eceT3 = DecisionMath.ExpectedCalibrationError(confsT3, outcomes, 5)
        Assert.NotEqual(eceT1, eceT3)

        let aurocT1 = DecisionMath.ErrorDetectionAuroc(confsT1, outcomes)
        let aurocT3 = DecisionMath.ErrorDetectionAuroc(confsT3, outcomes)
        Assert.Equal(aurocT1, aurocT3, 12)

        let aurcT1 = DecisionMath.RiskCoverageAurc(confsT1, outcomes)
        let aurcT3 = DecisionMath.RiskCoverageAurc(confsT3, outcomes)
        Assert.Equal(aurcT1, aurcT3, 12)
    }

    @Fact
    public func LabelPriorBias_And_FitPlattScaling_CorrectShiftedLogitPriors() {
        // 1. EstimateLabelPriorBias + SoftmaxWithBias removes template label-token priors
        let nullLogitRows = [][]float64{[]float64{1.5, 0.3, -0.4, -1.4}, []float64{1.7, 0.1, -0.2, -1.6}}
        let priorBiases = DecisionMath.EstimateLabelPriorBias(nullLogitRows)
        Assert.Equal(4, priorBiases.Length)
        Assert.Equal(1.6, priorBiases[0], 6)
        Assert.Equal(0.2, priorBiases[1], 6)
        Assert.Equal(-0.3, priorBiases[2], 6)
        Assert.Equal(-1.5, priorBiases[3], 6)

        let meanNullLogits = []float64{1.6, 0.2, -0.3, -1.5}
        let debiasedUniform = DecisionMath.SoftmaxWithBias(meanNullLogits, 1.0, priorBiases)
        for k in 0 ... 4 {
            Assert.Equal(0.25, debiasedUniform[k], 6)
        }

        // 2. FitPlattScaling corrects both a heavy "Yes" prior bias (+2.0) and temperature scaling
        let trueLogits = []float64{0.8, 1.1, 1.4, 3.0, 3.3, 3.6}
        let falseLogits = []float64{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}
        let outcomes = []bool{false, false, false, true, true, true}

        // Without bias correction, all 6 items have trueLogit > falseLogit so P(true) > 0.5 for every item (50% accuracy)
        var uncalibratedCorrect = 0
        for i in 0 ... outcomes.Length {
            let p = DecisionMath.NoulFromBinaryLogits(trueLogits[i], falseLogits[i], 1.0, 0.0)
            if (p >= 0.5) == outcomes[i] {
                uncalibratedCorrect = uncalibratedCorrect + 1
            }
        }
        Assert.Equal(3, uncalibratedCorrect)

        let (fittedTemp, fittedBias) = DecisionMath.FitPlattScaling(
            trueLogits,
            falseLogits,
            outcomes,
            0.05,
            5.0,
            4.0,
            50
        )
        Assert.True(fittedBias > 1.5 && fittedBias < 2.9)

        var calibratedCorrect = 0
        for i in 0 ... outcomes.Length {
            let p = DecisionMath.NoulFromBinaryLogits(trueLogits[i], falseLogits[i], fittedTemp, fittedBias)
            if (p >= 0.5) == outcomes[i] {
                calibratedCorrect = calibratedCorrect + 1
            }
        }
        Assert.Equal(6, calibratedCorrect)
    }

    @Fact
    public func ScoreConfidence_LargeArray_DoesNotOverflowDenominator() {
        // n = 46341 is the smallest length whose square (2147488281) overflows int32. A uniform
        // distribution over that many levels has its mode at index 0 and MAD_mode = (n - 1) / 2, so
        // 1 - N * MAD_mode / floor(N^2 / 4) is negative and clamps to 0.0. The int32 overflow made the
        // denominator negative (short-circuiting to 1.0), so asserting 0.0 pins the float64 fix.
        let n = 46341
        let p = 1.0 / float64(n)
        let probs = [n]float64
        for i in 0 ... n {
            probs[i] = p
        }

        Assert.Equal(0.0, DecisionMath.ScoreConfidence(probs), 6)
    }

    @Fact
    public func ErrorDetectionAuroc_MixedTies_UsesAveragedRanks() {
        // The tied correct/incorrect pair (0.5) contributes 0.5; the other three pairs concord.
        // Sorted ranks: 0.1 -> 1, {0.5, 0.5} -> 2.5 each, 0.9 -> 4, so U = (4 + 2.5) - 2*3/2 = 3.5.
        let confs = []float64{0.9, 0.5, 0.5, 0.1}
        let correct = []bool{true, true, false, false}
        Assert.Equal(0.875, DecisionMath.ErrorDetectionAuroc(confs, correct), 6)
    }

    @Fact
    public func ErrorDetectionAuroc_LargeDataset_UsesSortedRanksAtScale() {
        // Two tie groups (25000 correct at 0.9, 25000 incorrect at 0.1) give perfect separation.
        // This exercises the sorted-rank path at a scale where the old pairwise O(n^2) scan was slow.
        let n = 50000
        let confs = [n]float64
        let correct = [n]bool
        for i in 0 ... n {
            if i < n / 2 {
                confs[i] = 0.9
                correct[i] = true
            } else {
                confs[i] = 0.1
                correct[i] = false
            }
        }

        Assert.Equal(1.0, DecisionMath.ErrorDetectionAuroc(confs, correct), 6)
    }

    @Fact
    public func RiskCoverageAurc_LargeDataset_UsesSortedOrderAtScale() {
        // Exercise the O(n log n) descending sort at n = 50000 with an order-sensitive split
        // (stored ascending, higher half correct, lower half wrong) plus tie-group averaging.
        let n = 50000
        let half = n / 2

        let separatedConfs = [n]float64
        let topHalfCorrect = [n]bool
        for i in 0 ... n {
            separatedConfs[i] = float64(i) / float64(n)
            topHalfCorrect[i] = i >= half
        }
        var expectedSumRisk = 0.0
        for k in 1 ... half + 1 {
            expectedSumRisk = expectedSumRisk + float64(k) / float64(half + k)
        }
        let expectedSeparatedAurc = expectedSumRisk / float64(n)
        Assert.Equal(expectedSeparatedAurc, DecisionMath.RiskCoverageAurc(separatedConfs, topHalfCorrect), 10)

        let tiedConfs = [n]float64
        let halfRight = [n]bool
        for i in 0 ... n {
            tiedConfs[i] = 0.5
            halfRight[i] = i % 2 == 0
        }
        Assert.Equal(0.5, DecisionMath.RiskCoverageAurc(tiedConfs, halfRight), 6)
    }

    @Fact
    public func ErrorDetectionAuroc_And_RiskCoverageAurc_TerminateCleanlyOnNaNAndInfinity() {
        let confs = []float64{Double.NaN, 0.8, Double.PositiveInfinity, Double.NegativeInfinity, Double.NaN, 0.2}
        let correct = []bool{false, true, true, false, true, false}

        let auroc = DecisionMath.ErrorDetectionAuroc(confs, correct)
        Assert.False(Double.IsNaN(auroc))
        Assert.True(auroc >= 0.0 && auroc <= 1.0)

        let aurc = DecisionMath.RiskCoverageAurc(confs, correct)
        Assert.False(Double.IsNaN(aurc))
        Assert.True(aurc >= 0.0 && aurc <= 1.0)
    }
}
