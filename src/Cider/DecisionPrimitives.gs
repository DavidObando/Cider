package Cider

import System

// Core System One decision primitive kinds supported by Cider.
public enum QuestionKind {
    Choice,
    Score,
    Noul
}

// Confidence and calibration math for System One decision distributions.
public shared class DecisionMath {
    // Computes Jev 1.13 Choice confidence: (n * pMax - 1) / (n - 1), clamped to [0, 1].
    // Returns 1.0 when n <= 1.
    public func ChoiceConfidence(pMax float64, optionCount int32) float64 {
        if optionCount <= 1 {
            return 1.0
        }
        let n = float64(optionCount)
        let raw = (n * pMax - 1.0) / (n - 1.0)
        return Math.Clamp(raw, 0.0, 1.0)
    }

    // Computes normalized Shannon entropy confidence: 1 - H(p) / ln(N), clamped to [0, 1].
    // Returns 1.0 when probabilities.Length <= 1.
    public func EntropyConfidence(probabilities[]float64) float64 {
        let n = probabilities.Length
        if n <= 1 {
            return 1.0
        }

        var entropy = 0.0
        for i in 0 ... n {
            let p = probabilities[i]
            if p > 1e-15 {
                entropy = entropy - p * Math.Log(p)
            }
        }

        let maxEntropy = Math.Log(float64(n))
        if maxEntropy <= 0.0 {
            return 1.0
        }

        return Math.Clamp(1.0 - entropy / maxEntropy, 0.0, 1.0)
    }

    // Returns the (index, probability) of the highest probability entry (ties won by lowest index).
    public func TopProbability(probabilities[]float64)(index int32, probability float64) {
        let count = probabilities.Length
        if count == 0 {
            return 0, 0.0
        }

        var bestIndex = 0
        var bestProb = probabilities[0]
        for i in 1 ... count {
            if probabilities[i] > bestProb {
                bestProb = probabilities[i]
                bestIndex = i
            }
        }
        return bestIndex, bestProb
    }

    // Computes numerically stable log-sum-exp: max + ln(sum(exp(x_i - max))).
    // Returns Double.NegativeInfinity when logits is empty.
    public func LogSumExp(logits[]float64) float64 {
        let count = logits.Length
        if count == 0 {
            return Double.NegativeInfinity
        }

        var maxVal = logits[0]
        for i in 1 ... count {
            if logits[i] > maxVal {
                maxVal = logits[i]
            }
        }

        if Double.IsNegativeInfinity(maxVal) {
            return Double.NegativeInfinity
        }
        if Double.IsPositiveInfinity(maxVal) {
            return Double.PositiveInfinity
        }

        var sum = 0.0
        for i in 0 ... count {
            sum = sum + Math.Exp(logits[i] - maxVal)
        }
        return maxVal + Math.Log(sum)
    }

    // Computes probability mass allocated to permitted label tokens relative to full vocabulary log-sum-exp.
    public func ComputeLabelMass(labelLogits[]float64, fullVocabLogSumExp float64) float64 {
        if labelLogits.Length == 0 {
            return 0.0
        }
        if Double.IsNaN(fullVocabLogSumExp) || Double.IsInfinity(fullVocabLogSumExp) {
            return 1.0
        }

        let labelLse = LogSumExp(labelLogits)
        if Double.IsNegativeInfinity(labelLse) {
            return 0.0
        }

        let mass = Math.Exp(labelLse - fullVocabLogSumExp)
        if Double.IsNaN(mass) {
            return 1.0
        }
        return Math.Clamp(mass, 0.0, 1.0)
    }

    // Computes numerically stable temperature-scaled softmax over raw logits.
    public func Softmax(logits[]float64, temperature float64)[]float64 {
        return SoftmaxWithBias(logits, temperature, nil)
    }

    // Computes numerically stable temperature-scaled softmax after subtracting optional per-label prior biases.
    public func SoftmaxWithBias(logits[]float64, temperature float64, labelBiases[]?float64 = nil)[]float64 {
        let count = logits.Length
        let result = [count]float64
        if count == 0 {
            return result
        }

        let effTemp = if temperature > 0.0 && !Double.IsNaN(temperature) && !Double.IsInfinity(temperature) {
            temperature
        } else {
            1.0
        }

        // For effTemp > 1.0, scale operands before subtracting so large finite logits/biases
        // (e.g. biases = [1e308, -1e308], T = 1e308) do not overflow before division reduces magnitude.
        // For effTemp <= 1.0, subtract max shifted logit before dividing so subnormal temperatures
        // (where 1.0 / T overflows to +Infinity) yield finite argmax probabilities instead of NaN.
        if effTemp > 1.0 {
            let scaled = [count]float64
            var maxScaled = Double.NegativeInfinity
            for i in 0 ... count {
                var bias = 0.0
                if let biases = labelBiases && i < biases.Length {
                    bias = biases[i]
                }
                let s = (logits[i] / effTemp) - (bias / effTemp)
                scaled[i] = s
                if s > maxScaled {
                    maxScaled = s
                }
            }

            var sum = 0.0
            for i in 0 ... count {
                let diff = if scaled[i] == maxScaled {
                    0.0
                } else {
                    scaled[i] - maxScaled
                }
                let expVal = Math.Exp(diff)
                result[i] = expVal
                sum = sum + expVal
            }

            if sum > 0.0 {
                for i in 0 ... count {
                    result[i] = result[i] / sum
                }
            }
            return result
        }

        let shifted = [count]float64
        var maxShifted = Double.NegativeInfinity
        for i in 0 ... count {
            var bias = 0.0
            if let biases = labelBiases && i < biases.Length {
                bias = biases[i]
            }
            let s = logits[i] - bias
            shifted[i] = s
            if s > maxShifted {
                maxShifted = s
            }
        }

        var sum = 0.0
        for i in 0 ... count {
            let diff = if shifted[i] == maxShifted {
                0.0
            } else {
                shifted[i] - maxShifted
            }
            let scaledDiff = if diff == 0.0 {
                0.0
            } else {
                diff / effTemp
            }
            let expVal = Math.Exp(scaledDiff)
            result[i] = expVal
            sum = sum + expVal
        }

        if sum > 0.0 {
            for i in 0 ... count {
                result[i] = result[i] / sum
            }
        }
        return result
    }

    // Estimates a zero-mean per-label prior bias vector from content-free or permutation-balanced logit rows.
    public func EstimateLabelPriorBias(logitRows[][]float64)[]float64 {
        if logitRows.Length == 0 {
            return []float64{}
        }

        let labelCount = logitRows[0].Length
        if labelCount == 0 {
            return []float64{}
        }

        let colSums = [labelCount]float64
        var validRows = 0
        for r in 0 ... logitRows.Length {
            let row = logitRows[r]
            if row.Length >= labelCount {
                for k in 0 ... labelCount {
                    colSums[k] = colSums[k] + row[k]
                }
                validRows = validRows + 1
            }
        }

        let biases = [labelCount]float64
        if validRows == 0 {
            return biases
        }

        var meanSum = 0.0
        for k in 0 ... labelCount {
            biases[k] = colSums[k] / float64(validRows)
            meanSum = meanSum + biases[k]
        }

        let grandMean = meanSum / float64(labelCount)
        for k in 0 ... labelCount {
            biases[k] = biases[k] - grandMean
        }
        return biases
    }

    // Computes probability-weighted expected rubric score over 0..N-1 levels.
    public func ExpectedScore(probabilities[]float64) float64 {
        var expected = 0.0
        for i in 0 ... probabilities.Length {
            expected = expected + float64(i) * probabilities[i]
        }
        return expected
    }

    // Computes Jev 1.13 Score confidence: 1 - N * MAD_mode / floor(N^2 / 4).
    public func ScoreConfidence(probabilities[]float64) float64 {
        let n = probabilities.Length
        if n <= 1 {
            return 1.0
        }

        var modeIndex = 0
        var modeProb = probabilities[0]
        for i in 1 ... n {
            if probabilities[i] > modeProb {
                modeProb = probabilities[i]
                modeIndex = i
            }
        }

        var madMode = 0.0
        for i in 0 ... n {
            let dist = Math.Abs(float64(i - modeIndex))
            madMode = madMode + probabilities[i] * dist
        }

        let denom = Math.Floor(float64(n) * float64(n) / 4.0)
        if denom <= 0.0 {
            return 1.0
        }

        let raw = 1.0 - (float64(n) * madMode) / denom
        return Math.Clamp(raw, 0.0, 1.0)
    }

    // Computes p(true) from binary (true, false) logits at the given temperature and optional logit bias.
    public func NoulFromBinaryLogits(
        trueLogit float64,
        falseLogit float64,
        temperature float64,
        logitBias float64 = 0.0
    ) float64 {
        let probs = Softmax([]float64{trueLogit - logitBias, falseLogit}, temperature)
        return probs[0]
    }

    // Computes 2-permutation bias-canceled Noul probability from forward (true/false) and reverse (false/true) passes.
    public func NoulFromPermutedLogits(
        forwardTrueLogit float64,
        forwardFalseLogit float64,
        reverseTrueLogit float64,
        reverseFalseLogit float64,
        temperature float64,
        logitBias float64 = 0.0
    ) float64 {
        let pForward = NoulFromBinaryLogits(forwardTrueLogit, forwardFalseLogit, temperature, logitBias)
        let pReverse = NoulFromBinaryLogits(reverseTrueLogit, reverseFalseLogit, temperature, logitBias)
        return 0.5 * (pForward + pReverse)
    }

    // Implements Simple-Jev v1 9-level Noul scoring over digit tokens '1'..'9'.
    public func NoulFromRatingDigits(digitLogits[]float64, temperature float64) float64 {
        if digitLogits.Length == 0 {
            return 0.5
        }
        let probs = Softmax(digitLogits, temperature)
        var r = 0.0
        for i in 0 ... probs.Length {
            r = r + probs[i] * float64(i + 1)
        }
        let mapped = 0.01 + (r / 10.0 - 0.1) * (0.98 / 0.80)
        return Math.Clamp(mapped, 0.01, 0.99)
    }

    // Computes mean squared Brier score: mean((p_i - y_i)^2).
    public func BrierScore(predictedProbabilities[]float64, actualOutcomes[]bool) float64 {
        let n = Math.Min(predictedProbabilities.Length, actualOutcomes.Length)
        if n == 0 {
            return 0.0
        }

        var sumSq = 0.0
        for i in 0 ... n {
            let target = if actualOutcomes[i] {
                1.0
            } else {
                0.0
            }
            let diff = predictedProbabilities[i] - target
            sumSq = sumSq + diff * diff
        }
        return sumSq / float64(n)
    }

    // Computes mean negative log-likelihood: mean(-ln(clamp(p_i, 1e-15, 1.0))).
    public func NegativeLogLikelihood(goldProbabilities[]float64) float64 {
        let count = goldProbabilities.Length
        if count == 0 {
            return 0.0
        }

        var sumNll = 0.0
        for i in 0 ... count {
            let clamped = Math.Clamp(goldProbabilities[i], 1e-15, 1.0)
            sumNll = sumNll - Math.Log(clamped)
        }
        return sumNll / float64(count)
    }

    // Computes equal-width bin Expected Calibration Error (ECE) over [0, 1].
    public func ExpectedCalibrationError(confidences[]float64, correct[]bool, numBins int32 = 10) float64 {
        let n = Math.Min(confidences.Length, correct.Length)
        if n == 0 {
            return 0.0
        }

        let bins = if numBins > 0 {
            numBins
        } else {
            10
        }
        let binCounts = [bins]int32
        let binConfSums = [bins]float64
        let binAccSums = [bins]float64

        for i in 0 ... n {
            let conf = Math.Clamp(confidences[i], 0.0, 1.0)
            var b = int32(Math.Floor(conf * float64(bins)))
            if b >= bins {
                b = bins - 1
            }
            if b < 0 {
                b = 0
            }
            binCounts[b] = binCounts[b] + 1
            binConfSums[b] = binConfSums[b] + conf
            if correct[i] {
                binAccSums[b] = binAccSums[b] + 1.0
            }
        }

        var ece = 0.0
        let total = float64(n)
        for b in 0 ... bins {
            if binCounts[b] > 0 {
                let countB = float64(binCounts[b])
                let avgConf = binConfSums[b] / countB
                let avgAcc = binAccSums[b] / countB
                ece = ece + (countB / total) * Math.Abs(avgAcc - avgConf)
            }
        }
        return ece
    }

    // Finds the temperature T in [minTemp, maxTemp] that minimizes multiclass NLL via grid + golden-section search.
    public func FitTemperature(
        logitRows[][]float64,
        goldIndices[]int32,
        minTemp float64 = 0.05,
        maxTemp float64 = 5.0,
        steps int32 = 100
    ) float64 {
        let n = Math.Min(logitRows.Length, goldIndices.Length)
        if n == 0 {
            return 1.0
        }

        let lo = if minTemp > 1e-4 {
            minTemp
        } else {
            1e-4
        }
        let hi = if maxTemp > lo {
            maxTemp
        } else {
            lo
        }
        if hi <= lo {
            return lo
        }

        let gridSteps = if steps > 2 {
            steps
        } else {
            20
        }
        var bestK = 0
        var bestTemp = lo
        var bestNll = EvaluateTemperatureNll(logitRows, goldIndices, n, lo)

        for k in 1 ... gridSteps + 1 {
            let t = lo + (hi - lo) * (float64(k) / float64(gridSteps))
            let nll = EvaluateTemperatureNll(logitRows, goldIndices, n, t)
            if nll < bestNll {
                bestNll = nll
                bestTemp = t
                bestK = k
            }
        }

        let leftK = if bestK > 0 {
            bestK - 1
        } else {
            0
        }
        let rightK = if bestK < gridSteps {
            bestK + 1
        } else {
            gridSteps
        }
        var a = lo + (hi - lo) * (float64(leftK) / float64(gridSteps))
        var b = lo + (hi - lo) * (float64(rightK) / float64(gridSteps))

        let invPhi = (Math.Sqrt(5.0) - 1.0) / 2.0
        var c = b - invPhi * (b - a)
        var d = a + invPhi * (b - a)
        var fc = EvaluateTemperatureNll(logitRows, goldIndices, n, c)
        var fd = EvaluateTemperatureNll(logitRows, goldIndices, n, d)

        for iter in 0 ... 32 {
            if fc < fd {
                b = d
                d = c
                fd = fc
                c = b - invPhi * (b - a)
                fc = EvaluateTemperatureNll(logitRows, goldIndices, n, c)
            } else {
                a = c
                c = d
                fc = fd
                d = a + invPhi * (b - a)
                fd = EvaluateTemperatureNll(logitRows, goldIndices, n, d)
            }
        }

        let mid = 0.5 * (a + b)
        let midNll = EvaluateTemperatureNll(logitRows, goldIndices, n, mid)
        if midNll < bestNll {
            bestTemp = mid
        }

        return Math.Clamp(bestTemp, lo, hi)
    }

    private func EvaluateTemperatureNll(
        logitRows[][]float64,
        goldIndices[]int32,
        count int32,
        temperature float64
    ) float64 {
        var sumNll = 0.0
        var validCount = 0
        for i in 0 ... count {
            let row = logitRows[i]
            let gold = goldIndices[i]
            if row.Length > 0 && gold >= 0 && gold < row.Length {
                let probs = Softmax(row, temperature)
                let pGold = Math.Clamp(probs[gold], 1e-15, 1.0)
                sumNll = sumNll - Math.Log(pGold)
                validCount = validCount + 1
            }
        }
        if validCount == 0 {
            return 0.0
        }
        return sumNll / float64(validCount)
    }

    // Fits two-parameter Platt scaling (temperature T and logit bias b) minimizing binary NLL
    // for P(true) = sigmoid(((trueLogit - falseLogit) - b) / T).
    public func FitPlattScaling(
        trueLogits[]float64,
        falseLogits[]float64,
        actualOutcomes[]bool,
        minTemp float64 = 0.05,
        maxTemp float64 = 5.0,
        maxAbsBias float64 = 4.0,
        steps int32 = 40
    )(temperature float64, logitBias float64) {
        let n = Math.Min(Math.Min(trueLogits.Length, falseLogits.Length), actualOutcomes.Length)
        if n == 0 {
            return 1.0, 0.0
        }

        let loT = if minTemp > 1e-4 {
            minTemp
        } else {
            1e-4
        }
        let hiT = if maxTemp > loT {
            maxTemp
        } else {
            loT
        }
        let absB = if maxAbsBias > 0.0 {
            maxAbsBias
        } else {
            4.0
        }
        let gridSteps = if steps > 4 {
            steps
        } else {
            20
        }

        var bestT = Math.Clamp(1.0, loT, hiT)
        var bestB = 0.0
        var bestNll = EvaluatePlattNll(trueLogits, falseLogits, actualOutcomes, n, bestT, bestB)

        for tIdx in 0 ... gridSteps + 1 {
            let t = loT + (hiT - loT) * (float64(tIdx) / float64(gridSteps))
            for bIdx in 0 ... gridSteps + 1 {
                let b = -absB + (2.0 * absB) * (float64(bIdx) / float64(gridSteps))
                let nll = EvaluatePlattNll(trueLogits, falseLogits, actualOutcomes, n, t, b)
                if nll < bestNll {
                    bestNll = nll
                    bestT = t
                    bestB = b
                }
            }
        }

        // Coordinate golden-section refinement around (bestT, bestB)
        let invPhi = (Math.Sqrt(5.0) - 1.0) / 2.0
        let stepT = (hiT - loT) / float64(gridSteps)
        let stepB = (2.0 * absB) / float64(gridSteps)

        for pass in 0 ... 3 {
            // Refine bias b holding bestT fixed
            var ba = Math.Max(-absB, bestB - stepB)
            var bb = Math.Min(absB, bestB + stepB)
            var bc = bb - invPhi * (bb - ba)
            var bd = ba + invPhi * (bb - ba)
            var fbc = EvaluatePlattNll(trueLogits, falseLogits, actualOutcomes, n, bestT, bc)
            var fbd = EvaluatePlattNll(trueLogits, falseLogits, actualOutcomes, n, bestT, bd)
            for iter in 0 ... 20 {
                if fbc < fbd {
                    bb = bd
                    bd = bc
                    fbd = fbc
                    bc = bb - invPhi * (bb - ba)
                    fbc = EvaluatePlattNll(trueLogits, falseLogits, actualOutcomes, n, bestT, bc)
                } else {
                    ba = bc
                    bc = bd
                    fbc = fbd
                    bd = ba + invPhi * (bb - ba)
                    fbd = EvaluatePlattNll(trueLogits, falseLogits, actualOutcomes, n, bestT, bd)
                }
            }
            let midB = 0.5 * (ba + bb)
            let midBNll = EvaluatePlattNll(trueLogits, falseLogits, actualOutcomes, n, bestT, midB)
            if midBNll < bestNll {
                bestNll = midBNll
                bestB = midB
            }

            // Refine temperature T holding bestB fixed
            var ta = Math.Max(loT, bestT - stepT)
            var tb = Math.Min(hiT, bestT + stepT)
            var tc = tb - invPhi * (tb - ta)
            var td = ta + invPhi * (tb - ta)
            var ftc = EvaluatePlattNll(trueLogits, falseLogits, actualOutcomes, n, tc, bestB)
            var ftd = EvaluatePlattNll(trueLogits, falseLogits, actualOutcomes, n, td, bestB)
            for iter in 0 ... 20 {
                if ftc < ftd {
                    tb = td
                    td = tc
                    ftd = ftc
                    tc = tb - invPhi * (tb - ta)
                    ftc = EvaluatePlattNll(trueLogits, falseLogits, actualOutcomes, n, tc, bestB)
                } else {
                    ta = tc
                    tc = td
                    ftc = ftd
                    td = ta + invPhi * (tb - ta)
                    ftd = EvaluatePlattNll(trueLogits, falseLogits, actualOutcomes, n, td, bestB)
                }
            }
            let midT = 0.5 * (ta + tb)
            let midTNll = EvaluatePlattNll(trueLogits, falseLogits, actualOutcomes, n, midT, bestB)
            if midTNll < bestNll {
                bestNll = midTNll
                bestT = midT
            }
        }

        return Math.Clamp(bestT, loT, hiT), Math.Clamp(bestB, -absB, absB)
    }

    private func EvaluatePlattNll(
        trueLogits[]float64,
        falseLogits[]float64,
        actualOutcomes[]bool,
        count int32,
        temperature float64,
        logitBias float64
    ) float64 {
        if count <= 0 {
            return 0.0
        }
        var sumNll = 0.0
        for i in 0 ... count {
            let pTrue = NoulFromBinaryLogits(trueLogits[i], falseLogits[i], temperature, logitBias)
            let pGold = if actualOutcomes[i] {
                pTrue
            } else {
                1.0 - pTrue
            }
            let clamped = Math.Clamp(pGold, 1e-15, 1.0)
            sumNll = sumNll - Math.Log(clamped)
        }
        return sumNll / float64(count)
    }

    // Computes Area Under the ROC Curve (AUROC) for confidence scores separating correct (true)
    // from incorrect (false) predictions. Note: strictly monotone confidence transforms preserve AUROC.
    public func ErrorDetectionAuroc(confidences[]float64, correct[]bool) float64 {
        let n = Math.Min(confidences.Length, correct.Length)
        if n == 0 {
            return 0.5
        }

        var posCount = 0
        var negCount = 0
        for i in 0 ... n {
            if correct[i] {
                posCount = posCount + 1
            } else {
                negCount = negCount + 1
            }
        }

        if posCount == 0 {
            return 0.0
        }
        if negCount == 0 {
            return 1.0
        }

        // Sort confidences once (O(n log n)), keeping each confidence paired with its correctness
        // label, then compute AUROC as the Mann-Whitney U statistic over tie-averaged ranks.
        let sortedConfs = [n]float64
        let sortedCorrect = [n]bool
        for i in 0 ... n {
            sortedConfs[i] = confidences[i]
            sortedCorrect[i] = correct[i]
        }
        Array.Sort[float64, bool](sortedConfs, sortedCorrect)

        var sumPosRanks = 0.0
        var idx = 0
        while idx < n {
            let conf = sortedConfs[idx]
            let groupStart = idx
            if Double.IsNaN(conf) {
                while idx < n && Double.IsNaN(sortedConfs[idx]) {
                    idx = idx + 1
                }
            } else {
                while idx < n && sortedConfs[idx] == conf {
                    idx = idx + 1
                }
            }
            // Ties share the average of the 1-based ranks they span: groupStart+1 .. idx.
            let avgRank = (float64(groupStart + 1) + float64(idx)) / 2.0
            var k = groupStart
            while k < idx {
                if sortedCorrect[k] {
                    sumPosRanks = sumPosRanks + avgRank
                }
                k = k + 1
            }
        }

        let posF = float64(posCount)
        let negF = float64(negCount)
        let uStat = sumPosRanks - posF * (posF + 1.0) / 2.0
        return Math.Clamp(uStat / (posF * negF), 0.0, 1.0)
    }

    // Computes Area Under the Risk-Coverage Curve (AURC) when predictions are gated from highest
    // to lowest confidence (lower is better; 0.0 means zero selective error across all coverages).
    public func RiskCoverageAurc(confidences[]float64, correct[]bool) float64 {
        let n = Math.Min(confidences.Length, correct.Length)
        if n == 0 {
            return 0.0
        }

        // Sort indices by descending confidence in O(n log n) with a parallel array sort on the
        // negated confidences (an ascending sort of -confidence is a descending sort of confidence).
        // The sweep below groups and averages equal-confidence bands, so sort stability is irrelevant.
        let sortKeys = [n]float64
        let order = [n]int32
        for i in 0 ... n {
            sortKeys[i] = -confidences[i]
            order[i] = i
        }
        Array.Sort[float64, int32](sortKeys, order)

        var cumulativeErrors = 0.0
        var sumRisk = 0.0
        var idx = 0
        while idx < n {
            let groupStart = idx
            let groupConf = confidences[order[groupStart]]
            var groupErrors = 0.0
            if Double.IsNaN(groupConf) {
                while idx < n && Double.IsNaN(confidences[order[idx]]) {
                    if !correct[order[idx]] {
                        groupErrors = groupErrors + 1.0
                    }
                    idx = idx + 1
                }
            } else {
                while idx < n &&
                    (confidences[order[idx]] == groupConf || Math.Abs(confidences[order[idx]] - groupConf) <= 1e-15) {
                    if !correct[order[idx]] {
                        groupErrors = groupErrors + 1.0
                    }
                    idx = idx + 1
                }
            }

            let groupLen = idx - groupStart
            let avgGroupError = groupErrors / float64(groupLen)
            for k in 0 ... groupLen {
                cumulativeErrors = cumulativeErrors + avgGroupError
                let coveredCount = float64(groupStart + k + 1)
                sumRisk = sumRisk + (cumulativeErrors / coveredCount)
            }
        }

        return Math.Clamp(sumRisk / float64(n), 0.0, 1.0)
    }

    // Computes selective coverage and accuracy among predictions meeting confidence >= minConfidence.
    public func SelectiveAccuracyAtConfidence(confidences[]float64, correct[]bool, minConfidence float64)(
        coverage float64,
        selectiveAccuracy float64
    ) {
        let n = Math.Min(confidences.Length, correct.Length)
        if n == 0 {
            return 0.0, 1.0
        }

        var accepted = 0
        var acceptedCorrect = 0
        for i in 0 ... n {
            if confidences[i] >= minConfidence {
                accepted = accepted + 1
                if correct[i] {
                    acceptedCorrect = acceptedCorrect + 1
                }
            }
        }

        let cov = float64(accepted) / float64(n)
        let acc = if accepted > 0 {
            float64(acceptedCorrect) / float64(accepted)
        } else {
            1.0
        }
        return cov, acc
    }
}
