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
    public func EntropyConfidence(probabilities []float64) float64 {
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
    public func TopProbability(probabilities []float64) (index int32, probability float64) {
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
    public func LogSumExp(logits []float64) float64 {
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
    public func ComputeLabelMass(labelLogits []float64, fullVocabLogSumExp float64) float64 {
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
    public func Softmax(logits []float64, temperature float64) []float64 {
        let count = logits.Length
        let result = [count]float64
        if count == 0 {
            return result
        }

        let invTemp = if temperature > 0.0 { 1.0 / temperature } else { 1.0 }
        var maxScaled = logits[0] * invTemp
        for i in 1 ... count {
            let scaled = logits[i] * invTemp
            if scaled > maxScaled {
                maxScaled = scaled
            }
        }

        var sum = 0.0
        for i in 0 ... count {
            let expVal = Math.Exp(logits[i] * invTemp - maxScaled)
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

    // Computes probability-weighted expected rubric score over 0..N-1 levels.
    public func ExpectedScore(probabilities []float64) float64 {
        var expected = 0.0
        for i in 0 ... probabilities.Length {
            expected = expected + float64(i) * probabilities[i]
        }
        return expected
    }

    // Computes Jev 1.13 Score confidence: 1 - N * MAD_mode / floor(N^2 / 4).
    public func ScoreConfidence(probabilities []float64) float64 {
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

        let denom = Math.Floor(float64(n * n) / 4.0)
        if denom <= 0.0 {
            return 1.0
        }

        let raw = 1.0 - (float64(n) * madMode) / denom
        return Math.Clamp(raw, 0.0, 1.0)
    }

    // Computes p(true) from binary (true, false) logits at the given temperature.
    public func NoulFromBinaryLogits(trueLogit float64, falseLogit float64, temperature float64) float64 {
        let probs = Softmax([]float64{trueLogit, falseLogit}, temperature)
        return probs[0]
    }

    // Computes 2-permutation bias-canceled Noul probability from forward (true/false) and reverse (false/true) passes.
    public func NoulFromPermutedLogits(
        forwardTrueLogit float64,
        forwardFalseLogit float64,
        reverseTrueLogit float64,
        reverseFalseLogit float64,
        temperature float64
    ) float64 {
        let pForward = NoulFromBinaryLogits(forwardTrueLogit, forwardFalseLogit, temperature)
        let pReverse = NoulFromBinaryLogits(reverseTrueLogit, reverseFalseLogit, temperature)
        return 0.5 * (pForward + pReverse)
    }

    // Implements Simple-Jev v1 9-level Noul scoring over digit tokens '1'..'9'.
    public func NoulFromRatingDigits(digitLogits []float64, temperature float64) float64 {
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
    public func BrierScore(predictedProbabilities []float64, actualOutcomes []bool) float64 {
        let n = Math.Min(predictedProbabilities.Length, actualOutcomes.Length)
        if n == 0 {
            return 0.0
        }

        var sumSq = 0.0
        for i in 0 ... n {
            let target = if actualOutcomes[i] { 1.0 } else { 0.0 }
            let diff = predictedProbabilities[i] - target
            sumSq = sumSq + diff * diff
        }
        return sumSq / float64(n)
    }

    // Computes mean negative log-likelihood: mean(-ln(clamp(p_i, 1e-15, 1.0))).
    public func NegativeLogLikelihood(goldProbabilities []float64) float64 {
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
    public func ExpectedCalibrationError(confidences []float64, correct []bool, numBins int32 = 10) float64 {
        let n = Math.Min(confidences.Length, correct.Length)
        if n == 0 {
            return 0.0
        }

        let bins = if numBins > 0 { numBins } else { 10 }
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
        logitRows [][]float64,
        goldIndices []int32,
        minTemp float64 = 0.05,
        maxTemp float64 = 5.0,
        steps int32 = 100
    ) float64 {
        let n = Math.Min(logitRows.Length, goldIndices.Length)
        if n == 0 {
            return 1.0
        }

        let lo = if minTemp > 1e-4 { minTemp } else { 1e-4 }
        let hi = if maxTemp > lo { maxTemp } else { lo }
        if hi <= lo {
            return lo
        }

        let gridSteps = if steps > 2 { steps } else { 20 }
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

        let leftK = if bestK > 0 { bestK - 1 } else { 0 }
        let rightK = if bestK < gridSteps { bestK + 1 } else { gridSteps }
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
        logitRows [][]float64,
        goldIndices []int32,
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
}
