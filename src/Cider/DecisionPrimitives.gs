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
}
