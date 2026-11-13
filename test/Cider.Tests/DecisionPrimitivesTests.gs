package Cider.Tests

import Cider
import System
import Xunit

public class DecisionPrimitivesTests {
    @Fact
    public func ChoiceConfidence_UniformDistribution_ReturnsZero() {
        let conf = DecisionMath.ChoiceConfidence(0.25, 4)
        Assert.Equal(0.0, conf, 6)
    }

    @Fact
    public func ChoiceConfidence_CertainDistribution_ReturnsOne() {
        let conf = DecisionMath.ChoiceConfidence(1.0, 4)
        Assert.Equal(1.0, conf, 6)
    }

    @Fact
    public func Softmax_NormalizesLogitsWithTemperature() {
        let logits = []float64{2.0, 0.0}

        let probs = DecisionMath.Softmax(logits, 1.0)
        Assert.Equal(1.0, probs[0] + probs[1], 6)
        Assert.True(probs[0] > 0.88)
        Assert.True(probs[1] < 0.12)
    }

    @Fact
    public func ExpectedScore_And_ScoreConfidence_ComputeExpectedValues() {
        let probs = []float64{0.05, 0.15, 0.80}

        let score = DecisionMath.ExpectedScore(probs)
        let conf = DecisionMath.ScoreConfidence(probs)

        Assert.Equal(1.75, score, 6)
        Assert.Equal(0.625, conf, 6)
    }
}
