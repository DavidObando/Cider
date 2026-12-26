package Cider.Tests

import Cider.Native
import System
import System.IO
import Xunit

// Set CIDER_TEST_HYBRID_MODEL to a Qwen3.5 GGUF to exercise recurrent + attention rollback.
public class LlamaHybridDecodingIntegrationTests {
    shared {
        private func ModelPath() string? {
            let path = Environment.GetEnvironmentVariable("CIDER_TEST_HYBRID_MODEL")
            if let p = path && p.Length > 0 && File.Exists(p) && LlamaCppInterop.IsAvailable() {
                return p
            }
            return nil
        }
    }

    @Fact
    public func PartialState_RestoresHybridLogitsAndRejectsStalePrefixes() {
        guard let path = LlamaHybridDecodingIntegrationTests.ModelPath() else {
            return
        }
        using let s = LlamaSession(path, nGpuLayers: 0, nCtx: 4096U, nBatch: 256U, nThreads: TestModel.Threads())
        Assert.True(s.IsHybridOrRecurrent)
        let token = s.Tokenize(" context", false, false)[0]
        let prompt = [2048]int32
        for i in 0 ... prompt.Length {
            prompt[i] = token
        }
        s.Evaluate(prompt)
        let full = s.CaptureState()
        let partial = s.CaptureState(SequenceStatePart.PartialOnly)
        Assert.Equal(SequenceStatePart.Full, full.Part)
        Assert.Equal(SequenceStatePart.PartialOnly, partial.Part)
        Assert.True(
            partial.SizeBytes * 2L < full.SizeBytes,
            "partial=${partial.SizeBytes} bytes, full=${full.SizeBytes} bytes"
        )

        s.Evaluate(s.Tokenize(" discarded continuation", false, false))
        let next = s.Tokenize(" accepted continuation", false, false)
        s.RestoreState(partial)
        Assert.Equal(prompt.Length, s.Position)
        Assert.False(s.HasLogits)
        s.Evaluate(next)
        let partialLogits = TestModel.Copy(s.GetLogits())
        s.RestoreState(partial)
        s.Evaluate(next)
        Assert.Equal(partialLogits, s.GetLogits())

        s.RestoreState(full)
        s.Evaluate(next)
        let fullLogits = s.GetLogits()
        var maxDiff = 0.0
        for i in 0 ... fullLogits.Length {
            maxDiff = Math.Max(maxDiff, Math.Abs(float64(fullLogits[i] - partialLogits[i])))
        }
        Assert.True(maxDiff < 1e-3, "partial and full restore max logit difference: $maxDiff")
        Assert.Throws[InvalidOperationException](() -> s.RestoreState(partial))

        let earlier = s.CaptureState(SequenceStatePart.PartialOnly)
        s.Evaluate([]int32{token})
        let later = s.CaptureState(SequenceStatePart.PartialOnly)
        s.Evaluate([]int32{token})
        s.RestoreState(earlier)
        s.Evaluate([]int32{(token + 1) % s.VocabSize})
        Assert.Throws[InvalidOperationException](() -> s.RestoreState(later))

        using let other = LlamaSession(path, nGpuLayers: 0, nCtx: 4096U, nBatch: 256U, nThreads: TestModel.Threads())
        Assert.Throws[InvalidOperationException](() -> other.RestoreState(earlier))
        let damaged = s.CaptureState(SequenceStatePart.PartialOnly)
        s.Evaluate([]int32{token})
        damaged.Data[0] = uint8(int32(damaged.Data[0]) ^ 1)
        Assert.Throws[InvalidOperationException](() -> s.RestoreState(damaged))
        Assert.Equal(0, s.Position)
        Assert.False(s.HasLogits)
        s.Clear()
        Assert.Throws[InvalidOperationException](() -> s.RestoreState(earlier))
    }

    @Fact
    public func Generator_StateCopyAndAutoUsePartialHybridCheckpoints() {
        guard let path = LlamaHybridDecodingIntegrationTests.ModelPath() else {
            return
        }
        using let s = LlamaSession(path, nGpuLayers: 0, nCtx: 1024U, nBatch: 128U, nThreads: TestModel.Threads())
        Assert.True(s.IsHybridOrRecurrent)
        let prompt = s.Tokenize("Write a short function:", false, false)
        let opts = GenerationOptions()
        opts.MaxTokens = 8
        opts.StopAtEndOfGeneration = false
        using let baselineSampler = s.CreateSampler(SamplingOptions.Greedy())
        let baseline = TokenGenerator(s, baselineSampler).Run(prompt, opts)

        for strategy in[]SnapshotStrategy{SnapshotStrategy.StateCopy, SnapshotStrategy.Auto} {
            s.Clear()
            using let sampler = s.CreateSampler(SamplingOptions.Greedy())
            opts.Strategy = strategy
            var cp GenerationCheckpoint? = nil
            var rollbacks = 0
            let result = TokenGenerator(s, sampler).Run(
                prompt,
                opts,
                step -> {
                    if step.OutputTokenCount == 2 && cp == nil {
                        let captured = step.Generator.Checkpoint()
                        cp = captured
                        Assert.Equal(SequenceStatePart.PartialOnly, captured.State!!.Part)
                        Assert.True(captured.StateBytes > 0L)
                    }
                    if step.OutputTokenCount == 5 && rollbacks < 2 {
                        rollbacks = rollbacks + 1
                        return StepAction.RollbackTo(cp!!)
                    }
                    StepAction.Continue
                }
            )
            Assert.Equal(2, result.Rollbacks)
            Assert.Equal(baseline.Tokens, result.Tokens)
            Assert.Equal(baseline.Text, result.Text)
            let finished = cp ?? throw InvalidOperationException("checkpoint was not captured")
            Assert.True(finished.IsInvalidated)
            Assert.Equal(0L, finished.StateBytes)
        }
    }
}
