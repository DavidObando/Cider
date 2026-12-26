package Cider.Tests

import Cider.Native
import System
import System.Collections.Generic
import System.IO
import Xunit

// Tests that decode on the committed fixture models. They run alone, so their CPU load does not slow the
// timing-sensitive tests that run in parallel.
@CollectionDefinition("LlamaFixtureModels", DisableParallelization: true)
public class LlamaFixtureModelsCollection { }

// Rewinds on models with sliding-window attention (#88, ADR-0027). The tests use raw token ids, so any
// vocabulary works. By default they run on the random-weight fixtures in Fixtures/ (see Fixtures/README.md):
// inkling2 (hybrid, like Inkling 2 Mini) and gemma3 (pure attention), both with a 32-token window. Set
// CIDER_TEST_SWA_MODEL to another GGUF with SWA layers to run them on it instead; the context grows with its
// window. Pick the device with CIDER_LLAMA_BACKEND / CIDER_LLAMA_DEVICE. Without
// LlamaSession.NormalizeOnCapture, the restore tests fail on these fixtures on the CPU and on Vulkan.
@Collection("LlamaFixtureModels")
public class LlamaSlidingWindowRestoreIntegrationTests {
    shared {
        private func ModelPath(fixture string) string? {
            if !LlamaCppInterop.IsAvailable() {
                return nil
            }
            let configured = Environment.GetEnvironmentVariable("CIDER_TEST_SWA_MODEL")
            let path = if let p = configured && p.Length > 0 {
                p
            } else {
                Path.Combine(AppContext.BaseDirectory, "Fixtures", fixture)
            }
            return if File.Exists(path) {
                path
            } else {
                nil
            }
        }

        // Past the window, so the snapshots hold only part of the sliding-window cache.
        private func PromptLength(s LlamaSession) int32 -> Math.Max(600, s.SlidingWindow * 3)

        // A context with room for the prompt and the tests' continuations (up to 160 tokens).
        private func Open(path string) LlamaSession {
            let s = LlamaSession(path, nCtx: 4096U, nBatch: 64U, nThreads: TestModel.Threads())
            let needed = LlamaSlidingWindowRestoreIntegrationTests.PromptLength(s) + 256
            if needed <= s.ContextSize {
                return s
            }
            s.Dispose()
            return LlamaSession(path, nCtx: uint32(needed), nBatch: 64U, nThreads: TestModel.Threads())
        }

        // Deterministic token ids spread over the vocabulary.
        private func Tokens(vocab int32, n int32, seed int32)[]int32 {
            let tokens = [n]int32
            var x = uint32(seed) * 2654435761U + 1U
            for i in 0 ... n {
                x = x * 1664525U + 1013904223U
                tokens[i] = int32((x >> 8) % uint32(vocab))
            }
            return tokens
        }

        private func Argmax(a[]float32) int32 {
            var best = 0
            for i in 1 ... a.Length {
                if a[i] > a[best] {
                    best = i
                }
            }
            return best
        }

        // Greedy-decodes n tokens from the current logits.
        private func Greedy(s LlamaSession, n int32)[]int32 {
            let tokens = List[int32]()
            for i in 0 ... n {
                let t = LlamaSlidingWindowRestoreIntegrationTests.Argmax(s.GetLogits())
                tokens.Add(t)
                s.Evaluate([]int32{t})
            }
            return tokens.ToArray()
        }

        private func Describe(s LlamaSession) string -> "${s.BackendName}, n_swa ${s.SlidingWindow}"
    }

    // The original #88 workload, opt-in because the trained looped model is several GB.
    @Fact
    public func Inkling2Loop_LongPromptRestoresMatchUninterruptedDecode() {
        guard let path = Environment.GetEnvironmentVariable("CIDER_TEST_INKLING_MODEL") && path.Length > 0 else {
            return
        }
        using let s = LlamaSession(path, nCtx: 16384U, nBatch: 512U)
        Assert.True(s.HasSlidingWindowAttention && s.NormalizeOnCapture && s.IsHybridOrRecurrent)
        let prefix = LlamaSlidingWindowRestoreIntegrationTests.Tokens(s.VocabSize, 15000, 88)
        let prompt = TestModel.ChatPrompt(s, "Write a short function that adds two integers.")
        let last = prompt[^1]
        s.Evaluate(prefix)
        s.Evaluate(prompt[.. ^1])
        let partial = s.CaptureState(SequenceStatePart.PartialOnly)
        let full = s.CaptureState()
        s.Evaluate([]int32{last})
        let atA = TestModel.Copy(s.GetLogits())
        let accepted = LlamaSlidingWindowRestoreIntegrationTests.Greedy(s, 64)
        let next = LlamaSlidingWindowRestoreIntegrationTests.Argmax(s.GetLogits())
        let b = s.CaptureState(SequenceStatePart.PartialOnly)
        s.Evaluate([]int32{next})
        let atB = TestModel.Copy(s.GetLogits())
        let expected = LlamaSlidingWindowRestoreIntegrationTests.Greedy(s, 64)
        s.RestoreState(b)
        s.Evaluate([]int32{next})
        Assert.Equal(atB, s.GetLogits())
        Assert.Equal(expected, LlamaSlidingWindowRestoreIntegrationTests.Greedy(s, 64))

        for state in[]SequenceState{partial, partial, full} {
            s.RestoreState(state)
            s.Evaluate([]int32{last})
            Assert.Equal(atA, s.GetLogits())
            Assert.Equal(accepted, LlamaSlidingWindowRestoreIntegrationTests.Greedy(s, 64))
        }
    }

    @Theory
    @InlineData("inkling2-random.gguf")
    @InlineData("gemma3-random.gguf")
    public func Restores_RepeatTheDecodeAfterTheCaptureExactly(fixture string) {
        guard let path = LlamaSlidingWindowRestoreIntegrationTests.ModelPath(fixture) else {
            return
        }
        using let s = LlamaSlidingWindowRestoreIntegrationTests.Open(path)
        Assert.True(s.HasSlidingWindowAttention, "the model has no sliding-window attention")
        Assert.True(s.NormalizeOnCapture)
        let label = LlamaSlidingWindowRestoreIntegrationTests.Describe(s)
        let n = LlamaSlidingWindowRestoreIntegrationTests.PromptLength(s)
        let prompt = LlamaSlidingWindowRestoreIntegrationTests.Tokens(s.VocabSize, n, 7)
        let last = prompt[n - 1]
        s.Evaluate(prompt[.. (n - 1)])
        let partial = s.CaptureState(SequenceStatePart.PartialOnly)
        let full = s.CaptureState(SequenceStatePart.Full)
        Assert.Equal(n - 1, s.Position)

        s.Evaluate([]int32{last})
        let reference = TestModel.Copy(s.GetLogits())
        let continuation = LlamaSlidingWindowRestoreIntegrationTests.Greedy(s, 48)
        let after = TestModel.Copy(s.GetLogits())

        // The partial snapshot twice (a statement rejected twice), then the full one.
        for state in[]SequenceState{partial, partial, full} {
            s.RestoreState(state)
            s.Evaluate([]int32{last})
            Assert.True(
                reference.AsSpan().SequenceEqual(s.GetLogits().AsSpan()),
                "logits after a ${state.Part} restore differ ($label)"
            )
            Assert.Equal(continuation, LlamaSlidingWindowRestoreIntegrationTests.Greedy(s, 48))
            Assert.True(after.AsSpan().SequenceEqual(s.GetLogits().AsSpan()), "continuation logits differ ($label)")
        }
    }

    @Theory
    @InlineData("inkling2-random.gguf")
    @InlineData("gemma3-random.gguf")
    public func LaterStart_RestoresBothCheckpointsExactly(fixture string) {
        guard let path = LlamaSlidingWindowRestoreIntegrationTests.ModelPath(fixture) else {
            return
        }
        using let s = LlamaSlidingWindowRestoreIntegrationTests.Open(path)
        let label = LlamaSlidingWindowRestoreIntegrationTests.Describe(s)
        let n = LlamaSlidingWindowRestoreIntegrationTests.PromptLength(s)
        let prompt = LlamaSlidingWindowRestoreIntegrationTests.Tokens(s.VocabSize, n, 11)
        s.Evaluate(prompt[.. (n - 1)])

        // Start A at the prompt, its last token pending.
        let a = s.CaptureState(SequenceStatePart.PartialOnly)
        s.Evaluate([]int32{prompt[n - 1]})
        let atA = TestModel.Copy(s.GetLogits())
        // An accepted statement, then start B with the next token pending.
        let accepted = LlamaSlidingWindowRestoreIntegrationTests.Greedy(s, 39)
        let pendingAtB = LlamaSlidingWindowRestoreIntegrationTests.Argmax(s.GetLogits())
        let b = s.CaptureState(SequenceStatePart.PartialOnly)
        Assert.Equal(n + 39, b.Position)
        s.Evaluate([]int32{pendingAtB})
        let atB = TestModel.Copy(s.GetLogits())
        let afterB = LlamaSlidingWindowRestoreIntegrationTests.Greedy(s, 40)

        // A rejected statement from B, B restored: the continuation repeats exactly.
        s.RestoreState(b)
        s.Evaluate([]int32{pendingAtB})
        Assert.True(atB.AsSpan().SequenceEqual(s.GetLogits().AsSpan()), "logits at B differ after the rewind ($label)")
        Assert.Equal(afterB, LlamaSlidingWindowRestoreIntegrationTests.Greedy(s, 40))

        // Back to A, an earlier checkpoint that later captures must not have invalidated.
        s.RestoreState(a)
        s.Evaluate([]int32{prompt[n - 1]})
        Assert.True(atA.AsSpan().SequenceEqual(s.GetLogits().AsSpan()), "logits at A differ after the rewind ($label)")
        Assert.Equal(accepted, LlamaSlidingWindowRestoreIntegrationTests.Greedy(s, 39))
    }

    // The issue's replica comparison: a second session decodes the same tokens in the same chunks without the
    // detour. A capture changes the cache layout, so the replica takes the same captures (and drops them).
    @Theory
    @InlineData("inkling2-random.gguf")
    @InlineData("gemma3-random.gguf")
    public func LaterStart_ContinuationMatchesAReplicaThatCapturesAtTheSamePoints(fixture string) {
        guard let path = LlamaSlidingWindowRestoreIntegrationTests.ModelPath(fixture) else {
            return
        }
        using let s = LlamaSlidingWindowRestoreIntegrationTests.Open(path)
        using let replica = LlamaSlidingWindowRestoreIntegrationTests.Open(path)
        let label = LlamaSlidingWindowRestoreIntegrationTests.Describe(s)
        let n = LlamaSlidingWindowRestoreIntegrationTests.PromptLength(s)
        let prompt = LlamaSlidingWindowRestoreIntegrationTests.Tokens(s.VocabSize, n, 19)

        for session in[]LlamaSession{s, replica} {
            session.Evaluate(prompt[.. (n - 1)])
            session.CaptureState(SequenceStatePart.PartialOnly)
            session.Evaluate([]int32{prompt[n - 1]})
        }
        // 39 accepted tokens, then B with the 40th pending.
        let accepted = LlamaSlidingWindowRestoreIntegrationTests.Greedy(s, 39)
        let pending = LlamaSlidingWindowRestoreIntegrationTests.Argmax(s.GetLogits())
        // The same chunks: batched and single-token decodes differ in the last bits.
        for t in accepted {
            replica.Evaluate([]int32{t})
        }
        let b = s.CaptureState(SequenceStatePart.PartialOnly)
        replica.CaptureState(SequenceStatePart.PartialOnly)

        // The detour, then the rewind to B.
        s.Evaluate([]int32{pending})
        LlamaSlidingWindowRestoreIntegrationTests.Greedy(s, 40)
        s.RestoreState(b)
        s.Evaluate([]int32{pending})
        let continued = LlamaSlidingWindowRestoreIntegrationTests.Greedy(s, 40)
        replica.Evaluate([]int32{pending})
        let expected = LlamaSlidingWindowRestoreIntegrationTests.Greedy(replica, 40)
        Assert.Equal(expected, continued)
        Assert.True(
            replica.GetLogits().AsSpan().SequenceEqual(s.GetLogits().AsSpan()),
            "continuation logits differ from the replica's ($label)"
        )
    }

    // A capture or a restore leaves only the captured window in the sliding-window cache, so a truncation
    // further back must be refused rather than decode without the history it needs.
    @Fact
    public func Truncation_IsRefusedBeforeTheCapturedWindow() {
        guard let path = LlamaSlidingWindowRestoreIntegrationTests.ModelPath("gemma3-random.gguf") else {
            return
        }
        using let s = LlamaSlidingWindowRestoreIntegrationTests.Open(path)
        if s.IsHybridOrRecurrent {
            return
        }
        Assert.True(s.SupportsTruncation)
        let n = LlamaSlidingWindowRestoreIntegrationTests.PromptLength(s)
        let prompt = LlamaSlidingWindowRestoreIntegrationTests.Tokens(s.VocabSize, n, 23)
        let early = n - s.SlidingWindow - 40

        // Without a capture the full-size cache holds every position.
        s.Evaluate(prompt)
        Assert.True(s.TruncateTo(early))
        s.Evaluate(prompt[early ..])
        Assert.Equal(n, s.Position)

        // A sequence shorter than the window can be truncated anywhere (its cache starts at position 0).
        s.Clear()
        // Match the replay's batch boundary: Metal can round 10-row and 5-row kernels differently.
        s.Evaluate(prompt[.. 5])
        s.Evaluate(prompt[5 .. 10])
        let short = TestModel.Copy(s.GetLogits())
        Assert.True(s.TruncateTo(5), "truncated a 10-token sequence inside the first window")
        s.Evaluate(prompt[5 .. 10])
        Assert.True(short.AsSpan().SequenceEqual(s.GetLogits().AsSpan()), "logits after a short truncation")
        Assert.True(s.TruncateTo(1))
        Assert.True(s.TruncateTo(0))

        for part in[]SequenceStatePart{SequenceStatePart.PartialOnly, SequenceStatePart.Full} {
            s.Clear()
            s.Evaluate(prompt[.. (n - 1)])
            let state = s.CaptureState(part)
            s.Evaluate([]int32{prompt[n - 1]})
            let atCapture = TestModel.Copy(s.GetLogits())
            LlamaSlidingWindowRestoreIntegrationTests.Greedy(s, 40)
            let pos = s.Position
            Assert.False(s.TruncateTo(early), "truncated before the captured window ($part)")
            Assert.Equal(pos, s.Position)
            Assert.False(s.TruncateTo(n - 8), "truncated before the captured window ($part)")

            // Back to the capture point itself is exact.
            Assert.True(s.TruncateTo(n - 1))
            s.Evaluate([]int32{prompt[n - 1]})
            Assert.True(
                atCapture.AsSpan().SequenceEqual(s.GetLogits().AsSpan()),
                "logits after truncating to the capture ($part)"
            )

            // The same after a restore.
            s.RestoreState(state)
            Assert.False(s.TruncateTo(early))
            s.Evaluate([]int32{prompt[n - 1]})
            Assert.True(atCapture.AsSpan().SequenceEqual(s.GetLogits().AsSpan()))
        }
    }

    @Theory
    @InlineData("inkling2-random.gguf")
    @InlineData("gemma3-random.gguf")
    public func Normalization_LeavesTheSequenceUnchanged(fixture string) {
        guard let path = LlamaSlidingWindowRestoreIntegrationTests.ModelPath(fixture) else {
            return
        }
        using let s = LlamaSlidingWindowRestoreIntegrationTests.Open(path)
        let n = LlamaSlidingWindowRestoreIntegrationTests.PromptLength(s)
        let prompt = LlamaSlidingWindowRestoreIntegrationTests.Tokens(s.VocabSize, n, 13)
        s.Evaluate(prompt)
        let logits = TestModel.Copy(s.GetLogits())
        let first = s.CaptureState()
        // The round trip keeps the position, the logits and the KV contents.
        Assert.Equal(n, s.Position)
        Assert.True(s.HasLogits)
        Assert.True(logits.AsSpan().SequenceEqual(s.GetLogits().AsSpan()))
        let second = s.CaptureState()
        Assert.True(first.Data.AsSpan().SequenceEqual(second.Data.AsSpan()), "a capture changed the sequence state")

        // Turned off, a capture is read-only; restores are then exact only where the kernels allow it.
        s.NormalizeOnCapture = false
        let third = s.CaptureState()
        Assert.True(first.Data.AsSpan().SequenceEqual(third.Data.AsSpan()))
    }

    @Theory
    @InlineData("inkling2-random.gguf")
    @InlineData("gemma3-random.gguf")
    public func Generator_RollbackReplaysTheSameTokens(fixture string) {
        guard let path = LlamaSlidingWindowRestoreIntegrationTests.ModelPath(fixture) else {
            return
        }
        using let s = LlamaSlidingWindowRestoreIntegrationTests.Open(path)
        let n = LlamaSlidingWindowRestoreIntegrationTests.PromptLength(s)
        let prompt = LlamaSlidingWindowRestoreIntegrationTests.Tokens(s.VocabSize, n, 17)
        let opts = GenerationOptions()
        opts.MaxTokens = 24
        opts.StopAtEndOfGeneration = false
        opts.Strategy = SnapshotStrategy.StateCopy

        // The reference takes the same checkpoint, so both runs continue from the same layout.
        s.Clear()
        using let refSampler = s.CreateSampler(SamplingOptions.Greedy())
        let reference = TokenGenerator(s, refSampler).Run(
            prompt,
            opts,
            step -> {
                if step.OutputTokenCount == 4 {
                    step.Generator.Checkpoint()
                }
                StepAction.Continue
            }
        )

        s.Clear()
        using let sampler = s.CreateSampler(SamplingOptions.Greedy())
        var cp GenerationCheckpoint? = nil
        var rollbacks = 0
        let result = TokenGenerator(s, sampler).Run(
            prompt,
            opts,
            step -> {
                if step.OutputTokenCount == 4 && cp == nil {
                    cp = step.Generator.Checkpoint()
                }
                if step.OutputTokenCount == 16 && rollbacks < 2 {
                    rollbacks = rollbacks + 1
                    return StepAction.RollbackTo(cp!!)
                }
                StepAction.Continue
            }
        )
        Assert.Equal(2, result.Rollbacks)
        Assert.Equal(reference.Tokens, result.Tokens)
    }
}
