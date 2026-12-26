package Cider.Tests

import Cider
import Cider.Native
import System
import System.Collections.Generic
import System.IO
import Xunit
import Xunit.Abstractions

// Proposes a known continuation (a run without drafts), with every WrongEvery-th draft token wrong, so
// verifications both accept and reject.
public class ReplayDraftSource : ISpeculativeDraftSource {
    private let reference[]int32
    private let promptLength int32
    private let vocab int32
    // Coprime with a round (4 drafts and the token after them), so the wrong tokens fall inside drafts.
    public var WrongEvery int32 = 7

    public init(reference[]int32, promptLength int32, vocab int32) {
        this.reference = reference
        this.promptLength = promptLength
        this.vocab = vocab
    }

    public func Draft(history IReadOnlyList[int32], maxTokens int32)[]int32 {
        // history is the prompt and the output so far; the next output token has this index.
        let next = history.Count - promptLength
        let result = List[int32]()
        for i in 0 ... maxTokens {
            let j = next + i
            if j < 0 || j >= reference.Length {
                break
            }
            result.Add(
                if WrongEvery > 0 && j % WrongEvery == WrongEvery - 1 {
                    (reference[j] + 1) % vocab
                } else {
                    reference[j]
                }
            )
        }
        return result.ToArray()
    }
}

// Speculative decoding on real models (#89, ADR-0029). The fixture tests run on the committed random-weight
// models (Fixtures/README.md): inkling2 is hybrid, so rejected drafts roll back its recurrent state
// (n_rs_seq), and gemma3 is pure attention. CIDER_TEST_HYBRID_MODEL must be a hybrid model with an MTP head
// (Qwen3.5) for the MTP tests; CIDER_TEST_MODEL a pure-attention model for the draft-model test.
@Collection("LlamaFixtureModels")
public class LlamaSpeculativeDecodingIntegrationTests {
    private let output ITestOutputHelper

    public init(output ITestOutputHelper) {
        this.output = output
    }

    shared {
        private func ModelPath(variable string) string? {
            let path = Environment.GetEnvironmentVariable(variable)
            if let p = path && p.Length > 0 && File.Exists(p) && LlamaCppInterop.IsAvailable() {
                return p
            }
            return nil
        }

        private func FixturePath(name string) string? {
            let path = Path.Combine(AppContext.BaseDirectory, "Fixtures", name)
            return if LlamaCppInterop.IsAvailable() && File.Exists(path) {
                path
            } else {
                nil
            }
        }

        private func FixtureTokens(vocab int32, n int32)[]int32 {
            let tokens = [n]int32
            var x = 2654435761U
            for i in 0 ... n {
                x = x * 1664525U + 1013904223U
                tokens[i] = int32((x >> 8) % uint32(vocab))
            }
            return tokens
        }

        // Greedy run that checkpoints at output token 10 and, once, at token 30 rolls back to it with that
        // checkpoint's next token denied.
        private func RunWithRollback(
            s LlamaSession,
            prompt[]int32,
            reference[]int32,
            spec SpeculativeOptions?
        ) GenerationResult {
            s.Clear()
            using let sampler = s.CreateSampler(SamplingOptions.Greedy())
            let opts = GenerationOptions()
            opts.MaxTokens = 48
            opts.StopAtEndOfGeneration = false
            opts.Speculative = spec
            var cp GenerationCheckpoint? = nil
            var rolledBack = false
            return TokenGenerator(s, sampler).Run(
                prompt,
                opts,
                step -> {
                    if step.Step == 10 && cp == nil {
                        cp = step.Generator.Checkpoint()
                    } else if step.Step == 30 && !rolledBack {
                        rolledBack = true
                        step.Generator.Mask = TokenMask.DenyTokens(reference[11])
                        return StepAction.RollbackTo(cp!!)
                    } else {
                        step.Generator.Mask = nil
                    }
                    StepAction.Continue
                }
            )
        }

        private let PromptText string = "Write a short Python function that returns the n-th Fibonacci number, then explain it in two sentences.\n\n```python\ndef fib(n):\n"

        private func Greedy(s LlamaSession, prompt[]int32, maxTokens int32, spec SpeculativeOptions?) GenerationResult {
            s.Clear()
            using let sampler = s.CreateSampler(SamplingOptions.Greedy())
            let opts = GenerationOptions()
            opts.MaxTokens = maxTokens
            opts.StopAtEndOfGeneration = false
            opts.Speculative = spec
            return TokenGenerator(s, sampler).Run(prompt, opts)
        }

        private func DraftOptions(n int32) LlamaContextOptions {
            let o = LlamaContextOptions()
            o.MaxDraftTokens = n
            return o
        }

        // Index of the first difference, or -1.
        private func FirstDifference(a[]int32, b[]int32) int32 {
            for i in 0 ... Math.Min(a.Length, b.Length) {
                if a[i] != b[i] {
                    return i
                }
            }
            return if a.Length == b.Length {
                -1
            } else {
                Math.Min(a.Length, b.Length)
            }
        }
    }

    // Greedy runs with and without drafts give the same tokens, except that libllama's batched and single-token
    // logits differ (by up to 0.22 on the GPU and about 1.0 with Q4_K_M on the CPU), which can flip a close
    // pair of tokens. At each difference, the drafted token must therefore be the argmax of a verification row
    // that can have produced it: row k of a batch that starts k tokens before it. The run without drafts is
    // then generated again from the drafted tokens up to there, and the rest is compared with it. A wrongly
    // accepted or misplaced draft gives a token that no such row picks.
    private func AssertSameUpToBatchNumerics(target LlamaSession, prompt[]int32, reference[]int32, other[]int32) {
        Assert.Equal(reference.Length, other.Length)
        var expected = reference
        var divergences = 0
        while true {
            let d = LlamaSpeculativeDecodingIntegrationTests.FirstDifference(expected, other)
            if d < 0 {
                return
            }
            // The first token comes from the prompt's evaluation, which drafting does not change.
            Assert.True(d > 0, "the runs differ at the first token")
            divergences = divergences + 1
            Assert.True(divergences <= 8, "more than 8 differences")
            AssertSomeVerificationRowPicks(target, prompt, other, d)
            // Without drafts from the drafted tokens 0..d on.
            let head = [prompt.Length + d + 1]int32
            Array.Copy(prompt, head, prompt.Length)
            Array.Copy(other, 0, head, prompt.Length, d + 1)
            let rest = LlamaSpeculativeDecodingIntegrationTests.Greedy(target, head, other.Length - d - 1, nil)
            let next = [other.Length]int32
            Array.Copy(other, next, d + 1)
            Array.Copy(rest.Tokens, 0, next, d + 1, rest.Tokens.Length)
            expected = next
        }
    }

    private func AssertSomeVerificationRowPicks(target LlamaSession, prompt[]int32, other[]int32, d int32) {
        let rows = target.MaxDraftTokens + 1
        for k in 0 ... rows {
            let start = d - 1 - k
            if start < 0 {
                break
            }
            target.Clear()
            target.Evaluate(prompt)
            if start > 0 {
                let before = [start]int32
                Array.Copy(other, before, start)
                target.Evaluate(before)
            }
            // Row k sees the batch's first k + 1 tokens; the rest only fill the batch to its drafted size.
            let batch = [rows]int32
            for i in 0 ... rows {
                batch[i] = other[Math.Min(start + i, other.Length - 1)]
            }
            target.EvaluateForVerification(batch)
            let row = target.GetVerificationLogits(k)
            var best = 0
            for i in 1 ... row.Length {
                if row[i] > row[best] {
                    best = i
                }
            }
            output.WriteLine("difference at output token $d: row $k picks $best (drafted ${other[d]})")
            if best == other[d] {
                return
            }
        }
        Assert.Fail("the runs part at token $d, and no verification row picks the drafted token ${other[d]}")
    }

    private func Report(label string, r GenerationResult) {
        let tps = float64(r.Tokens.Length) * 1000.0 / Math.Max(1.0, r.TotalMs)
        output.WriteLine(
            "$label: ${r.Tokens.Length} tokens in ${r.TotalMs:F0} ms (${tps:F1} tok/s), rounds ${r.DraftRounds}, drafted ${r.DraftedTokens}, accepted ${r.AcceptedDraftTokens} (${100.0 * r.DraftAcceptance:F1}%)"
        )
    }

    // SwaFull = false: a rejected draft is trimmed from the window-sized SWA cache (the batch only reuses cells
    // that left its first token's window), and rollbacks use state copies.
    @Theory
    @InlineData("inkling2-random.gguf", true)
    @InlineData("gemma3-random.gguf", true)
    @InlineData("inkling2-random.gguf", false)
    @InlineData("gemma3-random.gguf", false)
    public func Drafts_LeaveTheTokensUnchanged(fixture string, swaFull bool) {
        guard let path = LlamaSpeculativeDecodingIntegrationTests.FixturePath(fixture) else {
            return
        }
        let plainOptions = LlamaContextOptions()
        plainOptions.SwaFull = swaFull
        let options = LlamaSpeculativeDecodingIntegrationTests.DraftOptions(4)
        options.SwaFull = swaFull
        using let plain = LlamaSession(
            path,
            nCtx: 1024U,
            nBatch: 64U,
            nThreads: TestModel.Threads(),
            context: plainOptions
        )
        using let s = LlamaSession(path, nCtx: 1024U, nBatch: 64U, nThreads: TestModel.Threads(), context: options)
        Assert.Equal(!swaFull, s.ContextSettings.WindowSizedSwaCache)
        Assert.Equal(4, s.MaxDraftTokens)
        Assert.Null(s.MtpDraftSource)
        let prompt = LlamaSpeculativeDecodingIntegrationTests.FixtureTokens(s.VocabSize, 40)
        let reference = LlamaSpeculativeDecodingIntegrationTests.Greedy(plain, prompt, 64, nil)
        let source = ReplayDraftSource(reference.Tokens, prompt.Length, s.VocabSize)
        let drafted = LlamaSpeculativeDecodingIntegrationTests.Greedy(s, prompt, 64, SpeculativeOptions(source, 4))
        Report("$fixture, SwaFull $swaFull", drafted)
        Assert.Equal(reference.Tokens, drafted.Tokens)
        Assert.True(drafted.AcceptedDraftTokens > 0)
        Assert.True(drafted.AcceptedDraftTokens < drafted.DraftedTokens, "no draft was rejected")
        Assert.Equal(prompt.Length + drafted.Tokens.Length - 1, s.Position)

        // Checkpoints and a rollback inside the run (a partial state copy on the hybrid model, truncation on
        // the other) give the same tokens as without drafts.
        let plainRollback = LlamaSpeculativeDecodingIntegrationTests.RunWithRollback(
            plain,
            prompt,
            reference.Tokens,
            nil
        )
        let rollbackSource = ReplayDraftSource(plainRollback.Tokens, prompt.Length, s.VocabSize)
        let draftedRollback = LlamaSpeculativeDecodingIntegrationTests.RunWithRollback(
            s,
            prompt,
            reference.Tokens,
            SpeculativeOptions(rollbackSource, 4)
        )
        Assert.Equal(1, draftedRollback.Rollbacks)
        Assert.Equal(plainRollback.Tokens, draftedRollback.Tokens)
        Assert.True(draftedRollback.AcceptedDraftTokens > 0)
    }

    @Fact
    public func Qwen4_EmbeddingsUseOneStreamNotTheFourStreamMtpWidth() {
        guard let path = LlamaSpeculativeDecodingIntegrationTests.FixturePath("qwen4exp-random.gguf") else {
            return
        }
        using let backend = LlamaCppBackend(
            path,
            nCtx: 512U,
            nBatch: 32U,
            threads: TestModel.Threads(),
            device: LlamaDeviceOptions.ExplicitCpu()
        )
        let result = backend.Embed([]string{"invoice", "review"})
        Assert.Equal(128, result.Dimensions)
        Assert.Equal(2, result.Embeddings.Length)
        for vector in result.Embeddings {
            Assert.Equal(128, vector.Length)
            Assert.InRange(EmbeddingMath.L2Norm(vector), 0.9999, 1.0001)
        }
    }

    @Fact
    public func DFlash2_VerifiesDraftsAndRewindsTheDraftCache() {
        guard let path = LlamaSpeculativeDecodingIntegrationTests.FixturePath("qwen4exp-random.gguf") else {
            return
        }
        let options = LlamaSpeculativeDecodingIntegrationTests.DraftOptions(10)
        options.DFlashModelPath = Path.Combine(AppContext.BaseDirectory, "Fixtures", "dflash2-random.gguf")
        using let s = LlamaSession(path, nCtx: 512U, nBatch: 32U, nThreads: 2, nGpuLayers: 0, context: options)
        let source = s.DFlashDraftSource ?? throw InvalidOperationException("Missing DFlash2 source")
        let prompt = LlamaSpeculativeDecodingIntegrationTests.FixtureTokens(s.VocabSize, 40)
        using let baseline = LlamaSession(path, nCtx: 512U, nBatch: 32U, nThreads: 2, nGpuLayers: 0)
        let plain = LlamaSpeculativeDecodingIntegrationTests.Greedy(baseline, prompt, 32, nil)
        let spec = SpeculativeOptions(source, 10)
        let result = LlamaSpeculativeDecodingIntegrationTests.Greedy(s, prompt, 32, spec)
        Assert.Equal(plain.Tokens, result.Tokens)
        Assert.True(result.DraftRounds > 0)
        Assert.True(result.DraftedTokens > result.AcceptedDraftTokens)
        Assert.Equal(prompt.Length + 31, s.Position)
        let cp = s.CaptureState()
        let next = source.Draft(result.Tokens, 10)
        Assert.Equal(7, next.Length)
        s.Clear()
        s.RestoreState(cp)
        Assert.Equal(next, source.Draft(result.Tokens, 10))
        let replay = LlamaSpeculativeDecodingIntegrationTests.RunWithRollback(s, prompt, plain.Tokens, spec)
        let reference = LlamaSpeculativeDecodingIntegrationTests.RunWithRollback(baseline, prompt, plain.Tokens, nil)
        Assert.Equal(1, replay.Rollbacks)
        Assert.True(replay.DraftRounds > 0)
        Assert.Equal(reference.Tokens, replay.Tokens)
        Assert.NotEqual(plain.Tokens[11], replay.Tokens[11])
    }

    @Fact
    public func Qwen4_SparseOffloadRetainsTheVerifiedPrefix() {
        if !OperatingSystem.IsLinux() && !OperatingSystem.IsMacOS() {
            return
        }
        guard let path = LlamaSpeculativeDecodingIntegrationTests.FixturePath("qwen4exp-random.gguf") else {
            return
        }
        let directory = Directory.CreateTempSubdirectory("cider-kv-")
        try {
            let options = LlamaSpeculativeDecodingIntegrationTests.DraftOptions(3)
            options.KvOffloadDirectory = directory.FullName
            using let s = LlamaSession(path, nCtx: 512U, nBatch: 32U, nThreads: 2, nGpuLayers: 0, context: options)
            Assert.Equal(directory.FullName, s.ContextSettings.KvOffloadDirectory)
            let prompt = LlamaSpeculativeDecodingIntegrationTests.FixtureTokens(s.VocabSize, 48)
            s.Evaluate(prompt)
            let saved = s.CaptureState()
            s.Evaluate([]int32{23})
            let expected = TestModel.Copy(s.GetLogits())
            s.RestoreState(saved)
            s.EvaluateForVerification([]int32{23, 13, 51})
            s.TrimVerified(49)
            Assert.Equal(49, s.Position)
            s.RestoreState(saved)
            s.Evaluate([]int32{23})
            Assert.Equal(expected, s.GetLogits())
        } finally {
            directory.Delete()
        }
    }

    @Fact
    public func DFlash2_AndSparseOffloadRejectUnsupportedModels() {
        guard let path = LlamaSpeculativeDecodingIntegrationTests.FixturePath("gemma3-random.gguf") else {
            return
        }
        let options = LlamaSpeculativeDecodingIntegrationTests.DraftOptions(3)
        options.DFlashModelPath = path
        Assert.Throws[NotSupportedException](
            () -> LlamaSession(path, nCtx: 512U, nBatch: 32U, nGpuLayers: 0, context: options)
        )
        let target = Path.Combine(AppContext.BaseDirectory, "Fixtures", "qwen4exp-random.gguf")
        let ex = Assert.Throws[InvalidOperationException](
            () -> LlamaSession(target, nCtx: 512U, nBatch: 32U, nGpuLayers: 0, context: options)
        )
        Assert.Contains("DFlash2", ex.Message)
        if OperatingSystem.IsLinux() || OperatingSystem.IsMacOS() {
            options.DFlashModelPath = nil
            options.KvOffloadDirectory = Path.GetTempPath()
            let unsupported = Assert.Throws[InvalidOperationException](
                () -> LlamaSession(path, nCtx: 512U, nBatch: 32U, nGpuLayers: 0, context: options)
            )
            Assert.Contains("sparse KV offload", unsupported.Message)
        }
    }

    @Fact
    public func MtpDraft_NeedsAModelWithAnMtpHead() {
        guard let path = LlamaSpeculativeDecodingIntegrationTests.FixturePath("gemma3-random.gguf") else {
            return
        }
        let ex = Assert.Throws[InvalidOperationException](
            () -> LlamaSession(path, nCtx: 512U, nBatch: 64U, nThreads: 2, context: LlamaContextOptions.Mtp(3))
        )
        Assert.Contains("MTP", ex.Message)
        Assert.Null(
            LlamaSession.TryCreate(path, nCtx: 512U, nBatch: 64U, nThreads: 2, context: LlamaContextOptions.Mtp(3))
        )
    }

    @Fact
    public func Mtp_GreedyOutputMatchesGenerationWithoutDrafts() {
        guard let path = LlamaSpeculativeDecodingIntegrationTests.ModelPath("CIDER_TEST_HYBRID_MODEL") else {
            return
        }
        using let plain = LlamaSession(path, nGpuLayers: 0, nCtx: 2048U, nBatch: 256U, nThreads: TestModel.Threads())
        using let s = LlamaSession(
            path,
            nGpuLayers: 0,
            nCtx: 2048U,
            nBatch: 256U,
            nThreads: TestModel.Threads(),
            context: LlamaContextOptions.Mtp(3)
        )
        Assert.Equal(3, s.MaxDraftTokens)
        Assert.NotNull(s.MtpDraftSource)
        Assert.Equal(0, plain.MaxDraftTokens)
        Assert.Null(plain.MtpDraftSource)
        let prompt = s.Tokenize(LlamaSpeculativeDecodingIntegrationTests.PromptText, true, false)

        let reference = LlamaSpeculativeDecodingIntegrationTests.Greedy(plain, prompt, 96, nil)
        let noDrafts = LlamaSpeculativeDecodingIntegrationTests.Greedy(s, prompt, 96, nil)
        let drafted = LlamaSpeculativeDecodingIntegrationTests.Greedy(
            s,
            prompt,
            96,
            SpeculativeOptions(s.MtpDraftSource!!, 3)
        )
        Report("plain", reference)
        Report("n_rs_seq 3, no drafts", noDrafts)
        Report("MTP drafts", drafted)
        output.WriteLine(drafted.Text)

        Assert.Equal(-1, LlamaSpeculativeDecodingIntegrationTests.FirstDifference(reference.Tokens, noDrafts.Tokens))
        Assert.True(drafted.DraftRounds > 0)
        Assert.True(drafted.AcceptedDraftTokens > 0, "no MTP draft was accepted")
        Assert.True(drafted.AcceptedDraftTokens <= drafted.DraftedTokens)
        // The target holds the prompt and every output token but the last (pending) one.
        Assert.Equal(prompt.Length + drafted.Tokens.Length - 1, s.Position)
        AssertSameUpToBatchNumerics(s, prompt, reference.Tokens, drafted.Tokens)
    }

    // MTP drafts with a quantized KV cache and flash attention: the same tokens as without drafts on that cache.
    @Fact
    public func Mtp_WithAQuantizedCacheMatchesGenerationWithoutDrafts() {
        guard let path = LlamaSpeculativeDecodingIntegrationTests.ModelPath("CIDER_TEST_HYBRID_MODEL") else {
            return
        }
        let plainOptions = LlamaContextOptions.Quantized(LlamaCacheType.Q4_0)
        let options = LlamaContextOptions.Mtp(3)
        options.CacheTypeK = LlamaCacheType.Q4_0
        options.CacheTypeV = LlamaCacheType.Q4_0
        options.FlashAttention = LlamaFlashAttention.Enabled
        using let plain = LlamaSession(
            path,
            nGpuLayers: 0,
            nCtx: 2048U,
            nBatch: 256U,
            nThreads: TestModel.Threads(),
            context: plainOptions
        )
        using let s = LlamaSession(
            path,
            nGpuLayers: 0,
            nCtx: 2048U,
            nBatch: 256U,
            nThreads: TestModel.Threads(),
            context: options
        )
        Assert.Equal(LlamaCacheType.Q4_0, s.ContextSettings.CacheTypeV)
        Assert.Equal(LlamaFlashAttention.Enabled, s.ContextSettings.FlashAttentionResolved)
        Assert.Equal(3, s.MaxDraftTokens)
        let prompt = s.Tokenize(LlamaSpeculativeDecodingIntegrationTests.PromptText, true, false)

        let reference = LlamaSpeculativeDecodingIntegrationTests.Greedy(plain, prompt, 96, nil)
        let drafted = LlamaSpeculativeDecodingIntegrationTests.Greedy(
            s,
            prompt,
            96,
            SpeculativeOptions(s.MtpDraftSource!!, 3)
        )
        Report("q4_0 plain", reference)
        Report("q4_0 MTP drafts", drafted)
        Assert.True(drafted.AcceptedDraftTokens > 0, "no MTP draft was accepted")
        Assert.Equal(prompt.Length + drafted.Tokens.Length - 1, s.Position)
        AssertSameUpToBatchNumerics(s, prompt, reference.Tokens, drafted.Tokens)
    }

    // A grammar, a mask set from the callback, a checkpoint and a rollback (a partial state copy on this hybrid
    // model), and seeded sampling: the tokens are the same with and without MTP drafts.
    @Fact
    public func Mtp_ComposesWithGrammarMaskRollbackAndSeededSampling() {
        guard let path = LlamaSpeculativeDecodingIntegrationTests.ModelPath("CIDER_TEST_HYBRID_MODEL") else {
            return
        }
        using let s = LlamaSession(
            path,
            nGpuLayers: 0,
            nCtx: 2048U,
            nBatch: 256U,
            nThreads: TestModel.Threads(),
            context: LlamaContextOptions.Mtp(4)
        )
        let prompt = s.Tokenize(
            "<|im_start|>user\nList three fruits as JSON.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            true,
            true
        )
        let grammar = "root ::= \"{\\\"fruits\\\": [\" item (\", \" item)* \"]}\"\nitem ::= \"\\\"\" [a-z ]+ \"\\\"\""
        let configs = []SamplingOptions{
            SamplingOptions.Greedy().WithGrammar(grammar),
            SamplingOptions.WithTemperature(0.8F, 1234U, 40, 0.95F)
        }
        for config in configs {
            let runs = List[GenerationResult]()
            for drafting in[]bool{false, true} {
                s.Clear()
                using let sampler = s.CreateSampler(config)
                let opts = GenerationOptions()
                opts.MaxTokens = 40
                opts.StopAtEndOfGeneration = true
                if drafting {
                    opts.Speculative = SpeculativeOptions(s.MtpDraftSource!!, 4)
                }
                var cp GenerationCheckpoint? = nil
                var denied = -1
                var rolledBack = false
                runs.Add(
                    TokenGenerator(s, sampler).Run(
                        prompt,
                        opts,
                        step -> {
                            if step.Step == 3 && cp == nil {
                                cp = step.Generator.Checkpoint()
                            } else if step.Step == 4 && denied < 0 {
                                denied = step.Token
                            } else if step.Step == 9 && !rolledBack {
                                rolledBack = true
                                step.Generator.Mask = TokenMask.DenyTokens(denied)
                                return StepAction.RollbackTo(cp!!)
                            } else {
                                step.Generator.Mask = nil
                            }
                            StepAction.Continue
                        }
                    )
                )
            }
            Report("without drafts", runs[0])
            Report("with drafts", runs[1])
            output.WriteLine(runs[1].Text)
            Assert.Equal(1, runs[0].Rollbacks)
            Assert.Equal(runs[0].Tokens, runs[1].Tokens)
            Assert.Equal(runs[0].Text, runs[1].Text)
            Assert.True(runs[1].DraftRounds > 0)
        }
    }

    // A full state carries the MTP head's cache and input, so drafting goes on after a restore; a partial state
    // keeps the head's input, and the head's cache stays in the session like the attention KV.
    @Fact
    public func Mtp_DraftsAfterRestoringAState() {
        guard let path = LlamaSpeculativeDecodingIntegrationTests.ModelPath("CIDER_TEST_HYBRID_MODEL") else {
            return
        }
        using let s = LlamaSession(
            path,
            nGpuLayers: 0,
            nCtx: 2048U,
            nBatch: 256U,
            nThreads: TestModel.Threads(),
            context: LlamaContextOptions.Mtp(3)
        )
        let prompt = s.Tokenize(LlamaSpeculativeDecodingIntegrationTests.PromptText, true, false)
        for part in[]SequenceStatePart{SequenceStatePart.Full, SequenceStatePart.PartialOnly} {
            s.Clear()
            s.Evaluate(prompt[.. (prompt.Length - 1)])
            let state = s.CaptureState(part)
            let runs = List[GenerationResult]()
            for i in 0 ... 2 {
                s.RestoreState(state)
                using let sampler = s.CreateSampler(SamplingOptions.Greedy())
                let opts = GenerationOptions()
                opts.MaxTokens = 32
                opts.StopAtEndOfGeneration = false
                opts.Speculative = SpeculativeOptions(s.MtpDraftSource!!, 3)
                runs.Add(TokenGenerator(s, sampler).Run([]int32{prompt[prompt.Length - 1]}, opts))
            }
            Report("$part restore", runs[1])
            Assert.Equal(runs[0].Tokens, runs[1].Tokens)
            Assert.Equal(runs[0].DraftedTokens, runs[1].DraftedTokens)
            Assert.Equal(runs[0].AcceptedDraftTokens, runs[1].AcceptedDraftTokens)
            Assert.True(runs[1].AcceptedDraftTokens > 0, "no draft accepted after a $part restore")
        }
        // A full state carries the head's cache.
        s.Clear()
        s.Evaluate(prompt)
        Assert.True(s.CaptureState().SizeBytes > s.CaptureState(SequenceStatePart.PartialOnly).SizeBytes)
    }

    // A separate draft model (here a second session on the same model, so nearly every draft is accepted).
    @Fact
    public func DraftModel_GreedyOutputMatchesGenerationWithoutDrafts() {
        guard let path = LlamaSpeculativeDecodingIntegrationTests.ModelPath("CIDER_TEST_MODEL") else {
            return
        }
        using let s = LlamaSession(
            path,
            nGpuLayers: 0,
            nCtx: 1024U,
            nBatch: 128U,
            nThreads: TestModel.Threads(),
            context: LlamaSpeculativeDecodingIntegrationTests.DraftOptions(4)
        )
        if !s.SupportsTruncation {
            return
        }
        using let draftSession = LlamaSession(
            path,
            nGpuLayers: 0,
            nCtx: 1024U,
            nBatch: 128U,
            nThreads: TestModel.Threads()
        )
        let draft = LlamaDraftModel(draftSession)
        let prompt = s.Tokenize("The quick brown fox jumps over the lazy dog. The quick brown fox", true, false)
        let reference = LlamaSpeculativeDecodingIntegrationTests.Greedy(s, prompt, 48, nil)
        let drafted = LlamaSpeculativeDecodingIntegrationTests.Greedy(s, prompt, 48, SpeculativeOptions(draft, 4))
        Report("draft model", drafted)
        AssertSameUpToBatchNumerics(s, prompt, reference.Tokens, drafted.Tokens)
        Assert.True(drafted.DraftAcceptance > 0.5, "acceptance ${drafted.DraftAcceptance}")
        // The check fails for a token no verification row picks, also after a difference it accepts.
        for at in[]int32{10, 40} {
            let wrong = [drafted.Tokens.Length]int32
            Array.Copy(drafted.Tokens, wrong, wrong.Length)
            wrong[at] = (wrong[at] + 1) % s.VocabSize
            Assert.ThrowsAny[Xunit.Sdk.XunitException](
                () -> AssertSameUpToBatchNumerics(s, prompt, reference.Tokens, wrong)
            )
        }
        // The draft session follows the sequence across runs (it truncates to the common prefix).
        let again = LlamaSpeculativeDecodingIntegrationTests.Greedy(s, prompt, 48, SpeculativeOptions(draft, 4))
        Assert.Equal(drafted.Tokens, again.Tokens)
    }
}
