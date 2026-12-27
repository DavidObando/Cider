package Cider.Tests

import Cider
import Cider.Native
import System
import System.Collections.Generic
import System.IO
import System.Text
import System.Text.RegularExpressions
import Xunit

// Shared model session for the integration tests. Set CIDER_TEST_MODEL to a GGUF path (for example
// a Qwen3 0.6B file) to run them; without it, or without libllama, the tests return early.
public shared class TestModel {
    private let lockObj object = Object()
    private var session LlamaSession? = nil
    private var attempted bool = false

    public func NativeAvailable() bool -> LlamaCppInterop.IsAvailable()

    // CPU threads for a session. ggml's threads busy-wait for each other between graph nodes, so with more threads
    // than cores a test on a tiny model takes minutes instead of milliseconds.
    public func Threads() int32 -> Math.Clamp(Environment.ProcessorCount - 1, 1, 4)

    public func Path() string? {
        let p = Environment.GetEnvironmentVariable("CIDER_TEST_MODEL")
        if let path = p && path.Length > 0 && File.Exists(path) {
            return path
        }
        return nil
    }

    // The shared session, emptied, or nil when the model is not configured.
    public func Session() LlamaSession? {
        lock lockObj {
            if !attempted {
                attempted = true
                if let path = Path() {
                    if LlamaCppInterop.IsAvailable() {
                        session = LlamaSession(path, nGpuLayers: 0, nCtx: 1024U, nBatch: 256U)
                    }
                }
            }
            session?.Clear()
            return session
        }
    }

    public func Copy(a[]float32)[]float32 {
        let c = [a.Length]float32
        Array.Copy(a, c, a.Length)
        return c
    }

    public func ChatPrompt(s LlamaSession, user string, assistantPrefix string = "")[]int32 {
        let text = "<|im_start|>user\n$user<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n$assistantPrefix"
        return s.Tokenize(text, false, true)
    }
}

// Sampler tests on hand-built logits: need libllama but no model.
public class LlamaSamplerNativeTests {
    shared {
        private func Logits()[]float32 {
            let l = [32]float32
            for i in 0 ... 32 {
                l[i] = float32(i % 7)
            }
            l[20] = 9.0F
            l[11] = 8.5F
            l[3] = 8.0F
            return l
        }
    }

    @Fact
    public func Greedy_PicksArgmax_AndRespectsMask() {
        if !TestModel.NativeAvailable() {
            return
        }
        using let s = LlamaSampler.WithoutVocabulary(SamplingOptions.Greedy(), 32)
        let logits = LlamaSamplerNativeTests.Logits()
        Assert.Equal(20, s.Sample(logits, nil))
        Assert.Equal(11, s.Sample(logits, TokenMask.DenyTokens(20)))
        Assert.Equal(3, s.Sample(logits, TokenMask.AllowOnly(3, 4, 5)))
        Assert.Equal(4, s.Sample(logits, TokenMask.AllowOnly(3, 4).AddBias(4, 10.0F)))
        Assert.Equal(-1, s.Sample(logits, TokenMask.AllowOnly()))
        let dense = [32]float32
        dense[0] = 100.0F
        Assert.Equal(0, s.Sample(logits, TokenMask().SetDenseBias(dense)))
        s.Accept(20)
    }

    @Fact
    public func Dist_IsReproducibleForASeed_AndTruncationsHold() {
        if !TestModel.NativeAvailable() {
            return
        }
        let logits = LlamaSamplerNativeTests.Logits()
        let draws = (seed uint32) -> {
            using let s = LlamaSampler.WithoutVocabulary(SamplingOptions.WithTemperature(1.5F, seed), 32)
            Assert.Equal(seed, s.Seed)
            let list = List[int32]()
            for i in 0 ... 64 {
                let t = s.Sample(logits, nil)
                s.Accept(t)
                list.Add(t)
            }
            list.ToArray()
        }
        let a = draws(1234U)
        Assert.Equal(a, draws(1234U))
        Assert.NotEqual(a, draws(99U))
        // High temperature over 32 tokens must not collapse to one token.
        Assert.True(HashSet[int32](a).Count > 3)

        // top-k 2 only ever yields the two best tokens.
        using let k2 = LlamaSampler.WithoutVocabulary(SamplingOptions.WithTemperature(2.0F, 7U, topK: 2), 32)
        for i in 0 ... 50 {
            let t = k2.Sample(logits, nil)
            Assert.True(t == 20 || t == 11)
        }
        // min-p 0.5 at temperature 1 keeps tokens with p >= 0.5 p_max: 20 (9.0) and 11 (8.5), not 3 (8.0 -> 0.37).
        using let mp = LlamaSampler.WithoutVocabulary(SamplingOptions.WithTemperature(1.0F, 7U, minP: 0.5F), 32)
        for i in 0 ... 50 {
            let t = mp.Sample(logits, nil)
            Assert.True(t == 20 || t == 11)
        }
        // A tiny top-p keeps only the argmax.
        using let p = LlamaSampler.WithoutVocabulary(SamplingOptions.WithTemperature(1.0F, 7U, topP: 0.01F), 32)
        for i in 0 ... 20 {
            Assert.Equal(20, p.Sample(logits, TokenMask()))
        }
        // The mask applies before sampling: with 20 and 11 denied, top-k 2 yields 3 or one of the 6s.
        using let k2m = LlamaSampler.WithoutVocabulary(SamplingOptions.WithTemperature(1.0F, 7U, topK: 2), 32)
        for i in 0 ... 50 {
            let t = k2m.Sample(logits, TokenMask.DenyTokens(20, 11))
            Assert.True(t == 3 || logits[t] == 6.0F)
        }
    }

    @Fact
    public func Grammar_RequiresVocabulary() {
        if !TestModel.NativeAvailable() {
            return
        }
        let opts = SamplingOptions.Greedy().WithGrammar("root ::= \"a\"")
        Assert.Throws[ArgumentException](() -> LlamaSampler.WithoutVocabulary(opts, 32))
    }
}

// End-to-end tests against a real GGUF model (CIDER_TEST_MODEL).
public class LlamaDecodingIntegrationTests {
    @Fact
    public func Tokenize_Detokenize_RoundTrip_And_PartialUtf8Pieces() {
        guard let s = TestModel.Session() else {
            return
        }
        let text = "func Main() {\n    let s = \"é€😀日本 𝔾♯ 🦀 龘\" // ok\n}"
        let tokens = s.Tokenize(text, false, false)
        Assert.True(tokens.Length > 5)
        Assert.Equal(text, s.Detokenize(tokens))

        // Concatenated pieces are exactly the UTF-8 bytes; streaming them through the decoder
        // reproduces the text even though some pieces end mid-character.
        let all = List[uint8]()
        let decoder = Utf8PieceDecoder()
        let sb = StringBuilder()
        var partialPieces = 0
        for t in tokens {
            let piece = s.TokenToPiece(t)
            all.AddRange(piece)
            sb.Append(decoder.Push(piece))
            if decoder.PendingByteCount > 0 {
                partialPieces = partialPieces + 1
            }
        }
        sb.Append(decoder.Flush())
        Assert.Equal(Encoding.UTF8.GetBytes(text), all.ToArray())
        Assert.Equal(text, sb.ToString())
        Assert.True(partialPieces > 0, "expected the emoji or CJK text to split across byte-level pieces")

        // Special tokens: parsed when asked, rendered only with unparseSpecial.
        let chat = s.Tokenize("<|im_start|>user", false, true)
        Assert.True(s.Vocabulary.IsControl(chat[0]))
        Assert.Equal("<|im_start|>user", s.Detokenize(chat, false, true))
        Assert.Equal("user", s.Detokenize(chat, false, false))
        Assert.Equal(0, s.TokenToPiece(chat[0]).Length)
        Assert.Equal("<|im_start|>", Encoding.UTF8.GetString(s.TokenToPiece(chat[0], true)))
        let imEnd = s.Tokenize("<|im_end|>", false, true)
        Assert.True(s.IsEndOfGeneration(imEnd[0]))
    }

    @Fact
    public func Session_TruncateAndStateCopy_ReproduceLogits() {
        guard let s = TestModel.Session() else {
            return
        }
        let prompt = TestModel.ChatPrompt(s, "Say hello.")
        s.Evaluate(prompt[0 .. ^1])
        let before = s.Position
        s.Evaluate(prompt[^1 ..])
        let reference = TestModel.Copy(s.GetLogits())

        let state = s.CaptureState()
        Assert.Equal(prompt.Length, state.Position)
        Assert.True(state.SizeBytes > 0L)

        s.Evaluate(s.Tokenize(" extra tokens here", false, false))
        Assert.True(s.TruncateTo(before))
        Assert.False(s.HasLogits)
        Assert.Equal(before, s.Position)
        s.Evaluate(prompt[^1 ..])
        Assert.Equal(reference, s.GetLogits())

        s.Evaluate(s.Tokenize(" more", false, false))
        s.RestoreState(state)
        Assert.Equal(prompt.Length, s.Position)
        // The restored state yields the same next logits for the same continuation as before.
        let next = s.Tokenize(" Hi", false, false)
        s.Evaluate(next)
        let afterRestore = TestModel.Copy(s.GetLogits())
        Assert.True(s.TruncateTo(prompt.Length))
        s.Evaluate(next)
        Assert.Equal(afterRestore, s.GetLogits())
    }

    @Fact
    public func Session_PartialStatePreservesAttentionPrefix() {
        guard let s = TestModel.Session() else {
            return
        }
        let prompt = TestModel.ChatPrompt(s, "Say hello.")
        s.Evaluate(prompt)
        let full = s.CaptureState()
        let partial = s.CaptureState(SequenceStatePart.PartialOnly)
        Assert.True(partial.SizeBytes < full.SizeBytes)
        s.Evaluate(s.Tokenize(" discarded", false, false))
        let next = s.Tokenize(" accepted", false, false)
        s.RestoreState(partial)
        s.Evaluate(next)
        let partialLogits = TestModel.Copy(s.GetLogits())
        s.RestoreState(full)
        s.Evaluate(next)
        Assert.Equal(partialLogits, s.GetLogits())
        Assert.Throws[InvalidOperationException](() -> s.RestoreState(partial))
    }

    @Fact
    public func Generate_GrammarConstrained_ProducesOnlyGrammarText() {
        guard let s = TestModel.Session() else {
            return
        }
        let gbnf = "root ::= \"let \" [a-z]+ \" = \" [0-9]+ \"\\n\""
        let prompt = TestModel.ChatPrompt(s, "Write one G# line that binds the number 42 to a name.")
        var texts = List[string]()
        for fast in[]bool{true, false} {
            s.Clear()
            let opts = SamplingOptions.Greedy().WithGrammar(gbnf)
            opts.GrammarFastPath = fast
            using let sampler = s.CreateSampler(opts)
            Assert.True(sampler.HasGrammar)
            let gen = TokenGenerator(s, sampler)
            let o = GenerationOptions()
            o.MaxTokens = 40
            let r = gen.Run(prompt, o)
            Assert.Equal(StopReason.EndOfGeneration, r.Reason)
            Assert.Matches(Regex("^let [a-z]+ = [0-9]+\n$"), r.Text)
            texts.Add(r.Text)
        }
        // The fast path is exact for greedy decoding.
        Assert.Equal(texts[0], texts[1])

        // Sampling at high temperature still cannot leave the grammar.
        for seed in[]uint32{1U, 2U, 3U} {
            s.Clear()
            using let sampler = s.CreateSampler(SamplingOptions.WithTemperature(1.5F, seed).WithGrammar(gbnf))
            let o = GenerationOptions()
            o.MaxTokens = 40
            let r = TokenGenerator(s, sampler).Run(prompt, o)
            if r.Reason == StopReason.EndOfGeneration {
                Assert.Matches(Regex("^let [a-z]+ = [0-9]+\n$"), r.Text)
            } else {
                Assert.Matches(Regex("^let [a-z]+( = [0-9]*)?$"), r.Text)
            }
        }

        // An unparsable grammar is rejected up front.
        Assert.Throws[ArgumentException](() -> s.CreateSampler(SamplingOptions.Greedy().WithGrammar("root ::= (")))
    }

    @Fact
    public func Generate_RollbackWithoutChange_ReproducesGreedyOutput_BothStrategies() {
        guard let s = TestModel.Session() else {
            return
        }
        let prompt = TestModel.ChatPrompt(s, "Write a G# function that adds two numbers.")
        let o = GenerationOptions()
        o.MaxTokens = 32
        o.StopAtEndOfGeneration = false

        // Qwen3 is pure attention: truncation is available and Auto checkpoints copy no state.
        Assert.False(s.IsHybridOrRecurrent)
        Assert.True(s.SupportsTruncation)

        using let baseSampler = s.CreateSampler(SamplingOptions.Greedy())
        let baseline = TokenGenerator(s, baseSampler).Run(prompt, o)
        Assert.Equal(32, baseline.Tokens.Length)

        for strategy in[]SnapshotStrategy{SnapshotStrategy.Truncate, SnapshotStrategy.StateCopy} {
            s.Clear()
            using let sampler = s.CreateSampler(SamplingOptions.Greedy())
            var cp GenerationCheckpoint? = nil
            var rolled = false
            o.Strategy = strategy
            let r = TokenGenerator(s, sampler).Run(
                prompt,
                o,
                step -> {
                    if step.OutputTokenCount == 8 && cp == nil {
                        cp = step.Generator.Checkpoint()
                        if strategy == SnapshotStrategy.StateCopy {
                            Assert.True(cp.StateBytes > 0L)
                        }
                    }
                    if step.OutputTokenCount == 20 && !rolled {
                        rolled = true
                        return StepAction.RollbackTo(cp!!)
                    }
                    StepAction.Continue
                }
            )
            Assert.Equal(1, r.Rollbacks)
            Assert.Equal(baseline.Tokens, r.Tokens)
            Assert.Equal(baseline.Text, r.Text)
        }
    }

    @Fact
    public func Generate_RollbackAndBan_Diverges_AndGrammarStateFollows() {
        guard let s = TestModel.Session() else {
            return
        }
        let gbnf = "root ::= \"let \" [a-z]+ \" = \" [0-9]+ \"\\n\""
        let prompt = TestModel.ChatPrompt(s, "Write one G# line that binds the number 42 to a name.")
        using let sampler = s.CreateSampler(SamplingOptions.Greedy().WithGrammar(gbnf))
        let gen = TokenGenerator(s, sampler)
        var cp GenerationCheckpoint? = nil
        var firstTry = ""
        var banned = -1
        let o = GenerationOptions()
        o.MaxTokens = 40
        let r = gen.Run(
            prompt,
            o,
            step -> {
                let g = step.Generator
                if cp == nil {
                    cp = g.Checkpoint()
                    return StepAction.Continue
                }
                let c = cp
                if banned < 0 && g.Text.Contains(" = ") {
                    // Reject the first name: deny the first token after the checkpoint and roll back.
                    firstTry = g.Text
                    banned = g.OutputTokens()[c.OutputTokenCount]
                    g.Mask = TokenMask.DenyTokens(banned)
                    return StepAction.RollbackTo(c)
                }
                if banned >= 0 && g.OutputTokenCount > c.OutputTokenCount {
                    g.Mask = nil
                }
                StepAction.Continue
            }
        )
        Assert.Equal(1, r.Rollbacks)
        Assert.Equal(StopReason.EndOfGeneration, r.Reason)
        Assert.Matches(Regex("^let [a-z]+ = [0-9]+\n$"), r.Text)
        Assert.StartsWith("let ", firstTry)
        Assert.NotEqual(banned, r.Tokens[cp!!.OutputTokenCount])
    }

    // LlamaCppBackend.ScoreBatch rewinds the shared prefix with seq_rm on pure-attention models.
    // Every branch of a multi-branch batch must match the same branch scored alone (fresh prefix,
    // no rewind).
    @Fact
    public func ScoreBatch_SeqRmBranches_MatchFreshPrefixBranches() {
        guard let path = TestModel.Path() else {
            return
        }
        if !LlamaCppInterop.IsAvailable() {
            return
        }
        using let backend = LlamaCppBackend(path, nGpuLayers: 0, nCtx: 2048U, nBatch: 512U)
        Assert.False(backend.IsHybridOrRecurrent)
        let request = DecisionRequest.Create(
            "qwen3",
            "The order arrived 12 days ago. Returns are allowed within 30 days. The box is unopened.",
            NamedQuestion("q_choice", Question.ChoiceFromKeys("What should support do?", "refund", "deny", "escalate")),
            NamedQuestion("q_noul", Question.Noul("Is the order eligible for a return?", "Yes", "No")),
            NamedQuestion("q_score", Question.Score("How urgent is this?", "Low", "Medium", "High"))
        )
        let plan = PromptPlanner.Plan(request)
        Assert.True(plan.Branches.Length >= 3)
        let together = backend.ScoreBatch(plan, request)
        for b in 0 ... plan.Branches.Length {
            let one = PlannedPromptBatch()
            one.Model = plan.Model
            one.Policy = plan.Policy
            one.FenceNonce = plan.FenceNonce
            one.SharedPrefix = plan.SharedPrefix
            one.Branches = []PlannedQuestionBranch{plan.Branches[b]}
            let alone = backend.ScoreBatch(one, request).BranchResults[0].LabelLogits
            let inBatch = together.BranchResults[b].LabelLogits
            Assert.Equal(alone.Length, inBatch.Length)
            for i in 0 ... alone.Length {
                Assert.True(Math.Abs(alone[i] - inBatch[i]) < 1e-3, "branch $b label $i: ${alone[i]} vs ${inBatch[i]}")
            }
        }
    }
}
