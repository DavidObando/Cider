package Cider.Tests

import Cider.Native
import System
import System.Collections.Generic
import Xunit

// FakeEngine's model (the next token is (last + 1) % vocab, then (last + 2) % vocab) as a speculative target.
public class FakeSpeculativeEngine : IDecodingEngine, ISpeculativeTarget {
    public let Vocab int32
    public let Sequence List[int32] = List[int32]()
    public var Evaluations int32 = 0
    public var Verifications int32 = 0
    public var Trims int32 = 0
    public var DraftStateRestores int32 = 0
    public var MaxDraft int32 = 4
    private let logits[]float32
    private let rows List[[]float32] = List[[]float32]()
    private var valid bool = false
    private var lastBatchStart int32 = -1

    public init(vocab int32) {
        Vocab = vocab
        logits = [vocab]float32
    }

    private func Fill(target[]float32, last int32) {
        for i in 0 ... Vocab {
            target[i] = 0.0F
        }
        target[(last + 1) % Vocab] = 5.0F
        target[(last + 2) % Vocab] = 4.0F
    }

    public prop MaxDraftTokens int32 -> MaxDraft
    public var Capacity int32 = 1 << 20
    public prop ContextSize int32 -> Capacity

    public func GetVocabSize() int32 -> Vocab

    public func GetPosition() int32 -> Sequence.Count

    public func GetLogits()[]float32 {
        if !valid {
            throw InvalidOperationException("no logits")
        }
        return logits
    }

    public func Evaluate(tokens[]int32) {
        Sequence.AddRange(tokens)
        Evaluations = Evaluations + 1
        Fill(logits, Sequence[Sequence.Count - 1])
        valid = true
        lastBatchStart = -1
    }

    public func EvaluateForVerification(tokens[]int32) {
        Assert.InRange(tokens.Length, 1, MaxDraft + 1)
        Assert.True(Sequence.Count + tokens.Length <= Capacity, "the verification overflows the context")
        lastBatchStart = Sequence.Count
        rows.Clear()
        for t in tokens {
            Sequence.Add(t)
            let row = [Vocab]float32
            Fill(row, t)
            rows.Add(row)
        }
        Verifications = Verifications + 1
        valid = false
    }

    public func GetVerificationLogits(row int32)[]float32 -> rows[row]

    public func TrimVerified(newPosition int32) {
        Assert.InRange(newPosition, lastBatchStart, Sequence.Count)
        if newPosition < Sequence.Count {
            Sequence.RemoveRange(newPosition, Sequence.Count - newPosition)
            Trims = Trims + 1
        }
        valid = false
    }

    public func CaptureDraftState() object? -> Sequence.Count

    public func RestoreDraftState(state object?) {
        Assert.Equal(Sequence.Count, state as int32? ?? -1)
        DraftStateRestores = DraftStateRestores + 1
    }

    public func TruncateTo(position int32) bool {
        Sequence.RemoveRange(position, Sequence.Count - position)
        valid = false
        lastBatchStart = -1
        return true
    }

    public func CaptureState() SequenceState {
        let bytes = [Sequence.Count * 4]uint8
        Buffer.BlockCopy(Sequence.ToArray(), 0, bytes, 0, bytes.Length)
        return SequenceState(Sequence.Count, bytes)
    }

    public func RestoreState(state SequenceState) {
        let toks = [state.Data.Length / 4]int32
        Buffer.BlockCopy(state.Data, 0, toks, 0, state.Data.Length)
        Sequence.Clear()
        Sequence.AddRange(toks)
        valid = false
        lastBatchStart = -1
    }

    public func TokenBytes(token int32)[]uint8 -> []uint8{uint8(0x61 + token)}

    public func IsEndOfGeneration(token int32) bool -> token == Vocab - 1
}

// Drafts the fake model's own continuation, except that tokens divisible by WrongEvery are replaced by a wrong
// one, so some drafts are rejected part-way.
public class ScriptedDraftSource : ISpeculativeDraftSource {
    public var WrongEvery int32 = 3
    public var Calls int32 = 0
    // When non-empty, every draft is this.
    public var Override[]int32 = []int32{}

    public func Draft(history IReadOnlyList[int32], maxTokens int32)[]int32 {
        Calls = Calls + 1
        if Override.Length > 0 {
            return Override
        }
        let result = [maxTokens]int32
        var last = history[history.Count - 1]
        for i in 0 ... maxTokens {
            var next = (last + 1) % 16
            if WrongEvery > 0 && next % WrongEvery == 0 {
                next = (next + 5) % 16
            }
            result[i] = next
            last = next
        }
        return result
    }
}

public class SpeculativeDecodingTests {
    shared {
        private func Opts(maxTokens int32, source ISpeculativeDraftSource?) GenerationOptions {
            let o = GenerationOptions()
            o.MaxTokens = maxTokens
            o.StopAtEndOfGeneration = false
            if let s = source {
                o.Speculative = SpeculativeOptions(s, 4)
            }
            return o
        }
    }

    @Fact
    public func Drafts_LeaveTheGeneratedTokensUnchanged() {
        let plainEngine = FakeSpeculativeEngine(16)
        let plain = TokenGenerator(plainEngine, FakeSampler()).Run([]int32{0}, SpeculativeDecodingTests.Opts(40, nil))

        let engine = FakeSpeculativeEngine(16)
        let source = ScriptedDraftSource()
        let result = TokenGenerator(engine, FakeSampler()).Run([]int32{0}, SpeculativeDecodingTests.Opts(40, source))

        Assert.Equal(plain.Tokens, result.Tokens)
        Assert.Equal(plain.Text, result.Text)
        Assert.Equal(plainEngine.Sequence.ToArray(), engine.Sequence.ToArray())
        Assert.Equal(40, result.Steps)
        Assert.True(result.DraftRounds > 0)
        Assert.True(result.AcceptedDraftTokens > 0)
        Assert.True(result.AcceptedDraftTokens < result.DraftedTokens, "some drafts must be rejected")
        Assert.True(engine.Trims > 0)
        Assert.Equal(result.DraftRounds, engine.Verifications)
        // Fewer target evaluations than tokens.
        Assert.True(engine.Evaluations + engine.Verifications < plainEngine.Evaluations)
        Assert.Equal(0, plain.DraftRounds)
        Assert.Equal(0.0, plain.DraftAcceptance)
    }

    @Fact
    public func PerfectDrafts_EndWithTheLastTokenPending() {
        let engine = FakeSpeculativeEngine(16)
        let source = ScriptedDraftSource()
        source.WrongEvery = 0
        let result = TokenGenerator(engine, FakeSampler()).Run([]int32{0}, SpeculativeDecodingTests.Opts(7, source))
        Assert.Equal([]int32{1, 2, 3, 4, 5, 6, 7}, result.Tokens)
        // The last output token is pending (not evaluated), as without drafts.
        Assert.Equal([]int32{0, 1, 2, 3, 4, 5, 6}, engine.Sequence.ToArray())
        Assert.Equal(result.DraftedTokens, result.AcceptedDraftTokens)
        // Drafts never run past MaxTokens: the one-token prompt is verified with 4 drafts (tokens 1-5), which
        // leaves room for a single draft (tokens 6-7).
        Assert.Equal(2, result.DraftRounds)
        Assert.Equal(5, result.AcceptedDraftTokens)
        Assert.Equal(0, engine.Evaluations)
    }

    // A draft that would overflow the target's context is shortened, so a run that fits without drafts fits
    // with them.
    @Fact
    public func Drafts_FitTheTargetsContext() {
        let engine = FakeSpeculativeEngine(16)
        engine.Capacity = 4
        let source = ScriptedDraftSource()
        source.WrongEvery = 0
        let result = TokenGenerator(engine, FakeSampler()).Run(
            []int32{0},
            SpeculativeDecodingTests.Opts(40, source),
            step -> if step.Token == 4 {
                StepAction.Stop
            } else {
                StepAction.Continue
            }
        )
        Assert.Equal([]int32{1, 2, 3, 4}, result.Tokens)
        Assert.Equal(StopReason.Callback, result.Reason)
        // The prompt token and three drafts fill the context.
        Assert.Equal(3, result.DraftedTokens)
        Assert.Equal([]int32{0, 1, 2, 3}, engine.Sequence.ToArray())
    }

    // A callback that throws inside a draft leaves the target as it would without drafts: the token it threw
    // at is pending, the tokens before it are evaluated.
    @Fact
    public func ExceptionInsideADraft_KeepsTheEvaluatedSequence() {
        for spec in[]bool{false, true} {
            let engine = FakeSpeculativeEngine(16)
            let source = ScriptedDraftSource()
            source.WrongEvery = 0
            let opts = SpeculativeDecodingTests.Opts(
                40,
                if spec {
                    source
                } else {
                    nil
                }
            )
            Assert.Throws[InvalidOperationException](
                () -> TokenGenerator(engine, FakeSampler()).Run(
                    []int32{0},
                    opts,
                    step -> {
                        if step.Token == 3 {
                            throw InvalidOperationException("callback failed")
                        }
                        StepAction.Continue
                    }
                )
            )
            Assert.Equal([]int32{0, 1, 2}, engine.Sequence.ToArray())
        }
    }

    // A checkpoint settles the draft inside the callback; the token it was taken at still counts as accepted.
    @Fact
    public func CheckpointInsideADraft_CountsTheAcceptedToken() {
        let engine = FakeSpeculativeEngine(16)
        let source = ScriptedDraftSource()
        source.WrongEvery = 0
        let opts = SpeculativeDecodingTests.Opts(7, source)
        opts.Strategy = SnapshotStrategy.Truncate
        let result = TokenGenerator(engine, FakeSampler()).Run(
            []int32{0},
            opts,
            step -> {
                if step.Token == 2 {
                    let cp = step.Generator.Checkpoint()
                    Assert.NotNull(cp.DraftState)
                    // A disposed checkpoint lets go of the draft source's state.
                    cp.Dispose()
                    Assert.Null(cp.DraftState)
                }
                StepAction.Continue
            }
        )
        Assert.Equal([]int32{1, 2, 3, 4, 5, 6, 7}, result.Tokens)
        Assert.Equal([]int32{0, 1, 2, 3, 4, 5, 6}, engine.Sequence.ToArray())
        // The first draft (1-4) is accepted up to the checkpoint at 2, which drops 3-4; the second (3-6) is
        // accepted whole, and the verification adds 7.
        Assert.Equal(2, result.DraftRounds)
        Assert.Equal(8, result.DraftedTokens)
        Assert.Equal(6, result.AcceptedDraftTokens)
    }

    @Fact
    public func StopInsideADraft_DropsTheRestOfIt() {
        for eog in[]bool{false, true} {
            let engine = FakeSpeculativeEngine(16)
            let source = ScriptedDraftSource()
            source.WrongEvery = 0
            let opts = SpeculativeDecodingTests.Opts(40, source)
            opts.StopAtEndOfGeneration = eog
            let result = TokenGenerator(engine, FakeSampler()).Run(
                []int32{9},
                opts,
                step -> if !eog && step.Token == 12 {
                    StepAction.Stop
                } else {
                    StepAction.Continue
                }
            )
            if eog {
                // Token 15 ends the generation.
                Assert.Equal([]int32{10, 11, 12, 13, 14, 15}, result.Tokens)
                Assert.Equal(StopReason.EndOfGeneration, result.Reason)
                Assert.Equal([]int32{9, 10, 11, 12, 13, 14}, engine.Sequence.ToArray())
            } else {
                Assert.Equal([]int32{10, 11, 12}, result.Tokens)
                Assert.Equal(StopReason.Callback, result.Reason)
                Assert.Equal([]int32{9, 10, 11}, engine.Sequence.ToArray())
            }
        }
    }

    @Fact
    public func CheckpointsAndRollbacks_MatchGenerationWithoutDrafts() {
        for strategy in[]SnapshotStrategy{SnapshotStrategy.Truncate, SnapshotStrategy.StateCopy} {
            let runs = List[(GenerationResult, []int32, FakeSpeculativeEngine)]()
            for drafting in[]bool{false, true} {
                let engine = FakeSpeculativeEngine(16)
                let source = ScriptedDraftSource()
                source.WrongEvery = 0
                let sampler = FakeSampler()
                var cp GenerationCheckpoint? = nil
                var rolledBack = false
                let opts = SpeculativeDecodingTests.Opts(
                    12,
                    if drafting {
                        source
                    } else {
                        nil
                    }
                )
                opts.Strategy = strategy
                let result = TokenGenerator(engine, sampler).Run(
                    []int32{0},
                    opts,
                    step -> {
                        if step.Token == 2 && cp == nil {
                            cp = step.Generator.Checkpoint()
                            return StepAction.Continue
                        }
                        if step.Token == 6 && !rolledBack {
                            rolledBack = true
                            // The retry diverges from the draft at the first token after the checkpoint.
                            step.Generator.Mask = TokenMask.DenyTokens(3)
                            return StepAction.RollbackTo(cp!!)
                        }
                        step.Generator.Mask = nil
                        StepAction.Continue
                    }
                )
                Assert.Equal(1, result.Rollbacks)
                runs.Add((result, engine.Sequence.ToArray(), engine))
            }
            let (plain, plainSequence, _) = runs[0]
            let (drafted, draftedSequence, draftedEngine) = runs[1]
            Assert.Equal(plain.Tokens, drafted.Tokens)
            Assert.Equal(plain.Text, drafted.Text)
            Assert.Equal(plainSequence, draftedSequence)
            Assert.True(drafted.AcceptedDraftTokens > 0)
            if strategy == SnapshotStrategy.Truncate {
                // The truncation checkpoint carried the draft source's state back.
                Assert.Equal(1, draftedEngine.DraftStateRestores)
            } else {
                Assert.Equal(0, draftedEngine.DraftStateRestores)
            }
        }
    }

    @Fact
    public func MaskChangeInsideADraft_TakesEffectOnTheNextToken() {
        let runs = List[[]int32]()
        for drafting in[]bool{false, true} {
            let engine = FakeSpeculativeEngine(16)
            let source = ScriptedDraftSource()
            source.WrongEvery = 0
            let result = TokenGenerator(engine, FakeSampler()).Run(
                []int32{0},
                SpeculativeDecodingTests.Opts(
                    10,
                    if drafting {
                        source
                    } else {
                        nil
                    }
                ),
                step -> {
                    // After token 2, deny 3: the drafted 3 is rejected and 4 follows.
                    step.Generator.Mask = if step.Token == 2 {
                        TokenMask.DenyTokens(3)
                    } else {
                        nil
                    }
                    StepAction.Continue
                }
            )
            runs.Add(result.Tokens)
        }
        Assert.Equal([]int32{1, 2, 4, 5, 6, 7, 8, 9, 10, 11}, runs[0])
        Assert.Equal(runs[0], runs[1])
    }

    @Fact
    public func Drafts_OutsideTheVocabularyAreCut() {
        let engine = FakeSpeculativeEngine(16)
        let source = ScriptedDraftSource()
        source.Override = []int32{1, 99, 3}
        let result = TokenGenerator(engine, FakeSampler()).Run([]int32{0}, SpeculativeDecodingTests.Opts(6, source))
        Assert.Equal([]int32{1, 2, 3, 4, 5, 6}, result.Tokens)
        // Only the in-vocabulary prefix of each draft is verified.
        Assert.True(result.DraftedTokens <= result.DraftRounds)
    }

    @Fact
    public func Drafting_NeedsAPreparedTarget() {
        let source = ScriptedDraftSource()
        Assert.Throws[InvalidOperationException](
            () -> TokenGenerator(FakeEngine(16), FakeSampler()).Run(
                []int32{0},
                SpeculativeDecodingTests.Opts(4, source)
            )
        )
        let unprepared = FakeSpeculativeEngine(16)
        unprepared.MaxDraft = 0
        Assert.Throws[InvalidOperationException](
            () -> TokenGenerator(unprepared, FakeSampler()).Run([]int32{0}, SpeculativeDecodingTests.Opts(4, source))
        )
        // Without a source the options change nothing.
        let opts = GenerationOptions()
        opts.MaxTokens = 3
        opts.Speculative = SpeculativeOptions()
        Assert.Equal([]int32{1, 2, 3}, TokenGenerator(FakeEngine(16), FakeSampler()).Run([]int32{0}, opts).Tokens)
    }

    @Fact
    public func ContextOptions_ValidateDraftSettings() {
        let o = LlamaContextOptions()
        o.MaxDraftTokens = 17
        Assert.Equal("MaxDraftTokens", Assert.Throws[ArgumentOutOfRangeException](() -> o.Validate()).ParamName)
        o.MaxDraftTokens = -1
        Assert.Throws[ArgumentOutOfRangeException](() -> o.Validate())
        o.MaxDraftTokens = 0
        o.MtpDraft = true
        Assert.Equal("MtpDraft", Assert.Throws[ArgumentException](() -> o.Validate()).ParamName)
        let mtp = LlamaContextOptions.Mtp(3)
        mtp.Validate()
        Assert.Equal(3, mtp.MaxDraftTokens)
        Assert.True(mtp.MtpDraft)
        Assert.Equal(3U, mtp.ApplyTo(LlamaContextParams()).n_rs_seq)
        var p = LlamaContextParams()
        p.n_ctx = 4096U
        p.n_batch = 512U
        Assert.EndsWith(
            "SWA cache full, 3 recurrent snapshots for drafts",
            LlamaContextOptions.Describe(mtp.ApplyTo(p))
        )
        Assert.True(mtp.Clone().MtpDraft)
    }
}
