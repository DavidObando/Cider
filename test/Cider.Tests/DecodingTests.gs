package Cider.Tests

import Cider.Native
import System
import System.Collections.Generic
import System.Reflection
import System.Runtime.InteropServices
import System.Text
import Xunit

// Deterministic in-memory engine: the preferred next token is (last + 1) % vocab, with a small
// preference for (last + 2) % vocab. Token bytes include a split euro sign (E2 | 82 AC).
public class FakeEngine : IDecodingEngine {
    public let Vocab int32
    public let Sequence List[int32] = List[int32]()
    public var Evaluations int32 = 0
    public var Truncations int32 = 0
    public var CanTruncate bool = true
    private let logits[]float32
    private var valid bool = false

    public init(vocab int32) {
        Vocab = vocab
        logits = [vocab]float32
    }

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
        let last = Sequence[Sequence.Count - 1]
        for i in 0 ... Vocab {
            logits[i] = 0.0F
        }
        logits[(last + 1) % Vocab] = 5.0F
        logits[(last + 2) % Vocab] = 4.0F
        valid = true
    }

    public func TruncateTo(position int32) bool {
        if !CanTruncate {
            return false
        }
        Sequence.RemoveRange(position, Sequence.Count - position)
        Truncations = Truncations + 1
        valid = false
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
    }

    public func TokenBytes(token int32)[]uint8 {
        if token == 5 {
            return []uint8{uint8(0xE2)}
        }
        if token == 6 {
            return []uint8{uint8(0x82), uint8(0xAC)}
        }
        return []uint8{uint8(0x61 + token)}
    }

    public func IsEndOfGeneration(token int32) bool -> token == Vocab - 1
}

// Saved state of FakeSampler.
public class FakeSamplerState : IDisposable {
    public let Accepted int32
    public var Disposed bool = false
    public var DisposeCount int32 = 0

    public init(accepted int32) {
        Accepted = accepted
    }

    public func Dispose() {
        Disposed = true
        DisposeCount = DisposeCount + 1
    }

    public func (IDisposable) Dispose() {
        Dispose()
    }
}

// Managed argmax sampler with a counter standing in for grammar state.
public class FakeSampler : ITokenSampler {
    public var Accepted int32 = 0
    public let Captured List[FakeSamplerState] = List[FakeSamplerState]()

    public func Sample(logits[]float32, mask TokenMask?) int32 {
        let ids = [logits.Length]int32
        let values = [logits.Length]float32
        let n = if let m = mask {
            m.Apply(logits, ids, values)
        } else {
            for i in 0 ... logits.Length {
                ids[i] = i
                values[i] = logits[i]
            }
            logits.Length
        }
        if n == 0 {
            return -1
        }
        var best = 0
        for i in 1 ... n {
            if values[i] > values[best] {
                best = i
            }
        }
        return ids[best]
    }

    public func Accept(token int32) {
        Accepted = Accepted + 1
    }

    public func CaptureState() IDisposable? {
        let s = FakeSamplerState(Accepted)
        Captured.Add(s)
        return s
    }

    public func RestoreState(state IDisposable?) {
        if let s = state as FakeSamplerState {
            Accepted = s.Accepted
        }
    }

    public func Dispose() { }

    public func (IDisposable) Dispose() { }
}

public class DecodingTests {
    shared {
        private func Bytes(values ...int32)[]uint8 {
            let b = [values.Length]uint8
            for i in 0 ... values.Length {
                b[i] = uint8(values[i])
            }
            return b
        }

        private func Opts(maxTokens int32) GenerationOptions {
            let o = GenerationOptions()
            o.MaxTokens = maxTokens
            return o
        }
    }

    @Fact
    public func Utf8Decoder_JoinsMultiByteCharactersSplitAcrossPieces() {
        let full = Encoding.UTF8.GetBytes("aé€😀z")
        // Every split point of every character must produce the same text.
        for cut1 in 1 ... full.Length {
            for cut2 in cut1 ... full.Length {
                let d = Utf8PieceDecoder()
                let sb = StringBuilder()
                sb.Append(d.Push(full[0 .. cut1]))
                sb.Append(d.Push(full[cut1 .. cut2]))
                sb.Append(d.Push(full[cut2 ..]))
                sb.Append(d.Flush())
                Assert.Equal("aé€😀z", sb.ToString())
            }
        }
    }

    @Fact
    public func Utf8Decoder_HoldsIncompleteBytesAndEmitsOnlyCompleteText() {
        let d = Utf8PieceDecoder()
        Assert.Equal("", d.Push(DecodingTests.Bytes(0xF0, 0x9F)))
        Assert.Equal(2, d.PendingByteCount)
        Assert.Equal("", d.Push(DecodingTests.Bytes(0x98)))
        Assert.Equal("😀A", d.Push(DecodingTests.Bytes(0x80, 0x41)))
        Assert.Equal(0, d.PendingByteCount)
    }

    @Fact
    public func Utf8Decoder_ReplacesInvalidBytesInsteadOfStalling() {
        let d = Utf8PieceDecoder()
        // A lone continuation byte and an invalid lead byte are emitted immediately as U+FFFD.
        Assert.Equal("�a", d.Push(DecodingTests.Bytes(0x80, 0x61)))
        Assert.Equal("�b", d.Push(DecodingTests.Bytes(0xFF, 0x62)))
        // A truncated sequence followed by ASCII is invalid, not pending.
        Assert.Equal("�c", d.Push(DecodingTests.Bytes(0xE2, 0x82, 0x63)))
        // Incomplete bytes left at the end flush as U+FFFD.
        Assert.Equal("", d.Push(DecodingTests.Bytes(0xE2, 0x82)))
        Assert.Equal("�", d.Flush())
        Assert.Equal(0, d.PendingByteCount)
    }

    @Fact
    public func Utf8Decoder_CaptureAndRestore() {
        let d = Utf8PieceDecoder()
        d.Push(DecodingTests.Bytes(0xE2))
        let saved = d.Capture()
        Assert.Equal("€", d.Push(DecodingTests.Bytes(0x82, 0xAC)))
        d.Restore(saved)
        Assert.Equal(1, d.PendingByteCount)
        Assert.Equal("€", d.Push(DecodingTests.Bytes(0x82, 0xAC)))
    }

    @Fact
    public func TokenMask_AllowDenyAndBias() {
        let logits = []float32{1.0F, 2.0F, 3.0F, 4.0F, 5.0F}
        let ids = [5]int32
        let values = [5]float32

        let allow = TokenMask.AllowOnly(4, 1, 1, 9)
        Assert.Equal(2, allow.Apply(logits, ids, values))
        Assert.Equal(1, ids[0])
        Assert.Equal(4, ids[1])
        Assert.True(allow.IsAllowed(1))
        Assert.False(allow.IsAllowed(2))

        // Allow twice intersects.
        allow.Allow([]int32{1, 2})
        Assert.Equal(1, allow.Apply(logits, ids, values))
        Assert.Equal(1, ids[0])

        let deny = TokenMask.DenyTokens(0, 4)
        Assert.Equal(3, deny.Apply(logits, ids, values))
        Assert.Equal(1, ids[0])
        Assert.Equal(3, ids[2])

        let bias = TokenMask().AddBias(0, 10.0F).AddBias(0, 1.0F).AddBias(2, Single.NegativeInfinity)
        Assert.Equal(4, bias.Apply(logits, ids, values))
        Assert.Equal(0, ids[0])
        Assert.Equal(12.0F, values[0])
        Assert.False(bias.IsAllowed(2))

        let dense = TokenMask().SetDenseBias([]float32{0.0F, Single.NegativeInfinity, 0.5F, 0.0F, 0.0F})
        Assert.Equal(4, dense.Apply(logits, ids, values))
        Assert.Equal(2, ids[1])
        Assert.Equal(3.5F, values[1])

        Assert.True(TokenMask().IsEmpty)
        Assert.False(deny.IsEmpty)
    }

    @Fact
    public func TokenMask_DeniedFlagsAreRecompiledAfterChanges() {
        let m = TokenMask.DenyTokens(1)
        let f1 = m.DeniedFlags(4) ?? throw InvalidOperationException()
        Assert.True(f1[1])
        Assert.False(f1[2])
        m.Deny([]int32{2})
        let f2 = m.DeniedFlags(4) ?? throw InvalidOperationException()
        Assert.True(f2[2])
        Assert.Null(TokenMask().DeniedFlags(4))
    }

    @Fact
    public func SamplingOptions_Validate() {
        SamplingOptions.Greedy().Validate()
        SamplingOptions.WithTemperature(0.7F, 42U, 40, 0.9F, 0.05F).Validate()
        Assert.True(SamplingOptions.Greedy().IsGreedy)
        Assert.False(SamplingOptions.WithTemperature(0.7F).IsGreedy)

        let badP = SamplingOptions.WithTemperature(0.7F, topP: 0.0F)
        Assert.Throws[ArgumentException](() -> badP.Validate())
        let badK = SamplingOptions.WithTemperature(0.7F, topK: -1)
        Assert.Throws[ArgumentException](() -> badK.Validate())
        let badMinP = SamplingOptions.WithTemperature(0.7F, minP: 1.0F)
        Assert.Throws[ArgumentException](() -> badMinP.Validate())
        let blankGrammar = SamplingOptions.Greedy().WithGrammar("  ")
        Assert.Throws[ArgumentException](() -> blankGrammar.Validate())
    }

    @Fact
    public func Generator_StreamsTextAndStopsAtMaxTokens() {
        let engine = FakeEngine(16)
        let gen = TokenGenerator(engine, FakeSampler())
        let deltas = List[string]()
        let result = gen.Run(
            []int32{0},
            DecodingTests.Opts(4),
            step -> {
                deltas.Add(step.TextDelta)
                StepAction.Continue
            }
        )
        Assert.Equal([]int32{1, 2, 3, 4}, result.Tokens)
        Assert.Equal("bcde", result.Text)
        Assert.Equal(StopReason.MaxTokens, result.Reason)
        Assert.Equal(4, deltas.Count)
        // The last sampled token is never evaluated.
        Assert.Equal(4, engine.Sequence.Count)
    }

    @Fact
    public func Generator_DecodesPartialUtf8TokensIntoWholeCharacters() {
        let engine = FakeEngine(16)
        let gen = TokenGenerator(engine, FakeSampler())
        let deltas = List[string]()
        // Prompt ends in 4, so the greedy path is 5 (E2), 6 (82 AC), 7.
        let result = gen.Run(
            []int32{4},
            DecodingTests.Opts(3),
            step -> {
                deltas.Add(step.TextDelta)
                StepAction.Continue
            }
        )
        Assert.Equal("€h", result.Text)
        Assert.Equal("", deltas[0])
        Assert.Equal("€", deltas[1])
        Assert.Equal("h", deltas[2])
    }

    @Fact
    public func Generator_StopsAtEndOfGenerationAndOnCallback() {
        let engine = FakeEngine(8)
        let r1 = TokenGenerator(engine, FakeSampler()).Run([]int32{5}, DecodingTests.Opts(10))
        Assert.Equal(StopReason.EndOfGeneration, r1.Reason)
        Assert.Equal([]int32{6, 7}, r1.Tokens)

        let r2 = TokenGenerator(FakeEngine(8), FakeSampler()).Run(
            []int32{0},
            DecodingTests.Opts(10),
            step -> {
                if step.OutputTokenCount == 2 {
                    StepAction.Stop
                } else {
                    StepAction.Continue
                }
            }
        )
        Assert.Equal(StopReason.Callback, r2.Reason)
        Assert.Equal(2, r2.Tokens.Length)
    }

    @Fact
    public func Generator_MaskChangesTheNextToken() {
        let gen = TokenGenerator(FakeEngine(16), FakeSampler())
        let result = gen.Run(
            []int32{0},
            DecodingTests.Opts(3),
            step -> {
                // After token 1, deny the preferred next token (2) so the runner-up (3) wins.
                if step.Token == 1 {
                    step.Generator.Mask = TokenMask.DenyTokens(2)
                } else {
                    step.Generator.Mask = nil
                }
                StepAction.Continue
            }
        )
        Assert.Equal([]int32{1, 3, 4}, result.Tokens)
    }

    @Fact
    public func Generator_NoCandidatesStopsCleanly() {
        let gen = TokenGenerator(FakeEngine(4), FakeSampler())
        gen.Mask = TokenMask.AllowOnly()
        let result = gen.Run([]int32{0}, DecodingTests.Opts(3))
        Assert.Equal(StopReason.NoCandidates, result.Reason)
        Assert.Equal(0, result.Tokens.Length)
    }

    @Fact
    public func Generator_RollbackRestoresOutputSamplerAndSequence() {
        for strategy in[]SnapshotStrategy{SnapshotStrategy.Truncate, SnapshotStrategy.StateCopy} {
            let engine = FakeEngine(16)
            let sampler = FakeSampler()
            let gen = TokenGenerator(engine, sampler)
            var cp GenerationCheckpoint? = nil
            var rolledBack = false
            var acceptedAtCheckpoint = -1
            let opts = DecodingTests.Opts(5)
            opts.Strategy = strategy
            let result = gen.Run(
                []int32{0},
                opts,
                step -> {
                    if step.Token == 2 && cp == nil {
                        cp = step.Generator.Checkpoint()
                        acceptedAtCheckpoint = sampler.Accepted
                        return StepAction.Continue
                    }
                    if step.Token == 4 && !rolledBack {
                        rolledBack = true
                        Assert.Equal("bcde", step.Generator.Text)
                        // Ban the token after the checkpoint so the retry diverges.
                        step.Generator.Mask = TokenMask.DenyTokens(3)
                        return StepAction.RollbackTo(cp!!)
                    }
                    if step.Token == 4 && rolledBack {
                        // Sampler state was restored to the checkpoint and then advanced once (token 4).
                        Assert.Equal(acceptedAtCheckpoint + 1, sampler.Accepted)
                    }
                    step.Generator.Mask = nil
                    StepAction.Continue
                }
            )
            Assert.Equal(1, result.Rollbacks)
            Assert.Equal([]int32{1, 2, 4, 5, 6}, result.Tokens)
            Assert.Equal("bc" + "e" + "€", result.Text)
            Assert.Equal(StopReason.MaxTokens, result.Reason)
            // The model sequence holds the prompt and every output token except the last (pending) one.
            Assert.Equal([]int32{0, 1, 2, 4, 5}, engine.Sequence.ToArray())
            if strategy == SnapshotStrategy.Truncate {
                Assert.Equal(1, engine.Truncations)
            } else {
                Assert.Equal(0, engine.Truncations)
            }
            // Checkpoints (and their sampler states) are released when the run ends.
            Assert.True(sampler.Captured[0].Disposed)
        }
    }

    @Fact
    public func Generator_SameCheckpointCanBeRestoredRepeatedly() {
        let engine = FakeEngine(16)
        let gen = TokenGenerator(engine, FakeSampler())
        var cp GenerationCheckpoint? = nil
        let opts = DecodingTests.Opts(4)
        opts.MaxSteps = 1000
        let result = gen.Run(
            []int32{0},
            opts,
            step -> {
                if step.Token == 1 {
                    cp = step.Generator.Checkpoint()
                    return StepAction.Continue
                }
                // Greedy replays the same token after each rollback; the budget ends the loop.
                return StepAction.RollbackTo(cp!!)
            }
        )
        Assert.Equal(StopReason.RollbackLimit, result.Reason)
        Assert.Equal(64, result.Rollbacks)
        Assert.Equal([]int32{1, 2}, result.Tokens)
    }

    @Fact
    public func Generator_DisposeCheckpointReleasesStateAndKeepsLaterCheckpointUsable() {
        let sampler = FakeSampler()
        let gen = TokenGenerator(FakeEngine(16), sampler)
        let opts = DecodingTests.Opts(4)
        opts.Strategy = SnapshotStrategy.StateCopy
        var first GenerationCheckpoint? = nil
        var second GenerationCheckpoint? = nil
        var rolled = false
        let result = gen.Run(
            []int32{0},
            opts,
            step -> {
                if step.OutputTokenCount == 1 && first == nil {
                    first = step.Generator.Checkpoint()
                } else if step.OutputTokenCount == 2 && second == nil {
                    second = step.Generator.Checkpoint()
                } else if step.OutputTokenCount == 3 && !rolled {
                    let a = first!!
                    let b = second!!
                    let before = a.StateBytes + b.StateBytes
                    Assert.True(a.StateBytes > 0L)
                    Assert.True(b.StateBytes > 0L)
                    a.Dispose()
                    a.Dispose()
                    Assert.True(a.IsInvalidated)
                    Assert.Equal(0L, a.StateBytes)
                    Assert.True(a.StateBytes + b.StateBytes < before)
                    Assert.Equal(1, sampler.Captured[0].DisposeCount)
                    rolled = true
                    return StepAction.RollbackTo(b)
                }
                StepAction.Continue
            }
        )
        Assert.Equal(1, result.Rollbacks)
        Assert.Equal([]int32{1, 2, 3, 4}, result.Tokens)
        Assert.True(second!!.IsInvalidated)
        Assert.Equal(0L, second!!.StateBytes)
        Assert.Equal(1, sampler.Captured[0].DisposeCount)
        Assert.Equal(1, sampler.Captured[1].DisposeCount)
    }

    @Fact
    public func Generator_RestoringDisposedCheckpointThrows() {
        let gen = TokenGenerator(FakeEngine(16), FakeSampler())
        let opts = DecodingTests.Opts(4)
        opts.Strategy = SnapshotStrategy.StateCopy
        var cp GenerationCheckpoint? = nil
        Assert.Throws[InvalidOperationException](
            () -> gen.Run(
                []int32{0},
                opts,
                step -> {
                    if cp == nil {
                        let captured = step.Generator.Checkpoint()
                        cp = captured
                        Assert.True(captured.StateBytes > 0L)
                        captured.Dispose()
                        return StepAction.Continue
                    }
                    return StepAction.RollbackTo(cp)
                }
            )
        )
        let released = cp ?? throw InvalidOperationException("checkpoint was not captured")
        Assert.True(released.IsInvalidated)
        Assert.Equal(0L, released.StateBytes)
    }

    @Fact
    public func Generator_TruncateFailureIsReported() {
        let engine = FakeEngine(16)
        engine.CanTruncate = false
        let gen = TokenGenerator(engine, FakeSampler())
        var cp GenerationCheckpoint? = nil
        let opts = DecodingTests.Opts(4)
        opts.Strategy = SnapshotStrategy.Truncate
        Assert.Throws[InvalidOperationException](
            () -> {
                gen.Run(
                    []int32{0},
                    opts,
                    step -> {
                        if cp == nil {
                            cp = step.Generator.Checkpoint()
                            return StepAction.Continue
                        }
                        return StepAction.RollbackTo(cp)
                    }
                )
            }
        )
    }

    @Fact
    public func Generator_StepLimitBoundsWork() {
        let gen = TokenGenerator(FakeEngine(16), FakeSampler())
        var cp GenerationCheckpoint? = nil
        let opts = DecodingTests.Opts(4)
        opts.MaxSteps = 10
        opts.MaxRollbacks = 1000
        let result = gen.Run(
            []int32{0},
            opts,
            step -> {
                if cp == nil {
                    cp = step.Generator.Checkpoint()
                    return StepAction.Continue
                }
                return StepAction.RollbackTo(cp)
            }
        )
        Assert.Equal(StopReason.StepLimit, result.Reason)
        Assert.Equal(10, result.Steps)
    }

    @Fact
    public func Interop_DeclaresNoBoolReturningImports() {
        // G# drops `@return: MarshalAs(U1)`, so a bool-returning import would read a 4-byte BOOL.
        var imports = 0
        for m in typeof(LlamaCppInterop).GetMethods(BindingFlags.Public | BindingFlags.Static) {
            if m.GetCustomAttribute[DllImportAttribute]() != nil {
                imports = imports + 1
                Assert.True(m.ReturnType != typeof(bool), "${m.Name} returns bool; declare it as uint8")
            }
        }
        Assert.True(imports > 40)
    }

    @Fact
    public func Generator_RollbackInvalidatesLaterCheckpoints() {
        let gen = TokenGenerator(FakeEngine(16), FakeSampler())
        let opts = DecodingTests.Opts(10)
        opts.Strategy = SnapshotStrategy.StateCopy
        var early GenerationCheckpoint? = nil
        var late GenerationCheckpoint? = nil
        var phase = 0
        Assert.Throws[InvalidOperationException](
            () -> {
                gen.Run(
                    []int32{0},
                    opts,
                    step -> {
                        if step.Token == 1 && early == nil {
                            early = step.Generator.Checkpoint()
                            return StepAction.Continue
                        }
                        if step.Token == 3 && late == nil {
                            let captured = step.Generator.Checkpoint()
                            late = captured
                            Assert.True(captured.StateBytes > 0L)
                            return StepAction.Continue
                        }
                        if step.Token == 4 && phase == 0 {
                            phase = 1
                            return StepAction.RollbackTo(early!!)
                        }
                        if step.Token == 4 && phase == 1 {
                            // Output has regrown past `late`, but `late` was taken after `early`.
                            Assert.True(late!!.IsInvalidated)
                            Assert.Equal(0L, late!!.StateBytes)
                            Assert.False(early!!.IsInvalidated)
                            phase = 2
                            return StepAction.RollbackTo(late!!)
                        }
                        StepAction.Continue
                    }
                )
            }
        )
        Assert.Equal(2, phase)
    }
}
