package Cider.Native

import System
import System.Collections.Generic
import System.Diagnostics
import System.Text

// How a checkpoint rewinds the model sequence.
public enum SnapshotStrategy {
    // llama_memory_seq_rm: drops positions after the checkpoint. Cheap; pure-attention models only.
    Truncate,
    // llama_state_seq_get/set_data: host state copy. Hybrid/recurrent sessions retain attention KV
    // in the session and copy only partial state; other engines copy the whole sequence.
    StateCopy,
    // Truncate when the engine supports it, otherwise StateCopy.
    Auto
}

public enum StopReason {
    MaxTokens,
    EndOfGeneration,
    Callback,
    NoCandidates,
    StepLimit,
    RollbackLimit
}

public enum StepActionKind {
    Continue,
    Stop,
    Rollback
}

// What the step callback asks the generator to do next. To change the mask, set
// TokenGenerator.Mask from the callback; it applies from the next sampled token on.
public class StepAction {
    public let Kind StepActionKind
    public let Checkpoint GenerationCheckpoint?

    private init(kind StepActionKind, checkpoint GenerationCheckpoint?) {
        Kind = kind
        Checkpoint = checkpoint
    }

    shared {
        public let Continue StepAction = StepAction(StepActionKind.Continue, nil)
        public let Stop StepAction = StepAction(StepActionKind.Stop, nil)

        // Rewinds the sequence, sampler grammar, output and UTF-8 state to the checkpoint.
        public func RollbackTo(checkpoint GenerationCheckpoint) StepAction ->
        StepAction(StepActionKind.Rollback, checkpoint)
    }
}

// Limits for one TokenGenerator.Run.
public class GenerationOptions {
    // Maximum number of tokens in the final output.
    public var MaxTokens int32 = 256
    // Maximum sampled tokens including those later rolled back. 0 means 8 x MaxTokens.
    public var MaxSteps int32 = 0
    // Maximum number of rollbacks.
    public var MaxRollbacks int32 = 64
    // Stop after an end-of-generation token (the token is kept in Tokens but renders no text).
    public var StopAtEndOfGeneration bool = true
    public var Strategy SnapshotStrategy = SnapshotStrategy.Auto
    // Speculative decoding (ADR-0029): drafts are verified by the engine, which must be an ISpeculativeTarget
    // prepared for drafts (LlamaContextOptions.MaxDraftTokens > 0). The tokens generated are the ones the
    // engine alone would sample, except where batched and single-token logits differ in the last bits.
    public var Speculative SpeculativeOptions? = nil
}

// One sampled token, passed to the step callback after the token is accepted by the sampler and
// appended to the output but before it is evaluated by the model.
public class GenerationStep {
    public let Step int32
    public let Token int32
    public let TextDelta string
    public let IsEndOfGeneration bool
    public let Generator TokenGenerator

    public init(step int32, token int32, textDelta string, isEndOfGeneration bool, generator TokenGenerator) {
        Step = step
        Token = token
        TextDelta = textDelta
        IsEndOfGeneration = isEndOfGeneration
        this.Generator = generator
    }

    // Number of output tokens, including this one.
    public prop OutputTokenCount int32 -> Generator.OutputTokenCount
}

// A point the generator can return to. Dispose it early when it is no longer needed; the generator
// also disposes all remaining checkpoints when the run ends. Restoring the same live checkpoint
// several times is allowed. Rolling back invalidates every checkpoint taken after it.
public class GenerationCheckpoint : IDisposable {
    internal let KvPosition int32
    internal let PendingTokens[]int32
    internal let OutputCount int32
    internal let TextLength int32
    internal let Utf8 Utf8DecoderState
    internal var SamplerState IDisposable?
    internal var State SequenceState?
    internal let RunId int64
    internal var Invalidated bool = false
    // The draft source's state at KvPosition, for a truncation checkpoint of a speculative run.
    internal var DraftState object? = nil

    internal init(
        kvPosition int32,
        pendingTokens[]int32,
        outputCount int32,
        textLength int32,
        utf8 Utf8DecoderState,
        samplerState IDisposable?,
        state SequenceState?,
        runId int64
    ) {
        KvPosition = kvPosition
        PendingTokens = pendingTokens
        OutputCount = outputCount
        TextLength = textLength
        Utf8 = utf8
        SamplerState = samplerState
        State = state
        RunId = runId
    }

    // True after disposal, the end of the run, or rollback to an earlier checkpoint.
    public prop IsInvalidated bool -> Invalidated

    // Number of output tokens kept when restoring this checkpoint.
    public prop OutputTokenCount int32 -> OutputCount

    // Length of the output text kept when restoring this checkpoint.
    public prop OutputTextLength int32 -> TextLength

    // Host bytes held by this checkpoint (non-zero only for SnapshotStrategy.StateCopy).
    public prop StateBytes int64 -> State?.SizeBytes ?? 0L

    public func Dispose() {
        if Invalidated {
            return
        }
        Invalidated = true
        State = nil
        DraftState = nil
        let samplerState = SamplerState
        SamplerState = nil
        samplerState?.Dispose()
    }

    public func (IDisposable) Dispose() {
        Dispose()
    }
}

public class GenerationResult {
    public var Tokens[]int32 = []int32{}
    public var Text string = ""
    public var Reason StopReason = StopReason.MaxTokens
    // Tokens sampled, including those discarded by rollbacks.
    public var Steps int32 = 0
    public var Rollbacks int32 = 0
    public var PromptTokens int32 = 0
    public var EvaluateMs float64 = 0.0
    public var SampleMs float64 = 0.0
    public var CallbackMs float64 = 0.0
    public var RollbackMs float64 = 0.0
    public var CheckpointMs float64 = 0.0
    public var TotalMs float64 = 0.0
    // Speculative decoding: verification batches, the draft tokens proposed for them, and how many of those
    // the sampler accepted. Each verification also yields one token that was not drafted.
    public var DraftRounds int32 = 0
    public var DraftedTokens int32 = 0
    public var AcceptedDraftTokens int32 = 0
    public var DraftMs float64 = 0.0

    // Share of drafted tokens that were accepted (0 when nothing was drafted).
    public prop DraftAcceptance float64 -> if DraftedTokens > 0 {
        float64(AcceptedDraftTokens) / float64(DraftedTokens)
    } else {
        0.0
    }
}

// Streaming token generation over an IDecodingEngine and an ITokenSampler.
//
// Each step: evaluate pending tokens -> sample (with Mask) -> accept -> append to output -> call
// onStep. The new token is evaluated lazily at the start of the next step, so a rollback decided in
// the callback never pays for decoding the rejected token. Checkpoints are cheap with the Truncate
// strategy: a KV position, the not-yet-evaluated token, the output length, the UTF-8 decoder state
// and a clone of the grammar state.
//
// The callback can: return StepAction.Stop; take checkpoints (Checkpoint()); return
// StepAction.RollbackTo(cp); and set Mask for the following tokens. Greedy decoding replays the same
// tokens after a rollback unless the mask changes, so a seal-and-bind caller should deny the token
// that started the rejected statement (or switch masks) when it rolls back.
public class TokenGenerator {
    private let engine IDecodingEngine
    private let sampler ITokenSampler
    private let outputTokens List[int32] = List[int32]()
    private let sequenceTokens List[int32] = List[int32]()
    private let pending List[int32] = List[int32]()
    private let text StringBuilder = StringBuilder()
    private let utf8 Utf8PieceDecoder = Utf8PieceDecoder()
    private let checkpoints List[GenerationCheckpoint] = List[GenerationCheckpoint]()
    private var strategy SnapshotStrategy = SnapshotStrategy.Truncate
    private var runId int64 = 0L
    private var running bool = false
    private var checkpointTicks int64 = 0L
    private var basePosition int32 = 0
    // The speculative step in progress: the target evaluated pending token t at specBase and the draft after
    // it; verification row i gives the token at specBase + 1 + i. specIndex is the row of the token emitted
    // last. Tokens emitted from it are pending as usual, but the target already holds the draft after them
    // until SettleSpeculation trims it.
    private var specTarget ISpeculativeTarget? = nil
    private var specActive bool = false
    private var specBase int32 = 0
    private var specIndex int32 = 0
    private var specDraft[]int32 = []int32{}

    public init(engine IDecodingEngine, sampler ITokenSampler) {
        this.engine = engine
        this.sampler = sampler
    }

    // Mask applied to the logits before sampling. Persists across steps until changed.
    public var Mask TokenMask? = nil

    public prop Engine IDecodingEngine -> engine
    public prop Sampler ITokenSampler -> sampler
    public prop OutputTokenCount int32 -> outputTokens.Count
    public prop Text string -> text.ToString()
    public prop TextLength int32 -> text.Length

    public func OutputTokens()[]int32 -> outputTokens.ToArray()

    // Generates from prompt (evaluated after whatever the engine already holds) until a limit, an
    // end-of-generation token, or the callback stops it.
    public func Run(
        prompt[]int32,
        options GenerationOptions? = nil,
        onStep((GenerationStep) -> StepAction)? = nil
    ) GenerationResult {
        if running {
            throw InvalidOperationException("TokenGenerator.Run is not reentrant")
        }
        let opts = options ?? GenerationOptions()
        let maxSteps = if opts.MaxSteps > 0 {
            opts.MaxSteps
        } else {
            opts.MaxTokens * 8
        }
        strategy = ResolveStrategy(opts.Strategy)
        let spec = opts.Speculative
        let draftSource = spec?.Source
        var draftLimit = 0
        specTarget = nil
        if let source = draftSource {
            guard let target = engine as ISpeculativeTarget else {
                throw InvalidOperationException(
                    "Speculative decoding needs an engine that implements ISpeculativeTarget"
                )
            }
            if target.MaxDraftTokens <= 0 {
                throw InvalidOperationException(
                    "The engine is not prepared for speculative decoding (set LlamaContextOptions.MaxDraftTokens)"
                )
            }
            draftLimit = Math.Min(spec?.MaxDraftTokens ?? 0, target.MaxDraftTokens)
            specTarget = target
        }
        let minDraft = Math.Max(1, spec?.MinDraftTokens ?? 0)
        specActive = false
        running = true
        runId = runId + 1L
        outputTokens.Clear()
        sequenceTokens.Clear()
        pending.Clear()
        text.Clear()
        utf8.Reset()
        checkpointTicks = 0L
        basePosition = engine.GetPosition()

        let result = GenerationResult()
        result.PromptTokens = prompt.Length
        let total = Stopwatch.StartNew()
        var evalTicks = 0L
        var sampleTicks = 0L
        var callbackTicks = 0L
        var rollbackTicks = 0L
        var draftTicks = 0L
        var draftRounds = 0
        var drafted = 0
        var acceptedDrafts = 0
        var steps = 0
        var rollbacks = 0
        var stop = StopReason.MaxTokens

        try {
            pending.AddRange(prompt)
            if pending.Count == 0 && !HasEngineLogits() {
                throw ArgumentException("prompt is empty and the engine holds no logits", "prompt")
            }
            while true {
                if outputTokens.Count >= opts.MaxTokens {
                    stop = StopReason.MaxTokens
                    break
                }
                if steps >= maxSteps {
                    stop = StopReason.StepLimit
                    break
                }
                // A draft accepted by the last step: the target already evaluated it.
                if specActive {
                    specIndex = specIndex + 1
                } else if pending.Count > 0 {
                    var verified = false
                    if pending.Count == 1 && draftLimit > 0 {
                        // Room for the drafts and the token after them, and for the pending token and the
                        // drafts in the target's context (a draft that does not fit is not verified).
                        let room = Math.Min(
                            Math.Min(
                                Math.Min(draftLimit, opts.MaxTokens - outputTokens.Count - 1),
                                maxSteps - steps - 1
                            ),
                            specTarget!!.ContextSize - engine.GetPosition() - 1
                        )
                        if room >= minDraft {
                            let td = Stopwatch.GetTimestamp()
                            sequenceTokens.Add(pending[0])
                            let draft = draftSource!!.Draft(sequenceTokens, room)
                            sequenceTokens.RemoveAt(sequenceTokens.Count - 1)
                            draftTicks = draftTicks + (Stopwatch.GetTimestamp() - td)
                            // A draft model with a larger vocabulary cannot propose tokens the target lacks.
                            var usable = Math.Min(draft.Length, room)
                            let vocab = engine.GetVocabSize()
                            for k in 0 ... usable {
                                if draft[k] < 0 || draft[k] >= vocab {
                                    usable = k
                                    break
                                }
                            }
                            if usable >= minDraft {
                                let n = usable
                                let batch = [n + 1]int32
                                batch[0] = pending[0]
                                Array.Copy(draft, 0, batch, 1, n)
                                let t0 = Stopwatch.GetTimestamp()
                                specBase = engine.GetPosition()
                                specTarget!!.EvaluateForVerification(batch)
                                specDraft = [n]int32
                                Array.Copy(draft, specDraft, n)
                                specIndex = 0
                                specActive = true
                                sequenceTokens.Add(pending[0])
                                pending.Clear()
                                evalTicks = evalTicks + (Stopwatch.GetTimestamp() - t0)
                                draftRounds = draftRounds + 1
                                drafted = drafted + n
                                verified = true
                            }
                        }
                    }
                    if !verified {
                        let t0 = Stopwatch.GetTimestamp()
                        let batch = pending.ToArray()
                        engine.Evaluate(batch)
                        sequenceTokens.AddRange(batch)
                        pending.Clear()
                        evalTicks = evalTicks + (Stopwatch.GetTimestamp() - t0)
                    }
                }

                let t1 = Stopwatch.GetTimestamp()
                let stepLogits = if specActive {
                    specTarget!!.GetVerificationLogits(specIndex)
                } else {
                    engine.GetLogits()
                }
                let token = sampler.Sample(stepLogits, Mask)
                if token >= 0 {
                    sampler.Accept(token)
                }
                sampleTicks = sampleTicks + (Stopwatch.GetTimestamp() - t1)
                if token < 0 {
                    stop = StopReason.NoCandidates
                    break
                }
                steps = steps + 1

                outputTokens.Add(token)
                pending.Add(token)
                let delta = utf8.Push(engine.TokenBytes(token))
                text.Append(delta)
                let eog = engine.IsEndOfGeneration(token)
                // Counted before the callback, which may settle the draft (Checkpoint).
                let matchesDraft = specActive && specIndex < specDraft.Length && token == specDraft[specIndex]
                if matchesDraft {
                    acceptedDrafts = acceptedDrafts + 1
                }

                var action = StepAction.Continue
                if let callback = onStep {
                    let t2 = Stopwatch.GetTimestamp()
                    action = callback(GenerationStep(steps - 1, token, delta, eog, this))
                    callbackTicks = callbackTicks + (Stopwatch.GetTimestamp() - t2)
                }

                // Keep the verified draft going while the sampler agrees with it; otherwise drop the rest.
                if specActive {
                    let keep = matchesDraft &&
                        action.Kind == StepActionKind.Continue &&
                        !(eog && opts.StopAtEndOfGeneration) &&
                        outputTokens.Count < opts.MaxTokens &&
                        steps < maxSteps
                    if keep {
                        sequenceTokens.Add(token)
                        pending.Clear()
                    } else {
                        SettleSpeculation()
                    }
                }

                if action.Kind == StepActionKind.Stop {
                    stop = StopReason.Callback
                    break
                }
                if action.Kind == StepActionKind.Rollback {
                    if rollbacks >= opts.MaxRollbacks {
                        stop = StopReason.RollbackLimit
                        break
                    }
                    let t3 = Stopwatch.GetTimestamp()
                    Restore(action.Checkpoint ?? throw ArgumentException("Rollback needs a checkpoint"))
                    rollbackTicks = rollbackTicks + (Stopwatch.GetTimestamp() - t3)
                    rollbacks = rollbacks + 1
                    continue
                }
                if eog && opts.StopAtEndOfGeneration {
                    stop = StopReason.EndOfGeneration
                    break
                }
            }
        } finally {
            if specActive {
                // An exception left a draft in the target: drop it, keeping the evaluated sequence (the
                // batch's first token and the drafts accepted before row specIndex; a token sampled from
                // that row is pending, as without drafts).
                specActive = false
                try {
                    let kept = specBase + specIndex + 1
                    specTarget?.TrimVerified(Math.Min(kept, engine.GetPosition()))
                } catch (Exception) { }
            }
            running = false
            for cp in checkpoints {
                cp.Dispose()
            }
            checkpoints.Clear()
        }

        text.Append(utf8.Flush())
        total.Stop()
        let msPerTick = 1000.0 / float64(Stopwatch.Frequency)
        result.Tokens = outputTokens.ToArray()
        result.Text = text.ToString()
        result.Reason = stop
        result.Steps = steps
        result.Rollbacks = rollbacks
        result.EvaluateMs = float64(evalTicks) * msPerTick
        result.SampleMs = float64(sampleTicks) * msPerTick
        result.CallbackMs = float64(callbackTicks) * msPerTick
        result.RollbackMs = float64(rollbackTicks) * msPerTick
        result.CheckpointMs = float64(checkpointTicks) * msPerTick
        result.DraftMs = float64(draftTicks) * msPerTick
        result.DraftRounds = draftRounds
        result.DraftedTokens = drafted
        result.AcceptedDraftTokens = acceptedDrafts
        result.TotalMs = total.Elapsed.TotalMilliseconds
        return result
    }

    // Captures the current point of the running generation. Call it from the step callback.
    public func Checkpoint() GenerationCheckpoint {
        if !running {
            throw InvalidOperationException("Checkpoint() is only valid during Run")
        }
        let t0 = Stopwatch.GetTimestamp()
        SettleSpeculation()
        // Keep at least one token pending so a restore re-creates the logits by evaluating it.
        var kvPos = engine.GetPosition()
        let hadPending = pending.Count > 0
        var pend = pending.ToArray()
        if pend.Length == 0 {
            if sequenceTokens.Count == 0 {
                throw InvalidOperationException("Nothing to checkpoint yet")
            }
            kvPos = kvPos - 1
            pend = []int32{sequenceTokens[sequenceTokens.Count - 1]}
        }
        let state = if strategy == SnapshotStrategy.StateCopy {
            if pending.Count == 0 {
                throw InvalidOperationException("StateCopy checkpoints need a pending token")
            }
            if let session = engine as LlamaSession && session.UsesPartialRollbackState {
                session.CaptureState(SequenceStatePart.PartialOnly)
            } else {
                engine.CaptureState()
            }
        } else {
            nil
        }
        let cp = GenerationCheckpoint(
            kvPos,
            pend,
            outputTokens.Count,
            text.Length,
            utf8.Capture(),
            sampler.CaptureState(),
            state,
            runId
        )
        if state == nil && hadPending {
            cp.DraftState = specTarget?.CaptureDraftState()
        }
        checkpoints.Add(cp)
        checkpointTicks = checkpointTicks + (Stopwatch.GetTimestamp() - t0)
        return cp
    }

    private func Restore(cp GenerationCheckpoint) {
        if cp.RunId != runId {
            throw InvalidOperationException("Checkpoint belongs to a different run")
        }
        if cp.Invalidated {
            throw InvalidOperationException("Checkpoint has been released or invalidated")
        }
        // Checkpoints taken after cp describe output that is about to be discarded.
        let index = checkpoints.IndexOf(cp)
        if index >= 0 {
            for i in index + 1 ... checkpoints.Count {
                checkpoints[i].Dispose()
            }
            checkpoints.RemoveRange(index + 1, checkpoints.Count - index - 1)
        }
        if let state = cp.State {
            engine.RestoreState(state)
        } else if !engine.TruncateTo(cp.KvPosition) {
            throw InvalidOperationException("Engine cannot truncate its sequence; use SnapshotStrategy.StateCopy")
        } else if let target = specTarget {
            target.RestoreDraftState(cp.DraftState)
        }
        let keepSequence = cp.KvPosition - basePosition
        if keepSequence >= 0 && keepSequence < sequenceTokens.Count {
            sequenceTokens.RemoveRange(keepSequence, sequenceTokens.Count - keepSequence)
        }
        pending.Clear()
        pending.AddRange(cp.PendingTokens)
        outputTokens.RemoveRange(cp.OutputCount, outputTokens.Count - cp.OutputCount)
        text.Length = cp.TextLength
        utf8.Restore(cp.Utf8)
        sampler.RestoreState(cp.SamplerState)
    }

    // Ends the speculative step: the target drops the draft after the token emitted last, which stays pending
    // as in a step without drafts. Checkpoints and the end of a step call it.
    private func SettleSpeculation() {
        if !specActive {
            return
        }
        specActive = false
        specTarget!!.TrimVerified(specBase + 1 + specIndex)
    }

    private func HasEngineLogits() bool {
        try {
            engine.GetLogits()
            return true
        } catch (InvalidOperationException) {
            return false
        }
    }

    private func ResolveStrategy(requested SnapshotStrategy) SnapshotStrategy {
        if requested != SnapshotStrategy.Auto {
            return requested
        }
        if let s = engine as LlamaSession {
            return if s.SupportsTruncation {
                SnapshotStrategy.Truncate
            } else {
                SnapshotStrategy.StateCopy
            }
        }
        return SnapshotStrategy.Truncate
    }
}
