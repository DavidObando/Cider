package Cider.Native

import System
import System.Collections.Generic

// Proposes draft tokens for speculative decoding (ADR-0029). TokenGenerator verifies the drafts with the
// target model, so a draft source affects only speed, never which tokens are generated.
public interface ISpeculativeDraftSource {
    // Proposes up to maxTokens tokens to follow history: the tokens the target evaluated since
    // TokenGenerator.Run began (its prompt and output so far), the last one being the pending token the target
    // has not evaluated yet. Returns an empty array to skip drafting for this step.
    func Draft(history IReadOnlyList[int32], maxTokens int32)[]int32;
}

// What TokenGenerator needs from the target model to verify drafts. LlamaSession implements it when its
// context was prepared for speculative decoding (LlamaContextOptions.MaxDraftTokens > 0).
public interface ISpeculativeTarget {
    // Longest draft the target can verify and roll back (0 when it is not prepared for speculative decoding).
    prop MaxDraftTokens int32 {
        get;
    }

    // Tokens the target can hold: a verification must fit after the current position.
    prop ContextSize int32 {
        get;
    }

    // Evaluates tokens (the pending token followed by a draft) in one batch, keeping the logits after each.
    func EvaluateForVerification(tokens[]int32);

    // The logits after token row of the last verification batch, until the next evaluation, trim, restore or
    // clear. The array may be reused by a later call.
    func GetVerificationLogits(row int32)[]float32;

    // Drops positions [newPosition, end) after a verification, where newPosition lies inside the last
    // evaluated batch. Works on hybrid and recurrent models too, within MaxDraftTokens positions.
    func TrimVerified(newPosition int32);

    // Opaque state of the draft source tied to the current position (for example the MTP head's input), for a
    // checkpoint that rewinds by truncation; nil when there is none.
    func CaptureDraftState() object?;

    func RestoreDraftState(state object?);
}

// Speculative decoding for one TokenGenerator.Run.
public class SpeculativeOptions {
    // Proposes the drafts: LlamaSession.MtpDraftSource for the model's own MTP head, or a LlamaDraftModel.
    public var Source ISpeculativeDraftSource? = nil
    // Longest draft per step; capped by the target's MaxDraftTokens. llama-server's --spec-draft-n-max.
    public var MaxDraftTokens int32 = 4
    // Drafts shorter than this are not verified (0 verifies any draft). llama-server's --spec-draft-n-min.
    public var MinDraftTokens int32 = 0

    public init() { }

    public init(source ISpeculativeDraftSource, maxDraftTokens int32 = 4) {
        Source = source
        MaxDraftTokens = maxDraftTokens
    }
}

// Drafts with a separate, smaller model that shares the target's vocabulary (llama.cpp's draft-simple). The
// draft session mirrors the target sequence: before each draft it truncates to the common prefix and
// evaluates the new tokens, then decodes greedily. The draft model must support truncation, so it cannot be a
// hybrid or recurrent model. Draft quality affects only speed: TokenGenerator verifies every token.
public class LlamaDraftModel : ISpeculativeDraftSource {
    private let draft LlamaSession
    private let mirrored List[int32] = List[int32]()

    // Stop drafting when the draft model's top token has a lower probability than this (0 never stops early).
    // llama-server's --spec-draft-p-min.
    public var MinProbability float32 = 0.0F

    // Tokens the target held before TokenGenerator.Run began (a prompt evaluated beforehand): the history a
    // draft sees starts with them. Run's history covers only what it evaluates itself.
    public var Prefix[]int32 = []int32{}

    public init(draftSession LlamaSession) {
        if !draftSession.SupportsTruncation {
            throw ArgumentException(
                "The draft model must support truncation (a hybrid or recurrent draft model cannot mirror the target history).",
                "draftSession"
            )
        }
        draft = draftSession
    }

    public prop Session LlamaSession -> draft

    public func Draft(history IReadOnlyList[int32], maxTokens int32)[]int32 {
        if maxTokens <= 0 || history.Count == 0 {
            return []int32{}
        }
        let prefix = Prefix
        let total = prefix.Length + history.Count
        if draft.Position != mirrored.Count {
            // Someone else used the draft session: start over.
            draft.Clear()
            mirrored.Clear()
        }
        var common = 0
        let limit = Math.Min(mirrored.Count, total)
        while common < limit && mirrored[common] == LlamaDraftModel.At(prefix, history, common) {
            common = common + 1
        }
        // Re-evaluate at least the pending token, so the draft starts from fresh logits.
        if common == total {
            common = common - 1
        }
        if common < mirrored.Count {
            if !draft.TruncateTo(common) {
                draft.Clear()
                mirrored.Clear()
                common = 0
            } else {
                mirrored.RemoveRange(common, mirrored.Count - common)
            }
        }
        let room = draft.ContextSize - total - 1
        let n = Math.Min(maxTokens, room)
        if n <= 0 {
            return []int32{}
        }
        let tail = [total - common]int32
        for i in 0 ... tail.Length {
            tail[i] = LlamaDraftModel.At(prefix, history, common + i)
        }
        draft.Evaluate(tail)
        mirrored.AddRange(tail)

        let result = List[int32]()
        while result.Count < n {
            let logits = draft.GetLogits()
            let (best, p) = LlamaDraftModel.Top(logits, MinProbability > 0.0F)
            if p < MinProbability {
                break
            }
            result.Add(best)
            if result.Count == n {
                break
            }
            draft.Evaluate([]int32{best})
            mirrored.Add(best)
        }
        return result.ToArray()
    }

    shared {
        private func At(prefix[]int32, history IReadOnlyList[int32], i int32) int32 -> if i < prefix.Length {
            prefix[i]
        } else {
            history[i - prefix.Length]
        }

        // The most likely token, and its softmax probability when withProbability (1 otherwise).
        internal func Top(logits[]float32, withProbability bool)(int32, float32) {
            var best = 0
            var bestValue = logits[0]
            let n = logits.Length
            var i = 1
            while i < n {
                let v = logits[i]
                if v > bestValue {
                    bestValue = v
                    best = i
                }
                i = i + 1
            }
            if !withProbability {
                return (best, 1.0F)
            }
            let max = float64(bestValue)
            var sum = 0.0
            for x in logits {
                sum = sum + Math.Exp(float64(x) - max)
            }
            return (best, float32(1.0 / sum))
        }
    }
}
