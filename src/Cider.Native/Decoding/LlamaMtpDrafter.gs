package Cider.Native

import System
import System.Collections.Generic
import System.Runtime.InteropServices

// The model's MTP (NextN) head as a draft source: llama.cpp's draft-mtp in its single-head mode (ADR-0029).
// A paired context of type LLAMA_CONTEXT_TYPE_MTP (ctx_other = the target context) runs the head. Its input
// at position p is the token at p and the target's hidden state h at p - 1 (h_nextn). After every target
// decode, CatchUp decodes the same tokens into the MTP context so its KV cache follows the target sequence,
// and keeps the last h as the input for the next token. Draft decodes the pending token and then its own
// proposals, chaining the head's output state, and removes them from the MTP cache again.
//
// Owned by a LlamaSession and only called under its lock.
internal class LlamaMtpDrafter {
    private let ctx nint
    private let mem nint
    private let target nint
    private let nEmbd int32
    private let nVocab int32
    private let maxRows int32
    private var batchExt nint
    // h of the token before the next one to decode (the input paired with it).
    private let pendingH[]float32
    // pendingH as it was before the last target decode, and that decode's h rows, for trims inside it.
    private let preBatchH[]float32
    private let lastRows[]float32
    private var lastRowsStart int32 = -1
    private var lastRowsCount int32 = 0
    private let draftH[]float32
    private let draftLogits[]float32
    // Positions [0, alignedTo) of the MTP cache follow the target sequence; -1 once they no longer do.
    private var alignedTo int32 = 0
    // Whether pendingH is the target's h at alignedTo - 1 (false after a rewind to a point whose h is unknown:
    // the next catch-up then pairs its first token with a stale h, which costs draft quality, not exactness).
    private var pendingKnown bool = true
    private var disposed bool = false
    // Greedy sampler chain run by the backend (llama.cpp's draft backend sampling), so a draft step reads back
    // one token instead of the vocabulary's logits; attached unless a step needs the probabilities.
    private var backendSampler nint = IntPtr.Zero
    private var backendAttached bool = false
    // The target's h rows stay on the device (llama.cpp's dev_rows): the catch-up reads them there, so the
    // target's decode and the catch-up run back to back without the host waiting in between. devPendingRow is
    // the free row the pending input is uploaded to.
    private var devRows bool = false
    private let devPendingRow int32

    internal init(ctx nint, target nint, model nint, maxDraft int32, nVocab int32) {
        this.ctx = ctx
        this.target = target
        mem = LlamaCppInterop.llama_get_memory(ctx)
        nEmbd = LlamaCppInterop.llama_model_n_embd_out(model)
        this.nVocab = nVocab
        maxRows = maxDraft + 1
        pendingH = GC.AllocateArray[float32](nEmbd, pinned: true)
        preBatchH = [nEmbd]float32
        lastRows = [maxRows * nEmbd]float32
        draftH = GC.AllocateArray[float32](nEmbd, pinned: true)
        draftLogits = [nVocab]float32
        batchExt = LlamaCppInterop.llama_batch_ext_init(ctx)
        if batchExt == IntPtr.Zero {
            throw InvalidOperationException("llama_batch_ext_init failed for the MTP context")
        }
        // The target outputs h for every token of a batch, the MTP context for its outputs only.
        LlamaCppInterop.llama_set_embeddings_nextn(target, true, false)
        LlamaCppInterop.llama_set_embeddings_nextn(ctx, true, true)
        devPendingRow = int32(LlamaCppInterop.llama_n_batch(target))
        devRows = LlamaCppInterop.llama_set_embeddings_nextn_dev(target, true) != uint8(0) &&
            LlamaCppInterop.llama_set_ctx_state_src(ctx, target) != uint8(0)
        if !devRows {
            LlamaCppInterop.llama_set_ctx_state_src(ctx, IntPtr.Zero)
            LlamaCppInterop.llama_set_embeddings_nextn_dev(target, false)
        }
        let chain = LlamaCppInterop.llama_sampler_chain_init(LlamaCppInterop.llama_sampler_chain_default_params())
        if chain != IntPtr.Zero {
            LlamaCppInterop.llama_sampler_chain_add(chain, LlamaCppInterop.llama_sampler_init_greedy())
            backendSampler = chain
            SetBackendSampling(true)
        }
    }

    // Whether draft steps run the greedy sampler on the backend.
    internal prop BackendSampling bool -> backendAttached

    // Whether the target's h rows stay on the device.
    internal prop DeviceRows bool -> devRows

    private func SetBackendSampling(on bool) {
        if on == backendAttached || backendSampler == IntPtr.Zero {
            return
        }
        if on {
            backendAttached = LlamaCppInterop.llama_set_sampler(ctx, 0, backendSampler) != uint8(0)
            if !backendAttached {
                // The backend cannot run it: keep sampling on the host.
                LlamaCppInterop.llama_sampler_free(backendSampler)
                backendSampler = IntPtr.Zero
            }
        } else {
            LlamaCppInterop.llama_set_sampler(ctx, 0, IntPtr.Zero)
            backendAttached = false
        }
    }

    internal prop Context nint -> ctx

    // Whether the MTP cache follows the target history up to position.
    internal func IsAlignedWith(position int32) bool -> alignedTo == position

    // Decodes tokens[offset, offset + count), just decoded by the target at startPos..., into the MTP context.
    internal func CatchUp(tokens[]int32, offset int32, count int32, startPos int32) {
        if count <= 0 {
            return
        }
        if alignedTo != startPos {
            // A gap (for example after restoring a state captured without the MTP cache): drafts would come
            // from a cache that misses positions, so stop drafting until the history is cleared.
            alignedTo = -1
            return
        }
        LlamaCppInterop.llama_batch_ext_clear(batchExt)
        let pendingPtr = Marshal.UnsafeAddrOfPinnedArrayElement(pendingH, 0)
        if devRows {
            CatchUpOnDevice(tokens, offset, count, startPos, pendingPtr)
            return
        }
        for k in 0 ... count {
            let idx = LlamaCppInterop.llama_batch_ext_add_token(batchExt, 0, tokens[offset + k])
            if idx < 0 {
                alignedTo = -1
                return
            }
            var pos = startPos + k
            LlamaCppInterop.llama_batch_ext_set_pos(batchExt, idx, ref pos)
            LlamaCppInterop.llama_batch_ext_set_output_logits(batchExt, idx, false)
            let h = if k == 0 {
                pendingPtr
            } else {
                LlamaCppInterop.llama_get_embeddings_nextn_ith(target, k - 1)
            }
            if h == IntPtr.Zero || !SetState(idx, h) {
                alignedTo = -1
                return
            }
        }
        if LlamaCppInterop.llama_process(ctx, LlamaCppInterop.LLAMA_PROCESS_TYPE_DECODE, batchExt) != 0 {
            alignedTo = -1
            return
        }
        // Keep the rows of a verification-sized decode, so a trim inside it can find its input state.
        if count <= maxRows {
            Array.Copy(pendingH, preBatchH, nEmbd)
            for k in 0 ... count {
                let row = LlamaCppInterop.llama_get_embeddings_nextn_ith(target, k)
                Marshal.Copy(row, lastRows, k * nEmbd, nEmbd)
            }
            lastRowsStart = startPos
            lastRowsCount = count
            Array.Copy(lastRows, (count - 1) * nEmbd, pendingH, 0, nEmbd)
        } else {
            lastRowsStart = -1
            lastRowsCount = 0
            Marshal.Copy(LlamaCppInterop.llama_get_embeddings_nextn_ith(target, count - 1), pendingH, 0, nEmbd)
        }
        alignedTo = startPos + count
        pendingKnown = true
    }

    // CatchUp with the target's h rows on the device: entry k reads row k - 1 of the target's last decode, and
    // entry 0 the pending input, uploaded to the free row. Only the last row comes back to the host.
    private func CatchUpOnDevice(tokens[]int32, offset int32, count int32, startPos int32, pendingPtr nint) {
        if count > devPendingRow || LlamaCppInterop.llama_set_embeddings_nextn_rows(
            target,
            int64(devPendingRow),
            1L,
            pendingPtr
        ) == uint8(0) {
            alignedTo = -1
            return
        }
        for k in 0 ... count {
            let idx = LlamaCppInterop.llama_batch_ext_add_token(batchExt, 0, tokens[offset + k])
            if idx < 0 {
                alignedTo = -1
                return
            }
            var pos = startPos + k
            LlamaCppInterop.llama_batch_ext_set_pos(batchExt, idx, ref pos)
            LlamaCppInterop.llama_batch_ext_set_output_logits(batchExt, idx, false)
            let row = if k == 0 {
                devPendingRow
            } else {
                k - 1
            }
            if LlamaCppInterop.llama_batch_ext_set_embd_state_row(batchExt, idx, row) == uint8(0) {
                alignedTo = -1
                return
            }
        }
        if LlamaCppInterop.llama_process(ctx, LlamaCppInterop.LLAMA_PROCESS_TYPE_DECODE, batchExt) != 0 {
            alignedTo = -1
            return
        }
        // The rows stay readable on the device until the target's next decode, for a trim inside this batch.
        Array.Copy(pendingH, preBatchH, nEmbd)
        lastRowsStart = startPos
        lastRowsCount = count
        if !ReadDeviceRow(count - 1, pendingH) {
            alignedTo = -1
            return
        }
        alignedTo = startPos + count
        pendingKnown = true
    }

    private func ReadDeviceRow(row int32, into[]float32) bool {
        let handle = GCHandle.Alloc(into, GCHandleType.Pinned)
        try {
            return LlamaCppInterop.llama_get_embeddings_nextn_rows(
                target,
                int64(row),
                1L,
                handle.AddrOfPinnedObject()
            ) !=
            uint8(0)
        } finally {
            handle.Free()
        }
    }

    // Greedy drafts of up to maxTokens tokens after pendingToken, which the target will evaluate at position.
    internal func Draft(pendingToken int32, position int32, maxTokens int32, minProbability float32)[]int32 {
        if alignedTo != position || !pendingKnown || maxTokens <= 0 {
            return []int32{}
        }
        // The probability test needs the logits on the host.
        SetBackendSampling(minProbability <= 0.0F)
        let result = List[int32]()
        Array.Copy(pendingH, draftH, nEmbd)
        let draftPtr = Marshal.UnsafeAddrOfPinnedArrayElement(draftH, 0)
        var token = pendingToken
        try {
            while result.Count < maxTokens {
                LlamaCppInterop.llama_batch_ext_clear(batchExt)
                let idx = LlamaCppInterop.llama_batch_ext_add_token(batchExt, 0, token)
                if idx < 0 {
                    break
                }
                var pos = position + result.Count
                LlamaCppInterop.llama_batch_ext_set_pos(batchExt, idx, ref pos)
                LlamaCppInterop.llama_batch_ext_set_output_logits(batchExt, idx, true)
                if !SetState(idx, draftPtr) {
                    break
                }
                if LlamaCppInterop.llama_process(ctx, LlamaCppInterop.LLAMA_PROCESS_TYPE_DECODE, batchExt) != 0 {
                    break
                }
                var best = -1
                if backendAttached {
                    best = LlamaCppInterop.llama_get_sampled_token_ith(ctx, -1)
                } else {
                    let lp = LlamaCppInterop.llama_get_logits_ith(ctx, -1)
                    if lp == IntPtr.Zero {
                        break
                    }
                    Marshal.Copy(lp, draftLogits, 0, nVocab)
                    let (top, p) = LlamaDraftModel.Top(draftLogits, minProbability > 0.0F)
                    if p < minProbability {
                        break
                    }
                    best = top
                }
                if best < 0 || best >= nVocab {
                    break
                }
                result.Add(best)
                let h = LlamaCppInterop.llama_get_embeddings_nextn_ith(ctx, -1)
                if h == IntPtr.Zero {
                    break
                }
                Marshal.Copy(h, draftH, 0, nEmbd)
                token = best
            }
        } finally {
            // The drafts are not part of the sequence; the catch-up after verification decodes the ones kept.
            LlamaCppInterop.llama_memory_seq_rm(mem, 0, position, -1)
        }
        return result.ToArray()
    }

    // Follows a target truncation to newPosition.
    internal func Trim(newPosition int32) {
        LlamaCppInterop.llama_memory_seq_rm(mem, 0, newPosition, -1)
        if alignedTo < 0 || newPosition >= alignedTo {
            return
        }
        alignedTo = newPosition
        let row = newPosition - 1 - lastRowsStart
        if lastRowsStart >= 0 && row >= 0 && row < lastRowsCount {
            if devRows {
                if !ReadDeviceRow(row, pendingH) {
                    pendingKnown = false
                }
            } else {
                Array.Copy(lastRows, row * nEmbd, pendingH, 0, nEmbd)
            }
            lastRowsCount = row + 1
        } else if lastRowsStart >= 0 && newPosition == lastRowsStart {
            Array.Copy(preBatchH, pendingH, nEmbd)
            lastRowsCount = 0
        } else {
            pendingKnown = newPosition == 0
            lastRowsStart = -1
            lastRowsCount = 0
        }
    }

    internal func Clear() {
        LlamaCppInterop.llama_memory_clear(mem, false)
        Array.Clear(pendingH)
        lastRowsStart = -1
        lastRowsCount = 0
        alignedTo = 0
        pendingKnown = true
    }

    // The input state for the next token, for a checkpoint (empty when unknown).
    internal func CapturePending()[]float32 {
        if alignedTo < 0 || !pendingKnown {
            return []float32{}
        }
        let copy = [nEmbd]float32
        Array.Copy(pendingH, copy, nEmbd)
        return copy
    }

    // After the target history was rewound to position, below which the target kept its prefix. pending is the
    // input state captured at position (empty when unknown).
    internal func RestorePending(position int32, pending[]float32) {
        LlamaCppInterop.llama_memory_seq_rm(mem, 0, position, -1)
        lastRowsStart = -1
        lastRowsCount = 0
        if alignedTo < position {
            // The cache never reached position, so it cannot follow from there.
            alignedTo = -1
            return
        }
        alignedTo = position
        if pending.Length == nEmbd {
            Array.Copy(pending, pendingH, nEmbd)
            pendingKnown = true
        } else {
            pendingKnown = position == 0
        }
    }

    // The whole MTP cache of the sequence, for a full (portable) state (empty when it does not follow it).
    internal func CaptureCache()[]uint8 {
        if alignedTo < 0 {
            return []uint8{}
        }
        let flags = LlamaCppInterop.LLAMA_STATE_SEQ_FLAGS_NONE
        let size = LlamaCppInterop.llama_state_seq_get_size_ext(ctx, 0, flags)
        if size == nuint(0) || size > nuint(Int32.MaxValue) {
            return []uint8{}
        }
        let data = GC.AllocateUninitializedArray[uint8](int32(size), pinned: true)
        let written = LlamaCppInterop.llama_state_seq_get_data_ext(
            ctx,
            Marshal.UnsafeAddrOfPinnedArrayElement(data, 0),
            size,
            0,
            flags
        )
        return if written == size {
            data
        } else {
            []uint8{}
        }
    }

    // After a full restore of the target to position: replaces the MTP cache with a captured one.
    internal func RestoreCache(position int32, cache[]uint8, pending[]float32) {
        LlamaCppInterop.llama_memory_seq_rm(mem, 0, -1, -1)
        lastRowsStart = -1
        lastRowsCount = 0
        alignedTo = -1
        if position == 0 {
            Array.Clear(pendingH)
            alignedTo = 0
            pendingKnown = true
            return
        }
        if cache.Length == 0 || pending.Length != nEmbd {
            return
        }
        let data = cache
        let h = pending
        let handle = GCHandle.Alloc(data, GCHandleType.Pinned)
        try {
            let read = LlamaCppInterop.llama_state_seq_set_data_ext(
                ctx,
                handle.AddrOfPinnedObject(),
                nuint(data.Length),
                0,
                LlamaCppInterop.LLAMA_STATE_SEQ_FLAGS_NONE
            )
            if read == nuint(data.Length) {
                Array.Copy(h, pendingH, nEmbd)
                alignedTo = position
                pendingKnown = true
            } else {
                LlamaCppInterop.llama_memory_seq_rm(mem, 0, -1, -1)
            }
        } finally {
            handle.Free()
        }
    }

    // A history that no longer matches the MTP cache: draft nothing until it is cleared.
    internal func Invalidate() {
        alignedTo = -1
    }

    private func SetState(idx int32, h nint) bool {
        var embd = default(LlamaEmbd)
        embd.data = h
        embd.n_rows = nuint(1)
        embd.n_embd = nuint(nEmbd)
        return LlamaCppInterop.llama_batch_ext_set_embd_state(batchExt, idx, embd) != uint8(0)
    }

    internal func Dispose() {
        if disposed {
            return
        }
        disposed = true
        SetBackendSampling(false)
        if devRows {
            LlamaCppInterop.llama_set_ctx_state_src(ctx, IntPtr.Zero)
            LlamaCppInterop.llama_set_embeddings_nextn_dev(target, false)
            devRows = false
        }
        if backendSampler != IntPtr.Zero {
            LlamaCppInterop.llama_sampler_free(backendSampler)
            backendSampler = IntPtr.Zero
        }
        if batchExt != IntPtr.Zero {
            LlamaCppInterop.llama_batch_ext_free(batchExt)
            batchExt = IntPtr.Zero
        }
        LlamaCppInterop.llama_free(ctx)
    }
}

// LlamaSession.MtpDraftSource: drafts with the session's MTP head under the session's lock.
// Drafts with the session's MTP head (LlamaSession.MtpDraftSource).
public class LlamaMtpDraftSource : ISpeculativeDraftSource {
    private let session LlamaSession

    internal init(session LlamaSession) {
        this.session = session
    }

    // Stop drafting when the MTP head's top token has a lower probability than this (0, the default and
    // llama-server's, never stops early). Above 0 each draft step copies its logits to the host.
    public var MinProbability float32 = 0.0F

    public func Draft(history IReadOnlyList[int32], maxTokens int32)[]int32 {
        if history.Count == 0 {
            return []int32{}
        }
        return session.DraftWithMtp(history[history.Count - 1], maxTokens, MinProbability)
    }
}
