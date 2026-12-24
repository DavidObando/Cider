package Cider.Native

import System
import System.Collections.Generic
import System.Runtime.InteropServices

internal class LlamaDFlashSource(session LlamaSession) : ISpeculativeDraftSource {
    public func Draft(history IReadOnlyList[int32], maxTokens int32)[]int32 {
        if history.Count == 0 {
            return []int32{}
        }
        return session.DraftWithDFlash(history[history.Count - 1], maxTokens)
    }
}

// One draft context per target. Only the target's evaluated features persist in its cache:
// the anchor and mask positions used to predict a continuation are always removed.
internal class LlamaDFlashDrafter {
    private let target nint
    private let model nint
    private let ctx nint
    private let memory nint
    private let batch nint
    private let layers[]int32
    private let deviceRows bool
    private let width int32
    private let topK int32
    private let vocabSize int32
    private let maskToken int32
    private let maxBlock int32
    private let chunkSize int32
    private let positions[]int32 = [4]int32
    private let inputs[]nint
    private let features[]float32
    private let lattice[]float32
    private var aligned int32 = 0

    shared {
        internal func Create(
            path string,
            parent LlamaLoadedModel,
            targetParams LlamaContextParams,
            limit int32,
            vocabSize int32
        ) LlamaDFlashDrafter {
            if limit < 1 {
                throw InvalidOperationException("The target context cannot verify a DFlash2 draft.")
            }
            // libllama asserts while building the device graph if a requested layer has no feature tap.
            if LlamaCppInterop.ReadModelMetaString(parent.Model, "general.architecture") != "qwen4exp" {
                throw NotSupportedException("DFlash2 requires a qwen4exp target with layer input extraction.")
            }
            var p = LlamaCppInterop.llama_context_default_params()
            p.ctx_other = parent.Context
            p.n_ctx = LlamaCppInterop.llama_n_ctx(parent.Context)
            p.n_batch = LlamaCppInterop.llama_n_batch(parent.Context)
            p.n_ubatch = LlamaCppInterop.llama_n_ubatch(parent.Context)
            p.n_seq_max = 1U
            p.n_threads = targetParams.n_threads
            p.n_threads_batch = targetParams.n_threads_batch
            p.flash_attn_type = targetParams.flash_attn_type
            p.swa_full = uint8(1)
            p.no_perf = uint8(1)
            let loaded = LlamaLoadedModel.LoadDFlash(path, parent.Placement, p)
            try {
                return LlamaDFlashDrafter(parent, loaded, limit, vocabSize)
            } catch (Exception) {
                LlamaCppInterop.llama_free(loaded.Context)
                LlamaCppInterop.llama_model_free(loaded.Model)
                rethrow
            }
        }

        // Each row starts with K token IDs, followed by K sets of scores indexed by the
        // previous row's winning candidate. The first row is the anchor, not a prediction.
        internal func Select(rows[]float32, count int32, width int32, k int32, vocab int32)[]int32 {
            let result = [count]int32
            var previous = 0
            for i in 0 ... count {
                let row = (i + 1) * width
                let scores = row + k + previous * k
                var best = 0
                for j in 1 ... k {
                    if rows[scores + j] > rows[scores + best] {
                        best = j
                    }
                }
                let id = rows[row + best]
                if !Single.IsFinite(rows[scores + best]) || !Single.IsFinite(id) ||
                    id < 0.0F ||
                    id >= float32(vocab) ||
                    float32(int32(id)) != id {
                    throw InvalidOperationException("Invalid DFlash2 selector output")
                }
                result[i] = int32(id)
                previous = best
            }
            return result
        }
    }

    private init(parent LlamaLoadedModel, loaded LlamaLoadedModel, limit int32, vocabSize int32) {
        target = parent.Context
        model = loaded.Model
        ctx = loaded.Context
        memory = LlamaCppInterop.llama_get_memory(ctx)
        this.vocabSize = vocabSize
        let vocab = LlamaCppInterop.llama_model_get_vocab(model)
        maskToken = LlamaCppInterop.llama_vocab_mask(vocab)
        width = LlamaCppInterop.llama_model_n_embd(model)
        topK = LlamaCppInterop.llama_model_dflash_selector_top_k(model)
        let size = LlamaCppInterop.ReadModelMetaString(model, "dflash.block_size")
        if !Int32.TryParse(size, out let block) ||
            block < 2 ||
            topK < 1 ||
            int64(topK) * (int64(topK) + 1L) > int64(width) {
            throw InvalidOperationException("Invalid DFlash2 block size or selector width")
        }
        if maskToken < 0 || maskToken >= vocabSize || LlamaCppInterop.llama_vocab_n_tokens(vocab) != vocabSize ||
            width != LlamaCppInterop
            .llama_model_n_embd(parent.Model) {
            throw InvalidOperationException("DFlash2 vocabulary or hidden width does not match the target")
        }
        chunkSize = int32(LlamaCppInterop.llama_n_ubatch(ctx))
        maxBlock = Math.Min(block, Math.Min(limit + 1, chunkSize))
        let count = int32(LlamaCppInterop.llama_model_target_layer_ids_n(model))
        let ids = LlamaCppInterop.llama_model_target_layer_ids(model)
        let nLayers = LlamaCppInterop.llama_model_n_layer(parent.Model)
        if maxBlock < 2 ||
            memory == IntPtr.Zero ||
            ids == IntPtr.Zero ||
            count < 1 ||
            count > nLayers ||
            width > Int32.MaxValue / Math.Max(maxBlock, count) {
            throw InvalidOperationException("Incompatible DFlash2 target layers or context capacity")
        }
        layers = [count]int32
        Marshal.Copy(ids, layers, 0, count)
        var ascending = true
        for i in 0 ... count {
            let layer = layers[i]
            if layer < 0 || layer >= nLayers {
                throw InvalidOperationException("Invalid DFlash2 target layer $layer")
            }
            if i > 0 && layer <= layers[i - 1] {
                ascending = false
            }
            LlamaCppInterop.llama_set_embeddings_layer_inp(target, uint32(layer), true)
        }
        let tap = LlamaCppInterop.ReadModelMetaString(model, "dflash.target_feature_tap")
        let baseName = LlamaCppInterop.ReadModelMetaString(model, "general.base_model.0.name") ?? ""
        // Early Qwen4-35B-A3B draft conversions omit the tap, unlike current converters.
        if tap == "attn_input" || (tap == nil && baseName.StartsWith("Qwen4", StringComparison.OrdinalIgnoreCase)) {
            if !LlamaCppInterop.EnableAttentionInput(target) {
                throw InvalidOperationException("DFlash2 needs attention inputs unavailable on this target")
            }
        } else if tap != nil && tap != "layer_input" {
            throw InvalidOperationException("Unknown DFlash2 feature tap '$tap'")
        }
        if ascending {
            LlamaCppInterop.llama_set_embeddings_layer_inp_dev(target, true)
        }
        deviceRows = ascending && LlamaCppInterop.llama_supports_embd_row(ctx) != uint8(0)
        if ascending && !deviceRows {
            LlamaCppInterop.llama_set_embeddings_layer_inp_dev(target, false)
        }
        inputs = [count]nint
        features = GC.AllocateArray[float32](
            if deviceRows {
                0
            } else {
                width * count
            },
            pinned: true
        )
        lattice = [maxBlock * width]float32
        let causal = LlamaCppInterop.ReadModelMetaString(model, "dflash.attention.causal") == "true"
        LlamaCppInterop.llama_set_embeddings_nextn(ctx, true, false)
        LlamaCppInterop.llama_set_causal_attn(ctx, causal)
        batch = LlamaCppInterop.llama_batch_ext_init(ctx)
        if batch == IntPtr.Zero {
            throw InvalidOperationException("Failed to allocate a DFlash2 batch")
        }
    }

    // Text positions are scalar for token IDs but can be [t, y, x, z] for embedding inputs.
    private func SetPosition(index int32, pos int32) {
        positions[0] = pos
        positions[1] = pos
        positions[2] = pos
        if index < 0 || LlamaCppInterop.llama_batch_ext_set_pos(batch, index, ref positions[0]) == uint8(0) ||
            LlamaCppInterop.llama_batch_ext_set_output_logits(batch, index, false) == uint8(0) {
            throw InvalidOperationException("DFlash2 rejected batch entry at position $pos")
        }
    }

    private func Decode() {
        let rc = LlamaCppInterop.llama_process(ctx, LlamaCppInterop.LLAMA_PROCESS_TYPE_DECODE, batch)
        if rc != 0 {
            throw InvalidOperationException("DFlash2 decode failed with status $rc")
        }
    }

    internal func CatchUp(start int32, count int32) {
        if aligned != start {
            return
        }
        if !deviceRows {
            for i in 0 ... layers.Length {
                inputs[i] = LlamaCppInterop.llama_get_embeddings_layer_inp(target, uint32(layers[i]))
                if inputs[i] == IntPtr.Zero {
                    throw InvalidOperationException("DFlash2 target layer ${layers[i]} was not extracted")
                }
            }
        }
        var offset = 0
        while offset < count {
            LlamaCppInterop.llama_batch_ext_clear(batch)
            let end = offset + Math.Min(count - offset, chunkSize)
            for row in offset ... end {
                var index = -1
                if deviceRows {
                    index = LlamaCppInterop.llama_batch_ext_add_embd_row(batch, 0, row)
                } else {
                    for i in 0 ... layers.Length {
                        let ptr = inputs[i] + nint(int64(row) * int64(width) * 4L)
                        Marshal.Copy(ptr, features, i * width, width)
                    }
                    var embd = default(LlamaEmbd)
                    embd.data = Marshal.UnsafeAddrOfPinnedArrayElement(features, 0)
                    embd.n_rows = nuint(1)
                    embd.n_embd = nuint(features.Length)
                    index = LlamaCppInterop.llama_batch_ext_add_embd(batch, 0, embd)
                }
                SetPosition(index, start + row)
            }
            Decode()
            offset = end
        }
        aligned = start + count
    }

    internal func Draft(token int32, position int32, limit int32)[]int32 {
        if position != aligned || limit < 1 || token < 0 || token >= vocabSize {
            return []int32{}
        }
        let count = Math.Min(limit, maxBlock - 1)
        LlamaCppInterop.llama_batch_ext_clear(batch)
        for i in 0 ... count + 1 {
            let id = if i == 0 {
                token
            } else {
                maskToken
            }
            SetPosition(LlamaCppInterop.llama_batch_ext_add_token(batch, 0, id), position + i)
        }
        try {
            Decode()
            let rows = LlamaCppInterop.llama_get_embeddings_nextn(ctx)
            if rows == IntPtr.Zero {
                throw InvalidOperationException("DFlash2 did not return a selector lattice")
            }
            Marshal.Copy(rows, lattice, 0, (count + 1) * width)
            return LlamaDFlashDrafter.Select(lattice, count, width, topK, vocabSize)
        } finally {
            Trim(position)
        }
    }

    internal func Trim(position int32) {
        if position == 0 {
            Clear()
        } else if aligned < position || LlamaCppInterop.llama_memory_seq_rm(memory, 0, position, -1) == uint8(0) {
            aligned = -1
        } else {
            aligned = position
        }
    }

    internal func Clear() {
        LlamaCppInterop.llama_memory_clear(memory, false)
        aligned = 0
    }

    internal func CaptureCache()[]uint8 -> LlamaSession.CaptureDraftCache(ctx, aligned)

    internal func RestoreCache(position int32, data[]uint8, sameOwner bool) {
        Clear()
        if position == 0 {
            return
        }
        // A portable target state may belong to a different draft model. Skip drafts until Clear.
        aligned = -1
        if !sameOwner || data.Length == 0 {
            return
        }
        let handle = GCHandle.Alloc(data, GCHandleType.Pinned)
        try {
            let n = LlamaCppInterop.llama_state_seq_set_data_ext(
                ctx,
                handle.AddrOfPinnedObject(),
                nuint(data.Length),
                0,
                0U
            )
            if n == nuint(data.Length) {
                aligned = position
            }
        } finally {
            handle.Free()
        }
    }

    internal func Dispose() {
        LlamaCppInterop.llama_batch_ext_free(batch)
        LlamaCppInterop.llama_free(ctx)
        LlamaCppInterop.llama_model_free(model)
    }
}
