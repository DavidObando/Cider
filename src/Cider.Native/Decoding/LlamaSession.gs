package Cider.Native

import Cider
import System
import System.Collections.Generic
import System.IO
import System.Runtime.InteropServices

public enum SequenceStatePart {
    Full,
    PartialOnly
}

// A host copy of one sequence's KV/recurrent state at a position.
public class SequenceState {
    public let Position int32
    public let Data[]uint8
    public let Part SequenceStatePart
    internal let Owner object?
    internal let PrefixId int64
    // The MTP head's input state at Position and, for a full state, its cache (speculative sessions only).
    internal var DraftPending[]float32 = []float32{}
    internal var DraftCache[]uint8 = []uint8{}
    internal var DFlashOwner object? = nil

    public init(position int32, data[]uint8) {
        Position = position
        Data = data
        Part = SequenceStatePart.Full
        Owner = nil
        PrefixId = 0L
    }

    internal init(position int32, data[]uint8, part SequenceStatePart, owner object?, prefixId int64) {
        Position = position
        Data = data
        Part = part
        Owner = owner
        PrefixId = prefixId
    }

    public prop SizeBytes int64 ->
    int64(Data.Length) + int64(DraftCache.Length) + 4L * int64(DraftPending.Length)
}

// What a token generator needs from a model: evaluate tokens, expose the next-token logits, rewind
// the sequence, and render token bytes. LlamaSession implements it over libllama.
public interface IDecodingEngine {
    func GetVocabSize() int32;

    // Number of tokens held in the sequence (the next token is evaluated at this position).
    func GetPosition() int32;

    // Logits for the token after the last evaluated one. Valid until the next Evaluate or rewind.
    func GetLogits()[]float32;

    // Appends tokens to the sequence and computes the logits after the last one.
    func Evaluate(tokens[]int32);

    // Drops positions [position, end). Returns false when the model cannot truncate (recurrent state).
    func TruncateTo(position int32) bool;

    func CaptureState() SequenceState;

    func RestoreState(state SequenceState);

    func TokenBytes(token int32)[]uint8;

    func IsEndOfGeneration(token int32) bool;
}

// One libllama model + context driving a single sequence (seq_id 0) for token-by-token generation.
// Unlike LlamaCppBackend (single-pass scoring), a session keeps its KV cache between calls and
// supports rewinding it, either by truncation (llama_memory_seq_rm, pure-attention models) or by a
// host copy of the sequence state (llama_state_seq_get/set_data, any model).
public class LlamaSession : IDecodingEngine, ISpeculativeTarget, IDisposable {
    private let syncRoot object = Object()
    private let modelPath string
    private let gpuLayers int32
    private let placement LlamaPlacement
    private let batchSize int32
    private var modelPtr nint = IntPtr.Zero
    private var ctxPtr nint = IntPtr.Zero
    private var memPtr nint = IntPtr.Zero
    private var batch LlamaBatch
    private let vocabulary LlamaVocabulary
    private let nVocab int32
    private let nCtx int32
    private let recurrent bool
    private let slidingWindow int32
    private let contextSettings LlamaContextSettings
    private let logits[]float32
    private let maxDraft int32
    private var mtp LlamaMtpDrafter? = nil
    private let mtpSource LlamaMtpDraftSource?
    private var dflash LlamaDFlashDrafter? = nil
    private let dflashSource ISpeculativeDraftSource?
    // The verification row last copied to the host (GetVerificationLogits reuses the array).
    private var verifyRow[]float32 = []float32{}
    private var verifyRowIndex int32 = -1
    // Rows of logits the last verification batch left in the context (0 once they are no longer valid).
    private var verifyCount int32 = 0
    private var lastBatchStart int32 = -1
    private let lineageOwner object = Object()
    private let prefixIds List[int64] = List[int64]{0L}
    private var nextPrefixId int64 = 0L
    private var position int32 = 0
    private var logitsValid bool = false
    private var disposed bool = false
    private var logRegistration LlamaLogRegistration? = nil

    public init(
        modelOrPath string,
        nGpuLayers int32 = -1,
        nCtx uint32 = 4096U,
        nBatch uint32 = 512U,
        nThreads int32 = 0,
        modelsRoot string? = nil,
        device LlamaDeviceOptions? = nil,
        threadsBatch int32 = 0,
        explicitConfiguration bool = false,
        logger ICiderLogger? = nil,
        context LlamaContextOptions? = nil
    ) {
        let contextOptions = context?.Clone() ?? LlamaContextOptions()
        contextOptions.Validate()
        if nThreads < 0 {
            throw ArgumentOutOfRangeException("nThreads", nThreads, "nThreads must be >= 0")
        }
        if threadsBatch < 0 {
            throw ArgumentOutOfRangeException("threadsBatch", threadsBatch, "threadsBatch must be >= 0")
        }

        let isExplicit = explicitConfiguration || (device?.ExplicitConfiguration ?? false)
        let effectiveLogger = logger ?? device?.Logger
        let options = if let dev = device {
            dev.CloneWith(isExplicit, effectiveLogger)
        } else {
            let o = LlamaDeviceOptions.Auto(nGpuLayers)
            o.ExplicitConfiguration = isExplicit
            o.Logger = effectiveLogger
            o
        }

        let validPath = if isExplicit {
            if let mr = modelsRoot && mr.Length > 0 {
                throw ArgumentException(
                    "modelsRoot cannot be specified when ExplicitConfiguration is enabled; pass an absolute GGUF file path directly.",
                    "modelsRoot"
                )
            }
            OllamaBlobResolver.ResolveExplicitGgufPath(modelOrPath)
        } else {
            let resolved = OllamaBlobResolver.TryResolveGgufPath(modelOrPath, modelsRoot)
            guard let foundPath = resolved else {
                throw FileNotFoundException(
                    "Could not resolve GGUF file or Ollama model blob for '$modelOrPath'",
                    modelOrPath
                )
            }
            foundPath
        }

        // Both native constructors copy the path into their own context parameters.
        let kvDir = if let dir = contextOptions.KvOffloadDirectory {
            Marshal.StringToCoTaskMemUTF8(dir)
        } else {
            IntPtr.Zero
        }
        defer Marshal.FreeCoTaskMem(kvDir)
        let scopeReg = if effectiveLogger != nil || isExplicit {
            LlamaLogDispatcher.RegisterScope(effectiveLogger, isExplicit)
        } else {
            nil
        }

        try {
            if !LlamaCppInterop.IsAvailable(isExplicit, options.NativeLibraryPath) {
                throw InvalidOperationException("libllama native library is not available on this machine")
            }
        } catch (Exception) {
            scopeReg?.Dispose()
            rethrow
        }

        modelPath = validPath
        let requestedBatch = if nBatch > 0U {
            int32(nBatch)
        } else {
            512
        }

        var loaded LlamaLoadedModel
        var targetParams LlamaContextParams
        try {
            LlamaCppInterop.EnsureBackendInitialized(
                isExplicit,
                options.NativeLibraryPath,
                options.ExtraBackendPaths,
                isExplicit || effectiveLogger != nil
            )

            var cParams = LlamaCppInterop.llama_context_default_params()
            cParams.n_ctx = if nCtx > 0U {
                nCtx
            } else {
                4096U
            }
            cParams.n_batch = uint32(requestedBatch)
            cParams.n_ubatch = uint32(requestedBatch)
            cParams.n_seq_max = 1U
            cParams.no_perf = uint8(1)
            let (resolvedThreads, resolvedThreadsBatch) = LlamaCppBackend.ResolveSlotThreads(
                cParams.n_threads,
                cParams.n_threads_batch,
                nThreads,
                threadsBatch,
                0,
                1
            )
            cParams.n_threads = resolvedThreads
            cParams.n_threads_batch = resolvedThreadsBatch
            cParams = contextOptions.ApplyTo(cParams)
            cParams.kv_offload_dir = kvDir
            targetParams = cParams
            loaded = LlamaLoadedModel.Load(validPath, options, cParams, contextOptions.MtpDraft)
        } catch (Exception) {
            scopeReg?.Dispose()
            rethrow
        }

        let loadedModel = loaded.Model
        let createdCtx = loaded.Context
        modelPtr = loadedModel
        ctxPtr = createdCtx
        placement = loaded.Placement
        gpuLayers = if placement.UsesGpu {
            options.GpuLayers
        } else {
            0
        }
        try {
            memPtr = LlamaCppInterop.llama_get_memory(createdCtx)
            this.nCtx = int32(LlamaCppInterop.llama_n_ctx(createdCtx))
            // libllama clamps n_batch to n_ctx for causal models.
            batchSize = int32(LlamaCppInterop.llama_n_batch(createdCtx))
            vocabulary = LlamaVocabulary(LlamaCppInterop.llama_model_get_vocab(loadedModel))
            nVocab = vocabulary.Count
            recurrent = LlamaCppInterop.llama_model_is_hybrid(loadedModel) != uint8(0) ||
                LlamaCppInterop.llama_model_is_recurrent(loadedModel) != uint8(0)
            slidingWindow = LlamaSession.ReadSlidingWindow(loadedModel)
            NormalizeOnCapture = slidingWindow > 0
            contextSettings = LlamaContextSettings(
                this.nCtx,
                batchSize,
                contextOptions.CacheTypeK,
                contextOptions.CacheTypeV,
                contextOptions.FlashAttention,
                contextOptions.SwaFull,
                slidingWindow > 0,
                LlamaContextSettings.ModelForcesFlashAttentionOff(
                    LlamaCppInterop.ReadModelMetaString(loadedModel, "general.architecture")
                )
            ){KvOffloadDirectory = contextOptions.KvOffloadDirectory}
            logits = [nVocab]float32
            maxDraft = LlamaSession.ResolveMaxDraft(contextOptions.MaxDraftTokens, createdCtx, recurrent, batchSize)
            mtpSource = if contextOptions.MtpDraft {
                mtp = LlamaSession.CreateMtpDrafter(loadedModel, createdCtx, targetParams, placement, maxDraft, nVocab)
                LlamaMtpDraftSource(this)
            } else {
                nil
            }
            dflashSource = if let path = contextOptions.DFlashModelPath {
                dflash = LlamaDFlashDrafter.Create(path, loaded, targetParams, maxDraft, nVocab)
                LlamaDFlashSource(this)
            } else {
                nil
            }
            // Last: nothing after it can fail, so the catch below never has to free it.
            batch = LlamaCppInterop.llama_batch_init(batchSize, 0, 1)
            logRegistration = scopeReg
        } catch (Exception) {
            dflash?.Dispose()
            mtp?.Dispose()
            mtp = nil
            if createdCtx != IntPtr.Zero {
                LlamaCppInterop.llama_free(createdCtx)
            }
            if loadedModel != IntPtr.Zero {
                LlamaCppInterop.llama_model_free(loadedModel)
            }
            ctxPtr = IntPtr.Zero
            modelPtr = IntPtr.Zero
            memPtr = IntPtr.Zero
            scopeReg?.Dispose()
            rethrow
        }
    }

    // The signature before the context options, kept so callers compiled against it still bind.
    public convenience init(
        modelOrPath string,
        nGpuLayers int32,
        nCtx uint32,
        nBatch uint32,
        nThreads int32,
        modelsRoot string?,
        device LlamaDeviceOptions?,
        threadsBatch int32,
        explicitConfiguration bool,
        logger ICiderLogger?
    ) {
        init(
            modelOrPath,
            nGpuLayers,
            nCtx,
            nBatch,
            nThreads,
            modelsRoot,
            device,
            threadsBatch,
            explicitConfiguration,
            logger,
            nil
        )
    }

    shared {
        internal func CaptureDraftCache(ctx nint, alignedTo int32)[]uint8 {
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

        // The longest draft the context can verify and roll back: a hybrid or recurrent model keeps that many
        // recurrent-state snapshots (n_rs_seq), and a verification is one batch.
        private func ResolveMaxDraft(requested int32, ctx nint, recurrent bool, batchSize int32) int32 {
            if requested <= 0 {
                return 0
            }
            var n = Math.Min(requested, batchSize - 1)
            if recurrent {
                n = Math.Min(n, int32(LlamaCppInterop.llama_n_rs_seq(ctx)))
            }
            return Math.Max(0, n)
        }

        // The MTP context: the same model, LLAMA_CONTEXT_TYPE_MTP, paired with the target (ctx_other).
        private func CreateMtpDrafter(
            model nint,
            target nint,
            targetParams LlamaContextParams,
            placement LlamaPlacement,
            maxDraft int32,
            nVocab int32
        ) LlamaMtpDrafter {
            if LlamaCppInterop.llama_model_n_layer_nextn(model) <= 0 {
                throw InvalidOperationException(
                    "The model has no MTP (NextN) head, so it cannot draft for itself; set MtpDraft = false or use a LlamaDraftModel"
                )
            }
            if maxDraft <= 0 {
                throw InvalidOperationException("The context cannot roll back drafts (n_rs_seq is 0)")
            }
            var d = targetParams
            d.ctx_type = LlamaCppInterop.LLAMA_CONTEXT_TYPE_MTP
            d.ctx_other = target
            d.n_rs_seq = 0U
            d.n_ctx = LlamaCppInterop.llama_n_ctx(target)
            if !placement.LlamaChoosesDevices && !placement.UsesGpu {
                d.offload_kqv = uint8(0)
                d.op_offload = uint8(0)
            }
            let ctx = LlamaCppInterop.llama_init_from_model(model, d)
            if ctx == IntPtr.Zero {
                throw InvalidOperationException(
                    "llama_init_from_model failed for the MTP draft context (${LlamaContextOptions.Describe(d)})"
                )
            }
            try {
                if LlamaCppInterop.llama_get_memory(ctx) == LlamaCppInterop.llama_get_memory(target) {
                    // An MTP context that shares the target's cache (as Gemma 4 assistants do) needs no catch-up
                    // and must not trim it; the drafter only handles a cache of its own.
                    throw InvalidOperationException(
                        "The MTP draft context shares the target's KV cache, which Cider does not support"
                    )
                }
                return LlamaMtpDrafter(ctx, target, model, maxDraft, nVocab)
            } catch (Exception) {
                LlamaCppInterop.llama_free(ctx)
                rethrow
            }
        }

        private func ReadSlidingWindow(model nint) int32 {
            try {
                return Math.Max(0, LlamaCppInterop.llama_model_n_swa(model))
            } catch (EntryPointNotFoundException) {
                return 0
            }
        }

        // Returns nil instead of throwing when libllama or the model is unavailable.
        public func TryCreate(
            modelOrPath string,
            nGpuLayers int32 = -1,
            nCtx uint32 = 4096U,
            nBatch uint32 = 512U,
            nThreads int32 = 0,
            modelsRoot string? = nil,
            device LlamaDeviceOptions? = nil,
            threadsBatch int32 = 0,
            explicitConfiguration bool = false,
            logger ICiderLogger? = nil,
            context LlamaContextOptions? = nil
        ) LlamaSession? {
            if nThreads < 0 || threadsBatch < 0 {
                return nil
            }
            if let c = context {
                try {
                    c.Validate()
                } catch (ArgumentException) {
                    return nil
                }
            }
            let isExplicit = explicitConfiguration || (device?.ExplicitConfiguration ?? false)
            if isExplicit {
                if let mr = modelsRoot && mr.Length > 0 {
                    return nil
                }
                if OllamaBlobResolver.TryResolveExplicitGgufPath(modelOrPath) == nil {
                    return nil
                }
            } else {
                if OllamaBlobResolver.TryResolveGgufPath(modelOrPath, modelsRoot) == nil {
                    return nil
                }
            }
            try {
                return LlamaSession(
                    modelOrPath,
                    nGpuLayers,
                    nCtx,
                    nBatch,
                    nThreads,
                    modelsRoot,
                    device,
                    threadsBatch,
                    explicitConfiguration,
                    logger,
                    context
                )
            } catch (Exception) {
                return nil
            }
        }

        // The signature before the context options, kept so callers compiled against it still bind.
        public func TryCreate(
            modelOrPath string,
            nGpuLayers int32,
            nCtx uint32,
            nBatch uint32,
            nThreads int32,
            modelsRoot string?,
            device LlamaDeviceOptions?,
            threadsBatch int32,
            explicitConfiguration bool,
            logger ICiderLogger?
        ) LlamaSession? -> LlamaSession
            .TryCreate(
            modelOrPath,
            nGpuLayers,
            nCtx,
            nBatch,
            nThreads,
            modelsRoot,
            device,
            threadsBatch,
            explicitConfiguration,
            logger,
            nil
        )
    }

    public prop ModelPath string -> modelPath
    public prop Vocabulary LlamaVocabulary -> vocabulary
    public prop VocabSize int32 -> nVocab
    public prop ContextSize int32 -> nCtx
    public prop Position int32 -> position
    // Effective native generation thread count (llama_n_threads) reported by the context.
    public prop Threads int32 -> placement.Threads
    // Effective native prompt/batch thread count (llama_n_threads_batch) reported by the context.
    public prop ThreadsBatch int32 -> placement.ThreadsBatch
    // GPU layers in effect: the requested count when the model was offloaded, 0 on the CPU.
    public prop NGpuLayers int32 -> gpuLayers

    // Devices the model was placed on, and why it fell back to the CPU if it did.
    public prop Placement LlamaPlacement -> placement

    // Hybrid and recurrent models cannot truncate their state; rewind them with CaptureState/RestoreState.
    // On a model with sliding-window attention, TruncateTo also returns false when the sliding-window cache no
    // longer holds the positions the truncated sequence needs: after a CaptureState or RestoreState, only the
    // window of that point is left, so truncation can only go back to that point or later. A window-sized
    // SWA cache (LlamaContextOptions.SwaFull false) also reuses cells once they leave the window, so such a
    // session does not support truncation as its rollback mode.
    public prop IsHybridOrRecurrent bool -> recurrent
    public prop SupportsTruncation bool -> !recurrent && !contextSettings.WindowSizedSwaCache

    // Whether rollbacks should use partial state copies (CaptureState(PartialOnly)): the recurrent and
    // sliding-window state is not recoverable by truncation, while the ordinary attention KV is.
    public prop UsesPartialRollbackState bool -> recurrent || contextSettings.WindowSizedSwaCache

    // Sliding-window size of the model's SWA attention layers (llama_model_n_swa); 0 when it has none.
    public prop SlidingWindow int32 -> slidingWindow
    public prop HasSlidingWindowAttention bool -> slidingWindow > 0

    // KV cache types, flash attention and SWA cache size this session's context was created with.
    public prop ContextSettings LlamaContextSettings -> contextSettings

    // Longest draft this session can verify (ISpeculativeTarget); 0 unless LlamaContextOptions.MaxDraftTokens
    // prepared it for speculative decoding.
    public prop MaxDraftTokens int32 -> maxDraft

    // Drafts with the model's own MTP head (LlamaContextOptions.MtpDraft); nil when it was not loaded.
    public prop MtpDraftSource LlamaMtpDraftSource? -> mtpSource

    public prop DFlashDraftSource ISpeculativeDraftSource? -> dflashSource

    // Makes restores bit-exact on models with sliding-window attention (see ADR-0027). libllama saves only
    // the cells inside the window for an SWA cache and places them again from the start of the cache on a
    // restore, so a restored sequence has the same KV contents but a different cell layout than the live one
    // it was captured from. Attention kernels (flash attention on the GPU, but also the CPU's) are not
    // invariant to that layout, so the logits after a restore differed in the last bits from those after
    // the capture (#88), and large models amplify the difference. With this on, CaptureState immediately
    // writes the sliding-window and recurrent part back into the live sequence (a native partial get/set
    // round trip), so the session continues from the layout every later restore produces: decoding after a
    // restore repeats decoding after the capture exactly. The cost is one partial state write per capture.
    // A capture is then no longer numerically transparent (the session differs in the last bits from one
    // that never captured), and, as after a restore, the SWA cache keeps only the captured window, so
    // TruncateTo cannot go back before it. Defaults to HasSlidingWindowAttention; it has no effect on models
    // without sliding-window attention.
    public var NormalizeOnCapture bool = false

    // "llamacpp-cpu", "llamacpp-metal", "llamacpp-vulkan", "llamacpp-cuda", ...
    public prop BackendName string -> "llamacpp-${placement.BackendLabel}"

    public func GetVocabSize() int32 -> nVocab

    public func GetPosition() int32 -> position

    public func GetLogits()[]float32 {
        lock syncRoot {
            if !logitsValid && verifyCount > 0 && position > lastBatchStart {
                // After a verification: the logits after the last token kept, copied when asked for.
                Array.Copy(GetVerificationLogits(position - 1 - lastBatchStart), logits, nVocab)
                logitsValid = true
            }
            if !logitsValid {
                throw InvalidOperationException(
                    "No logits: evaluate at least one token after creating or rewinding the session"
                )
            }
            return logits
        }
    }

    public prop HasLogits bool -> logitsValid || (verifyCount > 0 && position > lastBatchStart)

    public func Tokenize(text string, addSpecial bool = false, parseSpecial bool = true)[]int32 ->
    vocabulary.Tokenize(text, addSpecial, parseSpecial)

    public func TokenToPiece(token int32, special bool = false)[]uint8 -> vocabulary.TokenToPiece(token, special)

    public func Detokenize(tokens[]int32, removeSpecial bool = false, unparseSpecial bool = false) string ->
    vocabulary.Detokenize(tokens, removeSpecial, unparseSpecial)

    public func TokenBytes(token int32)[]uint8 -> vocabulary.TokenToPiece(token, false)

    public func IsEndOfGeneration(token int32) bool -> vocabulary.IsEndOfGeneration(token)

    // Creates a sampler bound to this session's vocabulary (needed for grammars).
    public func CreateSampler(options SamplingOptions) LlamaSampler -> LlamaSampler(options, nVocab, vocabulary.Handle)

    public func Evaluate(tokens[]int32) {
        lock syncRoot {
            EnsureNotDisposed()
            let total = tokens.Length
            if total == 0 {
                return
            }
            if position + total > nCtx {
                throw InvalidOperationException("Context overflow: ${position + total} tokens exceed n_ctx=$nCtx")
            }
            var offset = 0
            while offset < total {
                let chunkLen = Math.Min(total - offset, batchSize)
                let isFinal = offset + chunkLen == total
                batch.n_tokens = chunkLen
                for i in 0 ... chunkLen {
                    Marshal.WriteInt32(batch.token, i * 4, tokens[offset + i])
                    Marshal.WriteInt32(batch.pos, i * 4, position + offset + i)
                    Marshal.WriteInt32(batch.n_seq_id, i * 4, 1)
                    Marshal.WriteInt32(Marshal.ReadIntPtr(batch.seq_id, i * IntPtr.Size), 0, 0)
                    Marshal.WriteByte(
                        batch.logits,
                        i,
                        if isFinal && i == chunkLen - 1 {
                            uint8(1)
                        } else {
                            uint8(0)
                        }
                    )
                }
                let status = LlamaCppInterop.llama_decode(ctxPtr, batch)
                if status != 0 {
                    let failedPosition = position + offset
                    ClearSequenceAfterFailure()
                    throw InvalidOperationException("llama_decode failed with code $status at pos $failedPosition")
                }
                UpdateDraft(tokens, offset, chunkLen, position + offset)
                offset = offset + chunkLen
            }
            lastBatchStart = -1
            verifyCount = 0
            position = position + total
            AppendPrefixIds(total)
            let ptr = LlamaCppInterop.llama_get_logits_ith(ctxPtr, -1)
            if ptr == IntPtr.Zero {
                logitsValid = false
                throw InvalidOperationException("llama_get_logits_ith returned null")
            }
            Marshal.Copy(ptr, logits, 0, nVocab)
            logitsValid = true
        }
    }

    // Drops positions [newPosition, end) with llama_memory_seq_rm. O(1) in the number of kept tokens.
    public func TruncateTo(newPosition int32) bool {
        lock syncRoot {
            EnsureNotDisposed()
            if newPosition < 0 || newPosition > position {
                throw ArgumentOutOfRangeException("newPosition", "must be in [0, $position]")
            }
            if newPosition == position {
                return true
            }
            if newPosition > 0 && slidingWindow > 0 && !SlidingWindowHolds(newPosition) {
                return false
            }
            if LlamaCppInterop.llama_memory_seq_rm(memPtr, 0, newPosition, -1) == uint8(0) {
                return false
            }
            position = newPosition
            prefixIds.RemoveRange(newPosition + 1, prefixIds.Count - newPosition - 1)
            logitsValid = false
            verifyCount = 0
            mtp?.Trim(newPosition)
            dflash?.Trim(newPosition)
            return true
        }
    }

    // Copies the whole sequence state (KV cache or recurrent state) to host memory.
    public func CaptureState() SequenceState -> CaptureState(SequenceStatePart.Full)

    // Partial state retains the attention prefix in this session instead of copying it.
    public func CaptureState(part SequenceStatePart) SequenceState {
        lock syncRoot {
            EnsureNotDisposed()
            if part != SequenceStatePart.Full && part != SequenceStatePart.PartialOnly {
                throw ArgumentOutOfRangeException("part")
            }
            let flags = if part == SequenceStatePart.PartialOnly {
                LlamaCppInterop.LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY
            } else {
                LlamaCppInterop.LLAMA_STATE_SEQ_FLAGS_NONE
            }
            let size = LlamaCppInterop.llama_state_seq_get_size_ext(ctxPtr, 0, flags)
            if size == nuint(0) || size > nuint(Int32.MaxValue) {
                throw InvalidOperationException("llama_state_seq_get_size_ext returned invalid size $size")
            }
            let data = GC.AllocateUninitializedArray[uint8](int32(size), pinned: true)
            let written = LlamaCppInterop.llama_state_seq_get_data_ext(
                ctxPtr,
                Marshal.UnsafeAddrOfPinnedArrayElement(data, 0),
                size,
                0,
                flags
            )
            if written != size {
                throw InvalidOperationException("llama_state_seq_get_data_ext wrote $written of $size bytes")
            }
            if NormalizeOnCapture && slidingWindow > 0 && position > 0 {
                if part == SequenceStatePart.PartialOnly {
                    WritePartialStateBack(data)
                } else {
                    WritePartialStateBack(ReadPartialState())
                }
            }
            let owner = if part == SequenceStatePart.PartialOnly {
                lineageOwner
            } else {
                nil
            }
            let state = SequenceState(position, data, part, owner, prefixIds[position])
            if let drafter = mtp {
                state.DraftPending = drafter.CapturePending()
                if part == SequenceStatePart.Full {
                    state.DraftCache = drafter.CaptureCache()
                }
            }
            if let draft = dflash && part == SequenceStatePart.Full {
                state.DFlashOwner = lineageOwner
                state.DraftCache = draft.CaptureCache()
            }
            return state
        }
    }

    public func RestoreState(state SequenceState) {
        lock syncRoot {
            EnsureNotDisposed()
            let partial = state.Part == SequenceStatePart.PartialOnly
            if partial {
                if !Object.ReferenceEquals(state.Owner, lineageOwner) ||
                    state.Position < 0 ||
                    state.Position > position ||
                    prefixIds[state.Position] != state.PrefixId {
                    throw InvalidOperationException("Partial state requires its original, unchanged sequence prefix")
                }
            }
            if !partial {
                if state.Position < 0 || state.Position > nCtx {
                    throw ArgumentOutOfRangeException("state", "State position is outside this context")
                }
                LlamaCppInterop.llama_memory_seq_rm(memPtr, 0, -1, -1)
                position = 0
                ResetPrefixIds()
            }
            logitsValid = false
            lastBatchStart = -1
            verifyCount = 0
            if state.Data.Length == 0 {
                if partial {
                    throw InvalidOperationException("Partial state is empty")
                }
                mtp?.Clear()
                dflash?.Clear()
                return
            }
            let handle = GCHandle.Alloc(state.Data, GCHandleType.Pinned)
            try {
                let read = LlamaCppInterop.llama_state_seq_set_data_ext(
                    ctxPtr,
                    handle.AddrOfPinnedObject(),
                    nuint(state.Data.Length),
                    0,
                    if partial {
                        LlamaCppInterop.LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY
                    } else {
                        LlamaCppInterop.LLAMA_STATE_SEQ_FLAGS_NONE
                    }
                )
                if read != nuint(state.Data.Length) {
                    throw InvalidOperationException("llama_state_seq_set_data_ext rejected the state")
                }
                // The recurrent state must be restored first: removing a suffix from the
                // unrecovered recurrent cache can fail before the attention KV is touched.
                if partial && LlamaCppInterop.llama_memory_seq_rm(memPtr, 0, state.Position, -1) == uint8(0) {
                    throw InvalidOperationException("llama_memory_seq_rm could not trim the partial state suffix")
                }
            } catch (Exception) {
                ClearSequenceAfterFailure()
                rethrow
            } finally {
                handle.Free()
            }
            position = state.Position
            if partial {
                prefixIds.RemoveRange(position + 1, prefixIds.Count - position - 1)
                mtp?.RestorePending(position, state.DraftPending)
                dflash?.Trim(position)
            } else {
                AppendPrefixIds(position)
                mtp?.RestoreCache(position, state.DraftCache, state.DraftPending)
                dflash?.RestoreCache(
                    position,
                    state.DraftCache,
                    Object.ReferenceEquals(state.DFlashOwner, lineageOwner)
                )
            }
        }
    }

    // ISpeculativeTarget: evaluates the pending token and a draft in one batch, with the logits after each.
    // Rows are copied to the host only when GetVerificationLogits asks for them.
    public func EvaluateForVerification(tokens[]int32) {
        lock syncRoot {
            EnsureNotDisposed()
            let n = tokens.Length
            if n == 0 || n > maxDraft + 1 {
                throw ArgumentOutOfRangeException(
                    "tokens",
                    "A verification evaluates 1 to ${maxDraft + 1} tokens (MaxDraftTokens + 1)"
                )
            }
            if position + n > nCtx {
                throw InvalidOperationException("Context overflow: ${position + n} tokens exceed n_ctx=$nCtx")
            }
            batch.n_tokens = n
            for i in 0 ... n {
                Marshal.WriteInt32(batch.token, i * 4, tokens[i])
                Marshal.WriteInt32(batch.pos, i * 4, position + i)
                Marshal.WriteInt32(batch.n_seq_id, i * 4, 1)
                Marshal.WriteInt32(Marshal.ReadIntPtr(batch.seq_id, i * IntPtr.Size), 0, 0)
                Marshal.WriteByte(batch.logits, i, uint8(1))
            }
            let status = LlamaCppInterop.llama_decode(ctxPtr, batch)
            if status != 0 {
                let failedPosition = position
                ClearSequenceAfterFailure()
                throw InvalidOperationException("llama_decode failed with code $status at pos $failedPosition")
            }
            UpdateDraft(tokens, 0, n, position)
            if verifyRow.Length != nVocab {
                verifyRow = [nVocab]float32
            }
            verifyRowIndex = -1
            verifyCount = n
            // GetLogits() is the last row kept; it is copied when asked for.
            logitsValid = false
            lastBatchStart = position
            position = position + n
            AppendPrefixIds(n)
        }
    }

    public func GetVerificationLogits(row int32)[]float32 {
        lock syncRoot {
            EnsureNotDisposed()
            if row < 0 || row >= verifyCount {
                throw ArgumentOutOfRangeException(
                    "row",
                    "No verification row $row (the last verification left $verifyCount)"
                )
            }
            if verifyRowIndex != row {
                let ptr = LlamaCppInterop.llama_get_logits_ith(ctxPtr, row)
                if ptr == IntPtr.Zero {
                    throw InvalidOperationException("llama_get_logits_ith returned null")
                }
                Marshal.Copy(ptr, verifyRow, 0, nVocab)
                verifyRowIndex = row
            }
            return verifyRow
        }
    }

    // ISpeculativeTarget: drops the rejected end of the last verification, positions [newPosition, end).
    // Unlike TruncateTo, this works on hybrid and recurrent models (within MaxDraftTokens positions).
    public func TrimVerified(newPosition int32) {
        lock syncRoot {
            EnsureNotDisposed()
            if newPosition == position {
                return
            }
            if lastBatchStart < 0 || newPosition < lastBatchStart || newPosition > position {
                throw ArgumentOutOfRangeException(
                    "newPosition",
                    "must lie inside the last verification batch [$lastBatchStart, $position]"
                )
            }
            if LlamaCppInterop.llama_memory_seq_rm(memPtr, 0, newPosition, -1) == uint8(0) {
                ClearSequenceAfterFailure()
                throw InvalidOperationException(
                    "llama_memory_seq_rm could not drop the rejected draft (position $newPosition)"
                )
            }
            position = newPosition
            prefixIds.RemoveRange(newPosition + 1, prefixIds.Count - newPosition - 1)
            logitsValid = false
            // The rows of the tokens kept stay readable (GetLogits is the last of them).
            verifyCount = newPosition - lastBatchStart
            mtp?.Trim(newPosition)
            dflash?.Trim(newPosition)
        }
    }

    // ISpeculativeTarget: the MTP head's input state at the current position, for a truncation checkpoint.
    public func CaptureDraftState() object? {
        lock syncRoot {
            EnsureNotDisposed()
            return mtp?.CapturePending()
        }
    }

    public func RestoreDraftState(state object?) {
        lock syncRoot {
            EnsureNotDisposed()
            if let drafter = mtp {
                if let h = state as []float32 {
                    drafter.RestorePending(position, h)
                } else {
                    drafter.RestorePending(position, []float32{})
                }
            }
        }
    }

    private func UpdateDraft(tokens[]int32, offset int32, count int32, start int32) {
        try {
            mtp?.CatchUp(tokens, offset, count, start)
            dflash?.CatchUp(start, count)
        } catch (Exception) {
            ClearSequenceAfterFailure()
            rethrow
        }
    }

    internal func DraftWithDFlash(token int32, maxTokens int32)[]int32 {
        lock syncRoot {
            EnsureNotDisposed()
            guard let draft = dflash else {
                return []int32{}
            }
            return draft.Draft(token, position, Math.Min(Math.Min(maxTokens, maxDraft), nCtx - position - 1))
        }
    }

    internal func DraftWithMtp(pendingToken int32, maxTokens int32, minProbability float32)[]int32 {
        lock syncRoot {
            EnsureNotDisposed()
            guard let drafter = mtp else {
                return []int32{}
            }
            let n = Math.Min(Math.Min(maxTokens, maxDraft), nCtx - position - 1)
            return drafter.Draft(pendingToken, position, n, minProbability)
        }
    }

    // Empties the sequence.
    public func Clear() {
        lock syncRoot {
            EnsureNotDisposed()
            LlamaCppInterop.llama_memory_clear(memPtr, false)
            position = 0
            logitsValid = false
            lastBatchStart = -1
            verifyCount = 0
            ResetPrefixIds()
            mtp?.Clear()
            dflash?.Clear()
        }
    }

    // Whether the sliding-window cache still holds the positions the token at newPosition attends to (those
    // after newPosition - n_swa), so that truncating to newPosition is exact. A capture (NormalizeOnCapture)
    // or a restore leaves only the window of that point in the SWA cache, and libllama keeps each sequence's
    // positions contiguous from seq_pos_min, so the check is llama-server's (server_prompt::get_reuse and its
    // checkpoint search): a cache that still starts at position 0 holds everything before newPosition.
    private func SlidingWindowHolds(newPosition int32) bool {
        let posMin = LlamaCppInterop.llama_memory_seq_pos_min(memPtr, 0)
        return posMin == 0 || (posMin > 0 && posMin < Math.Max(0, newPosition - slidingWindow + 2))
    }

    private func ReadPartialState()[]uint8 {
        let flags = LlamaCppInterop.LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY
        let size = LlamaCppInterop.llama_state_seq_get_size_ext(ctxPtr, 0, flags)
        if size == nuint(0) || size > nuint(Int32.MaxValue) {
            throw InvalidOperationException("llama_state_seq_get_size_ext returned invalid partial size $size")
        }
        let data = GC.AllocateUninitializedArray[uint8](int32(size), pinned: true)
        let written = LlamaCppInterop.llama_state_seq_get_data_ext(
            ctxPtr,
            Marshal.UnsafeAddrOfPinnedArrayElement(data, 0),
            size,
            0,
            flags
        )
        if written != size {
            throw InvalidOperationException("llama_state_seq_get_data_ext wrote $written of $size partial bytes")
        }
        return data
    }

    // Writes a partial state just read from this sequence back into it (NormalizeOnCapture). The KV contents
    // and positions do not change, so the prefix lineage and every live checkpoint stay valid; only the cell
    // layout of the sliding-window cache becomes the one a restore produces.
    private func WritePartialStateBack(data[]uint8) {
        let handle = GCHandle.Alloc(data, GCHandleType.Pinned)
        try {
            let read = LlamaCppInterop.llama_state_seq_set_data_ext(
                ctxPtr,
                handle.AddrOfPinnedObject(),
                nuint(data.Length),
                0,
                LlamaCppInterop.LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY
            )
            if read != nuint(data.Length) {
                ClearSequenceAfterFailure()
                throw InvalidOperationException("llama_state_seq_set_data_ext rejected the captured partial state")
            }
        } finally {
            handle.Free()
        }
    }

    private func AppendPrefixIds(count int32) {
        for i in 0 ... count {
            nextPrefixId = nextPrefixId + 1L
            prefixIds.Add(nextPrefixId)
        }
    }

    private func ResetPrefixIds() {
        nextPrefixId = nextPrefixId + 1L
        prefixIds.Clear()
        prefixIds.Add(nextPrefixId)
    }

    private func ClearSequenceAfterFailure() {
        LlamaCppInterop.llama_memory_clear(memPtr, false)
        position = 0
        logitsValid = false
        lastBatchStart = -1
        verifyCount = 0
        ResetPrefixIds()
        mtp?.Clear()
        dflash?.Clear()
    }

    private func EnsureNotDisposed() {
        if disposed {
            throw ObjectDisposedException("LlamaSession")
        }
    }

    public func (IDisposable) Dispose() {
        Dispose()
    }

    public func Dispose() {
        var regToDispose LlamaLogRegistration? = nil
        lock syncRoot {
            if disposed {
                return
            }
            disposed = true
            LlamaCppInterop.llama_batch_free(batch)
            // Draft contexts refer to the target through ctx_other, so they go first.
            dflash?.Dispose()
            dflash = nil
            mtp?.Dispose()
            mtp = nil
            if ctxPtr != IntPtr.Zero {
                LlamaCppInterop.llama_free(ctxPtr)
                ctxPtr = IntPtr.Zero
            }
            if modelPtr != IntPtr.Zero {
                LlamaCppInterop.llama_model_free(modelPtr)
                modelPtr = IntPtr.Zero
            }
            memPtr = IntPtr.Zero
            regToDispose = logRegistration
            logRegistration = nil
        }
        // Dispose outside syncRoot so draining the background log worker cannot deadlock
        // if a logger callback concurrently invoked Dispose().
        regToDispose?.Dispose()
    }
}
