package Cider.Native

import Cider
import System
import System.Collections.Concurrent
import System.Collections.Generic
import System.IO
import System.Runtime.InteropServices
import System.Text
import System.Threading
import System.Threading.Tasks

// In-process libllama (CPU, Metal, Vulkan or CUDA) execution backend that loads GGUF weights once,
// evaluates the shared state prefix once on seq_id=0, reuses/branches prefix KV or
// recurrent state across question branches, and reads exact vocabulary logits via float*.
public class LlamaCppBackend : ILogitBackend, IDisposable {
    private let gate SemaphoreSlim = SemaphoreSlim(1, 1)
    private let modelPath string
    private let modelName string
    private let gpuLayers int32
    private let placement LlamaPlacement
    private let contextSize uint32
    private let batchSize uint32
    private var modelPtr nint = IntPtr.Zero
    private var ctxPtr nint = IntPtr.Zero
    private var vocabPtr nint = IntPtr.Zero
    private var memPtr nint = IntPtr.Zero
    private var abortFlagPtr nint = IntPtr.Zero
    private var activeRequestGen int64 = 0L
    private var disposeStarted int32 = 0
    private var nVocab int32 = 0
    private var isHybridOrRecurrent bool = false
    private var vocabLogits[]float32 = []float32{}
    private let labelTokenCache map[string, int32] = map[string, int32]{}
    private var disposed bool = false
    private var nativeDecodeAbortCount int32 = 0
    private var lastNativeDecodeStatus int32 = 0
    // Optional internal hook invoked right before each branch suffix decode (branchIndex, branchCount).
    internal var OnBranchDecodeStarting ((int32, int32) -> void)? = nil

    internal prop NativeDecodeAbortCount int32 -> Volatile.Read(in nativeDecodeAbortCount)
    internal prop LastNativeDecodeStatus int32 -> Volatile.Read(in lastNativeDecodeStatus)

    // Optional internal observer invoked when native llama.cpp polls abort_callback during llama_decode.
    internal prop OnNativeAbortCallbackPoll (() -> void)? {
        get {
            let ptr = abortFlagPtr
            if ptr != IntPtr.Zero && LlamaCppBackend.pollObservers.TryGetValue(ptr, out let observer) {
                return observer
            }
            return nil
        }
        set {
            let ptr = abortFlagPtr
            if ptr == IntPtr.Zero {
                return
            }
            if let cb = value {
                LlamaCppBackend.pollObservers[ptr] = cb
                Volatile.Write(ref LlamaCppBackend.hasNativePollObserver, 1)
            } else {
                LlamaCppBackend.pollObservers.TryRemove(ptr, out let _)
                if LlamaCppBackend.pollObservers.IsEmpty {
                    Volatile.Write(ref LlamaCppBackend.hasNativePollObserver, 0)
                }
            }
        }
    }

    public init(
        modelOrPath string,
        nGpuLayers int32 = -1,
        nCtx uint32 = 8192U,
        nBatch uint32 = 2048U,
        modelsRoot string? = nil,
        device LlamaDeviceOptions? = nil
    ) {
        if !LlamaCppInterop.IsAvailable() {
            throw InvalidOperationException("libllama native library is not available on this machine")
        }

        let resolved = OllamaBlobResolver.TryResolveGgufPath(modelOrPath, modelsRoot)
        guard let validPath = resolved else {
            throw FileNotFoundException(
                "Could not resolve GGUF file or Ollama model blob for '$modelOrPath'",
                modelOrPath
            )
        }

        modelPath = validPath
        modelName = modelOrPath
        contextSize = if nCtx > 0U {
            nCtx
        } else {
            8192U
        }
        batchSize = if nBatch > 0U {
            nBatch
        } else {
            2048U
        }

        LlamaCppInterop.EnsureBackendInitialized()

        abortFlagPtr = Marshal.AllocHGlobal(4)
        Marshal.WriteInt32(abortFlagPtr, 0)
        Interlocked.MemoryBarrier()

        var cParams = LlamaCppInterop.llama_context_default_params()
        cParams.n_ctx = contextSize
        cParams.n_batch = batchSize
        cParams.n_ubatch = batchSize
        cParams.n_seq_max = 1U
        cParams.no_perf = uint8(1)
        cParams.abort_callback = LlamaCppBackend.abortCallbackPtr
        cParams.abort_callback_data = abortFlagPtr

        let options = device ?? LlamaDeviceOptions.Auto(nGpuLayers)
        var loaded LlamaLoadedModel
        try {
            loaded = LlamaLoadedModel.Load(validPath, options, cParams)
        } catch (Exception) {
            Marshal.FreeHGlobal(abortFlagPtr)
            abortFlagPtr = IntPtr.Zero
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

        vocabPtr = LlamaCppInterop.llama_model_get_vocab(loadedModel)
        memPtr = LlamaCppInterop.llama_get_memory(createdCtx)
        nVocab = LlamaCppInterop.llama_vocab_n_tokens(vocabPtr)
        isHybridOrRecurrent = LlamaCppInterop.llama_model_is_hybrid(loadedModel) != uint8(0) ||
            LlamaCppInterop.llama_model_is_recurrent(loadedModel) != uint8(0)

        if nVocab > 0 {
            vocabLogits = [nVocab]float32
        }
    }

    shared {
        // Process-lifetime callback delegate + native function pointer so the delegate is never GC'd
        // while any native llama_context or ggml backend holds a pointer to it.
        private var abortCallbackDelegate LlamaAbortCallback? = nil
        private var abortCallbackPtr nint = IntPtr.Zero
        private let pollObservers ConcurrentDictionary[nint, () -> void] = ConcurrentDictionary[nint, () -> void]()
        private var hasNativePollObserver int32 = 0

        init {
            let cb LlamaAbortCallback = (userData nint) -> LlamaCppBackend.AbortCallbackHandler(userData)
            abortCallbackDelegate = cb
            abortCallbackPtr = Marshal.GetFunctionPointerForDelegate(cb)
        }

        private func AbortCallbackHandler(userData nint) uint8 {
            if userData == IntPtr.Zero {
                return uint8(0)
            }
            Interlocked.MemoryBarrier()
            if Volatile.Read(in hasNativePollObserver) != 0 {
                if pollObservers.TryGetValue(userData, out let observer) {
                    try {
                        observer()
                    } catch (Exception) {
                        // Never allow managed exceptions to cross the C ABI boundary.
                    }
                    Interlocked.MemoryBarrier()
                }
            }
            return if Marshal.ReadInt32(userData) != 0 {
                uint8(1)
            } else {
                uint8(0)
            }
        }

        public func IsAvailable() bool -> LlamaCppInterop.IsAvailable()

        public func TryCreate(
            modelOrPath string,
            nGpuLayers int32 = -1,
            nCtx uint32 = 8192U,
            nBatch uint32 = 2048U,
            modelsRoot string? = nil,
            device LlamaDeviceOptions? = nil
        ) LlamaCppBackend? {
            if !LlamaCppInterop.IsAvailable() {
                return nil
            }
            if OllamaBlobResolver.TryResolveGgufPath(modelOrPath, modelsRoot) == nil {
                return nil
            }
            try {
                return LlamaCppBackend(modelOrPath, nGpuLayers, nCtx, nBatch, modelsRoot, device)
            } catch (Exception) {
                return nil
            }
        }
    }

    public prop ModelPath string -> modelPath
    public prop ModelName string -> modelName
    public prop VocabSize int32 -> nVocab
    public prop IsHybridOrRecurrent bool -> isHybridOrRecurrent
    // GPU layers in effect: the requested count when the model was offloaded, 0 on the CPU.
    public prop NGpuLayers int32 -> gpuLayers

    // Devices the model was placed on, and why it fell back to the CPU if it did.
    public prop Placement LlamaPlacement -> placement

    public prop EngineKind NativeEngineKind {
        get {
            let label = placement.BackendLabel
            if label == "cpu" {
                return NativeEngineKind.LlamaCppCpu
            }
            if label == "metal" {
                return NativeEngineKind.LlamaCppMetal
            }
            if label == "vulkan" {
                return NativeEngineKind.LlamaCppVulkan
            }
            if label == "cuda" {
                return NativeEngineKind.LlamaCppCuda
            }
            return NativeEngineKind.LlamaCppGpu
        }
    }

    // "llamacpp-cpu", "llamacpp-metal", "llamacpp-vulkan", "llamacpp-cuda", ...
    public func Name() string -> "llamacpp-${placement.BackendLabel}"

    public func (ILogitBackend) Name() string -> Name()

    // Tokenizes UTF-8 text into model vocabulary token IDs using llama_tokenize.
    public func Tokenize(text string, addSpecial bool = false, parseSpecial bool = true)[]int32 {
        EnsureNotDisposed()
        return LlamaVocabulary(vocabPtr).Tokenize(text, addSpecial, parseSpecial)
    }

    // Resolves a single-token option label (e.g. "A", "B", "0", "1") to its vocabulary token ID.
    public func ResolveLabelTokenId(labelToken string) int32 {
        if string.IsNullOrEmpty(labelToken) || labelToken.Length == 0 {
            throw DecisionValidationException(422, "labels", "Label token must not be empty")
        }

        if labelTokenCache.TryGetValue(labelToken, out let cachedId) {
            return cachedId
        }

        let directTokens = Tokenize(labelToken, false, false)
        let n = directTokens.Length
        if n != 1 {
            throw DecisionValidationException(
                422,
                "labels",
                "Label token '$labelToken' tokenized into $n tokens; expected exactly 1 token"
            )
        }

        let resolvedId = directTokens[0]
        labelTokenCache[labelToken] = resolvedId
        return resolvedId
    }

    public func ScoreBatch(batch PlannedPromptBatch, request DecisionRequest) BatchScoreResult {
        return ScoreBatch(batch, request, CancellationToken.None)
    }

    public func ScoreBatch(
        batch PlannedPromptBatch,
        request DecisionRequest,
        cancellationToken CancellationToken
    ) BatchScoreResult {
        cancellationToken.ThrowIfCancellationRequested()
        EnsureNotDisposed()
        gate.Wait(cancellationToken)
        try {
            return ScoreBatchLocked(batch, request, cancellationToken)
        } finally {
            gate.Release()
        }
    }

    public async func ScoreBatchAsync(
        batch PlannedPromptBatch,
        request DecisionRequest,
        cancellationToken CancellationToken = default(CancellationToken)
    ) BatchScoreResult {
        cancellationToken.ThrowIfCancellationRequested()
        EnsureNotDisposed()
        await gate.WaitAsync(cancellationToken).ConfigureAwait(false)
        try {
            cancellationToken.ThrowIfCancellationRequested()
            EnsureNotDisposed()
            return await Task.Run(() -> ScoreBatchLocked(batch, request, cancellationToken)).ConfigureAwait(false)
        } finally {
            gate.Release()
        }
    }

    private func ScoreBatchLocked(
        batch PlannedPromptBatch,
        request DecisionRequest,
        cancellationToken CancellationToken
    ) BatchScoreResult {
        EnsureNotDisposed()
        cancellationToken.ThrowIfCancellationRequested()

        let branchCount = batch.Branches.Length
        let branchResults = [branchCount]BranchLogitResult
        let versionName = if modelName.Length > 0 {
            modelName
        } else {
            request.Model
        }

        if branchCount == 0 {
            let emptyBatch = BatchScoreResult()
            emptyBatch.ModelVersion = versionName
            emptyBatch.BranchResults = branchResults
            return emptyBatch
        }

        let gen = Interlocked.Increment(ref activeRequestGen)
        WriteAbortFlag(0)
        var reg CancellationTokenRegistration = default
        var needsMemoryCleanup = false
        var prefixStatePtr nint = IntPtr.Zero
        var prefixStateSize nuint = nuint(0)

        try {
            // Recheck disposal immediately after clearing the abort flag so a concurrent Dispose()
            // that raced before WriteAbortFlag(0) cannot have its abort signal silently erased.
            EnsureNotDisposed()
            if cancellationToken.CanBeCanceled {
                reg = cancellationToken.Register(() -> {
                    if Interlocked.Read(in activeRequestGen) == gen {
                        WriteAbortFlag(1)
                    }
                })
            }
            cancellationToken.ThrowIfCancellationRequested()

            if memPtr != IntPtr.Zero {
                LlamaCppInterop.llama_memory_clear(memPtr, false)
            }

            let prefixTokens = Tokenize(batch.SharedPrefix, true, true)
            let prefixLen = prefixTokens.Length
            cancellationToken.ThrowIfCancellationRequested()

            let firstSuffixTokens = Tokenize(batch.Branches[0].QuestionSuffix, false, true)
            let needPrefixLogits = firstSuffixTokens.Length == 0
            cancellationToken.ThrowIfCancellationRequested()

            if prefixLen > 0 {
                DecodeTokens(prefixTokens, 0, 0, needPrefixLogits, cancellationToken)
            }
            cancellationToken.ThrowIfCancellationRequested()

            if branchCount > 1 && isHybridOrRecurrent && prefixLen > 0 {
                let reqSize = LlamaCppInterop.llama_state_seq_get_size_ext(
                    ctxPtr,
                    0,
                    LlamaCppInterop.LLAMA_STATE_SEQ_FLAGS_NONE
                )
                cancellationToken.ThrowIfCancellationRequested()
                if reqSize > nuint(0) {
                    prefixStatePtr = Marshal.AllocHGlobal(nint(reqSize))
                    prefixStateSize = LlamaCppInterop.llama_state_seq_get_data_ext(
                        ctxPtr,
                        prefixStatePtr,
                        reqSize,
                        0,
                        LlamaCppInterop.LLAMA_STATE_SEQ_FLAGS_NONE
                    )
                }
            }

            var totalInput = 0
            var totalCached = 0

            // Evaluate one question suffix per llama_decode on seq_id=0 (n_seq_max=1), rewinding
            // KV memory (pure attention) or restoring the saved sequence checkpoint (hybrid SSM)
            // after each branch. This guarantees exact question independence and avoids multi-sequence
            // batch decode probability drift observed in llama.cpp under quantized weights.
            for b in 0 ... branchCount {
                cancellationToken.ThrowIfCancellationRequested()
                let branch = batch.Branches[b]
                let suffixTokens = if b == 0 {
                    firstSuffixTokens
                } else {
                    Tokenize(branch.QuestionSuffix, false, true)
                }

                if b > 0 {
                    if !isHybridOrRecurrent {
                        let rmOk = if memPtr != IntPtr.Zero {
                            LlamaCppInterop.llama_memory_seq_rm(memPtr, 0, prefixLen, -1) != uint8(0)
                        } else {
                            false
                        }
                        if !rmOk {
                            if memPtr != IntPtr.Zero {
                                LlamaCppInterop.llama_memory_clear(memPtr, false)
                            }
                            if prefixLen > 0 {
                                DecodeTokens(prefixTokens, 0, 0, false, cancellationToken)
                            }
                        }
                    } else if prefixStatePtr != IntPtr.Zero && prefixStateSize > nuint(0) {
                        let restored = LlamaCppInterop.llama_state_seq_set_data_ext(
                            ctxPtr,
                            prefixStatePtr,
                            prefixStateSize,
                            0,
                            LlamaCppInterop.LLAMA_STATE_SEQ_FLAGS_NONE
                        )
                        if restored == nuint(0) {
                            if memPtr != IntPtr.Zero {
                                LlamaCppInterop.llama_memory_clear(memPtr, false)
                            }
                            if prefixLen > 0 {
                                DecodeTokens(prefixTokens, 0, 0, false, cancellationToken)
                            }
                        }
                    } else {
                        if memPtr != IntPtr.Zero {
                            LlamaCppInterop.llama_memory_clear(memPtr, false)
                        }
                        if prefixLen > 0 {
                            DecodeTokens(prefixTokens, 0, 0, false, cancellationToken)
                        }
                    }
                }

                cancellationToken.ThrowIfCancellationRequested()
                if let onBranchStart = OnBranchDecodeStarting {
                    onBranchStart(b, branchCount)
                }
                cancellationToken.ThrowIfCancellationRequested()
                if suffixTokens.Length > 0 {
                    DecodeTokens(suffixTokens, prefixLen, 0, true, cancellationToken)
                }
                cancellationToken.ThrowIfCancellationRequested()

                var logitsPtr = LlamaCppInterop.llama_get_logits_ith(ctxPtr, -1)
                if logitsPtr == IntPtr.Zero {
                    logitsPtr = LlamaCppInterop.llama_get_logits(ctxPtr)
                }
                if logitsPtr == IntPtr.Zero {
                    throw InvalidOperationException(
                        "llama_get_logits_ith returned a null pointer for branch '${branch.QuestionId}'"
                    )
                }

                Marshal.Copy(logitsPtr, vocabLogits, 0, nVocab)

                let labelCount = branch.Labels.Length
                let labelLogits = [labelCount]float64
                let seenTokenIds = HashSet[int32]()
                for i in 0 ... labelCount {
                    let tokenId = ResolveLabelTokenId(branch.Labels[i].LabelToken)
                    if !seenTokenIds.Add(tokenId) {
                        throw DecisionValidationException(
                            422,
                            "labels",
                            "Duplicate token ID resolved for branch labels"
                        )
                    }
                    if tokenId >= 0 && tokenId < nVocab {
                        labelLogits[i] = float64(vocabLogits[tokenId])
                    } else {
                        labelLogits[i] = -100.0
                    }
                }

                let fullVocabLse = ComputeFullVocabLogSumExp(vocabLogits, nVocab)
                let observedMass = DecisionMath.ComputeLabelMass(labelLogits, fullVocabLse)

                let inTokens = prefixLen + suffixTokens.Length
                let cachedTokens = if b == 0 {
                    0
                } else {
                    prefixLen
                }
                totalInput = totalInput + inTokens
                totalCached = totalCached + cachedTokens

                let branchRes = BranchLogitResult()
                branchRes.QuestionId = branch.QuestionId
                branchRes.PermutationIndex = branch.PermutationIndex
                branchRes.LabelLogits = labelLogits
                branchRes.ObservedLabelMass = observedMass
                branchRes.InputTokens = inTokens
                branchRes.CachedTokens = cachedTokens
                branchResults[b] = branchRes
            }

            let batchRes = BatchScoreResult()
            batchRes.ModelVersion = versionName
            batchRes.BranchResults = branchResults
            batchRes.TotalInputTokens = totalInput
            batchRes.TotalCachedTokens = totalCached
            return batchRes
        } catch (Exception) {
            needsMemoryCleanup = true
            rethrow
        } finally {
            // Invalidate generation before disposing the registration so any concurrent callback becomes a no-op,
            // then wait for any in-flight callback to drain before clearing the unmanaged abort flag.
            Interlocked.Increment(ref activeRequestGen)
            reg.Dispose()

            if prefixStatePtr != IntPtr.Zero {
                Marshal.FreeHGlobal(prefixStatePtr)
            }

            if needsMemoryCleanup && !disposed && ctxPtr != IntPtr.Zero {
                SynchronizeContext()
                if memPtr != IntPtr.Zero {
                    LlamaCppInterop.llama_memory_clear(memPtr, true)
                }
            }

            if Volatile.Read(in disposeStarted) == 0 && !disposed {
                WriteAbortFlag(0)
            }
        }
    }

    private func DecodeTokens(
        tokens[]int32,
        startPos int32,
        seqId int32,
        outputLastLogits bool,
        cancellationToken CancellationToken
    ) {
        let total = tokens.Length
        if total == 0 {
            return
        }

        let maxChunk = if batchSize > 0U {
            int32(batchSize)
        } else {
            2048
        }
        var offset = 0
        while offset < total {
            cancellationToken.ThrowIfCancellationRequested()
            let remaining = total - offset
            let chunkLen = if remaining < maxChunk {
                remaining
            } else {
                maxChunk
            }
            let isFinalChunk = (offset + chunkLen) == total

            var nativeBatch = LlamaCppInterop.llama_batch_init(chunkLen, 0, 1)
            try {
                nativeBatch.n_tokens = chunkLen
                for i in 0 ... chunkLen {
                    Marshal.WriteInt32(nativeBatch.token, i * 4, tokens[offset + i])
                    Marshal.WriteInt32(nativeBatch.pos, i * 4, startPos + offset + i)
                    Marshal.WriteInt32(nativeBatch.n_seq_id, i * 4, 1)
                    let seqSlotPtr = Marshal.ReadIntPtr(nativeBatch.seq_id, i * IntPtr.Size)
                    Marshal.WriteInt32(seqSlotPtr, 0, seqId)
                    let wantLogits = isFinalChunk && (i == chunkLen - 1) && outputLastLogits
                    Marshal.WriteByte(
                        nativeBatch.logits,
                        i,
                        if wantLogits {
                            uint8(1)
                        } else {
                            uint8(0)
                        }
                    )
                }

                let status = LlamaCppInterop.llama_decode(ctxPtr, nativeBatch)
                Volatile.Write(ref lastNativeDecodeStatus, status)
                if status != 0 {
                    if cancellationToken.IsCancellationRequested || ReadAbortFlag() != 0 {
                        Interlocked.Increment(ref nativeDecodeAbortCount)
                        cancellationToken.ThrowIfCancellationRequested()
                        if Volatile.Read(in disposeStarted) != 0 {
                            throw ObjectDisposedException("LlamaCppBackend")
                        }
                        throw OperationCanceledException("Native llama_decode was aborted")
                    }
                    throw InvalidOperationException("llama_decode failed with code $status at pos ${startPos + offset}")
                }
            } finally {
                LlamaCppInterop.llama_batch_free(nativeBatch)
            }

            offset = offset + chunkLen
        }
    }

    private func WriteAbortFlag(value int32) {
        let ptr = abortFlagPtr
        if ptr != IntPtr.Zero {
            Marshal.WriteInt32(ptr, value)
            Interlocked.MemoryBarrier()
        }
    }

    private func ReadAbortFlag() int32 {
        let ptr = abortFlagPtr
        if ptr == IntPtr.Zero {
            return 0
        }
        Interlocked.MemoryBarrier()
        return Marshal.ReadInt32(ptr)
    }

    private func SynchronizeContext() {
        if ctxPtr == IntPtr.Zero {
            return
        }
        try {
            LlamaCppInterop.llama_synchronize(ctxPtr)
        } catch (EntryPointNotFoundException) { }
    }

    private func ComputeFullVocabLogSumExp(logits[]float32, count int32) float64 {
        if count <= 0 || logits.Length < count {
            return Double.NegativeInfinity
        }

        var maxVal = float64(logits[0])
        for i in 1 ... count {
            let v = float64(logits[i])
            if v > maxVal {
                maxVal = v
            }
        }

        if Double.IsNegativeInfinity(maxVal) || Double.IsNaN(maxVal) {
            return Double.NegativeInfinity
        }
        if Double.IsPositiveInfinity(maxVal) {
            return Double.PositiveInfinity
        }

        var sumExp = 0.0
        for i in 0 ... count {
            let v = float64(logits[i])
            if !Double.IsNaN(v) && !Double.IsNegativeInfinity(v) {
                sumExp = sumExp + Math.Exp(v - maxVal)
            }
        }

        if sumExp <= 0.0 {
            return Double.NegativeInfinity
        }
        return maxVal + Math.Log(sumExp)
    }

    private func EnsureNotDisposed() {
        if disposed || Volatile.Read(in disposeStarted) != 0 {
            throw ObjectDisposedException("LlamaCppBackend")
        }
    }

    public func (IDisposable) Dispose() {
        Dispose()
    }

    public func Dispose() {
        if Interlocked.Exchange(ref disposeStarted, 1) != 0 {
            return
        }
        // Abort any in-flight native decode so Dispose does not block indefinitely.
        WriteAbortFlag(1)
        gate.Wait()
        try {
            if disposed {
                return
            }
            disposed = true

            if ctxPtr != IntPtr.Zero {
                try {
                    LlamaCppInterop.llama_set_abort_callback(ctxPtr, IntPtr.Zero, IntPtr.Zero)
                } catch (EntryPointNotFoundException) { }
                LlamaCppInterop.llama_free(ctxPtr)
                ctxPtr = IntPtr.Zero
            }
            if modelPtr != IntPtr.Zero {
                LlamaCppInterop.llama_model_free(modelPtr)
                modelPtr = IntPtr.Zero
            }
            vocabPtr = IntPtr.Zero
            memPtr = IntPtr.Zero
            if abortFlagPtr != IntPtr.Zero {
                LlamaCppBackend.pollObservers.TryRemove(abortFlagPtr, out let _)
                if LlamaCppBackend.pollObservers.IsEmpty {
                    Volatile.Write(ref LlamaCppBackend.hasNativePollObserver, 0)
                }
                Marshal.FreeHGlobal(abortFlagPtr)
                abortFlagPtr = IntPtr.Zero
            }
        } finally {
            gate.Release()
        }
    }
}
