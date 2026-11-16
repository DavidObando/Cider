package Cider.Native

import Cider
import System
import System.Collections.Generic
import System.IO
import System.Runtime.InteropServices
import System.Text

// In-process libllama (Metal/CPU) execution backend that loads GGUF weights once,
// evaluates the shared state prefix once on seq_id=0, reuses/branches prefix KV or
// recurrent state across question branches, and reads exact vocabulary logits via float*.
public class LlamaCppBackend : ILogitBackend, IDisposable {
    private let syncRoot object = Object()
    private let modelPath string
    private let modelName string
    private let gpuLayers int32
    private let contextSize uint32
    private let batchSize uint32
    private var modelPtr nint = IntPtr.Zero
    private var ctxPtr nint = IntPtr.Zero
    private var vocabPtr nint = IntPtr.Zero
    private var memPtr nint = IntPtr.Zero
    private var nVocab int32 = 0
    private var isHybridOrRecurrent bool = false
    private var vocabLogits[]float32 = []float32{}
    private let labelTokenCache map[string, int32] = map[string, int32]{}
    private var disposed bool = false

    public init(
        modelOrPath string,
        nGpuLayers int32 = -1,
        nCtx uint32 = 8192U,
        nBatch uint32 = 2048U,
        modelsRoot string? = nil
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
        gpuLayers = nGpuLayers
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

        var mParams = LlamaCppInterop.llama_model_default_params()
        mParams.n_gpu_layers = nGpuLayers

        let pathPtr = Marshal.StringToCoTaskMemUTF8(validPath)
        var loadedModel nint = IntPtr.Zero
        try {
            loadedModel = LlamaCppInterop.llama_model_load_from_file(pathPtr, mParams)
        } finally {
            Marshal.FreeCoTaskMem(pathPtr)
        }

        if loadedModel == IntPtr.Zero {
            throw InvalidOperationException("llama_model_load_from_file failed for '$validPath'")
        }
        modelPtr = loadedModel

        var cParams = LlamaCppInterop.llama_context_default_params()
        cParams.n_ctx = contextSize
        cParams.n_batch = batchSize
        cParams.n_ubatch = batchSize
        cParams.n_seq_max = 1U
        cParams.no_perf = uint8(1)
        if nGpuLayers == 0 {
            cParams.offload_kqv = uint8(0)
            cParams.op_offload = uint8(0)
        }

        let createdCtx = LlamaCppInterop.llama_init_from_model(loadedModel, cParams)
        if createdCtx == IntPtr.Zero {
            LlamaCppInterop.llama_model_free(loadedModel)
            modelPtr = IntPtr.Zero
            throw InvalidOperationException("llama_init_from_model failed for '$validPath'")
        }
        ctxPtr = createdCtx

        vocabPtr = LlamaCppInterop.llama_model_get_vocab(loadedModel)
        memPtr = LlamaCppInterop.llama_get_memory(createdCtx)
        nVocab = LlamaCppInterop.llama_vocab_n_tokens(vocabPtr)
        isHybridOrRecurrent = LlamaCppInterop.llama_model_is_hybrid(loadedModel) ||
            LlamaCppInterop.llama_model_is_recurrent(loadedModel)

        if nVocab > 0 {
            vocabLogits = [nVocab]float32
        }
    }

    shared {
        public func IsAvailable() bool -> LlamaCppInterop.IsAvailable()

        public func TryCreate(
            modelOrPath string,
            nGpuLayers int32 = -1,
            nCtx uint32 = 8192U,
            nBatch uint32 = 2048U,
            modelsRoot string? = nil
        ) LlamaCppBackend? {
            if !LlamaCppInterop.IsAvailable() {
                return nil
            }
            if OllamaBlobResolver.TryResolveGgufPath(modelOrPath, modelsRoot) == nil {
                return nil
            }
            try {
                return LlamaCppBackend(modelOrPath, nGpuLayers, nCtx, nBatch, modelsRoot)
            } catch (Exception) {
                return nil
            }
        }
    }

    public prop ModelPath string -> modelPath
    public prop ModelName string -> modelName
    public prop VocabSize int32 -> nVocab
    public prop IsHybridOrRecurrent bool -> isHybridOrRecurrent
    public prop NGpuLayers int32 -> gpuLayers

    // True only when layers may be offloaded and a loaded ggml backend exposes a GPU device.
    private func UsesGpu() bool -> gpuLayers != 0 && LlamaCppInterop.HasGpuDevice()

    public prop EngineKind NativeEngineKind -> if UsesGpu() && RuntimeInformation.IsOSPlatform(OSPlatform.OSX) {
        NativeEngineKind.LlamaCppMetal
    } else {
        NativeEngineKind.LlamaCppCpu
    }

    public func Name() string {
        if !UsesGpu() {
            return "llamacpp-cpu"
        }
        if RuntimeInformation.IsOSPlatform(OSPlatform.OSX) {
            return "llamacpp-metal"
        }
        return "llamacpp-gpu"
    }

    public func (ILogitBackend) Name() string -> Name()

    // Tokenizes UTF-8 text into model vocabulary token IDs using llama_tokenize.
    public func Tokenize(text string, addSpecial bool = false, parseSpecial bool = true)[]int32 {
        EnsureNotDisposed()
        if text.Length == 0 && !addSpecial {
            return []int32{}
        }

        let utf8Bytes = Encoding.UTF8.GetBytes(text)
        let byteLen = utf8Bytes.Length
        let allocBytes = if byteLen > 0 {
            byteLen
        } else {
            1
        }
        let textPtr = Marshal.AllocHGlobal(allocBytes)

        try {
            if byteLen > 0 {
                Marshal.Copy(utf8Bytes, 0, textPtr, byteLen)
            } else {
                Marshal.WriteByte(textPtr, 0, uint8(0))
            }

            var maxTokens = byteLen + 16
            var tokensPtr = Marshal.AllocHGlobal(maxTokens * 4)
            try {
                var n = LlamaCppInterop.llama_tokenize(
                    vocabPtr,
                    textPtr,
                    byteLen,
                    tokensPtr,
                    maxTokens,
                    addSpecial,
                    parseSpecial
                )

                if n < 0 && n != Int32.MinValue {
                    maxTokens = -n
                    Marshal.FreeHGlobal(tokensPtr)
                    tokensPtr = Marshal.AllocHGlobal(maxTokens * 4)
                    n = LlamaCppInterop.llama_tokenize(
                        vocabPtr,
                        textPtr,
                        byteLen,
                        tokensPtr,
                        maxTokens,
                        addSpecial,
                        parseSpecial
                    )
                }

                if n <= 0 {
                    return []int32{}
                }

                let result = [n]int32
                Marshal.Copy(tokensPtr, result, 0, n)
                return result
            } finally {
                Marshal.FreeHGlobal(tokensPtr)
            }
        } finally {
            Marshal.FreeHGlobal(textPtr)
        }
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

    public func (ILogitBackend) ScoreBatch(batch PlannedPromptBatch, request DecisionRequest) BatchScoreResult {
        return ScoreBatch(batch, request)
    }

    public func ScoreBatch(batch PlannedPromptBatch, request DecisionRequest) BatchScoreResult {
        lock syncRoot {
            EnsureNotDisposed()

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

            if memPtr != IntPtr.Zero {
                LlamaCppInterop.llama_memory_clear(memPtr, false)
            }

            let prefixTokens = Tokenize(batch.SharedPrefix, true, true)
            let prefixLen = prefixTokens.Length

            let firstSuffixTokens = Tokenize(batch.Branches[0].QuestionSuffix, false, true)
            let needPrefixLogits = firstSuffixTokens.Length == 0

            if prefixLen > 0 {
                DecodeTokens(prefixTokens, 0, 0, needPrefixLogits)
            }

            var prefixStatePtr nint = IntPtr.Zero
            var prefixStateSize nuint = nuint(0)

            try {
                if branchCount > 1 && isHybridOrRecurrent && prefixLen > 0 {
                    let reqSize = LlamaCppInterop.llama_state_seq_get_size_ext(
                        ctxPtr,
                        0,
                        LlamaCppInterop.LLAMA_STATE_SEQ_FLAGS_NONE
                    )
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
                    let branch = batch.Branches[b]
                    let suffixTokens = if b == 0 {
                        firstSuffixTokens
                    } else {
                        Tokenize(branch.QuestionSuffix, false, true)
                    }

                    if b > 0 {
                        if !isHybridOrRecurrent {
                            let rmOk = if memPtr != IntPtr.Zero {
                                LlamaCppInterop.llama_memory_seq_rm(memPtr, 0, prefixLen, -1)
                            } else {
                                false
                            }
                            if !rmOk {
                                if memPtr != IntPtr.Zero {
                                    LlamaCppInterop.llama_memory_clear(memPtr, false)
                                }
                                if prefixLen > 0 {
                                    DecodeTokens(prefixTokens, 0, 0, false)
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
                                    DecodeTokens(prefixTokens, 0, 0, false)
                                }
                            }
                        } else {
                            if memPtr != IntPtr.Zero {
                                LlamaCppInterop.llama_memory_clear(memPtr, false)
                            }
                            if prefixLen > 0 {
                                DecodeTokens(prefixTokens, 0, 0, false)
                            }
                        }
                    }

                    if suffixTokens.Length > 0 {
                        DecodeTokens(suffixTokens, prefixLen, 0, true)
                    }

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
            } finally {
                if prefixStatePtr != IntPtr.Zero {
                    Marshal.FreeHGlobal(prefixStatePtr)
                }
            }
        }
    }

    private func DecodeTokens(tokens[]int32, startPos int32, seqId int32, outputLastLogits bool) {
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
                if status != 0 {
                    throw InvalidOperationException("llama_decode failed with code $status at pos ${startPos + offset}")
                }
            } finally {
                LlamaCppInterop.llama_batch_free(nativeBatch)
            }

            offset = offset + chunkLen
        }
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
        if disposed {
            throw ObjectDisposedException("LlamaCppBackend")
        }
    }

    public func (IDisposable) Dispose() {
        Dispose()
    }

    public func Dispose() {
        lock syncRoot {
            if disposed {
                return
            }
            disposed = true

            if ctxPtr != IntPtr.Zero {
                LlamaCppInterop.llama_free(ctxPtr)
                ctxPtr = IntPtr.Zero
            }
            if modelPtr != IntPtr.Zero {
                LlamaCppInterop.llama_model_free(modelPtr)
                modelPtr = IntPtr.Zero
            }
            vocabPtr = IntPtr.Zero
            memPtr = IntPtr.Zero
        }
    }
}
