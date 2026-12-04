package Cider.Native

import Cider
import System
import System.Collections.Generic
import System.Threading
import System.Threading.Tasks

// Compact in-memory representation of a single dense Transformer block for pure-managed forward pass.
public class ManagedTransformerLayer {
    public var AttnNorm[]float32 = []float32{}
    public var AttnQ[]uint8 = []uint8{}
    public var AttnQType GgmlType = GgmlType.F32
    public var AttnK[]uint8 = []uint8{}
    public var AttnKType GgmlType = GgmlType.F32
    public var AttnV[]uint8 = []uint8{}
    public var AttnVType GgmlType = GgmlType.F32
    public var AttnOutput[]uint8 = []uint8{}
    public var AttnOutputType GgmlType = GgmlType.F32
    public var FfnNorm[]float32 = []float32{}
    public var FfnGate[]uint8 = []uint8{}
    public var FfnGateType GgmlType = GgmlType.F32
    public var FfnUp[]uint8 = []uint8{}
    public var FfnUpType GgmlType = GgmlType.F32
    public var FfnDown[]uint8 = []uint8{}
    public var FfnDownType GgmlType = GgmlType.F32
    public var FfnDim int32 = 0

    // Qwen3 attention geometry: Q/K/V projections emit HeadCount (resp. KvHeadCount) heads
    // of HeadDim elements each, and rotary position embeddings use RopeTheta.
    public var QDim int32 = 0
    public var KDim int32 = 0
    public var VDim int32 = 0
    public var HeadCount int32 = 1
    public var KvHeadCount int32 = 1
    public var HeadDim int32 = 0
    public var RopeTheta float64 = 10000.0

    // Optional per-head Q/K RMSNorm weights (length HeadDim), applied before RoPE.
    public var QNorm([]float32)? = nil
    public var KNorm([]float32)? = nil
}

// Pure managed G# ILogitBackend that loads GGUF v3 weights directly and scores PlannedPromptBatch
// branches via GgufTokenizer, transformer/embedding projection, and SelectiveLmHead K-row dot products.
public class Qwen3ManagedBackend : ILogitBackend,
ITokenCountingBackend,
IPromptLayoutProvider,
ILabelTokenValidatingBackend,
IDisposable {
    private var ggufFile GgufFile
    private var ownsGgufFile bool = false
    private var tokenizer GgufTokenizer
    private var embdDim int32 = 0
    private var vocabSize int32 = 0
    private var contextWindowTokens int32 = 0
    private var rmsEpsilon float32 = 1e-6F

    private var tokenEmbdBytes[]uint8 = []uint8{}
    private var tokenEmbdType GgmlType = GgmlType.F32
    private var outputNormWeight[]float32 = []float32{}
    private var outputWeightBytes[]uint8 = []uint8{}
    private var outputWeightType GgmlType = GgmlType.F32
    private var layers[]ManagedTransformerLayer = []ManagedTransformerLayer{}
    private var totalLayerCount int32 = 0

    public var ModelVersion string = "qwen3-managed"
    public var VocabSampleStride int32 = 64
    public var UseLastTokenOnly bool = false
    public var AllowEmbeddingFastPath bool = false
    private var isDisposed bool = false

    shared {
        public func FromBytes(
            ggufBytes[]uint8,
            vocabSampleStride int32 = 64,
            allowEmbeddingFastPath bool = false
        ) Qwen3ManagedBackend {
            let gguf = GgufFile.FromBytes(ggufBytes)
            return Qwen3ManagedBackend(gguf, true, vocabSampleStride, allowEmbeddingFastPath)
        }

        public func FromFile(
            modelOrPath string,
            vocabSampleStride int32 = 64,
            allowEmbeddingFastPath bool = false,
            explicitConfiguration bool = false,
            logger ICiderLogger? = nil
        ) Qwen3ManagedBackend {
            let resolved = if explicitConfiguration {
                OllamaBlobResolver.ResolveExplicitGgufPath(modelOrPath)
            } else {
                OllamaBlobResolver.TryResolveGgufPath(modelOrPath) ?? modelOrPath
            }
            let gguf = GgufFile.FromFile(resolved, false)
            CiderLogger.SafeLog(
                logger,
                CiderLogLevel.Info,
                "Cider.Native.Qwen3ManagedBackend",
                "Loaded managed GGUF model '$resolved'"
            )
            return Qwen3ManagedBackend(gguf, true, vocabSampleStride, allowEmbeddingFastPath)
        }

        public func FromModelOrPath(
            modelOrPath string,
            allowEmbeddingFastPath bool = false,
            vocabSampleStride int32 = 64,
            explicitConfiguration bool = false,
            logger ICiderLogger? = nil
        ) Qwen3ManagedBackend {
            return FromFile(modelOrPath, vocabSampleStride, allowEmbeddingFastPath, explicitConfiguration, logger)
        }

        public func FromGguf(
            gguf GgufFile,
            ownsGguf bool = false,
            vocabSampleStride int32 = 64,
            allowEmbeddingFastPath bool = false
        ) Qwen3ManagedBackend {
            return Qwen3ManagedBackend(gguf, ownsGguf, vocabSampleStride, allowEmbeddingFastPath)
        }
    }

    public init(ggufBytes[]uint8, allowEmbeddingFastPath bool = false) {
        let parsed = GgufFile.FromBytes(ggufBytes)
        ggufFile = parsed
        tokenizer = GgufTokenizer(parsed)
        InitializeFromGguf(parsed, true, 64, allowEmbeddingFastPath)
    }

    public init(
        modelOrPath string,
        allowEmbeddingFastPath bool = false,
        explicitConfiguration bool = false,
        logger ICiderLogger? = nil
    ) {
        let resolved = if explicitConfiguration {
            OllamaBlobResolver.ResolveExplicitGgufPath(modelOrPath)
        } else {
            OllamaBlobResolver.TryResolveGgufPath(modelOrPath) ?? modelOrPath
        }
        let parsed = GgufFile.FromFile(resolved, false)
        ggufFile = parsed
        tokenizer = GgufTokenizer(parsed)
        InitializeFromGguf(parsed, true, 64, allowEmbeddingFastPath)
        CiderLogger.SafeLog(
            logger,
            CiderLogLevel.Info,
            "Cider.Native.Qwen3ManagedBackend",
            "Loaded managed GGUF model '$resolved'"
        )
    }

    public init(
        gguf GgufFile,
        ownsGguf bool = false,
        vocabSampleStride int32 = 64,
        allowEmbeddingFastPath bool = false
    ) {
        ggufFile = gguf
        tokenizer = GgufTokenizer(gguf)
        InitializeFromGguf(gguf, ownsGguf, vocabSampleStride, allowEmbeddingFastPath)
    }

    private func InitializeFromGguf(
        gguf GgufFile,
        ownsGguf bool,
        vocabSampleStride int32,
        allowEmbeddingFastPath bool
    ) {
        ggufFile = gguf
        ownsGgufFile = ownsGguf
        VocabSampleStride = vocabSampleStride
        tokenizer = GgufTokenizer(gguf)

        let arch = gguf.GetArchitecture()
        let detectedEmbd = gguf.GetEmbeddingLength()
        if detectedEmbd <= 0 {
            throw InvalidOperationException("Unable to determine embedding dimension from GGUF metadata or tensors")
        }
        embdDim = detectedEmbd

        let detectedVocab = gguf.GetVocabSize()
        vocabSize = if detectedVocab > 0 {
            detectedVocab
        } else {
            tokenizer.VocabSize
        }

        let detectedCtx = gguf.GetInt64("$arch.context_length", gguf.GetInt64("qwen3.context_length", 0L))
        contextWindowTokens = if detectedCtx > 0L {
            int32(Math.Min(detectedCtx, int64(Int32.MaxValue)))
        } else {
            0
        }

        let eps = gguf.GetFloat64(
            "$arch.attention.layer_norm_rms_epsilon",
            gguf.GetFloat64("qwen3.attention.layer_norm_rms_epsilon", 1e-6)
        )
        rmsEpsilon = if eps > 0.0 {
            float32(eps)
        } else {
            1e-6F
        }

        // Resolve output_norm.weight (or fallback to blk.0.attn_norm.weight or unit vector)
        if let normInfo = gguf.TryGetTensor("output_norm.weight") {
            let rawNorm = gguf.ReadTensorBytes("output_norm.weight")
            outputNormWeight = SelectiveLmHead.DequantizeRowToArray(rawNorm, 0L, embdDim, normInfo.Type)
        } else if let blkNormInfo = gguf.TryGetTensor("blk.0.attn_norm.weight") {
            let rawNorm = gguf.ReadTensorBytes("blk.0.attn_norm.weight")
            outputNormWeight = SelectiveLmHead.DequantizeRowToArray(rawNorm, 0L, embdDim, blkNormInfo.Type)
        } else {
            let unitNorm = [embdDim]float32
            for i in 0 ... embdDim {
                unitNorm[i] = 1.0F
            }
            outputNormWeight = unitNorm
        }

        // Resolve output.weight (falling back to tied token_embd.weight)
        if let outInfo = gguf.TryGetTensor("output.weight") {
            outputWeightBytes = gguf.ReadTensorBytes("output.weight")
            outputWeightType = outInfo.Type
        } else if let tiedInfo = gguf.TryGetTensor("token_embd.weight") {
            outputWeightBytes = gguf.ReadTensorBytes("token_embd.weight")
            outputWeightType = tiedInfo.Type
        } else {
            throw InvalidOperationException("GGUF file contains neither 'output.weight' nor tied 'token_embd.weight'")
        }

        // Resolve token_embd.weight (falling back to output.weight)
        if let embdInfo = gguf.TryGetTensor("token_embd.weight") {
            if gguf.HasTensor("output.weight") {
                tokenEmbdBytes = gguf.ReadTensorBytes("token_embd.weight")
                tokenEmbdType = embdInfo.Type
            } else {
                tokenEmbdBytes = outputWeightBytes
                tokenEmbdType = outputWeightType
            }
        } else {
            tokenEmbdBytes = outputWeightBytes
            tokenEmbdType = outputWeightType
        }

        totalLayerCount = DetectTotalLayerCount(gguf)
        layers = LoadCompactLayers(gguf, embdDim, totalLayerCount)
        if totalLayerCount > 8 || embdDim > 512 {
            AllowEmbeddingFastPath = allowEmbeddingFastPath
        } else if totalLayerCount == 0 {
            AllowEmbeddingFastPath = true
        } else {
            AllowEmbeddingFastPath = allowEmbeddingFastPath
        }

        let modelName = gguf.GetString("general.name", "")
        if modelName.Length > 0 {
            ModelVersion = modelName
        }
    }

    public prop Gguf GgufFile -> ggufFile
    public prop Tokenizer GgufTokenizer -> tokenizer
    public prop EmbeddingDimension int32 -> embdDim

    // Number of transformer layers actually loaded for the managed forward pass.
    public prop LoadedLayerCount int32 -> layers.Length
    public prop VocabSize int32 -> vocabSize
    public prop ContextWindowTokens int32 {
        get -> contextWindowTokens
        set -> contextWindowTokens = if value > 0 {
            value
        } else {
            0
        }
    }
    public prop OutputWeightType GgmlType -> outputWeightType
    public prop LayerCount int32 -> layers.Length
    public prop DetectedPromptLayout PromptLayout? -> ggufFile.DetectPromptLayout()

    public func ValidateLabelTokens(batch PlannedPromptBatch) {
        for bIdx in 0 ... batch.Branches.Length {
            let _ = tokenizer.ValidateBranchLabels(batch.Branches[bIdx], batch.LayoutName, ModelVersion)
        }
    }

    public func Name() string -> "qwen3-managed"

    public func (ILogitBackend) Name() string -> "qwen3-managed"

    public func CountTokens(text string, addSpecial bool = false, parseSpecial bool = true) int32 {
        if text.Length == 0 {
            return 0
        }
        return tokenizer.Encode(text, parseSpecial).Length
    }

    // Scores all branches in a PlannedPromptBatch using shared-prefix tokenization and SelectiveLmHead.
    public func ScoreBatch(batch PlannedPromptBatch, request DecisionRequest) BatchScoreResult {
        return ScoreBatch(batch, request, CancellationToken.None)
    }

    public func ScoreBatch(
        batch PlannedPromptBatch,
        request DecisionRequest,
        cancellationToken CancellationToken
    ) BatchScoreResult {
        cancellationToken.ThrowIfCancellationRequested()
        if layers.Length == 0 && !AllowEmbeddingFastPath {
            throw InvalidOperationException(
                "Qwen3ManagedBackend embedding fast path is disabled for multi-layer or large-dimension GGUF models (layerCount=$totalLayerCount, embdDim=$embdDim). Pass allowEmbeddingFastPath: true or use LlamaCppBackend."
            )
        }

        let branchCount = batch.Branches.Length
        let results = [branchCount]BranchLogitResult
        if branchCount == 0 {
            let emptyRes = BatchScoreResult()
            emptyRes.ModelVersion = ModelVersion
            emptyRes.BranchResults = results
            return emptyRes
        }

        let sharedPrefixTokens = if batch.SharedPrefix.Length > 0 {
            tokenizer.Encode(batch.SharedPrefix, true)
        } else {
            []int32{}
        }
        let sharedCount = sharedPrefixTokens.Length
        cancellationToken.ThrowIfCancellationRequested()

        var cachedPrefixEmbeddingSum[]?float32 = nil
        if layers.Length == 0 && AllowEmbeddingFastPath && !UseLastTokenOnly && sharedCount > 0 {
            cachedPrefixEmbeddingSum = SumTokenEmbeddings(sharedPrefixTokens, cancellationToken)
        }

        var totalInputTokens = 0
        var totalCachedTokens = 0

        for bIdx in 0 ... branchCount {
            cancellationToken.ThrowIfCancellationRequested()
            let branch = batch.Branches[bIdx]
            var suffixTokens[]int32 = []int32{}
            var branchTokenCount = 0

            var normHidden[]float32 = []float32{}
            if let prefixSum = cachedPrefixEmbeddingSum &&
                branch.SharedPrefix == batch.SharedPrefix &&
                branch
                .QuestionSuffix
                .Length > 0 {
                suffixTokens = tokenizer.Encode(branch.QuestionSuffix, true)
                branchTokenCount = sharedCount + suffixTokens.Length
                if contextWindowTokens > 0 && branchTokenCount > contextWindowTokens {
                    throw StateTooLargeException(contextWindowTokens, branchTokenCount)
                }
                let suffixSum = SumTokenEmbeddings(suffixTokens, cancellationToken)
                let combined = [embdDim]float32
                for d in 0 ... embdDim {
                    combined[d] = prefixSum[d] + suffixSum[d]
                }
                normHidden = SelectiveLmHead.RmsNorm(combined, outputNormWeight, rmsEpsilon)
            } else {
                let fullTokens = if branch.QuestionSuffix.Length > 0 && branch.SharedPrefix == batch.SharedPrefix {
                    suffixTokens = tokenizer.Encode(branch.QuestionSuffix, true)
                    ConcatTokens(sharedPrefixTokens, suffixTokens)
                } else {
                    let promptText = if branch.FullPrompt.Length > 0 {
                        branch.FullPrompt
                    } else {
                        branch.SharedPrefix + branch.QuestionSuffix
                    }
                    tokenizer.Encode(promptText, true)
                }
                branchTokenCount = fullTokens.Length
                if contextWindowTokens > 0 && branchTokenCount > contextWindowTokens {
                    throw StateTooLargeException(contextWindowTokens, branchTokenCount)
                }
                normHidden = ComputeNormalizedHiddenState(fullTokens, cancellationToken)
            }

            cancellationToken.ThrowIfCancellationRequested()

            let candidateIds = tokenizer.ValidateBranchLabels(branch, batch.LayoutName, ModelVersion, cancellationToken)

            let labelLogits = SelectiveLmHead.ComputeCandidateLogits(
                outputWeightBytes,
                embdDim,
                outputWeightType,
                normHidden,
                candidateIds
            )

            let fullVocabLse = SelectiveLmHead.EstimateFullVocabLogSumExp(
                outputWeightBytes,
                vocabSize,
                embdDim,
                outputWeightType,
                normHidden,
                candidateIds,
                labelLogits,
                VocabSampleStride
            )

            let observedMass = DecisionMath.ComputeLabelMass(labelLogits, fullVocabLse)
            let cachedForBranch = if bIdx == 0 {
                0
            } else {
                sharedCount
            }

            totalInputTokens = totalInputTokens + branchTokenCount
            totalCachedTokens = totalCachedTokens + cachedForBranch

            let brRes = BranchLogitResult()
            brRes.QuestionId = branch.QuestionId
            brRes.PermutationIndex = branch.PermutationIndex
            brRes.LabelLogits = labelLogits
            brRes.ObservedLabelMass = observedMass
            brRes.InputTokens = branchTokenCount
            brRes.CachedTokens = cachedForBranch
            results[bIdx] = brRes
        }

        let batchResult = BatchScoreResult()
        batchResult.ModelVersion = if batch.Model.Length > 0 && ModelVersion == "qwen3-managed" {
            batch.Model
        } else {
            ModelVersion
        }
        batchResult.BranchResults = results
        batchResult.TotalInputTokens = totalInputTokens
        batchResult.TotalCachedTokens = totalCachedTokens
        return batchResult
    }

    public async func ScoreBatchAsync(
        batch PlannedPromptBatch,
        request DecisionRequest,
        cancellationToken CancellationToken = default(CancellationToken)
    ) BatchScoreResult {
        cancellationToken.ThrowIfCancellationRequested()
        return await Task.Run(() -> ScoreBatch(batch, request, cancellationToken)).ConfigureAwait(false)
    }

    // Computes the final RMSNorm hidden state vector of length embdDim for a token ID sequence.
    public func ComputeNormalizedHiddenState(tokenIds[]int32)[]float32 {
        return ComputeNormalizedHiddenState(tokenIds, CancellationToken.None)
    }

    public func ComputeNormalizedHiddenState(tokenIds[]int32, cancellationToken CancellationToken)[]float32 {
        cancellationToken.ThrowIfCancellationRequested()
        if layers.Length == 0 && !AllowEmbeddingFastPath {
            throw InvalidOperationException(
                "Qwen3ManagedBackend embedding fast path is disabled for multi-layer or large-dimension GGUF models (layerCount=$totalLayerCount, embdDim=$embdDim). Pass allowEmbeddingFastPath: true or use LlamaCppBackend."
            )
        }

        if tokenIds.Length == 0 {
            let zero = [embdDim]float32
            return SelectiveLmHead.RmsNorm(zero, outputNormWeight, rmsEpsilon)
        }

        if layers.Length > 0 {
            let finalState = RunTransformerLayers(tokenIds, cancellationToken)
            return SelectiveLmHead.RmsNorm(finalState, outputNormWeight, rmsEpsilon)
        }

        if UseLastTokenOnly {
            let lastId = ClampTokenId(tokenIds[tokenIds.Length - 1])
            let rowOff = SelectiveLmHead.GetRowOffset(lastId, embdDim, tokenEmbdType)
            let lastEmbd = SelectiveLmHead.DequantizeRowToArray(tokenEmbdBytes, rowOff, embdDim, tokenEmbdType)
            return SelectiveLmHead.RmsNorm(lastEmbd, outputNormWeight, rmsEpsilon)
        }

        let pooled = SumTokenEmbeddings(tokenIds, cancellationToken)
        return SelectiveLmHead.RmsNorm(pooled, outputNormWeight, rmsEpsilon)
    }

    public func Dispose() {
        if !isDisposed {
            isDisposed = true
            if ownsGgufFile {
                ggufFile.Dispose()
            }
        }
    }

    private func SumTokenEmbeddings(tokenIds[]int32, cancellationToken CancellationToken)[]float32 {
        let sum = [embdDim]float32
        let temp = [embdDim]float32
        let stride = SelectiveLmHead.GetRowByteStride(embdDim, tokenEmbdType)

        for i in 0 ... tokenIds.Length {
            cancellationToken.ThrowIfCancellationRequested()
            let tid = ClampTokenId(tokenIds[i])
            let rowOff = int64(tid) * stride
            if rowOff + stride <= int64(tokenEmbdBytes.Length) {
                SelectiveLmHead.DequantizeRow(tokenEmbdBytes, rowOff, embdDim, tokenEmbdType, temp)
                for d in 0 ... embdDim {
                    sum[d] = sum[d] + temp[d]
                }
            }
        }
        return sum
    }

    private func RunTransformerLayers(tokenIds[]int32, cancellationToken CancellationToken)[]float32 {
        let seqLen = tokenIds.Length
        let states = [seqLen][]float32
        let stride = SelectiveLmHead.GetRowByteStride(embdDim, tokenEmbdType)

        for t in 0 ... seqLen {
            cancellationToken.ThrowIfCancellationRequested()
            let tid = ClampTokenId(tokenIds[t])
            let rowOff = int64(tid) * stride
            states[t] = SelectiveLmHead.DequantizeRowToArray(tokenEmbdBytes, rowOff, embdDim, tokenEmbdType)
        }

        let qVectors = [seqLen][]float32
        let kVectors = [seqLen][]float32
        let vVectors = [seqLen][]float32

        for l in 0 ... layers.Length {
            cancellationToken.ThrowIfCancellationRequested()
            let layer = layers[l]

            // Inverse rotary frequencies for RoPE: 1 / theta^(2i / headDim), i in [0, headDim/2).
            let ropeHalfDim = layer.HeadDim / 2
            let invFrequencies = [ropeHalfDim]float64
            for i in 0 ... ropeHalfDim {
                invFrequencies[i] = 1.0 / Math.Pow(layer.RopeTheta, float64(2 * i) / float64(layer.HeadDim))
            }

            for t in 0 ... seqLen {
                cancellationToken.ThrowIfCancellationRequested()
                let normed = SelectiveLmHead.RmsNorm(states[t], layer.AttnNorm, rmsEpsilon)
                qVectors[t] = MatVecMul(layer.AttnQ, layer.AttnQType, layer.QDim, embdDim, normed)
                kVectors[t] = MatVecMul(layer.AttnK, layer.AttnKType, layer.KDim, embdDim, normed)
                vVectors[t] = MatVecMul(layer.AttnV, layer.AttnVType, layer.VDim, embdDim, normed)
            }

            // Per-head Q/K RMSNorm (when present) followed by rotary position embeddings,
            // computed once per position so every causal step sees the rotated keys.
            let qRotated = [seqLen][]float32
            let kRotated = [seqLen][]float32
            for t in 0 ... seqLen {
                qRotated[t] = PrepareQKHeads(qVectors[t], layer.QNorm, t, layer.HeadCount, layer, invFrequencies)
                kRotated[t] = PrepareQKHeads(kVectors[t], layer.KNorm, t, layer.KvHeadCount, layer, invFrequencies)
            }

            let nextStates = [seqLen][]float32
            let invSqrtHeadDim = float32(1.0 / Math.Sqrt(float64(layer.HeadDim)))
            for t in 0 ... seqLen {
                cancellationToken.ThrowIfCancellationRequested()

                let attnWeighted = [layer.QDim]float32
                for h in 0 ... layer.HeadCount {
                    // Grouped-query attention: map each query head onto its shared KV head.
                    let kvHead = if layer.KvHeadCount == layer.HeadCount {
                        h
                    } else {
                        h * layer.KvHeadCount / layer.HeadCount
                    }
                    let qBase = h * layer.HeadDim
                    let kvBase = kvHead * layer.HeadDim

                    let scores = [t + 1]float64
                    for s in 0 ... t + 1 {
                        var dot = 0.0F
                        for i in 0 ... layer.HeadDim {
                            dot = dot + qRotated[t][qBase + i] * kRotated[s][kvBase + i]
                        }
                        scores[s] = float64(dot * invSqrtHeadDim)
                    }

                    let attnWeights = DecisionMath.Softmax(scores, 1.0)
                    for s in 0 ... t + 1 {
                        let w = float32(attnWeights[s])
                        for i in 0 ... layer.HeadDim {
                            attnWeighted[qBase + i] = attnWeighted[qBase + i] + w * vVectors[s][kvBase + i]
                        }
                    }
                }

                let attnProj = MatVecMul(layer.AttnOutput, layer.AttnOutputType, embdDim, layer.QDim, attnWeighted)
                let postAttn = [embdDim]float32
                for d in 0 ... embdDim {
                    postAttn[d] = states[t][d] + attnProj[d]
                }

                if layer.FfnDim > 0 && layer.FfnGate.Length > 0 && layer.FfnUp.Length > 0 && layer.FfnDown.Length > 0 {
                    let ffnNormed = SelectiveLmHead.RmsNorm(postAttn, layer.FfnNorm, rmsEpsilon)
                    let gate = MatVecMul(layer.FfnGate, layer.FfnGateType, layer.FfnDim, embdDim, ffnNormed)
                    let up = MatVecMul(layer.FfnUp, layer.FfnUpType, layer.FfnDim, embdDim, ffnNormed)
                    let hiddenFfn = [layer.FfnDim]float32
                    for f in 0 ... layer.FfnDim {
                        let g = gate[f]
                        let silu = g / (1.0F + float32(Math.Exp(float64(-g))))
                        hiddenFfn[f] = silu * up[f]
                    }
                    let ffnOut = MatVecMul(layer.FfnDown, layer.FfnDownType, embdDim, layer.FfnDim, hiddenFfn)
                    for d in 0 ... embdDim {
                        postAttn[d] = postAttn[d] + ffnOut[d]
                    }
                }

                nextStates[t] = postAttn
            }

            for t in 0 ... seqLen {
                states[t] = nextStates[t]
            }
        }

        return states[seqLen - 1]
    }

    // Applies optional per-head Q/K RMSNorm and rotary position embeddings to a Q or K projection,
    // producing one vector of headCount * HeadDim elements with each head independently rotated.
    private func PrepareQKHeads(
        projection[]float32,
        norm([]float32)?,
        position int32,
        headCount int32,
        layer ManagedTransformerLayer,
        invFrequencies[]float64
    )[]float32 {
        let output = [projection.Length]float32
        let headDim = layer.HeadDim
        let rotate = headDim >= 2 && invFrequencies.Length == headDim / 2

        for h in 0 ... headCount {
            let base = h * headDim
            var head = [headDim]float32
            for i in 0 ... headDim {
                head[i] = projection[base + i]
            }

            if let w = norm {
                head = SelectiveLmHead.RmsNorm(head, w, rmsEpsilon)
            }

            if rotate {
                let half = headDim / 2
                for i in 0 ... half {
                    let angle = float64(position) * invFrequencies[i]
                    let cosv = Math.Cos(angle)
                    let sinv = Math.Sin(angle)
                    let x1 = float64(head[i])
                    let x2 = float64(head[i + half])
                    head[i] = float32(x1 * cosv - x2 * sinv)
                    head[i + half] = float32(x2 * cosv + x1 * sinv)
                }
            }

            for i in 0 ... headDim {
                output[base + i] = head[i]
            }
        }
        return output
    }

    private func MatVecMul(
        weightBytes[]uint8,
        weightType GgmlType,
        outDim int32,
        inDim int32,
        input[]float32
    )[]float32 {
        let output = [outDim]float32
        let rowStride = SelectiveLmHead.GetRowByteStride(inDim, weightType)
        for r in 0 ... outDim {
            let rowOff = int64(r) * rowStride
            output[r] = SelectiveLmHead.DotRow(weightBytes, rowOff, inDim, weightType, input)
        }
        return output
    }

    private func DetectTotalLayerCount(gguf GgufFile) int32 {
        let arch = gguf.GetArchitecture()
        let keys = []string{
            "$arch.block_count",
            "qwen3.block_count",
            "qwen35.block_count",
            "qwen2.block_count",
            "llama.block_count"
        }
        for i in 0 ... keys.Length {
            if gguf.IntMetadata.TryGetValue(keys[i], out let count) && count > 0L {
                return int32(count)
            }
        }

        var maxLayer = -1
        for tensorName, _ in gguf.Tensors {
            if tensorName.StartsWith("blk.", StringComparison.Ordinal) {
                let dotIdx = tensorName.IndexOf('.', 4)
                if dotIdx > 4 {
                    let numPart = tensorName[4 .. dotIdx]
                    if Int32.TryParse(numPart, out let blkIdx) && blkIdx > maxLayer {
                        maxLayer = blkIdx
                    }
                }
            }
        }
        return if maxLayer >= 0 {
            maxLayer + 1
        } else {
            0
        }
    }

    private func LoadCompactLayers(gguf GgufFile, d int32, layerCount int32)[]ManagedTransformerLayer {
        if d > 512 || layerCount > 8 {
            return []ManagedTransformerLayer{}
        }

        let arch = gguf.GetArchitecture()
        let headCountMeta = gguf.GetInt64("$arch.attention.head_count", gguf.GetInt64("qwen3.attention.head_count", 1L))
        let kvHeadCountMeta = gguf.GetInt64(
            "$arch.attention.head_count_kv",
            gguf.GetInt64("qwen3.attention.head_count_kv", headCountMeta)
        )
        let defaultRopeBase = if arch.StartsWith("qwen", StringComparison.OrdinalIgnoreCase) {
            1000000.0
        } else {
            10000.0
        }
        let rawRopeTheta = ResolveRopeFreqBase(gguf, arch, defaultRopeBase)
        let ropeTheta = if rawRopeTheta > 0.0 && !Double.IsNaN(rawRopeTheta) && !Double.IsInfinity(rawRopeTheta) {
            rawRopeTheta
        } else {
            defaultRopeBase
        }
        if headCountMeta < 1L || headCountMeta > int64(Int32.MaxValue) {
            throw InvalidOperationException("Invalid GGUF attention.head_count metadata: $headCountMeta")
        }
        if kvHeadCountMeta < 1L || kvHeadCountMeta > int64(Int32.MaxValue) {
            throw InvalidOperationException("Invalid GGUF attention.head_count_kv metadata: $kvHeadCountMeta")
        }
        let metaHeadCount = int32(headCountMeta)
        let metaKvHeadCount = int32(kvHeadCountMeta)

        let list = List[ManagedTransformerLayer]()
        var idx = 0
        while idx < 8 {
            let prefix = "blk.$idx"
            if !gguf.HasTensor("$prefix.attn_q.weight") || !gguf.HasTensor("$prefix.attn_k.weight") || !gguf.HasTensor(
                "$prefix.attn_v.weight"
            ) ||
                !gguf.HasTensor("$prefix.attn_output.weight") {
                break
            }

            let layer = ManagedTransformerLayer()
            if let anInfo = gguf.TryGetTensor("$prefix.attn_norm.weight") {
                Validate1DTensorLength(anInfo, d, "$prefix.attn_norm.weight")
                let raw = gguf.ReadTensorBytes("$prefix.attn_norm.weight")
                layer.AttnNorm = SelectiveLmHead.DequantizeRowToArray(raw, 0L, d, anInfo.Type)
            } else {
                let unit = [d]float32
                for i in 0 ... d {
                    unit[i] = 1.0F
                }
                layer.AttnNorm = unit
            }

            let qInfo = gguf.Tensors["$prefix.attn_q.weight"]
            layer.AttnQ = gguf.ReadTensorBytes("$prefix.attn_q.weight")
            layer.AttnQType = qInfo.Type

            let kInfo = gguf.Tensors["$prefix.attn_k.weight"]
            layer.AttnK = gguf.ReadTensorBytes("$prefix.attn_k.weight")
            layer.AttnKType = kInfo.Type

            let vInfo = gguf.Tensors["$prefix.attn_v.weight"]
            layer.AttnV = gguf.ReadTensorBytes("$prefix.attn_v.weight")
            layer.AttnVType = vInfo.Type

            let oInfo = gguf.Tensors["$prefix.attn_output.weight"]
            layer.AttnOutput = gguf.ReadTensorBytes("$prefix.attn_output.weight")
            layer.AttnOutputType = oInfo.Type

            // GGUF 2D weight tensors use ggml layout [ne0, ne1] = [inDim, outDim]:
            // attn_q/k/v have shape [embdDim, projDim] and attn_output has shape [qDim, embdDim].
            let (qIn, qDim) = Read2DTensorShape(qInfo, "$prefix.attn_q.weight")
            let (kIn, kDim) = Read2DTensorShape(kInfo, "$prefix.attn_k.weight")
            let (vIn, vDim) = Read2DTensorShape(vInfo, "$prefix.attn_v.weight")
            let (oIn, oOut) = Read2DTensorShape(oInfo, "$prefix.attn_output.weight")

            if qIn != d || kIn != d || vIn != d || oIn != qDim || oOut != d {
                throw InvalidOperationException(
                    "Tensor '$prefix.attn_*.weight' shapes (q=[$qIn,$qDim], k=[$kIn,$kDim], v=[$vIn,$vDim], o=[$oIn,$oOut]) are inconsistent with embedding dimension $d"
                )
            }

            if qDim % metaHeadCount != 0 {
                throw InvalidOperationException(
                    "Tensor '$prefix.attn_q.weight' output dimension $qDim is not divisible by attention.head_count=$metaHeadCount"
                )
            }
            let headDim = qDim / metaHeadCount
            if metaHeadCount % metaKvHeadCount != 0 || kDim != headDim * metaKvHeadCount || vDim != kDim {
                throw InvalidOperationException(
                    "Tensor '$prefix.attn_*.weight' shapes (q=$qDim, k=$kDim, v=$vDim) are inconsistent with attention head metadata (head_count=$metaHeadCount, head_count_kv=$metaKvHeadCount)"
                )
            }

            layer.QDim = qDim
            layer.KDim = kDim
            layer.VDim = vDim
            layer.HeadCount = metaHeadCount
            layer.KvHeadCount = metaKvHeadCount
            layer.HeadDim = headDim
            layer.RopeTheta = ropeTheta

            if gguf.HasTensor("$prefix.attn_q_norm.weight") {
                if let qnInfo = gguf.TryGetTensor("$prefix.attn_q_norm.weight") {
                    Validate1DTensorLength(qnInfo, headDim, "$prefix.attn_q_norm.weight")
                    let raw = gguf.ReadTensorBytes("$prefix.attn_q_norm.weight")
                    layer.QNorm = SelectiveLmHead.DequantizeRowToArray(raw, 0L, headDim, qnInfo.Type)
                }
            }
            if gguf.HasTensor("$prefix.attn_k_norm.weight") {
                if let knInfo = gguf.TryGetTensor("$prefix.attn_k_norm.weight") {
                    Validate1DTensorLength(knInfo, headDim, "$prefix.attn_k_norm.weight")
                    let raw = gguf.ReadTensorBytes("$prefix.attn_k_norm.weight")
                    layer.KNorm = SelectiveLmHead.DequantizeRowToArray(raw, 0L, headDim, knInfo.Type)
                }
            }

            if gguf.HasTensor("$prefix.ffn_gate.weight") && gguf.HasTensor("$prefix.ffn_up.weight") && gguf.HasTensor(
                "$prefix.ffn_down.weight"
            ) {
                if let fnInfo = gguf.TryGetTensor("$prefix.ffn_norm.weight") {
                    let raw = gguf.ReadTensorBytes("$prefix.ffn_norm.weight")
                    layer.FfnNorm = SelectiveLmHead.DequantizeRowToArray(raw, 0L, d, fnInfo.Type)
                } else {
                    let unit = [d]float32
                    for i in 0 ... d {
                        unit[i] = 1.0F
                    }
                    layer.FfnNorm = unit
                }

                let gInfo = gguf.Tensors["$prefix.ffn_gate.weight"]
                layer.FfnGate = gguf.ReadTensorBytes("$prefix.ffn_gate.weight")
                layer.FfnGateType = gInfo.Type
                layer.FfnDim = if gInfo.Dimensions.Length >= 2 {
                    int32(gInfo.Dimensions[1])
                } else {
                    d
                }

                let uInfo = gguf.Tensors["$prefix.ffn_up.weight"]
                layer.FfnUp = gguf.ReadTensorBytes("$prefix.ffn_up.weight")
                layer.FfnUpType = uInfo.Type

                let dInfo = gguf.Tensors["$prefix.ffn_down.weight"]
                layer.FfnDown = gguf.ReadTensorBytes("$prefix.ffn_down.weight")
                layer.FfnDownType = dInfo.Type
            }

            list.Add(layer)
            idx = idx + 1
        }

        let arr = [list.Count]ManagedTransformerLayer
        for i in 0 ... list.Count {
            arr[i] = list[i]
        }
        return arr
    }

    private func ResolveRopeFreqBase(gguf GgufFile, arch string, defaultBase float64) float64 {
        let keys = []string{
            "$arch.rope.freq_base",
            "qwen3.rope.freq_base",
            "$arch.rope.theta",
            "qwen3.rope.theta"
        }
        for i in 0 ... keys.Length {
            if gguf.FloatMetadata.TryGetValue(keys[i], out let fVal) {
                return fVal
            }
            if gguf.IntMetadata.TryGetValue(keys[i], out let iVal) {
                return float64(iVal)
            }
        }
        return defaultBase
    }

    private func Read2DTensorShape(info GgufTensorInfo, name string)(inDim int32, outDim int32) {
        if info.Dimensions.Length < 2 {
            throw InvalidOperationException("Tensor '$name' must be 2D ([inDim, outDim])")
        }
        let d0 = info.Dimensions[0]
        let d1 = info.Dimensions[1]
        if d0 == 0UL || d0 > uint64(Int32.MaxValue) || d1 == 0UL || d1 > uint64(Int32.MaxValue) {
            throw InvalidOperationException("Tensor '$name' has out-of-range dimensions [$d0, $d1]")
        }
        return int32(d0), int32(d1)
    }

    private func Validate1DTensorLength(info GgufTensorInfo, expected int32, name string) {
        if info.Dimensions.Length < 1 || info.Dimensions[0] != uint64(expected) {
            throw InvalidOperationException(
                "Tensor '$name' length does not match expected dimension $expected"
            )
        }
    }

    private func ClampTokenId(tokenId int32) int32 {
        if vocabSize <= 0 {
            return 0
        }
        if tokenId < 0 {
            return 0
        }
        if tokenId >= vocabSize {
            return vocabSize - 1
        }
        return tokenId
    }

    private func ConcatTokens(prefix[]int32, suffix[]int32)[]int32 {
        let total = prefix.Length + suffix.Length
        let combined = [total]int32
        for i in 0 ... prefix.Length {
            combined[i] = prefix[i]
        }
        for i in 0 ... suffix.Length {
            combined[prefix.Length + i] = suffix[i]
        }
        return combined
    }
}
