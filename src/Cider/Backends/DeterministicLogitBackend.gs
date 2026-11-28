package Cider

import System
import System.Collections.Generic
import System.Security.Cryptography
import System.Text
import System.Threading
import System.Threading.Tasks

// Programmable in-memory ILogitBackend, IEmbeddingBackend, and IModelIdentityProvider for deterministic
// unit testing, calibration fitting, permutation-invariance testing, token budgeting tests, and
// low-label-mass fault injection.
public class DeterministicLogitBackend : ILogitBackend,
ITokenCountingBackend,
IEmbeddingBackend,
IModelIdentityProvider {
    public var ModelVersion string = "cider-deterministic-1.0"
    public var DefaultLabelMass float64 = 0.99
    public var PositionBiasFirstSlot float64 = 0.0
    public var SlotPositionBiases[]float64 = []float64{}
    public var SimulatedSharedPrefixTokens int32 = 64
    public var SimulatedSuffixTokens int32 = 16
    // Configurable embedding vector dimensionality for deterministic embedding tests (must be > 0).
    public var EmbeddingDimensions int32 = 64
    // Optional explicit 64-character lowercase SHA-256 hex model hash override for identity and calibration tests.
    public var ModelHash string? = nil
    // Optional explicit SHA-256 hex model hash override for deterministic embedding provenance tests.
    public var EmbeddingModelHash string? = nil
    // Optional per-(questionId, state) logit provider invoked before fixed SetQuestionLogits entries.
    public var LogitProvider((string, StateValue) -> map[string, float64]?)? = nil
    // Configurable context window in tokens (0 = unbounded by default).
    private var contextWindowTokens int32 = 0
    // Optional custom token counter (text, addSpecial, parseSpecial) -> token count for deterministic tests.
    public var TokenCounter((string, bool, bool) -> int32)? = nil

    private let semanticLogits map[string, map[string, float64]] = map[string, map[string, float64]]{}
    private let questionLabelMass map[string, float64] = map[string, float64]{}
    public var LastPlannedBatch PlannedPromptBatch? = nil

    public prop ModelIdentifier string -> ModelVersion

    public func GetModelHash(cancellationToken CancellationToken = default(CancellationToken)) string {
        cancellationToken.ThrowIfCancellationRequested()
        if let explicitHash = ModelHash && explicitHash.Length > 0 {
            return explicitHash
        }
        if let embHash = EmbeddingModelHash && embHash.Length > 0 {
            return embHash
        }
        return EmbeddingMath.Sha256HexUtf8(ModelVersion)
    }

    public func GetModelHashAsync(cancellationToken CancellationToken = default(CancellationToken)) Task[string] {
        if cancellationToken.IsCancellationRequested {
            return Task.FromCanceled[string](cancellationToken)
        }
        return Task.FromResult[string](GetModelHash(cancellationToken))
    }

    public prop ContextWindowTokens int32 {
        get -> contextWindowTokens
        set -> contextWindowTokens = if value > 0 {
            value
        } else {
            0
        }
    }

    public func Name() string -> "deterministic"

    public func CountTokens(text string, addSpecial bool = false, parseSpecial bool = true) int32 {
        if let custom = TokenCounter {
            return Math.Max(0, custom(text, addSpecial, parseSpecial))
        }
        return DeterministicLogitBackend.DefaultCountTokens(text, parseSpecial)
    }

    shared {
        private let specialTokenMarkers[]string = []string{
            "<|im_start|>",
            "<|im_end|>",
            "<|endoftext|>",
            "<think>",
            "</think>",
            "<|begin_of_text|>",
            "<|end_of_text|>",
            "<|start_header_id|>",
            "<|end_header_id|>",
            "<|eot_id|>",
            "<|eom_id|>",
            "<bos>",
            "<eos>",
            "<start_of_turn>",
            "<end_of_turn>",
            "<|system|>",
            "<|user|>",
            "<|assistant|>",
            "<|end|>",
            "[INST]",
            "[/INST]",
            "<s>",
            "</s>"
        }

        // Deterministic, allocation-free, surrogate-pair-aware token estimator:
        // counts recognized special markers as 1 token and splits other text into chunks of up to 4 Unicode scalars.
        public func DefaultCountTokens(text string, parseSpecial bool = true) int32 {
            if text.Length == 0 {
                return 0
            }
            var tokens = 0
            var i = 0
            let len = text.Length
            while i < len {
                if parseSpecial && (text[i] == '<' || text[i] == '[') {
                    var matchedLen = 0
                    for m in specialTokenMarkers {
                        if i + m.Length <= len && text.AsSpan(i, m.Length).SequenceEqual(m.AsSpan()) {
                            matchedLen = m.Length
                            break
                        }
                    }
                    if matchedLen > 0 {
                        tokens = tokens + 1
                        i = i + matchedLen
                        continue
                    }
                }

                // Consume up to 4 Unicode scalar values per token, splitting on whitespace runs or punctuation.
                let ch = text[i]
                if char.IsWhiteSpace(ch) {
                    tokens = tokens + 1
                    i = i + 1
                    var wsScalars = 1
                    while i < len && wsScalars < 4 && char.IsWhiteSpace(text[i]) {
                        i = i + 1
                        wsScalars = wsScalars + 1
                    }
                } else if char.IsLetterOrDigit(ch) {
                    tokens = tokens + 1
                    var scalars = 0
                    while i < len && scalars < 4 && char.IsLetterOrDigit(text[i]) {
                        if i + 1 < len && char.IsHighSurrogate(text[i]) && char.IsLowSurrogate(text[i + 1]) {
                            i = i + 2
                        } else {
                            i = i + 1
                        }
                        scalars = scalars + 1
                    }
                } else {
                    tokens = tokens + 1
                    if i + 1 < len && char.IsHighSurrogate(ch) && char.IsLowSurrogate(text[i + 1]) {
                        i = i + 2
                    } else {
                        i = i + 1
                    }
                }
            }
            return tokens
        }

        // Truncates text to the longest prefix containing at most maxTokens tokens under DefaultCountTokens.
        internal func TruncateToDefaultTokenLimit(text string, maxTokens int32, parseSpecial bool = false) string {
            if maxTokens <= 0 || text.Length == 0 {
                return ""
            }
            var tokens = 0
            var i = 0
            let len = text.Length
            while i < len && tokens < maxTokens {
                if parseSpecial && (text[i] == '<' || text[i] == '[') {
                    var matchedLen = 0
                    for m in specialTokenMarkers {
                        if i + m.Length <= len && text.AsSpan(i, m.Length).SequenceEqual(m.AsSpan()) {
                            matchedLen = m.Length
                            break
                        }
                    }
                    if matchedLen > 0 {
                        tokens = tokens + 1
                        i = i + matchedLen
                        continue
                    }
                }

                let ch = text[i]
                if char.IsWhiteSpace(ch) {
                    tokens = tokens + 1
                    i = i + 1
                    var wsScalars = 1
                    while i < len && wsScalars < 4 && char.IsWhiteSpace(text[i]) {
                        i = i + 1
                        wsScalars = wsScalars + 1
                    }
                } else if char.IsLetterOrDigit(ch) {
                    tokens = tokens + 1
                    var scalars = 0
                    while i < len && scalars < 4 && char.IsLetterOrDigit(text[i]) {
                        if i + 1 < len && char.IsHighSurrogate(text[i]) && char.IsLowSurrogate(text[i + 1]) {
                            i = i + 2
                        } else {
                            i = i + 1
                        }
                        scalars = scalars + 1
                    }
                } else {
                    tokens = tokens + 1
                    if i + 1 < len && char.IsHighSurrogate(ch) && char.IsLowSurrogate(text[i + 1]) {
                        i = i + 2
                    } else {
                        i = i + 1
                    }
                }
            }
            return text[.. i]
        }

        // Deterministic lexical feature-hashing embedding used for CI-safe unit and server tests.
        // Produces stable dimensions, responds to token overlap for cosine-similarity sanity checks,
        // and distinguishes Mean / Last / Cls pooling modes deterministically.
        internal func ComputeDeterministicEmbedding(text string, dimensions int32, pooling EmbeddingPooling)[]float32 {
            let accum = [dimensions]float64
            let poolingTag = EmbeddingMath.FormatPoolingWireName(pooling)
            let parts = text.ToLowerInvariant().Split(
                []char{
                    ' ',
                    '\t',
                    '\r',
                    '\n',
                    ',',
                    '.',
                    '!',
                    '?',
                    ';',
                    ':',
                    '"',
                    '\'',
                    '(',
                    ')',
                    '[',
                    ']',
                    '{',
                    '}',
                    '/',
                    '-'
                },
                StringSplitOptions.RemoveEmptyEntries
            )

            if parts.Length == 0 {
                let hash = SHA256.HashData(Encoding.UTF8.GetBytes("empty:$poolingTag"))
                let vec = [dimensions]float32
                for d in 0 ... dimensions {
                    let b = hash[d % hash.Length]
                    vec[d] = (float32(b) / 127.5F) - 1.0F
                }
                return vec
            }

            let startIdx = if pooling == EmbeddingPooling.Last {
                parts.Length - 1
            } else {
                0
            }
            let endIdx = if pooling == EmbeddingPooling.Cls {
                1
            } else {
                parts.Length
            }

            var termCount = 0
            for idx in startIdx ... endIdx {
                let token = parts[idx]
                let hash = SHA256.HashData(Encoding.UTF8.GetBytes("$poolingTag:$token"))
                // Sparse signed feature hashing (hashing trick): each token projects onto 2 deterministic
                // coordinates so texts sharing words reliably achieve higher cosine similarity than disjoint texts.
                let probes = Math.Min(2, dimensions)
                var firstCoord = -1
                for p in 0 ... probes {
                    let b0 = int32(hash[(p * 4) % hash.Length])
                    let b1 = int32(hash[(p * 4 + 1) % hash.Length])
                    var coord = ((b0 << 8) | b1) % dimensions
                    if p > 0 && coord == firstCoord && dimensions > 1 {
                        coord = (coord + 1) % dimensions
                    }
                    if p == 0 {
                        firstCoord = coord
                    }
                    let sign = if (hash[(p * 4 + 2) % hash.Length] & uint8(1)) == uint8(0) {
                        1.0
                    } else {
                        -1.0
                    }
                    accum[coord] = accum[coord] + sign
                }
                termCount = termCount + 1
            }

            let scale = if termCount > 0 {
                1.0 / float64(termCount)
            } else {
                1.0
            }
            let vec = [dimensions]float32
            for d in 0 ... dimensions {
                vec[d] = float32(accum[d] * scale)
            }
            return vec
        }
    }

    public func SetQuestionLogits(questionId string, logitsBySemanticKey map[string, float64]) {
        semanticLogits[questionId] = logitsBySemanticKey
    }

    public func SetQuestionLabelMass(questionId string, labelMass float64) {
        questionLabelMass[questionId] = labelMass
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
        if contextWindowTokens > 0 && batch.Branches.Length > 0 {
            let prefixTok = CountTokens(batch.SharedPrefix, batch.AddSpecialPrefixTokens, true)
            var maxTotal = prefixTok
            for i in 0 ... batch.Branches.Length {
                let total = prefixTok + CountTokens(batch.Branches[i].QuestionSuffix, false, true)
                if total > maxTotal {
                    maxTotal = total
                }
            }
            if maxTotal > contextWindowTokens {
                throw StateTooLargeException(contextWindowTokens, maxTotal)
            }
        }
        LastPlannedBatch = batch
        let branchCount = batch.Branches.Length
        let results = [branchCount]BranchLogitResult

        var totalInput = 0
        var totalCached = 0

        for bIdx in 0 ... branchCount {
            cancellationToken.ThrowIfCancellationRequested()
            let branch = batch.Branches[bIdx]
            let labelCount = branch.Labels.Length
            let logits = [labelCount]float64

            var configuredMap map[string, float64]? = nil
            if let provider = LogitProvider {
                configuredMap = provider(branch.QuestionId, request.State)
            }
            if configuredMap == nil && semanticLogits.TryGetValue(branch.QuestionId, out let foundMap) {
                configuredMap = foundMap
            }

            for i in 0 ... labelCount {
                let binding = branch.Labels[i]
                var baseLogit = 0.0
                if let m = configuredMap {
                    if m.TryGetValue(binding.SemanticKey, out let v) {
                        baseLogit = v
                    }
                } else {
                    // Default decreasing logits by original position if not explicitly configured
                    baseLogit = float64(labelCount - i)
                }

                // Optional position bias on the first presented option slot ("A" / "0") or per-slot bias vector
                if i == 0 && PositionBiasFirstSlot != 0.0 {
                    baseLogit = baseLogit + PositionBiasFirstSlot
                }
                if i < SlotPositionBiases.Length {
                    baseLogit = baseLogit + SlotPositionBiases[i]
                }

                logits[i] = baseLogit
            }

            var mass = DefaultLabelMass
            if questionLabelMass.TryGetValue(branch.QuestionId, out let customMass) {
                mass = customMass
            }

            let inTokens = SimulatedSharedPrefixTokens + SimulatedSuffixTokens
            let cached = if bIdx == 0 {
                0
            } else {
                SimulatedSharedPrefixTokens
            }
            totalInput = totalInput + inTokens
            totalCached = totalCached + cached

            let res = BranchLogitResult()
            res.QuestionId = branch.QuestionId
            res.PermutationIndex = branch.PermutationIndex
            res.LabelLogits = logits
            res.ObservedLabelMass = mass
            res.InputTokens = inTokens
            res.CachedTokens = cached
            results[bIdx] = res
        }

        let batchRes = BatchScoreResult()
        batchRes.ModelVersion = ModelVersion
        batchRes.BranchResults = results
        batchRes.TotalInputTokens = totalInput
        batchRes.TotalCachedTokens = totalCached
        return batchRes
    }

    public func ScoreBatchAsync(
        batch PlannedPromptBatch,
        request DecisionRequest,
        cancellationToken CancellationToken = default(CancellationToken)
    ) Task[BatchScoreResult] {
        if cancellationToken.IsCancellationRequested {
            return Task.FromCanceled[BatchScoreResult](cancellationToken)
        }
        return Task.FromResult[BatchScoreResult](ScoreBatch(batch, request, cancellationToken))
    }

    public func Embed(
        texts[]string,
        options EmbeddingOptions? = nil,
        cancellationToken CancellationToken = default(CancellationToken)
    ) EmbeddingBatchResult {
        cancellationToken.ThrowIfCancellationRequested()
        let opts = options ?? EmbeddingOptions()
        let dims = if EmbeddingDimensions > 0 {
            EmbeddingDimensions
        } else {
            throw ArgumentOutOfRangeException(
                "EmbeddingDimensions",
                EmbeddingDimensions,
                "EmbeddingDimensions must be > 0"
            )
        }
        let resolvedPooling = if opts.Pooling == EmbeddingPooling.Auto {
            EmbeddingPooling.Mean
        } else {
            opts.Pooling
        }
        if opts.MaxSequencesPerBatch < 1 || opts.MaxSequencesPerBatch > EmbeddingOptions.MaxSequencesPerBatchLimit {
            throw ArgumentOutOfRangeException(
                "options",
                opts.MaxSequencesPerBatch,
                "MaxSequencesPerBatch must be between 1 and ${EmbeddingOptions.MaxSequencesPerBatchLimit}."
            )
        }
        let modelHash = GetModelHash(cancellationToken)

        let count = texts.Length
        let embeddings = [count][]float32
        let rowTokens = [count]EmbeddingRowTokens
        var totalPromptTokens = 0

        for i in 0 ... count {
            cancellationToken.ThrowIfCancellationRequested()
            let text = texts[i] ?? ""
            var effectiveText = text
            let originalCount = CountTokens(text, opts.AddSpecialTokens, false)
            var tokenCount = originalCount
            if contextWindowTokens > 0 && tokenCount > contextWindowTokens {
                if !opts.TruncateToContext {
                    throw StateTooLargeException(
                        contextWindowTokens,
                        tokenCount,
                        tokenCount,
                        contextWindowTokens,
                        "Embedding input at index $i requires $tokenCount tokens, exceeding context window of $contextWindowTokens tokens"
                    )
                }
                effectiveText = TruncateTextToTokenLimit(text, contextWindowTokens, opts.AddSpecialTokens, false)
                tokenCount = CountTokens(effectiveText, opts.AddSpecialTokens, false)
                if tokenCount > contextWindowTokens {
                    tokenCount = contextWindowTokens
                }
            }
            totalPromptTokens = totalPromptTokens + tokenCount
            rowTokens[i] = EmbeddingRowTokens(originalCount, tokenCount)
            let vec = DeterministicLogitBackend.ComputeDeterministicEmbedding(effectiveText, dims, resolvedPooling)
            if opts.Normalize {
                EmbeddingMath.L2NormalizeInPlace(vec)
            }
            embeddings[i] = vec
        }

        let res = EmbeddingBatchResult()
        res.Embeddings = embeddings
        res.Dimensions = dims
        res.PromptTokens = totalPromptTokens
        res.Provenance = EmbeddingProvenance(ModelVersion, modelHash, resolvedPooling, opts.Normalize, dims)
        res.RowTokens = rowTokens
        return res
    }

    private func TruncateTextToTokenLimit(text string, maxTokens int32, addSpecial bool, parseSpecial bool) string {
        if maxTokens <= 0 || text.Length == 0 {
            return ""
        }
        if TokenCounter == nil {
            return DeterministicLogitBackend.TruncateToDefaultTokenLimit(text, maxTokens, parseSpecial)
        }
        var lo = 0
        var hi = text.Length
        while lo < hi {
            var mid = lo + ((hi - lo + 1) / 2)
            if mid > 0 && mid < text.Length && char.IsLowSurrogate(text[mid]) && char.IsHighSurrogate(text[mid - 1]) {
                mid = mid - 1
            }
            if mid <= lo {
                break
            }
            if CountTokens(text[.. mid], addSpecial, parseSpecial) <= maxTokens {
                lo = mid
            } else {
                hi = mid - 1
            }
        }
        return text[.. lo]
    }

    public func EmbedAsync(
        texts[]string,
        options EmbeddingOptions? = nil,
        cancellationToken CancellationToken = default(CancellationToken)
    ) Task[EmbeddingBatchResult] {
        if cancellationToken.IsCancellationRequested {
            return Task.FromCanceled[EmbeddingBatchResult](cancellationToken)
        }
        return Task.FromResult[EmbeddingBatchResult](Embed(texts, options, cancellationToken))
    }
}
