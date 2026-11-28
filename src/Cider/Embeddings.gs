package Cider

import System
import System.Security.Cryptography
import System.Text
import System.Threading
import System.Threading.Tasks

// Pooling strategy applied across token hidden states to produce one vector per input text.
// Auto uses the model's native GGUF pooling mode (Mean, Last, or Cls) when declared by the model,
// and falls back to Mean for causal decoder models that declare no pooling mode.
public enum EmbeddingPooling {
    Auto,
    Mean,
    Last,
    Cls
}

// Per-request configuration for embedding extraction.
public class EmbeddingOptions {
    // Pooling strategy (default Auto: model-native pooling if specified, otherwise Mean).
    public var Pooling EmbeddingPooling = EmbeddingPooling.Auto
    // Whether to L2-normalize each returned vector to unit length (default true).
    public var Normalize bool = true
    // When false (default), inputs exceeding the backend's context window throw StateTooLargeException.
    // When true, oversized inputs are truncated to the context window before evaluation.
    public var TruncateToContext bool = false
    // Whether to add model special tokens (e.g. BOS/CLS/SEP) during tokenization (default true).
    public var AddSpecialTokens bool = true
    // Maximum number of independent inputs a backend may evaluate together in one native call (default 1:
    // every input is evaluated alone). Values above 1 opt into isolated multi-sequence evaluation where the
    // backend supports it; other backends and models evaluate inputs one at a time. Must be between 1 and
    // MaxSequencesPerBatchLimit.
    public var MaxSequencesPerBatch int32 = 1

    shared {
        // Upper bound accepted for MaxSequencesPerBatch.
        public const MaxSequencesPerBatchLimit int32 = 64
    }

    public func Clone() EmbeddingOptions {
        let copy = EmbeddingOptions()
        copy.Pooling = Pooling
        copy.Normalize = Normalize
        copy.TruncateToContext = TruncateToContext
        copy.AddSpecialTokens = AddSpecialTokens
        copy.MaxSequencesPerBatch = MaxSequencesPerBatch
        return copy
    }
}

// Token accounting for one embedded input. OriginalTokens is the length of the literal tokenization of the
// complete input string (including any prefix the caller prepended) with the request's special-token
// settings. EffectiveTokens is the number of those tokens actually evaluated, which is smaller only when
// TruncateToContext shortened the input.
public data class EmbeddingRowTokens(OriginalTokens int32, EffectiveTokens int32) {
    public prop Truncated bool -> EffectiveTokens < OriginalTokens
}

// Lightweight vector provenance returned alongside every embedding batch (ADR-0007) so callers
// cannot silently compare vectors across incompatible models, pooling modes, or normalization settings.
public data class EmbeddingProvenance(
    ModelId string,
    ModelHash string,
    Pooling EmbeddingPooling,
    Normalized bool,
    Dimensions int32
)

// Actual allocation and planning snapshot. Nil on backends that do not report it. NativeContextTokens is
// aggregate storage, NOT the per-row context limit. Bind this alongside vector provenance in reader identity.
public data class EmbeddingCapacity(
    RequestedInputTokens int32,
    RequestedTotalTokens int32,
    PerInputTokens int32,
    NativeContextTokens int32,
    NativeBatchTokens int32,
    NativeMicroBatchTokens int32,
    PackedTokenBudget int32,
    SequenceCapacity int32,
    SupportsMultiSequence bool,
    ExpansionStatus string,
    ModelArchitecture string
)

// Result of embedding a batch of texts in input order.
public class EmbeddingBatchResult {
    public var Embeddings[][]float32 = [][]float32{}
    public var Dimensions int32 = 0
    // Total effective (evaluated) tokens across all rows.
    public var PromptTokens int32 = 0
    public var Provenance EmbeddingProvenance = EmbeddingProvenance("", "", EmbeddingPooling.Mean, true, 0)
    // Per-row token accounting in the same order as Embeddings, or nil when the backend does not report it.
    // A nil value means unknown; it never means "not truncated".
    public var RowTokens[]?EmbeddingRowTokens = nil
    // Number of native model evaluations (for example llama_decode or llama_encode calls) that produced
    // this batch, or 0 when the backend does not report it. Rows divided by this value gives the effective
    // rows per native evaluation.
    public var NativeEvaluations int32 = 0
    public var Capacity EmbeddingCapacity? = nil
}

// Vector math and wire-format helpers for embeddings (zero allocations where possible, NativeAOT-safe).
public shared class EmbeddingMath {
    // Computes the L2 (Euclidean) norm of a vector in float64 precision.
    public func L2Norm(vector[]float32) float64 {
        if vector.Length == 0 {
            return 0.0
        }
        var sumSq = 0.0
        for i in 0 ... vector.Length {
            let v = float64(vector[i])
            sumSq = sumSq + (v * v)
        }
        if Double.IsNaN(sumSq) || Double.IsInfinity(sumSq) || sumSq <= 0.0 {
            return 0.0
        }
        return Math.Sqrt(sumSq)
    }

    // Returns a new L2-normalized copy of vector. Zero-norm or non-finite vectors return a zero-filled
    // vector of the same length without producing NaN or Infinity.
    public func L2Normalize(vector[]float32)[]float32 {
        let n = vector.Length
        let result = [n]float32
        if n == 0 {
            return result
        }
        let norm = L2Norm(vector)
        if norm <= 0.0 || Double.IsNaN(norm) || Double.IsInfinity(norm) {
            return result
        }
        let invNorm = 1.0 / norm
        for i in 0 ... n {
            let scaled = float64(vector[i]) * invNorm
            result[i] = if Double.IsFinite(scaled) {
                float32(scaled)
            } else {
                0.0F
            }
        }
        return result
    }

    // L2-normalizes vector in place and returns its original norm. Zero-norm or non-finite vectors
    // are cleared to finite zeros across all components, matching L2Normalize.
    public func L2NormalizeInPlace(vector[]float32) float64 {
        let n = vector.Length
        if n == 0 {
            return 0.0
        }
        let norm = L2Norm(vector)
        if norm <= 0.0 || Double.IsNaN(norm) || Double.IsInfinity(norm) {
            for i in 0 ... n {
                vector[i] = 0.0F
            }
            return 0.0
        }
        let invNorm = 1.0 / norm
        for i in 0 ... n {
            let scaled = float64(vector[i]) * invNorm
            vector[i] = if Double.IsFinite(scaled) {
                float32(scaled)
            } else {
                0.0F
            }
        }
        return norm
    }

    // Computes cosine similarity between two equal-length vectors in float64 precision.
    // Throws ArgumentException when vector lengths differ. Returns 0.0 safely when either vector
    // is empty or has zero norm (never NaN).
    public func CosineSimilarity(a[]float32, b[]float32) float64 {
        if a.Length != b.Length {
            throw ArgumentException(
                "Cannot compute cosine similarity between vectors of different dimensions (${a.Length} vs ${b.Length}).",
                "b"
            )
        }
        let n = a.Length
        if n == 0 {
            return 0.0
        }

        var dot = 0.0
        var normSqA = 0.0
        var normSqB = 0.0
        for i in 0 ... n {
            let va = float64(a[i])
            let vb = float64(b[i])
            dot = dot + (va * vb)
            normSqA = normSqA + (va * va)
            normSqB = normSqB + (vb * vb)
        }

        if normSqA <= 0.0 || normSqB <= 0.0 || !Double.IsFinite(normSqA) || !Double.IsFinite(normSqB) {
            return 0.0
        }
        let denom = Math.Sqrt(normSqA) * Math.Sqrt(normSqB)
        if denom <= 0.0 || !Double.IsFinite(denom) {
            return 0.0
        }
        let raw = dot / denom
        if !Double.IsFinite(raw) {
            return 0.0
        }
        if raw > 1.0 {
            return 1.0
        }
        if raw < -1.0 {
            return -1.0
        }
        return raw
    }

    // Formats an EmbeddingPooling value as its canonical lowercase wire name ("auto", "mean", "last", "cls").
    public func FormatPoolingWireName(pooling EmbeddingPooling) string -> switch pooling {
        case EmbeddingPooling.Auto: "auto"
        case EmbeddingPooling.Mean: "mean"
        case EmbeddingPooling.Last: "last"
        case EmbeddingPooling.Cls: "cls"
        default: "mean"
    }

    // Parses a wire pooling string ("auto", "mean", "last", "cls", case-insensitive).
    public func TryParsePoolingWireName(raw string)(ok bool, pooling EmbeddingPooling) {
        if string.IsNullOrWhiteSpace(raw) {
            return false, EmbeddingPooling.Auto
        }
        let norm = raw.Trim().ToLowerInvariant()
        if norm == "auto" {
            return true, EmbeddingPooling.Auto
        }
        if norm == "mean" {
            return true, EmbeddingPooling.Mean
        }
        if norm == "last" {
            return true, EmbeddingPooling.Last
        }
        if norm == "cls" {
            return true, EmbeddingPooling.Cls
        }
        return false, EmbeddingPooling.Auto
    }

    // Formats raw SHA-256 bytes as lowercase 64-character hexadecimal text.
    public func ToLowerHex(bytes[]uint8) string {
        let hexChars = "0123456789abcdef"
        let chars = [bytes.Length * 2]char
        for i in 0 ... bytes.Length {
            let b = int32(bytes[i])
            chars[i * 2] = hexChars[(b >> 4) & 0xF]
            chars[i * 2 + 1] = hexChars[b & 0xF]
        }
        return String(chars)
    }

    // Computes a lowercase SHA-256 hex digest of UTF-8 text.
    public func Sha256HexUtf8(text string) string {
        let bytes = Encoding.UTF8.GetBytes(text)
        let digest = SHA256.HashData(bytes)
        return ToLowerHex(digest)
    }
}

internal shared class EmbeddingBackendDefaults {
    public func EmbedAsync(
        backend IEmbeddingBackend,
        texts[]string,
        options EmbeddingOptions?,
        cancellationToken CancellationToken
    ) Task[EmbeddingBatchResult] {
        if cancellationToken.IsCancellationRequested {
            return Task.FromCanceled[EmbeddingBatchResult](cancellationToken)
        }
        return Task.Run(() -> backend.Embed(texts, options, cancellationToken))
    }
}

// Low-level stateless text embedding contract implemented by embedding-capable backends
// (such as LlamaCppBackend, LlamaEmbedder, and DeterministicLogitBackend).
public interface IEmbeddingBackend {
    func Embed(
        texts[]string,
        options EmbeddingOptions? = nil,
        cancellationToken CancellationToken = default(CancellationToken)
    ) EmbeddingBatchResult;

    func EmbedAsync(
        texts[]string,
        options EmbeddingOptions? = nil,
        cancellationToken CancellationToken = default(CancellationToken)
    ) Task[EmbeddingBatchResult] {
        return EmbeddingBackendDefaults.EmbedAsync(this, texts, options, cancellationToken)
    }
}
