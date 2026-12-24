package Cider.Native

import System
import System.IO

// Element types llama.cpp accepts for the K and V cache (llama-server's --cache-type-k/-v). The values are
// ggml_type codes.
public enum LlamaCacheType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    IQ4_NL = 20,
    BF16 = 30
}

// When the context uses flash attention (llama_flash_attn_type). Auto lets libllama decide per device when
// it creates the context; a quantized V cache needs it, so Auto then turns it on.
public enum LlamaFlashAttention {
    Auto = -1,
    Disabled = 0,
    Enabled = 1
}

// Context settings for a LlamaSession beyond its size (ADR-0028). The defaults are libllama's: f16 K and V,
// flash attention Auto, and a full-size sliding-window cache.
//
// SwaFull: on a model with sliding-window attention, true gives the SWA layers a cache of n_ctx cells, so a
// sequence can be truncated back to any position. False gives them a window-sized cache (llama-server's
// default), which is much smaller at long contexts. Cells that leave the window are then reused, so a
// truncation is refused once the window it needs is gone (TruncateTo returns false), SupportsTruncation is
// false, and TokenGenerator rolls back with partial state copies instead, which hold the window. It has no
// effect on models without sliding-window attention.
//
// Speculative decoding (ADR-0029): MaxDraftTokens > 0 prepares the session to verify drafts of up to that many
// tokens. On a hybrid or recurrent model, the context then keeps that many recurrent-state snapshots
// (n_rs_seq), so a rejected draft can be rolled back. MtpDraft also loads the model's MTP (NextN) head and
// creates its draft context, so LlamaSession.MtpDraftSource can propose the drafts (llama.cpp's draft-mtp).
public class LlamaContextOptions {
    public var CacheTypeK LlamaCacheType = LlamaCacheType.F16
    public var CacheTypeV LlamaCacheType = LlamaCacheType.F16
    public var FlashAttention LlamaFlashAttention = LlamaFlashAttention.Auto
    public var SwaFull bool = true
    public var MaxDraftTokens int32 = 0
    public var MtpDraft bool = false
    // Separate DFlash2 draft GGUF; never resolved through Ollama or the working directory.
    public var DFlashModelPath string? = nil
    // Sparse attention K/V only. The directory must already exist and is never created by Cider.
    public var KvOffloadDirectory string? = nil

    public func Clone() LlamaContextOptions {
        let copy = LlamaContextOptions()
        copy.CacheTypeK = CacheTypeK
        copy.CacheTypeV = CacheTypeV
        copy.FlashAttention = FlashAttention
        copy.SwaFull = SwaFull
        copy.MaxDraftTokens = MaxDraftTokens
        copy.MtpDraft = MtpDraft
        copy.DFlashModelPath = DFlashModelPath
        copy.KvOffloadDirectory = KvOffloadDirectory
        return copy
    }

    // Check incompatible combinations and path requirements before loading the target weights.
    public func Validate() {
        LlamaContextOptions.CheckType(CacheTypeK, "CacheTypeK")
        LlamaContextOptions.CheckType(CacheTypeV, "CacheTypeV")
        if FlashAttention != LlamaFlashAttention.Auto &&
            FlashAttention != LlamaFlashAttention.Enabled &&
            FlashAttention != LlamaFlashAttention.Disabled {
            throw ArgumentException("Unknown FlashAttention value $FlashAttention.", "FlashAttention")
        }
        if MaxDraftTokens < 0 || MaxDraftTokens > LlamaContextOptions.MaxDraftLimit {
            throw ArgumentOutOfRangeException(
                "MaxDraftTokens",
                MaxDraftTokens,
                "MaxDraftTokens must be in [0, ${LlamaContextOptions.MaxDraftLimit}]"
            )
        }
        if MtpDraft && MaxDraftTokens == 0 {
            throw ArgumentException("MtpDraft needs MaxDraftTokens > 0.", "MtpDraft")
        }
        if let path = DFlashModelPath {
            if MtpDraft || MaxDraftTokens == 0 {
                throw ArgumentException("DFlash2 requires MaxDraftTokens > 0 and MtpDraft = false.", "DFlashModelPath")
            }
            if !Path.IsPathFullyQualified(path) || path.Contains(char(0)) {
                throw ArgumentException("DFlashModelPath must be an absolute GGUF path.", "DFlashModelPath")
            }
            if !File.Exists(path) {
                throw FileNotFoundException("DFlash2 draft model not found.", path)
            }
        }
        if let dir = KvOffloadDirectory {
            if !Path.IsPathFullyQualified(dir) || dir.Contains(char(0)) {
                throw ArgumentException("KvOffloadDirectory must be an absolute directory.", "KvOffloadDirectory")
            }
            if !OperatingSystem.IsLinux() && !OperatingSystem.IsMacOS() {
                throw PlatformNotSupportedException("Sparse KV offloading requires Linux or macOS.")
            }
            if !Directory.Exists(dir) {
                throw DirectoryNotFoundException("KV offload directory does not exist: $dir")
            }
        }
        if LlamaContextOptions.IsQuantized(CacheTypeV) && FlashAttention == LlamaFlashAttention.Disabled {
            throw ArgumentException(
                "A quantized V cache (${LlamaContextOptions.TypeName(CacheTypeV)}) requires flash attention; set FlashAttention to Enabled or Auto, or use an f16, bf16 or f32 V cache.",
                "CacheTypeV"
            )
        }
    }

    // Copies the options into context parameters.
    internal func ApplyTo(p LlamaContextParams) LlamaContextParams {
        var result = p
        result.type_k = int32(CacheTypeK)
        result.type_v = int32(CacheTypeV)
        result.flash_attn_type = int32(FlashAttention)
        result.swa_full = if SwaFull {
            uint8(1)
        } else {
            uint8(0)
        }
        result.n_rs_seq = uint32(MaxDraftTokens)
        return result
    }

    shared {
        // Longest draft a session can be prepared for.
        public let MaxDraftLimit int32 = 16

        // MTP drafting with drafts of up to maxDraftTokens (llama-server's --spec-type draft-mtp
        // --spec-draft-n-max N).
        public func Mtp(maxDraftTokens int32 = 4) LlamaContextOptions {
            let o = LlamaContextOptions()
            o.MaxDraftTokens = maxDraftTokens
            o.MtpDraft = true
            return o
        }

        // K and V of the same type, flash attention on (llama-server's --cache-type-k/-v T --flash-attn on).
        public func Quantized(type LlamaCacheType) LlamaContextOptions {
            let o = LlamaContextOptions()
            o.CacheTypeK = type
            o.CacheTypeV = type
            o.FlashAttention = LlamaFlashAttention.Enabled
            return o
        }

        public func IsQuantized(type LlamaCacheType) bool ->
        type != LlamaCacheType.F32 && type != LlamaCacheType.F16 && type != LlamaCacheType.BF16

        public func TypeName(type LlamaCacheType) string -> switch type {
            case LlamaCacheType.F32: "f32"
            case LlamaCacheType.F16: "f16"
            case LlamaCacheType.BF16: "bf16"
            case LlamaCacheType.Q4_0: "q4_0"
            case LlamaCacheType.Q4_1: "q4_1"
            case LlamaCacheType.Q5_0: "q5_0"
            case LlamaCacheType.Q5_1: "q5_1"
            case LlamaCacheType.Q8_0: "q8_0"
            case LlamaCacheType.IQ4_NL: "iq4_nl"
            default: "ggml type ${int32(type)}"
        }

        public func FlashAttentionName(mode LlamaFlashAttention) string -> switch mode {
            case LlamaFlashAttention.Enabled: "on"
            case LlamaFlashAttention.Disabled: "off"
            default: "auto"
        }

        private func CheckType(type LlamaCacheType, name string) {
            let known = type == LlamaCacheType.F32 ||
                type == LlamaCacheType.F16 ||
                type == LlamaCacheType.BF16 ||
                type == LlamaCacheType.Q4_0 ||
                type == LlamaCacheType.Q4_1 ||
                type == LlamaCacheType.Q5_0 ||
                type == LlamaCacheType.Q5_1 ||
                type == LlamaCacheType.Q8_0 ||
                type == LlamaCacheType.IQ4_NL
            if !known {
                throw ArgumentException("Unsupported KV cache type ${int32(type)}.", name)
            }
        }

        // A short description of context parameters, for diagnostics.
        internal func Describe(p LlamaContextParams) string {
            let k = LlamaContextOptions.TypeName(LlamaContextOptions.ToCacheType(p.type_k))
            let v = LlamaContextOptions.TypeName(LlamaContextOptions.ToCacheType(p.type_v))
            let fa = LlamaContextOptions.FlashAttentionName(LlamaContextOptions.ToFlashAttention(p.flash_attn_type))
            let swa = if p.swa_full != uint8(0) {
                "full"
            } else {
                "window-sized"
            }
            let drafts = if p.n_rs_seq > 0U {
                ", ${p.n_rs_seq} recurrent snapshots for drafts"
            } else {
                ""
            }
            let kind = if p.ctx_type == LlamaCppInterop.LLAMA_CONTEXT_TYPE_MTP {
                ", MTP draft context"
            } else {
                ""
            }
            let offload = if p.kv_offload_dir != IntPtr.Zero {
                ", sparse KV offload requested"
            } else {
                ""
            }
            return "n_ctx ${p.n_ctx}, n_batch ${p.n_batch}, K $k, V $v, flash attention $fa, SWA cache $swa$drafts$kind$offload"
        }

        internal func ToCacheType(code int32) LlamaCacheType -> LlamaCacheType(code)

        internal func ToFlashAttention(code int32) LlamaFlashAttention -> switch code {
            case 0: LlamaFlashAttention.Disabled
            case 1: LlamaFlashAttention.Enabled
            default: LlamaFlashAttention.Auto
        }
    }
}

// The context settings a LlamaSession runs with, as created (LlamaSession.ContextSettings).
public class LlamaContextSettings {
    public let ContextSize int32
    public let BatchSize int32
    public prop KvOffloadDirectory string? {
        get;
        init;
    }
    public let CacheTypeK LlamaCacheType
    public let CacheTypeV LlamaCacheType
    // As requested.
    public let FlashAttention LlamaFlashAttention
    // Enabled or Disabled when known before the context runs: Disabled and Enabled stay as requested, Auto
    // becomes Enabled for a quantized V cache, and any request becomes Disabled on a model libllama runs
    // without flash attention (Grok). Auto otherwise: libllama then decides per device when it creates the
    // context and logs the result ("Flash Attention enabled" or "... set to disabled").
    public let FlashAttentionResolved LlamaFlashAttention
    // As requested; only models with sliding-window attention have an SWA cache.
    public let SwaFull bool
    // True when the model has sliding-window attention and its SWA cache is window-sized.
    public let WindowSizedSwaCache bool

    public init(
        contextSize int32,
        batchSize int32,
        cacheTypeK LlamaCacheType,
        cacheTypeV LlamaCacheType,
        flashAttention LlamaFlashAttention,
        swaFull bool,
        hasSlidingWindow bool,
        modelForcesFlashAttentionOff bool = false
    ) {
        ContextSize = contextSize
        BatchSize = batchSize
        CacheTypeK = cacheTypeK
        CacheTypeV = cacheTypeV
        FlashAttention = flashAttention
        FlashAttentionResolved = if modelForcesFlashAttentionOff {
            LlamaFlashAttention.Disabled
        } else if flashAttention == LlamaFlashAttention.Auto && LlamaContextOptions.IsQuantized(cacheTypeV) {
            LlamaFlashAttention.Enabled
        } else {
            flashAttention
        }
        SwaFull = swaFull
        WindowSizedSwaCache = hasSlidingWindow && !swaFull
    }

    shared {
        // libllama turns flash attention off for Grok, whatever was asked (llama_init_from_model).
        internal func ModelForcesFlashAttentionOff(architecture string?) bool -> architecture == "grok"
    }

    public func Describe() string {
        let fa = if FlashAttention == LlamaFlashAttention.Auto &&
            FlashAttentionResolved == LlamaFlashAttention.Enabled {
            "on (auto, required by the quantized V cache)"
        } else if FlashAttention != LlamaFlashAttention.Disabled &&
            FlashAttentionResolved == LlamaFlashAttention.Disabled {
            "off (not supported by the model)"
        } else {
            LlamaContextOptions.FlashAttentionName(FlashAttention)
        }
        let swa = if WindowSizedSwaCache {
            ", SWA cache window-sized"
        } else {
            ""
        }
        let kv = if KvOffloadDirectory != nil {
            ", sparse KV file-backed"
        } else {
            ""
        }
        return "n_ctx $ContextSize, n_batch $BatchSize, K ${LlamaContextOptions.TypeName(CacheTypeK)}, V ${LlamaContextOptions.TypeName(CacheTypeV)}, flash attention $fa$swa$kv"
    }

    public override func ToString() string -> Describe()
}
