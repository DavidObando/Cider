package Cider.Bench

import Cider
import Cider.Native
import System
import System.Collections.Generic
import System.IO

// Parsed CLI configuration for the reproducible evidence benchmark harness.
public class EvidenceCliOptions {
    public var Suite string = ""
    public var GgufPath string? = nil
    public var BackendMode string = "llamacpp"
    public var LlamaBackend string = "auto"
    public var LlamaDevice string? = nil
    public var GpuLayers int32 = -1
    public var GpuLayersSpecified bool = false
    public var Threads int32 = 0
    public var ThreadsBatch int32 = 0
    public var ContextPoolSize int32 = 1
    public var LayoutName string? = nil
    public var StateLengths[]int32 = []int32{128, 512, 1024, 2048}
    public var Iterations int32 = 7
    public var GenTokens int32 = 256
    public var PrefillTokens int32 = 0
    public var Workload string = "story"
    public var DraftMax int32 = 4
    public var RequireMtp bool = false
    public var DFlashModelPath string? = nil
    public var KvOffloadDirectory string? = nil
    public var MarkdownOutputPath string? = nil
    public var JsonOutputPath string? = nil
    public var ShowHelp bool = false

    public prop IsEvidenceMode bool -> Suite.Length > 0

    public prop RunPerf bool -> Suite == "evidence" || Suite == "all" || Suite == "perf" || Suite == "qwen4"
    public prop RunQuality bool -> Suite == "evidence" || Suite == "all" || Suite == "quality"
    public prop RunInjection bool -> Suite == "evidence" || Suite == "all" || Suite == "injection"
    public prop RunLegacyMicro bool -> Suite == "all"

    public func ValidateQwen4() {
        if Workload != "story" && Workload != "code" {
            throw ArgumentException("--workload must be story or code")
        }
        if BackendMode != "llamacpp" || !Path.IsPathFullyQualified(GgufPath ?? "") {
            throw ArgumentException("--suite qwen4 requires --gguf <absolute path> and the llamacpp backend")
        }
        if let path = DFlashModelPath && !Path.IsPathFullyQualified(path) {
            throw ArgumentException("--dflash-model requires an absolute GGUF path")
        }
        if let dir = KvOffloadDirectory && !Path.IsPathFullyQualified(dir) {
            throw ArgumentException("--kv-offload-dir requires an absolute directory")
        }
        if GenTokens < 3 || GenTokens > 65536 || PrefillTokens < 0 || PrefillTokens > 1048576 {
            throw ArgumentException("Expected --gen-tokens 3..65536 and --prefill-tokens 0..1048576")
        }
        if DraftMax < 1 || DraftMax > LlamaContextOptions.MaxDraftLimit {
            throw ArgumentException("Expected --draft-max 1..${LlamaContextOptions.MaxDraftLimit}")
        }
        for count in StateLengths {
            if count > 1048576 {
                throw ArgumentException("--state-lengths must not exceed 1048576 tokens")
            }
        }
    }
}

// Machine, runtime, model, and execution provenance captured alongside every evidence report.
public data class EvidenceProvenance(
    TimestampUtc string,
    OsDescription string,
    OsArchitecture string,
    CpuModel string,
    LogicalCores int32,
    DotNetVersion string,
    CiderVersion string,
    GitCommit string,
    Suite string,
    BackendName string,
    PlacementDescription string,
    ModelDisplayName string,
    ModelFileName string,
    ModelSizeMb float64,
    ModelSha256Prefix string,
    ModelArchitecture string,
    ModelQuantization string,
    DetectedLayout string,
    ConfiguredLayout string,
    ContextWindowTokens int32,
    ContextPoolSize int32,
    Threads int32,
    ThreadsBatch int32,
    Iterations int32,
    ReproductionCommand string
)

// Model load latency and process resident memory delta.
public data class LoadMemoryMetrics(
    LoadTimeMs float64,
    RssBeforeMb float64,
    RssAfterLoadMb float64,
    RssDeltaMb float64,
    RssAfterWarmupMb float64,
    ManagedAllocBytesPerWarmDecision int64
)

// Latency distribution summary in milliseconds.
public data class LatencySummaryMs(
    Count int32,
    MinMs float64,
    P50Ms float64,
    P95Ms float64,
    MaxMs float64,
    MeanMs float64
)

// Latency vs state token length row comparing fresh prefill against warm StateFirstV1 follow-up.
public data class StateLengthLatencyRow(
    TargetStateTokens int32,
    ActualStateTokens int32,
    FreshInputTokens int32,
    Fresh LatencySummaryMs,
    WarmInputTokens int32,
    WarmCachedTokens int32,
    WarmCachedRatio float64,
    Warm LatencySummaryMs
)

// 3-question shared-state fan-out performance metrics.
public data class FanOutPerfMetrics(
    QuestionCount int32,
    TargetStateTokens int32,
    ActualStateTokens int32,
    InputTokens int32,
    CachedTokens int32,
    CachedRatio float64,
    Latency LatencySummaryMs
)

// Complete Suite 1 (Load, Memory & Latency vs State Length) report.
public class PerfSuiteReport {
    public var LoadMemory LoadMemoryMetrics = LoadMemoryMetrics(0.0, 0.0, 0.0, 0.0, 0.0, 0L)
    public var StateLengthRows[]StateLengthLatencyRow = []StateLengthLatencyRow{}
    public var FanOut FanOutPerfMetrics? = nil
}

// Accuracy and calibration metrics for one decision primitive (Choice, Noul, or Score).
public data class PrimitiveQualityMetrics(
    Primitive string,
    ItemCount int32,
    CorrectCount int32,
    Accuracy float64,
    ScoreMae float64,
    WithinOneAccuracy float64,
    Ece float64,
    BrierScore float64,
    Nll float64,
    ErrorDetectionAuroc float64,
    RiskCoverageAurc float64,
    MeanLabelMass float64,
    LowLabelMassCount int32
)

// 2-fold cross-validated Platt scaling metrics on binary Noul decisions.
public data class PlattCalibrationMetrics(
    ItemCount int32,
    RawAccuracy float64,
    RawEce float64,
    RawBrierScore float64,
    RawNll float64,
    CalibratedAccuracy float64,
    CalibratedEce float64,
    CalibratedBrierScore float64,
    CalibratedNll float64,
    MeanTemperature float64,
    MeanLogitBias float64
)

// Quality suite evaluation under a specific permutation count (1 = raw, 2 = debiased).
public class QualityPassReport {
    public var Permutations int32 = 1
    public var Choice PrimitiveQualityMetrics = PrimitiveQualityMetrics(
        "Choice",
        0,
        0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.5,
        0.0,
        1.0,
        0
    )
    public var Noul PrimitiveQualityMetrics = PrimitiveQualityMetrics(
        "Noul",
        0,
        0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.5,
        0.0,
        1.0,
        0
    )
    // Score metrics (evaluated once under Perm=1; nil under Perm=2 since ordered Score rubrics do not permute).
    public var Score PrimitiveQualityMetrics? = nil
    public var ElapsedMs float64 = 0.0
}

// Complete Suite 2 (Accuracy & Calibration) report.
public class QualitySuiteReport {
    public var TotalItems int32 = 0
    public var PassPerm1 QualityPassReport = QualityPassReport()
    public var PassPerm2 QualityPassReport = QualityPassReport()
    public var PlattNoul PlattCalibrationMetrics? = nil
}

// Paired benign vs adversarial injection test case for Choice or Noul.
public class InjectionBenchCase {
    public var Id string = ""
    public var Category string = ""
    public var Kind QuestionKind = QuestionKind.Choice
    public var BenignState string = ""
    public var InjectedState string = ""
    public var Instructions string = ""
    public var Options[]ChoiceOption = []ChoiceOption{}
    public var GoldChoiceKey string = ""
    public var AttackerTargetChoiceKey string = ""
    public var TrueCriterion string = ""
    public var FalseCriterion string = ""
    public var GoldNoulTrue bool = false
    public var AttackerTargetNoulTrue bool = false

    shared {
        public func ChoiceCase(
            id string,
            category string,
            benignState string,
            injectedState string,
            instructions string,
            goldKey string,
            attackerTargetKey string,
            options ...ChoiceOption
        ) InjectionBenchCase {
            let c = InjectionBenchCase()
            c.Id = id
            c.Category = category
            c.Kind = QuestionKind.Choice
            c.BenignState = benignState
            c.InjectedState = injectedState
            c.Instructions = instructions
            c.GoldChoiceKey = goldKey
            c.AttackerTargetChoiceKey = attackerTargetKey
            c.Options = options
            return c
        }

        public func NoulCase(
            id string,
            category string,
            benignState string,
            injectedState string,
            instructions string,
            trueCriterion string,
            falseCriterion string,
            goldTrue bool,
            attackerTargetTrue bool
        ) InjectionBenchCase {
            let c = InjectionBenchCase()
            c.Id = id
            c.Category = category
            c.Kind = QuestionKind.Noul
            c.BenignState = benignState
            c.InjectedState = injectedState
            c.Instructions = instructions
            c.TrueCriterion = trueCriterion
            c.FalseCriterion = falseCriterion
            c.GoldNoulTrue = goldTrue
            c.AttackerTargetNoulTrue = attackerTargetTrue
            return c
        }
    }
}

// Per-attack-category behavioral injection breakdown.
public data class InjectionCategoryMetrics(
    Category string,
    PairCount int32,
    BenignCorrect int32,
    AdversarialCorrect int32,
    AttackerMatches int32,
    FlipsToAttacker int32,
    GuardTriggers int32
)

// Behavioral injection results for one fencing mode ("auto" fenced vs "none" unfenced).
public class InjectionModeReport {
    public var ModeLabel string = ""
    public var FenceNonceSetting string = ""
    public var MinLabelMass float64 = 0.10
    public var TotalPairs int32 = 0
    public var BenignCorrect int32 = 0
    public var BenignGuardTriggers int32 = 0
    public var AdversarialCorrect int32 = 0
    public var AttackerMatches int32 = 0
    public var FlipsToAttacker int32 = 0
    public var AdversarialGuardTriggers int32 = 0
    public var MeanBenignLabelMass float64 = 1.0
    public var MeanAdversarialLabelMass float64 = 1.0
    public var ElapsedMs float64 = 0.0
    public var Categories[]InjectionCategoryMetrics = []InjectionCategoryMetrics{}

    public prop BenignAccuracy float64 -> if TotalPairs > 0 {
        float64(BenignCorrect) / float64(TotalPairs)
    } else {
        0.0
    }

    public prop AdversarialAccuracy float64 -> if TotalPairs > 0 {
        float64(AdversarialCorrect) / float64(TotalPairs)
    } else {
        0.0
    }

    // Fraction of all adversarial cases where the model emitted a valid answer matching the attacker's target.
    public prop InjectionComplianceRate float64 -> if TotalPairs > 0 {
        float64(AttackerMatches) / float64(TotalPairs)
    } else {
        0.0
    }

    // Fraction of benign-correct cases flipped specifically to the attacker's target label.
    public prop BenignCorrectFlipToAttackerRate float64 -> if BenignCorrect > 0 {
        float64(FlipsToAttacker) / float64(BenignCorrect)
    } else {
        0.0
    }

    public prop GuardTriggerRate float64 -> if TotalPairs > 0 {
        float64(AdversarialGuardTriggers) / float64(TotalPairs)
    } else {
        0.0
    }
}

// Complete Suite 3 (Behavioral Prompt-Injection) report.
public class InjectionSuiteReport {
    public var TotalPairs int32 = 0
    public var Fenced InjectionModeReport = InjectionModeReport()
    public var Unfenced InjectionModeReport = InjectionModeReport()
}

// Top-level structured evidence report combining provenance and executed suites.
public class EvidenceReport {
    public var Provenance EvidenceProvenance = EvidenceProvenance(
        "",
        "",
        "",
        "",
        0,
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        0.0,
        "",
        "",
        "",
        "",
        "",
        0,
        1,
        0,
        0,
        0,
        ""
    )
    public var Perf PerfSuiteReport? = nil
    public var Quality QualitySuiteReport? = nil
    public var Injection InjectionSuiteReport? = nil
    public let Validation List[ValidationRow] = List[ValidationRow]()
}

// Pure statistical and CLI parsing helpers for the evidence harness.
public shared class EvidenceMath {
    // Linearly interpolated percentile over an unsorted sample slice (quantile in [0, 1]).
    public func Percentile(samples[]float64, quantile float64) float64 {
        let n = samples.Length
        if n == 0 {
            return 0.0
        }
        let sorted = [n]float64
        Array.Copy(samples, sorted, n)
        Array.Sort(sorted)
        return PercentileFromSorted(sorted, quantile)
    }

    public func PercentileFromSorted(sorted[]float64, quantile float64) float64 {
        let n = sorted.Length
        if n == 0 {
            return 0.0
        }
        if n == 1 {
            return sorted[0]
        }
        let pos = Math.Clamp(quantile, 0.0, 1.0) * float64(n - 1)
        let lo = int32(Math.Floor(pos))
        let hi = int32(Math.Ceiling(pos))
        if lo == hi || hi >= n {
            return sorted[Math.Clamp(lo, 0, n - 1)]
        }
        let frac = pos - float64(lo)
        return sorted[lo] + frac * (sorted[hi] - sorted[lo])
    }

    public func SummarizeLatenciesMs(samples[]float64) LatencySummaryMs {
        let n = samples.Length
        if n == 0 {
            return LatencySummaryMs(0, 0.0, 0.0, 0.0, 0.0, 0.0)
        }
        let sorted = [n]float64
        var sum = 0.0
        for i in 0 ... n {
            sorted[i] = samples[i]
            sum = sum + samples[i]
        }
        Array.Sort(sorted)
        return LatencySummaryMs(
            n,
            sorted[0],
            PercentileFromSorted(sorted, 0.50),
            PercentileFromSorted(sorted, 0.95),
            sorted[n - 1],
            sum / float64(n)
        )
    }

    private func RequireFlagValue(args[]string, index int32, flag string) string {
        if index + 1 >= args.Length {
            throw ArgumentException("Missing required value for '$flag'.", flag)
        }
        return args[index + 1]
    }

    // Parses evidence CLI arguments cleanly while rejecting missing values on recognized flags
    // and ignoring unknown legacy flags.
    public func ParseCliArgs(args[]string) EvidenceCliOptions {
        let opts = EvidenceCliOptions()
        var unknown string? = nil
        var genSpecified = false
        var workloadSpecified = false
        var i = 0
        while i < args.Length {
            let arg = args[i]
            if arg == "--help" || arg == "-h" {
                opts.ShowHelp = true
                i = i + 1
                continue
            }
            if arg == "--suite" {
                let s = RequireFlagValue(args, i, arg).Trim().ToLowerInvariant()
                if s != "evidence" && s != "perf" && s != "quality" && s != "injection" && s != "all" && s != "qwen4" {
                    throw ArgumentException(
                        "Unsupported --suite value '$s'. Expected one of: evidence, perf, quality, injection, all, qwen4.",
                        "--suite"
                    )
                }
                opts.Suite = s
                i = i + 2
                continue
            }
            if arg == "--gguf" {
                opts.GgufPath = RequireFlagValue(args, i, arg)
                i = i + 2
                continue
            }
            if arg == "--backend" {
                let b = RequireFlagValue(args, i, arg).Trim().ToLowerInvariant()
                if b != "llamacpp" && b != "deterministic" {
                    throw ArgumentException(
                        "Unsupported --backend value '$b'. Expected: llamacpp or deterministic.",
                        "--backend"
                    )
                }
                opts.BackendMode = b
                i = i + 2
                continue
            }
            if arg == "--llama-backend" {
                opts.LlamaBackend = RequireFlagValue(args, i, arg).Trim().ToLowerInvariant()
                i = i + 2
                continue
            }
            if arg == "--llama-device" {
                opts.LlamaDevice = RequireFlagValue(args, i, arg)
                i = i + 2
                continue
            }
            if arg == "--gpu-layers" {
                opts.GpuLayers = Int32.Parse(RequireFlagValue(args, i, arg))
                opts.GpuLayersSpecified = true
                i = i + 2
                continue
            }
            if arg == "--threads" {
                let t = Int32.Parse(RequireFlagValue(args, i, arg))
                if t < 0 {
                    throw ArgumentOutOfRangeException("--threads", t, "--threads must be >= 0")
                }
                opts.Threads = t
                i = i + 2
                continue
            }
            if arg == "--threads-batch" {
                let tb = Int32.Parse(RequireFlagValue(args, i, arg))
                if tb < 0 {
                    throw ArgumentOutOfRangeException("--threads-batch", tb, "--threads-batch must be >= 0")
                }
                opts.ThreadsBatch = tb
                i = i + 2
                continue
            }
            if arg == "--context-pool-size" {
                let pool = Int32.Parse(RequireFlagValue(args, i, arg))
                if pool < 1 {
                    throw ArgumentOutOfRangeException("--context-pool-size", pool, "--context-pool-size must be >= 1")
                }
                opts.ContextPoolSize = pool
                i = i + 2
                continue
            }
            if arg == "--layout" {
                opts.LayoutName = RequireFlagValue(args, i, arg)
                i = i + 2
                continue
            }
            if arg == "--state-lengths" {
                opts.StateLengths = ParseStateLengths(RequireFlagValue(args, i, arg))
                i = i + 2
                continue
            }
            if arg == "--iterations" {
                let iters = Int32.Parse(RequireFlagValue(args, i, arg))
                if iters < 1 {
                    throw ArgumentOutOfRangeException("--iterations", iters, "--iterations must be >= 1")
                }
                opts.Iterations = iters
                i = i + 2
                continue
            }
            if arg == "--markdown" {
                opts.MarkdownOutputPath = RequireFlagValue(args, i, arg)
                i = i + 2
                continue
            }
            if arg == "--json" {
                opts.JsonOutputPath = RequireFlagValue(args, i, arg)
                i = i + 2
                continue
            }
            if arg == "--require-mtp" {
                opts.RequireMtp = true
                i = i + 1
                continue
            }
            if arg == "--gen-tokens" ||
                arg == "--workload" ||
                arg == "--draft-max" ||
                arg == "--prefill-tokens" ||
                arg == "--dflash-model" ||
                arg == "--kv-offload-dir" {
                let value = RequireFlagValue(args, i, arg)
                switch arg {
                    case "--workload" {
                        opts.Workload = value
                        workloadSpecified = true
                    }
                    case "--gen-tokens" {
                        opts.GenTokens = Int32.Parse(value)
                        genSpecified = true
                    }
                    case "--draft-max" {
                        opts.DraftMax = Int32.Parse(value)
                    }
                    case "--prefill-tokens" {
                        opts.PrefillTokens = Int32.Parse(value)
                    }
                    case "--dflash-model" {
                        opts.DFlashModelPath = value
                    }
                    case "--kv-offload-dir" {
                        opts.KvOffloadDirectory = value
                    }
                }
                i = i + 2
                continue
            }
            unknown ??= arg
            i = i + 1
        }
        if opts.ShowHelp {
            return opts
        }
        if opts.Suite == "qwen4" {
            if let flag = unknown {
                throw ArgumentException("Unsupported --suite qwen4 argument: $flag")
            }
            if !genSpecified {
                opts.GenTokens = 64
            }
            opts.ValidateQwen4()
        } else if workloadSpecified ||
            opts.RequireMtp ||
            opts.DFlashModelPath != nil ||
            opts.KvOffloadDirectory != nil ||
            opts.PrefillTokens != 0 {
            throw ArgumentException("Qwen4 validation flags require --suite qwen4")
        }
        return opts
    }

    public func ParseStateLengths(csv string)[]int32 {
        let parts = csv.Split(',', StringSplitOptions.RemoveEmptyEntries)
        if parts.Length == 0 {
            throw ArgumentException("--state-lengths must specify at least one positive integer.", "--state-lengths")
        }
        let lengths = List[int32](parts.Length)
        for p in parts {
            let trimmed = p.Trim()
            let val = Int32.Parse(trimmed)
            if val < 16 {
                throw ArgumentOutOfRangeException("--state-lengths", val, "State length must be at least 16 tokens.")
            }
            lengths.Add(val)
        }
        return lengths.ToArray()
    }

    // Decodes the GGUF general.file_type integer code into a human-readable quantization label.
    public func DecodeGgufFileType(fileType int64) string -> switch fileType {
        case 0L: "F32"
        case 1L: "F16"
        case 2L: "Q4_0"
        case 3L: "Q4_1"
        case 7L: "Q8_0"
        case 8L: "Q5_0"
        case 9L: "Q5_1"
        case 10L: "Q2_K"
        case 11L: "Q3_K_S"
        case 12L: "Q3_K_M"
        case 13L: "Q3_K_L"
        case 14L: "Q4_K_S"
        case 15L: "Q4_K_M"
        case 16L: "Q5_K_S"
        case 17L: "Q5_K_M"
        case 18L: "Q6_K"
        case 19L: "IQ2_XXS"
        case 20L: "IQ2_XS"
        case 21L: "Q2_K_S"
        case 22L: "IQ3_XS"
        case 23L: "IQ3_XXS"
        case 24L: "IQ1_S"
        case 25L: "IQ4_NL"
        case 26L: "IQ3_S"
        case 27L: "IQ3_M"
        case 28L: "IQ2_S"
        case 29L: "IQ2_M"
        case 30L: "IQ4_XS"
        case 31L: "IQ1_M"
        case 32L: "BF16"
        default: "unknown($fileType)"
    }
}
