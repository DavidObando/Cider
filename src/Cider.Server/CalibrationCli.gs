package Cider.Server

import Cider
import Cider.Native
import System
import System.Collections.Generic
import System.Globalization
import System.IO
import System.Text
import System.Text.Json
import System.Threading

// Shared deterministic backend factory so cider-server serving mode and 'cider-server calibrate'
// share identical raw logits and model identity when running with --backend deterministic.
public shared class ServerBackendFactory {
    public func CreateDeterministicBackend() DeterministicLogitBackend {
        let det = DeterministicLogitBackend()
        det.SetQuestionLogits("dept", map[string, float64]{"billing": 2.75, "tech": 0.0})
        det.SetQuestionLogits("urg", map[string, float64]{"0": 0.0, "1": 1.1, "2": 2.8})
        det.SetQuestionLogits("refund", map[string, float64]{"true": 2.95, "false": 0.0})
        return det
    }
}

// Parsed CLI options for the 'cider-server calibrate' subcommand.
public class CalibrationCliOptions {
    public var DatasetPath string = ""
    public var OutputPath string = ""
    public var BackendKind string = "llamacpp"
    public var BackendExplicitlySet bool = false
    public var GgufOrModel string = ""
    public var GgufExplicitlySet bool = false
    public var ModelId string = "jev-1.13.0"
    public var ModelExplicitlySet bool = false
    public var OllamaUrl string = "http://127.0.0.1:11434"
    public var OllamaUrlExplicitlySet bool = false
    public var Policy PromptPolicy = PromptPolicy.PromptStructureV1
    public var PromptLayoutName string? = nil
    public var NoulStrategy NoulScoringMode = NoulScoringMode.BinaryLabels
    public var Permutations int32 = 1
    public var TargetSelectiveAccuracy float64 = 0.90
    public var MinSelectiveCoverage float64 = 0.0
    public var FitLabelBiases bool = false
    public var FitNoulBias bool = true
    public var MinTemperature float64 = 0.05
    public var MaxTemperature float64 = 5.0
    public var ModelHash string? = nil
    public var FenceNonce string? = nil
    public var ContextSize int32 = 0
    public var StateTruncation StateTruncationPolicy = StateTruncationPolicy.Reject
    public var StateTruncationHeadRatio float64 = 0.5
    public var GpuLayers int32 = -1
    public var LlamaBackend string = "auto"
    public var LlamaDevice string? = nil
    public var LlamaBackendPaths List[string] = List[string]()
    public var RequireGpu bool = false
    public var Threads int32 = 0
    public var ThreadsBatch int32 = 0
    public var ExplicitConfig bool = false
    public var ShowHelp bool = false

    public func BuildLlamaDeviceOptions(logger ICiderLogger? = nil) LlamaDeviceOptions {
        let deviceOptions = LlamaDeviceOptions()
        deviceOptions.Backend = LlamaBackend
        deviceOptions.Device = LlamaDevice
        deviceOptions.GpuLayers = GpuLayers
        deviceOptions.RequireGpu = RequireGpu
        deviceOptions.ExplicitConfiguration = ExplicitConfig
        deviceOptions.Logger = logger
        deviceOptions.ExtraBackendPaths = LlamaBackendPaths.ToArray()
        return deviceOptions
    }

    public func BuildFitOptions() CalibrationFitOptions {
        let opts = CalibrationFitOptions()
        opts.TargetSelectiveAccuracy = TargetSelectiveAccuracy
        opts.MinSelectiveCoverage = MinSelectiveCoverage
        opts.FitLabelBiases = FitLabelBiases
        opts.FitNoulBias = FitNoulBias
        opts.Permutations = Permutations
        opts.Policy = Policy
        if let layoutName = PromptLayoutName && !string.IsNullOrWhiteSpace(layoutName) {
            opts.Layout = PromptLayoutRegistry.Get(layoutName)
        }
        opts.NoulStrategy = NoulStrategy
        opts.ModelHash = ModelHash
        if ModelExplicitlySet && !string.IsNullOrWhiteSpace(ModelId) {
            opts.ModelId = ModelId
        }
        if let fn = FenceNonce {
            opts.FenceNonce = fn
        } else {
            // Match cider-server serving mode's default cryptographic state fencing with a per-run
            // 64-bit hex nonce so fitting and serving share identical fenced prompt structure.
            let generated = CanonicalJson.GenerateFenceNonce()
            FenceNonce = generated
            opts.FenceNonce = generated
        }
        opts.StateTruncation = StateTruncation
        opts.StateTruncationHeadRatio = StateTruncationHeadRatio
        if ContextSize > 0 {
            opts.MaxContextTokens = ContextSize
        }
        opts.MinTemperature = MinTemperature
        opts.MaxTemperature = MaxTemperature
        return opts
    }

    public func Validate() {
        if ShowHelp {
            return
        }
        if string.IsNullOrWhiteSpace(DatasetPath) {
            throw ArgumentException("--dataset <jsonl> is required for 'cider-server calibrate'.", "dataset")
        }
        if string.IsNullOrWhiteSpace(OutputPath) {
            throw ArgumentException("--output <cal.json> is required for 'cider-server calibrate'.", "output")
        }
        if BackendKind != "llamacpp" &&
            BackendKind != "deterministic" &&
            BackendKind != "managed" &&
            BackendKind != "ollama" {
            throw ArgumentException(
                "Unsupported --backend '$BackendKind' for calibrate; expected llamacpp, deterministic, managed, or ollama.",
                "backend"
            )
        }
        if !Double.IsFinite(TargetSelectiveAccuracy) ||
            TargetSelectiveAccuracy <= 0.0 ||
            TargetSelectiveAccuracy > 1.0 {
            throw ArgumentOutOfRangeException(
                "targetSelectiveAccuracy",
                TargetSelectiveAccuracy,
                "--target-selective-accuracy must be in (0, 1]."
            )
        }
        if !Double.IsFinite(MinSelectiveCoverage) || MinSelectiveCoverage < 0.0 || MinSelectiveCoverage > 1.0 {
            throw ArgumentOutOfRangeException(
                "minSelectiveCoverage",
                MinSelectiveCoverage,
                "--min-selective-coverage must be in [0, 1]."
            )
        }
        if Permutations < 1 || Permutations > 255 {
            throw ArgumentOutOfRangeException("permutations", Permutations, "--permutations must be in [1, 255].")
        }
        if let mh = ModelHash && mh.Length > 0 && !CalibrationProfile.IsValidSha256Hex(mh) {
            throw ArgumentException("--model-hash must be a 64-character lowercase SHA-256 hex digest.", "modelHash")
        }
        if ExplicitConfig {
            if !BackendExplicitlySet {
                throw ArgumentException("--explicit-config requires an explicit --backend.")
            }
            if !ModelExplicitlySet || string.IsNullOrWhiteSpace(ModelId) {
                throw ArgumentException("--explicit-config requires an explicit non-empty --model.")
            }
            if !Path.IsPathFullyQualified(DatasetPath) {
                throw ArgumentException(
                    "--explicit-config requires an absolute --dataset path (got '$DatasetPath').",
                    "dataset"
                )
            }
            if !Path.IsPathFullyQualified(OutputPath) {
                throw ArgumentException(
                    "--explicit-config requires an absolute --output path (got '$OutputPath').",
                    "output"
                )
            }
            if BackendKind == "llamacpp" || BackendKind == "managed" {
                if !GgufExplicitlySet || string.IsNullOrWhiteSpace(GgufOrModel) {
                    throw ArgumentException(
                        "--explicit-config with --backend $BackendKind requires an explicit absolute --gguf path."
                    )
                }
                if !Path.IsPathFullyQualified(GgufOrModel) {
                    throw ArgumentException(
                        "--explicit-config requires an absolute --gguf path (got '$GgufOrModel').",
                        "gguf"
                    )
                }
            } else if BackendKind == "ollama" {
                if !OllamaUrlExplicitlySet || string.IsNullOrWhiteSpace(OllamaUrl) {
                    throw ArgumentException(
                        "--explicit-config with --backend ollama requires an explicit --ollama-url."
                    )
                }
                OllamaRawBackend.ResolveConfiguredBaseUrl(OllamaUrl, true)
            }
            for backendPath in LlamaBackendPaths {
                if !Path.IsPathFullyQualified(backendPath) {
                    throw ArgumentException(
                        "--explicit-config requires absolute paths for --llama-backend-path (got '$backendPath').",
                        "llamaBackendPath"
                    )
                }
            }
            if BackendKind == "llamacpp" {
                let explicitCpu = (LlamaBackend == "cpu" && LlamaDevice == nil) ||
                    (GpuLayers == 0 && LlamaBackend == "auto" && LlamaDevice == nil)
                if !explicitCpu {
                    RequireGpu = true
                }
            }
        }
    }

    shared {
        public func Parse(args[]string) CalibrationCliOptions {
            let opts = CalibrationCliOptions()
            var i = 0
            while i < args.Length {
                let arg = args[i]
                if arg == "--help" || arg == "-h" {
                    opts.ShowHelp = true
                    i = i + 1
                } else if arg == "--dataset" {
                    opts.DatasetPath = RequireValue(args, i, arg)
                    i = i + 2
                } else if arg == "--output" || arg == "-o" {
                    opts.OutputPath = RequireValue(args, i, arg)
                    i = i + 2
                } else if arg == "--backend" {
                    opts.BackendKind = RequireValue(args, i, arg).ToLowerInvariant()
                    opts.BackendExplicitlySet = true
                    i = i + 2
                } else if arg == "--gguf" {
                    opts.GgufOrModel = RequireValue(args, i, arg)
                    opts.GgufExplicitlySet = true
                    i = i + 2
                } else if arg == "--model" {
                    opts.ModelId = RequireValue(args, i, arg)
                    opts.ModelExplicitlySet = true
                    i = i + 2
                } else if arg == "--ollama-url" {
                    opts.OllamaUrl = RequireValue(args, i, arg)
                    opts.OllamaUrlExplicitlySet = true
                    i = i + 2
                } else if arg == "--policy" {
                    let raw = RequireValue(args, i, arg)
                    let (ok, pol) = CalibrationProfile.TryParsePolicyName(raw)
                    if !ok {
                        throw ArgumentException(
                            "Unknown --policy '$raw'; expected v1, state_first_v1, tev1, or decider.",
                            "policy"
                        )
                    }
                    opts.Policy = pol
                    i = i + 2
                } else if arg == "--layout" || arg == "--prompt-layout" {
                    let rawLayout = RequireValue(args, i, arg)
                    if rawLayout.Equals("auto", StringComparison.OrdinalIgnoreCase) {
                        opts.PromptLayoutName = nil
                    } else if PromptLayoutRegistry.TryGet(rawLayout) != nil {
                        opts.PromptLayoutName = rawLayout
                    } else {
                        let supported = String.Join(", ", PromptLayoutRegistry.BuiltInNames)
                        throw ArgumentException(
                            "Unknown $arg '$rawLayout'; expected auto or one of: $supported",
                            "promptLayout"
                        )
                    }
                    i = i + 2
                } else if arg == "--noul-strategy" {
                    let rawStrat = RequireValue(args, i, arg)
                    let (ok, mode) = CalibrationProfile.TryParseNoulStrategy(rawStrat)
                    if !ok {
                        throw ArgumentException(
                            "Unknown --noul-strategy '$rawStrat'; expected binary or rating_1_to_9.",
                            "noulStrategy"
                        )
                    }
                    opts.NoulStrategy = mode
                    i = i + 2
                } else if arg == "--permutations" {
                    let rawPerm = RequireValue(args, i, arg)
                    if !Int32.TryParse(
                        rawPerm,
                        NumberStyles.Integer,
                        CultureInfo.InvariantCulture,
                        out let parsedPerm
                    ) ||
                        parsedPerm < 1 ||
                        parsedPerm > 255 {
                        throw ArgumentOutOfRangeException(
                            "permutations",
                            rawPerm,
                            "--permutations must be an integer in [1, 255] (got '$rawPerm')."
                        )
                    }
                    opts.Permutations = parsedPerm
                    i = i + 2
                } else if arg == "--target-selective-accuracy" {
                    let rawAcc = RequireValue(args, i, arg)
                    if !Double.TryParse(rawAcc, NumberStyles.Float, CultureInfo.InvariantCulture, out let parsedAcc) ||
                        !Double.IsFinite(parsedAcc) || parsedAcc <= 0.0 || parsedAcc > 1.0 {
                        throw ArgumentOutOfRangeException(
                            "targetSelectiveAccuracy",
                            rawAcc,
                            "--target-selective-accuracy must be a number in (0, 1] (got '$rawAcc')."
                        )
                    }
                    opts.TargetSelectiveAccuracy = parsedAcc
                    i = i + 2
                } else if arg == "--min-selective-coverage" {
                    let rawCov = RequireValue(args, i, arg)
                    if !Double.TryParse(rawCov, NumberStyles.Float, CultureInfo.InvariantCulture, out let parsedCov) ||
                        !Double.IsFinite(parsedCov) || parsedCov < 0.0 || parsedCov > 1.0 {
                        throw ArgumentOutOfRangeException(
                            "minSelectiveCoverage",
                            rawCov,
                            "--min-selective-coverage must be a number in [0, 1] (got '$rawCov')."
                        )
                    }
                    opts.MinSelectiveCoverage = parsedCov
                    i = i + 2
                } else if arg == "--fit-label-biases" {
                    opts.FitLabelBiases = true
                    i = i + 1
                } else if arg == "--no-noul-bias" {
                    opts.FitNoulBias = false
                    i = i + 1
                } else if arg == "--min-temperature" {
                    let rawT = RequireValue(args, i, arg)
                    if !Double.TryParse(rawT, NumberStyles.Float, CultureInfo.InvariantCulture, out let parsedT) ||
                        !CalibrationProfile.IsValidTemperature(parsedT) ||
                        parsedT < CalibrationFitOptions
                        .MinAllowedTemperature {
                        throw ArgumentOutOfRangeException(
                            "minTemperature",
                            rawT,
                            "--min-temperature must be a finite number >= ${CalibrationFitOptions.MinAllowedTemperature} (got '$rawT')."
                        )
                    }
                    opts.MinTemperature = parsedT
                    i = i + 2
                } else if arg == "--max-temperature" {
                    let rawT = RequireValue(args, i, arg)
                    if !Double.TryParse(rawT, NumberStyles.Float, CultureInfo.InvariantCulture, out let parsedT) ||
                        !CalibrationProfile
                        .IsValidTemperature(parsedT) {
                        throw ArgumentOutOfRangeException(
                            "maxTemperature",
                            rawT,
                            "--max-temperature must be a finite positive number (got '$rawT')."
                        )
                    }
                    opts.MaxTemperature = parsedT
                    i = i + 2
                } else if arg == "--model-hash" {
                    opts.ModelHash = RequireValue(args, i, arg)
                    i = i + 2
                } else if arg == "--fence-nonce" {
                    let fn = RequireValue(args, i, arg)
                    if fn.Equals("process", StringComparison.OrdinalIgnoreCase) {
                        opts.FenceNonce = CanonicalJson.GenerateFenceNonce()
                    } else if fn.Equals("none", StringComparison.OrdinalIgnoreCase) {
                        opts.FenceNonce = ""
                    } else if fn.Equals("auto", StringComparison.OrdinalIgnoreCase) {
                        opts.FenceNonce = "auto"
                    } else if CanonicalJson.IsValidFenceNonce(fn) {
                        opts.FenceNonce = fn
                    } else {
                        throw ArgumentException("Invalid --fence-nonce '$fn'.", "fenceNonce")
                    }
                    i = i + 2
                } else if arg == "--context-size" || arg == "--n-ctx" {
                    let rawCtx = RequireValue(args, i, arg)
                    if !Int32.TryParse(rawCtx, NumberStyles.Integer, CultureInfo.InvariantCulture, out let parsedCtx) ||
                        parsedCtx < 1 {
                        throw ArgumentOutOfRangeException(
                            "contextSize",
                            rawCtx,
                            "$arg must be an integer >= 1 (got '$rawCtx')."
                        )
                    }
                    opts.ContextSize = parsedCtx
                    i = i + 2
                } else if arg == "--state-truncation" {
                    let pol = RequireValue(args, i, arg).ToLowerInvariant()
                    if pol == "middle" || pol == "keep-head-and-tail" || pol == "truncate-middle" {
                        opts.StateTruncation = StateTruncationPolicy.KeepHeadAndTail
                    } else if pol == "head" || pol == "keep-head" {
                        opts.StateTruncation = StateTruncationPolicy.KeepHead
                    } else if pol == "tail" || pol == "keep-tail" {
                        opts.StateTruncation = StateTruncationPolicy.KeepTail
                    } else if pol == "reject" {
                        opts.StateTruncation = StateTruncationPolicy.Reject
                    } else {
                        throw ArgumentException("Unknown --state-truncation '$pol'.", "stateTruncation")
                    }
                    i = i + 2
                } else if arg == "--state-truncation-head-ratio" {
                    let rawR = RequireValue(args, i, arg)
                    if !Double.TryParse(rawR, NumberStyles.Float, CultureInfo.InvariantCulture, out let parsedR) ||
                        !Double
                        .IsFinite(parsedR) {
                        throw ArgumentOutOfRangeException(
                            "stateTruncationHeadRatio",
                            rawR,
                            "--state-truncation-head-ratio must be a finite number in [0, 1]."
                        )
                    }
                    opts.StateTruncationHeadRatio = Math.Clamp(parsedR, 0.0, 1.0)
                    i = i + 2
                } else if arg == "--gpu-layers" {
                    let rawL = RequireValue(args, i, arg)
                    if !Int32.TryParse(rawL, NumberStyles.Integer, CultureInfo.InvariantCulture, out let parsedL) {
                        throw ArgumentException("Invalid integer for --gpu-layers: '$rawL'.", "gpuLayers")
                    }
                    opts.GpuLayers = parsedL
                    i = i + 2
                } else if arg == "--llama-backend" {
                    opts.LlamaBackend = RequireValue(args, i, arg).ToLowerInvariant()
                    i = i + 2
                } else if arg == "--llama-device" {
                    opts.LlamaDevice = RequireValue(args, i, arg)
                    i = i + 2
                } else if arg == "--llama-backend-path" {
                    opts.LlamaBackendPaths.Add(RequireValue(args, i, arg))
                    i = i + 2
                } else if arg == "--require-gpu" {
                    opts.RequireGpu = true
                    i = i + 1
                } else if arg == "--threads" {
                    let rawT = RequireValue(args, i, arg)
                    if !Int32.TryParse(rawT, NumberStyles.Integer, CultureInfo.InvariantCulture, out let parsedT) ||
                        parsedT < 1 {
                        throw ArgumentOutOfRangeException("threads", rawT, "--threads must be >= 1.")
                    }
                    opts.Threads = parsedT
                    i = i + 2
                } else if arg == "--threads-batch" {
                    let rawTb = RequireValue(args, i, arg)
                    if !Int32.TryParse(rawTb, NumberStyles.Integer, CultureInfo.InvariantCulture, out let parsedTb) ||
                        parsedTb < 1 {
                        throw ArgumentOutOfRangeException("threadsBatch", rawTb, "--threads-batch must be >= 1.")
                    }
                    opts.ThreadsBatch = parsedTb
                    i = i + 2
                } else if arg == "--explicit-config" {
                    opts.ExplicitConfig = true
                    i = i + 1
                } else {
                    throw ArgumentException("Unknown calibrate argument '$arg'.", "args")
                }
            }

            if !opts.BackendExplicitlySet && !opts.GgufExplicitlySet && !opts.ExplicitConfig {
                opts.BackendKind = "deterministic"
            }

            opts.Validate()
            return opts
        }

        private func RequireValue(args[]string, index int32, flag string) string {
            if index + 1 >= args.Length || string.IsNullOrWhiteSpace(args[index + 1]) {
                throw ArgumentException("Missing or empty value for $flag.", flag)
            }
            return args[index + 1].Trim()
        }

        public func HelpText() string -> `Usage: cider-server calibrate --dataset <path.jsonl> --output <cal.json> [options]

Fits per-question calibration parameters (temperature, optional label biases, Platt Noul bias)
from labeled JSONL examples, reports before/after calibration metrics and a suggested confidence
threshold, and writes a schema_version=1 calibration profile JSON file.

Required options:
  --dataset PATH                   Path to labeled JSONL dataset
  --output PATH                    Output path for versioned JSON calibration file (alias: -o)

Model and backend options:
  --backend KIND                   llamacpp | deterministic | managed | ollama (default: llamacpp if --gguf, else deterministic)
  --gguf PATH_OR_TAG               GGUF file path or Ollama model tag for llamacpp/managed
  --model NAME                     Model identifier recorded in calibration profile
  --ollama-url URL                 Ollama base URL when --backend ollama (default: http://127.0.0.1:11434)
  --model-hash SHA256              Optional 64-char lowercase SHA-256 hex model hash (for backends without IModelIdentityProvider)
  --explicit-config                Require explicit --backend, --model, absolute paths, and disable ambient env vars

Calibration fitting options:
  --policy NAME                    v1 | state-first-v1 | tev1 | decider (default: v1)
  --layout NAME                    auto | chatml | llama3 | gemma | phi3 | mistral (default: auto)
  --noul-strategy NAME             binary | rating_1_to_9 (default: binary)
  --permutations N                 Option permutations during calibration (1..255; default: 1)
  --target-selective-accuracy R    Target selective accuracy in (0, 1] for suggested threshold (default: 0.90)
  --min-selective-coverage R       Minimum selective coverage in [0, 1] for suggested threshold (default: 0.0)
  --fit-label-biases               Also estimate zero-mean per-label prior biases for Choice/Score questions
  --no-noul-bias                   Fit 1-parameter temperature only for binary Noul (disable Platt bias)
  --min-temperature T              Minimum temperature search bound (default: 0.05)
  --max-temperature T              Maximum temperature search bound (default: 5.0)
  --fence-nonce VALUE              process | auto | none | <token> (default: per-run random 64-bit hex)

llama.cpp & budgeting options:
  --gpu-layers N                   GPU layers to offload (-1 = all, 0 = CPU only; default: -1)
  --llama-backend NAME             auto | cpu | vulkan | cuda | metal (default: auto)
  --llama-device DEVICES           Comma-separated ggml device names
  --llama-backend-path PATH        Explicit path to an external ggml backend module or directory (repeatable)
  --require-gpu                    Fail instead of falling back to CPU
  --threads N                      CPU threads per context for decoding
  --threads-batch N                CPU threads per context for batch evaluation
  --context-size N                 Context window token budget (alias: --n-ctx)
  --state-truncation POLICY        reject | middle | head | tail (default: reject)
  --state-truncation-head-ratio R  Fraction of state kept at head under middle truncation (default: 0.5)
  -h, --help                       Show this help message and exit
`
    }
}

// NativeAOT-safe JSONL dataset parser for 'cider-server calibrate'.
public shared class CalibrationDatasetLoader {
    public func LoadJsonlFile(path string)[]CalibrationExample {
        if string.IsNullOrWhiteSpace(path) {
            throw ArgumentException("Dataset path must not be empty.", "path")
        }
        let content = File.ReadAllText(path, Encoding.UTF8)
        return ParseJsonl(content)
    }

    public func ParseJsonl(content string)[]CalibrationExample {
        let examples = List[CalibrationExample]()
        using let reader = StringReader(content)
        var lineNum = 0
        while let rawLine = reader.ReadLine() {
            lineNum = lineNum + 1
            let trimmed = rawLine.Trim()
            if trimmed.Length == 0 {
                continue
            }
            examples.Add(ParseJsonlLine(trimmed, lineNum))
        }
        if examples.Count == 0 {
            throw FormatException("Calibration dataset contains no examples.")
        }
        return examples.ToArray()
    }

    public func ParseJsonlLine(line string, lineNumber int32) CalibrationExample {
        var parsedDoc JsonDocument
        try {
            parsedDoc = JsonDocument.Parse(line)
        } catch (ex JsonException) {
            throw FormatException("Line $lineNumber: malformed JSON: ${ex.Message}", ex)
        }

        using let doc = parsedDoc
        let root = doc.RootElement
        if root.ValueKind != JsonValueKind.Object {
            throw FormatException("Line $lineNumber: expected JSON object.")
        }

        if !root.TryGetProperty("question_id", out let qidElem) || qidElem.ValueKind != JsonValueKind.String {
            throw FormatException("Line $lineNumber: requires string 'question_id'.")
        }
        let questionId = (qidElem.GetString() ?? "").Trim()
        if questionId.Length == 0 {
            throw FormatException("Line $lineNumber: 'question_id' must not be empty.")
        }

        let state = ParseState(root, lineNumber)

        if !root.TryGetProperty("question", out let qElem) || qElem.ValueKind != JsonValueKind.Object {
            throw FormatException("Line $lineNumber: requires object 'question'.")
        }
        let question = ParseQuestion(qElem, lineNumber)

        if !root.TryGetProperty("label", out let labelElem) {
            throw FormatException("Line $lineNumber: requires 'label'.")
        }

        if question.Kind == QuestionKind.Choice {
            if labelElem.ValueKind != JsonValueKind.String {
                throw FormatException("Line $lineNumber: Choice example requires string 'label'.")
            }
            let expectedKey = labelElem.GetString() ?? ""
            return CalibrationExample.Choice(questionId, state, question, expectedKey)
        }

        if question.Kind == QuestionKind.Score {
            var scoreIdx = -1
            if labelElem.ValueKind == JsonValueKind.Number && labelElem.TryGetInt32(out let numIdx) {
                scoreIdx = numIdx
            } else if labelElem.ValueKind == JsonValueKind.String && Int32.TryParse(
                labelElem.GetString() ?? "",
                NumberStyles.Integer,
                CultureInfo.InvariantCulture,
                out let strIdx
            ) {
                scoreIdx = strIdx
            } else {
                throw FormatException("Line $lineNumber: Score example requires integer 'label'.")
            }
            return CalibrationExample.Score(questionId, state, question, scoreIdx)
        }

        // Noul
        var expectedBool = false
        if labelElem.ValueKind == JsonValueKind.True {
            expectedBool = true
        } else if labelElem.ValueKind == JsonValueKind.False {
            expectedBool = false
        } else if labelElem.ValueKind == JsonValueKind.String {
            let raw = (labelElem.GetString() ?? "").Trim().ToLowerInvariant()
            if raw == "true" || raw == "yes" || raw == "1" {
                expectedBool = true
            } else if raw == "false" || raw == "no" || raw == "0" {
                expectedBool = false
            } else {
                throw FormatException("Line $lineNumber: Noul example has invalid boolean label '$raw'.")
            }
        } else {
            throw FormatException("Line $lineNumber: Noul example requires boolean 'label'.")
        }
        return CalibrationExample.Noul(questionId, state, question, expectedBool)
    }

    private func ParseState(root JsonElement, lineNumber int32) StateValue {
        let hasState = root.TryGetProperty("state", out let stateElem) &&
            stateElem.ValueKind != JsonValueKind.Null &&
            stateElem.ValueKind != JsonValueKind.Undefined
        let hasMessages = root.TryGetProperty("messages", out let msgElem) &&
            msgElem.ValueKind != JsonValueKind.Null &&
            msgElem.ValueKind != JsonValueKind.Undefined

        if (hasState && hasMessages) || (!hasState && !hasMessages) {
            throw FormatException("Line $lineNumber: specify exactly one of 'state' or 'messages'.")
        }

        if hasState {
            if stateElem.ValueKind == JsonValueKind.String {
                return StateValue.FromText(stateElem.GetString() ?? "")
            }
            if stateElem.ValueKind == JsonValueKind.Object || stateElem.ValueKind == JsonValueKind.Array {
                return StateValue.FromJson(CanonicalJson.CanonicalizeJsonText(stateElem.GetRawText()))
            }
            throw FormatException("Line $lineNumber: 'state' must be a string, object, or array.")
        }

        if msgElem.ValueKind != JsonValueKind.Array {
            throw FormatException("Line $lineNumber: 'messages' must be an array.")
        }
        let list = List[ChatMessage]()
        for item in msgElem.EnumerateArray() {
            if item.ValueKind != JsonValueKind.Object || !item.TryGetProperty("role", out let rElem) ||
                rElem.ValueKind != JsonValueKind.String ||
                !item.TryGetProperty("content", out let cElem) || cElem.ValueKind != JsonValueKind.String {
                throw FormatException("Line $lineNumber: each message must have string 'role' and 'content'.")
            }
            list.Add(ChatMessage(rElem.GetString() ?? "", cElem.GetString() ?? ""))
        }
        if list.Count == 0 {
            throw FormatException("Line $lineNumber: 'messages' must not be empty.")
        }
        return StateValue.FromMessages(list.ToArray())
    }

    private func ParseQuestion(qObj JsonElement, lineNumber int32) Question {
        if !qObj.TryGetProperty("type", out let typeElem) || typeElem.ValueKind != JsonValueKind.String {
            throw FormatException("Line $lineNumber: question requires string 'type' (choice, score, or noul).")
        }
        let rawType = typeElem.GetString() ?? ""
        let (ok, kind) = CalibrationProfile.TryParseQuestionType(rawType)
        if !ok {
            throw FormatException("Line $lineNumber: unknown question type '$rawType'.")
        }

        var instructions = ""
        if qObj.TryGetProperty("instructions", out let instElem) {
            if instElem.ValueKind == JsonValueKind.String {
                instructions = instElem.GetString() ?? ""
            } else if instElem.ValueKind != JsonValueKind.Null {
                throw FormatException("Line $lineNumber: question 'instructions' must be a string.")
            }
        }

        if kind == QuestionKind.Choice {
            let optionsList = List[ChoiceOption]()
            if qObj.TryGetProperty("criteria", out let critElem) {
                if critElem.ValueKind == JsonValueKind.Object {
                    for prop in critElem.EnumerateObject() {
                        let desc string? = if prop.Value.ValueKind == JsonValueKind.String {
                            prop.Value.GetString()
                        } else if prop.Value.ValueKind == JsonValueKind.Null {
                            nil
                        } else if prop.Value.ValueKind == JsonValueKind.Object {
                            CanonicalJson.CanonicalizeJsonText(prop.Value.GetRawText())
                        } else {
                            throw FormatException(
                                "Line $lineNumber: Choice criteria description for '${prop.Name}' must be a string, object, or null."
                            )
                        }
                        optionsList.Add(ChoiceOption(prop.Name, desc))
                    }
                } else if critElem.ValueKind == JsonValueKind.Array {
                    for item in critElem.EnumerateArray() {
                        if item.ValueKind != JsonValueKind.String {
                            throw FormatException("Line $lineNumber: Choice criteria array items must be strings.")
                        }
                        optionsList.Add(ChoiceOption(item.GetString() ?? "", nil))
                    }
                } else {
                    throw FormatException("Line $lineNumber: Choice 'criteria' must be an object or array of strings.")
                }
            } else if qObj.TryGetProperty("options", out let optsElem) && optsElem.ValueKind == JsonValueKind.Array {
                for item in optsElem.EnumerateArray() {
                    if item.ValueKind == JsonValueKind.String {
                        optionsList.Add(ChoiceOption(item.GetString() ?? "", nil))
                    } else if item.ValueKind == JsonValueKind.Object && item.TryGetProperty("key", out let kElem) &&
                        kElem.ValueKind == JsonValueKind
                        .String {
                        var desc string? = nil
                        if item.TryGetProperty("description", out let dElem) && dElem.ValueKind != JsonValueKind.Null {
                            if dElem.ValueKind == JsonValueKind.String {
                                desc = dElem.GetString()
                            } else if dElem.ValueKind == JsonValueKind.Object {
                                desc = CanonicalJson.CanonicalizeJsonText(dElem.GetRawText())
                            } else {
                                throw FormatException(
                                    "Line $lineNumber: Choice option 'description' must be a string, object, or null."
                                )
                            }
                        }
                        optionsList.Add(ChoiceOption(kElem.GetString() ?? "", desc))
                    } else {
                        throw FormatException(
                            "Line $lineNumber: Choice 'options' items must be strings or objects with 'key'."
                        )
                    }
                }
            } else {
                throw FormatException("Line $lineNumber: Choice question requires 'criteria' or 'options'.")
            }

            if optionsList.Count == 0 {
                throw FormatException("Line $lineNumber: Choice question must have at least one option.")
            }
            return Question.Choice(instructions, optionsList.ToArray())
        }

        if kind == QuestionKind.Score {
            var rubricElem JsonElement
            let hasRubric = qObj.TryGetProperty("criteria", out rubricElem) || qObj.TryGetProperty(
                "rubric",
                out rubricElem
            )
            if !hasRubric || rubricElem.ValueKind != JsonValueKind.Array {
                throw FormatException("Line $lineNumber: Score question requires array 'criteria' or 'rubric'.")
            }
            let levels = List[string]()
            for item in rubricElem.EnumerateArray() {
                if item.ValueKind != JsonValueKind.String {
                    throw FormatException("Line $lineNumber: Score rubric entries must be strings.")
                }
                levels.Add(item.GetString() ?? "")
            }
            if levels.Count == 0 {
                throw FormatException("Line $lineNumber: Score rubric must not be empty.")
            }
            return Question.Score(instructions, levels.ToArray())
        }

        // Noul
        var trueCrit string? = nil
        var falseCrit string? = nil
        if qObj.TryGetProperty("criteria", out let nCrit) && nCrit.ValueKind == JsonValueKind.Object {
            if nCrit.TryGetProperty("true", out let tElem) && tElem.ValueKind == JsonValueKind.String {
                trueCrit = tElem.GetString()
            }
            if nCrit.TryGetProperty("false", out let fElem) && fElem.ValueKind == JsonValueKind.String {
                falseCrit = fElem.GetString()
            }
        }
        return Question.Noul(instructions, trueCrit, falseCrit)
    }
}

// Entry point and report formatter for 'cider-server calibrate'.
public shared class CalibrationCli {
    public func Run(
        args[]string,
        stdout TextWriter,
        stderr TextWriter,
        backendOverride ILogitBackend? = nil,
        cancellationToken CancellationToken = default(CancellationToken)
    ) int32 {
        var opts CalibrationCliOptions
        try {
            opts = CalibrationCliOptions.Parse(args)
        } catch (ex Exception) {
            stderr.WriteLine(ex.Message)
            return 1
        }

        if opts.ShowHelp {
            stdout.Write(CalibrationCliOptions.HelpText())
            return 0
        }

        var examples[]CalibrationExample
        try {
            examples = CalibrationDatasetLoader.LoadJsonlFile(opts.DatasetPath)
        } catch (ex Exception) {
            stderr.WriteLine("Failed to load calibration dataset '${opts.DatasetPath}': ${ex.Message}")
            return 1
        }

        var llamaCpp LlamaCppBackend? = nil
        try {
            let backend ILogitBackend = if let custom = backendOverride {
                custom
            } else if opts.BackendKind == "deterministic" {
                ServerBackendFactory.CreateDeterministicBackend()
            } else if opts.BackendKind == "llamacpp" {
                let targetModel = if opts.GgufOrModel.Length > 0 {
                    opts.GgufOrModel
                } else {
                    opts.ModelId
                }
                let nCtx = if opts.ContextSize > 0 {
                    uint32(opts.ContextSize)
                } else {
                    8192U
                }
                let deviceOptions = opts.BuildLlamaDeviceOptions()
                let llama = LlamaCppBackend(
                    targetModel,
                    nGpuLayers: opts.GpuLayers,
                    nCtx: nCtx,
                    device: deviceOptions,
                    enableCrossRequestPrefixCache: true,
                    maxConcurrency: 1,
                    threads: opts.Threads,
                    threadsBatch: opts.ThreadsBatch,
                    explicitConfiguration: opts.ExplicitConfig
                )
                llamaCpp = llama
                llama
            } else if opts.BackendKind == "managed" {
                let targetModel = if opts.GgufOrModel.Length > 0 {
                    opts.GgufOrModel
                } else {
                    opts.ModelId
                }
                Qwen3ManagedBackend.FromModelOrPath(
                    targetModel,
                    allowEmbeddingFastPath: true,
                    explicitConfiguration: opts.ExplicitConfig
                )
            } else {
                OllamaRawBackend(opts.OllamaUrl, explicitConfiguration: opts.ExplicitConfig)
            }

            let client = DecisionClient(backend, opts.ModelId, opts.ExplicitConfig)
            let fitOptions = opts.BuildFitOptions()
            let profile = CalibrationWorkflow.Fit(client, examples, fitOptions, cancellationToken)
            profile.SaveToFile(opts.OutputPath)
            stdout.Write(FormatMetricsReport(profile, opts.OutputPath))
            return 0
        } catch (ex Exception) {
            stderr.WriteLine("Calibration failed: ${ex.Message}")
            return 1
        } finally {
            llamaCpp?.Dispose()
        }
    }

    public func FormatMetricsReport(profile CalibrationProfile, outputPath string) string {
        let inv = CultureInfo.InvariantCulture
        let sb = StringBuilder()
        sb.AppendLine("Cider Calibration Profile (schema v${profile.SchemaVersion})")
        sb.AppendLine("  model_id:      ${profile.ModelId}")
        sb.AppendLine("  model_hash:    ${profile.ModelHash}")
        sb.AppendLine("  prompt_layout: ${profile.PromptLayout}")
        sb.AppendLine("  prompt_policy: ${CalibrationProfile.FormatPolicyName(profile.PromptPolicy)}")
        sb.AppendLine("  output:        $outputPath")
        sb.AppendLine("")
        sb.AppendLine(
            "question_id          | type   |   N |     T |   bias | acc (raw->cal) | ece (raw->cal) | brier (raw->cal) | nll (raw->cal) | auroc |  aurc | threshold (cov / sel_acc)"
        )
        sb.AppendLine(
            "---------------------+--------+-----+-------+--------+----------------+----------------+------------------+----------------+-------+-------+--------------------------"
        )

        let sortedKeys = [profile.Entries.Count]string
        var kIdx = 0
        for key, _ in profile.Entries {
            sortedKeys[kIdx] = key
            kIdx = kIdx + 1
        }
        Array.Sort(sortedKeys, StringComparer.Ordinal)

        for key in sortedKeys {
            let e = profile.Entries[key]
            let m = e.Metrics
            let qType = CalibrationProfile.FormatQuestionType(e.QuestionType)
            let biasStr = if e.QuestionType == QuestionKind.Noul {
                e.NoulLogitBias.ToString("F3", inv)
            } else if e.LabelBiases.Length > 0 {
                "vec[${e.LabelBiases.Length}]"
            } else {
                "0.000"
            }
            let threshStr = if let t = e.SuggestedConfidenceThreshold {
                let tFmt = t.ToString("G17", inv)
                let covFmt = (m.SelectiveCoverage * 100.0).ToString("F1", inv)
                let accFmt = (m.AchievedSelectiveAccuracy * 100.0).ToString("F1", inv)
                "$tFmt ($covFmt% / $accFmt%)"
            } else {
                let targetFmt = (e.TargetSelectiveAccuracy * 100.0).ToString("F1", inv)
                "none (target $targetFmt%)"
            }
            let accBeforeFmt = (m.AccuracyBefore * 100.0).ToString("F1", inv)
            let accAfterFmt = (m.AccuracyAfter * 100.0).ToString("F1", inv)
            let eceBeforeFmt = m.EceBefore.ToString("F3", inv)
            let eceAfterFmt = m.EceAfter.ToString("F3", inv)
            let brierBeforeFmt = m.BrierBefore.ToString("F3", inv)
            let brierAfterFmt = m.BrierAfter.ToString("F3", inv)
            let nllBeforeFmt = m.NllBefore.ToString("F3", inv)
            let nllAfterFmt = m.NllAfter.ToString("F3", inv)
            let tempFmt = e.Temperature.ToString("F3", inv).PadLeft(5)
            let aurocFmt = m.ErrorDetectionAuroc.ToString("F3", inv).PadLeft(5)
            let aurcFmt = m.RiskCoverageAurc.ToString("F3", inv).PadLeft(5)
            let nFmt = m.SampleCount.ToString(inv).PadLeft(3)
            let accStr = "$accBeforeFmt%->$accAfterFmt%".PadRight(14)
            let eceStr = "$eceBeforeFmt->$eceAfterFmt".PadRight(14)
            let brierStr = "$brierBeforeFmt->$brierAfterFmt".PadRight(16)
            let nllStr = "$nllBeforeFmt->$nllAfterFmt".PadRight(14)
            let row = "${key.PadRight(20)} | ${qType.PadRight(6)} | $nFmt | $tempFmt | ${biasStr.PadLeft(6)} | $accStr | $eceStr | $brierStr | $nllStr | $aurocFmt | $aurcFmt | $threshStr"
            sb.AppendLine(row)
        }
        return sb.ToString()
    }
}
