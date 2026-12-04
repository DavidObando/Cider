package Cider.Server

import Cider
import Cider.Native
import System
import System.Collections.Generic
import System.Globalization
import System.IO
import System.Text

// Parsed CLI configuration for cider-server, using negative sentinels (-1) for omitted cache limits
// so explicit 0 values (--prefix-cache-entries 0 / --prefix-cache-max-mb 0) propagate cleanly.
public class ServerCliOptions {
    public var Port int32 = 8080
    public var SocketPath string? = nil
    public var ServedModel string = "jev-1.13.0"
    public var BackendKind string = "ollama"
    public var OllamaUrl string = "http://127.0.0.1:11434"
    public var UpstreamUrl string? = nil
    public var GgufOrModel string = ""
    public var EmbeddingGguf string? = nil
    public var EmbeddingModel string? = nil
    public var EmbeddingContextSize int32 = 0
    public var ExplicitConfig bool = false
    public var ModelExplicitlySet bool = false
    public var BackendExplicitlySet bool = false
    public var OllamaUrlExplicitlySet bool = false
    public var GgufExplicitlySet bool = false
    public var MaxInflight int32 = 8
    public var RequestTimeoutMs int32 = 0
    public var SelfTest bool = false
    public var EnforceModelId bool = false
    public var ApiKey string? = nil
    public var ApiKeyFile string? = nil
    public var ApiKeyFromStdin bool = false
    public var ApiKeyFromArgv bool = false
    public var GpuLayers int32 = -1
    public var LlamaBackend string = "auto"
    public var LlamaDevice string? = nil
    public var LlamaBackendPaths List[string] = List[string]()
    public var RequireGpu bool = false
    public var ListDevices bool = false
    public var Policy PromptPolicy = PromptPolicy.PromptStructureV1
    public var PromptLayoutName string? = nil
    public var EnablePrefixCache bool = true
    public var PrefixCacheEntries int32 = -1
    public var PrefixCacheMaxMb int32 = -1
    public var FenceNonce string? = nil
    public var ContextSize int32 = 0
    public var ContextPoolSize int32 = 1
    public var Threads int32 = 0
    public var ThreadsBatch int32 = 0
    public var ShowHelp bool = false
    public var StateTruncation StateTruncationPolicy = StateTruncationPolicy.Reject
    public var StateTruncationHeadRatio float64 = 0.5
    public var CalibrationFile string? = nil
    public var ModelHash string? = nil
    public var RequireAllQuestionsCalibrated bool = false

    // Resolves the server API key from --api-key-file, --api-key-stdin, deprecated --api-key,
    // or the CIDER_API_KEY environment variable fallback. Rejects conflicting or empty explicit secrets.
    public func ResolveApiKey(stdinReader TextReader? = nil, envLookup((string) -> string?)? = nil) string? {
        var explicitSources = 0
        if ApiKeyFile != nil {
            explicitSources = explicitSources + 1
        }
        if ApiKeyFromStdin {
            explicitSources = explicitSources + 1
        }
        if ApiKeyFromArgv {
            explicitSources = explicitSources + 1
        }
        if explicitSources > 1 {
            throw ArgumentException(
                "Conflicting API key sources: specify at most one of --api-key-file, --api-key-stdin, or --api-key"
            )
        }

        if let keyFile = ApiKeyFile {
            if string.IsNullOrWhiteSpace(keyFile) {
                throw ArgumentException("API key file path must not be empty", "ApiKeyFile")
            }
            let raw = File.ReadAllText(keyFile, Encoding.UTF8)
            let trimmed = raw.TrimEnd('\r', '\n')
            ValidateExplicitSecret(trimmed, "API key file '$keyFile'")
            ApiKey = trimmed
            return trimmed
        }

        if ApiKeyFromStdin {
            let reader = stdinReader ?? Console.In
            let line = reader.ReadLine()
            let trimmed = if let l = line {
                l.TrimEnd('\r', '\n')
            } else {
                ""
            }
            ValidateExplicitSecret(trimmed, "--api-key-stdin")
            ApiKey = trimmed
            return trimmed
        }

        if ApiKeyFromArgv {
            let raw = ApiKey ?? ""
            ValidateExplicitSecret(raw, "--api-key")
            return raw
        }

        if let existing = ApiKey && existing.Length > 0 {
            return existing
        }

        if ExplicitConfig {
            // In explicit-config mode, never read ambient CIDER_API_KEY from the environment.
            return nil
        }

        let envRaw = if let lookup = envLookup {
            lookup("CIDER_API_KEY")
        } else {
            Environment.GetEnvironmentVariable("CIDER_API_KEY")
        }
        if let envVal = envRaw {
            let trimmed = envVal.TrimEnd('\r', '\n')
            if trimmed.Length > 0 {
                ValidateExplicitSecret(trimmed, "CIDER_API_KEY")
                ApiKey = trimmed
                return trimmed
            }
        }
        return nil
    }

    private func ValidateExplicitSecret(secret string, sourceLabel string) {
        if string.IsNullOrWhiteSpace(secret) {
            throw ArgumentException("API key from $sourceLabel must not be empty")
        }
        if secret.Contains('\r') || secret.Contains('\n') {
            throw ArgumentException("API key from $sourceLabel must be a single line without CR/LF characters")
        }
    }

    public func ApplyPrefixCacheLimits(cache PrefixStateCache) {
        if PrefixCacheEntries >= 0 {
            cache.MaxEntries = PrefixCacheEntries
        }
        if PrefixCacheMaxMb >= 0 {
            cache.MaxBytes = int64(PrefixCacheMaxMb) * 1024L * 1024L
        }
    }

    public func ApplyToBackend(llama LlamaCppBackend) {
        if PrefixCacheEntries >= 0 {
            llama.PrefixCacheMaxEntries = PrefixCacheEntries
        }
        if PrefixCacheMaxMb >= 0 {
            llama.PrefixCacheMaxBytes = int64(PrefixCacheMaxMb) * 1024L * 1024L
        }
    }

    public func ApplyToDecisionOptions(options DecisionOptions) {
        options.Policy = Policy
        if let layoutName = PromptLayoutName && !string.IsNullOrWhiteSpace(layoutName) {
            options.LayoutName = layoutName
        }
        if let fn = FenceNonce {
            options.FenceNonce = fn
        } else if options.FenceNonce == nil {
            // Enable cryptographic state fencing by default with a per-process 64-bit hex nonce
            // so untrusted state is fenced while preserving cross-request KV prefix reuse.
            let generated = CanonicalJson.GenerateFenceNonce()
            FenceNonce = generated
            options.FenceNonce = generated
        }
        options.StateTruncation = StateTruncation
        options.StateTruncationHeadRatio = StateTruncationHeadRatio
        if ContextSize > 0 {
            options.MaxContextTokens = ContextSize
        }
        options.RequireAllQuestionsCalibrated = RequireAllQuestionsCalibrated
        if let mh = ModelHash && mh.Length > 0 {
            options.ExpectedModelHash = mh
        }
    }

    // Loads and validates --calibration-file onto client at server startup (fail-closed on model_hash,
    // prompt_policy, or effective prompt_layout mismatch).
    public func LoadAndValidateCalibration(client DecisionClient, backend ILogitBackend) CalibrationProfile? {
        guard let calPath = CalibrationFile && !string.IsNullOrWhiteSpace(calPath) else {
            return nil
        }
        let profile = client.LoadCalibration(calPath, ModelHash)
        client.RequireAllQuestionsCalibrated = RequireAllQuestionsCalibrated

        if profile.PromptPolicy != client.DefaultOptions.Policy {
            let expectedPol = CalibrationProfile.FormatPolicyName(profile.PromptPolicy)
            let actualPol = CalibrationProfile.FormatPolicyName(client.DefaultOptions.Policy)
            throw CalibrationMismatchException(
                CalibrationMismatchKind.PromptPolicy,
                "Calibration file '$calPath' prompt_policy '$expectedPol' does not match server --policy '$actualPol'.",
                expectedPol,
                actualPol
            )
        }

        let effectiveLayout = if let explicitLayout = client.DefaultOptions.Layout {
            explicitLayout.Name
        } else if (
            client
                .DefaultOptions
                .Policy == PromptPolicy.PromptStructureV1 ||
                client
                .DefaultOptions
                .Policy == PromptPolicy.StateFirstV1
        ) &&
            backend is IPromptLayoutProvider provider {
            provider.DetectedPromptLayout?.Name ?? PromptLayout.ChatML.Name
        } else {
            PromptLayout.ChatML.Name
        }

        if !profile.PromptLayout.Equals(effectiveLayout, StringComparison.OrdinalIgnoreCase) {
            throw CalibrationMismatchException(
                CalibrationMismatchKind.PromptLayout,
                "Calibration file '$calPath' prompt_layout '${profile.PromptLayout}' does not match server effective layout '$effectiveLayout'.",
                profile.PromptLayout,
                effectiveLayout
            )
        }

        return profile
    }

    // Builds LlamaDeviceOptions from parsed CLI options, propagating ExplicitConfig.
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

    // Enforces explicit-configuration invariants: no default backend, model, Ollama/upstream URL,
    // or Ollama tag / relative GGUF path resolution, and no silent GPU-to-CPU fallback.
    public func ValidateExplicitConfig() {
        if !ExplicitConfig || ShowHelp {
            return
        }
        if BackendExplicitlySet && !ServerCliOptions.IsKnownBackendKind(BackendKind) {
            throw ArgumentException(
                "Unknown --backend '$BackendKind' in --explicit-config mode; expected one of: llamacpp, managed, ollama, systemone, http, deterministic.",
                "backend"
            )
        }
        if !SelfTest && !ListDevices {
            if !BackendExplicitlySet {
                throw ArgumentException(
                    "--explicit-config requires an explicit --backend (llamacpp, managed, ollama, systemone, http, or deterministic)."
                )
            }
            if !ModelExplicitlySet || string.IsNullOrWhiteSpace(ServedModel) {
                throw ArgumentException("--explicit-config requires an explicit non-empty --model.")
            }
            if BackendKind == "llamacpp" || BackendKind == "managed" {
                if !GgufExplicitlySet || string.IsNullOrWhiteSpace(GgufOrModel) {
                    throw ArgumentException(
                        "--explicit-config with --backend $BackendKind requires an explicit absolute --gguf path."
                    )
                }
                if !Path.IsPathFullyQualified(GgufOrModel) {
                    throw ArgumentException(
                        "--explicit-config requires an absolute --gguf file path; Ollama tags and relative paths are disabled (got '$GgufOrModel').",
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
            } else if BackendKind == "systemone" || BackendKind == "http" {
                SystemOneHttpBackend.ResolveConfiguredEndpoint(UpstreamUrl, true)
            }
        }
        for backendPath in LlamaBackendPaths {
            if !Path.IsPathFullyQualified(backendPath) {
                throw ArgumentException(
                    "--explicit-config requires absolute paths for --llama-backend-path (got '$backendPath').",
                    "llamaBackendPath"
                )
            }
        }
        if let embPath = EmbeddingGguf {
            if !Path.IsPathFullyQualified(embPath) {
                throw ArgumentException(
                    "--explicit-config requires an absolute --embedding-gguf file path; Ollama tags and relative paths are disabled (got '$embPath').",
                    "embeddingGguf"
                )
            }
        }
        if let calPath = CalibrationFile {
            if !Path.IsPathFullyQualified(calPath) {
                throw ArgumentException(
                    "--explicit-config requires an absolute --calibration-file path (got '$calPath').",
                    "calibrationFile"
                )
            }
        }
        if (BackendKind == "llamacpp" || EmbeddingGguf != nil) && !SelfTest && !ListDevices {
            let explicitCpu = (LlamaBackend == "cpu" && LlamaDevice == nil) ||
                (GpuLayers == 0 && LlamaBackend == "auto" && LlamaDevice == nil)
            if !explicitCpu {
                RequireGpu = true
            }
        }
    }

    // Rejects backend-incompatible flags cleanly before starting the server.
    public func ValidateForBackend(backend ILogitBackend) {
        let hasExplicitBudget = ContextSize > 0 || StateTruncation != StateTruncationPolicy.Reject
        if hasExplicitBudget && !(backend is ITokenCountingBackend) {
            throw NotSupportedException(
                "Backend '${backend.Name()}' does not support --context-size or --state-truncation (requires an ITokenCountingBackend such as llamacpp, managed, or deterministic)"
            )
        }
        if EmbeddingContextSize > 0 && EmbeddingGguf == nil {
            throw NotSupportedException(
                "--embedding-context-size requires --embedding-gguf to configure a dedicated embedding model"
            )
        }
        if EmbeddingModel != nil && EmbeddingGguf == nil {
            throw NotSupportedException(
                "--embedding-model requires --embedding-gguf to configure a dedicated embedding model"
            )
        }
        let usesNativeLlama = (backend is LlamaCppBackend) ||
            (SelfTest && BackendKind == "llamacpp") ||
            EmbeddingGguf != nil
        let hasExplicitThreads = Threads > 0 || ThreadsBatch > 0
        if hasExplicitThreads && !usesNativeLlama {
            throw NotSupportedException(
                "Backend '${backend.Name()}' does not support --threads or --threads-batch (requires --backend llamacpp or --embedding-gguf)"
            )
        }
        if LlamaBackendPaths.Count > 0 && !usesNativeLlama {
            throw NotSupportedException(
                "Backend '${backend.Name()}' does not support --llama-backend-path (requires --backend llamacpp or --embedding-gguf)"
            )
        }
    }

    shared {
        public func IsKnownBackendKind(backendKind string) bool {
            return backendKind == "llamacpp" ||
                backendKind == "managed" ||
                backendKind == "ollama" ||
                backendKind == "systemone" ||
                backendKind == "http" ||
                backendKind == "deterministic"
        }

        public func Parse(args[]string) ServerCliOptions {
            let opts = ServerCliOptions()
            var i = 0
            while i < args.Length {
                let arg = args[i]
                if arg == "--port" && i + 1 < args.Length {
                    if Int32.TryParse(args[i + 1], out let parsedPort) && parsedPort > 0 {
                        opts.Port = parsedPort
                    }
                    i = i + 2
                } else if arg == "--socket" {
                    if i + 1 >= args.Length || string.IsNullOrWhiteSpace(args[i + 1]) {
                        throw ArgumentException("Missing or empty value for --socket", "socket")
                    }
                    opts.SocketPath = args[i + 1].Trim()
                    i = i + 2
                } else if arg == "--model" && i + 1 < args.Length {
                    opts.ServedModel = args[i + 1]
                    opts.ModelExplicitlySet = true
                    i = i + 2
                } else if arg == "--backend" && i + 1 < args.Length {
                    opts.BackendKind = args[i + 1].Trim().ToLowerInvariant()
                    opts.BackendExplicitlySet = true
                    i = i + 2
                } else if arg == "--ollama-url" && i + 1 < args.Length {
                    opts.OllamaUrl = args[i + 1]
                    opts.OllamaUrlExplicitlySet = true
                    i = i + 2
                } else if arg == "--upstream-url" {
                    if i + 1 >= args.Length || string.IsNullOrWhiteSpace(args[i + 1]) {
                        throw ArgumentException("Missing or empty value for --upstream-url", "upstreamUrl")
                    }
                    opts.UpstreamUrl = args[i + 1].Trim()
                    i = i + 2
                } else if arg == "--gguf" && i + 1 < args.Length {
                    opts.GgufOrModel = args[i + 1]
                    opts.GgufExplicitlySet = true
                    i = i + 2
                } else if arg == "--embedding-gguf" {
                    if i + 1 >= args.Length || string.IsNullOrWhiteSpace(args[i + 1]) {
                        throw ArgumentException("Missing or empty value for --embedding-gguf", "embeddingGguf")
                    }
                    opts.EmbeddingGguf = args[i + 1].Trim()
                    i = i + 2
                } else if arg == "--embedding-model" {
                    if i + 1 >= args.Length || string.IsNullOrWhiteSpace(args[i + 1]) {
                        throw ArgumentException("Missing or empty value for --embedding-model", "embeddingModel")
                    }
                    opts.EmbeddingModel = args[i + 1].Trim()
                    i = i + 2
                } else if arg == "--embedding-context-size" {
                    if i + 1 >= args.Length {
                        throw ArgumentOutOfRangeException(
                            "embeddingContextSize",
                            "Missing value for --embedding-context-size; expected an integer >= 1"
                        )
                    }
                    let rawEmbCtx = args[i + 1]
                    if !Int32.TryParse(
                        rawEmbCtx,
                        NumberStyles.Integer,
                        CultureInfo.InvariantCulture,
                        out let parsedEmbCtx
                    ) ||
                        parsedEmbCtx < 1 {
                        throw ArgumentOutOfRangeException(
                            "embeddingContextSize",
                            rawEmbCtx,
                            "--embedding-context-size must be an integer >= 1 (got '$rawEmbCtx')"
                        )
                    }
                    opts.EmbeddingContextSize = parsedEmbCtx
                    i = i + 2
                } else if arg == "--explicit-config" {
                    opts.ExplicitConfig = true
                    i = i + 1
                } else if arg == "--max-inflight" && i + 1 < args.Length {
                    if Int32.TryParse(args[i + 1], out let parsedInflight) && parsedInflight > 0 {
                        opts.MaxInflight = parsedInflight
                    }
                    i = i + 2
                } else if arg == "--request-timeout-ms" && i + 1 < args.Length {
                    if Int32.TryParse(args[i + 1], out let parsedTimeoutMs) && parsedTimeoutMs > 0 {
                        opts.RequestTimeoutMs = parsedTimeoutMs
                    }
                    i = i + 2
                } else if arg == "--api-key" {
                    if i + 1 >= args.Length {
                        throw ArgumentException("Missing value for --api-key", "apiKey")
                    }
                    opts.ApiKey = args[i + 1]
                    opts.ApiKeyFromArgv = true
                    i = i + 2
                } else if arg == "--api-key-file" {
                    if i + 1 >= args.Length || string.IsNullOrWhiteSpace(args[i + 1]) {
                        throw ArgumentException("Missing or empty value for --api-key-file", "apiKeyFile")
                    }
                    opts.ApiKeyFile = args[i + 1].Trim()
                    i = i + 2
                } else if arg == "--api-key-stdin" {
                    opts.ApiKeyFromStdin = true
                    i = i + 1
                } else if arg == "--gpu-layers" && i + 1 < args.Length {
                    if Int32.TryParse(args[i + 1], out let parsedLayers) {
                        opts.GpuLayers = parsedLayers
                    }
                    i = i + 2
                } else if arg == "--llama-backend" && i + 1 < args.Length {
                    opts.LlamaBackend = args[i + 1].Trim().ToLowerInvariant()
                    i = i + 2
                } else if arg == "--llama-device" && i + 1 < args.Length {
                    opts.LlamaDevice = args[i + 1].Trim()
                    i = i + 2
                } else if arg == "--llama-backend-path" {
                    if i + 1 >= args.Length || string.IsNullOrWhiteSpace(args[i + 1]) {
                        throw ArgumentException("Missing or empty value for --llama-backend-path", "llamaBackendPath")
                    }
                    opts.LlamaBackendPaths.Add(args[i + 1].Trim())
                    i = i + 2
                } else if arg == "--require-gpu" {
                    opts.RequireGpu = true
                    i = i + 1
                } else if arg == "--list-devices" {
                    opts.ListDevices = true
                    i = i + 1
                } else if arg == "--enforce-model-id" {
                    opts.EnforceModelId = true
                    i = i + 1
                } else if arg == "--policy" && i + 1 < args.Length {
                    let p = args[i + 1].Trim().ToLowerInvariant()
                    if p == "state-first-v1" || p == "statefirstv1" || p == "state-first" {
                        opts.Policy = PromptPolicy.StateFirstV1
                    } else if p == "tev1" {
                        opts.Policy = PromptPolicy.Tev1
                    } else if p == "decider" {
                        opts.Policy = PromptPolicy.Decider
                    } else if p == "v1" || p == "prompt-structure-v1" {
                        opts.Policy = PromptPolicy.PromptStructureV1
                    }
                    i = i + 2
                } else if arg == "--layout" || arg == "--prompt-layout" {
                    if i + 1 >= args.Length || string.IsNullOrWhiteSpace(args[i + 1]) {
                        throw ArgumentException("Missing or empty value for $arg", "promptLayout")
                    }
                    let rawLayout = args[i + 1].Trim()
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
                } else if arg == "--no-prefix-cache" {
                    opts.EnablePrefixCache = false
                    i = i + 1
                } else if arg == "--prefix-cache-entries" && i + 1 < args.Length {
                    if Int32.TryParse(args[i + 1], out let parsedEntries) && parsedEntries >= 0 {
                        opts.PrefixCacheEntries = parsedEntries
                    }
                    i = i + 2
                } else if arg == "--prefix-cache-max-mb" && i + 1 < args.Length {
                    if Int32.TryParse(args[i + 1], out let parsedMb) && parsedMb >= 0 {
                        opts.PrefixCacheMaxMb = parsedMb
                    }
                    i = i + 2
                } else if arg == "--fence-nonce" {
                    if i + 1 >= args.Length {
                        throw ArgumentException("Missing value for --fence-nonce", "fenceNonce")
                    }
                    let fn = args[i + 1].Trim()
                    if fn.Equals("process", StringComparison.OrdinalIgnoreCase) {
                        opts.FenceNonce = CanonicalJson.GenerateFenceNonce()
                    } else if fn.Equals("auto", StringComparison.OrdinalIgnoreCase) {
                        opts.FenceNonce = "auto"
                    } else if fn.Equals("none", StringComparison.OrdinalIgnoreCase) {
                        opts.FenceNonce = ""
                    } else if CanonicalJson.IsValidFenceNonce(fn) {
                        opts.FenceNonce = fn
                    } else {
                        throw ArgumentException(
                            "Invalid --fence-nonce '$fn'; expected process, auto, none, or 1..64 ASCII [A-Za-z0-9_-] characters",
                            "fenceNonce"
                        )
                    }
                    i = i + 2
                } else if (arg == "--context-size" || arg == "--n-ctx") && i + 1 < args.Length {
                    if Int32.TryParse(args[i + 1], out let parsedCtx) && parsedCtx > 0 {
                        opts.ContextSize = parsedCtx
                    }
                    i = i + 2
                } else if arg == "--context-pool-size" || arg == "--concurrency" {
                    if i + 1 >= args.Length {
                        throw ArgumentOutOfRangeException(
                            "contextPoolSize",
                            "Missing value for $arg; expected an integer >= 1"
                        )
                    }
                    let rawPool = args[i + 1]
                    if !Int32.TryParse(
                        rawPool,
                        NumberStyles.Integer,
                        CultureInfo.InvariantCulture,
                        out let parsedPool
                    ) ||
                        parsedPool < 1 {
                        throw ArgumentOutOfRangeException(
                            "contextPoolSize",
                            rawPool,
                            "$arg must be an integer >= 1 (got '$rawPool')"
                        )
                    }
                    opts.ContextPoolSize = parsedPool
                    i = i + 2
                } else if arg == "--threads" {
                    if i + 1 >= args.Length {
                        throw ArgumentOutOfRangeException(
                            "threads",
                            "Missing value for --threads; expected an integer >= 1"
                        )
                    }
                    let rawThreads = args[i + 1]
                    if !Int32.TryParse(
                        rawThreads,
                        NumberStyles.Integer,
                        CultureInfo.InvariantCulture,
                        out let parsedThreads
                    ) ||
                        parsedThreads < 1 {
                        throw ArgumentOutOfRangeException(
                            "threads",
                            rawThreads,
                            "--threads must be an integer >= 1 (got '$rawThreads')"
                        )
                    }
                    opts.Threads = parsedThreads
                    i = i + 2
                } else if arg == "--threads-batch" {
                    if i + 1 >= args.Length {
                        throw ArgumentOutOfRangeException(
                            "threadsBatch",
                            "Missing value for --threads-batch; expected an integer >= 1"
                        )
                    }
                    let rawThreadsBatch = args[i + 1]
                    if !Int32.TryParse(
                        rawThreadsBatch,
                        NumberStyles.Integer,
                        CultureInfo.InvariantCulture,
                        out let parsedThreadsBatch
                    ) ||
                        parsedThreadsBatch < 1 {
                        throw ArgumentOutOfRangeException(
                            "threadsBatch",
                            rawThreadsBatch,
                            "--threads-batch must be an integer >= 1 (got '$rawThreadsBatch')"
                        )
                    }
                    opts.ThreadsBatch = parsedThreadsBatch
                    i = i + 2
                } else if arg == "--help" || arg == "-h" {
                    opts.ShowHelp = true
                    i = i + 1
                } else if arg == "--state-truncation" && i + 1 < args.Length {
                    let pol = args[i + 1].Trim().ToLowerInvariant()
                    if pol == "middle" || pol == "keep-head-and-tail" || pol == "truncate-middle" {
                        opts.StateTruncation = StateTruncationPolicy.KeepHeadAndTail
                    } else if pol == "head" || pol == "keep-head" {
                        opts.StateTruncation = StateTruncationPolicy.KeepHead
                    } else if pol == "tail" || pol == "keep-tail" {
                        opts.StateTruncation = StateTruncationPolicy.KeepTail
                    } else if pol == "reject" {
                        opts.StateTruncation = StateTruncationPolicy.Reject
                    }
                    i = i + 2
                } else if arg == "--state-truncation-head-ratio" && i + 1 < args.Length {
                    if Double.TryParse(
                        args[i + 1],
                        NumberStyles.Float,
                        CultureInfo.InvariantCulture,
                        out let parsedRatio
                    ) &&
                        !Double.IsNaN(parsedRatio) {
                        opts.StateTruncationHeadRatio = Math.Clamp(parsedRatio, 0.0, 1.0)
                    }
                    i = i + 2
                } else if arg == "--calibration-file" {
                    if i + 1 >= args.Length || string.IsNullOrWhiteSpace(args[i + 1]) {
                        throw ArgumentException("Missing or empty value for --calibration-file", "calibrationFile")
                    }
                    opts.CalibrationFile = args[i + 1].Trim()
                    i = i + 2
                } else if arg == "--model-hash" {
                    if i + 1 >= args.Length || string.IsNullOrWhiteSpace(args[i + 1]) {
                        throw ArgumentException("Missing or empty value for --model-hash", "modelHash")
                    }
                    let rawHash = args[i + 1].Trim()
                    if !CalibrationProfile.IsValidSha256Hex(rawHash) {
                        throw ArgumentException(
                            "--model-hash must be a 64-character lowercase SHA-256 hex digest (got '$rawHash').",
                            "modelHash"
                        )
                    }
                    opts.ModelHash = rawHash
                    i = i + 2
                } else if arg == "--require-all-calibrated" {
                    opts.RequireAllQuestionsCalibrated = true
                    i = i + 1
                } else if arg == "--self-test" {
                    opts.SelfTest = true
                    i = i + 1
                } else {
                    i = i + 1
                }
            }

            var keySources = 0
            if opts.ApiKeyFile != nil {
                keySources = keySources + 1
            }
            if opts.ApiKeyFromStdin {
                keySources = keySources + 1
            }
            if opts.ApiKeyFromArgv {
                keySources = keySources + 1
            }
            if keySources > 1 {
                throw ArgumentException(
                    "Conflicting API key sources: specify at most one of --api-key-file, --api-key-stdin, or --api-key"
                )
            }

            opts.ValidateExplicitConfig()
            return opts
        }

        public func HelpText() string -> `Usage: cider-server [options]
       cider-server calibrate [calibrate-options]

Subcommands:
  calibrate                        Fit per-question calibration parameters from a labeled JSONL dataset
                                   and write a versioned JSON calibration profile (run 'cider-server calibrate --help')

Server options:
  --port N                         HTTP port to listen on over 127.0.0.1 (default: 8080)
  --socket PATH                    Listen on a user-only Unix domain socket (Linux/macOS, 0600) or
                                   current-user Windows named pipe instead of TCP loopback
  --model NAME                     Served model identifier (default: jev-1.13.0)
  --backend KIND                   Backend: ollama | llamacpp | managed | systemone | deterministic (default: ollama)
  --ollama-url URL                 Ollama base URL (default: http://127.0.0.1:11434)
  --upstream-url URL               Upstream /v1/systemone URL when --backend systemone
  --gguf PATH_OR_TAG               GGUF file path or Ollama model tag for llamacpp/managed
  --embedding-gguf PATH_OR_TAG     Optional dedicated GGUF path or Ollama tag for POST /v1/embeddings
                                   (when omitted, /v1/embeddings uses the active backend if supported)
  --embedding-model NAME           Optional served model ID for POST /v1/embeddings when --embedding-gguf is set
                                   (defaults to --model; advertised in GET /v1/models when distinct)
  --embedding-context-size N       Context window in tokens for --embedding-gguf (default: --context-size or 2048)
  --explicit-config                Disable all ambient env vars (CIDER_API_KEY, CIDER_LLAMA_*, GGML_BACKEND_PATH,
                                   OLLAMA_MODELS), require explicit absolute --gguf or --ollama-url/--upstream-url,
                                   require explicit --backend and --model, and disable silent GPU-to-CPU fallback
  --max-inflight N                 Maximum concurrent HTTP requests (default: 8)
  --request-timeout-ms N           Default per-request timeout in ms (default: 0, disabled)
  --api-key-file PATH              Read Bearer API key from a file (trims trailing CR/LF)
  --api-key-stdin                  Read Bearer API key as a single line from stdin
  --api-key KEY                    (Deprecated: visible in argv) Optional Bearer API key
                                   Fallback env var: CIDER_API_KEY
  --enforce-model-id               Reject requests whose model field does not match --model
  --self-test                      Run built-in smoke test and exit
  -h, --help                       Show this help message and exit

llama.cpp backend options:
  --gpu-layers N                   GPU layers to offload (-1 = all, 0 = CPU only; default: -1)
  --llama-backend NAME             auto | cpu | vulkan | cuda | metal (default: auto)
  --llama-device DEVICES           Comma-separated ggml device names (e.g. Vulkan1)
  --llama-backend-path PATH        Explicit path to an external ggml backend module or directory
                                   (repeatable; e.g. /path/to/libggml-cuda.so from llama.cpp b12977)
  --require-gpu                    Fail instead of falling back to CPU
  --list-devices                   Print registered ggml backends/devices and exit
  --context-pool-size N            Independent llama_context slots sharing one model (alias: --concurrency; default: 1)
  --threads N                      CPU threads per context for decoding/generation (llama.cpp n_threads; >= 1)
  --threads-batch N                CPU threads per context for prompt/batch processing (llama.cpp n_threads_batch; >= 1)

Prompt, cache, and budgeting options:
  --policy NAME                    v1 | state-first-v1 | tev1 | decider (default: v1)
  --layout NAME                    Prompt layout (alias: --prompt-layout): auto | chatml | llama3 |
                                   gemma | phi3 | mistral (default: auto — detected from GGUF metadata)
  --fence-nonce VALUE              process | auto | none | <token> (default: per-process random 64-bit hex)
  --no-prefix-cache                Disable cross-request prefix state reuse
  --prefix-cache-entries N         Max hybrid/recurrent prefix snapshots (0 disables)
  --prefix-cache-max-mb N          Max hybrid/recurrent prefix cache size in MiB (0 disables)
  --context-size N                 Context window token budget (alias: --n-ctx; default: 8192 for llamacpp)
  --state-truncation POLICY        reject | middle | head | tail (default: reject)
  --state-truncation-head-ratio R  Fraction of state kept at head under middle truncation (0..1; default: 0.5)
  --calibration-file PATH          Versioned JSON calibration profile to validate at startup and apply per question_id
  --model-hash SHA256              Explicit 64-char lowercase SHA-256 hex model hash for --calibration-file verification
                                   (required for backends without IModelIdentityProvider; verified against backend if supported)
  --require-all-calibrated         Reject requests containing any question_id absent from --calibration-file
`
    }
}
