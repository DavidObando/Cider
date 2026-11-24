package Cider.Server

import Cider
import Cider.Native
import System
import System.Globalization

// Parsed CLI configuration for cider-server, using negative sentinels (-1) for omitted cache limits
// so explicit 0 values (--prefix-cache-entries 0 / --prefix-cache-max-mb 0) propagate cleanly.
public class ServerCliOptions {
    public var Port int32 = 8080
    public var ServedModel string = "jev-1.13.0"
    public var BackendKind string = "ollama"
    public var OllamaUrl string = "http://127.0.0.1:11434"
    public var GgufOrModel string = ""
    public var MaxInflight int32 = 8
    public var RequestTimeoutMs int32 = 0
    public var SelfTest bool = false
    public var EnforceModelId bool = false
    public var ApiKey string? = nil
    public var GpuLayers int32 = -1
    public var LlamaBackend string = "auto"
    public var LlamaDevice string? = nil
    public var RequireGpu bool = false
    public var ListDevices bool = false
    public var Policy PromptPolicy = PromptPolicy.PromptStructureV1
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
        if let fn = FenceNonce {
            options.FenceNonce = fn
        }
        options.StateTruncation = StateTruncation
        options.StateTruncationHeadRatio = StateTruncationHeadRatio
        if ContextSize > 0 {
            options.MaxContextTokens = ContextSize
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
        let hasExplicitThreads = Threads > 0 || ThreadsBatch > 0
        if hasExplicitThreads && !(backend is LlamaCppBackend) && !(SelfTest && BackendKind == "llamacpp") {
            throw NotSupportedException(
                "Backend '${backend.Name()}' does not support --threads or --threads-batch (requires --backend llamacpp)"
            )
        }
    }

    shared {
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
                } else if arg == "--model" && i + 1 < args.Length {
                    opts.ServedModel = args[i + 1]
                    i = i + 2
                } else if arg == "--backend" && i + 1 < args.Length {
                    opts.BackendKind = args[i + 1].Trim().ToLowerInvariant()
                    i = i + 2
                } else if arg == "--ollama-url" && i + 1 < args.Length {
                    opts.OllamaUrl = args[i + 1]
                    i = i + 2
                } else if arg == "--gguf" && i + 1 < args.Length {
                    opts.GgufOrModel = args[i + 1]
                    i = i + 2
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
                } else if arg == "--api-key" && i + 1 < args.Length {
                    opts.ApiKey = args[i + 1]
                    i = i + 2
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
                } else if arg == "--fence-nonce" && i + 1 < args.Length {
                    let fn = args[i + 1].Trim()
                    opts.FenceNonce = if fn == "process" {
                        CanonicalJson.GenerateFenceNonce()
                    } else {
                        fn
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
                } else if arg == "--self-test" {
                    opts.SelfTest = true
                    i = i + 1
                } else {
                    i = i + 1
                }
            }
            return opts
        }

        public func HelpText() string -> `Usage: cider-server [options]

Server options:
  --port N                         HTTP port to listen on (default: 8080)
  --model NAME                     Served model identifier (default: jev-1.13.0)
  --backend KIND                   Backend: ollama | llamacpp | managed | deterministic (default: ollama)
  --ollama-url URL                 Ollama base URL (default: http://127.0.0.1:11434)
  --gguf PATH_OR_TAG               GGUF file path or Ollama model tag for llamacpp/managed
  --max-inflight N                 Maximum concurrent HTTP requests (default: 8)
  --request-timeout-ms N           Default per-request timeout in ms (default: 0, disabled)
  --api-key KEY                    Optional Bearer API key
  --enforce-model-id               Reject requests whose model field does not match --model
  --self-test                      Run built-in smoke test and exit
  -h, --help                       Show this help message and exit

llama.cpp backend options:
  --gpu-layers N                   GPU layers to offload (-1 = all, 0 = CPU only; default: -1)
  --llama-backend NAME             auto | cpu | vulkan | cuda | metal (default: auto)
  --llama-device DEVICES           Comma-separated ggml device names (e.g. Vulkan1)
  --require-gpu                    Fail instead of falling back to CPU
  --list-devices                   Print registered ggml backends/devices and exit
  --context-pool-size N            Independent llama_context slots sharing one model (alias: --concurrency; default: 1)
  --threads N                      CPU threads per context for decoding/generation (llama.cpp n_threads; >= 1)
  --threads-batch N                CPU threads per context for prompt/batch processing (llama.cpp n_threads_batch; >= 1)

Prompt, cache, and budgeting options:
  --policy NAME                    v1 | state-first-v1 | tev1 | decider (default: v1)
  --fence-nonce VALUE              process | <hex> | auto
  --no-prefix-cache                Disable cross-request prefix state reuse
  --prefix-cache-entries N         Max hybrid/recurrent prefix snapshots (0 disables)
  --prefix-cache-max-mb N          Max hybrid/recurrent prefix cache size in MiB (0 disables)
  --context-size N                 Context window token budget (alias: --n-ctx; default: 8192 for llamacpp)
  --state-truncation POLICY        reject | middle | head | tail (default: reject)
  --state-truncation-head-ratio R  Fraction of state kept at head under middle truncation (0..1; default: 0.5)
`
    }
}
