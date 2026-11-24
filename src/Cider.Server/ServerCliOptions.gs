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

    // Rejects explicit --context-size or --state-truncation flags when the chosen backend cannot count tokens.
    public func ValidateForBackend(backend ILogitBackend) {
        let hasExplicitBudget = ContextSize > 0 || StateTruncation != StateTruncationPolicy.Reject
        if hasExplicitBudget && !(backend is ITokenCountingBackend) {
            throw NotSupportedException(
                "Backend '${backend.Name()}' does not support --context-size or --state-truncation (requires an ITokenCountingBackend such as llamacpp, managed, or deterministic)"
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
    }
}
