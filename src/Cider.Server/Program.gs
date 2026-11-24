package Cider.Server

import Cider
import Cider.Native
import System
import System.Collections.Generic
import System.Threading

func Main(args[]string) {
    var port = 8080
    var servedModel = "jev-1.13.0"
    var backendKind = "ollama"
    var ollamaUrl = "http://127.0.0.1:11434"
    var ggufOrModel = ""
    var maxInflight = 8
    var requestTimeoutMs = 0
    var selfTest = false
    var enforceModelId = false
    var apiKey string? = nil
    var gpuLayers = -1
    var llamaBackend = "auto"
    var llamaDevice string? = nil
    var requireGpu = false
    var listDevices = false
    var promptPolicy = PromptPolicy.PromptStructureV1
    var enablePrefixCache = true
    var prefixCacheEntries = 0
    var prefixCacheMaxMb = 0
    var fenceNonce string? = nil

    var i = 0
    while i < args.Length {
        let arg = args[i]
        if arg == "--port" && i + 1 < args.Length {
            if Int32.TryParse(args[i + 1], out let parsedPort) && parsedPort > 0 {
                port = parsedPort
            }
            i = i + 2
        } else if arg == "--model" && i + 1 < args.Length {
            servedModel = args[i + 1]
            i = i + 2
        } else if arg == "--backend" && i + 1 < args.Length {
            backendKind = args[i + 1].Trim().ToLowerInvariant()
            i = i + 2
        } else if arg == "--ollama-url" && i + 1 < args.Length {
            ollamaUrl = args[i + 1]
            i = i + 2
        } else if arg == "--gguf" && i + 1 < args.Length {
            ggufOrModel = args[i + 1]
            i = i + 2
        } else if arg == "--max-inflight" && i + 1 < args.Length {
            if Int32.TryParse(args[i + 1], out let parsedInflight) && parsedInflight > 0 {
                maxInflight = parsedInflight
            }
            i = i + 2
        } else if arg == "--request-timeout-ms" && i + 1 < args.Length {
            if Int32.TryParse(args[i + 1], out let parsedTimeoutMs) && parsedTimeoutMs > 0 {
                requestTimeoutMs = parsedTimeoutMs
            }
            i = i + 2
        } else if arg == "--api-key" && i + 1 < args.Length {
            apiKey = args[i + 1]
            i = i + 2
        } else if arg == "--gpu-layers" && i + 1 < args.Length {
            if Int32.TryParse(args[i + 1], out let parsedLayers) {
                gpuLayers = parsedLayers
            }
            i = i + 2
        } else if arg == "--llama-backend" && i + 1 < args.Length {
            llamaBackend = args[i + 1].Trim().ToLowerInvariant()
            i = i + 2
        } else if arg == "--llama-device" && i + 1 < args.Length {
            llamaDevice = args[i + 1].Trim()
            i = i + 2
        } else if arg == "--require-gpu" {
            requireGpu = true
            i = i + 1
        } else if arg == "--list-devices" {
            listDevices = true
            i = i + 1
        } else if arg == "--enforce-model-id" {
            enforceModelId = true
            i = i + 1
        } else if arg == "--policy" && i + 1 < args.Length {
            let p = args[i + 1].Trim().ToLowerInvariant()
            if p == "state-first-v1" || p == "statefirstv1" || p == "state-first" {
                promptPolicy = PromptPolicy.StateFirstV1
            } else if p == "tev1" {
                promptPolicy = PromptPolicy.Tev1
            } else if p == "decider" {
                promptPolicy = PromptPolicy.Decider
            } else if p == "v1" || p == "prompt-structure-v1" {
                promptPolicy = PromptPolicy.PromptStructureV1
            }
            i = i + 2
        } else if arg == "--no-prefix-cache" {
            enablePrefixCache = false
            i = i + 1
        } else if arg == "--prefix-cache-entries" && i + 1 < args.Length {
            if Int32.TryParse(args[i + 1], out let parsedEntries) && parsedEntries >= 0 {
                prefixCacheEntries = parsedEntries
            }
            i = i + 2
        } else if arg == "--prefix-cache-max-mb" && i + 1 < args.Length {
            if Int32.TryParse(args[i + 1], out let parsedMb) && parsedMb >= 0 {
                prefixCacheMaxMb = parsedMb
            }
            i = i + 2
        } else if arg == "--fence-nonce" && i + 1 < args.Length {
            let fn = args[i + 1].Trim()
            fenceNonce = if fn == "process" {
                CanonicalJson.GenerateFenceNonce()
            } else {
                fn
            }
            i = i + 2
        } else if arg == "--self-test" {
            selfTest = true
            i = i + 1
        } else {
            i = i + 1
        }
    }

    if listDevices || (selfTest && backendKind == "llamacpp") {
        if !LlamaCppInterop.IsAvailable() {
            Console.Error.WriteLine("libllama native library is not available on this machine")
            Environment.ExitCode = 1
            return
        }
        LlamaCppInterop.EnsureBackendInitialized()
        Console.Write(LlamaRuntime.Describe())
        var cpuDevice = false
        for d in LlamaRuntime.Devices() {
            if d.Kind == LlamaDeviceKind.Cpu {
                cpuDevice = true
            }
        }
        if !cpuDevice {
            Console.Error.WriteLine("no CPU ggml backend was registered from the bundled runtime")
            Environment.ExitCode = 1
            return
        }
        if listDevices {
            return
        }
    }

    let deviceOptions = LlamaDeviceOptions()
    deviceOptions.Backend = llamaBackend
    deviceOptions.Device = llamaDevice
    deviceOptions.GpuLayers = gpuLayers
    deviceOptions.RequireGpu = requireGpu

    let targetModel = if ggufOrModel.Length > 0 {
        ggufOrModel
    } else {
        servedModel
    }
    var llamaCpp LlamaCppBackend? = nil
    if !selfTest && backendKind == "llamacpp" {
        let llama = LlamaCppBackend(
            targetModel,
            nGpuLayers: gpuLayers,
            device: deviceOptions,
            enableCrossRequestPrefixCache: enablePrefixCache
        )
        if prefixCacheEntries > 0 {
            llama.PrefixCacheMaxEntries = prefixCacheEntries
        }
        if prefixCacheMaxMb > 0 {
            llama.PrefixCacheMaxBytes = int64(prefixCacheMaxMb) * 1024L * 1024L
        }
        llamaCpp = llama
    }
    let backend ILogitBackend = if selfTest || backendKind == "deterministic" {
        let det = DeterministicLogitBackend()
        det.SetQuestionLogits("dept", map[string, float64]{"billing": 2.75, "tech": 0.0})
        det.SetQuestionLogits("urg", map[string, float64]{"0": 0.0, "1": 1.1, "2": 2.8})
        det.SetQuestionLogits("refund", map[string, float64]{"true": 2.95, "false": 0.0})
        det
    } else if let llama = llamaCpp {
        llama
    } else if backendKind == "managed" {
        Qwen3ManagedBackend.FromModelOrPath(targetModel, allowEmbeddingFastPath: true)
    } else {
        OllamaRawBackend(ollamaUrl)
    }

    let client = DecisionClient(backend, servedModel)
    client.DefaultOptions.Policy = promptPolicy
    if let fn = fenceNonce {
        client.DefaultOptions.FenceNonce = fn
    }
    using let server = SystemOneServer(client, servedModel)
    server.EnforceModelId = enforceModelId
    server.ApiKey = apiKey
    server.MaxInflight = maxInflight
    if requestTimeoutMs > 0 {
        server.DefaultRequestTimeout = TimeSpan.FromMilliseconds(float64(requestTimeoutMs))
    }

    if selfTest {
        let sampleRequest = `{"model":"` +
            servedModel +
            `","state":"Customer charged twice on invoice #912 and requests immediate refund.","questions":{"dept":{"type":"choice","instructions":"Route the ticket to the right department.","criteria":{"billing":"Invoices, charges, and refunds","tech":"Outages and bugs"}},"urg":{"type":"score","instructions":"Rate ticket urgency.","criteria":["Low","Med","High"]},"refund":{"type":"noul","instructions":"Is the customer requesting a refund?","criteria":{"true":"Customer asks for a refund","false":"No refund requested"}}}}`
        var authHeader string? = nil
        if let key = apiKey && key.Length > 0 {
            authHeader = "Bearer " + key
        }
        let (status, _, body) = server.HandleRawRequest("POST", "/v1/systemone", authHeader, sampleRequest)
        Console.WriteLine(body)
        if status != 200 {
            Environment.ExitCode = 1
        }
        return
    }

    if let llama = llamaCpp {
        Console.WriteLine("llama.cpp placement: ${llama.Placement.Describe()}")
    }
    let actualPort = server.Start(port)
    Console.WriteLine(
        "Cider System One Server listening on http://127.0.0.1:$actualPort (model: $servedModel, backend: ${backend.Name()})"
    )
    Thread.Sleep(Timeout.Infinite)
}
