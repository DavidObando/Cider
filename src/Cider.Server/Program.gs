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
    var selfTest = false
    var enforceModelId = false
    var apiKey string? = nil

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
        } else if arg == "--api-key" && i + 1 < args.Length {
            apiKey = args[i + 1]
            i = i + 2
        } else if arg == "--enforce-model-id" {
            enforceModelId = true
            i = i + 1
        } else if arg == "--self-test" {
            selfTest = true
            i = i + 1
        } else {
            i = i + 1
        }
    }

    if selfTest && backendKind == "llamacpp" {
        if !LlamaCppInterop.IsAvailable() {
            Console.Error.WriteLine("libllama native library is not available on this machine")
            Environment.ExitCode = 1
            return
        }
        LlamaCppInterop.EnsureBackendInitialized()
    }

    let targetModel = if ggufOrModel.Length > 0 {
        ggufOrModel
    } else {
        servedModel
    }
    let backend ILogitBackend = if selfTest || backendKind == "deterministic" {
        let det = DeterministicLogitBackend()
        det.SetQuestionLogits("dept", map[string, float64]{"billing": 2.75, "tech": 0.0})
        det.SetQuestionLogits("urg", map[string, float64]{"0": 0.0, "1": 1.1, "2": 2.8})
        det.SetQuestionLogits("refund", map[string, float64]{"true": 2.95, "false": 0.0})
        det
    } else if backendKind == "llamacpp" {
        LlamaCppBackend(targetModel, nGpuLayers: -1)
    } else if backendKind == "managed" {
        Qwen3ManagedBackend.FromModelOrPath(targetModel, allowEmbeddingFastPath: true)
    } else {
        OllamaRawBackend(ollamaUrl)
    }

    let client = DecisionClient(backend, servedModel)
    using let server = SystemOneServer(client, servedModel)
    server.EnforceModelId = enforceModelId
    server.ApiKey = apiKey
    server.MaxInflight = maxInflight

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

    let actualPort = server.Start(port)
    Console.WriteLine(
        "Cider System One Server listening on http://127.0.0.1:$actualPort (model: $servedModel, backend: ${backend.Name()})"
    )
    Thread.Sleep(Timeout.Infinite)
}
