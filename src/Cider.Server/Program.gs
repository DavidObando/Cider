package Cider.Server

import Cider
import Cider.Native
import System
import System.Collections.Generic
import System.IO
import System.Runtime.InteropServices
import System.Threading

func Main(args[]string) {
    if args.Length > 0 && args[0] == "calibrate" {
        let subArgs = [args.Length - 1]string
        Array.Copy(args, 1, subArgs, 0, subArgs.Length)
        Environment.ExitCode = CalibrationCli.Run(subArgs, Console.Out, Console.Error)
        return
    }

    var opts ServerCliOptions
    try {
        opts = ServerCliOptions.Parse(args)
    } catch (ex ArgumentException) {
        Console.Error.WriteLine(ex.Message)
        Environment.ExitCode = 1
        return
    }

    if opts.ShowHelp {
        Console.Write(ServerCliOptions.HelpText())
        return
    }

    try {
        opts.ResolveApiKey()
    } catch (ex ArgumentException) {
        Console.Error.WriteLine(ex.Message)
        Environment.ExitCode = 1
        return
    } catch (ex IOException) {
        Console.Error.WriteLine("Failed to read API key: ${ex.Message}")
        Environment.ExitCode = 1
        return
    }

    if opts.ApiKeyFromArgv {
        Console.Error.WriteLine(
            "Warning: --api-key exposes the secret in process listings (argv) and is deprecated; prefer --api-key-file, --api-key-stdin, or CIDER_API_KEY."
        )
    }

    if opts.ListDevices || (opts.SelfTest && opts.BackendKind == "llamacpp") {
        let extraPaths = opts.LlamaBackendPaths.ToArray()
        if opts.ExplicitConfig {
            try {
                // Keeps persistent native stderr suppression active across Describe(), Devices(),
                // RegisteredBackends(), and BackendLoadErrors().
                LlamaRuntime.Initialize(explicitConfiguration: true, extraBackendPaths: extraPaths)
            } catch (ex Exception) {
                Console.Error.WriteLine(ex.Message)
                Environment.ExitCode = 1
                return
            }
        } else {
            if !LlamaCppInterop.IsAvailable() {
                Console.Error.WriteLine("libllama native library is not available on this machine")
                Environment.ExitCode = 1
                return
            }
            try {
                LlamaCppInterop.EnsureBackendInitialized(false, nil, extraPaths, false)
            } catch (ex Exception) {
                Console.Error.WriteLine(ex.Message)
                Environment.ExitCode = 1
                return
            }
        }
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
        if opts.ListDevices {
            return
        }
    }

    let deviceOptions = opts.BuildLlamaDeviceOptions()

    let targetModel = if opts.GgufOrModel.Length > 0 {
        opts.GgufOrModel
    } else {
        opts.ServedModel
    }
    var llamaCpp LlamaCppBackend? = nil
    if !opts.SelfTest && opts.BackendKind == "llamacpp" {
        let nCtx = if opts.ContextSize > 0 {
            uint32(opts.ContextSize)
        } else {
            8192U
        }
        let llama = LlamaCppBackend(
            targetModel,
            nGpuLayers: opts.GpuLayers,
            nCtx: nCtx,
            device: deviceOptions,
            enableCrossRequestPrefixCache: opts.EnablePrefixCache,
            maxConcurrency: opts.ContextPoolSize,
            threads: opts.Threads,
            threadsBatch: opts.ThreadsBatch,
            explicitConfiguration: opts.ExplicitConfig
        )
        opts.ApplyToBackend(llama)
        llamaCpp = llama
    }
    let backend ILogitBackend = if opts.SelfTest || opts.BackendKind == "deterministic" {
        ServerBackendFactory.CreateDeterministicBackend()
    } else if let llama = llamaCpp {
        llama
    } else if opts.BackendKind == "managed" {
        Qwen3ManagedBackend.FromModelOrPath(
            targetModel,
            allowEmbeddingFastPath: true,
            explicitConfiguration: opts.ExplicitConfig
        )
    } else if opts.BackendKind == "systemone" || opts.BackendKind == "http" {
        SystemOneHttpBackend(
            endpointUrl: opts.UpstreamUrl,
            explicitConfiguration: opts.ExplicitConfig,
            defaultModel: opts.ServedModel
        )
    } else {
        OllamaRawBackend(opts.OllamaUrl, explicitConfiguration: opts.ExplicitConfig)
    }

    try {
        opts.ValidateForBackend(backend)
    } catch (ex NotSupportedException) {
        Console.Error.WriteLine(ex.Message)
        Environment.ExitCode = 1
        return
    }

    var dedicatedEmbedder LlamaEmbedder? = nil
    if !opts.SelfTest {
        if let embGguf = opts.EmbeddingGguf {
            let embNCtx = if opts.EmbeddingContextSize > 0 {
                uint32(opts.EmbeddingContextSize)
            } else if opts.ContextSize > 0 {
                uint32(opts.ContextSize)
            } else {
                2048U
            }
            dedicatedEmbedder = LlamaEmbedder(
                embGguf,
                nGpuLayers: opts.GpuLayers,
                nCtx: embNCtx,
                device: deviceOptions,
                threads: opts.Threads,
                threadsBatch: opts.ThreadsBatch,
                explicitConfiguration: opts.ExplicitConfig
            )
        }
    }

    let client = DecisionClient(backend, opts.ServedModel, opts.ExplicitConfig)
    opts.ApplyToDecisionOptions(client.DefaultOptions)

    var loadedCalibration CalibrationProfile? = nil
    try {
        loadedCalibration = opts.LoadAndValidateCalibration(client, backend)
    } catch (ex Exception) {
        Console.Error.WriteLine("Failed to load calibration profile: ${ex.Message}")
        dedicatedEmbedder?.Dispose()
        llamaCpp?.Dispose()
        Environment.ExitCode = 1
        return
    }

    using let server = SystemOneServer(client, opts.ServedModel)
    if let embedder = dedicatedEmbedder {
        server.EmbeddingBackend = embedder
        if let embModel = opts.EmbeddingModel && embModel.Length > 0 {
            server.EmbeddingModelId = embModel
        }
    }
    server.EnforceModelId = opts.EnforceModelId
    server.ApiKey = opts.ApiKey
    server.MaxInflight = opts.MaxInflight
    if opts.RequestTimeoutMs > 0 {
        server.DefaultRequestTimeout = TimeSpan.FromMilliseconds(float64(opts.RequestTimeoutMs))
    }

    try {
        if opts.SelfTest {
            let sampleRequest = `{"model":"` +
                opts.ServedModel +
                `","state":"Customer charged twice on invoice #912 and requests immediate refund.","questions":{"dept":{"type":"choice","instructions":"Route the ticket to the right department.","criteria":{"billing":"Invoices, charges, and refunds","tech":"Outages and bugs"}},"urg":{"type":"score","instructions":"Rate ticket urgency.","criteria":["Low","Med","High"]},"refund":{"type":"noul","instructions":"Is the customer requesting a refund?","criteria":{"true":"Customer asks for a refund","false":"No refund requested"}}}}`
            var authHeader string? = nil
            if let key = opts.ApiKey && key.Length > 0 {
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
            let effectiveLayout = client.DefaultOptions.Layout?.Name ?? llama.DetectedPromptLayout?.Name ?? "chatml"
            Console.WriteLine("llama.cpp placement: ${llama.DescribeDiagnostics()} (layout: $effectiveLayout)")
        }
        if let embedder = dedicatedEmbedder {
            Console.WriteLine("llama.cpp embedder: ${embedder.DescribeDiagnostics()}")
        }
        if let cal = loadedCalibration {
            Console.WriteLine(
                "Loaded calibration profile: ${opts.CalibrationFile} (entries: ${cal.Entries.Count}, model_hash: ${cal.ModelHash[.. 12]}...)"
            )
        }

        try {
            if let sockPath = opts.SocketPath {
                let bound = server.StartSocket(sockPath)
                let scheme = if OperatingSystem.IsWindows() {
                    "pipe"
                } else {
                    "unix"
                }
                Console.WriteLine(
                    "Cider System One Server listening on ${scheme}://$bound (model: ${opts.ServedModel}, backend: ${backend.Name()})"
                )
            } else {
                let actualPort = server.Start(opts.Port)
                Console.WriteLine(
                    "Cider System One Server listening on http://127.0.0.1:$actualPort (model: ${opts.ServedModel}, backend: ${backend.Name()})"
                )
            }
        } catch (ex Exception) {
            Console.Error.WriteLine("Failed to start server: ${ex.Message}")
            Environment.ExitCode = 1
            return
        }

        using let shutdownEvent = ManualResetEventSlim(false)
        Console.CancelKeyPress += (_, e) -> {
            e.Cancel = true
            shutdownEvent.Set()
        }
        using let sigTermReg = PosixSignalRegistration.Create(
            PosixSignal.SIGTERM,
            ctx -> {
                ctx.Cancel = true
                shutdownEvent.Set()
            }
        )
        AppDomain.CurrentDomain.ProcessExit += (_, _) -> {
            server.Stop()
        }
        shutdownEvent.Wait()
        server.Stop()
    } finally {
        dedicatedEmbedder?.Dispose()
        llamaCpp?.Dispose()
    }
}
