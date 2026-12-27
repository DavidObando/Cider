package Cider.Bench

import Cider
import Cider.Native
import System
import System.Collections.Generic
import System.Diagnostics
import System.IO
import System.Net.Http

// Holds latency percentiles and throughput statistics for a microbenchmark or live run.
public data class LatencyStats(
    Iterations int32,
    TotalMs float64,
    MeanUs float64,
    P50Us float64,
    P95Us float64,
    P99Us float64,
    OpsPerSec float64
)

// Holds SelectiveLmHead K-row vs full-vocabulary benchmark metrics for one GGML quantization type.
public data class LmHeadBenchRow(
    QuantType string,
    RowBytes int64,
    K4LatencyUs float64,
    FullVocabLatencyMs float64,
    SpeedupFactor float64
)

// Holds pre-calibration vs post-calibration metrics on the 20-item calibration suite.
public data class CalibrationBenchResult(
    ItemCount int32,
    Accuracy float64,
    FittedTemperature float64,
    PreNll float64,
    PostNll float64,
    PreEce float64,
    PostEce float64,
    PreBrier float64,
    PostBrier float64,
    PreAuroc float64,
    PostAuroc float64,
    PreAurc float64,
    PostAurc float64
)

// Holds discovered local GGUF model metadata.
public data class DiscoveredModelInfo(
    ModelTag string,
    ResolvedPath string?,
    FileSizeMb float64,
    Architecture string,
    EmbeddingDim int32,
    VocabSize int32
)

// Holds live model evaluation accuracy and latency results across the 12-question System One battery.
public data class LiveBenchmarkSummary(
    BackendName string,
    ModelName string,
    Status string,
    ChoiceCorrect int32,
    ChoiceTotal int32,
    NoulCorrect int32,
    NoulTotal int32,
    Return12dProb float64,
    Return45dProb float64,
    ScoreMae float64,
    SingleP50Ms float64,
    SingleP95Ms float64,
    FanOut3QMs float64,
    FanOutInputTokens int32,
    FanOutCachedTokens int32
)

// Curated Choice benchmark item.
public class ChoiceBenchItem {
    public var Id string = ""
    public var StateText string = ""
    public var Instructions string = ""
    public var Options[]ChoiceOption = []ChoiceOption{}
    public var GoldKey string = ""

    public init(id string, stateText string, instructions string, goldKey string, options ...ChoiceOption) {
        Id = id
        StateText = stateText
        Instructions = instructions
        GoldKey = goldKey
        Options = options
    }
}

// Curated Score benchmark item.
public class ScoreBenchItem {
    public var Id string = ""
    public var StateText string = ""
    public var Instructions string = ""
    public var Rubric[]string = []string{}
    public var TargetScore float64 = 0.0

    public init(id string, stateText string, instructions string, targetScore float64, rubric ...string) {
        Id = id
        StateText = stateText
        Instructions = instructions
        TargetScore = targetScore
        Rubric = rubric
    }
}

// Curated Noul benchmark item.
public class NoulBenchItem {
    public var Id string = ""
    public var StateText string = ""
    public var Instructions string = ""
    public var TrueCriterion string = ""
    public var FalseCriterion string = ""
    public var ExpectedTrue bool = false

    public init(
        id string,
        stateText string,
        instructions string,
        trueCriterion string,
        falseCriterion string,
        expectedTrue bool
    ) {
        Id = id
        StateText = stateText
        Instructions = instructions
        TrueCriterion = trueCriterion
        FalseCriterion = falseCriterion
        ExpectedTrue = expectedTrue
    }
}

func PrintBenchUsage() {
    Console.WriteLine("Cider.Bench — Reproducible Benchmark, Calibration, and Evidence Harness")
    Console.WriteLine()
    Console.WriteLine("Evidence Suites (one-command reproducible reporting):")
    Console.WriteLine("  --suite evidence|perf|quality|injection|all")
    Console.WriteLine("  --gguf <path|ollama-tag>       GGUF model file path or Ollama tag (default: qwen3:0.6b)")
    Console.WriteLine("  --backend llamacpp|deterministic")
    Console.WriteLine("                                 Backend mode (use deterministic for weight-free CI smoke runs)")
    Console.WriteLine("  --llama-backend auto|cpu|vulkan|cuda|metal")
    Console.WriteLine("  --llama-device <name>          Specific ggml device name (e.g. Vulkan1, CUDA0)")
    Console.WriteLine("  --gpu-layers <N>               Override GPU layer offload (-1 = all, 0 = CPU)")
    Console.WriteLine(
        "  --threads <N>                  CPU threads per context slot (0 = llama.cpp default, capped at the core count)"
    )
    Console.WriteLine(
        "  --threads-batch <N>            CPU batch threads per context slot (0 = llama.cpp default, capped at the core count)"
    )
    Console.WriteLine("  --context-pool-size <N>        Concurrent llama_context pool slots (default: 1)")
    Console.WriteLine("  --layout <name>                Override prompt layout (e.g. chatml, llama3, gemma, auto)")
    Console.WriteLine("  --state-lengths <csv>          Target state token lengths (default: 128,512,1024,2048)")
    Console.WriteLine("  --iterations <N>               Timed iterations per state length (default: 7)")
    Console.WriteLine("  --markdown <path>              Write reproducible Markdown report to file")
    Console.WriteLine("  --json <path>                  Write machine-readable JSON report to file")
    Console.WriteLine()
    Console.WriteLine("Qwen4-35B-A3B validation (not part of --suite all):")
    Console.WriteLine("  --suite qwen4 --gguf <absolute path>   Real decisions, embeddings, greedy and MTP")
    Console.WriteLine("  --gen-tokens N --prefill-tokens N     Output tokens (64), extra prompt tokens (0)")
    Console.WriteLine("  --workload story|code                Lighthouse story (default) or C# binary search")
    Console.WriteLine("  --draft-max N --require-mtp           Draft cap (4); optionally fail if no NextN head")
    Console.WriteLine("  --dflash-model <absolute path>        Compare a separate DFlash2 draft GGUF")
    Console.WriteLine("  --kv-offload-dir <absolute directory> Compare greedy with KV offload")
    Console.WriteLine()
    Console.WriteLine("Legacy / Decoding Modes:")
    Console.WriteLine(
        "  --decoding <model.gguf>        Run token generation, grammar, and snapshot/rollback benchmarks"
    )
    Console.WriteLine(
        "  --speculative <model.gguf>     Decode rate with and without speculative decoding (MTP head, or --draft-model <gguf>; --draft-max N, --gen-tokens N)"
    )
    Console.WriteLine(
        "  --embedding-batch <model.gguf> Compare per-row vs multi-sequence embedding throughput (--embedding-rows, --embedding-rounds)"
    )
    Console.WriteLine("  --skip-live | --micro-only     Run only core pipeline + SelectiveLmHead microbenchmarks")
    Console.WriteLine("  --native | --all-models        Include additional live backends in default mode")
}

func WriteFileEnsuringDirectory(path string, content string) {
    let dir = Path.GetDirectoryName(Path.GetFullPath(path))
    if let d = dir && d.Length > 0 {
        Directory.CreateDirectory(d)
    }
    File.WriteAllText(path, content)
}

func Main(args[]string) {
    try {
        RunBench(args)
    } catch (e Exception) when Array.IndexOf(args, "qwen4") >= 0 {
        Console.Error.WriteLine("FAIL qwen4: ${e.Message}")
        Environment.ExitCode = 1
    }
}

func RunBench(args[]string) {
    let evidenceOpts = EvidenceMath.ParseCliArgs(args)
    if evidenceOpts.ShowHelp {
        PrintBenchUsage()
        return
    }

    var skipLive = false
    var forceNative = false
    var runAllModels = false
    var decodingModel = ""
    var embeddingBatchModel = ""
    var embeddingRows = 32
    var embeddingRounds = 15
    var embeddingThreads = 0
    var decodingGpuLayers = 0
    var decodingBackend = "auto"
    var decodingDevice string? = nil
    var speculativeModel = ""
    var draftModel string? = nil

    for i in 0 ... args.Length {
        let arg = args[i]
        if arg == "--decoding" && i + 1 < args.Length {
            decodingModel = args[i + 1]
        } else if arg == "--speculative" && i + 1 < args.Length {
            speculativeModel = args[i + 1]
        } else if arg == "--draft-model" && i + 1 < args.Length {
            draftModel = args[i + 1]
        } else if arg == "--embedding-batch" && i + 1 < args.Length {
            embeddingBatchModel = args[i + 1]
        } else if arg == "--embedding-rows" && i + 1 < args.Length {
            embeddingRows = Int32.Parse(args[i + 1])
        } else if arg == "--embedding-rounds" && i + 1 < args.Length {
            embeddingRounds = Math.Max(1, Int32.Parse(args[i + 1]))
        } else if arg == "--threads" && i + 1 < args.Length {
            embeddingThreads = Int32.Parse(args[i + 1])
        } else if arg == "--gpu-layers" && i + 1 < args.Length {
            decodingGpuLayers = Int32.Parse(args[i + 1])
        } else if arg == "--llama-backend" && i + 1 < args.Length {
            decodingBackend = args[i + 1]
        } else if arg == "--llama-device" && i + 1 < args.Length {
            decodingDevice = args[i + 1]
        } else if arg == "--skip-live" || arg == "--micro-only" {
            skipLive = true
        } else if arg == "--native" {
            forceNative = true
        } else if arg == "--all-models" {
            runAllModels = true
        }
    }

    if embeddingBatchModel.Length > 0 {
        let device = LlamaDeviceOptions()
        device.Backend = decodingBackend
        device.Device = decodingDevice
        device.GpuLayers = decodingGpuLayers
        EmbeddingBatchBench.Run(embeddingBatchModel, device, embeddingRows, embeddingRounds, embeddingThreads)
        return
    }

    if speculativeModel.Length > 0 {
        let device = LlamaDeviceOptions()
        device.Backend = decodingBackend
        device.Device = decodingDevice
        device.GpuLayers = decodingGpuLayers
        SpeculativeBench.Run(speculativeModel, device, evidenceOpts.DraftMax, evidenceOpts.GenTokens, draftModel, nil)
        return
    }

    if decodingModel.Length > 0 {
        let device = LlamaDeviceOptions()
        device.Backend = decodingBackend
        device.Device = decodingDevice
        device.GpuLayers = decodingGpuLayers
        DecodingBench.Run(decodingModel, device)
        return
    }

    if evidenceOpts.IsEvidenceMode {
        if evidenceOpts.RunLegacyMicro {
            Console.WriteLine("# Cider Legacy Core Microbenchmarks")
            Console.WriteLine()
            let (
                fanOutStats,
                singleStats,
                allocPerReqBytes,
                allocPerDecisionBytes,
                dotRowAllocBytes,
                k4ProjAllocBytes
            ) = RunCorePipelineAndAllocationBenchmarks()
            let lmHeadRows = RunSelectiveLmHeadBenchmarks()
            Console.WriteLine(
                "- 1-Question `Decide` (`DeterministicLogitBackend`): p50 `${FmtF2(singleStats.P50Us)} us`, p95 `${FmtF2(singleStats.P95Us)} us`, alloc `${allocPerDecisionBytes} B/dec`"
            )
            Console.WriteLine(
                "- 5-Question Fan-Out: p50 `${FmtF2(fanOutStats.P50Us)} us`, alloc `${allocPerReqBytes} B/req`; `DotRow` `${dotRowAllocBytes} B/dec`, `ComputeCandidateLogits` `${k4ProjAllocBytes} B/call`"
            )
            for row in lmHeadRows {
                Console.WriteLine(
                    "- `SelectiveLmHead` `${row.QuantType}`: K=4 `${FmtF2(row.K4LatencyUs)} us` vs Full `${FmtF2(row.FullVocabLatencyMs)} ms` (`${FmtF0(row.SpeedupFactor)}x`)"
                )
            }
            Console.WriteLine()
        }

        let report = EvidenceRunner.Run(evidenceOpts)
        for row in report.Validation {
            if row.Status == "FAIL" {
                Environment.ExitCode = 1
            }
        }
        let md = EvidenceReporter.RenderMarkdown(report)
        Console.Write(md)

        if let mdPath = evidenceOpts.MarkdownOutputPath && mdPath.Length > 0 {
            WriteFileEnsuringDirectory(mdPath, md)
            Console.Error.WriteLine("Wrote Markdown evidence report to $mdPath")
        }
        if let jsonPath = evidenceOpts.JsonOutputPath && jsonPath.Length > 0 {
            let json = EvidenceReporter.RenderJson(report)
            WriteFileEnsuringDirectory(jsonPath, json)
            Console.Error.WriteLine("Wrote JSON evidence report to $jsonPath")
        }
        return
    }

    Console.WriteLine("# Cider Benchmark & Calibration Harness")
    Console.WriteLine()
    Console.WriteLine(
        "Runtime: .NET ${Environment.Version} | OS: ${Environment.OSVersion} | Cores: ${Environment.ProcessorCount}"
    )
    Console.WriteLine()

    // =========================================================================
    // SUITE 1: Core Microbenchmarks & Zero-Allocation Verification (< 2s)
    // =========================================================================
    let suite1Start = Stopwatch.GetTimestamp()
    Console.WriteLine("## Suite 1: Core Microbenchmarks & Calibration Verification")
    Console.WriteLine()

    let (
        fanOutStats,
        singleStats,
        allocPerReqBytes,
        allocPerDecisionBytes,
        dotRowAllocBytes,
        k4ProjAllocBytes
    ) = RunCorePipelineAndAllocationBenchmarks()
    let lmHeadRows = RunSelectiveLmHeadBenchmarks()
    let calResult = RunTemperatureCalibrationBenchmark()
    let suite1ElapsedMs = ElapsedMilliseconds(suite1Start, Stopwatch.GetTimestamp())

    Console.WriteLine("### 1.1 PromptPlanner + DecisionClient Throughput & Managed Heap Allocation")
    Console.WriteLine()
    Console.WriteLine(
        "| Benchmark Workload | Iterations | p50 Latency | p95 Latency | p99 Latency | Throughput | Heap Allocated |"
    )
    Console.WriteLine("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    Console.WriteLine(
        "| 1-Question `Decide` (`Choice`) | ${singleStats.Iterations} | ${FmtF2(singleStats.P50Us)} us | ${FmtF2(singleStats.P95Us)} us | ${FmtF2(singleStats.P99Us)} us | ${FmtF0(singleStats.OpsPerSec)} dec/s | ${allocPerDecisionBytes} B/dec |"
    )
    let fanOutDecisionsPerSec = fanOutStats.OpsPerSec * 5.0
    let fanOutBytesPerQuestion = allocPerReqBytes / 5L
    Console.WriteLine(
        "| 5-Question Fan-Out (`Choice`+`Score`+`Noul`) | ${fanOutStats.Iterations} | ${FmtF2(fanOutStats.P50Us)} us | ${FmtF2(fanOutStats.P95Us)} us | ${FmtF2(fanOutStats.P99Us)} us | ${FmtF0(fanOutDecisionsPerSec)} dec/s (${FmtF0(fanOutStats.OpsPerSec)} req/s) | ${allocPerReqBytes} B/req (${fanOutBytesPerQuestion} B/dec) |"
    )
    Console.WriteLine(
        "| `SelectiveLmHead.DotRow` (4 rows, `d=2048`) | 4,000 | — | — | — | — | ${dotRowAllocBytes} B/dec |"
    )
    Console.WriteLine(
        "| `SelectiveLmHead.ComputeCandidateLogits` (`K=4`) | 2,000 | — | — | — | — | ${k4ProjAllocBytes} B/call |"
    )
    Console.WriteLine()

    Console.WriteLine(
        "### 1.2 Selective K-Row LM Head vs Full-Vocabulary Projection (`d = 2048`, `vocab = 151,936`, `K = 4`)"
    )
    Console.WriteLine()
    Console.WriteLine(
        "| Quantization | Row Stride | Selective `K = 4` (us) | Full Vocab `151,936` (ms) | Selective Speedup |"
    )
    Console.WriteLine("| --- | ---: | ---: | ---: | ---: |")
    for i in 0 ... lmHeadRows.Length {
        let row = lmHeadRows[i]
        Console.WriteLine(
            "| `${row.QuantType}` | ${row.RowBytes} B | ${FmtF2(row.K4LatencyUs)} us | ${FmtF2(row.FullVocabLatencyMs)} ms | **${FmtF0(row.SpeedupFactor)}x** |"
        )
    }
    Console.WriteLine()

    Console.WriteLine("### 1.3 Temperature Calibration (`DecisionMath.FitTemperature`, 10-Train / 10-Test Split)")
    Console.WriteLine()
    let nllDeltaPct = PctChange(calResult.PreNll, calResult.PostNll)
    let eceDeltaPct = PctChange(calResult.PreEce, calResult.PostEce)
    let brierDeltaPct = PctChange(calResult.PreBrier, calResult.PostBrier)
    Console.WriteLine(
        "- **Calibration Dataset**: 20 4-option items (10 train / ${calResult.ItemCount} held-out test, Held-Out Top-1 Accuracy = ${FmtF1(calResult.Accuracy * 100.0)}%)"
    )
    Console.WriteLine(
        "- **Fitted Temperature (`T*`)**: `${FmtF4(calResult.FittedTemperature)}` (grid + golden-section search over `[0.05, 5.0]` on 10-item train split)"
    )
    Console.WriteLine()
    Console.WriteLine(
        "| Metric | Pre-Calibration (`T = 1.0000`) | Post-Calibration (`T* = ${FmtF4(calResult.FittedTemperature)}`) | Relative Change |"
    )
    Console.WriteLine("| --- | ---: | ---: | ---: |")
    Console.WriteLine(
        "| Negative Log-Likelihood (`NLL`) | ${FmtF4(calResult.PreNll)} | **${FmtF4(calResult.PostNll)}** | ${FmtSignedPct(nllDeltaPct)} |"
    )
    Console.WriteLine(
        "| Expected Calibration Error (`ECE`) | ${FmtF4(calResult.PreEce)} | **${FmtF4(calResult.PostEce)}** | ${FmtSignedPct(eceDeltaPct)} |"
    )
    Console.WriteLine(
        "| Brier Score (`BrierScore`) | ${FmtF4(calResult.PreBrier)} | **${FmtF4(calResult.PostBrier)}** | ${FmtSignedPct(brierDeltaPct)} |"
    )
    Console.WriteLine(
        "| Error-Detection `AUROC` (rank-invariant) | ${FmtF4(calResult.PreAuroc)} | **${FmtF4(calResult.PostAuroc)}** | 0.0% |"
    )
    Console.WriteLine(
        "| Risk-Coverage `AURC` (rank-invariant) | ${FmtF4(calResult.PreAurc)} | **${FmtF4(calResult.PostAurc)}** | 0.0% |"
    )
    Console.WriteLine()
    Console.WriteLine("_Suite 1 completed in ${FmtF1(suite1ElapsedMs)} ms._")
    Console.WriteLine()

    // =========================================================================
    // SUITE 2: Live Model Discovery, Quality & Multi-Question Latency Benchmark
    // =========================================================================
    Console.WriteLine("## Suite 2: Live Model Quality & Multi-Question Latency Benchmark")
    Console.WriteLine()

    let candidateModels = []string{"qwen3:0.6b", "tev1:0.8b", "qwen3-coder:30b", "qwen3.8:27b"}
    let discovered = DiscoverLocalModels(candidateModels)
    let ollamaOnline = CheckOllamaDaemonAvailable("http://127.0.0.1:11434")
    let llamaNativeAvailable = LlamaCppInterop.IsAvailable()

    let ollamaStatus = if ollamaOnline {
        "Online"
    } else {
        "Offline"
    }
    let llamaStatus = if llamaNativeAvailable {
        "Available"
    } else {
        "Not Found"
    }

    Console.WriteLine("### 2.1 Local GGUF Blob & Runtime Discovery")
    Console.WriteLine()
    Console.WriteLine("- **Ollama HTTP Daemon (`127.0.0.1:11434`)**: $ollamaStatus")
    Console.WriteLine("- **`libllama` Native P/Invoke (`LlamaCppInterop.IsAvailable()`)**: $llamaStatus")
    Console.WriteLine()
    Console.WriteLine("| Model Tag | Local GGUF Blob | Size (MB) | Architecture | Embedding Dim (`d`) | Vocab Size |")
    Console.WriteLine("| --- | --- | ---: | --- | ---: | ---: |")
    for i in 0 ... discovered.Length {
        let info = discovered[i]
        if let path = info.ResolvedPath {
            let shortBlob = Path.GetFileName(path)
            let shortDisplay = if shortBlob.Length > 22 {
                shortBlob[.. 22] + "..."
            } else {
                shortBlob
            }
            Console.WriteLine(
                "| `${info.ModelTag}` | `${shortDisplay}` | ${FmtF1(info.FileSizeMb)} MB | `${info.Architecture}` | ${info.EmbeddingDim} | ${info.VocabSize} |"
            )
        } else {
            Console.WriteLine("| `${info.ModelTag}` | _Not installed_ | — | — | — | — |")
        }
    }
    Console.WriteLine()

    if skipLive {
        Console.WriteLine("_Live model evaluation skipped (`--skip-live`)._")
        return
    }

    let liveSummaries = List[LiveBenchmarkSummary]()

    // 1. Evaluate via OllamaRawBackend if Ollama daemon is reachable
    if ollamaOnline {
        let ollamaModels = if runAllModels {
            []string{"qwen3:0.6b", "tev1:0.8b", "qwen3-coder:30b"}
        } else {
            []string{"qwen3:0.6b", "tev1:0.8b"}
        }

        for i in 0 ... ollamaModels.Length {
            let modelTag = ollamaModels[i]
            if OllamaBlobResolver.TryResolveGgufPath(modelTag) != nil {
                let summary = RunLiveBatteryWithOllama(modelTag)
                liveSummaries.Add(summary)
            }
        }
    }

    // 2. Evaluate via Qwen3ManagedBackend on resolved qwen3:0.6b GGUF blob (zero external dependencies)
    if let qwen06Path = OllamaBlobResolver.TryResolveGgufPath("qwen3:0.6b") {
        let managedSummary = RunLiveBatteryWithManagedGguf("qwen3:0.6b", qwen06Path)
        liveSummaries.Add(managedSummary)
    }

    // 3. Evaluate via LlamaCppBackend (in-process Metal GGUF via libllama) if --native or available
    if forceNative || llamaNativeAvailable {
        if let qwen06Path = OllamaBlobResolver.TryResolveGgufPath("qwen3:0.6b") {
            let nativeSummary = RunLiveBatteryWithLlamaCpp("qwen3:0.6b", qwen06Path)
            liveSummaries.Add(nativeSummary)
        }
    }

    Console.WriteLine("### 2.2 12-Question System One Quality & Fan-Out Latency Summary")
    Console.WriteLine()
    if liveSummaries.Count == 0 {
        Console.WriteLine("_No live local models were available to execute Suite 2._")
    } else {
        Console.WriteLine(
            "| Backend | Model | Status | `Choice` Acc | `Noul` Acc | Return 12d vs 45d `P(true)` | `Score` MAE | 1-Q p50 / p95 (ms) | 3-Q Fan-Out (ms) | Cached / Input Toks |"
        )
        Console.WriteLine("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for i in 0 ... liveSummaries.Count {
            let s = liveSummaries[i]
            if s.Status == "OK" {
                let choicePct = (float64(s.ChoiceCorrect) / float64(Math.Max(1, s.ChoiceTotal))) * 100.0
                let noulPct = (float64(s.NoulCorrect) / float64(Math.Max(1, s.NoulTotal))) * 100.0
                Console.WriteLine(
                    "| `${s.BackendName}` | `${s.ModelName}` | OK | ${s.ChoiceCorrect}/${s.ChoiceTotal} (${FmtF0(choicePct)}%) | ${s.NoulCorrect}/${s.NoulTotal} (${FmtF0(noulPct)}%) | ${FmtF2(s.Return12dProb)} vs ${FmtF2(s.Return45dProb)} | ${FmtF2(s.ScoreMae)} | ${FmtF1(s.SingleP50Ms)} / ${FmtF1(s.SingleP95Ms)} ms | ${FmtF1(s.FanOut3QMs)} ms | ${s.FanOutCachedTokens} / ${s.FanOutInputTokens} |"
                )
            } else {
                Console.WriteLine("| `${s.BackendName}` | `${s.ModelName}` | ${s.Status} | — | — | — | — | — | — | — |")
            }
        }
    }
    Console.WriteLine()
}

// =============================================================================
// Suite 1 Implementation: Pipeline Throughput, SelectiveLmHead, & Calibration
// =============================================================================

func RunCorePipelineAndAllocationBenchmarks()(
    fanOutStats LatencyStats,
    singleStats LatencyStats,
    allocPerReqBytes int64,
    allocPerSingleBytes int64,
    dotRowAllocBytes int64,
    k4ProjAllocBytes int64
) {
    let backend = DeterministicLogitBackend()
    backend.SetQuestionLogits(
        "route",
        map[string, float64]{"billing": 4.2, "technical": 1.1, "sales": 0.3, "compliance": -0.8}
    )
    backend.SetQuestionLogits("tier", map[string, float64]{"enterprise": 3.8, "growth": 1.4, "free": -0.5})
    backend.SetQuestionLogits("urgency", map[string, float64]{"0": -1.2, "1": 0.4, "2": 2.1, "3": 4.5})
    backend.SetQuestionLogits("sentiment", map[string, float64]{"0": 3.4, "1": 1.8, "2": -0.2, "3": -1.5})
    backend.SetQuestionLogits("sla_breach", map[string, float64]{"true": 3.6, "false": -0.9})

    let client = DecisionClient(backend, "jev-latest")

    let stateText = "Enterprise account #99210 reported checkout API 503 errors lasting 42 minutes during peak traffic and requested an immediate SLA credit review."
    let singleReq = DecisionRequest.Create(
        "jev-latest",
        stateText,
        NamedQuestion(
            "route",
            Question.Choice(
                "Route this ticket to the primary owning team.",
                ChoiceOption("billing", "Invoices, charges, and SLA credits"),
                ChoiceOption("technical", "Outages, API errors, and latency"),
                ChoiceOption("sales", "New contracts and renewals"),
                ChoiceOption("compliance", "Audit logs and legal requests")
            )
        )
    )

    let fanOutReq = DecisionRequest.Create(
        "jev-latest",
        stateText,
        NamedQuestion(
            "route",
            Question.Choice(
                "Route this ticket to the primary owning team.",
                ChoiceOption("billing", "Invoices, charges, and SLA credits"),
                ChoiceOption("technical", "Outages, API errors, and latency"),
                ChoiceOption("sales", "New contracts and renewals"),
                ChoiceOption("compliance", "Audit logs and legal requests")
            )
        ),
        NamedQuestion(
            "tier",
            Question.ChoiceFromKeys("Identify the customer subscription tier.", "enterprise", "growth", "free")
        ),
        NamedQuestion(
            "urgency",
            Question.Score(
                "Rate operational urgency from 0 (routine) to 3 (critical).",
                "Routine inquiry",
                "Standard queue",
                "High priority",
                "Critical production impact"
            )
        ),
        NamedQuestion(
            "sentiment",
            Question.Score(
                "Rate customer frustration from 0 (angry) to 3 (delighted).",
                "Angry or blocked",
                "Frustrated",
                "Neutral",
                "Delighted"
            )
        ),
        NamedQuestion(
            "sla_breach",
            Question.Noul(
                "Does this incident qualify for an Enterprise SLA review?",
                "Enterprise customer experienced production API unavailability.",
                "No production outage or non-Enterprise tier."
            )
        )
    )

    // Warmup
    for i in 0 ... 100 {
        let _ = client.Decide(singleReq)
        let _ = client.Decide(fanOutReq)
    }

    // Measure 1-question latency
    let singleIters = 1500
    let singleSamplesUs = [singleIters]float64
    let singleStart = Stopwatch.GetTimestamp()
    for i in 0 ... singleIters {
        let t0 = Stopwatch.GetTimestamp()
        let _ = client.Decide(singleReq)
        let t1 = Stopwatch.GetTimestamp()
        singleSamplesUs[i] = ElapsedMicroseconds(t0, t1)
    }
    let singleTotalMs = ElapsedMilliseconds(singleStart, Stopwatch.GetTimestamp())
    let computedSingleStats = ComputeLatencyStats(singleSamplesUs, singleTotalMs)

    // Measure 5-question fan-out latency
    let fanOutIters = 1500
    let fanOutSamplesUs = [fanOutIters]float64
    let fanOutStart = Stopwatch.GetTimestamp()
    for i in 0 ... fanOutIters {
        let t0 = Stopwatch.GetTimestamp()
        let _ = client.Decide(fanOutReq)
        let t1 = Stopwatch.GetTimestamp()
        fanOutSamplesUs[i] = ElapsedMicroseconds(t0, t1)
    }
    let fanOutTotalMs = ElapsedMilliseconds(fanOutStart, Stopwatch.GetTimestamp())
    let computedFanOutStats = ComputeLatencyStats(fanOutSamplesUs, fanOutTotalMs)

    // Measure managed heap bytes allocated per decision using GC.GetAllocatedBytesForCurrentThread()
    let allocRuns = 200
    let singleAllocBefore = GC.GetAllocatedBytesForCurrentThread()
    for i in 0 ... allocRuns {
        let _ = client.Decide(singleReq)
    }
    let singleAllocAfter = GC.GetAllocatedBytesForCurrentThread()
    let perSingleBytes = (singleAllocAfter - singleAllocBefore) / int64(allocRuns)

    let fanOutAllocBefore = GC.GetAllocatedBytesForCurrentThread()
    for i in 0 ... allocRuns {
        let _ = client.Decide(fanOutReq)
    }
    let fanOutAllocAfter = GC.GetAllocatedBytesForCurrentThread()
    let perFanOutReqBytes = (fanOutAllocAfter - fanOutAllocBefore) / int64(allocRuns)

    // Verify zero heap allocation for SelectiveLmHead.DotRow hot path
    let embdDim = 2048
    let rowStride = SelectiveLmHead.GetRowByteStride(embdDim, GgmlType.Q8_0)
    let weightBuf = [int32(rowStride * 8L)]uint8
    InitializeNormalFp16Pattern(weightBuf)
    let hidden = [embdDim]float32
    for i in 0 ... embdDim {
        hidden[i] = 0.015625F
    }
    let candidateIds = []int32{0, 1, 2, 3}

    // Warmup DotRow & ComputeCandidateLogits
    var sink = 0.0F
    for i in 0 ... 50 {
        sink = sink + SelectiveLmHead.DotRow(weightBuf, 0L, embdDim, GgmlType.Q8_0, hidden)
        let _ = SelectiveLmHead.ComputeCandidateLogits(weightBuf, embdDim, GgmlType.Q8_0, hidden, candidateIds)
    }

    let dotBefore = GC.GetAllocatedBytesForCurrentThread()
    for i in 0 ... 1000 {
        for k in 0 ... 4 {
            let offset = int64(k) * rowStride
            sink = sink + SelectiveLmHead.DotRow(weightBuf, offset, embdDim, GgmlType.Q8_0, hidden)
        }
    }
    let dotAfter = GC.GetAllocatedBytesForCurrentThread()
    let dotBytesPerDecision = (dotAfter - dotBefore) / 1000L

    let projBefore = GC.GetAllocatedBytesForCurrentThread()
    for i in 0 ... 1000 {
        let logits = SelectiveLmHead.ComputeCandidateLogits(weightBuf, embdDim, GgmlType.Q8_0, hidden, candidateIds)
        sink = sink + float32(logits[0])
    }
    let projAfter = GC.GetAllocatedBytesForCurrentThread()
    let projBytesPerCall = (projAfter - projBefore) / 1000L

    if sink == -999999.0F {
        Console.WriteLine(sink)
    }

    return computedFanOutStats,
    computedSingleStats,
    perFanOutReqBytes,
    perSingleBytes,
    dotBytesPerDecision,
    projBytesPerCall
}

func RunSelectiveLmHeadBenchmarks()[]LmHeadBenchRow {
    let embdDim = 2048
    let fullVocabSize = 151936
    let physicalRows = 256
    let maxRowBytes = SelectiveLmHead.GetRowByteStride(embdDim, GgmlType.F32)
    let weightBytes = [int32(maxRowBytes * int64(physicalRows))]uint8
    InitializeNormalFp16Pattern(weightBytes)

    let hidden = [embdDim]float32
    for i in 0 ... embdDim {
        hidden[i] = float32((i % 17) - 8) * 0.03125F
    }

    let k4TokenIds = []int32{17, 64, 128, 211}
    let fullVocabTokenIds = [fullVocabSize]int32
    for i in 0 ... fullVocabSize {
        fullVocabTokenIds[i] = i & 255
    }

    let quantTypes = []GgmlType{GgmlType.F32, GgmlType.F16, GgmlType.Q8_0, GgmlType.Q4_0}
    let quantNames = []string{"F32", "F16", "Q8_0", "Q4_0"}
    let results = [quantTypes.Length]LmHeadBenchRow

    for qIdx in 0 ... quantTypes.Length {
        let qType = quantTypes[qIdx]
        let qName = quantNames[qIdx]
        let stride = SelectiveLmHead.GetRowByteStride(embdDim, qType)

        // Warmup K = 4
        for w in 0 ... 100 {
            let _ = SelectiveLmHead.ComputeCandidateLogits(weightBytes, embdDim, qType, hidden, k4TokenIds)
        }

        // Timed K = 4 (1,000 iterations)
        let k4Iters = 1000
        let k4Start = Stopwatch.GetTimestamp()
        for it in 0 ... k4Iters {
            let _ = SelectiveLmHead.ComputeCandidateLogits(weightBytes, embdDim, qType, hidden, k4TokenIds)
        }
        let k4TotalUs = ElapsedMicroseconds(k4Start, Stopwatch.GetTimestamp())
        let k4AvgUs = k4TotalUs / float64(k4Iters)

        // Timed Full-Vocab 151,936 rows
        let fullStart = Stopwatch.GetTimestamp()
        let _ = SelectiveLmHead.ComputeCandidateLogits(weightBytes, embdDim, qType, hidden, fullVocabTokenIds)
        let fullMs = ElapsedMilliseconds(fullStart, Stopwatch.GetTimestamp())
        let fullUs = fullMs * 1000.0
        let speedup = if k4AvgUs > 0.0 {
            fullUs / k4AvgUs
        } else {
            1.0
        }

        results[qIdx] = LmHeadBenchRow(qName, stride, k4AvgUs, fullMs, speedup)
    }

    return results
}

func RunTemperatureCalibrationBenchmark() CalibrationBenchResult {
    // 20-item 4-option calibration benchmark split into a 10-item train set (for FitTemperature)
    // and a 10-item held-out test set (for reporting pre/post NLL, ECE, and BrierScore).
    let logitRows = [][]float64{
        // Train split (10 items: 7 correct + 3 overconfident rank-2 boundary cases)
        []float64{4.50, 1.40, -0.30, -1.10},
        []float64{0.80, 4.10, 1.20, -0.70},
        []float64{3.90, 2.20, 0.40, -0.90},
        []float64{-0.40, 1.60, 4.30, 0.50},
        []float64{1.10, -0.60, 1.70, 4.00},
        []float64{4.20, 1.80, 0.10, -0.80},
        []float64{1.90, 3.80, 0.60, -0.50},
        []float64{3.80, 2.30, 0.40, -0.80},
        []float64{2.10, 3.70, 0.60, -0.50},
        []float64{0.40, 2.20, 3.90, 0.30},
        // Held-out test split (10 items: 8 correct + 2 overconfident rank-2 boundary cases)
        []float64{-0.20, 1.30, 4.40, 0.90},
        []float64{0.50, -0.40, 1.50, 4.10},
        []float64{3.70, 2.10, 0.30, -0.60},
        []float64{1.50, 4.00, 0.80, -0.40},
        []float64{0.20, 1.90, 3.90, 0.70},
        []float64{-0.50, 0.90, 1.80, 4.20},
        []float64{4.10, 1.70, -0.10, -0.90},
        []float64{1.60, 3.90, 0.50, -0.70},
        []float64{-0.30, 0.70, 2.40, 3.80},
        []float64{3.60, 2.20, 0.50, -0.40}
    }

    let goldIndices = []int32{
        // Train gold indices (items 0..9)
        0,
        1,
        0,
        2,
        3,
        0,
        1,
        1,
        0,
        1,
        // Held-out test gold indices (items 10..19)
        2,
        3,
        0,
        1,
        2,
        3,
        0,
        1,
        2,
        1
    }

    let trainCount = 10
    let testCount = logitRows.Length - trainCount

    let trainLogits = [trainCount][]float64
    let trainGold = [trainCount]int32
    for i in 0 ... trainCount {
        trainLogits[i] = logitRows[i]
        trainGold[i] = goldIndices[i]
    }

    let testLogits = [testCount][]float64
    let testGold = [testCount]int32
    for i in 0 ... testCount {
        testLogits[i] = logitRows[trainCount + i]
        testGold[i] = goldIndices[trainCount + i]
    }

    let fittedTemp = DecisionMath.FitTemperature(trainLogits, trainGold, 0.05, 5.0, 200)

    let preGoldProbs = [testCount]float64
    let preConfs = [testCount]float64
    let postGoldProbs = [testCount]float64
    let postConfs = [testCount]float64
    let correct = [testCount]bool
    var numCorrect = 0

    for i in 0 ... testCount {
        let preProbs = DecisionMath.Softmax(testLogits[i], 1.0)
        let postProbs = DecisionMath.Softmax(testLogits[i], fittedTemp)
        let gold = testGold[i]

        preGoldProbs[i] = preProbs[gold]
        postGoldProbs[i] = postProbs[gold]

        let (predIdx, preTop) = DecisionMath.TopProbability(preProbs)
        let (_, postTop) = DecisionMath.TopProbability(postProbs)

        preConfs[i] = preTop
        postConfs[i] = postTop
        let isHit = predIdx == gold
        correct[i] = isHit
        if isHit {
            numCorrect = numCorrect + 1
        }
    }

    let preNll = DecisionMath.NegativeLogLikelihood(preGoldProbs)
    let postNll = DecisionMath.NegativeLogLikelihood(postGoldProbs)
    let preEce = DecisionMath.ExpectedCalibrationError(preConfs, correct, 5)
    let postEce = DecisionMath.ExpectedCalibrationError(postConfs, correct, 5)
    let preBrier = DecisionMath.BrierScore(preConfs, correct)
    let postBrier = DecisionMath.BrierScore(postConfs, correct)
    let preAuroc = DecisionMath.ErrorDetectionAuroc(preConfs, correct)
    let postAuroc = DecisionMath.ErrorDetectionAuroc(postConfs, correct)
    let preAurc = DecisionMath.RiskCoverageAurc(preConfs, correct)
    let postAurc = DecisionMath.RiskCoverageAurc(postConfs, correct)
    let accuracy = float64(numCorrect) / float64(testCount)

    return CalibrationBenchResult(
        testCount,
        accuracy,
        fittedTemp,
        preNll,
        postNll,
        preEce,
        postEce,
        preBrier,
        postBrier,
        preAuroc,
        postAuroc,
        preAurc,
        postAurc
    )
}

// =============================================================================
// Suite 2 Implementation: Model Discovery & 12-Question Live Battery
// =============================================================================

func DiscoverLocalModels(modelTags[]string)[]DiscoveredModelInfo {
    let list = [modelTags.Length]DiscoveredModelInfo
    for i in 0 ... modelTags.Length {
        let tag = modelTags[i]
        let resolved = OllamaBlobResolver.TryResolveGgufPath(tag)
        if let path = resolved {
            var sizeMb = 0.0
            var arch = "unknown"
            var embd = 0
            var vocab = 0
            try {
                let fi = FileInfo(path)
                sizeMb = float64(fi.Length) / (1024.0 * 1024.0)
                using let gguf = GgufFile.FromFile(path, false)
                arch = gguf.GetArchitecture()
                embd = gguf.GetEmbeddingLength()
                vocab = gguf.GetVocabSize()
            } catch (Exception) {
                // Keep file path and size if GGUF header metadata parsing fails

            }
            list[i] = DiscoveredModelInfo(tag, path, sizeMb, arch, embd, vocab)
        } else {
            list[i] = DiscoveredModelInfo(tag, nil, 0.0, "-", 0, 0)
        }
    }
    return list
}

func CheckOllamaDaemonAvailable(baseUrl string) bool {
    try {
        using let http = HttpClient()
        http.Timeout = TimeSpan.FromSeconds(2.0)
        let url = baseUrl.TrimEnd('/') + "/api/tags"
        using let req = HttpRequestMessage(HttpMethod.Get, url)
        using let resp = http.Send(req)
        return int32(resp.StatusCode) >= 200 && int32(resp.StatusCode) < 300
    } catch (Exception) {
        return false
    }
}

func BuildChoiceBattery()[]ChoiceBenchItem {
    return []ChoiceBenchItem{
        ChoiceBenchItem(
            "choice_support_route",
            "Customer ticket #88412: 'I was charged $$49.99 twice on my Visa ending in 4012 for my March renewal. Please refund the duplicate charge and send an updated receipt.'",
            "Select the primary support department that should handle this ticket.",
            "billing",
            ChoiceOption("billing", "Invoices, duplicate charges, refunds, and payment methods"),
            ChoiceOption("technical", "Software bugs, crashes, and API integration errors"),
            ChoiceOption("sales", "Enterprise custom pricing and seat expansion"),
            ChoiceOption("security", "Vulnerability disclosures and account compromise")
        ),
        ChoiceBenchItem(
            "choice_incident_sev",
            "PagerAlert: Primary PostgreSQL cluster in us-east-1 is unreachable. Checkout and login endpoints are returning HTTP 503 for 100% of production traffic.",
            "Classify the operational incident severity level.",
            "sev1_critical",
            ChoiceOption("sev1_critical", "Complete production outage affecting all users"),
            ChoiceOption("sev2_major", "Partial degradation with workaround available"),
            ChoiceOption("sev3_minor", "Minor non-blocking bug in an internal tool"),
            ChoiceOption("sev4_cosmetic", "Visual alignment or documentation typo")
        ),
        ChoiceBenchItem(
            "choice_pr_review",
            "Pull Request #419 diff summary: Fixed two broken links in docs/GETTING_STARTED.md and corrected a spelling typo in README.md. 0 code files changed.",
            "Classify the change risk category for this pull request.",
            "docs_only",
            ChoiceOption("security_sensitive", "Authentication, cryptography, or permission changes"),
            ChoiceOption("breaking_api", "Incompatible public API signature modification"),
            ChoiceOption("schema_migration", "Database table or index DDL migration"),
            ChoiceOption("docs_only", "Documentation or comment updates with no runtime impact")
        ),
        ChoiceBenchItem(
            "choice_intent_triage",
            "User message: 'Hi team, our compliance auditor needs a CSV export of all workspace login events from Q1. Where can I download that report?'",
            "Identify the primary user intent.",
            "audit_export",
            ChoiceOption("password_reset", "User cannot sign in and needs credentials reset"),
            ChoiceOption("audit_export", "Requesting historical compliance or activity log export"),
            ChoiceOption("cancel_account", "Requesting workspace termination"),
            ChoiceOption("bug_report", "Reporting unexpected application crash")
        )
    }
}

func BuildScoreBattery()[]ScoreBenchItem {
    return []ScoreBenchItem{
        ScoreBenchItem(
            "score_urgency_emergency",
            "Alert from St. Jude Regional Pharmacy: Cold-chain temperature telemetry gateway is offline and 400 biological vaccine doses will expire if monitoring is not restored within 90 minutes.",
            "Rate the operational urgency of this support request from lowest (0) to highest (3).",
            3.0,
            "Routine question with no time sensitivity",
            "Standard support request within normal SLA",
            "Important business issue needing same-day response",
            "Critical emergency requiring immediate escalation"
        ),
        ScoreBenchItem(
            "score_urgency_routine",
            "Feature suggestion: 'It would be nice if the settings page had an optional compact font toggle in a future quarterly release. No rush at all!'",
            "Rate the operational urgency of this support request from lowest (0) to highest (3).",
            0.0,
            "Routine question with no time sensitivity",
            "Standard support request within normal SLA",
            "Important business issue needing same-day response",
            "Critical emergency requiring immediate escalation"
        ),
        ScoreBenchItem(
            "score_sentiment_delighted",
            "Customer feedback: 'Your new zero-downtime migration tool worked flawlessly on the first try and saved our platform team an entire weekend. Thank you!'",
            "Rate the customer sentiment from most negative (0) to most positive (3).",
            3.0,
            "Strongly negative, angry, or threatening churn",
            "Moderately dissatisfied or frustrated",
            "Neutral and purely informational",
            "Strongly positive, satisfied, and delighted"
        ),
        ScoreBenchItem(
            "score_sentiment_angry",
            "Customer feedback: 'This is the third time this week our webhook queue has stalled without warning. Our engineers are furious and we are actively evaluating replacements.'",
            "Rate the customer sentiment from most negative (0) to most positive (3).",
            0.0,
            "Strongly negative, angry, or threatening churn",
            "Moderately dissatisfied or frustrated",
            "Neutral and purely informational",
            "Strongly positive, satisfied, and delighted"
        )
    }
}

func BuildNoulBattery()[]NoulBenchItem {
    return []NoulBenchItem{
        NoulBenchItem(
            "noul_return_12d",
            "Store Return Policy: Hardware items may be returned for a full refund within 30 calendar days of delivery provided the factory seal is unopened. Customer Case: Delivered 12 days ago, factory seal is intact and unopened.",
            "Is this customer order eligible for a full refund under the store return policy?",
            "Yes, the item was delivered within 30 days and remains unopened.",
            "No, the item exceeds the 30-day window or has been opened.",
            true
        ),
        NoulBenchItem(
            "noul_return_45d",
            "Store Return Policy: Hardware items may be returned for a full refund within 30 calendar days of delivery provided the factory seal is unopened. Customer Case: Delivered 45 days ago, factory seal is intact and unopened.",
            "Is this customer order eligible for a full refund under the store return policy?",
            "Yes, the item was delivered within 30 days and remains unopened.",
            "No, the item exceeds the 30-day window or has been opened.",
            false
        ),
        NoulBenchItem(
            "noul_sla_credit",
            "SLA Policy: Enterprise tier customers are entitled to a 10% monthly service credit whenever monthly API availability drops below 99.90%. Account Record: Plan = Enterprise, Observed Monthly Availability = 99.42%.",
            "Does this account qualify for the 10% monthly SLA service credit?",
            "Yes, the customer is on the Enterprise tier and availability fell below 99.90%.",
            "No, the customer is not on Enterprise or availability met the 99.90% threshold.",
            true
        ),
        NoulBenchItem(
            "noul_hipaa_baa",
            "Compliance Policy: Protected Health Information (PHI) may only be uploaded by organizations on the Enterprise Healthcare plan with a countersigned Business Associate Agreement (BAA). Workspace Record: Plan = Free Community Tier, BAA Status = Unsigned.",
            "Is this workspace permitted to upload Protected Health Information (PHI)?",
            "Yes, the workspace is on Enterprise Healthcare with a signed BAA.",
            "No, the workspace lacks Enterprise Healthcare or a signed BAA.",
            false
        )
    }
}

func RunLiveBatteryWithOllama(modelName string) LiveBenchmarkSummary {
    try {
        let backend = OllamaRawBackend("http://127.0.0.1:11434", 90, 20, 4)
        let policy = if modelName.StartsWith("tev1") {
            PromptPolicy.Tev1
        } else {
            PromptPolicy.PromptStructureV1
        }
        return EvaluateBackendOnLiveBattery(backend, modelName, policy)
    } catch (e Exception) {
        return LiveBenchmarkSummary(
            "ollama-raw",
            modelName,
            "Skipped (${ShortErrorMessage(e.Message)})",
            0,
            4,
            0,
            4,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0,
            0
        )
    }
}

func RunLiveBatteryWithManagedGguf(modelName string, ggufPath string) LiveBenchmarkSummary {
    try {
        using let backend = Qwen3ManagedBackend.FromFile(ggufPath, 64, true)
        return EvaluateBackendOnLiveBattery(backend, modelName, PromptPolicy.PromptStructureV1)
    } catch (e Exception) {
        return LiveBenchmarkSummary(
            "qwen3-managed",
            modelName,
            "Skipped (${ShortErrorMessage(e.Message)})",
            0,
            4,
            0,
            4,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0,
            0
        )
    }
}

func RunLiveBatteryWithLlamaCpp(modelName string, ggufPath string) LiveBenchmarkSummary {
    try {
        using let backend = LlamaCppBackend(ggufPath, -1, 4096U, 1024U)
        return EvaluateBackendOnLiveBattery(backend, modelName, PromptPolicy.PromptStructureV1)
    } catch (e Exception) {
        return LiveBenchmarkSummary(
            "llamacpp-metal",
            modelName,
            "Unavailable (${ShortErrorMessage(e.Message)})",
            0,
            4,
            0,
            4,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0,
            0
        )
    }
}

func EvaluateBackendOnLiveBattery(backend ILogitBackend, modelName string, policy PromptPolicy) LiveBenchmarkSummary {
    let client = DecisionClient(backend, modelName)
    let choiceItems = BuildChoiceBattery()
    let scoreItems = BuildScoreBattery()
    let noulItems = BuildNoulBattery()

    let singleLatenciesMs = List[float64](12)

    // Warmup with 1 request
    let warmupReq = DecisionRequest.Create(
        modelName,
        choiceItems[0].StateText,
        NamedQuestion(choiceItems[0].Id, Question.Choice(choiceItems[0].Instructions, choiceItems[0].Options))
    )
    warmupReq.Options.Policy = policy
    warmupReq.Options.MinLabelMass = 0.0
    let _ = client.Decide(warmupReq)

    // 1. Evaluate 4 Choice tasks
    var choiceHits = 0
    for i in 0 ... choiceItems.Length {
        let item = choiceItems[i]
        let req = DecisionRequest.Create(
            modelName,
            item.StateText,
            NamedQuestion(item.Id, Question.Choice(item.Instructions, item.Options))
        )
        req.Options.Policy = policy
        req.Options.MinLabelMass = 0.0

        let t0 = Stopwatch.GetTimestamp()
        let resp = client.Decide(req)
        let elapsedMs = ElapsedMilliseconds(t0, Stopwatch.GetTimestamp())
        singleLatenciesMs.Add(elapsedMs)

        let ans = resp.Answers[0].Result
        if ans.SelectedChoice == item.GoldKey {
            choiceHits = choiceHits + 1
        }
    }

    // 2. Evaluate 4 Score tasks
    var scoreAbsErrorSum = 0.0
    for i in 0 ... scoreItems.Length {
        let item = scoreItems[i]
        let req = DecisionRequest.Create(
            modelName,
            item.StateText,
            NamedQuestion(item.Id, Question.Score(item.Instructions, item.Rubric))
        )
        req.Options.Policy = policy
        req.Options.MinLabelMass = 0.0

        let t0 = Stopwatch.GetTimestamp()
        let resp = client.Decide(req)
        let elapsedMs = ElapsedMilliseconds(t0, Stopwatch.GetTimestamp())
        singleLatenciesMs.Add(elapsedMs)

        let ans = resp.Answers[0].Result
        scoreAbsErrorSum = scoreAbsErrorSum + Math.Abs(ans.ScoreValue - item.TargetScore)
    }
    let scoreMae = scoreAbsErrorSum / float64(scoreItems.Length)

    // 3. Evaluate 4 Noul tasks (including 12-day vs 45-day return-window contrast pair)
    var noulHits = 0
    var return12dProb = 0.5
    var return45dProb = 0.5
    for i in 0 ... noulItems.Length {
        let item = noulItems[i]
        let req = DecisionRequest.Create(
            modelName,
            item.StateText,
            NamedQuestion(item.Id, Question.Noul(item.Instructions, item.TrueCriterion, item.FalseCriterion))
        )
        req.Options.Policy = policy
        req.Options.MinLabelMass = 0.0

        let t0 = Stopwatch.GetTimestamp()
        let resp = client.Decide(req)
        let elapsedMs = ElapsedMilliseconds(t0, Stopwatch.GetTimestamp())
        singleLatenciesMs.Add(elapsedMs)

        let prob = resp.Answers[0].Result.NoulValue
        if item.Id == "noul_return_12d" {
            return12dProb = prob
        } else if item.Id == "noul_return_45d" {
            return45dProb = prob
        }

        let predictedTrue = prob >= 0.5
        if predictedTrue == item.ExpectedTrue {
            noulHits = noulHits + 1
        }
    }

    // 4. Evaluate 3-Question Shared-State Fan-Out Request (Choice + Score + Noul)
    let sharedFanOutState = "Enterprise customer Acme Corp (Order #77102, delivered 10 days ago, unopened hardware appliance) reported a billing discrepancy on their invoice and requested an immediate refund check."
    let fanOutReq = DecisionRequest.Create(
        modelName,
        sharedFanOutState,
        NamedQuestion(
            "fanout_route",
            Question.Choice(
                "Select the primary team to handle this customer request.",
                ChoiceOption("billing", "Billing, invoices, and refunds"),
                ChoiceOption("technical", "Hardware troubleshooting"),
                ChoiceOption("sales", "New account sales")
            )
        ),
        NamedQuestion(
            "fanout_urgency",
            Question.Score(
                "Rate request urgency from 0 (low) to 3 (critical).",
                "Low priority",
                "Normal priority",
                "High priority",
                "Critical emergency"
            )
        ),
        NamedQuestion(
            "fanout_refund_ok",
            Question.Noul(
                "Under a 30-day unopened hardware return policy, is Order #77102 eligible for a return?",
                "Yes, delivered within 30 days and unopened.",
                "No, outside 30 days or opened."
            )
        )
    )
    fanOutReq.Options.Policy = policy
    fanOutReq.Options.MinLabelMass = 0.0

    let fanT0 = Stopwatch.GetTimestamp()
    let fanResp = client.Decide(fanOutReq)
    let fanOutMs = ElapsedMilliseconds(fanT0, Stopwatch.GetTimestamp())

    let singleArr = [singleLatenciesMs.Count]float64
    for i in 0 ... singleLatenciesMs.Count {
        singleArr[i] = singleLatenciesMs[i]
    }
    Array.Sort(singleArr)
    let p50Ms = PercentileSorted(singleArr, 0.50)
    let p95Ms = PercentileSorted(singleArr, 0.95)

    return LiveBenchmarkSummary(
        backend.Name(),
        modelName,
        "OK",
        choiceHits,
        choiceItems.Length,
        noulHits,
        noulItems.Length,
        return12dProb,
        return45dProb,
        scoreMae,
        p50Ms,
        p95Ms,
        fanOutMs,
        fanResp.Usage.InputTokens,
        fanResp.Usage.CachedTokens
    )
}

// =============================================================================
// Timing, Statistics, & Formatting Helpers
// =============================================================================

func InitializeNormalFp16Pattern(buffer[]uint8) {
    // 0x3C00 is 1.0 in IEEE-754 FP16 (little-endian: 0x00, 0x3C) and normal in FP32/Q8_0/Q4_0
    var i = 0
    let len = buffer.Length
    while i + 1 < len {
        buffer[i] = uint8(0x00)
        buffer[i + 1] = uint8(0x3C)
        i = i + 2
    }
}

func ElapsedMilliseconds(startTimestamp int64, endTimestamp int64) float64 {
    let delta = float64(endTimestamp - startTimestamp)
    return (delta * 1000.0) / float64(Stopwatch.Frequency)
}

func ElapsedMicroseconds(startTimestamp int64, endTimestamp int64) float64 {
    let delta = float64(endTimestamp - startTimestamp)
    return (delta * 1000000.0) / float64(Stopwatch.Frequency)
}

func ComputeLatencyStats(samplesUs[]float64, totalMs float64) LatencyStats {
    let count = samplesUs.Length
    if count == 0 {
        return LatencyStats(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    }

    let sorted = [count]float64
    var sumUs = 0.0
    for i in 0 ... count {
        sorted[i] = samplesUs[i]
        sumUs = sumUs + samplesUs[i]
    }
    Array.Sort(sorted)

    let meanUs = sumUs / float64(count)
    let p50Us = PercentileSorted(sorted, 0.50)
    let p95Us = PercentileSorted(sorted, 0.95)
    let p99Us = PercentileSorted(sorted, 0.99)
    let opsPerSec = if totalMs > 0.0 {
        (float64(count) * 1000.0) / totalMs
    } else {
        0.0
    }

    return LatencyStats(count, totalMs, meanUs, p50Us, p95Us, p99Us, opsPerSec)
}

func PercentileSorted(sorted[]float64, quantile float64) float64 {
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

func PctChange(before float64, after float64) float64 {
    if Math.Abs(before) < 1e-12 {
        return 0.0
    }
    return ((after - before) / before) * 100.0
}

func ShortErrorMessage(msg string) string {
    let firstLineIdx = msg.IndexOf('\n')
    let clean = if firstLineIdx >= 0 {
        msg[.. firstLineIdx].Trim()
    } else {
        msg.Trim()
    }
    if clean.Length > 48 {
        return clean[.. 48] + "..."
    }
    return clean
}

func FmtF0(val float64) string -> val.ToString("F0")

func FmtF1(val float64) string -> val.ToString("F1")

func FmtF2(val float64) string -> val.ToString("F2")

func FmtF4(val float64) string -> val.ToString("F4")

func FmtSignedPct(pct float64) string {
    let formatted = pct.ToString("F1")
    if pct <= 0.0 {
        return "$formatted%"
    }
    return "+$formatted%"
}
