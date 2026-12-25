using System.Buffers.Binary;
using System.Globalization;
using System.Text;
using Cider;
using Cider.Native;

var culture = CultureInfo.InvariantCulture;

string? ggufPath = null;
string? sessionGgufPath = null;
for (int i = 0; i < args.Length; i++)
{
    if (args[i] == "--gguf" && i + 1 < args.Length)
    {
        ggufPath = args[++i];
    }
    else if (args[i] == "--session-gguf" && i + 1 < args.Length)
    {
        sessionGgufPath = args[++i];
    }
    else if (args[i] == "--help" || args[i] == "-h")
    {
        Console.WriteLine("Usage: Cider.AotSmoke [--gguf <absolute-path-to-model.gguf>] [--session-gguf <path-to-model.gguf>]");
        return 0;
    }
    else
    {
        Console.Error.WriteLine($"Unknown argument: {args[i]}");
        return 2;
    }
}

// 1. Core Cider DecisionClient: Choice, Score, Noul, PromptStructureV1 & StateFirstV1,
//    Permutations = 2, StateBudgeter, sync, async, cancellation, and deadline outcomes.
var backend = new DeterministicLogitBackend
{
    ContextWindowTokens = 2048,
    PositionBiasFirstSlot = 0.25,
};
backend.SetQuestionLogits("department", new Dictionary<string, double>
{
    ["billing"] = 3.2,
    ["technical"] = 0.8,
    ["sales"] = -1.4,
});
backend.SetQuestionLogits("urgency", new Dictionary<string, double>
{
    ["0"] = -0.6,
    ["1"] = 0.7,
    ["2"] = 2.9,
});
backend.SetQuestionLogits("refund", new Dictionary<string, double>
{
    ["true"] = 2.4,
    ["false"] = -0.9,
});

var logEntries = new List<CiderLogEntry>();
var logger = new DelegateCiderLogger((level, category, message) =>
{
    lock (logEntries)
    {
        logEntries.Add(new CiderLogEntry(level, category, message));
    }
});

var client = new DecisionClient(backend, "deterministic-v1", explicitConfiguration: true, logger: logger);

DecisionRequest BuildRequest(PromptPolicy policy, string state, int? maxContextTokens = null, StateTruncationPolicy truncation = StateTruncationPolicy.Reject)
{
    var req = DecisionRequest.Create(
        "deterministic-v1",
        state,
        new NamedQuestion(
            "department",
            Question.Choice(
                "Which team should handle this ticket?",
                new ChoiceOption("billing", "Invoices, duplicate charges, and refunds"),
                new ChoiceOption("technical", "API errors, webhooks, and outages"),
                new ChoiceOption("sales", "Pricing and plan upgrades"))),
        new NamedQuestion(
            "urgency",
            Question.Score(
                "How urgent is this ticket?",
                "Low: general inquiry",
                "Medium: minor issue",
                "High: duplicate charge or outage")),
        new NamedQuestion(
            "refund",
            Question.Noul("Is the customer asking for a refund?")));

    req.Options.Policy = policy;
    req.Options.Permutations = 2;
    req.Options.FenceNonce = "0123456789abcdef";
    req.Options.MaxContextTokens = maxContextTokens;
    req.Options.StateTruncation = truncation;
    return req;
}

const string ticketState = "Customer was charged twice on invoice #912 and requested an immediate refund.";
var v1Req = BuildRequest(PromptPolicy.PromptStructureV1, ticketState);
var v1Sync = client.Decide(v1Req);
var v1Async = await client.DecideAsync(v1Req, CancellationToken.None);

var sfReq = BuildRequest(PromptPolicy.StateFirstV1, ticketState);
var sfResp = await client.DecideAsync(sfReq, CancellationToken.None);

var tokenCount = client.CountPromptTokens(sfReq);

// StateBudgeter truncation under a tight token window
var longState = string.Join(" ", Enumerable.Repeat("duplicate-invoice-charge-entry", 120));
var truncReq = BuildRequest(PromptPolicy.StateFirstV1, longState, maxContextTokens: 1200, truncation: StateTruncationPolicy.KeepHeadAndTail);
var truncResp = client.Decide(truncReq);

// Cancellation and deadline handling via TryDecideAsync
using var cancelledCts = new CancellationTokenSource();
cancelledCts.Cancel();
var cancelledOutcome = await client.TryDecideAsync(v1Req, cancelledCts.Token);
var deadlineOutcome = await client.TryDecideAsync(v1Req, TimeSpan.Zero, CancellationToken.None);

var v1Dept = v1Sync.GetAnswer("department")!;
var v1Urg = v1Sync.GetAnswer("urgency")!;
var v1Ref = v1Sync.GetAnswer("refund")!;
var v1AsyncDept = v1Async.GetAnswer("department")!;
var sfDept = sfResp.GetAnswer("department")!;

if (v1Dept.SelectedChoice != v1AsyncDept.SelectedChoice ||
    Math.Abs(v1Dept.Confidence - v1AsyncDept.Confidence) > 1e-12)
{
    throw new InvalidOperationException("Sync and async decision outputs diverged.");
}

Console.WriteLine($"v1.department={v1Dept.SelectedChoice} conf={v1Dept.Confidence.ToString("F6", culture)}");
Console.WriteLine($"v1.urgency={v1Urg.ScoreValue.ToString("F6", culture)} conf={v1Urg.Confidence.ToString("F6", culture)}");
Console.WriteLine($"v1.refund={v1Ref.NoulValue.ToString("F6", culture)}");
Console.WriteLine($"state_first.department={sfDept.SelectedChoice} conf={sfDept.Confidence.ToString("F6", culture)}");
Console.WriteLine($"token_count.fits={tokenCount.FitsContextWindow} prefix={tokenCount.SharedPrefixTokens} suffix={tokenCount.MaxBranchSuffixTokens} total={tokenCount.MaxTotalTokens}");
Console.WriteLine($"state_budget.truncated={truncResp.StateBudget.StateTruncated} used={truncResp.StateBudget.StateTokensUsed} dropped={truncResp.StateBudget.StateTokensDropped}");
Console.WriteLine($"outcome.cancelled={cancelledOutcome.Status} outcome.deadline={deadlineOutcome.Status}");

// Calibration, prompt layouts, label validation & canonical JSON helpers
var canonical = CanonicalJson.CanonicalizeJsonText("{\"z\":1,\"a\":\"ok\",\"nested\":{\"b\":true,\"a\":2.5}}");
var brier = DecisionMath.BrierScore(new[] { 0.9, 0.2 }, new[] { true, false });
var detectedLlama = PromptLayoutRegistry.DetectFromGgufMetadata("<|start_header_id|>user<|end_header_id|><|eot_id|>", "llama");
var gemmaLayout = PromptLayout.ByName("gemma");
var llamaReq = BuildRequest(PromptPolicy.StateFirstV1, ticketState);
llamaReq.Options.Layout = detectedLlama;
var llamaPlan = PromptPlanner.Plan(llamaReq);
var validatedIds = LabelTokenValidator.ValidateBranchLabels(
    "{\"answer\": \"",
    new[] { new LabelBinding("A", "a"), new LabelBinding("B", "b") },
    s => s == "{\"answer\": \"" ? new[] { 1, 2 } : (s.EndsWith("A", StringComparison.Ordinal) ? new[] { 1, 2, 10 } : new[] { 1, 2, 11 }),
    id => id.ToString(culture),
    100,
    "llama3",
    "aot-smoke");
Console.WriteLine($"canonical_json={canonical}");
Console.WriteLine($"brier={brier.ToString("F6", culture)}");
Console.WriteLine($"layouts=detected:{detectedLlama?.Name},gemma:{gemmaLayout.Name},add_special:{llamaPlan.AddSpecialPrefixTokens},label_ids:{validatedIds[0]}:{validatedIds[1]}");

// Packaged calibration workflow (fit -> serialize -> deserialize -> apply -> reject mismatched model_hash)
var calBackend = new DeterministicLogitBackend
{
    ModelVersion = "aot-cal-v1",
    ModelHash = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
    LogitProvider = (qid, state) =>
    {
        var txt = state.TextValue;
        if (qid == "route")
        {
            return txt.Contains("err", StringComparison.Ordinal)
                ? new Dictionary<string, double> { ["billing"] = 4.0, ["tech"] = 0.0 }
                : new Dictionary<string, double> { ["billing"] = 3.0, ["tech"] = 0.0 };
        }
        return txt.Contains("yes", StringComparison.Ordinal)
            ? new Dictionary<string, double> { ["true"] = 2.8, ["false"] = 0.0 }
            : new Dictionary<string, double> { ["true"] = 0.9, ["false"] = 0.0 };
    },
};
var calFitClient = new DecisionClient(calBackend, "aot-cal-v1", explicitConfiguration: true, logger: logger);
var routeQ = Question.Choice("Route ticket", new ChoiceOption("billing", "Billing"), new ChoiceOption("tech", "Tech"));
var refundQ = Question.Noul("Refund?");
var calExamples = new[]
{
    CalibrationExample.Choice("route", "ok-1", routeQ, "billing"),
    CalibrationExample.Choice("route", "ok-2", routeQ, "billing"),
    CalibrationExample.Choice("route", "ok-3", routeQ, "billing"),
    CalibrationExample.Choice("route", "err-1", routeQ, "tech"),
    CalibrationExample.Noul("refund", "yes-1", refundQ, true),
    CalibrationExample.Noul("refund", "yes-2", refundQ, true),
    CalibrationExample.Noul("refund", "no-1", refundQ, false),
    CalibrationExample.Noul("refund", "no-2", refundQ, false),
};
var calFitOpts = new CalibrationFitOptions
{
    Policy = PromptPolicy.StateFirstV1,
    TargetSelectiveAccuracy = 0.75,
    FitNoulBias = true,
    Permutations = 1,
};
var fitDetailed = CalibrationWorkflow.FitDetailed(calFitClient, calExamples, calFitOpts);
var calJson = fitDetailed.Profile.ToJson(indented: false);
var reloadedProfile = CalibrationProfile.FromJson(calJson);

var calRunClient = new DecisionClient(calBackend, "aot-cal-v1", explicitConfiguration: true, logger: logger);
calRunClient.SetCalibration(reloadedProfile);
var calVerifyReq = DecisionRequest.Create("aot-cal-v1", "ok-1", new NamedQuestion("route", routeQ), new NamedQuestion("refund", refundQ));
calVerifyReq.Options.Policy = PromptPolicy.StateFirstV1;
calVerifyReq.Options.FenceNonce = "0123456789abcdef";
var calVerifyResp = calRunClient.Decide(calVerifyReq);
var expectedRouteProb = fitDetailed.QuestionResults["route"].Predictions[0].ProbabilitiesAfter[0];
var actualRouteProb = calVerifyResp.GetAnswer("route")!.ChoiceProbabilities["billing"];
if (Math.Abs(expectedRouteProb - actualRouteProb) > 1e-9)
{
    throw new InvalidOperationException($"Calibration AOT parity mismatch: expected={expectedRouteProb}, actual={actualRouteProb}");
}

// Verify mismatched model_hash is strictly rejected
var mismatchedBackend = new DeterministicLogitBackend
{
    ModelVersion = "aot-cal-v2",
    ModelHash = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210",
};
var mismatchedClient = new DecisionClient(mismatchedBackend, "aot-cal-v2", explicitConfiguration: true, logger: logger);
bool hashMismatchRejected = false;
try
{
    mismatchedClient.SetCalibration(reloadedProfile);
}
catch (CalibrationMismatchException ex) when (ex.MismatchKind == CalibrationMismatchKind.ModelHash)
{
    hashMismatchRejected = true;
}
if (!hashMismatchRejected)
{
    throw new InvalidOperationException("Mismatched model_hash was not rejected by DecisionClient.SetCalibration.");
}
Console.WriteLine($"calibration.entries={reloadedProfile.Entries.Count} route_t={reloadedProfile.GetEntry("route")!.Temperature.ToString("F4", culture)} route_p={actualRouteProb.ToString("F6", culture)} hash_rejected={hashMismatchRejected}");

// Embeddings API (DeterministicLogitBackend + EmbeddingMath + provenance)
var embOpts = new EmbeddingOptions { Pooling = EmbeddingPooling.Mean, Normalize = true };
var embSync = backend.Embed(["duplicate invoice refund request", "invoice billing refund", "gardening tips for tomatoes"], embOpts);
var embAsync = await backend.EmbedAsync(["duplicate invoice refund request"], embOpts, CancellationToken.None);
var embSimRelated = EmbeddingMath.CosineSimilarity(embSync.Embeddings[0], embSync.Embeddings[1]);
var embSimUnrelated = EmbeddingMath.CosineSimilarity(embSync.Embeddings[0], embSync.Embeddings[2]);
var embNorm = EmbeddingMath.L2Norm(embSync.Embeddings[0]);
var embZeroNorm = EmbeddingMath.L2Normalize([0.0f, 0.0f, 0.0f]);
if (embSync.Dimensions != 64 || embSync.Embeddings.Length != 3 || embAsync.Embeddings.Length != 1 ||
    Math.Abs(embNorm - 1.0) > 1e-5 || embZeroNorm.Any(float.IsNaN) ||
    embSync.Provenance.Pooling != EmbeddingPooling.Mean || !embSync.Provenance.Normalized)
{
    throw new InvalidOperationException("Embedding API smoke check failed.");
}
Console.WriteLine($"embeddings.dims={embSync.Dimensions} pooling={embSync.Provenance.Pooling} norm={embNorm.ToString("F6", culture)} sim_rel={embSimRelated.ToString("F6", culture)} sim_unrel={embSimUnrelated.ToString("F6", culture)}");

// Per-row token metadata (issue #50): ordered original/effective counts with truncation.
var savedContextWindow = backend.ContextWindowTokens;
backend.ContextWindowTokens = 4;
var rowOpts = new EmbeddingOptions { TruncateToContext = true, MaxSequencesPerBatch = 4 };
var rowRes = backend.Embed(["one two three four five six", "", "wxyz"], rowOpts);
backend.ContextWindowTokens = savedContextWindow;
var embRows = rowRes.RowTokens ?? throw new InvalidOperationException("RowTokens missing.");
if (embRows.Length != 3 || !embRows[0].Truncated || embRows[0].EffectiveTokens != 4 || embRows[1].OriginalTokens != 0 ||
    embRows[2].Truncated || embRows.Sum(r => r.EffectiveTokens) != rowRes.PromptTokens)
{
    throw new InvalidOperationException("Embedding per-row token smoke check failed.");
}
Console.WriteLine($"embeddings.row_tokens={string.Join(",", embRows.Select(r => $"{r.OriginalTokens}/{r.EffectiveTokens}"))}");

// New allocation overload must validate before native loading, including in a packed NativeAOT consumer.
try
{
    using var invalidCapacity = new LlamaEmbedder(
        "not-a-model.gguf", new LlamaEmbeddingCapacityOptions { TotalTokens = uint.MaxValue }, nCtx: 2048);
    throw new InvalidOperationException("Invalid aggregate capacity was accepted.");
}
catch (ArgumentOutOfRangeException ex) when (ex.ParamName == "capacity")
{
    Console.WriteLine("embeddings.capacity_validation=ok");
}

// 2. Cider.Native: SelectiveLmHead + synthetic GGUF v3 parser
float[] hidden = [1.0f, -0.5f, 2.0f, 0.25f];
float[] normWeight = [1.0f, 1.0f, 1.0f, 1.0f];
var normed = SelectiveLmHead.RmsNorm(hidden, normWeight, 1e-6f);
byte[] f32Weights = new byte[3 * 4 * sizeof(float)];
float[][] rows =
[
    [0.5f, 0.25f, 1.0f, -0.5f],
    [-0.25f, 1.5f, 0.5f, 0.75f],
    [1.25f, -0.75f, 0.25f, 0.5f],
];
for (int r = 0; r < rows.Length; r++)
{
    for (int c = 0; c < 4; c++)
    {
        BinaryPrimitives.WriteSingleLittleEndian(
            f32Weights.AsSpan((r * 4 + c) * sizeof(float), sizeof(float)),
            rows[r][c]);
    }
}
var headLogits = SelectiveLmHead.ComputeCandidateLogits(f32Weights, 4, GgmlType.F32, normed, [0, 2]);
Console.WriteLine($"selective_lm_head={headLogits[0].ToString("F6", culture)},{headLogits[1].ToString("F6", culture)} stride_q8_0={SelectiveLmHead.GetRowByteStride(64, GgmlType.Q8_0)}");

var syntheticGgufPath = Path.Combine(AppContext.BaseDirectory, $"aot-smoke-{Environment.ProcessId}.gguf");
try
{
    WriteMinimalGgufV3(syntheticGgufPath);
    using var gguf = GgufFile.FromFile(syntheticGgufPath);
    var arch = gguf.GetString("general.architecture") ?? "";
    Console.WriteLine($"gguf.version={gguf.Version} arch={arch} tensors={gguf.Tensors.Count}");
}
finally
{
    if (File.Exists(syntheticGgufPath))
    {
        File.Delete(syntheticGgufPath);
    }
}

// 3. Cider.Native native P/Invoke & unmanaged callback verification (no downloaded GGUF required)
var cpuOpts = LlamaDeviceOptions.ExplicitCpu(logger);
LlamaRuntime.Initialize(explicitConfiguration: true, logger: logger);

// Triggers LlamaCppBackend's static constructor (Marshal.GetFunctionPointerForDelegate for LlamaAbortCallback).
bool backendAvailable = LlamaCppBackend.IsAvailable();
string runtimeDescription = LlamaRuntime.Describe();

var backends = LlamaRuntime.RegisteredBackends();
Array.Sort(backends, StringComparer.OrdinalIgnoreCase);
var devices = LlamaRuntime.Devices();
bool hasCpuBackend = backends.Any(b => b.Equals("CPU", StringComparison.OrdinalIgnoreCase));
bool hasCpuDevice = devices.Any(d => d.Kind == LlamaDeviceKind.Cpu);
var runtimeIdentity = LlamaRuntime.Identity();
if (string.IsNullOrWhiteSpace(runtimeIdentity.LlamaVersion) ||
    string.IsNullOrWhiteSpace(runtimeIdentity.GgmlCommit) ||
    !File.Exists(runtimeIdentity.LlamaLibraryPath) ||
    !File.Exists(runtimeIdentity.GgmlBaseLibraryPath) ||
    !runtimeIdentity.BackendRegistryAvailable ||
    !runtimeIdentity.Backends.Any(b => b.Name.Equals("CPU", StringComparison.OrdinalIgnoreCase) && File.Exists(b.LibraryPath)))
{
    throw new InvalidOperationException("Native runtime identity is incomplete.");
}

var modelParams = LlamaCppInterop.llama_model_default_params();
var ctxParams = LlamaCppInterop.llama_context_default_params();
var chainParams = LlamaCppInterop.llama_sampler_chain_default_params();
bool paramsOk = ctxParams.n_ctx > 0 && modelParams.n_gpu_layers != 0;

int sampledToken;
using (var sampler = LlamaSampler.WithoutVocabulary(SamplingOptions.Greedy(), 8))
{
    float[] sampleLogits = [-2.0f, -1.0f, 0.2f, 0.5f, 1.1f, 3.7f, 0.9f, -0.4f];
    sampledToken = sampler.Sample(sampleLogits, null);
    sampler.Accept(sampledToken);
}

LlamaRuntime.FlushLogs();

if (!backendAvailable || !hasCpuBackend || !hasCpuDevice || !paramsOk || sampledToken != 5 || string.IsNullOrWhiteSpace(runtimeDescription))
{
    throw new InvalidOperationException(
        $"Native llama.cpp probe failed: backendAvailable={backendAvailable}, hasCpuBackend={hasCpuBackend}, hasCpuDevice={hasCpuDevice}, paramsOk={paramsOk}, sampledToken={sampledToken}, describe={runtimeDescription}");
}

Console.WriteLine($"native.loaded={LlamaCppInterop.IsLoaded} backend_available={backendAvailable} cpu_backend={hasCpuBackend} cpu_device={hasCpuDevice} explicit_backend={cpuOpts.Backend} params_ok={paramsOk} sampler_greedy_token={sampledToken} chain_no_perf_default={chainParams.no_perf}");

// 4. Generation session. CI passes a random-weight fixture, so the tokens themselves mean nothing.
if (!string.IsNullOrWhiteSpace(sessionGgufPath))
{
    using var session = new LlamaSession(Path.GetFullPath(sessionGgufPath), nCtx: 128, device: LlamaDeviceOptions.ExplicitCpu(logger));
    using var sessionSampler = session.CreateSampler(SamplingOptions.Greedy());
    var generated = new TokenGenerator(session, sessionSampler).Run([5, 6, 7], new GenerationOptions { MaxTokens = 4 });
    if (generated.Steps < 1)
    {
        throw new InvalidOperationException($"The session sampled no tokens: {generated.Reason}.");
    }
    Console.WriteLine($"session.reason={generated.Reason} steps={generated.Steps} tokens={string.Join(",", generated.Tokens)}");
}

// 5. Optional end-to-end GGUF decision when --gguf <path> is supplied locally
if (!string.IsNullOrWhiteSpace(ggufPath))
{
    var fullGgufPath = Path.GetFullPath(ggufPath);
    using var llamaBackend = new LlamaCppBackend(
        fullGgufPath,
        nGpuLayers: 0,
        nCtx: 2048,
        nBatch: 512,
        device: LlamaDeviceOptions.ExplicitCpu(logger),
        maxConcurrency: 1,
        explicitConfiguration: true,
        logger: logger);

    var nativeClient = new DecisionClient(llamaBackend, "local-gguf", explicitConfiguration: true, logger: logger);
    var nativeReq = BuildRequest(PromptPolicy.StateFirstV1, ticketState);
    nativeReq.Model = "local-gguf";
    nativeReq.Options.Permutations = 1;
    var nativeResp = await nativeClient.DecideAsync(nativeReq, CancellationToken.None);
    var nativeDept = nativeResp.GetAnswer("department")!;
    var nativeUrg = nativeResp.GetAnswer("urgency")!;
    var nativeRef = nativeResp.GetAnswer("refund")!;
    Console.WriteLine($"gguf_decision.department={nativeDept.SelectedChoice} conf={nativeDept.Confidence.ToString("F6", culture)}");
    Console.WriteLine($"gguf_decision.urgency={nativeUrg.ScoreValue.ToString("F6", culture)} conf={nativeUrg.Confidence.ToString("F6", culture)}");
    Console.WriteLine($"gguf_decision.refund={nativeRef.NoulValue.ToString("F6", culture)}");

    var nativeEmb = llamaBackend.Embed(["duplicate invoice charge refund", "gardening soil tomatoes"]);
    Console.WriteLine($"gguf_embeddings.dims={nativeEmb.Dimensions} pooling={nativeEmb.Provenance.Pooling} hash_len={nativeEmb.Provenance.ModelHash.Length}");
    var packedEmb = llamaBackend.Embed(
        ["duplicate invoice charge refund", "gardening soil tomatoes"],
        new EmbeddingOptions { MaxSequencesPerBatch = 2 });
    var packedRows = packedEmb.RowTokens ?? throw new InvalidOperationException("Native RowTokens missing.");
    var packedMinCos = Math.Min(
        EmbeddingMath.CosineSimilarity(nativeEmb.Embeddings[0], packedEmb.Embeddings[0]),
        EmbeddingMath.CosineSimilarity(nativeEmb.Embeddings[1], packedEmb.Embeddings[1]));
    if (packedRows.Length != 2 || packedRows.Sum(r => r.EffectiveTokens) != packedEmb.PromptTokens || packedMinCos < 0.995)
    {
        throw new InvalidOperationException("Native packed embedding smoke check failed.");
    }
    Console.WriteLine($"gguf_embeddings.packed_evaluations={packedEmb.NativeEvaluations} row_tokens={string.Join(",", packedRows.Select(r => $"{r.OriginalTokens}/{r.EffectiveTokens}"))}");
}

return 0;

static void WriteMinimalGgufV3(string path)
{
    using var fs = File.Create(path);
    using var bw = new BinaryWriter(fs, Encoding.UTF8, leaveOpen: false);
    // Magic "GGUF"
    bw.Write((byte)'G');
    bw.Write((byte)'G');
    bw.Write((byte)'U');
    bw.Write((byte)'F');
    // Version 3
    bw.Write(3u);
    // Tensor count = 0, Metadata KV count = 1
    bw.Write(0ul);
    bw.Write(1ul);
    // KV: "general.architecture" -> string "qwen3"
    WriteGgufString(bw, "general.architecture");
    bw.Write(8u); // GGUF_TYPE_STRING
    WriteGgufString(bw, "qwen3");
    // Pad to 32-byte alignment
    while (fs.Position % 32 != 0)
    {
        bw.Write((byte)0);
    }
}

static void WriteGgufString(BinaryWriter bw, string value)
{
    var bytes = Encoding.UTF8.GetBytes(value);
    bw.Write((ulong)bytes.Length);
    bw.Write(bytes);
}
