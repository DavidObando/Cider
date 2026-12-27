package Cider.Tests

import Cider
import Cider.Native
import Cider.Server
import System
import Xunit

public class ThreadCountControlTests {
    @Fact
    public func ResolveSlotThreads_HandlesAllCombinationsForSingleAndPooledContexts() {
        // (0, 0) with pool=1 preserves llama.cpp defaults that fit the available cores.
        let (t0Single, tb0Single) = LlamaCppBackend.ResolveSlotThreads(8, 12, 0, 0, 16, 1)
        Assert.Equal(8, t0Single)
        Assert.Equal(12, tb0Single)

        // Defaults never exceed the available cores; explicit counts are used as given.
        Assert.Equal((3, 3), LlamaCppBackend.ResolveSlotThreads(4, 4, 0, 0, 3, 1))
        Assert.Equal((1, 1), LlamaCppBackend.ResolveSlotThreads(4, 4, 0, 0, 1, 1))
        Assert.Equal((3, 6), LlamaCppBackend.ResolveSlotThreads(4, 4, 0, 6, 3, 1))
        Assert.Equal((4, 4), LlamaCppBackend.ResolveSlotThreads(4, 4, 4, 0, 3, 1))

        // (0, 0) with pool=4 divides cores fairly across slots (min(base, max(1, cores/slots))).
        let (t0Pool, tb0Pool) = LlamaCppBackend.ResolveSlotThreads(8, 12, 0, 0, 16, 4)
        Assert.Equal(4, t0Pool)
        Assert.Equal(4, tb0Pool)

        // (3, 0) sets both n_threads and n_threads_batch to 3 regardless of pool size.
        let (t3Single, tb3Single) = LlamaCppBackend.ResolveSlotThreads(8, 12, 3, 0, 16, 1)
        Assert.Equal(3, t3Single)
        Assert.Equal(3, tb3Single)

        let (t3Pool, tb3Pool) = LlamaCppBackend.ResolveSlotThreads(8, 12, 3, 0, 16, 4)
        Assert.Equal(3, t3Pool)
        Assert.Equal(3, tb3Pool)

        // (0, 6) keeps default n_threads (respecting pool budget) and sets n_threads_batch to 6.
        let (tBatchOnlySingle, tbBatchOnlySingle) = LlamaCppBackend.ResolveSlotThreads(8, 12, 0, 6, 16, 1)
        Assert.Equal(8, tBatchOnlySingle)
        Assert.Equal(6, tbBatchOnlySingle)

        let (tBatchOnlyPool, tbBatchOnlyPool) = LlamaCppBackend.ResolveSlotThreads(8, 12, 0, 6, 16, 4)
        Assert.Equal(4, tBatchOnlyPool)
        Assert.Equal(6, tbBatchOnlyPool)

        // (2, 5) applies exact n_threads=2 and n_threads_batch=5 for both pool=1 and pool=4.
        let (tBothSingle, tbBothSingle) = LlamaCppBackend.ResolveSlotThreads(8, 12, 2, 5, 16, 1)
        Assert.Equal(2, tBothSingle)
        Assert.Equal(5, tbBothSingle)

        let (tBothPool, tbBothPool) = LlamaCppBackend.ResolveSlotThreads(8, 12, 2, 5, 16, 4)
        Assert.Equal(2, tBothPool)
        Assert.Equal(5, tbBothPool)
    }

    @Fact
    public func BuildContextParams_AppliesExplicitAndDefaultThreadCounts() {
        var baseParams = LlamaContextParams()
        baseParams.n_threads = 8
        baseParams.n_threads_batch = 16

        let defaultSingle = LlamaCppBackend.BuildContextParams(baseParams, 4096U, 512U, nint(1), nint(2), 1, 16, 0, 0)
        Assert.Equal(8, defaultSingle.n_threads)
        Assert.Equal(16, defaultSingle.n_threads_batch)

        let defaultPooled = LlamaCppBackend.BuildContextParams(baseParams, 4096U, 512U, nint(1), nint(2), 4, 16, 0, 0)
        Assert.Equal(4, defaultPooled.n_threads)
        Assert.Equal(4, defaultPooled.n_threads_batch)

        let threadsOnly = LlamaCppBackend.BuildContextParams(baseParams, 4096U, 512U, nint(1), nint(2), 4, 16, 3, 0)
        Assert.Equal(3, threadsOnly.n_threads)
        Assert.Equal(3, threadsOnly.n_threads_batch)

        let batchOnlySingle = LlamaCppBackend.BuildContextParams(baseParams, 4096U, 512U, nint(1), nint(2), 1, 16, 0, 6)
        Assert.Equal(8, batchOnlySingle.n_threads)
        Assert.Equal(6, batchOnlySingle.n_threads_batch)

        let batchOnlyPooled = LlamaCppBackend.BuildContextParams(baseParams, 4096U, 512U, nint(1), nint(2), 4, 16, 0, 6)
        Assert.Equal(4, batchOnlyPooled.n_threads)
        Assert.Equal(6, batchOnlyPooled.n_threads_batch)

        let bothExplicit = LlamaCppBackend.BuildContextParams(baseParams, 4096U, 512U, nint(1), nint(2), 4, 16, 2, 5)
        Assert.Equal(2, bothExplicit.n_threads)
        Assert.Equal(5, bothExplicit.n_threads_batch)
    }

    @Fact
    public func NegativeThreadCounts_AreRejectedAcrossHelpersBackendsAndSessions() {
        Assert.Throws[ArgumentOutOfRangeException](() -> LlamaCppBackend.ResolveSlotThreads(4, 4, -1, 0, 8, 1))
        Assert.Throws[ArgumentOutOfRangeException](() -> LlamaCppBackend.ResolveSlotThreads(4, 4, 0, -1, 8, 1))
        Assert.Throws[ArgumentOutOfRangeException](() -> LlamaCppBackend.ResolveSlotThreads(4, 4, -3, -2, 8, 4))

        var baseParams = LlamaContextParams()
        baseParams.n_threads = 4
        baseParams.n_threads_batch = 4
        Assert.Throws[ArgumentOutOfRangeException](
            () -> LlamaCppBackend.BuildContextParams(baseParams, 2048U, 512U, nint(0), nint(0), 1, 8, -1, 0)
        )
        Assert.Throws[ArgumentOutOfRangeException](
            () -> LlamaCppBackend.BuildContextParams(baseParams, 2048U, 512U, nint(0), nint(0), 1, 8, 0, -2)
        )

        Assert.Throws[ArgumentOutOfRangeException](() -> LlamaCppBackend("nonexistent.gguf", threads: -1))
        Assert.Throws[ArgumentOutOfRangeException](() -> LlamaCppBackend("nonexistent.gguf", threadsBatch: -1))
        Assert.Null(LlamaCppBackend.TryCreate("nonexistent.gguf", threads: -1))
        Assert.Null(LlamaCppBackend.TryCreate("nonexistent.gguf", threadsBatch: -1))

        Assert.Throws[ArgumentOutOfRangeException](() -> LlamaSession("nonexistent.gguf", nThreads: -1))
        Assert.Throws[ArgumentOutOfRangeException](() -> LlamaSession("nonexistent.gguf", threadsBatch: -1))
        Assert.Null(LlamaSession.TryCreate("nonexistent.gguf", nThreads: -1))
        Assert.Null(LlamaSession.TryCreate("nonexistent.gguf", threadsBatch: -1))
    }

    @Fact
    public func ServerCliOptions_ParsesAndValidatesThreadsAndThreadsBatch() {
        let defaults = ServerCliOptions.Parse([]string{"--backend", "llamacpp"})
        Assert.Equal(0, defaults.Threads)
        Assert.Equal(0, defaults.ThreadsBatch)
        Assert.False(defaults.ShowHelp)

        let parsed = ServerCliOptions.Parse([]string{"--backend", "llamacpp", "--threads", "3", "--threads-batch", "6"})
        Assert.Equal(3, parsed.Threads)
        Assert.Equal(6, parsed.ThreadsBatch)

        let threadsOnly = ServerCliOptions.Parse([]string{"--threads", "1"})
        Assert.Equal(1, threadsOnly.Threads)
        Assert.Equal(0, threadsOnly.ThreadsBatch)

        let batchOnly = ServerCliOptions.Parse([]string{"--threads-batch", "4"})
        Assert.Equal(0, batchOnly.Threads)
        Assert.Equal(4, batchOnly.ThreadsBatch)

        Assert.True(ServerCliOptions.Parse([]string{"--help"}).ShowHelp)
        Assert.True(ServerCliOptions.Parse([]string{"-h"}).ShowHelp)
        Assert.Contains("--threads", ServerCliOptions.HelpText())
        Assert.Contains("--threads-batch", ServerCliOptions.HelpText())

        // Zero, negative, non-integer, and missing values must be rejected.
        Assert.Throws[ArgumentOutOfRangeException](() -> ServerCliOptions.Parse([]string{"--threads", "0"}))
        Assert.Throws[ArgumentOutOfRangeException](() -> ServerCliOptions.Parse([]string{"--threads", "-2"}))
        Assert.Throws[ArgumentOutOfRangeException](() -> ServerCliOptions.Parse([]string{"--threads", "abc"}))
        Assert.Throws[ArgumentOutOfRangeException](() -> ServerCliOptions.Parse([]string{"--threads"}))

        Assert.Throws[ArgumentOutOfRangeException](() -> ServerCliOptions.Parse([]string{"--threads-batch", "0"}))
        Assert.Throws[ArgumentOutOfRangeException](() -> ServerCliOptions.Parse([]string{"--threads-batch", "-1"}))
        Assert.Throws[ArgumentOutOfRangeException](() -> ServerCliOptions.Parse([]string{"--threads-batch", "xyz"}))
        Assert.Throws[ArgumentOutOfRangeException](() -> ServerCliOptions.Parse([]string{"--threads-batch"}))
    }

    @Fact
    public func ServerCliOptions_ValidateForBackend_RejectsThreadsOnNonLlamaCppBackends() {
        let det = DeterministicLogitBackend()
        let ollama = OllamaRawBackend("http://127.0.0.1:11434")

        // Omitted thread flags are accepted on every backend.
        ServerCliOptions.Parse([]string{"--backend", "deterministic"}).ValidateForBackend(det)
        ServerCliOptions.Parse([]string{"--backend", "ollama"}).ValidateForBackend(ollama)

        // Explicit --threads or --threads-batch is rejected on non-llamacpp backends.
        Assert.Throws[NotSupportedException](
            () -> ServerCliOptions.Parse([]string{"--backend", "ollama", "--threads", "2"}).ValidateForBackend(ollama)
        )
        Assert.Throws[NotSupportedException](
            () -> ServerCliOptions.Parse([]string{"--backend", "ollama", "--threads-batch", "4"}).ValidateForBackend(
                ollama
            )
        )
        Assert.Throws[NotSupportedException](
            () -> ServerCliOptions.Parse([]string{"--backend", "deterministic", "--threads", "2"}).ValidateForBackend(
                det
            )
        )
        Assert.Throws[NotSupportedException](
            () -> ServerCliOptions.Parse([]string{"--backend", "deterministic", "--threads-batch", "4"})
                .ValidateForBackend(det)
        )

        // --self-test --backend llamacpp uses DeterministicLogitBackend under the hood and remains allowed.
        ServerCliOptions.Parse(
            []string{"--self-test", "--backend", "llamacpp", "--threads", "2", "--threads-batch", "4"}
        )
            .ValidateForBackend(det)
    }

    @Fact
    public func DiagnosticsAndPlacementDescribe_IncludeConfiguredThreadCounts() {
        let baseCpu = LlamaPlacement("cpu", nil, 0, []LlamaDeviceInfo{}, nil)
        Assert.Equal("cpu", baseCpu.Describe())
        Assert.Equal(0, baseCpu.Threads)
        Assert.Equal(0, baseCpu.ThreadsBatch)

        let cpuWithThreads = baseCpu.WithThreads(2, 5)
        Assert.Equal(2, cpuWithThreads.Threads)
        Assert.Equal(5, cpuWithThreads.ThreadsBatch)
        Assert.Equal("cpu, threads 2, threads_batch 5", cpuWithThreads.Describe())

        let fallbackWithThreads = LlamaPlacement(
            "auto",
            nil,
            -1,
            []LlamaDeviceInfo{},
            "no GPU device was found",
            false,
            3,
            6
        )
        let fallbackDesc = fallbackWithThreads.Describe()
        Assert.Contains("threads 3, threads_batch 6", fallbackDesc)
        Assert.Contains("[fallback: no GPU device was found]", fallbackDesc)

        let diag = LlamaCppBackend.FormatDiagnostics(baseCpu, 2, 4096, 2, 5)
        Assert.Equal("cpu, threads 2, threads_batch 5 (context pool: 2, n_ctx: 4096)", diag)

        // Passing a placement that already carries the matching thread counts must not duplicate them.
        let diagNoDup = LlamaCppBackend.FormatDiagnostics(cpuWithThreads, 2, 4096, 2, 5)
        Assert.Equal(diag, diagNoDup)
    }
}
