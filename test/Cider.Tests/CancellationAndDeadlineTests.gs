package Cider.Tests

import Cider
import Cider.Server
import System
import System.Collections.Generic
import System.Diagnostics
import System.Net
import System.Net.Http
import System.Text
import System.Threading
import System.Threading.Tasks
import Xunit

// Controllable serialized ILogitBackend that simulates prefix steps, branch steps, and semaphore queuing
// deterministically without needing model weights.
public class ControllableLogitBackend : ILogitBackend {
    private let gate SemaphoreSlim = SemaphoreSlim(1, 1)
    private let inner DeterministicLogitBackend = DeterministicLogitBackend()

    public var PrefixSteps int32 = 1
    public var PrefixStepDelayMs int32 = 0
    public var BranchStepDelayMs int32 = 0

    // Optional hooks triggered during execution so tests can cancel deterministically mid-prefix or mid-branch.
    public var OnPrefixStep ((int32, CancellationToken) -> void)? = nil
    public var OnBranchStep ((int32, CancellationToken) -> void)? = nil

    private var scoreCalls int32 = 0
    private var completedPrefixSteps int32 = 0
    private var completedBranches int32 = 0

    public prop ScoreCalls int32 -> Volatile.Read(in scoreCalls)
    public prop CompletedPrefixSteps int32 -> Volatile.Read(in completedPrefixSteps)
    public prop CompletedBranches int32 -> Volatile.Read(in completedBranches)
    public prop Inner DeterministicLogitBackend -> inner

    public func Name() string -> "controllable"

    public func SetQuestionLogits(questionId string, logitsBySemanticKey map[string, float64]) {
        inner.SetQuestionLogits(questionId, logitsBySemanticKey)
    }

    public func SetQuestionLabelMass(questionId string, labelMass float64) {
        inner.SetQuestionLabelMass(questionId, labelMass)
    }

    public func ScoreBatch(batch PlannedPromptBatch, request DecisionRequest) BatchScoreResult {
        return ScoreBatch(batch, request, CancellationToken.None)
    }

    public func ScoreBatch(
        batch PlannedPromptBatch,
        request DecisionRequest,
        cancellationToken CancellationToken
    ) BatchScoreResult {
        cancellationToken.ThrowIfCancellationRequested()
        gate.Wait(cancellationToken)
        try {
            return ScoreBatchLocked(batch, request, cancellationToken)
        } finally {
            gate.Release()
        }
    }

    public async func ScoreBatchAsync(
        batch PlannedPromptBatch,
        request DecisionRequest,
        cancellationToken CancellationToken = default(CancellationToken)
    ) BatchScoreResult {
        cancellationToken.ThrowIfCancellationRequested()
        await gate.WaitAsync(cancellationToken).ConfigureAwait(false)
        try {
            cancellationToken.ThrowIfCancellationRequested()
            // The fake's hooks block on wait handles. Leave the pool free to run timer callbacks.
            return await Task
                .Factory
                .StartNew[BatchScoreResult](
                () -> ScoreBatchLocked(batch, request, cancellationToken),
                cancellationToken,
                TaskCreationOptions.LongRunning,
                TaskScheduler.Default
            )
                .ConfigureAwait(false)
        } finally {
            gate.Release()
        }
    }

    private func ScoreBatchLocked(
        batch PlannedPromptBatch,
        request DecisionRequest,
        cancellationToken CancellationToken
    ) BatchScoreResult {
        cancellationToken.ThrowIfCancellationRequested()
        Interlocked.Increment(ref scoreCalls)

        let steps = Math.Max(1, PrefixSteps)
        for s in 0 ... steps {
            cancellationToken.ThrowIfCancellationRequested()
            if let hook = OnPrefixStep {
                hook(s, cancellationToken)
            }
            if PrefixStepDelayMs > 0 {
                if cancellationToken.WaitHandle.WaitOne(PrefixStepDelayMs) {
                    cancellationToken.ThrowIfCancellationRequested()
                }
            }
            cancellationToken.ThrowIfCancellationRequested()
            Interlocked.Increment(ref completedPrefixSteps)
        }

        let fullResult = inner.ScoreBatch(batch, request, cancellationToken)
        let branchCount = batch.Branches.Length
        for b in 0 ... branchCount {
            cancellationToken.ThrowIfCancellationRequested()
            if let hook = OnBranchStep {
                hook(b, cancellationToken)
            }
            if BranchStepDelayMs > 0 {
                if cancellationToken.WaitHandle.WaitOne(BranchStepDelayMs) {
                    cancellationToken.ThrowIfCancellationRequested()
                }
            }
            cancellationToken.ThrowIfCancellationRequested()
            Interlocked.Increment(ref completedBranches)
        }

        return fullResult
    }
}

// Stub HttpMessageHandler that captures outbound headers and awaits cancellation cleanly.
public class BlockingHttpMessageHandler : HttpMessageHandler {
    public var CapturedTimeoutHeader string? = nil
    public var RequestStarted TaskCompletionSource[bool] = TaskCompletionSource[bool](
        TaskCreationOptions.RunContinuationsAsynchronously
    )
    public var DelayMs int32 = 10000
    public var ResponseJson string? = nil

    protected override func Send(
        request HttpRequestMessage,
        cancellationToken CancellationToken
    ) HttpResponseMessage {
        return SendAsync(request, cancellationToken).GetAwaiter().GetResult()
    }

    protected override async func SendAsync(
        request HttpRequestMessage,
        cancellationToken CancellationToken
    ) HttpResponseMessage {
        if request.Headers.TryGetValues("X-SystemOne-Timeout-Ms", out let values) {
            for v in values {
                CapturedTimeoutHeader = v
                break
            }
        }
        RequestStarted.TrySetResult(true)

        if DelayMs > 0 {
            await Task.Delay(DelayMs, cancellationToken).ConfigureAwait(false)
        }
        cancellationToken.ThrowIfCancellationRequested()

        let resp = HttpResponseMessage(HttpStatusCode.OK)
        resp.Content = StringContent(ResponseJson ?? "{}", Encoding.UTF8, "application/json")
        return resp
    }
}

// Scripted HttpMessageHandler for testing retries, structured upstream 504/499 translation,
// and monotonically shrinking X-SystemOne-Timeout-Ms headers across sync and async paths.
public class ScriptedHttpMessageHandler : HttpMessageHandler {
    private let lockObj object = Object()
    public var Responses List[(HttpStatusCode, string, int32)] = List[(HttpStatusCode, string, int32)]()
    public var CapturedTimeoutHeaders List[string] = List[string]()
    private var callCount int32 = 0

    public prop CallCount int32 -> Volatile.Read(in callCount)

    protected override func Send(
        request HttpRequestMessage,
        cancellationToken CancellationToken
    ) HttpResponseMessage {
        return SendAsync(request, cancellationToken).GetAwaiter().GetResult()
    }

    protected override async func SendAsync(
        request HttpRequestMessage,
        cancellationToken CancellationToken
    ) HttpResponseMessage {
        let idx = Interlocked.Increment(ref callCount) - 1
        var headerVal = ""
        if request.Headers.TryGetValues("X-SystemOne-Timeout-Ms", out let values) {
            for v in values {
                headerVal = v
                break
            }
        }
        lock lockObj {
            CapturedTimeoutHeaders.Add(headerVal)
        }

        let item = if idx < Responses.Count {
            Responses[idx]
        } else {
            Responses[Responses.Count - 1]
        }
        let (status, body, delayMs) = item
        if delayMs > 0 {
            await Task.Delay(delayMs, cancellationToken).ConfigureAwait(false)
        }
        cancellationToken.ThrowIfCancellationRequested()

        let resp = HttpResponseMessage(status)
        resp.Content = StringContent(body, Encoding.UTF8, "application/json")
        return resp
    }
}

// Stub HttpMessageHandler that ignores both timeout headers and cancellation tokens,
// returning 200 OK after a synchronous sleep to test post-response deadline enforcement.
public class UncooperativeSlowHttpMessageHandler : HttpMessageHandler {
    public var SleepMs int32 = 100
    public var ResponseJson string = "{}"

    protected override func Send(
        request HttpRequestMessage,
        cancellationToken CancellationToken
    ) HttpResponseMessage {
        Thread.Sleep(SleepMs)
        let resp = HttpResponseMessage(HttpStatusCode.OK)
        resp.Content = StringContent(ResponseJson, Encoding.UTF8, "application/json")
        return resp
    }

    protected override async func SendAsync(
        request HttpRequestMessage,
        cancellationToken CancellationToken
    ) HttpResponseMessage {
        await Task.Delay(SleepMs).ConfigureAwait(false)
        let resp = HttpResponseMessage(HttpStatusCode.OK)
        resp.Content = StringContent(ResponseJson, Encoding.UTF8, "application/json")
        return resp
    }
}

// Legacy ILogitBackend that only implements the original two-argument ScoreBatch method
// and ignores cancellation while sleeping.
public class LegacySlowLogitBackend : ILogitBackend {
    private let inner DeterministicLogitBackend = DeterministicLogitBackend()
    public var DelayMs int32 = 120
    public var OnEntered (() -> void)? = nil
    public var Gate ManualResetEventSlim? = nil
    private var finished int32 = 0

    public prop Finished bool -> Volatile.Read(in finished) != 0

    public func Name() string -> "legacy-slow"

    public func ScoreBatch(batch PlannedPromptBatch, request DecisionRequest) BatchScoreResult {
        if let cb = OnEntered {
            cb()
        }
        if let g = Gate {
            g.Wait(5000)
        } else if DelayMs > 0 {
            Thread.Sleep(DelayMs)
        }
        let result = inner.ScoreBatch(batch, request)
        Volatile.Write(ref finished, 1)
        return result
    }
}

@CollectionDefinition("DecisionDeadlines", DisableParallelization: true)
public class DecisionDeadlineCollection { }

@Collection("DecisionDeadlines")
public class CancellationAndDeadlineTests {
    shared {
        private func MakeChoiceRequest(stateText string = "Ticket about duplicate charge.") DecisionRequest {
            return DecisionRequest.Create(
                "jev-latest",
                stateText,
                NamedQuestion("team", Question.ChoiceFromKeys("Route ticket", "billing", "tech"))
            )
        }

        private func MakeMultiBranchRequest(permutations int32 = 2) DecisionRequest {
            let req = DecisionRequest.Create(
                "jev-latest",
                "Customer asks for refund on duplicate charge.",
                NamedQuestion("team", Question.ChoiceFromKeys("Route ticket", "billing", "tech")),
                NamedQuestion("refund", Question.Noul("Wants refund?", "Yes", "No"))
            )
            req.Options.Permutations = permutations
            return req
        }
    }

    @Fact
    public async func CancelBeforeStart_SkipsBackend_AndDistinguishesCancelledFromDeadlineExceeded() {
        let backend = ControllableLogitBackend()
        let client = DecisionClient(backend, "jev-latest")
        let req = CancellationAndDeadlineTests.MakeChoiceRequest()

        using let preCancelled = CancellationTokenSource()
        preCancelled.Cancel()

        // 1. Pre-cancelled token on DecideAsync throws OperationCanceledException and never invokes backend.
        await Assert.ThrowsAnyAsync[OperationCanceledException](() -> client.DecideAsync(req, preCancelled.Token))
        Assert.Equal(0, backend.ScoreCalls)

        // 2. Pre-cancelled token on TryDecideAsync returns DecisionStatus.Cancelled.
        let cancelOutcome = await client.TryDecideAsync(req, preCancelled.Token)
        Assert.Equal(DecisionStatus.Cancelled, cancelOutcome.Status)
        Assert.True(cancelOutcome.IsCancelled)
        Assert.False(cancelOutcome.IsDeadlineExceeded)
        Assert.False(cancelOutcome.IsNoAnswer)
        Assert.Null(cancelOutcome.Response)
        Assert.IsAssignableFrom[OperationCanceledException](cancelOutcome.Error)
        Assert.Equal(0, backend.ScoreCalls)

        // 3. Pre-cancelled token on synchronous Decide throws OperationCanceledException.
        Assert.ThrowsAny[OperationCanceledException](() -> client.Decide(req, preCancelled.Token))
        Assert.Equal(0, backend.ScoreCalls)

        // 4. Expired absolute Deadline before start throws DecisionDeadlineExceededException (TimeoutException).
        let expiredReq = CancellationAndDeadlineTests.MakeChoiceRequest()
        expiredReq.Options.Deadline = DateTimeOffset.UtcNow.AddMilliseconds(-50.0)
        let deadlineEx = await Assert.ThrowsAsync[DecisionDeadlineExceededException](
            () -> client.DecideAsync(expiredReq)
        )
        Assert.IsAssignableFrom[TimeoutException](deadlineEx)
        Assert.Equal(0, backend.ScoreCalls)

        let deadlineOutcome = await client.TryDecideAsync(expiredReq)
        Assert.Equal(DecisionStatus.DeadlineExceeded, deadlineOutcome.Status)
        Assert.True(deadlineOutcome.IsDeadlineExceeded)
        Assert.False(deadlineOutcome.IsCancelled)
        Assert.Null(deadlineOutcome.Response)
        Assert.IsType[DecisionDeadlineExceededException](deadlineOutcome.Error)
        Assert.Equal(0, backend.ScoreCalls)

        // 5. Zero relative Timeout before start also yields DeadlineExceeded without invoking backend.
        let zeroTimeoutOutcome = await client.TryDecideAsync(req, TimeSpan.Zero)
        Assert.Equal(DecisionStatus.DeadlineExceeded, zeroTimeoutOutcome.Status)
        Assert.Equal(0, backend.ScoreCalls)
    }

    @Fact
    public async func CancelMidPrefix_StopsBeforeRemainingStepsAndBranches() {
        let backend = ControllableLogitBackend()
        backend.PrefixSteps = 5
        backend.PrefixStepDelayMs = 4000
        backend.SetQuestionLogits("team", map[string, float64]{"billing": 3.0, "tech": 0.5})

        let enteredPrefixStep1 = TaskCompletionSource[bool](TaskCreationOptions.RunContinuationsAsynchronously)
        backend.OnPrefixStep = (step, _) -> {
            if step == 0 {
                enteredPrefixStep1.TrySetResult(true)
            }
        }

        let client = DecisionClient(backend, "jev-latest")
        let req = CancellationAndDeadlineTests.MakeChoiceRequest()

        using let cts = CancellationTokenSource()
        let sw = Stopwatch.StartNew()
        let task = client.TryDecideAsync(req, cts.Token)

        await enteredPrefixStep1.Task.WaitAsync(TimeSpan.FromSeconds(5.0))
        cts.Cancel()

        let outcome = await task.WaitAsync(TimeSpan.FromSeconds(5.0))
        sw.Stop()

        Assert.Equal(DecisionStatus.Cancelled, outcome.Status)
        Assert.True(outcome.IsCancelled)
        Assert.True(sw.ElapsedMilliseconds < 2000L, "Mid-prefix cancellation took too long: ${sw.ElapsedMilliseconds} ms")
        Assert.Equal(0, backend.CompletedBranches)
        Assert.True(backend.CompletedPrefixSteps < backend.PrefixSteps)
    }

    @Fact
    public async func DeadlineExceededMidPrefix_ReturnsDeadlineExceededAndThrowsTimeout() {
        let backend = ControllableLogitBackend()
        backend.PrefixSteps = 4
        backend.PrefixStepDelayMs = 5000

        let client = DecisionClient(backend, "jev-latest")
        let req = CancellationAndDeadlineTests.MakeChoiceRequest()
        req.Options.Timeout = TimeSpan.FromMilliseconds(60.0)

        let sw = Stopwatch.StartNew()
        let outcome = await client.TryDecideAsync(req)
        sw.Stop()

        Assert.Equal(DecisionStatus.DeadlineExceeded, outcome.Status)
        Assert.True(outcome.IsDeadlineExceeded)
        Assert.False(outcome.IsCancelled)
        Assert.IsType[DecisionDeadlineExceededException](outcome.Error)
        Assert.True(sw.ElapsedMilliseconds < 2000L, "Deadline mid-prefix took too long: ${sw.ElapsedMilliseconds} ms")
        Assert.Equal(0, backend.CompletedBranches)

        // Throwing API throws DecisionDeadlineExceededException (subclass of TimeoutException).
        await Assert.ThrowsAsync[DecisionDeadlineExceededException](() -> client.DecideAsync(req))
    }

    @Fact
    public async func CancelMidBranch_StopsBeforeEvaluatingRemainingBranches() {
        let backend = ControllableLogitBackend()
        backend.PrefixSteps = 1
        backend.PrefixStepDelayMs = 0
        backend.BranchStepDelayMs = 0

        let inSecondBranch = TaskCompletionSource[bool](TaskCreationOptions.RunContinuationsAsynchronously)
        backend.OnBranchStep = (branchIdx, ct) -> {
            if branchIdx == 1 {
                inSecondBranch.TrySetResult(true)
                if ct.WaitHandle.WaitOne(5000) {
                    ct.ThrowIfCancellationRequested()
                }
            }
        }

        let client = DecisionClient(backend, "jev-latest")
        // 2 questions x 2 permutations = 4 branches
        let req = CancellationAndDeadlineTests.MakeMultiBranchRequest(2)

        using let cts = CancellationTokenSource()
        let sw = Stopwatch.StartNew()
        let task = client.TryDecideAsync(req, cts.Token)

        await inSecondBranch.Task.WaitAsync(TimeSpan.FromSeconds(5.0))
        cts.Cancel()

        let outcome = await task.WaitAsync(TimeSpan.FromSeconds(5.0))
        sw.Stop()

        Assert.Equal(DecisionStatus.Cancelled, outcome.Status)
        Assert.True(outcome.IsCancelled)
        Assert.Equal(1, backend.CompletedBranches)
        Assert.True(sw.ElapsedMilliseconds < 2000L, "Mid-branch cancellation took too long: ${sw.ElapsedMilliseconds} ms")
    }

    @Fact
    public async func DeadlineExceededMidBranch_StopsBeforeRemainingBranches() {
        let backend = ControllableLogitBackend()
        backend.PrefixSteps = 1
        backend.BranchStepDelayMs = 0
        backend.OnBranchStep = (branchIdx, ct) -> {
            if branchIdx == 1 {
                if ct.WaitHandle.WaitOne(5000) {
                    ct.ThrowIfCancellationRequested()
                }
            }
        }

        let client = DecisionClient(backend, "jev-latest")
        let req = CancellationAndDeadlineTests.MakeMultiBranchRequest(2)

        let sw = Stopwatch.StartNew()
        let outcome = await client.TryDecideAsync(req, TimeSpan.FromMilliseconds(60.0))
        sw.Stop()

        Assert.Equal(DecisionStatus.DeadlineExceeded, outcome.Status)
        Assert.True(outcome.IsDeadlineExceeded)
        Assert.Equal(1, backend.CompletedBranches)
        Assert.True(sw.ElapsedMilliseconds < 2000L, "Mid-branch deadline took too long: ${sw.ElapsedMilliseconds} ms")
    }

    @Fact
    public async func TryDecideAsync_DistinguishesSucceeded_Cancelled_DeadlineExceeded_NoAnswer_And_Failed() {
        let backend = DeterministicLogitBackend()
        backend.SetQuestionLogits("team", map[string, float64]{"billing": 3.0, "tech": 0.2})
        let client = DecisionClient(backend, "jev-latest")

        // 1. Succeeded
        let okOutcome = await client.TryDecideAsync(CancellationAndDeadlineTests.MakeChoiceRequest())
        Assert.Equal(DecisionStatus.Succeeded, okOutcome.Status)
        Assert.True(okOutcome.IsSuccess)
        Assert.NotNull(okOutcome.Response)
        Assert.Null(okOutcome.Error)
        Assert.Equal("billing", okOutcome.Response!!.GetAnswer("team")!!.SelectedChoice)

        // 2. NoAnswer (low label mass)
        backend.SetQuestionLabelMass("team", 0.01)
        let lowMassReq = CancellationAndDeadlineTests.MakeChoiceRequest()
        lowMassReq.Options.MinLabelMass = 0.10
        let noAnswerOutcome = await client.TryDecideAsync(lowMassReq)
        Assert.Equal(DecisionStatus.NoAnswer, noAnswerOutcome.Status)
        Assert.True(noAnswerOutcome.IsNoAnswer)
        Assert.False(noAnswerOutcome.IsCancelled)
        Assert.False(noAnswerOutcome.IsDeadlineExceeded)
        Assert.False(noAnswerOutcome.IsFailed)
        Assert.Null(noAnswerOutcome.Response)
        Assert.IsType[LowLabelMassException](noAnswerOutcome.Error)
        Assert.Null(client.TryDecide(lowMassReq))
        backend.SetQuestionLabelMass("team", 0.99)

        // 3. Failed (validation error)
        let invalidReq = DecisionRequest()
        invalidReq.Model = ""
        let failedOutcome = await client.TryDecideAsync(invalidReq)
        Assert.Equal(DecisionStatus.Failed, failedOutcome.Status)
        Assert.True(failedOutcome.IsFailed)
        Assert.False(failedOutcome.IsNoAnswer)
        Assert.IsType[DecisionValidationException](failedOutcome.Error)

        // 4. Caller cancel takes precedence over configured deadline when both are cancelled/set.
        using let cts = CancellationTokenSource()
        cts.Cancel()
        let reqWithDeadline = CancellationAndDeadlineTests.MakeChoiceRequest()
        reqWithDeadline.Options.Timeout = TimeSpan.Zero
        let cancelWinsOutcome = await client.TryDecideAsync(reqWithDeadline, cts.Token)
        Assert.Equal(DecisionStatus.Cancelled, cancelWinsOutcome.Status)

        // 5. TryDecide (legacy sync API) still returns nil on deadline and validation failure.
        Assert.Null(client.TryDecide(reqWithDeadline))
        Assert.Null(client.TryDecide(invalidReq))
    }

    @Fact
    public async func QueuedCallerCanCancelWithoutBlocking_AndNextQueuedDecisionStartsAfterInFlightAbort() {
        let backend = ControllableLogitBackend()
        backend.PrefixSteps = 1
        backend.SetQuestionLogits("team", map[string, float64]{"billing": 3.2, "tech": 0.1})

        let req1Started = TaskCompletionSource[bool](TaskCreationOptions.RunContinuationsAsynchronously)
        var blockFirst = true
        backend.OnPrefixStep = (_, ct) -> {
            if blockFirst {
                blockFirst = false
                req1Started.TrySetResult(true)
                if ct.WaitHandle.WaitOne(10000) {
                    ct.ThrowIfCancellationRequested()
                }
            }
        }

        let client = DecisionClient(backend, "jev-latest")

        // Start Request 1 (will hold the backend semaphore until cancelled).
        using let cts1 = CancellationTokenSource()
        let task1 = client.TryDecideAsync(CancellationAndDeadlineTests.MakeChoiceRequest("req-1"), cts1.Token)
        await req1Started.Task.WaitAsync(TimeSpan.FromSeconds(5.0))

        // Queue Request 2 with a short timeout while Request 1 holds the semaphore.
        let sw2 = Stopwatch.StartNew()
        let outcome2 = await client.TryDecideAsync(
            CancellationAndDeadlineTests.MakeChoiceRequest("req-2"),
            TimeSpan.FromMilliseconds(50.0)
        )
        sw2.Stop()

        // Request 2 must time out promptly while queued, without cancelling Request 1.
        Assert.Equal(DecisionStatus.DeadlineExceeded, outcome2.Status)
        Assert.True(sw2.ElapsedMilliseconds < 1500L, "Queued timeout took too long: ${sw2.ElapsedMilliseconds} ms")
        Assert.False(task1.IsCompleted)

        // Queue Request 3 behind Request 1.
        let task3 = client.TryDecideAsync(CancellationAndDeadlineTests.MakeChoiceRequest("req-3"))
        await Task.Delay(30)
        Assert.False(task3.IsCompleted)

        // Now cancel Request 1 -> Request 1 aborts, releases semaphore, and Request 3 completes promptly!
        let swHandoff = Stopwatch.StartNew()
        cts1.Cancel()

        let outcome1 = await task1.WaitAsync(TimeSpan.FromSeconds(5.0))
        let outcome3 = await task3.WaitAsync(TimeSpan.FromSeconds(5.0))
        swHandoff.Stop()

        Assert.Equal(DecisionStatus.Cancelled, outcome1.Status)
        Assert.Equal(DecisionStatus.Succeeded, outcome3.Status)
        Assert.Equal("billing", outcome3.Response!!.GetAnswer("team")!!.SelectedChoice)
        Assert.True(swHandoff.ElapsedMilliseconds < 1500L, "Queued handoff took too long: ${swHandoff.ElapsedMilliseconds} ms")
    }

    @Fact
    public async func SyncDecideAndAsyncHelpers_HonorDeadlinesAndCancellation() {
        let backend = ControllableLogitBackend()
        backend.PrefixSteps = 2
        backend.PrefixStepDelayMs = 4000
        let client = DecisionClient(backend, "jev-latest")

        let req = CancellationAndDeadlineTests.MakeChoiceRequest()
        req.Options.Timeout = TimeSpan.FromMilliseconds(60.0)

        let sw = Stopwatch.StartNew()
        Assert.Throws[DecisionDeadlineExceededException](() -> client.Decide(req))
        sw.Stop()
        Assert.True(sw.ElapsedMilliseconds < 2000L)

        // Async convenience helpers on a fast deterministic backend
        let fastBackend = DeterministicLogitBackend()
        fastBackend.SetQuestionLogits("choice", map[string, float64]{"yes": 3.0, "no": 0.1})
        fastBackend.SetQuestionLogits("score", map[string, float64]{"0": 0.0, "1": 1.0, "2": 3.5})
        fastBackend.SetQuestionLogits("noul", map[string, float64]{"true": 2.8, "false": 0.2})
        let fastClient = DecisionClient(fastBackend, "jev-latest")

        let choiceAns = await fastClient.DecideChoiceAsync(
            "Approved.",
            "Pick one",
            CancellationToken.None,
            ChoiceOption("yes"),
            ChoiceOption("no")
        )
        Assert.Equal("yes", choiceAns.SelectedChoice)

        let scoreAns = await fastClient.DecideScoreAsync(
            "Urgent.",
            "Rate urgency",
            CancellationToken.None,
            "Low",
            "Med",
            "High"
        )
        Assert.True(scoreAns.ScoreValue > 1.5)

        let noulProb = await fastClient.DecideNoulAsync("Eligible.", "Is eligible?")
        Assert.True(noulProb > 0.85)
    }

    @Fact
    public async func HttpBackends_ForwardCancellationAndTimeoutHeaders() {
        // 1. SystemOneHttpBackend forwards X-SystemOne-Timeout-Ms and cancels in-flight HTTP call promptly.
        using let sysHandler = BlockingHttpMessageHandler()
        sysHandler.DelayMs = 10000
        using let sysHttpClient = HttpClient(sysHandler)
        let sysBackend = SystemOneHttpBackend(sysHttpClient, "http://127.0.0.1:19999/v1/systemone", nil, 0)
        let sysClient = DecisionClient(sysBackend, "jev-latest")

        let req = CancellationAndDeadlineTests.MakeChoiceRequest()
        req.Options.Timeout = TimeSpan.FromMilliseconds(80.0)

        let sw = Stopwatch.StartNew()
        let sysOutcome = await sysClient.TryDecideAsync(req)
        sw.Stop()

        Assert.Equal(DecisionStatus.DeadlineExceeded, sysOutcome.Status)
        Assert.NotNull(sysHandler.CapturedTimeoutHeader)
        Assert.True(Int64.TryParse(sysHandler.CapturedTimeoutHeader, out let parsedMs))
        Assert.True(parsedMs > 0L && parsedMs <= 80L, "Expected timeout header in (0, 80], got $parsedMs")
        Assert.True(sw.ElapsedMilliseconds < 2000L)

        // 2. OllamaRawBackend forwards CancellationToken and cancels in-flight HTTP call promptly.
        using let ollamaHandler = BlockingHttpMessageHandler()
        ollamaHandler.DelayMs = 10000
        using let ollamaHttpClient = HttpClient(ollamaHandler)
        let ollamaBackend = OllamaRawBackend(ollamaHttpClient, "http://127.0.0.1:11434", 20, 2)
        ollamaBackend.MaxRetries = 0
        let ollamaClient = DecisionClient(ollamaBackend, "qwen3:0.6b")

        using let cts = CancellationTokenSource()
        let ollamaTask = ollamaClient.TryDecideAsync(CancellationAndDeadlineTests.MakeChoiceRequest(), cts.Token)
        await ollamaHandler.RequestStarted.Task.WaitAsync(TimeSpan.FromSeconds(5.0))
        cts.Cancel()

        let ollamaOutcome = await ollamaTask.WaitAsync(TimeSpan.FromSeconds(5.0))
        Assert.Equal(DecisionStatus.Cancelled, ollamaOutcome.Status)
    }

    @Fact
    public async func SystemOneServer_HonorsCancellationAndDeadlines() {
        let backend = ControllableLogitBackend()
        backend.PrefixSteps = 2
        backend.PrefixStepDelayMs = 5000

        let client = DecisionClient(backend, "jev-1.13.0")
        using let server = SystemOneServer(client, "jev-1.13.0")

        let reqJson = SystemOneHttpBackend.SerializeSystemOneRequest(CancellationAndDeadlineTests.MakeChoiceRequest())

        // 1. Deadline exceeded -> HTTP 504 with code "deadline_exceeded"
        let respTimeout = await server.HandleRawRequestAsync(
            "POST",
            "/v1/systemone",
            nil,
            reqJson,
            CancellationToken.None,
            TimeSpan.FromMilliseconds(50.0)
        )
        Assert.Equal(504, respTimeout.StatusCode)
        Assert.Contains("deadline_exceeded", respTimeout.ResponseBody)

        // 2. Caller cancellation -> HTTP 499 with code "cancelled"
        using let cts = CancellationTokenSource()
        cts.Cancel()
        let respCancelled = await server.HandleRawRequestAsync(
            "POST",
            "/v1/systemone",
            nil,
            reqJson,
            cts.Token,
            nil
        )
        Assert.Equal(499, respCancelled.StatusCode)
        Assert.Contains("cancelled", respCancelled.ResponseBody)

        // 3. Live loopback HTTP listener respects X-SystemOne-Timeout-Ms header -> HTTP 504
        let port = server.Start(0)
        using let httpClient = HttpClient()
        using let httpReq = HttpRequestMessage(HttpMethod.Post, "http://127.0.0.1:$port/v1/systemone")
        httpReq.Headers.TryAddWithoutValidation("X-SystemOne-Timeout-Ms", "50")
        httpReq.Content = StringContent(reqJson, Encoding.UTF8, "application/json")
        using let httpResp = await httpClient.SendAsync(httpReq)
        Assert.Equal(504, int32(httpResp.StatusCode))
    }

    @Fact
    public async func SystemOneServer_PreservesDefaultOptionsDeadlines_AndTreatsInfiniteTimeoutAsUnbounded() {
        let backend = ControllableLogitBackend()
        backend.PrefixSteps = 2
        backend.PrefixStepDelayMs = 4000

        let client = DecisionClient(backend, "jev-1.13.0")
        let reqJson = SystemOneHttpBackend.SerializeSystemOneRequest(CancellationAndDeadlineTests.MakeChoiceRequest())

        // 1. Client.DefaultOptions.Timeout is cloned and enforced by SystemOneServer.
        client.DefaultOptions.Timeout = TimeSpan.FromMilliseconds(50.0)
        client.DefaultOptions.Deadline = nil
        using let server1 = SystemOneServer(client, "jev-1.13.0")
        let respDefaultTimeout = await server1.HandleRawRequestAsync("POST", "/v1/systemone", nil, reqJson)
        Assert.Equal(504, respDefaultTimeout.StatusCode)
        Assert.Contains("deadline_exceeded", respDefaultTimeout.ResponseBody)

        // 2. Client.DefaultOptions.Deadline (already in the past) is cloned and enforced by SystemOneServer.
        client.DefaultOptions.Timeout = nil
        client.DefaultOptions.Deadline = DateTimeOffset.UtcNow.AddMilliseconds(-50.0)
        using let server2 = SystemOneServer(client, "jev-1.13.0")
        let respDefaultDeadline = await server2.HandleRawRequestAsync("POST", "/v1/systemone", nil, reqJson)
        Assert.Equal(504, respDefaultDeadline.StatusCode)
        Assert.Contains("deadline_exceeded", respDefaultDeadline.ResponseBody)

        // 3. Timeout.InfiniteTimeSpan in Client.DefaultOptions is treated as unbounded,
        //    so server.DefaultRequestTimeout and per-request header timeout still apply.
        client.DefaultOptions.Timeout = Timeout.InfiniteTimeSpan
        client.DefaultOptions.Deadline = nil
        using let server3 = SystemOneServer(client, "jev-1.13.0")
        server3.DefaultRequestTimeout = TimeSpan.FromMilliseconds(50.0)
        let respInfinite = await server3.HandleRawRequestAsync("POST", "/v1/systemone", nil, reqJson)
        Assert.Equal(504, respInfinite.StatusCode)
        Assert.Contains("deadline_exceeded", respInfinite.ResponseBody)
    }

    @Fact
    public async func SystemOneHttpBackend_TranslatesStructured504And499WithoutRetrying_WhileRetryingPlain504() {
        let okJson = "{\"model\":\"jev-1.13.0\",\"answers\":{\"team\":{\"type\":\"choice\",\"choice\":\"billing\",\"confidence\":0.9,\"probabilities\":{\"billing\":0.95,\"tech\":0.05}}},\"usage\":{\"input_tokens\":10,\"output_tokens\":0}}"

        // 1. Structured 504 deadline_exceeded -> DecisionDeadlineExceededException (no retries) in async & sync paths.
        using let h504 = ScriptedHttpMessageHandler()
        h504.Responses.Add((HttpStatusCode.GatewayTimeout, "{\"error\":\"Decision exceeded timeout\",\"code\":\"deadline_exceeded\"}", 0))
        using let hc504 = HttpClient(h504)
        let backend504 = SystemOneHttpBackend(hc504, "http://127.0.0.1:19999/v1/systemone", nil, 3)
        backend504.RetryBaseDelayMs = 1
        let client504 = DecisionClient(backend504, "jev-latest")

        let async504Outcome = await client504.TryDecideAsync(CancellationAndDeadlineTests.MakeChoiceRequest())
        Assert.Equal(DecisionStatus.DeadlineExceeded, async504Outcome.Status)
        Assert.IsType[DecisionDeadlineExceededException](async504Outcome.Error)
        Assert.Equal(1, h504.CallCount)

        let sync504Outcome = client504.TryDecideOutcome(CancellationAndDeadlineTests.MakeChoiceRequest())
        Assert.Equal(DecisionStatus.DeadlineExceeded, sync504Outcome.Status)
        Assert.IsType[DecisionDeadlineExceededException](sync504Outcome.Error)
        Assert.Equal(2, h504.CallCount)

        // 2. Structured 499 cancelled -> OperationCanceledException / Cancelled (no retries) in async & sync paths.
        using let h499 = ScriptedHttpMessageHandler()
        h499.Responses.Add((HttpStatusCode(499), "{\"error\":\"Decision cancelled\",\"code\":\"cancelled\"}", 0))
        using let hc499 = HttpClient(h499)
        let backend499 = SystemOneHttpBackend(hc499, "http://127.0.0.1:19999/v1/systemone", nil, 3)
        backend499.RetryBaseDelayMs = 1
        let client499 = DecisionClient(backend499, "jev-latest")

        let async499Outcome = await client499.TryDecideAsync(CancellationAndDeadlineTests.MakeChoiceRequest())
        Assert.Equal(DecisionStatus.Cancelled, async499Outcome.Status)
        Assert.IsAssignableFrom[OperationCanceledException](async499Outcome.Error)
        Assert.Equal(1, h499.CallCount)

        let sync499Outcome = client499.TryDecideOutcome(CancellationAndDeadlineTests.MakeChoiceRequest())
        Assert.Equal(DecisionStatus.Cancelled, sync499Outcome.Status)
        Assert.IsAssignableFrom[OperationCanceledException](sync499Outcome.Error)
        Assert.Equal(2, h499.CallCount)

        // 3. Plain proxy 504 (no structured deadline_exceeded code) still retries and succeeds.
        using let hPlain504 = ScriptedHttpMessageHandler()
        hPlain504.Responses.Add((HttpStatusCode.GatewayTimeout, "upstream gateway timeout", 0))
        hPlain504.Responses.Add((HttpStatusCode.OK, okJson, 0))
        using let hcPlain = HttpClient(hPlain504)
        let backendPlain = SystemOneHttpBackend(hcPlain, "http://127.0.0.1:19999/v1/systemone", nil, 2)
        backendPlain.RetryBaseDelayMs = 1
        let clientPlain = DecisionClient(backendPlain, "jev-latest")

        let plainOutcome = await clientPlain.TryDecideAsync(CancellationAndDeadlineTests.MakeChoiceRequest())
        Assert.Equal(DecisionStatus.Succeeded, plainOutcome.Status)
        Assert.Equal(2, hPlain504.CallCount)
    }

    @Fact
    public async func SystemOneHttpBackend_ForwardsExplicitTimeoutWithoutMutatingOptions_AndShrinksRemainingBudgetOnRetries() {
        let okJson = "{\"model\":\"jev-1.13.0\",\"answers\":{\"team\":{\"type\":\"choice\",\"choice\":\"billing\",\"confidence\":0.9,\"probabilities\":{\"billing\":0.95,\"tech\":0.05}}},\"usage\":{\"input_tokens\":10,\"output_tokens\":0}}"

        using let handler = ScriptedHttpMessageHandler()
        handler.Responses.Add((HttpStatusCode.ServiceUnavailable, "{\"error\":\"busy\"}", 45))
        handler.Responses.Add((HttpStatusCode.OK, okJson, 0))
        using let httpClient = HttpClient(handler)
        let backend = SystemOneHttpBackend(httpClient, "http://127.0.0.1:19999/v1/systemone", nil, 2)
        backend.RetryBaseDelayMs = 35
        let client = DecisionClient(backend, "jev-latest")

        let req = CancellationAndDeadlineTests.MakeChoiceRequest()
        Assert.Null(req.Options.Timeout)
        Assert.Null(req.Options.Deadline)

        // Pass explicit timeout argument (500ms); verify Options are not mutated and retry header shrinks.
        let outcome = await client.TryDecideAsync(req, TimeSpan.FromMilliseconds(500.0))
        Assert.Equal(DecisionStatus.Succeeded, outcome.Status)
        Assert.Null(req.Options.Timeout)
        Assert.Null(req.Options.Deadline)
        Assert.Equal(2, handler.CapturedTimeoutHeaders.Count)

        Assert.True(Int64.TryParse(handler.CapturedTimeoutHeaders[0], out let firstMs))
        Assert.True(Int64.TryParse(handler.CapturedTimeoutHeaders[1], out let secondMs))
        Assert.True(firstMs > 0L && firstMs <= 500L, "Expected first header in (0, 500], got $firstMs")
        Assert.True(
            secondMs > 0L && secondMs < firstMs,
            "Expected retry timeout header to shrink monotonically: first=$firstMs, second=$secondMs"
        )

        // When relative Options.Timeout is exhausted during attempt 1 + backoff, do not send a doomed retry.
        using let exhaustedHandler = ScriptedHttpMessageHandler()
        exhaustedHandler.Responses.Add((HttpStatusCode.ServiceUnavailable, "{\"error\":\"busy\"}", 40))
        exhaustedHandler.Responses.Add((HttpStatusCode.OK, okJson, 0))
        using let hcExhausted = HttpClient(exhaustedHandler)
        let backendExhausted = SystemOneHttpBackend(hcExhausted, "http://127.0.0.1:19999/v1/systemone", nil, 2)
        backendExhausted.RetryBaseDelayMs = 80
        let clientExhausted = DecisionClient(backendExhausted, "jev-latest")

        let tightReq = CancellationAndDeadlineTests.MakeChoiceRequest()
        tightReq.Options.Timeout = TimeSpan.FromMilliseconds(75.0)
        let exhaustedOutcome = await clientExhausted.TryDecideAsync(tightReq)
        Assert.Equal(DecisionStatus.DeadlineExceeded, exhaustedOutcome.Status)
        Assert.Equal(1, exhaustedHandler.CallCount)
    }

    @Fact
    public async func LegacyNonCooperativeBackend_RechecksCancellationAndDeadlineAfterScoring() {
        let backend = LegacySlowLogitBackend()
        backend.DelayMs = 120
        let client = DecisionClient(backend, "jev-latest")
        let req = CancellationAndDeadlineTests.MakeChoiceRequest()

        // 1. Sync Decide / TryDecideOutcome: legacy backend finishes after 40ms deadline -> DeadlineExceeded.
        let syncOutcome = client.TryDecideOutcome(req, TimeSpan.FromMilliseconds(40.0))
        Assert.Equal(DecisionStatus.DeadlineExceeded, syncOutcome.Status)
        Assert.Throws[DecisionDeadlineExceededException](() -> client.Decide(req, TimeSpan.FromMilliseconds(40.0)))

        // 2. Async DecideAsync / TryDecideAsync: legacy backend finishes after 40ms deadline -> DeadlineExceeded.
        let asyncOutcome = await client.TryDecideAsync(req, TimeSpan.FromMilliseconds(40.0))
        Assert.Equal(DecisionStatus.DeadlineExceeded, asyncOutcome.Status)
        await Assert.ThrowsAsync[DecisionDeadlineExceededException](
            () -> client.DecideAsync(req, TimeSpan.FromMilliseconds(40.0))
        )

        // 3. Caller cancels while legacy backend is running -> Cancelled (not Succeeded).
        using let cts = CancellationTokenSource()
        backend.OnEntered = () -> {
            cts.Cancel()
        }
        let cancelSyncOutcome = client.TryDecideOutcome(req, cts.Token)
        Assert.Equal(DecisionStatus.Cancelled, cancelSyncOutcome.Status)

        using let cts2 = CancellationTokenSource()
        backend.OnEntered = () -> {
            cts2.Cancel()
        }
        let cancelAsyncOutcome = await client.TryDecideAsync(req, cts2.Token)
        Assert.Equal(DecisionStatus.Cancelled, cancelAsyncOutcome.Status)
    }

    @Fact
    public async func SystemOneHttpBackend_DirectPassthrough_EnforcesLocalDeadlinesWhenUpstreamIgnoresHeader() {
        let okJson = "{\"model\":\"jev-1.13.0\",\"answers\":{\"team\":{\"type\":\"choice\",\"choice\":\"billing\",\"confidence\":0.9,\"probabilities\":{\"billing\":0.95,\"tech\":0.05}}},\"usage\":{\"input_tokens\":10,\"output_tokens\":0}}"

        // 1. Direct DecidePassthroughAsync and DecidePassthrough cancel a slow upstream via local deadline CTS.
        using let slowHandler = BlockingHttpMessageHandler()
        slowHandler.DelayMs = 10000
        slowHandler.ResponseJson = okJson
        using let slowHttp = HttpClient(slowHandler)
        let backend = SystemOneHttpBackend(slowHttp, "http://127.0.0.1:19999/v1/systemone", nil, 0)

        let req = CancellationAndDeadlineTests.MakeChoiceRequest()
        req.Options.Timeout = TimeSpan.FromMilliseconds(50.0)

        let swAsync = Stopwatch.StartNew()
        await Assert.ThrowsAsync[DecisionDeadlineExceededException](() -> backend.DecidePassthroughAsync(req))
        swAsync.Stop()
        Assert.True(swAsync.ElapsedMilliseconds < 2000L, "Direct async passthrough took ${swAsync.ElapsedMilliseconds} ms")

        let swSync = Stopwatch.StartNew()
        Assert.Throws[DecisionDeadlineExceededException](() -> backend.DecidePassthrough(req))
        swSync.Stop()
        Assert.True(swSync.ElapsedMilliseconds < 2000L, "Direct sync passthrough took ${swSync.ElapsedMilliseconds} ms")

        // 2. Uncooperative upstream that ignores both header and cancellation token still cannot return success after expiry.
        using let uncoopHandler = UncooperativeSlowHttpMessageHandler()
        uncoopHandler.SleepMs = 110
        uncoopHandler.ResponseJson = okJson
        using let uncoopHttp = HttpClient(uncoopHandler)
        let uncoopBackend = SystemOneHttpBackend(uncoopHttp, "http://127.0.0.1:19999/v1/systemone", nil, 0)

        let tightReq = CancellationAndDeadlineTests.MakeChoiceRequest()
        tightReq.Options.Timeout = TimeSpan.FromMilliseconds(40.0)

        await Assert.ThrowsAsync[DecisionDeadlineExceededException](() -> uncoopBackend.DecidePassthroughAsync(tightReq))
        Assert.Throws[DecisionDeadlineExceededException](() -> uncoopBackend.DecidePassthrough(tightReq))

        // 3. Direct passthrough distinguishes caller cancellation from deadline expiration.
        using let callerCts = CancellationTokenSource()
        callerCts.Cancel()
        await Assert.ThrowsAnyAsync[OperationCanceledException](
            () -> backend.DecidePassthroughAsync(req, callerCts.Token)
        )
    }

    @Fact
    public async func LegacySyncOnlyBackend_DoesNotBlockAsyncCaller_AllowsSameThreadCancelAndAwaitsCompletion() {
        using let releaseGate = ManualResetEventSlim(false)
        let entered = TaskCompletionSource[bool](TaskCreationOptions.RunContinuationsAsynchronously)
        let backend = LegacySlowLogitBackend()
        backend.Gate = releaseGate
        backend.OnEntered = () -> {
            entered.TrySetResult(true)
        }

        let client = DecisionClient(backend, "jev-latest")
        let req = CancellationAndDeadlineTests.MakeChoiceRequest()

        using let cts = CancellationTokenSource()
        let swStart = Stopwatch.StartNew()
        let decisionTask = client.TryDecideAsync(req, cts.Token)
        swStart.Stop()

        // Calling TryDecideAsync must return a pending task immediately without blocking the caller thread.
        Assert.False(decisionTask.IsCompleted)
        Assert.True(swStart.ElapsedMilliseconds < 1000L)

        // Wait until the legacy backend is actively executing on a worker thread, then cancel from this thread.
        await entered.Task.WaitAsync(TimeSpan.FromSeconds(5.0))
        cts.Cancel()

        // Must NOT abandon the running legacy backend while it is still executing.
        await Task.Delay(40)
        Assert.False(backend.Finished)
        Assert.False(decisionTask.IsCompleted)

        // Once the legacy backend finishes, TryDecideAsync settles as Cancelled (not Succeeded).
        releaseGate.Set()
        let outcome = await decisionTask.WaitAsync(TimeSpan.FromSeconds(5.0))
        Assert.True(backend.Finished)
        Assert.Equal(DecisionStatus.Cancelled, outcome.Status)
    }

    @Fact
    public async func LongFutureDeadlinesBeyond49Days_SucceedOnDecisionClientAndDirectHttpPassthrough() {
        let okJson = "{\"model\":\"jev-1.13.0\",\"answers\":{\"team\":{\"type\":\"choice\",\"choice\":\"billing\",\"confidence\":0.9,\"probabilities\":{\"billing\":0.95,\"tech\":0.05}}},\"usage\":{\"input_tokens\":10,\"output_tokens\":0}}"

        // 1. DecisionClient with a 60-day Deadline and 60-day Timeout (exceeds uint.MaxValue - 1 ms ~ 49.7 days).
        let backend = DeterministicLogitBackend()
        backend.SetQuestionLogits("team", map[string, float64]{"billing": 3.0, "tech": 0.2})
        let client = DecisionClient(backend, "jev-latest")

        let req60DaysDeadline = CancellationAndDeadlineTests.MakeChoiceRequest()
        req60DaysDeadline.Options.Deadline = DateTimeOffset.UtcNow.AddDays(60.0)
        let asyncDeadlineOutcome = await client.TryDecideAsync(req60DaysDeadline)
        Assert.Equal(DecisionStatus.Succeeded, asyncDeadlineOutcome.Status)
        let syncDeadlineOutcome = client.TryDecideOutcome(req60DaysDeadline)
        Assert.Equal(DecisionStatus.Succeeded, syncDeadlineOutcome.Status)

        let req60DaysTimeout = CancellationAndDeadlineTests.MakeChoiceRequest()
        req60DaysTimeout.Options.Timeout = TimeSpan.FromDays(60.0)
        let asyncTimeoutOutcome = await client.TryDecideAsync(req60DaysTimeout)
        Assert.Equal(DecisionStatus.Succeeded, asyncTimeoutOutcome.Status)
        let syncTimeoutOutcome = client.TryDecideOutcome(req60DaysTimeout)
        Assert.Equal(DecisionStatus.Succeeded, syncTimeoutOutcome.Status)

        // 2. Direct SystemOneHttpBackend.DecidePassthrough / DecidePassthroughAsync with 60-day deadline.
        using let handler = ScriptedHttpMessageHandler()
        handler.Responses.Add((HttpStatusCode.OK, okJson, 0))
        using let httpClient = HttpClient(handler)
        let httpBackend = SystemOneHttpBackend(httpClient, "http://127.0.0.1:19999/v1/systemone", nil, 0)

        let asyncResp = await httpBackend.DecidePassthroughAsync(req60DaysDeadline)
        Assert.Equal("billing", asyncResp.GetAnswer("team")!!.SelectedChoice)
        let syncResp = httpBackend.DecidePassthrough(req60DaysTimeout)
        Assert.Equal("billing", syncResp.GetAnswer("team")!!.SelectedChoice)
    }

    @Fact
    public async func SystemOneServer_OutOfRangeOrMalformedTimeoutHeader_ReturnsHttp400() {
        let backend = DeterministicLogitBackend()
        let client = DecisionClient(backend, "jev-1.13.0")
        using let server = SystemOneServer(client, "jev-1.13.0")
        server.DefaultRequestTimeout = TimeSpan.FromMilliseconds(500.0)

        let (overflowOk, _, overflowJson) = SystemOneServer.TryParseTimeoutHeaderValue("1e100")
        Assert.False(overflowOk)
        Assert.Contains("invalid_timeout", overflowJson)

        let (badOk, _, badJson) = SystemOneServer.TryParseTimeoutHeaderValue("not-a-number")
        Assert.False(badOk)
        Assert.Contains("invalid_timeout", badJson)

        let port = server.Start(0)
        let reqJson = SystemOneHttpBackend.SerializeSystemOneRequest(CancellationAndDeadlineTests.MakeChoiceRequest())
        using let httpClient = HttpClient()

        // 1e100 overflows TimeSpan.FromMilliseconds -> must return structured HTTP 400 (not abort connection).
        using let overflowReq = HttpRequestMessage(HttpMethod.Post, "http://127.0.0.1:$port/v1/systemone")
        overflowReq.Headers.TryAddWithoutValidation("X-SystemOne-Timeout-Ms", "1e100")
        overflowReq.Content = StringContent(reqJson, Encoding.UTF8, "application/json")
        using let overflowResp = await httpClient.SendAsync(overflowReq)
        let overflowBody = await overflowResp.Content.ReadAsStringAsync()
        Assert.Equal(400, int32(overflowResp.StatusCode))
        Assert.Contains("invalid_timeout", overflowBody)

        // Non-numeric header -> structured HTTP 400.
        using let badReq = HttpRequestMessage(HttpMethod.Post, "http://127.0.0.1:$port/v1/systemone")
        badReq.Headers.TryAddWithoutValidation("X-SystemOne-Timeout-Ms", "abc")
        badReq.Content = StringContent(reqJson, Encoding.UTF8, "application/json")
        using let badResp = await httpClient.SendAsync(badReq)
        let badBody = await badResp.Content.ReadAsStringAsync()
        Assert.Equal(400, int32(badResp.StatusCode))
        Assert.Contains("invalid_timeout", badBody)
    }

    @Fact
    public async func SystemOneHttpBackend_RetryBackoffExceedingRemainingBudget_FailsFastWithoutSecondAttempt_AsyncAndSync() {
        let okJson = "{\"model\":\"jev-1.13.0\",\"answers\":{\"team\":{\"type\":\"choice\",\"choice\":\"billing\",\"confidence\":0.9,\"probabilities\":{\"billing\":0.95,\"tech\":0.05}}},\"usage\":{\"input_tokens\":10,\"output_tokens\":0}}"

        // 1. Async path (TryDecideAsync): backoff (5000ms) exceeds remaining budget (1000ms) -> fails fast without sleeping to deadline or sending attempt 2.
        using let asyncHandler = ScriptedHttpMessageHandler()
        asyncHandler.Responses.Add((HttpStatusCode.ServiceUnavailable, "{\"error\":\"busy\"}", 0))
        asyncHandler.Responses.Add((HttpStatusCode.OK, okJson, 0))
        using let asyncHttp = HttpClient(asyncHandler)
        let asyncBackend = SystemOneHttpBackend(asyncHttp, "http://127.0.0.1:19999/v1/systemone", nil, 2)
        asyncBackend.RetryBaseDelayMs = 5000
        let asyncClient = DecisionClient(asyncBackend, "jev-latest")

        let asyncReq = CancellationAndDeadlineTests.MakeChoiceRequest()
        asyncReq.Options.Timeout = TimeSpan.FromMilliseconds(1000.0)
        let swAsync = Stopwatch.StartNew()
        let asyncOutcome = await asyncClient.TryDecideAsync(asyncReq)
        swAsync.Stop()

        Assert.Equal(DecisionStatus.DeadlineExceeded, asyncOutcome.Status)
        Assert.Equal(1, asyncHandler.CallCount)
        Assert.True(swAsync.ElapsedMilliseconds < 500L, "Async retry backoff should fail fast, took ${swAsync.ElapsedMilliseconds} ms")

        // 2. Sync path (TryDecideOutcome): backoff (5000ms) exceeds remaining budget (1000ms) -> fails fast without sleeping to deadline or sending attempt 2.
        using let syncHandler = ScriptedHttpMessageHandler()
        syncHandler.Responses.Add((HttpStatusCode.ServiceUnavailable, "{\"error\":\"busy\"}", 0))
        syncHandler.Responses.Add((HttpStatusCode.OK, okJson, 0))
        using let syncHttp = HttpClient(syncHandler)
        let syncBackend = SystemOneHttpBackend(syncHttp, "http://127.0.0.1:19999/v1/systemone", nil, 2)
        syncBackend.RetryBaseDelayMs = 5000
        let syncClient = DecisionClient(syncBackend, "jev-latest")

        let syncReq = CancellationAndDeadlineTests.MakeChoiceRequest()
        syncReq.Options.Timeout = TimeSpan.FromMilliseconds(1000.0)
        let swSync = Stopwatch.StartNew()
        let syncOutcome = syncClient.TryDecideOutcome(syncReq)
        swSync.Stop()

        Assert.Equal(DecisionStatus.DeadlineExceeded, syncOutcome.Status)
        Assert.Equal(1, syncHandler.CallCount)
        Assert.True(swSync.ElapsedMilliseconds < 500L, "Sync retry backoff should fail fast, took ${swSync.ElapsedMilliseconds} ms")

        // 3. Tight-margin stress loop (async & sync): verify no sub-ms tick wake-up ever cuts backoff short and fires attempt 2.
        for _ in 0 ... 10 {
            using let tightAsyncHandler = ScriptedHttpMessageHandler()
            tightAsyncHandler.Responses.Add((HttpStatusCode.ServiceUnavailable, "{\"error\":\"busy\"}", 10))
            tightAsyncHandler.Responses.Add((HttpStatusCode.OK, okJson, 0))
            using let tightAsyncHttp = HttpClient(tightAsyncHandler)
            let tightAsyncBackend = SystemOneHttpBackend(tightAsyncHttp, "http://127.0.0.1:19999/v1/systemone", nil, 2)
            tightAsyncBackend.RetryBaseDelayMs = 60
            let tightAsyncClient = DecisionClient(tightAsyncBackend, "jev-latest")
            let tightAsyncReq = CancellationAndDeadlineTests.MakeChoiceRequest()
            tightAsyncReq.Options.Timeout = TimeSpan.FromMilliseconds(55.0)

            let tightAsyncOutcome = await tightAsyncClient.TryDecideAsync(tightAsyncReq)
            Assert.Equal(DecisionStatus.DeadlineExceeded, tightAsyncOutcome.Status)
            Assert.Equal(1, tightAsyncHandler.CallCount)

            using let tightSyncHandler = ScriptedHttpMessageHandler()
            tightSyncHandler.Responses.Add((HttpStatusCode.ServiceUnavailable, "{\"error\":\"busy\"}", 10))
            tightSyncHandler.Responses.Add((HttpStatusCode.OK, okJson, 0))
            using let tightSyncHttp = HttpClient(tightSyncHandler)
            let tightSyncBackend = SystemOneHttpBackend(tightSyncHttp, "http://127.0.0.1:19999/v1/systemone", nil, 2)
            tightSyncBackend.RetryBaseDelayMs = 60
            let tightSyncClient = DecisionClient(tightSyncBackend, "jev-latest")
            let tightSyncReq = CancellationAndDeadlineTests.MakeChoiceRequest()
            tightSyncReq.Options.Timeout = TimeSpan.FromMilliseconds(55.0)

            let tightSyncOutcome = tightSyncClient.TryDecideOutcome(tightSyncReq)
            Assert.Equal(DecisionStatus.DeadlineExceeded, tightSyncOutcome.Status)
            Assert.Equal(1, tightSyncHandler.CallCount)
        }
    }

    @Fact
    public async func OllamaRawBackend_RetryBackoffExceedingRemainingBudget_FailsFastWithoutSecondAttempt_AsyncAndSync() {
        let ollamaOkJson = "{\"model\":\"qwen3:0.6b\",\"prompt_eval_count\":10,\"logprobs\":[{\"token\":\"A\",\"logprob\":-0.1,\"top_logprobs\":[{\"token\":\"A\",\"logprob\":-0.1},{\"token\":\"B\",\"logprob\":-2.5}]}]}"

        // 1. Async path (TryDecideAsync)
        using let asyncHandler = ScriptedHttpMessageHandler()
        asyncHandler.Responses.Add((HttpStatusCode.ServiceUnavailable, "{\"error\":\"busy\"}", 0))
        asyncHandler.Responses.Add((HttpStatusCode.OK, ollamaOkJson, 0))
        using let asyncHttp = HttpClient(asyncHandler)
        let asyncBackend = OllamaRawBackend(asyncHttp, "http://127.0.0.1:11434", 20, 1)
        asyncBackend.MaxRetries = 2
        asyncBackend.RetryBaseDelayMs = 5000
        let asyncClient = DecisionClient(asyncBackend, "qwen3:0.6b")

        let asyncReq = CancellationAndDeadlineTests.MakeChoiceRequest()
        asyncReq.Options.Timeout = TimeSpan.FromMilliseconds(1000.0)
        let swAsync = Stopwatch.StartNew()
        let asyncOutcome = await asyncClient.TryDecideAsync(asyncReq)
        swAsync.Stop()

        Assert.Equal(DecisionStatus.DeadlineExceeded, asyncOutcome.Status)
        Assert.Equal(1, asyncHandler.CallCount)
        Assert.True(swAsync.ElapsedMilliseconds < 500L, "Ollama async retry backoff should fail fast, took ${swAsync.ElapsedMilliseconds} ms")

        // 2. Sync path (TryDecideOutcome)
        using let syncHandler = ScriptedHttpMessageHandler()
        syncHandler.Responses.Add((HttpStatusCode.ServiceUnavailable, "{\"error\":\"busy\"}", 0))
        syncHandler.Responses.Add((HttpStatusCode.OK, ollamaOkJson, 0))
        using let syncHttp = HttpClient(syncHandler)
        let syncBackend = OllamaRawBackend(syncHttp, "http://127.0.0.1:11434", 20, 1)
        syncBackend.MaxRetries = 2
        syncBackend.RetryBaseDelayMs = 5000
        let syncClient = DecisionClient(syncBackend, "qwen3:0.6b")

        let syncReq = CancellationAndDeadlineTests.MakeChoiceRequest()
        syncReq.Options.Timeout = TimeSpan.FromMilliseconds(1000.0)
        let swSync = Stopwatch.StartNew()
        let syncOutcome = syncClient.TryDecideOutcome(syncReq)
        swSync.Stop()

        Assert.Equal(DecisionStatus.DeadlineExceeded, syncOutcome.Status)
        Assert.Equal(1, syncHandler.CallCount)
        Assert.True(swSync.ElapsedMilliseconds < 500L, "Ollama sync retry backoff should fail fast, took ${swSync.ElapsedMilliseconds} ms")
    }
}
