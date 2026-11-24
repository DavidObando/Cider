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
            return await Task.Run(() -> ScoreBatchLocked(batch, request, cancellationToken)).ConfigureAwait(false)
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
        Assert.Equal("80", sysHandler.CapturedTimeoutHeader)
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
}
