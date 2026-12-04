package Cider.Tests

import Cider
import System
import System.Linq
import System.Net
import System.Net.Http
import System.Text
import System.Threading
import System.Threading.Tasks
import Xunit

// Tests for the bounded HTTP response reader (HttpResponseBody) and its wiring into the Ollama and
// SystemOne HTTP backends. An oversized upstream response must fail with a clear error instead of
// being buffered without limit (see issue #60).
public class HttpResponseBodyTests {
    // --- Direct helper tests (HttpResponseBody is internal, visible via InternalsVisibleTo) ---

    @Fact
    public func ReadBoundedUtf8_ReturnsDecodedText_WhenUnderLimit() {
        let text = "héllo wörld — ütf8 round-trip"
        let content = StringContent(text, Encoding.UTF8, "text/plain")
        let result = HttpResponseBody.ReadBoundedUtf8(content, 4096, CancellationToken.None)
        Assert.Equal(text, result)
    }

    @Fact
    public func ReadBoundedUtf8_ThrowsWhenBodyExceedsLimit() {
        let body = String.Join("", Enumerable.Repeat("x", 4096))
        let content = StringContent(body, Encoding.UTF8, "text/plain")
        let ex = Assert.Throws[HttpRequestException](
            () -> HttpResponseBody.ReadBoundedUtf8(content, 1024, CancellationToken.None)
        )
        Assert.True(ex.Message.Contains("exceeded"))
    }

    @Fact
    public async func ReadBoundedUtf8Async_ReturnsDecodedText_WhenUnderLimit() {
        let text = "héllo wörld — ütf8 round-trip"
        let content = StringContent(text, Encoding.UTF8, "text/plain")
        let result = await HttpResponseBody.ReadBoundedUtf8Async(content, 4096, CancellationToken.None)
        Assert.Equal(text, result)
    }

    @Fact
    public async func ReadBoundedUtf8Async_ThrowsWhenBodyExceedsLimit() {
        let body = String.Join("", Enumerable.Repeat("x", 4096))
        let content = StringContent(body, Encoding.UTF8, "text/plain")
        let ex = await Assert.ThrowsAsync[HttpRequestException](
            () -> HttpResponseBody.ReadBoundedUtf8Async(content, 1024, CancellationToken.None)
        )
        Assert.True(ex.Message.Contains("exceeded"))
    }

    // --- Backend wiring tests: an oversized 200 response must surface the bounded-read error ---

    private func MakeChoiceRequest() DecisionRequest {
        return DecisionRequest.Create(
            "test-model",
            "Ticket about a duplicate charge.",
            NamedQuestion("team", Question.ChoiceFromKeys("Route the ticket", "billing", "tech"))
        )
    }

    private func OversizedBody() string {
        return String.Join("", Enumerable.Repeat("x", 4096))
    }

    @Fact
    public func OllamaRawBackend_Sync_OversizedResponse_ThrowsBoundedReadError() {
        let handler = ScriptedHttpMessageHandler()
        handler.Responses.Add((HttpStatusCode.OK, OversizedBody(), 0))
        using let httpClient = HttpClient(handler)
        let backend = OllamaRawBackend(httpClient, "http://127.0.0.1:11434", 20, 1)
        backend.MaxRetries = 0
        backend.MaxResponseBytes = 1024
        let client = DecisionClient(backend, "test-model")

        let ex = Assert.Throws[HttpRequestException](() -> client.Decide(MakeChoiceRequest()))
        Assert.True(ex.Message.Contains("exceeded"))
    }

    @Fact
    public async func OllamaRawBackend_Async_OversizedResponse_ThrowsBoundedReadError() {
        let handler = ScriptedHttpMessageHandler()
        handler.Responses.Add((HttpStatusCode.OK, OversizedBody(), 0))
        using let httpClient = HttpClient(handler)
        let backend = OllamaRawBackend(httpClient, "http://127.0.0.1:11434", 20, 1)
        backend.MaxRetries = 0
        backend.MaxResponseBytes = 1024
        let client = DecisionClient(backend, "test-model")

        let ex = await Assert.ThrowsAsync[HttpRequestException](() -> client.DecideAsync(MakeChoiceRequest()))
        Assert.True(ex.Message.Contains("exceeded"))
    }

    @Fact
    public func SystemOneHttpBackend_Sync_OversizedResponse_ThrowsBoundedReadError() {
        let handler = ScriptedHttpMessageHandler()
        handler.Responses.Add((HttpStatusCode.OK, OversizedBody(), 0))
        using let httpClient = HttpClient(handler)
        let backend = SystemOneHttpBackend(httpClient, "http://127.0.0.1:19999/v1/systemone", nil, 0)
        backend.MaxResponseBytes = 1024
        let client = DecisionClient(backend, "test-model")

        let ex = Assert.Throws[HttpRequestException](() -> client.Decide(MakeChoiceRequest()))
        Assert.True(ex.Message.Contains("exceeded"))
    }

    @Fact
    public async func SystemOneHttpBackend_Async_OversizedResponse_ThrowsBoundedReadError() {
        let handler = ScriptedHttpMessageHandler()
        handler.Responses.Add((HttpStatusCode.OK, OversizedBody(), 0))
        using let httpClient = HttpClient(handler)
        let backend = SystemOneHttpBackend(httpClient, "http://127.0.0.1:19999/v1/systemone", nil, 0)
        backend.MaxResponseBytes = 1024
        let client = DecisionClient(backend, "test-model")

        let ex = await Assert.ThrowsAsync[HttpRequestException](() -> client.DecideAsync(MakeChoiceRequest()))
        Assert.True(ex.Message.Contains("exceeded"))
    }
}