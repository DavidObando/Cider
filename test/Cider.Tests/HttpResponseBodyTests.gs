package Cider.Tests

import Cider
import System
import System.IO
import System.Linq
import System.Net
import System.Net.Http
import System.Text
import System.Threading
import System.Threading.Tasks
import Xunit

// Read-only stream emitting a fixed byte budget while recording how many bytes were actually pulled.
// Used to prove HttpClient streams via ResponseHeadersRead rather than pre-buffering the whole body.
internal class TrackingResponseStream(totalAvailable int64) : Stream {
    private var remaining int64 = totalAvailable
    public var BytesRead int64 = 0L

    public override prop CanRead bool -> true
    public override prop CanSeek bool -> false
    public override prop CanWrite bool -> false
    public override prop Length int64 -> throw NotSupportedException()
    public override prop Position int64 {
        get -> throw NotSupportedException()
        set -> throw NotSupportedException()
    }

    public override func Flush() {}

    public override func Read(buffer[]uint8, offset int32, count int32) int32 {
        if remaining <= 0L || count <= 0 {
            return 0
        }
        let toProvide = if int64(count) > remaining {
            int32(remaining)
        } else {
            count
        }
        for i in 0 ... toProvide {
            buffer[offset + i] = uint8('x')
        }
        remaining = remaining - int64(toProvide)
        BytesRead = BytesRead + int64(toProvide)
        return toProvide
    }

    public override func Seek(offset int64, origin SeekOrigin) int64 -> throw NotSupportedException()
    public override func SetLength(value int64) { throw NotSupportedException() }
    public override func Write(buffer[]uint8, offset int32, count int32) { throw NotSupportedException() }
}

internal class StreamingOversizedHandler(totalAvailable int64) : HttpMessageHandler {
    public var LastStream TrackingResponseStream? = nil

    protected override func Send(
        request HttpRequestMessage,
        cancellationToken CancellationToken
    ) HttpResponseMessage {
        let s = TrackingResponseStream(totalAvailable)
        LastStream = s
        let msg = HttpResponseMessage(HttpStatusCode.OK)
        msg.Content = StreamContent(s)
        return msg
    }

    protected override func SendAsync(
        request HttpRequestMessage,
        cancellationToken CancellationToken
    ) Task[HttpResponseMessage] {
        return Task.FromResult(Send(request, cancellationToken))
    }
}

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
    public func ReadBoundedUtf8_StripsUtf8Bom_AndEnforcesExactBoundary() {
        let payload = "{\"ok\":true}"
        let payloadBytes = Encoding.UTF8.GetBytes(payload)
        let withBom = [payloadBytes.Length + 3]uint8
        withBom[0] = uint8(0xEF)
        withBom[1] = uint8(0xBB)
        withBom[2] = uint8(0xBF)
        Buffer.BlockCopy(payloadBytes, 0, withBom, 3, payloadBytes.Length)

        let exactContent = ByteArrayContent(withBom)
        let decoded = HttpResponseBody.ReadBoundedUtf8(exactContent, int64(withBom.Length), CancellationToken.None)
        Assert.Equal(payload, decoded)

        let overContent = ByteArrayContent(withBom)
        let ex = Assert.Throws[HttpRequestException](
            () -> HttpResponseBody.ReadBoundedUtf8(overContent, int64(withBom.Length - 1), CancellationToken.None)
        )
        Assert.True(ex.Message.Contains("exceeded"))
    }

    @Fact
    public async func ReadBoundedUtf8Async_StripsUtf8Bom_AndEnforcesExactBoundary() {
        let payload = "{\"ok\":true}"
        let payloadBytes = Encoding.UTF8.GetBytes(payload)
        let withBom = [payloadBytes.Length + 3]uint8
        withBom[0] = uint8(0xEF)
        withBom[1] = uint8(0xBB)
        withBom[2] = uint8(0xBF)
        Buffer.BlockCopy(payloadBytes, 0, withBom, 3, payloadBytes.Length)

        let exactContent = ByteArrayContent(withBom)
        let decoded = await HttpResponseBody.ReadBoundedUtf8Async(
            exactContent,
            int64(withBom.Length),
            CancellationToken.None
        )
        Assert.Equal(payload, decoded)

        let overContent = ByteArrayContent(withBom)
        let ex = await Assert.ThrowsAsync[HttpRequestException](
            () -> HttpResponseBody.ReadBoundedUtf8Async(
                overContent,
                int64(withBom.Length - 1),
                CancellationToken.None
            )
        )
        Assert.True(ex.Message.Contains("exceeded"))
    }

    @Fact
    public func ReadBoundedUtf8_FailsFastOnDeclaredContentLength_WithoutReadingStream() {
        let stream = TrackingResponseStream(65536L)
        let content = StreamContent(stream)
        content.Headers.ContentLength = 65536L

        let ex = Assert.Throws[HttpRequestException](
            () -> HttpResponseBody.ReadBoundedUtf8(content, 1024L, CancellationToken.None)
        )
        Assert.True(ex.Message.Contains("exceeded"))
        Assert.Equal(0L, stream.BytesRead)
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

    // --- Streaming tests: verify HttpClient uses ResponseHeadersRead and stops at the cap ---

    @Fact
    public func OllamaRawBackend_Sync_StreamsResponse_AndStopsAtCap() {
        let handler = StreamingOversizedHandler(262144L)
        using let httpClient = HttpClient(handler)
        let backend = OllamaRawBackend(httpClient, "http://127.0.0.1:11434", 20, 1)
        backend.MaxRetries = 0
        backend.MaxResponseBytes = 1024L
        let client = DecisionClient(backend, "test-model")

        let ex = Assert.Throws[HttpRequestException](() -> client.Decide(MakeChoiceRequest()))
        Assert.True(ex.Message.Contains("exceeded"))
        Assert.NotNull(handler.LastStream)
        if let s = handler.LastStream {
            Assert.True(s.BytesRead <= 1025L, "Expected streaming read to stop at <= 1025 bytes, read ${s.BytesRead}")
        }
    }

    @Fact
    public async func OllamaRawBackend_Async_StreamsResponse_AndStopsAtCap() {
        let handler = StreamingOversizedHandler(262144L)
        using let httpClient = HttpClient(handler)
        let backend = OllamaRawBackend(httpClient, "http://127.0.0.1:11434", 20, 1)
        backend.MaxRetries = 0
        backend.MaxResponseBytes = 1024L
        let client = DecisionClient(backend, "test-model")

        let ex = await Assert.ThrowsAsync[HttpRequestException](() -> client.DecideAsync(MakeChoiceRequest()))
        Assert.True(ex.Message.Contains("exceeded"))
        Assert.NotNull(handler.LastStream)
        if let s = handler.LastStream {
            Assert.True(s.BytesRead <= 1025L, "Expected streaming read to stop at <= 1025 bytes, read ${s.BytesRead}")
        }
    }

    @Fact
    public func SystemOneHttpBackend_Sync_StreamsResponse_AndStopsAtCap() {
        let handler = StreamingOversizedHandler(262144L)
        using let httpClient = HttpClient(handler)
        let backend = SystemOneHttpBackend(httpClient, "http://127.0.0.1:19999/v1/systemone", nil, 0)
        backend.MaxResponseBytes = 1024L
        let client = DecisionClient(backend, "test-model")

        let ex = Assert.Throws[HttpRequestException](() -> client.Decide(MakeChoiceRequest()))
        Assert.True(ex.Message.Contains("exceeded"))
        Assert.NotNull(handler.LastStream)
        if let s = handler.LastStream {
            Assert.True(s.BytesRead <= 1025L, "Expected streaming read to stop at <= 1025 bytes, read ${s.BytesRead}")
        }
    }

    @Fact
    public async func SystemOneHttpBackend_Async_StreamsResponse_AndStopsAtCap() {
        let handler = StreamingOversizedHandler(262144L)
        using let httpClient = HttpClient(handler)
        let backend = SystemOneHttpBackend(httpClient, "http://127.0.0.1:19999/v1/systemone", nil, 0)
        backend.MaxResponseBytes = 1024L
        let client = DecisionClient(backend, "test-model")

        let ex = await Assert.ThrowsAsync[HttpRequestException](() -> client.DecideAsync(MakeChoiceRequest()))
        Assert.True(ex.Message.Contains("exceeded"))
        Assert.NotNull(handler.LastStream)
        if let s = handler.LastStream {
            Assert.True(s.BytesRead <= 1025L, "Expected streaming read to stop at <= 1025 bytes, read ${s.BytesRead}")
        }
    }
}