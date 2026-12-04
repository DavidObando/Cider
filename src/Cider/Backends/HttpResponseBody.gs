package Cider

import System
import System.IO
import System.Net.Http
import System.Text
import System.Threading
import System.Threading.Tasks

// Bounded reader for upstream HTTP response bodies. Both HTTP logit backends buffer the entire
// response before parsing it; without a cap a malformed or hostile upstream can force unbounded
// allocation. These helpers stream the body and fail with a clear error once the limit is exceeded.
internal shared class HttpResponseBody {
    // Generous default cap matching the server's MaxSupportedBodyBytes: legitimate decision responses
    // are small (single-token logprobs / decision JSON), so this only trips on malformed upstreams.
    public const DefaultMaxResponseBytes int64 = 67108864L

    // Streams the response content as UTF-8 text, throwing HttpRequestException past maxBytes.
    public func ReadBoundedUtf8(content HttpContent, maxBytes int64, cancellationToken CancellationToken) string {
        let limit = ResolveLimit(maxBytes)
        if let declaredLength = content.Headers.ContentLength && declaredLength > limit {
            throw HttpRequestException("Upstream HTTP response exceeded the $limit byte limit")
        }
        using let stream = content.ReadAsStream(cancellationToken)
        using let buffer = MemoryStream()
        let chunk = [8192]uint8
        var total = 0L
        while true {
            let toRead = ComputeNextReadSize(chunk.Length, limit, total)
            let read = stream.Read(chunk, 0, toRead)
            if read <= 0 {
                break
            }
            total = total + int64(read)
            if total > limit {
                throw HttpRequestException("Upstream HTTP response exceeded the $limit byte limit")
            }
            buffer.Write(chunk, 0, read)
        }
        return DecodeUtf8Buffer(buffer)
    }

    // Async counterpart to ReadBoundedUtf8.
    public async func ReadBoundedUtf8Async(content HttpContent, maxBytes int64, cancellationToken CancellationToken) string {
        let limit = ResolveLimit(maxBytes)
        if let declaredLength = content.Headers.ContentLength && declaredLength > limit {
            throw HttpRequestException("Upstream HTTP response exceeded the $limit byte limit")
        }
        using let stream = await content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false)
        using let buffer = MemoryStream()
        let chunk = [8192]uint8
        var total = 0L
        while true {
            let toRead = ComputeNextReadSize(chunk.Length, limit, total)
            let read = await stream.ReadAsync(chunk, 0, toRead, cancellationToken).ConfigureAwait(false)
            if read <= 0 {
                break
            }
            total = total + int64(read)
            if total > limit {
                throw HttpRequestException("Upstream HTTP response exceeded the $limit byte limit")
            }
            buffer.Write(chunk, 0, read)
        }
        return DecodeUtf8Buffer(buffer)
    }

    private func ResolveLimit(maxBytes int64) int64 {
        let requested = if maxBytes > 0L {
            maxBytes
        } else {
            DefaultMaxResponseBytes
        }
        return Math.Min(requested, int64(Int32.MaxValue))
    }

    // Read at most one byte past limit so overflow is detected immediately without over-reading.
    private func ComputeNextReadSize(chunkLength int32, limit int64, total int64) int32 {
        let remainingPlusOne = limit - total + 1L
        if remainingPlusOne < int64(chunkLength) {
            return int32(remainingPlusOne)
        }
        return chunkLength
    }

    private func DecodeUtf8Buffer(buffer MemoryStream) string {
        let len = int32(buffer.Length)
        if len == 0 {
            return ""
        }
        let raw = buffer.GetBuffer()
        var offset = 0
        if len >= 3 && raw[0] == uint8(0xEF) && raw[1] == uint8(0xBB) && raw[2] == uint8(0xBF) {
            offset = 3
        }
        return Encoding.UTF8.GetString(raw, offset, len - offset)
    }
}