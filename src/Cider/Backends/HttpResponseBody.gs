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
        let limit = if maxBytes > 0L {
            maxBytes
        } else {
            DefaultMaxResponseBytes
        }
        using let stream = content.ReadAsStream(cancellationToken)
        using let buffer = MemoryStream()
        let chunk = [8192]uint8
        var total = 0L
        var read = stream.Read(chunk, 0, chunk.Length)
        while read > 0 {
            total = total + int64(read)
            if total > limit {
                throw HttpRequestException("Upstream HTTP response exceeded the $limit byte limit")
            }
            buffer.Write(chunk, 0, read)
            read = stream.Read(chunk, 0, chunk.Length)
        }
        return Encoding.UTF8.GetString(buffer.ToArray())
    }

    // Async counterpart to ReadBoundedUtf8.
    public async func ReadBoundedUtf8Async(content HttpContent, maxBytes int64, cancellationToken CancellationToken) string {
        let limit = if maxBytes > 0L {
            maxBytes
        } else {
            DefaultMaxResponseBytes
        }
        using let stream = await content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false)
        using let buffer = MemoryStream()
        let chunk = [8192]uint8
        var total = 0L
        var read = await stream.ReadAsync(chunk, 0, chunk.Length, cancellationToken).ConfigureAwait(false)
        while read > 0 {
            total = total + int64(read)
            if total > limit {
                throw HttpRequestException("Upstream HTTP response exceeded the $limit byte limit")
            }
            buffer.Write(chunk, 0, read)
            read = await stream.ReadAsync(chunk, 0, chunk.Length, cancellationToken).ConfigureAwait(false)
        }
        return Encoding.UTF8.GetString(buffer.ToArray())
    }
}