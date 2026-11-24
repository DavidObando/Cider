package Cider.Server

import Cider
import System
import System.Collections.Generic
import System.Globalization
import System.IO
import System.Net.Sockets
import System.Runtime.InteropServices
import System.Text
import System.Threading
import System.Threading.Tasks

// Classification of an existing Unix filesystem entry obtained without following symlinks or opening FIFOs.
public enum UnixPathKind {
    Missing,
    Socket,
    Symlink,
    Directory,
    Other
}

// Parsed HTTP/1.1 request read from a local IPC stream (Unix domain socket or Windows named pipe).
public class StreamHttpReadResult {
    public var IsEof bool = false
    public var ErrorStatusCode int32 = 0
    public var ErrorBody string = ""
    public var Method string = ""
    public var Path string = ""
    public var AuthorizationHeader string? = nil
    public var TimeoutHeader string? = nil
    public var Body string = ""
}

// Secure local-IPC helpers (user-only Unix domain sockets, current-user Windows named pipes,
// and bounded HTTP/1.1 framing over raw streams).
public shared class LocalSocketHttpTransport {
    public const DefaultMaxHeaderBytes int32 = 32768
    private const AtFdcwd int32 = -100
    private const AtSymlinkNofollow int32 = 0x100
    private const StatxTypeAndMode uint32 = 0x3U
    private const PosixEnoent int32 = 2
    private const PosixIfmtMask int32 = 0xF000
    private const PosixIfsock int32 = 0xC000
    private const PosixIflnk int32 = 0xA000
    private const PosixIfdir int32 = 0x4000

    @DllImport("libc", EntryPoint: "statx", SetLastError: true)
    private func LinuxStatx(dirfd int32, path[]uint8, flags int32, mask uint32, statxbuf[]uint8) int32;

    @DllImport("libSystem.B.dylib", EntryPoint: "lstat", SetLastError: true)
    private func DarwinLstat(path[]uint8, statbuf[]uint8) int32;

    // Normalizes a Windows named pipe identifier (accepting a bare name or \\.\pipe\<name>).
    public func NormalizeWindowsPipeName(rawPath string) string {
        return SystemOneHttpBackend.NormalizeLocalPipeName(rawPath)
    }

    // Classifies an existing Unix path without following symlinks or opening special files.
    public func ProbeUnixPathKind(fullPath string) UnixPathKind {
        if OperatingSystem.IsWindows() {
            return if Path.Exists(fullPath) {
                UnixPathKind.Other
            } else {
                UnixPathKind.Missing
            }
        }

        // LinkTarget detects both live and dangling symlinks without following them.
        try {
            if FileInfo(fullPath).LinkTarget != nil {
                return UnixPathKind.Symlink
            }
        } catch (Exception) { }

        let pathBytes = EncodeNullTerminatedUtf8(fullPath)
        if OperatingSystem.IsLinux() {
            let buf = [256]uint8
            let rc = LinuxStatx(AtFdcwd, pathBytes, AtSymlinkNofollow, StatxTypeAndMode, buf)
            if rc == 0 {
                // struct statx has fixed ABI across Linux architectures: stx_mode (uint16) at offset 28.
                let mode = int32(buf[28]) | (int32(buf[29]) << 8)
                return ClassifyPosixMode(mode)
            }
            let err = Marshal.GetLastPInvokeError()
            if err == PosixEnoent && !Path.Exists(fullPath) {
                return UnixPathKind.Missing
            }
            return UnixPathKind.Other
        }

        if OperatingSystem.IsMacOS() {
            let buf = [256]uint8
            let rc = DarwinLstat(pathBytes, buf)
            if rc == 0 {
                // Darwin struct stat places st_mode (uint16) at byte offset 4 on both x64 and arm64.
                let mode = int32(buf[4]) | (int32(buf[5]) << 8)
                return ClassifyPosixMode(mode)
            }
            let err = Marshal.GetLastPInvokeError()
            if err == PosixEnoent && !Path.Exists(fullPath) {
                return UnixPathKind.Missing
            }
            return UnixPathKind.Other
        }

        if Directory.Exists(fullPath) {
            return UnixPathKind.Directory
        }
        return if Path.Exists(fullPath) {
            UnixPathKind.Other
        } else {
            UnixPathKind.Missing
        }
    }

    // Binds a listening Unix domain socket with user-only (0600) permissions using a private 0700 staging
    // directory to eliminate any TOCTOU world-accessible window, and never removes non-socket files or symlinks.
    public func BindUnixSocketSecurely(rawSocketPath string) Socket {
        if OperatingSystem.IsWindows() {
            throw PlatformNotSupportedException("Unix domain socket transport is only supported on Unix platforms")
        }
        if string.IsNullOrWhiteSpace(rawSocketPath) {
            throw ArgumentException("Socket path is required", "rawSocketPath")
        }

        let fullPath = Path.GetFullPath(rawSocketPath.Trim())
        let maxUnixPathBytes = if OperatingSystem.IsMacOS() {
            103
        } else {
            107
        }
        if Encoding.UTF8.GetByteCount(fullPath) > maxUnixPathBytes {
            throw ArgumentOutOfRangeException(
                "rawSocketPath",
                "Unix domain socket path exceeds maximum length of $maxUnixPathBytes UTF-8 bytes"
            )
        }

        let parentDir = Path.GetDirectoryName(fullPath)
        if let dir = parentDir && dir.Length > 0 && !Directory.Exists(dir) {
            Directory.CreateDirectory(dir, UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute)
        }

        // Inspect existing target without ever deleting a regular file, directory, FIFO, or symlink.
        let existingKind = ProbeUnixPathKind(fullPath)
        if existingKind == UnixPathKind.Symlink {
            throw IOException("Refusing to bind Unix domain socket over symlink '$fullPath'")
        }
        if existingKind == UnixPathKind.Directory {
            throw IOException("Refusing to bind Unix domain socket over directory '$fullPath'")
        }
        if existingKind == UnixPathKind.Other {
            throw IOException("Refusing to overwrite non-socket file at '$fullPath'")
        }
        if existingKind == UnixPathKind.Socket {
            if IsUnixSocketActivelyListening(fullPath) {
                throw IOException("Unix domain socket '$fullPath' is already in use")
            }
            // Verified stale socket: re-check type immediately before removing.
            if ProbeUnixPathKind(fullPath) != UnixPathKind.Socket {
                throw IOException("Refusing to remove non-socket path '$fullPath'")
            }
            File.Delete(fullPath)
        }

        let effectiveParent = if let dir = parentDir && dir.Length > 0 {
            dir
        } else {
            Directory.GetCurrentDirectory()
        }
        let stagingDir = Path.Combine(effectiveParent, ".c" + Guid.NewGuid().ToString("N")[.. 6])
        let stagingSock = Path.Combine(stagingDir, "s")
        let canUseStaging = Encoding.UTF8.GetByteCount(stagingSock) <= maxUnixPathBytes

        if canUseStaging {
            Directory.CreateDirectory(
                stagingDir,
                UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute
            )
            let sock = Socket(AddressFamily.Unix, SocketType.Stream, ProtocolType.Unspecified)
            try {
                sock.Bind(UnixDomainSocketEndPoint(stagingSock))
                File.SetUnixFileMode(stagingSock, UnixFileMode.UserRead | UnixFileMode.UserWrite)
                sock.Listen(128)
                File.Move(stagingSock, fullPath, false)
                return sock
            } catch (Exception) {
                try {
                    sock.Dispose()
                } catch (Exception) { }
                try {
                    if ProbeUnixPathKind(stagingSock) == UnixPathKind.Socket {
                        File.Delete(stagingSock)
                    }
                } catch (Exception) { }
                rethrow
            } finally {
                try {
                    if Directory.Exists(stagingDir) {
                        Directory.Delete(stagingDir, false)
                    }
                } catch (Exception) { }
            }
        }

        let directSock = Socket(AddressFamily.Unix, SocketType.Stream, ProtocolType.Unspecified)
        try {
            directSock.Bind(UnixDomainSocketEndPoint(fullPath))
            File.SetUnixFileMode(fullPath, UnixFileMode.UserRead | UnixFileMode.UserWrite)
            directSock.Listen(128)
            return directSock
        } catch (Exception) {
            try {
                directSock.Dispose()
            } catch (Exception) { }
            CleanupUnixSocketFile(fullPath)
            rethrow
        }
    }

    // Removes a Unix domain socket file only if it is still a socket inode (never unlinks regular files or symlinks).
    public func CleanupUnixSocketFile(fullPath string) {
        if OperatingSystem.IsWindows() || string.IsNullOrWhiteSpace(fullPath) {
            return
        }
        try {
            if ProbeUnixPathKind(fullPath) == UnixPathKind.Socket {
                File.Delete(fullPath)
            }
        } catch (Exception) { }
    }

    // Reads and validates one bounded HTTP/1.1 request from a connected stream.
    public async func TryReadHttpRequestAsync(
        stream Stream,
        maxBodyBytes int64,
        maxHeaderBytes int32 = DefaultMaxHeaderBytes,
        cancellationToken CancellationToken = default(CancellationToken)
    ) StreamHttpReadResult {
        let headerLimit = if maxHeaderBytes > 0 {
            maxHeaderBytes
        } else {
            DefaultMaxHeaderBytes
        }
        let bodyLimit = if maxBodyBytes > 0L {
            maxBodyBytes
        } else {
            1048576L
        }

        using let headerBuf = MemoryStream()
        let readChunk = [4096]uint8
        var headerEndOffset = -1
        var totalBuffered = 0

        while headerEndOffset < 0 {
            let maxToRead = Math.Min(readChunk.Length, headerLimit + 4 - totalBuffered)
            let n = await stream.ReadAsync(readChunk, 0, Math.Max(1, maxToRead), cancellationToken).ConfigureAwait(
                false
            )
            if n <= 0 {
                let res = StreamHttpReadResult()
                if totalBuffered == 0 {
                    res.IsEof = true
                } else {
                    res.ErrorStatusCode = 400
                    res.ErrorBody = "{\"error\":\"Malformed HTTP request\"}"
                }
                return res
            }

            headerBuf.Write(readChunk, 0, n)
            totalBuffered = totalBuffered + n
            headerEndOffset = FindHeaderTerminator(headerBuf.GetBuffer(), totalBuffered)
            if headerEndOffset < 0 && totalBuffered >= headerLimit + 4 {
                let res = StreamHttpReadResult()
                res.ErrorStatusCode = 431
                res.ErrorBody = "{\"error\":\"Request header fields too large\"}"
                return res
            }
        }

        if headerEndOffset > headerLimit {
            let res = StreamHttpReadResult()
            res.ErrorStatusCode = 431
            res.ErrorBody = "{\"error\":\"Request header fields too large\"}"
            return res
        }

        let rawBuf = headerBuf.GetBuffer()
        let headerText = Encoding.Latin1.GetString(rawBuf, 0, headerEndOffset)
        let lines = headerText.Split("\r\n", StringSplitOptions.None)
        if lines.Length == 0 || string.IsNullOrWhiteSpace(lines[0]) {
            return MakeErrorResult(400, "{\"error\":\"Malformed HTTP request line\"}")
        }

        // Parse request line: METHOD SP REQUEST-TARGET SP HTTP-VERSION
        let reqParts = lines[0].Split(' ')
        if reqParts.Length != 3 {
            return MakeErrorResult(400, "{\"error\":\"Malformed HTTP request line\"}")
        }
        let rawMethod = reqParts[0]
        let rawTarget = reqParts[1]
        let httpVersion = reqParts[2]

        if !IsValidHttpToken(rawMethod) {
            return MakeErrorResult(400, "{\"error\":\"Malformed HTTP method\"}")
        }
        if httpVersion != "HTTP/1.1" && httpVersion != "HTTP/1.0" {
            return MakeErrorResult(400, "{\"error\":\"Unsupported HTTP version\"}")
        }

        let (targetOk, parsedPath) = TryExtractRequestPath(rawTarget)
        if !targetOk {
            return MakeErrorResult(400, "{\"error\":\"Malformed HTTP request target\"}")
        }

        var authHeader string? = nil
        var timeoutHeader string? = nil
        var hasContentLength = false
        var contentLength = 0L
        var expect100Continue = false

        for i in 1 ... lines.Length {
            let line = lines[i]
            if line.Length == 0 {
                return MakeErrorResult(400, "{\"error\":\"Malformed HTTP header\"}")
            }
            let colon = line.IndexOf(':')
            if colon <= 0 {
                return MakeErrorResult(400, "{\"error\":\"Malformed HTTP header\"}")
            }
            let name = line[.. colon]
            if !IsValidHttpToken(name) {
                return MakeErrorResult(400, "{\"error\":\"Malformed HTTP header name\"}")
            }
            let value = line[(colon + 1) ..].Trim()

            if name.Equals("Transfer-Encoding", StringComparison.OrdinalIgnoreCase) {
                return MakeErrorResult(501, "{\"error\":\"Unsupported Transfer-Encoding\"}")
            } else if name.Equals("Content-Length", StringComparison.OrdinalIgnoreCase) {
                let (clOk, parsedLen) = TryParseStrictNonNegativeInt64(value)
                if !clOk {
                    return MakeErrorResult(400, "{\"error\":\"Invalid Content-Length header\"}")
                }
                if hasContentLength && parsedLen != contentLength {
                    return MakeErrorResult(400, "{\"error\":\"Conflicting Content-Length headers\"}")
                }
                hasContentLength = true
                contentLength = parsedLen
            } else if name.Equals("Authorization", StringComparison.OrdinalIgnoreCase) {
                authHeader = value
            } else if name.Equals("X-SystemOne-Timeout-Ms", StringComparison.OrdinalIgnoreCase) {
                timeoutHeader = value
            } else if name.Equals("Expect", StringComparison.OrdinalIgnoreCase) {
                if value.Equals("100-continue", StringComparison.OrdinalIgnoreCase) {
                    expect100Continue = true
                }
            }
        }

        let normMethod = rawMethod.ToUpperInvariant()
        if hasContentLength {
            if contentLength > bodyLimit {
                return MakeErrorResult(413, "{\"error\":\"Request payload too large\"}")
            }
        } else if normMethod == "POST" || normMethod == "PUT" || normMethod == "PATCH" {
            return MakeErrorResult(411, "{\"error\":\"Content-Length header is required\"}")
        }

        var bodyText = ""
        if contentLength > 0L {
            if expect100Continue {
                let continueBytes = Encoding.ASCII.GetBytes("HTTP/1.1 100 Continue\r\n\r\n")
                await stream.WriteAsync(continueBytes, 0, continueBytes.Length, cancellationToken).ConfigureAwait(false)
                await stream.FlushAsync(cancellationToken).ConfigureAwait(false)
            }

            let targetLen = int32(contentLength)
            let bodyBytes = [targetLen]uint8
            let bodyStartOffset = headerEndOffset + 4
            let leftover = Math.Max(0, totalBuffered - bodyStartOffset)
            var copied = Math.Min(leftover, targetLen)
            if copied > 0 {
                Buffer.BlockCopy(rawBuf, bodyStartOffset, bodyBytes, 0, copied)
            }

            while copied < targetLen {
                let n = await stream.ReadAsync(bodyBytes, copied, targetLen - copied, cancellationToken).ConfigureAwait(
                    false
                )
                if n <= 0 {
                    return MakeErrorResult(400, "{\"error\":\"Truncated HTTP request body\"}")
                }
                copied = copied + n
            }

            bodyText = DecodeUtf8StripBom(bodyBytes)
        }

        let okRes = StreamHttpReadResult()
        okRes.Method = normMethod
        okRes.Path = parsedPath
        okRes.AuthorizationHeader = authHeader
        okRes.TimeoutHeader = timeoutHeader
        okRes.Body = bodyText
        return okRes
    }

    // Writes a complete HTTP/1.1 response with Content-Length and Connection: close.
    public async func WriteHttpResponseAsync(
        stream Stream,
        statusCode int32,
        respHeaders map[string, string],
        respBody string,
        cancellationToken CancellationToken = default(CancellationToken)
    ) {
        let payloadBytes = Encoding.UTF8.GetBytes(respBody)
        let sb = StringBuilder(256)
        sb.Append("HTTP/1.1 ")
        sb.Append(statusCode.ToString(CultureInfo.InvariantCulture))
        sb.Append(' ')
        sb.Append(GetReasonPhrase(statusCode))
        sb.Append("\r\n")

        var hasContentType = false
        for kv in respHeaders {
            let safeKey = SanitizeHeaderComponent(kv.Key)
            if safeKey.Length == 0 || safeKey.Equals("Content-Length", StringComparison.OrdinalIgnoreCase) ||
                safeKey.Equals("Connection", StringComparison.OrdinalIgnoreCase) || safeKey.Equals(
                "Transfer-Encoding",
                StringComparison.OrdinalIgnoreCase
            ) {
                continue
            }
            if safeKey.Equals("Content-Type", StringComparison.OrdinalIgnoreCase) {
                hasContentType = true
            }
            sb.Append(safeKey)
            sb.Append(": ")
            sb.Append(SanitizeHeaderComponent(kv.Value))
            sb.Append("\r\n")
        }

        if !hasContentType {
            sb.Append("Content-Type: application/json\r\n")
        }
        sb.Append("Content-Length: ")
        sb.Append(payloadBytes.Length.ToString(CultureInfo.InvariantCulture))
        sb.Append("\r\nConnection: close\r\n\r\n")

        let headerBytes = Encoding.ASCII.GetBytes(sb.ToString())
        await stream.WriteAsync(headerBytes, 0, headerBytes.Length, cancellationToken).ConfigureAwait(false)
        if payloadBytes.Length > 0 {
            await stream.WriteAsync(payloadBytes, 0, payloadBytes.Length, cancellationToken).ConfigureAwait(false)
        }
        await stream.FlushAsync(cancellationToken).ConfigureAwait(false)
    }

    private func ClassifyPosixMode(mode int32) UnixPathKind {
        let fmt = mode & PosixIfmtMask
        if fmt == PosixIfsock {
            return UnixPathKind.Socket
        }
        if fmt == PosixIflnk {
            return UnixPathKind.Symlink
        }
        if fmt == PosixIfdir {
            return UnixPathKind.Directory
        }
        return UnixPathKind.Other
    }

    private func EncodeNullTerminatedUtf8(text string)[]uint8 {
        let byteCount = Encoding.UTF8.GetByteCount(text)
        let result = [byteCount + 1]uint8
        Encoding.UTF8.GetBytes(text, 0, text.Length, result, 0)
        result[byteCount] = uint8(0)
        return result
    }

    private func IsUnixSocketActivelyListening(fullPath string) bool {
        using let probe = Socket(AddressFamily.Unix, SocketType.Stream, ProtocolType.Unspecified)
        try {
            probe.Connect(UnixDomainSocketEndPoint(fullPath))
            return true
        } catch (ex SocketException) {
            if ex.SocketErrorCode == SocketError.ConnectionRefused {
                return false
            }
            // Fail closed on unexpected errors (e.g., EACCES) so we do not unlink another user's socket.
            return true
        }
    }

    private func FindHeaderTerminator(buf[]uint8, length int32) int32 {
        if length < 4 {
            return -1
        }
        let limit = length - 3
        for i in 0 ... limit {
            if buf[i] == uint8(13) && buf[i + 1] == uint8(10) && buf[i + 2] == uint8(13) && buf[i + 3] == uint8(10) {
                return i
            }
        }
        return -1
    }

    private func IsValidHttpToken(token string) bool {
        if token.Length == 0 {
            return false
        }
        for i in 0 ... token.Length {
            let c = token[i]
            let isTchar = (c >= '0' && c <= '9') ||
                (c >= 'a' && c <= 'z') ||
                (c >= 'A' && c <= 'Z') ||
                c == '!' ||
                c == '#' ||
                c == '$' ||
                c == '%' ||
                c == '&' ||
                c == '\'' ||
                c == '*' ||
                c == '+' ||
                c == '-' ||
                c == '.' ||
                c == '^' ||
                c == '_' ||
                c == '`' ||
                c == '|' ||
                c == '~'
            if !isTchar {
                return false
            }
        }
        return true
    }

    private func TryExtractRequestPath(rawTarget string)(ok bool, path string) {
        if rawTarget.Length == 0 {
            return false, ""
        }
        if rawTarget.StartsWith('/') {
            return true, rawTarget
        }
        if rawTarget.StartsWith("http://", StringComparison.OrdinalIgnoreCase) || rawTarget.StartsWith(
            "https://",
            StringComparison.OrdinalIgnoreCase
        ) {
            if Uri.TryCreate(rawTarget, UriKind.Absolute, out let parsedUri) && parsedUri != nil {
                return true, parsedUri.AbsolutePath
            }
        }
        return false, ""
    }

    private func TryParseStrictNonNegativeInt64(raw string)(ok bool, value int64) {
        if raw.Length == 0 {
            return false, 0L
        }
        for i in 0 ... raw.Length {
            let c = raw[i]
            if c < '0' || c > '9' {
                return false, 0L
            }
        }
        if Int64.TryParse(raw, NumberStyles.None, CultureInfo.InvariantCulture, out let parsed) && parsed >= 0L {
            return true, parsed
        }
        return false, 0L
    }

    private func DecodeUtf8StripBom(bytes[]uint8) string {
        if bytes.Length >= 3 && bytes[0] == uint8(0xEF) && bytes[1] == uint8(0xBB) && bytes[2] == uint8(0xBF) {
            return Encoding.UTF8.GetString(bytes, 3, bytes.Length - 3)
        }
        return Encoding.UTF8.GetString(bytes, 0, bytes.Length)
    }

    private func SanitizeHeaderComponent(value string) string {
        if value.Length == 0 {
            return ""
        }
        let sb = StringBuilder(value.Length)
        for i in 0 ... value.Length {
            let c = value[i]
            if c != '\r' && c != '\n' && int32(c) != 0 {
                sb.Append(c)
            }
        }
        return sb.ToString()
    }

    private func MakeErrorResult(status int32, body string) StreamHttpReadResult {
        let res = StreamHttpReadResult()
        res.ErrorStatusCode = status
        res.ErrorBody = body
        return res
    }

    private func GetReasonPhrase(statusCode int32) string -> switch statusCode {
        case 200: "OK"
        case 400: "Bad Request"
        case 401: "Unauthorized"
        case 404: "Not Found"
        case 405: "Method Not Allowed"
        case 411: "Length Required"
        case 413: "Payload Too Large"
        case 422: "Unprocessable Entity"
        case 431: "Request Header Fields Too Large"
        case 499: "Client Closed Request"
        case 501: "Not Implemented"
        case 502: "Bad Gateway"
        case 504: "Gateway Timeout"
        case 529: "Server Overloaded"
        default: "Internal Server Error"
    }
}
