package Cider.Server

import Cider
import System
import System.Collections.Generic
import System.Globalization
import System.IO
import System.Net.Sockets
import System.Runtime.InteropServices
import System.Security.Cryptography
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

// Filesystem kind and (device, inode) identity of a Unix path obtained without following symlinks.
public data class UnixPathInfo(Kind UnixPathKind, DeviceId uint64, Inode uint64)

// Represents an owned, listening Unix domain socket bound with an exclusive per-path interprocess lock
// and verified (device, inode) identity so shutdown cleanup can never delete a replacement endpoint.
public class BoundUnixSocket : IDisposable {
    public let Socket Socket
    public let FullPath string
    public let DeviceId uint64
    public let Inode uint64
    private var lockStream FileStream?
    private var inProcessKey string?
    private var disposed bool = false

    internal init(
        socket Socket,
        fullPath string,
        deviceId uint64,
        inode uint64,
        lockStream FileStream,
        inProcessKey string
    ) {
        Socket = socket
        FullPath = fullPath
        DeviceId = deviceId
        Inode = inode
        this.lockStream = lockStream
        this.inProcessKey = inProcessKey
    }

    // Closes the listening socket, removes FullPath only if its current (device, inode) still matches
    // the exact socket published by this instance, and then releases the interprocess ownership lock.
    public func CloseAndCleanup() {
        if disposed {
            return
        }
        disposed = true

        try {
            Socket.Close()
        } catch (Exception) { }
        try {
            Socket.Dispose()
        } catch (Exception) { }

        // Perform identity-verified unlink while STILL holding the exclusive lock so no concurrent starter
        // can interleave between socket close and unlink.
        LocalSocketHttpTransport.CleanupOwnedUnixSocketFile(FullPath, DeviceId, Inode)

        if let ls = lockStream {
            lockStream = nil
            try {
                ls.Dispose()
            } catch (Exception) { }
        }
        if let key = inProcessKey {
            inProcessKey = nil
            LocalSocketHttpTransport.ReleaseInProcessSocketKey(key)
        }
    }

    public func Dispose() {
        CloseAndCleanup()
    }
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
    public let DefaultRequestReadTimeout TimeSpan = TimeSpan.FromSeconds(10.0)
    // The request body is buffered as a single int32-indexed array, so the effective body limit
    // is capped at this supported maximum. An oversized Content-Length is then rejected with a
    // bounded 413 instead of overflowing the int32 body-length conversion.
    private const MaxSupportedBodyBytes int64 = 67108864L
    private const AtFdcwd int32 = -100
    private const AtSymlinkNofollow int32 = 0x100
    private const StatxTypeModeAndIno uint32 = 0x103U
    private const PosixEnoent int32 = 2
    private const PosixEexist int32 = 17
    private const PosixMode0700 uint32 = 0x1C0U
    private const PosixIfmtMask int32 = 0xF000
    private const PosixIfsock int32 = 0xC000
    private const PosixIflnk int32 = 0xA000
    private const PosixIfdir int32 = 0x4000
    private let inProcessSocketLock object = Object()
    private let activeInProcessSocketKeys HashSet[string] = HashSet[string](StringComparer.Ordinal)

    @DllImport("libc", EntryPoint: "statx", SetLastError: true)
    private func LinuxStatx(dirfd int32, path[]uint8, flags int32, mask uint32, statxbuf[]uint8) int32;

    @DllImport("libc", EntryPoint: "mkdir", SetLastError: true)
    private func LinuxMkdir(path[]uint8, mode uint32) int32;

    @DllImport("libSystem.B.dylib", EntryPoint: "lstat", SetLastError: true)
    private func DarwinLstat(path[]uint8, statbuf[]uint8) int32;

    @DllImport("libSystem.B.dylib", EntryPoint: "lstat$$INODE64", SetLastError: true)
    private func DarwinLstat64(path[]uint8, statbuf[]uint8) int32;

    @DllImport("libSystem.B.dylib", EntryPoint: "mkdir", SetLastError: true)
    private func DarwinMkdir(path[]uint8, mode uint16) int32;

    // Normalizes a Windows named pipe identifier (accepting a bare name or \\.\pipe\<name>).
    public func NormalizeWindowsPipeName(rawPath string) string {
        return SystemOneHttpBackend.NormalizeLocalPipeName(rawPath)
    }

    // Classifies an existing Unix path without following symlinks or opening special files.
    public func ProbeUnixPathKind(fullPath string) UnixPathKind {
        return ProbeUnixPathInfo(fullPath).Kind
    }

    // Inspects an existing Unix path without following symlinks or opening special files,
    // returning both its POSIX file kind and its (device, inode) identity.
    public func ProbeUnixPathInfo(fullPath string) UnixPathInfo {
        if OperatingSystem.IsWindows() {
            let k = if Path.Exists(fullPath) {
                UnixPathKind.Other
            } else {
                UnixPathKind.Missing
            }
            return UnixPathInfo(k, 0UL, 0UL)
        }

        // LinkTarget detects both live and dangling symlinks without following them.
        try {
            if FileInfo(fullPath).LinkTarget != nil {
                return UnixPathInfo(UnixPathKind.Symlink, 0UL, 0UL)
            }
        } catch (Exception) { }

        let pathBytes = EncodeNullTerminatedUtf8(fullPath)
        if OperatingSystem.IsLinux() {
            let buf = [256]uint8
            let rc = LinuxStatx(AtFdcwd, pathBytes, AtSymlinkNofollow, StatxTypeModeAndIno, buf)
            if rc == 0 {
                // struct statx has a fixed kernel ABI across Linux architectures:
                // stx_mode (u16) at 28, stx_ino (u64) at 32, stx_dev_major (u32) at 136, stx_dev_minor (u32) at 140.
                let mode = int32(BitConverter.ToUInt16(buf, 28))
                let ino = BitConverter.ToUInt64(buf, 32)
                let devMajor = uint64(BitConverter.ToUInt32(buf, 136))
                let devMinor = uint64(BitConverter.ToUInt32(buf, 140))
                let dev = (devMajor << 32) | devMinor
                return UnixPathInfo(ClassifyPosixMode(mode), dev, ino)
            }
            let err = Marshal.GetLastPInvokeError()
            if err == PosixEnoent && !Path.Exists(fullPath) {
                return UnixPathInfo(UnixPathKind.Missing, 0UL, 0UL)
            }
            return UnixPathInfo(UnixPathKind.Other, 0UL, 0UL)
        }

        if OperatingSystem.IsMacOS() {
            let buf = [256]uint8
            let rc = if RuntimeInformation.ProcessArchitecture == Architecture.X64 {
                DarwinLstat64(pathBytes, buf)
            } else {
                DarwinLstat(pathBytes, buf)
            }
            if rc == 0 {
                // Darwin 64-bit-inode struct stat: st_dev (u32) at 0, st_mode (u16) at 4, st_ino (u64) at 8.
                let dev = uint64(BitConverter.ToUInt32(buf, 0))
                let mode = int32(BitConverter.ToUInt16(buf, 4))
                let ino = BitConverter.ToUInt64(buf, 8)
                return UnixPathInfo(ClassifyPosixMode(mode), dev, ino)
            }
            let err = Marshal.GetLastPInvokeError()
            if err == PosixEnoent && !Path.Exists(fullPath) {
                return UnixPathInfo(UnixPathKind.Missing, 0UL, 0UL)
            }
            return UnixPathInfo(UnixPathKind.Other, 0UL, 0UL)
        }

        if Directory.Exists(fullPath) {
            return UnixPathInfo(UnixPathKind.Directory, 0UL, 0UL)
        }
        return if Path.Exists(fullPath) {
            UnixPathInfo(UnixPathKind.Other, 0UL, 0UL)
        } else {
            UnixPathInfo(UnixPathKind.Missing, 0UL, 0UL)
        }
    }

    // Binds a listening Unix domain socket with user-only (0600) permissions, serialized by an exclusive
    // per-path interprocess lock in a user-only (0700) trusted lock directory. Verifies exact (dev, ino)
    // identity before removing a stale socket and returns a BoundUnixSocket handle that tracks ownership.
    public func BindUnixSocketWithOwnership(rawSocketPath string, lockDirectory string? = nil) BoundUnixSocket {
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

        // Acquire per-path ownership lock (both in-process and interprocess flock in a trusted 0700 directory)
        // before inspecting, reclaiming, or publishing fullPath so concurrent starters cannot race.
        if !TryAcquireInProcessSocketKey(fullPath) {
            throw IOException("Unix domain socket '$fullPath' is already in use")
        }

        var lockStream FileStream? = nil
        try {
            let ls = AcquireInterprocessSocketLock(fullPath, lockDirectory)
            lockStream = ls

            let parentDir = Path.GetDirectoryName(fullPath)
            if let dir = parentDir && dir.Length > 0 && !Directory.Exists(dir) {
                Directory.CreateDirectory(
                    dir,
                    UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute
                )
            }

            // Inspect existing target without ever deleting a regular file, directory, FIFO, or symlink.
            let existing = ProbeUnixPathInfo(fullPath)
            if existing.Kind == UnixPathKind.Symlink {
                throw IOException("Refusing to bind Unix domain socket over symlink '$fullPath'")
            }
            if existing.Kind == UnixPathKind.Directory {
                throw IOException("Refusing to bind Unix domain socket over directory '$fullPath'")
            }
            if existing.Kind == UnixPathKind.Other {
                throw IOException("Refusing to overwrite non-socket file at '$fullPath'")
            }
            if existing.Kind == UnixPathKind.Socket {
                if IsUnixSocketInUse(fullPath) {
                    throw IOException("Unix domain socket '$fullPath' is already in use")
                }
                // Re-verify exact (dev, ino) identity immediately before removing the stale socket.
                let confirmed = ProbeUnixPathInfo(fullPath)
                if confirmed.Kind != UnixPathKind.Socket ||
                    confirmed.DeviceId != existing.DeviceId ||
                    confirmed.Inode != existing.Inode ||
                    confirmed.Inode == 0UL {
                    throw IOException("Unix domain socket path '$fullPath' changed during stale-socket verification")
                }
                File.Delete(fullPath)
            }

            let effectiveParent = if let dir = parentDir && dir.Length > 0 {
                dir
            } else {
                Directory.GetCurrentDirectory()
            }
            let stagingDir = CreateExclusiveStagingDirectory(effectiveParent, maxUnixPathBytes)
            let stagingSock = Path.Combine(stagingDir, "s")

            let sock = Socket(AddressFamily.Unix, SocketType.Stream, ProtocolType.Unspecified)
            try {
                sock.Bind(UnixDomainSocketEndPoint(stagingSock))
                File.SetUnixFileMode(stagingSock, UnixFileMode.UserRead | UnixFileMode.UserWrite)
                sock.Listen(128)
                let stagedInfo = ProbeUnixPathInfo(stagingSock)
                if stagedInfo.Kind != UnixPathKind.Socket || stagedInfo.Inode == 0UL {
                    throw IOException("Failed to verify staged Unix domain socket identity for '$fullPath'")
                }
                File.Move(stagingSock, fullPath, false)
                let publishedInfo = ProbeUnixPathInfo(fullPath)
                if publishedInfo.Kind != UnixPathKind.Socket ||
                    publishedInfo.DeviceId != stagedInfo.DeviceId ||
                    publishedInfo.Inode != stagedInfo.Inode {
                    throw IOException("Published Unix domain socket identity mismatch at '$fullPath'")
                }
                let owned = BoundUnixSocket(sock, fullPath, publishedInfo.DeviceId, publishedInfo.Inode, ls, fullPath)
                lockStream = nil
                return owned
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
        } catch (Exception) {
            if let ls = lockStream {
                try {
                    ls.Dispose()
                } catch (Exception) { }
            }
            ReleaseInProcessSocketKey(fullPath)
            rethrow
        }
    }

    // Exclusively creates a fresh 0700 staging directory via POSIX mkdir(2) with EEXIST collision retries,
    // guaranteeing an existing directory or symlink in a shared parent (such as /tmp) is never reused.
    public func CreateExclusiveStagingDirectory(
        parentDir string,
        maxSocketPathBytes int32,
        nameGenerator(() -> string)? = nil
    ) string {
        if OperatingSystem.IsWindows() {
            throw PlatformNotSupportedException(
                "Exclusive Unix staging directories are only supported on Unix platforms"
            )
        }
        let sampleSock = Path.Combine(parentDir, ".c000000", "s")
        if Encoding.UTF8.GetByteCount(sampleSock) > maxSocketPathBytes {
            throw ArgumentOutOfRangeException(
                "rawSocketPath",
                "Unix domain socket parent directory is too long for safe staged binding (staging path exceeds $maxSocketPathBytes UTF-8 bytes)"
            )
        }

        for _ in 0 ... 32 {
            let dirName = if let gen = nameGenerator {
                gen()
            } else {
                ".c" + Convert.ToHexString(RandomNumberGenerator.GetBytes(3)).ToLowerInvariant()
            }
            let candidateDir = Path.Combine(parentDir, dirName)
            let candidateSock = Path.Combine(candidateDir, "s")
            if Encoding.UTF8.GetByteCount(candidateSock) > maxSocketPathBytes {
                throw ArgumentOutOfRangeException(
                    "rawSocketPath",
                    "Unix domain socket parent directory is too long for safe staged binding (staging path exceeds $maxSocketPathBytes UTF-8 bytes)"
                )
            }

            let (created, err) = TryPosixMkdir(candidateDir, PosixMode0700)
            if created {
                let expectedMode = UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute
                if File.GetUnixFileMode(candidateDir) != expectedMode {
                    File.SetUnixFileMode(candidateDir, expectedMode)
                }
                return candidateDir
            }
            if err == PosixEexist {
                continue
            }
            throw IOException("Failed to create exclusive Unix socket staging directory '$candidateDir' (errno $err)")
        }

        throw IOException("Failed to allocate unique Unix socket staging directory under '$parentDir'")
    }

    private func TryPosixMkdir(fullPath string, mode uint32)(created bool, errno int32) {
        let pathBytes = EncodeNullTerminatedUtf8(fullPath)
        if OperatingSystem.IsLinux() {
            let rc = LinuxMkdir(pathBytes, mode)
            return rc == 0, if rc == 0 {
                0
            } else {
                Marshal.GetLastPInvokeError()
            }
        }
        if OperatingSystem.IsMacOS() {
            let rc = DarwinMkdir(pathBytes, uint16(mode))
            return rc == 0, if rc == 0 {
                0
            } else {
                Marshal.GetLastPInvokeError()
            }
        }
        throw PlatformNotSupportedException("POSIX mkdir is only supported on Linux and macOS")
    }

    // Removes a Unix domain socket file ONLY if its current (device, inode) matches the exact socket
    // published by this server instance (never unlinks a replacement socket, regular file, or symlink).
    public func CleanupOwnedUnixSocketFile(fullPath string, expectedDeviceId uint64, expectedInode uint64) {
        if OperatingSystem.IsWindows() || string.IsNullOrWhiteSpace(fullPath) || expectedInode == 0UL {
            return
        }
        try {
            let info = ProbeUnixPathInfo(fullPath)
            if info.Kind == UnixPathKind.Socket && info.DeviceId == expectedDeviceId && info.Inode == expectedInode {
                File.Delete(fullPath)
            }
        } catch (Exception) { }
    }

    private func TryAcquireInProcessSocketKey(fullPath string) bool {
        lock inProcessSocketLock {
            return activeInProcessSocketKeys.Add(fullPath)
        }
    }

    internal func ReleaseInProcessSocketKey(fullPath string) {
        lock inProcessSocketLock {
            activeInProcessSocketKeys.Remove(fullPath)
        }
    }

    private func GetTrustedLockDirectory(explicitLockDirectory string?) string {
        let baseDir = if let explicitDir = explicitLockDirectory && !string.IsNullOrWhiteSpace(explicitDir) {
            Path.GetFullPath(explicitDir.Trim())
        } else {
            let localAppData = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData)
            if !string.IsNullOrWhiteSpace(localAppData) {
                Path.Combine(localAppData, "cider", "sock-locks")
            } else {
                let home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile)
                if !string.IsNullOrWhiteSpace(home) {
                    Path.Combine(home, ".cider", "sock-locks")
                } else {
                    throw IOException("Cannot determine a user-private directory for Unix socket ownership locks")
                }
            }
        }

        if ProbeUnixPathInfo(baseDir).Kind == UnixPathKind.Symlink {
            throw IOException("Refusing to use symlinked Unix socket lock directory '$baseDir'")
        }
        let parentOfLockDir = Path.GetDirectoryName(baseDir)
        if let pDir = parentOfLockDir && pDir.Length > 0 && !Directory.Exists(pDir) {
            Directory.CreateDirectory(pDir, UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute)
        }
        let (created, err) = TryPosixMkdir(baseDir, PosixMode0700)
        if !created && err != PosixEexist {
            throw IOException("Failed to create Unix socket lock directory '$baseDir' (errno $err)")
        }
        let lockDirInfo = ProbeUnixPathInfo(baseDir)
        if lockDirInfo.Kind != UnixPathKind.Directory {
            throw IOException("Refusing to use non-directory or symlinked Unix socket lock path '$baseDir'")
        }
        let nonOwnerMask = UnixFileMode.GroupRead |
        UnixFileMode.GroupWrite |
        UnixFileMode.GroupExecute |
        UnixFileMode.OtherRead |
        UnixFileMode.OtherWrite |
        UnixFileMode.OtherExecute
        let currentMode = File.GetUnixFileMode(baseDir)
        if (currentMode & nonOwnerMask) != UnixFileMode.None {
            File.SetUnixFileMode(baseDir, UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute)
        }
        return baseDir
    }

    private func AcquireInterprocessSocketLock(fullPath string, explicitLockDirectory string?) FileStream {
        let lockDir = GetTrustedLockDirectory(explicitLockDirectory)
        let hashBytes = SHA256.HashData(Encoding.UTF8.GetBytes(fullPath))
        let lockName = Convert.ToHexString(hashBytes).ToLowerInvariant()[.. 32] + ".lock"
        let lockPath = Path.Combine(lockDir, lockName)

        if FileInfo(lockPath).LinkTarget != nil {
            throw IOException("Refusing to open symlinked socket lock file '$lockPath'")
        }

        let fsOpts = FileStreamOptions()
        fsOpts.Mode = FileMode.OpenOrCreate
        fsOpts.Access = FileAccess.ReadWrite
        fsOpts.Share = FileShare.None
        fsOpts.UnixCreateMode = UnixFileMode.UserRead | UnixFileMode.UserWrite

        try {
            let fs = FileStream(lockPath, fsOpts)
            return fs
        } catch (ex IOException) {
            throw IOException("Unix domain socket '$fullPath' is already in use", ex)
        }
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
            Math.Min(maxBodyBytes, MaxSupportedBodyBytes)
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

    // Reports whether a process still holds the socket at fullPath. The probe is a datagram socket on purpose:
    // a stream connect is refused both by a dead socket and, on macOS, by a live listener with a full backlog.
    // For a datagram connect the kernel checks the socket type first, so a live stream socket fails with
    // EPROTOTYPE whatever its backlog, and only a socket file without an owner is refused. The probe also
    // never queues a connection on the owner.
    private func IsUnixSocketInUse(fullPath string) bool {
        using let probe = Socket(AddressFamily.Unix, SocketType.Dgram, ProtocolType.Unspecified)
        probe.Blocking = false
        try {
            probe.Connect(UnixDomainSocketEndPoint(fullPath))
            return true
        } catch (ex SocketException) {
            // Unexpected errors (e.g. EACCES) count as in use, so startup never unlinks a live socket.
            return ex.SocketErrorCode != SocketError.ConnectionRefused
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
        case 408: "Request Timeout"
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
