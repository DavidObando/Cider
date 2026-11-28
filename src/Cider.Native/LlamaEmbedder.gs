package Cider.Native

import Cider
import System
import System.Buffers.Binary
import System.Collections.Generic
import System.Globalization
import System.IO
import System.Runtime.InteropServices
import System.Security.Cryptography
import System.Text
import System.Threading
import System.Threading.Tasks

// Snapshot of a bound GGUF file handle captured immediately before native model loading so any
// mid-load replacement or modification of the pathname is detected and rejected cleanly.
internal data class BoundFileSnapshot(Length int64, LastWriteUtcTicks int64, HeadTailFingerprint string)

// Holds the ordered set of read-only FileStreams and pre-load snapshots for a single-file or
// multi-shard split GGUF model so every loaded shard is bound before native load, verified after
// load, and included in a deterministic combined SHA-256 provenance digest.
internal class BoundModelFiles : IDisposable {
    public let Paths[]string
    public let Snapshots[]BoundFileSnapshot
    public let IsSplit bool
    public let NativeLoadPath string
    public let LoadedViaFileDescriptor bool
    private var streams[]?FileStream

    private init(
        paths[]string,
        streams[]FileStream,
        snapshots[]BoundFileSnapshot,
        isSplit bool,
        nativeLoadPath string,
        loadedViaFileDescriptor bool
    ) {
        Paths = paths
        this.streams = streams
        Snapshots = snapshots
        IsSplit = isSplit
        NativeLoadPath = nativeLoadPath
        LoadedViaFileDescriptor = loadedViaFileDescriptor
    }

    public prop ShardCount int32 -> Paths.Length

    // Verifies that every bound shard pathname still matches its pre-load handle and snapshot.
    public func VerifyAllAfterLoad() {
        if LoadedViaFileDescriptor {
            return
        }
        guard let currentStreams = streams else {
            throw ObjectDisposedException("BoundModelFiles")
        }
        for i in 0 ... currentStreams.Length {
            BoundFileHasher.VerifyPathMatchesBoundStream(currentStreams[i], Paths[i], Snapshots[i])
        }
    }

    // Transfers ownership of all bound shard streams into a BoundFileHasher.
    public func DetachIntoHasher(ownerTypeName string) BoundFileHasher {
        guard let currentStreams = streams else {
            throw ObjectDisposedException("BoundModelFiles")
        }
        streams = nil
        let asStreams = [currentStreams.Length]Stream
        for i in 0 ... currentStreams.Length {
            asStreams[i] = currentStreams[i]
        }
        return BoundFileHasher(asStreams, ownerTypeName)
    }

    // Computes the deterministic SHA-256 digest across all bound shard streams and disposes them.
    public func ComputeCombinedHashAndDispose(cancellationToken CancellationToken = default(CancellationToken)) string {
        guard let currentStreams = streams else {
            throw ObjectDisposedException("BoundModelFiles")
        }
        streams = nil
        let asStreams = [currentStreams.Length]Stream
        for i in 0 ... currentStreams.Length {
            asStreams[i] = currentStreams[i]
        }
        try {
            return BoundFileHasher.ComputeSha256HexFromStreams(asStreams, cancellationToken)
        } finally {
            for s in currentStreams {
                try {
                    s.Dispose()
                } catch (Exception) { }
            }
        }
    }

    public func (IDisposable) Dispose() {
        Dispose()
    }

    public func Dispose() {
        if let currentStreams = streams {
            streams = nil
            for s in currentStreams {
                try {
                    s.Dispose()
                } catch (Exception) { }
            }
        }
    }

    shared {
        public func OpenForModelLoad(filePath string) BoundModelFiles {
            let (paths, isSplit) = BoundFileHasher.ResolveModelFilePaths(filePath)
            let count = paths.Length
            let openedStreams = [count]FileStream
            let snapshots = [count]BoundFileSnapshot
            var openedCount = 0
            try {
                for i in 0 ... count {
                    let s = BoundFileHasher.OpenForModelLoad(paths[i])
                    openedStreams[i] = s
                    openedCount = openedCount + 1
                    snapshots[i] = BoundFileHasher.CaptureSnapshot(s, paths[i])
                }
            } catch (Exception) {
                for j in 0 ... openedCount {
                    try {
                        openedStreams[j].Dispose()
                    } catch (Exception) { }
                }
                rethrow
            }

            let (loadPath, viaFd) = if !isSplit && count == 1 {
                BoundFileHasher.ResolveNativeLoadPath(openedStreams[0], filePath)
            } else {
                (filePath, false)
            }
            return BoundModelFiles(paths, openedStreams, snapshots, isSplit, loadPath, viaFd)
        }
    }
}

// Cancellation-aware SHA-256 hasher bound to the exact GGUF file handle(s) opened at model-load time.
// Holding the read-only FileStream(s) until hashing completes ensures replacing or unlinking any
// shard pathname after model load never alters or empties the provenance digest, and streaming
// through IncrementalHash lets request timeouts, caller cancellation, and Dispose() interrupt
// multi-GB hashing immediately without blocking the embedding context semaphore.
internal class BoundFileHasher : IDisposable {
    private let hashSemaphore SemaphoreSlim = SemaphoreSlim(1, 1)
    private let disposeCts CancellationTokenSource = CancellationTokenSource()
    private let ownerTypeName string
    private var boundStreams[]?Stream
    private var cachedHash string? = nil
    private var disposed int32 = 0
    internal var OnChunkRead(() -> void)? = nil

    public init(stream Stream?, ownerTypeName string) {
        boundStreams = if let s = stream {
            []Stream{s}
        } else {
            nil
        }
        this.ownerTypeName = ownerTypeName
    }

    public init(streams[]?Stream, ownerTypeName string) {
        boundStreams = streams
        this.ownerTypeName = ownerTypeName
    }

    private init(precomputedHash string, ownerTypeName string) {
        boundStreams = nil
        cachedHash = precomputedHash
        this.ownerTypeName = ownerTypeName
    }

    public prop IsCached bool -> Volatile.Read(in cachedHash) != nil
    public prop HasOpenStream bool -> Volatile.Read(in boundStreams) != nil

    public func GetOrComputeHash(cancellationToken CancellationToken = default(CancellationToken)) string {
        if let existing = Volatile.Read(in cachedHash) {
            return existing
        }
        cancellationToken.ThrowIfCancellationRequested()
        EnsureNotDisposed()

        using let linkedCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, disposeCts.Token)
        try {
            hashSemaphore.Wait(linkedCts.Token)
        } catch (OperationCanceledException) {
            if !cancellationToken.IsCancellationRequested && Volatile.Read(in disposed) != 0 {
                throw ObjectDisposedException(ownerTypeName)
            }
            rethrow
        }

        try {
            if let existing = Volatile.Read(in cachedHash) {
                return existing
            }
            EnsureNotDisposed()
            guard let streams = boundStreams && streams.Length > 0 else {
                throw InvalidOperationException("Bound GGUF file stream is unavailable for provenance hashing.")
            }
            let digest = BoundFileHasher.ComputeSha256HexFromStreams(streams, linkedCts.Token, OnChunkRead)
            Volatile.Write(ref cachedHash, digest)
            CloseBoundStreamLocked()
            return digest
        } catch (OperationCanceledException) {
            if !cancellationToken.IsCancellationRequested && Volatile.Read(in disposed) != 0 {
                throw ObjectDisposedException(ownerTypeName)
            }
            rethrow
        } finally {
            hashSemaphore.Release()
        }
    }

    public async func GetOrComputeHashAsync(cancellationToken CancellationToken = default(CancellationToken)) string {
        if let existing = Volatile.Read(in cachedHash) {
            return existing
        }
        cancellationToken.ThrowIfCancellationRequested()
        EnsureNotDisposed()

        using let linkedCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, disposeCts.Token)
        try {
            await hashSemaphore.WaitAsync(linkedCts.Token).ConfigureAwait(false)
        } catch (OperationCanceledException) {
            if !cancellationToken.IsCancellationRequested && Volatile.Read(in disposed) != 0 {
                throw ObjectDisposedException(ownerTypeName)
            }
            rethrow
        }

        try {
            try {
                if let existing = Volatile.Read(in cachedHash) {
                    return existing
                }
                EnsureNotDisposed()
                guard let streams = boundStreams && streams.Length > 0 else {
                    throw InvalidOperationException("Bound GGUF file stream is unavailable for provenance hashing.")
                }
                let digest = await BoundFileHasher.ComputeSha256HexFromStreamsAsync(
                    streams,
                    linkedCts.Token,
                    OnChunkRead
                )
                    .ConfigureAwait(false)
                Volatile.Write(ref cachedHash, digest)
                CloseBoundStreamLocked()
                return digest
            } catch (OperationCanceledException) {
                if !cancellationToken.IsCancellationRequested && Volatile.Read(in disposed) != 0 {
                    throw ObjectDisposedException(ownerTypeName)
                }
                rethrow
            }
        } finally {
            hashSemaphore.Release()
        }
    }

    // Signals any active or queued hash computation to abort immediately.
    public func Cancel() {
        Volatile.Write(ref disposed, 1)
        try {
            disposeCts.Cancel()
        } catch (ObjectDisposedException) { }
    }

    public func (IDisposable) Dispose() {
        Dispose()
    }

    public func Dispose() {
        Cancel()
        hashSemaphore.Wait()
        try {
            CloseBoundStreamLocked()
        } finally {
            hashSemaphore.Release()
        }
        try {
            disposeCts.Dispose()
        } catch (ObjectDisposedException) { }
    }

    private func EnsureNotDisposed() {
        if Volatile.Read(in disposed) != 0 {
            throw ObjectDisposedException(ownerTypeName)
        }
    }

    private func CloseBoundStreamLocked() {
        if let streams = boundStreams {
            boundStreams = nil
            for s in streams {
                try {
                    s.Dispose()
                } catch (Exception) { }
            }
        }
    }

    shared {
        private const HashChunkBytes int32 = 262144
        private const FingerprintWindowBytes int32 = 4096

        public func FromPrecomputed(hash string, ownerTypeName string) BoundFileHasher ->
        BoundFileHasher(hash, ownerTypeName)

        public func OpenForModelLoad(filePath string) FileStream {
            // On Windows, FileShare.Read (without FileShare.Delete) prevents renaming, unlinking,
            // or overwriting the pathname at the OS kernel level while llama.cpp loads it.
            // On Unix, FileShare.Read | FileShare.Delete preserves the exact inode across unlinks,
            // paired with /proc/self/fd/<fd> on Linux or post-load identity verification on macOS.
            let share = if OperatingSystem.IsWindows() {
                FileShare.Read
            } else {
                FileShare.Read | FileShare.Delete
            }
            return FileStream(filePath, FileMode.Open, FileAccess.Read, share, 65536, FileOptions.SequentialScan)
        }

        public func CaptureSnapshot(stream Stream, filePath string) BoundFileSnapshot {
            let len = stream.Length
            let mtimeTicks = File.GetLastWriteTimeUtc(filePath).Ticks
            let fingerprint = ComputeHeadTailFingerprint(stream)
            return BoundFileSnapshot(len, mtimeTicks, fingerprint)
        }

        // Parses llama.cpp's split-GGUF shard naming convention (`<prefix>-<index>-of-<count>.gguf`).
        internal func TryParseSplitGgufPath(filePath string)(
            isSplit bool,
            directory string,
            stemPrefix string,
            indexWidth int32,
            totalCount int32,
            extension string
        ) {
            if string.IsNullOrWhiteSpace(filePath) {
                return false, "", "", 0, 0, ""
            }
            let fileName = Path.GetFileName(filePath)
            if !fileName.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) {
                return false, "", "", 0, 0, ""
            }
            let ext = fileName[(fileName.Length - 5) ..]
            let stem = fileName[.. (fileName.Length - 5)]
            let ofIdx = stem.LastIndexOf("-of-", StringComparison.OrdinalIgnoreCase)
            if ofIdx <= 1 {
                return false, "", "", 0, 0, ""
            }
            let totalPart = stem[(ofIdx + 4) ..]
            if !IsAsciiDigits(totalPart) {
                return false, "", "", 0, 0, ""
            }
            let prefix = stem[.. ofIdx]
            let dashIdx = prefix.LastIndexOf('-')
            if dashIdx < 0 || dashIdx >= prefix.Length - 1 {
                return false, "", "", 0, 0, ""
            }
            let indexPart = prefix[(dashIdx + 1) ..]
            if !IsAsciiDigits(indexPart) {
                return false, "", "", 0, 0, ""
            }
            if !Int32.TryParse(totalPart, NumberStyles.None, CultureInfo.InvariantCulture, out let parsedTotal) ||
                parsedTotal < 1 ||
                parsedTotal > 1024 {
                return false, "", "", 0, 0, ""
            }
            let dir = Path.GetDirectoryName(filePath) ?? ""
            let basePrefix = prefix[.. dashIdx]
            let width = Math.Max(indexPart.Length, totalPart.Length)
            return true, dir, basePrefix, width, parsedTotal, ext
        }

        // Returns true when filePath uses llama.cpp's split-GGUF shard naming convention
        // (`<prefix>-<index>-of-<count>.gguf`, e.g. `model-00001-of-00003.gguf`), where llama.cpp
        // derives sibling shard paths from the filename string.
        public func IsSplitGgufPath(filePath string) bool {
            let (isSplit, _, _, _, _, _) = TryParseSplitGgufPath(filePath)
            return isSplit
        }

        // Resolves all ordered shard paths (`1..count`) for a split GGUF, or returns `[filePath]`
        // for a single-file GGUF.
        public func ResolveModelFilePaths(filePath string)(paths[]string, isSplit bool) {
            let (parsedSplit, dir, basePrefix, width, totalCount, ext) = TryParseSplitGgufPath(filePath)
            if !parsedSplit {
                return []string{filePath}, false
            }
            if totalCount <= 1 {
                return []string{filePath}, true
            }
            let totalFormatted = totalCount.ToString("D$width", CultureInfo.InvariantCulture)
            let shards = [totalCount]string
            for shardNum in 1 ... (totalCount + 1) {
                let idxFormatted = shardNum.ToString("D$width", CultureInfo.InvariantCulture)
                let shardName = "$basePrefix-$idxFormatted-of-$totalFormatted$ext"
                shards[shardNum - 1] = if dir.Length > 0 {
                    Path.Combine(dir, shardName)
                } else {
                    shardName
                }
            }
            return shards, true
        }

        private func IsAsciiDigits(value string) bool {
            if value.Length == 0 || value.Length > 9 {
                return false
            }
            for i in 0 ... value.Length {
                let ch = value[i]
                if ch < '0' || ch > '9' {
                    return false
                }
            }
            return true
        }

        // On Linux, returns /proc/self/fd/<fd> for single-file GGUFs so llama_model_load_from_file
        // opens the exact same kernel inode as boundStream with zero TOCTOU window. Split GGUF files
        // (`-NNNNN-of-MMMMM.gguf`) keep their real pathname so llama.cpp can discover sibling shards,
        // and the caller verifies file identity immediately after load via VerifyPathMatchesBoundStream.
        public func ResolveNativeLoadPath(stream FileStream, filePath string)(
            loadPath string,
            loadedViaFileDescriptor bool
        ) {
            if IsSplitGgufPath(filePath) {
                return filePath, false
            }
            if OperatingSystem.IsLinux() {
                try {
                    let fd = stream.SafeFileHandle.DangerousGetHandle().ToInt64()
                    if fd >= 0L {
                        let procFd = "/proc/self/fd/$fd"
                        if File.Exists(procFd) {
                            return procFd, true
                        }
                    }
                } catch (Exception) { }
            }
            return filePath, false
        }

        // Verifies that filePath still refers to the same file content and metadata as boundStream
        // after native model loading. Throws IOException if the pathname was replaced, deleted, or modified.
        public func VerifyPathMatchesBoundStream(stream Stream, filePath string, preSnapshot BoundFileSnapshot) {
            if !File.Exists(filePath) {
                throw IOException(
                    "GGUF file '$filePath' was removed while loading; aborting to prevent provenance hash mismatch."
                )
            }
            if stream.Length != preSnapshot.Length {
                throw IOException(
                    "GGUF file '$filePath' changed size while loading; aborting to prevent provenance hash mismatch."
                )
            }
            let currentMtimeTicks = File.GetLastWriteTimeUtc(filePath).Ticks
            if currentMtimeTicks != preSnapshot.LastWriteUtcTicks {
                throw IOException(
                    "GGUF file '$filePath' was modified or replaced while loading; aborting to prevent provenance hash mismatch."
                )
            }
            using let probeStream = FileStream(
                filePath,
                FileMode.Open,
                FileAccess.Read,
                FileShare.Read | FileShare.Delete,
                4096,
                FileOptions.SequentialScan
            )
            if probeStream.Length != preSnapshot.Length {
                throw IOException(
                    "GGUF file '$filePath' changed size while loading; aborting to prevent provenance hash mismatch."
                )
            }
            let currentFingerprint = ComputeHeadTailFingerprint(probeStream)
            if currentFingerprint != preSnapshot.HeadTailFingerprint {
                throw IOException(
                    "GGUF file '$filePath' content changed while loading; aborting to prevent provenance hash mismatch."
                )
            }
        }

        internal func ComputeHeadTailFingerprint(stream Stream) string {
            let len = stream.Length
            using let hasher = IncrementalHash.CreateHash(HashAlgorithmName.SHA256)
            let buf = [FingerprintWindowBytes]uint8
            stream.Seek(0L, SeekOrigin.Begin)
            let headTarget = int32(Math.Min(len, int64(FingerprintWindowBytes)))
            var remaining = headTarget
            while remaining > 0 {
                let n = stream.Read(buf, 0, remaining)
                if n <= 0 {
                    break
                }
                hasher.AppendData(buf, 0, n)
                remaining = remaining - n
            }
            if len > int64(FingerprintWindowBytes) {
                let tailOffset = Math.Max(0L, len - int64(FingerprintWindowBytes))
                stream.Seek(tailOffset, SeekOrigin.Begin)
                remaining = int32(len - tailOffset)
                while remaining > 0 {
                    let n = stream.Read(buf, 0, remaining)
                    if n <= 0 {
                        break
                    }
                    hasher.AppendData(buf, 0, n)
                    remaining = remaining - n
                }
            }
            stream.Seek(0L, SeekOrigin.Begin)
            return EmbeddingMath.ToLowerHex(hasher.GetHashAndReset())
        }

        public func ComputeSha256HexFromStream(
            stream Stream,
            cancellationToken CancellationToken = default(CancellationToken),
            onChunkRead(() -> void)? = nil
        ) string -> ComputeSha256HexFromStreams([]Stream{stream}, cancellationToken, onChunkRead)

        public func ComputeSha256HexFromStreams(
            streams[]Stream,
            cancellationToken CancellationToken = default(CancellationToken),
            onChunkRead(() -> void)? = nil
        ) string {
            using let hasher = IncrementalHash.CreateHash(HashAlgorithmName.SHA256)
            let isMultiShard = streams.Length > 1
            if isMultiShard {
                let header = Encoding.UTF8.GetBytes("cider-split-gguf-v1\n")
                hasher.AppendData(header)
                let countBuf = [4]uint8
                BinaryPrimitives.WriteInt32LittleEndian(countBuf.AsSpan(), streams.Length)
                hasher.AppendData(countBuf)
            }
            let shardMetaBuf = [12]uint8
            let buffer = [HashChunkBytes]uint8
            for sIdx in 0 ... streams.Length {
                let stream = streams[sIdx]
                if stream.CanSeek {
                    stream.Seek(0L, SeekOrigin.Begin)
                }
                if isMultiShard {
                    BinaryPrimitives.WriteInt32LittleEndian(shardMetaBuf.AsSpan(0, 4), sIdx)
                    let shardLen = if stream.CanSeek {
                        stream.Length
                    } else {
                        -1L
                    }
                    BinaryPrimitives.WriteInt64LittleEndian(shardMetaBuf.AsSpan(4, 8), shardLen)
                    hasher.AppendData(shardMetaBuf)
                }
                while true {
                    cancellationToken.ThrowIfCancellationRequested()
                    let read = stream.Read(buffer, 0, buffer.Length)
                    if read <= 0 {
                        break
                    }
                    hasher.AppendData(buffer, 0, read)
                    if let hook = onChunkRead {
                        hook()
                    }
                }
            }
            cancellationToken.ThrowIfCancellationRequested()
            return EmbeddingMath.ToLowerHex(hasher.GetHashAndReset())
        }

        public func ComputeSha256HexFromStreamAsync(
            stream Stream,
            cancellationToken CancellationToken = default(CancellationToken),
            onChunkRead(() -> void)? = nil
        ) Task[string] -> ComputeSha256HexFromStreamsAsync([]Stream{stream}, cancellationToken, onChunkRead)

        public async func ComputeSha256HexFromStreamsAsync(
            streams[]Stream,
            cancellationToken CancellationToken = default(CancellationToken),
            onChunkRead(() -> void)? = nil
        ) string {
            using let hasher = IncrementalHash.CreateHash(HashAlgorithmName.SHA256)
            let isMultiShard = streams.Length > 1
            if isMultiShard {
                let header = Encoding.UTF8.GetBytes("cider-split-gguf-v1\n")
                hasher.AppendData(header)
                let countBuf = [4]uint8
                BinaryPrimitives.WriteInt32LittleEndian(countBuf.AsSpan(), streams.Length)
                hasher.AppendData(countBuf)
            }
            let shardMetaBuf = [12]uint8
            let buffer = [HashChunkBytes]uint8
            for sIdx in 0 ... streams.Length {
                let stream = streams[sIdx]
                if stream.CanSeek {
                    stream.Seek(0L, SeekOrigin.Begin)
                }
                if isMultiShard {
                    BinaryPrimitives.WriteInt32LittleEndian(shardMetaBuf.AsSpan(0, 4), sIdx)
                    let shardLen = if stream.CanSeek {
                        stream.Length
                    } else {
                        -1L
                    }
                    BinaryPrimitives.WriteInt64LittleEndian(shardMetaBuf.AsSpan(4, 8), shardLen)
                    hasher.AppendData(shardMetaBuf)
                }
                while true {
                    cancellationToken.ThrowIfCancellationRequested()
                    let read = await stream.ReadAsync(buffer, 0, buffer.Length, cancellationToken).ConfigureAwait(false)
                    if read <= 0 {
                        break
                    }
                    hasher.AppendData(buffer, 0, read)
                    if let hook = onChunkRead {
                        hook()
                    }
                }
            }
            cancellationToken.ThrowIfCancellationRequested()
            return EmbeddingMath.ToLowerHex(hasher.GetHashAndReset())
        }
    }
}

// Dedicated, isolated llama.cpp embedding context runner sharing an already-loaded llama_model.
// Used both lazily by LlamaCppBackend (keeping decision KV/SSM prefix caches completely untouched,
// per ADR-0007) and directly by standalone LlamaEmbedder.
internal class LlamaEmbeddingRunner {
    private let embedSemaphore SemaphoreSlim = SemaphoreSlim(1, 1)
    private let fileHasher BoundFileHasher
    private let abortControl SlotAbortControl
    private let modelId string
    private let placement LlamaPlacement
    private let requestedContextSize uint32
    private let requestedBatchSize uint32
    private let requestedTotalTokens uint32
    private let modelArchitecture string
    private var allocationContextSize uint32
    private var expansionStatus string = "default"
    private let threads int32
    private let threadsBatch int32
    private let abortCallbackPtr nint
    private let isDisposing() -> bool
    private let ownerTypeName string
    private let tokenizeFn(string, bool, bool) -> []int32

    private var modelPtr nint
    private var embedCtxPtr nint = IntPtr.Zero
    private var embedMemPtr nint = IntPtr.Zero
    private var activePooling EmbeddingPooling? = nil
    private var detectedAutoPooling EmbeddingPooling? = nil
    private var actualCtx int32 = 0
    private var actualBatch int32 = 0
    private var actualUbatch int32 = 0
    private let dimensions int32
    private let hasEncoder bool
    private let hasDecoder bool
    private let isEncoderOnly bool
    private var isNonCausalAttention bool = false
    private var runnerDisposed int32 = 0
    private var nativeAbortCount int32 = 0
    private var supportsMultiSequence bool
    private var desiredSeqCapacity uint32 = 1U
    private var seqCapacityCeiling uint32 = uint32(EmbeddingOptions.MaxSequencesPerBatchLimit)
    private var lastCreatedSeqCapacity uint32 = 1U
    private var contextSeqCapacity int32 = 1
    private var requestEvaluations int32 = 0
    private var simulatePackedRejection bool = false
    private var simulateExpandedAllocationFailure bool = false

    public init(
        modelPtr nint,
        fileHasher BoundFileHasher,
        modelId string,
        placement LlamaPlacement,
        contextSize uint32,
        batchSize uint32,
        threads int32,
        threadsBatch int32,
        abortCallbackPtr nint,
        abortControl SlotAbortControl,
        ownerTypeName string,
        isDisposing() -> bool,
        tokenizeFn(string, bool, bool) -> []int32,
        initialCtxPtr nint = default(nint),
        totalTokens uint32 = 0U
    ) {
        this.modelPtr = modelPtr
        this.fileHasher = fileHasher
        this.modelId = modelId
        this.placement = placement
        requestedContextSize = if contextSize > 0U {
            contextSize
        } else {
            2048U
        }
        let reqBatch = if batchSize > 0U {
            batchSize
        } else {
            requestedContextSize
        }
        requestedBatchSize = if reqBatch > requestedContextSize {
            requestedContextSize
        } else {
            reqBatch
        }
        LlamaEmbeddingRunner.ValidateTotalTokens(requestedContextSize, totalTokens)
        requestedTotalTokens = totalTokens
        modelArchitecture = LlamaCppInterop.ReadModelMetaString(modelPtr, "general.architecture") ?? ""
        allocationContextSize = requestedContextSize
        this.threads = threads
        this.threadsBatch = threadsBatch
        this.abortCallbackPtr = abortCallbackPtr
        this.abortControl = abortControl
        this.ownerTypeName = ownerTypeName
        this.isDisposing = isDisposing
        this.tokenizeFn = tokenizeFn

        dimensions = LlamaCppInterop.ReadModelEmbeddingDimensions(modelPtr)
        hasEncoder = LlamaCppInterop.llama_model_has_encoder(modelPtr) != uint8(0)
        hasDecoder = LlamaCppInterop.llama_model_has_decoder(modelPtr) != uint8(0)
        isEncoderOnly = hasEncoder && !hasDecoder
        isNonCausalAttention = isEncoderOnly
        supportsMultiSequence = LlamaEmbeddingRunner.DetectMultiSequenceSupport(modelPtr, hasEncoder, hasDecoder)
        if totalTokens > 0U {
            let scaling = LlamaCppInterop.ReadModelMetaString(modelPtr, "$modelArchitecture.rope.scaling.type") ??
                "none"
            if supportsMultiSequence &&
                SupportsExpandedCapacity(modelArchitecture, scaling) &&
                HasExpandedCapacityQueries() {
                allocationContextSize = totalTokens
                expansionStatus = "enabled"
            } else {
                expansionStatus = "unsupported-model"
            }
        }
        actualCtx = int32(Math.Min(requestedContextSize, uint32(Int32.MaxValue)))
        actualBatch = int32(Math.Min(requestedBatchSize, uint32(Int32.MaxValue)))
        actualUbatch = actualBatch

        if initialCtxPtr != IntPtr.Zero {
            AttachInitialContext(initialCtxPtr)
        }
    }

    public prop Dimensions int32 -> dimensions
    public prop IsEncoderOnly bool -> isEncoderOnly
    public prop IsNonCausalAttention bool -> isNonCausalAttention
    public prop HasContextAllocated bool -> embedCtxPtr != IntPtr.Zero
    public prop ContextWindowTokens int32 -> if requestedTotalTokens == 0U {
        actualCtx
    } else {
        Math.Min(int32(Math.Min(requestedContextSize, uint32(Int32.MaxValue))), actualCtx)
    }
    public prop Capacity EmbeddingCapacity {
        get {
            embedSemaphore.Wait()
            try {
                return CaptureCapacity()
            } finally {
                embedSemaphore.Release()
            }
        }
    }

    private func CaptureCapacity() EmbeddingCapacity {
        let (perInput, _, _) = ResolveSequenceEvaluationPlan(
            isEncoderOnly,
            !isNonCausalAttention,
            ContextWindowTokens,
            actualBatch,
            actualUbatch
        )
        return EmbeddingCapacity(
            int32(Math.Min(requestedContextSize, uint32(Int32.MaxValue))),
            int32(requestedTotalTokens),
            perInput,
            actualCtx,
            actualBatch,
            actualUbatch,
            Math.Max(1, Math.Min(actualCtx, Math.Min(actualBatch, actualUbatch))),
            contextSeqCapacity,
            supportsMultiSequence,
            if embedCtxPtr == IntPtr.Zero {
                "not-allocated:$expansionStatus"
            } else {
                expansionStatus
            },
            modelArchitecture
        )
    }
    public prop AbortFlagPtr nint -> abortControl.AbortFlagPtr
    public prop NativeAbortCount int32 -> Volatile.Read(in nativeAbortCount)
    public prop SupportsMultiSequence bool -> Volatile.Read(in supportsMultiSequence)
    public prop ContextSequenceCapacity int32 -> Volatile.Read(in contextSeqCapacity)

    // Test hook: makes packed calls fail as if the backend rejected the multi-sequence batch.
    internal func SetSimulatePackedRejection(value bool) {
        Volatile.Write(ref simulatePackedRejection, value)
    }

    internal func SetSimulateExpandedAllocationFailure(value bool) {
        Volatile.Write(ref simulateExpandedAllocationFailure, value)
    }

    public prop ModelHash string {
        get -> fileHasher.GetOrComputeHash(CancellationToken.None)
    }

    public func GetOrComputeModelHash(cancellationToken CancellationToken = default(CancellationToken)) string ->
    fileHasher.GetOrComputeHash(cancellationToken)

    public func GetOrComputeModelHashAsync(cancellationToken CancellationToken = default(CancellationToken)) Task[
        string
    ] -> fileHasher.GetOrComputeHashAsync(cancellationToken)

    public func Embed(
        texts[]string,
        options EmbeddingOptions?,
        cancellationToken CancellationToken
    ) EmbeddingBatchResult {
        cancellationToken.ThrowIfCancellationRequested()
        EnsureNotDisposed()
        if hasEncoder && hasDecoder {
            throw NotSupportedException("Encoder-decoder models are not supported for embeddings.")
        }
        if dimensions <= 0 {
            throw InvalidOperationException("Model reported invalid embedding dimensions ($dimensions).")
        }

        let opts = options ?? EmbeddingOptions()
        LlamaEmbeddingRunner.ValidateMaxSequencesPerBatch(opts)
        // Resolve the bound GGUF SHA-256 digest BEFORE acquiring embedSemaphore so multi-GB
        // hashing honors cancellationToken/timeouts and never blocks disposal or sibling calls.
        let modelHash = fileHasher.GetOrComputeHash(cancellationToken)
        let tokenized = TokenizeAllInputs(texts, opts, cancellationToken)

        embedSemaphore.Wait(cancellationToken)
        try {
            return ExecuteUnderLock(tokenized, opts, modelHash, cancellationToken)
        } finally {
            embedSemaphore.Release()
        }
    }

    public async func EmbedAsync(
        texts[]string,
        options EmbeddingOptions?,
        cancellationToken CancellationToken
    ) EmbeddingBatchResult {
        cancellationToken.ThrowIfCancellationRequested()
        EnsureNotDisposed()
        if hasEncoder && hasDecoder {
            throw NotSupportedException("Encoder-decoder models are not supported for embeddings.")
        }
        if dimensions <= 0 {
            throw InvalidOperationException("Model reported invalid embedding dimensions ($dimensions).")
        }

        let opts = options ?? EmbeddingOptions()
        LlamaEmbeddingRunner.ValidateMaxSequencesPerBatch(opts)
        let modelHash = await fileHasher.GetOrComputeHashAsync(cancellationToken).ConfigureAwait(false)
        let tokenized = TokenizeAllInputs(texts, opts, cancellationToken)

        await embedSemaphore.WaitAsync(cancellationToken).ConfigureAwait(false)
        try {
            return await Task.Run(
                () -> ExecuteUnderLock(tokenized, opts, modelHash, cancellationToken),
                cancellationToken
            )
                .ConfigureAwait(false)
        } finally {
            embedSemaphore.Release()
        }
    }

    // Signals any in-flight native embedding call to abort immediately.
    public func SignalAbort() {
        Volatile.Write(ref runnerDisposed, 1)
        abortControl.SignalAbort()
    }

    // Signals any active or queued GGUF provenance hashing to abort immediately.
    public func CancelHasher() {
        fileHasher.Cancel()
    }

    // Closes and disposes the bound GGUF file handle used for provenance hashing.
    public func DisposeHasher() {
        fileHasher.Dispose()
    }

    // Drains any in-flight embedding call and frees the dedicated embedding llama_context
    // BEFORE the owning llama_model is freed.
    public func DrainAndFreeContext() {
        SignalAbort()
        embedSemaphore.Wait()
        try {
            FreeCurrentContext()
            modelPtr = IntPtr.Zero
        } finally {
            embedSemaphore.Release()
        }
    }

    // Frees the unmanaged abort flag memory (must be called only after DrainAndFreeContext).
    public func FreeAbortControl() {
        abortControl.FreeNative()
    }

    private func EnsureNotDisposed() {
        if Volatile.Read(in runnerDisposed) != 0 || isDisposing() || modelPtr == IntPtr.Zero {
            throw ObjectDisposedException(ownerTypeName)
        }
    }

    private func AttachInitialContext(ctx nint) {
        let nativePool = LlamaCppInterop.llama_pooling_type(ctx)
        let mapped = TryMapNativePooling(nativePool)
        if let resolved = mapped {
            detectedAutoPooling = resolved
            activePooling = resolved
            AttachOrUpgradeNonCausalContext(ctx, resolved)
        } else {
            // Model declared LLAMA_POOLING_TYPE_NONE / UNSPECIFIED (e.g. a standard causal LLM).
            // Default Auto -> Mean and replace the probe context with a Mean-pooled context.
            if !QueryContextCausalAttention(ctx, !isEncoderOnly) {
                isNonCausalAttention = true
            }
            detectedAutoPooling = EmbeddingPooling.Mean
            FreeContextHandle(ctx)
            let meanCtx = CreateEmbeddingContext(EmbeddingPooling.Mean)
            activePooling = EmbeddingPooling.Mean
            AttachOrUpgradeNonCausalContext(meanCtx, EmbeddingPooling.Mean)
        }
    }

    private func QueryContextCausalAttention(ctx nint, fallbackCausal bool) bool {
        if ctx == IntPtr.Zero {
            return fallbackCausal
        }
        try {
            return LlamaCppInterop.llama_get_causal_attn(ctx) != uint8(0)
        } catch (EntryPointNotFoundException) {
            return fallbackCausal
        }
    }

    private func AttachOrUpgradeNonCausalContext(ctx nint, pooling EmbeddingPooling) {
        SetActiveContext(ctx)
        // Bidirectional decoder-based embedding GGUFs (e.g. EmbeddingGemma, Nomic) report
        // llama_get_causal_attn == false. Ensure their ubatch covers the full context window so
        // inputs are never split across chunks that break bidirectional attention.
        if isNonCausalAttention &&
            (
            actualBatch < int32(allocationContextSize) ||
                actualUbatch < int32(allocationContextSize) ||
                actualCtx < int32(allocationContextSize)
        ) {
            FreeCurrentContext()
            let fullCtx = CreateEmbeddingContext(pooling)
            activePooling = pooling
            SetActiveContext(fullCtx)
        }
    }

    private func SetActiveContext(ctx nint) {
        embedCtxPtr = ctx
        embedMemPtr = LlamaCppInterop.llama_get_memory(ctx)
        if !QueryContextCausalAttention(ctx, !isEncoderOnly) {
            isNonCausalAttention = true
        }
        let nCtx = LlamaCppInterop.llama_n_ctx(ctx)
        actualCtx = if nCtx > 0U {
            int32(Math.Min(nCtx, uint32(Int32.MaxValue)))
        } else {
            int32(Math.Min(requestedContextSize, uint32(Int32.MaxValue)))
        }
        var nBatch = if isNonCausalAttention {
            requestedContextSize
        } else {
            requestedBatchSize
        }
        var nUbatch = nBatch
        try {
            let nb = LlamaCppInterop.llama_n_batch(ctx)
            if nb > 0U {
                nBatch = nb
            }
            let nub = LlamaCppInterop.llama_n_ubatch(ctx)
            if nub > 0U {
                nUbatch = nub
            }
        } catch (EntryPointNotFoundException) { }
        actualBatch = int32(Math.Min(nBatch, uint32(Int32.MaxValue)))
        actualUbatch = int32(Math.Min(nUbatch, uint32(Int32.MaxValue)))
        var seqMax = lastCreatedSeqCapacity
        try {
            let ns = LlamaCppInterop.llama_n_seq_max(ctx)
            if ns > 0U {
                seqMax = ns
            }
        } catch (EntryPointNotFoundException) { }
        Volatile.Write(
            ref contextSeqCapacity,
            int32(Math.Min(seqMax, uint32(EmbeddingOptions.MaxSequencesPerBatchLimit)))
        )
    }

    private func EnsureContextForPooling(requested EmbeddingPooling) EmbeddingPooling {
        var target EmbeddingPooling = EmbeddingPooling.Mean
        if requested == EmbeddingPooling.Auto {
            if let cached = detectedAutoPooling {
                target = cached
            } else {
                // Probe once using LLAMA_POOLING_TYPE_UNSPECIFIED so dedicated embedding GGUFs use
                // their declared native pooling mode (Mean / Last / Cls) while causal LLMs fall back to Mean.
                FreeCurrentContext()
                let probeCtx = CreateEmbeddingContextNative(LlamaCppInterop.LLAMA_POOLING_TYPE_UNSPECIFIED)
                let nativePool = LlamaCppInterop.llama_pooling_type(probeCtx)
                if !QueryContextCausalAttention(probeCtx, !isEncoderOnly) {
                    isNonCausalAttention = true
                }
                if let mapped = TryMapNativePooling(nativePool) {
                    detectedAutoPooling = mapped
                    activePooling = mapped
                    AttachOrUpgradeNonCausalContext(probeCtx, mapped)
                    return mapped
                }
                FreeContextHandle(probeCtx)
                detectedAutoPooling = EmbeddingPooling.Mean
                target = EmbeddingPooling.Mean
            }
        } else {
            target = requested
        }

        if embedCtxPtr != IntPtr.Zero && contextSeqCapacity >= int32(desiredSeqCapacity) {
            if let cur = activePooling && cur == target {
                return target
            }
        }

        FreeCurrentContext()
        let newCtx = CreateEmbeddingContext(target)
        activePooling = target
        AttachOrUpgradeNonCausalContext(newCtx, target)
        return target
    }

    private func CreateEmbeddingContext(pooling EmbeddingPooling) nint {
        return CreateEmbeddingContextNative(LlamaEmbeddingRunner.ToNativePoolingType(pooling))
    }

    private func CreateEmbeddingContextNative(nativePoolingType int32) nint {
        EnsureNotDisposed()
        let baseParams = LlamaCppInterop.llama_context_default_params()
        var seqCapacity = if supportsMultiSequence {
            desiredSeqCapacity
        } else {
            1U
        }
        var cParams = LlamaEmbeddingRunner.BuildEmbeddingContextParams(
            baseParams,
            allocationContextSize,
            requestedBatchSize,
            nativePoolingType,
            isEncoderOnly,
            placement,
            abortCallbackPtr,
            abortControl.AbortFlagPtr,
            threads,
            threadsBatch,
            isNonCausalAttention || allocationContextSize > requestedContextSize,
            seqCapacity
        )
        // The context cannot hold more sequences than its batch size (see BuildEmbeddingContextParams), so later
        // requests never ask for more and the context is not recreated on every call.
        seqCapacityCeiling = Math.Max(1U, Math.Min(uint32(EmbeddingOptions.MaxSequencesPerBatchLimit), cParams.n_batch))
        if seqCapacity > cParams.n_seq_max {
            seqCapacity = cParams.n_seq_max
            desiredSeqCapacity = cParams.n_seq_max
        }
        var ctx = if allocationContextSize > requestedContextSize && Volatile.Read(
            in simulateExpandedAllocationFailure
        ) {
            IntPtr.Zero
        } else {
            LlamaCppInterop.llama_init_from_model(modelPtr, cParams)
        }
        if ctx == IntPtr.Zero && allocationContextSize > requestedContextSize {
            // An expanded allocation is optional. Retry legacy capacity without changing the input limit.
            allocationContextSize = requestedContextSize
            expansionStatus = "allocation-fallback"
            return CreateEmbeddingContextNative(nativePoolingType)
        }
        if ctx == IntPtr.Zero && seqCapacity > 1U {
            // Safe fallback: when llama.cpp cannot create a multi-sequence context for this model or backend,
            // disable multi-sequence evaluation for this runner and evaluate inputs one at a time.
            Volatile.Write(ref supportsMultiSequence, false)
            desiredSeqCapacity = 1U
            seqCapacity = 1U
            cParams = LlamaEmbeddingRunner.BuildEmbeddingContextParams(
                baseParams,
                requestedContextSize,
                requestedBatchSize,
                nativePoolingType,
                isEncoderOnly,
                placement,
                abortCallbackPtr,
                abortControl.AbortFlagPtr,
                threads,
                threadsBatch,
                isNonCausalAttention,
                seqCapacity
            )
            ctx = LlamaCppInterop.llama_init_from_model(modelPtr, cParams)
        }
        lastCreatedSeqCapacity = seqCapacity
        if ctx == IntPtr.Zero {
            throw InvalidOperationException(
                "llama_init_from_model failed while creating dedicated embedding context (pooling_type=$nativePoolingType, n_ctx=${cParams.n_ctx})."
            )
        }
        return ctx
    }

    private func FreeCurrentContext() {
        let ctx = embedCtxPtr
        embedCtxPtr = IntPtr.Zero
        embedMemPtr = IntPtr.Zero
        activePooling = nil
        if ctx != IntPtr.Zero {
            FreeContextHandle(ctx)
        }
    }

    private func FreeContextHandle(ctx nint) {
        if ctx == IntPtr.Zero {
            return
        }
        try {
            LlamaCppInterop.llama_set_abort_callback(ctx, IntPtr.Zero, IntPtr.Zero)
        } catch (EntryPointNotFoundException) { }
        LlamaCppInterop.llama_free(ctx)
    }

    private func TokenizeAllInputs(texts[]string, opts EmbeddingOptions, cancellationToken CancellationToken)[][]int32 {
        let count = texts.Length
        let tokenized = [count][]int32
        for i in 0 ... count {
            cancellationToken.ThrowIfCancellationRequested()
            let text = texts[i] ?? ""
            // parseSpecial = false so user input strings are embedded literally without control-token injection.
            tokenized[i] = tokenizeFn(text, opts.AddSpecialTokens, false)
        }
        return tokenized
    }

    private func ExecuteUnderLock(
        tokenized[][]int32,
        opts EmbeddingOptions,
        modelHash string,
        cancellationToken CancellationToken
    ) EmbeddingBatchResult {
        EnsureNotDisposed()
        cancellationToken.ThrowIfCancellationRequested()

        let count = tokenized.Length
        var nonEmptyRows = 0
        for i in 0 ... count {
            if tokenized[i].Length > 0 {
                nonEmptyRows = nonEmptyRows + 1
            }
        }
        let requestedSeqs = opts.MaxSequencesPerBatch
        let wantedSeqs = Math.Min(uint32(Math.Max(1, requestedSeqs)), seqCapacityCeiling)
        if supportsMultiSequence && nonEmptyRows > 1 && wantedSeqs > desiredSeqCapacity {
            desiredSeqCapacity = wantedSeqs
        }

        let resolvedPooling = EnsureContextForPooling(opts.Pooling)
        let ctxPtr = embedCtxPtr
        let memPtr = embedMemPtr
        let (maxSeqTokens, allowChunking, maxChunk) = LlamaEmbeddingRunner.ResolveSequenceEvaluationPlan(
            isEncoderOnly,
            !isNonCausalAttention,
            ContextWindowTokens,
            actualBatch,
            actualUbatch
        )

        let effectiveTokens = [count][]int32
        let rowTokens = [count]EmbeddingRowTokens
        let effectiveLengths = [count]int32
        for i in 0 ... count {
            let toks = tokenized[i]
            if toks.Length > maxSeqTokens {
                if !opts.TruncateToContext {
                    throw StateTooLargeException(
                        maxSeqTokens,
                        toks.Length,
                        toks.Length,
                        maxSeqTokens,
                        "Embedding input at index $i requires ${toks.Length} tokens, exceeding context window of $maxSeqTokens tokens"
                    )
                }
                let sliced = [maxSeqTokens]int32
                Array.Copy(toks, 0, sliced, 0, maxSeqTokens)
                effectiveTokens[i] = sliced
            } else {
                effectiveTokens[i] = toks
            }
            effectiveLengths[i] = effectiveTokens[i].Length
            rowTokens[i] = EmbeddingRowTokens(toks.Length, effectiveTokens[i].Length)
        }

        // Independent rows are packed into one native call only when the whole packed batch fits in a single
        // micro-batch, so every sequence is pooled from one graph evaluation with its own attention mask.
        let seqsPerEvaluation = if Volatile.Read(in supportsMultiSequence) {
            Math.Max(1, Math.Min(requestedSeqs, contextSeqCapacity))
        } else {
            1
        }
        let packBudget = Math.Max(1, Math.Min(actualCtx, Math.Min(actualBatch, actualUbatch)))
        let groups = LlamaEmbeddingRunner.PlanSequenceGroups(effectiveLengths, seqsPerEvaluation, packBudget)

        let (_, reg) = abortControl.BeginRequest(
            cancellationToken,
            () -> Volatile.Read(in runnerDisposed) != 0 || isDisposing()
        )
        var needsCleanup = false
        requestEvaluations = 0
        try {
            let embeddings = [count][]float32
            let chunkScratch = [dimensions]float32
            var totalPromptTokens = 0

            for i in 0 ... count {
                if totalPromptTokens > Int32.MaxValue - effectiveLengths[i] {
                    throw ArgumentOutOfRangeException("texts", "Total effective tokens exceed Int32.MaxValue.")
                }
                totalPromptTokens = totalPromptTokens + effectiveLengths[i]
                if effectiveLengths[i] == 0 {
                    embeddings[i] = [dimensions]float32
                }
            }

            for group in groups {
                cancellationToken.ThrowIfCancellationRequested()
                needsCleanup = true
                if memPtr != IntPtr.Zero {
                    LlamaCppInterop.llama_memory_clear(memPtr, true)
                }

                if group.Length == 1 {
                    let row = group[0]
                    let toks = effectiveTokens[row]
                    embeddings[row] = if !allowChunking || toks.Length <= maxChunk {
                        EvaluateSingleBatch(ctxPtr, toks, cancellationToken)
                    } else {
                        EvaluateChunkedDecoder(ctxPtr, toks, maxChunk, resolvedPooling, chunkScratch, cancellationToken)
                    }
                } else if !Volatile.Read(in supportsMultiSequence) ||
                    !EvaluatePackedSequences(ctxPtr, group, effectiveTokens, embeddings, cancellationToken) {
                    // Safe fallback: the backend rejected the multi-sequence batch (now or earlier in this request),
                    // so stop packing for this runner and evaluate this group's rows one at a time. Resetting the
                    // desired capacity keeps later pooling switches from recreating the context on every request.
                    Volatile.Write(ref supportsMultiSequence, false)
                    desiredSeqCapacity = 1U
                    for row in group {
                        cancellationToken.ThrowIfCancellationRequested()
                        if memPtr != IntPtr.Zero {
                            LlamaCppInterop.llama_memory_clear(memPtr, true)
                        }
                        let toks = effectiveTokens[row]
                        embeddings[row] = if !allowChunking || toks.Length <= maxChunk {
                            EvaluateSingleBatch(ctxPtr, toks, cancellationToken)
                        } else {
                            EvaluateChunkedDecoder(
                                ctxPtr,
                                toks,
                                maxChunk,
                                resolvedPooling,
                                chunkScratch,
                                cancellationToken
                            )
                        }
                    }
                }

                if opts.Normalize {
                    for row in group {
                        EmbeddingMath.L2NormalizeInPlace(embeddings[row])
                    }
                }
            }

            // Batches with no evaluated rows never reach the per-group check above, so cancellation that arrived
            // during context setup or planning is observed here before a result is published.
            cancellationToken.ThrowIfCancellationRequested()

            if memPtr != IntPtr.Zero {
                LlamaCppInterop.llama_memory_clear(memPtr, true)
            }
            needsCleanup = false

            let res = EmbeddingBatchResult()
            res.Embeddings = embeddings
            res.Dimensions = dimensions
            res.PromptTokens = totalPromptTokens
            res.Provenance = EmbeddingProvenance(modelId, modelHash, resolvedPooling, opts.Normalize, dimensions)
            res.RowTokens = rowTokens
            res.NativeEvaluations = requestEvaluations
            res.Capacity = CaptureCapacity()
            return res
        } finally {
            abortControl.EndRequest(reg)
            if needsCleanup && Volatile.Read(in runnerDisposed) == 0 && !isDisposing() && ctxPtr != IntPtr.Zero {
                try {
                    LlamaCppInterop.llama_synchronize(ctxPtr)
                } catch (EntryPointNotFoundException) { }
                if memPtr != IntPtr.Zero {
                    LlamaCppInterop.llama_memory_clear(memPtr, true)
                }
            }
            if Volatile.Read(in runnerDisposed) == 0 && !isDisposing() {
                abortControl.ResetAbortFlag()
            }
        }
    }

    // Evaluates several independent sequences in one native call. Each row gets its own sequence id and
    // positions starting at 0, so the attention mask keeps rows isolated, and its pooled embedding is read
    // back by sequence id. The caller guarantees the packed batch fits in one micro-batch. Returns false,
    // without writing any embeddings, when the backend rejects the batch for a reason other than an abort or
    // does not expose a pooled embedding for every sequence.
    private func EvaluatePackedSequences(
        ctxPtr nint,
        rows[]int32,
        tokens[][]int32,
        embeddings[][]float32,
        cancellationToken CancellationToken
    ) bool {
        var totalTokens = 0
        for row in rows {
            totalTokens = totalTokens + tokens[row].Length
        }

        var nativeBatch = LlamaCppInterop.llama_batch_init(totalTokens, 0, 1)
        try {
            nativeBatch.n_tokens = totalTokens
            var k = 0
            for s in 0 ... rows.Length {
                let toks = tokens[rows[s]]
                for p in 0 ... toks.Length {
                    Marshal.WriteInt32(nativeBatch.token, k * 4, toks[p])
                    Marshal.WriteInt32(nativeBatch.pos, k * 4, p)
                    Marshal.WriteInt32(nativeBatch.n_seq_id, k * 4, 1)
                    let seqSlotPtr = Marshal.ReadIntPtr(nativeBatch.seq_id, k * IntPtr.Size)
                    Marshal.WriteInt32(seqSlotPtr, 0, s)
                    Marshal.WriteByte(nativeBatch.logits, k, uint8(1))
                    k = k + 1
                }
            }

            let status = if Volatile.Read(in simulatePackedRejection) {
                -1
            } else if isEncoderOnly {
                LlamaCppInterop.llama_encode(ctxPtr, nativeBatch)
            } else {
                LlamaCppInterop.llama_decode(ctxPtr, nativeBatch)
            }
            if status == 0 {
                requestEvaluations = requestEvaluations + 1
            }
            if status != 0 && !cancellationToken.IsCancellationRequested && abortControl.ReadAbortFlag() == 0 {
                return false
            }
            CheckNativeStatus(status, 0, cancellationToken)
        } finally {
            LlamaCppInterop.llama_batch_free(nativeBatch)
        }

        let packed = [rows.Length][]float32
        for s in 0 ... rows.Length {
            let embPtr = LlamaCppInterop.llama_get_embeddings_seq(ctxPtr, s)
            if embPtr == IntPtr.Zero {
                return false
            }
            let vec = [dimensions]float32
            Marshal.Copy(embPtr, vec, 0, dimensions)
            packed[s] = vec
        }
        for s in 0 ... rows.Length {
            embeddings[rows[s]] = packed[s]
        }
        return true
    }

    private func EvaluateSingleBatch(ctxPtr nint, tokens[]int32, cancellationToken CancellationToken)[]float32 {
        let tokenCount = tokens.Length
        var nativeBatch = LlamaCppInterop.llama_batch_init(tokenCount, 0, 1)
        try {
            nativeBatch.n_tokens = tokenCount
            for i in 0 ... tokenCount {
                Marshal.WriteInt32(nativeBatch.token, i * 4, tokens[i])
                Marshal.WriteInt32(nativeBatch.pos, i * 4, i)
                Marshal.WriteInt32(nativeBatch.n_seq_id, i * 4, 1)
                let seqSlotPtr = Marshal.ReadIntPtr(nativeBatch.seq_id, i * IntPtr.Size)
                Marshal.WriteInt32(seqSlotPtr, 0, 0)
                Marshal.WriteByte(nativeBatch.logits, i, uint8(1))
            }

            let status = if isEncoderOnly {
                LlamaCppInterop.llama_encode(ctxPtr, nativeBatch)
            } else {
                LlamaCppInterop.llama_decode(ctxPtr, nativeBatch)
            }
            requestEvaluations = requestEvaluations + 1
            CheckNativeStatus(status, 0, cancellationToken)
        } finally {
            LlamaCppInterop.llama_batch_free(nativeBatch)
        }

        let vec = [dimensions]float32
        CopyPooledEmbedding(ctxPtr, vec)
        return vec
    }

    private func EvaluateChunkedDecoder(
        ctxPtr nint,
        tokens[]int32,
        maxChunk int32,
        resolvedPooling EmbeddingPooling,
        chunkScratch[]float32,
        cancellationToken CancellationToken
    )[]float32 {
        let tokenCount = tokens.Length
        let meanAccum = if resolvedPooling == EmbeddingPooling.Mean {
            [dimensions]float64
        } else {
            []float64{}
        }
        let result = [dimensions]float32
        var offset = 0

        while offset < tokenCount {
            cancellationToken.ThrowIfCancellationRequested()
            let remaining = tokenCount - offset
            let chunkLen = if remaining < maxChunk {
                remaining
            } else {
                maxChunk
            }
            let isFinalChunk = (offset + chunkLen) == tokenCount

            var nativeBatch = LlamaCppInterop.llama_batch_init(chunkLen, 0, 1)
            try {
                nativeBatch.n_tokens = chunkLen
                for i in 0 ... chunkLen {
                    Marshal.WriteInt32(nativeBatch.token, i * 4, tokens[offset + i])
                    Marshal.WriteInt32(nativeBatch.pos, i * 4, offset + i)
                    Marshal.WriteInt32(nativeBatch.n_seq_id, i * 4, 1)
                    let seqSlotPtr = Marshal.ReadIntPtr(nativeBatch.seq_id, i * IntPtr.Size)
                    Marshal.WriteInt32(seqSlotPtr, 0, 0)
                    Marshal.WriteByte(nativeBatch.logits, i, uint8(1))
                }

                let status = LlamaCppInterop.llama_decode(ctxPtr, nativeBatch)
                requestEvaluations = requestEvaluations + 1
                CheckNativeStatus(status, offset, cancellationToken)
            } finally {
                LlamaCppInterop.llama_batch_free(nativeBatch)
            }

            if resolvedPooling == EmbeddingPooling.Mean {
                CopyPooledEmbedding(ctxPtr, chunkScratch)
                let w = float64(chunkLen)
                for d in 0 ... dimensions {
                    meanAccum[d] = meanAccum[d] + (float64(chunkScratch[d]) * w)
                }
            } else if resolvedPooling == EmbeddingPooling.Cls {
                // The CLS vector comes from the first chunk; the remaining chunks are still evaluated so every
                // reported effective token was actually submitted, as on the single-batch path.
                if offset == 0 {
                    CopyPooledEmbedding(ctxPtr, result)
                }
            } else if isFinalChunk {
                CopyPooledEmbedding(ctxPtr, result)
            }

            offset = offset + chunkLen
        }

        if resolvedPooling == EmbeddingPooling.Mean {
            let invTotal = 1.0 / float64(tokenCount)
            for d in 0 ... dimensions {
                result[d] = float32(meanAccum[d] * invTotal)
            }
        }
        return result
    }

    private func CheckNativeStatus(status int32, pos int32, cancellationToken CancellationToken) {
        if status == 0 {
            return
        }
        if cancellationToken.IsCancellationRequested || abortControl.ReadAbortFlag() != 0 {
            Interlocked.Increment(ref nativeAbortCount)
            cancellationToken.ThrowIfCancellationRequested()
            if Volatile.Read(in runnerDisposed) != 0 || isDisposing() {
                throw ObjectDisposedException(ownerTypeName)
            }
            throw OperationCanceledException("Native embedding evaluation was aborted")
        }
        let op = if isEncoderOnly {
            "llama_encode"
        } else {
            "llama_decode"
        }
        throw InvalidOperationException("$op failed while computing embeddings with code $status at pos $pos")
    }

    private func CopyPooledEmbedding(ctxPtr nint, dest[]float32) {
        var embPtr = LlamaCppInterop.llama_get_embeddings_seq(ctxPtr, 0)
        if embPtr == IntPtr.Zero {
            embPtr = LlamaCppInterop.llama_get_embeddings_ith(ctxPtr, -1)
        }
        if embPtr == IntPtr.Zero {
            embPtr = LlamaCppInterop.llama_get_embeddings(ctxPtr)
        }
        if embPtr == IntPtr.Zero {
            throw InvalidOperationException("llama_get_embeddings_seq returned NULL for sequence 0.")
        }
        Marshal.Copy(embPtr, dest, 0, dimensions)
    }

    shared {
        internal func ValidateTotalTokens(contextSize uint32, totalTokens uint32) {
            if totalTokens != 0U &&
                (totalTokens < contextSize || totalTokens > LlamaEmbeddingCapacityOptions.MaxTotalTokens) {
                throw ArgumentOutOfRangeException(
                    "capacity",
                    totalTokens,
                    "TotalTokens must be zero or between resolved nCtx and ${LlamaEmbeddingCapacityOptions.MaxTotalTokens}."
                )
            }
        }

        // Deliberately narrow: this graph uses row positions and model-declared RoPE, not aggregate n_ctx.
        // Unknown architectures/scaling modes keep their original allocation until separately audited.
        internal func SupportsExpandedCapacity(architecture string, ropeScaling string) bool ->
        architecture == "gemma-embedding2" && ropeScaling == "none"

        private func HasExpandedCapacityQueries() bool {
            let handle = LlamaCppInterop.TryLoadLlamaLibrary()
            if handle == IntPtr.Zero {
                return false
            }
            for name in[]string{
                "llama_n_ctx",
                "llama_n_batch",
                "llama_n_ubatch",
                "llama_n_seq_max",
                "llama_get_causal_attn"
            } {
                if !NativeLibrary.TryGetExport(handle, name, out let address) || address == IntPtr.Zero {
                    return false
                }
            }
            return true
        }

        internal func ToNativePoolingType(pooling EmbeddingPooling) int32 -> switch pooling {
            case EmbeddingPooling.Auto: LlamaCppInterop.LLAMA_POOLING_TYPE_UNSPECIFIED
            case EmbeddingPooling.Mean: LlamaCppInterop.LLAMA_POOLING_TYPE_MEAN
            case EmbeddingPooling.Last: LlamaCppInterop.LLAMA_POOLING_TYPE_LAST
            case EmbeddingPooling.Cls: LlamaCppInterop.LLAMA_POOLING_TYPE_CLS
            default: LlamaCppInterop.LLAMA_POOLING_TYPE_MEAN
        }

        internal func TryMapNativePooling(nativePooling int32) EmbeddingPooling? {
            if nativePooling == LlamaCppInterop.LLAMA_POOLING_TYPE_MEAN {
                return EmbeddingPooling.Mean
            }
            if nativePooling == LlamaCppInterop.LLAMA_POOLING_TYPE_LAST {
                return EmbeddingPooling.Last
            }
            if nativePooling == LlamaCppInterop.LLAMA_POOLING_TYPE_CLS {
                return EmbeddingPooling.Cls
            }
            return nil
        }

        // Multi-sequence evaluation is used only for models whose memory is a plain attention KV cache or no
        // memory at all. Recurrent and hybrid models keep per-sequence state slots, so they always evaluate one
        // input at a time. Encoder-decoder models are not supported for embeddings at all.
        internal func DetectMultiSequenceSupport(modelPtr nint, hasEncoder bool, hasDecoder bool) bool {
            if modelPtr == IntPtr.Zero || (hasEncoder && hasDecoder) {
                return false
            }
            try {
                if LlamaCppInterop.llama_model_is_recurrent(modelPtr) != uint8(0) ||
                    LlamaCppInterop.llama_model_is_hybrid(modelPtr) != uint8(0) {
                    return false
                }
            } catch (EntryPointNotFoundException) {
                return false
            }
            return true
        }

        internal func ValidateMaxSequencesPerBatch(opts EmbeddingOptions) {
            let value = opts.MaxSequencesPerBatch
            if value < 1 || value > EmbeddingOptions.MaxSequencesPerBatchLimit {
                throw ArgumentOutOfRangeException(
                    "options",
                    value,
                    "MaxSequencesPerBatch must be between 1 and ${EmbeddingOptions.MaxSequencesPerBatchLimit}."
                )
            }
        }

        // Groups non-empty rows, in input order, into native evaluations of at most maxSequences rows whose
        // combined length fits tokenBudget. Rows longer than tokenBudget, and every row when maxSequences is 1,
        // form single-row groups. Empty rows are not evaluated and appear in no group.
        internal func PlanSequenceGroups(lengths[]int32, maxSequences int32, tokenBudget int32)[][]int32 {
            let groups = List[[]int32]()
            let current = List[int32]()
            var currentTokens = 0
            let seqLimit = Math.Max(1, maxSequences)
            for i in 0 ... lengths.Length {
                let rowLength = lengths[i]
                if rowLength <= 0 {
                    continue
                }
                if seqLimit == 1 || rowLength > tokenBudget {
                    if current.Count > 0 {
                        groups.Add(current.ToArray())
                        current.Clear()
                        currentTokens = 0
                    }
                    groups.Add([]int32{i})
                    continue
                }
                if current.Count > 0 && (current.Count >= seqLimit || rowLength > tokenBudget - currentTokens) {
                    groups.Add(current.ToArray())
                    current.Clear()
                    currentTokens = 0
                }
                current.Add(i)
                currentTokens = currentTokens + rowLength
            }
            if current.Count > 0 {
                groups.Add(current.ToArray())
            }
            return groups.ToArray()
        }

        // Resolves effective sequence token ceiling and chunking policy independently of encoder/decoder type:
        // non-causal (bidirectional) models MUST be evaluated as a single whole-sequence batch bounded by
        // min(n_ctx, n_batch, n_ubatch), whereas causal decoder models may chunk safely across n_batch.
        internal func ResolveSequenceEvaluationPlan(
            isEncoderOnly bool,
            isCausalAttention bool,
            actualCtx int32,
            actualBatch int32,
            actualUbatch int32
        )(maxSeqTokens int32, allowChunking bool, maxChunk int32) {
            let effectiveBatch = Math.Max(1, Math.Min(actualBatch, actualUbatch))
            let requiresWholeSequence = isEncoderOnly || !isCausalAttention
            if requiresWholeSequence {
                let ceiling = Math.Max(1, Math.Min(actualCtx, effectiveBatch))
                return ceiling, false, ceiling
            }
            return Math.Max(1, actualCtx), true, effectiveBatch
        }

        internal func BuildEmbeddingContextParams(
            baseParams LlamaContextParams,
            contextSize uint32,
            batchSize uint32,
            nativePoolingType int32,
            isEncoderOnly bool,
            placement LlamaPlacement?,
            abortCallback nint,
            abortFlagPtr nint,
            threads int32,
            threadsBatch int32,
            forceFullContextBatch bool = false,
            seqCapacity uint32 = 1U
        ) LlamaContextParams {
            var cParams = baseParams
            cParams.n_ctx = contextSize
            let effectiveBatch = if isEncoderOnly || forceFullContextBatch {
                contextSize
            } else if batchSize > 0U && batchSize <= contextSize {
                batchSize
            } else {
                contextSize
            }
            cParams.n_batch = effectiveBatch
            cParams.n_ubatch = effectiveBatch
            // A multi-sequence context uses one unified KV stream so every packed sequence can use the full
            // context window; sequence ids in the attention mask keep the sequences isolated. llama.cpp reserves
            // one output per sequence and asserts (aborting the process) unless n_seq_max fits the output budget,
            // which defaults to n_batch, so the capacity is capped by the batch size.
            let capacity = Math.Min(seqCapacity, effectiveBatch)
            if capacity > 1U {
                cParams.n_seq_max = capacity
                cParams.kv_unified = uint8(1)
            } else {
                cParams.n_seq_max = 1U
            }
            cParams.n_outputs_max = 0U
            cParams.n_outputs_max_per_seq = 0U
            cParams.pooling_type = nativePoolingType
            cParams.attention_type = if isEncoderOnly {
                LlamaCppInterop.LLAMA_ATTENTION_TYPE_NON_CAUSAL
            } else {
                LlamaCppInterop.LLAMA_ATTENTION_TYPE_UNSPECIFIED
            }
            cParams.embeddings = uint8(1)
            cParams.no_perf = uint8(1)
            cParams.swa_full = uint8(0)
            cParams.abort_callback = abortCallback
            cParams.abort_callback_data = abortFlagPtr
            let (resolvedThreads, resolvedThreadsBatch) = LlamaCppBackend.ResolveSlotThreads(
                baseParams.n_threads,
                baseParams.n_threads_batch,
                threads,
                threadsBatch,
                0,
                1
            )
            cParams.n_threads = resolvedThreads
            cParams.n_threads_batch = resolvedThreadsBatch
            if let p = placement {
                if !p.LlamaChoosesDevices && !p.UsesGpu {
                    cParams.offload_kqv = uint8(0)
                    cParams.op_offload = uint8(0)
                }
            }
            return cParams
        }
    }
}

// Standalone in-process llama.cpp text embedder supporting both dedicated contrastive embedding GGUFs
// (e.g., Qwen3-Embedding-0.6B, EmbeddingGemma-2, encoder-only BERT/Nomic) and causal LLM GGUFs
// through the same IEmbeddingBackend contract as LlamaCppBackend.
public class LlamaEmbedder : IEmbeddingBackend, ITokenCountingBackend, IDisposable {
    private let vocabLock ReaderWriterLockSlim = ReaderWriterLockSlim()
    private let modelPath string
    private let modelName string
    private let placement LlamaPlacement
    private let gpuLayers int32
    private let effectiveThreads int32
    private let effectiveThreadsBatch int32
    private var modelPtr nint = IntPtr.Zero
    private var vocabPtr nint = IntPtr.Zero
    private let runner LlamaEmbeddingRunner
    private var disposed int32 = 0
    private var logRegistration LlamaLogRegistration? = nil

    public convenience init(
        modelOrPath string,
        nGpuLayers int32 = -1,
        nCtx uint32 = 2048U,
        nBatch uint32 = 2048U,
        modelsRoot string? = nil,
        device LlamaDeviceOptions? = nil,
        threads int32 = 0,
        threadsBatch int32 = 0,
        explicitConfiguration bool = false,
        logger ICiderLogger? = nil
    ) {
        init(
            modelOrPath,
            LlamaEmbeddingCapacityOptions(),
            nGpuLayers,
            nCtx,
            nBatch,
            modelsRoot,
            device,
            threads,
            threadsBatch,
            explicitConfiguration,
            logger
        )
    }

    // Separate overload retains the original constructor's binary signature. The options are captured at
    // construction; they do not resize a loaded decision/calibration model or change per-input nCtx.
    public init(
        modelOrPath string,
        capacity LlamaEmbeddingCapacityOptions,
        nGpuLayers int32 = -1,
        nCtx uint32 = 2048U,
        nBatch uint32 = 2048U,
        modelsRoot string? = nil,
        device LlamaDeviceOptions? = nil,
        threads int32 = 0,
        threadsBatch int32 = 0,
        explicitConfiguration bool = false,
        logger ICiderLogger? = nil
    ) {
        ArgumentNullException.ThrowIfNull(capacity)
        let totalTokens = capacity.TotalTokens
        LlamaEmbeddingRunner.ValidateTotalTokens(
            if nCtx > 0U {
                nCtx
            } else {
                2048U
            },
            totalTokens
        )
        if threads < 0 {
            throw ArgumentOutOfRangeException("threads", threads, "threads must be >= 0")
        }
        if threadsBatch < 0 {
            throw ArgumentOutOfRangeException("threadsBatch", threadsBatch, "threadsBatch must be >= 0")
        }

        let isExplicit = explicitConfiguration || (device?.ExplicitConfiguration ?? false)
        let effectiveLogger = logger ?? device?.Logger
        let options = if let dev = device {
            dev.CloneWith(isExplicit, effectiveLogger)
        } else {
            let o = LlamaDeviceOptions.Auto(nGpuLayers)
            o.ExplicitConfiguration = isExplicit
            o.Logger = effectiveLogger
            o
        }

        let validPath = if isExplicit {
            if let mr = modelsRoot && mr.Length > 0 {
                throw ArgumentException(
                    "modelsRoot cannot be specified when ExplicitConfiguration is enabled; pass an absolute GGUF file path directly.",
                    "modelsRoot"
                )
            }
            OllamaBlobResolver.ResolveExplicitGgufPath(modelOrPath)
        } else {
            let resolved = OllamaBlobResolver.TryResolveGgufPath(modelOrPath, modelsRoot)
            guard let foundPath = resolved else {
                throw FileNotFoundException(
                    "Could not resolve GGUF file or Ollama model blob for '$modelOrPath'",
                    modelOrPath
                )
            }
            foundPath
        }

        let scopeReg = if effectiveLogger != nil || isExplicit {
            LlamaLogDispatcher.RegisterScope(effectiveLogger, isExplicit)
        } else {
            nil
        }

        try {
            if !LlamaCppInterop.IsAvailable(isExplicit, options.NativeLibraryPath) {
                throw InvalidOperationException("libllama native library is not available on this machine")
            }
        } catch (Exception) {
            scopeReg?.Dispose()
            rethrow
        }

        modelPath = validPath
        modelName = modelOrPath
        let contextSize = if nCtx > 0U {
            nCtx
        } else {
            2048U
        }
        let requestedBatch = if nBatch > 0U {
            nBatch
        } else {
            contextSize
        }
        let batchSize = if requestedBatch > contextSize {
            contextSize
        } else {
            requestedBatch
        }

        var baseContextParams LlamaContextParams
        try {
            LlamaCppInterop.EnsureBackendInitialized(
                isExplicit,
                options.NativeLibraryPath,
                options.ExtraBackendPaths,
                isExplicit || effectiveLogger != nil
            )
            baseContextParams = LlamaCppInterop.llama_context_default_params()
        } catch (Exception) {
            scopeReg?.Dispose()
            rethrow
        }

        // Open all GGUF file shard(s) before model load, bind native loading to the same identity
        // (/proc/self/fd/<fd> for single-file GGUFs on Linux, FileShare.Read on Windows, plus
        // post-load verification across every shard), and precompute the deterministic SHA-256 digest
        // during initialization so provenance always matches all loaded weights.
        var precomputedHash = ""
        var boundFiles BoundModelFiles? = nil
        try {
            boundFiles = BoundModelFiles.OpenForModelLoad(validPath)
        } catch (Exception) {
            scopeReg?.Dispose()
            rethrow
        }

        let abortControl = SlotAbortControl()
        var loaded LlamaLoadedModel
        try {
            let initialParams = LlamaEmbeddingRunner.BuildEmbeddingContextParams(
                baseContextParams,
                contextSize,
                batchSize,
                LlamaCppInterop.LLAMA_POOLING_TYPE_UNSPECIFIED,
                false,
                nil,
                LlamaCppBackend.AbortCallbackPtr,
                abortControl.AbortFlagPtr,
                threads,
                threadsBatch
            )
            loaded = LlamaLoadedModel.Load(boundFiles.NativeLoadPath, options, initialParams)
        } catch (Exception) {
            boundFiles.Dispose()
            abortControl.FreeNative()
            scopeReg?.Dispose()
            rethrow
        }

        modelPtr = loaded.Model
        placement = loaded.Placement
        effectiveThreads = placement.Threads
        effectiveThreadsBatch = placement.ThreadsBatch
        gpuLayers = if placement.UsesGpu {
            options.GpuLayers
        } else {
            0
        }

        var initialCtx = loaded.Context
        try {
            boundFiles.VerifyAllAfterLoad()
            precomputedHash = boundFiles.ComputeCombinedHashAndDispose(CancellationToken.None)
            boundFiles = nil
            vocabPtr = LlamaCppInterop.llama_model_get_vocab(loaded.Model)
            let isEncOnly = LlamaCppInterop.llama_model_has_encoder(loaded.Model) != uint8(0) &&
                LlamaCppInterop.llama_model_has_decoder(loaded.Model) == uint8(0)
            if isEncOnly && initialCtx != IntPtr.Zero {
                // Encoder-only models need non-causal attention and n_ubatch == n_ctx; recreate with exact params.
                let oldCtx = initialCtx
                initialCtx = IntPtr.Zero
                try {
                    LlamaCppInterop.llama_set_abort_callback(oldCtx, IntPtr.Zero, IntPtr.Zero)
                } catch (EntryPointNotFoundException) { }
                LlamaCppInterop.llama_free(oldCtx)
            }
            let ctxForRunner = initialCtx
            initialCtx = IntPtr.Zero
            runner = LlamaEmbeddingRunner(
                loaded.Model,
                BoundFileHasher.FromPrecomputed(precomputedHash, "LlamaEmbedder"),
                modelOrPath,
                placement,
                contextSize,
                batchSize,
                effectiveThreads,
                effectiveThreadsBatch,
                LlamaCppBackend.AbortCallbackPtr,
                abortControl,
                "LlamaEmbedder",
                () -> Volatile.Read(in disposed) != 0,
                (text, addSpecial, parseSpecial) -> Tokenize(text, addSpecial, parseSpecial),
                ctxForRunner,
                totalTokens
            )
            logRegistration = scopeReg
        } catch (Exception) {
            boundFiles?.Dispose()
            if initialCtx != IntPtr.Zero {
                try {
                    LlamaCppInterop.llama_set_abort_callback(initialCtx, IntPtr.Zero, IntPtr.Zero)
                } catch (EntryPointNotFoundException) { }
                LlamaCppInterop.llama_free(initialCtx)
            }
            if modelPtr != IntPtr.Zero {
                LlamaCppInterop.llama_model_free(modelPtr)
                modelPtr = IntPtr.Zero
            }
            vocabPtr = IntPtr.Zero
            abortControl.FreeNative()
            scopeReg?.Dispose()
            rethrow
        }
    }

    shared {
        public func IsAvailable() bool -> LlamaCppInterop.IsAvailable()

        public func TryCreate(
            modelOrPath string,
            nGpuLayers int32 = -1,
            nCtx uint32 = 2048U,
            nBatch uint32 = 2048U,
            modelsRoot string? = nil,
            device LlamaDeviceOptions? = nil,
            threads int32 = 0,
            threadsBatch int32 = 0,
            explicitConfiguration bool = false,
            logger ICiderLogger? = nil
        ) LlamaEmbedder? {
            if threads < 0 || threadsBatch < 0 {
                return nil
            }
            let isExplicit = explicitConfiguration || (device?.ExplicitConfiguration ?? false)
            if isExplicit {
                if let mr = modelsRoot && mr.Length > 0 {
                    return nil
                }
                if OllamaBlobResolver.TryResolveExplicitGgufPath(modelOrPath) == nil {
                    return nil
                }
            } else {
                if OllamaBlobResolver.TryResolveGgufPath(modelOrPath, modelsRoot) == nil {
                    return nil
                }
            }
            try {
                return LlamaEmbedder(
                    modelOrPath,
                    nGpuLayers,
                    nCtx,
                    nBatch,
                    modelsRoot,
                    device,
                    threads,
                    threadsBatch,
                    explicitConfiguration,
                    logger
                )
            } catch (Exception) {
                return nil
            }
        }
    }

    public prop ModelPath string -> modelPath
    public prop ModelName string -> modelName
    public prop ModelHash string -> runner.ModelHash
    public prop Dimensions int32 -> runner.Dimensions
    public prop ContextWindowTokens int32 -> runner.ContextWindowTokens
    public prop Capacity EmbeddingCapacity -> runner.Capacity
    public prop IsEncoderOnly bool -> runner.IsEncoderOnly
    public prop Placement LlamaPlacement -> placement
    public prop NGpuLayers int32 -> gpuLayers
    public prop Threads int32 -> effectiveThreads
    public prop ThreadsBatch int32 -> effectiveThreadsBatch

    // True when this model can evaluate several inputs together (EmbeddingOptions.MaxSequencesPerBatch > 1).
    // Recurrent and hybrid models, and backends that cannot create a multi-sequence context, report false and
    // evaluate one input per native call. Encoder-decoder models also report false, but embedding them is not
    // supported at all (Embed throws NotSupportedException).
    public prop SupportsMultiSequenceEvaluation bool -> runner.SupportsMultiSequence

    internal prop NativeAbortCount int32 -> runner.NativeAbortCount
    internal prop ContextSequenceCapacity int32 -> runner.ContextSequenceCapacity

    internal func SetSimulatePackedRejection(value bool) {
        runner.SetSimulatePackedRejection(value)
    }

    internal func SetSimulateExpandedAllocationFailure(value bool) {
        runner.SetSimulateExpandedAllocationFailure(value)
    }

    internal func SetAbortCallbackPollObserver(observer(() -> void)?) {
        LlamaCppBackend.SetPollObserverForFlagPtr(runner.AbortFlagPtr, observer)
    }

    public func DescribeDiagnostics() string ->
    "${placement.Describe()} (embeddings, dims: $Dimensions, per-input: $ContextWindowTokens, capacity: $Capacity)"

    public func Tokenize(text string, addSpecial bool = true, parseSpecial bool = false)[]int32 {
        vocabLock.EnterReadLock()
        try {
            EnsureNotDisposed()
            return LlamaVocabulary(vocabPtr).Tokenize(text, addSpecial, parseSpecial)
        } finally {
            vocabLock.ExitReadLock()
        }
    }

    public func CountTokens(text string, addSpecial bool = true, parseSpecial bool = false) int32 {
        vocabLock.EnterReadLock()
        try {
            EnsureNotDisposed()
            return LlamaVocabulary(vocabPtr).CountTokens(text, addSpecial, parseSpecial)
        } finally {
            vocabLock.ExitReadLock()
        }
    }

    public func Embed(
        texts[]string,
        options EmbeddingOptions? = nil,
        cancellationToken CancellationToken = default(CancellationToken)
    ) EmbeddingBatchResult {
        EnsureNotDisposed()
        return runner.Embed(texts, options, cancellationToken)
    }

    public async func EmbedAsync(
        texts[]string,
        options EmbeddingOptions? = nil,
        cancellationToken CancellationToken = default(CancellationToken)
    ) EmbeddingBatchResult {
        EnsureNotDisposed()
        return await runner.EmbedAsync(texts, options, cancellationToken).ConfigureAwait(false)
    }

    private func EnsureNotDisposed() {
        if Volatile.Read(in disposed) != 0 || modelPtr == IntPtr.Zero {
            throw ObjectDisposedException("LlamaEmbedder")
        }
    }

    public func (IDisposable) Dispose() {
        Dispose()
    }

    public func Dispose() {
        if Interlocked.Exchange(ref disposed, 1) != 0 {
            return
        }
        runner.SignalAbort()
        runner.CancelHasher()
        runner.DrainAndFreeContext()
        runner.DisposeHasher()
        var regToDispose LlamaLogRegistration? = nil
        vocabLock.EnterWriteLock()
        try {
            if modelPtr != IntPtr.Zero {
                LlamaCppInterop.llama_model_free(modelPtr)
                modelPtr = IntPtr.Zero
            }
            vocabPtr = IntPtr.Zero
            LlamaCppBackend.SetPollObserverForFlagPtr(runner.AbortFlagPtr, nil)
            runner.FreeAbortControl()
            regToDispose = logRegistration
            logRegistration = nil
        } finally {
            vocabLock.ExitWriteLock()
        }
        regToDispose?.Dispose()
    }
}
