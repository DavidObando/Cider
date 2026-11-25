package Cider.Native

import Cider
import System
import System.IO
import System.Runtime.InteropServices
import System.Security.Cryptography
import System.Threading
import System.Threading.Tasks

// Snapshot of a bound GGUF file handle captured immediately before native model loading so any
// mid-load replacement or modification of the pathname is detected and rejected cleanly.
internal data class BoundFileSnapshot(Length int64, LastWriteUtcTicks int64, HeadTailFingerprint string)

// Cancellation-aware SHA-256 hasher bound to the exact GGUF file handle opened at model-load time.
// Holding the read-only FileStream (with FileShare.Read | FileShare.Delete) until hashing completes
// ensures replacing or unlinking the pathname after model load never alters or empties the provenance
// digest, and streaming through IncrementalHash lets request timeouts, caller cancellation, and
// Dispose() interrupt multi-GB hashing immediately without blocking the embedding context semaphore.
internal class BoundFileHasher : IDisposable {
    private let hashSemaphore SemaphoreSlim = SemaphoreSlim(1, 1)
    private let disposeCts CancellationTokenSource = CancellationTokenSource()
    private let ownerTypeName string
    private var boundStream Stream?
    private var cachedHash string? = nil
    private var disposed int32 = 0
    internal var OnChunkRead(() -> void)? = nil

    public init(stream Stream?, ownerTypeName string) {
        boundStream = stream
        this.ownerTypeName = ownerTypeName
    }

    private init(precomputedHash string, ownerTypeName string) {
        boundStream = nil
        cachedHash = precomputedHash
        this.ownerTypeName = ownerTypeName
    }

    public prop IsCached bool -> Volatile.Read(in cachedHash) != nil
    public prop HasOpenStream bool -> Volatile.Read(in boundStream) != nil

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
            guard let stream = boundStream else {
                throw InvalidOperationException("Bound GGUF file stream is unavailable for provenance hashing.")
            }
            let digest = BoundFileHasher.ComputeSha256HexFromStream(stream, linkedCts.Token, OnChunkRead)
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
                guard let stream = boundStream else {
                    throw InvalidOperationException("Bound GGUF file stream is unavailable for provenance hashing.")
                }
                let digest = await BoundFileHasher.ComputeSha256HexFromStreamAsync(stream, linkedCts.Token, OnChunkRead)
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
        if let s = boundStream {
            boundStream = nil
            try {
                s.Dispose()
            } catch (Exception) { }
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

        // Returns true when filePath uses llama.cpp's split-GGUF shard naming convention
        // (`<prefix>-<index>-of-<count>.gguf`, e.g. `model-00001-of-00003.gguf`), where llama.cpp
        // derives sibling shard paths from the filename string.
        public func IsSplitGgufPath(filePath string) bool {
            if string.IsNullOrWhiteSpace(filePath) {
                return false
            }
            let fileName = Path.GetFileName(filePath)
            if !fileName.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) {
                return false
            }
            let stem = fileName[.. (fileName.Length - 5)]
            let ofIdx = stem.LastIndexOf("-of-", StringComparison.OrdinalIgnoreCase)
            if ofIdx <= 1 {
                return false
            }
            let totalPart = stem[(ofIdx + 4) ..]
            if !IsAsciiDigits(totalPart) {
                return false
            }
            let prefix = stem[.. ofIdx]
            let dashIdx = prefix.LastIndexOf('-')
            if dashIdx < 0 || dashIdx >= prefix.Length - 1 {
                return false
            }
            let indexPart = prefix[(dashIdx + 1) ..]
            return IsAsciiDigits(indexPart)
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
        ) string {
            if stream.CanSeek {
                stream.Seek(0L, SeekOrigin.Begin)
            }
            using let hasher = IncrementalHash.CreateHash(HashAlgorithmName.SHA256)
            let buffer = [HashChunkBytes]uint8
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
            cancellationToken.ThrowIfCancellationRequested()
            return EmbeddingMath.ToLowerHex(hasher.GetHashAndReset())
        }

        public async func ComputeSha256HexFromStreamAsync(
            stream Stream,
            cancellationToken CancellationToken = default(CancellationToken),
            onChunkRead(() -> void)? = nil
        ) string {
            if stream.CanSeek {
                stream.Seek(0L, SeekOrigin.Begin)
            }
            using let hasher = IncrementalHash.CreateHash(HashAlgorithmName.SHA256)
            let buffer = [HashChunkBytes]uint8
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
        initialCtxPtr nint = default(nint)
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
    public prop ContextWindowTokens int32 -> actualCtx
    public prop AbortFlagPtr nint -> abortControl.AbortFlagPtr
    public prop NativeAbortCount int32 -> Volatile.Read(in nativeAbortCount)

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
        // Resolve the bound GGUF SHA-256 digest BEFORE acquiring embedSemaphore so multi-GB
        // hashing honors cancellationToken/timeouts and never blocks disposal or sibling calls.
        let modelHash = fileHasher.GetOrComputeHash(cancellationToken)
        if texts.Length == 0 {
            let resolved = ResolvePoolingWithoutContext(opts.Pooling)
            let emptyRes = EmbeddingBatchResult()
            emptyRes.Embeddings = [][]float32{}
            emptyRes.Dimensions = dimensions
            emptyRes.PromptTokens = 0
            emptyRes.Provenance = EmbeddingProvenance(modelId, modelHash, resolved, opts.Normalize, dimensions)
            return emptyRes
        }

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
        let modelHash = await fileHasher.GetOrComputeHashAsync(cancellationToken).ConfigureAwait(false)
        if texts.Length == 0 {
            let resolved = ResolvePoolingWithoutContext(opts.Pooling)
            let emptyRes = EmbeddingBatchResult()
            emptyRes.Embeddings = [][]float32{}
            emptyRes.Dimensions = dimensions
            emptyRes.PromptTokens = 0
            emptyRes.Provenance = EmbeddingProvenance(modelId, modelHash, resolved, opts.Normalize, dimensions)
            return emptyRes
        }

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

    private func ResolvePoolingWithoutContext(requested EmbeddingPooling) EmbeddingPooling {
        if requested != EmbeddingPooling.Auto {
            return requested
        }
        if let cached = detectedAutoPooling {
            return cached
        }
        return EmbeddingPooling.Mean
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
            (actualBatch < actualCtx || actualUbatch < actualCtx) &&
            requestedBatchSize < requestedContextSize {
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

        if embedCtxPtr != IntPtr.Zero {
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
        var cParams = LlamaEmbeddingRunner.BuildEmbeddingContextParams(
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
            isNonCausalAttention
        )
        let ctx = LlamaCppInterop.llama_init_from_model(modelPtr, cParams)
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

        let resolvedPooling = EnsureContextForPooling(opts.Pooling)
        let ctxPtr = embedCtxPtr
        let memPtr = embedMemPtr
        let (maxSeqTokens, allowChunking, maxChunk) = LlamaEmbeddingRunner.ResolveSequenceEvaluationPlan(
            isEncoderOnly,
            !isNonCausalAttention,
            actualCtx,
            actualBatch,
            actualUbatch
        )

        let count = tokenized.Length
        let effectiveTokens = [count][]int32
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
        }

        let (_, reg) = abortControl.BeginRequest(
            cancellationToken,
            () -> Volatile.Read(in runnerDisposed) != 0 || isDisposing()
        )
        var needsCleanup = false
        try {
            let embeddings = [count][]float32
            let chunkScratch = [dimensions]float32
            var totalPromptTokens = 0

            for i in 0 ... count {
                cancellationToken.ThrowIfCancellationRequested()
                let toks = effectiveTokens[i]
                totalPromptTokens = totalPromptTokens + toks.Length

                if toks.Length == 0 {
                    embeddings[i] = [dimensions]float32
                    continue
                }

                needsCleanup = true
                if memPtr != IntPtr.Zero {
                    LlamaCppInterop.llama_memory_clear(memPtr, true)
                }

                let vec = if !allowChunking || toks.Length <= maxChunk {
                    EvaluateSingleBatch(ctxPtr, toks, cancellationToken)
                } else {
                    EvaluateChunkedDecoder(ctxPtr, toks, maxChunk, resolvedPooling, chunkScratch, cancellationToken)
                }

                if opts.Normalize {
                    EmbeddingMath.L2NormalizeInPlace(vec)
                }
                embeddings[i] = vec
            }

            if memPtr != IntPtr.Zero {
                LlamaCppInterop.llama_memory_clear(memPtr, true)
            }
            needsCleanup = false

            let res = EmbeddingBatchResult()
            res.Embeddings = embeddings
            res.Dimensions = dimensions
            res.PromptTokens = totalPromptTokens
            res.Provenance = EmbeddingProvenance(modelId, modelHash, resolvedPooling, opts.Normalize, dimensions)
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
                if offset == 0 {
                    CopyPooledEmbedding(ctxPtr, result)
                    return result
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
            forceFullContextBatch bool = false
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
            cParams.n_seq_max = 1U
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

    public init(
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

        // Open the exact GGUF file before model load, bind native loading to the same inode/identity
        // (/proc/self/fd/<fd> on Linux, FileShare.Read on Windows, plus post-load identity check), and
        // precompute its SHA-256 digest during initialization so provenance always matches loaded weights.
        var precomputedHash = ""
        var boundStream FileStream? = nil
        var preSnapshot BoundFileSnapshot = BoundFileSnapshot(0L, 0L, "")
        var nativeLoadPath = validPath
        var loadedViaFd = false
        try {
            let opened = BoundFileHasher.OpenForModelLoad(validPath)
            boundStream = opened
            preSnapshot = BoundFileHasher.CaptureSnapshot(opened, validPath)
            let (resolvedLoadPath, viaFd) = BoundFileHasher.ResolveNativeLoadPath(opened, validPath)
            nativeLoadPath = resolvedLoadPath
            loadedViaFd = viaFd
        } catch (Exception) {
            boundStream?.Dispose()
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
            loaded = LlamaLoadedModel.Load(nativeLoadPath, options, initialParams)
        } catch (Exception) {
            boundStream?.Dispose()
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
            if !loadedViaFd {
                BoundFileHasher.VerifyPathMatchesBoundStream(boundStream, validPath, preSnapshot)
            }
            precomputedHash = BoundFileHasher.ComputeSha256HexFromStream(boundStream, CancellationToken.None)
            boundStream.Dispose()
            boundStream = nil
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
                ctxForRunner
            )
            logRegistration = scopeReg
        } catch (Exception) {
            boundStream?.Dispose()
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
    public prop IsEncoderOnly bool -> runner.IsEncoderOnly
    public prop Placement LlamaPlacement -> placement
    public prop NGpuLayers int32 -> gpuLayers
    public prop Threads int32 -> effectiveThreads
    public prop ThreadsBatch int32 -> effectiveThreadsBatch

    internal prop NativeAbortCount int32 -> runner.NativeAbortCount

    internal func SetAbortCallbackPollObserver(observer(() -> void)?) {
        LlamaCppBackend.SetPollObserverForFlagPtr(runner.AbortFlagPtr, observer)
    }

    public func DescribeDiagnostics() string ->
    "${placement.Describe()} (embeddings, dims: $Dimensions, n_ctx: $ContextWindowTokens)"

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
