package Cider.Native

import Cider
import System
import System.Collections.Concurrent
import System.Collections.Generic
import System.IO
import System.Runtime.InteropServices
import System.Text
import System.Threading
import System.Threading.Tasks

// In-process libllama (CPU, Metal, Vulkan or CUDA) execution backend that loads GGUF weights once,
// maintains a configurable pool of independent single-sequence llama_context slots (n_seq_max=1),
// evaluates the shared state prefix once per slot on seq_id=0, reuses/branches prefix KV or
// recurrent state across question branches, and reads exact vocabulary logits via float*.
public class LlamaCppBackend : ILogitBackend,
ITokenCountingBackend,
IPromptLayoutProvider,
ILabelTokenValidatingBackend,
IEmbeddingBackend,
IModelIdentityProvider,
IDisposable {
    private let contextPool ContextSlotPool[LlamaContextSlot]
    private let embeddingRunner LlamaEmbeddingRunner
    private let vocabLock ReaderWriterLockSlim = ReaderWriterLockSlim()
    private let prefixStateCacheLock object = Object()
    private let modelPath string
    private let modelFileSizeBytes int64
    private let modelName string
    private let gpuLayers int32
    private let placement LlamaPlacement
    private let contextSize uint32
    private let batchSize uint32
    private let effectiveThreads int32
    private let effectiveThreadsBatch int32
    private var actualContextSize int32 = 0
    private var modelPtr nint = IntPtr.Zero
    private var vocabPtr nint = IntPtr.Zero
    private var nVocab int32 = 0
    private var isHybridOrRecurrent bool = false
    private var architecture string = ""
    private var chatTemplate string? = nil
    private var detectedPromptLayout PromptLayout? = nil
    private var bosTokenId int32 = -1
    private var vocabAddsBos bool = false
    private var bosTokenText string = ""
    private let labelTokenCache ConcurrentDictionary[string, int32] = ConcurrentDictionary[string, int32]()
    private let boundaryLabelTokenCache ConcurrentDictionary[string, int32] = ConcurrentDictionary[string, int32]()
    private let prefixStateCache PrefixStateCache = PrefixStateCache(8, 256L * 1024L * 1024L)
    private var enableCrossRequestPrefixCache int32 = 1
    private var lastPrefixTokensEvaluated int32 = 0
    private var lastPrefixTokensReused int32 = 0
    private var disposeEntered int32 = 0
    private var disposed bool = false
    private var logRegistration LlamaLogRegistration? = nil
    private var nativeDecodeAbortCount int32 = 0
    private var lastNativeDecodeStatus int32 = 0
    private var globalPollObserver(() -> void)? = nil
    // Optional internal hook invoked right before each branch suffix decode (branchIndex, branchCount).
    internal var OnBranchDecodeStarting((int32, int32) -> void)? = nil
    // Optional internal hook invoked right before each branch suffix decode with slot index (slotIndex, branchIndex, branchCount).
    internal var OnSlotBranchDecodeStarting((int32, int32, int32) -> void)? = nil
    // Optional internal hook invoked immediately after a context slot is checked out for a request (slotIndex).
    internal var OnSlotCheckedOut((int32) -> void)? = nil

    internal prop NativeDecodeAbortCount int32 -> Volatile.Read(in nativeDecodeAbortCount)
    internal prop LastNativeDecodeStatus int32 -> Volatile.Read(in lastNativeDecodeStatus)
    internal prop PeakActiveContexts int32 -> contextPool.PeakActiveCount

    // Optional internal observer invoked when native llama.cpp polls abort_callback during llama_decode.
    internal prop OnNativeAbortCallbackPoll(() -> void)? {
        get -> globalPollObserver
        set {
            globalPollObserver = value
            for slot in contextPool.AllSlots {
                SetSlotNativeAbortCallbackPoll(slot.SlotIndex, value)
            }
        }
    }

    // Registers or clears a native abort_callback poll observer for a specific context slot.
    internal func SetSlotNativeAbortCallbackPoll(slotIndex int32, observer(() -> void)?) {
        let slot = contextPool.GetSlot(slotIndex)
        LlamaCppBackend.SetPollObserverForFlagPtr(slot.AbortControl.AbortFlagPtr, observer)
    }

    // Registers or clears a native abort_callback poll observer for the dedicated embedding context.
    internal func SetEmbeddingAbortCallbackPoll(observer(() -> void)?) {
        LlamaCppBackend.SetPollObserverForFlagPtr(embeddingRunner.AbortFlagPtr, observer)
    }

    internal prop EmbeddingNativeAbortCount int32 -> embeddingRunner.NativeAbortCount
    internal prop HasEmbeddingContextAllocated bool -> embeddingRunner.HasContextAllocated

    // Returns the resident prefix token count currently tracked on a specific context slot.
    internal func GetSlotResidentTokenCount(slotIndex int32) int32 ->
    contextPool.GetSlot(slotIndex).PrefixTracker.ResidentCount

    // Returns the native llama_n_threads and llama_n_threads_batch reported by a specific context slot.
    internal func GetSlotNativeThreads(slotIndex int32)(threads int32, threadsBatch int32) {
        EnsureNotDisposed()
        let slot = contextPool.GetSlot(slotIndex)
        return LlamaCppInterop.ReadContextThreadCounts(slot.CtxPtr, effectiveThreads, effectiveThreadsBatch)
    }

    public init(
        modelOrPath string,
        nGpuLayers int32 = -1,
        nCtx uint32 = 8192U,
        nBatch uint32 = 2048U,
        modelsRoot string? = nil,
        device LlamaDeviceOptions? = nil,
        enableCrossRequestPrefixCache bool = true,
        maxConcurrency int32 = 1,
        threads int32 = 0,
        threadsBatch int32 = 0,
        explicitConfiguration bool = false,
        logger ICiderLogger? = nil
    ) {
        if maxConcurrency < 1 {
            throw ArgumentOutOfRangeException("maxConcurrency", maxConcurrency, "maxConcurrency must be at least 1")
        }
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
        this.enableCrossRequestPrefixCache = if enableCrossRequestPrefixCache {
            1
        } else {
            0
        }
        contextSize = if nCtx > 0U {
            nCtx
        } else {
            8192U
        }
        let requestedBatch = if nBatch > 0U {
            nBatch
        } else {
            2048U
        }
        batchSize = if requestedBatch > contextSize {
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

        let abortControls = [maxConcurrency]SlotAbortControl
        let contextParamsPerSlot = [maxConcurrency]LlamaContextParams
        var allocatedAbortControls = 0
        try {
            for s in 0 ... maxConcurrency {
                let ctrl = SlotAbortControl()
                abortControls[s] = ctrl
                allocatedAbortControls = allocatedAbortControls + 1
                contextParamsPerSlot[s] = LlamaCppBackend.BuildContextParams(
                    baseContextParams,
                    contextSize,
                    batchSize,
                    LlamaCppBackend.abortCallbackPtr,
                    ctrl.AbortFlagPtr,
                    maxConcurrency,
                    0,
                    threads,
                    threadsBatch
                )
            }
        } catch (Exception) {
            for s in 0 ... allocatedAbortControls {
                abortControls[s].FreeNative()
            }
            scopeReg?.Dispose()
            rethrow
        }

        // Retain read-only handles to every GGUF file shard opened for model loading and bind native
        // loading to the same identity (/proc/self/fd/<fd> for single-file GGUFs on Linux,
        // FileShare.Read on Windows, plus post-load verification across all shards) so ModelHash
        // always describes the exact loaded weights across every shard.
        var boundFiles BoundModelFiles? = nil
        try {
            boundFiles = BoundModelFiles.OpenForModelLoad(validPath)
        } catch (Exception) {
            for s in 0 ... maxConcurrency {
                abortControls[s].FreeNative()
            }
            scopeReg?.Dispose()
            rethrow
        }

        var loaded LlamaLoadedModel
        try {
            loaded = LlamaLoadedModel.LoadPool(boundFiles.NativeLoadPath, options, contextParamsPerSlot)
        } catch (Exception) {
            boundFiles.Dispose()
            for s in 0 ... maxConcurrency {
                abortControls[s].FreeNative()
            }
            scopeReg?.Dispose()
            rethrow
        }

        let loadedModel = loaded.Model
        let createdContexts = loaded.Contexts
        modelPtr = loadedModel
        placement = loaded.Placement
        effectiveThreads = placement.Threads
        effectiveThreadsBatch = placement.ThreadsBatch
        gpuLayers = if placement.UsesGpu {
            options.GpuLayers
        } else {
            0
        }

        try {
            boundFiles.VerifyAllAfterLoad()
            var bytes = 0L
            for shard in boundFiles.Snapshots {
                bytes += shard.Length
            }
            modelFileSizeBytes = bytes
            vocabPtr = LlamaCppInterop.llama_model_get_vocab(loadedModel)
            nVocab = LlamaCppInterop.llama_vocab_n_tokens(vocabPtr)
            isHybridOrRecurrent = LlamaCppInterop.llama_model_is_hybrid(loadedModel) != uint8(0) ||
                LlamaCppInterop.llama_model_is_recurrent(loadedModel) != uint8(0)

            architecture = LlamaCppInterop.ReadModelMetaString(loadedModel, "general.architecture") ?? ""
            chatTemplate = LlamaCppInterop.ReadModelChatTemplate(loadedModel)
            bosTokenId = LlamaCppInterop.llama_vocab_bos(vocabPtr)
            try {
                vocabAddsBos = LlamaCppInterop.llama_vocab_get_add_bos(vocabPtr) != uint8(0)
            } catch (EntryPointNotFoundException) {
                vocabAddsBos = bosTokenId >= 0
            }
            if bosTokenId >= 0 {
                try {
                    let bosBytes = LlamaVocabulary(vocabPtr).TokenToPiece(bosTokenId, true)
                    if bosBytes.Length > 0 {
                        bosTokenText = Encoding.UTF8.GetString(bosBytes)
                    }
                } catch (Exception) { }
            }
            detectedPromptLayout = DetectPromptLayoutFromLoadedModel(chatTemplate, architecture)

            var minResolvedCtx uint32 = 0U
            let slots = [maxConcurrency]LlamaContextSlot
            for s in 0 ... maxConcurrency {
                let ctx = createdContexts[s]
                let mem = LlamaCppInterop.llama_get_memory(ctx)
                let nativeCtx = LlamaCppInterop.llama_n_ctx(ctx)
                let resolvedCtx = if nativeCtx > 0U {
                    nativeCtx
                } else {
                    contextSize
                }
                if minResolvedCtx == 0U || resolvedCtx < minResolvedCtx {
                    minResolvedCtx = resolvedCtx
                }
                slots[s] = LlamaContextSlot(s, ctx, mem, abortControls[s], nVocab)
            }
            actualContextSize = int32(Math.Min(minResolvedCtx, uint32(Int32.MaxValue)))
            contextPool = ContextSlotPool[LlamaContextSlot](slots)
            let embedAbortControl = SlotAbortControl()
            let modelFileHasher = boundFiles.DetachIntoHasher("LlamaCppBackend")
            boundFiles = nil
            try {
                embeddingRunner = LlamaEmbeddingRunner(
                    loadedModel,
                    modelFileHasher,
                    modelOrPath,
                    placement,
                    contextSize,
                    batchSize,
                    effectiveThreads,
                    effectiveThreadsBatch,
                    LlamaCppBackend.abortCallbackPtr,
                    embedAbortControl,
                    "LlamaCppBackend",
                    () -> Volatile.Read(in disposeEntered) != 0 || disposed || contextPool.IsDisposing,
                    (text, addSpecial, parseSpecial) -> Tokenize(text, addSpecial, parseSpecial)
                )
            } catch (Exception) {
                modelFileHasher.Dispose()
                embedAbortControl.FreeNative()
                rethrow
            }
            logRegistration = scopeReg
        } catch (Exception) {
            boundFiles?.Dispose()
            for s in 0 ... createdContexts.Length {
                let ctx = createdContexts[s]
                if ctx != IntPtr.Zero {
                    try {
                        LlamaCppInterop.llama_set_abort_callback(ctx, IntPtr.Zero, IntPtr.Zero)
                    } catch (EntryPointNotFoundException) { }
                    LlamaCppInterop.llama_free(ctx)
                }
            }
            if loadedModel != IntPtr.Zero {
                LlamaCppInterop.llama_model_free(loadedModel)
            }
            modelPtr = IntPtr.Zero
            vocabPtr = IntPtr.Zero
            for s in 0 ... maxConcurrency {
                abortControls[s].FreeNative()
            }
            scopeReg?.Dispose()
            rethrow
        }
    }

    shared {
        // Process-lifetime callback delegate + native function pointer so the delegate is never GC'd
        // while any native llama_context or ggml backend holds a pointer to it.
        private var abortCallbackDelegate LlamaAbortCallback? = nil
        private var abortCallbackPtr nint = IntPtr.Zero
        private let pollObservers ConcurrentDictionary[nint, () -> void] = ConcurrentDictionary[nint, () -> void]()
        private var hasNativePollObserver int32 = 0

        init {
            let cb LlamaAbortCallback = (userData nint) -> LlamaCppBackend.AbortCallbackHandler(userData)
            abortCallbackDelegate = cb
            abortCallbackPtr = Marshal.GetFunctionPointerForDelegate(cb)
        }

        internal prop AbortCallbackPtr nint -> abortCallbackPtr

        internal func SetPollObserverForFlagPtr(flagPtr nint, observer(() -> void)?) {
            if flagPtr == IntPtr.Zero {
                return
            }
            if let cb = observer {
                pollObservers[flagPtr] = cb
                Volatile.Write(ref hasNativePollObserver, 1)
            } else {
                pollObservers.TryRemove(flagPtr, out let _)
                if pollObservers.IsEmpty {
                    Volatile.Write(ref hasNativePollObserver, 0)
                }
            }
        }

        private func AbortCallbackHandler(userData nint) uint8 {
            if userData == IntPtr.Zero {
                return uint8(0)
            }
            Interlocked.MemoryBarrier()
            if Volatile.Read(in hasNativePollObserver) != 0 {
                if pollObservers.TryGetValue(userData, out let observer) {
                    try {
                        observer()
                    } catch (Exception) {
                        // Never allow managed exceptions to cross the C ABI boundary.

                    }
                    Interlocked.MemoryBarrier()
                }
            }
            return if Marshal.ReadInt32(userData) != 0 || SlotAbortControl.DeadlineExpired(userData) {
                uint8(1)
            } else {
                uint8(0)
            }
        }

        // Resolves the best PromptLayout for a loaded model using strict priority:
        //   1. Known built-in family matched from tokenizer.chat_template,
        //   2. Native chat-template probe (e.g. llama_chat_apply_template) for custom/Vicuna/unknown templates,
        //   3. Architecture fallback (general.architecture) only when neither template check identifies a layout.
        internal func ResolvePromptLayoutFromModel(
            tmpl string?,
            arch string,
            applyTemplate(string, string, string) -> string?
        ) PromptLayout? {
            if let matchedTemplate = PromptLayoutRegistry.DetectFromChatTemplate(tmpl) {
                return matchedTemplate
            }
            if let rawTmpl = tmpl && !string.IsNullOrWhiteSpace(rawTmpl) {
                let sysSentinel = "__CIDER_LAYOUT_SYS_PROBE__"
                let usrSentinel = "__CIDER_LAYOUT_USR_PROBE__"
                if let rendered = applyTemplate(rawTmpl, sysSentinel, usrSentinel) {
                    let layoutName = if arch.Length > 0 {
                        "gguf-$arch"
                    } else {
                        "gguf-template"
                    }
                    if let derived = PromptLayout.FromTemplateSample(layoutName, rendered, sysSentinel, usrSentinel) {
                        return derived
                    }
                }
            }
            return PromptLayoutRegistry.DetectFromArchitecture(arch)
        }

        public func IsAvailable() bool -> LlamaCppInterop.IsAvailable()

        // Computes per-context CPU thread count when maxConcurrency > 1 so concurrent contexts
        // share host cores cleanly without thread oversubscription, while keeping maxConcurrency == 1
        // on llama.cpp's default thread count.
        internal func ComputeDefaultSlotThreads(baseThreads int32, processorCount int32, maxConcurrency int32) int32 {
            let cores = Math.Max(1, processorCount)
            let slots = Math.Max(1, maxConcurrency)
            let resolvedBase = if baseThreads > 0 {
                baseThreads
            } else {
                cores
            }
            if slots <= 1 {
                return resolvedBase
            }
            let fairShare = Math.Max(1, cores / slots)
            return Math.Min(resolvedBase, fairShare)
        }

        // Resolves (n_threads, n_threads_batch) for a context slot:
        //   (0, 0)       -> default llama.cpp counts (fairly divided across pool slots when maxConcurrency > 1)
        //   (T > 0, 0)   -> (T, T)
        //   (0, B > 0)   -> (default n_threads respecting pool budget, B)
        //   (T > 0, B>0) -> (T, B)
        internal func ResolveSlotThreads(
            baseThreads int32,
            baseThreadsBatch int32,
            requestedThreads int32,
            requestedThreadsBatch int32,
            processorCount int32,
            maxConcurrency int32
        )(threads int32, threadsBatch int32) {
            if requestedThreads < 0 {
                throw ArgumentOutOfRangeException("threads", requestedThreads, "threads must be >= 0")
            }
            if requestedThreadsBatch < 0 {
                throw ArgumentOutOfRangeException("threadsBatch", requestedThreadsBatch, "threadsBatch must be >= 0")
            }
            let cores = if processorCount > 0 {
                processorCount
            } else {
                Environment.ProcessorCount
            }
            let defaultThreads = if maxConcurrency > 1 {
                LlamaCppBackend.ComputeDefaultSlotThreads(baseThreads, cores, maxConcurrency)
            } else {
                baseThreads
            }
            let defaultThreadsBatch = if maxConcurrency > 1 {
                LlamaCppBackend.ComputeDefaultSlotThreads(baseThreadsBatch, cores, maxConcurrency)
            } else {
                baseThreadsBatch
            }

            if requestedThreads > 0 && requestedThreadsBatch > 0 {
                return requestedThreads, requestedThreadsBatch
            }
            if requestedThreads > 0 {
                return requestedThreads, requestedThreads
            }
            if requestedThreadsBatch > 0 {
                return defaultThreads, requestedThreadsBatch
            }
            return defaultThreads, defaultThreadsBatch
        }

        // Configures llama_context_params for single-sequence prefix reuse, enabling full-size SWA
        // storage (swa_full = 1) so sliding-window attention layers never overwrite older prefix cells
        // across llama_memory_seq_rm rewinds, and applying explicit or pool-budgeted CPU thread counts.
        internal func BuildContextParams(
            baseParams LlamaContextParams,
            contextSize uint32,
            batchSize uint32,
            abortCallback nint,
            abortFlagPtr nint,
            maxConcurrency int32 = 1,
            processorCount int32 = 0,
            threads int32 = 0,
            threadsBatch int32 = 0
        ) LlamaContextParams {
            var cParams = baseParams
            cParams.n_ctx = contextSize
            cParams.n_batch = batchSize
            cParams.n_ubatch = batchSize
            cParams.n_seq_max = 1U
            cParams.no_perf = uint8(1)
            cParams.swa_full = uint8(1)
            cParams.abort_callback = abortCallback
            cParams.abort_callback_data = abortFlagPtr
            let (resolvedThreads, resolvedThreadsBatch) = LlamaCppBackend.ResolveSlotThreads(
                baseParams.n_threads,
                baseParams.n_threads_batch,
                threads,
                threadsBatch,
                processorCount,
                maxConcurrency
            )
            cParams.n_threads = resolvedThreads
            cParams.n_threads_batch = resolvedThreadsBatch
            return cParams
        }

        internal func FormatDiagnostics(
            placement LlamaPlacement,
            maxConcurrency int32,
            contextWindowTokens int32,
            threads int32,
            threadsBatch int32
        ) string {
            let withThreads = if placement.Threads == threads && placement.ThreadsBatch == threadsBatch {
                placement
            } else {
                placement.WithThreads(threads, threadsBatch)
            }
            return "${withThreads.Describe()} (context pool: $maxConcurrency, n_ctx: $contextWindowTokens)"
        }

        public func TryCreate(
            modelOrPath string,
            nGpuLayers int32 = -1,
            nCtx uint32 = 8192U,
            nBatch uint32 = 2048U,
            modelsRoot string? = nil,
            device LlamaDeviceOptions? = nil,
            enableCrossRequestPrefixCache bool = true,
            maxConcurrency int32 = 1,
            threads int32 = 0,
            threadsBatch int32 = 0,
            explicitConfiguration bool = false,
            logger ICiderLogger? = nil
        ) LlamaCppBackend? {
            if maxConcurrency < 1 || threads < 0 || threadsBatch < 0 {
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
                return LlamaCppBackend(
                    modelOrPath,
                    nGpuLayers,
                    nCtx,
                    nBatch,
                    modelsRoot,
                    device,
                    enableCrossRequestPrefixCache,
                    maxConcurrency,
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
    // On-disk size across the same bound files used for ModelHash, not resident memory.
    public prop ModelFileSizeBytes int64 -> modelFileSizeBytes
    public prop ModelName string -> modelName
    public prop ModelIdentifier string -> modelName
    public prop ModelHash string -> GetModelHash(CancellationToken.None)
    public prop EmbeddingDimensions int32 -> embeddingRunner.Dimensions

    public func GetModelHash(cancellationToken CancellationToken = default(CancellationToken)) string {
        EnsureNotDisposed()
        return embeddingRunner.GetOrComputeModelHash(cancellationToken)
    }

    public func GetModelHashAsync(cancellationToken CancellationToken = default(CancellationToken)) Task[string] {
        EnsureNotDisposed()
        return embeddingRunner.GetOrComputeModelHashAsync(cancellationToken)
    }
    public prop VocabSize int32 -> nVocab
    public prop ContextWindowTokens int32 -> actualContextSize
    public prop IsHybridOrRecurrent bool -> isHybridOrRecurrent
    public prop Architecture string -> architecture
    public prop ChatTemplate string? -> chatTemplate
    public prop DetectedPromptLayout PromptLayout? -> detectedPromptLayout
    public prop VocabAddsBos bool -> vocabAddsBos
    public prop BosTokenText string -> bosTokenText
    // GPU layers in effect: the requested count when the model was offloaded, 0 on the CPU.
    public prop NGpuLayers int32 -> gpuLayers
    // Number of independent llama_context slots sharing the single loaded llama_model.
    public prop MaxConcurrency int32 -> contextPool.Capacity
    // Number of context slots currently executing a decision.
    public prop ActiveContexts int32 -> contextPool.ActiveCount
    // Effective native generation thread count (llama_n_threads) reported per context slot.
    public prop Threads int32 -> effectiveThreads
    // Effective native prompt/batch thread count (llama_n_threads_batch) reported per context slot.
    public prop ThreadsBatch int32 -> effectiveThreadsBatch
    // Effective CPU thread count configured per context slot (alias for Threads).
    public prop ThreadsPerContext int32 -> effectiveThreads

    // One-line diagnostic summary including device placement, effective thread counts, pool size, and n_ctx.
    public func DescribeDiagnostics() string ->
    LlamaCppBackend.FormatDiagnostics(
        placement,
        MaxConcurrency,
        ContextWindowTokens,
        effectiveThreads,
        effectiveThreadsBatch
    )

    // Controls whether evaluated prefix KV memory (pure attention) or saved sequence snapshots
    // (hybrid/recurrent SSM) are retained and reused across consecutive requests.
    public prop EnableCrossRequestPrefixCache bool {
        get -> Volatile.Read(in enableCrossRequestPrefixCache) != 0
        set -> Volatile.Write(
            ref enableCrossRequestPrefixCache,
            if value {
                1
            } else {
                0
            }
        )
    }

    // Maximum number of hybrid/recurrent prefix state snapshots retained across requests (LRU).
    public prop PrefixCacheMaxEntries int32 {
        get {
            lock prefixStateCacheLock {
                return prefixStateCache.MaxEntries
            }
        }
        set {
            EnsureNotDisposed()
            lock prefixStateCacheLock {
                EnsureNotDisposed()
                prefixStateCache.MaxEntries = value
            }
        }
    }

    // Maximum total byte budget for hybrid/recurrent prefix state snapshots retained across requests.
    public prop PrefixCacheMaxBytes int64 {
        get {
            lock prefixStateCacheLock {
                return prefixStateCache.MaxBytes
            }
        }
        set {
            EnsureNotDisposed()
            lock prefixStateCacheLock {
                EnsureNotDisposed()
                prefixStateCache.MaxBytes = value
            }
        }
    }

    // Total number of prefix tokens currently resident across all context slots (pure-attention models).
    public prop ResidentTokenCount int32 -> contextPool.TotalResidentTokenCount

    // Number of hybrid/recurrent prefix snapshots currently held in the shared LRU cache.
    public prop PrefixCacheEntryCount int32 {
        get {
            lock prefixStateCacheLock {
                return prefixStateCache.Count
            }
        }
    }

    // Total bytes currently held by hybrid/recurrent prefix snapshots in the shared LRU cache.
    public prop PrefixCacheBytes int64 {
        get {
            lock prefixStateCacheLock {
                return prefixStateCache.TotalBytes
            }
        }
    }

    // Number of shared-prefix tokens decoded during the most recent ScoreBatch call (0 on full cross-request hit).
    public prop LastPrefixTokensEvaluated int32 -> Volatile.Read(in lastPrefixTokensEvaluated)

    // Number of shared-prefix tokens reused from prior request state during the most recent ScoreBatch call.
    public prop LastPrefixTokensReused int32 -> Volatile.Read(in lastPrefixTokensReused)

    // Clears all resident KV state across every context slot and clears all cached hybrid/recurrent prefix snapshots.
    public func ClearPrefixCache() {
        EnsureNotDisposed()
        contextPool.ExecuteExclusive(
            () -> {
                EnsureNotDisposed()
                lock prefixStateCacheLock {
                    prefixStateCache.Clear()
                }
                for slot in contextPool.AllSlots {
                    slot.PrefixTracker.Reset()
                    if slot.MemPtr != IntPtr.Zero {
                        LlamaCppInterop.llama_memory_clear(slot.MemPtr, false)
                    }
                }
            }
        )
    }

    // Devices the model was placed on, and why it fell back to the CPU if it did.
    public prop Placement LlamaPlacement -> placement

    public prop EngineKind NativeEngineKind {
        get {
            let label = placement.BackendLabel
            if label == "cpu" {
                return NativeEngineKind.LlamaCppCpu
            }
            if label == "metal" {
                return NativeEngineKind.LlamaCppMetal
            }
            if label == "vulkan" {
                return NativeEngineKind.LlamaCppVulkan
            }
            if label == "cuda" {
                return NativeEngineKind.LlamaCppCuda
            }
            return NativeEngineKind.LlamaCppGpu
        }
    }

    // "llamacpp-cpu", "llamacpp-metal", "llamacpp-vulkan", "llamacpp-cuda", ...
    public func Name() string -> "llamacpp-${placement.BackendLabel}"

    public func (ILogitBackend) Name() string -> Name()

    private const MaxBoundaryLabelCacheEntries int32 = 4096
    private const MaxCachedBoundaryPrefixChars int32 = 256

    private func DetectPromptLayoutFromLoadedModel(tmpl string?, arch string) PromptLayout? {
        return LlamaCppBackend.ResolvePromptLayoutFromModel(
            tmpl,
            arch,
            (t, s, u) -> LlamaCppInterop.TryApplyChatTemplate(t, s, u)
        )
    }

    private func IsNativeSpecialOrControlToken(tokenId int32) bool {
        vocabLock.EnterReadLock()
        try {
            if disposed || vocabPtr == IntPtr.Zero || tokenId < 0 || tokenId >= nVocab {
                return false
            }
            return LlamaCppInterop.llama_vocab_is_control(vocabPtr, tokenId) != uint8(0) ||
                LlamaCppInterop.llama_vocab_is_eog(vocabPtr, tokenId) != uint8(0)
        } finally {
            vocabLock.ExitReadLock()
        }
    }

    private func CacheBoundaryLabelTokenId(cacheKey string, tokenId int32) {
        if boundaryLabelTokenCache.Count >= MaxBoundaryLabelCacheEntries {
            boundaryLabelTokenCache.Clear()
        }
        boundaryLabelTokenCache[cacheKey] = tokenId
    }

    internal prop BoundaryLabelCacheCount int32 -> boundaryLabelTokenCache.Count

    // Prevents duplicate BOS emission when llama_tokenize is asked to add special tokens on a prompt
    // that already starts with this vocabulary's explicit BOS token text (e.g. <|begin_of_text|> or <bos>).
    private func ResolveAddSpecial(text string, requestedAddSpecial bool, parseSpecial bool) bool {
        if !requestedAddSpecial {
            return false
        }
        if parseSpecial && vocabAddsBos && bosTokenText.Length > 0 && text.StartsWith(
            bosTokenText,
            StringComparison.Ordinal
        ) {
            return false
        }
        return true
    }

    private func DecodePieceForDiagnostics(tokenId int32) string {
        vocabLock.EnterReadLock()
        try {
            if disposed || vocabPtr == IntPtr.Zero {
                return "#$tokenId"
            }
            let bytes = LlamaVocabulary(vocabPtr).TokenToPiece(tokenId, true)
            return Encoding.UTF8.GetString(bytes)
        } catch (Exception) {
            return "#$tokenId"
        } finally {
            vocabLock.ExitReadLock()
        }
    }

    // Tokenizes UTF-8 text into model vocabulary token IDs using llama_tokenize.
    public func Tokenize(text string, addSpecial bool = false, parseSpecial bool = true)[]int32 {
        vocabLock.EnterReadLock()
        try {
            EnsureNotDisposed()
            let effectiveAddSpecial = ResolveAddSpecial(text, addSpecial, parseSpecial)
            return LlamaVocabulary(vocabPtr).Tokenize(text, effectiveAddSpecial, parseSpecial)
        } finally {
            vocabLock.ExitReadLock()
        }
    }

    // Counts exact tokens for UTF-8 text using llama_tokenize without allocating a token buffer.
    public func CountTokens(text string, addSpecial bool = false, parseSpecial bool = true) int32 {
        vocabLock.EnterReadLock()
        try {
            EnsureNotDisposed()
            let effectiveAddSpecial = ResolveAddSpecial(text, addSpecial, parseSpecial)
            return LlamaVocabulary(vocabPtr).CountTokens(text, effectiveAddSpecial, parseSpecial)
        } finally {
            vocabLock.ExitReadLock()
        }
    }

    // Resolves a single-token option label (e.g. "A", "B", "0", "1") to its vocabulary token ID.
    public func ResolveLabelTokenId(labelToken string) int32 {
        if string.IsNullOrEmpty(labelToken) || labelToken.Length == 0 {
            throw InvalidLabelTokenException(
                "",
                LabelTokenValidationFailure.EmptyLabel,
                0,
                []int32{},
                []string{},
                "",
                detectedPromptLayout?.Name ?? "",
                modelName,
                "Label token must not be empty"
            )
        }

        if labelTokenCache.TryGetValue(labelToken, out let cachedId) {
            return cachedId
        }

        let directTokens = Tokenize(labelToken, false, false)
        let n = directTokens.Length
        if n != 1 {
            let pieces = [n]string
            for i in 0 ... n {
                pieces[i] = DecodePieceForDiagnostics(directTokens[i])
            }
            throw InvalidLabelTokenException(
                labelToken,
                LabelTokenValidationFailure.NotSingleToken,
                n,
                directTokens,
                pieces,
                "",
                detectedPromptLayout?.Name ?? "",
                modelName,
                "Label token '$labelToken' tokenized into $n tokens; expected exactly 1 token"
            )
        }

        let resolvedId = directTokens[0]
        labelTokenCache[labelToken] = resolvedId
        return resolvedId
    }

    // Resolves and validates a single candidate label at the exact readout boundaryPrefix (no splitting or prefill merging).
    public func ResolveLabelTokenIdAtBoundary(
        boundaryPrefix string,
        labelToken string,
        layoutName string = "",
        prefillDisplay string = ""
    ) int32 {
        if string.IsNullOrEmpty(labelToken) {
            throw InvalidLabelTokenException(
                "",
                LabelTokenValidationFailure.EmptyLabel,
                0,
                []int32{},
                []string{},
                prefillDisplay,
                layoutName,
                modelName,
                "Label token must not be empty"
            )
        }

        let canCache = boundaryPrefix.Length <= MaxCachedBoundaryPrefixChars
        let cacheKey = if canCache {
            boundaryPrefix + "\u0000" + labelToken
        } else {
            ""
        }
        if canCache && boundaryLabelTokenCache.TryGetValue(cacheKey, out let cachedId) {
            return cachedId
        }

        let baseTokens = if boundaryPrefix.Length > 0 {
            Tokenize(boundaryPrefix, false, true)
        } else {
            []int32{}
        }
        let resolvedId = LabelTokenValidator.ValidateSingleLabelAtBoundary(
            boundaryPrefix,
            labelToken,
            baseTokens,
            text -> Tokenize(text, false, true),
            id -> DecodePieceForDiagnostics(id),
            nVocab,
            layoutName,
            modelName,
            prefillDisplay
        )
        if canCache {
            CacheBoundaryLabelTokenId(cacheKey, resolvedId)
        }
        return resolvedId
    }

    // Validates that every candidate label on branch encodes to a single pairwise-distinct vocabulary token
    // at the branch's readout boundary, returning the exact readout token IDs.
    // Uses the bounded compact boundary cache only when BoundaryPrefix is compact (<= 256 chars) and proven
    // token-equivalent to the trailing tokens of QuestionSuffix (anchored by a native control/EOG token);
    // otherwise validates directly against the full QuestionSuffix without caching request-specific suffixes.
    public func ValidateBranchLabels(
        branch PlannedQuestionBranch,
        layoutName string = "",
        preTokenizedSuffix[]?int32 = nil,
        cancellationToken CancellationToken = default(CancellationToken)
    )[]int32 {
        cancellationToken.ThrowIfCancellationRequested()
        EnsureNotDisposed()
        let compactBoundary = if branch.BoundaryPrefix.Length > 0 {
            branch.BoundaryPrefix
        } else {
            branch.AssistantPrefill
        }
        let prefillDisplay = if branch.AssistantPrefill.Length > 0 {
            branch.AssistantPrefill
        } else {
            compactBoundary
        }
        let effectiveLayout = if layoutName.Length > 0 {
            layoutName
        } else {
            detectedPromptLayout?.Name ?? ""
        }

        let hasFullSuffix = branch.QuestionSuffix.Length > 0
        let suffixTokens = if hasFullSuffix {
            preTokenizedSuffix ?? Tokenize(branch.QuestionSuffix, false, true)
        } else {
            []int32{}
        }
        cancellationToken.ThrowIfCancellationRequested()

        var useCompactCache = false
        var activeBoundary = compactBoundary
        var activeBaseTokens[]?int32 = nil

        if hasFullSuffix {
            if compactBoundary.Length > 0 &&
                compactBoundary.Length <= MaxCachedBoundaryPrefixChars &&
                branch
                .QuestionSuffix
                .EndsWith(compactBoundary, StringComparison.Ordinal) {
                let compactTokens = Tokenize(compactBoundary, false, true)
                cancellationToken.ThrowIfCancellationRequested()
                if LabelTokenValidator.IsCompactBoundaryProvenEquivalent(
                    branch.QuestionSuffix,
                    compactBoundary,
                    suffixTokens,
                    compactTokens,
                    id -> IsNativeSpecialOrControlToken(id)
                ) {
                    useCompactCache = true
                    activeBoundary = compactBoundary
                    activeBaseTokens = compactTokens
                } else {
                    useCompactCache = false
                    activeBoundary = branch.QuestionSuffix
                    activeBaseTokens = suffixTokens
                }
            } else {
                useCompactCache = false
                activeBoundary = branch.QuestionSuffix
                activeBaseTokens = suffixTokens
            }
        } else {
            useCompactCache = compactBoundary.Length > 0 && compactBoundary.Length <= MaxCachedBoundaryPrefixChars
            activeBoundary = compactBoundary
        }

        let labelCount = branch.Labels.Length
        let resolvedIds = [labelCount]int32
        let seenTokenToLabel = map[int32, string]{}

        for i in 0 ... labelCount {
            cancellationToken.ThrowIfCancellationRequested()
            let labelStr = branch.Labels[i].LabelToken
            var tokenId = -1
            if useCompactCache {
                let cacheKey = activeBoundary + "\u0000" + labelStr
                if boundaryLabelTokenCache.TryGetValue(cacheKey, out let cachedId) {
                    tokenId = cachedId
                } else {
                    let baseTokens = if let existingBase = activeBaseTokens {
                        existingBase
                    } else {
                        let computed = if activeBoundary.Length > 0 {
                            Tokenize(activeBoundary, false, true)
                        } else {
                            []int32{}
                        }
                        activeBaseTokens = computed
                        computed
                    }
                    tokenId = LabelTokenValidator.ValidateSingleLabelAtBoundary(
                        activeBoundary,
                        labelStr,
                        baseTokens,
                        text -> Tokenize(text, false, true),
                        id -> DecodePieceForDiagnostics(id),
                        nVocab,
                        effectiveLayout,
                        modelName,
                        prefillDisplay
                    )
                    CacheBoundaryLabelTokenId(cacheKey, tokenId)
                }
            } else {
                let baseTokens = if let existingBase = activeBaseTokens {
                    existingBase
                } else {
                    let computed = if activeBoundary.Length > 0 {
                        Tokenize(activeBoundary, false, true)
                    } else {
                        []int32{}
                    }
                    activeBaseTokens = computed
                    computed
                }
                tokenId = LabelTokenValidator.ValidateSingleLabelAtBoundary(
                    activeBoundary,
                    labelStr,
                    baseTokens,
                    text -> Tokenize(text, false, true),
                    id -> DecodePieceForDiagnostics(id),
                    nVocab,
                    effectiveLayout,
                    modelName,
                    prefillDisplay
                )
            }

            if seenTokenToLabel.TryGetValue(tokenId, out let existingLabel) {
                let piece = DecodePieceForDiagnostics(tokenId)
                throw InvalidLabelTokenException(
                    labelStr,
                    LabelTokenValidationFailure.DuplicateTokenId,
                    1,
                    []int32{tokenId},
                    []string{piece},
                    prefillDisplay,
                    effectiveLayout,
                    modelName,
                    "Invalid label token '$labelStr': collided with candidate label '$existingLabel' on token ID $tokenId (layout: '$effectiveLayout', model: '$modelName')"
                )
            }
            seenTokenToLabel[tokenId] = labelStr
            resolvedIds[i] = tokenId
        }

        return resolvedIds
    }

    // Pre-validates all branch labels in a PlannedPromptBatch against the readout boundary.
    public func ValidateLabelTokens(batch PlannedPromptBatch) {
        EnsureNotDisposed()
        for b in 0 ... batch.Branches.Length {
            let _ = ValidateBranchLabels(batch.Branches[b], batch.LayoutName)
        }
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
        EnsureNotDisposed()

        let versionName = ResolveVersionName(request)
        if batch.Branches.Length == 0 {
            return BuildEmptyBatchResult(versionName)
        }

        let (prefixTokens, branchSuffixTokens, branchLabelTokenIds) = TokenizeAndValidateBudget(
            batch,
            cancellationToken
        )
        let preferPrefixAffinity = !isHybridOrRecurrent && Volatile.Read(in enableCrossRequestPrefixCache) != 0
        let slot = contextPool.Checkout(prefixTokens, preferPrefixAffinity, cancellationToken)
        try {
            return ScoreBatchOnSlot(
                slot,
                batch,
                versionName,
                prefixTokens,
                branchSuffixTokens,
                branchLabelTokenIds,
                cancellationToken
            )
        } finally {
            contextPool.Release(slot)
        }
    }

    public async func ScoreBatchAsync(
        batch PlannedPromptBatch,
        request DecisionRequest,
        cancellationToken CancellationToken = default(CancellationToken)
    ) BatchScoreResult {
        cancellationToken.ThrowIfCancellationRequested()
        EnsureNotDisposed()

        let versionName = ResolveVersionName(request)
        if batch.Branches.Length == 0 {
            return BuildEmptyBatchResult(versionName)
        }

        let (prefixTokens, branchSuffixTokens, branchLabelTokenIds) = TokenizeAndValidateBudget(
            batch,
            cancellationToken
        )
        let preferPrefixAffinity = !isHybridOrRecurrent && Volatile.Read(in enableCrossRequestPrefixCache) != 0
        let slot = await contextPool.CheckoutAsync(prefixTokens, preferPrefixAffinity, cancellationToken)
            .ConfigureAwait(false)
        try {
            cancellationToken.ThrowIfCancellationRequested()
            EnsureNotDisposed()
            return await Task.Run(
                () -> ScoreBatchOnSlot(
                    slot,
                    batch,
                    versionName,
                    prefixTokens,
                    branchSuffixTokens,
                    branchLabelTokenIds,
                    cancellationToken
                )
            )
                .ConfigureAwait(false)
        } finally {
            contextPool.Release(slot)
        }
    }

    private func ResolveVersionName(request DecisionRequest) string -> if modelName.Length > 0 {
        modelName
    } else {
        request.Model
    }

    private func BuildEmptyBatchResult(versionName string) BatchScoreResult {
        let emptyBatch = BatchScoreResult()
        emptyBatch.ModelVersion = versionName
        emptyBatch.BranchResults = [0]BranchLogitResult
        return emptyBatch
    }

    private func TokenizeAndValidateBudget(batch PlannedPromptBatch, cancellationToken CancellationToken)(
        prefixTokens[]int32,
        branchSuffixTokens[][]int32,
        branchLabelTokenIds[][]int32
    ) {
        cancellationToken.ThrowIfCancellationRequested()
        let prefixTokens = Tokenize(batch.SharedPrefix, batch.AddSpecialPrefixTokens, true)
        let prefixLen = prefixTokens.Length
        cancellationToken.ThrowIfCancellationRequested()

        let branchCount = batch.Branches.Length
        let branchSuffixTokens = [branchCount][]int32
        let branchLabelTokenIds = [branchCount][]int32
        var maxTotalTokens = prefixLen
        for b in 0 ... branchCount {
            cancellationToken.ThrowIfCancellationRequested()
            let branch = batch.Branches[b]
            let sTok = Tokenize(branch.QuestionSuffix, false, true)
            branchSuffixTokens[b] = sTok
            branchLabelTokenIds[b] = ValidateBranchLabels(branch, batch.LayoutName, sTok, cancellationToken)
            let total = prefixLen + sTok.Length
            if total > maxTotalTokens {
                maxTotalTokens = total
            }
        }

        if actualContextSize > 0 && maxTotalTokens > actualContextSize {
            throw StateTooLargeException(actualContextSize, maxTotalTokens)
        }

        return prefixTokens, branchSuffixTokens, branchLabelTokenIds
    }

    private func ScoreBatchOnSlot(
        slot LlamaContextSlot,
        batch PlannedPromptBatch,
        versionName string,
        prefixTokens[]int32,
        branchSuffixTokens[][]int32,
        branchLabelTokenIds[][]int32,
        cancellationToken CancellationToken
    ) BatchScoreResult {
        EnsureNotDisposed()
        cancellationToken.ThrowIfCancellationRequested()

        if let onCheckedOut = OnSlotCheckedOut {
            onCheckedOut(slot.SlotIndex)
        }

        let branchCount = batch.Branches.Length
        let branchResults = [branchCount]BranchLogitResult
        let prefixLen = prefixTokens.Length
        let ctxPtr = slot.CtxPtr
        let memPtr = slot.MemPtr
        let prefixTracker = slot.PrefixTracker
        let vocabLogits = slot.VocabLogits

        let (_, reg) = slot.AbortControl.BeginRequest(cancellationToken, () -> disposed || contextPool.IsDisposing)
        var touchedNativeMemory = false
        var needsMemoryCleanup = false
        let reuseAcrossRequests = Volatile.Read(in enableCrossRequestPrefixCache) != 0
        var prefixSnapshotBytes[]?uint8 = nil

        try {
            slot.AbortControl.SetDeadline(batch.EffectiveDeadline)
            cancellationToken.ThrowIfCancellationRequested()

            let firstSuffixTokens = branchSuffixTokens[0]
            let needPrefixLogits = firstSuffixTokens.Length == 0
            cancellationToken.ThrowIfCancellationRequested()

            touchedNativeMemory = true
            var reusedPrefixLen = 0
            var evaluatedPrefixLen = 0

            if !isHybridOrRecurrent {
                if reuseAcrossRequests {
                    let plan = prefixTracker.PlanReuse(prefixTokens, needPrefixLogits)
                    prefixTracker.Reset()
                    var effectiveLcp = plan.ReusedTokens
                    if plan.NeedsFullClear {
                        if memPtr != IntPtr.Zero {
                            LlamaCppInterop.llama_memory_clear(memPtr, false)
                        }
                        effectiveLcp = 0
                    } else if plan.NeedsTruncate {
                        let rmOk = if memPtr != IntPtr.Zero {
                            LlamaCppInterop.llama_memory_seq_rm(memPtr, 0, effectiveLcp, -1) != uint8(0)
                        } else {
                            false
                        }
                        if !rmOk || !HasContiguousPrefixInMemory(memPtr, effectiveLcp) {
                            if memPtr != IntPtr.Zero {
                                LlamaCppInterop.llama_memory_clear(memPtr, false)
                            }
                            effectiveLcp = 0
                        }
                    } else if effectiveLcp > 0 && !HasContiguousPrefixInMemory(memPtr, effectiveLcp) {
                        if memPtr != IntPtr.Zero {
                            LlamaCppInterop.llama_memory_clear(memPtr, false)
                        }
                        effectiveLcp = 0
                    }

                    let deltaCount = prefixLen - effectiveLcp
                    reusedPrefixLen = effectiveLcp
                    evaluatedPrefixLen = deltaCount
                    if deltaCount > 0 {
                        DecodeTokensRange(
                            slot,
                            prefixTokens,
                            effectiveLcp,
                            deltaCount,
                            effectiveLcp,
                            0,
                            needPrefixLogits,
                            cancellationToken
                        )
                    }
                } else {
                    prefixTracker.Reset()
                    if memPtr != IntPtr.Zero {
                        LlamaCppInterop.llama_memory_clear(memPtr, false)
                    }
                    reusedPrefixLen = 0
                    evaluatedPrefixLen = prefixLen
                    if prefixLen > 0 {
                        DecodeTokensRange(slot, prefixTokens, 0, prefixLen, 0, 0, needPrefixLogits, cancellationToken)
                    }
                }
            } else {
                prefixTracker.Reset()
                var restoredLen = 0
                var exactCacheHit = false

                if reuseAcrossRequests && prefixLen > 0 {
                    let maxMatchLen = if needPrefixLogits {
                        prefixLen - 1
                    } else {
                        prefixLen
                    }
                    var found = false
                    var matchedLen = 0
                    var cachedBytes = []uint8{}
                    lock prefixStateCacheLock {
                        let (f, m, bytes) = prefixStateCache.TryFindBestMatch(prefixTokens, maxMatchLen)
                        found = f
                        matchedLen = m
                        cachedBytes = bytes
                    }
                    if found && matchedLen > 0 && cachedBytes.Length > 0 {
                        if TryRestoreSequenceStateBytes(slot, cachedBytes) {
                            restoredLen = matchedLen
                            if matchedLen == prefixLen {
                                exactCacheHit = true
                                prefixSnapshotBytes = cachedBytes
                            }
                        } else {
                            if matchedLen == prefixLen {
                                lock prefixStateCacheLock {
                                    prefixStateCache.Remove(prefixTokens)
                                }
                            }
                            if memPtr != IntPtr.Zero {
                                LlamaCppInterop.llama_memory_clear(memPtr, false)
                            }
                            restoredLen = 0
                        }
                    } else {
                        if memPtr != IntPtr.Zero {
                            LlamaCppInterop.llama_memory_clear(memPtr, false)
                        }
                    }
                } else {
                    if memPtr != IntPtr.Zero {
                        LlamaCppInterop.llama_memory_clear(memPtr, false)
                    }
                }

                let deltaCount = prefixLen - restoredLen
                reusedPrefixLen = restoredLen
                evaluatedPrefixLen = deltaCount
                if deltaCount > 0 {
                    DecodeTokensRange(
                        slot,
                        prefixTokens,
                        restoredLen,
                        deltaCount,
                        restoredLen,
                        0,
                        needPrefixLogits,
                        cancellationToken
                    )
                }
                cancellationToken.ThrowIfCancellationRequested()

                var shouldAttemptCapture = false
                if prefixLen > 0 && !exactCacheHit {
                    lock prefixStateCacheLock {
                        shouldAttemptCapture = prefixStateCache.ShouldAttemptCapture(branchCount, reuseAcrossRequests)
                    }
                }
                if shouldAttemptCapture {
                    let captured = TryCaptureSequenceStateBytes(slot, branchCount, reuseAcrossRequests)
                    cancellationToken.ThrowIfCancellationRequested()
                    if let snap = captured && snap.Length > 0 {
                        prefixSnapshotBytes = snap
                        if reuseAcrossRequests {
                            lock prefixStateCacheLock {
                                if prefixStateCache.CanAccept(int64(snap.Length)) {
                                    prefixStateCache.Put(prefixTokens, snap)
                                }
                            }
                        }
                    }
                }
            }

            Volatile.Write(ref lastPrefixTokensReused, reusedPrefixLen)
            Volatile.Write(ref lastPrefixTokensEvaluated, evaluatedPrefixLen)
            cancellationToken.ThrowIfCancellationRequested()

            var totalInput = 0
            var totalCached = 0
            var lastBranchSuffixLen = 0

            // Evaluate one question suffix per llama_decode on seq_id=0 (n_seq_max=1) within this slot,
            // rewinding KV memory (pure attention) or restoring the saved sequence checkpoint (hybrid SSM)
            // after each branch. This guarantees exact question independence and identical answers to serial execution.
            for b in 0 ... branchCount {
                cancellationToken.ThrowIfCancellationRequested()
                let branch = batch.Branches[b]
                let suffixTokens = branchSuffixTokens[b]

                var branchReusedPrefix = if b == 0 {
                    reusedPrefixLen
                } else {
                    prefixLen
                }

                if b > 0 {
                    let branchNeedsPrefixLogits = suffixTokens.Length == 0 && prefixLen > 0
                    if !isHybridOrRecurrent {
                        let rewindPos = if branchNeedsPrefixLogits {
                            prefixLen - 1
                        } else {
                            prefixLen
                        }
                        let rmOk = if memPtr != IntPtr.Zero {
                            LlamaCppInterop.llama_memory_seq_rm(memPtr, 0, rewindPos, -1) != uint8(0) &&
                                HasContiguousPrefixInMemory(memPtr, rewindPos)
                        } else {
                            false
                        }
                        if rmOk {
                            if branchNeedsPrefixLogits {
                                DecodeTokensRange(
                                    slot,
                                    prefixTokens,
                                    prefixLen - 1,
                                    1,
                                    prefixLen - 1,
                                    0,
                                    true,
                                    cancellationToken
                                )
                                branchReusedPrefix = prefixLen - 1
                            }
                        } else {
                            if memPtr != IntPtr.Zero {
                                LlamaCppInterop.llama_memory_clear(memPtr, false)
                            }
                            branchReusedPrefix = 0
                            if prefixLen > 0 {
                                DecodeTokensRange(
                                    slot,
                                    prefixTokens,
                                    0,
                                    prefixLen,
                                    0,
                                    0,
                                    branchNeedsPrefixLogits,
                                    cancellationToken
                                )
                            }
                        }
                    } else if !branchNeedsPrefixLogits && prefixSnapshotBytes != nil {
                        let restored = TryRestoreSequenceStateBytes(slot, prefixSnapshotBytes)
                        if !restored {
                            if memPtr != IntPtr.Zero {
                                LlamaCppInterop.llama_memory_clear(memPtr, false)
                            }
                            branchReusedPrefix = 0
                            if prefixLen > 0 {
                                DecodeTokensRange(slot, prefixTokens, 0, prefixLen, 0, 0, false, cancellationToken)
                            }
                        }
                    } else {
                        if memPtr != IntPtr.Zero {
                            LlamaCppInterop.llama_memory_clear(memPtr, false)
                        }
                        branchReusedPrefix = 0
                        if prefixLen > 0 {
                            DecodeTokensRange(
                                slot,
                                prefixTokens,
                                0,
                                prefixLen,
                                0,
                                0,
                                branchNeedsPrefixLogits,
                                cancellationToken
                            )
                        }
                    }
                }

                cancellationToken.ThrowIfCancellationRequested()
                if let onBranchStart = OnBranchDecodeStarting {
                    onBranchStart(b, branchCount)
                }
                if let onSlotBranchStart = OnSlotBranchDecodeStarting {
                    onSlotBranchStart(slot.SlotIndex, b, branchCount)
                }
                cancellationToken.ThrowIfCancellationRequested()
                if suffixTokens.Length > 0 {
                    DecodeTokensRange(slot, suffixTokens, 0, suffixTokens.Length, prefixLen, 0, true, cancellationToken)
                }
                lastBranchSuffixLen = suffixTokens.Length
                cancellationToken.ThrowIfCancellationRequested()

                var logitsPtr = LlamaCppInterop.llama_get_logits_ith(ctxPtr, -1)
                if logitsPtr == IntPtr.Zero {
                    logitsPtr = LlamaCppInterop.llama_get_logits(ctxPtr)
                }
                if logitsPtr == IntPtr.Zero {
                    throw InvalidOperationException(
                        "llama_get_logits_ith returned a null pointer for branch '${branch.QuestionId}'"
                    )
                }

                Marshal.Copy(logitsPtr, vocabLogits, 0, nVocab)

                let labelIds = branchLabelTokenIds[b]
                let labelCount = labelIds.Length
                let labelLogits = [labelCount]float64
                for i in 0 ... labelCount {
                    let tokenId = labelIds[i]
                    if tokenId >= 0 && tokenId < nVocab {
                        labelLogits[i] = float64(vocabLogits[tokenId])
                    } else {
                        labelLogits[i] = -100.0
                    }
                }

                let fullVocabLse = ComputeFullVocabLogSumExp(vocabLogits, nVocab)
                let observedMass = DecisionMath.ComputeLabelMass(labelLogits, fullVocabLse)

                let inTokens = prefixLen + suffixTokens.Length
                let cachedTokens = branchReusedPrefix
                totalInput = totalInput + inTokens
                totalCached = totalCached + cachedTokens

                let branchRes = BranchLogitResult()
                branchRes.QuestionId = branch.QuestionId
                branchRes.PermutationIndex = branch.PermutationIndex
                branchRes.LabelLogits = labelLogits
                branchRes.ObservedLabelMass = observedMass
                branchRes.InputTokens = inTokens
                branchRes.CachedTokens = cachedTokens
                branchResults[b] = branchRes
            }

            // Retain exact shared prefix KV state in seq_id=0 on this slot for the next request (pure-attention models),
            // verifying that the full contiguous prefix [0 .. prefixLen - 1] remains resident in memory.
            if !isHybridOrRecurrent && reuseAcrossRequests && prefixLen > 0 {
                let retained = if lastBranchSuffixLen > 0 {
                    memPtr != IntPtr.Zero && LlamaCppInterop.llama_memory_seq_rm(memPtr, 0, prefixLen, -1) != uint8(
                        0
                    ) &&
                        HasContiguousPrefixInMemory(memPtr, prefixLen)
                } else {
                    HasContiguousPrefixInMemory(memPtr, prefixLen)
                }
                if retained {
                    prefixTracker.SetResidentTokens(prefixTokens)
                } else {
                    prefixTracker.Reset()
                    if memPtr != IntPtr.Zero {
                        LlamaCppInterop.llama_memory_clear(memPtr, false)
                    }
                }
            } else {
                prefixTracker.Reset()
            }

            let batchRes = BatchScoreResult()
            batchRes.ModelVersion = versionName
            batchRes.BranchResults = branchResults
            batchRes.TotalInputTokens = totalInput
            batchRes.TotalCachedTokens = totalCached
            return batchRes
        } catch (Exception) {
            if touchedNativeMemory {
                needsMemoryCleanup = true
            }
            rethrow
        } finally {
            // Invalidate generation before disposing the registration so any concurrent callback becomes a no-op,
            // then wait for any in-flight callback to drain before clearing this slot's unmanaged abort flag.
            slot.AbortControl.EndRequest(reg)

            if needsMemoryCleanup {
                prefixTracker.Reset()
                if !disposed && ctxPtr != IntPtr.Zero {
                    SynchronizeContext(ctxPtr)
                    if memPtr != IntPtr.Zero {
                        LlamaCppInterop.llama_memory_clear(memPtr, true)
                    }
                }
            }

            if !contextPool.IsDisposing && !disposed {
                slot.AbortControl.ResetAbortFlag()
            }
        }
    }

    private func HasContiguousPrefixInMemory(memPtr nint, expectedLen int32) bool {
        if expectedLen <= 0 {
            return true
        }
        if memPtr == IntPtr.Zero {
            return false
        }
        let posMin = LlamaCppInterop.llama_memory_seq_pos_min(memPtr, 0)
        let posMax = LlamaCppInterop.llama_memory_seq_pos_max(memPtr, 0)
        return PrefixTokenTracker.IsContiguousPrefixResident(expectedLen, posMin, posMax)
    }

    private func TryCaptureSequenceStateBytes(
        slot LlamaContextSlot,
        branchCount int32,
        reuseAcrossRequests bool
    )[]?uint8 {
        let ctxPtr = slot.CtxPtr
        if ctxPtr == IntPtr.Zero {
            return nil
        }
        let flags = LlamaCppInterop.LLAMA_STATE_SEQ_FLAGS_NONE
        let reqSize = LlamaCppInterop.llama_state_seq_get_size_ext(ctxPtr, 0, flags)
        if reqSize == nuint(0) || reqSize > nuint(Int32.MaxValue) {
            return nil
        }
        var shouldCopy = false
        lock prefixStateCacheLock {
            shouldCopy = prefixStateCache.ShouldCopySnapshot(branchCount, reuseAcrossRequests, int64(reqSize))
        }
        if !shouldCopy {
            return nil
        }
        let data = GC.AllocateUninitializedArray[uint8](int32(reqSize), pinned: false)
        let handle = GCHandle.Alloc(data, GCHandleType.Pinned)
        try {
            let written = LlamaCppInterop.llama_state_seq_get_data_ext(
                ctxPtr,
                handle.AddrOfPinnedObject(),
                reqSize,
                0,
                flags
            )
            if written == nuint(0) {
                return nil
            }
            if written == reqSize {
                return data
            }
            let trimmed = [int32(written)]uint8
            Buffer.BlockCopy(data, 0, trimmed, 0, int32(written))
            return trimmed
        } finally {
            handle.Free()
        }
    }

    private func TryRestoreSequenceStateBytes(slot LlamaContextSlot, data[]uint8) bool {
        let ctxPtr = slot.CtxPtr
        let memPtr = slot.MemPtr
        if data.Length == 0 || ctxPtr == IntPtr.Zero {
            return false
        }
        if memPtr != IntPtr.Zero {
            LlamaCppInterop.llama_memory_clear(memPtr, false)
        }
        let handle = GCHandle.Alloc(data, GCHandleType.Pinned)
        try {
            let restored = LlamaCppInterop.llama_state_seq_set_data_ext(
                ctxPtr,
                handle.AddrOfPinnedObject(),
                nuint(data.Length),
                0,
                LlamaCppInterop.LLAMA_STATE_SEQ_FLAGS_NONE
            )
            return restored > nuint(0)
        } finally {
            handle.Free()
        }
    }

    private func DecodeTokensRange(
        slot LlamaContextSlot,
        tokens[]int32,
        tokenOffset int32,
        tokenCount int32,
        startPos int32,
        seqId int32,
        outputLastLogits bool,
        cancellationToken CancellationToken
    ) {
        if tokenCount <= 0 {
            return
        }

        let ctxPtr = slot.CtxPtr
        let maxChunk = if batchSize > 0U {
            int32(batchSize)
        } else {
            2048
        }
        var offset = 0
        while offset < tokenCount {
            cancellationToken.ThrowIfCancellationRequested()
            if SlotAbortControl.DeadlineExpired(slot.AbortControl.AbortFlagPtr) {
                throw OperationCanceledException("Decision deadline expired before native decode")
            }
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
                    Marshal.WriteInt32(nativeBatch.token, i * 4, tokens[tokenOffset + offset + i])
                    Marshal.WriteInt32(nativeBatch.pos, i * 4, startPos + offset + i)
                    Marshal.WriteInt32(nativeBatch.n_seq_id, i * 4, 1)
                    let seqSlotPtr = Marshal.ReadIntPtr(nativeBatch.seq_id, i * IntPtr.Size)
                    Marshal.WriteInt32(seqSlotPtr, 0, seqId)
                    let wantLogits = isFinalChunk && (i == chunkLen - 1) && outputLastLogits
                    Marshal.WriteByte(
                        nativeBatch.logits,
                        i,
                        if wantLogits {
                            uint8(1)
                        } else {
                            uint8(0)
                        }
                    )
                }

                let status = LlamaCppInterop.llama_decode(ctxPtr, nativeBatch)
                Volatile.Write(ref lastNativeDecodeStatus, status)
                let expired = SlotAbortControl.DeadlineExpired(slot.AbortControl.AbortFlagPtr)
                if status != 0 {
                    if cancellationToken.IsCancellationRequested || slot.AbortControl.ReadAbortFlag() != 0 || expired {
                        Interlocked.Increment(ref nativeDecodeAbortCount)
                        cancellationToken.ThrowIfCancellationRequested()
                        if contextPool.IsDisposing {
                            throw ObjectDisposedException("LlamaCppBackend")
                        }
                        throw OperationCanceledException("Native llama_decode was aborted")
                    }
                    throw InvalidOperationException("llama_decode failed with code $status at pos ${startPos + offset}")
                }
                if expired {
                    throw OperationCanceledException("Decision deadline expired during native decode")
                }
            } finally {
                LlamaCppInterop.llama_batch_free(nativeBatch)
            }

            offset = offset + chunkLen
        }
    }

    private func SynchronizeContext(ctxPtr nint) {
        if ctxPtr == IntPtr.Zero {
            return
        }
        try {
            LlamaCppInterop.llama_synchronize(ctxPtr)
        } catch (EntryPointNotFoundException) { }
    }

    private func ComputeFullVocabLogSumExp(logits[]float32, count int32) float64 {
        if count <= 0 || logits.Length < count {
            return Double.NegativeInfinity
        }

        var maxVal = float64(logits[0])
        for i in 1 ... count {
            let v = float64(logits[i])
            if v > maxVal {
                maxVal = v
            }
        }

        if Double.IsNegativeInfinity(maxVal) || Double.IsNaN(maxVal) {
            return Double.NegativeInfinity
        }
        if Double.IsPositiveInfinity(maxVal) {
            return Double.PositiveInfinity
        }

        var sumExp = 0.0
        for i in 0 ... count {
            let v = float64(logits[i])
            if !Double.IsNaN(v) && !Double.IsNegativeInfinity(v) {
                sumExp = sumExp + Math.Exp(v - maxVal)
            }
        }

        if sumExp <= 0.0 {
            return Double.NegativeInfinity
        }
        return maxVal + Math.Log(sumExp)
    }

    private func EnsureNotDisposed() {
        if Volatile.Read(in disposeEntered) != 0 || disposed || contextPool.IsDisposing {
            throw ObjectDisposedException("LlamaCppBackend")
        }
    }

    // Computes text embeddings using a dedicated, lazily allocated llama_context sharing this backend's
    // loaded llama_model weights. Never touches or clears decision context pool KV/SSM prefix caches (ADR-0007).
    public func Embed(
        texts[]string,
        options EmbeddingOptions? = nil,
        cancellationToken CancellationToken = default(CancellationToken)
    ) EmbeddingBatchResult {
        EnsureNotDisposed()
        return embeddingRunner.Embed(texts, options, cancellationToken)
    }

    // Asynchronously computes text embeddings using the dedicated isolated embedding context (ADR-0007).
    public async func EmbedAsync(
        texts[]string,
        options EmbeddingOptions? = nil,
        cancellationToken CancellationToken = default(CancellationToken)
    ) EmbeddingBatchResult {
        EnsureNotDisposed()
        return await embeddingRunner.EmbedAsync(texts, options, cancellationToken).ConfigureAwait(false)
    }

    public func (IDisposable) Dispose() {
        Dispose()
    }

    public func Dispose() {
        if Interlocked.Exchange(ref disposeEntered, 1) != 0 {
            return
        }
        var regToDispose LlamaLogRegistration? = nil
        embeddingRunner.SignalAbort()
        embeddingRunner.CancelHasher()
        contextPool.BeginDisposeAndDrain(
            () -> {
                embeddingRunner.DrainAndFreeContext()
                embeddingRunner.DisposeHasher()
                vocabLock.EnterWriteLock()
                try {
                    if disposed {
                        return
                    }
                    disposed = true
                    lock prefixStateCacheLock {
                        prefixStateCache.Clear()
                    }

                    let allSlots = contextPool.AllSlots
                    for slot in allSlots {
                        slot.PrefixTracker.Reset()
                        if slot.CtxPtr != IntPtr.Zero {
                            try {
                                LlamaCppInterop.llama_set_abort_callback(slot.CtxPtr, IntPtr.Zero, IntPtr.Zero)
                            } catch (EntryPointNotFoundException) { }
                            LlamaCppInterop.llama_free(slot.CtxPtr)
                            slot.CtxPtr = IntPtr.Zero
                        }
                        slot.MemPtr = IntPtr.Zero
                    }
                    if modelPtr != IntPtr.Zero {
                        LlamaCppInterop.llama_model_free(modelPtr)
                        modelPtr = IntPtr.Zero
                    }
                    vocabPtr = IntPtr.Zero
                    for slot in allSlots {
                        let ptr = slot.AbortControl.AbortFlagPtr
                        if ptr != IntPtr.Zero {
                            LlamaCppBackend.pollObservers.TryRemove(ptr, out let _)
                        }
                        slot.AbortControl.FreeNative()
                    }
                    let embedFlagPtr = embeddingRunner.AbortFlagPtr
                    if embedFlagPtr != IntPtr.Zero {
                        LlamaCppBackend.pollObservers.TryRemove(embedFlagPtr, out let _)
                    }
                    embeddingRunner.FreeAbortControl()
                    if LlamaCppBackend.pollObservers.IsEmpty {
                        Volatile.Write(ref LlamaCppBackend.hasNativePollObserver, 0)
                    }
                    regToDispose = logRegistration
                    logRegistration = nil
                } finally {
                    vocabLock.ExitWriteLock()
                }
            }
        )
        // Dispose outside barrierLock/vocabLock so draining the background log worker cannot deadlock
        // if a logger callback concurrently invoked Dispose().
        regToDispose?.Dispose()
    }
}
