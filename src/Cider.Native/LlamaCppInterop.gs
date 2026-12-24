package Cider.Native

import Cider
import System
import System.IO
import System.Reflection
import System.Runtime.InteropServices

// Sequential C struct matching struct llama_model_params in llama.h (1.2.0, 64-bit ARM64/x86_64, 80 bytes).
@StructLayout(LayoutKind.Sequential)
public struct LlamaModelParams {
    public var devices nint
    public var tensor_buft_overrides nint
    public var n_gpu_layers int32
    public var split_mode int32
    public var load_mode int32
    public var lazy_mode int32
    public var main_gpu int32
    public var _pad0 int32
    public var tensor_split nint
    public var progress_callback nint
    public var progress_callback_user_data nint
    public var kv_overrides nint
    public var vocab_only uint8
    public var check_tensors uint8
    public var use_extra_bufts uint8
    public var no_host uint8
    public var no_alloc uint8
    public var load_mtp uint8
    public var _pad1 uint16
}

// Sequential C struct matching struct llama_context_params in llama.h (b13696, 64-bit ARM64/x86_64, 184 bytes).
@StructLayout(LayoutKind.Sequential)
public struct LlamaContextParams {
    public var n_ctx uint32
    public var n_batch uint32
    public var n_ubatch uint32
    public var n_seq_max uint32
    public var n_rs_seq uint32
    public var n_outputs_max uint32
    public var n_outputs_max_per_seq uint32
    public var n_threads int32
    public var n_threads_batch int32
    public var ctx_type int32
    public var rope_scaling_type int32
    public var pooling_type int32
    public var attention_type int32
    public var flash_attn_type int32
    public var rope_freq_base float32
    public var rope_freq_scale float32
    public var yarn_ext_factor float32
    public var yarn_attn_factor float32
    public var yarn_beta_fast float32
    public var yarn_beta_slow float32
    public var yarn_orig_ctx uint32
    public var _pad0 uint32
    public var cb_eval nint
    public var cb_eval_user_data nint
    public var type_k int32
    public var type_v int32
    public var moe_cache_size nuint
    public var moe_cache_cpu_share float32
    public var _pad1 uint32
    public var kv_offload_dir nint
    public var abort_callback nint
    public var abort_callback_data nint
    public var embeddings uint8
    public var offload_kqv uint8
    public var no_perf uint8
    public var op_offload uint8
    public var swa_full uint8
    public var kv_unified uint8
    public var _pad2 uint16
    public var samplers nint
    public var n_samplers nuint
    public var ctx_other nint
}

// Sequential C struct matching struct llama_embd in llama.h (24 bytes on 64-bit): rows of float embeddings.
@StructLayout(LayoutKind.Sequential)
public struct LlamaEmbd {
    public var data nint
    public var n_rows nuint
    public var n_embd nuint
}

// Sequential C struct matching struct llama_batch in llama.h (1.2.0, 64-bit ARM64/x86_64, 56 bytes).
@StructLayout(LayoutKind.Sequential)
public struct LlamaBatch {
    public var n_tokens int32
    public var _pad0 int32
    public var token nint
    public var embd nint
    public var pos nint
    public var n_seq_id nint
    public var seq_id nint
    public var logits nint
}

// Sequential C struct matching struct llama_token_data in llama.h (1.2.0, 12 bytes).
@StructLayout(LayoutKind.Sequential)
public struct LlamaTokenData {
    public var id int32
    public var logit float32
    public var p float32
}

// Sequential C struct matching struct llama_token_data_array in llama.h (1.2.0, 64-bit, 32 bytes).
@StructLayout(LayoutKind.Sequential)
public struct LlamaTokenDataArray {
    public var data nint
    public var size nuint
    public var selected int64
    public var sorted uint8
    public var _pad0 uint8
    public var _pad1 uint16
    public var _pad2 uint32
}

// Sequential C struct matching struct llama_sampler_chain_params in llama.h (1.2.0, 1 byte).
@StructLayout(LayoutKind.Sequential)
public struct LlamaSamplerChainParams {
    public var no_perf uint8
}

// Sequential C struct matching struct llama_chat_message in llama.h (const char * role; const char * content;).
@StructLayout(LayoutKind.Sequential)
public struct LlamaChatMessage {
    public var role nint
    public var content nint
}

// Native abort callback matching `typedef bool (*ggml_abort_callback)(void * data)` (C bool = 1-byte uint8).
@UnmanagedFunctionPointer(CallingConvention.Cdecl)
public delegate LlamaAbortCallback(userData nint) uint8;

// Native log callback matching `typedef void (*ggml_log_callback)(enum ggml_log_level level, const char * text, void * user_data)`.
@UnmanagedFunctionPointer(CallingConvention.Cdecl)
public delegate LlamaLogCallback(level int32, text nint, userData nint);

// Native backend score probe matching `int ggml_backend_score(void)` exported by ggml backend plugins.
@UnmanagedFunctionPointer(CallingConvention.Cdecl)
internal delegate GgmlBackendScoreCallback() int32;

// Native backend init probe matching `ggml_backend_reg_t ggml_backend_init(void)` exported by ggml backend plugins.
@UnmanagedFunctionPointer(CallingConvention.Cdecl)
internal delegate GgmlBackendInitCallback() nint;

// Low-level P/Invoke bindings to libllama (llama.cpp 1.2.0) with automatic macOS Homebrew dylib resolution.
public shared class LlamaCppInterop {
    public const EXPECTED_LLAMA_RELEASE string = "b13696"
    public const EXPECTED_GGML_BACKEND_API_VERSION int32 = 3

    public const LLAMA_TOKEN_NULL int32 = -1
    public const LLAMA_PROCESS_TYPE_ENCODE int32 = 0
    public const LLAMA_PROCESS_TYPE_DECODE int32 = 1
    public const LLAMA_CONTEXT_TYPE_DEFAULT int32 = 0
    public const LLAMA_CONTEXT_TYPE_MTP int32 = 1
    public const LLAMA_STATE_SEQ_FLAGS_NONE uint32 = 0U
    public const LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY uint32 = 1U
    public const LLAMA_STATE_SEQ_FLAGS_ON_DEVICE uint32 = 2U
    public const LLAMA_DEFAULT_SEED uint32 = 0xFFFFFFFFU

    // enum llama_pooling_type values from llama.h (b13696).
    public const LLAMA_POOLING_TYPE_UNSPECIFIED int32 = -1
    public const LLAMA_POOLING_TYPE_NONE int32 = 0
    public const LLAMA_POOLING_TYPE_MEAN int32 = 1
    public const LLAMA_POOLING_TYPE_CLS int32 = 2
    public const LLAMA_POOLING_TYPE_LAST int32 = 3
    public const LLAMA_POOLING_TYPE_RANK int32 = 4

    // enum llama_attention_type values from llama.h (b13696).
    public const LLAMA_ATTENTION_TYPE_UNSPECIFIED int32 = -1
    public const LLAMA_ATTENTION_TYPE_CAUSAL int32 = 0
    public const LLAMA_ATTENTION_TYPE_NON_CAUSAL int32 = 1

    // ggml_log_level values from ggml.h (b13696).
    public const GGML_LOG_LEVEL_NONE int32 = 0
    public const GGML_LOG_LEVEL_DEBUG int32 = 1
    public const GGML_LOG_LEVEL_INFO int32 = 2
    public const GGML_LOG_LEVEL_WARN int32 = 3
    public const GGML_LOG_LEVEL_ERROR int32 = 4
    public const GGML_LOG_LEVEL_CONT int32 = 5

    private let syncLock object = Object()
    private var cachedHandle nint = IntPtr.Zero
    private var cachedLibraryPath string = ""
    private var backendInitialized bool = false
    private var nativeLogHookInstalled bool = false
    private var cachedGgmlHandle nint = IntPtr.Zero
    private var cachedGgmlBaseHandle nint = IntPtr.Zero
    private var nativeDir string = ""
    private var loadedExtraBackends System.Collections.Generic.Dictionary[string, string] =
    System.Collections.Generic.Dictionary[string, string](StringComparer.OrdinalIgnoreCase)
    private var nativeLogCallbackDelegate LlamaLogCallback? = nil
    private var nativeLogCallbackPtr nint = IntPtr.Zero
    private var resolverRegistered bool = RegisterResolver()

    // True once libllama has been loaded into the current process.
    public prop IsLoaded bool -> cachedHandle != IntPtr.Zero

    // True while the native llama_log_set / ggml_log_set hook is installed.
    internal prop IsNativeLogHookInstalled bool {
        get {
            lock syncLock {
                return nativeLogHookInstalled
            }
        }
    }

    private func EnsureNativeLogCallbackRooted() nint {
        if nativeLogCallbackPtr != IntPtr.Zero {
            return nativeLogCallbackPtr
        }
        let cb LlamaLogCallback = (level int32, text nint, userData nint) ->
        LlamaCppInterop.NativeLogCallbackHandler(level, text, userData)
        nativeLogCallbackDelegate = cb
        nativeLogCallbackPtr = Marshal.GetFunctionPointerForDelegate(cb)
        return nativeLogCallbackPtr
    }

    private func NativeLogCallbackHandler(level int32, text nint, userData nint) {
        try {
            if text == IntPtr.Zero {
                return
            }
            let message = Marshal.PtrToStringUTF8(text) ?? ""
            if message.Length == 0 {
                return
            }
            LlamaLogDispatcher.HandleNativeLog(level, message)
        } catch (Exception) {
            // Never allow managed exceptions to cross the C ABI boundary.

        }
    }

    // Installs the process-lifetime native log callback on llama.cpp and ggml-base so native
    // diagnostics route through LlamaLogDispatcher instead of writing to stderr.
    public func InstallNativeLogHook() {
        EnsureResolver()
        lock syncLock {
            if cachedHandle == IntPtr.Zero {
                return
            }
            if nativeLogHookInstalled {
                return
            }
            let cbPtr = EnsureNativeLogCallbackRooted()
            try {
                ggml_log_set(cbPtr, IntPtr.Zero)
            } catch (DllNotFoundException) { } catch (EntryPointNotFoundException) { }
            try {
                llama_log_set(cbPtr, IntPtr.Zero)
                nativeLogHookInstalled = true
            } catch (DllNotFoundException) { } catch (EntryPointNotFoundException) { }
        }
    }

    // Restores llama.cpp and ggml-base default stderr log callbacks when no logger or stderr
    // suppression is active.
    public func UninstallNativeLogHook() {
        lock syncLock {
            if cachedHandle == IntPtr.Zero || !nativeLogHookInstalled {
                return
            }
            try {
                llama_log_set(IntPtr.Zero, IntPtr.Zero)
            } catch (DllNotFoundException) { } catch (EntryPointNotFoundException) { }
            try {
                ggml_log_set(IntPtr.Zero, IntPtr.Zero)
            } catch (DllNotFoundException) { } catch (EntryPointNotFoundException) { }
            nativeLogHookInstalled = false
        }
    }

    public func EnsureResolver() {
        if !resolverRegistered {
            resolverRegistered = RegisterResolver()
        }
    }

    private func RegisterResolver() bool {
        try {
            NativeLibrary.SetDllImportResolver(
                typeof(LlamaCppInterop).Assembly,
                (libraryName, assembly, searchPath) -> {
                    if libraryName == "llama" {
                        return TryLoadLlamaLibrary()
                    }
                    if libraryName == "ggml" {
                        return TryLoadGgmlLibrary()
                    }
                    if libraryName == "ggml-base" {
                        return TryLoadGgmlBaseLibrary()
                    }
                    return IntPtr.Zero
                }
            )
        } catch (Exception) {
            // Ignore if a resolver was already registered on this assembly.

        }
        return true
    }

    public func TryLoadLlamaLibrary(explicitConfiguration bool = false, explicitLibraryPath string? = nil) nint {
        if explicitConfiguration {
            if let libPath = explicitLibraryPath && libPath.Length > 0 {
                if !Path.IsPathFullyQualified(libPath) {
                    throw ArgumentException(
                        "Explicit configuration requires an absolute NativeLibraryPath (got '$libPath').",
                        "nativeLibraryPath"
                    )
                }
                if !File.Exists(libPath) {
                    return IntPtr.Zero
                }
            }
        }

        if cachedHandle != IntPtr.Zero {
            if explicitConfiguration {
                if let libPath = explicitLibraryPath && libPath.Length > 0 {
                    let fullRequested = Path.GetFullPath(libPath)
                    if cachedLibraryPath.Length > 0 && !String.Equals(
                        cachedLibraryPath,
                        fullRequested,
                        StringComparison.OrdinalIgnoreCase
                    ) {
                        return IntPtr.Zero
                    }
                }
            }
            return cachedHandle
        }

        lock syncLock {
            if cachedHandle != IntPtr.Zero {
                if explicitConfiguration {
                    if let libPath = explicitLibraryPath && libPath.Length > 0 {
                        let fullRequested = Path.GetFullPath(libPath)
                        if cachedLibraryPath.Length > 0 && !String.Equals(
                            cachedLibraryPath,
                            fullRequested,
                            StringComparison.OrdinalIgnoreCase
                        ) {
                            return IntPtr.Zero
                        }
                    }
                }
                return cachedHandle
            }

            if let explicitLib = explicitLibraryPath && explicitLib.Length > 0 {
                if NativeLibrary.TryLoad(explicitLib, out let explicitHandle) && explicitHandle != IntPtr.Zero {
                    cachedHandle = explicitHandle
                    cachedLibraryPath = Path.GetFullPath(explicitLib)
                    nativeDir = Path.GetDirectoryName(cachedLibraryPath) ?? ""
                    return cachedHandle
                }
                return IntPtr.Zero
            }

            if !explicitConfiguration {
                let envOverride = Environment.GetEnvironmentVariable("CIDER_LLAMA_LIB")
                if let customLib = envOverride && customLib.Length > 0 {
                    if NativeLibrary.TryLoad(customLib, out let customHandle) && customHandle != IntPtr.Zero {
                        cachedHandle = customHandle
                        cachedLibraryPath = Path.GetFullPath(customLib)
                        nativeDir = Path.GetDirectoryName(cachedLibraryPath) ?? ""
                        return cachedHandle
                    }
                }
            }

            let rid = GetCurrentRid()
            let libFileNames = GetPlatformLlamaFileNames()

            // 1. Check bundled runtimes/<rid>/native/ next to the executing assembly / app base directory
            let baseDir = AppContext.BaseDirectory
            if rid.Length > 0 && baseDir.Length > 0 {
                let runtimeDir = Path.Combine(baseDir, "runtimes", rid, "native")
                let h1 = TryLoadFromRuntimeDirectory(runtimeDir, libFileNames)
                if h1 != IntPtr.Zero {
                    cachedHandle = h1
                    return cachedHandle
                }
            }

            // 2. Check AppContext.BaseDirectory directly
            if baseDir.Length > 0 {
                let h2 = TryLoadFromRuntimeDirectory(baseDir, libFileNames)
                if h2 != IntPtr.Zero {
                    cachedHandle = h2
                    return cachedHandle
                }
            }

            if explicitConfiguration {
                // In explicit mode, never consult NUGET_PACKAGES, ~/.nuget/packages, or ambient system paths.
                return IntPtr.Zero
            }

            // 3. Check restored Cider.Native.Runtime.<rid> package in ~/.nuget/packages
            if rid.Length > 0 {
                let nugetHandle = TryLoadFromNuGetCache(rid, libFileNames)
                if nugetHandle != IntPtr.Zero {
                    cachedHandle = nugetHandle
                    return cachedHandle
                }
            }

            // 4. Check standard host system paths
            let candidates = []string{
                "/opt/homebrew/lib/libllama.dylib",
                "/opt/homebrew/opt/llama.cpp/lib/libllama.dylib",
                "/usr/local/lib/libllama.dylib",
                "/usr/local/lib/libllama.so",
                "/usr/lib/libllama.so",
                "libllama.1.dylib",
                "libllama.dylib",
                "libllama.so.1",
                "libllama.so",
                "llama.dll"
            }

            for candidate in candidates {
                if NativeLibrary.TryLoad(candidate, out let handle) && handle != IntPtr.Zero {
                    cachedHandle = handle
                    return cachedHandle
                }
            }

            if NativeLibrary.TryLoad("llama", typeof(LlamaCppInterop).Assembly, nil, out let fallbackHandle) &&
                fallbackHandle != IntPtr.Zero {
                cachedHandle = fallbackHandle
                return cachedHandle
            }

            return IntPtr.Zero
        }
    }

    // Resolves libggml from the same directory as libllama so that backend plugins can be registered.
    private func TryLoadGgmlLibrary() nint {
        if cachedGgmlHandle != IntPtr.Zero {
            return cachedGgmlHandle
        }
        // Make sure libllama (and therefore nativeDir) has been resolved first.
        TryLoadLlamaLibrary()

        lock syncLock {
            if cachedGgmlHandle != IntPtr.Zero {
                return cachedGgmlHandle
            }
            if nativeDir.Length > 0 {
                let ggmlNames = []string{
                    "libggml.so.1",
                    "libggml.so.0",
                    "libggml.1.dylib",
                    "libggml.0.dylib",
                    "libggml.dylib",
                    "libggml.so",
                    "ggml.dll"
                }
                for name in ggmlNames {
                    let fullPath = Path.Combine(nativeDir, name)
                    if File.Exists(fullPath) && NativeLibrary.TryLoad(fullPath, out let handle) &&
                        handle != IntPtr.Zero {
                        cachedGgmlHandle = handle
                        return cachedGgmlHandle
                    }
                }
            }
            return IntPtr.Zero
        }
    }

    // Resolves libggml-base (device and registry accessors such as ggml_backend_dev_name live there;
    // Windows' GetProcAddress does not search a DLL's dependencies, so they cannot be bound via ggml.dll).
    private func TryLoadGgmlBaseLibrary() nint {
        if cachedGgmlBaseHandle != IntPtr.Zero {
            return cachedGgmlBaseHandle
        }
        TryLoadLlamaLibrary()

        lock syncLock {
            if cachedGgmlBaseHandle != IntPtr.Zero {
                return cachedGgmlBaseHandle
            }
            if nativeDir.Length > 0 {
                let names = []string{
                    "libggml-base.so.1",
                    "libggml-base.so.0",
                    "libggml-base.1.dylib",
                    "libggml-base.0.dylib",
                    "libggml-base.dylib",
                    "libggml-base.so",
                    "ggml-base.dll"
                }
                for name in names {
                    let fullPath = Path.Combine(nativeDir, name)
                    if File.Exists(fullPath) && NativeLibrary.TryLoad(fullPath, out let handle) &&
                        handle != IntPtr.Zero {
                        cachedGgmlBaseHandle = handle
                        return cachedGgmlBaseHandle
                    }
                }
            }
            return IntPtr.Zero
        }
    }

    // Directory libllama was loaded from ("" when it came from a system search path).
    public prop NativeDirectory string -> nativeDir

    internal func RuntimeIdentity() LlamaRuntimeIdentity {
        EnsureBackendInitialized()
        lock syncLock {
            let llama = cachedHandle
            // Unix export lookup follows libllama's dependencies; Windows needs loaded DLL handles.
            let ggml = NativeRuntimeInspector.LoadedWindowsModule("ggml.dll")
            let ggmlBase = NativeRuntimeInspector.LoadedWindowsModule("ggml-base.dll")
            let llamaVersion = NativeRuntimeInspector.ExportAddress(llama, IntPtr.Zero, "llama_version")
            let ggmlVersion = NativeRuntimeInspector.ExportAddress(llama, ggmlBase, "ggml_version")
            let ggmlCommit = NativeRuntimeInspector.ExportAddress(llama, ggmlBase, "ggml_commit")
            let llamaSymbol = NativeRuntimeInspector.ExportAddress(llama, IntPtr.Zero, "llama_backend_init")
            let ggmlSymbol = NativeRuntimeInspector.ExportAddress(llama, ggml, "ggml_backend_load_all")
            let baseSymbol = if ggmlVersion != IntPtr.Zero {
                ggmlVersion
            } else {
                NativeRuntimeInspector.ExportAddress(llama, ggmlBase, "ggml_backend_reg_name")
            }
            let commit = NativeRuntimeInspector.ExportString(ggmlCommit)
            let llamaPath = NativeRuntimeInspector.ModulePath(llamaSymbol)
            let backends = System.Collections.Generic.List[LlamaRuntimeBackendIdentity]()
            // The registry accessors live in ggml, while ggml_backend_reg_name lives in ggml-base.
            let regCount = NativeRuntimeInspector.ExportAddress(llama, ggml, "ggml_backend_reg_count")
            let regGet = NativeRuntimeInspector.ExportAddress(llama, ggml, "ggml_backend_reg_get")
            let regName = NativeRuntimeInspector.ExportAddress(llama, ggmlBase, "ggml_backend_reg_name")
            let registryAvailable = regCount != IntPtr.Zero && regGet != IntPtr.Zero && regName != IntPtr.Zero
            if registryAvailable {
                let countCall = Marshal.GetDelegateForFunctionPointer[NativeBackendRegCountExport](regCount)
                let getCall = Marshal.GetDelegateForFunctionPointer[NativeBackendRegGetExport](regGet)
                let nameCall = Marshal.GetDelegateForFunctionPointer[NativeBackendRegNameExport](regName)
                let count = countCall()
                for var i nuint = 0; i < count; i++ {
                    let reg = getCall(i)
                    if reg == IntPtr.Zero {
                        continue
                    }
                    let namePtr = nameCall(reg)
                    let name = if namePtr != IntPtr.Zero {
                        Marshal.PtrToStringUTF8(namePtr) ?? ""
                    } else {
                        ""
                    }
                    let path = NativeRuntimeInspector.ModulePath(namePtr) ?? NativeRuntimeInspector.ModulePath(reg)
                    backends.Add(LlamaRuntimeBackendIdentity(name, path))
                }
            }
            return LlamaRuntimeIdentity(
                EXPECTED_LLAMA_RELEASE,
                NativeRuntimeInspector.ExportString(llamaVersion),
                NativeRuntimeInspector.KnownLlamaBuild(commit),
                NativeRuntimeInspector.ExportString(ggmlVersion),
                commit,
                llamaPath,
                NativeRuntimeInspector.ModulePath(ggmlSymbol),
                NativeRuntimeInspector.ModulePath(baseSymbol),
                registryAvailable,
                backends.ToArray()
            )
        }
    }

    // Registers dynamically loadable ggml backends (CPU, Metal, Vulkan, ...).
    // In explicit mode, loads backends individually via ggml_backend_load(path) instead of
    // ggml_backend_load_all_from_path so llama.cpp never calls getenv("GGML_BACKEND_PATH").
    private func LoadGgmlBackends(explicitConfiguration bool) {
        if explicitConfiguration {
            LoadGgmlBackendsExplicit(nativeDir)
            return
        }
        try {
            if nativeDir.Length > 0 {
                let dirPtr = Marshal.StringToCoTaskMemUTF8(nativeDir)
                try {
                    ggml_backend_load_all_from_path(dirPtr)
                } finally {
                    Marshal.FreeCoTaskMem(dirPtr)
                }
            } else {
                ggml_backend_load_all()
            }
        } catch (DllNotFoundException) {
            // libggml is not resolvable separately; backends are expected to be linked into libllama.

        } catch (EntryPointNotFoundException) {
            // Older ggml builds without dynamic backend loading.

        }
    }

    private func BackendFamilies()[]string -> []string{
        "blas",
        "zendnn",
        "cann",
        "cuda",
        "hip",
        "metal",
        "rpc",
        "sycl",
        "vulkan",
        "virtgpu",
        "opencl",
        "hexagon",
        "musa",
        "openvino",
        "cpu"
    }

    // Discovers the best compatible ggml backend shared library per backend family in dir, using
    // ggml_backend_score() when multiple ISA variants exist (e.g. libggml-cpu-*.so). Never reads
    // GGML_BACKEND_PATH. Used for bundled runtime directories where unavailable optional backends
    // (such as Vulkan on a headless host) should be skipped cleanly.
    internal func DiscoverBestBackendPaths(dir string)[]string {
        let (selected, _, _) = DiscoverBackendPathsWithDiagnostics(dir)
        return selected
    }

    // Discovers ggml backend modules in dir while preserving candidate paths and loader/score
    // diagnostics for any backend family where all candidates failed (so explicit directory loads
    // never silently drop a failing backend family or misreport it as "not found", while still
    // skipping unsupported ISA variants when another candidate in the same family succeeds).
    internal func DiscoverBackendPathsWithDiagnostics(dir string)(
        selectedPaths[]string,
        familyFailures[]string,
        matchedCandidateCount int32
    ) {
        let selected = System.Collections.Generic.List[string]()
        let failures = System.Collections.Generic.List[string]()
        var totalMatched int32 = 0
        if dir.Length == 0 || !Directory.Exists(dir) {
            return (selected.ToArray(), failures.ToArray(), 0)
        }

        let files = Directory.GetFiles(dir)
        Array.Sort(files, StringComparer.OrdinalIgnoreCase)

        for family in BackendFamilies() {
            let candidates = System.Collections.Generic.List[string]()
            for fullPath in files {
                let fileName = Path.GetFileName(fullPath)
                if IsBackendModuleForFamily(fileName, family) {
                    candidates.Add(fullPath)
                }
            }
            if candidates.Count == 0 {
                continue
            }
            totalMatched = totalMatched + candidates.Count
            if candidates.Count == 1 {
                selected.Add(candidates[0])
                continue
            }

            var bestPath string? = nil
            var bestScore int32 = 0
            let candidateDiags = System.Collections.Generic.List[string]()
            for candidate in candidates {
                let (score, diag) = ProbeBackendCandidate(candidate)
                if score > bestScore {
                    bestScore = score
                    bestPath = candidate
                }
                if score <= 0 && diag.Length > 0 {
                    candidateDiags.Add("'$candidate': $diag")
                }
            }
            if let winner = bestPath {
                selected.Add(winner)
            } else {
                let detail = if candidateDiags.Count > 0 {
                    String.Join("; ", candidateDiags)
                } else {
                    String.Join(", ", candidates)
                }
                failures.Add("backend family '$family' had ${candidates.Count} candidate(s) and none loaded ($detail)")
            }
        }
        return (selected.ToArray(), failures.ToArray(), totalMatched)
    }

    internal func IsBackendModuleForFamily(fileName string, family string) bool {
        let lower = fileName.ToLowerInvariant()
        if RuntimeInformation.IsOSPlatform(OSPlatform.Windows) {
            return lower == "ggml-$family.dll" || (lower.StartsWith("ggml-$family-") && lower.EndsWith(".dll"))
        }
        if RuntimeInformation.IsOSPlatform(OSPlatform.OSX) {
            return lower == "libggml-$family.dylib" ||
                lower == "libggml-$family.1.dylib" ||
                (lower.StartsWith("libggml-$family-") && lower.EndsWith(".dylib"))
        }
        return lower == "libggml-$family.so" ||
            lower == "libggml-$family.so.1" ||
            (lower.StartsWith("libggml-$family-") && lower.EndsWith(".so"))
    }

    private func ProbeBackendCandidate(modulePath string)(score int32, diagnostic string) {
        var handle nint = IntPtr.Zero
        try {
            handle = NativeLibrary.Load(modulePath)
        } catch (ex Exception) {
            return (0, ex.Message)
        }
        try {
            if !NativeLibrary.TryGetExport(handle, "ggml_backend_init", out let initPtr) || initPtr == IntPtr.Zero {
                return (0, "missing required export 'ggml_backend_init'")
            }
            if NativeLibrary.TryGetExport(handle, "ggml_backend_score", out let scorePtr) && scorePtr != IntPtr.Zero {
                let scoreFn = Marshal.GetDelegateForFunctionPointer[GgmlBackendScoreCallback](scorePtr)
                let score = scoreFn()
                if score <= 0 {
                    return (0, "ggml_backend_score() returned $score (unsupported or no compatible device/driver)")
                }
                return (score, "")
            }
            return (1, "")
        } catch (ex Exception) {
            return (0, ex.Message)
        } finally {
            NativeLibrary.Free(handle)
        }
    }

    private func LoadGgmlBackendsExplicit(dir string) {
        let modulePaths = DiscoverBestBackendPaths(dir)
        for path in modulePaths {
            TryLoadSingleGgmlBackend(path)
        }
    }

    private func LoadExtraGgmlBackends(extraBackendPaths[]?string, explicitConfiguration bool)[]string {
        let loaded = System.Collections.Generic.List[string]()
        guard let paths = extraBackendPaths else {
            return loaded.ToArray()
        }
        for rawPath in paths {
            let names = LoadValidatedBackendPath(rawPath, explicitConfiguration)
            for name in names {
                loaded.Add(name)
            }
        }
        return loaded.ToArray()
    }

    internal func LoadValidatedBackendPath(rawPath string, explicitConfiguration bool)[]string {
        if string.IsNullOrWhiteSpace(rawPath) {
            throw ArgumentException("ExtraBackendPaths must not contain empty paths.", "extraBackendPaths")
        }
        let trimmed = rawPath.Trim()
        if explicitConfiguration && !Path.IsPathFullyQualified(trimmed) {
            throw ArgumentException(
                "Explicit configuration requires absolute paths in ExtraBackendPaths (got '$trimmed').",
                "extraBackendPaths"
            )
        }
        let fullPath = Path.GetFullPath(trimmed)

        if Directory.Exists(fullPath) {
            let (discovered, familyFailures, matchedCount) = DiscoverBackendPathsWithDiagnostics(fullPath)
            if matchedCount == 0 {
                throw FileNotFoundException(
                    "No ggml backend module (for example libggml-cuda.so or ggml-cuda.dll from ggml-org/llama.cpp $EXPECTED_LLAMA_RELEASE) was found in directory '$fullPath'.",
                    fullPath
                )
            }
            if familyFailures.Length > 0 {
                throw InvalidOperationException(
                    "Failed to load explicit ggml backend module(s) from directory '$fullPath': ${String.Join(" | ", familyFailures)}. Ensure the modules and their runtime dependencies (for CUDA: libcudart/libcublas on LD_LIBRARY_PATH or cudart64/cublas64 on PATH) come from the matching ggml-org/llama.cpp $EXPECTED_LLAMA_RELEASE release."
                )
            }
            let names = System.Collections.Generic.List[string]()
            for modPath in discovered {
                names.Add(LoadValidatedSingleGgmlBackend(modPath))
            }
            return names.ToArray()
        }

        if !File.Exists(fullPath) {
            throw FileNotFoundException(
                "Explicit ggml backend module not found at '$fullPath'. Supply a matching backend module from ggml-org/llama.cpp $EXPECTED_LLAMA_RELEASE (for example libggml-cuda.so on Linux or ggml-cuda.dll on Windows).",
                fullPath
            )
        }
        return []string{LoadValidatedSingleGgmlBackend(fullPath)}
    }

    internal func ProbeBackendModuleBeforeLoad(fullPath string) {
        var handle nint = IntPtr.Zero
        try {
            handle = NativeLibrary.Load(fullPath)
        } catch (ex Exception) {
            throw InvalidOperationException(
                "Failed to load explicit ggml backend module '$fullPath': ${ex.Message}. Ensure the module and its runtime dependencies (for CUDA: libcudart/libcublas on LD_LIBRARY_PATH or cudart64/cublas64 on PATH) come from the matching ggml-org/llama.cpp $EXPECTED_LLAMA_RELEASE release.",
                ex
            )
        }
        try {
            if !NativeLibrary.TryGetExport(handle, "ggml_backend_init", out let initPtr) || initPtr == IntPtr.Zero {
                throw InvalidOperationException(
                    "Explicit ggml backend module '$fullPath' is not a compatible ggml backend plugin (missing required export 'ggml_backend_init'). Supply a backend module built from ggml-org/llama.cpp $EXPECTED_LLAMA_RELEASE (GGML_BACKEND_API_VERSION $EXPECTED_GGML_BACKEND_API_VERSION)."
                )
            }
            if NativeLibrary.TryGetExport(handle, "ggml_backend_score", out let scorePtr) && scorePtr != IntPtr.Zero {
                let scoreFn = Marshal.GetDelegateForFunctionPointer[GgmlBackendScoreCallback](scorePtr)
                let score = scoreFn()
                if score == 0 {
                    throw InvalidOperationException(
                        "Explicit ggml backend module '$fullPath' reported ggml_backend_score() == 0 (backend unsupported or no compatible device/driver available on this machine). Verify the GPU driver and matching ggml-org/llama.cpp $EXPECTED_LLAMA_RELEASE runtime libraries."
                    )
                }
            }
        } finally {
            NativeLibrary.Free(handle)
        }
    }

    internal func DiagnoseBackendLoadFailure(fullPath string) string {
        var handle nint = IntPtr.Zero
        try {
            handle = NativeLibrary.Load(fullPath)
        } catch (ex Exception) {
            return ex.Message
        }
        try {
            if !NativeLibrary.TryGetExport(handle, "ggml_backend_init", out let initPtr) || initPtr == IntPtr.Zero {
                return "missing required export 'ggml_backend_init'"
            }
            let initFn = Marshal.GetDelegateForFunctionPointer[GgmlBackendInitCallback](initPtr)
            let regPtr = initFn()
            if regPtr == IntPtr.Zero {
                return "ggml_backend_init() returned NULL (no compatible device or driver initialized)"
            }
            let apiVersion = Marshal.ReadInt32(regPtr)
            if apiVersion != EXPECTED_GGML_BACKEND_API_VERSION {
                return "incompatible ggml backend API version $apiVersion (expected $EXPECTED_GGML_BACKEND_API_VERSION for ggml-org/llama.cpp $EXPECTED_LLAMA_RELEASE)"
            }
            return "ggml_backend_load rejected the module despite API version $apiVersion"
        } catch (ex Exception) {
            return ex.Message
        } finally {
            NativeLibrary.Free(handle)
        }
    }

    internal func ValidateLoadedBackendApiVersion(
        fullPath string,
        reg nint,
        apiVersion int32,
        unloadAction(nint) -> void
    ) {
        if apiVersion == EXPECTED_GGML_BACKEND_API_VERSION {
            return
        }
        try {
            unloadAction(reg)
        } catch (DllNotFoundException) { } catch (EntryPointNotFoundException) { }
        let message = "Explicit ggml backend module '$fullPath' has incompatible ggml backend API version $apiVersion (expected $EXPECTED_GGML_BACKEND_API_VERSION for ggml-org/llama.cpp $EXPECTED_LLAMA_RELEASE) and was unloaded. Supply a matching backend module and runtime from ggml-org/llama.cpp $EXPECTED_LLAMA_RELEASE."
        LlamaLogDispatcher.EmitCiderDiagnostic(CiderLogLevel.Error, "Cider.Native", message, nil, true)
        throw InvalidOperationException(message)
    }

    internal func IsExtraBackendCached(fullPath string) bool -> loadedExtraBackends.ContainsKey(fullPath)

    private func LoadValidatedSingleGgmlBackend(fullPath string) string {
        if loadedExtraBackends.TryGetValue(fullPath, out let existingName) {
            return existingName
        }

        ProbeBackendModuleBeforeLoad(fullPath)

        let reg = TryLoadSingleGgmlBackend(fullPath)
        if reg == IntPtr.Zero {
            let reason = DiagnoseBackendLoadFailure(fullPath)
            throw InvalidOperationException(
                "Failed to register explicit ggml backend module '$fullPath': $reason. Supply a matching backend module from ggml-org/llama.cpp $EXPECTED_LLAMA_RELEASE."
            )
        }

        let apiVersion = Marshal.ReadInt32(reg)
        ValidateLoadedBackendApiVersion(fullPath, reg, apiVersion, r -> ggml_backend_unload(r))

        var regName = ""
        try {
            let namePtr = ggml_backend_reg_name(reg)
            if namePtr != IntPtr.Zero {
                regName = Marshal.PtrToStringUTF8(namePtr) ?? ""
            }
        } catch (Exception) { }
        loadedExtraBackends[fullPath] = regName
        LlamaLogDispatcher.EmitCiderDiagnostic(
            CiderLogLevel.Info,
            "Cider.Native",
            "Loaded explicit ggml backend '$regName' (API v$apiVersion) from '$fullPath'",
            nil,
            true
        )
        return regName
    }

    private func TryLoadSingleGgmlBackend(modulePath string) nint {
        try {
            let pathPtr = Marshal.StringToCoTaskMemUTF8(modulePath)
            try {
                return ggml_backend_load(pathPtr)
            } finally {
                Marshal.FreeCoTaskMem(pathPtr)
            }
        } catch (DllNotFoundException) {
            return IntPtr.Zero
        } catch (EntryPointNotFoundException) {
            return IntPtr.Zero
        }
    }

    internal func ResolveRid(
        isOsx bool,
        isLinux bool,
        isWindows bool,
        arch Architecture,
        runtimeIdentifier string,
        isMuslProcess bool
    ) string {
        let archStr = switch arch {
            case Architecture.Arm64: "arm64"
            case Architecture.X64: "x64"
            default: ""
        }
        if archStr.Length == 0 {
            return ""
        }
        if isOsx {
            return if arch == Architecture.Arm64 {
                "osx-arm64"
            } else {
                ""
            }
        }
        if isLinux {
            let ridLower = (runtimeIdentifier ?? "").Trim().ToLowerInvariant()
            if isMuslProcess || ridLower.StartsWith("linux-musl") || ridLower.StartsWith("alpine") {
                return "linux-musl-$archStr"
            }
            return "linux-$archStr"
        }
        if isWindows {
            return "win-$archStr"
        }
        return ""
    }

    internal func IsCurrentProcessMusl() bool {
        if !RuntimeInformation.IsOSPlatform(OSPlatform.Linux) {
            return false
        }
        let rid = (RuntimeInformation.RuntimeIdentifier ?? "").Trim().ToLowerInvariant()
        if rid.StartsWith("linux-musl") || rid.StartsWith("alpine") {
            return true
        }
        try {
            if File.Exists("/proc/self/maps") {
                let maps = File.ReadAllText("/proc/self/maps")
                if maps.Contains("ld-musl-") || maps.Contains("libc.musl-") {
                    return true
                }
            }
        } catch (Exception) { }
        return false
    }

    private func GetCurrentRid() string -> ResolveRid(
        RuntimeInformation.IsOSPlatform(OSPlatform.OSX),
        RuntimeInformation.IsOSPlatform(OSPlatform.Linux),
        RuntimeInformation.IsOSPlatform(OSPlatform.Windows),
        RuntimeInformation.ProcessArchitecture,
        RuntimeInformation.RuntimeIdentifier,
        IsCurrentProcessMusl()
    )

    private func GetPlatformLlamaFileNames()[]string {
        if RuntimeInformation.IsOSPlatform(OSPlatform.OSX) {
            return []string{"libllama.1.dylib", "libllama.0.dylib", "libllama.dylib"}
        }
        if RuntimeInformation.IsOSPlatform(OSPlatform.Linux) {
            return []string{"libllama.so.1", "libllama.so.0", "libllama.so"}
        }
        if RuntimeInformation.IsOSPlatform(OSPlatform.Windows) {
            return []string{"llama.dll", "libllama.dll"}
        }
        return []string{"libllama.1.dylib", "libllama.so.1", "llama.dll"}
    }

    private func TryLoadFromRuntimeDirectory(dir string, libFileNames[]string) nint {
        if !Directory.Exists(dir) {
            return IntPtr.Zero
        }

        // Preload sibling ggml libraries when present so OS loaders without @loader_path RPATH resolve them.
        let preloadNames = []string{
            "libomp.dll",
            "ggml-base.dll",
            "ggml-cpu.dll",
            "ggml.dll",
            "libggml-base.so.1",
            "libggml-base.so.0",
            "libggml.so.1",
            "libggml.so.0",
            "libggml-base.1.dylib",
            "libggml-base.0.dylib",
            "libggml.1.dylib",
            "libggml.0.dylib"
        }
        for pName in preloadNames {
            let pPath = Path.Combine(dir, pName)
            if File.Exists(pPath) {
                NativeLibrary.TryLoad(pPath, out let _)
            }
        }

        for libName in libFileNames {
            let fullPath = Path.Combine(dir, libName)
            if File.Exists(fullPath) {
                if NativeLibrary.TryLoad(fullPath, out let handle) && handle != IntPtr.Zero {
                    cachedLibraryPath = Path.GetFullPath(fullPath)
                    nativeDir = dir
                    return handle
                }
            }
        }
        return IntPtr.Zero
    }

    private func TryLoadFromNuGetCache(rid string, libFileNames[]string) nint {
        var packagesRoot = Environment.GetEnvironmentVariable("NUGET_PACKAGES") ?? ""
        if packagesRoot.Length == 0 {
            let home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile)
            if home.Length > 0 {
                packagesRoot = Path.Combine(home, ".nuget", "packages")
            }
        }
        if packagesRoot.Length == 0 || !Directory.Exists(packagesRoot) {
            return IntPtr.Zero
        }

        let pkgDir = Path.Combine(packagesRoot, "cider.native.runtime.$rid")
        if !Directory.Exists(pkgDir) {
            return IntPtr.Zero
        }

        try {
            let versionDirs = Directory.GetDirectories(pkgDir)
            Array.Sort(versionDirs)
            var idx = versionDirs.Length - 1
            while idx >= 0 {
                let nativeDir = Path.Combine(versionDirs[idx], "runtimes", rid, "native")
                let h = TryLoadFromRuntimeDirectory(nativeDir, libFileNames)
                if h != IntPtr.Zero {
                    return h
                }
                idx = idx - 1
            }
        } catch (Exception) {
            return IntPtr.Zero
        }
        return IntPtr.Zero
    }

    // Safely checks whether libllama can be dynamically loaded on the current machine.
    public func IsAvailable(explicitConfiguration bool = false, explicitLibraryPath string? = nil) bool {
        EnsureResolver()
        return TryLoadLlamaLibrary(explicitConfiguration, explicitLibraryPath) != IntPtr.Zero
    }

    // Ensures llama_backend_init() has been called once in the current process.
    // Throws before any P/Invoke when libllama cannot be loaded (preventing the parameterless
    // DllImportResolver from falling back to ambient CIDER_LLAMA_LIB / NuGet / system paths), and
    // installs the native log callback BEFORE loading ggml backends or calling llama_backend_init
    // whenever a logger is attached or explicit/stderr-suppressed mode is requested.
    public func EnsureBackendInitialized(
        explicitConfiguration bool = false,
        explicitLibraryPath string? = nil,
        extraBackendPaths[]?string = nil,
        suppressStderr bool = false
    ) {
        EnsureResolver()
        let handle = TryLoadLlamaLibrary(explicitConfiguration, explicitLibraryPath)
        RequireLoadedHandle(handle, explicitConfiguration, explicitLibraryPath)
        LlamaLogDispatcher.ReconcileNativeHook(suppressStderr || explicitConfiguration)
        RunUnderSyncLockWithDeferredLogs(
            () -> {
                if !backendInitialized {
                    LoadGgmlBackends(explicitConfiguration)
                    llama_backend_init()
                    backendInitialized = true
                }
                LoadExtraGgmlBackends(extraBackendPaths, explicitConfiguration)
            }
        )
    }

    // Explicitly validates and loads one or more external ggml backend modules or directories
    // (such as a user-supplied CUDA module from ggml-org/llama.cpp b13696), returning the
    // registered backend names.
    public func LoadExplicitBackendModules(paths[]string, explicitConfiguration bool = false)[]string {
        EnsureResolver()
        let handle = TryLoadLlamaLibrary(explicitConfiguration, nil)
        RequireLoadedHandle(handle, explicitConfiguration, nil)
        LlamaLogDispatcher.ReconcileNativeHook(explicitConfiguration)
        var loaded = []string{}
        RunUnderSyncLockWithDeferredLogs(
            () -> {
                if !backendInitialized {
                    LoadGgmlBackends(explicitConfiguration)
                    llama_backend_init()
                    backendInitialized = true
                }
                loaded = LoadExtraGgmlBackends(paths, explicitConfiguration)
            }
        )
        return loaded
    }

    // Executes native init work under syncLock. Because LlamaLogDispatcher delivers all native log
    // entries asynchronously on its dedicated background worker thread, no user callback ever runs
    // under syncLock; FlushNativeLogs() drains queued init entries after syncLock is released.
    internal func RunUnderSyncLockWithDeferredLogs(work() -> void) {
        try {
            lock syncLock {
                work()
            }
        } finally {
            LlamaLogDispatcher.FlushNativeLogs()
        }
    }

    internal func RequireLoadedHandle(handle nint, explicitConfiguration bool, explicitLibraryPath string?) {
        if handle != IntPtr.Zero {
            if !NativeLibrary.TryGetExport(handle, "llama_model_n_embd_nextn", out let _) {
                throw NotSupportedException("Incompatible libllama: Cider requires the $EXPECTED_LLAMA_RELEASE ABI.")
            }
            return
        }
        if explicitConfiguration {
            let target = if let p = explicitLibraryPath && p.Length > 0 {
                " at explicit path '$p'"
            } else {
                " from bundled application runtime directories"
            }
            throw DllNotFoundException(
                "Explicit configuration failed to load libllama$target (ambient CIDER_LLAMA_LIB, NuGet cache, and system library search are disabled)."
            )
        }
        throw DllNotFoundException("libllama native library is not available on this machine")
    }

    // C bool returns are declared as uint8 (compare with 0): G# 0.5.698 does not emit
    // `@return: MarshalAs(UnmanagedType.U1)`, so a bool return would be marshalled as a 4-byte
    // Win32 BOOL and read garbage from the upper bytes of the return register.

    @DllImport("ggml", CallingConvention: CallingConvention.Cdecl)
    public func ggml_backend_load_all();

    @DllImport("ggml", CallingConvention: CallingConvention.Cdecl)
    public func ggml_backend_load_all_from_path(dirPath nint);

    @DllImport("ggml", CallingConvention: CallingConvention.Cdecl)
    public func ggml_backend_dev_count() nuint;

    @DllImport("ggml", CallingConvention: CallingConvention.Cdecl)
    public func ggml_backend_dev_get(index nuint) nint;

    @DllImport("ggml", CallingConvention: CallingConvention.Cdecl)
    public func ggml_backend_reg_count() nuint;

    @DllImport("ggml", CallingConvention: CallingConvention.Cdecl)
    public func ggml_backend_reg_get(index nuint) nint;

    // Returns the registered backend, or NULL when the module cannot be loaded.
    @DllImport("ggml", CallingConvention: CallingConvention.Cdecl)
    public func ggml_backend_load(path nint) nint;

    // Unloads a dynamically loaded backend and removes it from the ggml registry.
    @DllImport("ggml", CallingConvention: CallingConvention.Cdecl)
    public func ggml_backend_unload(reg nint);

    // ggml_backend_dev_type: 0 = CPU, 1 = GPU, 2 = integrated GPU, 3 = accelerator, 4 = meta.
    @DllImport("ggml-base", CallingConvention: CallingConvention.Cdecl)
    public func ggml_backend_dev_type(device nint) int32;

    @DllImport("ggml-base", CallingConvention: CallingConvention.Cdecl)
    public func ggml_backend_dev_name(device nint) nint;

    @DllImport("ggml-base", CallingConvention: CallingConvention.Cdecl)
    public func ggml_backend_dev_description(device nint) nint;

    @DllImport("ggml-base", CallingConvention: CallingConvention.Cdecl)
    public func ggml_backend_dev_memory(device nint, ref free nuint, ref total nuint);

    @DllImport("ggml-base", CallingConvention: CallingConvention.Cdecl)
    public func ggml_backend_dev_backend_reg(device nint) nint;

    @DllImport("ggml-base", CallingConvention: CallingConvention.Cdecl)
    public func ggml_backend_reg_name(reg nint) nint;

    @DllImport("ggml-base", CallingConvention: CallingConvention.Cdecl)
    public func ggml_log_set(logCallback nint, userData nint);

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_log_set(logCallback nint, userData nint);

    // True when a loaded ggml backend exposes a GPU device (llama_supports_gpu_offload also counts RPC).
    public func HasGpuDevice() bool {
        EnsureBackendInitialized()
        let devices = LlamaRuntime.Devices()
        if devices.Length == 0 {
            // The ggml device registry is not queryable (backends linked into a system libllama).
            return LlamaCppInterop.llama_supports_gpu_offload() != uint8(0)
        }
        for device in devices {
            if device.IsGpu {
                return true
            }
        }
        return false
    }

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_backend_init();

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_backend_free();

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_supports_mmap() uint8;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_supports_gpu_offload() uint8;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_model_default_params() LlamaModelParams;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_context_default_params() LlamaContextParams;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_model_load_from_file(path nint, modelParams LlamaModelParams) nint;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_model_free(model nint);

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_init_from_model(model nint, ctxParams LlamaContextParams) nint;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_free(ctx nint);

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_model_get_vocab(model nint) nint;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_vocab_n_tokens(vocab nint) int32;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_model_is_recurrent(model nint) uint8;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_model_is_hybrid(model nint) uint8;

    // Sliding-window size of the model's SWA layers (0 when it has none).
    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_model_n_swa(model nint) int32;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_model_n_embd(model nint) int32;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_model_n_embd_out(model nint) int32;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    internal func llama_model_n_embd_nextn(model nint) int32;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    internal func llama_model_n_layer(model nint) int32;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    internal func llama_model_dflash_variant(model nint) int32;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    internal func llama_model_dflash_selector_top_k(model nint) int32;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    internal func llama_model_target_layer_ids(model nint) nint;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    internal func llama_model_target_layer_ids_n(model nint) uint32;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    internal func llama_vocab_mask(vocab nint) int32;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_model_has_encoder(model nint) uint8;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_model_has_decoder(model nint) uint8;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_pooling_type(ctx nint) int32;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_set_embeddings(ctx nint, @MarshalAs(UnmanagedType.U1) embeddings bool);

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_set_causal_attn(ctx nint, @MarshalAs(UnmanagedType.U1) causalAttn bool);

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_get_causal_attn(ctx nint) uint8;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_encode(ctx nint, batch LlamaBatch) int32;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_get_embeddings(ctx nint) nint;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_get_embeddings_ith(ctx nint, i int32) nint;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_get_embeddings_seq(ctx nint, seqId int32) nint;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_n_batch(ctx nint) uint32;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_n_ubatch(ctx nint) uint32;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_n_seq_max(ctx nint) uint32;

    // Reads the output embedding dimension of a loaded llama_model (preferring llama_model_n_embd_out
    // for deepstack/projected models and falling back to llama_model_n_embd).
    public func ReadModelEmbeddingDimensions(model nint) int32 {
        if model == IntPtr.Zero {
            return 0
        }
        try {
            let embdOut = llama_model_n_embd_out(model)
            if embdOut > 0 {
                return embdOut
            }
        } catch (EntryPointNotFoundException) { }
        return llama_model_n_embd(model)
    }

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_tokenize(
        vocab nint,
        text nint,
        textLen int32,
        tokens nint,
        nTokensMax int32,
        @MarshalAs(UnmanagedType.U1) addSpecial bool,
        @MarshalAs(UnmanagedType.U1) parseSpecial bool
    ) int32;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_get_memory(ctx nint) nint;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_memory_clear(mem nint, @MarshalAs(UnmanagedType.U1) data bool);

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_memory_seq_rm(mem nint, seqId int32, p0 int32, p1 int32) uint8;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_memory_seq_cp(mem nint, seqIdSrc int32, seqIdDst int32, p0 int32, p1 int32);

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_state_seq_get_size(ctx nint, seqId int32) nuint;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_state_seq_get_data(ctx nint, dst nint, size nuint, seqId int32) nuint;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_state_seq_set_data(ctx nint, src nint, size nuint, destSeqId int32) nuint;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_state_seq_get_size_ext(ctx nint, seqId int32, flags uint32) nuint;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_state_seq_get_data_ext(ctx nint, dst nint, size nuint, seqId int32, flags uint32) nuint;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_state_seq_set_data_ext(ctx nint, src nint, size nuint, destSeqId int32, flags uint32) nuint;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_batch_init(nTokens int32, embd int32, nSeqMax int32) LlamaBatch;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_batch_free(batch LlamaBatch);

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_decode(ctx nint, batch LlamaBatch) int32;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_set_abort_callback(ctx nint, abortCallback nint, abortCallbackData nint);

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_synchronize(ctx nint);

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_batch_ext_init(ctx nint) nint;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_batch_ext_free(batch nint);

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_batch_ext_clear(batch nint);

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_batch_ext_add_token(batch nint, seqId int32, tokenId int32) int32;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    internal func llama_batch_ext_add_embd(batch nint, seqId int32, embd LlamaEmbd) int32;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    internal func llama_batch_ext_add_embd_row(batch nint, seqId int32, row int32) int32;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_batch_ext_set_pos(batch nint, idx int32, ref pos int32) uint8;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_batch_ext_set_output_logits(batch nint, idx int32, @MarshalAs(UnmanagedType.U1) value bool) uint8;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_process(ctx nint, processType int32, batch nint) int32;

    // The "state" embedding of entry idx (for an MTP context: the target's hidden state); libllama copies it.
    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_batch_ext_set_embd_state(batch nint, idx int32, embd LlamaEmbd) uint8;

    // Whether the context outputs the hidden states the MTP head takes (h_nextn); masked: only for outputs.
    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_set_embeddings_nextn(
        ctx nint,
        @MarshalAs(UnmanagedType.U1) value bool,
        @MarshalAs(UnmanagedType.U1) masked bool
    );

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_get_embeddings_nextn_ith(ctx nint, i int32) nint;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    internal func llama_get_embeddings_nextn(ctx nint) nint;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    internal func llama_set_embeddings_layer_inp(ctx nint, layer uint32, @MarshalAs(UnmanagedType.U1) value bool);

    // b13696 exports the Qwen4 feature tap from llama-ext.h with C++ linkage, not llama.h's C ABI.
    @DllImport(
        "llama",
        EntryPoint: "_Z35llama_set_embeddings_layer_inp_attnP13llama_contextb",
        CallingConvention: CallingConvention.Cdecl
    )
    private func SetAttentionInputUnix(ctx nint, value uint8) uint8;

    @DllImport(
        "llama",
        EntryPoint: "?llama_set_embeddings_layer_inp_attn@@YA_NPEAUllama_context@@_N@Z",
        CallingConvention: CallingConvention.Cdecl
    )
    private func SetAttentionInputWindows(ctx nint, value uint8) uint8;

    internal func EnableAttentionInput(ctx nint) bool -> if OperatingSystem.IsWindows() {
        SetAttentionInputWindows(ctx, uint8(1)) != uint8(0)
    } else {
        SetAttentionInputUnix(ctx, uint8(1)) != uint8(0)
    }

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    internal func llama_set_embeddings_layer_inp_dev(ctx nint, @MarshalAs(UnmanagedType.U1) value bool);

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    internal func llama_supports_embd_row(ctx nint) uint8;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    internal func llama_get_embeddings_layer_inp(ctx nint, layer uint32) nint;

    // h_nextn rows on the device (bool results as uint8): the target writes the rows of each decode to a device
    // buffer [n_embd, n_batch + n_seq_max] (row n_batch + s is free for the caller), the MTP context reads batch
    // state rows from it (llama_set_ctx_state_src, llama_batch_ext_set_embd_state_row), and only the rows asked
    // for are copied to or from the host.
    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_set_embeddings_nextn_dev(ctx nint, @MarshalAs(UnmanagedType.U1) value bool) uint8;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_get_embeddings_nextn_rows(ctx nint, row0 int64, nRows int64, output nint) uint8;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_set_embeddings_nextn_rows(ctx nint, row0 int64, nRows int64, data nint) uint8;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_set_ctx_state_src(ctx nint, src nint) uint8;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_batch_ext_set_embd_state_row(batch nint, idx int32, row int32) uint8;

    // Recurrent-state snapshots kept per sequence for rollback (llama_context_params.n_rs_seq).
    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_n_rs_seq(ctx nint) uint32;

    // Backend sampling [experimental in llama.h]: attaches a sampler chain that runs in the graph, so only the
    // sampled token is read back (bool result as uint8). Pass smpl = 0 to detach.
    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_set_sampler(ctx nint, seqId int32, smpl nint) uint8;

    // Token sampled by the attached backend sampler for output i (-1 = last); LLAMA_TOKEN_NULL (-1) if none.
    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_get_sampled_token_ith(ctx nint, i int32) int32;

    // Number of trained MTP (NextN) heads in the model (0 when it has none).
    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_model_n_layer_nextn(model nint) int32;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_get_logits_ith(ctx nint, i int32) nint;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_get_logits(ctx nint) nint;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_n_ctx(ctx nint) uint32;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_n_threads(ctx nint) int32;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_n_threads_batch(ctx nint) int32;

    // Reads effective native thread counts from an initialized llama_context, falling back to
    // the configured context-param values if an older system libllama lacks the getters.
    public func ReadContextThreadCounts(ctx nint, fallbackThreads int32, fallbackThreadsBatch int32)(
        threads int32,
        threadsBatch int32
    ) {
        var resolvedThreads = fallbackThreads
        var resolvedThreadsBatch = fallbackThreadsBatch
        if ctx != IntPtr.Zero {
            try {
                let nativeThreads = llama_n_threads(ctx)
                if nativeThreads > 0 {
                    resolvedThreads = nativeThreads
                }
                let nativeThreadsBatch = llama_n_threads_batch(ctx)
                if nativeThreadsBatch > 0 {
                    resolvedThreadsBatch = nativeThreadsBatch
                }
            } catch (EntryPointNotFoundException) {
                // Older libllama builds without llama_n_threads / llama_n_threads_batch exports.

            }
        }
        return resolvedThreads, resolvedThreadsBatch
    }

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_memory_seq_pos_min(mem nint, seqId int32) int32;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_memory_seq_pos_max(mem nint, seqId int32) int32;

    // Vocabulary and detokenization.

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_vocab_is_eog(vocab nint, token int32) uint8;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_vocab_is_control(vocab nint, token int32) uint8;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_vocab_bos(vocab nint) int32;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_vocab_eos(vocab nint) int32;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_vocab_get_add_bos(vocab nint) uint8;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_model_chat_template(model nint, name nint) nint;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_model_meta_val_str(model nint, key nint, buf nint, bufSize nuint) int32;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_chat_apply_template(
        tmpl nint,
        chat nint,
        nMsg nuint,
        @MarshalAs(UnmanagedType.U1) addAss bool,
        buf nint,
        length int32
    ) int32;

    // Reads a GGUF string metadata entry from a loaded llama_model (e.g. "general.architecture").
    public func ReadModelMetaString(model nint, key string) string? {
        if model == IntPtr.Zero || string.IsNullOrEmpty(key) {
            return nil
        }
        let keyPtr = Marshal.StringToCoTaskMemUTF8(key)
        try {
            let needed = llama_model_meta_val_str(model, keyPtr, IntPtr.Zero, nuint(0))
            if needed <= 0 {
                return nil
            }
            let bufSize = needed + 1
            let buf = Marshal.AllocHGlobal(bufSize)
            try {
                let written = llama_model_meta_val_str(model, keyPtr, buf, nuint(bufSize))
                if written <= 0 {
                    return nil
                }
                return Marshal.PtrToStringUTF8(buf, Math.Min(written, needed))
            } finally {
                Marshal.FreeHGlobal(buf)
            }
        } catch (EntryPointNotFoundException) {
            return nil
        } finally {
            Marshal.FreeCoTaskMem(keyPtr)
        }
    }

    // Reads the default chat template stored on a loaded llama_model (llama_model_chat_template or GGUF metadata).
    public func ReadModelChatTemplate(model nint) string? {
        if model == IntPtr.Zero {
            return nil
        }
        try {
            let tmplPtr = llama_model_chat_template(model, IntPtr.Zero)
            if tmplPtr != IntPtr.Zero {
                let tmpl = Marshal.PtrToStringUTF8(tmplPtr)
                if let t = tmpl && t.Length > 0 {
                    return t
                }
            }
        } catch (EntryPointNotFoundException) { }
        return ReadModelMetaString(model, "tokenizer.chat_template")
    }

    // Applies llama.cpp's built-in chat template renderer to a two-message (system + user) probe.
    // Returns nil if the template is unrecognized by llama_chat_apply_template.
    public func TryApplyChatTemplate(chatTemplate string, systemContent string, userContent string) string? {
        if string.IsNullOrWhiteSpace(chatTemplate) {
            return nil
        }
        let tmplPtr = Marshal.StringToCoTaskMemUTF8(chatTemplate)
        let sysRolePtr = Marshal.StringToCoTaskMemUTF8("system")
        let sysContentPtr = Marshal.StringToCoTaskMemUTF8(systemContent)
        let usrRolePtr = Marshal.StringToCoTaskMemUTF8("user")
        let usrContentPtr = Marshal.StringToCoTaskMemUTF8(userContent)
        let messages = []LlamaChatMessage{
            LlamaChatMessage{role: sysRolePtr, content: sysContentPtr},
            LlamaChatMessage{role: usrRolePtr, content: usrContentPtr}
        }
        let msgHandle = GCHandle.Alloc(messages, GCHandleType.Pinned)
        try {
            let msgArrayPtr = msgHandle.AddrOfPinnedObject()
            let needed = llama_chat_apply_template(tmplPtr, msgArrayPtr, nuint(2), true, IntPtr.Zero, 0)
            if needed <= 0 || needed > 1048576 {
                return nil
            }
            let bufSize = needed + 1
            let buf = Marshal.AllocHGlobal(bufSize)
            try {
                let written = llama_chat_apply_template(tmplPtr, msgArrayPtr, nuint(2), true, buf, bufSize)
                if written <= 0 {
                    return nil
                }
                return Marshal.PtrToStringUTF8(buf, Math.Min(written, needed))
            } finally {
                Marshal.FreeHGlobal(buf)
            }
        } catch (EntryPointNotFoundException) {
            return nil
        } finally {
            msgHandle.Free()
            Marshal.FreeCoTaskMem(usrContentPtr)
            Marshal.FreeCoTaskMem(usrRolePtr)
            Marshal.FreeCoTaskMem(sysContentPtr)
            Marshal.FreeCoTaskMem(sysRolePtr)
            Marshal.FreeCoTaskMem(tmplPtr)
        }
    }

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_token_to_piece(
        vocab nint,
        token int32,
        buf nint,
        length int32,
        lstrip int32,
        @MarshalAs(UnmanagedType.U1) special bool
    ) int32;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_detokenize(
        vocab nint,
        tokens nint,
        nTokens int32,
        text nint,
        textLenMax int32,
        @MarshalAs(UnmanagedType.U1) removeSpecial bool,
        @MarshalAs(UnmanagedType.U1) unparseSpecial bool
    ) int32;

    // Sampler API (llama_sampler / llama_sampler_chain).

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_sampler_chain_default_params() LlamaSamplerChainParams;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_sampler_chain_init(chainParams LlamaSamplerChainParams) nint;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_sampler_chain_add(chain nint, smpl nint);

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_sampler_chain_n(chain nint) int32;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_sampler_chain_get(chain nint, i int32) nint;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_sampler_name(smpl nint) nint;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_sampler_accept(smpl nint, token int32);

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_sampler_apply(smpl nint, ref curP LlamaTokenDataArray);

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_sampler_reset(smpl nint);

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_sampler_clone(smpl nint) nint;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_sampler_free(smpl nint);

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_sampler_get_seed(smpl nint) uint32;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_sampler_init_greedy() nint;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_sampler_init_dist(seed uint32) nint;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_sampler_init_top_k(k int32) nint;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_sampler_init_top_p(p float32, minKeep nuint) nint;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_sampler_init_min_p(p float32, minKeep nuint) nint;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_sampler_init_temp(t float32) nint;

    // Returns NULL when the GBNF text fails to parse.
    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_sampler_init_grammar(vocab nint, grammarStr nint, grammarRoot nint) nint;
}
