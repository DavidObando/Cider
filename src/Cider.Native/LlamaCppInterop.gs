package Cider.Native

import System
import System.IO
import System.Reflection
import System.Runtime.InteropServices

// Sequential C struct matching struct llama_model_params in llama.h (0.9.0, 64-bit ARM64/x86_64, 80 bytes).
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

// Sequential C struct matching struct llama_context_params in llama.h (0.9.0, 64-bit ARM64/x86_64, 168 bytes).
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
    public var defrag_thold float32
    public var cb_eval nint
    public var cb_eval_user_data nint
    public var type_k int32
    public var type_v int32
    public var moe_cache_size nuint
    public var abort_callback nint
    public var abort_callback_data nint
    public var embeddings uint8
    public var offload_kqv uint8
    public var no_perf uint8
    public var op_offload uint8
    public var swa_full uint8
    public var kv_unified uint8
    public var _pad0 uint16
    public var samplers nint
    public var n_samplers nuint
    public var ctx_other nint
}

// Sequential C struct matching struct llama_batch in llama.h (0.9.0, 64-bit ARM64/x86_64, 56 bytes).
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

// Sequential C struct matching struct llama_token_data in llama.h (0.9.0, 12 bytes).
@StructLayout(LayoutKind.Sequential)
public struct LlamaTokenData {
    public var id int32
    public var logit float32
    public var p float32
}

// Sequential C struct matching struct llama_token_data_array in llama.h (0.9.0, 64-bit, 32 bytes).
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

// Sequential C struct matching struct llama_sampler_chain_params in llama.h (0.9.0, 1 byte).
@StructLayout(LayoutKind.Sequential)
public struct LlamaSamplerChainParams {
    public var no_perf uint8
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

// Low-level P/Invoke bindings to libllama (llama.cpp 0.9.0) with automatic macOS Homebrew dylib resolution.
public shared class LlamaCppInterop {
    public const LLAMA_TOKEN_NULL int32 = -1
    public const LLAMA_PROCESS_TYPE_ENCODE int32 = 0
    public const LLAMA_PROCESS_TYPE_DECODE int32 = 1
    public const LLAMA_STATE_SEQ_FLAGS_NONE uint32 = 0U
    public const LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY uint32 = 1U
    public const LLAMA_STATE_SEQ_FLAGS_ON_DEVICE uint32 = 2U
    public const LLAMA_DEFAULT_SEED uint32 = 0xFFFFFFFFU

    // ggml_log_level values from ggml.h (b12110).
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
    private var loadedExtraBackends System.Collections.Generic.HashSet[string] =
    System.Collections.Generic.HashSet[string](StringComparer.OrdinalIgnoreCase)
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
                "libllama.0.dylib",
                "libllama.dylib",
                "libllama.so.0",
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
                let ggmlNames = []string{"libggml.so.0", "libggml.0.dylib", "libggml.dylib", "libggml.so", "ggml.dll"}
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
                    "libggml-base.so.0",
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

    // Discovers the best compatible ggml backend shared library per backend family in dir, using
    // ggml_backend_score() when multiple ISA variants exist (e.g. libggml-cpu-*.so). Never reads
    // GGML_BACKEND_PATH.
    internal func DiscoverBestBackendPaths(dir string)[]string {
        let selected = System.Collections.Generic.List[string]()
        if dir.Length == 0 || !Directory.Exists(dir) {
            return selected.ToArray()
        }

        let families = []string{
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

        let files = Directory.GetFiles(dir)
        Array.Sort(files, StringComparer.OrdinalIgnoreCase)

        for family in families {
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
            if candidates.Count == 1 {
                selected.Add(candidates[0])
                continue
            }

            var bestPath string? = nil
            var bestScore int32 = 0
            for candidate in candidates {
                let score = ProbeBackendScore(candidate)
                if score > bestScore {
                    bestScore = score
                    bestPath = candidate
                }
            }
            if let winner = bestPath {
                selected.Add(winner)
            }
        }
        return selected.ToArray()
    }

    internal func IsBackendModuleForFamily(fileName string, family string) bool {
        let lower = fileName.ToLowerInvariant()
        if RuntimeInformation.IsOSPlatform(OSPlatform.Windows) {
            return lower == "ggml-$family.dll" || (lower.StartsWith("ggml-$family-") && lower.EndsWith(".dll"))
        }
        if RuntimeInformation.IsOSPlatform(OSPlatform.OSX) {
            return lower == "libggml-$family.dylib" ||
                lower == "libggml-$family.0.dylib" ||
                (lower.StartsWith("libggml-$family-") && lower.EndsWith(".dylib"))
        }
        return lower == "libggml-$family.so" ||
            lower == "libggml-$family.so.0" ||
            (lower.StartsWith("libggml-$family-") && lower.EndsWith(".so"))
    }

    private func ProbeBackendScore(modulePath string) int32 {
        if !NativeLibrary.TryLoad(modulePath, out let handle) || handle == IntPtr.Zero {
            return 0
        }
        try {
            if NativeLibrary.TryGetExport(handle, "ggml_backend_score", out let scorePtr) && scorePtr != IntPtr.Zero {
                let scoreFn = Marshal.GetDelegateForFunctionPointer[GgmlBackendScoreCallback](scorePtr)
                return scoreFn()
            }
            return 1
        } catch (Exception) {
            return 0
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

    private func LoadExtraGgmlBackends(extraBackendPaths[]?string) {
        guard let paths = extraBackendPaths else {
            return
        }
        for rawPath in paths {
            if string.IsNullOrWhiteSpace(rawPath) {
                throw ArgumentException("ExtraBackendPaths must not contain empty paths.", "extraBackendPaths")
            }
            if !Path.IsPathFullyQualified(rawPath) {
                throw ArgumentException(
                    "ExtraBackendPaths requires absolute file paths (got '$rawPath').",
                    "extraBackendPaths"
                )
            }
            if !File.Exists(rawPath) {
                throw FileNotFoundException("Extra ggml backend module not found at '$rawPath'.", rawPath)
            }
            let fullPath = Path.GetFullPath(rawPath)
            if !loadedExtraBackends.Add(fullPath) {
                continue
            }
            let reg = TryLoadSingleGgmlBackend(fullPath)
            if reg == IntPtr.Zero {
                loadedExtraBackends.Remove(fullPath)
                throw InvalidOperationException("ggml_backend_load failed for explicit backend module '$fullPath'.")
            }
        }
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

    private func GetCurrentRid() string {
        let arch = RuntimeInformation.ProcessArchitecture
        let archStr = switch arch {
            case Architecture.Arm64: "arm64"
            case Architecture.X64: "x64"
            default: ""
        }
        if archStr.Length == 0 {
            return ""
        }
        if RuntimeInformation.IsOSPlatform(OSPlatform.OSX) {
            return "osx-$archStr"
        }
        if RuntimeInformation.IsOSPlatform(OSPlatform.Linux) {
            return "linux-$archStr"
        }
        if RuntimeInformation.IsOSPlatform(OSPlatform.Windows) {
            return "win-$archStr"
        }
        return ""
    }

    private func GetPlatformLlamaFileNames()[]string {
        if RuntimeInformation.IsOSPlatform(OSPlatform.OSX) {
            return []string{"libllama.0.dylib", "libllama.dylib"}
        }
        if RuntimeInformation.IsOSPlatform(OSPlatform.Linux) {
            return []string{"libllama.so.0", "libllama.so"}
        }
        if RuntimeInformation.IsOSPlatform(OSPlatform.Windows) {
            return []string{"llama.dll", "libllama.dll"}
        }
        return []string{"libllama.0.dylib", "libllama.so.0", "llama.dll"}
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
            "libggml-base.so.0",
            "libggml.so.0",
            "libggml-base.0.dylib",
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
                LoadExtraGgmlBackends(extraBackendPaths)
            }
        )
    }

    // Executes native init work under syncLock while deferring user-logger callback delivery until
    // AFTER syncLock is released, eliminating any ABBA deadlock with hookReconcileLock if a user
    // logger calls SetLogger/RegisterScope/Dispose re-entrantly.
    internal func RunUnderSyncLockWithDeferredLogs(work() -> void) {
        LlamaLogDispatcher.BeginDeferNativeDelivery()
        try {
            lock syncLock {
                work()
            }
        } finally {
            LlamaLogDispatcher.EndDeferNativeDeliveryAndFlush()
        }
    }

    internal func RequireLoadedHandle(handle nint, explicitConfiguration bool, explicitLibraryPath string?) {
        if handle != IntPtr.Zero {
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
    public func llama_batch_ext_set_pos(batch nint, idx int32, ref pos int32) uint8;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_batch_ext_set_output_logits(batch nint, idx int32, @MarshalAs(UnmanagedType.U1) value bool) uint8;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_process(ctx nint, processType int32, batch nint) int32;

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
