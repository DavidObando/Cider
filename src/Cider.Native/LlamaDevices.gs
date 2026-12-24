package Cider.Native

import Cider
import System
import System.Collections.Generic
import System.IO
import System.Runtime.InteropServices
import System.Text

// ggml_backend_dev_type, in enum order.
public enum LlamaDeviceKind {
    Cpu,
    Gpu,
    IntegratedGpu,
    Accelerator,
    Meta
}

// A compute device registered by a loaded ggml backend module (CPU, Vulkan, CUDA, Metal, ...).
public class LlamaDeviceInfo {
    // ggml device name, e.g. "CPU", "Vulkan0", "CUDA0", "MTL0". Unique within the process.
    public let Name string
    // Human-readable description, e.g. "NVIDIA GeForce RTX 4060 Laptop GPU".
    public let Description string
    // Name of the backend that registered the device, e.g. "CPU", "Vulkan", "CUDA", "MTL".
    public let BackendName string
    public let Kind LlamaDeviceKind
    public let MemoryFreeBytes int64
    public let MemoryTotalBytes int64
    // ggml_backend_dev_t; valid for the life of the process.
    public let Handle nint

    public init(
        name string,
        description string,
        backendName string,
        kind LlamaDeviceKind,
        memoryFreeBytes int64,
        memoryTotalBytes int64,
        handle nint
    ) {
        Name = name
        Description = description
        BackendName = backendName
        Kind = kind
        MemoryFreeBytes = memoryFreeBytes
        MemoryTotalBytes = memoryTotalBytes
        Handle = handle
    }

    // Discrete or integrated GPU (RPC servers count: llama.cpp offloads to them the same way).
    public prop IsGpu bool -> Kind == LlamaDeviceKind.Gpu || Kind == LlamaDeviceKind.IntegratedGpu

    // Short backend label: "cpu", "vulkan", "cuda", "metal", "rocm", ...
    public prop BackendLabel string -> LlamaRuntime.BackendLabel(BackendName)

    public override func ToString() string {
        let mib = MemoryTotalBytes / 1048576L
        let freeMib = MemoryFreeBytes / 1048576L
        return "$Name ($Description; $BackendName, $Kind, $freeMib/$mib MiB free)"
    }
}

// How a model should be placed on the devices the loaded ggml backends expose.
//
// Backend: "auto" (default) offloads to the best GPU when GpuLayers != 0 (a discrete GPU first,
// then an integrated one; CUDA before Metal/ROCm before Vulkan for the same card) and runs on the
// CPU otherwise. "cpu" never offloads. Any other value names a ggml backend ("vulkan", "cuda",
// "metal", "rocm", ...) and uses that backend's best device.
// Device: ggml device names, comma-separated (e.g. "Vulkan1" or "CUDA0,CUDA1"); overrides Backend.
// GpuLayers: layers to offload (-1 = all, 0 = none, which also forces the CPU).
// RequireGpu: throw when the requested GPU cannot be used, instead of falling back to the CPU.
//
// When Backend is "auto" and Device is nil (and ExplicitConfiguration is false), the
// CIDER_LLAMA_BACKEND and CIDER_LLAMA_DEVICE environment variables, if set, take their place.
//
// ExplicitConfiguration: when true, ignores ALL ambient environment variables (CIDER_LLAMA_BACKEND,
// CIDER_LLAMA_DEVICE, CIDER_LLAMA_QUIET, CIDER_LLAMA_LIB, GGML_BACKEND_PATH, NUGET_PACKAGES,
// OLLAMA_MODELS), rejects Ollama tags and relative GGUF paths, never falls back silently from GPU
// to CPU, and never writes diagnostics to Console.Error or native stderr (routing them to Logger).
public class LlamaDeviceOptions {
    public var Backend string = "auto"
    public var Device string? = nil
    public var GpuLayers int32 = -1
    public var RequireGpu bool = false
    public var ExplicitConfiguration bool = false
    public var Logger ICiderLogger? = nil
    // Optional explicit absolute path to libllama (replaces CIDER_LLAMA_LIB in explicit mode).
    public var NativeLibraryPath string? = nil
    // Optional explicit paths to additional ggml backend plugin files or directories (e.g. libggml-cuda.so
    // or ggml-cuda.dll from ggml-org/llama.cpp b13696). Works in both default and ExplicitConfiguration
    // modes without GGML_BACKEND_PATH; relative paths are rejected when ExplicitConfiguration is true.
    public var ExtraBackendPaths[]string = []string{}

    internal func CloneWith(explicitConfiguration bool, logger ICiderLogger?) LlamaDeviceOptions {
        let copy = LlamaDeviceOptions()
        copy.Backend = Backend
        copy.Device = Device
        copy.GpuLayers = GpuLayers
        copy.RequireGpu = RequireGpu
        copy.ExplicitConfiguration = ExplicitConfiguration || explicitConfiguration
        copy.Logger = logger ?? Logger
        copy.NativeLibraryPath = NativeLibraryPath
        copy.ExtraBackendPaths = ExtraBackendPaths
        return copy
    }

    shared {
        public func Auto(gpuLayers int32 = -1) LlamaDeviceOptions {
            let o = LlamaDeviceOptions()
            o.GpuLayers = gpuLayers
            return o
        }

        public func Cpu() LlamaDeviceOptions {
            let o = LlamaDeviceOptions()
            o.Backend = "cpu"
            o.GpuLayers = 0
            return o
        }

        // Explicit CPU-only options (no env vars, no Ollama resolution, no stderr).
        public func ExplicitCpu(logger ICiderLogger? = nil) LlamaDeviceOptions {
            let o = LlamaDeviceOptions.Cpu()
            o.ExplicitConfiguration = true
            o.Logger = logger
            return o
        }

        // A named backend ("vulkan", "cuda", "metal", ...) or device ("Vulkan1", "CUDA0").
        public func Gpu(backendOrDevice string, gpuLayers int32 = -1, requireGpu bool = false) LlamaDeviceOptions {
            let o = LlamaDeviceOptions()
            o.GpuLayers = gpuLayers
            o.RequireGpu = requireGpu
            if LlamaRuntime.FindDevice(backendOrDevice) != nil {
                o.Device = backendOrDevice
            } else {
                o.Backend = backendOrDevice
            }
            return o
        }

        // Explicit GPU options (no env vars, no Ollama resolution, no silent CPU fallback, no stderr).
        // Treats known ggml backend names ("vulkan", "cuda", "metal", "rocm", ...) as Backend and
        // specific device identifiers ("Vulkan0", "CUDA0", "MTL0", ...) as Device without triggering
        // native library initialization.
        public func ExplicitGpu(
            backendOrDevice string,
            gpuLayers int32 = -1,
            logger ICiderLogger? = nil
        ) LlamaDeviceOptions {
            let o = LlamaDeviceOptions()
            o.GpuLayers = gpuLayers
            o.RequireGpu = true
            o.ExplicitConfiguration = true
            o.Logger = logger
            let trimmed = backendOrDevice.Trim()
            if LlamaDeviceOptions.IsKnownBackendName(trimmed) {
                o.Backend = trimmed.ToLowerInvariant()
            } else {
                o.Device = trimmed
            }
            return o
        }

        // Selects the CUDA backend and loads a user-supplied ggml-cuda module (file or directory from
        // ggml-org/llama.cpp b13696) without requiring GGML_BACKEND_PATH.
        public func Cuda(backendModulePath string, gpuLayers int32 = -1, requireGpu bool = true) LlamaDeviceOptions {
            if string.IsNullOrWhiteSpace(backendModulePath) {
                throw ArgumentException(
                    "backendModulePath must point to a ggml-cuda shared library or directory.",
                    "backendModulePath"
                )
            }
            let o = LlamaDeviceOptions()
            o.Backend = "cuda"
            o.GpuLayers = gpuLayers
            o.RequireGpu = requireGpu
            o.ExtraBackendPaths = []string{backendModulePath.Trim()}
            return o
        }

        // Explicit-configuration CUDA options: requires an absolute backendModulePath, ignores ambient
        // env vars (including GGML_BACKEND_PATH), never falls back to CPU, and routes logs to logger.
        public func ExplicitCuda(
            backendModulePath string,
            gpuLayers int32 = -1,
            logger ICiderLogger? = nil
        ) LlamaDeviceOptions {
            let o = LlamaDeviceOptions.Cuda(backendModulePath, gpuLayers, true)
            o.ExplicitConfiguration = true
            o.Logger = logger
            return o
        }

        private func IsKnownBackendName(value string) bool {
            let lower = value.ToLowerInvariant()
            return lower == "auto" ||
                lower == "cpu" ||
                lower == "vulkan" ||
                lower == "cuda" ||
                lower == "metal" ||
                lower == "mtl" ||
                lower == "rocm" ||
                lower == "hip" ||
                lower == "sycl" ||
                lower == "opencl" ||
                lower == "musa" ||
                lower == "cann" ||
                lower == "blas" ||
                lower == "rpc"
        }
    }
}

// Where a model was actually placed. FallbackReason is set when a GPU was requested (GpuLayers != 0
// and Backend is not "cpu") but the model runs on the CPU; Cider also writes it to stderr once per
// process unless CIDER_LLAMA_QUIET=1.
public class LlamaPlacement {
    public let RequestedBackend string
    public let RequestedDevice string?
    public let RequestedGpuLayers int32
    // Devices handed to llama.cpp for offload. Empty means CPU only.
    public let Devices[]LlamaDeviceInfo
    public let FallbackReason string?
    // True when the ggml device registry cannot be queried (for example a system libllama with
    // backends linked in): llama.cpp then picks the devices itself, as it did before Cider chose them.
    public let LlamaChoosesDevices bool
    // Effective native thread counts reported by the initialized llama_context (0 before a context is loaded).
    public let Threads int32
    public let ThreadsBatch int32

    public init(
        requestedBackend string,
        requestedDevice string?,
        requestedGpuLayers int32,
        devices[]LlamaDeviceInfo,
        fallbackReason string?,
        llamaChoosesDevices bool = false,
        threads int32 = 0,
        threadsBatch int32 = 0
    ) {
        RequestedBackend = requestedBackend
        RequestedDevice = requestedDevice
        RequestedGpuLayers = requestedGpuLayers
        Devices = devices
        FallbackReason = fallbackReason
        LlamaChoosesDevices = llamaChoosesDevices
        Threads = threads
        ThreadsBatch = threadsBatch
    }

    public func WithThreads(threads int32, threadsBatch int32) LlamaPlacement -> LlamaPlacement(
        RequestedBackend,
        RequestedDevice,
        RequestedGpuLayers,
        Devices,
        FallbackReason,
        LlamaChoosesDevices,
        threads,
        threadsBatch
    )

    public prop UsesGpu bool {
        get {
            if RequestedGpuLayers == 0 {
                return false
            }
            if LlamaChoosesDevices {
                return LlamaCppInterop.llama_supports_gpu_offload() != uint8(0)
            }
            return Devices.Length > 0
        }
    }
    public prop IsFallback bool -> FallbackReason != nil

    // "cpu", "vulkan", "cuda", "metal", ... ("vulkan+cuda" when devices of several backends are used).
    public prop BackendLabel string {
        get {
            if !UsesGpu {
                return "cpu"
            }
            if LlamaChoosesDevices {
                return if RuntimeInformation.IsOSPlatform(OSPlatform.OSX) {
                    "metal"
                } else {
                    "gpu"
                }
            }
            let labels = List[string]()
            for d in Devices {
                let label = d.BackendLabel
                if !labels.Contains(label) {
                    labels.Add(label)
                }
            }
            return String.Join("+", labels)
        }
    }

    // One line for logs and banners.
    public func Describe() string {
        let sb = StringBuilder()
        if LlamaChoosesDevices {
            sb.Append("$BackendLabel (llama.cpp default devices; the ggml device registry is not available)")
        } else if UsesGpu {
            sb.Append(BackendLabel)
            sb.Append(" on ")
            var first = true
            for d in Devices {
                if !first {
                    sb.Append(", ")
                }
                first = false
                sb.Append("${d.Name} (${d.Description})")
            }
            let layers = if RequestedGpuLayers < 0 {
                "all"
            } else {
                "$RequestedGpuLayers"
            }
            sb.Append(", gpu layers $layers")
        } else {
            sb.Append("cpu")
        }
        if Threads > 0 && ThreadsBatch > 0 {
            sb.Append(", threads $Threads, threads_batch $ThreadsBatch")
        } else if Threads > 0 {
            sb.Append(", threads $Threads")
        } else if ThreadsBatch > 0 {
            sb.Append(", threads_batch $ThreadsBatch")
        }
        if let reason = FallbackReason {
            sb.Append(" [fallback: $reason]")
        }
        return sb.ToString()
    }
}

// Process-wide view of the ggml backends and devices that llama.cpp loaded, and device selection.
public shared class LlamaRuntime {
    // Upstream ggml-org/llama.cpp release tag bundled by Cider.Native.Runtime.* and required for
    // user-supplied external backend modules (such as libggml-cuda.so / ggml-cuda.dll).
    public const ExpectedLlamaRelease string = LlamaCppInterop.EXPECTED_LLAMA_RELEASE
    // Expected GGML_BACKEND_API_VERSION from ggml/src/ggml-backend-impl.h in ExpectedLlamaRelease.
    public const ExpectedGgmlBackendApiVersion int32 = LlamaCppInterop.EXPECTED_GGML_BACKEND_API_VERSION

    private let warnLock object = Object()
    private let warned HashSet[string] = HashSet[string]()

    // Process-wide logger receiving native llama.cpp/ggml log callbacks and Cider.Native diagnostics.
    // Setting a non-nil logger suppresses all stderr output from llama.cpp and Cider.Native.
    public prop Logger ICiderLogger? {
        get -> LlamaLogDispatcher.GetGlobalLogger()
        set -> LlamaLogDispatcher.SetGlobalLogger(value)
    }

    // Attaches (or clears with nil) the process-wide ICiderLogger for native llama.cpp and Cider.Native logs.
    public func SetLogger(logger ICiderLogger?) {
        LlamaLogDispatcher.SetGlobalLogger(logger)
    }

    // Flushes any buffered partial native llama.cpp log line to active loggers.
    public func FlushLogs() {
        LlamaLogDispatcher.FlushNativeLogs()
    }

    // Explicitly initializes the native llama.cpp runtime before any model load.
    // When explicitConfiguration is true, ignores CIDER_LLAMA_LIB, NUGET_PACKAGES, and GGML_BACKEND_PATH,
    // attaches the optional logger, and guarantees zero stderr output from native initialization.
    public func Initialize(
        explicitConfiguration bool = false,
        logger ICiderLogger? = nil,
        nativeLibraryPath string? = nil,
        extraBackendPaths[]?string = nil
    ) {
        let prevLogger = LlamaLogDispatcher.GetGlobalLogger()
        let prevSuppress = LlamaLogDispatcher.GetGlobalSuppressStderr()
        if let sink = logger {
            LlamaLogDispatcher.SetGlobalLogger(sink)
        }
        if explicitConfiguration {
            LlamaLogDispatcher.SetGlobalSuppressStderr(true)
        }
        try {
            LlamaCppInterop.EnsureBackendInitialized(
                explicitConfiguration,
                nativeLibraryPath,
                extraBackendPaths,
                explicitConfiguration || logger != nil
            )
            LlamaLogDispatcher.FlushNativeLogs()
        } catch (Exception) {
            if explicitConfiguration {
                LlamaLogDispatcher.SetGlobalSuppressStderr(prevSuppress)
            }
            if logger != nil {
                LlamaLogDispatcher.SetGlobalLogger(prevLogger)
            }
            rethrow
        }
    }

    // Explicitly loads and ABI-verifies a user-supplied ggml backend module file or directory
    // (for example libggml-cuda.so or ggml-cuda.dll from ggml-org/llama.cpp b13696), returning the
    // registered backend name(s). Throws with loader/ABI diagnostics on mismatch.
    public func LoadBackendModule(path string, explicitConfiguration bool = false)[]string ->
    LlamaCppInterop.LoadExplicitBackendModules([]string{path}, explicitConfiguration)

    // Explicitly loads and ABI-verifies one or more user-supplied ggml backend module files or directories.
    public func LoadBackendModules(paths[]string, explicitConfiguration bool = false)[]string ->
    LlamaCppInterop.LoadExplicitBackendModules(paths, explicitConfiguration)

    public func BackendLabel(backendName string) string {
        let lower = backendName.ToLowerInvariant()
        if lower == "mtl" {
            return "metal"
        }
        return lower
    }

    // Directory the native runtime was loaded from ("" when found on a system search path).
    public func NativeDirectory() string {
        LlamaCppInterop.EnsureBackendInitialized()
        return LlamaCppInterop.NativeDirectory
    }

    // Loaded native versions, library paths, and registered backend modules.
    public func Identity() LlamaRuntimeIdentity -> LlamaCppInterop.RuntimeIdentity()

    private func Utf8(ptr nint) string {
        if ptr == IntPtr.Zero {
            return ""
        }
        return Marshal.PtrToStringUTF8(ptr) ?? ""
    }

    // Devices of every loaded backend, in registration order. Empty when libllama is unavailable or
    // the runtime does not expose the ggml device registry.
    public func Devices()[]LlamaDeviceInfo {
        if !LlamaCppInterop.IsAvailable() {
            return []LlamaDeviceInfo{}
        }
        LlamaCppInterop.EnsureBackendInitialized()
        let list = List[LlamaDeviceInfo]()
        try {
            let count = int(LlamaCppInterop.ggml_backend_dev_count())
            for i in 0 ... count {
                let dev = LlamaCppInterop.ggml_backend_dev_get(nuint(i))
                if dev == IntPtr.Zero {
                    continue
                }
                var free = nuint(0)
                var total = nuint(0)
                LlamaCppInterop.ggml_backend_dev_memory(dev, ref free, ref total)
                let reg = LlamaCppInterop.ggml_backend_dev_backend_reg(dev)
                let kindValue = LlamaCppInterop.ggml_backend_dev_type(dev)
                let kind = if kindValue == 1 {
                    LlamaDeviceKind.Gpu
                } else if kindValue == 2 {
                    LlamaDeviceKind.IntegratedGpu
                } else if kindValue == 3 {
                    LlamaDeviceKind.Accelerator
                } else if kindValue == 4 {
                    LlamaDeviceKind.Meta
                } else {
                    LlamaDeviceKind.Cpu
                }
                list.Add(
                    LlamaDeviceInfo(
                        LlamaRuntime.Utf8(LlamaCppInterop.ggml_backend_dev_name(dev)),
                        LlamaRuntime.Utf8(LlamaCppInterop.ggml_backend_dev_description(dev)),
                        LlamaRuntime.Utf8(LlamaCppInterop.ggml_backend_reg_name(reg)),
                        kind,
                        int64(free),
                        int64(total),
                        dev
                    )
                )
            }
        } catch (DllNotFoundException) {
            return []LlamaDeviceInfo{}
        } catch (EntryPointNotFoundException) {
            return []LlamaDeviceInfo{}
        }
        return list.ToArray()
    }

    // Names of the registered ggml backends ("CPU", "Vulkan", "RPC", ...).
    public func RegisteredBackends()[]string {
        if !LlamaCppInterop.IsAvailable() {
            return []string{}
        }
        LlamaCppInterop.EnsureBackendInitialized()
        let names = List[string]()
        try {
            let count = int(LlamaCppInterop.ggml_backend_reg_count())
            for i in 0 ... count {
                names.Add(
                    LlamaRuntime.Utf8(
                        LlamaCppInterop.ggml_backend_reg_name(LlamaCppInterop.ggml_backend_reg_get(nuint(i)))
                    )
                )
            }
        } catch (DllNotFoundException) {
            return []string{}
        } catch (EntryPointNotFoundException) {
            return []string{}
        }
        return names.ToArray()
    }

    // The device with this ggml name (case-insensitive), or nil.
    public func FindDevice(name string) LlamaDeviceInfo? {
        let trimmed = name.Trim()
        if trimmed.Length == 0 {
            return nil
        }
        for d in LlamaRuntime.Devices() {
            if String.Equals(d.Name, trimmed, StringComparison.OrdinalIgnoreCase) {
                return d
            }
        }
        return nil
    }

    // GPU backend modules shipped next to libllama that did not register, with the loader's reason
    // (for example a missing Vulkan loader or CUDA runtime). Empty when every module loaded.
    public func BackendLoadErrors()[]string {
        let errors = List[string]()
        let dir = LlamaRuntime.NativeDirectory()
        if dir.Length == 0 || !Directory.Exists(dir) {
            return errors.ToArray()
        }
        let registered = HashSet[string](StringComparer.OrdinalIgnoreCase)
        for name in LlamaRuntime.RegisteredBackends() {
            registered.Add(LlamaRuntime.BackendLabel(name))
        }
        let modules = []string{"vulkan", "cuda", "hip", "metal", "sycl", "opencl", "musa", "cann", "blas"}
        let labels = []string{"vulkan", "cuda", "rocm", "metal", "sycl", "opencl", "musa", "cann", "blas"}
        for m in 0 ... modules.Length {
            let module = modules[m]
            let candidates = []string{
                "libggml-$module.so",
                "ggml-$module.dll",
                "libggml-$module.1.dylib",
                "libggml-$module.dylib"
            }
            for file in candidates {
                let path = Path.Combine(dir, file)
                if !File.Exists(path) {
                    continue
                }
                if registered.Contains(labels[m]) {
                    break
                }
                errors.Add("$file: ${LlamaRuntime.ProbeLoadError(path)}")
                break
            }
        }
        return errors.ToArray()
    }

    // Why the OS loader rejects a backend module (it may still load and then find no device).
    private func ProbeLoadError(path string) string {
        try {
            let handle = NativeLibrary.Load(path)
            NativeLibrary.Free(handle)
            return "the module loads but registered no backend (no compatible driver or device?)"
        } catch (ex Exception) {
            return ex.Message
        }
    }

    // Multi-line report: native directory, registered backends, devices, and backend load errors.
    public func Describe() string {
        let sb = StringBuilder()
        if !LlamaCppInterop.IsAvailable() {
            sb.AppendLine("libllama: not available")
            return sb.ToString()
        }
        let dir = LlamaRuntime.NativeDirectory()
        let dirText = if dir.Length > 0 {
            dir
        } else {
            "(system search path)"
        }
        sb.AppendLine("libllama: $dirText")
        sb.AppendLine("backends: ${String.Join(", ", LlamaRuntime.RegisteredBackends())}")
        for d in LlamaRuntime.Devices() {
            sb.AppendLine("device: ${d.ToString()}")
        }
        for e in LlamaRuntime.BackendLoadErrors() {
            sb.AppendLine("not loaded: $e")
        }
        return sb.ToString()
    }

    // Emits a Cider.Native warning. Routes exclusively to attached ICiderLogger(s) when present,
    // drops silently when stderr suppression / ExplicitConfiguration is active, and otherwise writes
    // once per distinct message to Console.Error (unless CIDER_LLAMA_QUIET=1).
    public func Warn(message string, logger ICiderLogger? = nil, suppressStderr bool = false) {
        if LlamaLogDispatcher.EmitCiderDiagnostic(
            CiderLogLevel.Warning,
            "Cider.Native",
            message,
            logger,
            suppressStderr
        ) {
            return
        }
        lock warnLock {
            if !warned.Add(message) {
                return
            }
        }
        if Environment.GetEnvironmentVariable("CIDER_LLAMA_QUIET") == "1" {
            return
        }
        Console.Error.WriteLine("cider: warning: $message")
    }

    private func BackendRank(d LlamaDeviceInfo) int32 {
        let label = d.BackendLabel
        if label == "cuda" {
            return 0
        }
        if label == "metal" || label == "rocm" {
            return 1
        }
        if label == "vulkan" {
            return 2
        }
        return 3
    }

    // True when a should be preferred over b: discrete over integrated, then backend rank, then free memory.
    private func Better(a LlamaDeviceInfo, b LlamaDeviceInfo) bool {
        let ka = if a.Kind == LlamaDeviceKind.Gpu {
            0
        } else {
            1
        }
        let kb = if b.Kind == LlamaDeviceKind.Gpu {
            0
        } else {
            1
        }
        if ka != kb {
            return ka < kb
        }
        let ra = LlamaRuntime.BackendRank(a)
        let rb = LlamaRuntime.BackendRank(b)
        if ra != rb {
            return ra < rb
        }
        return a.MemoryFreeBytes > b.MemoryFreeBytes
    }

    private func Best(candidates List[LlamaDeviceInfo]) LlamaDeviceInfo? {
        var best LlamaDeviceInfo? = nil
        for c in candidates {
            if let b = best {
                if LlamaRuntime.Better(c, b) {
                    best = c
                }
            } else {
                best = c
            }
        }
        return best
    }

    private func NoGpuDetail() string {
        let errors = LlamaRuntime.BackendLoadErrors()
        if errors.Length == 0 {
            return ""
        }
        return " (${String.Join("; ", errors)})"
    }

    private func DeviceList(devices[]LlamaDeviceInfo) string {
        let names = List[string]()
        for d in devices {
            names.Add(d.Name)
        }
        if names.Count == 0 {
            return "none"
        }
        return String.Join(", ", names)
    }

    // Resolves options (and the CIDER_LLAMA_* environment variables unless ExplicitConfiguration is true)
    // to a placement. Throws when RequireGpu or ExplicitConfiguration is set and a requested GPU
    // placement cannot be met; otherwise falls back to the CPU with a diagnostic reason.
    public func Select(options LlamaDeviceOptions?) LlamaPlacement {
        let o = options ?? LlamaDeviceOptions()
        let selectScope = if o.ExplicitConfiguration || o.Logger != nil {
            LlamaLogDispatcher.RegisterScope(o.Logger, o.ExplicitConfiguration)
        } else {
            nil
        }
        try {
            return SelectCore(o, nil, nil)
        } finally {
            selectScope?.Dispose()
        }
    }

    internal func SelectCore(
        options LlamaDeviceOptions?,
        overrideDevices[]?LlamaDeviceInfo,
        envLookup((string) -> string?)?
    ) LlamaPlacement {
        let o = options ?? LlamaDeviceOptions()
        let isExplicit = o.ExplicitConfiguration
        var backend = (o.Backend ?? "auto").Trim().ToLowerInvariant()
        if backend.Length == 0 {
            backend = "auto"
        }
        var device = o.Device
        if !isExplicit && backend == "auto" && device == nil {
            let envBackend = if let lookup = envLookup {
                lookup("CIDER_LLAMA_BACKEND")
            } else {
                Environment.GetEnvironmentVariable("CIDER_LLAMA_BACKEND")
            }
            if let eb = envBackend && eb.Trim().Length > 0 {
                backend = eb.Trim().ToLowerInvariant()
            }
            let envDevice = if let lookup = envLookup {
                lookup("CIDER_LLAMA_DEVICE")
            } else {
                Environment.GetEnvironmentVariable("CIDER_LLAMA_DEVICE")
            }
            if let ed = envDevice && ed.Trim().Length > 0 {
                device = ed.Trim()
            }
        }
        let layers = o.GpuLayers
        let none = []LlamaDeviceInfo{}

        if backend == "cpu" && device == nil {
            return LlamaPlacement(backend, device, layers, none, nil)
        }
        if layers == 0 && (!isExplicit || (backend == "auto" && device == nil)) {
            return LlamaPlacement(backend, device, layers, none, nil)
        }

        let all = if let provided = overrideDevices {
            provided
        } else {
            let hasExplicitPaths = o.ExtraBackendPaths.Length > 0 || (o.NativeLibraryPath?.Length ?? 0) > 0
            if isExplicit || hasExplicitPaths {
                LlamaCppInterop.EnsureBackendInitialized(
                    isExplicit,
                    o.NativeLibraryPath,
                    o.ExtraBackendPaths,
                    isExplicit || o.Logger != nil
                )
            }
            LlamaRuntime.Devices()
        }
        if all.Length == 0 {
            if isExplicit || o.RequireGpu {
                let errMsg = "GPU offload was requested (backend '$backend') but the ggml device registry is unavailable"
                LlamaLogDispatcher.EmitCiderDiagnostic(
                    CiderLogLevel.Error,
                    "Cider.Native",
                    errMsg,
                    o.Logger,
                    isExplicit
                )
                throw InvalidOperationException(errMsg)
            }
            // Even a CPU-only runtime lists its CPU device, so the registry is not queryable here.
            return LlamaPlacement(backend, device, layers, none, nil, true)
        }
        let detail = if overrideDevices != nil {
            ""
        } else {
            LlamaRuntime.NoGpuDetail()
        }
        var reason string? = nil
        let chosen = List[LlamaDeviceInfo]()

        if let names = device {
            for raw in names.Split(',') {
                let n = raw.Trim()
                if n.Length == 0 {
                    continue
                }
                var found LlamaDeviceInfo? = nil
                for d in all {
                    if String.Equals(d.Name, n, StringComparison.OrdinalIgnoreCase) {
                        found = d
                    }
                }
                if let f = found {
                    if f.Kind == LlamaDeviceKind.Cpu {
                        continue
                    }
                    chosen.Add(f)
                } else {
                    reason = "device '$n' was not found (devices: ${LlamaRuntime.DeviceList(all)})$detail"
                    break
                }
            }
            if reason == nil && chosen.Count == 0 {
                return LlamaPlacement(backend, device, layers, none, nil)
            }
        } else {
            let candidates = List[LlamaDeviceInfo]()
            for d in all {
                if !d.IsGpu || d.BackendLabel == "rpc" {
                    continue
                }
                if backend == "auto" || d.BackendLabel == LlamaRuntime.BackendLabel(backend) {
                    candidates.Add(d)
                }
            }
            if let best = LlamaRuntime.Best(candidates) {
                chosen.Add(best)
            } else if backend == "auto" {
                reason = "no GPU device was found$detail"
            } else {
                reason = "backend '$backend' has no usable GPU device (devices: ${LlamaRuntime.DeviceList(all)})$detail"
            }
        }

        if let r = reason {
            if o.RequireGpu || isExplicit {
                let errMsg = if isExplicit && !o.RequireGpu {
                    "Explicit configuration disables silent GPU-to-CPU fallback, but $r"
                } else {
                    "GPU offload was required but $r"
                }
                LlamaLogDispatcher.EmitCiderDiagnostic(
                    CiderLogLevel.Error,
                    "Cider.Native",
                    errMsg,
                    o.Logger,
                    isExplicit
                )
                throw InvalidOperationException(errMsg)
            }
            LlamaRuntime.Warn("running llama.cpp on the CPU: $r", o.Logger, false)
            return LlamaPlacement(backend, device, layers, none, r)
        }
        return LlamaPlacement(backend, device, layers, chosen.ToArray(), nil)
    }
}

// Loads a model and one or more independent contexts with an explicit device list, retrying on the CPU
// when the GPU placement fails to load (for example out of device memory) unless the GPU is required.
public class LlamaLoadedModel {
    public let Model nint
    public let Context nint
    public let Contexts[]nint
    public let Placement LlamaPlacement

    public init(model nint, context nint, placement LlamaPlacement) {
        Model = model
        Context = context
        Contexts = []nint{context}
        Placement = placement
    }

    public init(model nint, contexts[]nint, placement LlamaPlacement) {
        if contexts.Length < 1 {
            throw ArgumentOutOfRangeException("contexts", contexts.Length, "At least one llama_context is required")
        }
        Model = model
        Context = contexts[0]
        Contexts = contexts
        Placement = placement
    }

    shared {
        private func FreeContextsAndModel(model nint, contexts[]nint, count int32) {
            var j = count - 1
            while j >= 0 {
                let ctx = contexts[j]
                if ctx != IntPtr.Zero {
                    try {
                        LlamaCppInterop.llama_set_abort_callback(ctx, IntPtr.Zero, IntPtr.Zero)
                    } catch (EntryPointNotFoundException) { }
                    LlamaCppInterop.llama_free(ctx)
                }
                j = j - 1
            }
            if model != IntPtr.Zero {
                LlamaCppInterop.llama_model_free(model)
            }
        }

        internal func LoadDFlash(path string, placement LlamaPlacement, settings LlamaContextParams) LlamaLoadedModel {
            let (model, contexts, error) = LlamaLoadedModel.TryLoadPool(
                path,
                placement,
                []LlamaContextParams{settings},
                false,
                true
            )
            if model == IntPtr.Zero {
                throw InvalidOperationException("DFlash2 draft: $error")
            }
            return LlamaLoadedModel(model, contexts, placement)
        }

        private func TryLoadPool(
            path string,
            placement LlamaPlacement,
            contextParamsPerSlot[]LlamaContextParams,
            loadMtp bool = false,
            requireDFlash bool = false
        )(model nint, contexts[]nint, error string) {
            let slotCount = contextParamsPerSlot.Length
            if slotCount < 1 {
                throw ArgumentOutOfRangeException(
                    "contextParamsPerSlot",
                    slotCount,
                    "At least one context slot is required"
                )
            }

            var mParams = LlamaCppInterop.llama_model_default_params()
            if loadMtp {
                mParams.load_mtp = uint8(1)
            }
            let n = placement.Devices.Length
            // NULL-terminated ggml_backend_dev_t list. An empty list (just the terminator) keeps the
            // model off every GPU; llama.cpp copies the list during the load.
            let devList = Marshal.AllocHGlobal((n + 1) * IntPtr.Size)
            try {
                for i in 0 ... n {
                    Marshal.WriteIntPtr(devList, i * IntPtr.Size, placement.Devices[i].Handle)
                }
                Marshal.WriteIntPtr(devList, n * IntPtr.Size, IntPtr.Zero)
                mParams.devices = if placement.LlamaChoosesDevices {
                    IntPtr.Zero
                } else {
                    devList
                }
                if placement.LlamaChoosesDevices || placement.UsesGpu {
                    mParams.n_gpu_layers = placement.RequestedGpuLayers
                } else {
                    mParams.n_gpu_layers = 0
                }

                let pathPtr = Marshal.StringToCoTaskMemUTF8(path)
                var model nint = IntPtr.Zero
                try {
                    model = LlamaCppInterop.llama_model_load_from_file(pathPtr, mParams)
                } finally {
                    Marshal.FreeCoTaskMem(pathPtr)
                }
                if model == IntPtr.Zero {
                    return (IntPtr.Zero, []nint{}, "llama_model_load_from_file failed for '$path'")
                }
                if requireDFlash && LlamaCppInterop.llama_model_dflash_variant(model) != 1 {
                    LlamaCppInterop.llama_model_free(model)
                    return (IntPtr.Zero, []nint{}, "Expected a DFlash2 selector GGUF at '$path'")
                }

                let created = [slotCount]nint
                var createdCount = 0
                for s in 0 ... slotCount {
                    var cParams = contextParamsPerSlot[s]
                    if !placement.LlamaChoosesDevices && !placement.UsesGpu {
                        cParams.offload_kqv = uint8(0)
                        cParams.op_offload = uint8(0)
                    }
                    let ctx = LlamaCppInterop.llama_init_from_model(model, cParams)
                    if ctx == IntPtr.Zero {
                        LlamaLoadedModel.FreeContextsAndModel(model, created, createdCount)
                        return (
                            IntPtr.Zero,
                            []nint{},
                            "llama_init_from_model failed for '$path' (context slot $s of $slotCount; ${LlamaContextOptions.Describe(cParams)}). " +
                                "libllama's log (stderr, or an attached logger) has the cause; the usual one is a KV cache that does not fit in device memory: " +
                                "lower n_ctx, quantize the KV cache (LlamaContextOptions.CacheTypeK/CacheTypeV, with flash attention), " +
                                "or, on a sliding-window model, use a window-sized SWA cache (SwaFull = false)"
                        )
                    }
                    created[s] = ctx
                    createdCount = createdCount + 1
                }
                return (model, created, "")
            } finally {
                Marshal.FreeHGlobal(devList)
            }
        }

        public func Load(path string, options LlamaDeviceOptions?, contextParams LlamaContextParams) LlamaLoadedModel ->
        LlamaLoadedModel.LoadPool(path, options, []LlamaContextParams{contextParams}, false)

        // loadMtp: also load the model's MTP (NextN) layers (llama_model_params.load_mtp).
        public func Load(
            path string,
            options LlamaDeviceOptions?,
            contextParams LlamaContextParams,
            loadMtp bool
        ) LlamaLoadedModel {
            return LlamaLoadedModel.LoadPool(path, options, []LlamaContextParams{contextParams}, loadMtp)
        }

        public func LoadPool(
            path string,
            options LlamaDeviceOptions?,
            contextParamsPerSlot[]LlamaContextParams
        ) LlamaLoadedModel -> LlamaLoadedModel.LoadPool(path, options, contextParamsPerSlot, false)

        // loadMtp: also load the model's MTP (NextN) layers (llama_model_params.load_mtp).
        public func LoadPool(
            path string,
            options LlamaDeviceOptions?,
            contextParamsPerSlot[]LlamaContextParams,
            loadMtp bool
        ) LlamaLoadedModel {
            let isExplicit = options?.ExplicitConfiguration ?? false
            let instLogger = options?.Logger
            LlamaCppInterop.EnsureBackendInitialized(
                isExplicit,
                options?.NativeLibraryPath,
                options?.ExtraBackendPaths,
                isExplicit || instLogger != nil
            )
            try {
                let placement = LlamaRuntime.Select(options)
                let (model, contexts, error) = LlamaLoadedModel.TryLoadPool(
                    path,
                    placement,
                    contextParamsPerSlot,
                    loadMtp
                )
                if model != IntPtr.Zero {
                    let (actualThreads, actualThreadsBatch) = LlamaCppInterop.ReadContextThreadCounts(
                        contexts[0],
                        contextParamsPerSlot[0].n_threads,
                        contextParamsPerSlot[0].n_threads_batch
                    )
                    let finalPlacement = placement.WithThreads(actualThreads, actualThreadsBatch)
                    LlamaLogDispatcher.EmitCiderDiagnostic(
                        CiderLogLevel.Info,
                        "Cider.Native",
                        "Loaded GGUF model '$path' (${finalPlacement.Describe()}; ${LlamaContextOptions.Describe(contextParamsPerSlot[0])})",
                        instLogger,
                        isExplicit
                    )
                    return LlamaLoadedModel(model, contexts, finalPlacement)
                }
                if !placement.UsesGpu || (options?.RequireGpu ?? false) || isExplicit {
                    LlamaLogDispatcher.EmitCiderDiagnostic(
                        CiderLogLevel.Error,
                        "Cider.Native",
                        error,
                        instLogger,
                        isExplicit
                    )
                    throw InvalidOperationException(error)
                }
                let reason = "$error on ${placement.Describe()} (out of device memory?); retried on the CPU"
                LlamaRuntime.Warn(reason, instLogger, false)
                let cpu = LlamaPlacement(
                    placement.RequestedBackend,
                    placement.RequestedDevice,
                    placement.RequestedGpuLayers,
                    []LlamaDeviceInfo{},
                    reason
                )
                let (model2, contexts2, error2) = LlamaLoadedModel.TryLoadPool(path, cpu, contextParamsPerSlot, loadMtp)
                if model2 == IntPtr.Zero {
                    LlamaLogDispatcher.EmitCiderDiagnostic(
                        CiderLogLevel.Error,
                        "Cider.Native",
                        error2,
                        instLogger,
                        isExplicit
                    )
                    throw InvalidOperationException(error2)
                }
                let (actualThreads2, actualThreadsBatch2) = LlamaCppInterop.ReadContextThreadCounts(
                    contexts2[0],
                    contextParamsPerSlot[0].n_threads,
                    contextParamsPerSlot[0].n_threads_batch
                )
                return LlamaLoadedModel(model2, contexts2, cpu.WithThreads(actualThreads2, actualThreadsBatch2))
            } finally {
                LlamaLogDispatcher.FlushNativeLogs()
            }
        }
    }
}
