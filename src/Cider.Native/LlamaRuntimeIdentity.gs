package Cider.Native

import System
import System.IO
import System.Runtime.InteropServices

// A registered backend and the native module that implements it, when the loader can resolve it.
public class LlamaRuntimeBackendIdentity {
    public let Name string
    public let LibraryPath string?

    internal init(name string, libraryPath string?) {
        Name = name
        LibraryPath = libraryPath
    }
}

// A snapshot of the libraries currently loaded by the process. A build tag is inferred from a
// known ggml commit; it does not prove that independently supplied llama and ggml binaries match.
public class LlamaRuntimeIdentity {
    public let ExpectedLlamaRelease string
    public let LlamaVersion string?
    public let LlamaBuild string?
    public let GgmlVersion string?
    public let GgmlCommit string?
    public let LlamaLibraryPath string?
    public let GgmlLibraryPath string?
    public let GgmlBaseLibraryPath string?
    public let BackendRegistryAvailable bool
    public let Backends[]LlamaRuntimeBackendIdentity

    internal init(
        expectedLlamaRelease string,
        llamaVersion string?,
        llamaBuild string?,
        ggmlVersion string?,
        ggmlCommit string?,
        llamaLibraryPath string?,
        ggmlLibraryPath string?,
        ggmlBaseLibraryPath string?,
        backendRegistryAvailable bool,
        backends[]LlamaRuntimeBackendIdentity
    ) {
        ExpectedLlamaRelease = expectedLlamaRelease
        LlamaVersion = llamaVersion
        LlamaBuild = llamaBuild
        GgmlVersion = ggmlVersion
        GgmlCommit = ggmlCommit
        LlamaLibraryPath = llamaLibraryPath
        GgmlLibraryPath = ggmlLibraryPath
        GgmlBaseLibraryPath = ggmlBaseLibraryPath
        BackendRegistryAvailable = backendRegistryAvailable
        Backends = backends
    }
}

@UnmanagedFunctionPointer(CallingConvention.Cdecl)
internal delegate NativeStringExport() nint;

@UnmanagedFunctionPointer(CallingConvention.Cdecl)
internal delegate NativeBackendRegCountExport() nuint;

@UnmanagedFunctionPointer(CallingConvention.Cdecl)
internal delegate NativeBackendRegGetExport(index nuint) nint;

@UnmanagedFunctionPointer(CallingConvention.Cdecl)
internal delegate NativeBackendRegNameExport(reg nint) nint;

@StructLayout(LayoutKind.Sequential)
internal struct NativeDlInfo {
    public var FileName nint
    public var BaseAddress nint
    public var SymbolName nint
    public var SymbolAddress nint
}

internal shared class NativeRuntimeInspector {
    @DllImport("libdl.so.2", EntryPoint: "dladdr", CallingConvention: CallingConvention.Cdecl)
    private func LinuxDlAddr(address nint, ref info NativeDlInfo) int32;

    @DllImport("libc", EntryPoint: "dladdr", CallingConvention: CallingConvention.Cdecl)
    private func LibcDlAddr(address nint, ref info NativeDlInfo) int32;

    @DllImport("/usr/lib/libSystem.B.dylib", EntryPoint: "dladdr", CallingConvention: CallingConvention.Cdecl)
    private func MacDlAddr(address nint, ref info NativeDlInfo) int32;

    @DllImport("kernel32.dll", EntryPoint: "GetModuleHandleExW")
    private func GetModuleHandleFromAddress(flags uint32, address nint, ref module nint) int32;

    @DllImport("kernel32.dll", EntryPoint: "GetModuleHandleW", CharSet: CharSet.Unicode, ExactSpelling: true)
    private func GetModuleHandleByName(name string) nint;

    @DllImport("kernel32.dll", EntryPoint: "GetModuleFileNameW")
    private func GetModuleFileName(module nint, buffer nint, size uint32) uint32;

    internal func LoadedWindowsModule(name string) nint {
        if RuntimeInformation.IsOSPlatform(OSPlatform.Windows) {
            return GetModuleHandleByName(name)
        }
        return IntPtr.Zero
    }

    internal func ExportAddress(primary nint, fallback nint, name string) nint {
        if primary != IntPtr.Zero && NativeLibrary.TryGetExport(primary, name, out let first) {
            return first
        }
        if fallback != IntPtr.Zero && fallback != primary && NativeLibrary.TryGetExport(
            fallback,
            name,
            out let second
        ) {
            return second
        }
        return IntPtr.Zero
    }

    internal func ExportString(address nint) string? {
        if address == IntPtr.Zero {
            return nil
        }
        let call = Marshal.GetDelegateForFunctionPointer[NativeStringExport](address)
        let ptr = call()
        if ptr == IntPtr.Zero {
            return nil
        }
        let value = Marshal.PtrToStringUTF8(ptr)
        if let text = value && !String.IsNullOrWhiteSpace(text) && !String.Equals(
            text,
            "unknown",
            StringComparison.OrdinalIgnoreCase
        ) {
            return text
        }
        return nil
    }

    internal func KnownLlamaBuild(commit string?) string? {
        guard let value = commit && value.Length >= 9 else {
            return nil
        }
        if "6530e17ae042d7220bd28ae911a00053c9dca426".StartsWith(value, StringComparison.OrdinalIgnoreCase) {
            return "b13696"
        }
        if "1579b02545274244eb159d204218d8dfab37baf0".StartsWith(value, StringComparison.OrdinalIgnoreCase) {
            return "b12977"
        }
        if "cd959bae99ff4bed22bef2604f45241c09bbb8c8".StartsWith(value, StringComparison.OrdinalIgnoreCase) {
            return "b12110"
        }
        return nil
    }

    internal func ModulePath(address nint) string? {
        if address == IntPtr.Zero {
            return nil
        }
        try {
            if RuntimeInformation.IsOSPlatform(OSPlatform.Windows) {
                return WindowsModulePath(address)
            }
            var info = default(NativeDlInfo)
            var found = 0
            if RuntimeInformation.IsOSPlatform(OSPlatform.OSX) {
                found = MacDlAddr(address, ref info)
            } else if RuntimeInformation.IsOSPlatform(OSPlatform.Linux) {
                try {
                    found = LinuxDlAddr(address, ref info)
                } catch (DllNotFoundException) {
                    found = LibcDlAddr(address, ref info)
                } catch (EntryPointNotFoundException) {
                    found = LibcDlAddr(address, ref info)
                }
            }
            if found != 0 && info.FileName != IntPtr.Zero {
                let path = Marshal.PtrToStringUTF8(info.FileName)
                if let p = path && Path.IsPathFullyQualified(p) {
                    return p
                }
            }
        } catch (DllNotFoundException) { } catch (EntryPointNotFoundException) { }
        return nil
    }

    private func WindowsModulePath(address nint) string? {
        var module = IntPtr.Zero
        // FROM_ADDRESS | UNCHANGED_REFCOUNT: inspect the loaded module without loading another one.
        if GetModuleHandleFromAddress(6U, address, ref module) == 0 || module == IntPtr.Zero {
            return nil
        }
        let capacity = 32768U
        let buffer = Marshal.AllocHGlobal(int32(capacity) * 2)
        try {
            let length = GetModuleFileName(module, buffer, capacity)
            if length == 0U || length >= capacity {
                return nil
            }
            return Marshal.PtrToStringUni(buffer, int32(length))
        } finally {
            Marshal.FreeHGlobal(buffer)
        }
    }
}
