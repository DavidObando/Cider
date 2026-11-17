package Cider.Native

import System

// Supported in-process execution engines for direct GGUF model execution.
public enum NativeEngineKind {
    ManagedSelectiveHead,
    LlamaCppMetal,
    LlamaCppCpu,
    LlamaCppVulkan,
    LlamaCppCuda,
    // Another llama.cpp GPU backend (ROCm, SYCL, ...).
    LlamaCppGpu
}
