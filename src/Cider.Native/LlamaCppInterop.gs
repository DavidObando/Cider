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

// Low-level P/Invoke bindings to libllama (llama.cpp 0.9.0) with automatic macOS Homebrew dylib resolution.
public shared class LlamaCppInterop {
    public const LLAMA_TOKEN_NULL int32 = -1
    public const LLAMA_PROCESS_TYPE_ENCODE int32 = 0
    public const LLAMA_PROCESS_TYPE_DECODE int32 = 1
    public const LLAMA_STATE_SEQ_FLAGS_NONE uint32 = 0U
    public const LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY uint32 = 1U
    public const LLAMA_STATE_SEQ_FLAGS_ON_DEVICE uint32 = 2U

    private let syncLock object = Object()
    private var cachedHandle nint = IntPtr.Zero
    private var backendInitialized bool = false
    private var resolverRegistered bool = RegisterResolver()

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
                    return IntPtr.Zero
                }
            )
        } catch (Exception) {
            // Ignore if a resolver was already registered on this assembly.

        }
        return true
    }

    public func TryLoadLlamaLibrary() nint {
        if cachedHandle != IntPtr.Zero {
            return cachedHandle
        }

        lock syncLock {
            if cachedHandle != IntPtr.Zero {
                return cachedHandle
            }

            let envOverride = Environment.GetEnvironmentVariable("CIDER_LLAMA_LIB")
            if let customLib = envOverride && customLib.Length > 0 {
                if NativeLibrary.TryLoad(customLib, out let customHandle) && customHandle != IntPtr.Zero {
                    cachedHandle = customHandle
                    return cachedHandle
                }
            }

            let candidates = []string{
                "/opt/homebrew/lib/libllama.dylib",
                "/opt/homebrew/opt/llama.cpp/lib/libllama.dylib",
                "/usr/local/lib/libllama.dylib",
                "libllama.dylib",
                "llama.dll",
                "libllama.so"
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

    // Safely checks whether libllama can be dynamically loaded on the current machine.
    public func IsAvailable() bool {
        EnsureResolver()
        return TryLoadLlamaLibrary() != IntPtr.Zero
    }

    // Ensures llama_backend_init() has been called once in the current process.
    public func EnsureBackendInitialized() {
        EnsureResolver()
        if backendInitialized {
            return
        }
        lock syncLock {
            if !backendInitialized {
                llama_backend_init()
                backendInitialized = true
            }
        }
    }

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_backend_init();

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_backend_free();

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    @return: MarshalAs(UnmanagedType.U1)
    public func llama_supports_mmap() bool;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    @return: MarshalAs(UnmanagedType.U1)
    public func llama_supports_gpu_offload() bool;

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
    @return: MarshalAs(UnmanagedType.U1)
    public func llama_model_is_recurrent(model nint) bool;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    @return: MarshalAs(UnmanagedType.U1)
    public func llama_model_is_hybrid(model nint) bool;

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
    @return: MarshalAs(UnmanagedType.U1)
    public func llama_memory_seq_rm(mem nint, seqId int32, p0 int32, p1 int32) bool;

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
    public func llama_batch_ext_init(ctx nint) nint;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_batch_ext_free(batch nint);

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_batch_ext_clear(batch nint);

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_batch_ext_add_token(batch nint, seqId int32, tokenId int32) int32;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    @return: MarshalAs(UnmanagedType.U1)
    public func llama_batch_ext_set_pos(batch nint, idx int32, ref pos int32) bool;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    @return: MarshalAs(UnmanagedType.U1)
    public func llama_batch_ext_set_output_logits(
        batch nint,
        idx int32,
        @MarshalAs(UnmanagedType.U1) value bool
    ) bool;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_process(ctx nint, processType int32, batch nint) int32;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_get_logits_ith(ctx nint, i int32) nint;

    @DllImport("llama", CallingConvention: CallingConvention.Cdecl)
    public func llama_get_logits(ctx nint) nint;
}
