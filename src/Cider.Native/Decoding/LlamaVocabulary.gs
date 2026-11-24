package Cider.Native

import System
import System.Runtime.InteropServices
import System.Text

// Tokenization and detokenization over a llama_vocab pointer. The model that owns the vocabulary
// must outlive this object.
public class LlamaVocabulary {
    private let vocabPtr nint
    private let nVocab int32
    private var pieces([][]uint8)? = nil
    private let syncRoot object = Object()

    public init(vocab nint) {
        if vocab == IntPtr.Zero {
            throw ArgumentException("vocab pointer is null", "vocab")
        }
        vocabPtr = vocab
        nVocab = LlamaCppInterop.llama_vocab_n_tokens(vocab)
    }

    public prop Handle nint -> vocabPtr
    public prop Count int32 -> nVocab
    public prop BosToken int32 -> LlamaCppInterop.llama_vocab_bos(vocabPtr)
    public prop EosToken int32 -> LlamaCppInterop.llama_vocab_eos(vocabPtr)

    // True for end-of-generation tokens (EOS, EOT, <|im_end|> and similar).
    public func IsEndOfGeneration(token int32) bool -> LlamaCppInterop.llama_vocab_is_eog(vocabPtr, token) != uint8(0)

    public func IsControl(token int32) bool -> LlamaCppInterop.llama_vocab_is_control(vocabPtr, token) != uint8(0)

    // Counts exact tokens for UTF-8 text via llama_tokenize without allocating a token ID buffer.
    public func CountTokens(text string, addSpecial bool = false, parseSpecial bool = true) int32 {
        if text.Length == 0 && !addSpecial {
            return 0
        }
        let utf8Bytes = Encoding.UTF8.GetBytes(text)
        let byteLen = utf8Bytes.Length
        let textPtr = Marshal.AllocHGlobal(
            if byteLen > 0 {
                byteLen
            } else {
                1
            }
        )
        try {
            if byteLen > 0 {
                Marshal.Copy(utf8Bytes, 0, textPtr, byteLen)
            } else {
                Marshal.WriteByte(textPtr, 0, uint8(0))
            }
            let n = LlamaCppInterop.llama_tokenize(vocabPtr, textPtr, byteLen, IntPtr.Zero, 0, addSpecial, parseSpecial)
            if n == Int32.MinValue {
                throw OverflowException("llama_tokenize token count overflowed int32")
            }
            return if n < 0 {
                -n
            } else {
                n
            }
        } finally {
            Marshal.FreeHGlobal(textPtr)
        }
    }

    // Tokenizes UTF-8 text with llama_tokenize. parseSpecial maps special-token text such as
    // "<|im_start|>" to its token id.
    public func Tokenize(text string, addSpecial bool = false, parseSpecial bool = true)[]int32 {
        if text.Length == 0 && !addSpecial {
            return []int32{}
        }
        let utf8Bytes = Encoding.UTF8.GetBytes(text)
        let byteLen = utf8Bytes.Length
        let textPtr = Marshal.AllocHGlobal(
            if byteLen > 0 {
                byteLen
            } else {
                1
            }
        )
        try {
            if byteLen > 0 {
                Marshal.Copy(utf8Bytes, 0, textPtr, byteLen)
            } else {
                Marshal.WriteByte(textPtr, 0, uint8(0))
            }
            var maxTokens = byteLen + 16
            var tokensPtr = Marshal.AllocHGlobal(maxTokens * 4)
            try {
                var n = LlamaCppInterop.llama_tokenize(
                    vocabPtr,
                    textPtr,
                    byteLen,
                    tokensPtr,
                    maxTokens,
                    addSpecial,
                    parseSpecial
                )
                if n < 0 && n != Int32.MinValue {
                    maxTokens = -n
                    Marshal.FreeHGlobal(tokensPtr)
                    tokensPtr = Marshal.AllocHGlobal(maxTokens * 4)
                    n = LlamaCppInterop.llama_tokenize(
                        vocabPtr,
                        textPtr,
                        byteLen,
                        tokensPtr,
                        maxTokens,
                        addSpecial,
                        parseSpecial
                    )
                }
                if n <= 0 {
                    return []int32{}
                }
                let result = [n]int32
                Marshal.Copy(tokensPtr, result, 0, n)
                return result
            } finally {
                Marshal.FreeHGlobal(tokensPtr)
            }
        } finally {
            Marshal.FreeHGlobal(textPtr)
        }
    }

    // Raw bytes of one token. A piece may hold part of a multi-byte UTF-8 character; feed pieces
    // through Utf8PieceDecoder (or use Detokenize) to get text. special renders control tokens.
    public func TokenToPiece(token int32, special bool = false)[]uint8 {
        var cap = 64
        while true {
            let buf = Marshal.AllocHGlobal(cap)
            try {
                let n = LlamaCppInterop.llama_token_to_piece(vocabPtr, token, buf, cap, 0, special)
                if n >= 0 {
                    let bytes = [n]uint8
                    if n > 0 {
                        Marshal.Copy(buf, bytes, 0, n)
                    }
                    return bytes
                }
                cap = -n
            } finally {
                Marshal.FreeHGlobal(buf)
            }
        }
        return []uint8{}
    }

    // Decodes a token sequence to text with llama_detokenize (incomplete trailing UTF-8 becomes U+FFFD).
    public func Detokenize(tokens[]int32, removeSpecial bool = false, unparseSpecial bool = false) string {
        if tokens.Length == 0 {
            return ""
        }
        let tokPtr = Marshal.AllocHGlobal(tokens.Length * 4)
        try {
            Marshal.Copy(tokens, 0, tokPtr, tokens.Length)
            var cap = tokens.Length * 8 + 16
            while true {
                let buf = Marshal.AllocHGlobal(cap)
                try {
                    let n = LlamaCppInterop.llama_detokenize(
                        vocabPtr,
                        tokPtr,
                        tokens.Length,
                        buf,
                        cap,
                        removeSpecial,
                        unparseSpecial
                    )
                    if n >= 0 {
                        let bytes = [n]uint8
                        if n > 0 {
                            Marshal.Copy(buf, bytes, 0, n)
                        }
                        return Encoding.UTF8.GetString(bytes)
                    }
                    if n == Int32.MinValue {
                        throw InvalidOperationException("llama_detokenize failed")
                    }
                    cap = -n
                } finally {
                    Marshal.FreeHGlobal(buf)
                }
            }
        } finally {
            Marshal.FreeHGlobal(tokPtr)
        }
        return ""
    }

    // Bytes of every vocabulary token (control tokens rendered), computed once. Useful for building
    // token masks from text predicates.
    public func AllPieces()[][]uint8 {
        lock syncRoot {
            if let cached = pieces {
                return cached
            }
            let all = [nVocab][]uint8
            for t in 0 ... nVocab {
                all[t] = TokenToPiece(t, true)
            }
            pieces = all
            return all
        }
    }
}
