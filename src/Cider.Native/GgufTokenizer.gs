package Cider.Native

import Cider
import System
import System.Collections.Generic
import System.Text
import System.Threading

// GPT-2 / Qwen byte-level BPE tokenizer initialized from GGUF vocabulary and merge tables.
public class GgufTokenizer {
    private var idToToken[]string = []string{}
    private var tokenToId map[string, int32] = map[string, int32]{}
    private var mergeRanks map[string, int32] = map[string, int32]{}
    private var byteToUnicode[]char = []char{}
    private var unicodeToByte map[char, uint8] = map[char, uint8]{}
    private var specialTokens[]string = []string{}

    shared {
        public const MaxPreTokenChunkChars int32 = 256

        public let DefaultSpecialTokens[]string = []string{
            "<|im_start|>",
            "<|im_end|>",
            "<|endoftext|>",
            "<think>",
            "</think>",
            "<|begin_of_text|>",
            "<|end_of_text|>",
            "<|start_header_id|>",
            "<|end_header_id|>",
            "<|eot_id|>",
            "<|eom_id|>",
            "<bos>",
            "<eos>",
            "<start_of_turn>",
            "<end_of_turn>",
            "<pad>",
            "<|system|>",
            "<|user|>",
            "<|assistant|>",
            "<|end|>",
            "[INST]",
            "[/INST]",
            "<s>",
            "</s>"
        }

        public func FromGguf(gguf GgufFile) GgufTokenizer {
            return GgufTokenizer(gguf)
        }

        // Constructs the reversible 256-entry GPT-2 / Qwen byte-to-unicode lookup tables.
        public func BuildByteToUnicodeMap()(byteToUni[]char, uniToByte map[char, uint8]) {
            let b2u = [256]char
            let u2b = map[char, uint8]{}
            let isDirect = [256]bool

            for b in 33 ... 127 {
                isDirect[b] = true
            }
            for b in 161 ... 173 {
                isDirect[b] = true
            }
            for b in 174 ... 256 {
                isDirect[b] = true
            }

            var extraIndex = 0
            for b in 0 ... 256 {
                let ch = if isDirect[b] {
                    char(b)
                } else {
                    let mapped = char(256 + extraIndex)
                    extraIndex = extraIndex + 1
                    mapped
                }
                b2u[b] = ch
                u2b[ch] = uint8(b)
            }

            return b2u, u2b
        }
    }

    public init(gguf GgufFile) {
        Initialize(gguf.GetStringArray("tokenizer.ggml.tokens"), gguf.GetStringArray("tokenizer.ggml.merges"))
    }

    public init(tokens[]string) {
        Initialize(tokens, []string{})
    }

    public init(tokens[]string, merges[]string) {
        Initialize(tokens, merges)
    }

    private func Initialize(tokens[]string, merges[]string) {
        idToToken = tokens
        let tokMap = map[string, int32]{}
        for i in 0 ... tokens.Length {
            let t = tokens[i]
            if !tokMap.ContainsKey(t) {
                tokMap[t] = i
            }
        }
        tokenToId = tokMap

        let ranks = map[string, int32]{}
        for i in 0 ... merges.Length {
            let m = merges[i]
            if m.Length > 0 && !ranks.ContainsKey(m) {
                ranks[m] = i
            }
        }
        mergeRanks = ranks

        let (b2u, u2b) = BuildByteToUnicodeMap()
        byteToUnicode = b2u
        unicodeToByte = u2b

        let specials = List[string]()
        for s in DefaultSpecialTokens {
            specials.Add(s)
        }
        for i in 0 ... tokens.Length {
            let t = tokens[i]
            if t.Length >= 4 && t.StartsWith("<|") && t.EndsWith("|>") {
                var exists = false
                for j in 0 ... specials.Count {
                    if specials[j] == t {
                        exists = true
                        break
                    }
                }
                if !exists {
                    specials.Add(t)
                }
            }
        }

        let specArr = [specials.Count]string
        for i in 0 ... specials.Count {
            specArr[i] = specials[i]
        }
        specialTokens = specArr
    }

    public prop VocabSize int32 -> idToToken.Length
    public prop Tokens[]string -> idToToken
    public prop ByteToUnicode[]char -> byteToUnicode
    public prop UnicodeToByte map[char, uint8] -> unicodeToByte

    public func TryGetTokenId(token string, out tokenId int32) bool {
        return tokenToId.TryGetValue(token, out tokenId)
    }

    public func GetTokenById(id int32) string {
        if id >= 0 && id < idToToken.Length {
            return idToToken[id]
        }
        return ""
    }

    // Encodes text into GGUF vocabulary token IDs using Qwen special-token splitting and byte-level BPE.
    public func Encode(text string, parseSpecial bool = true)[]int32 {
        if text.Length == 0 || idToToken.Length == 0 {
            return []int32{}
        }

        let output = List[int32]()
        if !parseSpecial {
            EncodePlainSegment(text, output)
            return ListToArray(output)
        }

        var pos = 0
        let len = text.Length
        while pos < len {
            let (matchPos, matchIdx) = FindNextSpecialToken(text, pos)
            if matchPos < 0 {
                EncodePlainSegment(text[pos ..], output)
                break
            }

            if matchPos > pos {
                EncodePlainSegment(text[pos .. matchPos], output)
            }

            let specialStr = specialTokens[matchIdx]
            if tokenToId.TryGetValue(specialStr, out let specialId) {
                output.Add(specialId)
            } else {
                EncodePlainSegment(specialStr, output)
            }
            pos = matchPos + specialStr.Length
        }

        return ListToArray(output)
    }

    // Decodes a sequence of token IDs back into a UTF-8 string.
    public func Decode(ids[]int32) string {
        if ids.Length == 0 {
            return ""
        }

        let byteBuffer = List[uint8]()
        for i in 0 ... ids.Length {
            let id = ids[i]
            if id < 0 || id >= idToToken.Length {
                continue
            }

            let tok = idToToken[id]
            if IsSpecialTokenString(tok) {
                let rawUtf8 = Encoding.UTF8.GetBytes(tok)
                for b in rawUtf8 {
                    byteBuffer.Add(b)
                }
            } else {
                for cIdx in 0 ... tok.Length {
                    let ch = tok[cIdx]
                    if unicodeToByte.TryGetValue(ch, out let b) {
                        byteBuffer.Add(b)
                    } else {
                        let charUtf8 = Encoding.UTF8.GetBytes(ch.ToString())
                        for cb in charUtf8 {
                            byteBuffer.Add(cb)
                        }
                    }
                }
            }
        }

        let bytes = [byteBuffer.Count]uint8
        for i in 0 ... byteBuffer.Count {
            bytes[i] = byteBuffer[i]
        }
        return Encoding.UTF8.GetString(bytes)
    }

    // Resolves a single-token option label (e.g., "A", "B", "0", "1", "AA") to its exact vocabulary token ID.
    // Throws InvalidLabelTokenException (subclass of DecisionValidationException) if the label is missing or splits into multiple tokens.
    public func ResolveSingleTokenLabel(labelToken string) int32 {
        if string.IsNullOrEmpty(labelToken) {
            throw InvalidLabelTokenException(
                "",
                LabelTokenValidationFailure.EmptyLabel,
                0,
                []int32{},
                []string{},
                "",
                "",
                "",
                "Option label token must not be empty"
            )
        }

        let bpeLabel = ToByteLevelString(labelToken)
        if mergeRanks.Count > 0 && labelToken.Length > 1 {
            let encoded = Encode(labelToken, false)
            if encoded.Length == 1 {
                return encoded[0]
            }
            if tokenToId.TryGetValue(bpeLabel, out let exactBpeId) {
                return exactBpeId
            }
            if tokenToId.TryGetValue(labelToken, out let exactRawId) {
                return exactRawId
            }
            throw InvalidLabelTokenException(
                labelToken,
                LabelTokenValidationFailure.NotSingleToken,
                encoded.Length,
                encoded,
                GetTokenPieces(encoded),
                "",
                "",
                "",
                "Option label '$labelToken' splits into ${encoded.Length} tokens instead of a single atomic token"
            )
        }

        if tokenToId.TryGetValue(bpeLabel, out let bpeId) {
            return bpeId
        }
        if tokenToId.TryGetValue(labelToken, out let rawId) {
            return rawId
        }

        let fallback = Encode(labelToken, false)
        if fallback.Length == 1 && MatchesExactTokenText(fallback[0], labelToken, bpeLabel) {
            return fallback[0]
        }

        throw InvalidLabelTokenException(
            labelToken,
            LabelTokenValidationFailure.NotSingleToken,
            fallback.Length,
            fallback,
            GetTokenPieces(fallback),
            "",
            "",
            "",
            "Option label '$labelToken' does not resolve to a single vocabulary token"
        )
    }

    // Validates that labelToken encodes to exactly 1 token at the given readout boundaryPrefix
    // without splitting or merging with the preceding prefill token, and exists in the vocabulary.
    public func ResolveSingleTokenLabelAtBoundary(
        boundaryPrefix string,
        labelToken string,
        layoutName string = "",
        modelName string = "",
        prefillDisplay string = ""
    ) int32 {
        // First confirm the label itself is represented as a single vocabulary entry (not an unknown fallback).
        let _ = ResolveSingleTokenLabel(labelToken)
        let baseTokens = if boundaryPrefix.Length > 0 {
            Encode(boundaryPrefix, true)
        } else {
            []int32{}
        }
        return LabelTokenValidator.ValidateSingleLabelAtBoundary(
            boundaryPrefix,
            labelToken,
            baseTokens,
            text -> Encode(text, true),
            id -> GetTokenById(id),
            VocabSize,
            layoutName,
            modelName,
            prefillDisplay
        )
    }

    // Validates every candidate label on a PlannedQuestionBranch at the readout boundary and enforces distinct IDs.
    // Uses compact BoundaryPrefix only when proven token-equivalent to the trailing tokens of QuestionSuffix
    // (anchored by a recognized special token); otherwise validates directly against the full QuestionSuffix.
    public func ValidateBranchLabels(
        branch PlannedQuestionBranch,
        layoutName string = "",
        modelName string = "",
        cancellationToken CancellationToken = default(CancellationToken)
    )[]int32 {
        cancellationToken.ThrowIfCancellationRequested()
        let compactBoundary = if branch.BoundaryPrefix.Length > 0 {
            branch.BoundaryPrefix
        } else {
            branch.AssistantPrefill
        }
        var activeBoundary = compactBoundary
        if branch.QuestionSuffix.Length > 0 {
            let suffixTokens = Encode(branch.QuestionSuffix, true)
            cancellationToken.ThrowIfCancellationRequested()
            if compactBoundary.Length > 0 && branch.QuestionSuffix.EndsWith(compactBoundary, StringComparison.Ordinal) {
                let compactTokens = Encode(compactBoundary, true)
                if LabelTokenValidator.IsCompactBoundaryProvenEquivalent(
                    branch.QuestionSuffix,
                    compactBoundary,
                    suffixTokens,
                    compactTokens,
                    id -> IsSpecialTokenString(GetTokenById(id))
                ) {
                    activeBoundary = compactBoundary
                } else {
                    activeBoundary = branch.QuestionSuffix
                }
            } else {
                activeBoundary = branch.QuestionSuffix
            }
        }
        // Confirm each candidate exists in the vocabulary before boundary tokenization (guards unknown fallback).
        for i in 0 ... branch.Labels.Length {
            cancellationToken.ThrowIfCancellationRequested()
            let _ = ResolveSingleTokenLabel(branch.Labels[i].LabelToken)
        }
        return LabelTokenValidator.ValidateBranchLabels(
            activeBoundary,
            branch.Labels,
            text -> Encode(text, true),
            id -> GetTokenById(id),
            VocabSize,
            layoutName,
            modelName,
            branch.AssistantPrefill,
            cancellationToken
        )
    }

    private func MatchesExactTokenText(tokenId int32, rawLabel string, bpeLabel string) bool {
        let tok = GetTokenById(tokenId)
        return tok == rawLabel || tok == bpeLabel
    }

    private func GetTokenPieces(ids[]int32)[]string {
        let pieces = [ids.Length]string
        for i in 0 ... ids.Length {
            pieces[i] = GetTokenById(ids[i])
        }
        return pieces
    }

    public func TryResolveSingleTokenLabel(labelToken string, out tokenId int32) bool {
        tokenId = -1
        if string.IsNullOrEmpty(labelToken) {
            return false
        }
        try {
            tokenId = ResolveSingleTokenLabel(labelToken)
            return true
        } catch (Exception) {
            return false
        }
    }

    private func FindNextSpecialToken(text string, startPos int32)(matchPos int32, specialIdx int32) {
        var bestPos = -1
        var bestIdx = -1
        for i in 0 ... specialTokens.Length {
            let spec = specialTokens[i]
            if tokenToId.ContainsKey(spec) {
                let idx = text.IndexOf(spec, startPos, StringComparison.Ordinal)
                if idx >= 0 {
                    if bestPos < 0 || idx < bestPos || (idx == bestPos && spec.Length > specialTokens[bestIdx].Length) {
                        bestPos = idx
                        bestIdx = i
                    }
                }
            }
        }
        return bestPos, bestIdx
    }

    private func IsSpecialTokenString(tok string) bool {
        for i in 0 ... specialTokens.Length {
            if specialTokens[i] == tok {
                return true
            }
        }
        return false
    }

    private func EncodePlainSegment(segment string, output List[int32]) {
        if segment.Length == 0 {
            return
        }

        let preTokens = PreTokenize(segment)
        for i in 0 ... preTokens.Count {
            let piece = preTokens[i]
            EncodePiece(piece, output)
        }
    }

    // Splits plain text into GPT-2 / Qwen style pre-token chunks (attaching a leading space to word runs,
    // separating digits and punctuation) while capping contiguous runs at MaxPreTokenChunkChars (256)
    // so ApplyBpeToPiece runs in strictly bounded O(N) linear time even on megabyte whitespace-free inputs.
    private func PreTokenize(text string) List[string] {
        let chunks = List[string]()
        let n = text.Length
        var i = 0

        while i < n {
            let start = i
            let c0 = text[i]

            if c0 == ' ' && i + 1 < n && IsLetterChar(text[i + 1]) {
                i = i + 1
                while i < n && (i - start) < MaxPreTokenChunkChars && IsLetterChar(text[i]) {
                    i = i + 1
                }
                chunks.Add(text[start .. i])
                continue
            }

            if IsLetterChar(c0) {
                while i < n && (i - start) < MaxPreTokenChunkChars && IsLetterChar(text[i]) {
                    i = i + 1
                }
                chunks.Add(text[start .. i])
                continue
            }

            if IsDigitChar(c0) {
                // Qwen splits individual digits or short digit runs; keep single digits atomic when possible
                i = i + 1
                chunks.Add(text[start .. i])
                continue
            }

            if c0 == ' ' {
                while i < n && (i - start) < MaxPreTokenChunkChars && text[i] == ' ' {
                    i = i + 1
                }
                chunks.Add(text[start .. i])
                continue
            }

            if c0 == '\r' || c0 == '\n' {
                while i < n && (i - start) < MaxPreTokenChunkChars && (text[i] == '\r' || text[i] == '\n') {
                    i = i + 1
                }
                chunks.Add(text[start .. i])
                continue
            }

            // Punctuation or other contiguous symbol run capped at MaxPreTokenChunkChars
            i = i + 1
            chunks.Add(text[start .. i])
        }

        return chunks
    }

    private func IsLetterChar(c char) bool {
        return Char.IsLetter(c) || c == '_'
    }

    private func IsDigitChar(c char) bool {
        return c >= '0' && c <= '9'
    }

    private func ToByteLevelString(piece string) string {
        let utf8 = Encoding.UTF8.GetBytes(piece)
        let sb = StringBuilder(utf8.Length)
        for i in 0 ... utf8.Length {
            sb.Append(byteToUnicode[int32(utf8[i])])
        }
        return sb.ToString()
    }

    private func EncodePiece(piece string, output List[int32]) {
        let bpeStr = ToByteLevelString(piece)
        if bpeStr.Length == 0 {
            return
        }

        if mergeRanks.Count == 0 {
            if tokenToId.TryGetValue(bpeStr, out let directBpeId) {
                output.Add(directBpeId)
                return
            }
            if tokenToId.TryGetValue(piece, out let directRawId) {
                output.Add(directRawId)
                return
            }
            EncodeGreedyLongestMatch(bpeStr, output)
            return
        }

        let parts = ApplyBpeToPiece(bpeStr)
        for i in 0 ... parts.Length {
            let sym = parts[i]
            if tokenToId.TryGetValue(sym, out let symId) {
                output.Add(symId)
            } else {
                EncodeGreedyLongestMatch(sym, output)
            }
        }
    }

    private func ApplyBpeToPiece(bpeStr string)[]string {
        var parts = [bpeStr.Length]string
        for i in 0 ... bpeStr.Length {
            parts[i] = bpeStr[i].ToString()
        }

        while parts.Length > 1 {
            var bestRank = Int32.MaxValue
            var bestPairIdx = -1

            for i in 0 ... parts.Length - 1 {
                let pairKey = "${parts[i]} ${parts[i + 1]}"
                if mergeRanks.TryGetValue(pairKey, out let rank) {
                    if rank < bestRank {
                        bestRank = rank
                        bestPairIdx = i
                    }
                }
            }

            if bestPairIdx < 0 {
                break
            }

            let first = parts[bestPairIdx]
            let second = parts[bestPairIdx + 1]
            let mergedSymbol = "$first$second"

            let nextParts = List[string](parts.Length - 1)
            var idx = 0
            while idx < parts.Length {
                if idx + 1 < parts.Length && parts[idx] == first && parts[idx + 1] == second {
                    nextParts.Add(mergedSymbol)
                    idx = idx + 2
                } else {
                    nextParts.Add(parts[idx])
                    idx = idx + 1
                }
            }

            let nextArr = [nextParts.Count]string
            for k in 0 ... nextParts.Count {
                nextArr[k] = nextParts[k]
            }
            parts = nextArr
        }

        return parts
    }

    private func EncodeGreedyLongestMatch(bpeStr string, output List[int32]) {
        var pos = 0
        let n = bpeStr.Length
        while pos < n {
            var matched = false
            var end = n
            while end > pos {
                let sub = bpeStr[pos .. end]
                if tokenToId.TryGetValue(sub, out let id) {
                    output.Add(id)
                    pos = end
                    matched = true
                    break
                }
                end = end - 1
            }

            if !matched {
                let ch = bpeStr[pos]
                if unicodeToByte.TryGetValue(ch, out let rawByte) {
                    let asciiStr = char(rawByte).ToString()
                    if tokenToId.TryGetValue(asciiStr, out let rawCharId) {
                        output.Add(rawCharId)
                    } else if int32(rawByte) < idToToken.Length {
                        output.Add(int32(rawByte))
                    } else {
                        output.Add(0)
                    }
                } else {
                    output.Add(0)
                }
                pos = pos + 1
            }
        }
    }

    private func ListToArray(list List[int32])[]int32 {
        let arr = [list.Count]int32
        for i in 0 ... list.Count {
            arr[i] = list[i]
        }
        return arr
    }
}
