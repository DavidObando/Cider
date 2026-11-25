package Cider

import System
import System.Collections.Generic
import System.Text
import System.Threading

// Validates that candidate answer labels encode to exactly one distinct vocabulary token at
// the active assistant prefill readout boundary without splitting, merging, or colliding.
public shared class LabelTokenValidator {
    // Returns true iff compact boundaryPrefix is proven token-equivalent to the trailing tokens of questionSuffix:
    // questionSuffix ends with boundaryPrefix, boundaryPrefix starts with a vocabulary special/control token
    // (which resets BPE/SPM tokenization at that boundary), and suffixTokens ends with the exact boundaryTokens.
    public func IsCompactBoundaryProvenEquivalent(
        questionSuffix string,
        boundaryPrefix string,
        suffixTokens[]int32,
        boundaryTokens[]int32,
        isSpecialToken(int32) -> bool
    ) bool {
        if questionSuffix.Length == 0 || boundaryPrefix.Length == 0 || boundaryTokens.Length == 0 {
            return false
        }
        if !questionSuffix.EndsWith(boundaryPrefix, StringComparison.Ordinal) {
            return false
        }
        if !isSpecialToken(boundaryTokens[0]) {
            return false
        }
        if suffixTokens.Length < boundaryTokens.Length {
            return false
        }
        let offset = suffixTokens.Length - boundaryTokens.Length
        for i in 0 ... boundaryTokens.Length {
            if suffixTokens[offset + i] != boundaryTokens[i] {
                return false
            }
        }
        return true
    }

    // Validates a single candidate label at the readout boundary against pre-tokenized baseTokens.
    // Returns the exact vocabulary token ID to read logits from, or throws InvalidLabelTokenException.
    public func ValidateSingleLabelAtBoundary(
        boundaryPrefix string,
        labelToken string,
        baseTokens[]int32,
        tokenizeWithBoundary(string) -> []int32,
        detokenizePiece((int32) -> string)? = nil,
        vocabSize int32 = 0,
        layoutName string = "",
        modelName string = "",
        prefillDisplay string = ""
    ) int32 {
        let effectivePrefill = if prefillDisplay.Length > 0 {
            prefillDisplay
        } else {
            boundaryPrefix
        }

        if string.IsNullOrEmpty(labelToken) {
            throw InvalidLabelTokenException(
                labelToken ?? "",
                LabelTokenValidationFailure.EmptyLabel,
                0,
                []int32{},
                []string{},
                effectivePrefill,
                layoutName,
                modelName,
                FormatErrorMessage("", "Option label token must not be empty", effectivePrefill, layoutName, modelName)
            )
        }

        let combined = tokenizeWithBoundary(boundaryPrefix + labelToken)
        let baseLen = baseTokens.Length

        // Verify the boundary prefix remained completely intact (no BPE/SPM merge across prefill + label).
        if combined.Length < baseLen {
            let pieces = CollectPieces(combined, detokenizePiece)
            throw InvalidLabelTokenException(
                labelToken,
                LabelTokenValidationFailure.BoundaryMerge,
                0,
                combined,
                pieces,
                effectivePrefill,
                layoutName,
                modelName,
                FormatErrorMessage(
                    labelToken,
                    "merged across the assistant prefill boundary (prefix had $baseLen tokens, combined had ${combined.Length} tokens${FormatPiecesSuffix(pieces)})",
                    effectivePrefill,
                    layoutName,
                    modelName
                )
            )
        }

        var prefixIntact = true
        for k in 0 ... baseLen {
            if combined[k] != baseTokens[k] {
                prefixIntact = false
                break
            }
        }

        if !prefixIntact {
            let tailStart = Math.Max(0, baseLen - 1)
            let deltaIds = SliceTail(combined, tailStart)
            let pieces = CollectPieces(deltaIds, detokenizePiece)
            let addedCount = Math.Max(0, combined.Length - baseLen)
            throw InvalidLabelTokenException(
                labelToken,
                LabelTokenValidationFailure.BoundaryMerge,
                addedCount,
                deltaIds,
                pieces,
                effectivePrefill,
                layoutName,
                modelName,
                FormatErrorMessage(
                    labelToken,
                    "merged with the preceding assistant prefill token (prefix length $baseLen mutated; combined length ${combined.Length}${FormatPiecesSuffix(pieces)})",
                    effectivePrefill,
                    layoutName,
                    modelName
                )
            )
        }

        let addedTokens = combined.Length - baseLen
        if addedTokens != 1 {
            let deltaIds = SliceTail(combined, baseLen)
            let pieces = CollectPieces(deltaIds, detokenizePiece)
            throw InvalidLabelTokenException(
                labelToken,
                LabelTokenValidationFailure.NotSingleToken,
                addedTokens,
                deltaIds,
                pieces,
                effectivePrefill,
                layoutName,
                modelName,
                FormatErrorMessage(
                    labelToken,
                    "encoded into $addedTokens tokens at the readout boundary instead of exactly 1 token${FormatPiecesSuffix(pieces)}",
                    effectivePrefill,
                    layoutName,
                    modelName
                )
            )
        }

        let resolvedId = combined[baseLen]
        if resolvedId < 0 || (vocabSize > 0 && resolvedId >= vocabSize) {
            let ids = []int32{resolvedId}
            let pieces = CollectPieces(ids, detokenizePiece)
            throw InvalidLabelTokenException(
                labelToken,
                LabelTokenValidationFailure.OutOfVocabRange,
                1,
                ids,
                pieces,
                effectivePrefill,
                layoutName,
                modelName,
                FormatErrorMessage(
                    labelToken,
                    "resolved to out-of-range token ID $resolvedId (vocab size $vocabSize)",
                    effectivePrefill,
                    layoutName,
                    modelName
                )
            )
        }

        return resolvedId
    }

    // Validates all candidate labels for a branch and guarantees every label resolves to a pairwise distinct token ID.
    public func ValidateBranchLabels(
        boundaryPrefix string,
        labels[]LabelBinding,
        tokenizeWithBoundary(string) -> []int32,
        detokenizePiece((int32) -> string)? = nil,
        vocabSize int32 = 0,
        layoutName string = "",
        modelName string = "",
        prefillDisplay string = "",
        cancellationToken CancellationToken = default(CancellationToken)
    )[]int32 {
        cancellationToken.ThrowIfCancellationRequested()
        let effectivePrefill = if prefillDisplay.Length > 0 {
            prefillDisplay
        } else {
            boundaryPrefix
        }
        let baseTokens = if boundaryPrefix.Length > 0 {
            tokenizeWithBoundary(boundaryPrefix)
        } else {
            []int32{}
        }

        let resolvedIds = [labels.Length]int32
        let seenTokenToLabel = map[int32, string]{}
        for i in 0 ... labels.Length {
            cancellationToken.ThrowIfCancellationRequested()
            let labelStr = labels[i].LabelToken
            let tokenId = ValidateSingleLabelAtBoundary(
                boundaryPrefix,
                labelStr,
                baseTokens,
                tokenizeWithBoundary,
                detokenizePiece,
                vocabSize,
                layoutName,
                modelName,
                effectivePrefill
            )
            if seenTokenToLabel.TryGetValue(tokenId, out let existingLabel) {
                let ids = []int32{tokenId}
                let pieces = CollectPieces(ids, detokenizePiece)
                throw InvalidLabelTokenException(
                    labelStr,
                    LabelTokenValidationFailure.DuplicateTokenId,
                    1,
                    ids,
                    pieces,
                    effectivePrefill,
                    layoutName,
                    modelName,
                    FormatErrorMessage(
                        labelStr,
                        "collided with candidate label '$existingLabel' on token ID $tokenId${FormatPiecesSuffix(pieces)}",
                        effectivePrefill,
                        layoutName,
                        modelName
                    )
                )
            }
            seenTokenToLabel[tokenId] = labelStr
            resolvedIds[i] = tokenId
        }
        return resolvedIds
    }

    private func SliceTail(tokens[]int32, start int32)[]int32 {
        if start >= tokens.Length {
            return []int32{}
        }
        let clampedStart = Math.Max(0, start)
        let len = tokens.Length - clampedStart
        let tail = [len]int32
        for i in 0 ... len {
            tail[i] = tokens[clampedStart + i]
        }
        return tail
    }

    private func CollectPieces(tokenIds[]int32, detokenizePiece((int32) -> string)?)[]string {
        guard let detok = detokenizePiece else {
            return []string{}
        }
        let pieces = [tokenIds.Length]string
        for i in 0 ... tokenIds.Length {
            try {
                pieces[i] = detok(tokenIds[i])
            } catch (Exception) {
                pieces[i] = "#${tokenIds[i]}"
            }
        }
        return pieces
    }

    private func FormatPiecesSuffix(pieces[]string) string {
        if pieces.Length == 0 {
            return ""
        }
        let sb = StringBuilder()
        sb.Append(" [")
        for i in 0 ... pieces.Length {
            if i > 0 {
                sb.Append(", ")
            }
            sb.Append(CanonicalJson.EscapeString(pieces[i]))
        }
        sb.Append(']')
        return sb.ToString()
    }

    private func FormatErrorMessage(
        labelToken string,
        detail string,
        prefill string,
        layoutName string,
        modelName string
    ) string {
        let sb = StringBuilder()
        if labelToken.Length > 0 {
            sb.Append("Invalid label token '$labelToken': $detail")
        } else {
            sb.Append(detail)
        }
        let hasMeta = layoutName.Length > 0 || modelName.Length > 0 || prefill.Length > 0
        if hasMeta {
            sb.Append(" (")
            var wrote = false
            if layoutName.Length > 0 {
                sb.Append("layout: '$layoutName'")
                wrote = true
            }
            if modelName.Length > 0 {
                if wrote {
                    sb.Append(", ")
                }
                sb.Append("model: '$modelName'")
                wrote = true
            }
            if prefill.Length > 0 {
                if wrote {
                    sb.Append(", ")
                }
                sb.Append("prefill: ")
                sb.Append(CanonicalJson.EscapeString(prefill))
            }
            sb.Append(')')
        }
        return sb.ToString()
    }
}
