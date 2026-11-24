package Cider.Native

import Cider
import System
import System.Collections.Generic

// Selective K-row LM-head projection kernels and strided vocabulary partition estimator.
public shared class SelectiveLmHead {
    // Returns the byte stride of a single vocabulary row of length embdDim for the given GgmlType.
    public func GetRowByteStride(embdDim int32, type GgmlType) int64 {
        if embdDim <= 0 {
            return 0L
        }
        return switch type {
            case GgmlType.F32: int64(embdDim) * 4L
            case GgmlType.F16: int64(embdDim) * 2L
            case GgmlType.BF16: int64(embdDim) * 2L
            case GgmlType.Q8_0: int64((embdDim + 31) / 32) * 34L
            case GgmlType.Q4_0: int64((embdDim + 31) / 32) * 18L
            case GgmlType.Q4_K: int64((embdDim + 255) / 256) * 144L
            case GgmlType.Q6_K: int64((embdDim + 255) / 256) * 210L
            default: GgufFile.ComputeTensorByteLength([]uint64{uint64(embdDim)}, type)
        }
    }

    // Returns the byte offset of row tokenId in an unembedding tensor of shape [vocabSize, embdDim].
    public func RowOffset(tokenId int32, embdDim int32, type GgmlType) int64 {
        return int64(tokenId) * GetRowByteStride(embdDim, type)
    }

    // Alias for RowOffset.
    public func GetRowOffset(tokenId int32, embdDim int32, type GgmlType) int64 {
        return int64(tokenId) * GetRowByteStride(embdDim, type)
    }

    // Applies RMSNorm: output[i] = (input[i] / sqrt(mean(input^2) + eps)) * weight[i].
    public func RmsNorm(input[]float32, weight[]float32, eps float32 = 1e-6F)[]float32 {
        let n = input.Length
        let result = [n]float32
        if n == 0 {
            return result
        }

        var sumSq = 0.0
        for i in 0 ... n {
            let v = float64(input[i])
            sumSq = sumSq + v * v
        }

        let invRms = float32(1.0 / Math.Sqrt(sumSq / float64(n) + float64(eps)))
        let wLen = weight.Length
        for i in 0 ... n {
            let w = if i < wLen {
                weight[i]
            } else {
                1.0F
            }
            result[i] = (input[i] * invRms) * w
        }
        return result
    }

    // Computes only the K candidate logits for candidateTokenIds[0..K] without evaluating the full vocabulary.
    public func ComputeCandidateLogits(
        weightBytes[]uint8,
        embdDim int32,
        type GgmlType,
        hidden[]float32,
        candidateTokenIds[]int32
    )[]float64 {
        let k = candidateTokenIds.Length
        let logits = [k]float64
        let stride = GetRowByteStride(embdDim, type)

        for i in 0 ... k {
            let tokenId = candidateTokenIds[i]
            let offset = int64(tokenId) * stride
            logits[i] = float64(DotRow(weightBytes, offset, embdDim, type, hidden))
        }
        return logits
    }

    // Alias for ComputeCandidateLogits.
    public func ProjectCandidates(
        weightBytes[]uint8,
        embdDim int32,
        type GgmlType,
        hidden[]float32,
        candidateTokenIds[]int32
    )[]float64 {
        return ComputeCandidateLogits(weightBytes, embdDim, type, hidden, candidateTokenIds)
    }

    // Computes the dot product between one row at rowOffset in weightBytes and hidden[0..embdDim].
    public func DotRow(
        weightBytes[]uint8,
        rowOffset int64,
        embdDim int32,
        type GgmlType,
        hidden[]float32
    ) float32 {
        if rowOffset < 0L || rowOffset > int64(Int32.MaxValue) {
            throw ArgumentOutOfRangeException("rowOffset $rowOffset exceeds int32 managed-array addressing")
        }
        return switch type {
        case GgmlType.F32: DotRowF32(weightBytes, int32(rowOffset), embdDim, hidden)
        case GgmlType.F16: DotRowF16(weightBytes, int32(rowOffset), embdDim, hidden)
        case GgmlType.BF16: DotRowBF16(weightBytes, int32(rowOffset), embdDim, hidden)
        case GgmlType.Q8_0: DotRowQ8_0(weightBytes, int32(rowOffset), embdDim, hidden)
        case GgmlType.Q4_0: DotRowQ4_0(weightBytes, int32(rowOffset), embdDim, hidden)
        case GgmlType.Q4_K: DotRowQ4_K(weightBytes, int32(rowOffset), embdDim, hidden)
        case GgmlType.Q6_K: DotRowQ6_K(weightBytes, int32(rowOffset), embdDim, hidden)
        default: throw NotSupportedException("Unsupported GgmlType for SelectiveLmHead.DotRow: $type")
        }
    }

    // Dequantizes a single row of length embdDim starting at rowOffset into a newly allocated float32 array.
    public func DequantizeRowToArray(weightBytes[]uint8, rowOffset int64, embdDim int32, type GgmlType)[]float32 {
        let dest = [embdDim]float32
        DequantizeRow(weightBytes, rowOffset, embdDim, type, dest)
        return dest
    }

    // Dequantizes a single row of length embdDim starting at rowOffset into dest[0..embdDim].
    public func DequantizeRow(weightBytes[]uint8, rowOffset int64, embdDim int32, type GgmlType, dest[]float32) {
        if rowOffset < 0L || rowOffset > int64(Int32.MaxValue) {
            throw ArgumentOutOfRangeException("rowOffset $rowOffset exceeds int32 managed-array addressing")
        }
        let baseOff = int32(rowOffset)
        switch type {
            case GgmlType.F32 {
                for i in 0 ... embdDim {
                    dest[i] = ReadFloat32LE(weightBytes, baseOff + i * 4)
                }
            }
            case GgmlType.F16 {
                for i in 0 ... embdDim {
                    dest[i] = ReadFloat16LE(weightBytes, baseOff + i * 2)
                }
            }
            case GgmlType.BF16 {
                for i in 0 ... embdDim {
                    dest[i] = ReadBFloat16LE(weightBytes, baseOff + i * 2)
                }
            }
            case GgmlType.Q8_0 {
                let blocks = (embdDim + 31) / 32
                for b in 0 ... blocks {
                    let bOff = baseOff + b * 34
                    let d = ReadFloat16LE(weightBytes, bOff)
                    let elemBase = b * 32
                    for j in 0 ... 32 {
                        let idx = elemBase + j
                        if idx < embdDim {
                            let q = int8(weightBytes[bOff + 2 + j])
                            dest[idx] = d * float32(q)
                        }
                    }
                }
            }
            case GgmlType.Q4_0 {
                let blocks = (embdDim + 31) / 32
                for b in 0 ... blocks {
                    let bOff = baseOff + b * 18
                    let d = ReadFloat16LE(weightBytes, bOff)
                    let elemBase = b * 32
                    for j in 0 ... 16 {
                        let packed = weightBytes[bOff + 2 + j]
                        let q0 = int32(packed & uint8(0x0F)) - 8
                        let q1 = int32((packed >> 4) & uint8(0x0F)) - 8
                        let idx0 = elemBase + j
                        let idx1 = elemBase + j + 16
                        if idx0 < embdDim {
                            dest[idx0] = d * float32(q0)
                        }
                        if idx1 < embdDim {
                            dest[idx1] = d * float32(q1)
                        }
                    }
                }
            }
            case GgmlType.Q4_K {
                DequantizeRowQ4_K(weightBytes, baseOff, embdDim, dest)
            }
            case GgmlType.Q6_K {
                DequantizeRowQ6_K(weightBytes, baseOff, embdDim, dest)
            }
            default {
                throw NotSupportedException("Unsupported GgmlType for DequantizeRow: $type")
            }
        }
    }

    // Estimates the full-vocabulary log-sum-exp partition function by combining exact candidateLogits
    // with a strided sample of non-candidate vocabulary rows.
    public func EstimateFullVocabLogSumExp(
        weightBytes[]uint8,
        vocabSize int32,
        embdDim int32,
        type GgmlType,
        hidden[]float32,
        candidateTokenIds[]int32,
        candidateLogits[]float64,
        stride int32 = 64
    ) float64 {
        let candidateLse = DecisionMath.LogSumExp(candidateLogits)
        if vocabSize <= 0 || embdDim <= 0 {
            return candidateLse
        }

        let candidateSet = HashSet[int32]()
        for i in 0 ... candidateTokenIds.Length {
            let tid = candidateTokenIds[i]
            if tid >= 0 && tid < vocabSize {
                candidateSet.Add(tid)
            }
        }

        let totalNonCandidates = vocabSize - candidateSet.Count
        if totalNonCandidates <= 0 {
            return candidateLse
        }

        // For small synthetic vocabularies (<= 256 rows) or stride <= 1, evaluate all non-candidate rows exactly.
        let step = if vocabSize <= 256 || stride <= 1 {
            1
        } else {
            stride
        }
        let rowStride = GetRowByteStride(embdDim, type)
        let sampledLogits = List[float64]((vocabSize / step) + 2)

        var v = 0
        while v < vocabSize {
            if !candidateSet.Contains(v) {
                let rowOff = int64(v) * rowStride
                if rowOff + rowStride <= int64(weightBytes.Length) {
                    let logit = float64(DotRow(weightBytes, rowOff, embdDim, type, hidden))
                    sampledLogits.Add(logit)
                }
            }
            v = v + step
        }

        // If strided sampling skipped all non-candidate indices, probe the first available non-candidate row.
        if sampledLogits.Count == 0 {
            for fallbackId in 0 ... vocabSize {
                if !candidateSet.Contains(fallbackId) {
                    let rowOff = int64(fallbackId) * rowStride
                    if rowOff + rowStride <= int64(weightBytes.Length) {
                        sampledLogits.Add(float64(DotRow(weightBytes, rowOff, embdDim, type, hidden)))
                    }
                    break
                }
            }
        }

        if sampledLogits.Count == 0 {
            return candidateLse
        }

        let sampleArr = [sampledLogits.Count]float64
        for i in 0 ... sampledLogits.Count {
            sampleArr[i] = sampledLogits[i]
        }

        let sampleLse = DecisionMath.LogSumExp(sampleArr)
        let scaleLog = Math.Log(float64(totalNonCandidates) / float64(sampledLogits.Count))
        let estimatedNonCandidateLse = sampleLse + scaleLog

        if Double.IsNegativeInfinity(candidateLse) {
            return estimatedNonCandidateLse
        }
        return DecisionMath.LogSumExp([]float64{candidateLse, estimatedNonCandidateLse})
    }

    private func DotRowF32(weightBytes[]uint8, baseOffset int32, embdDim int32, hidden[]float32) float32 {
        var sum0 = 0.0F
        var sum1 = 0.0F
        var sum2 = 0.0F
        var sum3 = 0.0F

        var i = 0
        let limit = embdDim - (embdDim % 4)
        while i < limit {
            let off = baseOffset + i * 4
            let w0 = ReadFloat32LE(weightBytes, off)
            let w1 = ReadFloat32LE(weightBytes, off + 4)
            let w2 = ReadFloat32LE(weightBytes, off + 8)
            let w3 = ReadFloat32LE(weightBytes, off + 12)

            sum0 = sum0 + w0 * hidden[i]
            sum1 = sum1 + w1 * hidden[i + 1]
            sum2 = sum2 + w2 * hidden[i + 2]
            sum3 = sum3 + w3 * hidden[i + 3]
            i = i + 4
        }

        var total = (sum0 + sum1) + (sum2 + sum3)
        while i < embdDim {
            let w = ReadFloat32LE(weightBytes, baseOffset + i * 4)
            total = total + w * hidden[i]
            i = i + 1
        }
        return total
    }

    private func DotRowF16(weightBytes[]uint8, baseOffset int32, embdDim int32, hidden[]float32) float32 {
        var sum0 = 0.0F
        var sum1 = 0.0F
        var i = 0
        let limit = embdDim - (embdDim % 2)
        while i < limit {
            let off = baseOffset + i * 2
            let w0 = ReadFloat16LE(weightBytes, off)
            let w1 = ReadFloat16LE(weightBytes, off + 2)
            sum0 = sum0 + w0 * hidden[i]
            sum1 = sum1 + w1 * hidden[i + 1]
            i = i + 2
        }

        var total = sum0 + sum1
        if i < embdDim {
            total = total + ReadFloat16LE(weightBytes, baseOffset + i * 2) * hidden[i]
        }
        return total
    }

    private func DotRowBF16(weightBytes[]uint8, baseOffset int32, embdDim int32, hidden[]float32) float32 {
        var sum0 = 0.0F
        var sum1 = 0.0F
        var i = 0
        let limit = embdDim - (embdDim % 2)
        while i < limit {
            let off = baseOffset + i * 2
            let w0 = ReadBFloat16LE(weightBytes, off)
            let w1 = ReadBFloat16LE(weightBytes, off + 2)
            sum0 = sum0 + w0 * hidden[i]
            sum1 = sum1 + w1 * hidden[i + 1]
            i = i + 2
        }

        var total = sum0 + sum1
        if i < embdDim {
            total = total + ReadBFloat16LE(weightBytes, baseOffset + i * 2) * hidden[i]
        }
        return total
    }

    private func DotRowQ8_0(weightBytes[]uint8, baseOffset int32, embdDim int32, hidden[]float32) float32 {
        let blocks = (embdDim + 31) / 32
        var total = 0.0F

        for b in 0 ... blocks {
            let bOff = baseOffset + b * 34
            let d = ReadFloat16LE(weightBytes, bOff)
            let elemBase = b * 32
            var blockSum = 0.0F

            if elemBase + 32 <= embdDim {
                for j in 0 ... 32 {
                    let q = int8(weightBytes[bOff + 2 + j])
                    blockSum = blockSum + float32(q) * hidden[elemBase + j]
                }
            } else {
                for j in 0 ... 32 {
                    let idx = elemBase + j
                    if idx < embdDim {
                        let q = int8(weightBytes[bOff + 2 + j])
                        blockSum = blockSum + float32(q) * hidden[idx]
                    }
                }
            }

            total = total + d * blockSum
        }

        return total
    }

    private func DotRowQ4_0(weightBytes[]uint8, baseOffset int32, embdDim int32, hidden[]float32) float32 {
        let blocks = (embdDim + 31) / 32
        var total = 0.0F

        for b in 0 ... blocks {
            let bOff = baseOffset + b * 18
            let d = ReadFloat16LE(weightBytes, bOff)
            let elemBase = b * 32
            var blockSum = 0.0F

            if elemBase + 32 <= embdDim {
                for j in 0 ... 16 {
                    let packed = weightBytes[bOff + 2 + j]
                    let q0 = int32(packed & uint8(0x0F)) - 8
                    let q1 = int32((packed >> 4) & uint8(0x0F)) - 8
                    blockSum = blockSum + float32(q0) * hidden[elemBase + j] + float32(q1) * hidden[elemBase + j + 16]
                }
            } else {
                for j in 0 ... 16 {
                    let packed = weightBytes[bOff + 2 + j]
                    let q0 = int32(packed & uint8(0x0F)) - 8
                    let q1 = int32((packed >> 4) & uint8(0x0F)) - 8
                    let idx0 = elemBase + j
                    let idx1 = elemBase + j + 16
                    if idx0 < embdDim {
                        blockSum = blockSum + float32(q0) * hidden[idx0]
                    }
                    if idx1 < embdDim {
                        blockSum = blockSum + float32(q1) * hidden[idx1]
                    }
                }
            }

            total = total + d * blockSum
        }

        return total
    }

    private func DotRowQ4_K(weightBytes[]uint8, baseOffset int32, embdDim int32, hidden[]float32) float32 {
        let temp = [embdDim]float32
        DequantizeRowQ4_K(weightBytes, baseOffset, embdDim, temp)
        var sum = 0.0F
        for i in 0 ... embdDim {
            sum = sum + temp[i] * hidden[i]
        }
        return sum
    }

    private func DotRowQ6_K(weightBytes[]uint8, baseOffset int32, embdDim int32, hidden[]float32) float32 {
        let temp = [embdDim]float32
        DequantizeRowQ6_K(weightBytes, baseOffset, embdDim, temp)
        var sum = 0.0F
        for i in 0 ... embdDim {
            sum = sum + temp[i] * hidden[i]
        }
        return sum
    }

    private func DequantizeRowQ6_K(weightBytes[]uint8, baseOffset int32, embdDim int32, dest[]float32) {
        let superBlocks = (embdDim + 255) / 256
        for sb in 0 ... superBlocks {
            let bOff = baseOffset + sb * 210
            let qlBase = bOff
            let qhBase = bOff + 128
            let scBase = bOff + 192
            let d = ReadFloat16LE(weightBytes, bOff + 208)
            let elemBase = sb * 256

            for half in 0 ... 2 {
                let qlPtr = qlBase + half * 64
                let qhPtr = qhBase + half * 32
                let scPtr = scBase + half * 8
                let outBase = elemBase + half * 128

                for l in 0 ... 32 {
                    let isIdx = l / 16
                    let ql0 = int32(weightBytes[qlPtr + l])
                    let ql32 = int32(weightBytes[qlPtr + l + 32])
                    let qhL = int32(weightBytes[qhPtr + l])

                    let q1 = ((ql0 & 0x0F) | (((qhL >> 0) & 3) << 4)) - 32
                    let q2 = ((ql32 & 0x0F) | (((qhL >> 2) & 3) << 4)) - 32
                    let q3 = ((ql0 >> 4) | (((qhL >> 4) & 3) << 4)) - 32
                    let q4 = ((ql32 >> 4) | (((qhL >> 6) & 3) << 4)) - 32

                    let s0 = float32(int8(weightBytes[scPtr + isIdx + 0]))
                    let s2 = float32(int8(weightBytes[scPtr + isIdx + 2]))
                    let s4 = float32(int8(weightBytes[scPtr + isIdx + 4]))
                    let s6 = float32(int8(weightBytes[scPtr + isIdx + 6]))

                    let i0 = outBase + l
                    let i1 = outBase + l + 32
                    let i2 = outBase + l + 64
                    let i3 = outBase + l + 96

                    if i0 < embdDim {
                        dest[i0] = d * s0 * float32(q1)
                    }
                    if i1 < embdDim {
                        dest[i1] = d * s2 * float32(q2)
                    }
                    if i2 < embdDim {
                        dest[i2] = d * s4 * float32(q3)
                    }
                    if i3 < embdDim {
                        dest[i3] = d * s6 * float32(q4)
                    }
                }
            }
        }
    }

    private func DequantizeRowQ4_K(weightBytes[]uint8, baseOffset int32, embdDim int32, dest[]float32) {
        let superBlocks = (embdDim + 255) / 256
        let sc = [8]uint8
        let m = [8]uint8

        for sb in 0 ... superBlocks {
            let bOff = baseOffset + sb * 144
            let d = ReadFloat16LE(weightBytes, bOff)
            let dmin = ReadFloat16LE(weightBytes, bOff + 2)
            let scalesOff = bOff + 4
            let qsOff = bOff + 16

            for j in 0 ... 4 {
                sc[j] = weightBytes[scalesOff + j] & uint8(63)
                m[j] = weightBytes[scalesOff + j + 4] & uint8(63)
            }
            for j in 4 ... 8 {
                let lowSc = weightBytes[scalesOff + j + 4] & uint8(0x0F)
                let highSc = (weightBytes[scalesOff + j - 4] >> 6) << 4
                sc[j] = lowSc | highSc

                let lowM = (weightBytes[scalesOff + j + 4] >> 4) & uint8(0x0F)
                let highM = (weightBytes[scalesOff + j] >> 6) << 4
                m[j] = lowM | highM
            }

            let elemBase = sb * 256
            var isIdx = 0
            for chunk in 0 ... 4 {
                let d1 = d * float32(sc[isIdx])
                let m1 = dmin * float32(m[isIdx])
                let d2 = d * float32(sc[isIdx + 1])
                let m2 = dmin * float32(m[isIdx + 1])

                let qChunkOff = qsOff + chunk * 32
                let outChunkBase = elemBase + chunk * 64

                for l in 0 ... 32 {
                    let qByte = weightBytes[qChunkOff + l]
                    let idxLo = outChunkBase + l
                    let idxHi = outChunkBase + 32 + l
                    if idxLo < embdDim {
                        dest[idxLo] = d1 * float32(qByte & uint8(0x0F)) - m1
                    }
                    if idxHi < embdDim {
                        dest[idxHi] = d2 * float32((qByte >> 4) & uint8(0x0F)) - m2
                    }
                }
                isIdx = isIdx + 2
            }
        }
    }

    private func ReadFloat32LE(bytes[]uint8, offset int32) float32 {
        let b0 = uint32(bytes[offset])
        let b1 = uint32(bytes[offset + 1]) << 8
        let b2 = uint32(bytes[offset + 2]) << 16
        let b3 = uint32(bytes[offset + 3]) << 24
        return BitConverter.UInt32BitsToSingle(b0 | b1 | b2 | b3)
    }

    private func ReadFloat16LE(bytes[]uint8, offset int32) float32 {
        let lo = uint16(bytes[offset])
        let hi = uint16(bytes[offset + 1]) << 8
        let h = BitConverter.UInt16BitsToHalf(lo | hi)
        return float32(h)
    }

    private func ReadBFloat16LE(bytes[]uint8, offset int32) float32 {
        let lo = uint32(bytes[offset])
        let hi = uint32(bytes[offset + 1]) << 8
        let bits32 = (lo | hi) << 16
        return BitConverter.UInt32BitsToSingle(bits32)
    }
}
