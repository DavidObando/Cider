package Cider.Native

import Cider
import System
import System.Buffers.Binary
import System.Collections.Generic
import System.IO
import System.IO.MemoryMappedFiles
import System.Text

// GGML tensor element and quantization types defined by the GGUF v2/v3 specification.
public enum GgmlType {
    Unknown = -1,
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    BF16 = 30
}

// Metadata value type codes defined by the GGUF v2/v3 specification.
public enum GgufMetadataValueType {
    UInt8 = 0,
    Int8 = 1,
    UInt16 = 2,
    Int16 = 3,
    UInt32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    UInt64 = 10,
    Int64 = 11,
    Float64 = 12
}

// Descriptor for a single tensor in a GGUF v2/v3 model file.
public data class GgufTensorInfo(
    Name string,
    Dimensions[]uint64,
    Type GgmlType,
    Offset uint64,
    AbsoluteDataOffset int64,
    ByteLength int64
)

// Synthetic tensor specification used by GgufWriter to build in-memory GGUF v3 images for testing.
public data class GgufSyntheticTensor(Name string, Dimensions[]uint64, Type GgmlType, Data[]uint8)

// Parser and memory-mapped tensor reader for GGUF v2/v3 model files.
public class GgufFile : IDisposable {
    public var FilePath string? = nil
    public var Version uint32 = 3U
    public var TensorCount uint64 = 0UL
    public var MetadataKvCount uint64 = 0UL
    public var Alignment int64 = 32L
    public var DataSectionOffset int64 = 0L

    public var StringMetadata map[string, string] = map[string, string]{}
    public var IntMetadata map[string, int64] = map[string, int64]{}
    public var FloatMetadata map[string, float64] = map[string, float64]{}
    public var BoolMetadata map[string, bool] = map[string, bool]{}
    public var StringArrayMetadata map[string, []string] = map[string, []string]{}
    public var FloatArrayMetadata map[string, []float32] = map[string, []float32]{}
    public var IntArrayMetadata map[string, []int32] = map[string, []int32]{}

    public var Tensors map[string, GgufTensorInfo] = map[string, GgufTensorInfo]{}
    public var TensorList[]GgufTensorInfo = []GgufTensorInfo{}

    private var inMemoryBytes[]uint8 = []uint8{}
    private var hasInMemoryBytes bool = false
    private var memoryMappedFile MemoryMappedFile? = nil
    private var isDisposed bool = false

    shared {
        public const Magic uint32 = 0x46554747U

        // Parses a GGUF v2/v3 image from an in-memory byte array.
        public func FromBytes(data[]uint8) GgufFile {
            let gguf = GgufFile()
            gguf.inMemoryBytes = data
            gguf.hasInMemoryBytes = true
            using let ms = MemoryStream(data, false)
            using let reader = BinaryReader(ms, Encoding.UTF8, true)
            gguf.ParseHeader(reader)
            return gguf
        }

        // Parses a GGUF v2/v3 file from disk using MemoryMappedFile / FileStream.
        public func FromFile(path string, readTensorPayload bool = false) GgufFile {
            if !File.Exists(path) {
                throw FileNotFoundException("GGUF file not found: $path", path)
            }

            let fullPath = Path.GetFullPath(path)
            if readTensorPayload {
                let info = FileInfo(fullPath)
                if info.Length <= int64(Int32.MaxValue) {
                    let bytes = File.ReadAllBytes(fullPath)
                    let gguf = FromBytes(bytes)
                    gguf.FilePath = fullPath
                    return gguf
                }
            }

            let gguf = GgufFile()
            gguf.FilePath = fullPath
            {
                using let fs = FileStream(fullPath, FileMode.Open, FileAccess.Read, FileShare.Read, 65536)
                using let reader = BinaryReader(fs, Encoding.UTF8, true)
                gguf.ParseHeader(reader)
            }
            gguf.memoryMappedFile = MemoryMappedFile.CreateFromFile(
                fullPath,
                FileMode.Open,
                nil,
                0L,
                MemoryMappedFileAccess.Read
            )
            return gguf
        }

        // Converts a raw uint32 GGML type code into a GgmlType enum value.
        public func IntToGgmlType(code uint32) GgmlType -> switch code {
            case 0U: GgmlType.F32
            case 1U: GgmlType.F16
            case 2U: GgmlType.Q4_0
            case 3U: GgmlType.Q4_1
            case 6U: GgmlType.Q5_0
            case 7U: GgmlType.Q5_1
            case 8U: GgmlType.Q8_0
            case 9U: GgmlType.Q8_1
            case 10U: GgmlType.Q2_K
            case 11U: GgmlType.Q3_K
            case 12U: GgmlType.Q4_K
            case 13U: GgmlType.Q5_K
            case 14U: GgmlType.Q6_K
            case 15U: GgmlType.Q8_K
            case 30U: GgmlType.BF16
            default: GgmlType.Unknown
        }

        // Alias for IntToGgmlType.
        public func ParseGgmlType(code uint32) GgmlType -> IntToGgmlType(code)

        // Converts a GgmlType enum value to its raw uint32 GGML type code.
        public func ToTypeCode(type GgmlType) uint32 -> switch type {
            case GgmlType.F32: 0U
            case GgmlType.F16: 1U
            case GgmlType.Q4_0: 2U
            case GgmlType.Q4_1: 3U
            case GgmlType.Q5_0: 6U
            case GgmlType.Q5_1: 7U
            case GgmlType.Q8_0: 8U
            case GgmlType.Q8_1: 9U
            case GgmlType.Q2_K: 10U
            case GgmlType.Q3_K: 11U
            case GgmlType.Q4_K: 12U
            case GgmlType.Q5_K: 13U
            case GgmlType.Q6_K: 14U
            case GgmlType.Q8_K: 15U
            case GgmlType.BF16: 30U
            default: uint32.MaxValue
        }

        // Returns the quantization block size (number of elements per block) for a GgmlType.
        public func GetBlockSize(type GgmlType) int32 -> switch type {
            case GgmlType.F32: 1
            case GgmlType.F16: 1
            case GgmlType.BF16: 1
            case GgmlType.Q4_0: 32
            case GgmlType.Q4_1: 32
            case GgmlType.Q5_0: 32
            case GgmlType.Q5_1: 32
            case GgmlType.Q8_0: 32
            case GgmlType.Q8_1: 32
            case GgmlType.Q2_K: 256
            case GgmlType.Q3_K: 256
            case GgmlType.Q4_K: 256
            case GgmlType.Q5_K: 256
            case GgmlType.Q6_K: 256
            case GgmlType.Q8_K: 256
            default: throw NotSupportedException("Unsupported or unknown GgmlType: $type")
        }

        // Returns the byte size of a single block for a GgmlType.
        public func GetTypeSize(type GgmlType) int32 -> switch type {
            case GgmlType.F32: 4
            case GgmlType.F16: 2
            case GgmlType.BF16: 2
            case GgmlType.Q4_0: 18
            case GgmlType.Q4_1: 20
            case GgmlType.Q5_0: 22
            case GgmlType.Q5_1: 24
            case GgmlType.Q8_0: 34
            case GgmlType.Q8_1: 36
            case GgmlType.Q2_K: 84
            case GgmlType.Q3_K: 110
            case GgmlType.Q4_K: 144
            case GgmlType.Q5_K: 176
            case GgmlType.Q6_K: 210
            case GgmlType.Q8_K: 292
            default: throw NotSupportedException("Unsupported or unknown GgmlType: $type")
        }

        // Computes the total byte length of a tensor with the given dimensions and GgmlType.
        public func ComputeTensorByteLength(dimensions[]uint64, type GgmlType) int64 {
            let (blockSize, typeSize) = switch type {
                case GgmlType.F32: (1L, 4L)
                case GgmlType.F16: (1L, 2L)
                case GgmlType.BF16: (1L, 2L)
                case GgmlType.Q4_0: (32L, 18L)
                case GgmlType.Q4_1: (32L, 20L)
                case GgmlType.Q5_0: (32L, 22L)
                case GgmlType.Q5_1: (32L, 24L)
                case GgmlType.Q8_0: (32L, 34L)
                case GgmlType.Q8_1: (32L, 36L)
                case GgmlType.Q2_K: (256L, 84L)
                case GgmlType.Q3_K: (256L, 110L)
                case GgmlType.Q4_K: (256L, 144L)
                case GgmlType.Q5_K: (256L, 176L)
                case GgmlType.Q6_K: (256L, 210L)
                case GgmlType.Q8_K: (256L, 292L)
                default: throw NotSupportedException("Unsupported or unknown GgmlType: $type")
            }
            if dimensions.Length == 0 {
                return 0L
            }
            var totalElements int64 = 1L
            for i in 0 ... dimensions.Length {
                // Reject dimensions that would wrap negative when cast to int64.
                if dimensions[i] > uint64(Int64.MaxValue) {
                    throw InvalidDataException("GGUF tensor dimension ${dimensions[i]} exceeds the int64 range")
                }
                let dim = int64(dimensions[i])
                if dim > 0L && totalElements > (Int64.MaxValue / dim) {
                    throw InvalidDataException("GGUF tensor dimensions overflow int64")
                }
                totalElements = totalElements * dim
            }
            // Overflow-safe ceil(totalElements / blockSize) so quantized tensors near Int64.MaxValue
            // cannot wrap totalElements + blockSize - 1 negative and bypass validation.
            let blocks = if totalElements == 0L {
                0L
            } else {
                ((totalElements - 1L) / blockSize) + 1L
            }
            if blocks > (Int64.MaxValue / typeSize) {
                throw InvalidDataException("GGUF tensor byte length overflows int64")
            }
            return blocks * typeSize
        }

        // Aligns an offset up to the specified power-of-two/positive alignment boundary.
        public func AlignOffset(offset int64, alignment int64) int64 {
            let align = if alignment > 0L {
                alignment
            } else {
                32L
            }
            let rem = offset % align
            if rem == 0L {
                return offset
            }
            return offset + (align - rem)
        }
    }

    public func HasTensor(tensorName string) bool -> Tensors.ContainsKey(tensorName)

    public func TryGetTensor(tensorName string) GgufTensorInfo? {
        if Tensors.TryGetValue(tensorName, out let info) {
            return info
        }
        return nil
    }

    public func GetString(key string, defaultValue string = "") string {
        if StringMetadata.TryGetValue(key, out let val) {
            return val
        }
        return defaultValue
    }

    public func GetInt64(key string, defaultValue int64 = 0L) int64 {
        if IntMetadata.TryGetValue(key, out let val) {
            return val
        }
        return defaultValue
    }

    public func GetFloat64(key string, defaultValue float64 = 0.0) float64 {
        if FloatMetadata.TryGetValue(key, out let val) {
            return val
        }
        return defaultValue
    }

    public func GetBool(key string, defaultValue bool = false) bool {
        if BoolMetadata.TryGetValue(key, out let val) {
            return val
        }
        return defaultValue
    }

    public func GetStringArray(key string)[]string {
        if StringArrayMetadata.TryGetValue(key, out let arr) {
            return arr
        }
        return []string{}
    }

    public func GetFloatArray(key string)[]float32 {
        if FloatArrayMetadata.TryGetValue(key, out let arr) {
            return arr
        }
        return []float32{}
    }

    public func GetIntArray(key string)[]int32 {
        if IntArrayMetadata.TryGetValue(key, out let arr) {
            return arr
        }
        return []int32{}
    }

    public func GetArchitecture() string -> GetString("general.architecture", "qwen3")

    public func GetChatTemplate() string? {
        let tmpl = GetString("tokenizer.chat_template", "")
        return if tmpl.Length > 0 {
            tmpl
        } else {
            nil
        }
    }

    public func DetectPromptLayout() PromptLayout? {
        return PromptLayoutRegistry.DetectFromGgufMetadata(GetChatTemplate(), GetString("general.architecture", ""))
    }

    public func GetEmbeddingLength() int32 {
        let arch = GetArchitecture()
        let archKey = "$arch.embedding_length"
        if IntMetadata.TryGetValue(archKey, out let archEmbd) && archEmbd > 0L {
            return int32(archEmbd)
        }
        if IntMetadata.TryGetValue("qwen3.embedding_length", out let q3Embd) && q3Embd > 0L {
            return int32(q3Embd)
        }
        if IntMetadata.TryGetValue("qwen35.embedding_length", out let q35Embd) && q35Embd > 0L {
            return int32(q35Embd)
        }
        if IntMetadata.TryGetValue("qwen2.embedding_length", out let q2Embd) && q2Embd > 0L {
            return int32(q2Embd)
        }
        if IntMetadata.TryGetValue("llama.embedding_length", out let llamaEmbd) && llamaEmbd > 0L {
            return int32(llamaEmbd)
        }
        if Tensors.TryGetValue("output_norm.weight", out let normInfo) && normInfo.Dimensions.Length >= 1 {
            return int32(normInfo.Dimensions[0])
        }
        if Tensors.TryGetValue("output.weight", out let outInfo) && outInfo.Dimensions.Length >= 1 {
            return int32(outInfo.Dimensions[0])
        }
        if Tensors.TryGetValue("token_embd.weight", out let embdInfo) && embdInfo.Dimensions.Length >= 1 {
            return int32(embdInfo.Dimensions[0])
        }
        return 0
    }

    public func GetVocabSize() int32 {
        if StringArrayMetadata.TryGetValue("tokenizer.ggml.tokens", out let tokens) && tokens.Length > 0 {
            return tokens.Length
        }
        let arch = GetArchitecture()
        if IntMetadata.TryGetValue("$arch.vocab_size", out let vSize) && vSize > 0L {
            return int32(vSize)
        }
        if Tensors.TryGetValue("output.weight", out let outInfo) && outInfo.Dimensions.Length >= 2 {
            return int32(outInfo.Dimensions[1])
        }
        if Tensors.TryGetValue("token_embd.weight", out let embdInfo) && embdInfo.Dimensions.Length >= 2 {
            return int32(embdInfo.Dimensions[1])
        }
        return 0
    }

    // Reads the raw bytes of the named tensor from the in-memory buffer, MemoryMappedFile, or FileStream.
    public func ReadTensorBytes(tensorName string)[]uint8 {
        if !Tensors.TryGetValue(tensorName, out let info) {
            throw KeyNotFoundException("Tensor '$tensorName' not found in GGUF file")
        }
        return ReadByteRange(info.AbsoluteDataOffset, info.ByteLength)
    }

    // Reads an arbitrary byte slice from the GGUF data section (e.g., a single row of a large tensor).
    public func ReadByteRange(absoluteOffset int64, byteLength int64)[]uint8 {
        if byteLength <= 0L {
            return []uint8{}
        }
        if byteLength > int64(Int32.MaxValue) {
            throw InvalidOperationException("Tensor byte range $byteLength exceeds maximum single array size")
        }

        let len = int32(byteLength)
        let result = [len]uint8

        if hasInMemoryBytes {
            if absoluteOffset < 0L || absoluteOffset + byteLength > int64(inMemoryBytes.Length) {
                throw EndOfStreamException(
                    "Tensor range [$absoluteOffset..${absoluteOffset + byteLength}) exceeds GGUF buffer length ${inMemoryBytes.Length}"
                )
            }
            Buffer.BlockCopy(inMemoryBytes, int32(absoluteOffset), result, 0, len)
            return result
        }

        if let mmf = memoryMappedFile {
            using let accessor = mmf.CreateViewAccessor(absoluteOffset, byteLength, MemoryMappedFileAccess.Read)
            accessor.ReadArray[uint8](0L, result, 0, len)
            return result
        }

        if let fp = FilePath && fp.Length > 0 {
            using let fs = FileStream(fp, FileMode.Open, FileAccess.Read, FileShare.Read)
            fs.Seek(absoluteOffset, SeekOrigin.Begin)
            var totalRead = 0
            while totalRead < len {
                let n = fs.Read(result, totalRead, len - totalRead)
                if n <= 0 {
                    throw EndOfStreamException(
                        "Unexpected EOF while reading GGUF tensor bytes at offset $absoluteOffset"
                    )
                }
                totalRead = totalRead + n
            }
            return result
        }

        throw ObjectDisposedException("GgufFile")
    }

    public func Dispose() {
        if !isDisposed {
            isDisposed = true
            if let mmf = memoryMappedFile {
                mmf.Dispose()
                memoryMappedFile = nil
            }
        }
    }

    private func ParseHeader(reader BinaryReader) {
        let magic = reader.ReadUInt32()
        if magic != Magic {
            throw InvalidDataException("Invalid GGUF magic header: 0x${magic:X8} (expected 0x46554747)")
        }

        let version = reader.ReadUInt32()
        if version < 2U || version > 3U {
            throw InvalidDataException("Unsupported GGUF version: $version (expected 2 or 3)")
        }
        Version = version

        let tensorCount = reader.ReadUInt64()
        let kvCount = reader.ReadUInt64()
        TensorCount = tensorCount
        MetadataKvCount = kvCount

        let remaining = reader.BaseStream.Length - reader.BaseStream.Position
        if kvCount > uint64(Int32.MaxValue) || kvCount > uint64(remaining / 12L) {
            throw InvalidDataException("GGUF metadata KV count $kvCount exceeds remaining stream length")
        }
        if tensorCount > uint64(Int32.MaxValue) || tensorCount > uint64(remaining / 24L) {
            throw InvalidDataException("GGUF tensor count $tensorCount exceeds remaining stream length")
        }

        let kvTotal = int32(kvCount)
        for i in 0 ... kvTotal {
            let key = ReadGgufString(reader)
            let valueType = reader.ReadUInt32()
            ReadMetadataValue(reader, key, valueType)
        }

        if IntMetadata.TryGetValue("general.alignment", out let customAlign) && customAlign > 0L {
            Alignment = customAlign
        } else {
            Alignment = 32L
        }

        let tCount = int32(tensorCount)
        let rawNames = [tCount]string
        let rawDims = [tCount][]uint64
        let rawTypes = [tCount]GgmlType
        let rawOffsets = [tCount]uint64

        for i in 0 ... tCount {
            let tName = ReadGgufString(reader)
            let nDims = int32(reader.ReadUInt32())
            if nDims < 0 || nDims > 32 {
                throw InvalidDataException("GGUF tensor dimension count $nDims out of range")
            }
            let dims = [nDims]uint64
            for d in 0 ... nDims {
                dims[d] = reader.ReadUInt64()
            }
            let typeCode = reader.ReadUInt32()
            let relOffset = reader.ReadUInt64()

            rawNames[i] = tName
            rawDims[i] = dims
            rawTypes[i] = ParseGgmlType(typeCode)
            rawOffsets[i] = relOffset
        }

        let headerEnd = reader.BaseStream.Position
        DataSectionOffset = AlignOffset(headerEnd, Alignment)

        let fileLength = reader.BaseStream.Length
        let tensorList = [tCount]GgufTensorInfo
        for i in 0 ... tCount {
            // Reject relative offsets that would wrap negative or push the tensor past int64 range.
            if rawOffsets[i] > uint64(Int64.MaxValue - DataSectionOffset) {
                throw InvalidDataException("GGUF tensor '${rawNames[i]}' offset ${rawOffsets[i]} exceeds the int64 range")
            }
            let absOffset = DataSectionOffset + int64(rawOffsets[i])
            let byteLen = ComputeTensorByteLength(rawDims[i], rawTypes[i])
            if absOffset > fileLength || fileLength - absOffset < byteLen {
                throw InvalidDataException("GGUF tensor '${rawNames[i]}' of $byteLen bytes starting at $absOffset lies outside the $fileLength-byte file")
            }
            let info = GgufTensorInfo(rawNames[i], rawDims[i], rawTypes[i], rawOffsets[i], absOffset, byteLen)
            tensorList[i] = info
            Tensors[rawNames[i]] = info
        }
        TensorList = tensorList
    }

    private func ReadMetadataValue(reader BinaryReader, key string, valueType uint32) {
        switch valueType {
            case 0U {
                IntMetadata[key] = int64(reader.ReadByte())
            }
            case 1U {
                IntMetadata[key] = int64(reader.ReadSByte())
            }
            case 2U {
                IntMetadata[key] = int64(reader.ReadUInt16())
            }
            case 3U {
                IntMetadata[key] = int64(reader.ReadInt16())
            }
            case 4U {
                IntMetadata[key] = int64(reader.ReadUInt32())
            }
            case 5U {
                IntMetadata[key] = int64(reader.ReadInt32())
            }
            case 6U {
                FloatMetadata[key] = float64(reader.ReadSingle())
            }
            case 7U {
                let b = reader.ReadByte() != 0
                BoolMetadata[key] = b
                IntMetadata[key] = if b {
                    1L
                } else {
                    0L
                }
            }
            case 8U {
                StringMetadata[key] = ReadGgufString(reader)
            }
            case 9U {
                ReadMetadataArray(reader, key)
            }
            case 10U {
                IntMetadata[key] = int64(reader.ReadUInt64())
            }
            case 11U {
                IntMetadata[key] = reader.ReadInt64()
            }
            case 12U {
                FloatMetadata[key] = reader.ReadDouble()
            }
            default {
                throw InvalidDataException("Unknown GGUF metadata value type $valueType for key '$key'")
            }
        }
    }

    private func ReadMetadataArray(reader BinaryReader, key string) {
        let elemType = reader.ReadUInt32()
        let count64 = reader.ReadUInt64()
        let remaining = reader.BaseStream.Length - reader.BaseStream.Position
        if count64 > uint64(Int32.MaxValue) || count64 > uint64(remaining) {
            throw InvalidDataException("GGUF metadata array count $count64 exceeds remaining stream length")
        }
        let count = int32(count64)

        if elemType == 8U {
            let arr = [count]string
            for i in 0 ... count {
                arr[i] = ReadGgufString(reader)
            }
            StringArrayMetadata[key] = arr
            return
        }

        if elemType == 6U {
            let arr = [count]float32
            for i in 0 ... count {
                arr[i] = reader.ReadSingle()
            }
            FloatArrayMetadata[key] = arr
            return
        }

        if elemType == 12U {
            let arr = [count]float32
            for i in 0 ... count {
                arr[i] = float32(reader.ReadDouble())
            }
            FloatArrayMetadata[key] = arr
            return
        }

        if elemType == 9U {
            for i in 0 ... count {
                ReadMetadataArray(reader, "$key[$i]")
            }
            return
        }

        let intArr = [count]int32
        for i in 0 ... count {
            intArr[i] = ReadScalarAsInt32(reader, elemType)
        }
        IntArrayMetadata[key] = intArr
    }

    private func ReadScalarAsInt32(reader BinaryReader, elemType uint32) int32 -> switch elemType {
        case 0U: int32(reader.ReadByte())
        case 1U: int32(reader.ReadSByte())
        case 2U: int32(reader.ReadUInt16())
        case 3U: int32(reader.ReadInt16())
        case 4U: int32(reader.ReadUInt32())
        case 5U: reader.ReadInt32()
        case 7U: if reader.ReadByte() != 0 {
            1
        } else {
            0
        }
        case 10U: int32(reader.ReadUInt64())
        case 11U: int32(reader.ReadInt64())
        default: 0
    }

    private func ReadGgufString(reader BinaryReader) string {
        let byteLen64 = reader.ReadUInt64()
        let remaining = reader.BaseStream.Length - reader.BaseStream.Position
        if byteLen64 > uint64(Int32.MaxValue) || byteLen64 > uint64(remaining) {
            throw InvalidDataException("GGUF string length $byteLen64 exceeds remaining stream length")
        }
        let byteLen = int32(byteLen64)
        if byteLen <= 0 {
            return ""
        }
        let bytes = reader.ReadBytes(byteLen)
        if bytes.Length < byteLen {
            throw EndOfStreamException("Unexpected EOF while reading GGUF string of length $byteLen")
        }
        return Encoding.UTF8.GetString(bytes)
    }
}

// Builder for synthetic in-memory GGUF v3 binary images used in unit tests and micro-benchmarks.
public shared class GgufWriter {
    // Builds a valid GGUF v3 binary image in memory with vocabulary metadata and aligned tensor payloads.
    public func BuildSyntheticGguf(
        tokens[]string,
        merges[]string,
        tensors[]GgufSyntheticTensor,
        architecture string = "qwen3",
        embeddingLength int32 = 32,
        alignment int32 = 32,
        extraStrings map[string, string]? = nil,
        extraUInt32Metadata map[string, uint32]? = nil,
        extraFloat32Metadata map[string, float32]? = nil
    )[]uint8 {
        using let ms = MemoryStream()
        using let writer = BinaryWriter(ms, Encoding.UTF8, true)

        let align = if alignment > 0 {
            alignment
        } else {
            32
        }
        let extraCount = if let extras = extraStrings {
            extras.Count
        } else {
            0
        }
        let extraUInt32Count = if let extraUInt32s = extraUInt32Metadata {
            extraUInt32s.Count
        } else {
            0
        }
        let extraFloat32Count = if let extraFloat32s = extraFloat32Metadata {
            extraFloat32s.Count
        } else {
            0
        }
        let kvCount = uint64(6 + extraCount + extraUInt32Count + extraFloat32Count)

        // GGUF v3 Header
        writer.Write(GgufFile.Magic)
        writer.Write(3U)
        writer.Write(uint64(tensors.Length))
        writer.Write(kvCount)

        // Standard metadata KVs
        WriteStringKv(writer, "general.architecture", architecture)
        WriteUInt32Kv(writer, "general.alignment", uint32(align))
        WriteUInt32Kv(writer, "$architecture.embedding_length", uint32(embeddingLength))
        WriteFloat32Kv(writer, "$architecture.attention.layer_norm_rms_epsilon", 1e-6F)
        WriteStringArrayKv(writer, "tokenizer.ggml.tokens", tokens)
        WriteStringArrayKv(writer, "tokenizer.ggml.merges", merges)

        if let extras = extraStrings {
            for k, v in extras {
                WriteStringKv(writer, k, v)
            }
        }

        if let extraUInt32s = extraUInt32Metadata {
            for k, v in extraUInt32s {
                WriteUInt32Kv(writer, k, v)
            }
        }

        if let extraFloat32s = extraFloat32Metadata {
            for k, v in extraFloat32s {
                WriteFloat32Kv(writer, k, v)
            }
        }

        // Compute relative offsets within the aligned data section
        let relOffsets = [tensors.Length]uint64
        var runningOffset int64 = 0L
        for i in 0 ... tensors.Length {
            runningOffset = GgufFile.AlignOffset(runningOffset, int64(align))
            relOffsets[i] = uint64(runningOffset)
            runningOffset = runningOffset + int64(tensors[i].Data.Length)
        }

        // Write tensor info descriptors
        for i in 0 ... tensors.Length {
            let t = tensors[i]
            WriteGgufString(writer, t.Name)
            writer.Write(uint32(t.Dimensions.Length))
            for d in 0 ... t.Dimensions.Length {
                writer.Write(t.Dimensions[d])
            }
            writer.Write(GgufFile.ToTypeCode(t.Type))
            writer.Write(relOffsets[i])
        }

        writer.Flush()
        let headerEnd = ms.Position
        let dataStart = GgufFile.AlignOffset(headerEnd, int64(align))
        let padHeader = int32(dataStart - headerEnd)
        for p in 0 ... padHeader {
            writer.Write(uint8(0))
        }

        // Write aligned tensor payloads
        for i in 0 ... tensors.Length {
            let expectedPos = dataStart + int64(relOffsets[i])
            let padBytes = int32(expectedPos - ms.Position)
            for p in 0 ... padBytes {
                writer.Write(uint8(0))
            }
            writer.Write(tensors[i].Data)
        }

        writer.Flush()
        return ms.ToArray()
    }

    // Encodes float32 values into raw GgmlType.F32 bytes (4 bytes per element).
    public func EncodeF32(values[]float32)[]uint8 {
        let n = values.Length
        let bytes = [n * 4]uint8
        for i in 0 ... n {
            let bits = BitConverter.SingleToUInt32Bits(values[i])
            let offset = i * 4
            bytes[offset] = uint8(bits & 0xFFU)
            bytes[offset + 1] = uint8((bits >> 8) & 0xFFU)
            bytes[offset + 2] = uint8((bits >> 16) & 0xFFU)
            bytes[offset + 3] = uint8((bits >> 24) & 0xFFU)
        }
        return bytes
    }

    // Encodes float32 values into raw GgmlType.F16 bytes (2 bytes per element).
    public func EncodeF16(values[]float32)[]uint8 {
        let n = values.Length
        let bytes = [n * 2]uint8
        for i in 0 ... n {
            let h = Half(values[i])
            let bits = BitConverter.HalfToUInt16Bits(h)
            let offset = i * 2
            bytes[offset] = uint8(bits & uint16(0xFF))
            bytes[offset + 1] = uint8((bits >> 8) & uint16(0xFF))
        }
        return bytes
    }

    // Encodes float32 values into raw GgmlType.BF16 bytes (2 bytes per element).
    public func EncodeBF16(values[]float32)[]uint8 {
        let n = values.Length
        let bytes = [n * 2]uint8
        for i in 0 ... n {
            let bits32 = BitConverter.SingleToUInt32Bits(values[i])
            let bits16 = uint16(bits32 >> 16)
            let offset = i * 2
            bytes[offset] = uint8(bits16 & uint16(0xFF))
            bytes[offset + 1] = uint8((bits16 >> 8) & uint16(0xFF))
        }
        return bytes
    }

    // Quantizes float32 values (length multiple of 32) into GgmlType.Q8_0 blocks (34 bytes per 32 elements).
    public func EncodeQ8_0(values[]float32)[]uint8 {
        let n = values.Length
        let blocks = (n + 31) / 32
        let bytes = [blocks * 34]uint8

        for b in 0 ... blocks {
            let baseElem = b * 32
            var maxAbs = 0.0F
            for i in 0 ... 32 {
                let idx = baseElem + i
                if idx < n {
                    let absVal = Math.Abs(values[idx])
                    if absVal > maxAbs {
                        maxAbs = absVal
                    }
                }
            }

            let dRaw = maxAbs / 127.0F
            let dHalf = Half(dRaw)
            let dBits = BitConverter.HalfToUInt16Bits(dHalf)
            let dFloat = float32(dHalf)

            let blockOffset = b * 34
            bytes[blockOffset] = uint8(dBits & uint16(0xFF))
            bytes[blockOffset + 1] = uint8((dBits >> 8) & uint16(0xFF))

            for i in 0 ... 32 {
                let idx = baseElem + i
                let v = if idx < n {
                    values[idx]
                } else {
                    0.0F
                }
                var q = 0
                if dFloat > 0.0F {
                    q = int32(Math.Round(float64(v / dFloat)))
                    q = Math.Clamp(q, -127, 127)
                }
                bytes[blockOffset + 2 + i] = uint8(int8(q))
            }
        }

        return bytes
    }

    // Quantizes float32 values (length multiple of 32) into GgmlType.Q4_0 blocks (18 bytes per 32 elements).
    public func EncodeQ4_0(values[]float32)[]uint8 {
        let n = values.Length
        let blocks = (n + 31) / 32
        let bytes = [blocks * 18]uint8

        for b in 0 ... blocks {
            let baseElem = b * 32
            var maxAbs = 0.0F
            for i in 0 ... 32 {
                let idx = baseElem + i
                if idx < n {
                    let absVal = Math.Abs(values[idx])
                    if absVal > maxAbs {
                        maxAbs = absVal
                    }
                }
            }

            let dRaw = maxAbs / 7.0F
            let dHalf = Half(dRaw)
            let dBits = BitConverter.HalfToUInt16Bits(dHalf)
            let dFloat = float32(dHalf)

            let blockOffset = b * 18
            bytes[blockOffset] = uint8(dBits & uint16(0xFF))
            bytes[blockOffset + 1] = uint8((dBits >> 8) & uint16(0xFF))

            for j in 0 ... 16 {
                let idx0 = baseElem + j
                let idx1 = baseElem + j + 16
                let v0 = if idx0 < n {
                    values[idx0]
                } else {
                    0.0F
                }
                let v1 = if idx1 < n {
                    values[idx1]
                } else {
                    0.0F
                }

                var q0 = 8
                var q1 = 8
                if dFloat > 0.0F {
                    q0 = Math.Clamp(int32(Math.Round(float64(v0 / dFloat))) + 8, 0, 15)
                    q1 = Math.Clamp(int32(Math.Round(float64(v1 / dFloat))) + 8, 0, 15)
                }
                bytes[blockOffset + 2 + j] = uint8((q0 & 0x0F) | ((q1 & 0x0F) << 4))
            }
        }

        return bytes
    }

    public func CreateF32Tensor(name string, dimensions[]uint64, values[]float32) GgufSyntheticTensor {
        return GgufSyntheticTensor(name, dimensions, GgmlType.F32, EncodeF32(values))
    }

    public func CreateF16Tensor(name string, dimensions[]uint64, values[]float32) GgufSyntheticTensor {
        return GgufSyntheticTensor(name, dimensions, GgmlType.F16, EncodeF16(values))
    }

    public func CreateBF16Tensor(name string, dimensions[]uint64, values[]float32) GgufSyntheticTensor {
        return GgufSyntheticTensor(name, dimensions, GgmlType.BF16, EncodeBF16(values))
    }

    public func CreateQ8_0Tensor(name string, dimensions[]uint64, values[]float32) GgufSyntheticTensor {
        return GgufSyntheticTensor(name, dimensions, GgmlType.Q8_0, EncodeQ8_0(values))
    }

    public func CreateQ4_0Tensor(name string, dimensions[]uint64, values[]float32) GgufSyntheticTensor {
        return GgufSyntheticTensor(name, dimensions, GgmlType.Q4_0, EncodeQ4_0(values))
    }

    private func WriteGgufString(writer BinaryWriter, value string) {
        let bytes = Encoding.UTF8.GetBytes(value)
        writer.Write(uint64(bytes.Length))
        writer.Write(bytes)
    }

    private func WriteStringKv(writer BinaryWriter, key string, value string) {
        WriteGgufString(writer, key)
        writer.Write(8U)
        WriteGgufString(writer, value)
    }

    private func WriteUInt32Kv(writer BinaryWriter, key string, value uint32) {
        WriteGgufString(writer, key)
        writer.Write(4U)
        writer.Write(value)
    }

    private func WriteFloat32Kv(writer BinaryWriter, key string, value float32) {
        WriteGgufString(writer, key)
        writer.Write(6U)
        writer.Write(value)
    }

    private func WriteStringArrayKv(writer BinaryWriter, key string, values[]string) {
        WriteGgufString(writer, key)
        writer.Write(9U)
        writer.Write(8U)
        writer.Write(uint64(values.Length))
        for i in 0 ... values.Length {
            WriteGgufString(writer, values[i])
        }
    }
}
