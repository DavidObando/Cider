package Cider.Native

import System
import System.Text

// Saved state of a Utf8PieceDecoder: the bytes of an incomplete trailing UTF-8 sequence.
public class Utf8DecoderState {
    public let PendingBytes[]uint8

    public init(pendingBytes[]uint8) {
        PendingBytes = pendingBytes
    }
}

// Incremental UTF-8 decoder for token pieces. A byte-level BPE token can end in the middle of a
// multi-byte character, so piece bytes are buffered until the character is complete. Push returns
// only complete text. Invalid bytes become U+FFFD; they never stall the stream.
public class Utf8PieceDecoder {
    private var pending[]uint8 = [4]uint8
    private var pendingCount int32 = 0

    shared {
        // Number of bytes in the sequence started by lead byte b, or 0 when b cannot start a sequence.
        public func SequenceLength(b uint8) int32 {
            if b < uint8(0x80) {
                return 1
            }
            if b >= uint8(0xC2) && b <= uint8(0xDF) {
                return 2
            }
            if b >= uint8(0xE0) && b <= uint8(0xEF) {
                return 3
            }
            if b >= uint8(0xF0) && b <= uint8(0xF4) {
                return 4
            }
            return 0
        }

        private func IsContinuation(b uint8) bool -> (b & uint8(0xC0)) == uint8(0x80)

        // Length of the longest suffix of bytes[0..count) that is a valid but incomplete UTF-8 sequence.
        public func IncompleteSuffixLength(bytes[]uint8, count int32) int32 {
            var back = 1
            while back <= 3 && back <= count {
                let b = bytes[count - back]
                if !Utf8PieceDecoder.IsContinuation(b) {
                    let need = Utf8PieceDecoder.SequenceLength(b)
                    if need > back {
                        return back
                    }
                    return 0
                }
                back = back + 1
            }
            return 0
        }
    }

    // Number of buffered bytes that do not yet form a complete character.
    public prop PendingByteCount int32 -> pendingCount

    // Appends piece bytes and returns the text of every character completed so far.
    public func Push(bytes[]uint8) string {
        if bytes.Length == 0 {
            return ""
        }
        let total = pendingCount + bytes.Length
        let buf = [total]uint8
        Array.Copy(pending, 0, buf, 0, pendingCount)
        Array.Copy(bytes, 0, buf, pendingCount, bytes.Length)

        let keep = Utf8PieceDecoder.IncompleteSuffixLength(buf, total)
        let emit = total - keep
        Array.Copy(buf, emit, pending, 0, keep)
        pendingCount = keep
        if emit == 0 {
            return ""
        }
        return Encoding.UTF8.GetString(buf, 0, emit)
    }

    // Returns the buffered incomplete bytes as replacement characters and empties the buffer.
    public func Flush() string {
        if pendingCount == 0 {
            return ""
        }
        let text = Encoding.UTF8.GetString(pending, 0, pendingCount)
        pendingCount = 0
        return text
    }

    public func Reset() {
        pendingCount = 0
    }

    public func Capture() Utf8DecoderState {
        let copy = [pendingCount]uint8
        Array.Copy(pending, 0, copy, 0, pendingCount)
        return Utf8DecoderState(copy)
    }

    public func Restore(state Utf8DecoderState) {
        Array.Copy(state.PendingBytes, 0, pending, 0, state.PendingBytes.Length)
        pendingCount = state.PendingBytes.Length
    }
}
