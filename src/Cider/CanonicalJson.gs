package Cider

import System
import System.Collections.Generic
import System.Security.Cryptography
import System.Text
import System.Text.Json

// Deterministic canonical JSON serializer and cryptographic state-fencing utilities.
public shared class CanonicalJson {
    // Returns a JSON-quoted string with standard JSON escaping, leaving non-ASCII Unicode unescaped
    // and escaping ChatML control tokens (<|) and think tags (<think>, </think>) as \u003c.
    public func EscapeString(value string) string {
        let sb = StringBuilder(value.Length + 2)
        sb.Append('"')
        for i in 0 ... value.Length {
            let c = value[i]
            let code = int32(c)
            if c == '"' {
                sb.Append("\\\"")
            } else if c == '\\' {
                sb.Append("\\\\")
            } else if code == 8 {
                sb.Append("\\b")
            } else if code == 12 {
                sb.Append("\\f")
            } else if c == '\n' {
                sb.Append("\\n")
            } else if c == '\r' {
                sb.Append("\\r")
            } else if c == '\t' {
                sb.Append("\\t")
            } else if c == '<' && IsControlTokenPrefix(value, i) {
                sb.Append("\\u003c")
            } else if code < 0x20 {
                sb.Append("\\u")
                sb.Append(code.ToString("x4"))
            } else {
                sb.Append(c)
            }
        }
        sb.Append('"')
        return sb.ToString()
    }

    // Replaces ChatML control token prefixes (<|) and think tags (<think>, </think>) with \u003c escapes.
    public func SanitizeControlTokens(text string) string {
        if text.Length == 0 {
            return text
        }

        var needsSanitize = false
        for i in 0 ... text.Length {
            if text[i] == '<' && IsControlTokenPrefix(text, i) {
                needsSanitize = true
                break
            }
        }
        if !needsSanitize {
            return text
        }

        let sb = StringBuilder(text.Length + 16)
        for i in 0 ... text.Length {
            let c = text[i]
            if c == '<' && IsControlTokenPrefix(text, i) {
                sb.Append("\\u003c")
            } else {
                sb.Append(c)
            }
        }
        return sb.ToString()
    }

    // Sanitizes unquoted untrusted text (such as instructions or descriptions) so embedded control tokens
    // (<|im_start|>, <|im_end|>, <|endoftext|>, <think>, </think>) cannot break ChatML prompt boundaries.
    public func SanitizeUntrustedText(text string) string {
        return SanitizeControlTokens(text)
    }

    private func IsControlTokenPrefix(text string, index int32) bool {
        if index < 0 || index >= text.Length || text[index] != '<' {
            return false
        }
        if index + 1 < text.Length && text[index + 1] == '|' {
            return true
        }
        if index +
            6 < text.Length &&
            text[index + 1] == 't' &&
            text[index + 2] == 'h' &&
            text[index + 3] == 'i' &&
            text[index + 4] == 'n' &&
            text[index + 5] == 'k' &&
            text[index + 6] == '>' {
            return true
        }
        if index +
            7 < text.Length &&
            text[index + 1] == '/' &&
            text[index + 2] == 't' &&
            text[index + 3] == 'h' &&
            text[index + 4] == 'i' &&
            text[index + 5] == 'n' &&
            text[index + 6] == 'k' &&
            text[index + 7] == '>' {
            return true
        }
        return false
    }

    // Parses a JSON string and renders it to compact canonical JSON with ordinal-sorted object keys.
    public func CanonicalizeJsonText(jsonText string) string {
        if string.IsNullOrWhiteSpace(jsonText) {
            throw DecisionValidationException(422, "state", "Invalid JSON state")
        }

        try {
            using let doc = JsonDocument.Parse(jsonText)
            let sb = StringBuilder(jsonText.Length)
            WriteCanonicalElement(doc.RootElement, sb)
            return sb.ToString()
        } catch (e DecisionValidationException) {
            rethrow
        } catch (Exception) {
            throw DecisionValidationException(422, "state", "Invalid JSON state")
        }
    }

    // Formats an ordered array of strings as a compact JSON array ["...",...].
    public func FormatStringArray(items[]string) string {
        let sb = StringBuilder()
        sb.Append('[')
        for i in 0 ... items.Length {
            if i > 0 {
                sb.Append(',')
            }
            sb.Append(EscapeString(items[i]))
        }
        sb.Append(']')
        return sb.ToString()
    }

    // Wraps rendered state text in a <state-{nonce}>...</state-{nonce}> boundary when nonce is non-empty.
    public func FenceState(renderedState string, nonce string) string {
        if nonce.Length == 0 {
            return renderedState
        }
        return "<state-$nonce>\n$renderedState\n</state-$nonce>"
    }

    // Generates a random 16-hex-char (64-bit) nonce for cryptographic state fencing.
    public func GenerateFenceNonce() string {
        let hi = RandomNumberGenerator.GetInt32(Int32.MinValue, Int32.MaxValue)
        let lo = RandomNumberGenerator.GetInt32(Int32.MinValue, Int32.MaxValue)
        return "${hi:x8}${lo:x8}"
    }

    // Validates that an explicit state-fence nonce contains only safe ASCII tag characters [A-Za-z0-9_-] (1..64 chars).
    public func IsValidFenceNonce(nonce string?) bool {
        guard let n = nonce else {
            return false
        }
        if n.Length == 0 || n.Length > 64 {
            return false
        }
        for i in 0 ... n.Length {
            let c = n[i]
            let isOk = (c >= '0' && c <= '9') ||
                (c >= 'a' && c <= 'z') ||
                (c >= 'A' && c <= 'Z') ||
                c == '-' ||
                c == '_'
            if !isOk {
                return false
            }
        }
        return true
    }

    private func WriteCanonicalElement(elem JsonElement, sb StringBuilder) {
        let kind = elem.ValueKind
        if kind == JsonValueKind.Object {
            let props = List[JsonProperty]()
            for prop in elem.EnumerateObject() {
                props.Add(prop)
            }

            let count = props.Count
            let arr = [count]JsonProperty
            for i in 0 ... count {
                arr[i] = props[i]
            }

            for i in 1 ... count {
                let current = arr[i]
                var j = i - 1
                while j >= 0 && StringComparer.Ordinal.Compare(arr[j].Name, current.Name) > 0 {
                    arr[j + 1] = arr[j]
                    j = j - 1
                }
                arr[j + 1] = current
            }

            sb.Append('{')
            for i in 0 ... count {
                if i > 0 {
                    sb.Append(',')
                }
                sb.Append(EscapeString(arr[i].Name))
                sb.Append(':')
                WriteCanonicalElement(arr[i].Value, sb)
            }
            sb.Append('}')
        } else if kind == JsonValueKind.Array {
            sb.Append('[')
            var first = true
            for item in elem.EnumerateArray() {
                if !first {
                    sb.Append(',')
                }
                first = false
                WriteCanonicalElement(item, sb)
            }
            sb.Append(']')
        } else if kind == JsonValueKind.String {
            sb.Append(EscapeString(elem.GetString() ?? ""))
        } else if kind == JsonValueKind.Number {
            sb.Append(elem.GetRawText())
        } else if kind == JsonValueKind.True {
            sb.Append("true")
        } else if kind == JsonValueKind.False {
            sb.Append("false")
        } else {
            sb.Append("null")
        }
    }
}
