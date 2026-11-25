package Cider

import System
import System.Collections.Concurrent
import System.Collections.Generic

// Model-family prompt framing descriptor controlling turn delimiters, BOS handling,
// assistant readout prefills, and layout-specific control tokens to sanitize in untrusted inputs.
public class PromptLayout {
    public let Name string
    public let BosPrefix string
    public let PrefixIncludesBos bool
    public let SupportsSystemRole bool
    public let SystemPrefix string
    public let SystemSuffix string
    public let UserPrefix string
    public let SystemUserSeparator string
    public let UserSuffix string
    public let AssistantPrefix string
    public let ControlTokens[]string
    public let ChoicePrefill string
    public let ScoreNumericPrefill string
    public let ScoreLetterPrefill string
    public let NoulBinaryPrefill string
    public let NoulRatingPrefill string

    public init(
        name string,
        bosPrefix string = "",
        prefixIncludesBos bool = false,
        supportsSystemRole bool = true,
        systemPrefix string = "",
        systemSuffix string = "",
        userPrefix string = "",
        systemUserSeparator string = "\n\n",
        userSuffix string = "",
        assistantPrefix string = "",
        controlTokens[]?string = nil,
        choicePrefill string = "{\"answer\": \"",
        scoreNumericPrefill string = "{\"answer\": ",
        scoreLetterPrefill string = "{\"answer\": \"",
        noulBinaryPrefill string = "{\"answer\": \"",
        noulRatingPrefill string = "{\"answer\": 0."
    ) {
        if string.IsNullOrWhiteSpace(name) {
            throw ArgumentException("PromptLayout name must not be empty", "name")
        }
        Name = name.Trim()
        BosPrefix = bosPrefix
        PrefixIncludesBos = prefixIncludesBos
        SupportsSystemRole = supportsSystemRole
        SystemPrefix = systemPrefix
        SystemSuffix = systemSuffix
        UserPrefix = userPrefix
        SystemUserSeparator = systemUserSeparator
        UserSuffix = userSuffix
        AssistantPrefix = assistantPrefix
        ControlTokens = if let ct = controlTokens {
            let copy = [ct.Length]string
            for i in 0 ... ct.Length {
                copy[i] = ct[i]
            }
            copy
        } else {
            []string{}
        }
        ChoicePrefill = choicePrefill
        ScoreNumericPrefill = scoreNumericPrefill
        ScoreLetterPrefill = scoreLetterPrefill
        NoulBinaryPrefill = noulBinaryPrefill
        NoulRatingPrefill = noulRatingPrefill
    }

    // Renders the shared prefix (optional BOS + system instructions + start of user turn + state section).
    public func FormatSharedPrefix(systemContent string, userPrefixBody string) string {
        if SupportsSystemRole {
            return BosPrefix + SystemPrefix + systemContent + SystemSuffix + UserPrefix + userPrefixBody
        }
        let trimmedSystem = systemContent.TrimEnd('\n')
        return BosPrefix + UserPrefix + trimmedSystem + SystemUserSeparator + userPrefixBody
    }

    // Renders the per-question suffix (question body + end of user turn + start of assistant turn + prefill).
    public func FormatQuestionSuffix(userSuffixBody string, assistantPrefill string) string {
        return userSuffixBody + UserSuffix + AssistantPrefix + assistantPrefill
    }

    // Returns the compact readout boundary context immediately preceding the answer label token.
    // Preserves UserSuffix + AssistantPrefix verbatim so the returned string is always an exact suffix of FormatQuestionSuffix.
    public func GetReadoutBoundaryPrefix(assistantPrefill string) string {
        return UserSuffix + AssistantPrefix + assistantPrefill
    }

    // Returns the assistant prefill string for a given Question and NoulScoringMode.
    public func GetAssistantPrefill(q Question, noulMode NoulScoringMode) string {
        if q.Kind == QuestionKind.Choice {
            return ChoicePrefill
        }
        if q.Kind == QuestionKind.Score {
            if q.Rubric.Length <= 10 {
                return ScoreNumericPrefill
            }
            return ScoreLetterPrefill
        }
        if noulMode == NoulScoringMode.RatingTokens1To9 {
            return NoulRatingPrefill
        }
        return NoulBinaryPrefill
    }

    shared {
        // Default Qwen / ChatML layout preserving exact PromptStructureV1 & StateFirstV1 golden parity.
        public let ChatML PromptLayout = PromptLayout(
            name: "chatml",
            bosPrefix: "",
            prefixIncludesBos: false,
            supportsSystemRole: true,
            systemPrefix: "<|im_start|>system\n",
            systemSuffix: "<|im_end|>\n",
            userPrefix: "<|im_start|>user\n",
            systemUserSeparator: "\n\n",
            userSuffix: "<|im_end|>\n",
            assistantPrefix: "<|im_start|>assistant\n<think>\n\n</think>\n",
            controlTokens: []string{"<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"}
        )

        // Llama 3 / 3.1 / 3.2 Instruct layout with explicit <|begin_of_text|> BOS token.
        public let Llama3 PromptLayout = PromptLayout(
            name: "llama3",
            bosPrefix: "<|begin_of_text|>",
            prefixIncludesBos: true,
            supportsSystemRole: true,
            systemPrefix: "<|start_header_id|>system<|end_header_id|>\n\n",
            systemSuffix: "<|eot_id|>",
            userPrefix: "<|start_header_id|>user<|end_header_id|>\n\n",
            systemUserSeparator: "\n\n",
            userSuffix: "<|eot_id|>",
            assistantPrefix: "<|start_header_id|>assistant<|end_header_id|>\n\n",
            controlTokens: []string{
                "<|begin_of_text|>",
                "<|end_of_text|>",
                "<|start_header_id|>",
                "<|end_header_id|>",
                "<|eot_id|>",
                "<|eom_id|>",
                "<|python_tag|>"
            }
        )

        // Gemma 2 / 3 Instruct layout with explicit <bos> token and system prompt folded into the user turn.
        public let Gemma PromptLayout = PromptLayout(
            name: "gemma",
            bosPrefix: "<bos>",
            prefixIncludesBos: true,
            supportsSystemRole: false,
            systemPrefix: "",
            systemSuffix: "",
            userPrefix: "<start_of_turn>user\n",
            systemUserSeparator: "\n\n",
            userSuffix: "<end_of_turn>\n",
            assistantPrefix: "<start_of_turn>model\n",
            controlTokens: []string{
                "<bos>",
                "<eos>",
                "<start_of_turn>",
                "<end_of_turn>",
                "<pad>",
                "<|turn>",
                "<turn|>",
                "<|thought>",
                "<thought|>"
            }
        )

        // Phi-3 / Phi-3.5 Instruct layout.
        public let Phi3 PromptLayout = PromptLayout(
            name: "phi3",
            bosPrefix: "",
            prefixIncludesBos: false,
            supportsSystemRole: true,
            systemPrefix: "<|system|>\n",
            systemSuffix: "<|end|>\n",
            userPrefix: "<|user|>\n",
            systemUserSeparator: "\n\n",
            userSuffix: "<|end|>\n",
            assistantPrefix: "<|assistant|>\n",
            controlTokens: []string{
                "<|system|>",
                "<|user|>",
                "<|assistant|>",
                "<|end|>",
                "<|endoftext|>",
                "<s>",
                "</s>"
            }
        )

        // Mistral Instruct layout folding system instructions into [INST] ... [/INST].
        public let Mistral PromptLayout = PromptLayout(
            name: "mistral",
            bosPrefix: "",
            prefixIncludesBos: false,
            supportsSystemRole: false,
            systemPrefix: "",
            systemSuffix: "",
            userPrefix: "[INST] ",
            systemUserSeparator: "\n\n",
            userSuffix: " [/INST]",
            assistantPrefix: "",
            controlTokens: []string{
                "[INST]",
                "[/INST]",
                "<s>",
                "</s>",
                "[AVAILABLE_TOOLS]",
                "[/AVAILABLE_TOOLS]",
                "[TOOL_CALLS]",
                "[TOOL_RESULTS]",
                "[/TOOL_RESULTS]"
            }
        )

        // Resolves a named built-in or registered PromptLayout via PromptLayoutRegistry.
        public func ByName(name string) PromptLayout -> PromptLayoutRegistry.Get(name)

        // Constructs a PromptLayout by extracting turn delimiters from a sample rendered by a chat template
        // (such as llama_chat_apply_template) using unique system and user sentinel markers.
        public func FromTemplateSample(
            name string,
            renderedSample string,
            systemSentinel string,
            userSentinel string,
            controlTokens[]?string = nil
        ) PromptLayout? {
            if string.IsNullOrWhiteSpace(name) || string.IsNullOrEmpty(renderedSample) || string.IsNullOrEmpty(
                systemSentinel
            ) ||
                string.IsNullOrEmpty(userSentinel) {
                return nil
            }

            let sysIdx = renderedSample.IndexOf(systemSentinel, StringComparison.Ordinal)
            let usrIdx = renderedSample.IndexOf(userSentinel, StringComparison.Ordinal)
            if usrIdx < 0 {
                return nil
            }

            let knownBosMarkers = []string{"<|begin_of_text|>", "<bos>", "<s>"}
            var bosPrefix = ""
            var prefixIncludesBos = false
            var workingSample = renderedSample
            for bos in knownBosMarkers {
                if workingSample.StartsWith(bos, StringComparison.Ordinal) {
                    bosPrefix = bos
                    prefixIncludesBos = true
                    workingSample = workingSample[bos.Length ..]
                    break
                }
            }

            let adjSysIdx = workingSample.IndexOf(systemSentinel, StringComparison.Ordinal)
            let adjUsrIdx = workingSample.IndexOf(userSentinel, StringComparison.Ordinal)
            if adjUsrIdx < 0 {
                return nil
            }

            let afterUser = workingSample[(adjUsrIdx + userSentinel.Length) ..]
            var systemPrefix = ""
            var systemSuffix = ""
            var userPrefix = ""
            let supportsSystem = adjSysIdx >= 0 && adjSysIdx < adjUsrIdx
            if supportsSystem {
                systemPrefix = workingSample[.. adjSysIdx]
                systemSuffix = workingSample[(adjSysIdx + systemSentinel.Length) .. adjUsrIdx]
            } else {
                userPrefix = workingSample[.. adjUsrIdx]
            }

            let framingSegments = []string{bosPrefix, systemPrefix, systemSuffix, userPrefix, afterUser}
            let discoveredControls = CollectControlTokens(framingSegments, controlTokens)
            // Reject automatic derivation when no framing delimiter/control token can be safely derived.
            if discoveredControls.Length == 0 {
                return nil
            }

            if supportsSystem {
                return PromptLayout(
                    name: name,
                    bosPrefix: bosPrefix,
                    prefixIncludesBos: prefixIncludesBos,
                    supportsSystemRole: true,
                    systemPrefix: systemPrefix,
                    systemSuffix: systemSuffix,
                    userPrefix: "",
                    systemUserSeparator: "\n\n",
                    userSuffix: "",
                    assistantPrefix: afterUser,
                    controlTokens: discoveredControls
                )
            }

            // Template did not emit a separate system message block; fold system into the user turn.
            return PromptLayout(
                name: name,
                bosPrefix: bosPrefix,
                prefixIncludesBos: prefixIncludesBos,
                supportsSystemRole: false,
                systemPrefix: "",
                systemSuffix: "",
                userPrefix: userPrefix,
                systemUserSeparator: "\n\n",
                userSuffix: "",
                assistantPrefix: afterUser,
                controlTokens: discoveredControls
            )
        }

        private func CollectControlTokens(framingSegments[]string, explicitTokens[]?string)[]string {
            let list = List[string]()
            let seen = HashSet[string](StringComparer.Ordinal)

            if let exp = explicitTokens {
                for tok in exp {
                    if !string.IsNullOrEmpty(tok) && seen.Add(tok) {
                        list.Add(tok)
                    }
                }
            }

            let knownMarkers = []string{
                "<|im_start|>",
                "<|im_end|>",
                "<|endoftext|>",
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
                "<|system|>",
                "<|user|>",
                "<|assistant|>",
                "<|end|>",
                "[INST]",
                "[/INST]",
                "<s>",
                "</s>",
                "<think>",
                "</think>"
            }

            for seg in framingSegments {
                if string.IsNullOrWhiteSpace(seg) {
                    continue
                }
                for marker in knownMarkers {
                    if seg.Contains(marker, StringComparison.Ordinal) && seen.Add(marker) {
                        list.Add(marker)
                    }
                }
                ExtractInlineDelimiterTokens(seg, seen, list)
                let lines = seg.Split('\n')
                for rawLine in lines {
                    let line = rawLine.Trim('\r', ' ', '\t')
                    if line.Length >= 2 && seen.Add(line) {
                        list.Add(line)
                    }
                }
            }

            let arr = [list.Count]string
            for i in 0 ... list.Count {
                arr[i] = list[i]
            }
            return arr
        }

        // Extracts bracketed control/role delimiters (<<...>>, <|...|>, <...>, [...]) embedded inside a framing line.
        private func ExtractInlineDelimiterTokens(segment string, seen HashSet[string], list List[string]) {
            let n = segment.Length
            var i = 0
            while i < n {
                let c = segment[i]
                if c == '<' {
                    if i + 1 < n && segment[i + 1] == '<' {
                        let closeIdx = segment.IndexOf(">>", i + 2, StringComparison.Ordinal)
                        if closeIdx > i + 2 && (closeIdx + 2 - i) <= 64 {
                            let tok = segment[i .. (closeIdx + 2)]
                            if !tok.Contains('\n') && !tok.Contains('\r') && seen.Add(tok) {
                                list.Add(tok)
                            }
                            i = closeIdx + 2
                            continue
                        }
                    }
                    let closeAngle = segment.IndexOf('>', i + 1)
                    if closeAngle > i + 1 && (closeAngle + 1 - i) <= 64 {
                        let tok = segment[i .. (closeAngle + 1)]
                        if !tok.Contains('\n') && !tok.Contains('\r') && seen.Add(tok) {
                            list.Add(tok)
                        }
                        i = closeAngle + 1
                        continue
                    }
                } else if c == '[' {
                    let closeBracket = segment.IndexOf(']', i + 1)
                    if closeBracket > i + 1 && (closeBracket + 1 - i) <= 64 {
                        let tok = segment[i .. (closeBracket + 1)]
                        if !tok.Contains('\n') && !tok.Contains('\r') && seen.Add(tok) {
                            list.Add(tok)
                        }
                        i = closeBracket + 1
                        continue
                    }
                }
                i = i + 1
            }
        }
    }
}

// Thread-safe registry of built-in and caller-registered PromptLayouts plus GGUF metadata auto-detection.
public shared class PromptLayoutRegistry {
    public let BuiltInNames[]string = []string{"chatml", "llama3", "gemma", "phi3", "mistral"}

    private let builtInLayouts map[string, PromptLayout] = BuildBuiltInMap()
    private let customLayouts ConcurrentDictionary[string, PromptLayout] = ConcurrentDictionary[string, PromptLayout](
        StringComparer.OrdinalIgnoreCase
    )

    private func BuildBuiltInMap() map[string, PromptLayout] {
        let m = map[string, PromptLayout]{}
        // Canonical names
        m["chatml"] = PromptLayout.ChatML
        m["llama3"] = PromptLayout.Llama3
        m["gemma"] = PromptLayout.Gemma
        m["phi3"] = PromptLayout.Phi3
        m["mistral"] = PromptLayout.Mistral

        // Common family aliases
        m["chat-ml"] = PromptLayout.ChatML
        m["qwen"] = PromptLayout.ChatML
        m["qwen2"] = PromptLayout.ChatML
        m["qwen3"] = PromptLayout.ChatML
        m["qwen35"] = PromptLayout.ChatML

        m["llama"] = PromptLayout.Llama3
        m["llama-3"] = PromptLayout.Llama3
        m["llama3.1"] = PromptLayout.Llama3
        m["llama3.2"] = PromptLayout.Llama3
        m["llama3.3"] = PromptLayout.Llama3
        m["llama-3.1"] = PromptLayout.Llama3
        m["llama-3.2"] = PromptLayout.Llama3
        m["llama-3.3"] = PromptLayout.Llama3

        m["gemma2"] = PromptLayout.Gemma
        m["gemma3"] = PromptLayout.Gemma
        m["gemma-2"] = PromptLayout.Gemma
        m["gemma-3"] = PromptLayout.Gemma

        m["phi"] = PromptLayout.Phi3
        m["phi-3"] = PromptLayout.Phi3
        m["phi3.5"] = PromptLayout.Phi3
        m["phi-3.5"] = PromptLayout.Phi3
        m["phi4"] = PromptLayout.Phi3
        m["phi-4"] = PromptLayout.Phi3

        m["mistral-instruct"] = PromptLayout.Mistral
        m["mixtral"] = PromptLayout.Mistral
        return m
    }

    // Registers a custom PromptLayout under its Name (must not collide with a built-in layout name or alias).
    public func Register(layout PromptLayout) {
        Register(layout.Name, layout)
    }

    // Registers a custom PromptLayout under the specified name (case-insensitive).
    public func Register(name string, layout PromptLayout) {
        if string.IsNullOrWhiteSpace(name) {
            throw ArgumentException("Layout name must not be empty", "name")
        }
        let key = NormalizeKey(name)
        if key == "auto" {
            throw ArgumentException("Layout name 'auto' is reserved", "name")
        }
        if builtInLayouts.ContainsKey(key) {
            throw ArgumentException("Cannot overwrite built-in prompt layout '$name'", "name")
        }
        customLayouts[key] = layout
    }

    // Removes a previously registered custom PromptLayout. Returns false for built-in or missing layouts.
    public func Unregister(name string) bool {
        if string.IsNullOrWhiteSpace(name) {
            return false
        }
        return customLayouts.TryRemove(NormalizeKey(name), out let _)
    }

    // Looks up a built-in or registered custom PromptLayout by name (case-insensitive).
    public func TryGet(name string?) PromptLayout? {
        guard let raw = name && !string.IsNullOrWhiteSpace(raw) else {
            return nil
        }
        let key = NormalizeKey(raw)
        if builtInLayouts.TryGetValue(key, out let builtIn) {
            return builtIn
        }
        if customLayouts.TryGetValue(key, out let custom) {
            return custom
        }
        return nil
    }

    // Resolves a built-in or registered custom PromptLayout by name, throwing ArgumentException if unknown.
    public func Get(name string) PromptLayout {
        if let found = TryGet(name) {
            return found
        }
        let supported = String.Join(", ", BuiltInNames)
        throw ArgumentException("Unknown prompt layout '$name'; expected one of: $supported", "name")
    }

    // Detects a known built-in PromptLayout strictly from GGUF tokenizer.chat_template markers.
    // Returns nil when the chat template is absent or does not match a built-in family.
    public func DetectFromChatTemplate(chatTemplate string?) PromptLayout? {
        if let tmpl = chatTemplate && !string.IsNullOrWhiteSpace(tmpl) {
            if tmpl.Contains("<|start_header_id|>", StringComparison.Ordinal) && tmpl.Contains(
                "<|eot_id|>",
                StringComparison.Ordinal
            ) {
                return PromptLayout.Llama3
            }
            if tmpl.Contains("<start_of_turn>", StringComparison.Ordinal) && tmpl.Contains(
                "<end_of_turn>",
                StringComparison.Ordinal
            ) {
                return PromptLayout.Gemma
            }
            if tmpl.Contains("<|assistant|>", StringComparison.Ordinal) && tmpl.Contains(
                "<|end|>",
                StringComparison.Ordinal
            ) &&
                (
                tmpl.Contains("<|user|>", StringComparison.Ordinal) || tmpl.Contains(
                    "<|system|>",
                    StringComparison.Ordinal
                )
            ) {
                return PromptLayout.Phi3
            }
            if tmpl.Contains("[INST]", StringComparison.Ordinal) && tmpl.Contains("[/INST]", StringComparison.Ordinal) {
                return PromptLayout.Mistral
            }
            if tmpl.Contains("<|im_start|>", StringComparison.Ordinal) && tmpl.Contains(
                "<|im_end|>",
                StringComparison.Ordinal
            ) {
                return PromptLayout.ChatML
            }
        }
        return nil
    }

    // Detects a known built-in PromptLayout from GGUF general.architecture when no template matched.
    public func DetectFromArchitecture(architecture string?) PromptLayout? {
        if let rawArch = architecture && !string.IsNullOrWhiteSpace(rawArch) {
            let arch = rawArch.Trim().ToLowerInvariant()
            if arch.StartsWith("qwen", StringComparison.Ordinal) {
                return PromptLayout.ChatML
            }
            if arch.StartsWith("gemma", StringComparison.Ordinal) {
                return PromptLayout.Gemma
            }
            if arch.StartsWith("phi", StringComparison.Ordinal) {
                return PromptLayout.Phi3
            }
            if arch.StartsWith("mistral", StringComparison.Ordinal) || arch.StartsWith(
                "mixtral",
                StringComparison.Ordinal
            ) {
                return PromptLayout.Mistral
            }
            if arch == "llama" || arch.StartsWith("llama3", StringComparison.Ordinal) {
                return PromptLayout.Llama3
            }
        }
        return nil
    }

    // Detects the best matching built-in PromptLayout from GGUF tokenizer.chat_template and general.architecture.
    // Returns nil when neither metadata field identifies a known built-in model family.
    public func DetectFromGgufMetadata(chatTemplate string?, architecture string?) PromptLayout? {
        return DetectFromChatTemplate(chatTemplate) ?? DetectFromArchitecture(architecture)
    }

    // Detects a PromptLayout from GGUF metadata, falling back to the supplied default (or PromptLayout.ChatML).
    public func DetectFromGgufMetadataOrDefault(
        chatTemplate string?,
        architecture string?,
        fallback PromptLayout? = nil
    ) PromptLayout {
        return DetectFromGgufMetadata(chatTemplate, architecture) ?? fallback ?? PromptLayout.ChatML
    }

    private func NormalizeKey(name string) string {
        return name.Trim().ToLowerInvariant().Replace('_', '-')
    }
}
