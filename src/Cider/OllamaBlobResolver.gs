package Cider

import System
import System.Collections.Generic
import System.IO
import System.Text.Json

// Resolves local Ollama model names (e.g. "qwen3.8:27b", "qwen3:0.6b") directly to their
// on-disk GGUF blob files under ~/.ollama/models/blobs/ without requiring the Ollama daemon.
public shared class OllamaBlobResolver {
    // Repo parts may contain a namespace separator ("namespace/model"); each segment must be safe.
    private func IsSafeRepoPart(repoPart string) bool {
        if repoPart.Length == 0 || repoPart.Length > 256 {
            return false
        }
        for segment in repoPart.Split('/') {
            if segment.Length == 0 || segment == "." || segment == ".." {
                return false
            }
            for ch in segment {
                let ok = (ch >= 'a' && ch <= 'z') ||
                    (ch >= 'A' && ch <= 'Z') ||
                    (ch >= '0' && ch <= '9') ||
                    ch == '.' ||
                    ch == '_' ||
                    ch == '-'
                if !ok {
                    return false
                }
            }
        }
        return true
    }

    private func IsSafeTag(tag string) bool {
        if tag.Length == 0 || tag.Length > 128 {
            return false
        }
        for ch in tag {
            let ok = (ch >= 'a' && ch <= 'z') ||
                (ch >= 'A' && ch <= 'Z') ||
                (ch >= '0' && ch <= '9') ||
                ch == '.' ||
                ch == '_' ||
                ch == '-'
            if !ok {
                return false
            }
        }
        return true
    }

    public func GetDefaultModelsRoot() string {
        let envModels = Environment.GetEnvironmentVariable("OLLAMA_MODELS")
        if let customRoot = envModels && customRoot.Length > 0 {
            return customRoot
        }
        let home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile)
        return Path.Combine(home, ".ollama", "models")
    }

    // Resolves ONLY an explicit, fully-qualified existing file path without reading OLLAMA_MODELS
    // or probing ~/.ollama/models manifests. Rejects Ollama tags (e.g. "qwen3:0.6b") and relative paths.
    public func TryResolveExplicitGgufPath(path string) string? {
        if string.IsNullOrWhiteSpace(path) {
            return nil
        }
        if !Path.IsPathFullyQualified(path) {
            return nil
        }
        if !File.Exists(path) {
            return nil
        }
        return Path.GetFullPath(path)
    }

    // Validates and resolves an explicit absolute GGUF file path, throwing a descriptive exception on
    // empty values, relative paths, Ollama tags, or missing files without touching ~/.ollama/models.
    public func ResolveExplicitGgufPath(path string) string {
        if string.IsNullOrWhiteSpace(path) {
            throw ArgumentException(
                "Explicit configuration requires a non-empty absolute path to a GGUF file.",
                "modelOrPath"
            )
        }
        if !Path.IsPathFullyQualified(path) {
            throw ArgumentException(
                "Explicit configuration requires an absolute GGUF file path; Ollama tag and relative path resolution are disabled (got '$path').",
                "modelOrPath"
            )
        }
        if !File.Exists(path) {
            throw FileNotFoundException("GGUF file not found at explicit path '$path'.", path)
        }
        return Path.GetFullPath(path)
    }

    // Resolves either a direct .gguf file path or an Ollama model tag to an existing GGUF file path,
    // or returns nil if not found locally.
    public func TryResolveGgufPath(modelOrPath string, modelsRoot string? = nil) string? {
        if modelOrPath.Length == 0 {
            return nil
        }

        if File.Exists(modelOrPath) {
            return Path.GetFullPath(modelOrPath)
        }

        let root = modelsRoot ?? GetDefaultModelsRoot()
        if !Directory.Exists(root) {
            return nil
        }

        var repoPart = modelOrPath
        var tagPart = "latest"
        let colonIdx = modelOrPath.IndexOf(':')
        if colonIdx >= 0 {
            repoPart = modelOrPath[.. colonIdx]
            tagPart = modelOrPath[(colonIdx + 1) ..]
            if tagPart.Length == 0 {
                tagPart = "latest"
            }
        }

        if !IsSafeRepoPart(repoPart) || !IsSafeTag(tagPart) {
            return nil
        }

        var namespaceAndModel = repoPart
        if !repoPart.Contains('/') {
            namespaceAndModel = Path.Combine("library", repoPart)
        } else {
            namespaceAndModel = repoPart.Replace('/', Path.DirectorySeparatorChar)
        }

        let candidateManifests = []string{
            Path.Combine(root, "manifests-v2", "ollama.com", namespaceAndModel, tagPart),
            Path.Combine(root, "manifests", "registry.ollama.ai", namespaceAndModel, tagPart)
        }

        for manifestPath in candidateManifests {
            if File.Exists(manifestPath) {
                if let blobPath = TryExtractModelBlobFromManifest(manifestPath, root) {
                    return blobPath
                }
            }
        }

        return nil
    }

    private func IsValidSha256Digest(digest string) bool {
        if !digest.StartsWith("sha256:") {
            return false
        }
        let hex = digest[7 ..]
        if hex.Length != 64 {
            return false
        }
        for ch in hex {
            let ok = (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F')
            if !ok {
                return false
            }
        }
        return true
    }

    public func TryExtractModelBlobFromManifest(manifestPath string, modelsRoot string) string? {
        try {
            let jsonText = File.ReadAllText(manifestPath)
            using let doc = JsonDocument.Parse(jsonText)
            let rootElem = doc.RootElement
            if rootElem.TryGetProperty("layers", out let layersElem) && layersElem.ValueKind == JsonValueKind.Array {
                for layer in layersElem.EnumerateArray() {
                    if layer.TryGetProperty("mediaType", out let mediaElem) {
                        let mediaType = mediaElem.GetString() ?? ""
                        if mediaType == "application/vnd.ollama.image.model" {
                            if layer.TryGetProperty("digest", out let digestElem) {
                                let digest = digestElem.GetString() ?? ""
                                if IsValidSha256Digest(digest) {
                                    let blobFileName = digest.Replace(':', '-')
                                    let blobPath = Path.Combine(modelsRoot, "blobs", blobFileName)
                                    if File.Exists(blobPath) {
                                        return blobPath
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } catch (Exception) {
            return nil
        }
        return nil
    }
}
