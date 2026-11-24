package Cider.Native

import System
import System.Collections.Generic
import System.Security.Cryptography
import System.Threading

// Execution plan for reusing resident KV cache tokens on seq_id=0 for pure-attention models.
public data struct PrefixReusePlan {
    public var ReusedTokens int32
    public var NeedsFullClear bool
    public var NeedsTruncate bool
    public var DecodeOffset int32
    public var DecodeCount int32
}

// Tracks the exact sequence of token IDs currently resident in seq_id=0 KV memory
// so subsequent requests can compute the longest common prefix (LCP), truncate only
// diverging positions via llama_memory_seq_rm, and decode solely the new suffix tokens.
public class PrefixTokenTracker {
    private var residentTokens[]int32 = []int32{}

    public prop ResidentCount int32 -> Volatile.Read(in residentTokens).Length

    public func GetResidentTokensCopy()[]int32 -> PrefixTokenTracker.CloneTokens(Volatile.Read(in residentTokens))

    public func SetResidentTokens(tokens[]int32) {
        Volatile.Write(ref residentTokens, PrefixTokenTracker.CloneTokens(tokens))
    }

    public func Reset() {
        Volatile.Write(ref residentTokens, []int32{})
    }

    // Returns the longest common token prefix length between this tracker's resident tokens and prefixTokens.
    public func LongestCommonPrefixWith(prefixTokens[]int32) int32 {
        let cur = Volatile.Read(in residentTokens)
        return PrefixTokenTracker.LongestCommonPrefixLength(cur, prefixTokens)
    }

    // Computes how many prefix tokens can be reused directly from resident KV memory.
    // When requirePrefixLogits is true (a degenerate branch with 0 suffix tokens), at least
    // the final prefix token must be decoded so logits at the end of the prefix are materialized.
    public func PlanReuse(prefixTokens[]int32, requirePrefixLogits bool = false) PrefixReusePlan {
        let cur = Volatile.Read(in residentTokens)
        let prefLen = prefixTokens.Length
        let resLen = cur.Length
        var lcp = PrefixTokenTracker.LongestCommonPrefixLength(cur, prefixTokens)
        if requirePrefixLogits && prefLen > 0 && lcp == prefLen {
            lcp = prefLen - 1
        }
        if lcp <= 0 {
            return PrefixReusePlan{
                ReusedTokens: 0,
                NeedsFullClear: true,
                NeedsTruncate: false,
                DecodeOffset: 0,
                DecodeCount: prefLen
            }
        }
        return PrefixReusePlan{
            ReusedTokens: lcp,
            NeedsFullClear: false,
            NeedsTruncate: resLen > lcp,
            DecodeOffset: lcp,
            DecodeCount: prefLen - lcp
        }
    }

    shared {
        public func LongestCommonPrefixLength(a[]int32, b[]int32) int32 {
            let limit = Math.Min(a.Length, b.Length)
            var i = 0
            while i < limit && a[i] == b[i] {
                i = i + 1
            }
            return i
        }

        // Verifies that native seq_id memory retains the entire contiguous prefix [0 .. expectedLen - 1].
        // Guards against compact SWA caches or partial evictions where llama_memory_seq_rm succeeds
        // even though older positions were overwritten (seqPosMin > 0).
        public func IsContiguousPrefixResident(expectedLen int32, seqPosMin int32, seqPosMax int32) bool {
            if expectedLen <= 0 {
                return true
            }
            return seqPosMin == 0 && seqPosMax == expectedLen - 1
        }

        public func TokensEqual(a[]int32, b[]int32) bool {
            if a.Length != b.Length {
                return false
            }
            for i in 0 ... a.Length {
                if a[i] != b[i] {
                    return false
                }
            }
            return true
        }

        public func IsPrefixOf(prefix[]int32, target[]int32) bool {
            if prefix.Length > target.Length {
                return false
            }
            for i in 0 ... prefix.Length {
                if prefix[i] != target[i] {
                    return false
                }
            }
            return true
        }

        public func CloneTokens(tokens[]int32)[]int32 {
            if tokens.Length == 0 {
                return []int32{}
            }
            let copy = [tokens.Length]int32
            Array.Copy(tokens, copy, tokens.Length)
            return copy
        }

        // Computes a SHA-256 hex digest over the exact little-endian 32-bit token ID sequence.
        public func ComputeTokenSequenceHash(tokens[]int32) string {
            let byteLen = tokens.Length * 4
            let raw = [byteLen]uint8
            for i in 0 ... tokens.Length {
                let v = tokens[i]
                let baseIdx = i * 4
                raw[baseIdx] = uint8(v & 0xFF)
                raw[baseIdx + 1] = uint8((v >> 8) & 0xFF)
                raw[baseIdx + 2] = uint8((v >> 16) & 0xFF)
                raw[baseIdx + 3] = uint8((v >> 24) & 0xFF)
            }
            let digest = SHA256.HashData(raw)
            return Convert.ToHexString(digest).ToLowerInvariant()
        }
    }
}

internal class PrefixStateEntry {
    public let Hash string
    public let Tokens[]int32
    public var StateData[]uint8
    public var SizeBytes int64

    public init(hash string, tokens[]int32, stateData[]uint8) {
        Hash = hash
        Tokens = tokens
        StateData = stateData
        SizeBytes = int64(stateData.Length)
    }
}

// Bounded LRU cache of saved llama.cpp sequence state snapshots for hybrid/recurrent SSM models.
// Entries are keyed by a collision-resistant SHA-256 prefix hash and always verified against the
// exact token-ID sequence before restoration so a hash collision can never restore a wrong state.
public class PrefixStateCache {
    private let lru LinkedList[PrefixStateEntry] = LinkedList[PrefixStateEntry]()
    private let buckets map[string, List[LinkedListNode[PrefixStateEntry]]] =
    map[string, List[LinkedListNode[PrefixStateEntry]]]{}
    private var maxEntries int32 = 8
    private var maxBytes int64 = 256L * 1024L * 1024L
    private var totalBytes int64 = 0L

    // Internal hash override hook for deterministic collision-handling unit tests.
    internal var HashOverride(([]int32) -> string)? = nil

    public init(maxEntries int32 = 8, maxBytes int64 = 256L * 1024L * 1024L) {
        this.maxEntries = if maxEntries > 0 {
            maxEntries
        } else {
            0
        }
        this.maxBytes = if maxBytes > 0L {
            maxBytes
        } else {
            0L
        }
    }

    public prop Count int32 -> lru.Count
    public prop TotalBytes int64 -> totalBytes
    public prop IsEnabled bool -> maxEntries > 0 && maxBytes > 0L

    // Returns true when a snapshot of snapshotSizeBytes can be stored under current cache limits.
    public func CanAccept(snapshotSizeBytes int64) bool ->
    maxEntries > 0 && maxBytes > 0L && snapshotSizeBytes > 0L && snapshotSizeBytes <= maxBytes

    // Returns true when a hybrid/recurrent request should query native snapshot size for capture.
    // Single-branch requests skip capture entirely when cross-request caching is disabled by flag or limits,
    // while multi-branch requests still require a temporary checkpoint for intra-request branch restore.
    public func ShouldAttemptCapture(branchCount int32, reuseAcrossRequests bool) bool {
        if branchCount > 1 {
            return true
        }
        return reuseAcrossRequests && IsEnabled
    }

    // Returns true when a queried native snapshot of size snapshotSizeBytes should be allocated and copied.
    public func ShouldCopySnapshot(branchCount int32, reuseAcrossRequests bool, snapshotSizeBytes int64) bool {
        if snapshotSizeBytes <= 0L {
            return false
        }
        if branchCount > 1 {
            return true
        }
        return reuseAcrossRequests && CanAccept(snapshotSizeBytes)
    }

    public prop MaxEntries int32 {
        get -> maxEntries
        set {
            maxEntries = if value > 0 {
                value
            } else {
                0
            }
            EvictToLimits(0L)
        }
    }

    public prop MaxBytes int64 {
        get -> maxBytes
        set {
            maxBytes = if value > 0L {
                value
            } else {
                0L
            }
            EvictToLimits(0L)
        }
    }

    // Finds the exact cached snapshot for tokens (if allowed by maxMatchedLength), or otherwise the
    // longest cached snapshot whose token sequence is an exact prefix of tokens.
    public func TryFindBestMatch(tokens[]int32, maxMatchedLength int32 = -1)(
        found bool,
        matchedLength int32,
        stateData[]uint8
    ) {
        if tokens.Length == 0 || lru.Count == 0 {
            return false, 0, []uint8{}
        }

        let effectiveMax = if maxMatchedLength < 0 || maxMatchedLength > tokens.Length {
            tokens.Length
        } else {
            maxMatchedLength
        }
        if effectiveMax <= 0 {
            return false, 0, []uint8{}
        }

        if effectiveMax == tokens.Length {
            let hash = ComputeHash(tokens)
            if buckets.TryGetValue(hash, out let bucket) {
                for i in 0 ... bucket.Count {
                    let node = bucket[i]
                    if PrefixTokenTracker.TokensEqual(node.Value.Tokens, tokens) {
                        PromoteToMru(node)
                        return true, tokens.Length, node.Value.StateData
                    }
                }
            }
        }

        var bestNode LinkedListNode[PrefixStateEntry]? = nil
        var bestLen = 0
        var cur = lru.First
        while let node = cur {
            let entryTokens = node.Value.Tokens
            if entryTokens.Length > bestLen && entryTokens.Length <= effectiveMax && PrefixTokenTracker.IsPrefixOf(
                entryTokens,
                tokens
            ) {
                bestLen = entryTokens.Length
                bestNode = node
            }
            cur = node.Next
        }

        if let winner = bestNode {
            PromoteToMru(winner)
            return true, bestLen, winner.Value.StateData
        }

        return false, 0, []uint8{}
    }

    // Inserts or updates a sequence state snapshot for tokens, evicting LRU entries as needed.
    // Returns false if caching is disabled or the single snapshot exceeds MaxBytes.
    public func Put(tokens[]int32, stateData[]uint8) bool {
        if tokens.Length == 0 || stateData.Length == 0 || maxEntries <= 0 || maxBytes <= 0L {
            return false
        }

        let entrySize = int64(stateData.Length)
        if entrySize > maxBytes {
            return false
        }

        let hash = ComputeHash(tokens)
        if buckets.TryGetValue(hash, out let existingBucket) {
            for i in 0 ... existingBucket.Count {
                let node = existingBucket[i]
                if PrefixTokenTracker.TokensEqual(node.Value.Tokens, tokens) {
                    totalBytes = totalBytes - node.Value.SizeBytes + entrySize
                    node.Value.StateData = stateData
                    node.Value.SizeBytes = entrySize
                    PromoteToMru(node)
                    EvictToLimits(0L)
                    return true
                }
            }
        }

        while (lru.Count >= maxEntries || totalBytes + entrySize > maxBytes) && lru.Count > 0 {
            EvictOldest()
        }

        let entry = PrefixStateEntry(hash, PrefixTokenTracker.CloneTokens(tokens), stateData)
        let newNode = lru.AddFirst(entry)
        if buckets.TryGetValue(hash, out let bucket) {
            bucket.Add(newNode)
        } else {
            let created = List[LinkedListNode[PrefixStateEntry]]()
            created.Add(newNode)
            buckets[hash] = created
        }
        totalBytes = totalBytes + entrySize
        return true
    }

    // Removes an exact token-sequence entry from the cache if present.
    public func Remove(tokens[]int32) bool {
        if tokens.Length == 0 || lru.Count == 0 {
            return false
        }
        let hash = ComputeHash(tokens)
        if buckets.TryGetValue(hash, out let bucket) {
            for i in 0 ... bucket.Count {
                let node = bucket[i]
                if PrefixTokenTracker.TokensEqual(node.Value.Tokens, tokens) {
                    RemoveNode(node, bucket, i)
                    return true
                }
            }
        }
        return false
    }

    public func Clear() {
        lru.Clear()
        buckets.Clear()
        totalBytes = 0L
    }

    private func ComputeHash(tokens[]int32) string {
        if let custom = HashOverride {
            return custom(tokens)
        }
        return PrefixTokenTracker.ComputeTokenSequenceHash(tokens)
    }

    private func PromoteToMru(node LinkedListNode[PrefixStateEntry]) {
        if lru.First != node {
            lru.Remove(node)
            lru.AddFirst(node)
        }
    }

    private func EvictToLimits(incomingBytes int64) {
        while (lru.Count > maxEntries || totalBytes + incomingBytes > maxBytes) && lru.Count > 0 {
            EvictOldest()
        }
    }

    private func EvictOldest() {
        if let tail = lru.Last {
            let hash = tail.Value.Hash
            if buckets.TryGetValue(hash, out let bucket) {
                for i in 0 ... bucket.Count {
                    if bucket[i] == tail {
                        RemoveNode(tail, bucket, i)
                        return
                    }
                }
            }
            lru.Remove(tail)
            totalBytes = Math.Max(0L, totalBytes - tail.Value.SizeBytes)
        }
    }

    private func RemoveNode(
        node LinkedListNode[PrefixStateEntry],
        bucket List[LinkedListNode[PrefixStateEntry]],
        bucketIndex int32
    ) {
        lru.Remove(node)
        bucket.RemoveAt(bucketIndex)
        if bucket.Count == 0 {
            buckets.Remove(node.Value.Hash)
        }
        totalBytes = Math.Max(0L, totalBytes - node.Value.SizeBytes)
    }
}
