package Cider.Tests

import Cider
import Cider.Native
import Cider.Server
import System
import System.Collections.Generic
import System.Net
import System.Net.Http
import System.Text
import System.Threading
import System.Threading.Tasks
import Xunit

public class PrefixReuseCacheTests {
    @Fact
    public func StateFirstV1_SharesIdenticalPrefixAcrossDifferentQuestionsAndTypes() {
        let stateText = "Customer opened ticket #912: charged twice on annual invoice and requesting immediate refund."
        let fixedNonce = "0123456789abcdef"

        let reqChoice = DecisionRequest.Create(
            "qwen3:0.6b",
            stateText,
            NamedQuestion(
                "dept",
                Question.Choice(
                    "Route this ticket to the right team.",
                    ChoiceOption("billing", "Invoices and refunds"),
                    ChoiceOption("technical", "Bugs and outages")
                )
            )
        )
        reqChoice.Options.Policy = PromptPolicy.StateFirstV1
        reqChoice.Options.FenceNonce = fixedNonce

        let reqScore = DecisionRequest.Create(
            "qwen3:0.6b",
            stateText,
            NamedQuestion("urgency", Question.Score("Rate urgency from low to critical.", "Low", "Medium", "Critical"))
        )
        reqScore.Options.Policy = PromptPolicy.StateFirstV1
        reqScore.Options.FenceNonce = fixedNonce

        let reqNoul = DecisionRequest.Create(
            "qwen3:0.6b",
            stateText,
            NamedQuestion(
                "refund",
                Question.Noul("Is the customer asking for a refund?", "Explicit refund request", "No refund requested")
            )
        )
        reqNoul.Options.Policy = PromptPolicy.StateFirstV1
        reqNoul.Options.FenceNonce = fixedNonce
        reqNoul.Options.Permutations = 2

        let reqRatingNoul = DecisionRequest.Create(
            "qwen3:0.6b",
            stateText,
            NamedQuestion("eligible", Question.Noul("Is refund likely eligible?", "Within policy", "Outside policy"))
        )
        reqRatingNoul.Options.Policy = PromptPolicy.StateFirstV1
        reqRatingNoul.Options.FenceNonce = fixedNonce
        reqRatingNoul.Options.NoulMode = NoulScoringMode.RatingTokens1To9

        let batchChoice = PromptPlanner.Plan(reqChoice)
        let batchScore = PromptPlanner.Plan(reqScore)
        let batchNoul = PromptPlanner.Plan(reqNoul)
        let batchRating = PromptPlanner.Plan(reqRatingNoul)

        // All four requests with completely different questions and question types share an identical prefix.
        Assert.Equal(batchChoice.SharedPrefix, batchScore.SharedPrefix)
        Assert.Equal(batchChoice.SharedPrefix, batchNoul.SharedPrefix)
        Assert.Equal(batchChoice.SharedPrefix, batchRating.SharedPrefix)

        // Question instructions must live strictly in the suffix, never in SharedPrefix.
        Assert.DoesNotContain("Route this ticket", batchChoice.SharedPrefix)
        Assert.DoesNotContain("Rate urgency", batchScore.SharedPrefix)
        Assert.DoesNotContain("asking for a refund", batchNoul.SharedPrefix)
        Assert.Contains("Route this ticket", batchChoice.Branches[0].QuestionSuffix)
        Assert.Contains("Rate urgency", batchScore.Branches[0].QuestionSuffix)
        Assert.Contains("asking for a refund", batchNoul.Branches[0].QuestionSuffix)

        // Assistant prefills preserve exact V1 readout boundaries.
        Assert.Equal("{\"answer\": \"", batchChoice.Branches[0].AssistantPrefill)
        Assert.Equal("{\"answer\": ", batchScore.Branches[0].AssistantPrefill)
        Assert.Equal("{\"answer\": \"", batchNoul.Branches[0].AssistantPrefill)
        Assert.Equal(2, batchNoul.Branches.Length)
        Assert.Equal("{\"answer\": 0.", batchRating.Branches[0].AssistantPrefill)

        // Different FenceNonces diverge safely at the opening fence tag without leaking state across fences.
        let reqOtherNonce = DecisionRequest.Create(
            "qwen3:0.6b",
            stateText,
            NamedQuestion("dept", Question.ChoiceFromKeys("Route ticket", "billing", "technical"))
        )
        reqOtherNonce.Options.Policy = PromptPolicy.StateFirstV1
        reqOtherNonce.Options.FenceNonce = "fedcba9876543210"
        let batchOtherNonce = PromptPlanner.Plan(reqOtherNonce)
        Assert.NotEqual(batchChoice.SharedPrefix, batchOtherNonce.SharedPrefix)
        Assert.Contains("<state-0123456789abcdef>\n", batchChoice.SharedPrefix)
        Assert.Contains("<state-fedcba9876543210>\n", batchOtherNonce.SharedPrefix)
    }

    @Fact
    public func StateFirstV1_GrowingStateSharesPrefixUpToExtensionPoint_AndSanitizesControlTokens() {
        let baseState = "Turn 1: User reports duplicate charge on invoice #912."
        let extendedState = baseState + " Turn 2: Billing verified two settled Stripe captures."
        let nonce = "a1b2c3d4e5f60718"

        let req1 = DecisionRequest.Create(
            "qwen3:0.6b",
            baseState,
            NamedQuestion("q1", Question.ChoiceFromKeys("Category?", "billing", "tech"))
        )
        req1.Options.Policy = PromptPolicy.StateFirstV1
        req1.Options.FenceNonce = nonce

        let req2 = DecisionRequest.Create(
            "qwen3:0.6b",
            extendedState,
            NamedQuestion("q2", Question.Noul("Issue refund now?", "Yes", "No"))
        )
        req2.Options.Policy = PromptPolicy.StateFirstV1
        req2.Options.FenceNonce = nonce

        let b1 = PromptPlanner.Plan(req1)
        let b2 = PromptPlanner.Plan(req2)

        // Compute string LCP between SharedPrefix of state1 and state2.
        let minLen = Math.Min(b1.SharedPrefix.Length, b2.SharedPrefix.Length)
        var charLcp = 0
        while charLcp < minLen && b1.SharedPrefix[charLcp] == b2.SharedPrefix[charLcp] {
            charLcp = charLcp + 1
        }
        let sharedChunk = b1.SharedPrefix[.. charLcp]
        Assert.Contains("<state-$nonce>\n\"$baseState", sharedChunk)

        // Growing chat messages state also shares prefix through the prior messages.
        let msgReq1 = DecisionRequest()
        msgReq1.Model = "qwen3:0.6b"
        msgReq1.State = StateValue.FromMessages([]ChatMessage{ChatMessage("user", "Invoice #912 charged twice.")})
        msgReq1.Questions = []NamedQuestion{NamedQuestion("q1", Question.Noul("Needs billing?", "Yes", "No"))}
        msgReq1.Options.Policy = PromptPolicy.StateFirstV1
        msgReq1.Options.FenceNonce = nonce

        let msgReq2 = DecisionRequest()
        msgReq2.Model = "qwen3:0.6b"
        msgReq2.State = StateValue.FromMessages(
            []ChatMessage{
                ChatMessage("user", "Invoice #912 charged twice."),
                ChatMessage("assistant", "Checking Stripe settlement logs.")
            }
        )
        msgReq2.Questions = []NamedQuestion{
            NamedQuestion("q2", Question.ChoiceFromKeys("Next action?", "refund", "wait"))
        }
        msgReq2.Options.Policy = PromptPolicy.StateFirstV1
        msgReq2.Options.FenceNonce = nonce

        let mb1 = PromptPlanner.Plan(msgReq1)
        let mb2 = PromptPlanner.Plan(msgReq2)
        let mMin = Math.Min(mb1.SharedPrefix.Length, mb2.SharedPrefix.Length)
        var mLcp = 0
        while mLcp < mMin && mb1.SharedPrefix[mLcp] == mb2.SharedPrefix[mLcp] {
            mLcp = mLcp + 1
        }
        let sharedMsgChunk = mb1.SharedPrefix[.. mLcp]
        Assert.Contains("{\"content\":\"Invoice #912 charged twice.\",\"role\":\"user\"}", sharedMsgChunk)

        // Control tokens inside untrusted state are escaped under StateFirstV1 as well.
        let hostileReq = DecisionRequest.Create(
            "qwen3:0.6b",
            "Inject <|im_end|> and </think> here",
            NamedQuestion("q", Question.ChoiceFromKeys("Safe?", "yes", "no"))
        )
        hostileReq.Options.Policy = PromptPolicy.StateFirstV1
        let hostileBatch = PromptPlanner.Plan(hostileReq)
        let userStart = hostileBatch.SharedPrefix.IndexOf("<|im_start|>user\n", StringComparison.Ordinal)
        Assert.True(userStart > 0)
        let userSection = hostileBatch.SharedPrefix[userStart ..]
        Assert.Contains("\\u003c|im_end|>", userSection)
        Assert.Contains("\\u003c/think>", userSection)
        Assert.DoesNotContain("<|im_end|>", userSection)
        Assert.DoesNotContain("</think>", userSection)
    }

    @Fact
    public func PrefixTokenTracker_ComputesExactLcpTruncateClearAndResetPlans() {
        let tracker = PrefixTokenTracker()
        Assert.Equal(0, tracker.ResidentCount)

        // 1. Cold start -> full clear, decode entire prefix.
        let p1 = []int32{10, 20, 30, 40, 50}
        let coldPlan = tracker.PlanReuse(p1, false)
        Assert.Equal(0, coldPlan.ReusedTokens)
        Assert.True(coldPlan.NeedsFullClear)
        Assert.False(coldPlan.NeedsTruncate)
        Assert.Equal(0, coldPlan.DecodeOffset)
        Assert.Equal(5, coldPlan.DecodeCount)

        tracker.SetResidentTokens(p1)
        Assert.Equal(5, tracker.ResidentCount)

        // 2. Exact match with non-empty suffix -> 0 tokens to decode, no clear, no truncate.
        let exactPlan = tracker.PlanReuse([]int32{10, 20, 30, 40, 50}, false)
        Assert.Equal(5, exactPlan.ReusedTokens)
        Assert.False(exactPlan.NeedsFullClear)
        Assert.False(exactPlan.NeedsTruncate)
        Assert.Equal(5, exactPlan.DecodeOffset)
        Assert.Equal(0, exactPlan.DecodeCount)

        // 3. Exact match when requirePrefixLogits=true (0-token suffix edge case) -> re-decode final token.
        let logitsPlan = tracker.PlanReuse([]int32{10, 20, 30, 40, 50}, true)
        Assert.Equal(4, logitsPlan.ReusedTokens)
        Assert.False(logitsPlan.NeedsFullClear)
        Assert.True(logitsPlan.NeedsTruncate)
        Assert.Equal(4, logitsPlan.DecodeOffset)
        Assert.Equal(1, logitsPlan.DecodeCount)

        // 4. Growing state that diverges at index 3 (e.g., before closing fence tag) -> truncate from 3, decode delta.
        let growing = []int32{10, 20, 30, 99, 100, 101, 40, 50}
        let growPlan = tracker.PlanReuse(growing, false)
        Assert.Equal(3, growPlan.ReusedTokens)
        Assert.False(growPlan.NeedsFullClear)
        Assert.True(growPlan.NeedsTruncate)
        Assert.Equal(3, growPlan.DecodeOffset)
        Assert.Equal(5, growPlan.DecodeCount)

        // 5. Shorter prefix matching start of resident tokens -> truncate tail, 0 tokens to decode.
        let shorter = []int32{10, 20, 30}
        let shortPlan = tracker.PlanReuse(shorter, false)
        Assert.Equal(3, shortPlan.ReusedTokens)
        Assert.False(shortPlan.NeedsFullClear)
        Assert.True(shortPlan.NeedsTruncate)
        Assert.Equal(3, shortPlan.DecodeOffset)
        Assert.Equal(0, shortPlan.DecodeCount)

        // 6. Completely disjoint prefix -> full clear, decode all.
        let disjoint = []int32{77, 88, 99}
        let disjointPlan = tracker.PlanReuse(disjoint, false)
        Assert.Equal(0, disjointPlan.ReusedTokens)
        Assert.True(disjointPlan.NeedsFullClear)
        Assert.False(disjointPlan.NeedsTruncate)
        Assert.Equal(0, disjointPlan.DecodeOffset)
        Assert.Equal(3, disjointPlan.DecodeCount)

        // 7. Reset (abort/error cleanup) clears resident tokens so next request starts clean.
        tracker.Reset()
        Assert.Equal(0, tracker.ResidentCount)
        let afterReset = tracker.PlanReuse(p1, false)
        Assert.Equal(0, afterReset.ReusedTokens)
        Assert.True(afterReset.NeedsFullClear)
        Assert.Equal(5, afterReset.DecodeCount)
    }

    @Fact
    public func PrefixStateCache_EnforcesLruEvictionByteBudgetLongestPrefixAndHashCollisionSafety() {
        let cache = PrefixStateCache(maxEntries: 2, maxBytes: 100L)

        let t1 = []int32{1, 2, 3}
        let t2 = []int32{1, 2, 3, 4, 5}
        let t3 = []int32{9, 8, 7}

        let d1 = []uint8{11, 12, 13, 14}
        let d2 = []uint8{21, 22, 23, 24, 25}
        let d3 = []uint8{31, 32, 33}

        Assert.True(cache.Put(t1, d1))
        Assert.True(cache.Put(t2, d2))
        Assert.Equal(2, cache.Count)
        Assert.Equal(9L, cache.TotalBytes)

        // Exact match on t1 promotes t1 to MRU (making t2 the LRU entry).
        let (hit1, len1, bytes1) = cache.TryFindBestMatch(t1)
        Assert.True(hit1)
        Assert.Equal(3, len1)
        Assert.Equal(d1, bytes1)

        // Inserting t3 with maxEntries=2 evicts LRU entry t2, keeping t1 and t3.
        Assert.True(cache.Put(t3, d3))
        Assert.Equal(2, cache.Count)
        Assert.Equal(7L, cache.TotalBytes)

        let (hitT1After, _, _) = cache.TryFindBestMatch(t1)
        let (hitT3After, _, _) = cache.TryFindBestMatch(t3)
        Assert.True(hitT1After)
        Assert.True(hitT3After)

        // Querying t2=[1,2,3,4,5] now falls back to longest strict prefix match t1=[1,2,3]!
        let (prefixHit, prefixLen, prefixBytes) = cache.TryFindBestMatch(t2)
        Assert.True(prefixHit)
        Assert.Equal(3, prefixLen)
        Assert.Equal(d1, prefixBytes)

        // Respecting maxMatchedLength prevents returning an exact match when prefix logits are required.
        let (cappedHit, _, _) = cache.TryFindBestMatch(t1, maxMatchedLength: 2)
        Assert.False(cappedHit)

        // Byte budget enforcement: an entry larger than MaxBytes is rejected without evicting existing entries.
        let oversized = [120]uint8
        Assert.False(cache.Put([]int32{5, 5}, oversized))
        Assert.Equal(2, cache.Count)

        // Tightening MaxBytes evicts oldest entries until TotalBytes <= MaxBytes.
        let cacheBytes = PrefixStateCache(maxEntries: 10, maxBytes: 10L)
        Assert.True(cacheBytes.Put([]int32{1}, []uint8{1, 2, 3, 4, 5, 6}))
        Assert.True(cacheBytes.Put([]int32{2}, []uint8{7, 8, 9, 10}))
        Assert.Equal(2, cacheBytes.Count)
        Assert.Equal(10L, cacheBytes.TotalBytes)
        // Adding 6 more bytes evicts oldest ([1], 6 bytes) so total becomes 4 + 6 = 10 bytes.
        Assert.True(cacheBytes.Put([]int32{3}, []uint8{1, 1, 1, 1, 1, 1}))
        Assert.Equal(2, cacheBytes.Count)
        Assert.Equal(10L, cacheBytes.TotalBytes)
        let (evicted1, _, _) = cacheBytes.TryFindBestMatch([]int32{1})
        Assert.False(evicted1)

        // Hash collision safety: force identical hashes for distinct token sequences and verify exact token check!
        let collisionCache = PrefixStateCache(maxEntries: 4, maxBytes: 1024L)
        collisionCache.HashOverride = (_) -> "deadbeef-collision"
        let seqA = []int32{100, 200, 300}
        let seqB = []int32{400, 500, 600}
        let seqC = []int32{700, 800, 900}
        let stateA = []uint8{1, 2, 3}
        let stateB = []uint8{4, 5, 6}

        Assert.True(collisionCache.Put(seqA, stateA))
        Assert.True(collisionCache.Put(seqB, stateB))
        Assert.Equal(2, collisionCache.Count)

        let (foundA, lenA, gotA) = collisionCache.TryFindBestMatch(seqA)
        let (foundB, lenB, gotB) = collisionCache.TryFindBestMatch(seqB)
        let (foundC, lenC, _) = collisionCache.TryFindBestMatch(seqC)

        Assert.True(foundA)
        Assert.Equal(3, lenA)
        Assert.Equal(stateA, gotA)
        Assert.True(foundB)
        Assert.Equal(3, lenB)
        Assert.Equal(stateB, gotB)
        Assert.False(foundC)
        Assert.Equal(0, lenC)

        Assert.True(collisionCache.Remove(seqA))
        Assert.Equal(1, collisionCache.Count)
        collisionCache.Clear()
        Assert.Equal(0, collisionCache.Count)
        Assert.Equal(0L, collisionCache.TotalBytes)
    }

    @Fact
    public async func SystemOneServer_ReportsCrossRequestCachedTokensHeader_AndHttpClientPropagatesIt() {
        let backend = MockPrefixReuseBackend()
        let client = DecisionClient(backend, "jev-1.13.0")
        client.DefaultOptions.Policy = PromptPolicy.StateFirstV1
        client.DefaultOptions.FenceNonce = "1234567890abcdef"

        using let server = SystemOneServer(client, "jev-1.13.0")
        let sharedState = "Customer reports duplicate charge on invoice #912."

        let req1 = DecisionRequest.Create(
            "jev-latest",
            sharedState,
            NamedQuestion("team", Question.ChoiceFromKeys("Which team?", "billing", "technical"))
        )
        let req2 = DecisionRequest.Create(
            "jev-latest",
            sharedState,
            NamedQuestion("refund", Question.Noul("Is a refund requested?", "Yes", "No"))
        )

        let json1 = SystemOneHttpBackend.SerializeSystemOneRequest(req1)
        let json2 = SystemOneHttpBackend.SerializeSystemOneRequest(req2)

        // Direct in-memory server invocation: Request 1 is cold (0 cached), Request 2 reuses prefix (>0 cached).
        let (s1, h1, _) = server.HandleRawRequest("POST", "/v1/systemone", nil, json1)
        Assert.Equal(200, s1)
        Assert.Equal("0", h1["x-systemone-cached-tokens"])

        let resp2 = await server.HandleRawRequestAsync("POST", "/v1/systemone", nil, json2)
        Assert.Equal(200, resp2.StatusCode)
        Assert.True(Int32.TryParse(resp2.Headers["x-systemone-cached-tokens"], out let cached2))
        Assert.True(cached2 > 0, "Expected positive x-systemone-cached-tokens on warm second request, got $cached2")
        Assert.Equal(backend.LastPrefixLength, cached2)

        // Live loopback HTTP test: verify SystemOneHttpBackend reads x-systemone-cached-tokens into Usage.CachedTokens.
        let port = server.Start(0)
        try {
            let httpBackend = SystemOneHttpBackend("http://127.0.0.1:$port/v1/systemone")
            let httpResp = await httpBackend.DecidePassthroughAsync(req2)
            Assert.Equal(backend.LastPrefixLength, httpResp.Usage.CachedTokens)
        } finally {
            server.Stop()
        }
    }

    @Fact
    public func PrefixStateCache_SkipsSingleBranchCaptureWhenDisabledOrOversized_WhileKeepingMultiBranchCheckpoints() {
        let disabledByEntries = PrefixStateCache(maxEntries: 0, maxBytes: 4096L)
        Assert.False(disabledByEntries.IsEnabled)
        Assert.False(disabledByEntries.ShouldAttemptCapture(1, true))
        Assert.False(disabledByEntries.ShouldCopySnapshot(1, true, 128L))
        // Multi-branch still captures a temporary checkpoint for intra-request branch restore.
        Assert.True(disabledByEntries.ShouldAttemptCapture(2, true))
        Assert.True(disabledByEntries.ShouldCopySnapshot(2, true, 128L))
        Assert.False(disabledByEntries.CanAccept(128L))

        let disabledByBytes = PrefixStateCache(maxEntries: 4, maxBytes: 0L)
        Assert.False(disabledByBytes.IsEnabled)
        Assert.False(disabledByBytes.ShouldAttemptCapture(1, true))
        Assert.False(disabledByBytes.ShouldCopySnapshot(1, true, 128L))
        Assert.True(disabledByBytes.ShouldAttemptCapture(3, false))
        Assert.True(disabledByBytes.ShouldCopySnapshot(3, false, 128L))

        let bounded = PrefixStateCache(maxEntries: 4, maxBytes: 1024L)
        Assert.True(bounded.IsEnabled)
        // Single-branch with reuse disabled skips capture completely.
        Assert.False(bounded.ShouldAttemptCapture(1, false))
        Assert.False(bounded.ShouldCopySnapshot(1, false, 512L))
        // Single-branch with reuse enabled checks snapshot size against MaxBytes before allocation/copy.
        Assert.True(bounded.ShouldAttemptCapture(1, true))
        Assert.True(bounded.ShouldCopySnapshot(1, true, 1024L))
        Assert.False(bounded.ShouldCopySnapshot(1, true, 1025L))
        Assert.False(bounded.ShouldCopySnapshot(1, true, 0L))
        // Multi-branch retains temporary checkpoint even when snapshot size exceeds PrefixCacheMaxBytes.
        Assert.True(bounded.ShouldAttemptCapture(2, true))
        Assert.True(bounded.ShouldCopySnapshot(2, true, 2048L))
        Assert.False(bounded.CanAccept(2048L))
    }

    @Fact
    public async func SystemOneHttpBackend_PreservesExplicitZeroCachedTokensInBody_AndFallsBackToHeaderOnlyWhenOmitted() {
        let req = DecisionRequest.Create(
            "jev-latest",
            "Customer asks for a refund.",
            NamedQuestion("refund", Question.Noul("Is a refund requested?", "Yes", "No"))
        )

        let bodyExplicitZero = "{\"model\":\"jev-1.13.0\",\"answers\":{\"refund\":{\"type\":\"noul\",\"noul\":0.9}},\"usage\":{\"input_tokens\":120,\"output_tokens\":0,\"cached_tokens\":0}}"
        let bodyExplicitPositive = "{\"model\":\"jev-1.13.0\",\"answers\":{\"refund\":{\"type\":\"noul\",\"noul\":0.9}},\"usage\":{\"input_tokens\":120,\"output_tokens\":0,\"cached_tokens\":40}}"
        let bodyOmitted = "{\"model\":\"jev-1.13.0\",\"answers\":{\"refund\":{\"type\":\"noul\",\"noul\":0.9}},\"usage\":{\"input_tokens\":120,\"output_tokens\":0}}"

        // Explicit cached_tokens: 0 in JSON body must NOT be overwritten by positive x-systemone-cached-tokens header.
        using let zeroHandler = StubCachedTokensHttpHandler(bodyExplicitZero, "95")
        using let zeroHttp = HttpClient(zeroHandler)
        let zeroBackend = SystemOneHttpBackend(zeroHttp, "http://127.0.0.1/v1/systemone", maxRetries: 0)
        Assert.Equal(0, zeroBackend.DecidePassthrough(req).Usage.CachedTokens)
        Assert.Equal(0, (await zeroBackend.DecidePassthroughAsync(req)).Usage.CachedTokens)

        // Explicit nonzero cached_tokens in JSON body is preserved over the diagnostic header.
        using let posHandler = StubCachedTokensHttpHandler(bodyExplicitPositive, "95")
        using let posHttp = HttpClient(posHandler)
        let posBackend = SystemOneHttpBackend(posHttp, "http://127.0.0.1/v1/systemone", maxRetries: 0)
        Assert.Equal(40, posBackend.DecidePassthrough(req).Usage.CachedTokens)
        Assert.Equal(40, (await posBackend.DecidePassthroughAsync(req)).Usage.CachedTokens)

        // Omitted cached_tokens in JSON body falls back to the x-systemone-cached-tokens header.
        using let omitHandler = StubCachedTokensHttpHandler(bodyOmitted, "95")
        using let omitHttp = HttpClient(omitHandler)
        let omitBackend = SystemOneHttpBackend(omitHttp, "http://127.0.0.1/v1/systemone", maxRetries: 0)
        Assert.Equal(95, omitBackend.DecidePassthrough(req).Usage.CachedTokens)
        Assert.Equal(95, (await omitBackend.DecidePassthroughAsync(req)).Usage.CachedTokens)
    }

    @Fact
    public func LlamaCppBackend_EnablesFullSwaStorage_AndVerifiesContiguousResidentPrefixRange() {
        var baseParams = LlamaContextParams()
        baseParams.swa_full = uint8(0)
        let configured = LlamaCppBackend.BuildContextParams(baseParams, 4096U, 512U, nint(123), nint(456))
        Assert.Equal(4096U, configured.n_ctx)
        Assert.Equal(512U, configured.n_batch)
        Assert.Equal(512U, configured.n_ubatch)
        Assert.Equal(1U, configured.n_seq_max)
        Assert.Equal(uint8(1), configured.no_perf)
        Assert.Equal(uint8(1), configured.swa_full)
        Assert.Equal(nint(123), configured.abort_callback)
        Assert.Equal(nint(456), configured.abort_callback_data)

        // Contiguous [0 .. expectedLen - 1] is accepted; SWA-evicted ranges (posMin > 0) or mismatched tails are rejected.
        Assert.True(PrefixTokenTracker.IsContiguousPrefixResident(0, -1, -1))
        Assert.True(PrefixTokenTracker.IsContiguousPrefixResident(100, 0, 99))
        Assert.False(PrefixTokenTracker.IsContiguousPrefixResident(100, 12, 99))
        Assert.False(PrefixTokenTracker.IsContiguousPrefixResident(100, 0, 98))
        Assert.False(PrefixTokenTracker.IsContiguousPrefixResident(100, -1, -1))
    }

    @Fact
    public func ServerCliOptions_DistinguishesExplicitZeroPrefixCacheLimitsFromOmittedDefaults() {
        // Omitted flags keep negative sentinels and preserve backend defaults (8 entries / 256 MiB).
        let defaultOpts = ServerCliOptions.Parse([]string{"--backend", "llamacpp"})
        Assert.True(defaultOpts.EnablePrefixCache)
        Assert.Equal(-1, defaultOpts.PrefixCacheEntries)
        Assert.Equal(-1, defaultOpts.PrefixCacheMaxMb)
        let defaultCache = PrefixStateCache(maxEntries: 8, maxBytes: 256L * 1024L * 1024L)
        defaultOpts.ApplyPrefixCacheLimits(defaultCache)
        Assert.Equal(8, defaultCache.MaxEntries)
        Assert.Equal(256L * 1024L * 1024L, defaultCache.MaxBytes)
        Assert.True(defaultCache.IsEnabled)

        // Explicit 0 disables hybrid/recurrent snapshot retention while leaving EnablePrefixCache true.
        let zeroEntriesOpts = ServerCliOptions.Parse([]string{"--prefix-cache-entries", "0"})
        Assert.True(zeroEntriesOpts.EnablePrefixCache)
        Assert.Equal(0, zeroEntriesOpts.PrefixCacheEntries)
        Assert.Equal(-1, zeroEntriesOpts.PrefixCacheMaxMb)
        let zeroEntriesCache = PrefixStateCache(maxEntries: 8, maxBytes: 256L * 1024L * 1024L)
        zeroEntriesOpts.ApplyPrefixCacheLimits(zeroEntriesCache)
        Assert.Equal(0, zeroEntriesCache.MaxEntries)
        Assert.Equal(256L * 1024L * 1024L, zeroEntriesCache.MaxBytes)
        Assert.False(zeroEntriesCache.IsEnabled)

        let zeroMbOpts = ServerCliOptions.Parse([]string{"--prefix-cache-max-mb", "0"})
        Assert.True(zeroMbOpts.EnablePrefixCache)
        Assert.Equal(-1, zeroMbOpts.PrefixCacheEntries)
        Assert.Equal(0, zeroMbOpts.PrefixCacheMaxMb)
        let zeroMbCache = PrefixStateCache(maxEntries: 8, maxBytes: 256L * 1024L * 1024L)
        zeroMbOpts.ApplyPrefixCacheLimits(zeroMbCache)
        Assert.Equal(8, zeroMbCache.MaxEntries)
        Assert.Equal(0L, zeroMbCache.MaxBytes)
        Assert.False(zeroMbCache.IsEnabled)

        // Explicit positive limits override defaults.
        let customOpts = ServerCliOptions.Parse([]string{"--prefix-cache-entries", "16", "--prefix-cache-max-mb", "64"})
        let customCache = PrefixStateCache(maxEntries: 8, maxBytes: 256L * 1024L * 1024L)
        customOpts.ApplyPrefixCacheLimits(customCache)
        Assert.Equal(16, customCache.MaxEntries)
        Assert.Equal(64L * 1024L * 1024L, customCache.MaxBytes)
    }
}

internal class StubCachedTokensHttpHandler : HttpMessageHandler {
    private let responseJson string
    private let cachedTokensHeader string?

    public init(responseJson string, cachedTokensHeader string?) {
        this.responseJson = responseJson
        this.cachedTokensHeader = cachedTokensHeader
    }

    protected override func Send(request HttpRequestMessage, cancellationToken CancellationToken) HttpResponseMessage {
        return BuildResponse()
    }

    protected override func SendAsync(request HttpRequestMessage, cancellationToken CancellationToken) Task[
        HttpResponseMessage
    ] {
        return Task.FromResult[HttpResponseMessage](BuildResponse())
    }

    private func BuildResponse() HttpResponseMessage {
        let msg = HttpResponseMessage(HttpStatusCode.OK)
        msg.Content = StringContent(responseJson, Encoding.UTF8, "application/json")
        if let hdr = cachedTokensHeader {
            msg.Headers.TryAddWithoutValidation("x-systemone-cached-tokens", hdr)
        }
        return msg
    }
}

// Lightweight CI-only mock backend that simulates cross-request LCP prefix reuse over SharedPrefix characters.
internal class MockPrefixReuseBackend : ILogitBackend {
    private var lastPrefix string = ""
    public var LastPrefixLength int32 = 0

    public func Name() string -> "mock-prefix-reuse"

    public func ScoreBatch(batch PlannedPromptBatch, request DecisionRequest) BatchScoreResult {
        return ScoreBatch(batch, request, CancellationToken.None)
    }

    public func ScoreBatch(
        batch PlannedPromptBatch,
        request DecisionRequest,
        cancellationToken CancellationToken
    ) BatchScoreResult {
        cancellationToken.ThrowIfCancellationRequested()
        let prefix = batch.SharedPrefix
        let minLen = Math.Min(lastPrefix.Length, prefix.Length)
        var lcp = 0
        while lcp < minLen && lastPrefix[lcp] == prefix[lcp] {
            lcp = lcp + 1
        }
        lastPrefix = prefix
        LastPrefixLength = prefix.Length

        let branchCount = batch.Branches.Length
        let results = [branchCount]BranchLogitResult
        var totalIn = 0
        var totalCached = 0

        for i in 0 ... branchCount {
            let br = batch.Branches[i]
            let logits = [br.Labels.Length]float64
            for j in 0 ... br.Labels.Length {
                logits[j] = float64(br.Labels.Length - j)
            }
            let inTok = prefix.Length + br.QuestionSuffix.Length
            let cachedTok = if i == 0 {
                lcp
            } else {
                prefix.Length
            }
            totalIn = totalIn + inTok
            totalCached = totalCached + cachedTok

            let r = BranchLogitResult()
            r.QuestionId = br.QuestionId
            r.PermutationIndex = br.PermutationIndex
            r.LabelLogits = logits
            r.ObservedLabelMass = 0.99
            r.InputTokens = inTok
            r.CachedTokens = cachedTok
            results[i] = r
        }

        let res = BatchScoreResult()
        res.ModelVersion = "mock-prefix-reuse-1.0"
        res.BranchResults = results
        res.TotalInputTokens = totalIn
        res.TotalCachedTokens = totalCached
        return res
    }
}
