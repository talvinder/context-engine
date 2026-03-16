# Architecture

The OS-Paged Context Engine applies four techniques from constrained computing to LLM context management. This document maps each technique to its formal computer science equivalent, provides complexity analysis, and documents known architectural decisions and trade-offs.

For the narrative explanation, see [the article](https://talvinder.com/frameworks/os-paged-context-engine/).

## CS Pattern Mapping

| Engine Stage | Borrowed From | Formal CS Pattern | Why It Works |
|---|---|---|---|
| Triage Scoring | ER START Protocol (1983) | Heuristic metadata filtering + staged evaluation | Standard in high-scale Information Retrieval: reduce vector space noise before compute-intensive K-NN searches. Two-pass filtering (cheap metadata → expensive embedding) is how production search engines work. |
| Paged Context Store | OS Virtual Memory (1962) | Write-through cache with LRU eviction + dirty-bit invalidation | Directly mirrors CPU L1/L2 cache management and CDN stale-while-revalidate. The dirty bit makes the context store *reactive* to external changes, not just a point-in-time snapshot. |
| Speculative Assembly | CPU Reorder Buffer (Intel P6, 1995) | Write-Ahead Logging / Optimistic Concurrency Control with rollback | Borrowed from distributed systems. Prevents "data corruption" (hallucination propagation) in the knowledge base by requiring validation before commit. Analogous to a database WAL that ensures atomicity. |
| Graceful Degradation | Radio Programme Stack (1930s) | Priority queuing with tiered service degradation | Core SRE principle: systems should shed load and reduce fidelity rather than failing catastrophically. The four tiers map to SLA levels in production systems. |

## Complexity Analysis

**Triage (Stage 1):**
- R+P pass: O(n) where n = total artefacts. Metadata comparison only (timestamp diff, enum rank). No embeddings.
- Top-K selection: O(n log k) using a min-heap, where k = survivors for semantic scoring (typically 20-50).
- Semantic pass: O(k) embedding computations. Since k << n (typically 2-5% of n), this is the key efficiency gain.
- **Total: O(n + k log k)** vs naive RAG at O(n) embedding computations.

**PagedStore (Stage 2):**
- LRU operations: O(1) amortised (OrderedDict `move_to_end`, `popitem`).
- Dirty bit check: O(1) hash comparison per access.
- Load page: O(k) for loading k artefacts, each with O(1) LRU promotion.

**Speculative Assembly (Stage 3):**
- Assembly: O(k) to concatenate context string and compute token count.
- Commit/rollback: O(1) threshold comparison.

**Fallback Stack (Stage 4):**
- Degradation: O(k) per tier (iterates loaded artefacts to filter/compress).
- Worst case: O(4k) if all four tiers are attempted.

**Overall pipeline: O(n + k log k) per assembly call**, dominated by the initial R+P scan. For n=1000 and k=20, this means ~1000 cheap comparisons + ~20 embedding computations, vs ~1000 embedding computations in naive RAG.

## Context Density Metric

A useful measure for monitoring context quality over time:

```
CDM = (tokens from committed artefacts) / (total token budget)
```

**Interpretation:**
- CDM < 0.3: Under-retrieval. The agent is operating with sparse context. Either the store has too few artefacts or triage thresholds are too aggressive.
- CDM 0.4-0.8: Healthy range. Sufficient context loaded without budget pressure.
- CDM > 0.85: Approaching degradation. The fallback stack may trigger. Consider increasing the token budget or tightening triage to load fewer, higher-quality artefacts.

Track CDM over time per agent scope to detect context drift (gradual accumulation of low-quality artefacts that inflate the store without improving output).

## Confidence Calibration

The commit gate (`engine.commit(trace_id, confidence)`) accepts a caller-supplied confidence score. It deliberately does **not** compute confidence internally.

**Why:** LLM self-evaluation (logprobs, self-reported confidence) is poorly calibrated. Models that hallucinate often do so confidently. Relying on the same system that generated the output to evaluate its own truthfulness creates a circular dependency.

**Recommended approaches for computing the confidence score:**

1. **External classifier**: A separate, smaller model (e.g., a cross-encoder trained on entailment) that checks whether the response is supported by the source artefacts.
2. **Rule-based scoring**: Deterministic checks — does the response cite artefacts that were in the manifest? Does it contradict any human-verified facts? Does it introduce claims not grounded in loaded context?
3. **Human-in-the-loop**: For high-stakes domains (healthcare, legal, financial), route low-confidence responses to human reviewers. The flagged manifests become a supervised fine-tuning dataset.
4. **Multi-signal ensemble**: Combine logprobs + source entailment + rule-based checks. No single signal is reliable; the combination is more calibrated.

Reference: Kadavath et al. (2022), "Language Models (Mostly) Know What They Know" — demonstrates that while LLMs have some calibration, it degrades significantly on out-of-distribution inputs and hallucinated content.

## Pre-computed Summaries

The Tier 2 degradation step ("Summarised") currently uses naive truncation (`content[:500]`). This is a known limitation.

**The architectural fix:** pre-compute summaries at write time, not at assembly time.

```python
# At ingestion:
artefact = Artefact(
    id="ticket-001",
    content=full_text,          # 2,000 tokens
    summary=summarize(full_text),  # 200 tokens, computed once
    source=ArtefactSource.HUMAN_MEMORY,
)
engine.write(artefact)

# At assembly (Tier 2):
# Swap full content for pre-computed summary. No latency spike.
```

**Why this matters:** synchronous summarization during the assembly phase (between the user's query and the model's response) adds 1-3 seconds of latency per artefact. At 10 artefacts, that's 10-30 seconds of TTFT (Time To First Token) degradation. Pre-computing at write time moves the cost to ingestion, where latency tolerance is higher.

When the dirty bit triggers a re-fetch, the summary should also be recomputed. This means the `mark_dirty → re-fetch` path should include a summary regeneration step.

## Token Counting

Default implementation uses `len(text) // 4` as a rough heuristic (approximately 4 characters per token for English text).

**For production:** pass a custom `token_fn` to `ContextEngine` or use [tiktoken](https://github.com/openai/tiktoken) for OpenAI models, or the appropriate tokeniser for your model family. The heuristic drifts for code-heavy content (~3 chars/token), multilingual text (~2-3 chars/token), and structured data (JSON, YAML).

## Long-Term Store

The current `PagedStore._long_term` is an in-memory Python dict. This is intentional for the reference implementation (zero dependencies, single file).

**For production, replace with:**
- SQLite (simplest persistent option, good for single-process agents)
- PostgreSQL (multi-agent, multi-tenant deployments)
- A vector database with metadata filtering (Qdrant, Weaviate, Pinecone) if you want semantic search integrated into the store layer

The interface to override: implement `get_candidates(scope)` and `get(artefact_id)` against your backend. The LRU cache, dirty bit logic, and eviction policies remain unchanged.
