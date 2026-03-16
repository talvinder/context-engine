# OS-Paged Context Engine

Context lifecycle management for LLM agents. A four-stage pipeline that borrows techniques from OS memory management, ER triage, CPU architecture, and broadcast engineering.

**Full writeup:** [The OS-Paged Context Engine](https://talvinder.com/frameworks/os-paged-context-engine/)

## The Problem

RAG solves retrieval. It doesn't solve lifecycle. Every production agent system hits the same failures: stale artefacts served silently, no audit trail, token budgets blown, multi-agent context bleeding across scopes.

## The Four Stages

| Stage | Borrowed From | What It Fixes |
|---|---|---|
| **Triage Scoring** | ER START Protocol (1983) | Embedding 1000 artefacts per call. Filters 60-80% on cheap signals before semantic scoring. |
| **Paged Context Store** | OS Virtual Memory (1962) | Stale context served silently. LRU eviction + dirty bit re-fetches changed sources. |
| **Speculative Assembly** | CPU Reorder Buffer (1995) | Hallucinations compounding across sessions. Commit gate with rollback. |
| **Graceful Degradation** | Radio Programme Stack (1930s) | Token overflow crashing or truncating. Four-tier fallback, never silent failure. |

## Quick Start

```bash
curl -O https://raw.githubusercontent.com/talvinder/context-engine/main/context_engine.py
python3 context_engine.py
```

## Usage

```python
from context_engine import ContextEngine, Artefact, ArtefactSource

engine = ContextEngine(token_budget=40_000)

# Write context from any source
engine.write(Artefact(
    id="policy-001",
    content="Refund policy v3.2: max $500 without manager approval.",
    source=ArtefactSource.HUMAN_MEMORY,
    agent_scope="support_agent",
))

# Assemble for a query (triage → page → assemble → fallback)
result = await engine.assemble(
    query="Customer is requesting a refund for a billing error.",
    agent_scope="support_agent",
    token_budget=30_000,
)

# Pass result.context_string to your LLM
response = llm.call(result.context_string + user_query)

# Commit or rollback based on evaluator confidence
engine.commit(result.trace_id, confidence=0.88)
```

## When to Use This

- Your agent persists context **across sessions** (not single-turn)
- Your agent **writes back** to its own memory (creates compounding risk)
- You need an **audit trail** for compliance or debugging
- You have **>100 artefacts** per query and latency matters
- You run **multiple agents** that must not see each other's context

## When NOT to Use This

- **Single-session chatbots**: no lifecycle to manage, RAG is sufficient
- **Prototypes with <50 artefacts**: triage/LRU overhead exceeds benefit
- **Read-only RAG** over a fixed corpus: no write-back means no compounding hallucination risk
- **Simple Q&A**: if the agent doesn't maintain state, you don't need state management

## API Reference

| Method | What It Does |
|---|---|
| `ContextEngine(token_budget, semantic_fn?, confidence_threshold?)` | Initialise with budget and optional embedding function |
| `engine.write(artefact)` | Add an artefact to the store |
| `engine.assemble(query, scope, budget?)` | Run the full 4-stage pipeline, return `ContextManifest` |
| `engine.commit(trace_id, confidence)` | Commit (confidence >= threshold) or rollback |
| `engine.get_audit_log()` | List all manifests for this session |

`ContextManifest` fields: `trace_id`, `context_string`, `artefact_ids`, `token_count`, `degradation_tier`, `committed`, `commit_reason`

## Examples

- [`examples/support_agent.py`](examples/support_agent.py) — Customer support billing escalation. Shows triage, dirty bit, commit gate, scope isolation.
- [`examples/code_review_agent.py`](examples/code_review_agent.py) — PR review with style guide context. Shows scope isolation across repos.
- [`examples/multi_agent_pipeline.py`](examples/multi_agent_pipeline.py) — Research + writer agents with separate scopes. Shows context bleeding prevention.

## Docs

- [**ARCHITECTURE.md**](ARCHITECTURE.md) — CS pattern mapping, Big O analysis, Context Density Metric, confidence calibration guidance, pre-computed summaries
- [**LIMITATIONS.md**](LIMITATIONS.md) — What's demo vs production-ready (confidence evaluator, summarization, token counting, storage)

## Zero Dependencies

Standard library only. Drop `context_engine.py` into any project. Works with any LLM API.

## License

MIT

---

Built by [Talvinder](https://talvinder.com) · [Full writeup](https://talvinder.com/frameworks/os-paged-context-engine/) · [Companion: Context Governance at Scale](https://talvinder.com/frameworks/context-governance-at-scale/)
