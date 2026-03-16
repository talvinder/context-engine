# OS-Paged Context Engine

A composable context assembly pipeline for LLM agents, built from four techniques borrowed from 60 years of constrained computing.

**Read the full writeup:** [The OS-Paged Context Engine](https://talvinder.com/frameworks/os-paged-context-engine/)

---

## The Problem

Every production agent system has the same failure mode: context rot. Stale artefacts silently served to the model. No audit trail. Token budgets blown with no graceful recovery. Multi-agent context bleeding across scopes.

RAG solves retrieval. It doesn't solve lifecycle.

## The Solution

Four stages, each borrowing one technique from a domain that solved the same class of problem decades ago:

| Stage | Borrowed From | What It Fixes |
|---|---|---|
| **Triage Scoring** | ER START Protocol (1983) | Embedding 1000 artefacts per call — filter 60-80% before semantic scoring |
| **Paged Context Store** | OS Virtual Memory + LRU + Dirty Bit (1962) | Stale context served silently — evict by recency, re-fetch on source change |
| **Speculative Assembly** | CPU Reorder Buffer, Intel P6 (1995) | Hallucinations compounding across sessions — commit gate with rollback |
| **Graceful Degradation** | Radio Programme Stack (1930s) | Token budget overflow crashing or silently truncating — 4-tier fallback |

## Usage

```python
from context_engine import ContextEngine, Artefact, ArtefactSource

engine = ContextEngine(token_budget=100_000)

# Write artefacts (at any point in your app)
engine.write(Artefact(
    id="meeting-001",
    content="Q3 review: deal closed at 18L ARR. FMCG vertical now at 3 accounts.",
    source=ArtefactSource.HUMAN_MEMORY,
    agent_scope="sales_agent",
))

# Assemble context for a query
result = await engine.assemble(
    query="What should I know before the Diageo call?",
    agent_scope="sales_agent",
    token_budget=40_000,
)

# Pass to your LLM
response = llm.complete(
    system=system_prompt,
    context=result.context_string,
    user_message=user_query,
)

# Commit or rollback based on response quality
engine.commit(result.trace_id, confidence=0.85)
```

## What You Get

- **Zero dependencies** — stdlib only. Drop `context_engine.py` into any project.
- **Works with any LLM API** — no framework lock-in.
- **Immutable audit manifests** — every call produces a trace ID, artefact list, token count, degradation tier, and commit status. You can reconstruct exactly what the model saw.
- **Pluggable semantic scoring** — pass your own `semantic_fn(query, content) -> float` or use the neutral 0.5 fallback.

## Quick Start

```bash
# No install needed — just copy the file
curl -O https://raw.githubusercontent.com/talvinder/context-engine/main/context_engine.py

# Run the demo
python context_engine.py
```

## Files

- `context_engine.py` — the full library (~750 lines, zero deps)

## License

MIT

---

Built by [Talvinder](https://talvinder.com) · [Full writeup](https://talvinder.com/frameworks/os-paged-context-engine/)
