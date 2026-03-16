"""
context_engine.py
─────────────────
A drop-in context assembly library for LLM agents.
Implements four techniques borrowed from 60 years of constrained computing:

  Stage 1 · Triage Scoring     ← ER START Protocol
  Stage 2 · Paged Store        ← OS Virtual Memory + LRU + Dirty Bit
  Stage 3 · Speculative Build  ← CPU Reorder Buffer
  Stage 4 · Fallback Stack     ← Radio Programme Stack

No framework lock-in. Works with any LLM API.
Drop this file into your project and import ContextEngine.

Usage:
    from context_engine import ContextEngine, Artefact, ArtefactSource

    engine = ContextEngine(token_budget=100_000)
    engine.write(Artefact(id="a1", content="...", source=ArtefactSource.HUMAN_MEMORY))
    result = await engine.assemble(query="What is the refund policy?")
    # result.context_string → pass directly to LLM
    # result.manifest       → audit trail
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Callable, Optional


# ──────────────────────────────────────────────────────────────────────────────
# ENUMS & CONSTANTS
# ──────────────────────────────────────────────────────────────────────────────

class ArtefactSource(Enum):
    """
    Provenance levels — higher value = higher trust.
    Maps to the P (Provenance) signal in triage scoring.
    """
    SCRATCHPAD     = 1   # agent-generated, temporary
    RAG_CHUNK      = 2   # retrieved from vector store
    TOOL_OUTPUT    = 3   # live tool/API result
    AGENT_MEMORY   = 4   # agent-generated, persisted
    HUMAN_MEMORY   = 5   # human-verified or human-authored


class DegradationTier(Enum):
    FULL        = 1   # all context loaded — happy path
    SUMMARISED  = 2   # episodic memory summarised, RAG truncated
    CORE_ONLY   = 3   # human-verified facts + system instructions only
    MINIMAL     = 4   # system prompt only — human review flagged


# Default TTLs by source type (seconds)
DEFAULT_TTL: dict[ArtefactSource, int] = {
    ArtefactSource.SCRATCHPAD:   300,       # 5 minutes
    ArtefactSource.TOOL_OUTPUT:  600,       # 10 minutes
    ArtefactSource.RAG_CHUNK:    3600,      # 1 hour
    ArtefactSource.AGENT_MEMORY: 86400,     # 24 hours
    ArtefactSource.HUMAN_MEMORY: 604800,    # 7 days
}

# Provenance weights for triage scoring (must sum to 1.0 with R + S)
TRIAGE_WEIGHTS = {
    "recency":    0.35,
    "provenance": 0.35,
    "semantic":   0.30,
}


# ──────────────────────────────────────────────────────────────────────────────
# ARTEFACT
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class Artefact:
    """
    A single unit of context. Everything in the store is an Artefact.
    Carries full provenance so the audit trail can reconstruct any decision.
    """
    id: str
    content: str
    source: ArtefactSource

    # Provenance metadata
    written_at: datetime      = field(default_factory=datetime.now)
    agent_scope: str          = "global"       # isolation namespace
    ttl_seconds: int          = 0              # 0 = use source default
    tags: list[str]           = field(default_factory=list)

    # Paging state (managed by PagedStore — do not set manually)
    _source_hash: str         = field(default="", repr=False)
    _last_accessed: datetime  = field(default=None, repr=False)
    _dirty: bool              = field(default=False, repr=False)
    _token_count: int         = field(default=0, repr=False)

    def __post_init__(self):
        if self.ttl_seconds == 0:
            self.ttl_seconds = DEFAULT_TTL[self.source]
        if not self._source_hash:
            self._source_hash = _hash(self.content)
        if not self._token_count:
            self._token_count = _estimate_tokens(self.content)

    @property
    def is_expired(self) -> bool:
        age = (datetime.now() - self.written_at).total_seconds()
        return age > self.ttl_seconds

    @property
    def is_dirty(self) -> bool:
        return self._dirty

    @property
    def age_seconds(self) -> float:
        return (datetime.now() - self.written_at).total_seconds()

    @property
    def token_count(self) -> int:
        return self._token_count


# ──────────────────────────────────────────────────────────────────────────────
# STAGE 1 · TRIAGE SCORER
# Borrowed from: ER START Triage Protocol (1983)
# ──────────────────────────────────────────────────────────────────────────────

class TriageScorer:
    """
    Fast 3-signal scorer. Eliminates 60-80% of candidates before
    any embedding computation happens.

    R (Recency)    — timestamp diff, O(1)
    P (Provenance) — enum rank, O(1)
    S (Semantic)   — embedding cosine, computed only for top R+P scorers
    """

    def __init__(
        self,
        semantic_fn: Optional[Callable[[str, str], float]] = None,
        top_k_for_semantic: int = 20,
        recency_half_life_hours: float = 24.0,
    ):
        """
        semantic_fn: optional callable(query, content) -> float in [0,1]
                     If None, semantic score defaults to 0.5 for all.
        """
        self._semantic_fn = semantic_fn
        self._top_k_for_semantic = top_k_for_semantic
        self._recency_half_life = recency_half_life_hours * 3600

    def score(
        self,
        candidates: list[Artefact],
        query: str,
        top_k: int = 30,
    ) -> list[tuple[Artefact, float]]:
        """
        Returns top_k artefacts sorted by composite triage score, descending.
        Expired artefacts are tagged BLACK (score=0) and excluded.
        """
        results: list[tuple[Artefact, float]] = []

        # Pass 1 — cheap R+P scoring, filter expired (no embedding needed)
        rp_scored: list[tuple[Artefact, float]] = []
        for art in candidates:
            if art.is_expired:
                continue  # BLACK tag — do not load

            r = self._recency_score(art)
            p = self._provenance_score(art)

            # Fast pre-score without semantic (S defaults to 0.5)
            fast_score = (
                TRIAGE_WEIGHTS["recency"]    * r +
                TRIAGE_WEIGHTS["provenance"] * p +
                TRIAGE_WEIGHTS["semantic"]   * 0.5
            )
            rp_scored.append((art, fast_score, r, p))

        # Sort by fast score, take top candidates for semantic pass
        rp_scored.sort(key=lambda x: x[1], reverse=True)
        semantic_candidates = rp_scored[:self._top_k_for_semantic]

        # Pass 2 — semantic scoring on reduced candidate set only
        for art, _, r, p in semantic_candidates:
            s = self._semantic_score(query, art.content)
            final_score = (
                TRIAGE_WEIGHTS["recency"]    * r +
                TRIAGE_WEIGHTS["provenance"] * p +
                TRIAGE_WEIGHTS["semantic"]   * s
            )
            results.append((art, final_score))

        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

    def _recency_score(self, art: Artefact) -> float:
        # Exponential decay — score halves every recency_half_life
        decay = 0.5 ** (art.age_seconds / self._recency_half_life)
        return min(1.0, max(0.0, decay))

    def _provenance_score(self, art: Artefact) -> float:
        # Normalise enum rank to [0,1]
        return (art.source.value - 1) / (len(ArtefactSource) - 1)

    def _semantic_score(self, query: str, content: str) -> float:
        if self._semantic_fn is None:
            return 0.5  # neutral fallback when no embedder provided
        try:
            return float(self._semantic_fn(query, content))
        except Exception:
            return 0.5


# ──────────────────────────────────────────────────────────────────────────────
# STAGE 2 · PAGED STORE
# Borrowed from: OS Virtual Memory + LRU Eviction + Dirty Bit (1962)
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class EvictionEvent:
    artefact_id: str
    evicted_at: datetime
    reason: str          # "lru" | "expired" | "budget"
    was_dirty: bool


class PagedStore:
    """
    The context window is RAM. Long-term storage is disk.
    This class manages the boundary.

    Key behaviours:
    - LRU eviction when token budget is full
    - Dirty bit: marks artefacts whose source has changed since load
    - TTL enforcement: expired artefacts are never loaded
    - Agent scope isolation: artefacts are namespaced by agent_scope
    """

    def __init__(self, token_budget: int = 100_000):
        self.token_budget = token_budget
        self._used_tokens = 0
        self._lru: OrderedDict[str, Artefact] = OrderedDict()
        self._eviction_log: list[EvictionEvent] = []

        # Long-term store — in production, replace with SQLite/vector DB
        self._long_term: dict[str, Artefact] = {}

    # ── Public API ────────────────────────────────────────────────────────────

    def write(self, artefact: Artefact) -> None:
        """Write an artefact to long-term store. Does not load into window."""
        self._long_term[artefact.id] = artefact

    def load_page(
        self,
        scored: list[tuple[Artefact, float]],
    ) -> list[Artefact]:
        """
        Load the highest-scoring artefacts into the active window,
        evicting LRU items as needed. Returns loaded artefacts.
        """
        loaded = []
        for art, score in scored:
            if art.is_expired:
                self._log_eviction(art, "expired", was_dirty=art.is_dirty)
                continue

            # Check dirty bit — re-fetch if source changed
            if art.is_dirty:
                art = self._refresh(art)
                if art is None:
                    continue  # refresh failed, skip

            # Evict LRU pages until space exists
            while (self._used_tokens + art.token_count > self.token_budget
                   and self._lru):
                self._evict_lru()

            if self._used_tokens + art.token_count <= self.token_budget:
                self._load(art)
                loaded.append(art)

        return loaded

    def get_candidates(self, scope: str = "global") -> list[Artefact]:
        """Return all artefacts for a given agent scope from long-term store."""
        return [
            a for a in self._long_term.values()
            if a.agent_scope in (scope, "global")
        ]

    def access(self, artefact_id: str) -> Optional[Artefact]:
        """Access an artefact, promoting it to MRU position."""
        if artefact_id not in self._lru:
            return None
        art = self._lru[artefact_id]
        self._lru.move_to_end(artefact_id)
        art._last_accessed = datetime.now()
        # Dirty check — compare current content hash
        current_hash = _hash(self._long_term.get(artefact_id, art).content)
        if current_hash != art._source_hash:
            art._dirty = True
        return art

    @property
    def window_contents(self) -> list[Artefact]:
        return list(self._lru.values())

    @property
    def used_tokens(self) -> int:
        return self._used_tokens

    @property
    def eviction_log(self) -> list[EvictionEvent]:
        return list(self._eviction_log)

    # ── Internal ──────────────────────────────────────────────────────────────

    def _load(self, art: Artefact) -> None:
        art._last_accessed = datetime.now()
        self._lru[art.id] = art
        self._lru.move_to_end(art.id)
        self._used_tokens += art.token_count

    def _evict_lru(self) -> None:
        if not self._lru:
            return
        lru_id, lru_art = self._lru.popitem(last=False)
        self._used_tokens -= lru_art.token_count
        self._log_eviction(lru_art, "lru", was_dirty=lru_art.is_dirty)

    def _refresh(self, art: Artefact) -> Optional[Artefact]:
        """Re-fetch artefact from long-term store. Returns updated version."""
        refreshed = self._long_term.get(art.id)
        if refreshed:
            refreshed._dirty = False
            refreshed._source_hash = _hash(refreshed.content)
        return refreshed

    def _log_eviction(self, art: Artefact, reason: str, was_dirty: bool) -> None:
        self._eviction_log.append(EvictionEvent(
            artefact_id=art.id,
            evicted_at=datetime.now(),
            reason=reason,
            was_dirty=was_dirty,
        ))


# ──────────────────────────────────────────────────────────────────────────────
# STAGE 3 · SPECULATIVE ASSEMBLER
# Borrowed from: CPU Reorder Buffer + Speculative Execution (Intel P6, 1995)
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class ContextManifest:
    """
    Immutable record of exactly what was in the context window at inference time.
    This is the audit trail artefact — never mutate after creation.
    """
    trace_id: str
    assembled_at: datetime
    artefact_ids: list[str]
    token_count: int
    degradation_tier: DegradationTier
    context_string: str
    speculative: bool = True          # True until Evaluator commits
    committed: bool = False
    flagged_for_review: bool = False
    commit_reason: str = ""


class SpeculativeAssembler:
    """
    Assembles context optimistically, then validates async.

    Like the CPU reorder buffer:
    - Load speculatively from triage winners
    - Start inference immediately
    - Evaluator validates output in parallel
    - Commit if valid, rollback (flag) if not
    """

    def __init__(self, confidence_threshold: float = 0.7):
        self._threshold = confidence_threshold
        self._pending: dict[str, ContextManifest] = {}

    def assemble(
        self,
        loaded_artefacts: list[Artefact],
        token_budget: int,
        tier: DegradationTier = DegradationTier.FULL,
    ) -> ContextManifest:
        """
        Build a speculative context manifest from loaded artefacts.
        """
        # Sort by provenance (highest trust first)
        sorted_arts = sorted(
            loaded_artefacts,
            key=lambda a: a.source.value,
            reverse=True
        )

        chunks = []
        total_tokens = 0
        included_ids = []

        for art in sorted_arts:
            content = self._apply_tier_compression(art, tier)
            tokens = _estimate_tokens(content)
            if total_tokens + tokens > token_budget:
                continue
            chunks.append(f"[{art.source.name} | {art.id[:8]}]\n{content}")
            included_ids.append(art.id)
            total_tokens += tokens

        manifest = ContextManifest(
            trace_id=str(uuid.uuid4()),
            assembled_at=datetime.now(),
            artefact_ids=included_ids,
            token_count=total_tokens,
            degradation_tier=tier,
            context_string="\n\n---\n\n".join(chunks),
            speculative=True,
            committed=False,
        )

        self._pending[manifest.trace_id] = manifest
        return manifest

    def commit(self, trace_id: str, confidence: float) -> ContextManifest:
        """
        Called by Evaluator after output validation.
        Commits if confidence >= threshold, flags for human review otherwise.
        """
        manifest = self._pending.get(trace_id)
        if not manifest:
            raise KeyError(f"No pending manifest with trace_id={trace_id}")

        if confidence >= self._threshold:
            manifest.committed = True
            manifest.speculative = False
            manifest.commit_reason = f"confidence={confidence:.2f} >= threshold={self._threshold}"
        else:
            manifest.flagged_for_review = True
            manifest.commit_reason = (
                f"ROLLBACK: confidence={confidence:.2f} < threshold={self._threshold}"
            )

        del self._pending[trace_id]
        return manifest

    def _apply_tier_compression(self, art: Artefact, tier: DegradationTier) -> str:
        """
        Apply compression based on degradation tier.
        Tier 1 = full content. Tier 2+ = progressively compressed.
        """
        content = art.content

        if tier == DegradationTier.FULL:
            return content

        if tier == DegradationTier.SUMMARISED:
            # For episodic memories, truncate to first 500 chars (summary proxy)
            # In production, replace with actual summarisation call
            if art.source in (ArtefactSource.AGENT_MEMORY, ArtefactSource.RAG_CHUNK):
                return content[:500] + ("…[summarised]" if len(content) > 500 else "")
            return content

        if tier == DegradationTier.CORE_ONLY:
            # Only load human-verified artefacts
            if art.source != ArtefactSource.HUMAN_MEMORY:
                return ""  # excluded
            return content

        # MINIMAL: nothing loaded (handled at pipeline level)
        return ""


# ──────────────────────────────────────────────────────────────────────────────
# STAGE 4 · FALLBACK STACK
# Borrowed from: Radio Programme Stack / Dead Air Prevention (1930s)
# ──────────────────────────────────────────────────────────────────────────────

class FallbackStack:
    """
    Graceful degradation when context exceeds token budget.
    
    Like a radio programme stack: you never go silent.
    Degrade through tiers until you fit within budget.
    Always emit a human-review flag when reaching Tier 3+.
    """

    # Budget thresholds for tier transitions
    TIER_THRESHOLDS = {
        DegradationTier.FULL:       0.80,   # < 80% of budget → full
        DegradationTier.SUMMARISED: 0.95,   # 80-95% → summarise
        DegradationTier.CORE_ONLY:  1.10,   # 95-110% → core only
        DegradationTier.MINIMAL:    float('inf'),  # anything above → minimal
    }

    def __init__(self, assembler: SpeculativeAssembler):
        self._assembler = assembler
        self._degradation_log: list[dict] = []

    def degrade(
        self,
        loaded_artefacts: list[Artefact],
        budget: int,
        initial_token_count: int,
    ) -> ContextManifest:
        """
        Try each degradation tier until we fit within budget.
        Log every degradation event.
        """
        ratio = initial_token_count / budget if budget > 0 else float('inf')

        for tier, threshold in self.TIER_THRESHOLDS.items():
            if ratio <= threshold:
                manifest = self._assembler.assemble(
                    loaded_artefacts,
                    token_budget=budget,
                    tier=tier,
                )
                self._log_degradation(tier, ratio, budget, manifest.trace_id)

                # Flag human review for Tier 3+
                if tier.value >= DegradationTier.CORE_ONLY.value:
                    manifest.flagged_for_review = True

                return manifest

        # Should never reach here given MINIMAL threshold = inf
        # but defensive fallback
        manifest = self._assembler.assemble([], token_budget=budget,
                                            tier=DegradationTier.MINIMAL)
        manifest.flagged_for_review = True
        return manifest

    def _log_degradation(
        self, tier: DegradationTier, ratio: float,
        budget: int, trace_id: str
    ) -> None:
        self._degradation_log.append({
            "timestamp": datetime.now().isoformat(),
            "tier": tier.name,
            "token_ratio": round(ratio, 3),
            "budget": budget,
            "trace_id": trace_id,
        })

    @property
    def degradation_log(self) -> list[dict]:
        return list(self._degradation_log)


# ──────────────────────────────────────────────────────────────────────────────
# MAIN ENGINE — Composes all four stages
# ──────────────────────────────────────────────────────────────────────────────

class ContextEngine:
    """
    The full pipeline. Drop-in class for any LLM agent.

    Example:
        engine = ContextEngine(token_budget=100_000)

        # At write time (when you have new info):
        engine.write(Artefact(
            id="meeting-001",
            content="Q3 review: Himani closed Tata Consumer at ₹18L ARR",
            source=ArtefactSource.HUMAN_MEMORY,
            agent_scope="sales_agent",
        ))

        # At inference time:
        result = await engine.assemble(
            query="What are our biggest enterprise wins this quarter?",
            agent_scope="sales_agent",
            token_budget=40_000,
        )

        # Use result.context_string in your LLM prompt
        # Use result.trace_id to link to the audit log later
        response = llm.complete(system=system_prompt,
                                context=result.context_string,
                                user_message=user_query)

        # After response, validate and commit:
        engine.commit(result.trace_id, confidence=0.85)
    """

    def __init__(
        self,
        token_budget: int = 100_000,
        semantic_fn: Optional[Callable[[str, str], float]] = None,
        confidence_threshold: float = 0.7,
    ):
        self._store     = PagedStore(token_budget=token_budget)
        self._triage    = TriageScorer(semantic_fn=semantic_fn)
        self._assembler = SpeculativeAssembler(confidence_threshold)
        self._fallback  = FallbackStack(self._assembler)
        self._token_budget = token_budget
        self._audit_log: list[ContextManifest] = []

    def write(self, artefact: Artefact) -> None:
        """Write an artefact to the store. Call this whenever you have new context."""
        self._store.write(artefact)

    async def assemble(
        self,
        query: str,
        agent_scope: str = "global",
        token_budget: Optional[int] = None,
    ) -> ContextManifest:
        """
        Assemble context for a query. Returns a ContextManifest.
        Pass manifest.context_string to your LLM call.
        Store manifest.trace_id to link model output back to this context.
        """
        budget = token_budget or self._token_budget

        # Stage 1 — Triage
        candidates = self._store.get_candidates(scope=agent_scope)
        scored = self._triage.score(candidates, query=query)

        # Stage 2 — Paging
        loaded = self._store.load_page(scored)

        # Stage 3 — Speculative assembly
        estimated_tokens = sum(a.token_count for a in loaded)
        manifest = self._assembler.assemble(loaded, token_budget=budget)

        # Stage 4 — Fallback if over budget
        if manifest.token_count > budget:
            manifest = self._fallback.degrade(loaded, budget, estimated_tokens)

        self._audit_log.append(manifest)
        return manifest

    def commit(self, trace_id: str, confidence: float) -> ContextManifest:
        """
        Call after you receive a model response.
        confidence: your estimate of output reliability, 0.0–1.0
        """
        return self._assembler.commit(trace_id, confidence)

    def get_audit_log(self) -> list[dict]:
        """Return full audit log as serialisable dicts."""
        return [
            {
                "trace_id": m.trace_id,
                "assembled_at": m.assembled_at.isoformat(),
                "artefact_ids": m.artefact_ids,
                "token_count": m.token_count,
                "tier": m.degradation_tier.name,
                "committed": m.committed,
                "flagged": m.flagged_for_review,
                "commit_reason": m.commit_reason,
            }
            for m in self._audit_log
        ]

    @property
    def eviction_log(self) -> list[EvictionEvent]:
        return self._store.eviction_log

    @property
    def degradation_log(self) -> list[dict]:
        return self._fallback.degradation_log


# ──────────────────────────────────────────────────────────────────────────────
# UTILITIES
# ──────────────────────────────────────────────────────────────────────────────

def _hash(content: str) -> str:
    return hashlib.sha256(content.encode()).hexdigest()[:16]


def _estimate_tokens(text: str) -> int:
    """
    Fast token estimation without a tokeniser.
    Rule of thumb: ~4 chars per token for English text.
    Replace with tiktoken or your model's tokeniser for production accuracy.
    """
    return max(1, len(text) // 4)


# ──────────────────────────────────────────────────────────────────────────────
# QUICK DEMO
# ──────────────────────────────────────────────────────────────────────────────

async def _demo():
    print("── Context Engine Demo ──────────────────────────────")

    engine = ContextEngine(token_budget=5_000)

    # Write some artefacts
    engine.write(Artefact(
        id="ticket-001",
        content="Customer #4821: billing dispute, 3 prior tickets in 6 months. Last resolution was a $200 credit on Jan 15.",
        source=ArtefactSource.HUMAN_MEMORY,
        agent_scope="support_agent",
        tags=["billing", "escalation", "repeat"],
    ))
    engine.write(Artefact(
        id="policy-001",
        content="Refund policy v3.2 (updated March 1): max refund $500 without manager approval. Previous limit was $200.",
        source=ArtefactSource.HUMAN_MEMORY,
        agent_scope="global",
    ))
    engine.write(Artefact(
        id="chat-001",
        content="Chat transcript Feb 14: agent promised callback within 48h. Customer mentioned competitor pricing.",
        source=ArtefactSource.AGENT_MEMORY,
        agent_scope="support_agent",
    ))
    engine.write(Artefact(
        id="scratch-001",
        content="Draft response to customer — not reviewed yet",
        source=ArtefactSource.SCRATCHPAD,
        agent_scope="support_agent",
        ttl_seconds=300,
    ))

    # Assemble
    result = await engine.assemble(
        query="Customer #4821 is requesting a refund for a billing error. What context do I need?",
        agent_scope="support_agent",
        token_budget=3_000,
    )

    print(f"\nTrace ID   : {result.trace_id[:16]}…")
    print(f"Tier       : {result.degradation_tier.name}")
    print(f"Tokens     : {result.token_count}")
    print(f"Artefacts  : {result.artefact_ids}")
    print(f"\nContext assembled:\n{'─'*50}")
    print(result.context_string)
    print('─'*50)

    # Commit with confidence
    committed = engine.commit(result.trace_id, confidence=0.88)
    print(f"\nCommit status : {'✓ COMMITTED' if committed.committed else '⚠ FLAGGED'}")
    print(f"Reason        : {committed.commit_reason}")
    print(f"\nAudit log entries: {len(engine.get_audit_log())}")
    print(f"Eviction log   : {engine.eviction_log}")
    print(f"Degradation log: {engine.degradation_log}")
    print("\n── Done ─────────────────────────────────────────────")


if __name__ == "__main__":
    asyncio.run(_demo())
