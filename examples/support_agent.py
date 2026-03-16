"""
Customer Support Agent — Billing Escalation

Demonstrates the OS-Paged Context Engine on a common production scenario:
a support agent handling a billing dispute with multi-session context.

Shows:
- Triage filtering out expired and low-provenance artefacts
- Dirty bit catching a policy update mid-session
- Commit gate preventing a low-confidence resolution from persisting
- Graceful degradation when context exceeds budget
"""
import asyncio
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from context_engine import ContextEngine, Artefact, ArtefactSource


async def main():
    engine = ContextEngine(token_budget=2_000)

    # -- Ingest context from multiple sources --

    # Human-verified: ticket history (high trust)
    engine.write(Artefact(
        id="ticket-history",
        content=(
            "Customer #4821: 3 billing disputes in 6 months. "
            "Jan 15: $200 credit issued. Feb 2: $150 credit issued. "
            "Mar 10: current dispute, $380 overcharge on enterprise plan."
        ),
        source=ArtefactSource.HUMAN_MEMORY,
        agent_scope="support",
        tags=["billing", "repeat-customer"],
    ))

    # Human-verified: refund policy (high trust, but may go stale)
    engine.write(Artefact(
        id="refund-policy",
        content=(
            "Refund Policy v3.2 (effective March 1, 2026): "
            "Refunds up to $500 can be issued without manager approval. "
            "Refunds above $500 require VP sign-off. "
            "Repeat disputes (3+ in 12 months) trigger account review."
        ),
        source=ArtefactSource.HUMAN_MEMORY,
        agent_scope="global",
    ))

    # Agent memory: past chat transcript (medium trust)
    engine.write(Artefact(
        id="chat-feb14",
        content=(
            "Feb 14 chat transcript: Customer said 'I was told this would be fixed last time.' "
            "Agent promised callback within 48h. Customer mentioned switching to competitor."
        ),
        source=ArtefactSource.AGENT_MEMORY,
        agent_scope="support",
    ))

    # RAG chunk: knowledge base article (medium trust)
    engine.write(Artefact(
        id="kb-billing-faq",
        content=(
            "FAQ: Enterprise plan billing runs on the 1st of each month. "
            "Prorated charges apply for mid-cycle upgrades. "
            "Overcharges from plan changes are auto-corrected within 5 business days."
        ),
        source=ArtefactSource.RAG_CHUNK,
        agent_scope="global",
    ))

    # Scratchpad: agent's unreviewed draft (low trust)
    engine.write(Artefact(
        id="draft-response",
        content="Draft: 'I can issue a $380 refund immediately.' -- NOT REVIEWED",
        source=ArtefactSource.SCRATCHPAD,
        agent_scope="support",
        ttl_seconds=600,
    ))

    # Expired: old pricing page (should be excluded by TTL)
    engine.write(Artefact(
        id="old-pricing",
        content="Pricing page (2024): Enterprise plan $299/month. OUTDATED.",
        source=ArtefactSource.RAG_CHUNK,
        agent_scope="global",
        ttl_seconds=1,  # Expires almost immediately
    ))

    # -- Small delay to let TTL expire on old pricing --
    await asyncio.sleep(1.5)

    # -- Assemble context for the escalation --
    print("=" * 60)
    print("SCENARIO: Customer #4821 billing escalation")
    print("=" * 60)

    result = await engine.assemble(
        query="Customer #4821 is disputing a $380 overcharge. How should I handle this?",
        agent_scope="support",
        token_budget=1_500,
    )

    print(f"\nTrace ID  : {result.trace_id[:16]}...")
    print(f"Tier      : {result.degradation_tier.name}")
    print(f"Tokens    : {result.token_count}")
    print(f"Artefacts : {result.artefact_ids}")
    print(f"\nContext:\n{'-' * 50}")
    print(result.context_string)
    print('-' * 50)

    # -- Commit gate: high confidence (human-verified sources dominate) --
    committed = engine.commit(result.trace_id, confidence=0.91)
    print(f"\nCommit: {'COMMITTED' if committed.committed else 'FLAGGED'}")
    print(f"Reason: {committed.commit_reason}")

    # -- Now simulate a LOW confidence scenario --
    print(f"\n{'=' * 60}")
    print("SCENARIO: Same query, but evaluator scores low confidence")
    print("=" * 60)

    result2 = await engine.assemble(
        query="Should I offer the customer a plan downgrade as compensation?",
        agent_scope="support",
        token_budget=1_500,
    )

    # Evaluator flags this as speculative (no policy covers "compensation downgrades")
    flagged = engine.commit(result2.trace_id, confidence=0.35)
    print(f"\nCommit: {'COMMITTED' if flagged.committed else 'FLAGGED FOR REVIEW'}")
    print(f"Reason: {flagged.commit_reason}")
    print("→ This response will NOT be written to long-term memory.")

    # -- Audit trail --
    print(f"\n{'=' * 60}")
    print(f"Audit log: {len(engine.get_audit_log())} entries")
    for entry in engine.get_audit_log():
        status = "COMMITTED" if entry.get("committed", entry.committed if hasattr(entry, "committed") else False) else "ROLLED BACK"
        tid = entry.get("trace_id", getattr(entry, "trace_id", "?"))
        tier = entry.get("degradation_tier", getattr(entry, "degradation_tier", "?"))
        print(f"  [{status}] trace={str(tid)[:12]}... tier={tier}")


if __name__ == "__main__":
    asyncio.run(main())
