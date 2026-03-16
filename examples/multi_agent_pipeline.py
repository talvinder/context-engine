"""
Multi-Agent Pipeline — Scope Isolation

Two agents (research + writer) share a single ContextEngine instance
but have separate scopes. Demonstrates:

- Context isolation: the writer cannot see the researcher's raw notes
- Deliberate sharing via 'global' scope for verified findings
- Commit gate preventing unverified research from leaking to the writer
"""
import asyncio
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from context_engine import ContextEngine, Artefact, ArtefactSource


async def main():
    engine = ContextEngine(token_budget=4_000)

    # -- Research agent writes its findings --
    print("=" * 60)
    print("PHASE 1: Research agent gathers context")
    print("=" * 60)

    # Verified finding (shared globally)
    engine.write(Artefact(
        id="research-verified-001",
        content=(
            "Verified: Global AI infrastructure spending reached $150B in 2025. "
            "Source: Gartner Q4 report. Confirmed by IDC forecast."
        ),
        source=ArtefactSource.HUMAN_MEMORY,
        agent_scope="global",  # Available to all agents
        tags=["verified", "market-data"],
    ))

    # Raw research notes (researcher's private scope)
    engine.write(Artefact(
        id="research-raw-001",
        content=(
            "Unverified: Someone on HN claimed AWS is losing market share to "
            "smaller providers. No source. Needs cross-referencing."
        ),
        source=ArtefactSource.SCRATCHPAD,
        agent_scope="researcher",  # Private to research agent
        ttl_seconds=3600,
    ))

    engine.write(Artefact(
        id="research-raw-002",
        content=(
            "Draft analysis: The shift to inference-time compute may invert the "
            "traditional cloud pricing model. SPECULATIVE — not yet validated."
        ),
        source=ArtefactSource.AGENT_MEMORY,
        agent_scope="researcher",
    ))

    # -- Research agent assembles its own context --
    research_result = await engine.assemble(
        query="What do we know about AI infrastructure market trends?",
        agent_scope="researcher",
        token_budget=3_000,
    )

    print(f"\nResearcher sees {len(research_result.artefact_ids)} artefacts:")
    for aid in research_result.artefact_ids:
        print(f"  - {aid}")

    # Commit the verified finding (high confidence)
    engine.commit(research_result.trace_id, confidence=0.92)
    print("→ Verified finding committed to long-term memory.")

    # -- Writer agent assembles context --
    print(f"\n{'=' * 60}")
    print("PHASE 2: Writer agent assembles context for an article")
    print("=" * 60)

    # Writer has its own context
    engine.write(Artefact(
        id="writer-brief",
        content="Article brief: Write 800 words on AI infrastructure trends. Cite only verified data.",
        source=ArtefactSource.HUMAN_MEMORY,
        agent_scope="writer",
    ))

    writer_result = await engine.assemble(
        query="Write about AI infrastructure spending trends with verified data.",
        agent_scope="writer",
        token_budget=3_000,
    )

    print(f"\nWriter sees {len(writer_result.artefact_ids)} artefacts:")
    for aid in writer_result.artefact_ids:
        print(f"  - {aid}")

    # Check: did the writer see the researcher's raw/unverified notes?
    leaked_raw = any("research-raw" in aid for aid in writer_result.artefact_ids)
    saw_verified = any("research-verified" in aid for aid in writer_result.artefact_ids)

    print(f"\nScope isolation check:")
    print(f"  Writer saw verified global finding: {'YES' if saw_verified else 'NO'}")
    print(f"  Writer saw raw research notes:      {'YES — LEAK!' if leaked_raw else 'NO — isolated correctly'}")

    # -- Demonstrate the governance gap --
    print(f"\n{'=' * 60}")
    print("THE GOVERNANCE GAP")
    print("=" * 60)
    print(
        "The researcher's raw notes are isolated by scope. But what if the writer\n"
        "NEEDS context from the researcher? Today, the only path is through the\n"
        "'global' scope — which requires the researcher to explicitly promote\n"
        "findings after verification.\n\n"
        "This is a feature, not a bug. Unverified context should never leak\n"
        "silently. But it means cross-agent collaboration requires deliberate\n"
        "context promotion, not automatic sharing."
    )

    # -- Audit trail shows both agents' activity --
    print(f"\n{'=' * 60}")
    print(f"Audit log: {len(engine.get_audit_log())} entries across both agents")
    for entry in engine.get_audit_log():
        status = "COMMITTED" if entry.get("committed", getattr(entry, "committed", False)) else "ROLLED BACK"
        tid = entry.get("trace_id", getattr(entry, "trace_id", "?"))
        aids = entry.get("artefact_ids", getattr(entry, "artefact_ids", []))
        print(f"  [{status}] trace={str(tid)[:12]}... artefacts={aids}")


if __name__ == "__main__":
    asyncio.run(main())
