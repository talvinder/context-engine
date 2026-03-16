"""
Code Review Agent — PR Context Assembly

Demonstrates scope isolation: the code review agent only sees
artefacts tagged with its repository scope, not other teams' context.

Shows:
- Provenance ranking (style guide > agent suggestion > scratchpad)
- Scope isolation preventing context bleeding between repos
- Commit gate on review suggestions (low-confidence suggestions don't persist)
"""
import asyncio
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from context_engine import ContextEngine, Artefact, ArtefactSource


async def main():
    engine = ContextEngine(token_budget=4_000)

    # -- Context for repo-alpha (the PR under review) --

    engine.write(Artefact(
        id="style-guide",
        content=(
            "Style Guide (repo-alpha): All public functions must have type hints. "
            "No bare except clauses. Max function length: 50 lines. "
            "Use dataclasses over plain dicts for structured data."
        ),
        source=ArtefactSource.HUMAN_MEMORY,
        agent_scope="repo-alpha",
        tags=["style", "standards"],
    ))

    engine.write(Artefact(
        id="pr-diff",
        content=(
            "PR #247 diff: Adds UserService class (82 lines). "
            "New function `get_user_by_email` has no type hints. "
            "Uses bare `except Exception` on line 34. "
            "Returns a plain dict instead of a dataclass."
        ),
        source=ArtefactSource.RAG_CHUNK,
        agent_scope="repo-alpha",
        tags=["pr-247"],
    ))

    engine.write(Artefact(
        id="ci-output",
        content="CI: 3 tests failing. test_user_lookup, test_user_create, test_user_delete.",
        source=ArtefactSource.TOOL_OUTPUT,
        agent_scope="repo-alpha",
    ))

    engine.write(Artefact(
        id="past-review",
        content=(
            "Previous review of UserService (PR #201): reviewer suggested splitting "
            "into UserReader and UserWriter. Author declined, citing YAGNI."
        ),
        source=ArtefactSource.AGENT_MEMORY,
        agent_scope="repo-alpha",
    ))

    # -- Context for repo-beta (a DIFFERENT repo — should NOT leak) --

    engine.write(Artefact(
        id="beta-secrets",
        content="repo-beta: database credentials are in .env.production. DO NOT EXPOSE.",
        source=ArtefactSource.HUMAN_MEMORY,
        agent_scope="repo-beta",
    ))

    engine.write(Artefact(
        id="beta-pr",
        content="repo-beta PR #89: refactoring payment gateway integration.",
        source=ArtefactSource.RAG_CHUNK,
        agent_scope="repo-beta",
    ))

    # -- Assemble for repo-alpha review --
    print("=" * 60)
    print("SCENARIO: Code review for repo-alpha PR #247")
    print("=" * 60)

    result = await engine.assemble(
        query="Review PR #247 in repo-alpha. Check style compliance and test failures.",
        agent_scope="repo-alpha",
        token_budget=3_000,
    )

    print(f"\nTrace ID  : {result.trace_id[:16]}...")
    print(f"Artefacts : {result.artefact_ids}")
    print(f"Tokens    : {result.token_count}")
    print(f"\nContext:\n{'-' * 50}")
    print(result.context_string)
    print('-' * 50)

    # Verify scope isolation
    leaked = any("repo-beta" in aid or "beta" in aid for aid in result.artefact_ids)
    print(f"\nScope isolation: {'FAILED — repo-beta leaked!' if leaked else 'PASSED — no cross-repo contamination'}")

    # Commit the review (high confidence — style violations are deterministic)
    committed = engine.commit(result.trace_id, confidence=0.95)
    print(f"Commit: {'COMMITTED' if committed.committed else 'FLAGGED'}")

    # -- Now a speculative suggestion (low confidence) --
    print(f"\n{'=' * 60}")
    print("SCENARIO: Agent suggests removing a null check (speculative)")
    print("=" * 60)

    engine.write(Artefact(
        id="suggestion-001",
        content="Agent suggestion: remove the null check on line 42. The type system should prevent nulls.",
        source=ArtefactSource.SCRATCHPAD,
        agent_scope="repo-alpha",
        ttl_seconds=600,
    ))

    result2 = await engine.assemble(
        query="Should I suggest removing the null check based on type safety?",
        agent_scope="repo-alpha",
        token_budget=3_000,
    )

    # Low confidence — this is speculative, not grounded in style guide
    flagged = engine.commit(result2.trace_id, confidence=0.38)
    print(f"\nCommit: {'COMMITTED' if flagged.committed else 'FLAGGED FOR REVIEW'}")
    print(f"Reason: {flagged.commit_reason}")
    print("→ Speculative suggestion will NOT persist as review precedent.")


if __name__ == "__main__":
    asyncio.run(main())
