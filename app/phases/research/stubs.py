"""Placeholders for the research agents that are not built yet (CLAUDE.md: stubs stay here
until the real agent replaces them).

The Supervisor (spec 6.6) is being built elsewhere. Until then the research graph runs this
placeholder, so the flow goes from start to end. It returns the right shape and makes up
nothing: no facts, no recommendations.
"""

from typing import Any

from app.shared.schemas_generated.research_output_schema import (
    Decision,
    SupervisorReview,
)


async def supervisor(state: dict[str, Any]) -> dict[str, Any]:
    """Replace with the real agent: it reads the whole state, may send agents back to rerun,
    and returns `supervisor_review` and `recommended_business_types`."""
    review = SupervisorReview(
        decision=Decision.finish,
        rounds=0,
        open_issues=["The Supervisor is not built yet: nothing was reviewed."],
    )
    return {
        "supervisor_review": review.model_dump(mode="json"),
        "recommended_business_types": [],
    }
