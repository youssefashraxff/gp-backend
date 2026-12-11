"""Placeholders for the research agents that are not built yet (CLAUDE.md: stubs stay here
until the real agent replaces them).

Gap analysis (spec 6.3) and the Supervisor (spec 6.6) are being built elsewhere. Until then
the research graph runs these, so the flow goes from start to end. They return the right
shape and make up nothing: no facts, no recommendations.
"""

from typing import Any

from app.shared.schemas_generated.research_output_schema import (
    AgentOutput,
    Decision,
    SupervisorReview,
)


async def gap_analysis(state: dict[str, Any]) -> dict[str, Any]:
    """Replace with the real agent: it reads `site_analysis`, `market`, `segments` and
    `competitors` from the state, and returns only `gaps`."""
    output = AgentOutput(summary="Gap analysis is not built yet.", facts=[])
    return {"gaps": output.model_dump(mode="json")}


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
