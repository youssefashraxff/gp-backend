"""Placeholders for the research agents that are not built yet (CLAUDE.md: stubs stay here
until the real agent replaces them).

Gap analysis (spec 6.3) is being built elsewhere. Until then the research graph runs this,
so the flow goes from start to end. It returns the right shape and makes up nothing.
"""

from typing import Any

from app.shared.schemas_generated.research_output_schema import AgentOutput


async def gap_analysis(state: dict[str, Any]) -> dict[str, Any]:
    """Replace with the real agent: it reads `site_analysis`, `market`, `segments` and
    `competitors` from the state, and returns only `gaps`."""
    output = AgentOutput(summary="Gap analysis is not built yet.", facts=[])
    return {"gaps": output.model_dump(mode="json")}
