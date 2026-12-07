import json

import pytest

from app.shared.tools.base import ToolResult
from app.phases.research.competitor.tools.places import (
    build_places_tool,
    allowed_google_types,
)
from app.phases.research.competitor.tools.config import (
    MIN_SEARCH_RADIUS_M,
    MAX_SEARCH_RADIUS_M,
)


class EmptyPlacesRun:
    log = []

    async def call(self, tool, **kwargs):
        return ToolResult(
            tool="places_nearby",
            source="Google Places",
            query=kwargs,
            retrieved_at="2026-12-07T00:00:00Z",
            status="empty",
            data=[],
        )


@pytest.mark.asyncio
async def test_empty_places_result_creates_escalation():
    tools, businesses, escalations = build_places_tool(
        site_lat=30.0,
        site_lng=31.0,
        max_radius_m=MAX_SEARCH_RADIUS_M,
        run=EmptyPlacesRun(),
    )

    response = await tools[0].ainvoke({
        "google_type": next(iter(allowed_google_types())),
        "lat": 30.0,
        "lng": 31.0,
        "radius_m": MIN_SEARCH_RADIUS_M,
    })

    result = json.loads(response)

    assert result["message"] == "No businesses were returned."
    assert businesses == {}

    assert len(escalations) == 1
    assert "does not prove" in escalations[0]["reason"]
    assert len(escalations[0]["choices"]) == 3

@pytest.mark.asyncio
async def test_unsupported_google_type_creates_escalation():
    tools, businesses, escalations = build_places_tool(
        site_lat=30.0,
        site_lng=31.0,
        max_radius_m=MAX_SEARCH_RADIUS_M,
        run=EmptyPlacesRun(),
    )

    response = await tools[0].ainvoke({
        "google_type": "unsupported_type",
        "lat": 30.0,
        "lng": 31.0,
        "radius_m": MIN_SEARCH_RADIUS_M,
    })

    result = json.loads(response)

    assert result["message"] == "Unsupported business type. Escalation recorded."
    assert businesses == {}
    assert len(escalations) == 1
    assert "not mapped" in escalations[0]["reason"]