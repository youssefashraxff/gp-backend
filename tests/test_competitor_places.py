
import json

import pytest

from app.shared.tools.base import ToolRun, result
from app.phases.research.competitor.tools import places as places_module
from app.phases.research.competitor.tools.config import MIN_SEARCH_RADIUS_M
from app.phases.research.competitor.tools.places import (
    build_places_tool,
    allowed_google_types,
)


@pytest.mark.asyncio
async def test_empty_places_result_creates_escalation(monkeypatch):
    async def fake_places_nearby(**kwargs):
        return result(
            "places_nearby",
            "Google Places",
            kwargs,
            [],
        )

    monkeypatch.setattr(
        places_module,
        "places_nearby",
        fake_places_nearby,
    )

    tools, businesses, escalations, facts = build_places_tool(
        site_lat=30.0,
        site_lng=31.0,
        max_radius_m=6000,
        run=ToolRun(),
    )

    response = await tools[0].ainvoke({
        "google_type": next(iter(allowed_google_types())),
        "lat": 30.0,
        "lng": 31.0,
        "radius_m": MIN_SEARCH_RADIUS_M,
    })

    parsed = json.loads(response)

    assert parsed["message"] == (
        "No businesses were returned. This is not proof of absence."
    )
    assert businesses == {}
    assert facts == []
    assert len(escalations) == 1
    assert "does not prove" in escalations[0]["reason"]
    assert set(escalations[0]) == {"question", "reason", "choices"}


@pytest.mark.asyncio
async def test_unsupported_google_type_creates_escalation():
    tools, businesses, escalations, facts = build_places_tool(
        site_lat=30.0,
        site_lng=31.0,
        max_radius_m=6000,
        run=ToolRun(),
    )

    response = await tools[0].ainvoke({
        "google_type": "unsupported_type",
        "lat": 30.0,
        "lng": 31.0,
        "radius_m": MIN_SEARCH_RADIUS_M,
    })

    parsed = json.loads(response)

    assert parsed["message"] == (
        "Unsupported business type. Escalation recorded."
    )
    assert businesses == {}
    assert facts == []
    assert len(escalations) == 1
    assert "not mapped" in escalations[0]["reason"]


@pytest.mark.asyncio
async def test_identical_search_is_refused(monkeypatch):
    calls = []

    async def fake_places_nearby(**kwargs):
        calls.append(kwargs)
        return result(
            "places_nearby",
            "Google Places",
            kwargs,
            [{
                "place_id": "place_1",
                "name": "Test Cafe",
                "lat": 30.001,
                "lng": 31.001,
            }],
        )

    monkeypatch.setattr(
        places_module,
        "places_nearby",
        fake_places_nearby,
    )

    tools, _, _, _ = build_places_tool(
        site_lat=30.0,
        site_lng=31.0,
        max_radius_m=6000,
        run=ToolRun(),
    )

    args = {
        "google_type": next(iter(allowed_google_types())),
        "lat": 30.0,
        "lng": 31.0,
        "radius_m": MIN_SEARCH_RADIUS_M,
    }

    await tools[0].ainvoke(args)
    second_response = await tools[0].ainvoke(args)
    parsed = json.loads(second_response)

    assert len(calls) == 1
    assert "already performed" in parsed["message"]
