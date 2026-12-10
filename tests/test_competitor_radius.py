import pytest
from app.shared.tools.base import ToolRun, result
from app.phases.research.competitor.tools import radius
from app.phases.research.competitor.config import (
    DENSE_MIN,
    RADIUS_BY_DENSITY_M,
    SUBURBAN_MIN,
)


def make_osm_result(pois):
    return result(
        "osm_around",
        "OpenStreetMap",
        {},
        {"pois": pois},
    )


@pytest.mark.asyncio
async def test_dense_area_uses_small_radius(monkeypatch):
    async def fake_osm_around(**kwargs):
        return make_osm_result([{}] * DENSE_MIN)

    monkeypatch.setattr(radius, "osm_around", fake_osm_around)

    selected, facts, escalations, log = await radius.competitor_radius(
        30.0, 31.0, ToolRun()
    )

    assert selected == RADIUS_BY_DENSITY_M["dense"]
    assert len(facts) == 2
    assert not escalations


@pytest.mark.asyncio
async def test_suburban_area_uses_medium_radius(monkeypatch):
    async def fake_osm_around(**kwargs):
        return make_osm_result([{}] * SUBURBAN_MIN)

    monkeypatch.setattr(radius, "osm_around", fake_osm_around)

    selected, facts, escalations, log = await radius.competitor_radius(
        30.0, 31.0, ToolRun()
    )

    assert selected == RADIUS_BY_DENSITY_M["suburban"]
    assert not escalations


@pytest.mark.asyncio
async def test_sparse_area_uses_larger_radius(monkeypatch):
    async def fake_osm_around(**kwargs):
        return make_osm_result([{}] * (SUBURBAN_MIN - 1))

    monkeypatch.setattr(radius, "osm_around", fake_osm_around)

    selected, facts, escalations, log = await radius.competitor_radius(
        30.0, 31.0, ToolRun()
    )

    assert selected == RADIUS_BY_DENSITY_M["sparse"]
    assert not escalations


@pytest.mark.asyncio
async def test_zero_pois_escalates_and_returns_no_radius(monkeypatch):
    async def fake_osm_around(**kwargs):
        return make_osm_result([])

    monkeypatch.setattr(radius, "osm_around", fake_osm_around)

    selected, facts, escalations, log = await radius.competitor_radius(
        30.0, 31.0, ToolRun()
    )

    assert selected is None
    assert len(escalations) == 1
    assert set(escalations[0]) == {"field", "question", "reason", "choices"}
    assert escalations[0]["field"] == "area_density"
