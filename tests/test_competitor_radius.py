
from datetime import datetime
from types import SimpleNamespace

import pytest

from app.phases.research.competitor.tools import radius
from app.phases.research.competitor.tools.config import (
    DENSE_MIN,
    DENSITY_PROBE_RADIUS_M,
    RADIUS_BY_DENSITY_M,
    SUBURBAN_MIN,
)


class FakeRun:
    def __init__(self, result):
        self.result = result
        self.log = []

    async def call(self, func, **kwargs):
        return self.result


def make_osm_result(pois, status="ok"):
    return SimpleNamespace(
        status=status,
        data={"pois": pois},
        retrieved_at=datetime.now().isoformat(),
        error=None,
        fact=lambda **kwargs: kwargs,
    )


@pytest.mark.asyncio
async def test_dense_area_uses_small_radius(monkeypatch):
    """A dense street should use the dense-area radius."""
    result = make_osm_result([{}] * DENSE_MIN)
    monkeypatch.setattr(radius, "osm_around", lambda **kwargs: None)

    run = FakeRun(result)
    run.call = lambda *args, **kwargs: _return(result)

    selected, facts, escalations, log = await radius.competitor_radius(
        30.0, 31.0, run
    )

    assert selected == RADIUS_BY_DENSITY_M["dense"]
    assert not escalations


@pytest.mark.asyncio
async def test_desert_area_uses_larger_radius(monkeypatch):
    """A sparse/desert area should use the sparse-area radius."""
    result = make_osm_result([{}] * (SUBURBAN_MIN - 1))
    run = FakeRun(result)

    selected, facts, escalations, log = await radius.competitor_radius(
        30.0, 31.0, run
    )

    assert selected == RADIUS_BY_DENSITY_M["sparse"]
    assert not escalations


@pytest.mark.asyncio
async def test_zero_pois_escalates_and_returns_no_radius():
    result = make_osm_result([])
    run = FakeRun(result)

    selected, facts, escalations, log = await radius.competitor_radius(
        30.0, 31.0, run
    )

    assert selected is None
    assert len(escalations) == 1
    assert set(escalations[0]) == {"question", "reason", "choices"}


async def _return(value):
    return value
