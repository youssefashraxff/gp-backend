
import asyncio
from types import SimpleNamespace

from experiments.competitors.radius import (
    classify_density,
    choose_radius,
    competitor_radius,
)


class FakeRun:
    """Fake ToolRun so tests don't make real OSM calls."""

    def __init__(self, osm_result):
        self.osm_result = osm_result
        self.log = []

    async def call(self, tool, **kwargs):
        return self.osm_result


def make_osm_result(
    status="ok",
    poi_count=0,
    data=None,
    error="",
):
    if data is None and status == "ok":
        data = {"pois": [{} for _ in range(poi_count)]}

    return SimpleNamespace(
        status=status,
        data=data,
        error=error,
        source="OSM",
        retrieved_at="2026-12-04T12:00:00",
    )


def test_classify_density():
    assert classify_density(72) == "dense"
    assert classify_density(20) == "suburban"
    assert classify_density(5) == "sparse"


def test_choose_radius():
    assert choose_radius("dense") == 750
    assert choose_radius("suburban") == 2500
    assert choose_radius("sparse") == 7500


def test_site_01_zero_pois_escalates():
    async def run_test():
        run = FakeRun(make_osm_result(poi_count=0))

        radius, facts, escalations, log = await competitor_radius(
            lat=30.32376,
            lng=31.5566816,
            run=run,
        )

        assert radius is None
        assert len(facts) == 0
        assert len(escalations) == 1

    asyncio.run(run_test())


def test_site_02_returns_750m():
    async def run_test():
        run = FakeRun(make_osm_result(poi_count=72))

        radius, facts, escalations, log = await competitor_radius(
            lat=30.1938258,
            lng=31.4601618,
            run=run,
        )

        assert radius == 750
        assert len(facts) == 2
        assert len(escalations) == 0

    asyncio.run(run_test())


def test_osm_error_escalates():
    async def run_test():
        run = FakeRun(
            make_osm_result(
                status="error",
                data=None,
                error="OSM cache unavailable",
            )
        )

        radius, facts, escalations, log = await competitor_radius(
            lat=30.32376,
            lng=31.5566816,
            run=run,
        )

        assert radius is None
        assert len(facts) == 0
        assert len(escalations) == 1

    asyncio.run(run_test())
