
import pytest

from app.phases.research.competitor import competitor_analysis as agent


class FakeGraph:
    async def ainvoke(self, inputs):
        return {
            **inputs,
            "escalations": [],
        }


@pytest.mark.asyncio
async def test_zero_pois_stops_graph(monkeypatch):
    async def fake_radius(**kwargs):
        return None, [], [
            {"question": "Confirm area coverage", "reason": "No POIs found"}
        ], []

    async def should_not_run(*args, **kwargs):
        raise AssertionError("A downstream node ran after zero POIs.")

    monkeypatch.setattr(agent, "competitor_radius", fake_radius)
    monkeypatch.setattr(agent, "make_discovery_node", lambda *a: should_not_run)
    monkeypatch.setattr(agent, "enrich_businesses", should_not_run)
    monkeypatch.setattr(agent, "build_inventory_node", should_not_run)
    monkeypatch.setattr(agent, "make_reviews_node", lambda *a: should_not_run)

    graph = agent.build_competitor_graph(
        llm=None,
        discovery_prompt="",
        classification_prompt="",
        reviews_prompt="",
    )

    out = await graph.ainvoke({
        "site": {"lat": 30.0, "lng": 31.0},
        "business_types": ["pharmacy"],
    })

    assert out["search_radius_m"] is None
    assert out["escalations"]

@pytest.mark.asyncio
async def test_free_text_business_types_are_preserved(monkeypatch):
    monkeypatch.setattr(agent, "load_prompt_sections", lambda: ("", "", ""))
    monkeypatch.setattr(
        agent,
        "build_competitor_graph",
        lambda **kwargs: FakeGraph(),
    )

    run = agent.create_competitor_analysis(llm=None)

    out = await run({
        "site": {"lat": 30.0, "lng": 31.0},
        "business_types": ["pharmacy", "gym", "beach resort"],
    })

    assert out["business_types"] == [
        "pharmacy",
        "gym",
        "beach resort",
    ]
    assert out["escalations"] == []
