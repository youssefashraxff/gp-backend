"""Discovery always sweeps the fixed Google types over the whole radius (B5)."""

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from app.phases.research.competitor import competitor_analysis as agent
from app.phases.research.competitor.config import CATEGORY_OF_TYPE, MAX_PLACES_PER_SEARCH
from app.phases.research.competitor.tools import places as places_tools
from app.shared.tools.base import result


class FakeModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


@pytest.mark.asyncio
async def test_discovery_sweeps_every_fixed_type_and_groups_by_category(monkeypatch):
    searched = []

    async def fake_places_nearby(**kwargs):
        searched.append(kwargs)
        google_type = kwargs["types"][0]
        place = {"place_id": google_type, "name": google_type, "lat": 30.0, "lng": 31.0}
        return result("places_nearby", "fake", kwargs, [place])

    monkeypatch.setattr(places_tools, "places_nearby", fake_places_nearby)
    model = FakeModel(messages=iter([AIMessage(content="Nothing more to search.")]))
    discover = agent.make_discovery_node(model, "Discover.")

    out = await discover(
        {"site": {"lat": 30.0, "lng": 31.0}, "search_radius_m": 5000, "business_types": ["gym"]}
    )

    assert {s["types"][0] for s in searched} == set(CATEGORY_OF_TYPE)
    assert all(s["radius_m"] == 5000 and s["rank"] == "POPULARITY" for s in searched)
    assert all(s["max_results"] == MAX_PLACES_PER_SEARCH for s in searched)
    by_id = {b["place_id"]: b for b in out["businesses"]}
    assert by_id["movie_theater"]["category"] == "entertainment"
    assert by_id["dental_clinic"]["category"] == "health"
    labels = [f.label for f in out["facts"]]
    assert any(label.startswith("Places found by category: food and drink 5, ") for label in labels)
