"""The research phase with the real competitor agent (faked tools) beside the site agent."""

import pytest

from app.phases.research import graph as research_graph
from app.phases.research import interface as research
from app.phases.research.competitor import competitor_analysis as agent
from app.phases.research.competitor.escalation import ask_density
from app.shared.phase_contract import WaitingForExpert
from tests.site_fakes import FIELDS

INPUTS = {
    "site": {"name": "Giza", "lat": 30.3, "lng": 31.5},
    "business_types": ["Pharmacy"],
}


@pytest.fixture
def fake_competitor_tools(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """No OSM data (so the density is asked), discovery finds nothing, reviews do nothing."""
    calls: list[str] = []
    # The real agent (conftest fakes it for every other research test).
    monkeypatch.setattr(
        research_graph, "create_competitor_analysis", agent.create_competitor_analysis
    )

    async def no_radius(**kwargs):
        return None, [], [ask_density("No POIs found")], []

    def discovery(*args):
        async def node(state):
            calls.append("discovery")
            return {"businesses": []}

        return node

    def reviews(*args):
        async def node(state):
            calls.append("reviews")
            return {}

        return node

    monkeypatch.setattr(agent, "competitor_radius", no_radius)
    monkeypatch.setattr(agent, "make_discovery_node", discovery)
    monkeypatch.setattr(agent, "make_reviews_node", reviews)
    monkeypatch.setattr(research, "competitor_model", object())  # never called here
    return calls


def answer_all(waiting: WaitingForExpert) -> dict[str, str]:
    return {
        item["escalation"]["escalation_id"]: (
            "Dense (busy city streets)" if item["field"] == "area_density" else "Not sure"
        )
        for item in waiting.escalations
    }


async def test_site_and_competitors_pause_together_then_finish(
    fake_site_model, fake_competitor_tools, concept_id
):
    first = await research.run(concept_id, INPUTS)
    assert isinstance(first, WaitingForExpert)
    fields = [item["field"] for item in first.escalations]
    assert sorted(fields) == sorted([*FIELDS, "area_density"])

    # The density answer gives the radius; nothing found for Pharmacy, so it is asked next.
    second = await research.resume(concept_id, answer_all(first))
    assert isinstance(second, WaitingForExpert)
    assert [item["field"] for item in second.escalations] == ["competitors_pharmacy"]
    assert second.escalations[0]["escalation"]["escalation_id"] == (
        f"{concept_id}:research:competitors:competitors_pharmacy"
    )

    output = await research.resume(concept_id, answer_all(second))
    assert isinstance(output, dict)
    assert output["competitors"]["by_business_type"] == []
    assert output["site_analysis"]["summary"]
    # discovery is not run again on the second resume
    assert fake_competitor_tools == ["discovery", "reviews"]


async def test_no_business_types_list_places_only(
    fake_site_model, fake_competitor_tools, concept_id
):
    waiting = await research.run(concept_id, {"site": INPUTS["site"]})
    assert isinstance(waiting, WaitingForExpert)
    assert "area_density" in [item["field"] for item in waiting.escalations]

    output = await research.resume(concept_id, answer_all(waiting))
    assert isinstance(output, dict)  # no business-type question: nothing to classify against
    assert output["competitors"]["by_business_type"] == []
    # What was found is still saved: the radius (from the density answer) and the counts.
    assert output["competitors"]["summary"].startswith("Found 0 places within ")
    assert output["competitors"]["facts"]  # the radius and its inputs
    assert fake_competitor_tools == ["discovery"]  # no classification, no reviews
