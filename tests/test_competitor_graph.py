"""The competitor graph's two pauses for the expert (spec 5.4, 6.5), without network."""

from datetime import UTC, datetime

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app.phases.research.competitor import competitor_analysis as agent
from app.phases.research.competitor.config import RADIUS_BY_DENSITY_M
from app.phases.research.competitor.escalation import (
    ask_density,
    density_from_answer,
    type_field,
)
from app.shared.hitl.checkpointer import SERDE
from app.shared.schemas_generated.evidence_schema import Evidence, Fact, FactType, Kind, Source

CONCEPT = "c_test"
INPUTS = agent.CompetitorInput(
    concept_id=CONCEPT, site={"lat": 30.0, "lng": 31.0}, business_types=["pharmacy"]
)
DENSITY_ID = f"{CONCEPT}:research:competitors:area_density"
PHARMACY_ID = f"{CONCEPT}:research:competitors:competitors_pharmacy"


class FakeGraph:
    async def ainvoke(self, inputs, config=None):
        return {
            **inputs,
            "escalations": [],
        }


def fake_radius(radius_m):
    async def radius(**kwargs):
        if radius_m is None:
            return None, [], [ask_density("No POIs found")], []
        return radius_m, [], [], []

    return radius


def no_businesses_found(monkeypatch, calls: list[str]):
    """Discovery finds nothing; reviews do nothing. Records which of them ran."""

    def discovery(*args):
        async def node(state):
            calls.append("discovery")
            return {"businesses": [], "discovery_summary": "", "discovery_log": []}

        return node

    def reviews(*args):
        async def node(state):
            calls.append("reviews")
            return {}

        return node

    monkeypatch.setattr(agent, "make_discovery_node", discovery)
    monkeypatch.setattr(agent, "make_reviews_node", reviews)


def build(lookup=None):
    return agent.build_competitor_graph(
        llm=None,
        discovery_prompt="",
        classification_prompt="",
        reviews_prompt="",
        lookup=lookup,
        checkpointer=MemorySaver(serde=SERDE),
    )


def questions(out) -> list[dict]:
    return [item for pending in out["__interrupt__"] for item in pending.value["escalations"]]


def thread(thread_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": thread_id}}


def answer(escalation_id: str, text: str) -> Command:
    return Command(resume={"answers": [{"escalation_id": escalation_id, "answer": text}]})


@pytest.mark.asyncio
async def test_unknown_radius_pauses_then_the_density_answer_gives_the_radius(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(agent, "competitor_radius", fake_radius(None))
    no_businesses_found(monkeypatch, calls)
    graph = build()
    config = thread("t1")

    # Pause 1: the radius is unknown, so only the density is asked.
    out = await graph.ainvoke(INPUTS, config)
    assert [q["field"] for q in questions(out)] == ["area_density"]
    assert questions(out)[0]["escalation"]["escalation_id"] == DENSITY_ID
    assert calls == []

    # Pause 2: the answer gives the radius; nothing found for pharmacy, so it is asked.
    out = await graph.ainvoke(answer(DENSITY_ID, "Suburban (suburb or new city)"), config)
    assert out["search_radius_m"] == RADIUS_BY_DENSITY_M["suburban"]
    assert [q["field"] for q in questions(out)] == ["competitors_pharmacy"]
    assert calls == ["discovery"]

    # Done: both answers are expert facts, sourced to their escalation.
    out = await graph.ainvoke(answer(PHARMACY_ID, "Truly absent: there are none nearby"), config)
    assert "__interrupt__" not in out
    assert calls == ["discovery", "reviews"]
    expert = [f for f in out["facts"] if f.evidence.fact_type.value == "expert"]
    assert [f.evidence.source.ref for f in expert] == [DENSITY_ID, PHARMACY_ID]
    assert out["output"].by_business_type == []


@pytest.mark.asyncio
async def test_an_answer_with_no_density_stops_the_run(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(agent, "competitor_radius", fake_radius(None))
    no_businesses_found(monkeypatch, calls)
    graph = build()
    config = thread("t2")

    await graph.ainvoke(INPUTS, config)
    out = await graph.ainvoke(answer(DENSITY_ID, "I don't know"), config)

    assert "__interrupt__" not in out
    assert out["search_radius_m"] is None
    assert calls == []  # no discovery without a radius


@pytest.mark.asyncio
async def test_earlier_answers_are_reused_instead_of_asked(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(agent, "competitor_radius", fake_radius(None))
    no_businesses_found(monkeypatch, calls)
    stored = {
        "area_density": {"answer": "Dense (busy city streets)", "escalation_id": DENSITY_ID},
        "competitors_pharmacy": {"answer": "Not sure", "escalation_id": PHARMACY_ID},
    }

    def lookup(concept_id, field):
        row = stored.get(field)
        return {**row, "answered_at": "2026-12-10T10:00:00+00:00"} if row else None

    out = await build(lookup).ainvoke(INPUTS, thread("t3"))

    assert "__interrupt__" not in out
    assert out["search_radius_m"] == RADIUS_BY_DENSITY_M["dense"]
    assert calls == ["discovery", "reviews"]


@pytest.mark.asyncio
async def test_no_business_types_lists_places_without_classifying(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(agent, "competitor_radius", fake_radius(1000))
    no_businesses_found(monkeypatch, calls)

    out = await build().ainvoke({**INPUTS, "business_types": []}, thread("t4"))

    assert "__interrupt__" not in out
    assert out["escalations"] == []
    assert "classifications" not in out
    assert calls == ["discovery"]  # no reviews either


def place_fact(name: str, distance_m: int):
    return Fact(
        label=f"Competitor discovered: {name}.",
        value={"name": name, "distance_from_site_m": distance_m},
        evidence=Evidence(
            fact_type=FactType.retrieved,
            source=Source(kind=Kind.api, ref="places_nearby", title=None),
            retrieved_at=datetime(2026, 12, 10, tzinfo=UTC),
        ),
    )


def test_the_expert_sees_the_five_nearest_places():
    facts = [place_fact(f"P{d}", d) for d in (900, 100, 700, 300, 500, 200, 800)]

    shown = agent.nearest_places({"facts": facts})

    assert [f.value["distance_from_site_m"] for f in shown] == [100, 200, 300, 500, 700]


def test_type_field_is_stable_and_lowercase():
    assert type_field("Beach Resort") == "competitors_beach_resort"
    assert type_field(" padel  courts ") == "competitors_padel_courts"


def test_density_from_answer():
    assert density_from_answer("Dense (busy city streets)") == "dense"
    assert density_from_answer("it is sparse") == "sparse"
    assert density_from_answer("not sure") is None
    assert density_from_answer("dense or sparse") is None


@pytest.mark.asyncio
async def test_free_text_business_types_are_preserved(monkeypatch):
    monkeypatch.setattr(agent, "load_prompt_sections", lambda: ("", "", ""))
    monkeypatch.setattr(
        agent,
        "build_competitor_graph",
        lambda **kwargs: FakeGraph(),
    )

    run = agent.create_competitor_analysis(llm=object())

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
