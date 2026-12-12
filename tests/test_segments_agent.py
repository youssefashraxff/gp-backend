"""The segments graph (spec 6.4) with fake models and fake searches: no network, no keys."""

import json
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import SecretStr

from app.phases.research.segments import audience as aud
from app.phases.research.segments import gather, segment_analysis
from app.phases.research.segments.replies import ReplyError, ask_json, parse_json
from app.phases.research.segments.segment_analysis import (
    SegmentsInput,
    agent_output,
    build_segments_graph,
    class_from_answer,
)
from app.shared.settings import settings
from app.shared.tools.base import result

CONCEPT = "c1"
SITE = {"name": "Manara / M Hub, New Obour City", "lat": 30.2, "lng": 31.5}
COMPETITORS = {
    "search_radius_m": 2000,
    "summaries": [],
    "businesses": [
        {
            "place_id": "pl1",
            "name": "Cafe Nile",
            "primary_type": "cafe",
            "price_level": "PRICE_LEVEL_MODERATE",
            "rating": 4.5,
            "review_count": 120,
            "distance_from_site_m": 600,
            "address": "Obour, Qalyubia Governorate, Egypt",
            "reviews": [{"rating": 5, "text": "Students and young families come here"}],
        }
    ],
}


class FakeModel(GenericFakeChatModel):
    """Returns the given replies in turn (dicts are written as JSON) and keeps the prompts."""

    prompts: list = []

    def __init__(self, *replies):
        messages = iter([AIMessage(r if isinstance(r, str) else json.dumps(r)) for r in replies])
        super().__init__(messages=messages)
        self.prompts = []

    def _generate(self, messages, *args, **kwargs):
        self.prompts.append(messages)
        return super()._generate(messages, *args, **kwargs)


def field(value, fact_id, unit=None):
    return {"value": value, "id": fact_id, **({"unit": unit} if unit else {})}


def reading(units, compounds=()):
    """What the reading model returns: one sale record per unit, each in its own fact T<n>-1."""
    return {
        "compounds": [field(name, "T1-1") for name in compounds],
        "listings": [
            {
                "kind": "sale",
                "property_type": "apartment",
                "date": None,
                "price_total": field("3,000,000 EGP", f"T{n}-1", "EGP"),
                "instalment_years": field("6 years", f"T{n}-1"),
                "instalment_amount": field("40,000 EGP monthly", f"T{n}-1"),
                "compound": field(c, "T1-1") if (c := (compounds or [None])[0]) else None,
            }
            for n in range(1, units + 1)
        ],
        "escalations": [],
        "summary": "found",
    }


def final(statement_ids=("P1", "H1")):
    statement = {
        "text": "Young families with a moderate budget",
        "kind": "inference",
        "based_on": list(statement_ids),
        "confidence": "high",
    }
    return {
        "final": {
            "well_known_places": [],
            "audience": {
                "summary": "Young families.",
                "age_groups": [{"group": "30-40", "statements": [statement]}],
                "gender": {"lean": "mixed", "statements": []},
                "household_types": [],
                "lifestyle_and_spending": [],
                "housing_fit": {"agreement": "agrees", "statements": [statement]},
            },
            "escalations": [],
            "summary": "ok",
        }
    }


UNITS = {"n": 4}  # how many of the searches return a page with a sale unit in the snippet


@pytest.fixture(autouse=True)
def fake_search(monkeypatch):
    """Every search returns one page of its own; the first UNITS["n"] have a sale unit in them."""
    UNITS["n"] = 4
    asked: list[str] = []

    async def search(text, lang="en", sites=None, months=None, num=10):
        asked.append(text)
        item = {
            "url": f"https://example.com/{len(asked)}",
            "title": "Obour Gardens compound" if len(asked) == 1 else f"Apartment {len(asked)}",
            "snippet": "New Obour City apartment 3,000,000 EGP. 40,000 EGP monthly / 6 years"
            if len(asked) <= UNITS["n"]
            else "New Obour City compounds and areas",
            "date": None,
        }
        return result("serper", "serper", {"text": text}, [item])

    async def same_url(url, client):
        return url

    for module in (gather, aud):
        monkeypatch.setattr(module, "web_search", search)
        monkeypatch.setattr(module, "real_url", same_url)
    return asked


def config(thread="t1") -> RunnableConfig:
    return {"configurable": {"thread_id": thread}}


def start(reader, writer) -> tuple[Any, SegmentsInput]:
    graph = build_segments_graph(reader, writer, checkpointer=InMemorySaver())
    return graph, {"site": SITE, "competitors": COMPETITORS, "concept_id": CONCEPT}


async def test_enough_units_give_a_class_and_a_cited_audience(fake_search):
    reader, writer = FakeModel(reading(4)), FakeModel(final())
    graph, state = start(reader, writer)

    out = await graph.ainvoke(state, config())

    assert "__interrupt__" not in out
    assert len(fake_search) == 15  # three searches on each of five property sites, no more
    lean = out["output"]["class_lean"]
    assert lean["class_id"] == 4 and lean["units_used"] == 4
    assert lean["income_needed_monthly_egp"]["median"] == 80000  # 40,000 / the 50% share
    statement = out["output"]["audience"]["age_groups"][0]["statements"][0]
    assert statement["based_on"] == ["P1", "H1"]
    assert statement["confidence"] == "medium"  # "high" is capped: it is an inference
    assert agent_output(out)["by_business_type"] == []  # validates against gp-schemas


async def test_a_compound_found_is_searched_by_name_and_read_again(fake_search):
    reader = FakeModel(reading(4, compounds=["Obour Gardens"]), reading(4))
    graph, state = start(reader, FakeModel(final()))

    out = await graph.ainvoke(state, config())

    assert out["compounds"] == ["Obour Gardens"]
    assert len(fake_search) == 16 and "Obour Gardens" in fake_search[-1]
    assert len(reader.prompts) == 2
    assert "C1-1" in reader.prompts[1][-1].content  # the second reading sees the new fact


async def test_the_audience_model_asks_for_searches_once_and_cites_what_came_back(fake_search):
    plan = {"searches": [{"query": "who goes to Cafe Nile", "lang": "en", "why": "?"}]}
    writer = FakeModel(plan, final(("P1", "S1_1-1", "S9_9-9")))
    graph, state = start(FakeModel(reading(4)), writer)

    out = await graph.ainvoke(state, config())

    assert fake_search[-1] == "who goes to Cafe Nile" and len(fake_search) == 16
    assert len(writer.prompts) == 2
    based_on = out["output"]["audience"]["age_groups"][0]["statements"][0]["based_on"]
    assert based_on == ["P1", "S1_1-1"]  # the id that never existed is dropped


async def test_too_few_units_ask_the_expert_for_the_class_and_use_the_answer():
    UNITS["n"] = 2
    graph, state = start(FakeModel(reading(2)), FakeModel(final()))

    out = await graph.ainvoke(state, config())
    envelope = out["__interrupt__"][0].value

    assert [i["field"] for i in envelope["escalations"]] == ["class_lean"]
    esc_id = envelope["escalations"][0]["escalation"]["escalation_id"]
    assert esc_id == f"{CONCEPT}:research:segments:class_lean"

    answer = {"answers": [{"escalation_id": esc_id, "answer": "Class 4"}]}
    out = await graph.ainvoke(Command(resume=answer), config())

    lean = out["output"]["class_lean"]
    assert lean["class_id"] == 4 and lean["confidence"] == "high"
    assert any(esc_id in a for a in lean["assumptions"])  # the class is sourced to the answer
    assert lean["units_used"] == 2


async def test_no_audience_statement_with_a_valid_id_escalates():
    graph, state = start(FakeModel(reading(4)), FakeModel(final(("P99",))))

    out = await graph.ainvoke(state, config())

    fields = [i["field"] for i in out["__interrupt__"][0].value["escalations"]]
    assert fields == ["audience_1"]


async def test_a_reply_without_json_is_asked_again():
    model = FakeModel("sorry, here are my thoughts", {"compounds": [], "listings": []})

    answer, calls = await ask_json(model, "system", "user", {"compounds", "listings"})

    assert calls == 2 and answer == {"compounds": [], "listings": []}


async def test_no_reply_with_json_raises():
    with pytest.raises(ReplyError):
        await ask_json(FakeModel("no", "no", "no"), "system", "user")


def test_fenced_json_is_read():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Here it is: {"a": 1} done') == {"a": 1}


def test_class_is_taken_from_an_answer_only_when_it_names_one():
    assert class_from_answer("Class 4") == 4
    assert class_from_answer("3") == 3
    assert class_from_answer("class 1 or 2") is None
    assert class_from_answer("A field check is needed") is None
    assert class_from_answer("Class 3 (25,000-50,000 EGP)") == 3


def test_the_class_question_is_laid_out_to_read():
    q = segment_analysis.class_question("the site", {"units_used": 0, "min_units": 3})
    first, *rest = q["question"].split("\n")
    assert first == "Which income class fits the people around the site?"
    assert rest[1].startswith("- Class 1: 0-15,000 EGP")
    assert q["reason"].endswith("We found none.")
    assert [class_from_answer(c) for c in q["choices"][:3]] == [3, 4, 5]


def test_the_models_go_through_openrouter(monkeypatch):
    # CI has no key: a fake one is enough, nothing is called.
    monkeypatch.setattr(settings, "openrouter_api_key", SecretStr("test-key"))
    assert segment_analysis.sonnet().model_name == "anthropic/claude-sonnet-5.5"
    assert segment_analysis.hydrogen().model_name == "google/gemini-4-hydrogen"
