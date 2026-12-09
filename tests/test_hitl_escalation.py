"""The shared escalation flow (app/shared/hitl/escalation.py) in an agent that is NOT shaped like
site analysis: its facts are gp-schemas Facts, and its questions come with candidate values."""

from datetime import UTC, datetime
from typing import Any, NotRequired

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from app.shared.helpers import ask
from app.shared.hitl import (
    INTERRUPT_TYPE,
    EscalationRequest,
    EscalationState,
    Escalator,
    InMemoryExpertAnswerStore,
    answered_rows,
    route_if_questions,
    validate_answers,
)
from app.shared.schemas_generated.escalation_schema import Escalation, PhaseName
from app.shared.schemas_generated.evidence_schema import Evidence, Fact, FactType, Kind, Source

CONCEPT = "c-9"
ESCALATOR = Escalator(phase=PhaseName.research, agent="market_research")
NOW = datetime(2026, 12, 1, tzinfo=UTC)


def url_fact(label: str, value: Any, url: str) -> Fact:
    return Fact(
        label=label,
        value=value,
        evidence=Evidence(
            fact_type=FactType.retrieved,
            source=Source(kind=Kind.url, ref=url, title=None),
            retrieved_at=NOW,
        ),
    )


RENT_A = url_fact("average rent", 900, "https://a.example/rent")
RENT_B = url_fact("average rent", 1400, "https://b.example/rent")
FOOTFALL = url_fact("footfall", "high", "https://c.example/footfall")


def requests() -> list[EscalationRequest]:
    return [
        # two sources disagree -> ask
        EscalationRequest(
            field="avg_rent",
            question="Which average rent per m2 should we use for this area?",
            reason="Two sources disagree.",
            choices=["900 EGP", "1400 EGP"],
            candidates=[RENT_A, RENT_B],
        ),
        # one grounded source -> proceed
        EscalationRequest(
            field="footfall",
            question="How busy is the street?",
            reason="-",
            choices=["a", "b"],
            candidates=[FOOTFALL],
        ),
        # grounded but thin -> keep it, with a flag
        EscalationRequest(
            field="vacancy",
            question="What is the vacancy rate here?",
            reason="-",
            choices=["a", "b"],
            candidates=[url_fact("vacancy", "8%", "https://d.example")],
            unverified=True,
            unverified_note="One old report only.",
        ),
        # duplicate field -> ignored
        EscalationRequest(field="avg_rent", question="again?", reason="-", choices=["a", "b"]),
    ]


def test_decide_sorts_questions_by_outcome():
    plan = ESCALATOR.decide(requests(), concept_id=CONCEPT, site_name="Plot 7", context=[FOOTFALL])

    assert [item["field"] for item in plan.to_ask] == ["avg_rent"]
    row = Escalation.model_validate(plan.to_ask[0]["escalation"])
    assert row.escalation_id == f"{CONCEPT}:research:market_research:avg_rent"
    assert row.agent == "market_research" and row.phase == "research"
    assert len(row.context) == 1
    assert plan.proceed == ["footfall"]
    assert plan.flagged == [{"field": "vacancy", "note": "One old report only."}]
    assert [r["field"] for r in plan.log] == ["avg_rent", "footfall", "vacancy"]
    assert [r["action"] for r in plan.log] == ["ask_human", "proceed", "assume_and_flag"]


def test_stored_answers_are_reused_and_become_schema_facts():
    store = InMemoryExpertAnswerStore()
    store.save_answer(CONCEPT, "avg_rent", "1100 EGP", escalation_id="old-rent")

    plan = ESCALATOR.decide(requests(), concept_id=CONCEPT, site_name="Plot 7", store=store)

    assert plan.to_ask == []
    [answer] = plan.reused
    assert answer.reused and answer.value == "1100 EGP"
    assert answer.as_fact("average rent").evidence.source.ref == "old-rent"


def test_the_phase_can_be_any_phase():
    visuals = Escalator(phase=PhaseName.visuals, agent="renderer")
    assert visuals.escalation_id("c", "style") == "c:visuals:renderer:style"


# --- a tiny agent graph that pauses once and resumes -------------------------------------


class MarketState(EscalationState):
    facts: list  # gp-schemas Fact dicts
    flags: NotRequired[list]


def build_graph(store=None):
    def decide(state: MarketState) -> dict:
        plan = ESCALATOR.decide(
            requests(),
            concept_id=CONCEPT,
            site_name="Plot 7",
            context=[Fact.model_validate(f) for f in state["facts"]],
            store=store,
        )
        reused = [a.as_fact().model_dump(mode="json") for a in plan.reused]
        return {
            "facts": state["facts"] + reused,
            "to_ask": plan.to_ask,
            "flags": plan.flagged,
            "escalation_log": plan.log,
        }

    def ask(state: MarketState) -> dict:
        answers = ESCALATOR.ask(state.get("to_ask", []))
        new = [a.as_fact().model_dump(mode="json") for a in answers]
        return {
            "to_ask": [],
            "facts": state["facts"] + new,
            "expert_answers": answered_rows(answers),
        }

    builder = StateGraph(MarketState)
    builder.add_node("decide", decide)
    builder.add_node("ask_expert", ask)
    builder.add_node("write", lambda state: {})
    builder.add_edge(START, "decide")
    builder.add_conditional_edges("decide", route_if_questions("ask_expert", "write"))
    builder.add_edge("ask_expert", "write")
    builder.add_edge("write", END)
    return builder.compile(checkpointer=InMemorySaver())


CONFIG: RunnableConfig = {"configurable": {"thread_id": "m1"}}
RENT_ID = f"{CONCEPT}:research:market_research:avg_rent"


async def test_one_pause_then_the_answer_becomes_an_expert_fact():
    graph = build_graph()
    start = MarketState(facts=[FOOTFALL.model_dump(mode="json")])

    paused = await graph.ainvoke(start, CONFIG)
    envelope = paused["__interrupt__"][0].value
    assert envelope["type"] == INTERRUPT_TYPE and envelope["agent"] == "market_research"
    assert [item["field"] for item in envelope["escalations"]] == ["avg_rent"]

    resume = {"answers": [{"escalation_id": RENT_ID, "answer": " 1400 EGP "}]}
    out = await graph.ainvoke(Command(resume=resume), CONFIG)

    expert = [
        Fact.model_validate(f) for f in out["facts"] if f["evidence"]["fact_type"] == "expert"
    ]
    assert [(f.value, f.evidence.source.ref) for f in expert] == [("1400 EGP", RENT_ID)]
    assert out["expert_answers"][0]["status"] == "answered"
    assert out["to_ask"] == []


async def test_no_questions_means_no_pause():
    store = InMemoryExpertAnswerStore()
    store.save_answer(CONCEPT, "avg_rent", "1100 EGP", escalation_id="old-rent")

    out = await build_graph(store).ainvoke(MarketState(facts=[]), CONFIG)

    assert "__interrupt__" not in out
    assert out["facts"][0]["value"] == "1100 EGP"


def test_ask_with_nothing_queued_does_not_pause():
    assert ESCALATOR.ask([]) == []  # no interrupt(): safe outside a graph


QUEUED = [
    {
        "field": "avg_rent",
        "escalation": {"escalation_id": "e1", "allow_free_text": False, "choices": ["A", "B"]},
    }
]


@pytest.mark.parametrize(
    ("resume", "message"),
    [
        ("A", "answers"),
        ({"answers": [{"escalation_id": "e1", "answer": "C"}]}, "one of"),
        ({"answers": [{"escalation_id": "e1", "answer": "A"}] * 2}, "Two answers"),
        ({"answers": []}, "No answer for"),
    ],
)
def test_bad_answers_are_rejected(resume, message):
    with pytest.raises(ValueError, match=message):
        validate_answers(resume, QUEUED)


# --- every question needs a field ----------------------------------------------------------


def test_shared_ask_adds_the_field_when_given():
    item = ask("Can we find nearby cafes?", "Places failed.", ["Retry", "Manual"], field="cafes")

    assert item["field"] == "cafes" and item["human_only"] is False
    # without a field the old shape stays, so existing callers keep working until they add it
    assert set(ask("Q?", "-", ["a", "b"])) == {"question", "reason", "choices"}


def test_a_question_without_a_field_is_refused_with_a_clear_message():
    competitors = Escalator(phase=PhaseName.research, agent="competitors")
    no_field = ask("Can we find nearby cafes?", "Places failed.", ["Retry", "Manual"])

    with pytest.raises(ValueError, match="has no `field`"):
        competitors.decide([no_field], concept_id=CONCEPT, site_name="Plot 7")


def test_a_question_dict_with_a_field_escalates():
    competitors = Escalator(phase=PhaseName.research, agent="competitors")
    item = ask("Can we find nearby cafes?", "Places failed.", ["Retry", "Manual"], field="cafes")

    plan = competitors.decide([item], concept_id=CONCEPT, site_name="Plot 7")

    assert plan.to_ask[0]["escalation"]["escalation_id"] == f"{CONCEPT}:research:competitors:cafes"
