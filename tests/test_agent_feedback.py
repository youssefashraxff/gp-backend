"""Every agent can take the Supervisor's feedback (spec 5.9): only its own items of the current
round reach it, a first run is unchanged, and the feedback reaches the agent's prompt."""

from __future__ import annotations

from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.phases.research import graph as research_graph
from app.phases.research.competitor.competitor_analysis import make_classification_node
from app.phases.research.competitor.escalation import answered_types, type_question
from app.phases.research.feedback import (
    feedback_for,
    feedback_text,
    with_feedback,
    with_feedback_model,
)
from app.phases.research.gap.gap_analysis import build_gap_graph, gap_input
from app.phases.research.graph import (
    build_research_graph,
    competitor_input,
    market_input,
    segments_input,
    site_input,
)
from app.shared.schemas_generated.research_result_schema import CompetitorsOutput

INPUTS = {"site": {"name": "Giza", "lat": 30.3, "lng": 31.5}, "business_types": ["cafe"]}


def item(agent: str, issue: str, round_: int = 1, kind: str = "contradiction") -> dict[str, Any]:
    return {
        "round": round_,
        "agent": agent,
        "kind": kind,
        "issue": issue,
        "facts_involved": [f"{agent}.f0"],
        "facts": [{"id": f"{agent}.f0", "label": f"{agent} fact", "path": "facts[0]"}],
        "reason": "test",
    }


# ------------------------------------------------------------------ the contract


def test_feedback_for_gives_only_this_agents_items_of_this_round():
    state = {
        "rerun_round": 2,
        "supervisor_feedback": [
            item("gap_analysis", "old", round_=1),
            item("segments", "not mine", round_=2),
            item("gap_analysis", "now", round_=2),
        ],
    }
    assert [i["issue"] for i in feedback_for(state, "gap_analysis")] == ["now"]
    assert feedback_for({}, "gap_analysis") == []


def test_feedback_text_is_empty_on_a_first_run():
    assert feedback_text([]) == ""
    assert with_feedback("prompt", None) == "prompt"
    assert with_feedback("prompt", []) == "prompt"


def test_feedback_text_names_facts_and_says_how_to_fix():
    text = feedback_text([item("gap_analysis", "Says no cafes, but Competitors lists 6.")])
    assert "Problem (contradiction): Says no cafes, but Competitors lists 6." in text
    assert "fact: gap_analysis fact (at facts[0])" in text
    assert "What to do:" in text and "Do not copy" in text
    assert "gap_analysis.f0" not in text  # the agent never sees the Supervisor's ids


def test_every_kind_has_a_repair_instruction():
    for kind in (
        "missing_evidence",
        "not_covered",
        "unknown_citation",
        "contradiction",
        "built_on_wrong_fact",
        "unsupported",
        "other",
    ):
        assert "What to do:" in feedback_text([item("a", "x", kind=kind)])


# ------------------------------------------------------------------ the inputs


def test_inputs_carry_feedback_only_on_a_rerun():
    items = [item("x", "fix it")]
    assert "supervisor_feedback" not in site_input("c1", INPUTS)
    assert site_input("c1", INPUTS, items).get("supervisor_feedback") == items
    assert "supervisor_feedback" not in competitor_input("c1", INPUTS)
    assert competitor_input("c1", INPUTS, items).get("supervisor_feedback") == items
    assert "supervisor_feedback" not in market_input("c1", INPUTS)
    assert market_input("c1", INPUTS, items).get("supervisor_feedback") == items
    state: Any = {"concept_id": "c1", "inputs": INPUTS}
    assert "supervisor_feedback" not in segments_input(state)
    assert segments_input(state, items).get("supervisor_feedback") == items
    assert "supervisor_feedback" not in gap_input(state)
    assert gap_input(state, items).get("supervisor_feedback") == items


# ------------------------------------------------------------------ the prompts


async def test_gap_prompt_gets_the_feedback(no_real_gap_model):
    graph = build_gap_graph(no_real_gap_model)  # type: ignore[arg-type]
    first: Any = {"inputs": INPUTS}
    rerun: Any = {"inputs": INPUTS, "supervisor_feedback": [item("gap", "drop gyms")]}
    await graph.ainvoke(first)
    await graph.ainvoke(rerun)
    first_prompt, rerun_prompt = no_real_gap_model.prompts
    assert "Supervisor" not in first_prompt
    assert rerun_prompt.startswith(first_prompt) and "drop gyms" in rerun_prompt


class CapturingClassifier:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def with_structured_output(self, schema):
        return self

    async def ainvoke(self, messages, config=None):
        self.prompts.append("\n".join(m.content for m in messages))

        class Empty:
            results: list = []

        return Empty()


async def test_competitor_classification_gets_the_feedback():
    llm = CapturingClassifier()
    classify = make_classification_node(llm, "Classify.")
    state = {"businesses": [{"name": "Cafe One"}], "business_types": ["cafe"]}
    await classify(state)  # type: ignore[arg-type]
    await classify({**state, "supervisor_feedback": [item("competitors", "cover gyms")]})  # type: ignore[arg-type]
    assert "cover gyms" not in llm.prompts[0] and "cover gyms" in llm.prompts[1]


# ------------------------------------------------------------------ through the research graph


@pytest.fixture
def recorded(monkeypatch, no_real_market_or_segments) -> dict[str, list]:
    """Every agent is faked and records what it was given."""
    seen: dict[str, list] = {"site": [], "competitors": []}

    class Site:
        async def ainvoke(self, inputs, config=None):
            seen["site"].append(inputs)
            return {"summary": "Site ok.", "facts": []}

    def competitors(model=None, **kwargs):
        async def run(inputs, config=None):
            seen["competitors"].append(inputs)
            answer = {
                "label": f"{type_question('cafe')} Expert answer: none nearby",
                "value": "none nearby",
                "evidence": {"fact_type": "expert", "source": {"kind": "escalation", "ref": "e1"}},
            }
            return {"output": CompetitorsOutput(by_business_type=[]), "facts": [answer]}

        return run

    monkeypatch.setattr(research_graph, "build_site_graph", lambda *a, **k: Site())
    monkeypatch.setattr(research_graph, "create_competitor_analysis", competitors)
    seen["market"] = no_real_market_or_segments["market"].inputs
    seen["segments"] = no_real_market_or_segments["segments"].inputs
    return seen


async def test_each_agent_gets_only_its_own_feedback(recorded, no_real_gap_model):
    graph = build_research_graph(checkpointer=InMemorySaver())
    feedback = [
        item(name, f"fix {name}")
        for name in ("site_analysis", "market_research", "competitors", "segments", "gap_analysis")
    ]
    state = await graph.ainvoke(
        {"concept_id": "c1", "inputs": INPUTS, "rerun_round": 1, "supervisor_feedback": feedback},
        {"configurable": {"thread_id": "t-feedback"}},
    )
    for key, agent in (
        ("site", "site_analysis"),
        ("market", "market_research"),
        ("competitors", "competitors"),
        ("segments", "segments"),
    ):
        got = recorded[key][0]["supervisor_feedback"]
        assert [i["issue"] for i in got] == [f"fix {agent}"], key
    assert "fix gap_analysis" in no_real_gap_model.prompts[0]
    assert "fix segments" not in no_real_gap_model.prompts[0]
    # Competitors also tells the Supervisor which requested types the expert answered for
    assert state["competitor_expert_answers"] == [
        {"business_type": "cafe", "answer": "none nearby"}
    ]


async def test_a_first_run_gives_no_agent_feedback(recorded, no_real_gap_model):
    graph = build_research_graph(checkpointer=InMemorySaver())
    await graph.ainvoke(
        {"concept_id": "c1", "inputs": INPUTS}, {"configurable": {"thread_id": "t-first"}}
    )
    for key in ("site", "market", "competitors", "segments"):
        assert "supervisor_feedback" not in recorded[key][0], key
    assert "Supervisor" not in no_real_gap_model.prompts[0]


def test_answered_types_finds_the_experts_answers():
    answer = {
        "label": f"{type_question('cafe')} Expert answer: None nearby",
        "value": "None nearby",
        "evidence": {"fact_type": "expert"},
    }
    other = {"label": "search radius", "value": 800, "evidence": {"fact_type": "computable"}}
    assert answered_types([" cafe ", "gym"], [other, answer]) == [
        {"business_type": " cafe ", "answer": "None nearby"}
    ]


async def test_site_prompt_gets_the_feedback():
    from app.phases.research.site.site_analysis import build_site_graph
    from tests.site_fakes import SITE, sun_only_model

    model = sun_only_model()
    model.prompts.clear()
    graph = build_site_graph(model, checkpointer=InMemorySaver())
    rerun: Any = {"site": SITE, "supervisor_feedback": [item("site_analysis", "check the zoning")]}
    await graph.ainvoke(rerun, {"configurable": {"thread_id": "t-site"}})  # pauses for the expert
    first_prompt = " ".join(str(m.content) for m in model.prompts[0])
    assert "check the zoning" in first_prompt


async def test_the_feedback_model_adds_one_message_only_on_a_rerun():
    llm = CapturingClassifier()
    assert with_feedback_model(llm, None) is llm and with_feedback_model(llm, []) is llm
    wrapped = with_feedback_model(llm, [item("competitors", "cover gyms")])
    from langchain_core.messages import HumanMessage

    await wrapped.with_structured_output(dict).ainvoke([HumanMessage(content="Classify.")])
    assert llm.prompts[0].startswith("Classify.\n") and "cover gyms" in llm.prompts[0]
