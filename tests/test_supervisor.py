"""Supervisor (plan B6, spec 6.6) on the research flow, with fake agents and a scripted
reviewer: what reruns, the blame rules, the stop rule and the expert step."""

from __future__ import annotations

from collections import Counter

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.phases.research.flow import (
    INPUT_KEY,
    AgentSpec,
    entry_agents,
    feedback_for,
    last_agents,
    rerun_set,
    skip_if_unchanged,
    validate_flow,
    waits_for,
)
from app.phases.research.graph import FLOW
from app.phases.research.supervisor.blame import Finding, resolve
from app.phases.research.supervisor.checks import (
    citation_check,
    coverage_check,
    evidence_check,
)
from app.phases.research.supervisor.issues import index_facts
from app.phases.research.supervisor.reviewer import build_prompt
from app.phases.research.supervisor.supervisor import Supervisor
from app.shared.evidence import check_evidence
from tests.supervisor_fakes import FakeAgents, ScriptedReviewer, build_fake_graph, fact

INPUTS = {"site": {"lat": 31.2, "lng": 29.9}, "business_types": ["cafe"]}


def competitors_out(feedback=None, n=1):
    return {
        "summary": f"6 cafes nearby (run {n})",
        "facts": [fact("cafes within 500 m", 6)],
        "business_types": ["cafe"],
    }


async def run_graph(agents: FakeAgents, reviewer, *, max_rounds=2):
    outputs = {"competitors": competitors_out, **agents.outputs}
    agents.outputs = outputs
    sup = Supervisor(FLOW, reviewer=reviewer, max_rounds=max_rounds)
    graph = build_fake_graph(agents, sup, checkpointer=InMemorySaver())
    config: RunnableConfig = {"configurable": {"thread_id": "t1"}}
    result = await graph.ainvoke({"concept_id": "c1", INPUT_KEY: INPUTS}, config)
    return graph, config, result


# ------------------------------------------------------------------ the flow as data


def test_flow_shape():
    validate_flow(FLOW)
    assert entry_agents(FLOW) == ["site_analysis", "market_research", "competitors"]
    assert last_agents(FLOW) == ["gap_analysis"]
    # Gap reads Competitors too, but waiting for Segments (after Competitors) is enough
    assert waits_for(FLOW, "gap_analysis") == ["market_research", "segments", "site_analysis"]
    assert waits_for(FLOW, "segments") == ["competitors"]


@pytest.mark.parametrize(
    ("blamed", "reruns"),
    [
        ("site_analysis", ["site_analysis", "gap_analysis"]),
        ("market_research", ["market_research", "gap_analysis"]),
        ("competitors", ["competitors", "segments", "gap_analysis"]),
        ("segments", ["segments", "gap_analysis"]),
        ("gap_analysis", ["gap_analysis"]),
    ],
)
def test_rerun_table(blamed, reruns):
    assert rerun_set(FLOW, [blamed]) == reruns


def test_bad_flows_are_refused():
    with pytest.raises(ValueError, match="no agent writes"):
        validate_flow([AgentSpec("a", "a", ("nope",))])
    with pytest.raises(ValueError, match="loop"):
        validate_flow([AgentSpec("a", "a", ("b",)), AgentSpec("b", "b", ("a",))])


# ------------------------------------------------------------------ the wrapper


async def test_wrapper_skips_only_when_nothing_changed():
    calls = Counter()

    async def run(state, config):
        calls["a"] += 1
        return {"a_out": {"facts": []}}

    node = skip_if_unchanged(AgentSpec("a", "a_out", (INPUT_KEY,)), run)
    first = await node({INPUT_KEY: {"x": 1}}, {})
    state = {INPUT_KEY: {"x": 1}, **first}
    assert await node(state, {}) == {}  # same inputs, not flagged: skipped
    await node({**state, "flagged": ["a"]}, {})  # flagged: runs
    await node({**state, INPUT_KEY: {"x": 2}}, {})  # inputs changed: runs
    assert calls["a"] == 3


async def test_wrapper_gives_only_this_rounds_feedback():
    seen = []

    async def run(state, config):
        seen.append(feedback_for(state, "a"))
        return {}

    node = skip_if_unchanged(AgentSpec("a", "a_out", (INPUT_KEY,)), run)
    await node(
        {
            INPUT_KEY: {},
            "flagged": ["a"],
            "rerun_round": 2,
            "supervisor_feedback": [
                {"round": 1, "agent": "a", "issue": "old"},
                {"round": 2, "agent": "b", "issue": "not mine"},
                {"round": 2, "agent": "a", "issue": "now"},
            ],
        },
        {},
    )
    assert [f["issue"] for f in seen[0]] == ["now"]


# ------------------------------------------------------------------ code checks


def state_with(**outputs):
    return {INPUT_KEY: INPUTS, **outputs}


def test_evidence_check_blames_the_fact_owner():
    state = state_with(
        gaps={"facts": [fact("gap", "x", evidence=False)]}, competitors=competitors_out()
    )
    index = index_facts(state, FLOW)
    issues = evidence_check(state, FLOW, index)
    assert [(i.agent, i.facts_involved) for i in issues] == [("gap_analysis", ["gaps.f0"])]
    assert check_evidence(state["gaps"]) == [("facts[0]", "no evidence")]


def test_coverage_check_blames_competitors():
    state = state_with(competitors={"facts": [fact("restaurants", 3)]})
    issues = coverage_check()(state, FLOW, index_facts(state, FLOW))
    assert [i.agent for i in issues] == ["competitors"]


def test_citation_check_catches_a_made_up_citation():
    good = fact("gap: specialty cafe", True) | {"cites": ["competitors.f0"]}
    bad = fact("gap: gym", True) | {"cites": ["no such fact"]}
    state = state_with(competitors=competitors_out(), gaps={"facts": [good, bad]})
    issues = citation_check()(state, FLOW, index_facts(state, FLOW))
    assert [(i.agent, i.facts_involved) for i in issues] == [("gap_analysis", ["gaps.f1"])]


# ------------------------------------------------------------------ blame rules


def blame_state():
    return state_with(
        site_analysis={"facts": [fact("main road", "Corniche")]},
        market={"facts": [fact("main road", "Fouad St")]},
        competitors=competitors_out(),
        gaps={"facts": [fact("no cafes nearby", True)]},
    )


def test_later_agent_is_blamed_when_the_llm_gives_no_reason():
    state = blame_state()
    index = index_facts(state, FLOW)
    f = Finding(
        "competitors", "gap says no cafes, competitors found 6", ["gaps.f0", "competitors.f0"]
    )
    issues, esc = resolve([f], FLOW, index)
    assert [i.agent for i in issues] == ["gap_analysis"] and not esc


def test_llm_may_blame_the_earlier_agent_with_an_evidence_reason():
    index = index_facts(blame_state(), FLOW)
    f = Finding(
        "competitors",
        "...",
        ["gaps.f0", "competitors.f0"],
        evidence_reason="the 6 cafes are all permanently closed per their source",
    )
    issues, _ = resolve([f], FLOW, index)
    assert [i.agent for i in issues] == ["competitors"]


def test_parallel_contradiction_without_reason_escalates():
    index = index_facts(blame_state(), FLOW)
    f = Finding("site_analysis", "different main road", ["site_analysis.f0", "market.f0"])
    issues, esc = resolve([f], FLOW, index)
    assert not issues and esc[0].candidates == ["market_research", "site_analysis"]


def test_made_up_fact_ids_and_non_owners_are_rejected():
    index = index_facts(blame_state(), FLOW)
    ghost = Finding("gap_analysis", "...", ["gaps.f99"])
    wrong_owner = Finding("site_analysis", "...", ["gaps.f0"])
    issues, _ = resolve([ghost, wrong_owner], FLOW, index)
    assert [i.agent for i in issues] == ["gap_analysis"]  # only the real fact, its owner


def test_prompt_is_built_from_the_flow_and_fact_ids():
    state = blame_state()
    prompt = build_prompt(state, FLOW, index_facts(state, FLOW))
    assert "gap_analysis: read [inputs, site_analysis, market, segments, competitors]" in prompt
    assert "`competitors.f0` (competitors) cafes within 500 m: 6" in prompt
    assert "{flow}" not in prompt and "{facts}" not in prompt


# ------------------------------------------------------------------ the whole loop


async def test_clean_run_reviews_once_and_finishes():
    agents, reviewer = FakeAgents(), ScriptedReviewer([])
    _, _, result = await run_graph(agents, reviewer)
    assert all(n == 1 for n in agents.calls.values()) and len(agents.calls) == 5
    assert result["supervisor_review"] == {"decision": "finish", "rounds": 0, "open_issues": []}


async def test_a_fact_without_evidence_triggers_a_rerun():
    def gaps(feedback, n):  # fixes itself once it gets feedback
        return {"facts": [fact("gap", "x", evidence=bool(feedback))]}

    agents, reviewer = FakeAgents({"gap_analysis": gaps}), ScriptedReviewer([])
    _, _, result = await run_graph(agents, reviewer)
    assert agents.calls["gap_analysis"] == 2 and agents.calls["site_analysis"] == 1
    assert agents.feedback["gap_analysis"][1][0]["kind"] == "missing_evidence"
    assert result["supervisor_review"]["rounds"] == 1
    assert reviewer.calls == 1  # the LLM was skipped while a code check failed


async def test_a_competitors_issue_reruns_competitors_segments_and_gap_only():
    finding = Finding("competitors", "cafe count looks wrong", ["competitors.f0"])
    agents, reviewer = FakeAgents(), ScriptedReviewer([finding], [])
    _, _, result = await run_graph(agents, reviewer)
    assert agents.calls == Counter(
        site_analysis=1, market_research=1, competitors=2, segments=2, gap_analysis=2
    )
    assert result["supervisor_review"]["rounds"] == 1


async def test_a_gap_issue_reruns_only_gap():
    finding = Finding("competitors", "gap ignores competitors", ["gaps.f0", "competitors.f0"])
    agents, reviewer = FakeAgents(), ScriptedReviewer([finding], [])
    await run_graph(agents, reviewer)
    assert agents.calls["gap_analysis"] == 2  # blamed by the "later agent" rule
    assert sum(agents.calls.values()) == 6


async def test_stop_rule_holds_at_two_rounds():
    finding = Finding("gap_analysis", "still wrong", ["gaps.f0"])
    agents, reviewer = FakeAgents(), ScriptedReviewer([finding])  # never satisfied
    _, _, result = await run_graph(agents, reviewer)
    review = result["supervisor_review"]
    assert review["rounds"] == 2 and review["decision"] == "finish"
    assert review["open_issues"] == ["gap_analysis: still wrong"]
    assert agents.calls["gap_analysis"] == 3 and reviewer.calls == 3


async def test_parallel_contradiction_asks_the_expert_then_reruns_their_pick():
    outputs = {
        "site_analysis": {"facts": [fact("main road", "Corniche")]},
        "market_research": lambda fb, n: {
            "facts": [fact("main road", "Fouad St" if n == 1 else "Corniche")]
        },
    }
    finding = Finding("site_analysis", "different main road", ["site_analysis.f0", "market.f0"])
    agents, reviewer = FakeAgents(outputs), ScriptedReviewer([finding], [])
    graph, config, result = await run_graph(agents, reviewer)

    paused = result["__interrupt__"][0].value
    esc = paused["escalations"][0]["escalation"]
    assert paused["agent"] == "supervisor"
    assert esc["choices"] == ["market_research", "site_analysis", "both are right"]

    answer = {"answers": [{"escalation_id": esc["escalation_id"], "answer": "market_research"}]}
    result = await graph.ainvoke(Command(resume=answer), config)
    assert agents.calls["market_research"] == 2 and agents.calls["site_analysis"] == 1
    assert agents.calls["gap_analysis"] == 2
    assert result["supervisor_review"] == {"decision": "finish", "rounds": 1, "open_issues": []}


async def test_expert_says_both_are_right_finishes_without_rerun():
    finding = Finding("site_analysis", "different", ["site_analysis.f0", "market.f0"])
    agents, reviewer = FakeAgents(), ScriptedReviewer([finding])
    graph, config, result = await run_graph(agents, reviewer)
    esc = result["__interrupt__"][0].value["escalations"][0]["escalation"]
    answer = {"answers": [{"escalation_id": esc["escalation_id"], "answer": "both are right"}]}
    result = await graph.ainvoke(Command(resume=answer), config)
    assert all(n == 1 for n in agents.calls.values())
    assert result["supervisor_review"]["rounds"] == 0


def test_research_graph_has_the_review_loop():
    from app.phases.research.graph import build_research_graph

    graph = build_research_graph().get_graph()
    edges = {(e.source, e.target) for e in graph.edges}
    assert {"supervisor", "restart", "supervisor_decide", "supervisor_ask"} <= set(graph.nodes)
    assert ("supervisor", "restart") in edges and ("supervisor", "finish") in edges
    assert {("restart", "site_analysis"), ("restart", "competitors")} <= edges
    assert ("competitors", "segments") in edges


# ------------------------------------------------------------------ real output shapes


def sourced(value, source="https://maps.google.com/?cid=1"):
    """A research_result SourcedValue (Competitors and Segments use these, with no label)."""
    return {
        "value": value,
        "source": source,
        "retrieved_at": "2026-12-10",
        "method": "google_places",
        "confidence": 0.9,
        "kind": "fact",
    }


def real_competitors(rating_source="https://maps.google.com/?cid=1"):
    """The CompetitorsOutput shape: facts deep inside, no fact numbers, no labels."""
    return {
        "by_business_type": [
            {
                "business_type": "cafe",
                "competitors": [
                    {
                        "name": "Cafe One",
                        "kind": "direct",
                        "location": {"lat": 30.0, "lng": 31.0, "address": None},
                        "rating": sourced(4.3, rating_source),
                        "review_count": sourced(120),
                        "price_level": None,
                        "review_themes": [],
                        "popular_times": sourced("busy evenings"),
                        "promise": sourced("quick coffee"),
                        "history": sourced("opened 2019"),
                        "barriers": [],
                        "swot": {
                            "strengths": [],
                            "weaknesses": [],
                            "opportunities": [],
                            "threats": [],
                        },
                    }
                ],
            }
        ]
    }


def test_facts_are_found_and_numbered_in_the_competitors_shape():
    state = state_with(competitors=real_competitors())
    index = index_facts(state, FLOW)
    assert len(index) == 5  # rating, review_count, popular_times, promise, history
    rating = index["competitors.f0"]
    assert rating.agent == "competitors" and rating.label == "Cafe One: rating"
    assert rating.path == "by_business_type[0].competitors[0].rating"
    assert evidence_check(state, FLOW, index) == []
    assert coverage_check()(state, FLOW, index) == []


def test_a_sourced_value_without_source_is_missing_evidence():
    state = state_with(competitors=real_competitors(rating_source=""))
    issues = evidence_check(state, FLOW, index_facts(state, FLOW))
    assert [(i.agent, i.facts_involved) for i in issues] == [("competitors", ["competitors.f0"])]


def test_prompt_lists_sourced_values_with_their_made_up_label():
    state = state_with(competitors=real_competitors())
    prompt = build_prompt(state, FLOW, index_facts(state, FLOW))
    assert "`competitors.f0` (competitors) Cafe One: rating: 4.3 [fact, google_places:" in prompt
