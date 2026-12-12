"""Supervisor (plan B6, spec 6.6) on the research flow, with fake agents and a scripted
reviewer: the flow as data, the code checks, the blame rules, the two review passes, the rerun
as a test of the blame, the stop rule, the expert step and the recommendations."""

from __future__ import annotations

from collections import Counter
from typing import Any

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.phases.research.feedback import feedback_for
from app.phases.research.flow import (
    INPUT_KEY,
    AgentSpec,
    entry_agents,
    last_agents,
    rerun_set,
    skip_if_unchanged,
    validate_flow,
    waits_for,
)
from app.phases.research.graph import FLOW
from app.phases.research.supervisor.blame import Finding, resolve
from app.phases.research.supervisor.checks import (
    answer_check,
    citation_check,
    coverage_check,
    evidence_check,
    type_key,
)
from app.phases.research.supervisor.issues import Issue, index_facts
from app.phases.research.supervisor.recommend import Pick, build, opportunities
from app.phases.research.supervisor.reviewer import (
    MAX_VALUE_CHARS,
    build_prompt,
    build_verify_prompt,
    describe_items,
)
from app.phases.research.supervisor.supervisor import Supervisor
from app.shared.evidence import check_evidence, is_placeholder
from tests.supervisor_fakes import (
    FakeAgents,
    FixedRecommender,
    ScriptedReviewer,
    build_fake_graph,
    fact,
)

MAPS = "https://maps.google.com/?cid=1"
MARKET_URL = "https://market.example/cafes"
INPUTS = {"site": {"lat": 31.2, "lng": 29.9}, "business_types": ["cafe"]}


def sourced(value, source=MAPS, *, confidence=0.9, kind="fact", method="google_places"):
    """A research_result SourcedValue (Competitors uses these, with no label)."""
    return {
        "value": value,
        "source": source,
        "retrieved_at": "2026-12-10",
        "method": method,
        "confidence": confidence,
        "kind": kind,
    }


def placeholder(label):
    """What Competitors' unavailable() writes when it found nothing."""
    return sourced(
        f"{label} not available from collected evidence.",
        "expert",
        confidence=0.0,
        kind="assumption",
        method="expert_answer",
    )


def competitor(name, **fields):
    return {
        "name": name,
        "kind": "direct",
        "location": {"lat": 30.0, "lng": 31.0},
        "rating": sourced(4.3),
        "review_count": sourced(120),
        "promise": placeholder("Promise"),
        **fields,
    }


def competitors_out(groups=(("cafe", ("Cafe One",)),)):
    return {
        "by_business_type": [
            {"business_type": t, "competitors": [competitor(n) for n in names]}
            for t, names in groups
        ]
    }


def market_out(value="high"):
    return {
        "summary": "Cafe demand is high.",
        "facts": [fact("cafe demand", value, ref=MARKET_URL)],
    }


def opportunity(business_type="cafe", concept="Quiet work cafe", refs=(MARKET_URL, MAPS)):
    evidence = [fact(f"evidence {r}", "x", ref=r) for r in refs]

    def score():
        return {"score": 3, "reason": "r", "evidence": evidence}

    return {
        "rank": 1,
        "business_type": business_type,
        "concept": concept,
        "situation": "saturated",
        "origin": "user",
        "reason": "slow service nearby",
        "demand": score(),
        "competition": score(),
        "fit": score(),
        "total": 9,
    }


def gaps_out(*opps, not_suitable=()):
    return {
        "summary": "1 opportunity.",
        "opportunities": list(opps) or [opportunity()],
        "not_suitable": list(not_suitable),
        "dropped": [],
    }


def clean_outputs() -> dict[str, Any]:
    return {
        "market_research": market_out(),
        "competitors": competitors_out(),
        "gap_analysis": gaps_out(),
    }


def state_with(**outputs):
    base = {INPUT_KEY: INPUTS, "market": market_out(), "competitors": competitors_out()}
    return {**base, **outputs}


async def run_graph(agents: FakeAgents, reviewer, *, recommender=None, max_rounds=2):
    agents.outputs = {**clean_outputs(), **agents.outputs}
    sup = Supervisor(
        FLOW,
        reviewer=reviewer,
        recommender=recommender or FixedRecommender(),
        max_rounds=max_rounds,
    )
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


# ------------------------------------------------------------------ the items


def test_items_of_every_output_shape_are_found():
    segments = {
        "audience": {
            "summary": "Young families.",
            "age_groups": [
                {
                    "label": "25-34",
                    "statements": [
                        {
                            "text": "Many young couples",
                            "kind": "inference",
                            "based_on": ["P1"],
                            "confidence": "medium",
                        }
                    ],
                }
            ],
        },
        "class_lean": {"class_id": 3, "category": "middle", "confidence": "high", "units_used": 9},
    }
    state = state_with(segments=segments, gaps=gaps_out())
    index = index_facts(state, FLOW)
    kinds = {fid: (i.kind, i.label) for fid, i in index.items()}
    assert kinds["market.f0"] == ("fact", "cafe demand")
    assert kinds["competitors.f0"] == ("sourced", "Cafe One: rating")
    assert ("claim", "25-34") in kinds.values() and ("claim", "class lean") in kinds.values()
    gap = index["gaps.f0"]
    assert gap.kind == "claim" and gap.label == "Quiet work cafe"
    # the facts an opportunity cites are copies: they are not Gap's own items
    assert [i for i in index if i.startswith("gaps.")] == ["gaps.f0"]
    # ... and they are traced to the earlier agents' items with the same source
    assert "market.f0" in gap.cites and "competitors.f0" in gap.cites


def test_placeholders_are_not_items():
    assert is_placeholder(placeholder("Promise")) and not is_placeholder(sourced(4.3))
    index = index_facts(state_with(), FLOW)
    assert [i.label for i in index.values() if i.agent == "competitors"] == [
        "Cafe One: rating",
        "Cafe One: review_count",
    ]


# ------------------------------------------------------------------ code checks


def test_evidence_check_blames_the_owner():
    state = state_with(site_analysis={"facts": [fact("road", "x", evidence=False)]})
    issues = evidence_check(state, FLOW, index_facts(state, FLOW))
    assert [(i.agent, i.facts_involved) for i in issues] == [
        ("site_analysis", ["site_analysis.f0"])
    ]
    assert check_evidence(state["site_analysis"]) == [("facts[0]", "no evidence")]


def test_an_expert_fact_needs_its_escalation():
    bare = fact("rent", 900, ref="expert")
    bare["evidence"]["fact_type"] = "expert"
    state = state_with(market={"facts": [bare]})
    assert [i.agent for i in evidence_check(state, FLOW, index_facts(state, FLOW))] == [
        "market_research"
    ]


def test_a_sourced_value_without_source_is_missing_evidence():
    out = competitors_out()
    out["by_business_type"][0]["competitors"][0]["rating"] = sourced(4.3, source="")
    state = state_with(competitors=out)
    issues = evidence_check(state, FLOW, index_facts(state, FLOW))
    assert [(i.agent, i.facts_involved) for i in issues] == [("competitors", ["competitors.f0"])]


def coverage(state):
    return coverage_check()(state, FLOW, index_facts(state, FLOW))


def test_a_name_does_not_cover_a_business_type():
    state = state_with(
        **{INPUT_KEY: {**INPUTS, "business_types": ["cafe", "gym"]}},
        competitors=competitors_out((("cafe", ("Gym Juice Cafe",)),)),
    )
    issues = coverage(state)
    assert len(issues) == 1 and "gym" in issues[0].issue and issues[0].agent == "competitors"


def test_case_accents_and_expert_answers_count_as_covered():
    assert type_key(" Café ") == type_key("cafe") == type_key("Cafes") == "cafe"
    assert type_key("padel courts") == type_key("Padel Court")
    assert type_key("fitness") == "fitness"  # "ss" is not a plural
    accented = state_with(**{INPUT_KEY: {**INPUTS, "business_types": ["Café"]}})
    assert coverage(accented) == []
    answered = state_with(
        competitors=competitors_out(()),
        competitor_expert_answers=[{"business_type": "Cafe", "answer": "None nearby"}],
    )
    assert coverage(answered) == []
    assert [i.kind for i in coverage(state_with(competitors=competitors_out(())))] == [
        "not_covered"
    ]


def test_gap_must_answer_every_covered_type():
    check = answer_check()
    no_answer = state_with(gaps=gaps_out(opportunity(business_type="bakery")))
    issues = check(no_answer, FLOW, index_facts(no_answer, FLOW))
    assert [(i.agent, i.kind) for i in issues] == [("gap_analysis", "not_covered")]
    verdict = state_with(
        gaps={
            **gaps_out(),
            "opportunities": [],
            "not_suitable": [
                {"business_type": "Cafe", "reason": "r", "evidence": [fact("x", 1, ref=MARKET_URL)]}
            ],
        }
    )
    assert check(verdict, FLOW, index_facts(verdict, FLOW)) == []
    # Competitors didn't cover it: fix the cause first, Gap reruns after it anyway
    uncovered = state_with(competitors=competitors_out(()), gaps=gaps_out(opportunity("bakery")))
    assert check(uncovered, FLOW, index_facts(uncovered, FLOW)) == []


def test_citation_check_catches_a_made_up_citation():
    good = state_with(gaps=gaps_out())
    assert citation_check(good, FLOW, index_facts(good, FLOW)) == []
    made_up = state_with(gaps=gaps_out(opportunity(refs=("https://nowhere.example/x",))))
    issues = citation_check(made_up, FLOW, index_facts(made_up, FLOW))
    assert [(i.agent, i.kind, i.facts_involved) for i in issues] == [
        ("gap_analysis", "unknown_citation", ["gaps.f0"])
    ]


def test_computed_and_place_id_citations_are_real():
    computed = fact("cafe: 6 within 800 m", "6", ref="gap.evidence.inventory")
    computed["evidence"]["fact_type"] = "computable"
    computed["evidence"]["source"]["kind"] = "function"
    review = fact("1-star review", "slow", ref="Google Places API (New): place_id ChIJ123")
    opp = opportunity()
    opp["competition"]["evidence"] = [computed, review]
    state = state_with(
        gaps=gaps_out(opp), competitor_places={"businesses": [{"place_id": "ChIJ123"}]}
    )
    assert citation_check(state, FLOW, index_facts(state, FLOW)) == []


# ------------------------------------------------------------------ blame rules


def blame_state():
    return state_with(
        site_analysis={"facts": [fact("main road", "Corniche")]},
        market={"facts": [fact("main road", "Fouad St")]},
        gaps=gaps_out(),
    )


def test_contradiction_blames_the_later_agent_without_a_reason():
    index = index_facts(blame_state(), FLOW)
    f = Finding("competitors", "gap ignores the cafes", ["gaps.f0", "competitors.f0"])
    issues, esc = resolve([f], FLOW, index)
    assert [i.agent for i in issues] == ["gap_analysis"] and not esc


def test_llm_may_blame_the_earlier_agent_with_an_evidence_reason():
    index = index_facts(blame_state(), FLOW)
    f = Finding(
        "competitors",
        "...",
        ["gaps.f0", "competitors.f0"],
        evidence_reason="the cafes are all permanently closed per their source",
    )
    assert [i.agent for i in resolve([f], FLOW, index)[0]] == ["competitors"]


def test_built_on_a_wrong_fact_blames_the_cause():
    index = index_facts(blame_state(), FLOW)
    f = Finding(
        "gap_analysis",
        "the opportunity rests on a wrong rating",
        ["gaps.f0", "competitors.f0"],
        kind="built_on_wrong_fact",
    )
    issues, _ = resolve([f], FLOW, index)
    assert [(i.agent, i.kind) for i in issues] == [("competitors", "built_on_wrong_fact")]


def test_parallel_contradiction_without_reason_escalates():
    index = index_facts(blame_state(), FLOW)
    f = Finding("site_analysis", "different main road", ["site_analysis.f0", "market.f0"])
    issues, esc = resolve([f], FLOW, index)
    assert not issues and esc[0].candidates == ["market_research", "site_analysis"]


def test_made_up_ids_and_non_owners_are_rejected():
    index = index_facts(blame_state(), FLOW)
    ghost = Finding("gap_analysis", "...", ["gaps.f99"])
    wrong_owner = Finding("site_analysis", "...", ["gaps.f0"])
    issues, _ = resolve([ghost, wrong_owner], FLOW, index)
    assert [i.agent for i in issues] == ["gap_analysis"]  # only the real item, its owner


# ------------------------------------------------------------------ the prompts


def test_prompt_is_built_from_the_flow_and_item_ids():
    state = blame_state()
    prompt = build_prompt(state, FLOW, index_facts(state, FLOW))
    assert "gap_analysis: read [inputs, site_analysis, market, competitors" in prompt
    assert "- Cafe One (competitors): rating 4.3 [`competitors.f0`, fact, google_places]" in prompt
    assert "`gaps.f0` (gap_analysis) Quiet work cafe: opportunity #1" in prompt
    assert "[cites: " in prompt and "{flow}" not in prompt and "{facts}" not in prompt
    assert "not available" not in prompt  # placeholders are gone


def test_long_values_are_cut_and_competitors_are_grouped():
    history = sourced("opened " + "x" * 400)
    many = competitors_out((("cafe", tuple(f"Cafe {i}" for i in range(20))),))
    for c in many["by_business_type"][0]["competitors"]:
        c["history"] = history
    index = index_facts(state_with(competitors=many), FLOW)
    text = describe_items({k: v for k, v in index.items() if v.agent == "competitors"})
    assert len(text.splitlines()) == 20  # one line per competitor, not one per value
    assert "x" * (MAX_VALUE_CHARS + 1) not in text


def test_verify_prompt_shows_only_the_problem_and_its_candidates():
    index = index_facts(blame_state(), FLOW)
    issue = Issue("competitors", "rating is wrong", "contradiction", ["competitors.f0"])
    prompt = build_verify_prompt(FLOW, index, [issue], ["gaps.f0"])
    assert "- competitors (contradiction): rating is wrong" in prompt
    assert "`gaps.f0`" in prompt and "market.f0" not in prompt.split("## Later items")[0]


# ------------------------------------------------------------------ the whole loop


async def test_clean_run_reviews_once_and_finishes():
    agents, reviewer = FakeAgents(), ScriptedReviewer([])
    recommender = FixedRecommender([{"business_type": "cafe"}])
    _, _, result = await run_graph(agents, reviewer, recommender=recommender)
    assert all(n == 1 for n in agents.calls.values()) and len(agents.calls) == 5
    assert result["supervisor_review"] == {"decision": "finish", "rounds": 0, "open_issues": []}
    assert result["recommended_business_types"] == [{"business_type": "cafe"}]
    assert reviewer.calls == 1


async def test_a_fact_without_evidence_reruns_its_agent_without_the_llm():
    def site(feedback, n):  # fixes itself once it gets feedback
        return {"facts": [fact("road", "x", evidence=bool(feedback))]}

    agents, reviewer = FakeAgents({"site_analysis": site}), ScriptedReviewer([])
    _, _, result = await run_graph(agents, reviewer)
    assert agents.calls["site_analysis"] == 2 and agents.calls["market_research"] == 1
    item = agents.feedback["site_analysis"][1][0]
    assert item["kind"] == "missing_evidence"
    # the agent gets its item by label and path, not only the Supervisor's ID
    assert item["facts"] == [{"id": "site_analysis.f0", "label": "road", "path": "facts[0]"}]
    assert result["supervisor_review"]["rounds"] == 1
    assert reviewer.calls == 1  # the LLM was skipped while a code check failed
    assert [h["outcome"] for h in result["supervisor_history"] if "outcome" in h] == ["fixed"]


async def test_a_competitors_issue_reruns_competitors_segments_and_gap_only():
    finding = Finding("competitors", "rating looks wrong", ["competitors.f0"])
    agents, reviewer = FakeAgents(), ScriptedReviewer([finding], [])
    _, _, result = await run_graph(agents, reviewer)
    assert agents.calls == Counter(
        site_analysis=1, market_research=1, competitors=2, segments=2, gap_analysis=2
    )
    assert result["supervisor_review"]["rounds"] == 1


async def test_second_pass_tells_the_later_agent_that_cited_the_wrong_fact():
    finding = Finding("competitors", "rating is wrong", ["competitors.f0"])
    agents, reviewer = FakeAgents(), ScriptedReviewer([finding], [])
    await run_graph(agents, reviewer)
    assert reviewer.verified == [["gaps.f0"]]  # the opportunity cites the wrong rating
    told = agents.feedback["gap_analysis"][1]
    assert [i["kind"] for i in told] == ["uses_wrong_fact"]
    assert "Cafe One: rating" in told[0]["issue"]


async def test_second_pass_can_clear_a_candidate():
    finding = Finding("competitors", "rating is wrong", ["competitors.f0"])
    agents, reviewer = FakeAgents(), ScriptedReviewer([finding], [], affected=[])
    await run_graph(agents, reviewer)
    assert agents.feedback["gap_analysis"][1] == []  # reruns on the new input, no feedback


async def test_a_problem_still_there_after_its_rerun_is_not_sent_again():
    finding = Finding("gap_analysis", "still wrong", ["gaps.f0"], kind="unsupported")
    agents, reviewer = FakeAgents(), ScriptedReviewer([finding])  # never satisfied
    _, _, result = await run_graph(agents, reviewer)
    review = result["supervisor_review"]
    assert agents.calls["gap_analysis"] == 2  # one rerun, then it is a known open issue
    assert review == {
        "decision": "finish",
        "rounds": 1,
        "open_issues": ["gap_analysis: still wrong"],
    }
    outcomes = [h for h in result["supervisor_history"] if "outcome" in h]
    assert [o["outcome"] for o in outcomes] == ["still there"]


async def test_a_contradiction_the_rerun_did_not_fix_goes_to_the_expert():
    finding = Finding("competitors", "gap ignores the cafes", ["gaps.f0", "competitors.f0"])
    agents, reviewer = FakeAgents(), ScriptedReviewer([finding])
    _, _, result = await run_graph(agents, reviewer)
    assert agents.calls["gap_analysis"] == 2
    paused = result["__interrupt__"][0].value
    choices = paused["escalations"][0]["escalation"]["choices"]
    assert choices == ["Competitors is wrong", "Gap analysis is wrong", "Both are right"]


async def test_stop_rule_holds_at_two_rounds():
    # a different problem every round, each on another agent's item
    reviewer = ScriptedReviewer(
        [Finding("site_analysis", "problem 1", ["site_analysis.f0"], kind="unsupported")],
        [Finding("market_research", "problem 2", ["market.f0"], kind="unsupported")],
        [Finding("site_analysis", "problem 3", ["site_analysis.f0"], kind="unsupported")],
    )
    agents = FakeAgents()
    _, _, result = await run_graph(agents, reviewer)
    review = result["supervisor_review"]
    assert review["rounds"] == 2 and review["decision"] == "finish"
    assert review["open_issues"] == ["site_analysis: problem 3"]
    assert agents.calls["site_analysis"] == 2 and agents.calls["market_research"] == 2
    assert reviewer.calls == 3


async def test_the_same_item_blamed_again_with_another_kind_is_still_there():
    """Seen in a real run: a contradiction about Segments' class lean in round 1 came back as
    "unsupported" in round 2. It is the same problem: not sent to the agent again."""
    first = Finding("gap_analysis", "says saturated", ["gaps.f0"], kind="contradiction")
    again = Finding("gap_analysis", "nothing backs saturated", ["gaps.f0"], kind="unsupported")
    agents, reviewer = FakeAgents(), ScriptedReviewer([first], [again])
    _, _, result = await run_graph(agents, reviewer)
    assert agents.calls["gap_analysis"] == 2  # one rerun only
    assert result["supervisor_review"]["open_issues"] == ["gap_analysis: nothing backs saturated"]
    outcomes = [h["outcome"] for h in result["supervisor_history"] if "outcome" in h]
    assert outcomes == ["still there"]


async def test_a_check_the_rerun_could_not_fix_does_not_block_the_llm_review():
    def site(feedback, n):  # never fixes its evidence
        return {"facts": [fact(f"road v{n}", n, evidence=False)]}

    contradiction = Finding("gap_analysis", "gap ignores the cafes", ["gaps.f0"])
    agents = FakeAgents({"site_analysis": site})
    reviewer = ScriptedReviewer([contradiction])
    recommender = FixedRecommender()
    _, _, result = await run_graph(agents, reviewer, recommender=recommender)
    open_issues = result["supervisor_review"]["open_issues"]
    assert agents.calls["site_analysis"] == 2  # sent once; still there, so not sent again
    assert reviewer.calls >= 1  # the LLM ran although the evidence check still fails
    assert any(i.startswith("site_analysis:") for i in open_issues)
    assert "gap_analysis: gap ignores the cafes" in open_issues
    assert recommender.seen == [open_issues]


async def test_parallel_contradiction_asks_the_expert_then_reruns_their_pick():
    outputs = {
        "site_analysis": {"facts": [fact("main road", "Corniche")]},
        "market_research": lambda fb, n: {
            "facts": [fact("main road", "Fouad St" if n == 1 else "Corniche", ref=MARKET_URL)]
        },
    }
    finding = Finding("site_analysis", "different main road", ["site_analysis.f0", "market.f0"])
    agents, reviewer = FakeAgents(outputs), ScriptedReviewer([finding], [])
    graph, config, result = await run_graph(agents, reviewer)

    paused = result["__interrupt__"][0].value
    esc = paused["escalations"][0]["escalation"]
    assert paused["agent"] == "supervisor"
    assert esc["choices"] == [
        "Market research is wrong",
        "Site analysis is wrong",
        "Both are right",
    ]

    answer = {"answers": [{"escalation_id": esc["escalation_id"], "answer": "market_research"}]}
    result = await graph.ainvoke(Command(resume=answer), config)
    assert agents.calls["market_research"] == 2 and agents.calls["site_analysis"] == 1
    assert agents.calls["gap_analysis"] == 2
    assert result["supervisor_review"] == {"decision": "finish", "rounds": 1, "open_issues": []}


async def test_expert_says_both_are_right_finishes_without_rerun():
    finding = Finding("site_analysis", "different", ["site_analysis.f0", "market.f0"])
    outputs = {"site_analysis": {"facts": [fact("main road", "Corniche")]}}
    agents, reviewer = FakeAgents(outputs), ScriptedReviewer([finding])
    graph, config, result = await run_graph(agents, reviewer)
    esc = result["__interrupt__"][0].value["escalations"][0]["escalation"]
    answer = {"answers": [{"escalation_id": esc["escalation_id"], "answer": "both are right"}]}
    result = await graph.ainvoke(Command(resume=answer), config)
    assert all(n == 1 for n in agents.calls.values())
    assert result["supervisor_review"]["rounds"] == 0


def test_research_graph_has_the_review_loop(monkeypatch):
    from pydantic import SecretStr

    from app.phases.research.graph import build_research_graph
    from app.shared.settings import settings

    # Building the graph creates the agents' models but never calls them. CI has no
    # OpenRouter key, and the client refuses to start without one: give it a fake key.
    monkeypatch.setattr(settings, "openrouter_api_key", SecretStr("test-key"))

    graph = build_research_graph().get_graph()
    edges = {(e.source, e.target) for e in graph.edges}
    nodes = {"supervisor", "restart", "supervisor_decide", "supervisor_ask", "supervisor_recommend"}
    assert nodes <= set(graph.nodes)
    assert ("supervisor", "restart") in edges and ("supervisor", "supervisor_recommend") in edges
    assert ("supervisor_recommend", "finish") in edges
    assert {("restart", "site_analysis"), ("restart", "competitors")} <= edges
    assert ("competitors", "segments") in edges


# ------------------------------------------------------------------ recommendations


def test_recommendations_pick_only_real_opportunities_one_per_type():
    second = {**opportunity(concept="Kids cafe"), "rank": 2}
    bakery = {**opportunity(business_type="bakery", concept="Bakery"), "rank": 3}
    options = opportunities({"gaps": gaps_out(opportunity(), second, bakery)})
    assert list(options) == ["O1", "O2", "O3"]
    recs = build(
        [
            Pick(opportunity="O9", reason="made up"),
            Pick(opportunity="O2", reason="kids"),
            Pick(opportunity="O1", reason="same type again"),
            Pick(opportunity="O3", reason="b"),
        ],
        options,
    )
    assert [(r["business_type"], r["reason"]) for r in recs] == [("cafe", "kids"), ("bakery", "b")]
    assert recs[0]["origin"] == "user"
    assert [f["label"] for f in recs[0]["evidence"]] == [
        f"evidence {MARKET_URL}",
        f"evidence {MAPS}",
    ]


async def test_llm_recommender_builds_its_prompt_and_checked_output():
    from app.phases.research.supervisor.recommend import LLMRecommender, RecommendOut
    from tests.conftest import FixedReplyModel

    model = FixedReplyModel(RecommendOut(picks=[Pick(opportunity="O1", reason="slow rivals")]))
    rec = LLMRecommender(model)  # type: ignore[arg-type]
    state = {"inputs": INPUTS, "gaps": gaps_out()}
    out = await rec.recommend(state, "- gap_analysis: 1 opportunity.", ["market: old data"])
    assert out[0]["business_type"] == "cafe" and out[0]["reason"] == "slow rivals"
    prompt = model.prompts[0]
    assert "O1: Quiet work cafe (cafe, saturated" in prompt
    assert "- market: old data" in prompt and "Business types: cafe" in prompt
    assert await rec.recommend({"inputs": INPUTS, "gaps": None}, "", []) == []


def test_agents_without_a_summary_are_marked_as_normal():
    from app.phases.research.supervisor.reviewer import NO_SUMMARY, describe_summaries

    state = state_with(segments={"audience": {"summary": "Young families."}})
    text = describe_summaries(state, FLOW)
    assert "- market_research: Cafe demand is high." in text
    assert "- segments: Young families." in text  # found one level down
    assert f"- competitors: {NO_SUMMARY}" in text  # Competitors never writes one


def test_real_gap_output_has_no_false_citation_problems():
    """Gap's own code (sheet -> reply -> check_and_rank) citing every kind of evidence it
    uses: site, market (with an expert answer), class lean, audience, competitor rating,
    weakness, low-star review (a place id with a space), place counts and the nearest place.
    The Supervisor must trace or accept every citation."""
    import copy

    from app.phases.research.gap.evidence import build_sheet
    from app.phases.research.gap.gap_analysis import (
        GapReply,
        NotSuitableReply,
        OpportunityReply,
        ScoreReply,
        check_and_rank,
    )
    from tests.test_gap_analysis import NOW, STATE

    state = copy.deepcopy(STATE)
    state["segments"]["audience"] = {
        "summary": "Families",
        "age_groups": [
            {
                "label": "25-34",
                "statements": [
                    {
                        "text": "Many young families",
                        "kind": "inference",
                        "based_on": ["P1"],
                        "confidence": "medium",
                    }
                ],
            }
        ],
        "gender": {"lean": "mixed", "statements": []},
        "household_types": [],
        "lifestyle_and_spending": [],
        "housing_fit": {"agreement": "agrees", "statements": []},
    }
    sheet = build_sheet(state, NOW)
    ids = list(sheet)
    assert {i[0] for i in ids} == set("SMLACWRN")  # every kind of evidence is in the sheet

    def score(*cites):
        return ScoreReply(score=4, reason="r", cites=list(cites))

    reply = GapReply(
        opportunities=[
            OpportunityReply(
                business_type="Cafes",
                concept="Quiet work cafe",
                situation="saturated",
                reason="r",
                place_types=["cafe"],
                demand=score(*[i for i in ids if i[0] in "SMLA"]),
                competition=score(*[i for i in ids if i[0] in "CWRN"]),
                fit=score(ids[0]),
            )
        ],
        not_suitable=[NotSuitableReply(business_type="cinema", reason="r", cites=["M1"])],
    )
    state["gaps"] = check_and_rank(reply, state, sheet, NOW)
    index = index_facts(state, FLOW)
    assert citation_check(state, FLOW, index) == []
    assert [i.agent for i in evidence_check(state, FLOW, index)] == []
    opp = next(i for i in index.values() if i.label == "Quiet work cafe")
    assert opp.untraced == [] and "competitors.f0" in opp.cites and "site_analysis.f0" in opp.cites


def test_a_review_cited_by_a_place_id_not_read_is_flagged():
    review = fact("1-star review", "slow", ref="Google Places API (New): place_id NOT READ")
    opp = opportunity()
    opp["competition"]["evidence"] = [review]
    state = state_with(gaps=gaps_out(opp), competitor_places={"businesses": [{"place_id": "x"}]})
    assert [i.kind for i in citation_check(state, FLOW, index_facts(state, FLOW))] == [
        "unknown_citation"
    ]


# ------------------------------------------------------------------ the expert's own answers

CLASS_ESC = "c1:research:segments:class_lean"


def segments_with_expert_class(feedback=None, n=1):
    """Like the real run: 0 housing units, so the expert named the class (class 5)."""
    named = "Class 3" if feedback else "Class 5"
    return {
        "class_lean": {
            "class_id": int(named[-1]),
            "category": "upper" if named == "Class 5" else "middle",
            "confidence": "high",
            "units_used": 0,
            "assumptions": [f"class given by the expert (escalation {CLASS_ESC})"],
        },
        "audience": {
            "summary": "Budget-friendly roadside customers.",
            "age_groups": [
                {
                    "label": "Budget-friendly roadside stops",
                    "statements": [
                        {
                            "text": "Most stops are budget-friendly",
                            "kind": "inference",
                            "based_on": ["P1"],
                            "confidence": "medium",
                        }
                    ],
                }
            ],
        },
    }


CLASS_PROBLEM = Finding(
    "segments",
    "Class 5 with 0 units contradicts the budget-friendly statements.",
    ["segments.f0", "segments.f1"],
    kind="contradiction",
)


def test_items_from_an_expert_answer_are_recognised():
    from app.phases.research.supervisor.issues import expert_answer_of

    expert_fact = fact("Zoning?", "Commercial", ref="c1:research:site_analysis:zoning")
    expert_fact["evidence"]["fact_type"] = "expert"
    state = state_with(
        site_analysis={"facts": [expert_fact, fact("road", "x")]},
        segments=segments_with_expert_class(),
        gaps=gaps_out(),
    )
    index = index_facts(state, FLOW)
    site = expert_answer_of(index["site_analysis.f0"])
    assert site is not None and (site.agent, site.field, site.current) == (
        "site_analysis",
        "zoning",
        "Commercial",
    )
    lean = expert_answer_of(index["segments.f0"])
    assert lean is not None and (lean.field, lean.current) == ("class_lean", "Class 5")
    assert expert_answer_of(index["site_analysis.f1"]) is None  # retrieved, not an answer
    assert expert_answer_of(index["segments.f1"]) is None  # the agent's own statement
    assert expert_answer_of(index["gaps.f0"]) is None  # a conclusion, even if it cites one


async def expert_step(answer: str):
    agents = FakeAgents({"segments": segments_with_expert_class})
    reviewer = ScriptedReviewer([CLASS_PROBLEM], [])
    graph, config, result = await run_graph(agents, reviewer)
    paused = result["__interrupt__"][0].value
    assert agents.calls["segments"] == 1  # asked instead of rerunning
    esc = paused["escalations"][0]
    assert esc["field"] == "class_lean"  # a new answer replaces the old one for Segments
    question = esc["escalation"]
    assert question["choices"] == ["Class 5", "A field check is needed", "Not sure"]
    assert question["escalation_id"] == "c1:research:supervisor:round0:class_lean"
    assert 'Your earlier answer was "Class 5"' in question["question"]
    reply = {"answers": [{"escalation_id": question["escalation_id"], "answer": answer}]}
    return agents, await graph.ainvoke(Command(resume=reply), config)


async def test_a_problem_with_the_experts_answer_is_asked_not_rerun_and_kept():
    agents, result = await expert_step("Class 5")
    assert agents.calls["segments"] == 1  # kept: nothing to rerun
    review = result["supervisor_review"]
    assert review["rounds"] == 0
    assert review["open_issues"] == [
        "segments: Class 5 with 0 units contradicts the budget-friendly statements. "
        "(The expert kept the answer 'Class 5'.)"
    ]


async def test_a_corrected_answer_reruns_the_agent():
    agents, result = await expert_step("Class 3")
    assert agents.calls["segments"] == 2 and agents.calls["gap_analysis"] == 2
    told = agents.feedback["segments"][1][0]
    assert told["kind"] == "expert_corrected"
    assert "changed the answer 'Class 5' to 'Class 3'" in told["issue"]
    assert result["supervisor_review"]["rounds"] == 1


async def test_the_expert_is_not_asked_twice_about_the_same_answer():
    gap_problem = Finding("gap_analysis", "gap ignores the cafes", ["gaps.f0"])
    agents = FakeAgents({"segments": segments_with_expert_class})
    reviewer = ScriptedReviewer([CLASS_PROBLEM, gap_problem], [CLASS_PROBLEM])
    graph, config, result = await run_graph(agents, reviewer)
    question = result["__interrupt__"][0].value["escalations"][0]["escalation"]
    reply = {"answers": [{"escalation_id": question["escalation_id"], "answer": "Class 5"}]}
    result = await graph.ainvoke(Command(resume=reply), config)
    assert "__interrupt__" not in result  # flagged again in round 1, not asked again
    assert agents.calls["gap_analysis"] == 2 and agents.calls["segments"] == 1
    open_issues = result["supervisor_review"]["open_issues"]
    assert any("kept the answer 'Class 5'" in i for i in open_issues)
    assert any(i.startswith("segments: Class 5 with 0 units") for i in open_issues)


async def test_in_the_last_round_a_problem_with_an_answer_is_left_open():
    agents = FakeAgents({"segments": segments_with_expert_class})
    _, _, result = await run_graph(agents, ScriptedReviewer([CLASS_PROBLEM]), max_rounds=0)
    assert "__interrupt__" not in result
    assert result["supervisor_review"]["open_issues"] == [
        "segments: Class 5 with 0 units contradicts the budget-friendly statements."
    ]
