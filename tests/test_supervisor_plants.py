"""The planted-error test of scripts/try_supervisor.py, without an LLM.

Code plants must be caught by the code checks alone. LLM plants (contradictions) must NOT be
caught by the code checks (so they really test the LLM review), and the scoring must give a
PASS only when the right agent is blamed about the planted item itself."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from app.phases.research.graph import FLOW
from app.phases.research.supervisor.blame import Finding
from app.phases.research.supervisor.issues import Issue, index_facts
from app.phases.research.supervisor.supervisor import Supervisor, Verdict
from scripts.try_supervisor import CODE_PLANTS, LLM_PLANTS, PLANTS, _report, caught_by, plant
from tests.supervisor_fakes import FixedRecommender, ScriptedReviewer, fact

MAPS = "https://maps.google.com/?cid=1"
MARKET_URL = "https://market.example/cafes"
SITE_URL = "https://osm.example/site"


def _sourced(value: Any) -> dict[str, Any]:
    return {
        "value": value,
        "source": MAPS,
        "retrieved_at": "2026-12-10",
        "method": "google_places",
        "confidence": 0.9,
        "kind": "fact",
    }


def _opportunity(btype: str, concept: str) -> dict[str, Any]:
    evidence = [fact("cafe demand", "high", ref=MARKET_URL), fact("Cafe One", "x", ref=MAPS)]
    score = {"score": 3, "reason": "r", "evidence": evidence}
    return {
        "rank": 1,
        "business_type": btype,
        "concept": concept,
        "situation": "saturated",
        "origin": "user",
        "reason": "slow service nearby",
        "demand": dict(score),
        "competition": dict(score),
        "fit": dict(score),
        "total": 9,
    }


def research_state() -> dict[str, Any]:
    """A small finished research run with no problems in it."""
    return {
        "concept_id": "c1",
        "inputs": {"site": {"lat": 31.2, "lng": 29.9}, "business_types": ["cafe", "bakery"]},
        "site_analysis": {
            "summary": "A plot near the corniche.",
            "facts": [fact("Zoning", "Mixed use", ref=SITE_URL)],
        },
        "market": {
            "summary": "Cafe demand is high.",
            "facts": [fact("cafe demand", "high", ref=MARKET_URL)],
        },
        "competitors": {
            "by_business_type": [
                {
                    "business_type": t,
                    "competitors": [
                        {
                            "name": name,
                            "kind": "direct",
                            "location": {"lat": 31.2, "lng": 29.9},
                            "rating": _sourced(4.3),
                            "review_count": _sourced(120),
                        }
                    ],
                }
                for t, name in (("cafe", "Cafe One"), ("bakery", "Bakery One"))
            ]
        },
        "segments": {
            "summary": "Middle-class families.",
            "by_business_type": [],
            "class_lean": {
                "class_id": 3,
                "category": "middle",
                "confidence": "high",
                "units_used": 9,
            },
        },
        "gaps": {
            "summary": "2 opportunities.",
            "opportunities": [
                _opportunity("cafe", "Quiet work cafe"),
                _opportunity("bakery", "Fresh bread corner"),
            ],
            "not_suitable": [],
            "dropped": [],
        },
    }


def supervisor(*findings: Finding) -> Supervisor:
    return Supervisor(
        FLOW, reviewer=ScriptedReviewer(list(findings)), recommender=FixedRecommender()
    )


async def test_the_clean_state_has_no_problems():
    verdict = await supervisor().review(research_state())
    assert not verdict.issues and not verdict.open_issues and not verdict.escalations


def test_every_plant_is_in_one_group():
    assert set(CODE_PLANTS) | set(LLM_PLANTS) == set(PLANTS)
    assert len(LLM_PLANTS) >= 5 and not set(CODE_PLANTS) & set(LLM_PLANTS)


@pytest.mark.parametrize("kind", CODE_PLANTS)
async def test_code_plants_are_caught_without_the_llm(kind):
    state = research_state()
    planted = plant(state, kind)
    assert planted.group == "code"
    verdict = await supervisor().review(copy.deepcopy(state))
    assert caught_by(verdict, planted, index_facts(state, FLOW)), kind


@pytest.mark.parametrize("computed_first", [1, 99])
async def test_fake_citation_skips_facts_computed_by_code(computed_first):
    """In a real run, Gap often cites a fact computed by code first (a count of places).
    citation_check does not trace those, so the plant must change a fact it does trace
    (99: every cited fact is computed, so the plant makes one look retrieved)."""
    state = research_state()
    for opp in state["gaps"]["opportunities"]:
        for score in ("demand", "competition", "fit"):
            for cited in opp[score]["evidence"][:computed_first]:
                cited["evidence"]["fact_type"] = "computable"
                cited["evidence"]["source"] = {
                    "kind": "function",
                    "ref": "count_places",
                    "title": None,
                }
    planted = plant(state, "fake-citation")
    verdict = await supervisor().review(copy.deepcopy(state))
    assert caught_by(verdict, planted, index_facts(state, FLOW))


@pytest.mark.parametrize("kind", LLM_PLANTS)
async def test_contradictions_are_not_caught_by_the_code_checks(kind):
    state = research_state()
    planted = plant(state, kind)
    assert planted.group == "llm" and planted.where
    verdict = await supervisor().review(copy.deepcopy(state))
    assert caught_by(verdict, planted, index_facts(state, FLOW)) is None, kind


def _planted_ids(state: dict[str, Any], planted: Any) -> list[str]:
    index = index_facts(state, FLOW)
    ids = [fid for fid, item in index.items() if (item.agent, item.path) in planted.where]
    assert ids, "the planted item must be in the index"
    return ids


async def test_contradiction_tests_run_the_llm_even_with_a_real_problem_left():
    """The script reviews contradictions with checks=(): the LLM runs even when the saved
    run still has a code-check problem."""
    state = research_state()
    state["site_analysis"]["facts"][0].pop("evidence")  # a real problem left in the run
    planted = plant(state, "market-vs-gap")
    ids = _planted_ids(state, planted)
    reviewer = ScriptedReviewer([Finding("gap_analysis", "Demand disagrees.", ids)])
    sup = Supervisor(FLOW, checks=(), reviewer=reviewer, recommender=FixedRecommender())
    verdict = await sup.review(copy.deepcopy(state))
    assert verdict.used_llm and caught_by(verdict, planted, index_facts(state, FLOW))


@pytest.mark.parametrize("kind", LLM_PLANTS)
async def test_a_right_finding_passes(kind):
    state = research_state()
    planted = plant(state, kind)
    ids = _planted_ids(state, planted)
    blamed = sorted(planted.agents)[-1]
    finding = Finding(blamed, "These two facts disagree.", ids, evidence_reason="")
    verdict = await supervisor(finding).review(copy.deepcopy(state))
    assert caught_by(verdict, planted, index_facts(state, FLOW)), kind


async def test_the_blame_rules_fix_a_wrong_agent_from_the_llm():
    """Only Gap's item is involved, so blaming Market is corrected to Gap by the code."""
    state = research_state()
    planted = plant(state, "gap-vs-competitors")
    ids = _planted_ids(state, planted)
    finding = Finding("market_research", "These disagree.", ids, evidence_reason="r")
    verdict = await supervisor(finding).review(copy.deepcopy(state))
    assert [i.agent for i in verdict.issues] == ["gap_analysis"]
    assert caught_by(verdict, planted, index_facts(state, FLOW))


@pytest.mark.parametrize("kind", ["gap-vs-competitors", "market-vs-gap", "site-vs-gap"])
def test_a_verdict_blaming_the_wrong_agent_fails(kind):
    state = research_state()
    planted = plant(state, kind)
    ids = _planted_ids(state, planted)
    wrong = Issue("market_research", "These disagree.", "contradiction", ids)
    verdict = Verdict(decision="rerun", issues=[wrong])
    assert caught_by(verdict, planted, index_facts(state, FLOW)) is None


def test_a_second_pass_note_alone_does_not_pass():
    state = research_state()
    planted = plant(state, "market-vs-gap")
    ids = _planted_ids(state, planted)
    note = Issue("gap_analysis", "Rests on an item being corrected.", "uses_wrong_fact", ids)
    verdict = Verdict(decision="rerun", issues=[note])
    assert caught_by(verdict, planted, index_facts(state, FLOW)) is None


async def test_a_finding_about_another_item_fails():
    state = research_state()
    planted = plant(state, "market-vs-gap")
    index = index_facts(state, FLOW)
    other = [fid for fid, item in index.items() if item.agent == "gap_analysis"]
    other = [fid for fid in other if (index[fid].agent, index[fid].path) not in planted.where]
    assert other
    finding = Finding("gap_analysis", "Something else is wrong.", other[:1])
    verdict = await supervisor(finding).review(copy.deepcopy(state))
    assert caught_by(verdict, planted, index) is None


def test_the_report_is_a_markdown_table(tmp_path: Path):
    rows = [
        {
            "kind": "uncovered",
            "group": "code",
            "what": "Removed a | type",
            "expected": "x",
            "passes": 3,
            "said": "[competitors] (not_covered) no cafe",
        },
        {
            "kind": "market-vs-gap",
            "group": "llm",
            "what": "w",
            "expected": "e",
            "passes": 1,
            "said": "[gap_analysis] (contradiction) demand",
        },
        {"kind": "site-vs-gap", "group": "llm", "skipped": "no opportunity"},
    ]
    text = _report(tmp_path / "state.json", 3, rows, [0, 0, 1], [])
    assert "| Code checks (no LLM) | 3/3 reviews passed (1 tests) |" in text
    assert "| Contradictions (LLM review) | 1/3 reviews passed (1 tests) |" in text
    assert "✅ 3/3" in text and "⚠️ 1/3" in text and "skipped" in text
    assert "Removed a / type" in text  # a | would break the table
