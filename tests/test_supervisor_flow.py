"""The whole research phase with the real Supervisor, end to end through research.run() and
research.resume(): the real graph, review loop, Gap agent (its sheet, checks and ranking),
reviewer and recommender code. Only the LLMs and the outside APIs are scripted.

Scenario A: the reviewer finds a problem in Gap -> Gap reruns with the feedback in its real
prompt -> the review passes -> the recommendation is built from Gap's real output.
Scenario B: Site and Market contradict each other (parallel agents) -> the run pauses with the
Supervisor's question -> the expert picks Market -> Market reruns with the feedback.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import pytest

from app.phases.research import graph as research_graph
from app.phases.research import interface as research
from app.phases.research.gap import gap_analysis
from app.phases.research.gap.gap_analysis import GapReply, OpportunityReply, ScoreReply
from app.phases.research.market.market_research import Fact as MarketFact
from app.phases.research.market.market_research import Synthesis
from app.phases.research.supervisor.recommend import LLMRecommender, Pick, RecommendOut
from app.phases.research.supervisor.reviewer import FindingOut, ReviewOut, SingleReviewer
from app.phases.research.supervisor.supervisor import Supervisor
from app.shared.phase_contract import WaitingForExpert
from app.shared.schemas_generated.research_output_schema import (
    RecommendedBusinessType,
    SupervisorReview,
)
from app.shared.schemas_generated.research_result_schema import CompetitorsOutput
from tests.conftest import FinishedAgent

INPUTS = {"site": {"name": "Giza", "lat": 30.3, "lng": 31.5}, "business_types": ["cafe"]}
MAPS = "https://maps.google.com/?cid=111"
NEWS = "https://news.example/cafes"


class ScriptedLLM:
    """A chat model for structured output: for each schema, returns the next scripted answer
    (the last one repeats) and keeps every prompt it was sent."""

    def __init__(self, **answers: list[Any]):
        self.answers = {name: list(items) for name, items in answers.items()}
        self.prompts: dict[str, list[str]] = defaultdict(list)

    def with_structured_output(self, schema):
        llm = self

        class Call:
            async def ainvoke(self, prompt, config=None):
                name = schema.__name__
                llm.prompts[name].append(str(prompt))
                queue = llm.answers[name]
                return queue.pop(0) if len(queue) > 1 else queue[0]

        return Call()


def competitors_agent(model=None, **kwargs):
    """Competitors found one cafe (with a Google Maps page and a 1-star review)."""

    async def run(inputs, config=None):
        sourced = {
            "source": MAPS,
            "retrieved_at": "2026-12-10",
            "method": "google_places",
            "confidence": 1.0,
            "kind": "fact",
        }
        output = CompetitorsOutput.model_validate(
            {
                "by_business_type": [
                    {
                        "business_type": "cafe",
                        "competitors": [
                            {
                                "name": "Cafe One",
                                "kind": "direct",
                                "location": {"lat": 30.301, "lng": 31.5, "address": None},
                                "rating": {**sourced, "value": 4.1},
                                "review_count": {**sourced, "value": 120},
                                "review_themes": [],
                                "popular_times": {**sourced, "value": "busy evenings"},
                                "promise": {**sourced, "value": "quick coffee"},
                                "history": {**sourced, "value": "opened 2019"},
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
        )
        place = {
            "place_id": "ChIJcafe1",
            "name": "Cafe One",
            "primary_type": "cafe",
            "types": [],
            "rating": 4.1,
            "review_count": 120,
            "business_status": "OPERATIONAL",
            "distance_from_site_m": 150,
            "discovered_with_type": "cafe",
            "reviews": [{"text": "Cold coffee, slow service", "rating": 1}],
        }
        return {"output": output, "businesses": [place], "search_radius_m": 800}

    return run


def market_result(value: str) -> dict[str, Any]:
    fact = MarketFact(
        claim=f"Cafe demand is {value} in the area", source_ids=["S1"], business_type="cafe"
    )
    return {
        "output": Synthesis(
            facts=[fact],
            escalations=[],
            gaps=[],
            market_gaps=[],
            summary=f"Cafe demand is {value}.",
        ),
        "sources": [{"id": "S1", "title": "News", "url": NEWS, "date": "2026-11-01"}],
    }


def gap_reply() -> GapReply:
    """A saturated cafe opportunity citing the market fact, the competitor, its 1-star review
    and the place counts (sheet ids: M1, C1, R1, N2)."""

    def score(*cites: str) -> ScoreReply:
        return ScoreReply(score=4, reason="r", cites=list(cites))

    return GapReply(
        opportunities=[
            OpportunityReply(
                business_type="cafe",
                concept="Quiet work cafe",
                situation="saturated",
                reason="Cafe One is slow",
                place_types=["cafe"],
                demand=score("M1"),
                competition=score("C1", "R1", "N2"),
                fit=score("M1"),
            )
        ],
        not_suitable=[],
    )


class GapModel:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def with_structured_output(self, schema):
        return self

    async def ainvoke(self, prompt, config=None):
        self.prompts.append(prompt)
        return gap_reply()


@pytest.fixture
def world(monkeypatch, fake_site_model, no_real_market_or_segments):
    """Every agent and model scripted; returns the parts a test checks."""
    gap = GapModel()
    monkeypatch.setattr(gap_analysis, "opus", lambda: gap)
    monkeypatch.setattr(research_graph, "create_competitor_analysis", competitors_agent)
    market = FinishedAgent(market_result("growing"))
    no_real_market_or_segments["market"] = market
    monkeypatch.setattr(research_graph, "build_planning_graph", lambda **kw: market)
    return {"gap": gap, "market": market}


def use_supervisor(monkeypatch, llm: ScriptedLLM) -> None:
    monkeypatch.setattr(
        research_graph,
        "default_supervisor",
        lambda: Supervisor(
            research_graph.FLOW,
            reviewer=SingleReviewer(llm),  # type: ignore[arg-type]
            recommender=LLMRecommender(llm),  # type: ignore[arg-type]
        ),
    )


async def run_to_the_end(concept_id: str, answer_supervisor=lambda esc: "both are right"):
    """research.run(), answering every question: the site's with its first choice, the
    Supervisor's with `answer_supervisor(question)`."""
    outcome = await research.run(concept_id, INPUTS)
    questions = []
    while isinstance(outcome, WaitingForExpert):
        answers = {}
        for item in outcome.escalations:
            esc = item["escalation"]
            questions.append(esc)
            if esc["agent"] == "supervisor":
                answers[esc["escalation_id"]] = answer_supervisor(esc)
            else:
                answers[esc["escalation_id"]] = esc["choices"][0]
        outcome = await research.resume(concept_id, answers)
    return outcome, questions


async def test_a_problem_in_gap_reruns_gap_with_feedback_then_recommends(
    world, monkeypatch, concept_id
):
    llm = ScriptedLLM(
        ReviewOut=[
            ReviewOut(
                findings=[
                    FindingOut(
                        kind="unsupported",
                        blamed_agent="gap_analysis",
                        issue="The fit score cites only a market fact, nothing about the site.",
                        facts_involved=["gaps.f0"],
                        evidence_reason="",
                        unsure=False,
                    )
                ]
            ),
            ReviewOut(findings=[]),
        ],
        RecommendOut=[RecommendOut(picks=[Pick(opportunity="O1", reason="Beat Cafe One")])],
    )
    use_supervisor(monkeypatch, llm)

    output, _ = await run_to_the_end(concept_id)

    # Gap ran twice; the second time its real prompt carried the Supervisor's feedback
    first, rerun = world["gap"].prompts
    assert "Supervisor" not in first
    assert "Problem (unsupported): The fit score cites only a market fact" in rerun
    assert "fact: Quiet work cafe (at opportunities[0])" in rerun
    # Market, Site and Competitors were not rerun (not flagged, inputs unchanged)
    assert len(world["market"].inputs) == 1
    # the reviewer saw the real items: the opportunity with its traced citations
    review_prompt = llm.prompts["ReviewOut"][0]
    assert "`gaps.f0` (gap_analysis) Quiet work cafe: opportunity #1" in review_prompt
    assert "[cites: market.f0, competitors.f0" in review_prompt
    # the saved result
    review = SupervisorReview.model_validate(output["supervisor_review"])
    assert review.rounds == 1 and review.open_issues == []
    recs = [RecommendedBusinessType.model_validate(r) for r in output["recommended_business_types"]]
    assert [(r.business_type, r.reason) for r in recs] == [("cafe", "Beat Cafe One")]
    assert {f.evidence.source.ref for f in recs[0].evidence} >= {NEWS, MAPS}


async def test_a_site_market_contradiction_goes_to_the_expert_then_market_reruns(
    world, monkeypatch, concept_id
):
    contradiction = ReviewOut(
        findings=[
            FindingOut(
                kind="contradiction",
                blamed_agent="market_research",
                issue="Site says the area is industrial, Market says it is residential.",
                facts_involved=["site_analysis.f0", "market.f0"],
                evidence_reason="",
                unsure=False,
            )
        ]
    )
    llm = ScriptedLLM(
        ReviewOut=[contradiction, ReviewOut(findings=[])],
        RecommendOut=[RecommendOut(picks=[])],
    )
    use_supervisor(monkeypatch, llm)

    output, questions = await run_to_the_end(
        concept_id, answer_supervisor=lambda esc: "market_research"
    )

    asked = [q for q in questions if q["agent"] == "supervisor"]
    assert len(asked) == 1
    assert asked[0]["choices"] == [
        "Market research is wrong",
        "Site analysis is wrong",
        "Both are right",
    ]
    # the expert picked Market: it reran with the feedback; Gap reran on its new output
    assert len(world["market"].inputs) == 2
    told = world["market"].inputs[1]["supervisor_feedback"]
    assert told[0]["kind"] == "contradiction" and "expert says" in told[0]["issue"]
    assert len(world["gap"].prompts) == 2
    review = SupervisorReview.model_validate(output["supervisor_review"])
    assert review.rounds == 1 and review.open_issues == []
    assert output["recommended_business_types"] == []
