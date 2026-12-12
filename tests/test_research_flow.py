"""The research phase end to end (plan A6): the real site agent (fake model), faked
Competitors, Market and Segments agents and a Gap model that finds nothing
(tests/conftest.py), and the Supervisor placeholder. Checks the agent order, what each agent
is given, and the saved output."""

from app.phases.research import graph as research_graph
from app.phases.research import interface as research
from app.phases.research.graph import site_input
from app.shared.phase_contract import WaitingForExpert
from app.shared.schemas_generated.research_output_schema import (
    AgentOutput,
    GapsOutput,
    SupervisorReview,
)
from app.shared.schemas_generated.research_result_schema import CompetitorsOutput
from tests.site_fakes import FIELDS, FINAL

INPUTS = {
    "site": {"name": "Giza", "lat": 30.3, "lng": 31.5},
    "business_types": ["cafe"],
    "preferences": "family friendly",
}
OUTPUT_FIELDS = {
    "site_analysis",
    "market",
    "competitors",
    "segments",
    "gaps",
    "supervisor_review",
    "recommended_business_types",
}
PLACES = [{"name": "Cafe One", "primary_type": "cafe"}]


def answers_for(waiting: WaitingForExpert) -> dict[str, str]:
    return {
        item["escalation"]["escalation_id"]: f"ans {item['field']}" for item in waiting.escalations
    }


async def test_research_pauses_once_for_all_site_questions(fake_site_model, concept_id):
    outcome = await research.run(concept_id, INPUTS)

    assert isinstance(outcome, WaitingForExpert)
    assert [item["field"] for item in outcome.escalations] == FIELDS
    assert outcome.escalations[0]["escalation"]["escalation_id"] == (
        f"{concept_id}:research:site_analysis:zoning"
    )


async def test_resume_returns_the_output_with_site_analysis(fake_site_model, concept_id):
    waiting = await research.run(concept_id, INPUTS)
    assert isinstance(waiting, WaitingForExpert)

    output = await research.resume(concept_id, answers_for(waiting))

    assert isinstance(output, dict)
    assert set(output) == OUTPUT_FIELDS
    assert output["site_analysis"]["summary"] == FINAL
    assert output["site_analysis"]["facts"][2]["value"] == "ans zoning"
    # every agent field has its schema shape; the placeholders make nothing up
    for field in ("site_analysis", "market"):
        AgentOutput.model_validate(output[field])
    assert output["market"] == {"summary": "No market.", "facts": []}
    gaps = GapsOutput.model_validate(output["gaps"])
    assert gaps.opportunities == []
    # the requested type got no answer, so it is named for the Supervisor
    assert [d.business_type for d in gaps.dropped] == ["cafe"]
    assert output["segments"] == {"by_business_type": [], "class_lean": None, "audience": None}
    assert output["competitors"] == {"by_business_type": []}
    assert SupervisorReview.model_validate(output["supervisor_review"]).rounds == 0
    assert output["recommended_business_types"] == []


async def test_research_reports_progress_in_the_spec_order(fake_site_model, concept_id):
    updates: list[tuple[str, str, int]] = []
    waiting = await research.run(concept_id, INPUTS, on_progress=lambda *u: updates.append(u))
    assert isinstance(waiting, WaitingForExpert)
    # The start and end of each agent (the live activity lines between them: test_activity_lines)
    edges = ("started", "done")
    first_run = [(agent, step) for agent, step, _ in updates if step in edges]
    updates.clear()
    await research.resume(concept_id, answers_for(waiting), lambda *u: updates.append(u))
    resumed = [(agent, step) for agent, step, _ in updates if step in edges]

    # First wave together: Site pauses; Market and Competitors finish; Segments not yet.
    assert set(first_run) == {
        ("site_analysis", "started"),
        ("market_research", "started"),
        ("market_research", "done"),
        ("competitors", "started"),
        ("competitors", "done"),
    }
    # On resume: Site finishes, then Segments, then Gap analysis, then the Supervisor.
    assert resumed == [
        ("site_analysis", "started"),
        ("site_analysis", "done"),
        ("segments", "started"),
        ("segments", "done"),
        ("gap_analysis", "started"),
        ("gap_analysis", "done"),
        ("supervisor", "started"),
        ("supervisor", "done"),
    ]
    percents = [percent for _, _, percent in updates]
    assert percents == sorted(percents) and percents[-1] == 100


async def test_each_agent_gets_its_input(
    fake_site_model, concept_id, monkeypatch, no_real_market_or_segments
):
    def competitors_finding_one_cafe(model=None, **kwargs):
        async def run(inputs, config=None):
            output = CompetitorsOutput(by_business_type=[])
            return {"output": output, "businesses": PLACES, "search_radius_m": 800}

        return run

    monkeypatch.setattr(research_graph, "create_competitor_analysis", competitors_finding_one_cafe)
    waiting = await research.run(concept_id, INPUTS)
    assert isinstance(waiting, WaitingForExpert)
    await research.resume(concept_id, answers_for(waiting))

    market_in = no_real_market_or_segments["market"].inputs
    assert market_in == [
        {
            "concept_id": concept_id,
            "task": "Site: Giza (30.3, 31.5)\nBusiness types: cafe\nPreferences: family friendly",
        }
    ]
    # Segments reads only what Competitors found (spec 6.4), and runs once.
    assert no_real_market_or_segments["segments"].inputs == [
        {
            "concept_id": concept_id,
            "site": {"name": "Giza", "lat": 30.3, "lng": 31.5},
            "competitors": {"businesses": PLACES, "search_radius_m": 800},
        }
    ]


async def test_resume_without_a_pause_is_an_error(fake_site_model, concept_id):
    try:
        await research.resume(concept_id, {})
    except RuntimeError as error:
        assert "not waiting" in str(error)
    else:
        raise AssertionError("resume() must fail when nothing is paused")


def test_site_name_falls_back_to_the_coordinates():
    unnamed = site_input("c_1", {"site": {"lat": 30.123456, "lng": 31.5}})

    assert unnamed == {
        "concept_id": "c_1",
        "site": {"name": "30.12346, 31.50000", "lat": 30.123456, "lng": 31.5},
    }


async def test_a_retried_run_returns_the_same_questions_without_running_again(
    fake_site_model, concept_id
):
    first = await research.run(concept_id, INPUTS)
    # The fake model has no replies left for a second analyse: this must not call it.
    again = await research.run(concept_id, INPUTS)

    assert isinstance(first, WaitingForExpert) and isinstance(again, WaitingForExpert)
    assert again.escalations == first.escalations


async def test_market_and_site_questions_wait_together(fake_site_model, concept_id, monkeypatch):
    from app.phases.research.market import market_research
    from tests.test_planning_agent import FakeEmbeddings, market_with_one_question

    market_with_one_question(monkeypatch)
    monkeypatch.setattr(market_research, "text_embedding_3_small", lambda: FakeEmbeddings())
    monkeypatch.setattr(
        research_graph, "build_planning_graph", market_research.build_planning_graph
    )

    waiting = await research.run(concept_id, INPUTS)

    assert isinstance(waiting, WaitingForExpert)
    assert sorted(item["field"] for item in waiting.escalations) == sorted([*FIELDS, "market_q1"])

    output = await research.resume(concept_id, answers_for(waiting))

    assert isinstance(output, dict)
    expert = [f for f in output["market"]["facts"] if f["evidence"]["fact_type"] == "expert"]
    assert [f["value"] for f in expert] == ["ans market_q1"]
