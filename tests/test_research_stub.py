"""The research phase: the real site agent (fake model) + the stub for the other agents."""

from app.phases.research import interface as research
from app.phases.research.graph import site_input
from app.shared.phase_contract import WaitingForExpert
from tests.site_fakes import FIELDS, FINAL

INPUTS = {"site": {"name": "Giza", "lat": 30.3, "lng": 31.5}}
STUB_FIELDS = {
    "target_segments": [{"name": "Young families", "share": 0.4}],
    "competitors": {"by_business_type": []},
    "gaps": [],
    "site_constraints": {},
}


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
    assert {k: v for k, v in output.items() if k != "site_analysis"} == STUB_FIELDS
    assert output["site_analysis"]["summary"] == FINAL
    assert output["site_analysis"]["facts"][2]["value"] == "ans zoning"


async def test_research_reports_progress_in_order(fake_site_model, concept_id):
    updates: list[tuple[str, int]] = []
    waiting = await research.run(
        concept_id, INPUTS, on_progress=lambda s, p: updates.append((s, p))
    )
    assert isinstance(waiting, WaitingForExpert)
    await research.resume(concept_id, answers_for(waiting), lambda s, p: updates.append((s, p)))

    assert updates == [
        ("site_analysis", 0),  # first run, until the pause
        ("site_analysis", 0),  # the node starts again on resume
        ("market_research", 25),
        ("segments", 50),
        ("competitors", 75),
        ("gaps", 100),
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
