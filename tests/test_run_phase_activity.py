import pytest
from temporalio.testing import ActivityEnvironment

from app.orchestrator import activities
from app.orchestrator.activities import resume_phase, run_phase
from app.shared.hashing import content_hash
from tests.site_fakes import FIELDS

INPUTS = {"site": {"name": "Giza", "lat": 30.3, "lng": 31.5}}


@pytest.fixture
def saved_rows(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Escalation rows the activity saves, instead of writing to Supabase."""
    rows: list[dict] = []
    monkeypatch.setattr(activities.db, "save_escalations", rows.extend)
    return rows


@pytest.mark.asyncio
async def test_run_phase_saves_the_questions_and_returns_waiting(
    fake_site_model, concept_id, saved_rows
):
    env = ActivityEnvironment()
    heartbeats = []
    env.on_heartbeat = heartbeats.append

    result = await env.run(run_phase, concept_id, "research", INPUTS)

    assert result["status"] == "waiting_for_expert"
    assert [e["escalation_id"] for e in result["escalations"]] == [
        f"{concept_id}:research:site_analysis:{f}" for f in FIELDS
    ]
    # saved once, with the database-only `field` column
    assert [row["field"] for row in saved_rows] == FIELDS
    assert all(row["status"] == "open" and row["concept_id"] == concept_id for row in saved_rows)
    assert heartbeats == [{"step": "site_analysis", "percent": 0}]


@pytest.mark.asyncio
async def test_resume_phase_returns_the_hashed_result(fake_site_model, concept_id, saved_rows):
    env = ActivityEnvironment()
    waiting = await env.run(run_phase, concept_id, "research", INPUTS)
    answers = {e["escalation_id"]: "x" for e in waiting["escalations"]}
    heartbeats = []
    env.on_heartbeat = heartbeats.append

    result = await env.run(resume_phase, concept_id, "research", answers)

    assert result["status"] == "done"
    assert result["concept_id"] == concept_id and result["phase"] == "research"
    assert set(result["fields"]) == {
        "site_analysis",
        "target_segments",
        "competitors",
        "gaps",
        "site_constraints",
    }
    site = result["fields"]["site_analysis"]
    assert site["content_hash"] == content_hash(site["value"])
    assert heartbeats == [
        {"step": "site_analysis", "percent": 0},
        {"step": "market_research", "percent": 25},
        {"step": "segments", "percent": 50},
        {"step": "competitors", "percent": 75},
        {"step": "gaps", "percent": 100},
    ]
    assert len(saved_rows) == 5  # resuming saved nothing new
