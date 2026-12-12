import asyncio

import pytest
from temporalio.testing import ActivityEnvironment

from app.orchestrator import activities
from app.orchestrator.activities import resume_phase, run_phase, save_phase_result
from app.shared.hashing import content_hash
from app.shared.schemas_generated.concept_schema import ConceptStatus
from app.shared.schemas_generated.phase_result_schema import PhaseName, PhaseResult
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
    fake_site_model, concept_id, saved_rows, concept_statuses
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
    # The first wave starts together; Competitors (faked) finishes, Site pauses for the expert.
    # (Market, faked, finishes too.) Segments waits for the next step, so it has not started.
    started = {h["phase_step_agent"] for h in heartbeats if h["phase_step"] == "started"}
    assert started == {"site_analysis", "market_research", "competitors"}
    assert {"phase_step_agent": "site_analysis", "phase_step": "done"} not in [
        {k: h[k] for k in ("phase_step_agent", "phase_step")} for h in heartbeats
    ]
    assert concept_statuses == [(concept_id, ConceptStatus.in_progress, PhaseName.research)]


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
        "market",
        "competitors",
        "segments",
        "gaps",
        "supervisor_review",
        "recommended_business_types",
    }
    site = result["fields"]["site_analysis"]
    assert site["content_hash"] == content_hash(site["value"])
    # On resume: Site starts again and finishes, then Segments, Gap and the Supervisor.
    # Only the start and end of each agent; the live activity lines are between them.
    # A chat reply arriving repeats the last step: count each step once.
    steps = []
    for h in heartbeats:
        step = (h["phase_step_agent"], h["phase_step"])
        if h["phase_step"] in ("started", "done") and step not in steps:
            steps.append(step)
    assert steps == [
        ("site_analysis", "started"),
        ("site_analysis", "done"),
        ("segments", "started"),
        ("segments", "done"),
        ("gap_analysis", "started"),
        ("gap_analysis", "done"),
        ("supervisor", "started"),
        ("supervisor", "done"),
    ]
    assert heartbeats[-1]["phase_percent"] == 100
    assert len(saved_rows) == 5  # resuming saved nothing new
    # Each agent's result went out as it finished, before the phase was done.
    assert set(result["outputs"]) == {"site_analysis", "segments", "gaps", "supervisor_review"}
    # ...and its chat reply right after (the activity waits for the last ones).
    assert set(result["replies"]) == {"site_analysis", "segments", "gaps", "supervisor_review"}
    # The run log: every step, in order, in the result and in the last heartbeat.
    logged = [
        (e["phase_step_agent"], e["phase_step"])
        for e in result["events"]
        if e["phase_step"] in ("started", "done")
    ]
    assert logged == steps
    # Between them, what the agents did, as lines for the chat (activity.py).
    assert ("site_analysis", "Writing the site summary") in [
        (e["phase_step_agent"], e["phase_step"]) for e in result["events"]
    ]
    assert heartbeats[-1]["events"] == result["events"]
    assert all(e["type"] == "progress" and e["t"] for e in result["events"])


# --- save_phase_result -----------------------------------------------------------------------


@pytest.fixture
def phase_results(monkeypatch: pytest.MonkeyPatch) -> list[PhaseResult]:
    """The phase_results table, in memory: the activity's db calls use it instead of Supabase."""
    table: list[PhaseResult] = []

    def latest(concept_id, phase):
        rows = [r for r in table if r.concept_id == concept_id and r.phase == phase]
        return max(rows, key=lambda r: r.version) if rows else None

    def save(concept_id, phase, status, fields, built_from):
        before = latest(concept_id, phase)
        row = PhaseResult(
            concept_id=concept_id,
            phase=phase,
            version=(before.version if before else 0) + 1,
            status=status,
            fields=fields,
            built_from=built_from,
        )
        table.append(row)
        return row

    monkeypatch.setattr(activities.db, "get_latest_phase_result", latest)
    monkeypatch.setattr(activities.db, "save_phase_result", save)
    return table


def result_dict(summary: str) -> dict:
    return {
        "concept_id": "c_1",
        "phase": "research",
        "version": 1,
        "status": "done",
        "built_from": [],
        "fields": {"site_analysis": {"value": summary, "content_hash": content_hash(summary)}},
    }


@pytest.mark.asyncio
async def test_save_phase_result_saves_a_new_version_each_time(phase_results):
    env = ActivityEnvironment()

    first = await env.run(save_phase_result, result_dict("first"))
    second = await env.run(save_phase_result, result_dict("second"))

    assert [first["version"], second["version"]] == [1, 2]
    assert [r.fields["site_analysis"].value for r in phase_results] == ["first", "second"]


@pytest.mark.asyncio
async def test_a_retried_save_does_not_add_a_copy(phase_results):
    env = ActivityEnvironment()

    await env.run(save_phase_result, result_dict("same"))
    again = await env.run(save_phase_result, result_dict("same"))  # Temporal retried

    assert len(phase_results) == 1
    assert again["version"] == 1


@pytest.mark.asyncio
async def test_a_saved_phase_waits_for_approval(phase_results, concept_statuses):
    await ActivityEnvironment().run(save_phase_result, result_dict("done"))

    assert concept_statuses == [("c_1", ConceptStatus.awaiting_approval, PhaseName.research)]


@pytest.mark.asyncio
async def test_a_timed_out_question_marks_the_concept_failed(monkeypatch, concept_statuses):
    monkeypatch.setattr(activities.db, "mark_escalations", lambda ids, status: None)
    env = ActivityEnvironment()

    await env.run(activities.mark_escalations, ["c_9:research:site_analysis:zoning"], "reminded")
    assert concept_statuses == []
    await env.run(activities.mark_escalations, ["c_9:research:site_analysis:zoning"], "timed_out")
    assert concept_statuses == [("c_9", ConceptStatus.failed, None)]


@pytest.mark.asyncio
async def test_a_concept_without_a_row_still_runs(monkeypatch, fake_site_model, concept_id):
    def no_row(*args):
        raise activities.db.ConceptNotFoundError(concept_id)

    monkeypatch.setattr(activities.db, "update_concept_status", no_row)
    monkeypatch.setattr(activities.db, "save_escalations", lambda rows: None)

    result = await ActivityEnvironment().run(run_phase, concept_id, "research", INPUTS)

    assert result["status"] == "waiting_for_expert"


@pytest.mark.asyncio
async def test_the_last_heartbeat_repeats_while_an_agent_works(monkeypatch):
    monkeypatch.setattr(activities, "HEARTBEAT_EVERY", 0.01)
    env = ActivityEnvironment()
    heartbeats: list = []
    env.on_heartbeat = heartbeats.append

    async def slow_phase(progress):
        progress("market_research", "started", 0)
        await asyncio.sleep(0.05)  # a long search: no progress reported
        return {}

    _, live = await env.run(activities._with_heartbeats, slow_phase)

    sent = {"phase_step_agent": "market_research", "phase_step": "started", "phase_percent": 0}
    assert len(heartbeats) >= 3
    assert all(
        {k: h[k] for k in sent} == sent and h["events"] == live["events"] for h in heartbeats
    )


@pytest.mark.asyncio
async def test_a_retried_attempt_keeps_the_previous_attempts_log(
    fake_site_model, concept_id, saved_rows
):
    import dataclasses

    env = ActivityEnvironment()
    earlier = {
        "type": "progress",
        "t": "2026-12-11T23:06:18+00:00",
        "phase_step_agent": "competitors",
        "phase_step": "done",
        "phase_percent": 16,
    }
    env.info = dataclasses.replace(env.info, attempt=2, heartbeat_details=[{"events": [earlier]}])

    result = await env.run(run_phase, concept_id, "research", INPUTS)

    assert result["events"][0] == earlier
