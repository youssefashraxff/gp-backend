"""Unit tests for the pure progress logic in app/api/progress.py."""

from datetime import UTC, datetime, timedelta

from temporalio.converter import DataConverter

from app.api.progress import (
    build_event,
    has_changed,
    latest_heartbeat,
    new_events,
    new_outputs,
    retry_message,
    run_log,
    run_outputs,
)
from app.shared.schemas_generated.progress_event_schema import PhaseStatus
from tests.temporal_fakes import description, pending_activity

QUERY = {"current_phase": "research", "status": "running", "step": "running"}


# --- build_event ----------------------------------------------------------


def heartbeat(agent: str, step: str, percent: int) -> dict:
    return {"phase_step_agent": agent, "phase_step": step, "phase_percent": percent}


def test_build_event_uses_heartbeat_agent_step_and_percent() -> None:
    event = build_event("c_1", QUERY, heartbeat("market_research", "started", 33))

    assert event.progress_phase == "research"
    assert event.progress_status == PhaseStatus.running
    assert event.progress_agent == "market_research"
    assert event.progress_step == "started"
    assert event.progress_percent == 33


def test_build_event_while_waiting_shows_the_workflow_step_not_the_last_agent() -> None:
    waiting = {**QUERY, "status": "waiting_for_expert", "step": "waiting_for_expert"}
    event = build_event("c_1", waiting, heartbeat("site_analysis", "started", 0))

    assert event.progress_agent is None
    assert event.progress_step == "waiting_for_expert"
    assert event.progress_percent is None


def test_build_event_without_heartbeat_falls_back_to_query() -> None:
    event = build_event("c_1", {**QUERY, "step": "saving"}, None)

    assert event.progress_step == "saving"
    assert event.progress_percent is None


# --- has_changed ----------------------------------------------------------


def test_has_changed_first_event() -> None:
    assert has_changed(None, build_event("c_1", QUERY, None)) is True


def test_has_changed_ignores_timestamp() -> None:
    previous = build_event("c_1", QUERY, None)
    current = previous.model_copy(update={"timestamp": datetime.now(UTC) + timedelta(seconds=5)})

    assert has_changed(previous, current) is False


def test_has_changed_detects_new_step() -> None:
    previous = build_event("c_1", QUERY, heartbeat("market_research", "started", 0))
    current = build_event("c_1", QUERY, heartbeat("market_research", "done", 16))

    assert has_changed(previous, current) is True


# --- latest_heartbeat (real protobufs) ------------------------------------


async def test_latest_heartbeat_decodes_run_phase_heartbeat() -> None:
    sent = heartbeat("market_research", "started", 0)
    desc = description(await pending_activity("run_phase", sent))

    assert await latest_heartbeat(desc, DataConverter.default) == sent


async def test_latest_heartbeat_run_phase_not_heartbeated_yet() -> None:
    desc = description(await pending_activity("run_phase"))

    assert await latest_heartbeat(desc, DataConverter.default) is None


async def test_latest_heartbeat_ignores_save_phase_result() -> None:
    desc = description(await pending_activity("save_phase_result"))

    assert await latest_heartbeat(desc, DataConverter.default) is None


async def test_latest_heartbeat_nothing_pending() -> None:
    assert await latest_heartbeat(description(), DataConverter.default) is None


async def test_latest_heartbeat_reads_resume_phase_too() -> None:
    sent = heartbeat("segments", "started", 50)
    desc = description(await pending_activity("resume_phase", sent))

    assert await latest_heartbeat(desc, DataConverter.default) == sent


# --- run log --------------------------------------------------------------


def entry(agent: str, step: str) -> dict:
    return {"type": "progress", "t": "2026-12-11T19:00:00+00:00", **heartbeat(agent, step, 0)}


def test_run_log_is_finished_entries_then_the_running_activity() -> None:
    finished = [entry("site_analysis", "started")]
    running = {**heartbeat("segments", "started", 50), "events": [entry("segments", "started")]}

    assert run_log(finished, running) == finished + running["events"]
    assert run_log(finished, None) == finished


def test_new_events_skips_what_was_sent() -> None:
    log = [entry("site_analysis", "started"), entry("site_analysis", "done")]

    assert [e.phase_step for e in new_events(log, 1)] == ["done"]
    assert new_events(log, 5) == []  # the log looked shorter for a moment: nothing to send


def test_has_changed_when_new_events_arrive() -> None:
    previous = build_event("c_1", QUERY, None)
    current = build_event("c_1", QUERY, None, new_events([entry("site_analysis", "done")], 0))

    assert has_changed(previous, current) is True


# --- retry_message --------------------------------------------------------


async def test_retry_message_says_why_a_phase_is_retried() -> None:
    failed = await pending_activity("run_phase", heartbeat("market_research", "started", 0))
    failed.attempt = 2
    failed.last_failure.message = (
        "Error code: 402 - This request would exceed your available credits"
    )
    message = retry_message(description(failed))
    assert message is not None
    assert "attempt 2" in message and "out of credits" in message


async def test_retry_message_is_none_on_a_first_attempt() -> None:
    first = await pending_activity("run_phase")
    first.attempt = 1
    assert retry_message(description(first)) is None
    assert build_event("c_1", QUERY, None, message="x").message == "x"


# --- outputs: each agent's result as soon as it finishes ------------------


def test_outputs_merge_finished_and_running_and_are_sent_once() -> None:
    site = {"summary": "Corner plot", "facts": []}
    market = {"summary": "Rents up", "facts": []}
    finished = {"outputs": {"site_analysis": site}, "replies": {"site_analysis": "Corner plot."}}
    outputs = run_outputs(finished, {"outputs": {"market": market}}, "outputs")
    assert outputs == {"site_analysis": site, "market": market}
    assert new_outputs(outputs, {"site_analysis"}) == {"market": market}
    replies = run_outputs(finished, {"replies": {"market": "Rents up."}}, "replies")
    assert replies == {"site_analysis": "Corner plot.", "market": "Rents up."}
    event = build_event("c_1", QUERY, None, outputs=new_outputs(outputs, set()), replies=replies)
    assert event.outputs == outputs and event.replies == replies and has_changed(event, event)
