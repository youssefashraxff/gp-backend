import asyncio
import contextlib
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

from temporalio import activity

from app.orchestrator.phase_registry import PHASE_REGISTRY
from app.shared import db
from app.shared.hashing import content_hash
from app.shared.phase_contract import PhaseOutcome, WaitingForExpert
from app.shared.schemas_generated.concept_schema import ConceptStatus
from app.shared.schemas_generated.escalation_schema import Status as EscalationStatus
from app.shared.schemas_generated.phase_result_schema import (
    FieldValue,
    PhaseName,
    PhaseResult,
    PhaseStatus,
)

WAITING_FOR_EXPERT = PhaseStatus.waiting_for_expert.value

# An agent can work for minutes without reporting (e.g. Market research's searches), but
# Temporal fails the activity after `heartbeat_timeout` (2 min) without a heartbeat. So the
# last progress is sent again every HEARTBEAT_EVERY seconds while the phase runs.
HEARTBEAT_EVERY = 30.0
# How long a finished phase waits for the chat replies still being written (graph.deliver).
REPLY_WAIT = 60.0


class _Progress:
    """Sends each progress report as a heartbeat, and keeps the last one to repeat it.

    It also keeps every report as a run-log entry (`events`, gp-schemas RunEvent). The heartbeat
    carries the whole list, so the WebSocket sees every agent start and finish even when it
    polls less often than agents report (or Temporal throttles the heartbeats). The list is
    also returned with the activity's result, and the workflow keeps it for the whole run."""

    def __init__(self) -> None:
        self.last: dict[str, Any] = {}
        self.events: list[dict[str, Any]] = []
        # Each agent's result as soon as it finishes, by output field (ProgressEvent.outputs).
        self.outputs: dict[str, Any] = {}
        # Each result's chat reply (Markdown), written a few seconds after the result.
        self.replies: dict[str, str] = {}
        self.pending: set[asyncio.Task] = set()  # replies still being written
        # A retried attempt starts from the previous attempt's log (its last heartbeat), so the
        # entries of a failed attempt are not lost from the run log.
        previous = activity.info().heartbeat_details
        if previous and isinstance(previous[0], dict):
            self.events = list(previous[0].get("events") or [])
            self.outputs = dict(previous[0].get("outputs") or {})
            self.replies = dict(previous[0].get("replies") or {})

    def __call__(self, agent: str, step: str, percent: int) -> None:
        self.last = {"phase_step_agent": agent, "phase_step": step, "phase_percent": percent}
        self.events.append({"type": "progress", "t": datetime.now(UTC).isoformat(), **self.last})
        activity.heartbeat(self._details())

    def output(self, field: str, value: Any) -> None:
        """An agent finished: its result goes out with the next heartbeat (its "done" report
        comes right after)."""
        self.outputs[field] = value

    def reply(self, field: str, text: str) -> None:
        """A result's chat reply is written: it goes out at once."""
        self.replies[field] = text
        with contextlib.suppress(RuntimeError):  # the activity already ended
            activity.heartbeat(self._details())

    def track(self, task: asyncio.Task) -> None:
        """A reply being written: the activity waits for it before it returns."""
        self.pending.add(task)
        task.add_done_callback(self.pending.discard)

    def _details(self) -> dict[str, Any] | None:
        if not self.last:
            return None
        return {
            **self.last,
            "events": list(self.events),
            "outputs": dict(self.outputs),
            "replies": dict(self.replies),
        }

    async def repeat(self) -> None:
        while True:
            await asyncio.sleep(HEARTBEAT_EVERY)
            activity.heartbeat(self._details())


async def _with_heartbeats(
    work: Callable[[_Progress], Awaitable[PhaseOutcome]],
) -> tuple[PhaseOutcome, dict[str, Any]]:
    """Run a phase with the progress callback, repeating its last heartbeat in the background.
    Returns the outcome and what the WebSocket needs from it: the run-log entries it reported
    ("events"), the finished agents' results ("outputs") and their chat replies ("replies")."""
    progress = _Progress()
    repeat = asyncio.create_task(progress.repeat())
    try:
        outcome = await work(progress)
        if progress.pending:
            await asyncio.wait(progress.pending, timeout=REPLY_WAIT)
        live = {"events": progress.events, "outputs": progress.outputs}
        return outcome, {**live, "replies": progress.replies}
    finally:
        repeat.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await repeat


def _set_concept_status(concept_id: str, status: ConceptStatus, phase: str | None = None) -> None:
    """Keep the `concepts` row in step with the run. A concept that has no row (a run started
    without the API, e.g. from a script) is not an error: the run goes on."""
    try:
        db.update_concept_status(concept_id, status, PhaseName(phase) if phase else None)
    except db.ConceptNotFoundError:
        activity.logger.warning(f"No concepts row for {concept_id}: status not saved")


def _result(concept_id: str, phase: str, outcome: PhaseOutcome) -> dict[str, Any]:
    """The activity's return value.

    Done: the PhaseResult (status "done"). Paused: the escalation rows are saved, then
    {"status": "waiting_for_expert", "escalations": [rows]} (spec 5.4 step 2). The rows are
    saved here and not in the graph, because LangGraph re-runs a paused node on resume."""
    if isinstance(outcome, WaitingForExpert):
        db.save_escalations(
            [{**item["escalation"], "field": item["field"]} for item in outcome.escalations]
        )
        return {
            "status": WAITING_FOR_EXPERT,
            "escalations": [item["escalation"] for item in outcome.escalations],
        }

    fields: dict[str, FieldValue] = {}
    for field_name, value in outcome.items():
        fields[field_name] = FieldValue(
            value=value,
            content_hash=content_hash(value),
        )

    result = PhaseResult(
        concept_id=concept_id,
        phase=PhaseName(phase),
        version=1,
        status=PhaseStatus.done,
        built_from=[],
        fields=fields,
    )
    return result.model_dump(mode="json")


# function for running a phase and returning it's result(Worker task fills in its body)
@activity.defn
async def run_phase(concept_id: str, phase: str, inputs: dict):
    # records a message inside an activity
    activity.logger.info(f"Running phase {phase} for concept {concept_id}")
    await asyncio.to_thread(_set_concept_status, concept_id, ConceptStatus.in_progress, phase)
    phase_interface = PHASE_REGISTRY[phase]
    outcome, live = await _with_heartbeats(
        lambda progress: phase_interface.run(concept_id, inputs, on_progress=progress)
    )
    # "events", "outputs" and "replies" are for the WebSocket; the workflow takes them out before saving.
    return {**_result(concept_id, phase, outcome), **live}


@activity.defn
async def resume_phase(concept_id: str, phase: str, answers: dict[str, str]):
    """Continue a paused phase with the expert's answers ({escalation_id: answer}).
    Returns the same as run_phase: the result, or new questions if it paused again."""
    activity.logger.info(f"Resuming phase {phase} for concept {concept_id}")
    phase_interface = PHASE_REGISTRY[phase]
    outcome, live = await _with_heartbeats(
        lambda progress: phase_interface.resume(concept_id, answers, on_progress=progress)
    )
    return {**_result(concept_id, phase, outcome), **live}


@activity.defn
async def mark_escalations(escalation_ids: list[str], status: str) -> None:
    """Set the still-open escalations to `reminded` or `timed_out`. On `timed_out` the run
    stops (decided, Q4), so the concept is marked failed too."""
    db.mark_escalations(escalation_ids, EscalationStatus(status))
    if status == EscalationStatus.timed_out.value and escalation_ids:
        concept_id = escalation_ids[0].split(":", 1)[0]  # ids are <concept_id>:<phase>:...
        _set_concept_status(concept_id, ConceptStatus.failed)


@activity.defn
async def save_phase_result(result: dict) -> dict[str, Any]:
    """Save a finished phase result as a new version in `phase_results` (db.save_phase_result
    picks the next version number). Returns the saved result, with its real version.

    Safe to retry: if the newest saved version already has the same status and fields (Temporal
    retried after a save that worked), it is returned instead of saving a copy."""
    new = PhaseResult.model_validate(result)
    activity.logger.info(f"Saving {new.phase.value} result for concept {new.concept_id}")

    latest = await asyncio.to_thread(db.get_latest_phase_result, new.concept_id, new.phase)
    if latest is not None and latest.status == new.status and latest.fields == new.fields:
        return latest.model_dump(mode="json")

    saved = await asyncio.to_thread(
        db.save_phase_result, new.concept_id, new.phase, new.status, new.fields, new.built_from
    )
    # The phase is saved: the concept waits for the user to approve it (spec: approval waits
    # between phases).
    await asyncio.to_thread(
        _set_concept_status, new.concept_id, ConceptStatus.awaiting_approval, new.phase.value
    )
    return saved.model_dump(mode="json")
