"""Pure progress logic for the WebSocket: no network calls, so it is easy to test.

The WebSocket gets two views of a run from Temporal and merges them here:
- the workflow query  -> which phase, its status, and the coarse step;
- the describe result -> the latest heartbeat of the running activity,
  which has the agent working, its step and the phase percent
  ({phase_step_agent, phase_step, phase_percent, events}).

It also builds the run log (gp-schemas RunEvent) the dashboard draws: the workflow's
`run_events` query holds the entries of finished activities, and the running activity's
heartbeat holds its own entries so far.
"""

from datetime import UTC, datetime
from typing import Any

from temporalio.client import WorkflowExecutionDescription
from temporalio.converter import DataConverter

from app.shared.schemas_generated.progress_event_schema import ProgressEvent, RunEvent

# Only these activities report progress; save_phase_result never heartbeats.
PROGRESS_ACTIVITIES = {"run_phase", "resume_phase"}


# builds the event the WebSocket sends to the browser. It reads the workflow's progress query.
def build_event(
    concept_id: str,
    query: dict,
    heartbeat: dict | None,
    events: list[RunEvent] | None = None,
    message: str | None = None,
    outputs: dict[str, Any] | None = None,
    replies: dict[str, str] | None = None,
) -> ProgressEvent:
    """Combine the workflow query and the latest heartbeat into one ProgressEvent."""
    # The heartbeat is shown only while the phase runs: waiting for the expert or saving,
    # the workflow's own step says more than the last agent's.
    agent = None
    running = query["status"] == "running"
    if heartbeat and running:
        agent = heartbeat["phase_step_agent"]
        step = heartbeat["phase_step"]
        percent = heartbeat["phase_percent"]
    else:
        step = query["step"]
        percent = None
    # While waiting for the expert: the first open question. The frontend lists all of them
    # with GET /concept/{concept_id}/escalations (one pause can ask several).
    waiting_on = query.get("escalation_ids") or []
    return ProgressEvent(
        concept_id=concept_id,
        progress_phase=query["current_phase"],
        progress_status=query["status"],
        progress_step=step,
        progress_agent=agent,
        progress_percent=percent,
        escalation_id=waiting_on[0] if waiting_on else None,
        message=message or query.get("error"),
        timestamp=datetime.now(UTC),
        events=events or None,
        outputs=outputs or None,
        replies=replies or None,
    )


def run_log(finished: list[dict[str, Any]], heartbeat: dict | None) -> list[dict[str, Any]]:
    """The whole run log: the finished activities' entries, then the running one's.

    It only ever grows: while an activity runs, `finished` stays the same and the heartbeat's
    list grows; when it finishes, its entries move into `finished` and the heartbeat is gone.
    Query `run_events` before describe(): read the other way round, an activity finishing in
    between would show its entries twice."""
    return finished + ((heartbeat or {}).get("events") or [])


def run_outputs(finished: dict[str, Any], heartbeat: dict | None, key: str) -> dict[str, Any]:
    """Every finished agent's result (key "outputs") or chat reply (key "replies"): from
    finished activities (the `run_outputs` query), then the running one's."""
    return {**(finished.get(key) or {}), **((heartbeat or {}).get(key) or {})}


def new_outputs(outputs: dict[str, Any], sent: set[str]) -> dict[str, Any]:
    """The results (or replies) not sent on this socket yet."""
    return {field: value for field, value in outputs.items() if field not in sent}


def new_events(log: list[dict[str, Any]], sent: int) -> list[RunEvent]:
    """The entries after the first `sent` ones (none if the log looks shorter for a moment)."""
    return [RunEvent.model_validate(e) for e in log[sent:]]


def has_changed(previous: ProgressEvent | None, current: ProgressEvent) -> bool:
    """True if `current` is worth sending: first event, or anything but the timestamp differs."""
    if previous is None or current.events or current.outputs or current.replies:
        return True
    ignore = {"timestamp", "events", "outputs", "replies"}
    return previous.model_dump(exclude=ignore) != current.model_dump(exclude=ignore)


def retry_message(description: WorkflowExecutionDescription) -> str | None:
    """While a phase is retried after an error: what failed, for the browser to show.

    A failed attempt returns nothing, so without this the chat sees a long silence. Temporal
    keeps the last failure on the pending activity until the next attempt succeeds."""
    for activity in description.raw_description.pending_activities:
        if activity.activity_type.name not in PROGRESS_ACTIVITIES or activity.attempt < 2:
            continue
        if not activity.HasField("last_failure"):
            continue
        error = activity.last_failure.message or "an error"
        if "402" in error or "credits" in error.lower():
            error = "the model provider refused the request: out of credits (OpenRouter 402)"
        return f"Retrying the research (attempt {activity.attempt}) after {_short(error)}"
    return None


def _short(text: str, limit: int = 200) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


async def latest_heartbeat(
    description: WorkflowExecutionDescription, converter: DataConverter
) -> dict | None:
    """Return the decoded {phase_step_agent, phase_step, phase_percent, events} of the running
    phase, or None if there is none."""
    for activity in description.raw_description.pending_activities:
        if activity.activity_type.name not in PROGRESS_ACTIVITIES:
            continue
        if not activity.HasField("heartbeat_details"):
            return None  # started, but no heartbeat sent yet
        details = await converter.decode(activity.heartbeat_details.payloads)
        return details[0] if details else None
    return None
