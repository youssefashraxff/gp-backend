"""Pure progress logic for the WebSocket: no network calls, so it is easy to test.

The WebSocket gets two views of a run from Temporal and merges them here:
- the workflow query  -> which phase, its status, and the coarse step;
- the describe result -> the latest heartbeat of the running activity,
  which has the agent working, its step and the phase percent
  ({phase_step_agent, phase_step, phase_percent}).
"""

from datetime import UTC, datetime

from temporalio.client import WorkflowExecutionDescription
from temporalio.converter import DataConverter

from app.shared.schemas_generated.progress_event_schema import ProgressEvent

# Only this activity reports progress; save_phase_result never heartbeats.
PROGRESS_ACTIVITY = "run_phase"

# builds the event the WebSocket sends to the browser. It reads the workflow's progress query.
def build_event(concept_id: str, query: dict, heartbeat: dict | None) -> ProgressEvent:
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
        timestamp=datetime.now(UTC),
    )


def has_changed(previous: ProgressEvent | None, current: ProgressEvent) -> bool:
    """True if `current` is worth sending: first event, or anything but the timestamp differs."""
    if previous is None:
        return True
    return previous.model_dump(exclude={"timestamp"}) != current.model_dump(exclude={"timestamp"})


async def latest_heartbeat(
    description: WorkflowExecutionDescription, converter: DataConverter
) -> dict | None:
    """Return the decoded {phase_step_agent, phase_step, phase_percent} of the running phase,
    or None if there is none."""
    for activity in description.raw_description.pending_activities:
        if activity.activity_type.name != PROGRESS_ACTIVITY:
            continue
        if not activity.HasField("heartbeat_details"):
            return None  # started, but no heartbeat sent yet
        details = await converter.decode(activity.heartbeat_details.payloads)
        return details[0] if details else None
    return None
