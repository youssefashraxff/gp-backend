import asyncio
from typing import Any

from temporalio import activity

from app.orchestrator.phase_registry import PHASE_REGISTRY
from app.shared import db
from app.shared.hashing import content_hash
from app.shared.phase_contract import PhaseOutcome, WaitingForExpert
from app.shared.schemas_generated.escalation_schema import Status as EscalationStatus
from app.shared.schemas_generated.phase_result_schema import (
    FieldValue,
    PhaseName,
    PhaseResult,
    PhaseStatus,
)

WAITING_FOR_EXPERT = PhaseStatus.waiting_for_expert.value


def _heartbeat(step: str, percent: int) -> None:
    activity.heartbeat({"step": step, "percent": percent})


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
    phase_interface = PHASE_REGISTRY[phase]
    outcome = await phase_interface.run(concept_id, inputs, on_progress=_heartbeat)
    return _result(concept_id, phase, outcome)


@activity.defn
async def resume_phase(concept_id: str, phase: str, answers: dict[str, str]):
    """Continue a paused phase with the expert's answers ({escalation_id: answer}).
    Returns the same as run_phase: the result, or new questions if it paused again."""
    activity.logger.info(f"Resuming phase {phase} for concept {concept_id}")
    phase_interface = PHASE_REGISTRY[phase]
    outcome = await phase_interface.resume(concept_id, answers, on_progress=_heartbeat)
    return _result(concept_id, phase, outcome)


@activity.defn
async def mark_escalations(escalation_ids: list[str], status: str) -> None:
    """Set the still-open escalations to `reminded` or `timed_out`."""
    db.mark_escalations(escalation_ids, EscalationStatus(status))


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
    return saved.model_dump(mode="json")
