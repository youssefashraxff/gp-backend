"""Escalation routes (spec 5.3, plan C3): the expert reads the questions and answers them.

The frontend learns that a run waits from the WebSocket: an event with
progress_status "waiting_for_expert" and an escalation_id. It then lists the open questions
(all the questions of one pause are shown together) and posts one answer per question. Each
answer is saved and sent to the workflow as the `expert_answer` signal; once every question
of the pause is answered, the workflow resumes the phase.
"""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from temporalio.client import Client
from temporalio.service import RPCError

from app.api.deps import get_temporal_client
from app.shared import db
from app.shared.schemas_generated.escalation_schema import Escalation
from app.shared.schemas_generated.escalation_schema import Status as EscalationStatus

router = APIRouter()

# This is a Pydantic model that defines the expected structure of an incoming HTTP request.
class ExpertAnswer(BaseModel):
    answer: str = Field(..., min_length=1, description="One of the choices, or free text.")


def _escalation_or_404(concept_id: str, escalation_id: str) -> dict:
    """Its responsibility is to retrieve an escalation record 
    from the database and ensure that it exists under the specified concept."""
    row = db.get_escalation(concept_id, escalation_id)
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such escalation for this concept.")
    return row

# ENDPOINT 1: List all open escalations for a given concept.
@router.get("/concept/{concept_id}/escalations")
def list_open_escalations(concept_id: str) -> list[Escalation]:
    """The questions still waiting for the expert (open or reminded), oldest first."""
    return [db.row_to_escalation(row) for row in db.list_open_escalations(concept_id)]

# ENDPOINT 2: Retrieve a specific escalation by its ID for a given concept.
@router.get("/concept/{concept_id}/escalation/{escalation_id}")
def get_escalation(concept_id: str, escalation_id: str) -> Escalation:
    """One question: its text, reason, context with sources, choices and status."""
    return db.row_to_escalation(_escalation_or_404(concept_id, escalation_id))

# ENDPOINT 3: Submit an expert's answer to a specific escalation for a given concept.
@router.post("/concept/{concept_id}/escalation/{escalation_id}/answer")
async def answer_escalation(
    concept_id: str,
    escalation_id: str,
    body: ExpertAnswer,
    client: Annotated[Client, Depends(get_temporal_client)],
) -> Escalation:
    """Save the expert's answer and send it to the workflow (the `expert_answer` signal)."""
    # Step 1: Retrieve the escalation from the database and ensure it exists.
    row = _escalation_or_404(concept_id, escalation_id)
    answer = body.answer.strip()
    if not answer:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "The answer is empty.")
    if not row["allow_free_text"] and answer not in row["choices"]:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, f"The answer must be one of {row['choices']}."
        )
    # Step 2: Save the answer in the database and send it to the workflow.
    previous_status = EscalationStatus(row["status"])  # to undo the answer if needed
    # The database decides which answer counts: only an open (or reminded) row is updated.
    answered = db.answer_escalation(concept_id, escalation_id, answer)
    if answered is None:
        raise HTTPException(
            status.HTTP_409_CONFLICT, "This question was already answered or has timed out."
        )

    try:
        await client.get_workflow_handle(concept_id).signal(
            "expert_answer", {"escalation_id": escalation_id, "answer": answer}
        )
    except RPCError as error:
        # The run never got the answer: undo it, so the expert can answer again.
        db.reopen_escalation(concept_id, escalation_id, previous_status)
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "The answer could not reach the run. Please try again.",
        ) from error

    return db.row_to_escalation(answered)
