"""This file, app/api/routes/concepts.py, is the FastAPI entry point for
creating a concept run and downloading phase results."""

from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Response, status
from temporalio.client import Client  # temporal client for workflow orchestration
from temporalio.service import RPCError

from app.api.deps import get_temporal_client
from app.api.titles import with_title

# This is the Temporal task queue name.
from app.orchestrator.constants import TASK_QUEUE
from app.shared import db
from app.shared.pdf import phase_pdf
from app.shared.schemas_generated import phase_result_schema
from app.shared.schemas_generated.concept_schema import (
    Concept,
    ConceptInput,
)

# Router Creation
router = APIRouter()


# sends 202 because the concept is created and the workflow is started,
# but the workflow runs asynchronously. (long-running workflow this fits temporal)
@router.post("/concept", status_code=status.HTTP_202_ACCEPTED)
async def start_concept(
    concept_input: ConceptInput,
    client: Annotated[Client, Depends(get_temporal_client)],
) -> Concept:
    # uuid4().hex generates a unique concept-id for every new concept
    concept_id = f"c_{uuid4().hex}"
    # Saved first: the run's escalations and results belong to this row.
    concept = db.create_concept(concept_id, concept_input)

    try:
        # The API is telling temporal to start a workflow for this concept,
        # with the concept_id and input as arguments.
        await client.start_workflow(
            "ConceptWorkflow",
            args=[concept_id, concept_input.model_dump(mode="json")],
            id=concept_id,
            task_queue=TASK_QUEUE,
        )
    except RPCError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Could not start the concept. Please try again.",
        ) from error

    return await with_title(concept)


@router.get("/concepts")
async def list_concepts() -> list[Concept]:
    """The latest concepts, newest first: the chat lists them so a finished or running study
    can be reopened (no login yet, Youssef 2026-12-12: everyone on this server sees them)."""
    return [await with_title(c) for c in db.list_concepts()]


@router.get("/concept/{concept_id}")
async def get_concept(concept_id: str) -> Concept:
    """One concept: its input (the site) and status. The browser uses it to reopen a run
    after a refresh, then follows the run on the WebSocket, whose first message carries the
    whole run log."""
    concept = db.get_concept(concept_id)
    if concept is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No concept with this id.")
    return await with_title(concept)


@router.get("/concept/{concept_id}/phase/{phase}")
def get_phase_result(
    concept_id: str, phase: phase_result_schema.PhaseName
) -> phase_result_schema.PhaseResult:
    """The latest saved result of one phase (spec 5.3, plan D2): every field with its
    evidence, e.g. GET /concept/{id}/phase/research for the research result."""
    result = db.get_latest_phase_result(concept_id, phase)
    if result is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "This phase has no result yet.")
    return result


@router.get("/concept/{concept_id}/phase/{phase}/pdf")
def download_phase_pdf(concept_id: str, phase: phase_result_schema.PhaseName) -> Response:
    """The latest saved result of one phase, as a downloadable PDF."""
    result = db.get_latest_phase_result(concept_id, phase)
    if result is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "This phase has no result yet.")
    title = f"{phase.value.replace('_', ' ').capitalize()} results ({concept_id})"
    pdf = phase_pdf(title, {name: field.value for name, field in result.fields.items()})
    return Response(
        pdf,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{phase.value}.pdf"'},
    )
