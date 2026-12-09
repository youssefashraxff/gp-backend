from datetime import UTC, datetime
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Response, status
from temporalio.client import Client
from temporalio.service import RPCError

from app.api.deps import get_temporal_client
from app.orchestrator.constants import TASK_QUEUE
from app.shared import db
from app.shared.pdf import phase_pdf
from app.shared.schemas_generated import phase_result_schema
from app.shared.schemas_generated.concept_schema import (
    Concept,
    ConceptInput,
    ConceptStatus,
    PhaseName,
)

router = APIRouter()


@router.post("/concept", status_code=status.HTTP_202_ACCEPTED)
async def start_concept(
    concept_input: ConceptInput,
    client: Annotated[Client, Depends(get_temporal_client)],
) -> Concept:
    concept_id = f"c_{uuid4().hex}"

    try:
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

    # saving into DB
    return Concept(
        concept_id=concept_id,
        input=concept_input,
        status=ConceptStatus.created,
        current_phase=PhaseName.research,
        created_at=datetime.now(UTC),
    )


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
