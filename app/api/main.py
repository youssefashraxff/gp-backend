"""API process entry point.

Run locally:  uvicorn app.api.main:app --reload

Routes:
- POST /concept: validates the input and starts a ConceptWorkflow in Temporal.
- WS /ws/concept/{concept_id}: polls the workflow's progress from Temporal
  and pushes a ProgressEvent to the browser whenever it changes.
- GET /concept/{concept_id}/phase/{phase}/pdf: the phase's latest result as a PDF.
- GET /concept/{concept_id}/escalations, GET and POST .../escalation/{escalation_id}[/answer]:
  the questions an agent asks the expert, and the expert's answers (spec 5.4).
- POST /concept/{concept_id}/chat: the chat assistant's streamed answer about the run.
- GET /health: liveness check.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from temporalio.client import Client

from app.api.chat import router as chat_router
from app.api.routes.concepts import router as concepts_router
from app.api.routes.escalations import router as escalations_router
from app.api.websocket import router as websocket_router
from app.shared.settings import settings


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.temporal_client = await Client.connect(
        settings.temporal_address,
        namespace=settings.temporal_namespace,
    )
    yield


app = FastAPI(title="Concept Development GP API", lifespan=lifespan)  # type: ignore
# these adds that three routers to the app
# so their endpoints are available at /concept, /escalations, and /ws/concept.
app.include_router(concepts_router)
app.include_router(escalations_router)
app.include_router(websocket_router)
app.include_router(chat_router)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
