"""POST /concept/{id}/chat: the context the assistant reads, and the streamed answer."""

from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessageChunk
from temporalio.service import RPCError, RPCStatusCode

from app.api import chat as chat_module
from app.api.deps import get_temporal_client
from app.api.main import app
from app.shared.schemas_generated.concept_schema import Concept

CONCEPT = Concept.model_validate(
    {
        "concept_id": "c_1",
        "input": {
            "site": {"name": "Ivoire East", "lat": 30.0, "lng": 31.5},
            "business_types": ["gym"],
            "preferences": "best business here",
        },
        "status": "in_progress",
        "current_phase": "research",
        "created_at": "2026-12-12T10:00:00Z",
    }
)
COMPETITORS = {
    "summary": "Found 12 places within 7 km.",
    "facts": [{"label": "Gyms within 7 km", "value": 4}],
}


class Handle:
    def __init__(self, gone: bool = False) -> None:
        self.gone = gone

    async def query(self, name: str) -> Any:
        if self.gone:
            raise RPCError("NOT_FOUND", RPCStatusCode.NOT_FOUND, b"")
        if name == "progress":
            return {"current_phase": "research", "status": "running", "step": "running"}
        return {"outputs": {"competitors": COMPETITORS}, "replies": {}}

    async def describe(self) -> Any:
        class D:
            class raw_description:  # noqa: N801
                pending_activities: list = []

        return D()


class Client:
    data_converter = None

    def __init__(self, gone: bool = False) -> None:
        self.gone = gone

    def get_workflow_handle(self, _id: str) -> Handle:
        return Handle(self.gone)


class Model:
    def __init__(self) -> None:
        self.seen: list = []

    async def astream(self, messages: list):
        self.seen = messages
        for part in ["There are ", "4 gyms (Competitors)."]:
            yield AIMessageChunk(content=part)


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> Model:
    m = Model()
    monkeypatch.setattr(chat_module, "assistant", lambda: m)
    monkeypatch.setattr(
        chat_module.db, "get_concept", lambda _id: CONCEPT if _id == "c_1" else None
    )
    return m


def post(client: Client, concept_id: str = "c_1", **body: Any):
    app.dependency_overrides[get_temporal_client] = lambda: client
    try:
        return TestClient(app).post(f"/concept/{concept_id}/chat", json=body)
    finally:
        app.dependency_overrides.clear()


def test_chat_streams_an_answer_from_the_finished_results(model: Model) -> None:
    response = post(
        Client(),
        message="How many gyms?",
        history=[{"role": "user", "text": "hi"}, {"role": "assistant", "text": "Hello"}],
    )
    assert response.status_code == 200
    assert response.text == "There are 4 gyms (Competitors)."
    system = model.seen[0].content
    assert "Gyms within 7 km: 4" in system and "best business here" in system
    assert "Not finished: Site analysis" in system
    assert [m.content for m in model.seen[1:]] == ["hi", "Hello", "How many gyms?"]


def test_chat_falls_back_to_the_saved_result(model: Model, monkeypatch: pytest.MonkeyPatch) -> None:
    class Saved:
        fields = {"competitors": type("F", (), {"value": COMPETITORS})()}

    monkeypatch.setattr(chat_module.db, "get_latest_phase_result", lambda *_: Saved())
    response = post(Client(gone=True), message="How many gyms?")
    assert response.status_code == 200
    assert "Gyms within 7 km: 4" in model.seen[0].content
    assert "Run status: in_progress" in model.seen[0].content


def test_chat_unknown_concept_is_404(model: Model) -> None:
    assert post(Client(), concept_id="c_x", message="hi").status_code == 404
