"""API tests for the escalation routes (plan C3), with a fake database and a fake Temporal."""

from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any

import pytest
from fastapi.testclient import TestClient
from temporalio.service import RPCError, RPCStatusCode

from app.api.deps import get_temporal_client
from app.api.main import app
from app.api.progress import build_event
from app.api.routes import escalations as routes

CONCEPT = "c_1"
ZONING = f"{CONCEPT}:research:site_analysis:zoning"


def row(escalation_id: str = ZONING, **changes: Any) -> dict[str, Any]:
    """An escalations table row (the shared schema plus the database-only `field`)."""
    return {
        "escalation_id": escalation_id,
        "concept_id": CONCEPT,
        "phase": "research",
        "agent": "site_analysis",
        "field": "zoning",
        "question": "What is the zoning / permitted use of this plot?",
        "reason": "No public record of zoning or building regulations.",
        "context": [],
        "choices": ["Commercial", "Mixed use", "Not confirmed yet"],
        "allow_free_text": True,
        "scorer_score": None,
        "status": "open",
        "answer": None,
        "created_at": "2026-12-08T10:00:00+00:00",
        "reminded_at": None,
        "answered_at": None,
    } | changes


class FakeDb:
    """The escalations table in memory, with the same open-only answer rule as db.py."""

    def __init__(self) -> None:
        self.rows: dict[str, dict[str, Any]] = {ZONING: row()}

    def get_escalation(self, concept_id: str, escalation_id: str) -> dict[str, Any] | None:
        found = self.rows.get(escalation_id)
        return found if found and found["concept_id"] == concept_id else None

    def list_open_escalations(self, concept_id: str) -> list[dict[str, Any]]:
        return [
            r
            for r in self.rows.values()
            if r["concept_id"] == concept_id and r["status"] in ("open", "reminded")
        ]

    def answer_escalation(self, concept_id: str, escalation_id: str, answer: str):
        found = self.get_escalation(concept_id, escalation_id)
        if found is None or found["status"] not in ("open", "reminded"):
            return None
        found.update(status="answered", answer=answer, answered_at=datetime.now(UTC).isoformat())
        return found

    def reopen_escalation(self, concept_id: str, escalation_id: str, status: Any) -> None:
        self.rows[escalation_id].update(status=status.value, answer=None, answered_at=None)


class FakeHandle:
    def __init__(self, client: "FakeClient") -> None:
        self.client = client

    async def signal(self, name: str, arg: Any) -> None:
        if self.client.error is not None:
            raise self.client.error
        self.client.signals.append((name, arg))


class FakeClient:
    def __init__(self) -> None:
        self.signals: list[tuple[str, Any]] = []
        self.handle_ids: list[str] = []
        self.error: Exception | None = None

    def get_workflow_handle(self, workflow_id: str) -> FakeHandle:
        self.handle_ids.append(workflow_id)
        return FakeHandle(self)


@pytest.fixture
def fake_db(monkeypatch: pytest.MonkeyPatch) -> FakeDb:
    fake = FakeDb()
    for name in (
        "get_escalation",
        "list_open_escalations",
        "answer_escalation",
        "reopen_escalation",
    ):
        monkeypatch.setattr(routes.db, name, getattr(fake, name))
    return fake


@pytest.fixture
def fake_client() -> Iterator[FakeClient]:
    fake = FakeClient()
    app.dependency_overrides[get_temporal_client] = lambda: fake
    yield fake
    app.dependency_overrides.clear()


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def test_get_escalation_returns_the_question_without_the_db_only_field(client, fake_db):
    response = client.get(f"/concept/{CONCEPT}/escalation/{ZONING}")

    assert response.status_code == 200
    body = response.json()
    assert body["question"] == "What is the zoning / permitted use of this plot?"
    assert body["choices"] == ["Commercial", "Mixed use", "Not confirmed yet"]
    assert "field" not in body


def test_get_unknown_escalation_is_404(client, fake_db):
    assert client.get(f"/concept/{CONCEPT}/escalation/nope").status_code == 404
    assert client.get(f"/concept/c_other/escalation/{ZONING}").status_code == 404


def test_list_returns_only_open_questions(client, fake_db):
    fake_db.rows["done"] = row(
        "done", status="answered", answer="x", answered_at="2026-12-08T11:00:00+00:00"
    )

    response = client.get(f"/concept/{CONCEPT}/escalations")

    assert [e["escalation_id"] for e in response.json()] == [ZONING]


def test_answer_saves_it_and_signals_the_workflow(client, fake_db, fake_client):
    response = client.post(
        f"/concept/{CONCEPT}/escalation/{ZONING}/answer", json={"answer": " Commercial "}
    )

    assert response.status_code == 200
    assert response.json()["status"] == "answered" and response.json()["answer"] == "Commercial"
    assert fake_client.handle_ids == [CONCEPT]  # workflow id == concept id
    assert fake_client.signals == [
        ("expert_answer", {"escalation_id": ZONING, "answer": "Commercial"})
    ]


def test_a_second_answer_is_rejected(client, fake_db, fake_client):
    url = f"/concept/{CONCEPT}/escalation/{ZONING}/answer"
    client.post(url, json={"answer": "Commercial"})

    response = client.post(url, json={"answer": "Mixed use"})

    assert response.status_code == 409
    assert len(fake_client.signals) == 1


def test_free_text_is_rejected_when_not_allowed(client, fake_db, fake_client):
    fake_db.rows[ZONING]["allow_free_text"] = False

    response = client.post(
        f"/concept/{CONCEPT}/escalation/{ZONING}/answer", json={"answer": "Industrial"}
    )

    assert response.status_code == 422
    assert fake_db.rows[ZONING]["status"] == "open"


def test_empty_answer_is_rejected(client, fake_db, fake_client):
    response = client.post(f"/concept/{CONCEPT}/escalation/{ZONING}/answer", json={"answer": " "})

    assert response.status_code == 422
    assert fake_client.signals == []


def test_answer_is_undone_when_the_workflow_cannot_be_reached(client, fake_db, fake_client):
    fake_client.error = RPCError("down", RPCStatusCode.UNAVAILABLE, b"")

    response = client.post(
        f"/concept/{CONCEPT}/escalation/{ZONING}/answer", json={"answer": "Commercial"}
    )

    assert response.status_code == 503
    assert fake_db.rows[ZONING]["status"] == "open"  # the expert can answer again
    assert fake_db.rows[ZONING]["answer"] is None


def test_progress_event_carries_the_first_open_question():
    query = {
        "current_phase": "research",
        "status": "waiting_for_expert",
        "step": "waiting_for_expert",
        "escalation_ids": [ZONING, "other"],
    }

    event = build_event(CONCEPT, query, None)

    assert event.progress_status == "waiting_for_expert"
    assert event.escalation_id == ZONING


def test_progress_event_has_no_question_while_running():
    query = {"current_phase": "research", "status": "running", "step": "running"}

    assert build_event(CONCEPT, query, None).escalation_id is None
