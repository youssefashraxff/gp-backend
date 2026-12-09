"""The phase-result PDF: rendering (incl. Arabic) and the download route."""

from datetime import UTC, datetime

from fastapi.testclient import TestClient

from app.api.main import app
from app.shared import db
from app.shared.pdf import _text, phase_pdf
from app.shared.schemas_generated.phase_result_schema import (
    FieldValue,
    PhaseName,
    PhaseResult,
    PhaseStatus,
)

FIELDS = {
    "summary": "Demand peaks June-September [1].",
    "facts": [{"claim": "Chalets sell at EGP 5M.", "source_ids": ["S1", "S2"]}],
    "gaps": ["SF1: no occupancy data."],
    "market_gaps": [],
    "sources": [{"id": "S1", "title": "الاستراتيجية الوطنية للسياحة", "url": "https://x.eg"}],
}


def test_renders_every_field_shape_as_pdf():
    assert phase_pdf("Research results", FIELDS).startswith(b"%PDF")


def test_arabic_is_shaped_and_reversed_for_drawing():
    # "سلام" in joined forms (final meem first, since the PDF draws left to right).
    assert _text("سلام") == "ﻡﻼﺳ"


def test_wrapped_arabic_keeps_its_first_words_on_the_first_line():
    assert _text("سلام عليكم", width=30).split("<br/>")[0] == _text("سلام")


def test_url_shows_as_a_link_to_its_site():
    assert _text("https://www.youm7.com/story/1?a=1&b=2") == (
        '<a href="https://www.youm7.com/story/1?a=1&amp;b=2" color="#1a5fb4">www.youm7.com</a>'
    )


def test_route_returns_latest_result_as_pdf(monkeypatch):
    result = PhaseResult(
        concept_id="c_1",
        phase=PhaseName.research,
        version=1,
        status=PhaseStatus.done,
        built_from=[],
        fields={k: FieldValue(value=v, content_hash="h") for k, v in FIELDS.items()},
        created_at=datetime.now(UTC),
    )
    monkeypatch.setattr(db, "get_latest_phase_result", lambda concept_id, phase: result)
    response = TestClient(app).get("/concept/c_1/phase/research/pdf")
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert response.content.startswith(b"%PDF")


def test_route_404_without_result(monkeypatch):
    monkeypatch.setattr(db, "get_latest_phase_result", lambda concept_id, phase: None)
    assert TestClient(app).get("/concept/c_1/phase/research/pdf").status_code == 404
