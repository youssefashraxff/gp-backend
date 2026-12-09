from uuid import uuid4

import pytest

from app.phases.research import interface as research
from app.shared.hitl import checkpointer
from tests.site_fakes import sun_only_model


@pytest.fixture(autouse=True)
def no_real_database(monkeypatch: pytest.MonkeyPatch):
    """Tests never touch the real Supabase or Postgres, even when .env has their keys:
    no answer store (nothing answered before) and the in-memory checkpointer.
    A test that needs a store or the database passes its own fake."""
    monkeypatch.setattr(research, "_answer_store", lambda: None)
    monkeypatch.setattr(checkpointer, "_database_url", lambda: "")


@pytest.fixture
def fake_site_model(monkeypatch: pytest.MonkeyPatch):
    """The research phase runs the site agent with the fake model (no LLM, no paid APIs)."""
    model = sun_only_model()
    monkeypatch.setattr(research, "site_model", model)
    return model


@pytest.fixture
def concept_id() -> str:
    """A fresh concept id, so tests never share a checkpointer thread."""
    return f"c_{uuid4().hex[:8]}"
