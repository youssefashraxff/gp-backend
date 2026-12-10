from uuid import uuid4

import pytest

from app.phases.research import graph as research_graph
from app.phases.research import interface as research
from app.shared.hitl import checkpointer
from app.shared.schemas_generated.research_result_schema import CompetitorsOutput
from tests.site_fakes import sun_only_model


@pytest.fixture(autouse=True)
def no_real_database(monkeypatch: pytest.MonkeyPatch):
    """Tests never touch the real Supabase or Postgres, even when .env has their keys:
    no answer lookup (nothing answered before) and the in-memory checkpointer.
    A test that needs earlier answers passes its own lookup."""
    monkeypatch.setattr(research, "_answer_lookup", lambda: None)
    monkeypatch.setattr(checkpointer, "_database_url", lambda: "")


@pytest.fixture(autouse=True)
def no_real_competitor_agent(monkeypatch: pytest.MonkeyPatch):
    """The research phase gets a competitor agent that finds nothing (no OSM, Places or LLM).
    tests/test_research_competitors.py puts the real graph back, with faked tools."""

    def fake_agent(model=None, **kwargs):
        async def run(inputs, config=None):
            return {"output": CompetitorsOutput(by_business_type=[])}

        return run

    monkeypatch.setattr(research_graph, "create_competitor_analysis", fake_agent)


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
