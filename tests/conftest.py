from uuid import uuid4

import pytest

from app.phases.research import graph as research_graph
from app.phases.research import interface as research
from app.phases.research import reply
from app.phases.research.gap import gap_analysis
from app.phases.research.gap.gap_analysis import GapReply
from app.phases.research.market.market_research import Synthesis
from app.phases.research.supervisor.supervisor import Supervisor
from app.shared import db
from app.shared.hitl import checkpointer
from app.shared.schemas_generated.research_result_schema import CompetitorsOutput
from tests.site_fakes import sun_only_model
from tests.supervisor_fakes import FixedRecommender, ScriptedReviewer


@pytest.fixture(autouse=True)
def no_real_database(monkeypatch: pytest.MonkeyPatch):
    """Tests never touch the real Supabase or Postgres, even when .env has their keys:
    no answer lookup (nothing answered before) and the in-memory checkpointer.
    A test that needs earlier answers passes its own lookup."""
    monkeypatch.setattr(research, "_answer_lookup", lambda: None)
    monkeypatch.setattr(checkpointer, "_database_url", lambda: "")


class ReplyModel:
    """The chat-reply writer without an LLM: one fixed line."""

    async def ainvoke(self, messages):
        from langchain_core.messages import AIMessage

        return AIMessage(content="Done.")


@pytest.fixture(autouse=True)
def no_real_reply_writer(monkeypatch: pytest.MonkeyPatch):
    """Chat replies (reply.py) are written by a fake model, never OpenRouter."""
    monkeypatch.setattr(reply, "writer", ReplyModel)


@pytest.fixture(autouse=True)
def no_real_competitor_agent(monkeypatch: pytest.MonkeyPatch):
    """The research phase gets a competitor agent that finds nothing (no OSM, Places or LLM).
    tests/test_research_competitors.py puts the real graph back, with faked tools."""

    def fake_agent(model=None, **kwargs):
        async def run(inputs, config=None):
            return {"output": CompetitorsOutput(by_business_type=[])}

        return run

    monkeypatch.setattr(research_graph, "create_competitor_analysis", fake_agent)


class FinishedAgent:
    """An agent graph that finishes at once with a fixed final state (no LLM or APIs)."""

    def __init__(self, final: dict) -> None:
        self.final = final
        self.inputs: list[dict] = []

    async def ainvoke(self, inputs, config=None):
        self.inputs.append(inputs)
        return self.final


EMPTY_MARKET = {
    "output": Synthesis(facts=[], escalations=[], gaps=[], market_gaps=[], summary="No market."),
    "sources": [],
}
EMPTY_SEGMENTS = {"output": {"by_business_type": []}}


@pytest.fixture(autouse=True)
def no_real_market_or_segments(monkeypatch: pytest.MonkeyPatch) -> dict[str, FinishedAgent]:
    """The research phase gets Market and Segments agents that find nothing. A test can
    replace them, or read what they were given (`.inputs`)."""
    agents = {"market": FinishedAgent(EMPTY_MARKET), "segments": FinishedAgent(EMPTY_SEGMENTS)}
    monkeypatch.setattr(research_graph, "build_planning_graph", lambda **kw: agents["market"])
    monkeypatch.setattr(research_graph, "build_segments_graph", lambda **kw: agents["segments"])
    return agents


@pytest.fixture(autouse=True)
def concept_statuses(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    """The concepts table's status updates, in memory (no Supabase)."""
    calls: list[tuple] = []
    monkeypatch.setattr(db, "update_concept_status", lambda *args: calls.append(args))
    return calls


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


class FixedReplyModel:
    """A chat model whose structured output is a fixed reply (no LLM). `.prompts` keeps what
    it was asked."""

    def __init__(self, reply) -> None:
        self.reply = reply
        self.prompts: list[str] = []

    def with_structured_output(self, schema):
        return self

    async def ainvoke(self, prompt, config=None):
        self.prompts.append(prompt)
        return self.reply


@pytest.fixture(autouse=True)
def no_real_gap_model(monkeypatch: pytest.MonkeyPatch) -> FixedReplyModel:
    """Gap analysis gets a model that finds no opportunity. A test can pass its own model."""
    model = FixedReplyModel(GapReply(opportunities=[], not_suitable=[]))
    monkeypatch.setattr(gap_analysis, "opus", lambda: model)
    return model


@pytest.fixture(autouse=True)
def quiet_supervisor(monkeypatch: pytest.MonkeyPatch):
    """The research phase gets a Supervisor that finds nothing and recommends nothing (no
    checks, no LLM), so the flow tests see one pass. The Supervisor itself is tested in
    tests/test_supervisor.py."""
    monkeypatch.setattr(
        research_graph,
        "default_supervisor",
        lambda: Supervisor(
            research_graph.FLOW,
            checks=[],
            reviewer=ScriptedReviewer([]),
            recommender=FixedRecommender(),
        ),
    )
