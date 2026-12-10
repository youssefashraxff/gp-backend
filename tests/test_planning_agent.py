import sys

import httpx
import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import BaseModel

from app.phases.research.market import market_research as agent
from app.phases.research.market.market_research import (
    Escalation,
    Fact,
    Plan,
    Synthesis,
    agent_output,
    build_planning_graph,
)
from app.shared.schemas_generated.research_output_schema import AgentOutput
from app.shared.tools.base import result
from app.shared.tools.web_search import page_key, real_url

# The module, not the web_search function that app.shared.tools exports under the same name.
search_module = sys.modules["app.shared.tools.web_search"]


class FakeModel(GenericFakeChatModel):
    """Plain calls return `messages` in turn (tool calls included); structured calls return
    `structured`."""

    structured: BaseModel | None = None

    def bind_tools(self, tools, **kwargs):  # type: ignore[override]
        return self

    def with_structured_output(self, schema, **kwargs):  # type: ignore[override]
        return RunnableLambda(lambda _: self.structured)


class FakeEmbeddings(Embeddings):
    """Recorded-style vectors: every text points a new way (no duplicates), except texts in
    `copies`, which point the same way as the text they copy."""

    def __init__(self, copies: dict[str, str] | None = None) -> None:
        self.copies = copies or {}
        self.directions: dict[str, int] = {}
        self.calls = 0

    def _vector(self, text: str) -> list[float]:
        self.calls += 1
        key = self.copies.get(text) or f"{text}#{self.calls}"
        index = self.directions.setdefault(key, len(self.directions))
        return [1.0 if i == index else 0.0 for i in range(64)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embed_documents(texts)  # no thread hop, so parallel searches keep order


@pytest.fixture(autouse=True)
def no_real_embeddings(monkeypatch):
    monkeypatch.setattr(agent, "text_embedding_3_small", lambda: FakeEmbeddings())


def searches(*queries: str, ar: str = "بحث") -> AIMessage:
    calls = [
        {"name": "search", "args": {"group": "prices", "en": q, "ar": ar}, "id": q} for q in queries
    ]
    return AIMessage(content="", tool_calls=calls)


async def test_three_searches_per_subproblem_unique_ids_and_fact_check(monkeypatch):
    queries: list[str] = []

    async def fake_search(text: str, lang="en", sites=None, months=None):
        # The English site search repeats the open search's URL; the Arabic one adds one.
        queries.append(text if sites is None else f"{lang}:{text}:sites")
        hit = {
            "url": f"https://x.eg/{text if lang == 'en' else 'ar'}",
            "title": text,
            "snippet": "s",
            "date": None,
        }
        return result("web_search", "fake", {"text": text}, [hit])

    haiku = FakeModel(
        structured=Plan(subproblems=["part A", "part B"]),
        messages=iter(
            [
                searches("a1", "a2", "a3", "a4"),  # part A asks for 4: run_limit=3 blocks the 4th
                AIMessage(content="answer A [S1]"),
                searches("b1"),  # part B: its own 1 search
                AIMessage(content="answer B [S7]"),
            ]
        ),
    )
    hydrogen = FakeModel(
        messages=iter([]),
        structured=Synthesis(
            facts=[
                Fact(claim="ok", source_ids=["S7"], business_type="general"),
                Fact(claim="bad", source_ids=["S99"], business_type="general"),
            ],
            escalations=[],
            gaps=[],
            market_gaps=[],
            summary="s",
        ),
    )
    monkeypatch.setattr(agent, "haiku", lambda: haiku)
    monkeypatch.setattr(agent, "hydrogen", lambda: hydrogen)
    monkeypatch.setattr(search_module, "web_search", fake_search)

    out = await build_planning_graph().ainvoke({"task": "big task"})

    # 3 Serper calls per search: English open, Arabic on Arabic sites, English on English sites.
    assert queries[:3] == ["a1", "ar:بحث:sites", "en:a1:sites"]
    assert len(queries) == 4 * 3
    # Duplicate URLs within one search are merged: 2 unique sources per search.
    assert [s["id"] for s in out["sources"]] == [f"S{i}" for i in range(1, 9)]
    assert [s["subproblem"] for s in out["sources"]] == ["part A"] * 6 + ["part B"] * 2
    assert [f.claim for f in out["output"].facts] == ["ok"]
    assert any("S99" in g and "bad" in g for g in out["output"].gaps)


async def test_search_drops_a_story_already_returned(monkeypatch):
    async def fake_search(text: str, lang="en", sites=None, months=None):
        if sites is not None:
            return result("web_search", "fake", {"text": text}, [])
        hit = {"url": f"https://{text}.eg", "title": text, "snippet": "launch", "date": None}
        return result("web_search", "fake", {"text": text}, [hit])

    haiku = FakeModel(
        structured=Plan(subproblems=["part A"]),
        messages=iter(
            [searches("ahram"), searches("youm7"), searches("nawy"), AIMessage(content="A")]
        ),
    )
    hydrogen = FakeModel(
        messages=iter([]),
        structured=Synthesis(facts=[], escalations=[], gaps=[], market_gaps=[], summary="s"),
    )
    # youm7 reposted ahram's story; nawy is a different one.
    embeddings = FakeEmbeddings(
        copies={"youm7 launch": "ahram launch", "ahram launch": "ahram launch"}
    )
    monkeypatch.setattr(agent, "haiku", lambda: haiku)
    monkeypatch.setattr(agent, "hydrogen", lambda: hydrogen)
    monkeypatch.setattr(agent, "text_embedding_3_small", lambda: embeddings)
    monkeypatch.setattr(search_module, "web_search", fake_search)

    out = await build_planning_graph().ainvoke({"task": "big task"})

    assert [(s["id"], s["url"]) for s in out["sources"]] == [
        ("S1", "https://ahram.eg"),
        ("S2", "https://nawy.eg"),
    ]


async def test_mixed_script_arabic_is_rejected_before_searching(monkeypatch):
    calls: list[str] = []

    async def fake_search(text: str, **kwargs):
        calls.append(text)
        return result("web_search", "fake", {"text": text}, [])

    monkeypatch.setattr(search_module, "web_search", fake_search)
    haiku = FakeModel(
        structured=Plan(subproblems=["part A"]),
        messages=iter([searches("a1", ar="مدينة obour الجديدة"), AIMessage(content="answer A")]),
    )
    hydrogen = FakeModel(
        messages=iter([]),
        structured=Synthesis(facts=[], escalations=[], gaps=[], market_gaps=[], summary="s"),
    )
    monkeypatch.setattr(agent, "haiku", lambda: haiku)
    monkeypatch.setattr(agent, "hydrogen", lambda: hydrogen)

    out = await build_planning_graph().ainvoke({"task": "t"})

    assert calls == []
    assert out["sources"] == []


async def test_google_redirects_followed_unresolved_dropped_and_pages_merged():
    def google(request: httpx.Request) -> httpx.Response:
        token = request.url.params["url"]
        if token == "ok":
            return httpx.Response(302, headers={"location": "https://youm7.com/story/1"})
        return httpx.Response(200)  # no redirect: can't be followed

    async with httpx.AsyncClient(transport=httpx.MockTransport(google)) as client:
        ok = await real_url("https://www.google.com/goto?url=ok", client)
        bad = await real_url("https://www.google.com/goto?url=bad", client)
        plain = await real_url("https://nawy.com/x", client)

    assert (ok, bad, plain) == ("https://youm7.com/story/1", None, "https://nawy.com/x")
    assert page_key("https://WWW.Youm7.com/story/1/?utm=x") == page_key("https://youm7.com/story/1")


async def test_read_page_reads_a_known_source_once_and_never_counts_as_a_search(monkeypatch):
    fetched: list[tuple[str, str]] = []

    async def fake_search(text: str, **kwargs):
        hit = {"url": "https://nawy.com/heaven-beach", "title": "t", "snippet": "s", "date": None}
        return result("web_search", "fake", {"text": text}, [hit])

    async def fake_fetch(url: str, focus: str):
        fetched.append((url, focus))
        return result("read_page", "fake", {"url": url}, "Chalets from EGP 5M.")

    monkeypatch.setattr(search_module, "web_search", fake_search)
    monkeypatch.setattr(agent, "fetch_page", fake_fetch)
    reads = [
        {"name": "read_page", "args": {"source_id": "S1", "focus": "prices"}, "id": f"r{i}"}
        for i in range(2)
    ] + [{"name": "read_page", "args": {"source_id": "S9", "focus": "x"}, "id": "r9"}]
    haiku = FakeModel(
        structured=Plan(subproblems=["part A"]),
        messages=iter(
            [
                searches("a1", "a2", "a3"),  # the full search budget is still available
                AIMessage(content="", tool_calls=reads),
                AIMessage(content="answer A [S1]"),
            ]
        ),
    )
    hydrogen = FakeModel(
        messages=iter([]),
        structured=Synthesis(facts=[], escalations=[], gaps=[], market_gaps=[], summary="s"),
    )
    monkeypatch.setattr(agent, "haiku", lambda: haiku)
    monkeypatch.setattr(agent, "hydrogen", lambda: hydrogen)

    out = await build_planning_graph().ainvoke({"task": "t"})

    assert fetched == [("https://nawy.com/heaven-beach", "prices")]  # cached, S9 unknown
    assert len(out["sources"]) == 3
    assert out["sources"][0]["read"] == [{"focus": "prices", "ok": True}]


def test_relevant_paragraphs_keeps_matching_ones_in_page_order():
    from app.shared.tools.read_page import relevant_paragraphs

    text = "\n".join(
        [
            "Welcome to our website, the best place to find your dream home today.",
            "Chalet prices in Ain Sokhna start from EGP 5 million for two bedrooms.",
            "Our team is available around the clock to answer every question you have.",
            "Guests complain that the beach is crowded and prices are high in summer.",
        ]
    )
    out = relevant_paragraphs(text, "chalet prices", max_chars=1000)
    assert out.splitlines()[0].startswith("Chalet prices")
    assert "Welcome" not in out
    assert relevant_paragraphs(text, "chalet prices", max_chars=80).count("\n") == 0


def test_subproblem_cap_fits_non_expert_items_at_two_each():
    items = [
        line for line in agent.CHECKLIST.splitlines() if line.startswith("- ") and "**" in line
    ]
    searchable = [line for line in items if "[expert-only]" not in line]
    assert len(searchable) == 14
    assert -(-len(searchable) // 2) == agent.MAX_SUBPROBLEMS


def test_summarize_counts_and_gap_ids():
    from scripts.try_market_agent import summarize

    synthesis = Synthesis(
        facts=[Fact(claim="x", source_ids=["S1"], business_type="gym")],
        escalations=[],
        gaps=["SU1: none", "MD1 (gym): no size"],
        market_gaps=[],
        summary="s",
    )
    run_log = {"steps": [{"node": "synthesize", "output": {"output": synthesis.model_dump()}}]}
    assert (
        summarize(run_log)
        == "facts=1  escalations=0  gaps=2  market_gaps=0  gap ids: SU1, MD1 (gym)"
    )
    assert summarize({"steps": []}) == "no synthesis step"


async def test_market_escalates_once_and_resumes_without_rerunning_search(monkeypatch):
    search_calls = 0

    async def fake_search(text: str, **kwargs):
        nonlocal search_calls
        search_calls += 1
        hit = {
            "url": "https://nawy.com/obour",
            "title": "Prices",
            "snippet": "80k/m2",
            "date": "2026-05-01",
        }
        return result("web_search", "fake", {"text": text}, [hit])

    question = "Does the developer plan to build a competing cafe?"
    haiku = FakeModel(
        structured=Plan(subproblems=["PR1"]),
        messages=iter(
            [
                searches("prices"),
                AIMessage(content="Found prices [S1]."),
                AIMessage(content="Units average 80k/m2 [F1], complementing the plan [F2]."),
            ]
        ),
    )
    hydrogen = FakeModel(
        messages=iter([]),
        structured=Synthesis(
            facts=[Fact(claim="Units average 80k/m2.", source_ids=["S1"], business_type="general")],
            escalations=[
                Escalation(question=question, choices=["Include", "Complement", "Compete"])
            ],
            gaps=[],
            market_gaps=[],
            summary="Units average 80k/m2 [F1].",
        ),
    )
    monkeypatch.setattr(search_module, "web_search", fake_search)
    monkeypatch.setattr(agent, "haiku", lambda: haiku)
    monkeypatch.setattr(agent, "hydrogen", lambda: hydrogen)

    graph = build_planning_graph(checkpointer=InMemorySaver())
    config: RunnableConfig = {"configurable": {"thread_id": "c_1:market"}}
    paused = await graph.ainvoke({"task": "Site: Obour", "concept_id": "c_1"}, config)

    envelope = paused["__interrupt__"][0].value
    assert envelope["type"] == "escalations" and envelope["agent"] == "market_research"
    esc_id = envelope["escalations"][0]["escalation"]["escalation_id"]
    assert esc_id.startswith("c_1:research:market_research:")

    calls_before = search_calls
    done = await graph.ainvoke(
        Command(resume={"answers": [{"escalation_id": esc_id, "answer": "Complement"}]}), config
    )

    assert "__interrupt__" not in done
    assert search_calls == calls_before  # resumed from ask_expert, did not re-run solve
    assert done["output"].escalations == []
    assert [f.source_ids for f in done["output"].facts] == [["S1"], ["E1"]]
    assert "[F2]" in done["output"].summary
    validated = AgentOutput.model_validate(agent_output(done))
    assert [f.evidence.fact_type.value for f in validated.facts] == ["retrieved", "expert"]
    assert validated.facts[1].evidence.source.ref == esc_id


async def test_market_reuses_earlier_answer_without_pausing(monkeypatch):
    question = "Does the coastal setback rule apply?"
    field = agent._field(question)
    esc_id = f"c_2:research:market_research:{field}"

    def fake_lookup(concept_id: str, f: str):
        if (concept_id, f) == ("c_2", field):
            return {
                "escalation_id": esc_id,
                "answer": "Exempt",
                "answered_at": "2026-12-01T10:00:00+00:00",
            }
        return None

    async def fake_search(text: str, **kwargs):
        return result("web_search", "fake", {"text": text}, [])

    haiku = FakeModel(
        structured=Plan(subproblems=["SF1"]),
        messages=iter(
            [AIMessage(content="Done."), AIMessage(content="Plot is exempt from setback [F1].")]
        ),
    )
    hydrogen = FakeModel(
        messages=iter([]),
        structured=Synthesis(
            facts=[],
            escalations=[Escalation(question=question, choices=["Applies", "Exempt"])],
            gaps=[],
            market_gaps=[],
            summary="No findings.",
        ),
    )
    monkeypatch.setattr(search_module, "web_search", fake_search)
    monkeypatch.setattr(agent, "haiku", lambda: haiku)
    monkeypatch.setattr(agent, "hydrogen", lambda: hydrogen)

    graph = build_planning_graph(lookup=fake_lookup, checkpointer=InMemorySaver())
    out = await graph.ainvoke(
        {"task": "Site: Sokhna", "concept_id": "c_2"},
        {"configurable": {"thread_id": "c_2:market"}},
    )

    assert "__interrupt__" not in out
    assert out["output"].escalations == []
    assert "Exempt" in out["output"].facts[0].claim
    assert AgentOutput.model_validate(agent_output(out)).facts[0].evidence.source.ref == esc_id


def test_market_field_and_choices_handle_arabic_and_bounds():
    assert agent._field("هل يوجد قرار إزالة؟") != agent._field("هل المطور لديه خطة؟")
    assert len(agent._choices(["Only one"])) == 2
    assert len(agent._choices(["A", "B", "C", "D", "E"])) == 4
