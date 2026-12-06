import httpx
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel

from app.phases.research import agent
from app.phases.research.agent import Fact, Plan, Synthesis, build_planning_graph
from app.shared.tools.base import result


class FakeModel(GenericFakeChatModel):
    """Plain calls return `messages` in turn (tool calls included); structured calls return
    `structured`."""

    structured: BaseModel | None = None

    def bind_tools(self, tools, **kwargs):  # type: ignore[override]
        return self

    def with_structured_output(self, schema, **kwargs):  # type: ignore[override]
        return RunnableLambda(lambda _: self.structured)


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
            summary="s",
        ),
    )
    monkeypatch.setattr(agent, "haiku", lambda: haiku)
    monkeypatch.setattr(agent, "hydrogen", lambda: hydrogen)
    monkeypatch.setattr(agent, "web_search", fake_search)

    out = await build_planning_graph().ainvoke({"task": "big task"})

    # 3 Serper calls per search: English open, Arabic on Arabic sites, English on English sites.
    assert queries[:3] == ["a1", "ar:بحث:sites", "en:a1:sites"]
    assert len(queries) == 4 * 3
    # Duplicate URLs within one search are merged: 2 unique sources per search.
    assert [s["id"] for s in out["sources"]] == [f"S{i}" for i in range(1, 9)]
    assert [s["subproblem"] for s in out["sources"]] == ["part A"] * 6 + ["part B"] * 2
    assert [f.claim for f in out["output"].facts] == ["ok"]
    assert any("S99" in g and "bad" in g for g in out["output"].gaps)


async def test_mixed_script_arabic_is_rejected_before_searching(monkeypatch):
    calls: list[str] = []

    async def fake_search(text: str, **kwargs):
        calls.append(text)
        return result("web_search", "fake", {"text": text}, [])

    monkeypatch.setattr(agent, "web_search", fake_search)
    haiku = FakeModel(
        structured=Plan(subproblems=["part A"]),
        messages=iter([searches("a1", ar="مدينة obour الجديدة"), AIMessage(content="answer A")]),
    )
    hydrogen = FakeModel(
        messages=iter([]), structured=Synthesis(facts=[], escalations=[], gaps=[], summary="s")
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
        ok = await agent.real_url("https://www.google.com/goto?url=ok", client)
        bad = await agent.real_url("https://www.google.com/goto?url=bad", client)
        plain = await agent.real_url("https://nawy.com/x", client)

    assert (ok, bad, plain) == ("https://youm7.com/story/1", None, "https://nawy.com/x")
    assert agent.page_key("https://WWW.Youm7.com/story/1/?utm=x") == agent.page_key(
        "https://youm7.com/story/1"
    )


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
        summary="s",
    )
    run_log = {"steps": [{"node": "synthesize", "output": {"output": synthesis.model_dump()}}]}
    assert summarize(run_log) == "facts=1  escalations=0  gaps=2  gap ids: SU1, MD1 (gym)"
    assert summarize({"steps": []}) == "no synthesis step"
