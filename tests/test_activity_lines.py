"""What the live chat shows while an agent works (app/phases/research/activity.py)."""

import importlib
from typing import TypedDict

import pytest
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph

from app.phases.research.activity import tool_text, with_activity
from app.shared.hitl.checkpointer import AGENT_STATE_TYPES


@tool
async def search(en: str, ar: str) -> str:
    """Search.

    Args:
        en: English query.
        ar: Arabic query.
    """
    return "ok"


class State(TypedDict):
    n: int


async def plan(state: State) -> dict:
    return {"n": 1}


async def solve(state: State, config) -> dict:
    await search.ainvoke({"en": "office rents New Cairo 2026", "ar": "إيجارات"}, config)
    await search.ainvoke({"en": "office rents New Cairo 2026", "ar": "إيجارات"}, config)
    return {"n": 2}


def graph():
    g = StateGraph(State)
    g.add_node("plan", plan)
    g.add_node("solve", solve)
    g.add_node("mystery", plan)  # not in NODE_TEXT: says nothing
    g.add_edge(START, "plan")
    g.add_edge("plan", "solve")
    g.add_edge("solve", "mystery")
    g.add_edge("mystery", END)
    return g.compile()


@pytest.mark.asyncio
async def test_nodes_and_tool_calls_become_lines_without_repeats() -> None:
    lines: list[str] = []
    await graph().ainvoke({"n": 0}, with_activity({}, lines.append))
    assert lines == [
        "Planning what to find out about the market",
        "Researching each market question",
        "Searching the web: office rents New Cairo 2026",
    ]


def test_tool_text_names_what_is_looked_at() -> None:
    assert tool_text("get_terrain", {}) == "Measuring ground height and slope"
    assert tool_text("read_page", {"focus": "rents"}) == "Reading a source about rents"
    assert tool_text("whatever_tool", {}) == "Using whatever tool"
    assert len(tool_text("search", {"en": "x" * 300}) or "") <= 110


def test_agent_state_types_in_the_checkpoint_allowlist_exist() -> None:
    for module, name in AGENT_STATE_TYPES:
        assert hasattr(importlib.import_module(module), name), f"{module}.{name}"


def test_every_model_has_an_answer_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.shared.llm import MAX_TOKENS, openrouter

    monkeypatch.setenv("OPENAI_API_KEY", "x")  # no key in tests; nothing is called
    assert openrouter("x/y").max_tokens == MAX_TOKENS
    assert openrouter("x/y", max_tokens=500).max_tokens == 500


async def test_areas_containing_names_the_district(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.shared.tools import osm

    cache = {
        "meta": {"boxes": []},
        "areas": [
            {"tags": {"name": "New Cairo City"}, "bbox": [], "inside": True},
            {"tags": {"name": "Cairo"}, "bbox": [], "inside": True},
            {"tags": {"name": "El Salam City"}, "bbox": [], "inside": False},
        ],
    }
    monkeypatch.setattr(osm, "load", lambda path: cache)
    monkeypatch.setattr(osm, "_in_boxes", lambda box, boxes: True)
    monkeypatch.setattr(osm, "_hits", lambda bbox, box: True)
    monkeypatch.setattr(osm, "_in_area", lambda lat, lng, a: a["inside"])
    assert await osm.areas_containing(29.9885, 31.5398) == ["New Cairo City", "Cairo"]


def test_market_task_names_the_area() -> None:
    from app.phases.research.market.market_research import task_from_input

    task = task_from_input(
        {"site": {"lat": 29.9885, "lng": 31.5398, "area": "New Cairo City, Cairo"}}
    )
    assert "Area: New Cairo City, Cairo" in task
