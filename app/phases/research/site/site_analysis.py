"""Site analysis agent: the model chooses the tools, code computes every fact."""

import asyncio
import json
from datetime import datetime
from pathlib import Path
from typing import Any, NotRequired, TypedDict

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.types import Checkpointer

from app.phases.research.site.checks import check_summary
from app.phases.research.site.escalation import make_ask_node, make_decide_node, next_step
from app.phases.research.site.tools.facts import (
    CAIRO,
    always_ask,
    ask,
    grid_points,
    road_facts,
    sun_facts,
    terrain_facts,
)
from app.phases.research.site.tools.travel import travel_facts
from app.shared.hitl import ExpertAnswerStore
from app.shared.llm import openrouter
from app.shared.tools import ToolRun, elevation, osm_around

MAX_TURNS = 7
PROMPT = Path(__file__).parent / "prompts" / "analyse_v2.md"

# The model reads these descriptions to decide what to call.
TOOLS = {
    "get_map_data": "Roads, nearest major road, land use and points of interest around the pin.",
    "get_terrain": "Ground height and slope around the pin.",
    "get_sun": "Sunrise, sunset and midday sun height on 21 June and 21 December.",
    "get_travel_times": "Predicted driving time and distance from the pin to major areas.",
}
IF_SKIPPED = {
    "get_map_data": "Which roads and land uses surround the site?",
    "get_terrain": "Is the plot flat or sloped?",
    "get_sun": "How is the plot oriented to the sun?",
    "get_travel_times": "What are the predicted drive times to nearby areas?",
}
# The same field names the tools use when they fail, so one stored answer covers both.
SKIPPED_FIELD = {
    "get_map_data": "access_roads",
    "get_terrain": "terrain",
    "get_sun": "sun",
    "get_travel_times": "drive_times",
}


async def run_tool(name: str, site: dict[str, Any], tools: ToolRun):
    lat, lng = site["lat"], site["lng"]
    if name == "get_map_data":
        res = await tools.call(osm_around, lat=lat, lng=lng)
        if res.status == "error" and "no OSM cache" in res.error:
            raise RuntimeError(res.error)  # setup mistake
        return road_facts(res)
    if name == "get_terrain":
        return terrain_facts(await tools.call(elevation, points=grid_points(lat, lng)))
    if name == "get_travel_times":
        return await travel_facts(lat, lng, tools)
    return sun_facts(lat, lng, datetime.now(CAIRO).year), []


class Ledger:
    """What one run has collected."""

    def __init__(self, site: dict[str, Any]) -> None:
        self.site = site
        self.facts: list = []
        self.escalations: list = always_ask()
        self.tools = ToolRun()
        self.used: set[str] = set()
        self.lock = asyncio.Lock()  # keeps the F numbers in the order asked

    async def look_up(self, name: str) -> str:
        async with self.lock:
            if name in self.used:
                return json.dumps({"error": "already called: use the facts you received"})
            self.used.add(name)
            found, questions = await run_tool(name, self.site, self.tools)
            new = {f"F{len(self.facts) + i}": f["claim"] for i, f in enumerate(found, 1)}
            self.facts += found
            self.escalations += questions
            out = {"facts": new, "unknown": [q["question"] for q in questions]}
            return json.dumps(out, ensure_ascii=False)


def langchain_tools(ledger: Ledger) -> list:
    def make(name: str, description: str):
        async def call() -> str:
            return await ledger.look_up(name)

        return StructuredTool.from_function(coroutine=call, name=name, description=description)

    return [make(name, description) for name, description in TOOLS.items()]


class SiteInput(TypedDict):
    site: dict[str, Any]
    concept_id: NotRequired[str]  # keys the expert answers; the site name is used if missing


class SiteState(TypedDict):
    site: dict[str, Any]
    concept_id: NotRequired[str]
    facts: list  # tool facts, then the experts' answers as "expert" facts
    escalations: list  # every open question the agent raised
    summary: str
    tools_chosen: list
    checks: dict
    to_ask: NotRequired[list]  # questions still waiting for the expert
    expert_answers: NotRequired[list]  # answered escalations (gp-schemas Escalation dicts)
    escalation_log: NotRequired[list]  # one should_escalate() decision per field


def flash_lite() -> ChatOpenAI:
    return openrouter("google/gemini-3.5-flash-lite")


def build_site_graph(
    model: BaseChatModel | None = None,
    *,
    store: ExpertAnswerStore | None = None,
    checkpointer: Checkpointer = None,
):
    """`store`: expert answers given before, reused instead of asking again.
    `checkpointer`: needed to pause for the expert (interrupt). Leave it None when this graph
    is a subgraph: it then uses the parent graph's checkpointer."""
    llm = model or flash_lite()

    async def analyse(state: SiteState) -> dict:
        ledger = Ledger(state["site"])
        agent = create_agent(
            llm,
            tools=langchain_tools(ledger),
            system_prompt=PROMPT.read_text(encoding="utf-8"),
            middleware=[ModelCallLimitMiddleware(run_limit=MAX_TURNS, exit_behavior="error")],
        )
        unknown = "\n".join(f"- {e['question']} ({e['reason']})" for e in ledger.escalations)
        first = f"Site: {state['site']['name']}\n\nUnknown, to be asked to the expert:\n{unknown}"
        result = await agent.ainvoke({"messages": [HumanMessage(first)]})

        replies = [m for m in result["messages"] if isinstance(m, AIMessage)]
        called = [c["name"] for m in replies for c in m.tool_calls]
        skipped = [
            ask(
                SKIPPED_FIELD[n],
                IF_SKIPPED[n],
                f"The agent did not call {n}.",
                ["I know this", "A site visit is needed"],
            )
            for n in TOOLS
            if n not in called
        ]
        return {
            "facts": ledger.facts,
            "escalations": ledger.escalations + skipped,
            "summary": replies[-1].text.strip(),
            "tools_chosen": called,
        }

    def check(state: SiteState) -> dict:
        return {"checks": check_summary(state["summary"], state["facts"])}

    builder = StateGraph(SiteState, input_schema=SiteInput)
    builder.add_node("analyse", analyse)
    builder.add_node("check", check)
    builder.add_node("decide_escalations", make_decide_node(store))
    builder.add_node("ask_expert", make_ask_node(store))
    builder.add_edge(START, "analyse")
    builder.add_edge("analyse", "check")
    builder.add_edge("check", "decide_escalations")
    # Ask the queued questions one at a time: each pause is one interrupt.
    builder.add_conditional_edges("decide_escalations", next_step, ["ask_expert", END])
    builder.add_conditional_edges("ask_expert", next_step, ["ask_expert", END])
    return builder.compile(checkpointer=checkpointer)
