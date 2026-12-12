"""Site analysis agent: the model chooses the tools, code computes every fact."""

import asyncio
import json
from datetime import datetime
from pathlib import Path
from typing import Any, NotRequired, TypedDict

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.types import Checkpointer

from app.phases.research.feedback import with_feedback
from app.phases.research.site.checks import check_summary
from app.phases.research.site.tools.facts import (
    CAIRO,
    always_ask,
    answer_fact,
    ask,
    grid_points,
    road_facts,
    schema_fact,
    sun_facts,
    terrain_facts,
)
from app.phases.research.site.tools.travel import travel_facts
from app.shared.hitl.escalation import AnswerLookup, Escalator
from app.shared.llm import openrouter
from app.shared.schemas_generated.escalation_schema import PhaseName
from app.shared.schemas_generated.research_output_schema import AgentOutput
from app.shared.tools import ToolRun, elevation, osm_around

MAX_TURNS = 7
# the shared "ask the expert" flow; ids look like <concept_id>:research:site_analysis:<field>
ESCALATOR = Escalator(phase=PhaseName.research, agent="site_analysis")
PROMPT = Path(__file__).parent / "prompts" / "analyse_v2.md"
# Rewrites the summary once the expert has answered (same format and rules as analyse_v2).
FINAL_PROMPT = Path(__file__).parent / "prompts" / "summarise_with_answers_v1.md"

# The model reads these descriptions to decide what to call.
TOOLS = {
    "get_map_data": (
        "Roads, nearest major road, land use and points of interest around the pin, plus "
        "the main roads and named landmarks (compounds, malls, universities, hospitals) "
        "within 5 km."
    ),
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
    # The Supervisor's problems with the last answer, on a rerun only (feedback.feedback_for)
    supervisor_feedback: NotRequired[list[dict[str, Any]]]


class SiteState(TypedDict):
    site: dict[str, Any]
    concept_id: NotRequired[str]
    supervisor_feedback: NotRequired[list[dict[str, Any]]]
    facts: list  # tool facts, then the experts' answers as "expert" facts
    escalations: list  # every open question the agent raised
    summary: str  # the final summary, with the expert's answers when there are any
    to_ask: NotRequired[list]  # questions waiting for the expert: {field, escalation}
    tools_chosen: list
    checks: dict


def flash_lite() -> ChatOpenAI:
    return openrouter("google/gemini-3.5-flash-lite")


def build_site_graph(
    model: BaseChatModel | None = None,
    *,
    lookup: AnswerLookup | None = None,
    checkpointer: Checkpointer = None,
):
    """`lookup`: finds answers the expert gave before, reused instead of asking again.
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
        first = with_feedback(first, state.get("supervisor_feedback"))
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

    async def summarise(state: SiteState) -> dict:
        """Rewrite the summary over ALL facts, so the expert's answers replace the "?" lines.
        Nothing answered (no expert fact) -> the agent's summary stays as it is."""
        if not any(f["type"] == "expert" for f in state["facts"]):
            return {}
        answered = {f.get("field") for f in state["facts"] if f["type"] == "expert"}
        numbered = "\n".join(f"F{i}: {f['claim']}" for i, f in enumerate(state["facts"], 1))
        still_open = [e["question"] for e in state["escalations"] if e["field"] not in answered]
        unknown = "\n".join(f"- {q}" for q in still_open) or "(none)"
        task = (
            f"Site: {state['site']['name']}\n\nFacts:\n{numbered}\n\n"
            f"Still unknown:\n{unknown}\n\nYour earlier summary:\n{state['summary']}"
        )
        task = with_feedback(task, state.get("supervisor_feedback"))
        reply = await llm.ainvoke(
            [SystemMessage(FINAL_PROMPT.read_text(encoding="utf-8")), HumanMessage(task)]
        )
        return {"summary": reply.text.strip()}

    def check(state: SiteState) -> dict:
        return {"checks": check_summary(state["summary"], state["facts"])}

    builder = StateGraph(SiteState, input_schema=SiteInput)
    builder.add_node("analyse", analyse)
    decide_node, ask_node = ESCALATOR.nodes(lookup, to_fact=answer_fact, to_schema=schema_fact)
    builder.add_node("decide_escalations", decide_node)
    builder.add_node("ask_expert", ask_node)
    builder.add_node("summarise", summarise)
    builder.add_node("check", check)
    builder.add_edge(START, "analyse")
    builder.add_edge("analyse", "decide_escalations")
    # All queued questions are asked in one pause (one interrupt), then the summary is rewritten.
    builder.add_conditional_edges(
        "decide_escalations",
        lambda state: "ask_expert" if state.get("to_ask") else "summarise",
        ["ask_expert", "summarise"],
    )
    builder.add_edge("ask_expert", "summarise")
    # The checks run on the final summary, against every fact it may cite.
    builder.add_edge("summarise", "check")
    builder.add_edge("check", END)
    return builder.compile(checkpointer=checkpointer)


def agent_output(result: dict[str, Any]) -> dict[str, Any]:
    """The finished site result in the research output shape, `{summary, facts}`.

    The facts keep their order: the summary cites them by position as F1, F2, ..."""
    output = AgentOutput(
        summary=result["summary"],
        facts=[schema_fact(f).model_dump(mode="json") for f in result["facts"]],  # type: ignore[misc]
    )
    return output.model_dump(mode="json")
