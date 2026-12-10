"""The research phase graph.

Site analysis is real: the site agent runs as a subgraph inside the `site_analysis` node. When
it pauses for the expert (interrupt), the whole research graph pauses with it and is kept in
the checkpointer; resuming re-runs that node, and the site subgraph continues from its own
checkpoint (its costly analyse step is not re-run).

Competitors is real too (plan B5): it runs beside site analysis, as its own subgraph, and
can pause for the expert in the same way (both agents' questions then wait together).
Without business types it only lists the places around the site (no classification).

The other agents (market, segments, gaps) are still the stub; their owners replace it in
plan A6 / B2-B4.
"""

import asyncio
from typing import Any, NotRequired, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import Checkpointer

from app.phases.research.competitor.competitor_analysis import (
    CompetitorInput,
    create_competitor_analysis,
)
from app.phases.research.site.site_analysis import SiteInput, agent_output, build_site_graph
from app.shared.hitl.escalation import AnswerLookup
from app.shared.phase_contract import ProgressCallback


class ResearchState(TypedDict):
    concept_id: str
    inputs: dict[str, Any]
    site_analysis: NotRequired[dict[str, Any]]  # {summary, facts}, research output shape
    competitors: NotRequired[dict[str, Any]]  # CompetitorsOutput as JSON
    # The research node adds this field after completing the simulated steps.
    output: NotRequired[dict[str, Any]]


def site_input(concept_id: str, inputs: dict[str, Any]) -> SiteInput:
    """The site agent's input from the concept input. The concept's site name is optional,
    and the agent needs one for its questions, so the coordinates stand in for it."""
    site = inputs["site"]
    name = site.get("name") or f"{site['lat']:.5f}, {site['lng']:.5f}"
    return SiteInput(
        concept_id=concept_id, site={"name": name, "lat": site["lat"], "lng": site["lng"]}
    )


def competitor_input(concept_id: str, inputs: dict[str, Any]) -> CompetitorInput:
    """The competitor agent's input from the concept input."""
    site = inputs["site"]
    return CompetitorInput(
        concept_id=concept_id,
        site={"name": site.get("name"), "lat": site["lat"], "lng": site["lng"]},
        business_types=[str(t) for t in inputs.get("business_types") or []],
    )


def build_research_graph(
    on_progress: ProgressCallback | None = None,
    *,
    checkpointer: Checkpointer = None,
    lookup: AnswerLookup | None = None,
    site_model: BaseChatModel | None = None,
    competitor_model: BaseChatModel | None = None,
):
    """`checkpointer`: needed for the agents to pause for the expert.
    `lookup`: finds answers the expert gave before. `site_model`, `competitor_model`: for tests."""
    # No checkpointer of its own: it uses this graph's (checkpointer=None in a subgraph).
    site_graph = build_site_graph(site_model, lookup=lookup)

    # Built on first use: most runs without business types never need its model.
    competitors_run: list[Any] = []

    def competitor_run():
        if not competitors_run:
            competitors_run.append(create_competitor_analysis(competitor_model, lookup=lookup))
        return competitors_run[0]

    def report(step: str, percent: int) -> None:
        if on_progress is not None:
            on_progress(step, percent)

    async def site_node(state: ResearchState, config: RunnableConfig) -> dict[str, Any]:
        # Runs again from here on resume: keep everything before the subgraph call cheap.
        report("site_analysis", 0)
        result = await site_graph.ainvoke(site_input(state["concept_id"], state["inputs"]), config)
        return {"site_analysis": agent_output(result)}

    async def competitors_node(state: ResearchState, config: RunnableConfig) -> dict[str, Any]:
        # Runs again from here on resume: keep everything before the subgraph call cheap.
        inputs = competitor_input(state["concept_id"], state["inputs"])
        result = await competitor_run()(inputs, config)
        return {"competitors": result["output"].model_dump(mode="json")}

    async def research_node(state: ResearchState) -> dict[str, Any]:
        # simulating four research steps, each taking half a second
        # and reporting progress if a callback is provided.
        steps = ("market_research", "segments", "competitors", "gaps")

        for completed, step in enumerate(steps, start=1):
            await asyncio.sleep(0.5)  # simualte work being done
            report(step, completed * 100 // len(steps))

        return {
            "output": {
                "site_analysis": state.get("site_analysis"),
                "target_segments": [{"name": "Young families", "share": 0.4}],
                "competitors": state.get("competitors", {"by_business_type": []}),
                "gaps": [],
                "site_constraints": {},
            }
        }

    graph_builder = StateGraph(ResearchState)
    graph_builder.add_node("site_analysis", site_node)
    graph_builder.add_node("competitors", competitors_node)
    graph_builder.add_node("research", research_node)
    graph_builder.add_edge(START, "site_analysis")
    graph_builder.add_edge(START, "competitors")
    # "research" waits for both agents.
    graph_builder.add_edge(["site_analysis", "competitors"], "research")
    graph_builder.add_edge("research", END)
    return graph_builder.compile(checkpointer=checkpointer)
