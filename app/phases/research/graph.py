"""The research phase graph.

Site analysis is real: the site agent runs as a subgraph inside the `site_analysis` node. When
it pauses for the expert (interrupt), the whole research graph pauses with it and is kept in
the checkpointer; resuming re-runs that node, and the site subgraph continues from its own
checkpoint (its costly analyse step is not re-run).

The other agents (market, segments, competitors, gaps) are still the stub; their owners
replace it in plan A6 / B2-B5.
"""

import asyncio
from typing import Any, NotRequired, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import Checkpointer

from app.phases.research.site.site_analysis import SiteInput, agent_output, build_site_graph
from app.shared.hitl import ExpertAnswerStore
from app.shared.phase_contract import ProgressCallback


class ResearchState(TypedDict):
    concept_id: str
    inputs: dict[str, Any]
    site_analysis: NotRequired[dict[str, Any]]  # {summary, facts}, research output shape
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


def build_research_graph(
    on_progress: ProgressCallback | None = None,
    *,
    checkpointer: Checkpointer = None,
    store: ExpertAnswerStore | None = None,
    site_model: BaseChatModel | None = None,
):
    """`checkpointer`: needed for the site agent to pause for the expert.
    `store`: answers the expert gave before (read only). `site_model`: for tests."""
    # No checkpointer of its own: it uses this graph's (checkpointer=None in a subgraph).
    site_graph = build_site_graph(site_model, store=store)

    def report(step: str, percent: int) -> None:
        if on_progress is not None:
            on_progress(step, percent)

    async def site_node(state: ResearchState, config: RunnableConfig) -> dict[str, Any]:
        # Runs again from here on resume: keep everything before the subgraph call cheap.
        report("site_analysis", 0)
        result = await site_graph.ainvoke(site_input(state["concept_id"], state["inputs"]), config)
        return {"site_analysis": agent_output(result)}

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
                "competitors": [],
                "gaps": [],
                "site_constraints": {},
            }
        }

    graph_builder = StateGraph(ResearchState)
    graph_builder.add_node("site_analysis", site_node)
    graph_builder.add_node("research", research_node)
    graph_builder.add_edge(START, "site_analysis")
    graph_builder.add_edge("site_analysis", "research")
    graph_builder.add_edge("research", END)
    return graph_builder.compile(checkpointer=checkpointer)
