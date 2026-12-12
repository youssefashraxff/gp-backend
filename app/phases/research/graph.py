"""The research phase graph: the six agents in the spec order (spec section 1).

    START ─┬─ site_analysis ───┐
           ├─ market_research ─┤
           └─ competitors ─ segments ─┴─ gap_analysis ─ supervisor ─ finish ─ END

Site analysis, Market research and Competitors start together. Segments starts after
Competitors, because it reads only Competitors' result (spec 6.4). Gap analysis waits for all
four, then the Supervisor reviews everything (spec 6.6).

The edges come from `FLOW` (who reads what, flow.py). The Supervisor may send the run back:
it restarts from the three first agents, and each agent does real work again only if the
Supervisor flagged it or its inputs changed (`skip_if_unchanged`); the others keep their saved
answer at once. At most 2 such rounds. Then it recommends the business types.

Each real agent runs as a subgraph inside its node. When one pauses for the expert
(interrupt), the whole research graph pauses with it and is kept in the checkpointer; resuming
re-runs that node, and the agent's subgraph continues from its own checkpoint (its costly
steps are not run again). Agents that pause at the same time wait together.

Shared state, not hand-offs (spec 5.9): each node returns only its own key.
"""

import asyncio
from collections.abc import Callable
from typing import Any, NotRequired

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, StateGraph
from langgraph.types import Checkpointer

from app.phases.research.activity import with_activity
from app.phases.research.competitor.competitor_analysis import (
    CompetitorInput,
    create_competitor_analysis,
)
from app.phases.research.competitor.escalation import answered_types
from app.phases.research.feedback import feedback_for
from app.phases.research.flow import INPUT_KEY, AgentSpec, LoopState
from app.phases.research.flow_graph import wire_review_loop
from app.phases.research.gap import gap_analysis as gap
from app.phases.research.market import market_research as market
from app.phases.research.market.market_research import build_planning_graph
from app.phases.research.reply import write_reply
from app.phases.research.segments import segment_analysis as segments
from app.phases.research.segments.segment_analysis import SegmentsInput, build_segments_graph
from app.phases.research.site.site_analysis import SiteInput, agent_output, build_site_graph
from app.phases.research.supervisor.supervisor import Supervisor
from app.shared.hitl.escalation import AnswerLookup
from app.shared.phase_contract import ProgressCallback
from app.shared.tools.osm import areas_containing

# The progress_agent names (spec 5.8), in the order the agents start.
AGENTS = (
    "site_analysis",
    "market_research",
    "competitors",
    "segments",
    "gap_analysis",
    "supervisor",
)

# The phase output fields (spec 5.7): what is saved as the research result.
OUTPUT_FIELDS = (
    "site_analysis",
    "market",
    "competitors",
    "segments",
    "gaps",
    "supervisor_review",
    "recommended_business_types",
)


# Who reads what (spec 5.5, 5.7). The graph's edges and the Supervisor's reruns come from it.
FLOW: list[AgentSpec] = [
    AgentSpec("site_analysis", writes="site_analysis", reads=(INPUT_KEY,)),
    AgentSpec("market_research", writes="market", reads=(INPUT_KEY,)),
    AgentSpec(
        "competitors",
        writes="competitors",
        reads=(INPUT_KEY,),
        also_writes=("competitor_places", "competitor_expert_answers"),
    ),
    AgentSpec("segments", writes="segments", reads=(INPUT_KEY, "competitor_places")),
    AgentSpec(
        "gap_analysis",
        writes="gaps",
        reads=(
            INPUT_KEY,
            "site_analysis",
            "market",
            "competitors",
            "competitor_places",
            "segments",
        ),
    ),
]


def default_supervisor() -> Supervisor:
    """The real Supervisor (strong LLM reviewer and recommender). Tests replace this."""
    return Supervisor(FLOW)


class ResearchState(LoopState):
    concept_id: str
    inputs: dict[str, Any]
    site_analysis: NotRequired[dict[str, Any]]  # {summary, facts}
    market: NotRequired[dict[str, Any]]  # {summary, facts}
    competitors: NotRequired[dict[str, Any]]  # CompetitorsOutput as JSON
    # What Competitors found around the site (businesses, search_radius_m): Segments' input.
    # Kept in the state only, not saved in the result.
    competitor_places: NotRequired[dict[str, Any]]
    # The requested business types the expert already answered for ({business_type, answer}),
    # e.g. "there are none nearby". Kept in the state only; the Supervisor counts them as covered.
    competitor_expert_answers: NotRequired[list[dict[str, Any]]]
    segments: NotRequired[dict[str, Any]]  # SegmentsOutput as JSON
    gaps: NotRequired[dict[str, Any]]  # GapsOutput as JSON: the ranked opportunities
    output: NotRequired[dict[str, Any]]  # the finished result: the OUTPUT_FIELDS


def site_name(inputs: dict[str, Any]) -> str:
    """The concept's site name is optional, and the agents need one for their questions, so
    the coordinates stand in for it."""
    site = inputs["site"]
    return site.get("name") or f"{site['lat']:.5f}, {site['lng']:.5f}"


# Every *_input below takes the Supervisor's feedback for that agent (spec 5.9). It is added
# only on a rerun, so a first run's input is exactly as before.


def site_input(
    concept_id: str, inputs: dict[str, Any], feedback: list[dict[str, Any]] | None = None
) -> SiteInput:
    """The site agent's input from the concept input."""
    site = inputs["site"]
    out = SiteInput(
        concept_id=concept_id,
        site={"name": site_name(inputs), "lat": site["lat"], "lng": site["lng"]},
    )
    if feedback:
        out["supervisor_feedback"] = feedback
    return out


def competitor_input(
    concept_id: str, inputs: dict[str, Any], feedback: list[dict[str, Any]] | None = None
) -> CompetitorInput:
    """The competitor agent's input from the concept input."""
    site = inputs["site"]
    out = CompetitorInput(
        concept_id=concept_id,
        site={"name": site.get("name"), "lat": site["lat"], "lng": site["lng"]},
        business_types=[str(t) for t in inputs.get("business_types") or []],
    )
    if feedback:
        out["supervisor_feedback"] = feedback
    return out


def market_input(
    concept_id: str, inputs: dict[str, Any], feedback: list[dict[str, Any]] | None = None
) -> market.PlanInput:
    """The market agent's input: a short task text built from the concept input."""
    out = market.PlanInput(concept_id=concept_id, task=market.task_from_input(inputs))
    if feedback:
        out["supervisor_feedback"] = feedback
    return out


def segments_input(
    state: ResearchState, feedback: list[dict[str, Any]] | None = None
) -> SegmentsInput:
    """The segments agent's input: the site and what Competitors found around it."""
    site = state["inputs"]["site"]
    out = SegmentsInput(
        concept_id=state["concept_id"],
        site={"name": site_name(state["inputs"]), "lat": site["lat"], "lng": site["lng"]},
        competitors=state.get("competitor_places") or {"businesses": []},
    )
    if feedback:
        out["supervisor_feedback"] = feedback
    return out


EXAMPLES_PER_CATEGORY = 3


def examples(result: dict[str, Any], facts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The busiest places of each category (most Google reviews), as named examples with
    their distance: "Sports: Wadi Degla Club". Each keeps its Google Places evidence."""
    category = {
        b.get("place_id"): b.get("category", "other") for b in result.get("businesses") or []
    }
    found: dict[str, list[dict[str, Any]]] = {}
    for f in facts:
        v = f.get("value")
        if not f["label"].startswith("Competitor discovered") or not isinstance(v, dict):
            continue
        found.setdefault(category.get(v.get("place_id"), "other"), []).append(f)
    out = []
    for cat, items in found.items():
        items.sort(key=lambda f: f["value"].get("review_count") or 0, reverse=True)
        for f in items[:EXAMPLES_PER_CATEGORY]:
            v = f["value"]
            said = [f"{v['distance_from_site_m']} m from the site"]
            if v.get("rating") is not None:
                said.append(f"rated {v['rating']} ({v.get('review_count') or 0} reviews)")
            out.append(
                {**f, "label": f"{cat.capitalize()}: {v.get('name')}", "value": ", ".join(said)}
            )
    return out


def competitors_overview(result: dict[str, Any]) -> dict[str, Any]:
    """What Competitors found around the site, whatever types were asked (CompetitorsOutput
    summary and facts): the search radius, the places per category and the expert's answers.
    Not every place: those stay in the state for Segments (the saved result would be huge)."""

    def as_dict(fact: Any) -> dict[str, Any]:
        return fact.model_dump(mode="json") if hasattr(fact, "model_dump") else dict(fact)

    facts = [as_dict(f) for f in result.get("facts") or []]
    keep = [
        f
        for f in facts
        if f["label"].startswith("Places found by category")
        or f["evidence"]["fact_type"] == "expert"
    ]
    radius = [as_dict(f) for f in result.get("radius_facts") or []]
    keep = radius + [f for f in keep if f not in radius] + examples(result, facts)
    found = len(result.get("businesses") or [])
    km = (result.get("search_radius_m") or 0) / 1000
    summary = f"Found {found} places within {km:g} km of the site."
    by_category = next((f for f in keep if f["label"].startswith("Places found by category")), None)
    if by_category:
        summary += " " + by_category["label"].replace("Places found by category: ", "By category: ")
    return {"summary": summary, "facts": keep}


def build_research_graph(
    on_progress: ProgressCallback | None = None,
    *,
    checkpointer: Checkpointer = None,
    lookup: AnswerLookup | None = None,
    site_model: BaseChatModel | None = None,
    competitor_model: BaseChatModel | None = None,
    gap_model: BaseChatModel | None = None,
):
    """`checkpointer`: needed for the agents to pause for the expert.
    `lookup`: finds answers the expert gave before. `site_model`, `competitor_model`,
    `gap_model`: for tests."""
    # No checkpointer of their own: the agents use this graph's (checkpointer=None in a subgraph).
    site_graph = build_site_graph(site_model, lookup=lookup)

    # Built on first use, inside the node: building them creates their model clients.
    built: dict[str, Any] = {}

    def lazily(name: str, build: Callable[[], Any]) -> Any:
        if name not in built:
            built[name] = build()
        return built[name]

    # Which agents have finished, for the phase percent. A resumed run starts a new graph,
    # so each node also counts the agents whose output is already in the state.
    finished: set[str] = set()

    def deliver(field: str, value: Any) -> None:
        """An agent's result as soon as it is done, when the caller takes it (the phase
        activity's progress has an `output` method; a plain callback has none). Its chat
        reply (reply.py) is written in the background and follows a few seconds later, so the
        next agents don't wait for it."""
        send = getattr(on_progress, "output", None)
        if send is None:
            return
        send(field, value)
        task = asyncio.create_task(write_reply(field, value))
        task.add_done_callback(
            lambda t: t.cancelled() or t.exception() or on_progress.reply(field, t.result())  # type: ignore[union-attr]
        )
        on_progress.track(task)  # type: ignore[union-attr]

    def report(state: ResearchState, agent: str, step: str) -> None:
        finished.update(a for a, key in DONE_KEY.items() if state.get(key) is not None)
        if step == "done":
            finished.add(agent)
        if on_progress is not None:
            on_progress(agent, step, len(finished) * 100 // len(AGENTS))

    def live(state: ResearchState, agent: str, config: RunnableConfig) -> RunnableConfig:
        """`config` that reports what the agent is doing (its steps and tool calls) as
        progress steps, so the chat can show it live (activity.py)."""
        return with_activity(config, lambda text: report(state, agent, text))

    # Each node runs again from its first line on resume: keep everything before the
    # subgraph call cheap.

    async def site_node(state: ResearchState, config: RunnableConfig) -> dict[str, Any]:
        report(state, "site_analysis", "started")
        feedback = feedback_for(state, "site_analysis")
        result = await site_graph.ainvoke(
            site_input(state["concept_id"], state["inputs"], feedback),
            live(state, "site_analysis", config),
        )
        output = agent_output(result)
        deliver("site_analysis", output)
        report(state, "site_analysis", "done")
        return {"site_analysis": output}

    async def market_node(state: ResearchState, config: RunnableConfig) -> dict[str, Any]:
        report(state, "market_research", "started")
        graph = lazily("market", lambda: build_planning_graph(lookup=lookup))
        feedback = feedback_for(state, "market_research")
        site = state["inputs"]["site"]
        areas = await areas_containing(site["lat"], site["lng"])
        inputs = {**state["inputs"], "site": {**site, "area": ", ".join(areas)}}
        result = await graph.ainvoke(
            market_input(state["concept_id"], inputs, feedback),
            live(state, "market_research", config),
        )
        output = market.agent_output(result)
        deliver("market", output)
        report(state, "market_research", "done")
        return {"market": output}

    async def competitors_node(state: ResearchState, config: RunnableConfig) -> dict[str, Any]:
        report(state, "competitors", "started")
        run = lazily(
            "competitors", lambda: create_competitor_analysis(competitor_model, lookup=lookup)
        )
        feedback = feedback_for(state, "competitors")
        inputs = competitor_input(state["concept_id"], state["inputs"], feedback)
        result = await run(inputs, live(state, "competitors", config))
        competitors = {
            **result["output"].model_dump(mode="json", exclude_none=True),
            **competitors_overview(result),
        }
        deliver("competitors", competitors)
        report(state, "competitors", "done")
        return {
            "competitors": competitors,
            "competitor_places": {
                "businesses": result.get("businesses") or [],
                "search_radius_m": result.get("search_radius_m"),
            },
            "competitor_expert_answers": answered_types(
                inputs["business_types"], result.get("facts") or []
            ),
        }

    async def segments_node(state: ResearchState, config: RunnableConfig) -> dict[str, Any]:
        report(state, "segments", "started")
        graph = lazily("segments", lambda: build_segments_graph(lookup=lookup))
        feedback = feedback_for(state, "segments")
        result = await graph.ainvoke(
            segments_input(state, feedback), live(state, "segments", config)
        )
        output = segments.agent_output(result)
        deliver("segments", output)
        report(state, "segments", "done")
        return {"segments": output}

    async def gap_node(state: ResearchState, config: RunnableConfig) -> dict[str, Any]:
        report(state, "gap_analysis", "started")
        graph = lazily("gap", lambda: gap.build_gap_graph(gap_model))
        feedback = feedback_for(state, "gap_analysis")
        result = await graph.ainvoke(
            gap.gap_input(dict(state), feedback), live(state, "gap_analysis", config)
        )
        output = gap.agent_output(result)
        deliver("gaps", output)
        report(state, "gap_analysis", "done")
        return {"gaps": output}

    supervisor = default_supervisor()

    async def supervisor_node(state: ResearchState) -> dict[str, Any]:
        report(state, "supervisor", "started")
        update = await supervisor.review_node(dict(state))
        if "supervisor_review" in update:
            deliver("supervisor_review", update["supervisor_review"])
        report(state, "supervisor", "done")
        return update

    async def recommend_node(state: ResearchState) -> dict[str, Any]:
        return await supervisor.recommend_node(dict(state))

    def finish(state: ResearchState) -> dict[str, Any]:
        """The research result: the output fields only (no inputs or working keys)."""
        return {"output": {field: state.get(field) for field in OUTPUT_FIELDS}}

    builder = StateGraph(ResearchState)
    nodes = {
        "site_analysis": site_node,
        "market_research": market_node,
        "competitors": competitors_node,
        "segments": segments_node,
        "gap_analysis": gap_node,
    }
    wire_review_loop(
        builder,
        FLOW,
        nodes,
        supervisor=supervisor_node,
        decide=supervisor.decide_node(lookup),
        ask=supervisor.ask_node,
        recommend=recommend_node,
        done_node="finish",
    )
    builder.add_node("finish", finish)
    builder.add_edge("finish", END)
    return builder.compile(checkpointer=checkpointer)


# The state key each agent writes: when it is set, that agent has finished.
DONE_KEY = {
    "site_analysis": "site_analysis",
    "market_research": "market",
    "competitors": "competitors",
    "segments": "segments",
    "gap_analysis": "gaps",
    "supervisor": "supervisor_review",
}
