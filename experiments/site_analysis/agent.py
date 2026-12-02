"""Pattern "agent": the model chooses which tools to call, in plain Python (no LangGraph).

The loop: ask the model -> if it asks for tools, run them and send back the results -> repeat
until it writes an answer. Code still computes every fact and fills in the coordinates, so the
model chooses *what* to look up, never the numbers.
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any

from app.shared.tools import ToolRun, elevation, osm_around
from experiments.shared.runner import RunConfig, load_prompt
from experiments.site_analysis.agent_llm import model_turn, tool_turns, user_turn
from experiments.site_analysis.checks import check_summary
from experiments.site_analysis.facts import (
    CAIRO,
    Escalation,
    Fact,
    always_ask,
    ask,
    grid_points,
    road_facts,
    sun_facts,
    terrain_facts,
)
from experiments.site_analysis.travel import travel_facts

MAX_TURNS = 7  # stop rule: 4 tools one at a time, then the answer, with some room
# The model reads these descriptions to decide what to call.
TOOLS = {
    "get_map_data": "Roads, nearest major road, surrounding land use and points of interest "
    "around the site pin, from OpenStreetMap.",
    "get_terrain": "Ground height and slope around the site pin, from an elevation service.",
    "get_sun": "Sunrise, sunset and midday sun height at the site on 21 June and 21 December.",
    "get_travel_times": "Predicted driving time and distance from the site pin to major "
    "nearby areas, at busy and quiet times.",
}
# Asked to the expert, in plain words, when the model skips a tool.
IF_SKIPPED = {
    "get_map_data": "Which roads and land uses surround the site?",
    "get_terrain": "Is the plot flat or sloped?",
    "get_sun": "How is the plot oriented to the sun?",
    "get_travel_times": "What are the predicted drive times to nearby areas?",
}


async def run_tool(
    name: str, site: dict[str, Any], tools: ToolRun
) -> tuple[list[Fact], list[Escalation]]:
    lat, lng = site["lat"], site["lng"]
    if name == "get_map_data":
        res = await tools.call(osm_around, lat=lat, lng=lng)
        if res.status == "error" and "no OSM cache" in res.error:
            raise RuntimeError(res.error)  # a setup mistake, not a result worth saving
        return road_facts(res)
    if name == "get_terrain":
        return terrain_facts(await tools.call(elevation, points=grid_points(lat, lng)))
    if name == "get_travel_times":
        return await travel_facts(lat, lng, tools)
    return sun_facts(lat, lng, datetime.now(CAIRO).year), []


async def agent_loop(site: dict[str, Any], config: RunConfig) -> dict[str, Any]:
    system = load_prompt("site_analysis", config.prompt_version)
    facts: list[Fact] = []
    escalations: list[Escalation] = always_ask()  # a rule, not the model's choice
    unknown = "\n".join(f"- {e['question']} ({e['reason']})" for e in escalations)
    first = f"Site: {site['name']}\n\nUnknown, to be asked to the expert:\n{unknown}"
    history = [user_turn(config.model, first)]

    tools = ToolRun()
    called: list[str] = []  # every request the model made, in order
    cost, seconds = 0.0, 0.0
    for _ in range(MAX_TURNS):
        turn = await model_turn(config.model, system, history, TOOLS)
        cost, seconds = cost + turn.cost_usd, seconds + turn.seconds
        history.append(turn.message)
        if not turn.calls:
            break

        results = []
        for call in turn.calls:
            if call.name not in TOOLS:
                out: dict[str, Any] = {"error": f"there is no tool called {call.name}"}
            elif call.name in called:
                out = {"error": "already called: use the facts you received"}
            else:
                found, questions = await run_tool(call.name, site, tools)
                # F numbers follow the order of the facts list, which the checks rely on.
                new = {f"F{len(facts) + i}": f["claim"] for i, f in enumerate(found, 1)}
                facts += found
                escalations += questions
                out = {"facts": new, "unknown": [q["question"] for q in questions]}
            called.append(call.name)
            results.append((call, out))
        history += tool_turns(config.model, results)
    else:
        raise RuntimeError(f"no answer after {MAX_TURNS} turns; tools asked for: {called}")

    # What the model did not look up is still unknown, so the expert is asked.
    skipped = [name for name in TOOLS if name not in called]
    escalations += [
        ask(
            IF_SKIPPED[name],
            f"The agent did not call {name}.",
            ["I know this", "A site visit is needed"],
        )
        for name in skipped
    ]
    for entry in tools.log:
        if entry["tool"] == "elevation":
            entry["query"] = {"points": len(entry["query"]["points"])}
    return {
        "facts": facts,
        "escalations": escalations,
        "summary": turn.text,
        "cost_usd": round(cost, 6),
        "model_seconds": round(seconds, 1),
        "checks": check_summary(turn.text, facts),
        "tool_log": tools.log,
        "tools_chosen": called,
        "tools_skipped": skipped,
    }


def run_agent(site: dict[str, Any], config: RunConfig) -> dict[str, Any]:
    if config.model == "none":
        raise ValueError("the agent pattern needs a model: it is the model that picks tools")
    return asyncio.run(agent_loop(site, config))
