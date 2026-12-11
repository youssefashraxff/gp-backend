"""Adds the agents and the Supervisor's review loop to a graph, from the flow list.

    START ─► entry agents ─► ... (an edge from whoever writes a key to whoever reads it)
          ─► last agents ─► supervisor ─┬─ done     ─► supervisor_recommend ─► `done_node`
                                        ├─ rerun    ─► restart ─► the entry agents again
                                        └─ escalate ─► supervisor_decide ─► supervisor_ask
                                                       ─┬─ rerun ─► restart
                                                        └─ done  ─► supervisor_recommend

A rerun starts again from the entry agents. Every agent goes through `skip_if_unchanged`,
so only the flagged agents and the agents after them do real work. Starting from the top
keeps every join (an agent waiting for several others) working as in the first pass.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from langgraph.graph import START

from .flow import (
    AgentSpec,
    Node,
    entry_agents,
    last_agents,
    skip_if_unchanged,
    validate_flow,
    waits_for,
)
from .supervisor.supervisor import route_after_expert, route_after_review


def wire_review_loop(
    builder: Any,
    agents: Sequence[AgentSpec],
    nodes: Mapping[str, Node],
    *,
    supervisor: Any,
    decide: Any,
    ask: Any,
    recommend: Any,
    done_node: str,
) -> None:
    """Add every agent node (wrapped), the edges, the Supervisor and its loop to `builder`
    (a StateGraph). `nodes`: agent name -> its node function. The caller adds `done_node`."""
    validate_flow(agents)
    missing = [a.name for a in agents if a.name not in nodes]
    if missing:
        raise ValueError(f"No node for: {missing}")

    for a in agents:
        builder.add_node(a.name, skip_if_unchanged(a, nodes[a.name]))
    builder.add_node("supervisor", supervisor)
    builder.add_node("supervisor_decide", decide)
    builder.add_node("supervisor_ask", ask)
    builder.add_node("supervisor_recommend", recommend)
    builder.add_node("restart", _restart)

    for name in entry_agents(agents):
        builder.add_edge(START, name)
        builder.add_edge("restart", name)
    for a in agents:
        before = waits_for(agents, a.name)
        if before:  # a list means: wait for ALL of them (a join)
            builder.add_edge(before if len(before) > 1 else before[0], a.name)
    last = last_agents(agents)
    builder.add_edge(last if len(last) > 1 else last[0], "supervisor")

    builder.add_conditional_edges(
        "supervisor",
        route_after_review,
        {"finish": "supervisor_recommend", "rerun": "restart", "escalate": "supervisor_decide"},
    )
    builder.add_edge("supervisor_decide", "supervisor_ask")
    builder.add_conditional_edges(
        "supervisor_ask",
        route_after_expert,
        {"finish": "supervisor_recommend", "rerun": "restart"},
    )
    builder.add_edge("supervisor_recommend", done_node)


def _restart(state: Any) -> dict[str, Any]:
    """No work: only fans a rerun out to every entry agent."""
    return {}
