"""The research flow as data: each agent says what it reads and what it writes.

Everything about the flow is worked out from this one list (`FLOW` in graph.py):
    - the graph's edges (whoever writes a key comes before whoever reads it);
    - who comes before whom (the Supervisor's blame rule and its prompt);
    - what reruns: every agent node goes through `skip_if_unchanged`, which does real work
      only when the agent has no saved answer, its inputs changed, or the Supervisor flagged
      it. So a rerun is "start again from the entry agents", and only the flagged agents and
      the agents after them actually work; the rest return at once.

When the graph changes, edit the list; the Supervisor and the wrapper don't change.
"""

from __future__ import annotations

import operator
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, NotRequired, TypedDict

from langchain_core.runnables import RunnableConfig

from app.shared.hashing import content_hash

# The concept input. Agents that read only this start the graph.
INPUT_KEY = "inputs"

# A graph node: (state, config) -> the state update.
Node = Callable[[Any, RunnableConfig], Awaitable[dict[str, Any]]]


@dataclass(frozen=True)
class AgentSpec:
    name: str  # the graph node's name and the `agent` in feedback items
    writes: str  # the output key the agent owns (saved, and reviewed by the Supervisor)
    reads: tuple[str, ...]  # the state keys it needs (INPUT_KEY and/or other agents' keys)
    # Working keys it also writes for later agents, not reviewed (e.g. `competitor_places`).
    also_writes: tuple[str, ...] = ()


# ----------------------------------------------------------------------------- the flow


def producers(agents: Sequence[AgentSpec]) -> dict[str, str]:
    """state key -> the agent that writes it."""
    return {k: a.name for a in agents for k in (a.writes, *a.also_writes)}


def by_name(agents: Sequence[AgentSpec]) -> dict[str, AgentSpec]:
    return {a.name: a for a in agents}


def validate_flow(agents: Sequence[AgentSpec]) -> None:
    """Fail early on a list that can't be a graph: duplicate names or keys, reading a key
    nobody writes, or a loop."""
    names = [a.name for a in agents]
    keys = [k for a in agents for k in (a.writes, *a.also_writes)]
    if len(set(names)) != len(names):
        raise ValueError(f"Two agents with the same name: {names}")
    if len(set(keys)) != len(keys):
        raise ValueError(f"Two agents write the same key: {keys}")
    known = set(keys) | {INPUT_KEY}
    for a in agents:
        unknown = [k for k in a.reads if k not in known]
        if unknown:
            raise ValueError(f"{a.name} reads {unknown}, which no agent writes")
    topological_order(agents)  # raises on a loop


def direct_inputs(agents: Sequence[AgentSpec], name: str) -> set[str]:
    """The agents whose output `name` reads directly."""
    writer = producers(agents)
    return {writer[k] for k in by_name(agents)[name].reads if k in writer}


def upstream(agents: Sequence[AgentSpec], name: str) -> set[str]:
    """Every agent that comes before `name`: it reads them, directly or through others."""
    seen: set[str] = set()
    todo = list(direct_inputs(agents, name))
    while todo:
        current = todo.pop()
        if current not in seen:
            seen.add(current)
            todo.extend(direct_inputs(agents, current))
    return seen


def dependents(agents: Sequence[AgentSpec], name: str) -> set[str]:
    """Every agent that comes after `name` (reads its output, directly or through others)."""
    return {a.name for a in agents if name in upstream(agents, a.name)}


def waits_for(agents: Sequence[AgentSpec], name: str) -> list[str]:
    """The agents `name` waits for in the graph: its direct inputs, minus the ones another
    input already comes after (Gap reads Competitors, but waiting for Segments is enough)."""
    direct = direct_inputs(agents, name)
    covered = {u for d in direct for u in upstream(agents, d)}
    return sorted(direct - covered)


def rerun_set(agents: Sequence[AgentSpec], flagged: Sequence[str]) -> list[str]:
    """The flagged agents and everything after them, in run order. For tests and messages:
    the wrapper reaches the same set by itself from the input hashes."""
    names = set(flagged)
    for f in flagged:
        names |= dependents(agents, f)
    return [n for n in topological_order(agents) if n in names]


def entry_agents(agents: Sequence[AgentSpec]) -> list[str]:
    """Agents that read only the concept input: the graph starts from them."""
    writer = producers(agents)
    return [a.name for a in agents if not any(k in writer for k in a.reads)]


def last_agents(agents: Sequence[AgentSpec]) -> list[str]:
    """Agents nobody reads: the Supervisor runs after all of them."""
    read = {k for a in agents for k in a.reads}
    return [a.name for a in agents if not ({a.writes, *a.also_writes} & read)]


def topological_order(agents: Sequence[AgentSpec]) -> list[str]:
    order: list[str] = []
    done: set[str] = set()
    remaining = [a.name for a in agents]
    while remaining:
        ready = [n for n in remaining if direct_inputs(agents, n) <= done]
        if not ready:
            raise ValueError(f"The flow has a loop among: {remaining}")
        for n in ready:
            order.append(n)
            done.add(n)
            remaining.remove(n)
    return order


# ----------------------------------------------------------------------------- the state


def merge_dicts(left: dict[str, Any] | None, right: dict[str, Any] | None) -> dict[str, Any]:
    return {**(left or {}), **(right or {})}


class LoopState(TypedDict):
    """The state keys of the review loop. A phase's state type inherits these."""

    # agent name -> hash of what it read the last time it did real work
    input_hashes: NotRequired[Annotated[dict[str, str], merge_dicts]]
    # {round, agent, issue, kind, facts_involved, reason}: grows over rounds (list reducer)
    supervisor_feedback: NotRequired[Annotated[list[dict[str, Any]], operator.add]]
    flagged: NotRequired[list[str]]  # agents the Supervisor wants rerun this round
    rerun_round: NotRequired[int]  # 0 on the first pass, then 1, 2
    pending_escalations: NotRequired[list[dict[str, Any]]]  # for the Supervisor's question
    supervisor_to_ask: NotRequired[list[dict[str, Any]]]  # queued for the expert
    supervisor_answers: NotRequired[list[dict[str, Any]]]  # answers reused from earlier
    supervisor_review: NotRequired[dict[str, Any]]
    recommended_business_types: NotRequired[list[dict[str, Any]]]


# ----------------------------------------------------------------------------- the wrapper


def inputs_hash(state: Any, spec: AgentSpec) -> str:
    """Fingerprint of only what this agent reads. The feedback is not part of it on purpose:
    the `flagged` list is what makes a flagged agent run again."""
    return content_hash({k: state.get(k) for k in spec.reads})


def feedback_for(state: Any, name: str) -> list[dict[str, Any]]:
    """This agent's feedback from the current round only (old rounds were already handled).
    An agent calls this to read what the Supervisor asked it to fix ([] on a first run)."""
    current = state.get("rerun_round", 0)
    return [
        f
        for f in state.get("supervisor_feedback", [])
        if f.get("agent") == name and f.get("round") == current
    ]


def skip_if_unchanged(spec: AgentSpec, node: Node) -> Node:
    """Wrap an agent's graph node. It runs the node only when the agent has no saved answer
    yet, its inputs changed, or the Supervisor flagged it; otherwise it returns nothing, so
    the saved answer stays in the state (no LLM or API calls)."""

    async def wrapped(state: Any, config: RunnableConfig) -> dict[str, Any]:
        new_hash = inputs_hash(state, spec)
        old_hash = state.get("input_hashes", {}).get(spec.name)
        flagged = spec.name in state.get("flagged", [])
        if state.get(spec.writes) is not None and new_hash == old_hash and not flagged:
            return {}
        update = await node(state, config)
        return {**update, "input_hashes": {spec.name: new_hash}}

    return wrapped
