"""The contract every phase module follows.

Rule: other code may import ONLY a phase's `interface.py`. Nothing reaches
into another phase's agents, graphs or helpers.

Each interface.py exposes:
  NAME   -- the phase name
  READS  -- declared field dependencies, e.g. "research.segments"
            (checked against the reads recorded at run time)
  run()    -- runs the phase's LangGraph and returns its output fields, or WaitingForExpert
              when an agent paused to ask the expert (spec 5.4)
  resume() -- continues a paused phase with the expert's answers; returns the same as run()
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

PhaseOutput = dict[str, Any]
# A function the phase calls to report progress, e.g. to Temporal: (agent, step, percent).
# The agent is the progress_agent name (spec 5.8, e.g. "market_research"), the step what it is
# doing (e.g. "started", "done"), the percent the phase's progress (0-100). Agents run in
# parallel, so calls from different agents interleave, and a resumed node reports again.
ProgressCallback = Callable[[str, str, int], None]


@dataclass(frozen=True)
class WaitingForExpert:
    """The phase paused: these questions wait for the expert.

    Each item is {"field": <the agent's key, e.g. "zoning">, "escalation": <escalation row>}.
    The graph is kept in the checkpointer; call resume() with one answer per escalation id."""

    escalations: list[dict[str, Any]]

# either the finished output or "waiting for the expert"
PhaseOutcome = PhaseOutput | WaitingForExpert


class PhaseInterface(Protocol):
    NAME: str
    READS: tuple[str, ...]

    async def run(
        self, concept_id: str, inputs: dict[str, Any], on_progress: ProgressCallback | None = None
    ) -> PhaseOutcome: ...

    async def resume(
        self,
        concept_id: str,
        answers: dict[str, str],
        on_progress: ProgressCallback | None = None,
    ) -> PhaseOutcome: ...
