"""What the Supervisor works with: fact IDs that say who owns each fact, and the Issue it
raises about an agent."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from app.phases.research.flow import AgentSpec
from app.shared.evidence import iter_facts

#The types of problems the Supervisor can raise. The LLM can use these to classify issues,
#and the code can use them to decide what to do (e.g. "missing_evidence" means the agent should be rerun, "not_covered" means the expert should be asked).
IssueKind = Literal["missing_evidence", "not_covered", "unknown_citation", "contradiction", "other"]


@dataclass(frozen=True)
class IndexedFact:
    fact_id: str  # e.g. "competitors.f3": the owner's key, then the fact's number
    agent: str  # the agent that wrote it
    path: str  # where it sits in the agent's output, e.g. "facts[3]"
    label: str  # a human-readable label for the fact
    fact: dict[str, Any]


@dataclass
class Issue:
    agent: str  # the agent that must fix it (the one blamed)
    issue: str  # what is wrong, in one or two sentences
    kind: IssueKind = "other"
    facts_involved: list[str] = field(default_factory=list)  # fact IDs
    reason: str = ""  # why this agent is blamed (the blame rule or the evidence)

    def to_feedback(self, round_: int) -> dict[str, Any]:
        """The item saved in `supervisor_feedback` (spec 5.9: {agent, issue, facts_involved})."""
        return {"round": round_, **asdict(self)}


def index_facts(state: dict[str, Any], agents: Sequence[AgentSpec]) -> dict[str, IndexedFact]:
    """fact ID -> fact, for every fact of every agent. The IDs are stable for the same output,
    so the LLM can point at facts and code can check what it pointed at."""
    index: dict[str, IndexedFact] = {}
    for a in agents:
        for n, (path, label, fact) in enumerate(iter_facts(state.get(a.writes))):
            fact_id = f"{a.writes}.f{n}"
            index[fact_id] = IndexedFact(fact_id, a.name, path, label, fact)
    return index
    