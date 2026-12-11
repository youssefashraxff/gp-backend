"""Step 1 of the review: code checks, no LLM. Each check has one possible owner for the
problem, so it blames that agent directly.

A check is any function `check(state, agents, index) -> list[Issue]`; 

state: all the agents' outputs;
agents: the flow list (who reads what);
index: every fact with its ID

It returns a list of problems, and each problem is already blamed on one agent. 
There are 3 checks, and the Supervisor runs them all one after the other.

the Supervisor gets a list of them, so a check can be added or removed without touching the rest.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any

from app.phases.research.flow import INPUT_KEY, AgentSpec, by_name, upstream
from app.shared.evidence import missing_evidence

from .issues import IndexedFact, Issue

Check = Callable[[dict[str, Any], Sequence[AgentSpec], dict[str, IndexedFact]], list[Issue]]


def evidence_check(
    state: dict[str, Any], agents: Sequence[AgentSpec], index: dict[str, IndexedFact]
) -> list[Issue]:
    """Does every fact have a source??
    A fact without usable evidence: the agent that wrote it must fix it (FR-5)."""
    bad: dict[str, list[str]] = {}
    for fact_id, item in index.items():
        if missing_evidence(item.fact) is not None:
            bad.setdefault(item.agent, []).append(fact_id)
    return [
        Issue(
            agent=agent,
            kind="missing_evidence",
            issue=f"{len(ids)} fact(s) have no usable evidence (no source, or no fact type). "
            "Give each one a source, or escalate it instead of stating it.",
            facts_involved=ids,
            reason="the fact is in this agent's own output",
        )
        for agent, ids in bad.items()
    ]


def coverage_check(owner: str = "competitors") -> Check:
    """Every business type the user asked for must appear in `owner`'s output (the agent
    that searches by business type). Missing one: that agent must fix it."""

    def check(
        state: dict[str, Any], agents: Sequence[AgentSpec], index: dict[str, IndexedFact]
    ) -> list[Issue]:
        spec = by_name(agents).get(owner)
        if spec is None:
            return []
        requested = [str(t) for t in (state.get(INPUT_KEY, {}).get("business_types") or [])]
        text = json.dumps(state.get(spec.writes), ensure_ascii=False, default=str).lower()
        missing = [t for t in requested if t.strip().lower() not in text]
        if not missing:
            return []
        return [
            Issue(
                agent=owner,
                kind="not_covered",
                issue=f"Requested business type(s) not covered: {', '.join(missing)}. "
                "Cover each one, or escalate if none exist nearby.",
                reason=f"{owner} is the agent that searches by business type",
            )
        ]

    return check


def default_citations(fact: dict[str, Any]) -> list[str]:
    """Where a fact lists the facts it was built from. The real field is decided with the Gap
    agent's design; until then a fact may carry `cites: [fact IDs or labels]`."""
    cites = fact.get("cites")
    return [str(c) for c in cites] if isinstance(cites, list) else []


def citation_check(citations: Callable[[dict[str, Any]], list[str]] = default_citations) -> Check:
    """A fact that cites something the agent never read: the citing agent made it up."""

    def check(
        state: dict[str, Any], agents: Sequence[AgentSpec], index: dict[str, IndexedFact]
    ) -> list[Issue]:
        issues: list[Issue] = []
        for agent in agents:
            readable = upstream(agents, agent.name)
            known = {
                ref
                for item in index.values()
                if item.agent in readable
                for ref in (item.fact_id, item.label)
            }
            bad = [
                fact_id
                for fact_id, item in index.items()
                if item.agent == agent.name and any(c not in known for c in citations(item.fact))
            ]
            if bad:
                issues.append(
                    Issue(
                        agent=agent.name,
                        kind="unknown_citation",
                        issue="Some facts cite facts that are not in anything this agent "
                        "reads. Cite only facts from your inputs.",
                        facts_involved=bad,
                        reason="only the citing agent chose what to cite",
                    )
                )
        return issues

    return check


DEFAULT_CHECKS: list[Check] = [evidence_check, coverage_check(), citation_check()]
