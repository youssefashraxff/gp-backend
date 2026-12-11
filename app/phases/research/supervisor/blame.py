"""Step 3 of the review: check the LLM's blame with code before anything reruns.

The LLM says which agent is wrong for each problem, pointing at fact IDs. This module:
    1. drops fact IDs that don't exist (the LLM can't point at made-up facts);
    2. requires the blamed agent to own one of the facts involved;
    3. applies the flow rule "suspect the later agent first": when one owner comes after the
       others in the flow, it had their facts and still disagreed. The LLM may blame another
       owner only with a reason based on the evidence;
    4. sends contradictions between parallel agents (neither comes after the other) to the
       expert when the LLM can't give an evidence reason for its pick (spec 6.6: escalate
       contradictions it can't settle).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from app.phases.research.flow import AgentSpec, upstream

from .issues import IndexedFact, Issue


@dataclass
class Finding:
    """One problem as the LLM reports it (before the checks here)."""

    blamed_agent: str
    issue: str
    facts_involved: list[str]
    evidence_reason: str = ""  # why the evidence points at this agent; "" = no reason given
    unsure: bool = False  # the LLM itself can't tell which agent is wrong


@dataclass
class Escalation:
    """A contradiction the Supervisor can't settle: the expert decides."""

    issue: str
    candidates: list[str]  # the agents that might be wrong
    facts_involved: list[str]


def latest_owner(agents: Sequence[AgentSpec], owners: set[str]) -> str | None:
    """The owner that comes after every other owner in the flow, or None (parallel)."""
    for o in owners:
        if (owners - {o}) <= upstream(agents, o):
            return o
    return None


def resolve(
    findings: Sequence[Finding],
    agents: Sequence[AgentSpec],
    index: dict[str, IndexedFact],
) -> tuple[list[Issue], list[Escalation]]:
    """takes the LLM's raw findings and decides, with code,
      what to do with each one: rerun an agent, ask the expert, or ignore it.
    (issues to fix by rerunning, contradictions to escalate)."""
    issues: list[Issue] = []
    escalations: list[Escalation] = []
    for f in findings:
        facts = [fid for fid in f.facts_involved if fid in index]
        if not facts:
            continue  # nothing real to point at: ignore the finding
        owners = {index[fid].agent for fid in facts}
        reason = f.evidence_reason.strip()

        if len(owners) == 1:
            (only,) = owners
            issues.append(_issue(f, only, facts, "the only agent whose facts are involved"))
            continue

        # latest_owner finds the owner that comes after all the others in the flow
        later = latest_owner(agents, owners)
        llm_pick_ok = f.blamed_agent in owners and not f.unsure
        if later is not None:
            if llm_pick_ok and f.blamed_agent != later and reason:
                issues.append(_issue(f, f.blamed_agent, facts, f"evidence: {reason}"))
            else:
                issues.append(
                    _issue(f, later, facts, "comes after the other agents and read their facts")
                )
        elif llm_pick_ok and reason:
            issues.append(_issue(f, f.blamed_agent, facts, f"evidence: {reason}"))
        else:
            escalations.append(Escalation(f.issue, sorted(owners), facts))
    return _merge(issues), escalations


def _issue(f: Finding, agent: str, facts: list[str], reason: str) -> Issue:
    return Issue(
        agent=agent, issue=f.issue, kind="contradiction", facts_involved=facts, reason=reason
    )


def _merge(issues: list[Issue]) -> list[Issue]:
    """Drop exact repeats (same agent, same text)."""
    seen: set[tuple[str, str]] = set()
    out = []
    for i in issues:
        if (i.agent, i.issue) not in seen:
            seen.add((i.agent, i.issue))
            out.append(i)
    return out
