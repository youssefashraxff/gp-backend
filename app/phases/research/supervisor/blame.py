"""Step 3 of the review: check the LLM's blame with code before anything reruns.

The LLM says which agent is wrong for each problem, pointing at item IDs and saying what kind
of problem it is. This module:
    1. drops item IDs that don't exist (the LLM can't point at made-up items);
    2. requires the blamed agent to own one of the items involved;
    3. applies the flow rules, by kind of problem:
       - `built_on_wrong_fact`: a later agent used an earlier agent's wrong fact. Blame the
         EARLIEST owner (the cause): rerunning it reruns every agent after it anyway, so the
         later items are rebuilt on the fixed fact (EDGE: repair the upstream node, not the
         symptom).
       - `contradiction`: two items disagree. When one owner comes after the others, it read
         their facts and still disagreed, so blame the LATER one, unless the LLM gives an
         evidence reason for its pick.
       - `unsupported` / `other`: the owner of the claim the LLM names.
    4. sends problems between parallel agents (neither comes after the other) to the expert
       when the LLM can't give an evidence reason for its pick (spec 6.6: escalate
       contradictions it can't settle).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from app.phases.research.flow import AgentSpec, upstream

from .issues import IndexedItem, Issue

FindingKind = Literal["contradiction", "built_on_wrong_fact", "unsupported", "other"]


@dataclass
class Finding:
    """One problem as the LLM reports it (before the checks here)."""

    blamed_agent: str
    issue: str
    facts_involved: list[str]
    kind: FindingKind = "contradiction"
    evidence_reason: str = ""  # why the evidence points at this agent; "" = no reason given
    unsure: bool = False  # the LLM itself can't tell which agent is wrong


@dataclass
class Escalation:
    """A problem the Supervisor can't settle by rerunning: the expert decides.

    `which_agent`: the expert picks which agent is wrong (or "both are right").
    `confirm_answer`: the item comes from the expert's own earlier answer, which a rerun
    would only reuse: the expert keeps it or gives a corrected one."""

    issue: str
    candidates: list[str]  # the agents that might be wrong
    facts_involved: list[str]
    kind: Literal["which_agent", "confirm_answer"] = "which_agent"
    field: str = ""  # confirm_answer: the field of the earlier question (its new answer is reused)
    current: str = ""  # confirm_answer: the expert's earlier answer


def latest_owner(agents: Sequence[AgentSpec], owners: set[str]) -> str | None:
    """The owner that comes after every other owner in the flow, or None (parallel)."""
    for o in owners:
        if (owners - {o}) <= upstream(agents, o):
            return o
    return None


def earliest_owner(agents: Sequence[AgentSpec], owners: set[str]) -> str | None:
    """The owner every other owner comes after, or None (parallel)."""
    for o in owners:
        if all(o in upstream(agents, other) for other in owners - {o}):
            return o
    return None


def resolve(
    findings: Sequence[Finding],
    agents: Sequence[AgentSpec],
    index: dict[str, IndexedItem],
) -> tuple[list[Issue], list[Escalation]]:
    """The LLM's raw findings -> (issues to fix by rerunning, problems for the expert)."""
    issues: list[Issue] = []
    escalations: list[Escalation] = []
    for f in findings:
        facts = [fid for fid in f.facts_involved if fid in index]
        if not facts:
            continue  # nothing real to point at: ignore the finding
        owners = {index[fid].agent for fid in facts}
        reason = f.evidence_reason.strip()
        llm_pick_ok = f.blamed_agent in owners and not f.unsure

        if len(owners) == 1:
            (only,) = owners
            issues.append(_issue(f, only, facts, "the only agent whose items are involved"))
            continue

        if f.kind == "built_on_wrong_fact":
            first = earliest_owner(agents, owners)
            if first is not None:
                issues.append(
                    _issue(f, first, facts, "its fact is the cause; the agents after it rerun")
                )
                continue
        elif f.kind == "contradiction":
            later = latest_owner(agents, owners)
            if later is not None:
                if llm_pick_ok and f.blamed_agent != later and reason:
                    issues.append(_issue(f, f.blamed_agent, facts, f"evidence: {reason}"))
                else:
                    issues.append(
                        _issue(f, later, facts, "comes after the other agents and read their facts")
                    )
                continue
        elif llm_pick_ok:  # unsupported / other: the owner of the claim
            issues.append(_issue(f, f.blamed_agent, facts, "owns the claim"))
            continue

        # parallel owners (or no rule applies): the LLM's pick only with an evidence reason
        if llm_pick_ok and reason:
            issues.append(_issue(f, f.blamed_agent, facts, f"evidence: {reason}"))
        else:
            escalations.append(Escalation(f.issue, sorted(owners), facts))
    return merge_issues(issues), escalations


def _issue(f: Finding, agent: str, facts: list[str], reason: str) -> Issue:
    return Issue(agent=agent, issue=f.issue, kind=f.kind, facts_involved=facts, reason=reason)


def merge_issues(issues: list[Issue]) -> list[Issue]:
    """Drop exact repeats (same agent, same text)."""
    seen: set[tuple[str, str]] = set()
    out = []
    for i in issues:
        if (i.agent, i.issue) not in seen:
            seen.add((i.agent, i.issue))
            out.append(i)
    return out
