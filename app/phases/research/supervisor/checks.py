"""Step 1 of the review: code checks, no LLM. Each check has one possible owner for the
problem, so it blames that agent directly.

A check is any function `check(state, agents, index) -> list[Issue]`:
    state: all the agents' outputs; agents: the flow list (who reads what); index: every item
    with its ID.
The Supervisor gets a list of them, so a check can be added or removed without touching the
rest. There are four:

    evidence_check  every fact, value and claim has usable evidence (FR-5)
    coverage_check  every business type the user asked for has competitors (or the expert's
                    answer about it)
    answer_check    every requested type that is covered gets an answer from Gap (an
                    opportunity or a not-suitable verdict)
    citation_check  every fact a claim cites comes from something its agent read
"""

from __future__ import annotations

import unicodedata
from collections.abc import Callable, Sequence
from typing import Any

from app.phases.research.flow import INPUT_KEY, AgentSpec, by_name
from app.shared.evidence import Item, missing_evidence

from .issues import IndexedItem, Issue

Check = Callable[[dict[str, Any], Sequence[AgentSpec], dict[str, IndexedItem]], list[Issue]]


def evidence_check(
    state: dict[str, Any], agents: Sequence[AgentSpec], index: dict[str, IndexedItem]
) -> list[Issue]:
    """An item without usable evidence: the agent that wrote it must fix it (FR-5)."""
    bad: dict[str, list[str]] = {}
    for fact_id, item in index.items():
        as_item = Item(item.path, item.label, item.kind, item.node, item.cite_facts)
        if missing_evidence(as_item) is not None:
            bad.setdefault(item.agent, []).append(fact_id)
    return [
        Issue(
            agent=agent,
            kind="missing_evidence",
            issue=f"{len(ids)} item(s) have no usable evidence (no source, no fact type, or a "
            "claim that cites nothing). Give each one a source, or ask the expert instead of "
            "stating it.",
            facts_involved=ids,
            reason="the item is in this agent's own output",
        )
        for agent, ids in bad.items()
    ]


def type_key(business_type: Any) -> str:
    """Compare business types without case, accents, extra spaces or a plural "s":
    "Café " == "cafe" and "Cafes" == "cafe". Synonyms ("gym" / "fitness center") still
    differ: Competitors groups places under the names the user typed."""
    text = unicodedata.normalize("NFKD", str(business_type))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(_singular(word) for word in text.casefold().split())


def _singular(word: str) -> str:
    """A plain plural "s" off (cafes -> cafe, courts -> court); "ss" stays (fitness)."""
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def requested_types(state: dict[str, Any]) -> list[str]:
    return [
        str(t) for t in (state.get(INPUT_KEY, {}).get("business_types") or []) if str(t).strip()
    ]


def covered_types(output: Any) -> set[str]:
    """The business types in a CompetitorsOutput that have at least one competitor."""
    groups = output.get("by_business_type") if isinstance(output, dict) else None
    return {
        type_key(g.get("business_type"))
        for g in groups or []
        if isinstance(g, dict) and g.get("competitors")
    }


def answered_types(state: dict[str, Any], key: str) -> set[str]:
    """The business types the expert already answered for ("there are none nearby"): asking
    the same agent again would get the same answer, so they count as covered."""
    items = state.get(key)
    if not isinstance(items, list):
        return set()
    return {type_key(i.get("business_type")) for i in items if isinstance(i, dict)}


def uncovered(state: dict[str, Any], agents: Sequence[AgentSpec], owner: str, key: str) -> list:
    spec = by_name(agents).get(owner)
    if spec is None:
        return []
    done = covered_types(state.get(spec.writes)) | answered_types(state, key)
    return [t for t in requested_types(state) if type_key(t) not in done]


def coverage_check(
    owner: str = "competitors", answers_key: str = "competitor_expert_answers"
) -> Check:
    """Every requested business type must have at least one competitor in `owner`'s output,
    or an expert answer about it in `answers_key`. The types are compared as values, not
    searched for as text, so a competitor named "Gym Juice Cafe" does not cover "gym"."""

    def check(
        state: dict[str, Any], agents: Sequence[AgentSpec], index: dict[str, IndexedItem]
    ) -> list[Issue]:
        missing = uncovered(state, agents, owner, answers_key)
        if not missing:
            return []
        return [
            Issue(
                agent=owner,
                kind="not_covered",
                issue=f"Requested business type(s) not covered: {', '.join(missing)}. "
                "Find competitors for each one, or ask the expert if none exist nearby.",
                reason=f"{owner} is the agent that searches by business type",
            )
        ]

    return check


def answer_check(
    owner: str = "gap_analysis",
    after: str = "competitors",
    answers_key: str = "competitor_expert_answers",
) -> Check:
    """Every requested business type must get an answer from `owner`: an opportunity or a
    not-suitable verdict (spec 6.3). A type that `after` did not cover is left out: the earlier
    agent is fixed first, and `owner` reruns after it anyway (fix the cause, not the symptom)."""

    def check(
        state: dict[str, Any], agents: Sequence[AgentSpec], index: dict[str, IndexedItem]
    ) -> list[Issue]:
        spec = by_name(agents).get(owner)
        if spec is None:
            return []
        output = state.get(spec.writes) or {}
        answered = {
            type_key(entry.get("business_type"))
            for key in ("opportunities", "not_suitable")
            for entry in output.get(key) or []
            if isinstance(entry, dict)
        }
        waiting = {type_key(t) for t in uncovered(state, agents, after, answers_key)}
        missing = [
            t
            for t in requested_types(state)
            if type_key(t) not in answered and type_key(t) not in waiting
        ]
        if not missing:
            return []
        return [
            Issue(
                agent=owner,
                kind="not_covered",
                issue=f"No opportunity and no not-suitable verdict for: {', '.join(missing)}. "
                "Give each one an opportunity or a verdict, each with the evidence it rests on.",
                reason=f"{owner} must answer every requested business type (spec 6.3)",
            )
        ]

    return check


def citation_check(
    state: dict[str, Any], agents: Sequence[AgentSpec], index: dict[str, IndexedItem]
) -> list[Issue]:
    """A claim that cites a fact whose source is in nothing its agent read: only the citing
    agent chose what to cite, so it made the citation up."""
    bad: dict[str, list[str]] = {}
    for fact_id, item in index.items():
        if item.untraced:
            bad.setdefault(item.agent, []).append(fact_id)
    return [
        Issue(
            agent=agent,
            kind="unknown_citation",
            issue="Some claims cite facts whose source is not in anything this agent reads. "
            "Cite only facts from your inputs.",
            facts_involved=ids,
            reason="only the citing agent chose what to cite",
        )
        for agent, ids in bad.items()
    ]


DEFAULT_CHECKS: list[Check] = [evidence_check, coverage_check(), answer_check(), citation_check]
