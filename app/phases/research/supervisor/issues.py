"""What the Supervisor works with: every item of every agent with an ID that says who owns it,
which earlier items a claim cites, and the Issue it raises about an agent."""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from app.phases.research.feedback import FeedbackItem, FeedbackKind
from app.phases.research.flow import AgentSpec, upstream
from app.shared.evidence import ItemKind, iter_items, source_of

# A claim's cited fact counts as traced when an earlier item has the same source; at most this
# many matches are kept per cited fact (see _best_matches).
MAX_MATCHES = 3


@dataclass
class IndexedItem:
    fact_id: str  # e.g. "competitors.f3": the owner's output key, then the item's number
    agent: str  # the agent that wrote it
    path: str  # where it sits in the agent's output, e.g. "facts[3]"
    label: str  # a human-readable label
    kind: ItemKind  # fact, sourced or claim
    node: dict[str, Any]
    cite_facts: list[dict[str, Any]] = field(default_factory=list)  # a claim's evidence Facts
    cites: list[str] = field(default_factory=list)  # the earlier items they were traced to
    untraced: list[str] = field(default_factory=list)  # cited sources not in the agent's inputs

    @property
    def fact(self) -> dict[str, Any]:
        return self.node


# Older name, kept for the reviewer and the tests.
IndexedFact = IndexedItem


@dataclass
class Issue:
    agent: str  # the agent that must fix it (the one blamed)
    issue: str  # what is wrong, in one or two sentences
    kind: FeedbackKind = "other"
    facts_involved: list[str] = field(default_factory=list)  # item IDs
    reason: str = ""  # why this agent is blamed (the blame rule or the evidence)

    def to_feedback(self, round_: int, index: dict[str, IndexedItem] | None = None) -> FeedbackItem:
        """The item saved in `supervisor_feedback` (feedback.FeedbackItem). `facts` names each
        item by label and path: the IDs are the Supervisor's own numbering."""
        facts = [
            {"id": fid, "label": index[fid].label, "path": index[fid].path}
            for fid in self.facts_involved
            if index and fid in index
        ]
        return {"round": round_, **asdict(self), "facts": facts}  # type: ignore[typeddict-item]

    def key(self, index: dict[str, IndexedItem] | None = None) -> str:
        """The same problem in two rounds has the same key: the agent, the kind and the labels
        of its items (labels stay the same across reruns; item numbers may not)."""
        labels = sorted(index[f].label for f in self.facts_involved if index and f in index)
        return f"{self.agent}|{self.kind}|{'; '.join(labels) or self.issue}"


# It walks through every agent's output and gives each reviewable thing an ID
def index_facts(state: dict[str, Any], agents: Sequence[AgentSpec]) -> dict[str, IndexedItem]:
    """item ID -> item, for every item of every agent. The IDs are stable for the same output,
    so the LLM can point at items and code can check what it pointed at. Placeholders ("not
    available") are not items. Each claim's cited Facts are traced to the earlier agents'
    items with the same source."""
    index: dict[str, IndexedItem] = {}
    for a in agents:
        for n, item in enumerate(iter_items(state.get(a.writes))):
            fact_id = f"{a.writes}.f{n}"
            index[fact_id] = IndexedItem(
                fact_id, a.name, item.path, item.label, item.kind, item.node, item.cites
            )
    for a in agents:
        _trace(state, agents, a, index)
    return index


def _trace(
    state: dict[str, Any], agents: Sequence[AgentSpec], spec: AgentSpec, index: dict
) -> None:
    earlier = upstream(agents, spec.name)
    by_source: dict[str, list[str]] = {}
    for fid, other in index.items():
        if other.agent in earlier:
            src = source_of(other.node)
            if src:
                by_source.setdefault(src, []).append(fid)
    read_text: set[str] | None = None
    for item in index.values():
        if item.agent != spec.name or not item.cite_facts:
            continue
        for cited in item.cite_facts:
            src = source_of(cited)
            matches = _best_matches(cited, by_source.get(src, []), index)
            if matches:
                item.cites.extend(m for m in matches if m not in item.cites)
                continue
            if _computed(cited):
                continue  # made by code from the inputs (counts, the nearest place)
            if read_text is None:
                read_text = set(_strings([state.get(k) for k in spec.reads]))
            if not _found(src, read_text):
                item.untraced.append(src or "(no source)")


def _best_matches(cited: dict[str, Any], same_source: list[str], index: dict) -> list[str]:
    """The earlier items a cited fact came from: the ones with the same label when there are
    any (a copied fact keeps its label); otherwise the first item of each agent with that
    source (a shared URL, e.g. a place's Google Maps page, backs several values)."""
    label = str(cited.get("label", ""))
    exact = [fid for fid in same_source if index[fid].label == label]
    if exact:
        return exact[:MAX_MATCHES]
    per_agent: dict[str, str] = {}
    for fid in same_source:
        per_agent.setdefault(index[fid].agent, fid)
    return list(per_agent.values())[:MAX_MATCHES]


def _computed(fact: dict[str, Any]) -> bool:
    ev = fact.get("evidence") or {}
    src = ev.get("source") or {}
    return ev.get("fact_type") == "computable" and src.get("kind") == "function"


def _strings(node: Any) -> Iterator[str]:
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for value in node.values():
            yield from _strings(value)
    elif isinstance(node, list):
        for value in node:
            yield from _strings(value)


# Gap cites a low-star review as "Google Places API (New): Place Details, place_id <id>": the id
# is everything after "place_id " (taken to the end, so an id with a space still matches).
# An escalation id: <concept_id>:research:<agent>:<field> (hitl.escalation.Escalator).
_ESCALATION_ID = re.compile(r"([^\s:()\[\]'\"]+:research:([a-z_]+):([^\s()\[\]'\",]+))")


@dataclass(frozen=True)
class ExpertAnswerRef:
    """The expert's answer an item comes from: asking the expert again is the only way to
    change it (a rerun would just reuse the same answer)."""

    escalation_id: str
    agent: str  # the agent that asked the question
    field: str  # its field: a new answer to the same field is the one reused
    current: str  # the answer as the item shows it


def expert_answer_of(item: IndexedItem) -> ExpertAnswerRef | None:
    """The expert answer behind this item, or None. Found by the escalation id the item
    carries: an expert Fact's source, a Segments statement's `based_on`, or the class lean's
    note "class given by the expert (escalation ...)". A claim that cites facts (Gap's) is the
    agent's own conclusion, even when one of its facts is an expert answer."""
    if item.kind == "claim" and item.cite_facts:
        return None
    node = item.node
    m = next((m for text in _strings(node) if (m := _ESCALATION_ID.search(text))), None)
    if m is None:
        return None
    if "class_id" in node:
        current = f"Class {node.get('class_id')}"
    else:
        current = str(node.get("text") or node.get("value") or "")
    return ExpertAnswerRef(m.group(1), m.group(2), m.group(3), current)


_PLACE_ID = re.compile(r"place_id\s+(.+?)\s*$")


def _found(src: str, read_text: set[str]) -> bool:
    """A cited source is real when it appears in what the agent read: the same string, or the
    place id it names."""
    if not src:
        return False
    if src in read_text:
        return True
    m = _PLACE_ID.search(src)
    return bool(m) and m.group(1) in read_text
