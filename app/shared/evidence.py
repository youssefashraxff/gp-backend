"""Evidence helpers: find every reviewable item in an agent output and tell whether its
evidence is usable.

Agents don't all use the same output shape, so an item is found by its shape, wherever it sits
in the output. Three kinds exist today:

- `fact`: a gp-schemas evidence `Fact`, {label, value, unit, evidence: {fact_type, source}}
  (Site, Market; Gap's `nearest_competitor`).
- `sourced`: a research_result `SourcedValue`, {value, source, retrieved_at, method, confidence,
  kind} (Competitors: a competitor's `rating`, its SWOT points). It has no label, so the label
  is made from where it sits (e.g. "Cafe One: rating").
- `claim`: something an agent concluded from evidence, not a fact it retrieved:
  - a dict with a `reason` and gp-schemas Facts inside it (Gap's opportunities and
    not-suitable verdicts, the Supervisor's recommendations). Its `cites` are those Facts:
    copies of what the agent read, so they are not the agent's own facts.
  - a Segments audience statement, {text, kind, based_on, confidence}.
  - a Segments class lean, {class_id, category, confidence, ...}, computed in code.

Agents never number their items: the Supervisor numbers what it finds (supervisor/issues.py).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Literal

ItemKind = Literal["fact", "sourced", "claim"]

# Keys that name the thing an item belongs to (a competitor, a business type, ...).
_NAME_KEYS = ("name", "concept", "business_type", "label", "who", "theme")


@dataclass
class Item:
    path: str  # where it sits in the output, e.g. "opportunities[0]"
    label: str  # how it reads, e.g. "Cafe One: rating"
    kind: ItemKind
    node: dict[str, Any]  # the item itself, as in the output
    cites: list[dict[str, Any]] = field(default_factory=list)  # a claim's evidence Facts


def is_fact(node: Any) -> bool:
    """A gp-schemas Fact (label + value)."""
    return isinstance(node, dict) and "value" in node and "label" in node


def is_sourced(node: Any) -> bool:
    """A SourcedValue (value + source + method, no label)."""
    return (
        isinstance(node, dict)
        and "value" in node
        and "label" not in node
        and "source" in node
        and "method" in node
    )


def is_statement(node: Any) -> bool:
    return isinstance(node, dict) and "text" in node and "based_on" in node


def is_class_lean(node: Any) -> bool:
    return isinstance(node, dict) and "class_id" in node and "confidence" in node


def is_reasoned_claim(node: Any) -> bool:
    """A conclusion with a reason and the Facts it rests on (Gap, the Supervisor)."""
    return (
        isinstance(node, dict)
        and not is_fact(node)
        and isinstance(node.get("reason"), str)
        and any(True for _ in _facts_inside(node))
    )


def is_placeholder(node: dict[str, Any]) -> bool:
    """A SourcedValue that only says "not available": source "expert" and kind "assumption",
    with no expert behind it (Competitors' `unavailable()`, which sets confidence 0). It is an
    honest gap, not a fact: it needs no source, and the Supervisor leaves it out. (Gap leaves
    the same values out of its evidence sheet.)"""
    return (
        is_sourced(node)
        and str(node.get("source") or "").strip().lower() == "expert"
        and node.get("kind") == "assumption"
    )


def _facts_inside(node: Any) -> Iterator[dict[str, Any]]:
    if is_fact(node):
        yield node
    elif isinstance(node, dict):
        for value in node.values():
            yield from _facts_inside(value)
    elif isinstance(node, list):
        for value in node:
            yield from _facts_inside(value)


def iter_items(output: Any, path: str = "", context: str = "") -> Iterator[Item]:
    """Every reviewable item anywhere in `output`, in a stable order. Placeholders are left
    out. A claim is yielded once, with the Facts inside it as its `cites`."""
    if not isinstance(output, dict | list):
        return
    if isinstance(output, list):
        for i, value in enumerate(output):
            yield from iter_items(value, f"{path}[{i}]", context)
        return
    if is_fact(output):
        yield Item(path, str(output["label"]), "fact", output)
        return
    if is_sourced(output):
        if not is_placeholder(output):
            yield Item(path, _label(path, context), "sourced", output)
        return
    name = next((str(output[k]) for k in _NAME_KEYS if isinstance(output.get(k), str)), "")
    here = name or context
    if is_reasoned_claim(output):
        yield Item(path, here or _label(path, ""), "claim", output, list(_facts_inside(output)))
        return
    if is_statement(output):
        yield Item(path, context or "statement", "claim", output)
        return
    if is_class_lean(output):
        yield Item(path, "class lean", "claim", output)
        return
    for key, value in output.items():
        sub = f"{path}.{key}" if path else str(key)
        yield from iter_items(value, sub, here)


def _label(path: str, context: str) -> str:
    field_name = path.rsplit(".", 1)[-1] if path else "value"
    return f"{context}: {field_name}" if context else field_name


def source_of(node: dict[str, Any]) -> str:
    """Where a fact comes from (URL, API query, function, escalation id, or "expert")."""
    evidence = node.get("evidence")
    if isinstance(evidence, dict):
        source = evidence.get("source")
        return str(source.get("ref") or "").strip() if isinstance(source, dict) else ""
    return str(node.get("source") or "").strip()  # SourcedValue


def missing_evidence(item: Item) -> str | None:
    """Why this item's evidence is unusable, or None when it is fine."""
    node = item.node
    if item.kind == "claim":
        if is_statement(node):
            return None if node.get("based_on") else "a statement with nothing it is based on"
        if is_class_lean(node):
            return None  # computed in code from the instalment units it counts
        if not item.cites:
            return "a claim that cites no fact"
        bad = [missing_fact_evidence(f) for f in item.cites]
        return next((f"a cited fact has {b}" for b in bad if b), None)
    if item.kind == "fact":
        return missing_fact_evidence(node)
    # sourced
    source = source_of(node)
    if not source:
        return "no source"
    if source.lower() == "expert" and node.get("method") != "expert_answer":
        return 'source "expert" but the method is not expert_answer'
    return None


def missing_fact_evidence(fact: dict[str, Any]) -> str | None:
    """For a gp-schemas Fact: why its evidence is unusable, or None."""
    evidence = fact.get("evidence")
    if not isinstance(evidence, dict):
        return "no evidence"
    fact_type = evidence.get("fact_type")
    if fact_type not in ("computable", "retrieved", "expert"):
        return "no fact_type (computable, retrieved or expert)"
    source = source_of(fact)
    if not source:
        return "no source"
    # An expert fact is sourced to its escalation (spec 5.4): a bare "expert" is not one.
    if fact_type == "expert" and source.lower() == "expert":
        return "an expert fact without the escalation it comes from"
    return None


def check_evidence(output: Any) -> list[tuple[str, str]]:
    """(path, reason) for every item in `output` without usable evidence. Empty = all good."""
    problems = []
    for item in iter_items(output):
        reason = missing_evidence(item)
        if reason is not None:
            problems.append((item.path, reason))
    return problems
