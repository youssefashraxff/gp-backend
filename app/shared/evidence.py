"""Evidence helpers (plan A5, small version): find every fact in an agent output and list the
facts that have no usable evidence.

Agents don't all use the same output shape, so a fact is found by its shape, wherever it
sits in the output. Two shapes exist today:
    - gp-schemas evidence `Fact`: {label, value, unit, evidence: {fact_type, source: {ref}}}
      (Site, Market, Gap: the research_output AgentOutput);
    - research_result `SourcedValue`: {value, source, retrieved_at, method, confidence, kind}
      (Competitors, Segments: e.g. a competitor's `rating`). It has no label, so the label is
      made from where it sits (e.g. "Cafe One: rating").
Agents never number their facts: the Supervisor numbers what it finds (supervisor/issues.py).
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

# Keys that name the thing a SourcedValue belongs to (a competitor, a business type, ...).
_NAME_KEYS = ("name", "business_type", "who", "theme", "label")


def is_fact(node: Any) -> bool:
    """A gp-schemas Fact (label + value) or a SourcedValue (value + source + method)."""
    if not isinstance(node, dict) or "value" not in node:
        return False
    return "label" in node or ("source" in node and "method" in node)


def iter_facts(output: Any, path: str = "", context: str = "") -> Iterator[tuple[str, str, dict]]:
    """Yield (path, label, fact) for every fact anywhere in `output`, in a stable order.
    `path` looks like `facts[2]` or `by_business_type[0].competitors[1].rating`."""
    if is_fact(output):
        yield path, _label(output, path, context), output
        return
    if isinstance(output, dict):
        name = next((str(output[k]) for k in _NAME_KEYS if isinstance(output.get(k), str)), "")
        here = name or context
        for key in output:
            sub = f"{path}.{key}" if path else str(key)
            yield from iter_facts(output[key], sub, here)
    elif isinstance(output, list):
        for i, item in enumerate(output):
            yield from iter_facts(item, f"{path}[{i}]", context)


def _label(fact: dict[str, Any], path: str, context: str) -> str:
    if isinstance(fact.get("label"), str):
        return fact["label"]
    field = path.rsplit(".", 1)[-1] if path else "value"
    return f"{context}: {field}" if context else field


def source_of(fact: dict[str, Any]) -> str:
    """Where the fact comes from (URL, API query, function, escalation id, or "expert")."""
    evidence = fact.get("evidence")
    if isinstance(evidence, dict):
        source = evidence.get("source")
        return str(source.get("ref") or "").strip() if isinstance(source, dict) else ""
    return str(fact.get("source") or "").strip()  # SourcedValue


def missing_evidence(fact: dict[str, Any]) -> str | None:
    """Why this fact's evidence is unusable, or None when it is fine."""
    if "label" in fact and "source" not in fact:  # gp-schemas Fact
        evidence = fact.get("evidence")
        if not isinstance(evidence, dict):
            return "no evidence"
        if evidence.get("fact_type") not in ("computable", "retrieved", "expert"):
            return "no fact_type (computable, retrieved or expert)"
    if not source_of(fact):
        return "no source"
    return None


def check_evidence(output: Any) -> list[tuple[str, str]]:
    """(path, reason) for every fact in `output` without usable evidence. Empty = all good."""
    problems = []
    for path, _label_text, fact in iter_facts(output):
        reason = missing_evidence(fact)
        if reason is not None:
            problems.append((path, reason))
    return problems
