"""When to ask the expert: the one central place for the escalation decision.

Every agent reaches it through Escalator.decide() (escalation.py), so a better decision here
changes every agent at once. The three escalation papers are added here:
    - ARIA (arXiv 2507.17131): reuse the expert's earlier answers. Done in Escalator.decide().
    - DiverseAgentEntropy (arXiv 2412.09572): a disagreement score across agents. To add.
    - Supervised uncertainty (arXiv 2404.15993): a trained scorer that fills `scorer_score`.
      To add.
"""

from __future__ import annotations

from collections.abc import Sequence

from app.shared.schemas_generated.evidence_schema import Fact


def _same(a: Fact, b: Fact) -> bool:
    """Same value and unit. Numbers compare as numbers, so 1200 and 1200.0 agree."""
    if a.unit != b.unit:
        return False
    if isinstance(a.value, int | float) and isinstance(b.value, int | float):
        return abs(a.value - b.value) <= 1e-9 * max(abs(a.value), abs(b.value), 1)
    return str(a.value).strip().lower() == str(b.value).strip().lower()


def should_escalate(candidates: Sequence[Fact] = ()) -> bool:
    """Spec FR-7, until the trained scorer replaces it: ask when there is no source, or when
    the sources disagree. The papers' checks (disagreement score, trained scorer) plug in here.
    shortcut: 1.2 km vs 1200 m counts as a conflict; convert units if an agent needs it."""
    return not candidates or any(not _same(candidates[0], c) for c in candidates[1:])
