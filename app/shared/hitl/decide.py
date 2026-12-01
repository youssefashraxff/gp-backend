"""Shared escalation decision helper (`should_escalate()`).

Every Research agent calls `should_escalate()` instead of guessing when a fact
is missing, ungrounded, conflicting, or human-only. This module ONLY makes and
logs the decision; pause/resume plumbing (LangGraph `interrupt()`, Supabase
writes, WebSocket events, Temporal signals) lives in the platform tasks.

V1 uses `RuleBasedStrategy` (stored expert answer check + no-source rule +
conflict check + thin/unverified caveat flag). Later checkpoints (ARIA,
disagreement check, supervised ML scorer) plug in behind `EscalationStrategy`
without changing any agent call site.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Protocol

from app.shared.hitl.store import ExpertAnswerStore
from app.shared.schemas_generated.evidence_schema import Fact, FactType, Kind
from app.shared.tools.base import ToolResult

logger = logging.getLogger(__name__)

_EXPECTED_SOURCE_KINDS: dict[FactType, frozenset[Kind]] = {
    FactType.retrieved: frozenset({Kind.url, Kind.api}),
    FactType.computable: frozenset({Kind.function}),
    FactType.expert: frozenset({Kind.escalation}),
}

_PLACEHOLDER_REFS = frozenset(
    {"", "n/a", "na", "none", "null", "unknown", "tbd", "estimate", "llm", "guess"}
)

_GENERIC_QUESTIONS = frozenset(
    {
        "is this correct?",
        "is this right?",
        "please confirm.",
        "please confirm?",
        "can you confirm?",
        "can you help?",
        "what do you think?",
    }
)

_HUMAN_ONLY_TEMPLATES: dict[str, tuple[str, tuple[str, ...]]] = {
    "zoning": (
        "For {site}, what is the official zoning or permitted land-use classification?",
        (
            "Commercial / retail",
            "Mixed-use (commercial + residential)",
            "Hospitality / tourism",
            "Other — I will specify",
        ),
    ),
    "ownership": (
        "For {site}, what is the land ownership or tenure structure?",
        (
            "Freehold (owned)",
            "Long-term lease / usufruct",
            "Joint venture / revenue share",
            "Other — I will specify",
        ),
    ),
}


class EscalationAction(StrEnum):
    """Three decision outcomes aligned with `ali_escalation_dataset.csv`."""

    PROCEED = "proceed"
    ASSUME_AND_FLAG = "assume_and_flag"
    ASK_HUMAN = "ask_human"


@dataclass(frozen=True)
class EscalationContext:
    """Typed context passed by an agent when checking whether to escalate."""

    concept_id: str
    site_name: str
    tool_results: Sequence[ToolResult] = ()
    human_only: bool = False
    conflicting: bool = False
    unverified: bool = False
    unverified_note: str | None = None
    suggested_question: str | None = None
    suggested_choices: Sequence[str] = ()
    evidence_context: Sequence[Fact] = ()


@dataclass(frozen=True)
class EscalationDecision:
    """Outcome returned by `should_escalate()`.

    When `action == EscalationAction.ASK_HUMAN`, `question` is specific to the
    site and field and `choices` always contains 2–4 options (matching
    `escalation_schema.Escalation`).
    """

    action: EscalationAction
    reason: str
    question: str | None = None
    choices: tuple[str, ...] = ()
    allow_free_text: bool = True
    stored_answer: Fact | None = None
    flag_note: str | None = None
    scorer_score: float | None = None

    @property
    def escalate(self) -> bool:
        """True when the agent must stop and ask the expert."""
        return self.action == EscalationAction.ASK_HUMAN


@dataclass(frozen=True)
class DecisionLogEntry:
    """Structured record of one `should_escalate()` call for evaluation against Ali's CSV."""

    concept_id: str
    site_name: str
    agent: str
    field: str
    action: EscalationAction
    escalate: bool
    reason: str
    question: str | None
    scorer_score: float | None
    strategy: str
    logged_at: str


class EscalationStrategy(Protocol):
    """Swappable decision logic behind `should_escalate()` (Strategy pattern)."""

    name: str

    def decide(
        self,
        agent: str,
        field: str,
        facts: Sequence[Fact],
        context: EscalationContext,
        stored_answer: Fact | None,
    ) -> EscalationDecision:
        """Return an `EscalationDecision` for one `(agent, field)` check."""
        ...


def is_grounded_fact(fact: Fact) -> tuple[bool, str]:
    """Check whether a `Fact` has a real value and a valid grounded `Evidence` source.

    Returns `(True, "")` when grounded, or `(False, reason)` otherwise.
    """
    if fact.value is None or (isinstance(fact.value, str) and not fact.value.strip()):
        return False, "fact has an empty value"

    evidence = fact.evidence
    expected_kinds = _EXPECTED_SOURCE_KINDS.get(evidence.fact_type)
    if expected_kinds is None:
        return False, f"unsupported fact_type '{evidence.fact_type}'"

    if evidence.source.kind not in expected_kinds:
        return (
            False,
            f"source kind '{evidence.source.kind}' does not match fact_type '{evidence.fact_type}'",
        )

    ref = evidence.source.ref.strip()
    if ref.lower() in _PLACEHOLDER_REFS:
        return False, "evidence source ref is missing or a placeholder"

    if evidence.source.kind == Kind.url and not ref.startswith(("http://", "https://")):
        return False, f"url source ref '{ref}' is not an http(s) URL"

    return True, ""


def _normalize_value(value: Any) -> str:
    if isinstance(value, str):
        return " ".join(value.strip().lower().split())
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def _facts_conflict(facts: Sequence[Fact]) -> bool:
    if len(facts) < 2:
        return False
    return len({_normalize_value(fact.value) for fact in facts}) > 1


def _format_value(fact: Fact) -> str:
    if fact.unit:
        return f"{fact.value} {fact.unit}"
    return str(fact.value)


def _source_label(fact: Fact) -> str:
    return fact.evidence.source.title or fact.evidence.source.ref


def _is_usable_question(question: str | None) -> bool:
    if not question:
        return False
    cleaned = " ".join(question.strip().split())
    if len(cleaned) < 15:
        return False
    return cleaned.lower() not in _GENERIC_QUESTIONS


def _ensure_choice_bounds(
    choices: Sequence[str],
    fallback: Sequence[str],
) -> tuple[str, ...]:
    """Ensure 2–4 distinct non-empty choices to match `escalation_schema.Escalation`."""
    seen: set[str] = set()
    cleaned: list[str] = []

    def _add(items: Sequence[str], limit: int) -> None:
        for item in items:
            text = item.strip()
            if not text or text.lower() in seen:
                continue
            seen.add(text.lower())
            cleaned.append(text)
            if len(cleaned) >= limit:
                break

    _add(choices, limit=4)
    if not cleaned:
        _add(fallback, limit=4)
    elif len(cleaned) < 2:
        _add(fallback, limit=2)
    return tuple(cleaned)


def _build_question_and_choices(
    field: str,
    context: EscalationContext,
    *,
    kind: str,
    facts: Sequence[Fact] = (),
    tool_detail: str = "",
) -> tuple[str, tuple[str, ...]]:
    site = context.site_name.strip() or "this site"
    field_key = field.strip().lower()
    field_label = field.replace("_", " ").strip() or "this field"

    if kind == "human_only" and field_key in _HUMAN_ONLY_TEMPLATES:
        template, default_choices = _HUMAN_ONLY_TEMPLATES[field_key]
        default_question = template.format(site=site)
    elif kind == "human_only":
        default_question = (
            f"For {site}, what is the verified {field_label}? "
            "This requires local or project-specific knowledge not available in public sources."
        )
        default_choices = (
            "I will provide the verified value",
            "Not applicable to this site",
            "Unknown — treat as an open assumption",
        )
    elif kind == "conflict" and len(facts) >= 2:
        first, second = facts[0], facts[1]
        default_question = (
            f"For {site}, sources disagree on {field_label} "
            f"({_format_value(first)} from {_source_label(first)} vs "
            f"{_format_value(second)} from {_source_label(second)}). "
            "Which value should we use?"
        )
        default_choices = (
            f"Use {_format_value(first)} ({_source_label(first)})",
            f"Use {_format_value(second)} ({_source_label(second)})",
            "Neither — I will provide the right value",
        )
    elif kind == "conflict":
        default_question = (
            f"For {site}, available evidence conflicts on {field_label}. "
            "Which direction or value should we use?"
        )
        default_choices = (
            "I will clarify the right value",
            "Keep both as alternative scenarios",
            "Use the more conservative figure",
        )
    elif kind == "tool_empty":
        detail = f" ({tool_detail})" if tool_detail else ""
        default_question = (
            f"For {site}, our lookup returned no results for {field_label}{detail}. "
            "Is this genuinely absent on the ground, or missing from online data?"
        )
        default_choices = (
            "Genuinely absent on the ground",
            "Exists locally — I will provide details",
            "Unknown — flag as an open gap",
        )
    elif kind == "tool_error":
        detail = f" ({tool_detail})" if tool_detail else ""
        default_question = (
            f"For {site}, the data lookup for {field_label} failed{detail}. "
            "What verified value or source should we use?"
        )
        default_choices = (
            "I will provide the verified value",
            "Retry later / hold for verification",
            "Unknown — proceed with scenarios",
        )
    else:
        default_question = (
            f"For {site}, no grounded source was found for {field_label}. "
            "What verified value or source should we use?"
        )
        default_choices = (
            "I will provide the verified value",
            "Unknown — mark as an open gap",
            "Not applicable to this site",
        )

    question = (
        context.suggested_question.strip()
        if _is_usable_question(context.suggested_question) and context.suggested_question
        else default_question
    )
    choices = _ensure_choice_bounds(context.suggested_choices, default_choices)
    return question, choices


class RuleBasedStrategy:
    """V1 deterministic escalation rules: stored answer, human-only, no-source, conflict, caveat."""

    name = "rule_v1"

    def decide(
        self,
        agent: str,
        field: str,
        facts: Sequence[Fact],
        context: EscalationContext,
        stored_answer: Fact | None,
    ) -> EscalationDecision:
        del agent  # Logged by should_escalate(); v1 rules are uniform across agents.

        # 1. Data-layer check: reuse a grounded stored expert answer if available.
        if stored_answer is not None:
            grounded, _ = is_grounded_fact(stored_answer)
            if grounded:
                return EscalationDecision(
                    action=EscalationAction.PROCEED,
                    reason=(
                        f"Covered by stored expert answer "
                        f"({stored_answer.evidence.source.ref})."
                    ),
                    stored_answer=stored_answer,
                )

        # 2. Known human-only field (e.g. zoning / ownership).
        if context.human_only:
            question, choices = _build_question_and_choices(field, context, kind="human_only")
            return EscalationDecision(
                action=EscalationAction.ASK_HUMAN,
                reason=f"Field '{field}' requires expert/project-specific knowledge (human-only).",
                question=question,
                choices=choices,
            )

        # 3. No-source rule: missing candidate or invalid/ungrounded evidence.
        if not facts:
            error_tools = [t for t in context.tool_results if t.status == "error"]
            empty_tools = [t for t in context.tool_results if t.status == "empty"]
            if error_tools:
                detail = "; ".join(f"{t.tool}: {t.error or 'error'}" for t in error_tools)
                question, choices = _build_question_and_choices(
                    field, context, kind="tool_error", tool_detail=detail
                )
                return EscalationDecision(
                    action=EscalationAction.ASK_HUMAN,
                    reason=f"No grounded value for '{field}'; tool lookup failed ({detail}).",
                    question=question,
                    choices=choices,
                )
            if empty_tools:
                detail = ", ".join(t.tool for t in empty_tools)
                question, choices = _build_question_and_choices(
                    field, context, kind="tool_empty", tool_detail=detail
                )
                return EscalationDecision(
                    action=EscalationAction.ASK_HUMAN,
                    reason=f"No grounded value for '{field}'; tool returned empty ({detail}).",
                    question=question,
                    choices=choices,
                )
            question, choices = _build_question_and_choices(field, context, kind="missing")
            return EscalationDecision(
                action=EscalationAction.ASK_HUMAN,
                reason=f"No grounded source available for '{field}'.",
                question=question,
                choices=choices,
            )

        for fact in facts:
            grounded, why = is_grounded_fact(fact)
            if not grounded:
                question, choices = _build_question_and_choices(field, context, kind="missing")
                return EscalationDecision(
                    action=EscalationAction.ASK_HUMAN,
                    reason=f"Candidate for '{field}' is not grounded: {why}.",
                    question=question,
                    choices=choices,
                )

        # 4. Conflicting sources check (spec FR-7).
        if context.conflicting or _facts_conflict(facts):
            question, choices = _build_question_and_choices(
                field, context, kind="conflict", facts=facts
            )
            return EscalationDecision(
                action=EscalationAction.ASK_HUMAN,
                reason=f"Conflicting sources found for '{field}'.",
                question=question,
                choices=choices,
            )

        # 5. Thin or unverified real source -> proceed with a visible caveat flag.
        capped_tools = [t.tool for t in context.tool_results if t.capped]
        if context.unverified or capped_tools:
            if context.unverified_note:
                note = context.unverified_note
            elif capped_tools:
                note = (
                    f"Partial coverage: {', '.join(capped_tools)} hit the provider result limit."
                )
            else:
                note = (
                    f"Source for '{field}' is provisional or unverified; "
                    "verify if consequential."
                )
            return EscalationDecision(
                action=EscalationAction.ASSUME_AND_FLAG,
                reason=f"Grounded but limited evidence for '{field}': {note}",
                flag_note=note,
            )

        # 6. Grounded fact(s) with no conflict -> safe to proceed.
        primary = facts[0]
        return EscalationDecision(
            action=EscalationAction.PROCEED,
            reason=(
                f"Grounded {primary.evidence.fact_type} fact available from "
                f"{_source_label(primary)}."
            ),
        )


DEFAULT_STRATEGY: EscalationStrategy = RuleBasedStrategy()


def _normalize_candidates(candidate_value: Fact | Sequence[Fact] | None) -> tuple[Fact, ...]:
    if candidate_value is None:
        return ()
    if isinstance(candidate_value, Fact):
        return (candidate_value,)
    return tuple(candidate_value)


def should_escalate(
    agent: str,
    field: str,
    candidate_value: Fact | Sequence[Fact] | None,
    context: EscalationContext,
    *,
    store: ExpertAnswerStore | None = None,
    strategy: EscalationStrategy | None = None,
    on_decision: Callable[[DecisionLogEntry], None] | None = None,
) -> EscalationDecision:
    """Decide whether an agent should proceed, proceed with a flag, or ask the expert.

    Every call logs its decision (`agent`, `field`, `action`, `reason`) so
    performance can be measured later against `ali_escalation_dataset.csv`.
    """
    active_strategy = strategy or DEFAULT_STRATEGY
    facts = _normalize_candidates(candidate_value)
    stored_answer = store.get(context.concept_id, field) if store is not None else None

    decision = active_strategy.decide(agent, field, facts, context, stored_answer)

    entry = DecisionLogEntry(
        concept_id=context.concept_id,
        site_name=context.site_name,
        agent=agent,
        field=field,
        action=decision.action,
        escalate=decision.escalate,
        reason=decision.reason,
        question=decision.question,
        scorer_score=decision.scorer_score,
        strategy=active_strategy.name,
        logged_at=datetime.now(UTC).isoformat(),
    )
    logger.info(
        "escalation_decision concept_id=%s agent=%s field=%s action=%s escalate=%s "
        "strategy=%s reason=%s",
        entry.concept_id,
        entry.agent,
        entry.field,
        entry.action.value,
        entry.escalate,
        entry.strategy,
        entry.reason,
    )
    if on_decision is not None:
        on_decision(entry)

    return decision
