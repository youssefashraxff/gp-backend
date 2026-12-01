"""Expert-answer lookup interface and in-memory fake for v1 escalation checks.

The real Supabase-backed store arrives with the platform Expert decisions task
(plan C1 + C3 / A7). Keeping storage behind `ExpertAnswerStore` lets
`should_escalate()` check for previously answered questions today without
coupling decision logic to the database.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Protocol

from app.shared.schemas_generated.evidence_schema import Evidence, Fact, FactType, Kind, Source


def _normalize_field(field: str) -> str:
    return field.strip().lower()


def expert_fact(
    label: str,
    value: Any,
    escalation_id: str,
    *,
    unit: str | None = None,
    title: str | None = None,
    retrieved_at: datetime | None = None,
) -> Fact:
    """Build a gp-schemas `Fact` grounded in an expert escalation answer."""
    timestamp = retrieved_at if retrieved_at is not None else datetime.now(UTC)
    source = Source(
        kind=Kind.escalation,
        ref=escalation_id,
        title=title or "Expert answer",
    )
    evidence = Evidence(
        fact_type=FactType.expert,
        source=source,
        retrieved_at=timestamp,
    )
    return Fact(label=label, value=value, unit=unit, evidence=evidence)


class ExpertAnswerStore(Protocol):
    """Lookup interface for answers the domain expert already gave."""

    def get(self, concept_id: str, field: str) -> Fact | None:
        """Return a stored expert `Fact` for `(concept_id, field)`, or `None`."""
        ...

    def save(self, concept_id: str, field: str, answer: Fact) -> None:
        """Persist an expert `Fact` for `(concept_id, field)`."""
        ...


class InMemoryExpertAnswerStore:
    """In-memory fake of `ExpertAnswerStore` used in tests and v1 local runs."""

    def __init__(self) -> None:
        self._answers: dict[tuple[str, str], Fact] = {}

    def get(self, concept_id: str, field: str) -> Fact | None:
        return self._answers.get((concept_id, _normalize_field(field)))

    def save(self, concept_id: str, field: str, answer: Fact) -> None:
        self._answers[(concept_id, _normalize_field(field))] = answer

    def save_answer(
        self,
        concept_id: str,
        field: str,
        value: Any,
        escalation_id: str,
        *,
        unit: str | None = None,
        title: str | None = None,
    ) -> Fact:
        """Convenience helper: wrap a raw expert answer in a `Fact` and store it."""
        fact = expert_fact(
            label=field,
            value=value,
            escalation_id=escalation_id,
            unit=unit,
            title=title,
        )
        self.save(concept_id, field, fact)
        return fact

    def list_for_concept(self, concept_id: str) -> dict[str, Fact]:
        """Return all stored expert answers for a single concept."""
        return {field: fact for (cid, field), fact in self._answers.items() if cid == concept_id}
