"""The expert-answer store backed by the `escalations` table (plan C1 + A7).

Read-only from the graph's side: an answer is written by the API when the expert answers
(`POST .../answer` -> `db.answer_escalation`). The graph never writes to the database,
because LangGraph re-runs a paused node from its first line on resume, and a write there
would run twice (spec 5.4).
"""

from __future__ import annotations

from datetime import datetime

from app.shared import db
from app.shared.hitl.store import expert_fact
from app.shared.schemas_generated.evidence_schema import Fact


class DatabaseExpertAnswerStore:
    """`ExpertAnswerStore` over answered escalation rows: (concept_id, field) -> expert Fact."""

    def get(self, concept_id: str, field: str) -> Fact | None:
        row = db.latest_answer(concept_id, field)
        if row is None:
            return None
        return expert_fact(
            field,
            row["answer"],
            row["escalation_id"],
            retrieved_at=datetime.fromisoformat(row["answered_at"]),
        )

    def save(self, concept_id: str, field: str, answer: Fact) -> None:
        """Does nothing: answers are saved by the API when the expert answers."""
