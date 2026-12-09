"""
Database-backed expert answer store for the shared HITL mechanism.

This module allows agents to reuse previously answered escalations
instead of requesting the same information from the human expert again.

Workflow:
    1. Receive a concept_id and field from the HITL decision mechanism.

    2. Retrieve the latest answered escalation using db.latest_answer().

    3. If no previous answer exists, return None so the decision
       mechanism can continue evaluating whether to escalate.

    4. If an answer exists, convert it into an evidence-backed expert
       Fact using expert_fact().

    5. Preserve the original escalation ID and answer timestamp
       for evidence traceability.

    6. Return the Fact to the decision mechanism for reuse.

Design decisions:
    - Answer reuse avoids unnecessary human interruptions.

    - Database access is delegated to the shared database layer.

    - The store implements the ExpertAnswerStore interface.

    - The store is read-only from the graph's perspective.

    - save() is intentionally a no-op because expert answers are
      persisted through the escalation API.

    - Separating database writes from graph execution prevents
      duplicated side effects during LangGraph node replay.
"""

from __future__ import annotations

from datetime import datetime

from app.shared import db
from app.shared.hitl.store import expert_fact
from app.shared.schemas_generated.evidence_schema import Fact


class DatabaseExpertAnswerStore:
    """`ExpertAnswerStore` over answered escalation rows: (concept_id, field) -> expert Fact."""

    # to search for an answer, the graph needs the concept_id and the field (the agent's key for the question, e.g. "zoning", "terrain", ...). 
    def get(self, concept_id: str, field: str) -> Fact | None:
        row = db.latest_answer(concept_id, field)
        if row is None:
            return None
        # Convert the database row to a Fact, with the retrieved_at timestamp from the database.
        return expert_fact(
            field,
            row["answer"],
            row["escalation_id"],
            retrieved_at=datetime.fromisoformat(row["answered_at"]),
        )

    def save(self, concept_id: str, field: str, answer: Fact) -> None:
        """Does nothing: answers are saved by the API when the expert answers."""
