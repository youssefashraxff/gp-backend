"""Check the escalations table on the real Supabase database (plan A7, "done when").

Run once after the migration supabase/migrations/20261208150000_escalations.sql was applied:
    python -m scripts.check_escalations_db

It creates a test concept, saves an escalation, reads it, answers it, finds the answer again
the way a rerun does (DatabaseExpertAnswerStore), then deletes the test concept (its
escalations go with it: ON DELETE CASCADE). Needs SUPABASE_URL and SUPABASE_SERVICE_KEY in .env.
With DATABASE_URL set, it also creates the checkpointer tables and checks the connection.
"""

import asyncio
from datetime import UTC, datetime
from uuid import uuid4

from app.shared import db
from app.shared.hitl.checkpointer import _database_url, setup_checkpointer
from app.shared.hitl.db_store import DatabaseExpertAnswerStore
from app.shared.schemas_generated.concept_schema import ConceptInput
from app.shared.schemas_generated.escalation_schema import Escalation, PhaseName, Status


def step(text: str) -> None:
    print(f"  OK  {text}")


def main() -> None:
    concept_id = f"c_check_{uuid4().hex[:8]}"
    esc_id = f"{concept_id}:research:site_analysis:zoning"
    print(f"Test concept: {concept_id}")

    db.create_concept(
        concept_id, ConceptInput.model_validate({"site": {"name": "Check", "lat": 30, "lng": 31}})
    )
    step("concept row saved")
    try:
        row = Escalation(
            escalation_id=esc_id,
            concept_id=concept_id,
            phase=PhaseName.research,
            agent="site_analysis",
            question="What is the zoning / permitted use of this plot?",
            reason="Check script.",
            context=[],
            choices=["Commercial", "Mixed use"],
            allow_free_text=True,
            scorer_score=None,
            status=Status.open,
            created_at=datetime.now(UTC),
        ).model_dump(mode="json")
        db.save_escalations([{**row, "field": "zoning"}])
        db.save_escalations([{**row, "field": "zoning"}])  # a retried activity: no duplicate
        step("escalation saved (twice, as a retry would)")

        found = db.get_escalation(concept_id, esc_id)
        assert found and found["status"] == "open" and found["field"] == "zoning", found
        assert [r["escalation_id"] for r in db.list_open_escalations(concept_id)] == [esc_id]
        db.row_to_escalation(found)  # the row matches the shared escalation schema
        step("escalation read back, one open row, matches the schema")

        answered = db.answer_escalation(concept_id, esc_id, "Commercial")
        assert answered and answered["status"] == "answered", answered
        assert db.answer_escalation(concept_id, esc_id, "Mixed use") is None  # second answer
        step("answered once; a second answer is refused")

        fact = DatabaseExpertAnswerStore().get(concept_id, "zoning")
        assert fact is not None and fact.value == "Commercial", fact
        assert fact.evidence.source.ref == esc_id
        step("a rerun finds the answer by field (DatabaseExpertAnswerStore)")
    finally:
        db.get_client().table("concepts").delete().eq("id", concept_id).execute()
        left = db.get_escalation(concept_id, esc_id)
        print(f"  {'OK ' if left is None else 'BAD'} test concept deleted (escalation removed too)")

    if _database_url():
        asyncio.run(setup_checkpointer())
        step("DATABASE_URL works: checkpointer tables created or already there")
    else:
        print("  --  DATABASE_URL not set: checkpointer not checked (paused runs stay in memory)")
    print("All checks passed.")


if __name__ == "__main__":
    main()
