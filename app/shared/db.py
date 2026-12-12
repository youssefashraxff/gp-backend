"""This file is the database access layer"""

import os
from datetime import UTC, datetime
from typing import Any, cast

from postgrest.exceptions import APIError

from app.shared.schemas_generated.concept_schema import Concept, ConceptInput, ConceptStatus
from app.shared.schemas_generated.escalation_schema import Escalation
from app.shared.schemas_generated.escalation_schema import Status as EscalationStatus
from app.shared.schemas_generated.phase_result_schema import (
    FieldRef,
    FieldValue,
    PhaseName,
    PhaseResult,
    PhaseStatus,
)
from supabase import Client, create_client

UNIQUE_VIOLATION = "23505"  # Postgres error code for a unique-constraint violation
MAX_SAVE_ATTEMPTS = 3

_client: Client | None = None


class ConceptNotFoundError(Exception):
    pass


# Initializes the Supabase client on the first call
# and reuses the existing client for subsequent database operations.
def get_client() -> Client:
    global _client
    if _client is None:
        from app.shared.settings import settings  # .env values, when not exported

        url = os.environ.get("SUPABASE_URL") or settings.supabase_url
        key = os.environ.get("SUPABASE_SERVICE_KEY") or (
            settings.supabase_service_key.get_secret_value()
            if settings.supabase_service_key
            else None
        )
        if not url or not key:
            raise RuntimeError(
                "SUPABASE_URL and SUPABASE_SERVICE_KEY must be set (see .env.example)."
            )
        _client = create_client(url, key)
    return _client


# Converts a database row into a Concept object,
# mapping the database id to concept_id and excluding database-only fields.
def _row_to_concept(row: dict[str, Any]) -> Concept:
    # The table's `id` is `concept_id` in the schema; `updated_at` is database-only.
    return Concept(
        # the concept_id here is the id that is created by FASTAPI when a new concept is created,
        # and is used to track the concept throughout the workflow
        concept_id=row["id"],
        input=row["input"],
        status=row["status"],
        current_phase=row["current_phase"],
        created_at=row["created_at"],
    )


# Converts a database row into a Pydantic PhaseResult object
def _row_to_phase_result(row: dict[str, Any]) -> PhaseResult:
    # The internal `id` isn't part of the schema, which forbids unknown fields.
    data = {k: v for k, v in row.items() if k != "id"}
    return PhaseResult(**data)


# --- concept management functions ---


def create_concept(concept_id: str, concept_input: ConceptInput) -> Concept:
    """Create a new concept row in the database with the given concept_id and input."""
    response = (
        get_client()
        .table("concepts")
        .insert(
            {
                "id": concept_id,
                "input": concept_input.model_dump(mode="json", exclude_none=True),
            }
        )
        .execute()
    )
    if not response.data:
        raise RuntimeError("No data returned from concepts insert")
    row = cast(dict[str, Any], response.data[0])
    return _row_to_concept(row)


def get_concept(concept_id: str) -> Concept | None:
    """One concept by id, or None if there is none."""
    response = get_client().table("concepts").select("*").eq("id", concept_id).limit(1).execute()
    if not response.data:
        return None
    return _row_to_concept(cast(dict[str, Any], response.data[0]))


def list_concepts(limit: int = 50) -> list[Concept]:
    """The latest concepts, newest first (the chat's list of studies)."""
    response = (
        get_client()
        .table("concepts")
        .select("*")
        .order("created_at", desc=True)
        .limit(limit)
        .execute()
    )
    return [_row_to_concept(cast(dict[str, Any], row)) for row in response.data or []]


def update_concept_status(
    concept_id: str,
    status: ConceptStatus,
    current_phase: PhaseName | None = None,
) -> Concept:
    """Update the status and optionally the current phase of a concept in the database."""
    changes: dict[str, Any] = {"status": status.value}
    if current_phase is not None:
        changes["current_phase"] = current_phase.value

    response = get_client().table("concepts").update(changes).eq("id", concept_id).execute()

    if not response.data:
        raise ConceptNotFoundError(concept_id)
    row = cast(dict[str, Any], response.data[0])
    return _row_to_concept(row)


def _latest_version(concept_id: str, phase: PhaseName) -> int:
    """The highest version number of a phase result for this concept and phase, or 0 if none.
    why? because if the same phase is run multiple times, we want to keep track of the latest version of the result.
    """
    response = (
        get_client()
        .table("phase_results")
        .select("version")
        .eq("concept_id", concept_id)
        .eq("phase", phase.value)
        .order("version", desc=True)
        .limit(1)
        .execute()
    )
    if response.data and isinstance(response.data, list) and len(response.data) > 0:
        row = cast(dict[str, Any], response.data[0])
        return int(row["version"])
    return 0


# Saves a phase's results as a new version in the phase_results table
def save_phase_result(
    concept_id: str,
    phase: PhaseName,
    status: PhaseStatus,
    fields: dict[str, FieldValue],
    built_from: list[FieldRef],
) -> PhaseResult:
    # Known limitation: if Temporal retries the activity after a successful save,
    # an extra version is created.
    row: dict[str, Any] = {
        "concept_id": concept_id,
        "phase": phase.value,
        "status": status.value,
        "fields": {path: value.model_dump(mode="json") for path, value in fields.items()},
        "built_from": [ref.model_dump(mode="json") for ref in built_from],
    }

    for attempt in range(MAX_SAVE_ATTEMPTS):
        row["version"] = _latest_version(concept_id, phase) + 1
        try:
            response = get_client().table("phase_results").insert(row).execute()
            if not response.data:
                raise RuntimeError("No data returned from phase_results insert")
            res_row = cast(dict[str, Any], response.data[0])
            return _row_to_phase_result(res_row)
        except APIError as error:
            # A concurrent save took this version number: retry with the next one.
            if error.code != UNIQUE_VIOLATION or attempt == MAX_SAVE_ATTEMPTS - 1:
                raise

    raise RuntimeError("unreachable")


def get_latest_phase_result(concept_id: str, phase: PhaseName) -> PhaseResult | None:
    response = (
        get_client()
        .table("phase_results")
        .select("*")
        .eq("concept_id", concept_id)
        .eq("phase", phase.value)
        .order("version", desc=True)
        .limit(1)
        .execute()
    )
    if response.data and isinstance(response.data, list) and len(response.data) > 0:
        row = cast(dict[str, Any], response.data[0])
        return _row_to_phase_result(row)
    return None


# --- escalations (spec 5.4) -------------------------------------------------------------
# A row is the shared `escalation` schema plus `field`, a database-only column: the agent's
# key for the question (zoning, terrain, ...), used to find an earlier answer.

OPEN_STATUSES = (EscalationStatus.open.value, EscalationStatus.reminded.value)


def row_to_escalation(row: dict[str, Any]) -> Escalation:
    """A table row as the shared schema: drops the database-only `field`."""
    return Escalation(**{k: v for k, v in row.items() if k != "field"})


def save_escalations(rows: list[dict[str, Any]]) -> None:
    """Insert new escalation rows. A row that already exists is left as it is, so a retried
    activity can't create a duplicate or reset a row the expert has already answered."""
    if rows:
        get_client().table("escalations").upsert(
            rows, on_conflict="escalation_id", ignore_duplicates=True
        ).execute()


def get_escalation(concept_id: str, escalation_id: str) -> dict[str, Any] | None:
    response = (
        get_client()
        .table("escalations")
        .select("*")
        .eq("concept_id", concept_id)
        .eq("escalation_id", escalation_id)
        .limit(1)
        .execute()
    )
    return cast(dict[str, Any], response.data[0]) if response.data else None


def list_open_escalations(concept_id: str) -> list[dict[str, Any]]:
    """The questions still waiting for the expert, oldest first."""
    response = (
        get_client()
        .table("escalations")
        .select("*")
        .eq("concept_id", concept_id)
        .in_("status", list(OPEN_STATUSES))
        .order("created_at")
        .execute()
    )
    return cast(list[dict[str, Any]], response.data or [])


def answer_escalation(concept_id: str, escalation_id: str, answer: str) -> dict[str, Any] | None:
    """Mark an open (or reminded) escalation answered. None when it is not open any more
    (already answered or timed out), so a second answer is rejected."""
    response = (
        get_client()
        .table("escalations")
        .update(
            {
                "status": EscalationStatus.answered.value,
                "answer": answer,
                "answered_at": datetime.now(UTC).isoformat(),
            }
        )
        .eq("concept_id", concept_id)
        .eq("escalation_id", escalation_id)
        .in_("status", list(OPEN_STATUSES))
        .execute()
    )
    return cast(dict[str, Any], response.data[0]) if response.data else None


def mark_escalations(escalation_ids: list[str], status: EscalationStatus) -> None:
    """Set still-open escalations to `reminded` (with reminded_at) or `timed_out`."""
    if not escalation_ids:
        return
    changes: dict[str, Any] = {"status": status.value}
    if status == EscalationStatus.reminded:
        changes["reminded_at"] = datetime.now(UTC).isoformat()
    (
        get_client()
        .table("escalations")
        .update(changes)
        .in_("escalation_id", escalation_ids)
        .in_("status", list(OPEN_STATUSES))
        .execute()
    )


def latest_answer(concept_id: str, field: str) -> dict[str, Any] | None:
    """The newest answered escalation for this concept and field, or None."""
    response = (
        get_client()
        .table("escalations")
        .select("*")
        .eq("concept_id", concept_id)
        .eq("field", field.strip().lower())
        .eq("status", EscalationStatus.answered.value)
        .order("answered_at", desc=True)
        .limit(1)
        .execute()
    )
    return cast(dict[str, Any], response.data[0]) if response.data else None


def reopen_escalation(concept_id: str, escalation_id: str, status: EscalationStatus) -> None:
    """Undo answer_escalation (the answer could not reach the workflow): back to `status`."""
    (
        get_client()
        .table("escalations")
        .update({"status": status.value, "answer": None, "answered_at": None})
        .eq("concept_id", concept_id)
        .eq("escalation_id", escalation_id)
        .eq("status", EscalationStatus.answered.value)
        .execute()
    )
