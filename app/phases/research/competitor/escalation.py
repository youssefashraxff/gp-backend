"""The competitor agent's questions for the expert (spec 5.4 and 6.5).

The agent pauses at most twice, each time through the shared Escalator (app/shared/hitl/):
    1. radius: only when the search radius can't be computed (`area_density`, `site_coordinates`).
       Without a radius nothing else can run, so this can't wait for the end.
    2. business types: after classification, one question per requested business type with no
       competitor found (`competitors_<type>`). Spec 6.5: is it truly absent, or is data missing?

Problems of single Google Places searches (error, empty, skipped results) are NOT questions:
they stay in `search_issues` and are given as the reason of the business-type question.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

from app.shared.helpers import ask as shared_ask
from app.shared.hitl.escalation import ExpertAnswer, Escalator
from app.shared.schemas_generated.escalation_schema import PhaseName
from app.shared.schemas_generated.evidence_schema import (
    Evidence,
    Fact,
    FactType,
    Kind,
    Source,
)

from .config import RADIUS_BY_DENSITY_M

# ids look like <concept_id>:research:competitors:<field>
ESCALATOR = Escalator(phase=PhaseName.research, agent="competitors")

AREA_DENSITY = "area_density"
SITE_COORDINATES = "site_coordinates"

# The answer must name one of the RADIUS_BY_DENSITY_M keys, so the agent can choose a radius.
DENSITY_CHOICES = [
    "Dense (busy city streets)",
    "Suburban (suburb or new city)",
    "Sparse (desert road or highway)",
]
TYPE_CHOICES = [
    "Truly absent: there are none nearby",
    "Data is missing: there are some nearby",
    "Not sure",
]


def ask(field: str, question: str, reason: str, choices: list[str]) -> dict[str, Any]:
    """One question; `field` is the agent's stable key for it (finds an earlier answer)."""
    return {"field": field, **shared_ask(question, reason, choices)}


def ask_density(reason: str) -> dict[str, Any]:
    return ask(
        AREA_DENSITY,
        "How built-up is the area around the site?",
        reason,
        DENSITY_CHOICES,
    )


def type_field(business_type: str) -> str:
    """`competitors_<type>` from the business type the user named (stable across reruns,
    unlike the Google types the model picks). "Beach resort" -> competitors_beach_resort."""
    slug = re.sub(r"\W+", "_", business_type.casefold()).strip("_")
    return f"competitors_{slug}"


def ask_missing_type(business_type: str, radius_m: int, issues: list[dict[str, Any]]) -> dict:
    reason = (
        f"No direct or substitute competitor was found for {business_type} within "
        f"{radius_m} m. Google Places data can be incomplete, so this does not prove "
        "there are none."
    )
    if issues:
        reason += f" {len(issues)} search(es) had problems: " + "; ".join(
            str(i.get("reason") or i.get("question")) for i in issues[:3]
        )
    return ask(type_field(business_type), type_question(business_type), reason, TYPE_CHOICES)


def type_question(business_type: str) -> str:
    """The question asked when a requested business type has no competitor."""
    return f"Are there really no {business_type} competitors near the site?"


def answered_types(business_types: list[str], facts: list[Any]) -> list[dict[str, str]]:
    """The requested business types the expert answered for, as {business_type, answer}.
    The answers are "expert" facts whose label starts with the type's question (answer_fact).
    The Supervisor counts these types as covered: asking Competitors again would only get the
    same answer."""
    found: list[dict[str, str]] = []
    for business_type in business_types:
        question = type_question(business_type.strip())
        for f in facts:
            data = f.model_dump(mode="json") if hasattr(f, "model_dump") else f
            if not isinstance(data, dict):
                continue
            evidence = data.get("evidence") or {}
            if evidence.get("fact_type") == "expert" and str(data.get("label", "")).startswith(
                question
            ):
                found.append({"business_type": business_type, "answer": str(data.get("value"))})
                break
    return found


def answer_fact(answer: ExpertAnswer) -> Fact:
    """The expert's answer as a fact, sourced to its escalation (spec 5.4 step 6)."""
    return Fact(
        label=f"{answer.question} Expert answer: {answer.value}",
        value=answer.value,
        evidence=Evidence(
            fact_type=FactType.expert,
            source=Source(kind=Kind.escalation, ref=answer.escalation_id, title=None),
            retrieved_at=datetime.fromisoformat(answer.answered_at),
        ),
    )


def density_from_answer(text: str) -> str | None:
    """"Dense (busy city streets)" -> "dense". None when the answer names no density, or
    more than one (free text is allowed)."""
    found = [d for d in RADIUS_BY_DENSITY_M if d in text.casefold()]
    return found[0] if len(found) == 1 else None
