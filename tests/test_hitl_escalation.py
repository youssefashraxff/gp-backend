"""The shared "ask the expert" flow (app/shared/hitl/escalation.py). The pause and resume
inside a real graph are covered by tests/test_site_analysis_graph.py."""

from datetime import UTC, datetime
from typing import Any

import pytest

from app.shared.hitl.escalation import Escalator, should_escalate, validate_answers
from app.shared.schemas_generated.escalation_schema import Escalation, PhaseName
from app.shared.schemas_generated.evidence_schema import Evidence, Fact, FactType, Kind, Source

CONCEPT = "c-9"
ESCALATOR = Escalator(phase=PhaseName.research, agent="market_research")


def url_fact(value: Any, unit: str | None = None) -> Fact:
    return Fact(
        label="average rent",
        value=value,
        unit=unit,
        evidence=Evidence(
            fact_type=FactType.retrieved,
            source=Source(kind=Kind.url, ref="https://a.example", title=None),
            retrieved_at=datetime(2026, 12, 1, tzinfo=UTC),
        ),
    )


@pytest.mark.parametrize(
    ("candidates", "ask"),
    [
        ([], True),  # no source
        ([url_fact(900, "EGP")], False),
        ([url_fact(1200, "m"), url_fact(1200.0, "m")], False),  # same number
        ([url_fact(" High "), url_fact("high")], False),
        ([url_fact(900, "EGP"), url_fact(1400, "EGP")], True),  # sources disagree
        ([url_fact(5, "km"), url_fact(5, "min")], True),  # same number, other unit
    ],
)
def test_should_escalate(candidates, ask):
    assert should_escalate(candidates) is ask


def question(field: str, **extra) -> dict:
    return {
        "field": field,
        "question": f"What is the {field}?",
        "reason": "-",
        "choices": ["a", "b"],
        **extra,
    }


def test_decide_reuses_earlier_answers_and_queues_the_rest_once():
    def lookup(concept_id: str, field: str) -> dict | None:
        if field != "zoning":
            return None
        return {
            "answer": "Commercial",
            "escalation_id": "old",
            "answered_at": "2026-12-01T00:00:00+00:00",
        }

    reused, to_ask = ESCALATOR.decide(
        [
            question("zoning"),
            question("avg_rent"),
            question("avg_rent"),  # same field again: asked once
            question("footfall", candidates=[url_fact("high")]),  # one source: proceed
        ],
        concept_id=CONCEPT,
        context=[url_fact("high")],
        lookup=lookup,
    )

    assert [(a.field, a.value, a.escalation_id) for a in reused] == [
        ("zoning", "Commercial", "old")
    ]
    assert [item["field"] for item in to_ask] == ["avg_rent"]
    row = Escalation.model_validate(to_ask[0]["escalation"])
    assert row.escalation_id == f"{CONCEPT}:research:market_research:avg_rent"
    assert row.status == "open" and len(row.context) == 1


def test_ask_with_nothing_queued_does_not_pause():
    assert ESCALATOR.ask([]) == []  # no interrupt(): safe outside a graph


QUEUED = [{"field": "avg_rent", "escalation": {"escalation_id": "e1"}}]


@pytest.mark.parametrize(
    ("resume", "message"),
    [
        ("A", "answers"),
        ({"answers": [{"escalation_id": "e1", "answer": "  "}]}, "non-empty"),
        ({"answers": [{"escalation_id": "e2", "answer": "A"}]}, "unknown escalation"),
        ({"answers": [{"escalation_id": "e1", "answer": "A"}] * 2}, "Two answers"),
        ({"answers": []}, "No answer for"),
    ],
)
def test_bad_answers_are_rejected(resume, message):
    with pytest.raises(ValueError, match=message):
        validate_answers(resume, QUEUED)


def test_good_answers_are_trimmed():
    assert validate_answers({"answers": [{"escalation_id": "e1", "answer": " A "}]}, QUEUED) == {
        "e1": "A"
    }
