"""Tests for `app.shared.hitl` (`should_escalate()` v1 + expert-answer store)."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import UTC, datetime

import pytest

from app.shared.hitl import (
    DecisionLogEntry,
    EscalationAction,
    EscalationContext,
    EscalationDecision,
    InMemoryExpertAnswerStore,
    expert_fact,
    is_grounded_fact,
    should_escalate,
)
from app.shared.schemas_generated.escalation_schema import Escalation, PhaseName, Status
from app.shared.schemas_generated.evidence_schema import Evidence, Fact, FactType, Kind, Source
from app.shared.tools.base import failed, result

SITE = "New Obour - Manara"
CONCEPT_ID = "concept-manara-01"
NOW = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)


def _url_fact(
    label: str = "population",
    value: object = 210_000,
    url: str = "https://capmas.gov.eg/new-obour",
    title: str | None = "CAPMAS",
    unit: str | None = "residents",
) -> Fact:
    return Fact(
        label=label,
        value=value,
        unit=unit,
        evidence=Evidence(
            fact_type=FactType.retrieved,
            source=Source(kind=Kind.url, ref=url, title=title),
            retrieved_at=NOW,
        ),
    )


def _computed_fact(label: str = "nearest_main_road_m", value: float = 180.0) -> Fact:
    return Fact(
        label=label,
        value=value,
        unit="m",
        evidence=Evidence(
            fact_type=FactType.computable,
            source=Source(
                kind=Kind.function,
                ref="osm_distance_to_main_road",
                title="OSM geometry",
            ),
            retrieved_at=NOW,
        ),
    )


def _ctx(**kwargs: object) -> EscalationContext:
    return EscalationContext(concept_id=CONCEPT_ID, site_name=SITE, **kwargs)  # type: ignore[arg-type]


class TestDataLayerCheck:
    def test_grounded_url_fact_proceeds(self) -> None:
        decision = should_escalate("segments", "population", _url_fact(), _ctx())

        assert decision.action == EscalationAction.PROCEED
        assert decision.escalate is False
        assert decision.question is None
        assert decision.scorer_score is None

    def test_grounded_tool_result_fact_proceeds(self) -> None:
        tool_res = result(
            tool="google_elevation",
            source="Google Elevation API",
            query={"lat": 30.23, "lng": 31.48},
            data={"elevation_m": 145.2},
        )
        fact = tool_res.fact("elevation", 145.2, unit="m")

        decision = should_escalate(
            "site_analysis", "elevation", fact, _ctx(tool_results=[tool_res])
        )

        assert decision.action == EscalationAction.PROCEED
        assert decision.escalate is False

    def test_grounded_computable_fact_proceeds(self) -> None:
        decision = should_escalate("site_analysis", "nearest_main_road_m", _computed_fact(), _ctx())

        assert decision.action == EscalationAction.PROCEED
        assert decision.escalate is False

    def test_stored_expert_answer_prevents_escalation(self) -> None:
        store = InMemoryExpertAnswerStore()
        saved = store.save_answer(
            CONCEPT_ID,
            "zoning",
            "Mixed-use commercial",
            escalation_id="esc-001",
        )

        # Even with candidate_value=None and human_only=True, stored answer covers it.
        decision = should_escalate(
            "site_analysis",
            "Zoning",
            None,
            _ctx(human_only=True),
            store=store,
        )

        assert decision.action == EscalationAction.PROCEED
        assert decision.escalate is False
        assert decision.stored_answer == saved
        assert "esc-001" in decision.reason

    def test_stored_expert_answer_is_scoped_by_concept_id(self) -> None:
        store = InMemoryExpertAnswerStore()
        store.save_answer("other-concept", "zoning", "Hospitality", escalation_id="esc-999")

        decision = should_escalate(
            "site_analysis",
            "zoning",
            None,
            _ctx(human_only=True),
            store=store,
        )

        assert decision.action == EscalationAction.ASK_HUMAN
        assert decision.escalate is True
        assert store.list_for_concept("other-concept")["zoning"].value == "Hospitality"


class TestNoSourceRule:
    def test_none_candidate_escalates_with_site_specific_question(self) -> None:
        decision = should_escalate("segments", "household_income", None, _ctx())

        assert decision.action == EscalationAction.ASK_HUMAN
        assert decision.escalate is True
        assert decision.question is not None
        assert SITE in decision.question
        assert "household income" in decision.question.lower()
        assert 2 <= len(decision.choices) <= 4
        assert decision.allow_free_text is True

    @pytest.mark.parametrize("bad_ref", ["", "   ", "unknown", "N/A", "estimate"])
    def test_placeholder_source_ref_escalates(self, bad_ref: str) -> None:
        fact = Fact(
            label="population",
            value=200_000,
            evidence=Evidence(
                fact_type=FactType.retrieved,
                source=Source(kind=Kind.api, ref=bad_ref, title=None),
                retrieved_at=NOW,
            ),
        )

        decision = should_escalate("segments", "population", fact, _ctx())

        assert decision.escalate is True
        assert "not grounded" in decision.reason.lower()

    def test_non_http_url_ref_escalates(self) -> None:
        fact = _url_fact(url="not-a-real-url")
        grounded, why = is_grounded_fact(fact)

        assert grounded is False
        assert "http" in why.lower()

        decision = should_escalate("market_research", "population", fact, _ctx())
        assert decision.escalate is True

    def test_mismatched_fact_type_and_source_kind_escalates(self) -> None:
        fact = Fact(
            label="sun_path",
            value="south-east",
            evidence=Evidence(
                fact_type=FactType.computable,
                source=Source(kind=Kind.url, ref="https://example.com/sun", title=None),
                retrieved_at=NOW,
            ),
        )

        decision = should_escalate("site_analysis", "sun_path", fact, _ctx())

        assert decision.escalate is True
        assert "does not match" in decision.reason.lower()

    def test_empty_value_escalates(self) -> None:
        fact = _url_fact(value="   ")

        decision = should_escalate("market_research", "rent_per_sqm", fact, _ctx())

        assert decision.escalate is True
        assert "empty value" in decision.reason.lower()

    def test_empty_tool_result_mentions_absent_or_missing_online(self) -> None:
        empty_res = result(
            tool="places_nearby",
            source="Google Places API (New)",
            query={"type": "specialty_coffee"},
            data=[],
        )

        decision = should_escalate(
            "competitors",
            "specialty_coffee_competitors",
            None,
            _ctx(tool_results=[empty_res]),
        )

        assert decision.escalate is True
        assert decision.question is not None
        assert SITE in decision.question
        assert "places_nearby" in decision.reason
        assert 2 <= len(decision.choices) <= 4

    def test_failed_tool_result_mentions_error(self) -> None:
        err_res = failed(
            tool="serper_search",
            source="Serper",
            query={"q": "New Obour demographics"},
            error="HTTP 503",
        )

        decision = should_escalate(
            "segments",
            "demographics",
            None,
            _ctx(tool_results=[err_res]),
        )

        assert decision.escalate is True
        assert "HTTP 503" in decision.reason
        assert decision.question is not None
        assert SITE in decision.question


class TestConflictsHumanOnlyAndCaveats:
    def test_conflicting_facts_escalate_with_both_values_and_choices(self) -> None:
        fact_a = _url_fact(value=120_000, url="https://capmas.gov.eg/a", title="CAPMAS")
        fact_b = _url_fact(value=350_000, url="https://propertyfinder.eg/b", title="PropertyFinder")

        decision = should_escalate("market_research", "population", [fact_a, fact_b], _ctx())

        assert decision.action == EscalationAction.ASK_HUMAN
        assert decision.escalate is True
        assert decision.question is not None
        assert "120000" in decision.question
        assert "350000" in decision.question
        assert any("CAPMAS" in c for c in decision.choices)
        assert any("PropertyFinder" in c for c in decision.choices)
        assert 2 <= len(decision.choices) <= 4

    def test_agreeing_facts_proceed_without_escalation(self) -> None:
        fact_a = _url_fact(value="Commercial", url="https://a.example.com", title="Source A")
        fact_b = _url_fact(value=" commercial ", url="https://b.example.com", title="Source B")

        decision = should_escalate("market_research", "area_type", [fact_a, fact_b], _ctx())

        assert decision.action == EscalationAction.PROCEED
        assert decision.escalate is False

    def test_explicit_conflict_flag_escalates(self) -> None:
        decision = should_escalate(
            "supervisor",
            "cafe_saturation",
            _url_fact(label="cafe_saturation", value="underserved"),
            _ctx(conflicting=True),
        )

        assert decision.escalate is True
        assert "conflicting" in decision.reason.lower()

    def test_human_only_zoning_escalates_even_if_candidate_given(self) -> None:
        decision = should_escalate("site_analysis", "zoning", None, _ctx(human_only=True))

        assert decision.action == EscalationAction.ASK_HUMAN
        assert decision.escalate is True
        assert decision.question is not None
        assert SITE in decision.question
        assert "zoning" in decision.question.lower()
        assert len(decision.choices) == 4

    def test_unverified_real_source_assumes_and_flags(self) -> None:
        chat_fact = expert_fact("site_depth", 180, escalation_id="brief-chat-1", unit="m")
        decision = should_escalate(
            "site_analysis",
            "site_depth",
            chat_fact,
            _ctx(unverified=True, unverified_note="Depth from chat brief; no formal survey yet."),
        )

        assert decision.action == EscalationAction.ASSUME_AND_FLAG
        assert decision.escalate is False
        assert decision.flag_note == "Depth from chat brief; no formal survey yet."

    def test_capped_tool_result_assumes_and_flags(self) -> None:
        capped_res = result(
            tool="places_nearby",
            source="Google Places API (New)",
            query={"type": "cafe"},
            data=[{"name": "Cafe A"}],
            capped=True,
        )
        fact = capped_res.fact("nearby_cafes", 20, unit="places")

        decision = should_escalate(
            "competitors",
            "nearby_cafes",
            fact,
            _ctx(tool_results=[capped_res]),
        )

        assert decision.action == EscalationAction.ASSUME_AND_FLAG
        assert decision.escalate is False
        assert decision.flag_note is not None
        assert "places_nearby" in decision.flag_note


class TestQuestionQualitySchemaLoggingAndStrategy:
    def test_agent_specific_question_is_preserved_generic_is_rejected(self) -> None:
        specific_q = "Which side is the main entrance, Ring Road or the service road?"
        d1 = should_escalate(
            "site_analysis",
            "main_entrance",
            None,
            _ctx(
                suggested_question=specific_q,
                suggested_choices=["Ring Road", "Service road"],
            ),
        )
        assert d1.question == specific_q
        assert d1.choices == ("Ring Road", "Service road")

        d2 = should_escalate(
            "site_analysis",
            "main_entrance",
            None,
            _ctx(suggested_question="Is this correct?"),
        )
        assert d2.question != "Is this correct?"
        assert d2.question is not None
        assert SITE in d2.question

    def test_choices_always_fit_escalation_schema_bounds(self) -> None:
        trimmed = should_escalate(
            "site_analysis",
            "main_entrance",
            None,
            _ctx(suggested_choices=["A", "B", "C", "D", "E", "F"]),
        )
        assert len(trimmed.choices) == 4

        padded = should_escalate(
            "site_analysis",
            "main_entrance",
            None,
            _ctx(suggested_choices=["Ring Road"]),
        )
        assert len(padded.choices) == 2
        assert padded.choices[0] == "Ring Road"

        # Verify direct compatibility with gp-schemas `Escalation`.
        escalation = Escalation(
            escalation_id="esc-schema-check",
            concept_id=CONCEPT_ID,
            phase=PhaseName.research,
            agent="site_analysis",
            question=trimmed.question or "",
            reason=trimmed.reason,
            context=[],
            choices=list(trimmed.choices),
            allow_free_text=trimmed.allow_free_text,
            scorer_score=trimmed.scorer_score,
            status=Status.open,
            created_at=NOW,
        )
        assert escalation.choices == ["A", "B", "C", "D"]

    def test_every_decision_is_logged_and_passed_to_callback(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        entries: list[DecisionLogEntry] = []

        with caplog.at_level(logging.INFO, logger="app.shared.hitl.decide"):
            should_escalate("segments", "population", None, _ctx(), on_decision=entries.append)
            should_escalate(
                "site_analysis", "elevation", _computed_fact(), _ctx(), on_decision=entries.append
            )

        assert len(entries) == 2
        assert entries[0].agent == "segments"
        assert entries[0].field == "population"
        assert entries[0].escalate is True
        assert entries[0].strategy == "rule_v1"
        assert entries[1].agent == "site_analysis"
        assert entries[1].escalate is False
        assert any("escalation_decision" in record.message for record in caplog.records)

    def test_v2_strategy_slots_in_without_changing_call_site(self) -> None:
        class FakeMLScorerStrategy:
            name = "ml_scorer_v2"

            def decide(
                self,
                agent: str,
                field: str,
                facts: Sequence[Fact],
                context: EscalationContext,
                stored_answer: Fact | None,
            ) -> EscalationDecision:
                del agent, facts, stored_answer
                return EscalationDecision(
                    action=EscalationAction.ASK_HUMAN,
                    reason="Scorer flagged suspicious magnitude (score=0.91).",
                    question=(
                        f"For {context.site_name}, does the {field} figure look realistic "
                        "for this plot size?"
                    ),
                    choices=("Looks realistic", "Too high — adjust down", "Too low — adjust up"),
                    scorer_score=0.91,
                )

        entries: list[DecisionLogEntry] = []
        decision = should_escalate(
            "market_research",
            "estimated_capex",
            _url_fact(label="estimated_capex", value=37_000_000, unit="EGP"),
            _ctx(),
            strategy=FakeMLScorerStrategy(),
            on_decision=entries.append,
        )

        assert decision.escalate is True
        assert decision.scorer_score == 0.91
        assert entries[0].strategy == "ml_scorer_v2"
        assert entries[0].scorer_score == 0.91
