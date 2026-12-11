"""Gap analysis (spec 6.3): the evidence sheet, the code checks and the ranking, with a fixed
model reply (no LLM)."""

from datetime import UTC, datetime

from app.phases.research.gap.evidence import build_sheet
from app.phases.research.gap.gap_analysis import (
    GapReply,
    NotSuitableReply,
    OpportunityReply,
    ScoreReply,
    build_gap_graph,
    check_and_rank,
)
from app.shared.schemas_generated.research_output_schema import GapsOutput
from tests.conftest import FixedReplyModel

NOW = datetime(2026, 12, 11, tzinfo=UTC)
URL = "https://example.com/a"


def fact(label: str) -> dict:
    return {
        "label": label,
        "value": label,
        "evidence": {
            "fact_type": "retrieved",
            "source": {"kind": "url", "ref": URL, "title": None},
            "retrieved_at": "2026-12-11T10:00:00Z",
        },
    }


def sourced(value, source=URL, kind="fact") -> dict:
    return {
        "value": value,
        "source": source,
        "retrieved_at": "2026-12-11",
        "method": "web_search",
        "confidence": 0.8,
        "kind": kind,
    }


def place(name: str, primary_type: str, distance: int, reviews=()) -> dict:
    return {
        "place_id": f"id_{name}",
        "name": name,
        "primary_type": primary_type,
        "types": [],
        "rating": 4.1,
        "review_count": 120,
        "business_status": "OPERATIONAL",
        "distance_from_site_m": distance,
        "discovered_with_type": primary_type,
        "reviews": list(reviews),
    }


STATE = {
    "inputs": {
        "site": {"name": "Test site", "lat": 30.0, "lng": 31.5},
        "business_types": ["Cafes", "cinema"],
    },
    "site_analysis": {"summary": "", "facts": [fact("Main road 120 m away")]},
    "market": {
        "summary": "",
        "facts": [
            fact("Market gap (cinema): no cinema in the area"),
            fact("What do residents lack?") | {"value": "A cinema"},  # an expert's answer
        ],
    },
    "segments": {
        "by_business_type": [],
        "class_lean": {
            "class_id": 5,
            "category": "upper",
            "confidence": "medium",
            "units_used": 4,
            "reference_plan_years": 9.0,
            "income_needed_monthly_egp": {"low": 45000.0, "median": 110000.0, "high": 140000.0},
            "assumptions": [],
        },
        "audience": None,
    },
    "competitors": {
        "by_business_type": [
            {
                "business_type": "Cafes",
                "competitors": [
                    {
                        "name": "Cafe One",
                        "kind": "direct",
                        "location": {"lat": 30.001, "lng": 31.5},
                        "rating": sourced(4.1, kind="fact"),
                        "review_count": sourced(120),
                        "review_themes": [],
                        "swot": {
                            "strengths": [],
                            "weaknesses": [
                                sourced("Slow service at peak times"),
                                sourced("Analytical: might be small"),
                                sourced("Not available", source="expert", kind="assumption"),
                            ],
                            "opportunities": [],
                            "threats": [],
                        },
                    }
                ],
            }
        ]
    },
    "competitor_places": {
        "search_radius_m": 5000,
        "businesses": [
            place("Cafe One", "cafe", 150, [{"text": "Cold coffee, rude staff", "rating": 1}]),
            place("Cafe Two", "cafe", 900),
        ],
    },
}


def score(n: int, *cites: str) -> ScoreReply:
    return ScoreReply(score=n, reason="because", cites=list(cites))


def opp(concept, situation, d, c, f, place_types=(), business_type="Cafes") -> OpportunityReply:
    return OpportunityReply(
        business_type=business_type,
        concept=concept,
        situation=situation,
        reason="r",
        place_types=list(place_types),
        demand=d,
        competition=c,
        fit=f,
    )


def run_checks(reply: GapReply) -> dict:
    sheet = build_sheet(STATE, NOW)
    return check_and_rank(reply, STATE, sheet, NOW)


def test_the_sheet_keeps_only_real_evidence():
    sheet = build_sheet(STATE, NOW)
    texts = {i: item["text"] for i, item in sheet.items()}

    assert texts["S1"] == "Main road 120 m away"
    assert texts["M1"].startswith("Market gap (cinema)")
    assert texts["M2"] == "What do residents lack? Answer: A cinema"
    assert texts["L1"].startswith("Housing class lean around the site: class 5 (upper)")
    assert "Cafe One" in texts["C1"] and "111 m away" in texts["C1"]
    # the placeholder and the model's own "Analytical:" line are not evidence
    assert [i for i in texts if i.startswith("W")] == ["W1"]
    assert texts["W1"] == "Weakness of Cafe One (Cafes): Slow service at peak times"
    assert texts["R1"].startswith("1-star review of Cafe One (cafe): Cold coffee")
    assert "cafe: 2 operating within 5000 m; nearest Cafe One at 150 m" in texts["N2"]
    assert sheet["N2"]["fact"]["evidence"]["fact_type"] == "computable"


def test_the_code_ranks_by_the_total_not_the_model_order():
    reply = GapReply(
        opportunities=[
            opp(
                "Quiet work cafe",
                "saturated",
                score(3, "C1"),
                score(3, "W1"),
                score(3, "L1"),
                ["cafe"],
            ),
            opp(
                "Family cinema",
                "missing",
                score(5, "M1"),
                score(4, "N1"),
                score(4, "L1"),
                business_type="cinema",
            ),
        ],
        not_suitable=[],
    )
    out = GapsOutput.model_validate(run_checks(reply))

    assert [(o.rank, o.concept, o.total) for o in out.opportunities] == [
        (1, "Family cinema", 13),
        (2, "Quiet work cafe", 9),
    ]
    cafe = out.opportunities[1]
    assert cafe.origin.value == "user" and cafe.business_type == "Cafes"
    assert cafe.nearest_competitor is not None
    assert cafe.nearest_competitor.value["distance_m"] == 150
    assert out.summary.startswith("2 opportunities. Best: 1. Family cinema")


def test_ties_go_to_the_more_balanced_scores():
    reply = GapReply(
        opportunities=[
            opp("Uneven", "saturated", score(5, "C1"), score(1, "W1"), score(3, "L1")),
            opp("Even", "saturated", score(3, "C1"), score(3, "W1"), score(3, "L1")),
        ],
        not_suitable=[NotSuitableReply(business_type="cinema", reason="r", cites=["M1"])],
    )
    out = run_checks(reply)
    assert [o["concept"] for o in out["opportunities"]] == ["Even", "Uneven"]


def test_an_opportunity_without_valid_evidence_is_dropped():
    reply = GapReply(
        opportunities=[
            opp("Made up", "saturated", score(4, "X99"), score(3, "W1"), score(3, "L1")),
            opp("Out of range", "saturated", score(7, "C1"), score(3, "W1"), score(3, "L1")),
        ],
        not_suitable=[NotSuitableReply(business_type="cinema", reason="r", cites=["nope"])],
    )
    out = run_checks(reply)

    assert out["opportunities"] == []
    why = {d["concept"]: d["why"] for d in out["dropped"]}
    assert "demand" in why["Made up"] and "demand" in why["Out of range"]
    assert why["(not suitable)"] == "no valid evidence"
    # both requested types ended without an answer, so the Supervisor sees them
    assert {d["business_type"] for d in out["dropped"] if d["concept"] == ""} == {"Cafes", "cinema"}


def test_a_missing_opportunity_the_inventory_contradicts_is_dropped():
    reply = GapReply(
        opportunities=[
            opp(
                "No cafes here", "missing", score(4, "M1"), score(5, "N2"), score(4, "L1"), ["cafe"]
            )
        ],
        not_suitable=[],
    )
    out = run_checks(reply)

    assert out["opportunities"] == []
    assert "Competitors found: Nearest of cafe: Cafe One at 150 m" in out["dropped"][0]["why"]


def test_cited_ids_become_their_facts():
    reply = GapReply(
        opportunities=[
            opp(
                "Quiet work cafe",
                "saturated",
                score(3, "C1", "C1"),
                score(3, "W1", "R1"),
                score(3, "S1"),
            )
        ],
        not_suitable=[],
    )
    out = run_checks(reply)["opportunities"][0]

    assert len(out["demand"]["evidence"]) == 1  # the same id twice counts once
    labels = [f["label"] for f in out["competition"]["evidence"]]
    assert labels[0].startswith("Weakness of Cafe One") and labels[1].startswith("1-star review")
    assert out["fit"]["evidence"][0]["label"] == "Main road 120 m away"


async def test_the_graph_asks_once_and_returns_the_ranked_output():
    model = FixedReplyModel(
        GapReply(
            opportunities=[
                opp(
                    "Quiet work cafe",
                    "saturated",
                    score(3, "C1"),
                    score(3, "W1"),
                    score(3, "L1"),
                    ["cafe"],
                )
            ],
            not_suitable=[NotSuitableReply(business_type="cinema", reason="r", cites=["M1"])],
        )
    )
    graph = build_gap_graph(model)  # type: ignore[arg-type]

    result = await graph.ainvoke(STATE)  # type: ignore[arg-type]

    assert len(model.prompts) == 1
    assert "Business types asked about: Cafes, cinema" in model.prompts[0]
    assert "W1: Weakness of Cafe One (Cafes): Slow service at peak times" in model.prompts[0]
    out = GapsOutput.model_validate(result["output"])
    assert [o.concept for o in out.opportunities] == ["Quiet work cafe"]
    assert out.not_suitable[0].business_type == "cinema"
    assert out.dropped == []
