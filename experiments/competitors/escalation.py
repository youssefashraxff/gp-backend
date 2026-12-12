"""Turn a run's problems into a few questions for the human.

Everything the stages report stays in `warnings` (a log). `escalations` holds only what a person
has to decide: one grouped question per kind of problem, each with 2-4 choices.
"""

from __future__ import annotations

from typing import Any


def _question(kind: str, question: str, reason: str, choices: list[str]) -> dict[str, Any]:
    return {"type": kind, "question": question, "reason": reason, "choices": choices}


def build_escalations(
    summaries: list[dict], searches: list[dict], classified: list[dict], businesses: list[dict]
) -> list[dict[str, Any]]:
    if not businesses:
        return [_question(
            "no_businesses_discovered",
            "No business was found around the site. What should we do?",
            "An empty result does not prove the area has no businesses.",
            ["Search again", "The area really is empty", "I will list the competitors"],
        )]

    questions = []

    empty = [s["business_type"] for s in summaries if s.get("business_type") and not s.get("confirmed_count")]
    if empty:
        questions.append(_question(
            "no_confirmed_competitors",
            f"No confirmed competitor for: {', '.join(empty)}. Do you know any nearby?",
            "Having no confirmed result does not prove there is no competitor.",
            ["Yes, I will list them", "No, there are none", "Not sure, keep as unverified"],
        ))

    failed = sorted({s["google_type"] for s in searches if s.get("status") == "error"})
    if failed:
        questions.append(_question(
            "failed_searches",
            f"These searches failed: {', '.join(failed)}. Continue without them?",
            "The competitor list may be incomplete.",
            ["Retry the searches", "Continue without them"],
        ))

    unclassified = [b for b in classified if not b.get("classification_complete", True)]
    if unclassified:
        categories = sorted({c for b in unclassified for c in b.get("candidate_categories", [])})
        questions.append(_question(
            "classification_failed",
            f"{len(unclassified)} businesses could not be classified ({', '.join(categories)}). "
            "What should we do?",
            "The model gave no valid answer for them.",
            ["Retry classification", "Keep them unverified"],
        ))

    for s in summaries:
        analysis = s.get("commercial_analysis")
        if analysis is not None and not analysis.get("observations"):
            questions.append(_question(
                "general_analysis_failed",
                "The commercial analysis could not be written. What should we do?",
                "Only the list of businesses is available.",
                ["Retry the analysis", "Keep the list only"],
            ))

    return questions