
"""Generate concise competitor summaries and save JSON reports."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from experiments.competitors.config import (
    BUSINESS_CATEGORIES,
    BROAD_GOOGLE_TYPE_CANDIDATES,
)


SUMMARY_DIR = Path(__file__).resolve().parent / "summary"

VALID_STATUSES = {
    "relevant",
    "not_relevant",
    "uncertain",
}


def _get_classification_for_category(
    business: dict[str, Any],
    business_type: str,
) -> dict[str, Any] | None:
    """Return the explicit classification for one category."""

    classifications = business.get("classifications", [])

    if not isinstance(classifications, list):
        return None

    for classification in classifications:
        if (
            isinstance(classification, dict)
            and classification.get("business_type") == business_type
        ):
            return classification

    return None


def _get_candidate_categories(
    business: dict[str, Any],
) -> list[str]:
    """Read the categories against which this business was selected."""

    categories = business.get("candidate_categories", [])

    if isinstance(categories, str):
        categories = [categories]

    if not isinstance(categories, list):
        return []

    return list(dict.fromkeys(
        category
        for category in categories
        if isinstance(category, str) and category.strip()
    ))


def _distance_value(
    business: dict[str, Any],
) -> float | None:
    """Read distance in meters."""

    value = business.get(
        "distance_from_site_m",
        business.get("distance_m"),
    )

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)

    return None


def _format_distance(distance_m: float | None) -> str:
    """Format distance as kilometers."""

    if distance_m is None:
        return "Distance unavailable"

    return f"{distance_m / 1000:.2f} km"


def _search_matches_category(
    search: dict[str, Any],
    business_type: str,
) -> bool:
    """Check whether a discovery search is associated with a category."""

    if search.get("project_category") == business_type:
        return True

    google_type = search.get("google_type")

    if not isinstance(google_type, str):
        return False

    direct_types = BUSINESS_CATEGORIES.get(
        business_type, {}
    ).get("google_types", [])

    broad_categories = BROAD_GOOGLE_TYPE_CANDIDATES.get(
        google_type, []
    )

    return (
        google_type in direct_types
        or business_type in broad_categories
    )


def _build_category_data(
    classified_businesses: list[dict[str, Any]],
    business_type: str,
    radius_m: int,
    searches: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build a short, category-specific competitor summary."""

    places = []

    counts = {
        "relevant": 0,
        "uncertain": 0,
        "not_relevant": 0,
        "missing_classification": 0,
    }

    for business in classified_businesses:
        candidates = _get_candidate_categories(business)

        # Only include businesses selected for this category.
        if business_type not in candidates:
            continue

        classification = _get_classification_for_category(
            business,
            business_type,
        )

        status = None

        if isinstance(classification, dict):
            candidate_status = classification.get("status")

            if candidate_status in VALID_STATUSES:
                status = candidate_status

        if status is None:
            counts["missing_classification"] += 1
        else:
            counts[status] += 1

        places.append({
            "place_id": business.get("place_id"),
            "name": business.get("name") or "Unknown business",
            "distance_from_site_m": _distance_value(business),
            "classification_status": status,
            "classification_error": business.get(
                "classification_error"
            ),
        })

    places.sort(
        key=lambda item: (
            item["distance_from_site_m"]
            if item["distance_from_site_m"] is not None
            else float("inf")
        )
    )

    confirmed_places = [
        place for place in places
        if place["classification_status"] == "relevant"
    ]

    possible_places = [
        place for place in places
        if place["classification_status"] == "uncertain"
    ]

    missing_places = [
        place for place in places
        if place["classification_status"] is None
    ]

    not_relevant_places = [
        place for place in places
        if place["classification_status"] == "not_relevant"
    ]

    # Keep the displayed result simple: business name + distance.
    confirmed = [
        {
            "name": place["name"],
            "distance": _format_distance(
                place["distance_from_site_m"]
            ),
        }
        for place in confirmed_places
    ]

    possible = [
        {
            "name": place["name"],
            "distance": _format_distance(
                place["distance_from_site_m"]
            ),
        }
        for place in possible_places
    ]

    category_searches = [
        search
        for search in searches
        if _search_matches_category(search, business_type)
    ]

    successful_searches = [
        search for search in category_searches
        if search.get("status") == "ok"
    ]

    failed_searches = [
        search for search in category_searches
        if search.get("status") == "error"
    ]

    empty_searches = [
        search for search in category_searches
        if search.get("status") == "empty"
    ]

    capped_searches = [
        search for search in category_searches
        if search.get("capped") is True
    ]

    limitations = []

    if missing_places:
        limitations.append(
            f"{len(missing_places)} candidate businesses have "
            "missing or invalid classification results."
        )

    if failed_searches:
        limitations.append(
            f"{len(failed_searches)} discovery searches failed."
        )

    if empty_searches:
        limitations.append(
            f"{len(empty_searches)} discovery searches returned no results."
        )

    if capped_searches:
        limitations.append(
            f"{len(capped_searches)} searches reached the Places result cap. "
            "Additional competitors may not have been retrieved."
        )

    if not category_searches:
        limitations.append(
            "Search coverage could not be attributed to this category. "
            "The absence of candidates does not mean there are no competitors."
        )
    elif not successful_searches:
        limitations.append(
            "No successful category-associated search was recorded."
        )

    if not places:
        limitations.append(
            "No businesses were supplied as candidates for this category. "
            "This does not establish that no competitors exist."
        )

    competitor_place_ids = [
        place["place_id"]
        for place in confirmed_places
        if place.get("place_id")
    ]

    return {
        "business_type": business_type,
        "radius_m": radius_m,
        "radius_km": radius_m / 1000,

        "total_candidates": len(places),

        "confirmed_count": len(confirmed),
        "confirmed": confirmed,

        "possible_count": len(possible),
        "possible": possible,

        "classification_counts": counts,

        "competitor_place_ids": competitor_place_ids,

        "search_coverage": {
            "associated_searches": len(category_searches),
            "successful_searches": len(successful_searches),
            "failed_searches": len(failed_searches),
            "empty_searches": len(empty_searches),
            "capped_searches": len(capped_searches),
        },

        "limitations": limitations,
    }


def summarize_competitors(
    businesses: list[dict[str, Any]],
    classified_businesses: list[dict[str, Any]],
    business_types: list[str],
    radius_m: int,
    model: str,
    prompt: str,
    searches: list[dict[str, Any]] | None = None,
) -> tuple[list[dict], list[dict], list[dict], dict]:
    """
    Build competitor summaries deterministically using Python.

    The model and prompt arguments are retained for compatibility
    with the existing run.py interface. No LLM call is needed.
    """

    usage = {
        "model": model,
        "input_tokens": 0,
        "output_tokens": 0,
        "seconds": 0.0,
        "cost_usd": 0.0,
        "cost_known": True,
        "calls": 0,
    }

    summaries = []
    output_facts = []
    escalations = []

    if not business_types:
        return summaries, output_facts, escalations, usage

    searches = searches or []

    for business_type in business_types:
        data = _build_category_data(
            classified_businesses=classified_businesses,
            business_type=business_type,
            radius_m=radius_m,
            searches=searches,
        )

        summaries.append(data)

        output_facts.append({
            "claim": (
                f"Competitor list for {business_type}"
            ),
            "value": {
                "business_type": business_type,
                "confirmed": data["confirmed"],
                "possible": data["possible"],
                "confirmed_count": data["confirmed_count"],
                "possible_count": data["possible_count"],
                "competitor_place_ids": data["competitor_place_ids"],
            },
            "type": "retrieved",
            "evidence": {
                "source": "Google Places discovery and competitor classification",
                "retrieved_at": None,
            },
        })

        if data["limitations"]:
            output_facts.append({
                "claim": (
                    f"Data limitations for {business_type}"
                ),
                "value": data["limitations"],
                "type": "computable",
                "evidence": {
                    "source": "Discovery and classification coverage records",
                    "retrieved_at": None,
                },
            })

        missing_count = data[
            "classification_counts"
        ]["missing_classification"]

        if missing_count:
            escalations.append({
                "type": "incomplete_competitor_classification",
                "business_type": business_type,
                "reason": (
                    f"{missing_count} candidate businesses have missing "
                    "or invalid classification results."
                ),
                "choices": [
                    "Retry classification",
                    "Keep the available results",
                ],
            })

    return summaries, output_facts, escalations, usage


def save_summary_report(
    report: dict[str, Any],
    site_id: str,
) -> str:
    """Save one JSON summary report for a completed run."""

    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    safe_site_id = "".join(
        char if char.isalnum() or char in "-_" else "_"
        for char in str(site_id)
    )

    output_path = SUMMARY_DIR / f"{safe_site_id}_{timestamp}.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=2,
            default=str,
        )

    return str(output_path)
