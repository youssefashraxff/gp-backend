
"""Generate competitor summaries and general commercial analysis reports."""

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from experiments.competitors.config import (
    BUSINESS_CATEGORIES,
    BROAD_GOOGLE_TYPE_CANDIDATES,
)
from experiments.shared.llm import chat, LLMError


SUMMARY_DIR = Path(__file__).resolve().parent / "summary"

VALID_STATUSES = {
    "relevant",
    "not_relevant",
    "uncertain",
}


# ---------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------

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
    """Format distance using meters for short distances and km for longer ones."""

    if distance_m is None:
        return "Distance unavailable"

    if distance_m < 0:
        return "Distance unavailable"

    if distance_m < 1000:
        if distance_m < 10:
            return f"{distance_m:.1f} m"

        return f"{distance_m:.0f} m"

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


def _safe_number(value: Any) -> int | float | None:
    """Return a JSON-safe number."""

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value

    return None


def _google_types(business: dict[str, Any]) -> list[str]:
    """Extract Google Places types from a business."""

    types = business.get("types", [])

    if isinstance(types, str):
        types = [types]

    if not isinstance(types, list):
        types = []

    result = []

    primary_type = business.get("primary_type")
    if isinstance(primary_type, str) and primary_type.strip():
        result.append(primary_type.strip())

    for item in types:
        if isinstance(item, str) and item.strip():
            result.append(item.strip())

    return list(dict.fromkeys(result))


def _get_general_group_type(
    business: dict[str, Any],
) -> str:
    """Choose the Google Places type used to group a business."""

    primary_type = business.get("primary_type")

    if isinstance(primary_type, str) and primary_type.strip():
        return primary_type.strip()

    types = _google_types(business)

    if types:
        return types[0]

    return "unknown"


def _format_type_label(value: str) -> str:
    """Convert a Google type slug into a readable label."""

    if not value or value == "unknown":
        return "Uncategorized"

    return value.replace("_", " ").replace("-", " ").title()


# ---------------------------------------------------------------------
# Specific project category summary
# ---------------------------------------------------------------------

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


# ---------------------------------------------------------------------
# General commercial analysis (no project business type specified)
# ---------------------------------------------------------------------

def _build_general_business_groups(
    businesses: list[dict[str, Any]],
    radius_m: int,
) -> list[dict[str, Any]]:
    """
    Group all discovered businesses by their Google Places primary type.

    These are discovered local businesses, not confirmed competitors.
    """

    groups: dict[str, list[dict[str, Any]]] = {}

    for business in businesses:
        google_type = _get_general_group_type(business)

        place = {
            "place_id": business.get("place_id"),
            "name": business.get("name") or "Unknown business",
            "google_type": google_type,
            "types": _google_types(business),
            "distance_from_site_m": _distance_value(business),
            "distance": _format_distance(_distance_value(business)),
            "address": business.get("address"),
            "rating": _safe_number(business.get("rating")),
            "review_count": _safe_number(
                business.get("review_count")
            ),
            "price_level": business.get("price_level"),
            "business_status": business.get("business_status"),
            "opening_hours": business.get("opening_hours"),
        }

        groups.setdefault(google_type, []).append(place)

    result = []

    for google_type, places in groups.items():
        places.sort(
            key=lambda item: (
                item["distance_from_site_m"]
                if item["distance_from_site_m"] is not None
                else float("inf")
            )
        )

        result.append({
            "google_type": google_type,
            "label": _format_type_label(google_type),
            "count": len(places),
            "places": places,
        })

    result.sort(
        key=lambda item: (-item["count"], item["google_type"])
    )

    return result


def _extract_reply_text(reply: Any) -> str:
    """Extract text from the LLM response object."""

    if isinstance(reply, str):
        return reply

    if isinstance(reply, dict):
        for key in ("content", "text", "output", "response"):
            value = reply.get(key)
            if isinstance(value, str):
                return value

    for attribute in ("content", "text", "output", "response"):
        value = getattr(reply, attribute, None)
        if isinstance(value, str):
            return value

    raise ValueError("Could not extract text from the LLM response.")


def _parse_json_response(text: str) -> dict[str, Any]:
    """Parse a JSON object from the LLM response."""

    cleaned = text.strip()

    # Remove optional Markdown code fences.
    cleaned = re.sub(
        r"^```(?:json)?\s*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        # Handle a response that contains text before/after the JSON object.
        start = cleaned.find("{")
        end = cleaned.rfind("}")

        if start < 0 or end <= start:
            raise ValueError("The LLM did not return a JSON object.")

        data = json.loads(cleaned[start:end + 1])

    if not isinstance(data, dict):
        raise ValueError("The LLM response must be a JSON object.")

    return data


def _build_general_analysis_prompt(
    groups: list[dict[str, Any]],
    radius_m: int,
) -> str:
    """Build the user prompt for general commercial analysis."""

    compact_groups = []

    for group in groups:
        compact_places = []

        for place in group["places"]:
            compact_places.append({
                "name": place["name"],
                "google_type": place["google_type"],
                "distance_from_site_m": place["distance_from_site_m"],
                "rating": place["rating"],
                "review_count": place["review_count"],
                "price_level": place["price_level"],
                "business_status": place["business_status"],
            })

        compact_groups.append({
            "google_type": group["google_type"],
            "count": group["count"],
            "places": compact_places,
        })

    return json.dumps(
        {
            "analysis_type": "general_commercial_analysis",
            "project_business_types": [],
            "search_radius_m": radius_m,
            "discovered_business_groups": compact_groups,
            "task": (
                "Analyze the commercial activity represented by the "
                "discovered businesses. Identify notable business types, "
                "concentrations, diversity, and useful observations."
            ),
        },
        ensure_ascii=False,
        indent=2,
        default=str,
    )


def _run_general_commercial_analysis(
    groups: list[dict[str, Any]],
    radius_m: int,
    model: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Use the LLM to analyze general commercial activity.

    The LLM must not label businesses as competitors because no target
    project category has been specified.
    """

    system_prompt = """
You are analyzing local commercial activity using Google Places data.

There is NO specified target business or project category.

Your task:
- Identify notable commercial activity patterns.
- Describe the variety of business types in the area.
- Mention business types with relatively high representation.
- Point out observations that may be useful for later project selection.
- Use only the supplied data.

Important restrictions:
- Do NOT call any business a confirmed competitor.
- Do NOT decide whether a business competes with another business.
- Do NOT assume what project the user intends to build.
- Do NOT invent missing businesses, counts, ratings, or locations.
- Do NOT claim that a category is absent unless the supplied search data
  supports that conclusion. A discovery result is not proof of absence.
- Do NOT infer foot traffic, revenue, demand, market share, or profitability
  from Places listings alone.
- Be concise and distinguish direct observations from interpretations.

Return valid JSON only, using this structure:
{
  "overall_summary": "A concise summary of the observed commercial activity.",
  "observations": [
    {
      "observation": "A data-supported observation.",
      "basis": "The supplied data supporting this observation."
    }
  ],
  "notable_business_types": [
    {
      "google_type": "Google Places type",
      "count": 0,
      "reason": "Why this type is notable based on the data."
    }
  ],
  "limitations": [
    "Important limitations of the supplied data."
  ]
}

If there are no discovered businesses, say so clearly and do not invent
observations.
""".strip()

    user_prompt = _build_general_analysis_prompt(
        groups=groups,
        radius_m=radius_m,
    )

    started = time.perf_counter()

    usage = {
        "model": model,
        "input_tokens": 0,
        "output_tokens": 0,
        "seconds": 0.0,
        "cost_usd": 0.0,
        "cost_known": False,
        "calls": 1,
    }

    try:
        reply = chat(
            model=model,
            system=system_prompt,
            user=user_prompt,
            json_mode=True,
            temperature=0.2,
            max_tokens=2500,
        )

        response_text = _extract_reply_text(reply)
        analysis = _parse_json_response(response_text)

        usage["seconds"] = round(
            time.perf_counter() - started,
            3,
        )


        # Read token usage directly from LLMReply.
        usage["input_tokens"] = reply.input_tokens
        usage["output_tokens"] = reply.output_tokens
        usage["cost_usd"] = reply.cost_usd
        usage["cost_known"] = reply.cost_usd is not None

        return analysis, usage

    except (LLMError, ValueError, json.JSONDecodeError) as exc:
        usage["seconds"] = round(
            time.perf_counter() - started,
            3,
        )

        return {
            "overall_summary": (
                "General commercial analysis could not be generated. "
                "The discovered businesses are still available below."
            ),
            "observations": [],
            "notable_business_types": [],
            "limitations": [
                f"LLM analysis failed: {exc}"
            ],
        }, usage

    except Exception as exc:
        usage["seconds"] = round(
            time.perf_counter() - started,
            3,
        )

        return {
            "overall_summary": (
                "General commercial analysis could not be generated. "
                "The discovered businesses are still available below."
            ),
            "observations": [],
            "notable_business_types": [],
            "limitations": [
                f"Unexpected analysis error: {exc}"
            ],
        }, usage


def _build_general_summary(
    businesses: list[dict[str, Any]],
    radius_m: int,
    model: str,
) -> tuple[dict[str, Any], list[dict], list[dict], dict]:
    """Build a general commercial summary when no project type is known."""

    groups = _build_general_business_groups(
        businesses=businesses,
        radius_m=radius_m,
    )

    analysis, usage = _run_general_commercial_analysis(
        groups=groups,
        radius_m=radius_m,
        model=model,
    )

    total_businesses = sum(
        group["count"] for group in groups
    )

    summary = {
        "analysis_mode": "general_commercial_analysis",
        "target_business_types": [],
        "radius_m": radius_m,
        "radius_km": radius_m / 1000,
        "total_discovered_businesses": total_businesses,
        "business_type_count": len(groups),
        "business_groups": groups,
        "commercial_analysis": analysis,
        "classification_note": (
            "No target project category was provided. "
            "These are discovered local businesses, not confirmed competitors."
        ),
    }

    output_facts = [
        {
            "claim": "Discovered local businesses",
            "value": {
                "total_count": total_businesses,
                "business_type_count": len(groups),
                "groups": [
                    {
                        "google_type": group["google_type"],
                        "count": group["count"],
                        "place_ids": [
                            place["place_id"]
                            for place in group["places"]
                            if place.get("place_id")
                        ],
                    }
                    for group in groups
                ],
            },
            "type": "retrieved",
            "evidence": {
                "source": "Google Places discovery",
                "retrieved_at": None,
            },
        }
    ]

    observations = analysis.get("observations", [])

    if isinstance(observations, list) and observations:
        output_facts.append({
            "claim": "General commercial activity observations",
            "value": observations,
            "type": "expert",
            "evidence": {
                "source": (
                    "LLM analysis of discovered Google Places businesses"
                ),
                "retrieved_at": None,
            },
        })

    escalations = []

    if not total_businesses:
        escalations.append({
            "type": "no_businesses_discovered",
            "reason": (
                "No businesses were returned by discovery. "
                "This does not prove that the area has no commercial activity."
            ),
            "choices": [
                "Review discovery searches",
                "Keep the empty result",
            ],
        })

    if not analysis.get("observations") and total_businesses:
        escalations.append({
            "type": "general_commercial_analysis_incomplete",
            "reason": (
                "Businesses were discovered, but the LLM did not return "
                "usable general commercial observations."
            ),
            "choices": [
                "Retry general commercial analysis",
                "Keep the discovered business groups only",
            ],
        })

    return summary, output_facts, escalations, usage


# ---------------------------------------------------------------------
# Public summary function
# ---------------------------------------------------------------------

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
    Build competitor summaries or general commercial analysis.

    Specific mode:
        business_types contains one or more requested project categories.
        Use the existing classification results.

    General mode:
        business_types is empty.
        Group all discovered businesses by Google Places type and use
        the LLM for general commercial analysis, without competitor labels.
    """

    searches = searches or []

    if not business_types:
        summary, output_facts, escalations, usage = (
            _build_general_summary(
                businesses=businesses,
                radius_m=radius_m,
                model=model,
            )
        )

        return [summary], output_facts, escalations, usage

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

    for business_type in business_types:
        data = _build_category_data(
            classified_businesses=classified_businesses,
            business_type=business_type,
            radius_m=radius_m,
            searches=searches,
        )

        summaries.append(data)

        output_facts.append({
            "claim": f"Competitor list for {business_type}",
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
                "source": (
                    "Google Places discovery and competitor classification"
                ),
                "retrieved_at": None,
            },
        })

        if data["limitations"]:
            output_facts.append({
                "claim": f"Data limitations for {business_type}",
                "value": data["limitations"],
                "type": "computable",
                "evidence": {
                    "source": (
                        "Discovery and classification coverage records"
                    ),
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


# ---------------------------------------------------------------------
# Save report
# ---------------------------------------------------------------------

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
