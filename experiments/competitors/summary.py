
"""Generate a deterministic summary of discovered businesses and competitors."""

from typing import Any


def _business_key(business: dict[str, Any], index: int) -> str:
    """
    Return a stable key for counting businesses.

    Prefer place_id. If it is unavailable, use name and coordinates.
    The index is the final fallback to avoid merging unrelated records.
    """

    place_id = business.get("place_id")

    if place_id:
        return str(place_id)

    name = business.get("name")
    location = business.get("location") or {}

    latitude = (
        location.get("latitude")
        if isinstance(location, dict)
        else None
    )
    longitude = (
        location.get("longitude")
        if isinstance(location, dict)
        else None
    )

    if name and latitude is not None and longitude is not None:
        return f"{name}|{latitude}|{longitude}"

    return f"unknown_business_{index}"


def _get_classification_for_category(
    business: dict[str, Any],
    business_type: str,
) -> dict[str, Any] | None:
    """Find a business classification for one specific category."""

    for classification in business.get("classifications", []):
        if classification.get("business_type") == business_type:
            return classification

    return None


def _build_category_data(
    businesses: list[dict[str, Any]],
    ranked_businesses: list[dict[str, Any]],
    classified_businesses: list[dict[str, Any]],
    business_type: str,
    radius_m: int,
    category_field: str,
) -> dict[str, Any]:
    """Build deterministic data for one business category."""

    # ---------------------------------------------------------
    # 1. Count discovered businesses
    # ---------------------------------------------------------

    discovered = {}

    for index, business in enumerate(businesses):
        if business_type not in business.get(category_field, []):
            continue

        key = _business_key(business, index)
        discovered[key] = business

    # ---------------------------------------------------------
    # 2. Get ranked businesses
    # ---------------------------------------------------------

    ranked = {}

    for index, business in enumerate(ranked_businesses):
        if business_type not in business.get(category_field, []):
            continue

        key = _business_key(business, index)
        ranked[key] = business

    ranked_places = []

    for business in ranked.values():
        ranked_places.append({
            "place_id": business.get("place_id"),
            "name": business.get("name"),
            "rating": business.get("rating"),
            "review_count": business.get("review_count"),
            "distance_m": business.get("distance_m"),
        })

    # ---------------------------------------------------------
    # 3. Index classification results by place_id
    # ---------------------------------------------------------

    classifications_by_id = {}

    for business in classified_businesses:
        place_id = business.get("place_id")

        if not place_id:
            continue

        classifications_by_id[place_id] = business

    # ---------------------------------------------------------
    # 4. Count classification statuses for ranked businesses
    # ---------------------------------------------------------

    classification_counts = {
        "relevant": 0,
        "not_relevant": 0,
        "uncertain": 0,
        "unclassified": 0,
    }

    potential_competitors = {}

    for business in ranked.values():
        place_id = business.get("place_id")

        classified_business = (
            classifications_by_id.get(place_id)
            if place_id
            else None
        )

        classification = (
            _get_classification_for_category(
                classified_business,
                business_type,
            )
            if classified_business
            else None
        )

        if classification is None:
            classification_counts["unclassified"] += 1
            continue

        status = classification.get("status")

        if status not in {
            "relevant",
            "not_relevant",
            "uncertain",
        }:
            classification_counts["unclassified"] += 1
            continue

        classification_counts[status] += 1

        # Only relevant businesses become potential competitors.
        if status == "relevant" and place_id:
            potential_competitors[place_id] = {
                "place_id": place_id,
                "name": business.get("name"),
                "rating": business.get("rating"),
                "review_count": business.get("review_count"),
                "distance_m": business.get("distance_m"),
                "segment": classification.get("segment", "unknown"),
            }

    # ---------------------------------------------------------
    # 5. Return structured category data
    # ---------------------------------------------------------

    return {
        "business_type": business_type,
        "radius_m": radius_m,
        "total_found": len(discovered),
        "ranked_count": len(ranked),
        "ranked_places": ranked_places,
        "classification_counts": classification_counts,
        "potential_competitors": list(potential_competitors.values()),
    }


def _format_business_names(
    businesses: list[dict[str, Any]],
) -> str:
    """Format business names without inventing or changing them."""

    names = [
        business["name"]
        for business in businesses
        if isinstance(business.get("name"), str)
        and business["name"].strip()
    ]

    return ", ".join(names)


def _build_summary(category_data: dict[str, Any]) -> str:
    """Build the final summary using only Python-calculated data."""

    business_type = category_data["business_type"]
    radius_m = category_data["radius_m"]
    total_found = category_data["total_found"]
    ranked_count = category_data["ranked_count"]

    ranked_places = category_data["ranked_places"]
    potential_competitors = category_data["potential_competitors"]
    classification_counts = category_data["classification_counts"]

    # ---------------------------------------------------------
    # 1. Discovered businesses
    # ---------------------------------------------------------

    if total_found == 0:
        summary = (
            f"Google Places returned no {business_type} "
            f"within {radius_m} meters of the site."
        )
    else:
        summary = (
            f"Google Places returned {total_found} {business_type} "
            f"within {radius_m} meters of the site."
        )

    # ---------------------------------------------------------
    # 2. Ranked businesses
    # ---------------------------------------------------------

    summary += f" The ranking contains {ranked_count} businesses."

    ranked_names = _format_business_names(ranked_places)

    if ranked_names:
        summary += f" Ranked places include: {ranked_names}."

    # ---------------------------------------------------------
    # 3. Classification status
    # ---------------------------------------------------------

    relevant_count = classification_counts["relevant"]
    not_relevant_count = classification_counts["not_relevant"]
    uncertain_count = classification_counts["uncertain"]
    unclassified_count = classification_counts["unclassified"]

    summary += (
        " Classification results for the ranked businesses: "
        f"{relevant_count} relevant, "
        f"{not_relevant_count} not relevant, "
        f"{uncertain_count} uncertain, "
        f"{unclassified_count} unclassified."
    )

    # ---------------------------------------------------------
    # 4. Potential competitors
    # ---------------------------------------------------------

    competitor_names = _format_business_names(potential_competitors)

    if competitor_names:
        summary += (
            f" Potential competitors identified: {competitor_names}."
        )
    elif unclassified_count > 0:
        summary += (
            " No potential competitors were confirmed among the "
            "classified results, and some ranked businesses remain "
            "unclassified."
        )
    else:
        summary += (
            " No businesses in the ranked results were classified "
            "as relevant competitors."
        )

    return summary


def summarize_competitors(
    businesses: list[dict[str, Any]],
    ranked_businesses: list[dict[str, Any]],
    classified_businesses: list[dict[str, Any]],
    business_types: list[str],
    radius_m: int,
    model: str,
    prompt: str,
    exploratory_mode: bool = False,
) -> tuple[list[dict], list[dict], list[dict], dict]:
    """
    Build deterministic competitor summaries.

    Python is responsible for:
    - Counting discovered businesses.
    - Selecting ranked businesses.
    - Counting classification statuses.
    - Selecting potential competitors.
    - Building the final summary text.

    The model and prompt arguments are retained for compatibility
    with the existing run.py call.
    """

    category_field = (
        "discovery_categories"
        if exploratory_mode
        else "requested_categories"
    )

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

    # ---------------------------------------------------------
    # 1. Build deterministic data for every category
    # ---------------------------------------------------------

    for business_type in business_types:
        data = _build_category_data(
            businesses=businesses,
            ranked_businesses=ranked_businesses,
            classified_businesses=classified_businesses,
            business_type=business_type,
            radius_m=radius_m,
            category_field=category_field,
        )

        # -----------------------------------------------------
        # 2. Build the summary using Python only
        # -----------------------------------------------------

        summary_text = _build_summary(data)

        summary = {
            **data,
            "summary": summary_text,
        }

        summaries.append(summary)

        # -----------------------------------------------------
        # 3. Create a computable fact
        # -----------------------------------------------------

        output_facts.append({
            "claim": (
                f"Nearby business landscape for {business_type}"
            ),
            "value": summary,
            "type": "computable",
            "evidence": {
                "source": (
                    "Google Places discovery results, ranking results, "
                    "and competitor classification results. "
                    "Counts and summary generated deterministically "
                    "by Python."
                ),
                "retrieved_at": None,
            },
        })

        # -----------------------------------------------------
        # 4. Escalate incomplete classification coverage
        # -----------------------------------------------------

        unclassified_count = data["classification_counts"]["unclassified"]

        if unclassified_count > 0:
            escalations.append({
                "type": "incomplete_competitor_classification",
                "business_type": business_type,
                "reason": (
                    f"{unclassified_count} ranked businesses for "
                    f"{business_type} have no valid classification."
                ),
                "message": (
                    "The competitor summary includes only businesses "
                    "that were successfully classified as relevant."
                ),
                "choices": [
                    "Retry classification",
                    "Keep the available results",
                ],
            })

    # ---------------------------------------------------------
    # 5. Return results
    # ---------------------------------------------------------

    return summaries, output_facts, escalations, usage
