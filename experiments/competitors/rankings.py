
"""Rank discovered businesses and select the top N per category."""

from math import asin, cos, radians, sin, sqrt
from typing import Any


TOP_N = 10
PRIOR_RATING = 4.0
PRIOR_REVIEWS = 50


def calculate_distance_m(
    lat1: float,
    lng1: float,
    lat2: float,
    lng2: float,
) -> float:
    """Calculate the distance between two coordinates in meters."""

    earth_radius_m = 6_371_000

    lat1, lng1, lat2, lng2 = map(
        radians,
        [lat1, lng1, lat2, lng2],
    )

    dlat = lat2 - lat1
    dlng = lng2 - lng1

    a = (
        sin(dlat / 2) ** 2
        + cos(lat1) * cos(lat2) * sin(dlng / 2) ** 2
    )

    return 2 * earth_radius_m * asin(sqrt(a))


def calculate_quality_score(business: dict[str, Any]) -> float:
    """Calculate a Bayesian rating score using rating and review count."""

    rating = business.get("rating")

    if rating is None:
        return 0.0

    review_count = max(0, int(business.get("review_count") or 0))

    score = (
        review_count / (review_count + PRIOR_REVIEWS) * float(rating)
        + PRIOR_REVIEWS / (review_count + PRIOR_REVIEWS) * PRIOR_RATING
    )

    return round(score, 4)


def rank_competitors(
    businesses: list[dict[str, Any]],
    site_lat: float,
    site_lng: float,
    top_n: int = TOP_N,
    exploratory_mode: bool = False,
) -> list[dict[str, Any]]:
    """
    Select the top N businesses per category.

    A business is retained only with the categories for which
    it qualified in the top N.
    """

    if top_n <= 0:
        raise ValueError("top_n must be greater than zero")

    category_field = (
        "discovery_categories"
        if exploratory_mode
        else "requested_categories"
    )

    candidates_by_category: dict[str, list[dict[str, Any]]] = {}

    # Group businesses by category.
    for business in businesses:
        for category in business.get(category_field, []):
            candidates_by_category.setdefault(category, []).append(business)

    # Store selected businesses and the categories they qualified for.
    selected: dict[str, dict[str, Any]] = {}

    for category, candidates in candidates_by_category.items():
        scored = []

        for business in candidates:
            candidate = dict(business)

            candidate["ranking_score"] = calculate_quality_score(candidate)

            lat = candidate.get("lat")
            lng = candidate.get("lng")

            if lat is not None and lng is not None:
                candidate["distance_m"] = calculate_distance_m(
                    site_lat,
                    site_lng,
                    float(lat),
                    float(lng),
                )
            else:
                candidate["distance_m"] = float("inf")

            scored.append(candidate)

        # Highest quality score first; distance breaks ties.
        scored.sort(
            key=lambda item: (
                -item["ranking_score"],
                item["distance_m"],
            )
        )

        for business in scored[:top_n]:
            place_id = business.get("place_id")

            unique_id = place_id or (
                f"{business.get('name')}|"
                f"{business.get('lat')}|"
                f"{business.get('lng')}"
            )

            if unique_id not in selected:
                selected[unique_id] = {
                    **business,
                    category_field: [],
                }

            selected_business = selected[unique_id]

            if category not in selected_business[category_field]:
                selected_business[category_field].append(category)

    return list(selected.values())
