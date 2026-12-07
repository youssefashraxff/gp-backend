
"""Google Places search tool used by the competitor discovery agent."""

import json
import math
from typing import Any

from langchain_core.tools import StructuredTool

from app.shared.tools.base import ToolRun
from app.shared.tools.places import places_nearby

from .config import (
    BUSINESS_CATEGORIES,
    BROAD_GOOGLE_TYPE_CANDIDATES,
    MAX_SEARCH_RADIUS_M,
    MIN_SEARCH_RADIUS_M,
)
from .radius import ask


def haversine_m(
    lat1: float,
    lng1: float,
    lat2: float,
    lng2: float,
) -> float:
    """Calculate straight-line distance between two coordinates in meters."""
    earth_radius_m = 6_371_000

    lat1_rad = math.radians(lat1)
    lat2_rad = math.radians(lat2)
    delta_lat = math.radians(lat2 - lat1)
    delta_lng = math.radians(lng2 - lng1)

    a = (
        math.sin(delta_lat / 2) ** 2
        + math.cos(lat1_rad)
        * math.cos(lat2_rad)
        * math.sin(delta_lng / 2) ** 2
    )

    return 2 * earth_radius_m * math.asin(math.sqrt(a))


def allowed_google_types() -> set[str]:
    """Return all Google Places types supported by competitor configuration."""
    types = set(BROAD_GOOGLE_TYPE_CANDIDATES)

    for category in BUSINESS_CATEGORIES.values():
        types.update(category["google_types"])

    return types


def validate_search(
    google_type: str,
    lat: float,
    lng: float,
    radius_m: float,
    site_lat: float,
    site_lng: float,
    max_radius_m: float,
) -> str | None:
    """Validate a search request and keep its circle inside the site radius."""

    if google_type not in allowed_google_types():
        return f"Unsupported Google Places type: {google_type}"

    values = [lat, lng, radius_m, site_lat, site_lng, max_radius_m]

    if not all(math.isfinite(value) for value in values):
        return "Coordinates and radius must be finite numbers."

    if not (-90 <= lat <= 90 and -90 <= site_lat <= 90):
        return "Latitude must be between -90 and 90."

    if not (-180 <= lng <= 180 and -180 <= site_lng <= 180):
        return "Longitude must be between -180 and 180."

    if radius_m < MIN_SEARCH_RADIUS_M:
        return f"Search radius must be at least {MIN_SEARCH_RADIUS_M} m."

    if radius_m > MAX_SEARCH_RADIUS_M:
        return f"Search radius cannot exceed {MAX_SEARCH_RADIUS_M} m."

    if radius_m > max_radius_m:
        return (
            f"Search radius ({radius_m:.0f} m) exceeds the maximum "
            f"site search radius ({max_radius_m:.0f} m)."
        )

    distance_from_site = haversine_m(
        site_lat, site_lng, lat, lng
    )

    if distance_from_site + radius_m > max_radius_m + 1:
        return (
            "The requested search circle extends outside the allowed "
            f"site search area. Distance from site: {distance_from_site:.0f} m; "
            f"search radius: {radius_m:.0f} m; maximum site radius: "
            f"{max_radius_m:.0f} m."
        )

    return None


def build_places_tool(
    site_lat: float,
    site_lng: float,
    max_radius_m: int,
    run: ToolRun,
) -> tuple[
    list[StructuredTool],
    dict[str, dict[str, Any]],
    list[dict[str, Any]],
    list[Any],
]:
    """Build the Places tool and collect businesses, facts and escalations."""

    businesses: dict[str, dict[str, Any]] = {}
    escalations: list[dict[str, Any]] = []
    facts = []

    # Explicitly reject duplicate searches within this discovery run.
    seen_searches: set[tuple[str, float, float, float]] = set()

    async def search_nearby_places(
        google_type: str,
        lat: float,
        lng: float,
        radius_m: float,
    ) -> tuple[str, dict[str, Any]]:
        """Search Google Places for one type around a coordinate."""

        if google_type not in allowed_google_types():
            escalations.append(
                ask(
                    f"How should we search for {google_type} businesses?",
                    f"{google_type} is not mapped to a supported Google Places type.",
                    [
                        "Map it to another Google Places type",
                        "Use another data source",
                        "Confirm manually",
                    ],
                )
            )
            return (
                json.dumps({
                    "google_type": google_type,
                    "message": "Unsupported business type. Escalation recorded.",
                }, ensure_ascii=False),
                {},
            )

        error = validate_search(
            google_type=google_type,
            lat=lat,
            lng=lng,
            radius_m=radius_m,
            site_lat=site_lat,
            site_lng=site_lng,
            max_radius_m=max_radius_m,
        )

        if error:
            return json.dumps({"error": error}, ensure_ascii=False), {}

        signature = (
            google_type,
            round(lat, 7),
            round(lng, 7),
            round(radius_m, 2),
        )

        if signature in seen_searches:
            return (
                json.dumps({
                    "google_type": google_type,
                    "message": "This exact search was already performed. Choose a different search area or type.",
                }, ensure_ascii=False),
                {},
            )

        seen_searches.add(signature)

        search_result = await run.call(
            places_nearby,
            lat=lat,
            lng=lng,
            radius_m=radius_m,
            types=[google_type],
        )

        if search_result.status == "error":
            escalations.append(
                ask(
                    f"Can we retrieve nearby {google_type} businesses?",
                    search_result.error or "Google Places search failed.",
                    [
                        "Retry the search",
                        "Use another data source",
                        "Confirm manually",
                    ],
                )
            )
            return (
                json.dumps({
                    "google_type": google_type,
                    "message": "Google Places search failed. Escalation recorded.",
                }, ensure_ascii=False),
                {},
            )

        if search_result.status == "empty":
            escalations.append(
                ask(
                    f"Can we confirm whether {google_type} businesses exist in this area?",
                    (
                        f"Google Places returned no results for {google_type}. "
                        "This does not prove that no such businesses exist."
                    ),
                    [
                        "Try another search area",
                        "Check another data source",
                        "Confirm manually",
                    ],
                )
            )
            return (
                json.dumps({
                    "google_type": google_type,
                    "message": "No businesses were returned. This is not proof of absence.",
                    "capped": search_result.capped,
                }, ensure_ascii=False),
                {},
            )

        new_businesses = []
        skipped_count = 0

        for place in search_result.data:
            place_id = place.get("place_id")
            place_lat = place.get("lat")
            place_lng = place.get("lng")

            if (
                not place_id
                or place_lat is None
                or place_lng is None
            ):
                skipped_count += 1
                continue

            distance_m = haversine_m(
                site_lat,
                site_lng,
                place_lat,
                place_lng,
            )

            # Do not accept a result outside the selected site radius.
            if distance_m > max_radius_m + 1:
                skipped_count += 1
                continue

            if place_id in businesses:
                continue

            business = {
                **place,
                "distance_from_site_m": round(distance_m),
                "discovered_with_type": google_type,
            }

            businesses[place_id] = business
            new_businesses.append(business)

            facts.append(
                search_result.fact(
                    label=f"Competitor discovered: {place.get('name') or place_id}.",
                    value={
                        "place_id": place_id,
                        "name": place.get("name"),
                        "primary_type": place.get("primary_type"),
                        "address": place.get("address"),
                        "rating": place.get("rating"),
                        "review_count": place.get("review_count"),
                        "distance_from_site_m": round(distance_m),
                        "discovered_with_type": google_type,
                    },
                )
            )

        if skipped_count:
            escalations.append(
                ask(
                    f"Can we verify all returned {google_type} businesses?",
                    (
                        f"{skipped_count} returned result(s) were skipped because "
                        "they lacked a place ID or coordinates, or were outside "
                        "the allowed site radius."
                    ),
                    [
                        "Retry with another search",
                        "Check another data source",
                        "Verify the businesses manually",
                    ],
                )
            )

        coverage_note = None
        if search_result.capped:
            coverage_note = (
                "The provider returned its maximum of 20 results. "
                "Coverage may be incomplete. Search smaller circles in "
                "different parts of the allowed area to find more businesses."
            )

        content = {
            "google_type": google_type,
            "search_center": {"lat": lat, "lng": lng},
            "search_radius_m": radius_m,
            "new_businesses_count": len(new_businesses),
            "total_unique_businesses": len(businesses),
            "capped": search_result.capped,
            "coverage_note": coverage_note,
            "skipped_results": skipped_count,
            "message": (
                "Search completed. Use smaller, non-identical search circles "
                "if coverage was capped."
                if search_result.capped
                else "Search completed."
            ),
        }

        # Full business records stay in the artifact/state, not in the LLM context.
        artifact = {
            "businesses": new_businesses,
            "facts": facts[-len(new_businesses):] if new_businesses else [],
        }

        return json.dumps(content, ensure_ascii=False), artifact

    tool = StructuredTool.from_function(
        coroutine=search_nearby_places,
        name="search_nearby_places",
        description=(
            "Search Google Places for one business type around a coordinate. "
            "The entire search circle must stay inside the maximum site search "
            "radius. Do not repeat identical searches. If results are capped, "
            "search smaller circles in different parts of the allowed area."
        ),
        response_format="content_and_artifact",
    )

    return [tool], businesses, escalations, facts
