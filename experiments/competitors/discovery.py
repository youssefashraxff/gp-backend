
"""Discover nearby competitors using Google Places."""

from typing import Any

from app.shared.tools.base import ToolRun
from app.shared.tools.places import places_nearby


# Used when the user specifies business categories.
# Each Google Places type is searched in a separate request.
CATEGORY_TYPES = {
    # Food & Drinks
    "restaurant": [
        "restaurant",
        "fast_food_restaurant",
    ],
    "cafe": [
        "cafe",
        "coffee_shop",
        "bakery",
    ],
    "supermarket": [
        "supermarket",
        "grocery_store",
        "convenience_store",
    ],

    # Retail
    "shopping": [
        "shopping_mall",
        "department_store",
        "clothing_store",
        "convenience_store",
        "supermarket",
    ],

    # Sports
    "sports": [
        "sports_complex",
        "sports_club",
        "gym",
        "stadium",
        "soccer_field",
        "tennis_court",
    ],

    # Healthcare
    "medical": [
        "hospital",
        "doctor",
        "dentist",
        "pharmacy",
        "drugstore",
    ],

    # Entertainment
    "kids activities": [
        "amusement_center",
        "amusement_park",
        "indoor_playground",
        "video_arcade",
        "bowling_alley",
    ],

    # Work
    "coworking": [
        "coworking_space",
        "business_center",
    ],
}


# Used when the user does NOT specify business categories.
# Each Google Places type is searched separately.
# The value is the category name used by the classification agent.

EXPLORATORY_TYPES = {
    # Food & Drinks
    "restaurant": "restaurant",
    "cafe": "cafe",
    "bakery": "bakery",
    "bar": "bar",
    "fast_food_restaurant": "fast food restaurant",

    # Retail
    "shopping_mall": "shopping mall",
    "department_store": "department store",
    "clothing_store": "clothing store",
    "supermarket": "supermarket",
    "grocery_store": "grocery store",
    "convenience_store": "convenience store",

    # Healthcare
    "pharmacy": "pharmacy",
    "hospital": "hospital",
    "doctor": "medical clinic",
    "dentist": "dental clinic",

    # Sports & Entertainment
    "gym": "gym",
    "sports_complex": "sports complex",
    "movie_theater": "movie theater",
    "amusement_center": "amusement center",
    "video_arcade": "video arcade",
    "bowling_alley": "bowling alley",
    "indoor_playground": "indoor playground",

    # Hospitality
    "hotel": "hotel",

    # Automotive
    "gas_station": "gas station",
    "car_repair": "car repair",
    "car_wash": "car wash",

    # Personal Care
    "beauty_salon": "beauty salon",
    "hair_care": "hair salon",
    "spa": "spa",

    # Work & Education
    "coworking_space": "coworking space",
    "school": "school",
    "university": "university",

    # Financial Services
    "bank": "bank",
    "atm": "ATM",

    # Outdoor & Tourism
    "park": "park",
    "tourist_attraction": "tourist attraction",
}


def ask(question: str, reason: str, choices: list[str]) -> dict[str, Any]:
    """Create an escalation when a decision or clarification is needed."""
    return {
        "question": question,
        "reason": reason,
        "choices": choices,
    }


async def discover_competitors(
    lat: float,
    lng: float,
    radius_m: int,
    business_types: list[str],
    run: ToolRun,
) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """
    Discover nearby businesses.

    If business_types is provided:
        Search the Google Places types mapped to requested categories.
        Each type is searched separately.

    If business_types is empty:
        Search individual business types for exploratory discovery.

    Businesses are deduplicated using their Google Places place_id.
    Fallback IDs are used only for deduplication when place_id is missing.
    """

    businesses_by_id: dict[str, dict[str, Any]] = {}
    facts: list[dict[str, Any]] = []
    escalations: list[dict[str, Any]] = []
    missing_place_ids: dict[str, dict[str, Any]] = {}

    exploratory_mode = not business_types

    # 1. Prepare individual searches.
    # Each tuple contains: (category, google_type).

    if exploratory_mode:
        searches = [
            (category, google_type)
            for google_type, category in EXPLORATORY_TYPES.items()
        ]

    else:
        searches = []

        for category in business_types:
            normalized_category = category.strip().lower()
            google_types = CATEGORY_TYPES.get(normalized_category)

            if not google_types:
                escalations.append(
                    ask(
                        f"How should we search for {category}?",
                        "No Google Places type mapping is configured for this category.",
                        [
                            "Add a Google Places type mapping",
                            "Provide alternative search terms",
                        ],
                    )
                )
                continue

            # One request per Google Places type.
            for google_type in google_types:
                searches.append((category, google_type))

    # 2. Execute searches separately.
    for category, google_type in searches:

        search_result = await run.call(
            places_nearby,
            lat=lat,
            lng=lng,
            radius_m=radius_m,
            types=[google_type],
        )

        # Handle API errors.
        if search_result.status == "error":
            escalations.append(
                ask(
                    f"Could we retrieve nearby businesses in {category} "
                    f"using Google type {google_type}?",
                    search_result.error,
                    [
                        "Retry the Google Places search",
                        "Review API configuration",
                    ],
                )
            )
            continue

        places = search_result.data or []

        # 3. Merge businesses and deduplicate by place_id.
        for place in places:
            place_id = place.get("place_id")

            if not place_id:
                fallback_id = (
                    f"{place.get('name')}|"
                    f"{place.get('lat')}|"
                    f"{place.get('lng')}"
                )

                missing_place_ids[fallback_id] = {
                    "name": place.get("name"),
                    "address": place.get("address"),
                    "category": category,
                }

                unique_id = fallback_id

            else:
                unique_id = place_id

            if unique_id not in businesses_by_id:
                businesses_by_id[unique_id] = {
                    **place,
                    "requested_categories": [],
                    "discovery_categories": [],
                    "discovered_google_types": [],
                }

            business = businesses_by_id[unique_id]

            # Track the categories and Google types that discovered this place.
            if exploratory_mode:
                if category not in business["discovery_categories"]:
                    business["discovery_categories"].append(category)

            else:
                if category not in business["requested_categories"]:
                    business["requested_categories"].append(category)

            if google_type not in business["discovered_google_types"]:
                business["discovered_google_types"].append(google_type)

        # 4. Build a readable list of businesses for this search.
        discovered_businesses = [
            {
                "name": place.get("name"),
                "place_id": place.get("place_id"),
                "category": category,
                "google_type": google_type,
                "address": place.get("address"),
                "rating": place.get("rating"),
            }
            for place in places
        ]

        # 5. Record evidence for this individual search.
        facts.append(
            {
                "claim": (
                    f"Google Places returned {len(places)} businesses "
                    f"for {category} using type {google_type} "
                    f"within {radius_m} m"
                ),
                "value": {
                    "category": category,
                    "google_type": google_type,
                    "count": len(places),
                    "businesses": discovered_businesses,
                    "search_radius_m": radius_m,
                    "exploratory_search": exploratory_mode,
                },
                "type": "retrieved",
                "evidence": {
                    "source": search_result.source,
                    "retrieved_at": search_result.retrieved_at,
                },
            }
        )

        # 6. Handle empty results.
        # In exploratory mode, empty individual types are expected.
        if not places and not exploratory_mode:
            escalations.append(
                ask(
                    f"Could the search for {category} using "
                    f"{google_type} be incomplete?",
                    "Google Places returned zero results for this type. "
                    "This does not prove that no such businesses exist "
                    "in the area.",
                    [
                        "Accept the empty result as incomplete data",
                        "Increase the search radius",
                        "Review the Google Places type mapping",
                    ],
                )
            )

        # 7. Handle the 20-result limit for each individual search.
        if search_result.capped:
            escalations.append(
                ask(
                    f"Could there be more businesses in {category} "
                    f"using type {google_type} nearby?",
                    "Google Places returned its maximum of 20 results. "
                    "The discovered list may be incomplete.",
                    [
                        "Accept the returned results",
                        "Split the search area into smaller searches",
                    ],
                )
            )

    # 8. Escalate businesses without a real Google Places place_id.
    if missing_place_ids:
        escalations.append(
            ask(
                "Can we verify the identity of businesses missing a Google Places place_id?",
                (
                    f"{len(missing_place_ids)} unique businesses were returned "
                    "without a place_id. Fallback IDs were used for "
                    "deduplication, but these businesses cannot safely proceed "
                    "through ID-dependent enrichment."
                ),
                [
                    "Retry Google Places retrieval",
                    "Verify the businesses using their names and addresses",
                    "Exclude unverified businesses from downstream processing",
                ],
            )
        )

    return (
        list(businesses_by_id.values()),
        facts,
        escalations,
        run.log,
    )
