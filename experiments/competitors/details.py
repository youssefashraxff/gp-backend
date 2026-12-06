
"""Fetch detailed information for discovered competitor businesses."""

from typing import Any

from app.shared.tools.base import ToolRun
from app.shared.tools.places import place_details


DETAIL_FIELDS = (
    "rating",
    "review_count",
    "price_level",
    "opening_hours",
    "business_status",
    "reviews",
)


def ask(
    question: str,
    reason: str,
    choices: list[str],
) -> dict[str, Any]:
    """Create an escalation when a decision or clarification is needed."""

    return {
        "question": question,
        "reason": reason,
        "choices": choices,
    }


def keep_existing_value(
    details: dict[str, Any],
    business: dict[str, Any],
    field: str,
) -> Any:
    """Use the details value when available; otherwise keep discovery data."""

    value = details.get(field)

    if value is not None:
        return value

    return business.get(field)


async def enrich_competitors(
    businesses: list[dict[str, Any]],
    run: ToolRun,
) -> tuple[
    list[dict],
    list[dict],
    list[dict],
    list[dict],
]:
    """
    Fetch Place Details for discovered competitor businesses.

    Each unique place_id is enriched only once.
    Businesses without successful details keep their discovery data.
    """

    enriched_businesses = []
    facts = []
    escalations = []

    # Cache successful details responses by place_id.
    details_cache: dict[str, dict[str, Any]] = {}

    for business in businesses:
        place_id = business.get("place_id")

        # Place Details requires a valid place_id.
        if not place_id:
            enriched_businesses.append(business)

            escalations.append(
                ask(
                    question=(
                        f"Could not retrieve details for "
                        f"{business.get('name', 'Unknown business')}."
                    ),
                    reason=(
                        "The business has no Google Places place_id."
                    ),
                    choices=[
                        "Retry discovery",
                        "Keep the business with basic information",
                    ],
                )
            )
            continue

        details_result = None

        # Reuse previously retrieved details.
        if place_id in details_cache:
            details = details_cache[place_id]

        else:
            try:
                details_result = await run.call(
                    place_details,
                    place_id=place_id,
                )

            except Exception as exc:
                enriched_businesses.append(business)

                escalations.append(
                    ask(
                        question=(
                            f"Could not retrieve details for "
                            f"{business.get('name', place_id)}."
                        ),
                        reason=str(exc),
                        choices=[
                            "Keep the business with basic information",
                            "Retry the request",
                        ],
                    )
                )
                continue

            if details_result.status == "error":
                enriched_businesses.append(business)

                escalations.append(
                    ask(
                        question=(
                            f"Could not retrieve details for "
                            f"{business.get('name', place_id)}."
                        ),
                        reason=(
                            details_result.error
                            or "Google Places details request failed."
                        ),
                        choices=[
                            "Keep the business with basic information",
                            "Retry the request",
                        ],
                    )
                )
                continue

            details = details_result.data or {}

            if not isinstance(details, dict) or not details:
                enriched_businesses.append(business)

                escalations.append(
                    ask(
                        question=(
                            f"No details were returned for "
                            f"{business.get('name', place_id)}."
                        ),
                        reason=(
                            "The business was discovered, but its "
                            "Place Details response was empty."
                        ),
                        choices=[
                            "Keep the business with basic information",
                            "Exclude this business",
                        ],
                    )
                )
                continue

            details_cache[place_id] = details

        # Merge details without overwriting existing values with None.
        enriched_business = dict(business)

        for field in DETAIL_FIELDS:
            value = keep_existing_value(
                details,
                business,
                field,
            )

            if value is not None:
                enriched_business[field] = value

        enriched_businesses.append(enriched_business)

        # Record a fact only when a new Details request was made.
        if details_result is not None:
            facts.append(
                {
                    "claim": (
                        f"Retrieved details for "
                        f"{business.get('name', place_id)}"
                    ),
                    "value": {
                        "place_id": place_id,
                        "name": business.get("name"),
                        "rating": enriched_business.get("rating"),
                        "review_count": enriched_business.get("review_count"),
                        "price_level": enriched_business.get("price_level"),
                        "opening_hours": enriched_business.get("opening_hours"),
                        "business_status": enriched_business.get(
                            "business_status"
                        ),
                    },
                    "type": "retrieved",
                    "evidence": {
                        "source": details_result.source,
                        "retrieved_at": details_result.retrieved_at,
                    },
                }
            )

    return enriched_businesses, facts, escalations, run.log
