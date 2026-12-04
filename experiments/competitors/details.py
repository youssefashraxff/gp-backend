
"""Fetch detailed information for discovered competitor businesses."""

from typing import Any

from app.shared.tools.base import ToolRun
from app.shared.tools.places import place_details


def ask(question: str, reason: str, choices: list[str]) -> dict:
    """Create an escalation when a decision or clarification is needed."""
    return {
        "question": question,
        "reason": reason,
        "choices": choices,
    }


def keep_existing_value(details: dict, business: dict, field: str) -> Any:
    """Use the details value when available; otherwise keep discovery data."""
    value = details.get(field)

    if value is not None:
        return value

    return business.get(field)


async def enrich_competitors(
    businesses: list[dict[str, Any]],
    run: ToolRun,
) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """
    Fetch Place Details for discovered businesses.

    Each unique place_id is enriched only once.
    Businesses without successful details keep their discovery data.
    """

    enriched_businesses = []
    facts = []
    escalations = []

    # Store details already fetched for each place_id.
    details_cache = {}

    for business in businesses:
        place_id = business.get("place_id")

        # Place Details requires a real place_id.
        # Discovery already creates an escalation for missing place_ids.
        if not place_id:
            enriched_businesses.append(business)
            continue

        # Reuse details if this place was already processed.
        if place_id in details_cache:
            details = details_cache[place_id]
            details_result = None

        else:
            details_result = await run.call(
                place_details,
                place_id=place_id,
            )

            if details_result.status == "error":
                enriched_businesses.append(business)

                escalations.append(
                    ask(
                        question=(
                            f"Could not retrieve details for "
                            f"{business.get('name', place_id)}. What should we do?"
                        ),
                        reason=details_result.error,
                        choices=[
                            "Keep the business with its basic information",
                            "Retry the request",
                        ],
                    )
                )
                continue

            details = details_result.data or {}

            if not details:
                enriched_businesses.append(business)

                escalations.append(
                    ask(
                        question=(
                            f"No details were returned for "
                            f"{business.get('name', place_id)}. What should we do?"
                        ),
                        reason=(
                            "The business was discovered, but its "
                            "Place Details response was empty."
                        ),
                        choices=[
                            "Keep the business with its basic information",
                            "Exclude this business",
                        ],
                    )
                )
                continue

            details_cache[place_id] = details

        # Merge details without overwriting discovery information.
        enriched_business = {
            **business,
            "rating": keep_existing_value(details, business, "rating"),
            "review_count": keep_existing_value(details, business, "review_count"),
            "price_level": keep_existing_value(details, business, "price_level"),
            "opening_hours": keep_existing_value(details, business, "opening_hours"),
            "business_status": keep_existing_value(details, business, "business_status"),
            "reviews": details.get("reviews") or business.get("reviews", []),
        }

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
                        "business_status": enriched_business.get("business_status"),
                    },
                    "type": "retrieved",
                    "evidence": {
                        "source": details_result.source,
                        "retrieved_at": details_result.retrieved_at,
                    },
                }
            )

    return enriched_businesses, facts, escalations, run.log
