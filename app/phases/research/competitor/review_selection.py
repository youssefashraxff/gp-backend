"""Select businesses that qualify for review research."""

import math
from typing import Any, TypedDict


MIN_RATING = 3.0


def select_review_candidates(
    inventory: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Keep operational businesses with a rating strictly above 3.0."""

    selected = []

    rejected_status = 0
    rejected_rating = 0

    for business in inventory:

        # Filter 1: Only operational businesses.
        status = str(
            business.get("business_status") or ""
        ).strip().upper()

        if status != "OPERATIONAL":
            rejected_status += 1
            continue

        # Filter 2: Rating must be greater than 3.0.
        raw_rating = business.get("rating")

        try:
            rating = float(raw_rating) if raw_rating is not None else math.nan
        except (TypeError, ValueError):
            rejected_rating += 1
            continue

        if not math.isfinite(rating) or rating <= MIN_RATING:
            rejected_rating += 1
            continue

        selected.append(business)

    summary = {
        "total_inventory": len(inventory),
        "selected": len(selected),
        "rejected_status": rejected_status,
        "rejected_rating": rejected_rating,
    }

    return selected, summary


class ReviewSelectionState(TypedDict, total=False):
    """The part of the competitor graph state this node reads."""

    inventory: list[dict[str, Any]]


async def review_selection_node(
    state: ReviewSelectionState,
) -> dict[str, Any]:
    """Select eligible businesses from the complete inventory."""

    inventory = state.get("inventory", [])

    candidates, summary = select_review_candidates(inventory)

    print("\n========== REVIEW SELECTION ==========")
    print(f"Businesses in inventory: {summary['total_inventory']}")
    print(f"Selected for reviews: {summary['selected']}")
    print(f"Rejected (not operational): {summary['rejected_status']}")
    print(f"Rejected (rating <= 3 or unavailable): {summary['rejected_rating']}")

    return {
        "review_candidates": candidates,
        "review_selection_summary": summary,
    }
