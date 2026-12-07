
"""Build a complete inventory of discovered competitors."""

from typing import Any


def build_inventory(
    businesses: list[dict[str, Any]],
    classifications: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Attach business-type classifications to every discovered business."""

    classification_map = {
        item["place_id"]: item.get("classifications", [])
        for item in classifications
        if item.get("place_id")
    }

    inventory = []

    for business in businesses:
        place_id = business.get("place_id")

        inventory.append({
            **business,
            "classifications": classification_map.get(place_id, []),
        })

    return inventory
