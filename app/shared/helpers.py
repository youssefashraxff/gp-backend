
"""Shared helper functions."""

import math
from typing import Any


def ask(
    question: str,
    reason: str,
    choices: list[str],
    *,
    field: str | None = None,
    human_only: bool = False,
) -> dict[str, Any]:
    """Create an escalation requiring human input.

    `field`: the agent's key for the question (e.g. "zoning", "cafe_search"). It is REQUIRED to
    escalate through the shared module (app/shared/hitl/escalation.py): it is saved in the
    escalations table, should_escalate() decides and logs by it, and the expert-answer store
    finds earlier answers by it. It is optional here only so existing callers keep working
    until they add it.
    `human_only`: no public source can ever answer it (e.g. zoning), so it is always asked."""
    item: dict[str, Any] = {"question": question, "reason": reason, "choices": choices}
    if field is not None:
        item = {"field": field, **item, "human_only": human_only}
    elif human_only:
        item["human_only"] = True
    return item


def haversine_m(
    lat1: float,
    lng1: float,
    lat2: float,
    lng2: float,
) -> float:
    """Calculate straight-line distance between coordinates in meters."""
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
