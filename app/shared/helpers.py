
"""Shared helper functions."""

import math
from typing import Any


def ask(
    question: str,
    reason: str,
    choices: list[str],
) -> dict[str, Any]:
    """Create an escalation requiring human input."""
    return {
        "question": question,
        "reason": reason,
        "choices": choices,
    }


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
