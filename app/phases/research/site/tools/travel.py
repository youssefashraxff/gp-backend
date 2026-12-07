"""Drive times from the pin to major places, with the shared Google Routes tool."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta

from app.phases.research.site.tools.destinations import DESTINATIONS
from app.phases.research.site.tools.facts import CAIRO, Escalation, Fact, ask, fact
from app.shared.tools import ToolRun, travel_time
from app.shared.tools.osm import BOXES, distance_m

MAX_DESTINATIONS = 6  # each destination costs len(DEPARTURES) paid calls
# (weekday, hour): Monday is 0. The times chosen in the A3 map tools decision.
DEPARTURES = ((6, 8), (6, 17), (4, 13))  # Sunday morning and evening, Friday midday
CHOICES = ["I know the drive times", "A site visit is needed"]


def next_time(weekday: int, hour: int, now: datetime) -> datetime:
    """The next such day after today, because Google needs a future departure time."""
    days = (weekday - now.weekday()) % 7 or 7
    return (now + timedelta(days=days)).replace(hour=hour, minute=0, second=0, microsecond=0)


def nearest_destinations(lat: float, lng: float) -> list[tuple[str, float, float]]:
    """The closest places (straight line) in the same area as the pin. The place the pin is
    already in (under 2 km) is left out."""
    for area, (south, west, north, east) in BOXES.items():
        if south <= lat <= north and west <= lng <= east:
            far = [
                (distance_m(lat, lng, [[d_lat, d_lng]]), (name, d_lat, d_lng))
                for name, d_lat, d_lng in DESTINATIONS.get(area, [])
            ]
            return [place for metres, place in sorted(far) if metres > 2000][:MAX_DESTINATIONS]
    return []


async def travel_facts(
    lat: float, lng: float, tools: ToolRun
) -> tuple[list[Fact], list[Escalation]]:
    places = nearest_destinations(lat, lng)
    if not places:
        question = "How long does it take to drive to the main areas?"
        return [], [
            ask("drive_times", question, "No destinations are listed for this area.", CHOICES)
        ]

    now = datetime.now(CAIRO)
    times = [next_time(weekday, hour, now) for weekday, hour in DEPARTURES]
    parts, values, missing, source, retrieved_at, error = [], {}, [], "", "", ""
    for name, d_lat, d_lng in places:
        results = await asyncio.gather(
            *(
                tools.call(travel_time, origin=(lat, lng), destination=(d_lat, d_lng), depart_at=t)
                for t in times
            )
        )
        ok = [r for r in results if r.status == "ok"]
        if not ok:
            missing.append(name)
            error = error or next((r.error for r in results if r.error), "no route found")
            continue
        low = round(min(r.data["minutes"] for r in ok))
        high = round(max(r.data["minutes"] for r in ok))
        km = ok[0].data["km"]
        minutes = f"{low} min" if low == high else f"{low} to {high} min"
        parts.append(f"{name} {minutes} ({km} km)")
        values[name] = {"min_minutes": low, "max_minutes": high, "km": km}
        source, retrieved_at = ok[0].source, ok[0].retrieved_at

    facts: list[Fact] = []
    if parts:
        # One fact for all places, so the summary stays short.
        claim = (
            "Predicted drive from the pin (Sunday morning and evening, Friday midday): "
            + "; ".join(parts)
        )
        facts.append(fact(claim, values, "retrieved", source, retrieved_at))
    escalations = []
    if missing:
        question = f"How long does it take to drive to {', '.join(missing)}?"
        escalations.append(ask("drive_times", question, error, CHOICES))
    return facts, escalations
