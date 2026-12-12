"""Collect the site facts with the shared tools. No LLM here: every fact is read from a tool
(retrieved) or calculated by a function (computable). What can't be known is escalated."""

from __future__ import annotations

import math
from collections import Counter
from datetime import UTC, date, datetime
from typing import Any
from zoneinfo import ZoneInfo

from astral import Observer
from astral.sun import azimuth, noon, sun
from astral.sun import elevation as sun_elevation

from app.shared.helpers import ask as shared_ask
from app.shared.hitl.escalation import ExpertAnswer
from app.shared.schemas_generated.evidence_schema import Evidence, FactType, Kind, Source
from app.shared.schemas_generated.evidence_schema import Fact as SchemaFact
from app.shared.tools import ToolResult

CAIRO = ZoneInfo("Africa/Cairo")
GRID_SIZE = 7  # 7 x 7 points
GRID_SPACING_M = 100.0
LANDMARKS_PER_KIND = 8  # closest named landmarks listed per kind (compound, mall, ...)
COMPASS = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"]

Fact = dict[str, Any]
Escalation = dict[str, Any]


# packs one finding: the sentence, value, type, source and time
def fact(claim: str, value: Any, kind: str, source: str, retrieved_at: str) -> Fact:
    return {
        "claim": claim,
        "value": value,
        "type": kind,
        "evidence": {"source": source, "retrieved_at": retrieved_at},
    }


_SOURCE_KIND = {"retrieved": Kind.api, "computable": Kind.function, "expert": Kind.escalation}


# a site fact as a gp-schemas Fact (what the expert sees, and the research output)
def schema_fact(site_fact: Fact) -> SchemaFact:
    kind = site_fact["type"]
    return SchemaFact(
        label=site_fact["claim"],
        value=site_fact["value"],
        evidence=Evidence(
            fact_type=FactType(kind),
            source=Source(kind=_SOURCE_KIND[kind], ref=site_fact["evidence"]["source"], title=None),
            retrieved_at=site_fact["evidence"]["retrieved_at"],
        ),
    )


# the expert's answer as a site fact, sourced to its escalation (spec 5.4 step 6);
# `field` lets the final summary drop the "?" line it answers
def answer_fact(answer: ExpertAnswer) -> Fact:
    claim = f"{answer.question} Expert answer: {answer.value}"
    found = fact(claim, answer.value, "expert", answer.escalation_id, answer.answered_at)
    return {**found, "field": answer.field}


# One question; `field` is the agent's key for it, used to find an earlier answer.
def ask(field: str, question: str, reason: str, choices: list[str]) -> Escalation:
    return {"field": field, **shared_ask(question, reason, choices)}


# always returns the zoning and boundary questions
def always_ask() -> list[Escalation]:
    """No tool has a reliable source for these (spec 6.1: zoning is always escalated)."""
    return [
        ask(
            "zoning",
            "What is the zoning / permitted use of this plot?",
            "No public record of zoning or building regulations.",
            ["Commercial", "Mixed use", "Not confirmed yet"],
        ),
        ask(
            "plot_boundary",
            "Where are the exact plot boundary and entrances?",
            "We only have a map pin, not a cadastral boundary.",
            ["I will send the plan", "A survey is needed"],
        ),
    ]


# reads the osm_around result
# turns map data into facts, or questions if data is missing
def road_facts(res: ToolResult) -> tuple[list[Fact], list[Escalation]]:
    choices = ["I know the access roads", "A site visit is needed"]
    if res.status != "ok":
        reason = res.error or "OpenStreetMap has nothing mapped around the pin."
        return [], [ask("access_roads", "Which roads give access to the site?", reason, choices)]

    data, at, source = res.data, res.retrieved_at, res.source
    facts: list[Fact] = []
    escalations: list[Escalation] = []

    major = data["nearest_major_road"]
    if major:
        name = major["name"] or "unnamed road"
        facts.append(
            fact(
                f"Nearest major road: {name} ({major['highway']}), "
                f"{major['distance_m']} m from the pin",
                major,
                "computable",
                f"distance_m() on {source}",
                at,
            )
        )
    else:
        escalations.append(
            ask(
                "major_road",
                "Is there a major road near the site?",
                "None mapped within 3 km.",
                choices,
            )
        )

    roads = data["roads"]
    if roads:
        counts = Counter(r["highway"] for r in roads)
        listed = ", ".join(f"{n} x {kind}" for kind, n in counts.most_common())
        facts.append(
            fact(
                f"Road segments mapped within 1 km, by class: {listed}",
                dict(counts),
                "retrieved",
                source,
                at,
            )
        )
        closest = roads[0]
        facts.append(
            fact(
                f"Closest mapped road: {closest['name'] or 'unnamed'} ({closest['highway']}), "
                f"{closest['distance_m']} m from the pin",
                closest,
                "computable",
                f"distance_m() on {source}",
                at,
            )
        )
    else:
        escalations.append(
            ask(
                "local_access",
                "How is the site reached locally?",
                "No road mapped within 1 km.",
                choices,
            )
        )

    if data.get("main_roads"):
        listed = "; ".join(
            f"{r['name']} ({r['highway']}, {r['distance_m']} m)" for r in data["main_roads"][:10]
        )
        facts.append(
            fact(
                f"Main roads within 5 km, closest first: {listed}",
                data["main_roads"],
                "computable",
                f"main_roads() on {source}",
                at,
            )
        )

    by_kind: dict[str, list[dict[str, Any]]] = {}
    for mark in data.get("landmarks", []):
        by_kind.setdefault(mark["kind"], []).append(mark)
    for kind, marks in by_kind.items():
        listed = "; ".join(f"{m['name']} ({m['distance_m']} m)" for m in marks[:LANDMARKS_PER_KIND])
        facts.append(
            fact(
                f"Named landmarks within 5 km, {kind} ({len(marks)} mapped), "
                f"closest first: {listed}",
                marks,
                "computable",
                f"landmarks() on {source}",
                at,
            )
        )

    inside = [a["name"] for a in data["inside"] if a["name"]]
    if inside:
        facts.append(
            fact(f"The pin lies inside: {', '.join(inside)}", inside, "retrieved", source, at)
        )

    if data["landuse"]:
        listed = ", ".join(sorted(data["landuse"]))
        facts.append(
            fact(f"Land use mapped within 1 km: {listed}", data["landuse"], "retrieved", source, at)
        )
    else:
        escalations.append(
            ask(
                "land_use",
                "What are the surrounding land uses?",
                "Land use is not mapped here. This does not mean the land is empty.",
                ["Residential", "Commercial", "Undeveloped", "Mixed"],
            )
        )

    if data["pois"]:
        kinds = Counter(p["kind"] for p in data["pois"])
        listed = ", ".join(f"{n} x {kind}" for kind, n in kinds.most_common(5))
        facts.append(
            fact(
                f"Points of interest mapped within 1 km: {len(data['pois'])} (top: {listed})",
                dict(kinds),
                "retrieved",
                source,
                at,
            )
        )
    return facts, escalations


def grid_points(
    lat: float, lng: float, size: int = GRID_SIZE, spacing_m: float = GRID_SPACING_M
) -> list[tuple[float, float]]:
    """A size x size grid centred on the pin, row by row."""
    half = (size - 1) / 2
    dlat = spacing_m / 111_320.0
    dlng = spacing_m / (111_320.0 * math.cos(math.radians(lat)))
    return [
        (lat + (row - half) * dlat, lng + (col - half) * dlng)
        for row in range(size)
        for col in range(size)
    ]


def max_slope_percent(heights: list[float], size: int, spacing_m: float) -> float:
    """Steepest rise between two neighbouring grid points, as a percentage."""
    best = 0.0
    for row in range(size):
        for col in range(size):
            here = heights[row * size + col]
            if col + 1 < size:
                best = max(best, abs(heights[row * size + col + 1] - here))
            if row + 1 < size:
                best = max(best, abs(heights[(row + 1) * size + col] - here))
    return round(best / spacing_m * 100, 1)


# gives lowest and highest ground and slope, or asks "flat or sloped?"
def terrain_facts(res: ToolResult) -> tuple[list[Fact], list[Escalation]]:
    if res.status != "ok" or len(res.data) != GRID_SIZE * GRID_SIZE:
        reason = res.error or "The elevation service returned incomplete data."
        question = ask(
            "terrain",
            "Is the plot flat or sloped?",
            reason,
            ["Flat", "Sloped", "A survey is needed"],
        )
        return [], [question]

    heights = [p["elevation_m"] for p in res.data]
    low, high = min(heights), max(heights)
    slope = max_slope_percent(heights, GRID_SIZE, GRID_SPACING_M)
    reach = int((GRID_SIZE - 1) * GRID_SPACING_M / 2)
    source = f"elevation grid maths on {res.source}"
    facts = [
        fact(
            f"Ground height within {reach} m of the pin: {low} to {high} m above sea level",
            {"min_m": low, "max_m": high},
            "retrieved",
            res.source,
            res.retrieved_at,
        ),
        fact(
            f"Height difference {round(high - low, 1)} m, steepest slope {slope} %",
            {"relief_m": round(high - low, 1), "max_slope_percent": slope},
            "computable",
            source,
            res.retrieved_at,
        ),
    ]
    return facts, []


# turns an angle into a direction, such as 90 → east
def compass(azimuth: float) -> str:
    return COMPASS[round(azimuth / 45) % 8]


# describe the sun on two extreme days, 21 June (longest) and 21 December (shortest)
def sun_facts(lat: float, lng: float, year: int) -> list[Fact]:
    """Sunrise, sunset and the midday sun height on the longest and shortest days."""
    observer = Observer(latitude=lat, longitude=lng)
    at = datetime.now(UTC).isoformat()
    facts = []
    for label, day in (("21 June", date(year, 6, 21)), ("21 December", date(year, 12, 21))):
        times = sun(observer, date=day, tzinfo=CAIRO)
        midday = noon(observer, date=day, tzinfo=CAIRO)
        height = round(sun_elevation(observer, midday))
        rise_side = compass(azimuth(observer, times["sunrise"]))
        set_side = compass(azimuth(observer, times["sunset"]))
        facts.append(
            fact(
                f"Sun on {label}: rises {times['sunrise']:%H:%M} in the {rise_side}, sets "
                f"{times['sunset']:%H:%M} in the {set_side}, midday height {height} degrees",
                {"midday_height_degrees": height},
                "computable",
                "astral.sun",
                at,
            )
        )
    return facts
