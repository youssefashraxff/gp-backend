
"""Calculate the competitor search radius from OSM POI density."""

from typing import Any

from app.shared.tools import ToolRun, osm_around


# Fixed radius used only to measure the area's POI density.
DENSITY_PROBE_RADIUS_M = 3000

# Temporary thresholds based on our initial test sites.
# These must be recalibrated using more sites before production.
DENSE_MIN = 50
SUBURBAN_MIN = 15

# Search radius ranges from specification 6.5.
RADIUS_RANGES_M = {
    "dense": (500, 1000),
    "suburban": (2000, 3000),
    "sparse": (5000, 10000),
}


def ask(
    question: str,
    reason: str,
    choices: list[str],
) -> dict[str, Any]:
    """Create an escalation question."""
    return {
        "question": question,
        "reason": reason,
        "choices": choices,
    }


def classify_density(poi_count: int) -> str:
    """Classify area density using the current temporary thresholds."""

    if poi_count >= DENSE_MIN:
        return "dense"

    if poi_count >= SUBURBAN_MIN:
        return "suburban"

    return "sparse"


def choose_radius(density: str) -> int:
    """Choose the midpoint of the configured radius range."""

    minimum, maximum = RADIUS_RANGES_M[density]
    return (minimum + maximum) // 2


async def competitor_radius(
    lat: float,
    lng: float,
    run: ToolRun,
) -> tuple[
    int | None,
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    """
    Calculate the competitor search radius.

    Returns:
        radius_m: Selected radius, or None if density cannot be determined.
        facts: Computed facts with their evidence.
        escalations: Questions requiring human input.
        log: Shared tool-call log.
    """

    # 1. Retrieve OSM data within the fixed measurement radius.
    osm = await run.call(
        osm_around,
        lat=lat,
        lng=lng,
        radius_m=DENSITY_PROBE_RADIUS_M,
        major_radius_m=DENSITY_PROBE_RADIUS_M,
    )

    facts: list[dict[str, Any]] = []
    escalations: list[dict[str, Any]] = []

    # 2. Handle OSM errors.
    if osm.status == "error":
        escalations.append(
            ask(
                "Can we confirm the surrounding area's density?",
                osm.error,
                [
                    "Provide local area information",
                    "A site visit is needed",
                ],
            )
        )
        return None, facts, escalations, run.log

    # 3. Handle missing OSM data.
    if osm.data is None:
        escalations.append(
            ask(
                "Can we confirm the surrounding area's density?",
                "OSM returned no mapped features around the site. "
                "This does not prove that the area is empty.",
                [
                    "Provide local area information",
                    "A site visit is needed",
                ],
            )
        )
        return None, facts, escalations, run.log

    # 4. Count the mapped POIs.
    pois = osm.data.get("pois", [])
    poi_count = len(pois)

    # Zero POIs does not mean the area is empty.
    if poi_count == 0:
        escalations.append(
            ask(
                "Can we confirm the surrounding area's density?",
                "No POIs are mapped within the 3 km measurement radius. "
                "OSM coverage may be incomplete.",
                [
                    "Provide local area information",
                    "A site visit is needed",
                ],
            )
        )
        return None, facts, escalations, run.log

    # 5. Classify the area's density.
    density = classify_density(poi_count)

    # 6. Select the competitor search radius.
    radius_m = choose_radius(density)

    # 7. Record the POI count as a computed fact.
    facts.append(
        {
            "claim": (
                f"{poi_count} mapped POIs found within "
                f"{DENSITY_PROBE_RADIUS_M} m of the site"
            ),
            "value": {
                "poi_count": poi_count,
                "measurement_radius_m": DENSITY_PROBE_RADIUS_M,
            },
            "type": "computable",
            "evidence": {
                "source": osm.source,
                "retrieved_at": osm.retrieved_at,
            },
        }
    )

    # 8. Record the selected search radius as a computed fact.
    calculation_source = (
        f"competitor_radius(): {poi_count} OSM POIs within "
        f"{DENSITY_PROBE_RADIUS_M} m; "
        f"density classified as {density}"
    )

    facts.append(
        {
            "claim": (
                f"Competitor search radius: {radius_m} m "
                f"(area density: {density})"
            ),
            "value": {
                "density": density,
                "radius_m": radius_m,
                "radius_range_m": list(RADIUS_RANGES_M[density]),
            },
            "type": "computable",
            "evidence": {
                "source": calculation_source,
                "retrieved_at": osm.retrieved_at,
            },
        }
    )

    return radius_m, facts, escalations, run.log
