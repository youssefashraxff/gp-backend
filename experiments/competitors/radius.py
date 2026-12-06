
"""Calculate the competitor search radius from OSM POI density."""

from typing import Any

from app.shared.tools import ToolRun, osm_around

from experiments.competitors.config import (
    DENSITY_PROBE_RADIUS_M,
    DENSE_MIN,
    SUBURBAN_MIN,
    RADIUS_BY_DENSITY_M,
)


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
    """Classify area density using the configured POI thresholds."""

    if poi_count >= DENSE_MIN:
        return "dense"

    if poi_count >= SUBURBAN_MIN:
        return "suburban"

    return "sparse"


def choose_radius(density: str) -> int:
    """Choose the maximum competitor search radius by density."""

    if density not in RADIUS_BY_DENSITY_M:
        raise ValueError(f"Unknown density category: {density}")

    return RADIUS_BY_DENSITY_M[density]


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
    Calculate the maximum competitor search radius using OSM POI density.

    Process:
        1. Retrieve OSM data within the fixed measurement radius.
        2. Validate the ToolResult status and returned data.
        3. Count mapped POIs.
        4. Classify the area's density.
        5. Select the maximum competitor search radius.

    Returns:
        radius_m:
            Selected maximum search radius, or None if density
            cannot be determined.

        facts:
            Computed facts with their evidence.

        escalations:
            Questions requiring human input.

        log:
            Shared tool-call log.
    """

    facts: list[dict[str, Any]] = []
    escalations: list[dict[str, Any]] = []

    # ---------------------------------------------------------
    # 1. Retrieve OSM data within the fixed measurement radius.
    # ---------------------------------------------------------

    osm = await run.call(
        osm_around,
        lat=lat,
        lng=lng,
        radius_m=DENSITY_PROBE_RADIUS_M,
        major_radius_m=DENSITY_PROBE_RADIUS_M,
    )

    # ---------------------------------------------------------
    # 2. Handle OSM request failures.
    # ToolResult statuses: "ok", "empty", "error".
    # ---------------------------------------------------------

    if osm.status == "error":
        escalations.append(
            ask(
                "Can we confirm the surrounding area's density?",
                osm.error or "OSM request failed.",
                [
                    "Retry the OSM request",
                    "Review the OSM cache",
                    "Provide local area information",
                ],
            )
        )

        return None, facts, escalations, run.log

    # ---------------------------------------------------------
    # 3. Handle empty results.
    # An empty OSM result does not prove the area is empty.
    # ---------------------------------------------------------

    if osm.status == "empty":
        escalations.append(
            ask(
                "Can we confirm the surrounding area's density?",
                (
                    "OSM returned no mapped data within the "
                    f"{DENSITY_PROBE_RADIUS_M} m measurement radius. "
                    "OSM coverage may be incomplete; this does not "
                    "prove that the area is empty."
                ),
                [
                    "Review the OSM cache",
                    "Provide local area information",
                    "A site visit is needed",
                ],
            )
        )

        return None, facts, escalations, run.log

    # ---------------------------------------------------------
    # 4. Validate the successful response.
    # ---------------------------------------------------------

    if osm.status != "ok":
        escalations.append(
            ask(
                "Can we confirm the surrounding area's density?",
                f"OSM returned an unsupported status: {osm.status}.",
                [
                    "Review the OSM response",
                    "Retry the OSM request",
                    "Provide local area information",
                ],
            )
        )

        return None, facts, escalations, run.log

    if not isinstance(osm.data, dict):
        escalations.append(
            ask(
                "Can we confirm the surrounding area's density?",
                "OSM returned missing or unexpected data.",
                [
                    "Review the OSM response",
                    "Retry the OSM request",
                    "Provide local area information",
                ],
            )
        )

        return None, facts, escalations, run.log

    pois = osm.data.get("pois")

    if not isinstance(pois, list):
        escalations.append(
            ask(
                "Can we confirm the surrounding area's density?",
                "OSM returned an invalid POI list.",
                [
                    "Review the OSM response",
                    "Rebuild the OSM cache",
                ],
            )
        )

        return None, facts, escalations, run.log

    # ---------------------------------------------------------
    # 5. Count mapped POIs.
    # ---------------------------------------------------------

    poi_count = len(pois)

    # Zero POIs does not prove that the area is empty.
    if poi_count == 0:
        measurement_km = DENSITY_PROBE_RADIUS_M / 1000

        escalations.append(
            ask(
                "Can we confirm the surrounding area's density?",
                (
                    f"No POIs are mapped within the {measurement_km:g} km "
                    "measurement radius. OSM coverage may be incomplete; "
                    "this does not prove that the area is empty."
                ),
                [
                    "Review the OSM cache",
                    "Provide local area information",
                    "A site visit is needed",
                ],
            )
        )

        return None, facts, escalations, run.log

    # ---------------------------------------------------------
    # 6. Classify the area's density.
    # ---------------------------------------------------------

    density = classify_density(poi_count)

    # ---------------------------------------------------------
    # 7. Select the maximum competitor search radius.
    # ---------------------------------------------------------

    radius_m = choose_radius(density)

    # ---------------------------------------------------------
    # 8. Record POI count as a computed fact.
    # ---------------------------------------------------------

    facts.append(
        {
            "claim": (
                f"{poi_count} mapped POIs found within "
                f"{DENSITY_PROBE_RADIUS_M} m of the site."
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

    # ---------------------------------------------------------
    # 9. Record the selected radius.
    # ---------------------------------------------------------

    calculation_source = (
        f"competitor_radius(): {poi_count} OSM POIs within "
        f"{DENSITY_PROBE_RADIUS_M} m; "
        f"density classified as {density}; "
        f"selected radius {radius_m} m."
    )

    facts.append(
        {
            "claim": (
                f"Maximum competitor search radius: {radius_m} m "
                f"(area density: {density})."
            ),
            "value": {
                "density": density,
                "radius_m": radius_m,
                "radius_km": radius_m / 1000,
                "measurement_radius_m": DENSITY_PROBE_RADIUS_M,
            },
            "type": "computable",
            "evidence": {
                "source": calculation_source,
                "retrieved_at": osm.retrieved_at,
            },
        }
    )

    return radius_m, facts, escalations, run.log
