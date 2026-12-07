
"""Calculate the competitor search radius from OSM POI density."""
from datetime import datetime, timezone
from typing import Any

from app.shared.tools.base import ToolRun
from app.shared.tools.osm import osm_around
from app.shared.schemas_generated.evidence_schema import (
    Evidence,
    Fact,
    FactType,
    Kind,
    Source,
)

from .config import (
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
    """Create an escalation requiring human input."""
    return {
        "question": question,
        "reason": reason,
        "choices": choices,
    }


def computable_fact(
    label: str,
    value: Any,
    source: str,
    retrieved_at: str,
    unit: str | None = None,
) -> Fact:
    """Create a fact derived from a computation."""

    retrieved_at_dt = datetime.fromisoformat(retrieved_at)

    if retrieved_at_dt.tzinfo is None:
        retrieved_at_dt = retrieved_at_dt.replace(tzinfo=timezone.utc)

    
    return Fact(
        label=label,
        value=value,
        unit=unit,
        evidence=Evidence(
            fact_type=FactType.computable,
            source=Source(
                kind=Kind.function,
                ref=source,
                title="Competitor search radius calculation",
            ),
            retrieved_at=retrieved_at_dt,
        ),
    )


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
    list[Fact],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    """
    Calculate the maximum competitor search radius using OSM POI density.

    Returns:
        radius_m: Selected radius, or None if density cannot be determined.
        facts: Retrieved and computed findings.
        escalations: Questions requiring human input.
        log: Shared tool-call log.
    """

    facts: list[Fact] = []
    escalations: list[dict[str, Any]] = []

    # 1. Retrieve OSM data.
    osm = await run.call(
        osm_around,
        lat=lat,
        lng=lng,
        radius_m=DENSITY_PROBE_RADIUS_M,
        major_radius_m=DENSITY_PROBE_RADIUS_M,
    )

    # 2. Handle OSM errors.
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

    # 3. Handle empty results.
    if osm.status == "empty":
        escalations.append(
            ask(
                "Can we confirm the surrounding area's density?",
                (
                    f"OSM returned no mapped data within the "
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

    # 4. Validate the response.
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

    # 5. Count mapped POIs.
    poi_count = len(pois)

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

    # 6. Classify density and select radius.
    density = classify_density(poi_count)
    radius_m = choose_radius(density)

    # 7. Record the observed POI count.
    facts.append(
        osm.fact(
            label=(
                f"{poi_count} mapped POIs found within "
                f"{DENSITY_PROBE_RADIUS_M} m of the site."
            ),
            value={
                "poi_count": poi_count,
                "measurement_radius_m": DENSITY_PROBE_RADIUS_M,
            },
        )
    )

    # 8. Record the computed search radius.
    facts.append(
        computable_fact(
            label=(
                f"Maximum competitor search radius: {radius_m} m "
                f"(area density: {density})."
            ),
            value={
                "density": density,
                "radius_m": radius_m,
                "radius_km": radius_m / 1000,
                "measurement_radius_m": DENSITY_PROBE_RADIUS_M,
            },
            source="competitor_radius",
            retrieved_at=osm.retrieved_at,
        )
    )

    return radius_m, facts, escalations, run.log
