"""Competitors experiment (X5)."""

import asyncio
from datetime import datetime, timezone
from typing import Any

from app.shared.tools.base import ToolRun

from experiments.shared.runner import RunConfig, load_prompt, main

from experiments.competitors.radius import competitor_radius
from experiments.competitors.agent import discover_with_agent
from experiments.competitors.escalation import build_escalations
from experiments.competitors.details import enrich_competitors
from experiments.competitors.classification import classify_competitors
from experiments.competitors.summary import (
    summarize_competitors,
    save_summary_report,
)


AGENT = "competitors"


def _build_discovery_facts(searches: list[dict]) -> list[dict]:
    """Create retrieved evidence records from actual Places searches."""

    facts = []

    for search in searches:
        facts.append({
            "claim": (
                f"Google Places returned {search.get('returned_count', 0)} "
                f"businesses for type {search.get('google_type')}."
            ),
            "value": {
                "google_type": search.get("google_type"),
                "returned_count": search.get("returned_count", 0),
                "center": search.get("center"),
                "radius_m": search.get("radius_m"),
                "capped": search.get("capped", False),
                "status": search.get("status"),
            },
            "type": "retrieved",
            "evidence": {
                "source": search.get("source"),
                "retrieved_at": search.get("retrieved_at"),
            },
        })

    return facts


def _build_distance_fact(
    businesses: list[dict],
    site_lat: float,
    site_lng: float,
    radius_m: int,
) -> dict:
    """Build a computable distance evidence record."""

    return {
        "claim": (
            "Straight-line distances from the site were calculated "
            "for discovered businesses using the Haversine formula."
        ),
        "value": {
            "site": {
                "lat": site_lat,
                "lng": site_lng,
            },
            "search_radius_m": radius_m,
            "businesses": [
                {
                    "place_id": item.get("place_id"),
                    "name": item.get("name"),
                    "distance_from_site_m": item.get(
                        "distance_from_site_m",
                        item.get("distance_m"),
                    ),
                }
                for item in businesses
            ],
        },
        "type": "computable",
        "evidence": {
            "source": (
                "Google Places coordinates and Python Haversine calculation."
            ),
        },
    }


def _format_summary_text(summaries: list[dict]) -> str:
    """Format specific competitor summaries or general commercial analysis."""

    if not summaries:
        return ""

    sections = []

    for item in summaries:
        # -----------------------------------------------------
        # General mode: no target project category.
        # -----------------------------------------------------

        if item.get("analysis_mode") == "general_commercial_analysis":
            lines = [
                "General Commercial Analysis",
                (
                    f"Discovered businesses: "
                    f"{item.get('total_discovered_businesses', 0)}"
                ),
                (
                    f"Business types found: "
                    f"{item.get('business_type_count', 0)}"
                ),
                "",
            ]

            analysis = item.get("commercial_analysis", {})

            overall_summary = analysis.get("overall_summary")

            if overall_summary:
                lines.append("Overall:")
                lines.append(str(overall_summary))
                lines.append("")

            groups = item.get("business_groups", [])

            if groups:
                lines.append("Discovered business groups:")

                for group in groups:
                    lines.append(
                        f"- {group.get('label', group.get('google_type'))}: "
                        f"{group.get('count', 0)} businesses"
                    )

                    for place in group.get("places", []):
                        name = place.get("name", "Unknown business")
                        distance = place.get(
                            "distance",
                            "Distance unavailable",
                        )
                        rating = place.get("rating")

                        line = f"  - {name} — {distance}"

                        if rating is not None:
                            line += f" — Rating: {rating}"

                        lines.append(line)

                lines.append("")

            observations = analysis.get("observations", [])

            if observations:
                lines.append("Observations:")

                for observation in observations:
                    if isinstance(observation, dict):
                        text = observation.get("observation")

                        if text:
                            lines.append(f"- {text}")

                    elif isinstance(observation, str):
                        lines.append(f"- {observation}")

                lines.append("")

            limitations = analysis.get("limitations", [])

            if limitations:
                lines.append("Limitations:")

                for limitation in limitations:
                    lines.append(f"- {limitation}")

            lines.append(
                "Note: These are discovered local businesses, "
                "not confirmed competitors, because no target "
                "project category was specified."
            )

            sections.append("\n".join(lines))
            continue

        # -----------------------------------------------------
        # Specific mode: target project category is known.
        # -----------------------------------------------------

        business_type = item.get("business_type", "Unknown category")

        lines = [
            (
                f"{business_type} "
                f"({item.get('total_candidates', 0)} candidates)"
            ),
            f"Confirmed ({item.get('confirmed_count', 0)}):",
        ]

        if item.get("confirmed"):
            lines.extend(
                f"- {place['name']} — {place['distance']}"
                for place in item["confirmed"]
            )
        else:
            lines.append("- None")

        lines.append(
            f"Possible ({item.get('possible_count', 0)}):"
        )

        if item.get("possible"):
            lines.extend(
                f"- {place['name']} — {place['distance']}"
                for place in item["possible"]
            )
        else:
            lines.append("- None")

        if item.get("limitations"):
            lines.append("Limitations:")
            lines.extend(
                f"- {limitation}"
                for limitation in item["limitations"]
            )

        sections.append("\n".join(lines))

    return "\n\n".join(sections)


def _combine_usage(
    discovery_usage: dict[str, Any],
    classification_usage: dict[str, Any],
    summary_usage: dict[str, Any],
) -> dict[str, Any]:
    """Combine usage from all LLM stages."""

    stages = [
        discovery_usage,
        classification_usage,
        summary_usage,
    ]

    input_tokens = sum(
        stage.get("input_tokens", 0) or 0
        for stage in stages
    )

    output_tokens = sum(
        stage.get("output_tokens", 0) or 0
        for stage in stages
    )

    seconds = sum(
        stage.get("seconds", 0.0) or 0.0
        for stage in stages
    )

    # Ignore stages that made no LLM calls.
    llm_stages = [
    stage for stage in stages
    if (
        stage.get("calls", 0) > 0
        or stage.get("input_tokens", 0) > 0
        or stage.get("output_tokens", 0) > 0
    )
]

    cost_known = all(
        stage.get("cost_usd") is not None
        and stage.get("cost_known", True)
        for stage in llm_stages
    )

    total_cost = (
        round(
            sum(stage["cost_usd"] for stage in llm_stages),
            6,
        )
        if cost_known
        else None
    )
    print("DEBUG DISCOVERY:", discovery_usage)
    print("DEBUG CLASSIFICATION:", classification_usage)
    print("DEBUG SUMMARY:", summary_usage)
    print("DEBUG TOTAL COST:", total_cost)

    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "seconds": round(seconds, 3),
        "cost_usd": total_cost,
        "cost_known": cost_known,
    }

def _save_run_report(
    site: dict[str, Any],
    config: RunConfig,
    result: dict[str, Any],
) -> str:
    """Save the concise summary report."""

    summaries = result.get("results", {}).get("summaries", [])

    report = {
        "metadata": {
            "site_id": site.get("site_id", site.get("id", "unknown")),
            "site_name": site.get("name"),
            "agent": AGENT,
            "model": config.model,
            "prompt_version": config.prompt_version,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        },
        "search_radius_m": result.get("results", {}).get(
            "search_radius_m"
        ),
        "summaries": summaries,
    }

    return save_summary_report(
        report=report,
        site_id=site.get("site_id", site.get("id", "unknown")),
    )


async def run_pipeline(
    site: dict[str, Any],
    config: RunConfig,
    classification_prompt: str,
) -> dict[str, Any]:

    tool_run = ToolRun()

    facts = []
    escalations = []

    site_lat = float(site["lat"])
    site_lng = float(site["lng"])
    business_types = site.get("business_types") or []

    # ---------------------------------------------------------
    # 1. Determine radius from local POI density.
    # ---------------------------------------------------------

    (
        radius_m,
        radius_facts,
        radius_escalations,
        _,
    ) = await competitor_radius(
        lat=site_lat,
        lng=site_lng,
        run=tool_run,
    )

    facts.extend(radius_facts)
    escalations.extend(radius_escalations)

    if radius_m is None:
        result = {
            "facts": facts,
            "escalations": escalations,
            "summary": (
                "Competitor discovery could not determine a search radius."
            ),
            "cost_usd": 0.0,
            "usage": {},
            "results": {
                "search_radius_m": None,
                "discovered_count": 0,
                "enriched_count": 0,
                "classified_count": 0,
                "businesses": [],
                "classified_businesses": [],
                "searches": [],
                "summaries": [],
                "agent": {},
            },
            "tool_log": tool_run.log,
        }

        result["summary_report_path"] = _save_run_report(
            site,
            config,
            result,
        )

        return result

    # ---------------------------------------------------------
    # 2. Autonomous discovery.
    # ---------------------------------------------------------

    discovery = await discover_with_agent(
        site_lat=site_lat,
        site_lng=site_lng,
        radius_m=radius_m,
        business_types=business_types,
        model=config.model,
        tool_runner=tool_run,
    )

    businesses = discovery.get("businesses", [])
    searches = discovery.get("searches", [])

    facts.extend(_build_discovery_facts(searches))

    facts.append(
        _build_distance_fact(
            businesses=businesses,
            site_lat=site_lat,
            site_lng=site_lng,
            radius_m=radius_m,
        )
    )

    escalations.extend(discovery.get("escalations", []))

    # ---------------------------------------------------------
    # 3. Place Details for ALL discovered businesses.
    # ---------------------------------------------------------

    enriched_businesses = businesses
    details_facts = []
    details_escalations = []

    if businesses:
        (
            enriched_businesses,
            details_facts,
            details_escalations,
            _,
        ) = await enrich_competitors(
            businesses=businesses,
            run=tool_run,
        )

        facts.extend(details_facts)
        escalations.extend(details_escalations)

    # ---------------------------------------------------------
    # 4. Classification.
    #
    # Specific mode:
    #   Classify businesses against requested project categories.
    #
    # General mode:
    #   Skip project-specific classification.
    # ---------------------------------------------------------

    classified_businesses = []

    classification_usage = {
        "model": config.model,
        "input_tokens": 0,
        "output_tokens": 0,
        "seconds": 0.0,
        "cost_usd": 0.0,
        "cost_known": True,
        "calls": 0,
    }

    if enriched_businesses:
        (
            classified_businesses,
            classification_facts,
            classification_escalations,
            classification_usage,
        ) = classify_competitors(
            businesses=enriched_businesses,
            model=config.model,
            prompt=classification_prompt,
            business_types=business_types,
        )

        facts.extend(classification_facts)
        escalations.extend(classification_escalations)

    # ---------------------------------------------------------
    # 5. Summary.
    #
    # Both modes generate a summary:
    # - Specific mode: competitor summaries.
    # - General mode: general commercial analysis.
    # ---------------------------------------------------------

    summaries = []

    summary_usage = {
        "model": config.model,
        "input_tokens": 0,
        "output_tokens": 0,
        "seconds": 0.0,
        "cost_usd": 0.0,
        "cost_known": True,
        "calls": 0,
    }

    (
        summaries,
        summary_facts,
        summary_escalations,
        summary_usage,
    ) = await asyncio.to_thread(
        summarize_competitors,
        businesses=enriched_businesses,
        classified_businesses=classified_businesses,
        business_types=business_types,
        radius_m=radius_m,
        model=config.model,
        prompt="",
        searches=searches,
    )

    facts.extend(summary_facts)
    escalations.extend(summary_escalations)

    # ---------------------------------------------------------
    # 6. Debug output.
    # ---------------------------------------------------------

    print("\n========== SUMMARY DEBUG ==========")
    print("Business types:", business_types)
    print("Discovered businesses:", len(businesses))
    print("Enriched businesses:", len(enriched_businesses))
    print("Classified businesses:", len(classified_businesses))
    print("Searches:", len(searches))
    print("Summaries count:", len(summaries))
    print("===================================\n")

    # ---------------------------------------------------------
    # 7. Combine usage.
    # ---------------------------------------------------------

    discovery_usage = discovery.get("usage", {})

    total_usage = _combine_usage(
        discovery_usage=discovery_usage,
        classification_usage=classification_usage,
        summary_usage=summary_usage,
    )

    summary_text = _format_summary_text(summaries)

    if not summary_text:
        summary_text = (
            "No competitor or commercial analysis results were generated. "
            "Review discovery results and escalations."
        )

    # ---------------------------------------------------------
    # 8. Build final pipeline output.
    # ---------------------------------------------------------

    # Stage reports are a log; the human only gets the grouped questions.
    result = {
        "facts": facts,
        "escalations": build_escalations(
            summaries=summaries,
            searches=searches,
            classified=classified_businesses,
            businesses=businesses,
        ),
        "warnings": escalations,
        "summary": summary_text,
        "cost_usd": total_usage["cost_usd"],
        "usage": total_usage,
        "results": {
            "search_radius_m": radius_m,
            "discovered_count": len(businesses),
            "enriched_count": len(enriched_businesses),
            "classified_count": len(classified_businesses),
            "businesses": enriched_businesses,
            "classified_businesses": classified_businesses,
            "searches": searches,
            "summaries": summaries,
            "agent": discovery.get("agent", {}),
        },
        "tool_log": tool_run.log,
    }

    # ---------------------------------------------------------
    # 9. Save one organized JSON report for this run.
    # ---------------------------------------------------------

    result["summary_report_path"] = _save_run_report(
        site=site,
        config=config,
        result=result,
    )

    return result


def run(
    site: dict[str, Any],
    config: RunConfig,
) -> dict[str, Any]:

    classification_prompt = load_prompt(
        AGENT,
        f"classification_{config.prompt_version}",
    )

    return asyncio.run(
        run_pipeline(
            site=site,
            config=config,
            classification_prompt=classification_prompt,
        )
    )


if __name__ == "__main__":
    main(AGENT, run)