
"""Competitors experiment (plan X5, spec section 6.5).

Run example:
python -m experiments.competitors.run --site site_01 --prompt v1 --model openrouter/google/gemini-2.5-flash
"""

import asyncio
from typing import Any

from app.shared.tools.base import ToolRun

from experiments.shared.runner import RunConfig, load_prompt, main

from experiments.competitors.radius import competitor_radius
from experiments.competitors.discovery import (
    discover_competitors,
    EXPLORATORY_TYPES,
)
from experiments.competitors.rankings import rank_competitors
from experiments.competitors.details import enrich_competitors
from experiments.competitors.classification import classify_competitors
from experiments.competitors.summary import summarize_competitors


AGENT = "competitors"


async def run_pipeline(
    site: dict[str, Any],
    config: RunConfig,
    classification_prompt: str,
    summary_prompt: str,
) -> dict[str, Any]:

    tool_run = ToolRun()

    facts = []
    escalations = []

    requested_business_types = site.get("business_types") or []
    exploratory_mode = not requested_business_types

    # 1. Determine the search radius.
    radius_m, radius_facts, radius_escalations, _ = await competitor_radius(
        lat=site["lat"],
        lng=site["lng"],
        run=tool_run,
    )

    facts.extend(radius_facts)
    escalations.extend(radius_escalations)

    if radius_m is None:
        return {
            "facts": facts,
            "escalations": escalations,
            "summary": (
                "Competitor search could not proceed because "
                "the search radius could not be determined."
            ),
            "cost_usd": 0.0,
        }

    # 2. Discover businesses using Google Places.
    (
        businesses,
        discovery_facts,
        discovery_escalations,
        _,
    ) = await discover_competitors(
        lat=site["lat"],
        lng=site["lng"],
        radius_m=radius_m,
        business_types=requested_business_types,
        run=tool_run,
    )

    facts.extend(discovery_facts)
    escalations.extend(discovery_escalations)

    # 3. Rank discovered businesses.
    ranked_businesses = rank_competitors(
        businesses=businesses,
        site_lat=site["lat"],
        site_lng=site["lng"],
        top_n=10,
        exploratory_mode=exploratory_mode,
    )

    # 3.1 Debug: compare discovered and ranked businesses per category.
    category_field = (
        "discovery_categories"
        if exploratory_mode
        else "requested_categories"
    )

    debug_categories = (
        sorted(set(EXPLORATORY_TYPES.values()))
        if exploratory_mode
        else requested_business_types
    )

    for category in debug_categories:
        discovered = [
            business
            for business in businesses
            if category in business.get(category_field, [])
        ]

        ranked = [
            business
            for business in ranked_businesses
            if category in business.get(category_field, [])
        ]

        discovered_ids = {
            business.get("place_id")
            for business in discovered
        }

        ranked_ids = {
            business.get("place_id")
            for business in ranked
        }

        print(f"\n--- {category} ---")
        print("Discovered count:", len(discovered))
        print("Ranked count:", len(ranked))
        print("Discovered IDs:", discovered_ids)
        print("Ranked IDs:", ranked_ids)
        print(
            "Ranked IDs missing from discovery:",
            ranked_ids - discovered_ids,
        )

    # 3.2 Record ranking results.
    facts.append(
        {
            "claim": (
                "Selected up to 10 businesses per category using "
                "Bayesian rating and distance as a tie-breaker."
            ),
            "value": {
                "ranking_method": "bayesian_rating",
                "top_n_per_category": 10,
                "discovered_count": len(businesses),
                "selected_unique_count": len(ranked_businesses),
                "businesses": [
                    {
                        "name": business.get("name"),
                        "place_id": business.get("place_id"),
                        "rating": business.get("rating"),
                        "review_count": business.get("review_count"),
                        "ranking_score": business.get("ranking_score"),
                        "distance_m": (
                            business.get("distance_m")
                            if business.get("distance_m") != float("inf")
                            else None
                        ),
                    }
                    for business in ranked_businesses
                ],
            },
            "type": "computable",
            "evidence": {
                "source": "Python ranking over Google Places results",
            },
        }
    )

    # 4. Enrich and classify only ranked businesses.
    classified_businesses = []

    classification_usage = {
        "input_tokens": 0,
        "output_tokens": 0,
        "seconds": 0.0,
        "cost_usd": 0.0,
    }

    if ranked_businesses:
        (
            enriched_businesses,
            details_facts,
            details_escalations,
            _,
        ) = await enrich_competitors(
            businesses=ranked_businesses,
            run=tool_run,
        )

        facts.extend(details_facts)
        escalations.extend(details_escalations)

        # 5. Classify the enriched businesses.
        (
            classified_businesses,
            classification_facts,
            classification_escalations,
            classification_usage,
        ) = classify_competitors(
            businesses=enriched_businesses,
            model=config.model,
            prompt=classification_prompt,
        )

        facts.extend(classification_facts)
        escalations.extend(classification_escalations)

    # 6. Decide which categories need a summary.
    if exploratory_mode:
        summary_categories = sorted(set(EXPLORATORY_TYPES.values()))
    else:
        summary_categories = requested_business_types

    # 7. Generate descriptive summaries using the LLM.
    summary_usage = {
        "input_tokens": 0,
        "output_tokens": 0,
        "seconds": 0.0,
        "cost_usd": 0.0,
    }

    summaries = []

    if summary_categories:
        (
            summaries,
            summary_facts,
            summary_escalations,
            summary_usage,
        ) = summarize_competitors(
            businesses=businesses,
            ranked_businesses=ranked_businesses,
            classified_businesses=classified_businesses,
            business_types=summary_categories,
            radius_m=radius_m,
            model=config.model,
            prompt=summary_prompt,
            exploratory_mode=exploratory_mode,
        )

        facts.extend(summary_facts)
        escalations.extend(summary_escalations)

    # 8. Combine Classification and Summary usage.
    total_input_tokens = (
        classification_usage.get("input_tokens", 0)
        + summary_usage.get("input_tokens", 0)
    )

    total_output_tokens = (
        classification_usage.get("output_tokens", 0)
        + summary_usage.get("output_tokens", 0)
    )

    total_seconds = (
        classification_usage.get("seconds", 0.0)
        + summary_usage.get("seconds", 0.0)
    )

    costs = [
        classification_usage.get("cost_usd"),
        summary_usage.get("cost_usd"),
    ]

    total_cost = (
        round(sum(costs), 6)
        if all(cost is not None for cost in costs)
        else None
    )

    # 9. Build the final descriptive summary text.
    summary_text = "\n\n".join(
        f"{item['business_type']}: {item['summary']}"
        for item in summaries
    )

    if not summary_text:
        summary_text = (
            "No competitive summaries were generated. "
            "Review the discovered businesses and escalations."
        )

    return {
        "facts": facts,
        "escalations": escalations,
        "summary": summary_text,
        "cost_usd": total_cost,
        "usage": {
            "input_tokens": total_input_tokens,
            "output_tokens": total_output_tokens,
            "seconds": round(total_seconds, 3),
            "cost_usd": total_cost,
        },
    }


def run(site: dict[str, Any], config: RunConfig) -> dict[str, Any]:
    """Load prompts and execute the Competitors pipeline."""

    classification_prompt = load_prompt(
        AGENT,
        f"classification_{config.prompt_version}",
    )

    summary_prompt = load_prompt(
        AGENT,
        "summary_v1",
    )

    return asyncio.run(
        run_pipeline(
            site=site,
            config=config,
            classification_prompt=classification_prompt,
            summary_prompt=summary_prompt,
        )
    )


if __name__ == "__main__":
    main(AGENT, run)
