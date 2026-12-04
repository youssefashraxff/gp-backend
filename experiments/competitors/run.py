
"""Competitors experiment (plan X5, spec section 6.5)."""
"""python -m experiments.competitors.run --site site_01 --prompt v1 --model gemini/gemini-3.8-flash"""

import asyncio
from typing import Any

from app.shared.tools.base import ToolRun

from experiments.shared.runner import RunConfig, load_prompt, main

from experiments.competitors.radius import competitor_radius
from experiments.competitors.discovery import (
    discover_competitors,
    EXPLORATORY_TYPES,
)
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

    # 2. Discover competitors.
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

    # 3. Fetch business details and classify only if businesses exist.
    classified_businesses = []
    classification_usage = {
        "input_tokens": 0,
        "output_tokens": 0,
        "seconds": 0.0,
        "cost_usd": 0.0,
    }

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

        # 4. Classify businesses.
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

    # 5. Decide which categories need a competitive summary.
    if exploratory_mode:
        # Include every searched category, even if Google returned
        # zero businesses for that category.
        summary_categories = sorted(set(EXPLORATORY_TYPES.values()))
    else:
        summary_categories = requested_business_types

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
            classified_businesses=classified_businesses,
            facts=facts,
            business_types=summary_categories,
            model=config.model,
            prompt=summary_prompt,
        )

        facts.extend(summary_facts)
        escalations.extend(summary_escalations)

    # 6. Combine LLM costs.
    costs = [
        classification_usage.get("cost_usd"),
        summary_usage.get("cost_usd"),
    ]

    total_cost = (
        round(sum(costs), 6)
        if all(cost is not None for cost in costs)
        else None
    )

    # 7. Build the final summary text.
    summary_text = "\n\n".join(
        (
            f"{item['business_type']}: {item['summary']} "
            f"(Competition: {item['competition_level']}; "
            f"Market gap: {item['market_gap']})"
        )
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
    }


def run(site: dict[str, Any], config: RunConfig) -> dict[str, Any]:
    """Load prompts and execute the Competitors pipeline."""

    classification_prompt = load_prompt(
        AGENT,
        f"classification_{config.prompt_version}",
    )

    summary_prompt = load_prompt(
        AGENT,
        f"summary_{config.prompt_version}",
    )

    return asyncio.run(
        run_pipeline(
            site,
            config,
            classification_prompt,
            summary_prompt,
        )
    )


if __name__ == "__main__":
    main(AGENT, run)
