
"""Generate a competitive landscape summary for each business category."""

import json
from typing import Any, Callable

from experiments.shared.llm import LLMReply, LLMError, chat, parse_json


def summarize_competitors(
    classified_businesses: list[dict[str, Any]],
    facts: list[dict[str, Any]],
    business_types: list[str],
    model: str,
    prompt: str,
    llm_fn: Callable[[str, str, str], LLMReply] = chat,
) -> tuple[list[dict], list[dict], list[dict], dict]:

    summaries = []
    output_facts = []
    escalations = []

    usage = {
        "input_tokens": 0,
        "output_tokens": 0,
        "seconds": 0.0,
        "cost_usd": 0.0,
    }
    cost_complete = True

    business_data = []
    relevant_ids_by_category: dict[str, set[str]] = {}
    uncertain_ids_by_category: dict[str, set[str]] = {}

    for business in classified_businesses:
        business_data.append({
            "place_id": business.get("place_id"),
            "name": business.get("name"),
            "primary_type": business.get("primary_type"),
            "types": business.get("types"),
            "rating": business.get("rating"),
            "review_count": business.get("review_count"),
            "price_level": business.get("price_level"),
            "opening_hours": business.get("opening_hours"),
            "business_status": business.get("business_status"),
            "classifications": business.get("classifications", []),
        })

        place_id = business.get("place_id")

        for classification in business.get("classifications", []):
            category = classification.get("business_type")

            if not category or not place_id:
                continue

            status = classification.get("status")

            if status == "relevant":
                relevant_ids_by_category.setdefault(category, set()).add(
                    place_id
                )
            elif status == "uncertain":
                uncertain_ids_by_category.setdefault(category, set()).add(
                    place_id
                )

    # Extract successful discovery search results from facts.
    # Each discovery fact contains a category and a result count.
    search_counts_by_category: dict[str, int] = {}

    for fact in facts:
        value = fact.get("value")

        if not isinstance(value, dict):
            continue

        category = value.get("category")
        count = value.get("count")

        if category in business_types and isinstance(count, int):
            search_counts_by_category[category] = (
                search_counts_by_category.get(category, 0) + count
            )

    # Case 1: No successful search result was recorded for the category.
    # This does not necessarily mean the category was never searched:
    # the API request may have failed before a discovery fact was created.
    categories_without_search_data = [
        category
        for category in business_types
        if category not in search_counts_by_category
    ]

    # Case 2: A successful search was recorded, but it returned zero results.
    categories_with_zero_results = [
        category
        for category, count in search_counts_by_category.items()
        if count == 0
    ]

    # Case 3: Businesses were discovered, but none was confirmed as relevant.
    categories_without_confirmed_competitors = [
        category
        for category, count in search_counts_by_category.items()
        if count > 0
        and not relevant_ids_by_category.get(category)
    ]

    user_message = json.dumps(
        {
            "business_types": business_types,
            "businesses": business_data,
            "facts": facts,
            "category_search_status": {
                "categories_without_search_data": (
                    categories_without_search_data
                ),
                "categories_with_zero_results": (
                    categories_with_zero_results
                ),
                "categories_without_confirmed_competitors": (
                    categories_without_confirmed_competitors
                ),
            },
        },
        ensure_ascii=False,
        default=str,
    )

    try:
        reply = llm_fn(model, prompt, user_message)

        usage["input_tokens"] += reply.input_tokens or 0
        usage["output_tokens"] += reply.output_tokens or 0
        usage["seconds"] += reply.seconds or 0

        if reply.cost_usd is None:
            cost_complete = False
        else:
            usage["cost_usd"] += reply.cost_usd

        parsed = parse_json(reply.text)
        raw_summaries = parsed.get("summaries")

        if not isinstance(raw_summaries, list):
            raise LLMError("LLM response must contain a summaries list.")

        valid_categories = set(business_types)
        valid_place_ids = {
            business.get("place_id")
            for business in classified_businesses
            if business.get("place_id")
        }

        seen_categories = set()

        for item in raw_summaries:
            if not isinstance(item, dict):
                escalations.append({
                    "question": "Can an invalid category summary be reviewed?",
                    "reason": "The LLM returned a summary that was not a JSON object.",
                    "choices": ["Retry the summary", "Review manually"],
                })
                continue

            business_type = item.get("business_type")
            competition_level = item.get("competition_level")
            market_gap = item.get("market_gap")
            summary_text = item.get("summary")
            competitor_ids = item.get("competitor_place_ids")
            evidence_ids = item.get("evidence_place_ids")
            limitations = item.get("limitations")

            try:
                if business_type not in valid_categories:
                    raise ValueError(
                        f"Unknown business category: {business_type}"
                    )

                if business_type in seen_categories:
                    raise ValueError(
                        f"Duplicate summary for: {business_type}"
                    )

                if competition_level not in {
                    "high", "moderate", "low", "uncertain"
                }:
                    raise ValueError(
                        f"Invalid competition level: {competition_level}"
                    )

                if market_gap not in {
                    "potential_gap", "no_clear_gap", "unknown"
                }:
                    raise ValueError(
                        f"Invalid market gap: {market_gap}"
                    )

                if (
                    not isinstance(summary_text, str)
                    or not summary_text.strip()
                ):
                    raise ValueError("Summary text must be non-empty.")

                if not isinstance(competitor_ids, list) or not all(
                    isinstance(value, str) for value in competitor_ids
                ):
                    raise ValueError(
                        "competitor_place_ids must be a list of strings."
                    )

                if not isinstance(evidence_ids, list) or not all(
                    isinstance(value, str) for value in evidence_ids
                ):
                    raise ValueError(
                        "evidence_place_ids must be a list of strings."
                    )

                if not isinstance(limitations, list) or not all(
                    isinstance(value, str) for value in limitations
                ):
                    raise ValueError(
                        "limitations must be a list of strings."
                    )

                if not set(competitor_ids).issubset(valid_place_ids):
                    raise ValueError(
                        f"Unknown competitor place_id in {business_type}."
                    )

                if not set(evidence_ids).issubset(valid_place_ids):
                    raise ValueError(
                        f"Unknown evidence place_id in {business_type}."
                    )

                if not set(competitor_ids).issubset(
                    relevant_ids_by_category.get(business_type, set())
                ):
                    raise ValueError(
                        f"A competitor in {business_type} "
                        "was not classified as relevant."
                    )

                # No successful search data:
                # We cannot determine the competition level or market gap.
                if business_type in categories_without_search_data:
                    competition_level = "uncertain"
                    market_gap = "unknown"

                    limitations.append(
                        "No successful discovery search result was recorded "
                        "for this category. The category may not have been "
                        "searched, or its search may have failed."
                    )

                # A successful search returned zero businesses:
                # This does not prove that no competitors exist.
                elif business_type in categories_with_zero_results:
                    competition_level = "uncertain"
                    market_gap = "unknown"

                    limitations.append(
                        "Google Places returned zero businesses for this "
                        "category. This does not prove that no competitors "
                        "exist in the area."
                    )

                # Businesses were discovered, but none was confirmed
                # as a relevant competitor by the classification step.
                elif (
                    business_type
                    in categories_without_confirmed_competitors
                ):
                    competition_level = "uncertain"
                    market_gap = "unknown"

                    limitations.append(
                        "Businesses were discovered for this category, "
                        "but none was confirmed as a relevant competitor. "
                        "This does not prove that the market has a gap."
                    )

                seen_categories.add(business_type)

                summary = {
                    "business_type": business_type,
                    "competition_level": competition_level,
                    "market_gap": market_gap,
                    "summary": summary_text,
                    "competitor_place_ids": competitor_ids,
                    "evidence_place_ids": evidence_ids,
                    "limitations": limitations,
                }
                summaries.append(summary)

                output_facts.append({
                    "claim": f"Competitive landscape for {business_type}",
                    "value": summary,
                    "type": "expert",
                    "evidence": {
                        "source": (
                            f"Google Places data and LLM: {model}; "
                            f"place_ids: {', '.join(evidence_ids)}"
                        ),
                        "retrieved_at": None,
                    },
                })

                if competition_level == "uncertain":
                    escalations.append({
                        "question": (
                            f"What is the actual competition level "
                            f"for {business_type}?"
                        ),
                        "reason": (
                            "Available evidence was insufficient "
                            "to determine competition level."
                        ),
                        "choices": [
                            "Provide additional competitor data",
                            "Verify the area manually",
                            "Keep the result uncertain",
                        ],
                    })

                if market_gap == "potential_gap":
                    escalations.append({
                        "question": (
                            f"Should the potential market gap "
                            f"for {business_type} be verified?"
                        ),
                        "reason": (
                            "The analysis suggests a possible market gap, "
                            "but this does not prove that no competitors exist."
                        ),
                        "choices": [
                            "Verify the potential gap",
                            "Accept as a preliminary finding",
                        ],
                    })

            except (ValueError, TypeError) as exc:
                escalations.append({
                    "question": (
                        f"Can the summary for {business_type} be reviewed?"
                    ),
                    "reason": str(exc),
                    "choices": [
                        "Retry the summary",
                        "Review the available evidence manually",
                    ],
                })

        missing_categories = valid_categories - seen_categories

        for category in sorted(missing_categories):
            escalations.append({
                "question": (
                    f"Can the competitive landscape for {category} "
                    "be investigated further?"
                ),
                "reason": (
                    "The LLM did not return a valid summary for this category."
                ),
                "choices": [
                    "Retry the summary",
                    "Review the available evidence manually",
                ],
            })

    except (LLMError, ValueError, TypeError, KeyError) as exc:
        escalations.append({
            "question": "Can the competitive landscape summary be reviewed?",
            "reason": f"Summary generation failed: {exc}",
            "choices": [
                "Retry the LLM call",
                "Review the input data",
                "Generate the summary manually",
            ],
        })

    usage["seconds"] = round(usage["seconds"], 2)

    usage["cost_usd"] = (
        round(usage["cost_usd"], 6)
        if cost_complete
        else None
    )

    return summaries, output_facts, escalations, usage
