"""Classify discovered businesses against competitor categories."""

import json
from typing import Any, Callable

from experiments.shared.llm import LLMReply, LLMError, chat, parse_json


BATCH_SIZE = 5


def _build_business_info(business: dict[str, Any]) -> dict[str, Any]:
    """Build the information sent to the classification model."""

    return {
        "place_id": business.get("place_id"),
        "name": business.get("name"),
        "primary_type": business.get("primary_type"),
        "types": business.get("types"),
        "address": business.get("address"),
        "rating": business.get("rating"),
        "review_count": business.get("review_count"),
        "price_level": business.get("price_level"),
        "opening_hours": business.get("opening_hours"),
        "business_status": business.get("business_status"),
        "categories_to_check": (
            business.get("requested_categories")
            or business.get("discovery_categories")
            or []
        ),
        "exploratory_discovery": not bool(
            business.get("requested_categories")
        ),
    }


def _validate_classifications(
    raw_classifications: Any,
    categories: list[str],
) -> list[dict]:
    """Keep only valid classifications for the supplied categories."""

    if not isinstance(raw_classifications, list):
        raise LLMError("Missing or invalid classifications list")

    valid = []

    for item in raw_classifications:
        if not isinstance(item, dict):
            continue

        category = item.get("business_type")
        status = item.get("status")
        confidence = item.get("confidence")
        reason = item.get("reason")
        evidence = item.get("evidence")

        if category not in categories:
            continue

        if status not in {"relevant", "not_relevant", "uncertain"}:
            continue

        if (
            not isinstance(confidence, (int, float))
            or isinstance(confidence, bool)
            or not 0 <= confidence <= 1
        ):
            continue

        if not isinstance(reason, str):
            continue

        if (
            not isinstance(evidence, list)
            or not all(isinstance(item, str) for item in evidence)
        ):
            continue

        valid.append({
            "business_type": category,
            "status": status,
            "confidence": confidence,
            "reason": reason,
            "evidence": evidence,
        })

    return valid


def classify_competitors(
    businesses: list[dict[str, Any]],
    model: str,
    prompt: str,
    llm_fn: Callable[[str, str, str], LLMReply] = chat,
) -> tuple[list[dict], list[dict], list[dict], dict]:

    classified_businesses = []
    facts = []
    escalations = []

    usage = {
        "model": model,
        "input_tokens": 0,
        "output_tokens": 0,
        "seconds": 0.0,
        "cost_usd": 0.0,
        "cost_known": True,
        "calls": 0,
    }

    # Prepare businesses before creating batches.
    businesses_to_classify = []

    for business in businesses:
        place_id = business.get("place_id")
        categories = (
            business.get("requested_categories")
            or business.get("discovery_categories")
            or []
        )

        if not place_id:
            classified_businesses.append({
                **business,
                "classifications": [],
            })
            escalations.append({
                "question": "Which business should be classified?",
                "reason": (
                    f"{business.get('name', 'Unknown business')} "
                    "has no place_id."
                ),
                "choices": ["Provide a place_id", "Skip classification"],
            })
            continue

        if not categories:
            classified_businesses.append({
                **business,
                "classifications": [],
            })
            escalations.append({
                "question": (
                    "Which category should this business be classified under?"
                ),
                "reason": (
                    f"No categories are available for "
                    f"{business.get('name', place_id)}."
                ),
                "choices": ["Provide a category", "Skip classification"],
            })
            continue

        businesses_to_classify.append({
            "business": business,
            "info": _build_business_info(business),
            "categories": categories,
        })

    # Process businesses in batches to reduce LLM calls.
    for start in range(0, len(businesses_to_classify), BATCH_SIZE):
        batch = businesses_to_classify[start:start + BATCH_SIZE]

        user_message = json.dumps(
            {
                "businesses": [item["info"] for item in batch],
            },
            ensure_ascii=False,
            default=str,
        )

        try:
            usage["calls"] += 1

            reply = llm_fn(model, prompt, user_message)

            usage["input_tokens"] += reply.input_tokens or 0
            usage["output_tokens"] += reply.output_tokens or 0
            usage["seconds"] += reply.seconds or 0

            if reply.cost_usd is None:
                usage["cost_known"] = False
            else:
                usage["cost_usd"] += reply.cost_usd

            response = parse_json(reply.text)
            raw_results = response.get("results")

            if not isinstance(raw_results, list):
                raise LLMError("Missing or invalid results list")

            # Match each returned result to its original business.
            results_by_id = {}

            for item in raw_results:
                if not isinstance(item, dict):
                    continue

                result_id = item.get("place_id")

                if result_id in results_by_id:
                    continue

                results_by_id[result_id] = item

            for entry in batch:
                business = entry["business"]
                place_id = business["place_id"]
                categories = entry["categories"]

                result = results_by_id.get(place_id)

                if result is None:
                    raise LLMError(
                        f"Missing classification result for place_id {place_id}"
                    )

                valid_classifications = _validate_classifications(
                    result.get("classifications"),
                    categories,
                )

                classified_categories = {
                    item["business_type"]
                    for item in valid_classifications
                }

                missing_categories = [
                    category
                    for category in categories
                    if category not in classified_categories
                ]

                if missing_categories:
                    escalations.append({
                        "question": (
                            f"Some categories were not classified for "
                            f"{business.get('name', place_id)}."
                        ),
                        "reason": (
                            f"Missing classifications: {missing_categories}"
                        ),
                        "choices": [
                            "Retry classification",
                            "Keep the available classifications",
                        ],
                    })

                classified_businesses.append({
                    **business,
                    "classifications": valid_classifications,
                })

                for item in valid_classifications:
                    facts.append({
                        "claim": (
                            f"LLM classification of "
                            f"{business.get('name', place_id)} "
                            f"as {item['business_type']}: {item['status']}"
                        ),
                        "value": {
                            "place_id": place_id,
                            **item,
                        },
                        "type": "expert",
                        "evidence": {
                            "source": (
                                f"Google Places data, place_id: {place_id}; "
                                f"LLM: {reply.model}"
                            ),
                            "retrieved_at": None,
                        },
                    })

        except (LLMError, ValueError, TypeError, KeyError) as exc:
            # If a batch fails, keep all its businesses unclassified.
            for entry in batch:
                business = entry["business"]
                place_id = business["place_id"]

                classified_businesses.append({
                    **business,
                    "classifications": [],
                })

                escalations.append({
                    "question": (
                        f"Could not classify {business.get('name', place_id)}."
                    ),
                    "reason": str(exc),
                    "choices": [
                        "Retry classification",
                        "Keep unclassified",
                    ],
                })

    usage["seconds"] = round(usage["seconds"], 2)
    usage["cost_usd"] = (
        round(usage["cost_usd"], 6)
        if usage["cost_known"]
        else None
    )

    return classified_businesses, facts, escalations, usage