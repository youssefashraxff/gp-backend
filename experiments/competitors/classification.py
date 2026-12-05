
"""Classify discovered businesses and identify their competitive segments."""

import json
from typing import Any, Callable

from experiments.shared.llm import LLMReply, LLMError, chat, parse_json


BATCH_SIZE = 5

VALID_STATUSES = {"relevant", "not_relevant", "uncertain"}


def _build_business_info(business: dict[str, Any]) -> dict[str, Any]:
    """Build the information sent to the classification model."""

    requested_categories = business.get("requested_categories") or []
    discovery_categories = business.get("discovery_categories") or []

    categories = requested_categories or discovery_categories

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
        "categories_to_check": categories,
        "exploratory_discovery": not bool(requested_categories),
    }


def _validate_classifications(
    raw_classifications: Any,
    categories: list[str],
) -> list[dict]:
    """
    Validate relevance and segmentation for supplied categories.

    A relevant classification must have evidence.
    A specific segment must also have segment evidence.
    Non-relevant and uncertain businesses cannot receive a definite segment.
    """

    if not isinstance(raw_classifications, list):
        raise LLMError("Missing or invalid classifications list.")

    valid = []
    seen_categories = set()

    for item in raw_classifications:
        if not isinstance(item, dict):
            continue

        category = item.get("business_type")
        status = item.get("status")
        confidence = item.get("confidence")
        reason = item.get("reason")
        evidence = item.get("evidence")

        segment = item.get("segment")
        segment_confidence = item.get("segment_confidence")
        segment_reason = item.get("segment_reason")
        segment_evidence = item.get("segment_evidence")

        # Ignore unexpected or duplicate categories.
        if category not in categories or category in seen_categories:
            continue

        if status not in VALID_STATUSES:
            continue

        if (
            not isinstance(confidence, (int, float))
            or isinstance(confidence, bool)
            or not 0 <= confidence <= 1
        ):
            continue

        if not isinstance(reason, str) or not reason.strip():
            continue

        if (
            not isinstance(evidence, list)
            or not all(
                isinstance(value, str) and value.strip()
                for value in evidence
            )
        ):
            continue

        if not isinstance(segment, str) or not segment.strip():
            continue

        if (
            not isinstance(segment_confidence, (int, float))
            or isinstance(segment_confidence, bool)
            or not 0 <= segment_confidence <= 1
        ):
            continue

        if not isinstance(segment_reason, str) or not segment_reason.strip():
            continue

        if (
            not isinstance(segment_evidence, list)
            or not all(
                isinstance(value, str) and value.strip()
                for value in segment_evidence
            )
        ):
            continue

        # A relevant classification must be supported by evidence.
        if status == "relevant" and not evidence:
            continue

        # Non-relevant and uncertain classifications must not claim
        # a definite segment.
        if status != "relevant":
            segment = "unknown"
            segment_confidence = 0.0
            segment_reason = (
                "The business was not confirmed as relevant to this category."
            )
            segment_evidence = []

            # These statuses do not need supporting evidence under
            # the classification prompt's rules.
            evidence = []

        # A specific segment must have supporting evidence.
        elif segment.strip().lower() != "unknown" and not segment_evidence:
            continue

        # Unknown segment means the business is relevant, but its
        # more specific segment could not be established.
        if segment.strip().lower() == "unknown":
            segment = "unknown"
            segment_confidence = 0.0
            segment_evidence = []

            if not segment_reason.strip():
                segment_reason = (
                    "Insufficient information to identify the segment."
                )

        valid.append({
            "business_type": category,
            "status": status,
            "confidence": confidence,
            "reason": reason.strip(),
            "evidence": evidence,
            "segment": segment.strip(),
            "segment_confidence": segment_confidence,
            "segment_reason": segment_reason.strip(),
            "segment_evidence": segment_evidence,
        })

        seen_categories.add(category)

    return valid


def _empty_classification_result(
    business: dict[str, Any],
) -> dict[str, Any]:
    """Return a business record with no completed classifications."""

    return {
        **business,
        "classifications": [],
        "classification_complete": False,
    }


def _build_fact(
    business: dict[str, Any],
    classification: dict[str, Any],
    model_name: str,
) -> dict[str, Any]:
    """Build one expert classification fact."""

    place_id = business.get("place_id")
    business_name = business.get("name") or place_id or "Unknown business"

    return {
        "claim": (
            f"Classification of {business_name} "
            f"for {classification['business_type']}: "
            f"{classification['status']}; "
            f"segment: {classification['segment']}"
        ),
        "value": {
            "place_id": place_id,
            "business_name": business.get("name"),
            **classification,
        },
        "type": "expert",
        "evidence": {
            "source": (
                f"Supplied Google Places data, place_id: {place_id}; "
                f"LLM: {model_name}"
            ),
            "retrieved_at": None,
        },
    }


def classify_competitors(
    businesses: list[dict[str, Any]],
    model: str,
    prompt: str,
    llm_fn: Callable[[str, str, str], LLMReply] = chat,
) -> tuple[list[dict], list[dict], list[dict], dict]:
    """
    Classify businesses in batches.

    Each batch is validated before any of its results are added.
    If a batch fails, its businesses are added once as unclassified.
    """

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

    businesses_to_classify = []

    # ---------------------------------------------------------
    # 1. Prepare businesses
    # ---------------------------------------------------------

    for business in businesses:
        place_id = business.get("place_id")

        requested_categories = business.get("requested_categories") or []
        discovery_categories = business.get("discovery_categories") or []

        categories = requested_categories or discovery_categories

        if not place_id:
            classified_businesses.append(
                _empty_classification_result(business)
            )

            escalations.append({
                "question": "Which business should be classified?",
                "reason": (
                    f"{business.get('name', 'Unknown business')} "
                    "has no place_id."
                ),
                "choices": [
                    "Provide a place_id",
                    "Skip classification",
                ],
            })
            continue

        if not categories:
            classified_businesses.append(
                _empty_classification_result(business)
            )

            escalations.append({
                "question": (
                    "Which category should this business be classified under?"
                ),
                "reason": (
                    f"No categories are available for "
                    f"{business.get('name', place_id)}."
                ),
                "choices": [
                    "Provide a category",
                    "Skip classification",
                ],
            })
            continue

        businesses_to_classify.append({
            "business": business,
            "info": _build_business_info(business),
            "categories": categories,
        })

    # ---------------------------------------------------------
    # 2. Process batches
    # ---------------------------------------------------------

    for start in range(0, len(businesses_to_classify), BATCH_SIZE):
        batch = businesses_to_classify[start:start + BATCH_SIZE]

        user_message = json.dumps(
            {
                "businesses": [
                    item["info"]
                    for item in batch
                ],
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

            if not isinstance(response, dict):
                raise LLMError("LLM response must be a JSON object.")

            raw_results = response.get("results")

            if not isinstance(raw_results, list):
                raise LLMError("Missing or invalid results list.")

            # Map results by place_id and reject duplicate IDs.
            results_by_id = {}

            for item in raw_results:
                if not isinstance(item, dict):
                    continue

                result_id = item.get("place_id")

                if not result_id:
                    continue

                if result_id in results_by_id:
                    raise LLMError(
                        f"Duplicate classification result for place_id "
                        f"{result_id}."
                    )

                results_by_id[result_id] = item

            # -------------------------------------------------
            # 3. Validate the entire batch before appending
            # -------------------------------------------------

            validated_batch = []

            for entry in batch:
                business = entry["business"]
                place_id = business["place_id"]
                categories = entry["categories"]

                result = results_by_id.get(place_id)

                if result is None:
                    raise LLMError(
                        f"Missing classification result for place_id "
                        f"{place_id}."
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

                validated_batch.append({
                    "business": business,
                    "classifications": valid_classifications,
                    "missing_categories": missing_categories,
                })

            # -------------------------------------------------
            # 4. Commit the batch only after validation succeeds
            # -------------------------------------------------

            for item in validated_batch:
                business = item["business"]
                valid_classifications = item["classifications"]
                missing_categories = item["missing_categories"]

                place_id = business["place_id"]

                classified_businesses.append({
                    **business,
                    "classifications": valid_classifications,
                    "classification_complete": not bool(missing_categories),
                })

                if missing_categories:
                    escalations.append({
                        "question": (
                            f"Some categories were not classified for "
                            f"{business.get('name', place_id)}."
                        ),
                        "reason": (
                            f"Missing or invalid classifications: "
                            f"{missing_categories}"
                        ),
                        "choices": [
                            "Retry classification",
                            "Keep the available classifications",
                        ],
                    })

                for classification in valid_classifications:
                    facts.append(
                        _build_fact(
                            business=business,
                            classification=classification,
                            model_name=getattr(reply, "model", model),
                        )
                    )

        except (LLMError, ValueError, TypeError, KeyError, AttributeError) as exc:
            # No partial results from this batch were committed.
            # Add each business exactly once as unclassified.
            for entry in batch:
                business = entry["business"]
                place_id = business["place_id"]

                classified_businesses.append(
                    _empty_classification_result(business)
                )

                escalations.append({
                    "question": (
                        f"Could not classify "
                        f"{business.get('name', place_id)}."
                    ),
                    "reason": str(exc),
                    "choices": [
                        "Retry classification",
                        "Keep unclassified",
                    ],
                })

    # ---------------------------------------------------------
    # 5. Finalize usage
    # ---------------------------------------------------------

    usage["seconds"] = round(usage["seconds"], 2)

    usage["cost_usd"] = (
        round(usage["cost_usd"], 6)
        if usage["cost_known"]
        else None
    )

    return classified_businesses, facts, escalations, usage
