
"""Classify discovered businesses against candidate project categories."""

import json
import math
from typing import Any, Callable

from experiments.shared.llm import LLMReply, LLMError, chat, parse_json
from experiments.competitors.config import (
    BUSINESS_CATEGORIES,
    BROAD_GOOGLE_TYPE_CANDIDATES,
)


BATCH_SIZE = 5
MAX_BATCH_ATTEMPTS = 2
MAX_RESPONSE_PREVIEW = 1000

VALID_STATUSES = {
    "relevant",
    "not_relevant",
    "uncertain",
}

ALL_PROJECT_CATEGORIES = list(BUSINESS_CATEGORIES)


# ---------------------------------------------------------
# Normalization helpers
# ---------------------------------------------------------

def _normalise_strings(values: Any) -> list[str]:
    """Return unique, non-empty strings from a list-like value."""

    if isinstance(values, str):
        values = [values]

    if not isinstance(values, list):
        return []

    return list(
        dict.fromkeys(
            value.strip()
            for value in values
            if isinstance(value, str) and value.strip()
        )
    )


def _get_google_types(business: dict[str, Any]) -> list[str]:
    """Collect Google Places types from all supported business fields."""

    values = []

    for field in (
        "primary_type",
        "types",
        "discovered_google_types",
        "discovery_google_types",
    ):
        values.extend(
            _normalise_strings(business.get(field))
        )

    return list(dict.fromkeys(values))


def _get_explicit_project_categories(
    business: dict[str, Any],
) -> list[str]:
    """Read project categories only if they match configured categories."""

    categories = []

    for field in (
        "requested_categories",
        "discovery_categories",
        "candidate_categories",
    ):
        categories.extend(
            category
            for category in _normalise_strings(
                business.get(field)
            )
            if category in BUSINESS_CATEGORIES
        )

    return list(dict.fromkeys(categories))


# ---------------------------------------------------------
# Candidate category selection
# ---------------------------------------------------------

def _get_candidate_categories(
    business: dict[str, Any],
    allowed_categories: list[str] | None = None,
) -> tuple[list[str], str]:
    """
    Select project categories that are plausible candidates.

    Google Places types are clues, not proof of business relevance.

    If allowed_categories is provided, candidates are restricted
    to those project categories.

    If allowed_categories is None, all configured project
    categories may be considered (backward-compatible behavior).
    """

    google_types = _get_google_types(business)

    candidates = set(
        _get_explicit_project_categories(business)
    )

    # Match configured Google Places types.
    for project_category, category_config in BUSINESS_CATEGORIES.items():
        configured_types = set(
            category_config.get("google_types", [])
        )

        if configured_types.intersection(google_types):
            candidates.add(project_category)

    # Match broad Google Places types.
    for google_type in google_types:
        candidates.update(
            BROAD_GOOGLE_TYPE_CANDIDATES.get(
                google_type,
                [],
            )
        )

    # Restrict candidates to the project's requested categories.
    if allowed_categories is not None:
        allowed = set(allowed_categories)
        candidates.intersection_update(allowed)

    ordered_candidates = [
        category
        for category in ALL_PROJECT_CATEGORIES
        if category in candidates
    ]

    if ordered_candidates:
        return ordered_candidates, "google_type_mapping"

    return [], "no_candidate_mapping"


# ---------------------------------------------------------
# Business information
# ---------------------------------------------------------

def _build_business_info(
    business: dict[str, Any],
    categories: list[str],
    candidate_reason: str,
) -> dict[str, Any]:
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
        "distance_from_site_m": business.get(
            "distance_from_site_m",
            business.get("distance_m"),
        ),
        "categories_to_check": categories,
        "candidate_selection_reason": candidate_reason,
        "discovery_google_types": _get_google_types(business),
        "discovery_origin": business.get(
            "discovery_origin",
            business.get("discovery_source"),
        ),
    }


# ---------------------------------------------------------
# Response validation helpers
# ---------------------------------------------------------

def _response_preview(text: str) -> str:
    """Return a safe, concise preview of the model response."""

    if not text or not text.strip():
        return "<empty response>"

    cleaned = text.strip()

    if len(cleaned) > MAX_RESPONSE_PREVIEW:
        cleaned = cleaned[:MAX_RESPONSE_PREVIEW] + "... <truncated>"

    return repr(cleaned)


def _validate_classifications(
    raw_classifications: Any,
    categories: list[str],
) -> list[dict[str, Any]]:
    """Validate one business's classifications."""

    if not isinstance(raw_classifications, list):
        raise LLMError(
            "Missing or invalid 'classifications' list."
        )

    valid = {}
    duplicates = set()

    for item in raw_classifications:
        if not isinstance(item, dict):
            continue

        category = item.get("business_type")

        if (
            not isinstance(category, str)
            or category not in categories
        ):
            continue

        if category in valid:
            duplicates.add(category)
            continue

        status = item.get("status")
        confidence = item.get("confidence")
        reason = item.get("reason")
        evidence = item.get("evidence")

        if status not in VALID_STATUSES:
            continue

        if (
            not isinstance(confidence, (int, float))
            or isinstance(confidence, bool)
            or not math.isfinite(confidence)
            or not 0 <= confidence <= 1
        ):
            continue

        if not isinstance(reason, str) or not reason.strip():
            continue

        if (
            not isinstance(evidence, list)
            or not evidence
            or not all(
                isinstance(value, str) and value.strip()
                for value in evidence
            )
        ):
            continue

        valid[category] = {
            "business_type": category,
            "status": status,
            "confidence": float(confidence),
            "reason": reason.strip(),
            "evidence": [
                value.strip()
                for value in evidence
            ],
        }

    if duplicates:
        raise LLMError(
            f"Duplicate classifications: {sorted(duplicates)}"
        )

    missing = [
        category
        for category in categories
        if category not in valid
    ]

    if missing:
        raise LLMError(
            f"Missing or invalid classifications for: {missing}. "
            f"Received valid categories: {sorted(valid)}."
        )

    return [
        valid[category]
        for category in categories
    ]


# ---------------------------------------------------------
# Classification result helpers
# ---------------------------------------------------------

def _empty_classification_result(
    business: dict[str, Any],
    categories: list[str] | None = None,
    candidate_reason: str | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    """Preserve a business when classification was not completed."""

    return {
        **business,
        "candidate_categories": categories or [],
        "candidate_selection_reason": candidate_reason,
        "classifications": [],
        "classification_complete": False,
        "classification_error": error,
    }


def _not_applicable_result(
    business: dict[str, Any],
) -> dict[str, Any]:
    """
    Preserve a business when no project category was specified.

    This is not a failed classification. There is no target
    project category against which to classify the business.
    """

    return {
        **business,
        "candidate_categories": [],
        "candidate_selection_reason": (
            "no_project_business_types_provided"
        ),
        "classifications": [],
        "classification_complete": True,
        "classification_error": None,
        "classification_mode": "not_applicable",
    }


# ---------------------------------------------------------
# Fact generation
# ---------------------------------------------------------

def _build_fact(
    business: dict[str, Any],
    classification: dict[str, Any],
    model_name: str,
) -> dict[str, Any]:
    """Build one expert classification fact."""

    place_id = business.get("place_id")

    business_name = (
        business.get("name")
        or place_id
        or "Unknown business"
    )

    return {
        "claim": (
            f"Classification of {business_name} "
            f"for {classification['business_type']}: "
            f"{classification['status']}"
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


# ---------------------------------------------------------
# Usage tracking
# ---------------------------------------------------------

def _record_usage(
    usage: dict[str, Any],
    reply: LLMReply,
) -> None:
    """Accumulate token, time, and cost usage."""

    usage["input_tokens"] += reply.input_tokens or 0
    usage["output_tokens"] += reply.output_tokens or 0
    usage["seconds"] += reply.seconds or 0

    if reply.cost_usd is None:
        usage["cost_known"] = False
    else:
        usage["cost_usd"] += reply.cost_usd


# ---------------------------------------------------------
# LLM batch classification
# ---------------------------------------------------------

def _classify_batch(
    batch: list[dict[str, Any]],
    model: str,
    prompt: str,
    llm_fn: Callable[[str, str, str], LLMReply],
    usage: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    """Call the LLM and validate every business in the batch."""

    user_message = json.dumps(
        {
            "businesses": [
                entry["info"]
                for entry in batch
            ]
        },
        ensure_ascii=False,
        default=str,
    )

    usage["calls"] += 1

    reply = llm_fn(
        model,
        prompt,
        user_message,
    )

    _record_usage(
        usage,
        reply,
    )

    if not reply.text or not reply.text.strip():
        raise LLMError(
            f"Model returned an empty response. "
            f"Model: {model}. "
            f"Output tokens: {reply.output_tokens}."
        )

    try:
        response = parse_json(reply.text)

    except LLMError as exc:
        raise LLMError(
            f"Could not parse model response: {exc}. "
            f"Model: {model}. "
            f"Response preview: {_response_preview(reply.text)}"
        ) from exc

    if not isinstance(response, dict):
        raise LLMError(
            "LLM response must be a JSON object. "
            f"Received: {type(response).__name__}. "
            f"Response preview: {_response_preview(reply.text)}"
        )

    raw_results = response.get("results")

    if not isinstance(raw_results, list):
        raise LLMError(
            "Missing or invalid 'results' list. "
            f"Response keys: {list(response.keys())}. "
            f"Response preview: {_response_preview(reply.text)}"
        )

    expected_ids = {
        entry["business"]["place_id"]
        for entry in batch
    }

    results_by_id = {}

    for item in raw_results:
        if not isinstance(item, dict):
            continue

        result_id = item.get("place_id")

        if result_id not in expected_ids:
            continue

        if result_id in results_by_id:
            raise LLMError(
                f"Duplicate result for place_id {result_id}."
            )

        results_by_id[result_id] = item

    validated = {}

    for entry in batch:
        place_id = entry["business"]["place_id"]
        result = results_by_id.get(place_id)

        if result is None:
            raise LLMError(
                f"Missing result for place_id {place_id}. "
                f"Expected IDs: {sorted(expected_ids)}. "
                f"Received IDs: {sorted(results_by_id)}."
            )

        validated[place_id] = _validate_classifications(
            result.get("classifications"),
            entry["categories"],
        )

    return validated


# ---------------------------------------------------------
# Main classification pipeline
# ---------------------------------------------------------

def classify_competitors(
    businesses: list[dict[str, Any]],
    model: str,
    prompt: str,
    llm_fn: Callable[[str, str, str], LLMReply] = chat,
    business_types: list[str] | None = None,
) -> tuple[list[dict], list[dict], list[dict], dict]:
    """
    Select candidate categories and classify businesses in batches.

    When business_types is empty:
        - No project-specific classification is performed.
        - Every discovered business is preserved.
        - Businesses can be grouped later by Google Places type.

    When business_types contains categories:
        - Candidate categories are restricted to the requested types.
        - Matching businesses are classified by the LLM.

    When business_types is None:
        - Backward-compatible behavior: all configured categories
          may be considered.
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

    # -----------------------------------------------------
    # 1. General discovery mode: no project categories.
    # -----------------------------------------------------

    if business_types is not None and not business_types:
        for business in businesses:
            if not business.get("place_id"):
                classified_businesses.append(
                    _empty_classification_result(
                        business,
                        categories=[],
                        candidate_reason=(
                            "no_project_business_types_provided"
                        ),
                        error="Business has no place_id.",
                    )
                )

                escalations.append({
                    "type": "business_missing_place_id",
                    "reason": (
                        f"{business.get('name', 'Unknown business')} "
                        "has no place_id."
                    ),
                    "choices": [
                        "Provide a place_id",
                        "Keep the business without classification",
                    ],
                })

                continue

            classified_businesses.append(
                _not_applicable_result(business)
            )

        return (
            classified_businesses,
            facts,
            escalations,
            usage,
        )

    # -----------------------------------------------------
    # 2. Determine allowed project categories.
    # -----------------------------------------------------

    allowed_categories = (
        _normalise_strings(business_types)
        if business_types is not None
        else None
    )

    businesses_to_classify = []

    # -----------------------------------------------------
    # 3. Select candidates for each business.
    # -----------------------------------------------------

    for business in businesses:
        place_id = business.get("place_id")

        categories, candidate_reason = _get_candidate_categories(
            business,
            allowed_categories=allowed_categories,
        )

        if not place_id:
            classified_businesses.append(
                _empty_classification_result(
                    business,
                    categories=categories,
                    candidate_reason=candidate_reason,
                    error="Business has no place_id.",
                )
            )

            escalations.append({
                "type": "business_missing_place_id",
                "reason": (
                    f"{business.get('name', 'Unknown business')} "
                    "has no place_id."
                ),
                "choices": [
                    "Provide a place_id",
                    "Keep the business without classification",
                ],
            })

            continue

        # No candidate means no classification call is necessary.
        if not categories:
            classified_businesses.append({
                **business,
                "candidate_categories": [],
                "candidate_selection_reason": candidate_reason,
                "classifications": [],
                "classification_complete": True,
                "classification_error": None,
            })
            continue

        info = _build_business_info(
            business,
            categories,
            candidate_reason,
        )

        businesses_to_classify.append({
            "business": business,
            "info": info,
            "categories": categories,
            "candidate_reason": candidate_reason,
        })

    # -----------------------------------------------------
    # 4. Process batches.
    # -----------------------------------------------------

    for start in range(
        0,
        len(businesses_to_classify),
        BATCH_SIZE,
    ):
        batch = businesses_to_classify[
            start:start + BATCH_SIZE
        ]

        validated_results = None
        last_error = None

        for attempt in range(1, MAX_BATCH_ATTEMPTS + 1):
            try:
                validated_results = _classify_batch(
                    batch=batch,
                    model=model,
                    prompt=prompt,
                    llm_fn=llm_fn,
                    usage=usage,
                )
                break

            except (
                LLMError,
                ValueError,
                TypeError,
                KeyError,
                AttributeError,
            ) as exc:
                last_error = (
                    f"Attempt {attempt}/{MAX_BATCH_ATTEMPTS}: {exc}"
                )

        # -------------------------------------------------
        # 5. Preserve businesses if the batch failed.
        # -------------------------------------------------

        if validated_results is None:
            for entry in batch:
                business = entry["business"]

                classified_businesses.append(
                    _empty_classification_result(
                        business,
                        categories=entry["categories"],
                        candidate_reason=entry["candidate_reason"],
                        error=last_error,
                    )
                )

                escalations.append({
                    "type": "business_classification_failed",
                    "place_id": business.get("place_id"),
                    "business_name": business.get("name"),
                    "reason": last_error or "Classification failed.",
                    "choices": [
                        "Retry classification",
                        "Keep unclassified",
                    ],
                })

            continue

        # -------------------------------------------------
        # 6. Commit validated classifications.
        # -------------------------------------------------

        for entry in batch:
            business = entry["business"]
            place_id = business["place_id"]

            classifications = validated_results[place_id]

            classified_businesses.append({
                **business,
                "candidate_categories": entry["categories"],
                "candidate_selection_reason": entry["candidate_reason"],
                "classifications": classifications,
                "classification_complete": True,
                "classification_error": None,
            })

            for classification in classifications:
                facts.append(
                    _build_fact(
                        business=business,
                        classification=classification,
                        model_name=model,
                    )
                )

    # -----------------------------------------------------
    # 7. Restore original discovery order.
    # -----------------------------------------------------

    order = {
        business.get("place_id"): index
        for index, business in enumerate(businesses)
    }

    classified_businesses.sort(
        key=lambda item: order.get(
            item.get("place_id"),
            len(order),
        )
    )

    # -----------------------------------------------------
    # 8. Finalize usage.
    # -----------------------------------------------------

    usage["seconds"] = round(
        usage["seconds"],
        3,
    )

    usage["cost_usd"] = (
        round(usage["cost_usd"], 6)
        if usage["cost_known"]
        else None
    )

    return (
        classified_businesses,
        facts,
        escalations,
        usage,
    )
