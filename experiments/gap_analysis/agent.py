
"""
X3 Gap Analysis Agent.

Input:
    - X2 Market Research output.

The agent identifies potential market gaps using existing
research facts. The LLM selects fact IDs, and Python reconstructs
the evidence from the original facts.
"""

from __future__ import annotations

import json
from typing import Any

from experiments.shared.llm import (
    LLMReply,
    chat,
    parse_json,
)


DEFAULT_MODEL = "gemini/gemini-2.5-flash"



def extract_facts(market: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract facts from the Market Research output."""

    candidates = [
        market.get("facts"),
        market.get("output", {}).get("facts"),
        market.get("output", {}).get("analysis", {}).get("facts"),
    ]

    for facts in candidates:
        if isinstance(facts, list):
            return [
                fact for fact in facts
                if isinstance(fact, dict)
            ]

    raise ValueError(
        "Could not find facts in the Market Research JSON. "
        "Check its actual structure."
    )


def build_user_prompt(
    market_facts: list[dict[str, Any]],
) -> str:
    """Prepare Market Research facts for the LLM."""

    user_data = {
        "market_research": {
            "facts": market_facts,
        }
    }

    return (
        "Analyze the following Market Research facts and identify "
        "potential gaps and underserved market opportunities.\n\n"
        "Use only the supplied facts as evidence.\n"
        "Return valid JSON according to the system instructions.\n\n"
        "INPUT DATA:\n"
        + json.dumps(user_data, ensure_ascii=False, indent=2)
    )



def validate(
    result: dict[str, Any],
    market_facts: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Validate the fact IDs selected by the LLM.

    Evidence is reconstructed from the original Market Research facts.
    Invalid fact IDs are rejected.
    """

    if not isinstance(result, dict):
        raise ValueError("Model output must be a JSON object.")

    gaps = result.get("gaps")

    if not isinstance(gaps, dict):
        raise ValueError("Missing or invalid 'gaps' object.")

    candidates = gaps.get("candidates")

    if not isinstance(candidates, list):
        raise ValueError("Missing or invalid 'candidates' list.")

    # Build an index using original facts.
    fact_index: dict[str, dict[str, Any]] = {}

    for fact in market_facts:
        fact_id = fact.get("id") or fact.get("fact_id")

        if fact_id is None:
            continue

        fact_id = str(fact_id)

        if fact_id in fact_index:
            raise ValueError(f"Duplicate fact ID: {fact_id}")

        fact_index[fact_id] = fact

    validated_candidates = []

    for candidate in candidates:

        if not isinstance(candidate, dict):
            continue

        supporting_ids = candidate.get("supporting_fact_ids", [])

        if not isinstance(supporting_ids, list):
            supporting_ids = []

        valid_ids = []
        evidence = []
        invalid_ids = []

        for fact_id in supporting_ids:

            fact_id = str(fact_id)

            if fact_id not in fact_index:
                invalid_ids.append(fact_id)
                continue

            if fact_id in valid_ids:
                continue

            valid_ids.append(fact_id)

            # Retrieve evidence from the original input.
            evidence.append({
                "fact_id": fact_id,
                "fact": fact_index[fact_id],
            })

        # Reject gaps without valid evidence.
        if not valid_ids:
            continue

        confidence = candidate.get("confidence", "low")

        if confidence not in {"high", "medium", "low"}:
            confidence = "low"

        validated_candidates.append({
            "id": candidate.get("id"),
            "title": candidate.get("title", ""),
            "description": candidate.get("description", ""),
            "supporting_fact_ids": valid_ids,
            "evidence": evidence,
            "confidence": confidence,
            "invalid_fact_ids": invalid_ids,
        })

    return {
        "status": result.get("status", "success"),
        "gaps": {
            "candidates": validated_candidates,
        },
    }


# ---------------------------------------------------------
# 4. Run Gap Analysis
# ---------------------------------------------------------

def run_gap_analysis(
    market: dict[str, Any],
    system_prompt: str,
    model: str = DEFAULT_MODEL,
) -> tuple[dict[str, Any], LLMReply]:
    """
    Execute the complete Gap Analysis agent.

    Args:
        market: Loaded X2 Market Research output.
        system_prompt: Selected prompt content.
        model: Model used for the experiment.

    Returns:
        Validated Gap Analysis result and LLM usage information.
    """

    if not system_prompt.strip():
        raise ValueError("The system prompt cannot be empty.")

    # Extract Market Research facts.
    market_facts = extract_facts(market)

    if not market_facts:
        raise ValueError("Market Research contains no facts.")

    # Prepare the LLM input.
    user_prompt = build_user_prompt(market_facts)

    # Call the shared LLM wrapper.
    reply = chat(
        model=model,
        system=system_prompt,
        user=user_prompt,
        json_mode=True,
        temperature=0,
        max_tokens=8000,
    )

    # Parse the model response.
    parsed_result = parse_json(reply.text)

    # Validate the selected fact IDs.
    validated_result = validate(
        result=parsed_result,
        market_facts=market_facts,
    )

    return validated_result, reply
