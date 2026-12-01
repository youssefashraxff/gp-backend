
"""Gap analysis experiment (X3).

Uses basic test-site context and a selected saved Market Research output.
Makes one LLM call. The model selects supporting fact IDs; Python validates
those IDs and constructs evidence from the saved X2 evidence pack.

Run:
    python -m experiments.gap_analysis.run --site site_01 --prompt v1 --model <model>
"""

import json
from pathlib import Path
from typing import Any

from experiments.shared.llm import LLMError, chat, parse_json
from experiments.shared.runner import (
    RunConfig,
    load_prompt,
    main,
)

AGENT = "gap_analysis"

# Change this filename to test a different Market Research run.
MARKET_RUN_FILENAME = (
    "20261130T115744454908__synthesis-v1__gemini-gemini-4-hydrogen-low__site_01.json"
)

# Locate the Market Research runs folder relative to this file.
MARKET_RUNS_DIR = (
    Path(__file__).resolve().parents[1]
    / "market_research"
    / "runs"
)


def build_site_facts(site: dict[str, Any]) -> list[dict[str, Any]]:
    """Turn available test-site fields into identifiable context facts."""
    fields = {
        "SITE_NAME": ("Site name", site.get("name")),
        "SITE_LAT": ("Site latitude", site.get("lat")),
        "SITE_LNG": ("Site longitude", site.get("lng")),
        "SITE_AREA_TYPE": ("Area type", site.get("area_type")),
        "SITE_BUSINESS_TYPES": ("Business types", site.get("business_types")),
    }

    facts = []

    for fact_id, (label, value) in fields.items():
        if value is None or value == "":
            continue

        facts.append({
            "id": fact_id,
            "claim": f"{label}: {value}",
            "value": value,
        })

    return facts


def build_source_map(
    market_output: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Index only citable X2 sources by their existing source IDs."""
    source_map = {}

    for source in market_output.get("evidence_pack") or []:
        source_id = source.get("id")
        url = source.get("url")

        if source_id and source.get("citable_url") and url:
            source_map[source_id] = {
                "url": url,
                "retrieved_at": source.get("retrieved_at") or "",
            }

    return source_map


def prepare_market_facts(
    market_output: dict[str, Any],
    source_map: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Prepare X2 facts and retain only source IDs that exist in its evidence pack."""
    facts = []

    for fact in market_output.get("facts") or []:
        fact_id = fact.get("id")

        if not fact_id:
            continue

        source_ids = fact.get("valid_source_ids") or fact.get("source_ids") or []
        valid_source_ids = [
            source_id for source_id in source_ids
            if source_id in source_map
        ]

        facts.append({
            "id": fact_id,
            "claim": fact.get("claim", ""),
            "value": fact.get("value"),
            "unit": fact.get("unit"),
            "group": fact.get("group"),
            "business_type": fact.get("business_type"),
            "source_ids": valid_source_ids,
        })

    return facts


def build_output(
    raw: dict[str, Any],
    site_id: str,
    site_facts: list[dict[str, Any]],
    market_facts: list[dict[str, Any]],
    source_map: dict[str, dict[str, Any]],
    cost_usd: float | None,
) -> dict[str, Any]:
    """Validate model-selected fact IDs and build the shared scoring output."""

    known_facts = {
        fact["id"]: fact
        for fact in site_facts + market_facts
    }

    candidates = (raw.get("gaps") or {}).get("candidates") or []

    output_facts = []
    accepted_candidates = []

    for candidate in candidates:
        supporting_ids = candidate.get("supporting_fact_ids") or []

        # Reject IDs that were not supplied to the model.
        valid_ids = [
            fact_id for fact_id in supporting_ids
            if fact_id in known_facts
        ]

        # A gap without valid supporting facts cannot be accepted.
        if not valid_ids:
            continue

        # Prefer actual Market Research URLs as evidence.
        evidence = None

        for fact_id in valid_ids:
            supporting_fact = known_facts[fact_id]

            for source_id in supporting_fact.get("source_ids", []):
                if source_id in source_map:
                    evidence = source_map[source_id]
                    break

            if evidence:
                break

        # Site context comes from the test-site JSON, not X2.
        if evidence is None:
            has_site_fact = any(
                fact_id.startswith("SITE_") for fact_id in valid_ids
            )

            if has_site_fact:
                evidence = {
                    "url": f"test_site:{site_id}",
                    "retrieved_at": "",
                }
            else:
                # No usable evidence source: reject the candidate.
                continue

        title = candidate.get("title", "").strip()
        description = candidate.get("description", "").strip()

        if not title or not description:
            continue

        accepted = {
            "id": candidate.get("id") or f"G{len(accepted_candidates) + 1}",
            "title": title,
            "description": description,
            "supporting_fact_ids": valid_ids,
            "confidence": candidate.get("confidence", "low"),
        }

        if accepted["confidence"] not in {"high", "medium", "low"}:
            accepted["confidence"] = "low"

        accepted_candidates.append(accepted)

        output_facts.append({
            "id": accepted["id"],
            "claim": f"{title}: {description}",
            "value": description,
            "type": "retrieved",
            "supporting_fact_ids": valid_ids,
            "confidence": accepted["confidence"],
            "evidence": {
                "source": evidence["url"],
                "retrieved_at": evidence["retrieved_at"],
            },
        })

    status = raw.get("status", "success")

    if not accepted_candidates:
        status = "insufficient_evidence"

    return {
        "status": status,
        "facts": output_facts,
        "gaps": {
            "candidates": accepted_candidates,
        },
        "escalations": [],
        "summary": (
            f"Identified {len(accepted_candidates)} supported development "
            "opportunities using available site context and market research."
            if accepted_candidates
            else "Insufficient supported evidence to identify development opportunities."
        ),
        "cost_usd": cost_usd,
    }


def run(site: dict[str, Any], config: RunConfig) -> dict[str, Any]:
    # 1. Load the selected prompt version.
    prompt = load_prompt(AGENT, config.prompt_version)

    # 2. Load the selected Market Research output.
    market_run_path = MARKET_RUNS_DIR / MARKET_RUN_FILENAME

    if not market_run_path.is_file():
        raise FileNotFoundError(
            f"Market Research run not found: {market_run_path}"
        )

    market_data = json.loads(
        market_run_path.read_text(encoding="utf-8")
    )

    if market_data.get("site_id") != site["site_id"]:
        raise ValueError(
            f"Selected Market Research run belongs to "
            f"'{market_data.get('site_id')}', not '{site['site_id']}'."
        )

    market_output = market_data["output"]

    # 3. Prepare the inputs.
    site_facts = build_site_facts(site)

    source_map = build_source_map(market_output)

    market_facts = prepare_market_facts(
        market_output,
        source_map,
    )

    inputs = {
        "site_context_facts": site_facts,
        "market_research_facts": market_facts,
    }

    # 4. Make exactly one LLM call.
    user_message = (
        "Analyze the following available information.\n\n"
        "INPUTS:\n"
        + json.dumps(
            inputs,
            ensure_ascii=False,
            indent=2,
        )
    )

    try:
        reply = chat(
            config.model,
            prompt,
            user_message,
            json_mode=True,
        )

        raw = parse_json(reply.text)

    except (LLMError, ValueError, TypeError) as exc:
        return {
            "status": "error",
            "facts": [],
            "gaps": {"candidates": []},
            "escalations": [],
            "summary": f"Gap analysis failed: {exc}",
            "cost_usd": None,
            "error": str(exc),
        }

    # 5. Validate selected IDs and construct evidence in Python.
    return build_output(
        raw=raw,
        site_id=site["site_id"],
        site_facts=site_facts,
        market_facts=market_facts,
        source_map=source_map,
        cost_usd=reply.cost_usd,
    )


if __name__ == "__main__":
    main(AGENT, run)
