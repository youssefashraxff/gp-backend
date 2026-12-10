"""Audience step: from the places around a site, which customers do they serve?

Input is the file made by audience_input.py (experiments/segments/audience_inputs/<site>.json).
A model reads the places, picks the well-known ones, reasons about who they serve and describes
the audience in words. Only if it cannot decide does it ask for web searches (once). Code does
the searching, enforces the search budget and checks the answer: every statement must cite a
place or a web fact that exists, and confidence never goes above "medium". No income classes.

In a pipeline call analyse(data, model, prompt, class_lean) with the competitors output (through
audience_input.build_input) and the instalment step's class_lean: nothing is read from files.
The command below is for trying it on saved runs.

Usage (from the gp-backend root folder):
    python -m experiments.segments.audience --site site_01v2 \
        --model openrouter/anthropic/claude-sonnet-5.5
"""

import argparse
import asyncio
import json
import re
from datetime import UTC, datetime
from pathlib import Path

import httpx
from app.shared.tools.web_search import page_key, real_url, web_search
from experiments.shared.llm import LLMError, chat, parse_json
from experiments.shared.runner import load_prompt

HERE = Path(__file__).parent
INPUTS = HERE / "audience_inputs"
RUNS = HERE / "audience_runs"

MAX_ROUNDS = 1  # rounds in which the model may ask for searches
MAX_SEARCHES = 16  # searches in the whole run
MAX_PER_ROUND = 16
MAX_ROWS = 6  # results kept per search
ATTEMPTS = 3
MAX_REVIEWS_SHOWN = 3
REVIEW_CHARS = 150
CAP = {
    "low": "low",
    "medium": "medium",
    "high": "medium",
}  # never "high": it is an inference
KINDS = {"fact", "inference"}


def place_lines(data):
    """The places as short lines for the model: (text, refs) with refs like P12 -> place."""
    refs, lines = {}, []
    for kind, places in data["places_by_type"].items():
        lines.append(f"\n## {kind} ({len(places)} places)")
        for place in places:
            ref = f"P{len(refs) + 1}"
            refs[ref] = place
            parts = [ref, place["name"]]
            if "rating" in place:
                parts.append(
                    f"rating {place['rating']} ({place.get('review_count', 0)} reviews)"
                )
            if "price_level" in place:
                parts.append(
                    "price level " + place["price_level"].replace("PRICE_LEVEL_", "")
                )
            if "distance_km" in place:
                parts.append(f"{place['distance_km']} km")
            if "area" in place:
                parts.append(place["area"])
            reviews = [
                r["text"][:REVIEW_CHARS].replace("\n", " ")
                for r in place.get("reviews", [])[:MAX_REVIEWS_SHOWN]
            ]
            if reviews:
                parts.append("reviews: " + " | ".join(f'"{t}"' for t in reviews))
            lines.append(" ; ".join(parts))
    return "\n".join(lines), refs


def find_housing_run(site_id):
    """The newest run of the instalment step for this site (site_01v2 -> site_01)."""
    base = re.sub(r"v\d+$", "", site_id)
    files = sorted((HERE / "runs").glob(f"*__{base}.json"))
    return files[-1] if files else None


def housing_signal(lean):
    """The instalment step's `class_lean` (a dict, as the step returns it) as text for the
    model, and a short summary of it. Cited as H1. It comes from asking prices of apartments
    for sale, not from the places."""
    classes = "; ".join(
        f"{c['id']}: {c['range']['min']}-{c['range']['max'] or 'and above'}"
        for c in lean.get("boundaries_used", [])
    )
    lines = [
        (
            "H1 Housing signal (monthly instalments of apartments for sale in the area; "
            "asking prices from developers, not prices paid):"
        ),
        f"Net monthly household income ranges by class id, EGP: {classes}.",
    ]
    if lean["class"] is None:
        lines.append(
            f"No class: only {lean['units_used']} sale units had a monthly instalment with a "
            f"readable plan length (at least {lean['min_units']} are needed)."
        )
        picked = None
    else:
        std = lean["standard"]
        picked = {
            "class": lean["class"],
            "also_possible": lean["also_possible"],
            "confidence": lean["confidence"],
        }
        lines += [
            (
                f"Class lean: {lean['class']['id']} ({lean['class']['working_name']}), "
                f"confidence {lean['confidence']}; the lowest and highest units point to "
                f"classes {std['category_ids']['low']} and {std['category_ids']['high']}."
            ),
            (
                "Income needed per month (EGP), lowest / median / highest unit: "
                f"{std['income_needed_monthly_egp']['low']} / "
                f"{std['income_needed_monthly_egp']['median']} / "
                f"{std['income_needed_monthly_egp']['high']}. The class is the median's."
            ),
            (
                f"Method: each instalment is brought to {lean['reference_plan_years']} years "
                "(plans differ in length), then divided by a housing share of "
                f"{lean['housing_share']} of income."
            ),
        ]
        for unit in lean["units"]:
            if unit.get("monthly_standard_egp"):
                lines.append(
                    f"- unit: {unit['monthly_advertised_egp']:.0f} EGP a month over "
                    f"{unit['plan_years']} years = {unit['monthly_standard_egp']:.0f} EGP a "
                    f"month at {lean['reference_plan_years']} years [{unit['source']}]"
                )
    lines.append("Limits: " + "; ".join(lean.get("assumptions", [])) + ".")
    return "\n".join(lines), picked


def build_user(
    data, places_text, known, searches_used, round_no, final_only, housing=None
):
    facts = (
        "\n".join(f"{i} [{f['source']}]: {f['claim']}" for i, f in known.items())
        or "none yet"
    )
    left = max(0, MAX_SEARCHES - searches_used)
    if final_only:
        budget = "No searches are left. Give the final answer now."
    else:
        budget = (
            f"Round {round_no} of {MAX_ROUNDS}. Searches left: {left} "
            f"(at most {min(MAX_PER_ROUND, left)} in this round). "
            "Ask for searches or give the final answer."
        )
    site = data.get("site_name") or data["site_id"]
    return (
        f"Site: {site} (search radius {data['search_radius_m']} m)\n"
        f"Data quality: {json.dumps(data['data_quality'], ensure_ascii=False)}\n\n"
        f"{housing + chr(10) * 2 if housing else ''}"
        f"Places:{places_text}\n\nWeb facts:\n{facts}\n\n{budget}"
    )


def ask(model, system, user):
    """One model reply as JSON: (reply, cost). A reply with no JSON is asked again."""
    cost = 0.0
    last_error: LLMError | None = None
    for attempt in range(1, ATTEMPTS + 1):
        reply = chat(
            model,
            system,
            user,
            max_tokens=16000,
            temperature=0 if attempt > 1 else None,
        )
        cost += reply.cost_usd or 0.0
        try:
            return parse_json(reply.text), cost
        except LLMError as error:
            last_error = LLMError(f"{error}. Reply starts: {reply.text[:300]!r}")
    raise last_error or LLMError("The model gave no usable reply")


async def search_facts(queries, round_no, seen):
    """Run the model's searches. Results become facts with ids like S1_3-2 (round 1, search 3,
    result 2). Returns facts and a log."""
    results = await asyncio.gather(
        *(
            web_search(
                q["query"], lang=q["lang"] if q.get("lang") in ("en", "ar") else "en"
            )
            for q in queries
        )
    )
    facts, log = {}, []
    async with httpx.AsyncClient(
        follow_redirects=False, timeout=15.0, headers={"User-Agent": "Mozilla/5.0"}
    ) as client:
        for n, (query, res) in enumerate(zip(queries, results, strict=True), 1):
            items = (res.data or [])[:MAX_ROWS] if res.status == "ok" else []
            urls = await asyncio.gather(
                *(real_url(i["url"] or "", client) for i in items)
            )
            kept = 0
            for item, url in zip(items, urls, strict=True):
                key = (page_key(url), item["snippet"]) if url else None
                if not url or key in seen:
                    continue
                seen.add(key)
                kept += 1
                facts[f"S{round_no}_{n}-{kept}"] = {
                    "claim": f"{item['title']}: {item['snippet']} ({item['date'] or 'undated'})",
                    "source": url,
                    "retrieved_at": res.retrieved_at,
                }
            log.append(
                {
                    "id": f"S{round_no}_{n}",
                    "query": query["query"],
                    "lang": query.get("lang"),
                    "why": query.get("why"),
                    "status": res.status,
                    "results_kept": kept,
                    "error": res.error,
                }
            )
    return facts, log


def valid_ids(ids, allowed):
    return [i for i in ids or [] if isinstance(i, str) and i in allowed]


def clean_statements(statements, allowed, dropped):
    """Keep statements with a kind, a text and at least one existing id behind them."""
    kept = []
    for item in statements or []:
        if not isinstance(item, dict):
            continue
        ids = valid_ids(item.get("based_on"), allowed)
        text = (item.get("text") or "").strip()
        if not text or not ids or item.get("kind") not in KINDS:
            dropped.append(
                {"text": text, "why": "no text, no valid kind, or no id that exists"}
            )
            continue
        confidence = CAP.get(str(item.get("confidence")), "low")
        kept.append(
            {
                "text": text,
                "kind": item["kind"],
                "based_on": ids,
                "confidence": confidence,
            }
        )
    return kept


def about(ids, refs, known):
    """What each id of a question points to, so the expert sees the place or the page."""
    out = []
    for i in ids:
        if i in refs:
            out.append(
                {"id": i, "place": refs[i]["name"], "place_id": refs[i].get("id")}
            )
        elif i in known:
            out.append(
                {
                    "id": i,
                    "source": known[i]["source"],
                    "claim": known[i]["claim"][:300],
                }
            )
        else:
            out.append({"id": i})
    return out


def clean_group(items, allowed, dropped):
    """A list of {label..., statements} groups with their statements cleaned."""
    return [
        {
            **item,
            "statements": clean_statements(item.get("statements"), allowed, dropped),
        }
        for item in items or []
        if isinstance(item, dict)
    ]


def check(final, refs, known, extra_ids=()):
    """Drop what is not backed by an existing id, cap confidence and add `about` to questions."""
    allowed = set(refs) | set(known) | set(extra_ids)
    dropped, vague = [], []

    well_known = []
    for item in final.get("well_known_places") or []:
        if not isinstance(item, dict) or item.get("ref") not in refs:
            continue
        statements = clean_statements(item.get("statements"), allowed, dropped)
        if statements:
            well_known.append(
                {**item, "name": refs[item["ref"]]["name"], "statements": statements}
            )

    audience = final.get("audience") or {}
    gender = audience.get("gender") or {}
    profile = {
        "summary": audience.get("summary") or "",
        "age_groups": clean_group(audience.get("age_groups"), allowed, dropped),
        "gender": {
            "lean": gender.get("lean") or "not enough evidence",
            "statements": clean_statements(gender.get("statements"), allowed, dropped),
        },
        "household_types": clean_group(
            audience.get("household_types"), allowed, dropped
        ),
        "lifestyle_and_spending": clean_group(
            audience.get("lifestyle_and_spending"), allowed, dropped
        ),
        "housing_fit": {
            "agreement": (audience.get("housing_fit") or {}).get("agreement")
            or "no housing signal",
            "statements": clean_statements(
                (audience.get("housing_fit") or {}).get("statements"), allowed, dropped
            ),
        },
    }
    supported = any(
        group["statements"]
        for key in ("age_groups", "household_types", "lifestyle_and_spending")
        for group in profile[key]
    ) or bool(profile["gender"]["statements"])

    escalations = []
    for item in final.get("escalations") or []:
        ids = valid_ids(item.get("based_on"), allowed) if isinstance(item, dict) else []
        if ids and item.get("question") and item.get("reason"):
            escalations.append(
                {
                    "question": item["question"],
                    "reason": item["reason"],
                    "about": about(ids, refs, known),
                }
            )
        else:
            vague.append(item)
    if not supported:
        escalations.append(
            {
                "question": "The places around the site do not show who the audience is. "
                "Who should the audience be?",
                "reason": "no audience statement backed by a place or a web fact",
                "about": [],
            }
        )

    return {
        "well_known_places": well_known,
        "audience": profile,
        "audience_supported": supported,
        "escalations": escalations,
        "summary": final.get("summary") or "",
        "statements_dropped": dropped,
        "vague_questions_removed": vague,
    }


async def analyse(data, model, prompt_version, class_lean=None, housing_source=None):
    """The audience step on data in memory, so it can run inside a pipeline with no files.
    data: the audience input (what audience_input.build_input returns).
    class_lean: the `class_lean` the instalment step returned, or None.
    housing_source: where the class lean came from, only to be written in the output."""
    system = load_prompt("segments", prompt_version)
    places_text, refs = place_lines(data)
    housing, housing_summary = None, None
    if class_lean:
        housing, housing_summary = housing_signal(class_lean)
    known, seen, log, cost, used, final = {}, set(), [], 0.0, 0, None
    rounds = 0
    for round_no in range(1, MAX_ROUNDS + 2):
        final_only = round_no > MAX_ROUNDS or used >= MAX_SEARCHES
        user = build_user(data, places_text, known, used, round_no, final_only, housing)
        reply, spent = ask(model, system, user)
        cost += spent
        rounds += 1
        if "final" in reply or "audience" in reply or "well_known_places" in reply:
            final = reply.get("final", reply)
            break
        if final_only:
            raise LLMError(
                f"No final answer after the last round. Reply keys: {sorted(reply)}"
            )
        asked = reply.get("searches") or []
        queries = [q for q in asked if isinstance(q, dict) and q.get("query")]
        queries = queries[: min(MAX_PER_ROUND, MAX_SEARCHES - used)]
        if not queries:  # nothing to search: ask for the final answer in the next round
            used = MAX_SEARCHES
            continue
        facts, more_log = await search_facts(queries, round_no, seen)
        known.update(facts)
        log += more_log
        used += len(queries)
    if final is None:
        raise LLMError("The model never gave a final answer.")
    out = check(final, refs, known, extra_ids=["H1"] if housing else [])
    return {
        **out,
        "housing_signal_used": {"from": housing_source, **(housing_summary or {})}
        if housing
        else None,
        "rounds": rounds,
        "searches_used": used,
        "places_given": len(refs),
        "refs": {r: {"name": p["name"], "id": p.get("id")} for r, p in refs.items()},
        "search_log": log,
        "retrieved_facts": {
            i: {"claim": f["claim"], "source": f["source"]} for i, f in known.items()
        },
        "cost_usd": cost,
    }


async def agent(site_id, model, prompt_version, housing_path=None):
    """The same step from files: the input in audience_inputs/ and a run of the instalment step."""
    data = json.loads((INPUTS / f"{site_id}.json").read_text(encoding="utf-8"))
    class_lean = None
    if housing_path:
        run = json.loads(Path(housing_path).read_text(encoding="utf-8"))
        class_lean = run["output"]["class_lean"]
    return await analyse(data, model, prompt_version, class_lean, str(housing_path))


def slug(text):
    return re.sub(r"[^A-Za-z0-9.]+", "-", text).strip("-")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--site", required=True, help="name of a file in audience_inputs/"
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", default="audience_v4")
    parser.add_argument(
        "--housing-run",
        default=None,
        help="a file in runs/ from the instalment step; default: the newest run of this site",
    )
    parser.add_argument(
        "--no-housing", action="store_true", help="leave the housing signal out"
    )
    parser.add_argument("--notes", default="")
    arguments = parser.parse_args()

    started = datetime.now(UTC)
    housing_path = None
    if not arguments.no_housing:
        found = find_housing_run(arguments.site)
        housing_path = Path(arguments.housing_run) if arguments.housing_run else found
    print(f"Housing signal from: {housing_path or 'none (no run found)'}")
    result = asyncio.run(
        agent(arguments.site, arguments.model, arguments.prompt, housing_path)
    )
    record = {
        "site_id": arguments.site,
        "model": arguments.model,
        "prompt_version": arguments.prompt,
        "notes": arguments.notes,
        "run_at": started.isoformat(),
        "output": result,
    }
    RUNS.mkdir(exist_ok=True)
    stamp = started.strftime("%Y%m%dT%H%M%S")
    path = (
        RUNS
        / f"{stamp}__{arguments.prompt}__{slug(arguments.model)}__{arguments.site}.json"
    )
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Saved {path}")
    print(f"Well-known places judged: {len(result['well_known_places'])}")
    print(f"Audience backed by evidence: {result['audience_supported']}")
    print(
        f"Rounds: {result['rounds']}, searches: {result['searches_used']}, "
        f"cost: ${result['cost_usd']:.3f}"
    )
    print(f"Statements dropped: {len(result['statements_dropped'])}")
    print(f"Escalations: {len(result['escalations'])}")
    print(result["audience"]["summary"])
    print(result["summary"])
