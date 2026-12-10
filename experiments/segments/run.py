import asyncio
import time

from experiments.segments.checks import check, field_ok
from experiments.segments.classify import classify
from experiments.segments.gather import area_name, gather, gather_compounds
from experiments.shared.llm import LLMError, chat, parse_json
from experiments.shared.runner import load_prompt, main

WORDS = {
    "finishing": ["finish", "semi", "core", "تشطيب"],
    "compound": ["compound", "كمبوند"],
    "amenities": ["amenit", "pool", "gym", "garden", "club", "security"],
    "interest": ["interest", "فائدة"],
    "instalment": ["instal", "install", "year", "سنوات", "تقسيط"],
}


def words_in_facts(known):
    """How many retrieved facts contain words for each field, and the ids of the first few.
    Tells a snippet problem (words absent) from a model problem (words present, field null)."""
    out = {}
    for field, words in WORDS.items():
        ids = [
            i for i, f in known.items() if any(w in f["claim"].lower() for w in words)
        ]
        out[field] = {"facts": len(ids), "ids": ids[:8]}
    return out


MAX_COMPOUNDS = 12


REQUIRED_KEYS = {"compounds", "listings", "escalations", "summary"}
# A reply with these two is usable. A missing `escalations` or `summary` is filled by the code
# (see agent) instead of asking the model again, which costs a whole new call.
NEEDED_KEYS = {"compounds", "listings"}
ATTEMPTS = 3


def ask(model, system, site, known):
    """One model answer over the facts: (answer, cost, number of calls).
    A reply with no JSON, or without `compounds` or `listings`, is asked again, up to ATTEMPTS
    calls, the later ones at temperature 0. The fullest answer is kept."""
    listed = "\n".join(f"{i} [{f['source']}]: {f['claim']}" for i, f in known.items())
    user = (
        f"Site: {site['name']} ({site['lat']}, {site['lng']})\n"
        f"Area searched: {area_name(site)}\nFacts:\n{listed}"
    )
    best, cost = None, 0.0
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
            answer = parse_json(reply.text)
        except LLMError as error:
            start = reply.text[:300]
            last_error = LLMError(
                f"{error}. Tokens out: {reply.output_tokens}. Reply starts: {start!r}"
            )
            continue
        if best is None or len(answer.get("listings", [])) > len(
            best.get("listings", [])
        ):
            best = answer
        if NEEDED_KEYS <= set(answer):
            return answer, cost, attempt
    if best is None:
        raise last_error or LLMError("The model gave no usable reply")
    return best, cost, ATTEMPTS


def compound_names(answer, known):
    """Compound names from the first pass: the `compounds` list the model wrote for every
    project named in the facts, plus the compound of each record. A name counts only if its
    fact really contains it."""
    found = list(answer.get("compounds", []))
    found += [x["compound"] for x in answer.get("listings", []) if x.get("compound")]
    names = {}
    for item in found:
        if field_ok(item, known, False):
            names.setdefault(item["value"].strip().lower(), item["value"].strip())
    return list(names.values())[:MAX_COMPOUNDS]


async def agent(site, config):
    system = load_prompt("segments", config.prompt_version)
    timing = {}
    started = time.monotonic()
    known, log, seen = await gather(site)
    timing["search_pass_1"] = round(time.monotonic() - started, 1)
    started = time.monotonic()
    answer, cost, calls = ask(config.model, system, site, known)
    timing["model_call_1"] = round(time.monotonic() - started, 1)
    names = compound_names(answer, known)
    if names:  # pass 2: search each compound by name, then read everything again
        started = time.monotonic()
        more, more_log = await gather_compounds(names, site, seen)
        timing["search_pass_2"] = round(time.monotonic() - started, 1)
        log += more_log
        known = {**known, **more}
        started = time.monotonic()
        answer, cost2, calls2 = ask(config.model, system, site, known)
        timing["model_call_2"] = round(time.monotonic() - started, 1)
        cost += cost2
        calls += calls2
    answer_keys = sorted(
        answer
    )  # what the model really wrote, before the code fills gaps
    filled = sorted(REQUIRED_KEYS - set(answer))
    answer.setdefault("escalations", [])
    answer.setdefault("summary", "")
    out = check(answer, known, site["name"])
    lean = classify(out["facts"], known, area_name(site))
    if lean["class"] is None:  # too few sale units with a readable monthly instalment
        out["escalations"].append(
            {
                "question": f"Only {lean['units_used']} sale units with a monthly instalment and a "
                f"readable plan length were found for {site['name']} (at least "
                f"{lean['min_units']} are needed). Which income level or class should this "
                "segment use?",
                "reason": "too few instalments to place the segment in an income category",
                "choices": ["I will give the class", "A field check is needed"],
            }
        )
    return {
        **out,
        "class_lean": lean,
        "compounds_searched": names,
        "answer_keys": answer_keys,
        "filled_by_code": filled,
        "timing_seconds": timing,
        "model_calls": calls,
        "words_in_facts": words_in_facts(known),
        "retrieved_facts": {i: f["claim"] for i, f in known.items()},
        "tool_log": log,
        "cost_usd": cost,
    }


def run(site, config):
    return asyncio.run(agent(site, config))


if __name__ == "__main__":
    main("segments", run)
