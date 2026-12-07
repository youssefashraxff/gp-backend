import asyncio

from experiments.segments.checks import check, field_ok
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
        ids = [i for i, f in known.items() if any(w in f["claim"].lower() for w in words)]
        out[field] = {"facts": len(ids), "ids": ids[:8]}
    return out


MAX_COMPOUNDS = 12


def ask(model, system, site, known):
    """One model call over the facts. Retries once when the reply has no JSON."""
    listed = "\n".join(f"{i} [{f['source']}]: {f['claim']}" for i, f in known.items())
    user = (
        f"Site: {site['name']} ({site['lat']}, {site['lng']})\n"
        f"Area searched: {area_name(site)}\nFacts:\n{listed}"
    )
    for attempt in (1, 2):
        reply = chat(model, system, user, max_tokens=16000)
        try:
            return parse_json(reply.text), reply.cost_usd or 0.0
        except LLMError as error:
            if attempt == 2:
                start = reply.text[:300]
                raise LLMError(
                    f"{error}. Tokens out: {reply.output_tokens}. Reply starts: {start!r}"
                ) from error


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
    known, log, seen = await gather(site)
    answer, cost = ask(config.model, system, site, known)
    names = compound_names(answer, known)
    if names:  # pass 2: search each compound by name, then read everything again
        more, more_log = await gather_compounds(names, site, seen)
        log += more_log
        known = {**known, **more}
        answer, cost2 = ask(config.model, system, site, known)
        cost += cost2
    out = check(answer, known, site["name"])
    return {
        **out,
        "compounds_searched": names,
        "answer_keys": sorted(answer),
        "words_in_facts": words_in_facts(known),
        "retrieved_facts": {i: f["claim"] for i, f in known.items()},
        "tool_log": log,
        "cost_usd": cost,
    }


def run(site, config):
    return asyncio.run(agent(site, config))


if __name__ == "__main__":
    main("segments", run)
