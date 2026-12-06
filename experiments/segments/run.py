import asyncio
import json

from app.shared.tools import SOCIAL_SITES, places_nearby, web_search
from experiments.segments.inputs import load_inputs
from experiments.shared.llm import chat_tools, parse_json
from experiments.shared.runner import load_prompt, main

MAX_CALLS = 5


def spec(name, description, props):
    params = {"type": "object", "properties": props, "required": list(props)}
    return {"type": "function",
            "function": {"name": name, "description": description, "parameters": params}}


TEXT = {"text": {"type": "string"}}
TOOLS = [
    spec("web_search", "Search the web in Egypt.", TEXT),
    spec("social_search", "Search social posts about needs and complaints.", TEXT),
    spec("places", "Places near the site, by Google place types such as university or school.",
         {"types": {"type": "array", "items": {"type": "string"}},
          "radius_m": {"type": "integer"}}),
]


async def use_tool(name, args, site):
    if name == "places":
        res = await places_nearby(site["lat"], site["lng"], args["radius_m"], args["types"])
        rows = [(f"{p['name']} ({p['primary_type']}), {p['address']}", "") for p in res.data or []]
    else:
        sites = SOCIAL_SITES if name == "social_search" else None
        res = await web_search(args["text"], sites=sites)
        rows = [(f"{r['title']}: {r['snippet']} ({r['date']})", r["url"]) for r in res.data or []]
    found = [{"claim": c, "source": url or f"{res.source}: {res.query}",
              "retrieved_at": res.retrieved_at} for c, url in rows]
    return res, found


def check(answer, known):
    facts, questions = [], answer.get("escalations", [])
    for seg in answer.get("segments", []):
        ids = [i for i in seg.get("ids", []) if i in known]
        if not ids:
            continue
        for key in ("size", "income"):
            fig = seg.get(key)
            if fig and fig.get("value") and fig["value"] in known.get(fig.get("id"), {}).get("claim", ""):
                continue
            seg[key] = None
            questions.append({"question": f"What is the {key} of: {seg['name']}?",
                              "reason": "no source", "choices": ["I know it", "Unknown"]})
        seg["sources"] = {i: known[i]["source"] for i in ids}
        facts.append({"claim": seg["name"], "value": seg, "type": "retrieved",
                      "evidence": {k: known[ids[0]][k] for k in ("source", "retrieved_at")}})
    return {"facts": facts, "escalations": questions, "summary": answer.get("summary", "")}


async def agent(site, config):
    known, asked = load_inputs()
    listed = "\n".join(f"{i}: {f['claim']}" for i, f in known.items())
    user = f"Site: {json.dumps(site, ensure_ascii=False)}\nFacts:\n{listed}\nAlready asked: {asked}"
    messages = [{"role": "system", "content": load_prompt("segments", config.prompt_version)},
                {"role": "user", "content": user}]
    trace, cost = [], 0.0
    while True:
        choice = "auto" if len(trace) < MAX_CALLS else "none"
        turn = chat_tools(config.model, messages, TOOLS, choice)
        cost += turn.reply.cost_usd or 0
        messages.append(turn.message)
        if not turn.tool_calls or choice == "none":
            break
        for call in turn.tool_calls:
            reply = {"error": "tool limit reached"}
            if len(trace) < MAX_CALLS:
                try:
                    args = json.loads(call["arguments"])
                    res, found = await use_tool(call["name"], args, site)
                    reply = {"status": res.status, "error": res.error, "results": {}}
                    for n, item in enumerate(found, 1):
                        key = f"T{len(trace) + 1}-{n}"
                        known[key] = item
                        reply["results"][key] = item["claim"]
                except (KeyError, TypeError, ValueError) as exc:
                    reply = {"error": repr(exc)}
                trace.append({"tool": call["name"], "args": call["arguments"], "reply": reply})
            messages.append({"role": "tool", "tool_call_id": call["id"],
                             "content": json.dumps(reply, ensure_ascii=False)})
    return {**check(parse_json(turn.reply.text), known), "trace": trace, "cost_usd": cost}


def run(site, config):
    if site["site_id"] != "site_01":
        raise ValueError("the input files are for site_01 only")
    return asyncio.run(agent(site, config))


if __name__ == "__main__":
    main("segments", run)