import asyncio

from experiments.segments.checks import check
from experiments.segments.gather import gather
from experiments.shared.llm import chat, parse_json
from experiments.shared.runner import load_prompt, main


async def agent(site, config):
    known, log = await gather(site)
    listed = "\n".join(f"{i}: {f['claim']}" for i, f in known.items())
    user = (
        f"Site: {site['name']} ({site['lat']}, {site['lng']})\n"
        f"Facts:\n{listed}"
    )
    reply = chat(
        config.model, load_prompt("segments", config.prompt_version), user, max_tokens=8000
    )
    out = check(parse_json(reply.text), known, site["name"])
    return {**out, "tool_log": log, "cost_usd": reply.cost_usd or 0.0}


def run(site, config):
    return asyncio.run(agent(site, config))


if __name__ == "__main__":
    main("segments", run)
