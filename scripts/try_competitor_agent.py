"""Run the competitor agent on a test site file, answer its questions here, and save the run.

Usage (from the gp-backend root folder):
    python -m scripts.try_competitor_agent experiments/test_sites/site_01.json
    python -m scripts.try_competitor_agent experiments/test_sites/site_01.json --types pharmacy
    python -m scripts.try_competitor_agent experiments/test_sites/site_01.json --no-types
    python -m scripts.try_competitor_agent experiments/test_sites/site_01.json --no-osm

It calls the real OSM cache, Google Places and the LLM (OPENROUTER_API_KEY and
GOOGLE_MAPS_API_KEY in .env). No database: nothing answered before is reused.
Each time the agent pauses, type the expert's answer to each question
(a choice number or your own text) and it resumes.

--no-osm pretends the OSM request failed, to see pause 1 (the area density question).
"""

import argparse
import asyncio
import json
from datetime import datetime
from pathlib import Path

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.phases.research.competitor.competitor_analysis import (
    CompetitorInput,
    build_competitor_graph,
    competitor_llm,
    load_prompt_sections,
    normalize_business_types,
)
from app.shared.hitl.checkpointer import SERDE
from app.shared.tools.base import failed


def ask_in_terminal(result: dict) -> dict:
    """Ask every question of the pause, then return the resume value with all answers."""
    answers = []
    for pending in result["__interrupt__"]:
        for item in pending.value["escalations"]:
            esc = item["escalation"]
            print(f"\nQUESTION ({item['field']}): {esc['question']}\n  why: {esc['reason']}")
            for i, choice in enumerate(esc["choices"], 1):
                print(f"  {i}. {choice}")
            answer = ""
            while not answer:
                answer = input("answer> ").strip()
            if answer.isdigit() and 1 <= int(answer) <= len(esc["choices"]):
                answer = esc["choices"][int(answer) - 1]
            answers.append({"escalation_id": esc["escalation_id"], "answer": answer})
    return {"answers": answers}


def fake_osm_failure() -> None:
    """Make the radius step's OSM call fail, so the agent asks the area density."""
    from app.phases.research.competitor.tools import radius

    async def osm_down(**kwargs):
        return failed("osm_around", "OpenStreetMap", kwargs, "OSM request failed (--no-osm).")

    radius.osm_around = osm_down  # type: ignore[assignment]


async def main(input_file: Path, types: list[str] | None, no_types: bool, no_osm: bool) -> None:
    data = json.loads(input_file.read_text(encoding="utf-8"))
    site = data.get("site", data)  # market input shape, or a flat test site file
    business_types = [] if no_types else (types or data.get("business_types") or [])
    business_types = normalize_business_types(business_types)
    if no_osm:
        fake_osm_failure()

    started_at = datetime.now()
    discovery_prompt, classification_prompt, reviews_prompt = load_prompt_sections()
    graph = build_competitor_graph(
        competitor_llm(),
        discovery_prompt,
        classification_prompt,
        reviews_prompt,
        checkpointer=InMemorySaver(serde=SERDE),
    )
    config: RunnableConfig = {"configurable": {"thread_id": f"{input_file.stem}:competitors"}}
    inputs = CompetitorInput(
        concept_id=f"try_{input_file.stem}",
        site={"name": site.get("name"), "lat": site["lat"], "lng": site["lng"]},
        business_types=business_types,
    )
    print(f"Site: {site.get('name')}  business types: {business_types or '(none)'}")

    result = await graph.ainvoke(inputs, config)
    pauses = 0
    while result.get("__interrupt__"):  # paused: the agent asks the expert
        pauses += 1
        print(f"\n--- pause {pauses} ---")
        result = await graph.ainvoke(Command(resume=ask_in_terminal(result)), config)

    run_folder = Path("runs") / "competitors"
    run_folder.mkdir(parents=True, exist_ok=True)
    run_file = run_folder / f"{input_file.stem}_{started_at.strftime('%Y-%m-%d_%H-%M-%S')}.json"
    run_file.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )

    output = result["output"]
    print(f"\nPauses: {pauses}  radius: {result.get('search_radius_m')} m  "
          f"places found: {len(result.get('businesses', []))}")
    for group in output.by_business_type:
        print(f"  {group.business_type}: {len(group.competitors)} competitor(s)")
    expert = [f for f in result.get("facts", []) if f.evidence.fact_type.value == "expert"]
    for fact in expert:
        print(f"  expert fact: {fact.label}")
    print(f"\nRun saved to {run_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input_file", type=Path, help="Test site JSON file")
    parser.add_argument("--types", nargs="+", help="Business types (default: the file's)")
    parser.add_argument("--no-types", action="store_true", help="No business types: places only")
    parser.add_argument("--no-osm", action="store_true", help="Pretend OSM failed (pause 1)")
    args = parser.parse_args()
    asyncio.run(main(args.input_file, args.types, args.no_types, args.no_osm))
