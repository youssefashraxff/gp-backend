"""Run the whole segments agent (spec 6.4) on a test site and a saved Competitors run.

Usage (from the gp-backend root folder):
    python -m scripts.try_segments_agent experiments/test_sites/site_01.json \
        experiments/competitors/runs/<a competitors run>.json
    python -m scripts.try_segments_agent SITE.json COMPETITORS.json --force-class-question

It uses the real models (OpenRouter) and the real property-site and web searches, so it needs
OPENROUTER_API_KEY and SERPER_API_KEY in .env. The agent pauses once with all the questions it
escalates; type the expert's answer to each (a choice number or your own text) and it resumes.
`--force-class-question` asks for far more units than any site has, so the "which class?"
question is always asked: a way to test the pause and resume without hoping for a thin site.
"""

import argparse
import asyncio
import json
from datetime import datetime
from pathlib import Path

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.phases.research.segments import classify
from app.phases.research.segments.segment_analysis import agent_output, build_segments_graph


def ask_in_terminal(result: dict) -> dict:
    """Ask every question of the pause, then return the resume value with all answers."""
    answers = []
    for item in result["__interrupt__"][0].value["escalations"]:
        esc = item["escalation"]
        print(f"\nQUESTION: {esc['question']}\n  why: {esc['reason']}")
        for i, choice in enumerate(esc["choices"], 1):
            print(f"  {i}. {choice}")
        answer = ""
        while not answer:
            answer = input("answer> ").strip()
        if answer.isdigit() and 1 <= int(answer) <= len(esc["choices"]):
            answer = esc["choices"][int(answer) - 1]
        answers.append({"escalation_id": esc["escalation_id"], "answer": answer})
    return {"answers": answers}


def competitors_result(path: Path) -> dict:
    """The Competitors result: a saved run (`output.results`) or the result itself."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("output", {}).get("results") or data.get("results") or data


async def main(site_file: Path, competitors_file: Path, force_class_question: bool) -> None:
    site = json.loads(site_file.read_text(encoding="utf-8"))
    site = site.get("site", site)
    if force_class_question:
        classify.MIN_UNITS = 10_000  # no site has this many units: the class is unknown
    started_at = datetime.now()
    graph = build_segments_graph(checkpointer=InMemorySaver())
    config: RunnableConfig = {"configurable": {"thread_id": f"{site_file.stem}:segments"}}
    state = {
        "site": site,
        "competitors": competitors_result(competitors_file),
        "concept_id": site_file.stem,
    }
    result = await graph.ainvoke(state, config)  # type: ignore[arg-type]
    pauses = 0
    while result.get("__interrupt__"):  # paused: the agent asks the expert
        pauses += 1
        result = await graph.ainvoke(Command(resume=ask_in_terminal(result)), config)

    run_folder = Path("runs") / "segments"
    run_folder.mkdir(parents=True, exist_ok=True)
    run_file = run_folder / f"{site_file.stem}_{started_at.strftime('%Y-%m-%d_%H-%M-%S')}.json"
    run_file.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    lean = result["output"]["class_lean"]
    print(f"\nClass: {lean['class_id']} ({lean['category']}), confidence {lean['confidence']}")
    print(f"Units used: {lean['units_used']}; pauses for the expert: {pauses}")
    print(result["output"]["audience"]["summary"])
    agent_output(result)  # raises if the output does not match gp-schemas
    print(f"\nRun saved to {run_file} (the output validates against gp-schemas)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("site_file", type=Path, help="Test site JSON file")
    parser.add_argument("competitors_file", type=Path, help="A saved Competitors run")
    parser.add_argument("--force-class-question", action="store_true")
    arguments = parser.parse_args()
    asyncio.run(
        main(arguments.site_file, arguments.competitors_file, arguments.force_class_question)
    )
