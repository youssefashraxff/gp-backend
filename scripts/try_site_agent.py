"""Run the site analysis agent on a test site file and save the run.

Usage (from the gp-backend root folder):
    python -m scripts.try_site_agent experiments/test_sites/site_01.json

The agent pauses once with all the questions it escalates; type the expert's answer to each
(a choice number or your own text) and it resumes with all of them.
"""

import argparse
import asyncio
import json
from datetime import datetime
from pathlib import Path

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.phases.research.site.site_analysis import build_site_graph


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


async def main(input_file: Path) -> None:
    data = json.loads(input_file.read_text(encoding="utf-8"))
    site = data.get("site", data)  # market input shape, or a flat test site file
    started_at = datetime.now()
    graph = build_site_graph(checkpointer=InMemorySaver())
    config: RunnableConfig = {"configurable": {"thread_id": f"{input_file.stem}:research"}}
    result = await graph.ainvoke({"site": site}, config)
    while result.get("__interrupt__"):  # paused: the agent asks the expert
        result = await graph.ainvoke(Command(resume=ask_in_terminal(result)), config)

    run_folder = Path("runs") / "site"
    run_folder.mkdir(parents=True, exist_ok=True)
    run_file = run_folder / f"{input_file.stem}_{started_at.strftime('%Y-%m-%d_%H-%M-%S')}.json"
    run_file.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print(result["summary"])
    print(f"\nRun saved to {run_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input_file", type=Path, help="Test site JSON file")
    asyncio.run(main(parser.parse_args().input_file))
