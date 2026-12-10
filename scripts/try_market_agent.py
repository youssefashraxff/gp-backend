"""Run the market planning agent on a test site file and save each run.

Usage (from the gp-backend root folder):
    python -m scripts.try_market_agent experiments/test_sites/nawa.json
    python -m scripts.try_market_agent experiments/test_sites/nawa.json --runs 3
"""

import argparse
import asyncio
import json
from datetime import datetime
from pathlib import Path

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.phases.research.market.market_research import build_planning_graph
from scripts.try_site_agent import ask_in_terminal


def build_task(site_input: dict) -> str:
    """Turn the structured input into a short task: only what a real user enters."""
    site = site_input["site"]
    lines = [f"Site: {site['name']} ({site['lat']}, {site['lng']})"]

    business_types = site_input.get("business_types", [])
    if business_types:
        lines.append("Business types: " + ", ".join(business_types))

    preferences = site_input.get("preferences")
    if preferences:
        lines.append(f"Preferences: {preferences}")

    return "\n".join(lines)


async def run_once(graph, task: str, input_file: Path, run_number: int) -> dict:
    started_at = datetime.now()
    run_log = {
        "input_file": str(input_file),
        "task": task,
        "started_at": started_at.isoformat(),
        "steps": [],
    }
    print(f"\n########## RUN {run_number} ##########")

    config: RunnableConfig = {
        "configurable": {"thread_id": f"{input_file.stem}:market:{run_number}"}
    }
    payload: dict | Command = {"task": task, "concept_id": input_file.stem}
    while True:
        paused = None
        async for update in graph.astream(payload, config, stream_mode="updates"):
            for node_name, node_output in update.items():
                if node_name == "__interrupt__":
                    paused = {"__interrupt__": node_output}
                    continue
                print(f"\n===== {node_name} =====")

                if node_name == "plan":
                    for number, subproblem in enumerate(node_output["subproblems"], 1):
                        print(f"{number}. {subproblem}")
                    saved_output = node_output

                elif node_name == "solve":
                    answer = node_output["answers"][0]
                    print(f"Subproblem: {answer['subproblem']}")
                    print(f"Sources found: {len(node_output['sources'])}")
                    saved_output = node_output

                elif node_output and "output" in node_output:
                    saved_output = {**node_output, "output": node_output["output"].model_dump()}

                else:
                    saved_output = node_output

                run_log["steps"].append({"node": node_name, "output": saved_output})

        if not paused:
            break
        payload = Command(resume=ask_in_terminal(paused))

    run_folder = Path("runs") / "market"
    run_folder.mkdir(parents=True, exist_ok=True)
    file_name = f"{input_file.stem}_{started_at.strftime('%Y-%m-%d_%H-%M-%S')}.json"
    run_file = run_folder / file_name
    run_file.write_text(json.dumps(run_log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nRun saved to {run_file}")
    return run_log


def summarize(run_log: dict) -> str:
    """One line per run: counts and which checklist ids ended up as gaps."""
    final_output = None
    for step in run_log["steps"]:
        if step["node"] in ("synthesize", "resynthesize") and step["output"]:
            final_output = step["output"]["output"]

    if final_output is None:
        return "no synthesis step"

    gap_ids = []
    for gap in final_output["gaps"]:
        gap_ids.append(gap.split(":")[0].strip())

    return (
        f"facts={len(final_output['facts'])}  "
        f"escalations={len(final_output['escalations'])}  "
        f"gaps={len(final_output['gaps'])}  "
        f"market_gaps={len(final_output.get('market_gaps', []))}  "
        f"gap ids: {', '.join(gap_ids) or 'none'}"
    )


async def main(input_file: Path, runs: int) -> None:
    site_input = json.loads(input_file.read_text(encoding="utf-8"))
    task = build_task(site_input)
    print("Task sent to the agent:\n" + task)

    graph = build_planning_graph(checkpointer=InMemorySaver())
    summaries = []
    for run_number in range(1, runs + 1):
        run_log = await run_once(graph, task, input_file, run_number)
        summaries.append(summarize(run_log))

    print("\n########## SUMMARY ##########")
    run_number = 1
    for summary in summaries:
        print(f"Run {run_number}: {summary}")
        run_number += 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input_file", type=Path, help="Test site JSON file")
    parser.add_argument("--runs", type=int, default=1, help="How many times to run the same input")
    arguments = parser.parse_args()
    asyncio.run(main(arguments.input_file, arguments.runs))
