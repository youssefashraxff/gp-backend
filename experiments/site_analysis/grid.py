"""Compare models and prompts: run every combination, score every run, write one table.

    python -m experiments.site_analysis.grid --name round1 --sites site_01 site_02 \
        --models google/gemini-3.5-flash-lite openai/gpt-oss-120b --prompts v1 v2 v3 \
        --repeats 3 --judge-model openrouter/anthropic/claude-sonnet-5.5

Prompts come from experiments/site_analysis/prompts/. Models are OpenRouter ids.
The four tools are called once per site and saved, so every setup gets the same facts, and
recall is measured against ALL of them (skipping a tool lowers recall).
Running the same command again only does what is missing. Use a new --name for a new round.
Output: grid/<name>/table.md, table.csv (one row per setup) and all_runs.csv.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from app.phases.research.agents.site import site_analysis
from app.shared.llm import openrouter
from app.shared.tools import ToolRun
from experiments.shared.llm import LLM, chat
from experiments.shared.runner import EXPERIMENTS_DIR, RunConfig, load_site, run_experiment
from experiments.site_analysis.evaluate import evaluate
from experiments.site_analysis.judge import judge_run

HERE = Path(__file__).resolve().parent
MEANS = [
    "tool_recall", "precision", "recall", "f1", "num_ground", "unknown_recall",
    "coherence", "consistency", "fluency", "relevance", "words", "seconds",
]  # fmt: skip
REAL_RUN_TOOL = site_analysis.run_tool

# real tool execution (not letting the LLM to call the tools)
def site_data(site: dict, folder: Path, run_tool: Callable) -> dict[str, list]:
    """All four tool results for one site: {tool: [facts, questions]}. Fetched once."""
    path = folder / "site_facts" / f"{site['site_id']}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))

    async def fetch() -> dict[str, list]:
        tools = ToolRun()
        return {name: list(await run_tool(name, site, tools)) for name in site_analysis.TOOLS}

    data = asyncio.run(fetch())
    for name, (facts, _) in data.items():
        if not facts:
            print(f"WARNING {site['site_id']}: {name} returned no facts. Fix it, delete {path}, rerun.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return data


def run_agent(site: dict, config: RunConfig, data: dict, build_model: Callable) -> dict[str, Any]:
    async def saved_tool(name: str, _site: dict, _tools: Any) -> tuple[list, list]:
        return data[name][0], data[name][1]

    old_tool, old_prompt = site_analysis.run_tool, site_analysis.PROMPT
    site_analysis.run_tool = saved_tool
    site_analysis.PROMPT = HERE / "prompts" / f"{config.prompt_version}.md"
    try:
        graph = site_analysis.build_site_graph(build_model(config.model))
        started = time.monotonic()
        out = asyncio.run(graph.ainvoke({"site": site}))
        seconds = round(time.monotonic() - started, 1)
    finally:
        site_analysis.run_tool, site_analysis.PROMPT = old_tool, old_prompt
    result = {k: out[k] for k in ("facts", "escalations", "summary", "tools_chosen", "checks")}
    result["site_facts"] = [f for name in site_analysis.TOOLS for f in data[name][0]]
    result["seconds"] = seconds
    return result


def saved_runs(folder: Path) -> list[tuple[Path, dict]]:
    return [
        (p, json.loads(p.read_text(encoding="utf-8"))) for p in sorted((folder / "runs").glob("*.json"))
    ]


def mean(rows: list[dict], key: str) -> float | str:
    values = [r[key] for r in rows if r.get(key) not in (None, "")]
    return round(sum(values) / len(values), 3) if values else ""


def write_tables(rows: list[dict], failures: dict[tuple, int], folder: Path) -> list[dict]:
    setups = sorted({(r["model"], r["prompt"]) for r in rows} | set(failures))
    table = []
    for model, prompt in setups:
        mine = [r for r in rows if (r["model"], r["prompt"]) == (model, prompt)]
        table.append(
            {
                "model": model,
                "prompt": prompt,
                "runs": len(mine),
                "failed": failures.get((model, prompt), 0),
                "judged": sum("precision" in r for r in mine),
                "code_passed": sum(r["passed"] for r in mine),
                **{k: mean(mine, k) for k in MEANS},
            }
        )
    table.sort(key=lambda r: -(r["f1"] or 0))
    for name, content in (("table.csv", table), ("all_runs.csv", rows)):
        if content:
            columns = list(dict.fromkeys(k for r in content for k in r))
            with (folder / name).open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=columns)
                writer.writeheader()
                writer.writerows(content)
    if table:
        columns = list(table[0])
        lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
        lines += ["| " + " | ".join(str(r[c]) for c in columns) + " |" for r in table]
        (folder / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return table


def grid(
    a: argparse.Namespace,
    base: Path = EXPERIMENTS_DIR,
    build_model: Callable = openrouter,
    llm: LLM = chat,
    run_tool: Callable = REAL_RUN_TOOL,
) -> list[dict]:
    agent = f"site_analysis/grid/{a.name}"
    folder = base / agent
    for prompt in a.prompts:  # fail before spending money
        if not (HERE / "prompts" / f"{prompt}.md").exists():
            raise FileNotFoundError(f"no prompt {prompt} in {HERE / 'prompts'}")
    sites = {s: load_site(s) for s in a.sites}
    total = len(sites) * len(a.models) * len(a.prompts) * a.repeats
    print(f"{total} agent runs" + (f", about {total * 5} judge calls" if a.judge_model else ""))

    failures: dict[tuple, int] = {}
    for site_id, site in sites.items():
        data = site_data(site, folder, run_tool)
        for model in a.models:
            for prompt in a.prompts:
                have = sum(
                    r["site_id"] == site_id
                    and (r["config"]["model"], r["config"]["prompt_version"]) == (model, prompt)
                    for _, r in saved_runs(folder)
                )
                for _ in range(a.repeats - have):
                    config = RunConfig(agent, prompt, model, pattern="langgraph")
                    try:
                        run_experiment(
                            lambda s, c: run_agent(s, c, data, build_model), config, site_id, base
                        )
                        print(f"run   {site_id} {model} {prompt}: ok")
                    except Exception as exc:
                        failures[model, prompt] = failures.get((model, prompt), 0) + 1
                        print(f"run   {site_id} {model} {prompt}: FAILED {exc}")

    rows = []
    for path, run in saved_runs(folder):
        config = run["config"]
        wanted = (
            run["site_id"] in sites
            and config["model"] in a.models
            and config["prompt_version"] in a.prompts
        )
        if not wanted:
            continue
        row = {
            "site": run["site_id"],
            "model": config["model"],
            "prompt": config["prompt_version"],
            **evaluate(run["output"]),
            "seconds": run["output"]["seconds"],
        }
        if a.judge_model:
            saved = folder / "judge" / f"{path.stem}__{a.judge_model.replace('/', '-')}.json"
            try:
                if not saved.exists():
                    scores, details = judge_run(run["output"], a.judge_model, llm, folder / "judge_atoms")
                    saved.parent.mkdir(exist_ok=True)
                    saved.write_text(
                        json.dumps({"scores": scores, "details": details}, indent=2, ensure_ascii=False),
                        encoding="utf-8",
                    )
                    print(f"judge {path.name}: ok")
                row.update(json.loads(saved.read_text(encoding="utf-8"))["scores"])
            except Exception as exc:
                print(f"judge {path.name}: FAILED {exc}")
        rows.append({**row, "output_file": path.name})
    return write_tables(rows, failures, folder)

# parse the arguments that are passed in the terminal
def parse(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compare site analysis models and prompts")
    p.add_argument("--name", required=True, help="name of this round, e.g. round1")
    p.add_argument("--sites", nargs="+", required=True)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--prompts", nargs="+", required=True)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--judge-model", default="", help="leave out to run code checks only")
    return p.parse_args(argv)


def main() -> None:
    a = parse()
    table = grid(a)
    for r in table:
        print(
            f"{r['model']} {r['prompt']}: runs={r['runs']} failed={r['failed']} "
            f"precision={r['precision']} recall={r['recall']} f1={r['f1']}"
        )
    print(f"Table: experiments/site_analysis/grid/{a.name}/table.md")


if __name__ == "__main__":
    main()