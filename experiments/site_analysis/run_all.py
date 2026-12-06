"""Run the selected agent models x 3 prompts on site_01, then judge those runs.

    uv run python -m experiments.site_analysis.run_all

Safe to run again: finished agent runs and finished judgments are skipped.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

SITE = "site_01"
MODELS = [
    "openrouter/google/gemini-3.5-flash-lite",
    "openrouter/google/gemini-3.8-flash",
    "openrouter/google/gemini-2.5-flash-lite",
    "openrouter/openai/gpt-oss-20b",
    "openrouter/openai/gpt-oss-120b",
    "openrouter/qwen/qwen3.8-27b",
    "openrouter/mistralai/ministral-3b-2512",
    "openrouter/mistralai/ministral-8b-2512",
    "openrouter/mistralai/ministral-14b-2512",
    "openrouter/google/gemini-3.1-flash-lite",
    "openrouter/deepseek/deepseek-v4.1-flash-1017",
]
PROMPTS = ["v1", "v2", "v3"]
JUDGE = "openrouter/meta-llama/llama-3.3-70b-instruct"
TAG = "round2"  # change this name to start a new round of agent runs
RUNS = Path(__file__).resolve().parent / "runs"


def finished_runs() -> dict:
    """(model, prompt) -> run file, for this round."""
    found = {}
    for path in sorted(RUNS.glob(f"*__{SITE}.json")):
        config = json.loads(path.read_text(encoding="utf-8"))["config"]
        if config.get("notes") == TAG:
            found[config["model"], config["prompt_version"]] = path
    return found


def python(module: str, *args: str) -> None:
    subprocess.run([sys.executable, "-m", f"experiments.site_analysis.{module}", *args])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=MODELS, help="Agent model IDs")
    args = parser.parse_args()
    wanted = [(m, p) for m in args.models for p in PROMPTS]
    done = finished_runs()
    for model, prompt in wanted:
        if (model, prompt) not in done:
            print(f"AGENT {model} {prompt}", flush=True)
            python("run", "--site", SITE, "--prompt", prompt, "--model", model, "--notes", TAG)

    done = finished_runs()
    for pair in wanted:
        if pair in done:
            print(f"JUDGE {pair[0]} {pair[1]}", flush=True)
            python("judge", "--judge-model", JUDGE, "--runs", done[pair].stem)

    missing = [f"{m} {p}" for m, p in wanted if (m, p) not in done]
    print(f"Agent runs: {len(wanted) - len(missing)} of {len(wanted)}")
    if missing:
        print("Failed agent runs:", ", ".join(missing))


if __name__ == "__main__":
    main()
