"""Run the whole research phase (all six agents, in the spec order) on one site, in the terminal.

Usage (from the gp-backend root folder):
    python -m scripts.try_research_phase experiments/test_sites/site_01.json

The input file is a concept input: {"site": {name, lat, lng}, "business_types": [...],
"preferences": "..."}. It runs research.run() directly (no Temporal, API or Supabase), with
the real models and tools, so it needs OPENROUTER_API_KEY, SERPER_API_KEY and
GOOGLE_MAPS_API_KEY in .env. Each time the agents pause, type the expert's answer to every
question (a choice number or your own text) and the phase resumes. Progress is printed as
it happens. The result is saved to runs/ (gitignored).
"""

import argparse
import asyncio
import json
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from app.phases.research import interface as research
from app.shared.phase_contract import WaitingForExpert


def show_progress(agent: str, step: str, percent: int) -> None:
    print(f"[{percent:3d}%] {agent}: {step}", flush=True)


def ask_in_terminal(waiting: WaitingForExpert) -> dict[str, str]:
    """Ask every question of the pause; return {escalation_id: answer}."""
    answers = {}
    for item in waiting.escalations:
        esc = item["escalation"]
        print(f"\nQUESTION ({esc['agent']}): {esc['question']}\n  why: {esc['reason']}")
        for i, choice in enumerate(esc["choices"], 1):
            print(f"  {i}. {choice}")
        answer = ""
        while not answer:
            answer = input("answer> ").strip()
        if answer.isdigit() and 1 <= int(answer) <= len(esc["choices"]):
            answer = esc["choices"][int(answer) - 1]
        answers[esc["escalation_id"]] = answer
    return answers


async def main(input_file: Path) -> None:
    inputs = json.loads(input_file.read_text(encoding="utf-8"))
    concept_id = f"c_local_{uuid4().hex[:8]}"
    started = datetime.now()

    outcome = await research.run(concept_id, inputs, on_progress=show_progress)
    while isinstance(outcome, WaitingForExpert):
        answers = ask_in_terminal(outcome)
        outcome = await research.resume(concept_id, answers, on_progress=show_progress)

    out = Path("runs") / f"research_{input_file.stem}_{started:%Y%m%d_%H%M%S}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(outcome, ensure_ascii=False, indent=2), encoding="utf-8")
    minutes = (datetime.now() - started).total_seconds() / 60
    print(f"\nDone in {minutes:.1f} min. Result saved to {out}")
    for field in ("site_analysis", "market", "gaps"):
        print(f"\n{field}: {outcome[field]['summary']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the whole research phase on one site.")
    parser.add_argument("input_file", type=Path, help="A concept input JSON file")
    asyncio.run(main(parser.parse_args().input_file))
