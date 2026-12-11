"""Try the Supervisor (spec 6.6) for real, in the terminal.

Two ways (run from the gp-backend root folder):

1. The whole research phase with the Supervisor's loop, real agents and models:

       python -m scripts.try_supervisor run experiments/test_sites/site_01.json

   Like scripts/try_research_phase.py (answer the expert's questions in the terminal), but at
   the end it prints what the Supervisor did: every round, the feedback each agent got, which
   issues the reruns fixed, the open issues and the recommendations. It saves the FULL final
   state to runs/state_<site>_<time>.json (not only the output), for way 2.
   Needs OPENROUTER_API_KEY, SERPER_API_KEY and GOOGLE_MAPS_API_KEY in .env.

2. The Supervisor alone, one review, on a saved state (1-3 LLM calls, no agent reruns):

       python -m scripts.try_supervisor review runs/state_site_01_....json
       python -m scripts.try_supervisor review runs/state_....json --plant contradiction

   `--plant` puts one known error into the state first, to check the Supervisor finds it and
   blames the right agent:
       missing-evidence  a Site fact loses its evidence     -> missing_evidence, site_analysis
       fake-citation     a Gap score cites a made-up URL    -> unknown_citation, gap_analysis
       uncovered         Competitors loses a requested type -> not_covered, competitors
       contradiction     Gap calls a type "missing" though Competitors lists places of it
                                                            -> the LLM blames gap_analysis
   `--prompt FILE` also writes the review prompt to FILE, to read it and see its size.
   Needs OPENROUTER_API_KEY in .env.

The input of way 1 is a concept input {"site": {name, lat, lng}, "business_types": [...],
"preferences": "..."} or a test-site file (experiments/test_sites/site_01.json).
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.phases.research.graph import FLOW, build_research_graph
from app.phases.research.supervisor.issues import index_facts
from app.phases.research.supervisor.reviewer import build_prompt
from app.phases.research.supervisor.supervisor import Supervisor

PLANTS = ("missing-evidence", "fake-citation", "uncovered", "contradiction")


def concept_input(data: dict[str, Any]) -> dict[str, Any]:
    """A concept input, from a concept input or a test-site file."""
    if "site" in data:
        return data
    return {
        "site": {"name": data.get("name"), "lat": data["lat"], "lng": data["lng"]},
        "business_types": data.get("business_types") or [],
        "preferences": data.get("preferences") or "",
    }


def ask(interrupts, remember: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Ask every question of every paused agent; the resume value for each interrupt. Each
    answer is also kept in `remember` (field -> answer), so a rerun reuses it instead of
    asking again, as the real app does with the escalations table."""
    resume = {}
    for pending in interrupts:
        rows = []
        for item in pending.value["escalations"]:
            esc = item["escalation"]
            print(f"\nQUESTION ({esc['agent']}): {esc['question']}\n  why: {esc['reason']}")
            for i, choice in enumerate(esc["choices"], 1):
                print(f"  {i}. {choice}")
            answer = ""
            while not answer:
                answer = input("answer> ").strip()
            if answer.isdigit() and 1 <= int(answer) <= len(esc["choices"]):
                answer = esc["choices"][int(answer) - 1]
            rows.append({"escalation_id": esc["escalation_id"], "answer": answer})
            remember[str(item["field"]).strip().lower()] = {
                "answer": answer,
                "escalation_id": esc["escalation_id"],
                "answered_at": datetime.now().astimezone().isoformat(),
            }
        resume[pending.id] = {"answers": rows}
    return resume


def print_loop(state: dict[str, Any], runs: Counter) -> None:
    review = state.get("supervisor_review") or {}
    print("\n================ SUPERVISOR ================")
    print(f"decision: {review.get('decision')}, rerun rounds used: {review.get('rounds')}")
    print("finished runs per agent: " + ", ".join(f"{a} x{n}" for a, n in runs.items()))
    feedback = state.get("supervisor_feedback") or []
    for round_ in sorted({f["round"] for f in feedback}):
        print(f"\n-- rerun round {round_}: feedback sent --")
        for f in (f for f in feedback if f["round"] == round_):
            print(f"  [{f['agent']}] ({f['kind']}) {f['issue']}")
            for fact in f.get("facts") or []:
                print(f"      fact: {fact['label']}  at {fact['path']}")
            print(f"      why this agent: {f.get('reason')}")
    outcomes = [h for h in state.get("supervisor_history") or [] if "outcome" in h]
    if outcomes:
        print("\n-- after each rerun: was the issue fixed? --")
        for o in outcomes:
            print(f"  round {o['round']} [{o['agent']}]: {o['outcome']}  ({o['key'][:90]})")
    print("\n-- open issues --")
    for issue in review.get("open_issues") or ["(none)"]:
        print(f"  {issue}")
    print("\n-- recommended business types --")
    for rec in state.get("recommended_business_types") or []:
        print(f"  {rec['business_type']} ({rec['origin']}): {rec['reason']}")
        print(f"      evidence: {len(rec['evidence'])} facts")
    if not state.get("recommended_business_types"):
        print("  (none)")


async def run(input_file: Path) -> None:
    inputs = concept_input(json.loads(input_file.read_text(encoding="utf-8")))
    runs: Counter = Counter()  # finished runs per agent (a resume after a question is not one)
    remember: dict[str, dict[str, Any]] = {}

    def progress(agent: str, step: str, percent: int) -> None:
        if step == "done":
            runs[agent] += 1
        print(f"[{percent:3d}%] {agent}: {step}", flush=True)

    def lookup(concept_id: str, field: str) -> dict[str, Any] | None:
        return remember.get(field.strip().lower())

    graph = build_research_graph(progress, checkpointer=InMemorySaver(), lookup=lookup)
    config: Any = {"configurable": {"thread_id": "try-supervisor"}}
    started = datetime.now()
    await graph.ainvoke({"concept_id": f"c_local_{started:%H%M%S}", "inputs": inputs}, config)
    while True:
        snapshot = await graph.aget_state(config)
        if not snapshot.interrupts:
            break
        await graph.ainvoke(Command(resume=ask(snapshot.interrupts, remember)), config)

    state = (await graph.aget_state(config)).values
    out = Path("runs") / f"state_{input_file.stem}_{started:%Y%m%d_%H%M%S}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(state, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print_loop(state, runs)
    minutes = (datetime.now() - started).total_seconds() / 60
    print(f"\nDone in {minutes:.1f} min. Full state saved to {out}")


def plant(state: dict[str, Any], kind: str) -> str:
    """Put one known error into the state; return what the Supervisor should report."""
    asked = (state.get("inputs") or {}).get("business_types") or []
    if kind == "missing-evidence":
        facts = (state.get("site_analysis") or {}).get("facts") or []
        if not facts:
            raise SystemExit("This state has no Site facts to break.")
        facts[0].pop("evidence", None)
        return f"missing_evidence on site_analysis ({facts[0]['label']})"
    opps = (state.get("gaps") or {}).get("opportunities") or []
    if kind == "fake-citation":
        if not opps:
            raise SystemExit("This state has no Gap opportunity to break.")
        opps[0]["demand"]["evidence"][0]["evidence"]["source"]["ref"] = "https://made-up.example/x"
        return f"unknown_citation on gap_analysis ({opps[0]['concept']})"
    if kind == "uncovered":
        if not asked:
            raise SystemExit("This state has no requested business types.")
        lost = asked[0].strip().lower()
        groups = (state.get("competitors") or {}).get("by_business_type") or []
        state["competitors"]["by_business_type"] = [
            g for g in groups if g["business_type"].strip().lower() != lost
        ]
        state["competitor_expert_answers"] = []
        return f"not_covered on competitors ({asked[0]})"
    if kind == "contradiction":
        groups = (state.get("competitors") or {}).get("by_business_type") or []
        found = {g["business_type"].strip().lower() for g in groups if g.get("competitors")}
        target = next((o for o in opps if o["business_type"].strip().lower() in found), None)
        if target is None:
            raise SystemExit("No Gap opportunity for a type Competitors found places of.")
        target["situation"] = "missing"
        target["reason"] = f"There are no {target['business_type']} places anywhere near the site."
        return f"a contradiction blamed on gap_analysis ({target['concept']})"
    raise SystemExit(f"Unknown plant: {kind}")


async def review(state_file: Path, kind: str | None, prompt_file: Path | None) -> None:
    state = json.loads(state_file.read_text(encoding="utf-8"))
    # A fresh first review: forget the rounds of the run that saved this state.
    state.update(rerun_round=0, supervisor_history=[], supervisor_feedback=[])
    expected = plant(state, kind) if kind else None
    index = index_facts(state, FLOW)
    print(
        "items per agent: "
        + ", ".join(f"{a} {n}" for a, n in Counter(i.agent for i in index.values()).items())
    )
    if prompt_file:
        prompt = build_prompt(state, FLOW, index)
        prompt_file.write_text(prompt, encoding="utf-8")
        print(
            f"review prompt: {len(prompt):,} characters (~{len(prompt) // 4:,} tokens) "
            f"-> {prompt_file}"
        )
    verdict = await Supervisor(FLOW).review(copy.deepcopy(state))
    print(f"\ndecision: {verdict.decision}   (LLM review ran: {verdict.used_llm})")
    for title, issues in (("issues (rerun)", verdict.issues), ("open issues", verdict.open_issues)):
        print(f"\n-- {title} --")
        for i in issues or []:
            labels = ", ".join(index[f].label for f in i.facts_involved if f in index)
            print(
                f"  [{i.agent}] ({i.kind}) {i.issue}\n      items: {labels or '-'}\n"
                f"      why this agent: {i.reason}"
            )
        if not issues:
            print("  (none)")
    print("\n-- for the expert --")
    for e in verdict.escalations or []:
        print(f"  {' or '.join(e.candidates)}: {e.issue}")
    if not verdict.escalations:
        print("  (none)")
    if expected:
        print(f"\nPLANTED: {kind}. Expected: {expected}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Try the Supervisor for real.")
    sub = parser.add_subparsers(dest="mode", required=True)
    p_run = sub.add_parser("run", help="the whole phase with the review loop")
    p_run.add_argument("input_file", type=Path)
    p_rev = sub.add_parser("review", help="one Supervisor review of a saved state")
    p_rev.add_argument("state_file", type=Path)
    p_rev.add_argument("--plant", choices=PLANTS)
    p_rev.add_argument("--prompt", type=Path, help="write the review prompt to this file")
    args = parser.parse_args()
    if args.mode == "run":
        asyncio.run(run(args.input_file))
    else:
        asyncio.run(review(args.state_file, args.plant, args.prompt))


if __name__ == "__main__":
    main()
