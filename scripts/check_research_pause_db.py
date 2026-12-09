"""Check the research phase's pause and resume against the real Supabase (PR "A6").

Runs the activities the worker runs, without Temporal, with the real model, tools and database:
    python -m scripts.check_research_pause_db experiments/test_sites/site_01.json
    python -m scripts.check_research_pause_db experiments/test_sites/site_01.json --rerun
    ( the --rerun costs one more research run, to check the stored answers are reused)
    
Works for every agent that is a real node of the research graph and asks through the shared
escalation module (app/shared/hitl/escalation.py): it checks the questions of all agents, and
finds each answer as an `expert` fact in any agent's output.

1. creates a test concept;
2. run_phase: the agents pause, and the activity saves their questions in `escalations`;
3. checks the saved rows (status open, field, the same ids the activity returned);
4. answers each question in the database, the way the API does (the first choice);
5. resume_phase: the phase finishes, and the answers are `expert` facts in the result;
6. save_phase_result: checks the result is in `phase_results` (only once that activity saves);
7. with --rerun: runs the same concept again and checks the stored answers are reused (no
   question asked again). Costs one more research run;
8. deletes the test concept (its escalations and results go with it).

It costs one research run (the real agents' LLM and API calls). Needs SUPABASE_URL,
SUPABASE_SERVICE_KEY, the model and tool keys, and the escalations migration applied.
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4

from temporalio.testing import ActivityEnvironment

from app.orchestrator.activities import resume_phase, run_phase, save_phase_result
from app.shared import db
from app.shared.schemas_generated.concept_schema import ConceptInput
from app.shared.schemas_generated.phase_result_schema import PhaseName

WAITING = "waiting_for_expert"


def step(text: str) -> None:
    print(f"  OK  {text}")


def expert_refs(value: Any) -> set[str]:
    """The escalation ids of every `expert` fact anywhere in a result (any agent's output)."""
    found: set[str] = set()
    if isinstance(value, dict):
        evidence = value.get("evidence")
        if isinstance(evidence, dict) and evidence.get("fact_type") == "expert":
            found.add(evidence["source"]["ref"])
        for item in value.values():
            found |= expert_refs(item)
    elif isinstance(value, list):
        for item in value:
            found |= expert_refs(item)
    return found


def site_of(input_file: Path) -> dict[str, Any]:
    data = json.loads(input_file.read_text(encoding="utf-8"))
    site = data.get("site", data)  # market input shape, or a flat test site file
    return {"name": site.get("name"), "lat": site["lat"], "lng": site["lng"]}


async def check(input_file: Path, rerun: bool) -> None:
    site = site_of(input_file)
    concept_id = f"c_check_{uuid4().hex[:8]}"
    env = ActivityEnvironment()
    print(f"Test concept: {concept_id} ({site['name']})")

    db.create_concept(concept_id, ConceptInput.model_validate({"site": site}))
    step("concept row saved")
    try:
        print("  ..  running the research phase (LLM and APIs), this takes a moment")
        result = await env.run(run_phase, concept_id, "research", {"site": site})
        assert result["status"] == WAITING, f"expected a pause, got {result['status']!r}"
        asked = result["escalations"]
        step(f"the phase paused with {len(asked)} question(s)")

        saved = db.list_open_escalations(concept_id)
        assert sorted(r["escalation_id"] for r in saved) == sorted(
            e["escalation_id"] for e in asked
        ), "the saved rows are not the questions the activity returned"
        assert all(r["status"] == "open" and r["field"] for r in saved), saved
        by_agent: dict[str, list[str]] = {}
        for row in saved:
            by_agent.setdefault(row["agent"], []).append(row["field"])
        asked_text = "; ".join(f"{a}: {', '.join(sorted(f))}" for a, f in sorted(by_agent.items()))
        step(f"run_phase saved them in `escalations` as open ({asked_text})")

        answers: dict[str, str] = {}
        for row in saved:
            answer = row["choices"][0]
            assert db.answer_escalation(concept_id, row["escalation_id"], answer), row
            answers[row["escalation_id"]] = answer
        assert db.list_open_escalations(concept_id) == []
        step("every question answered in the database (no open question left)")

        print("  ..  resuming with the answers")
        while True:
            result = await env.run(resume_phase, concept_id, "research", answers)
            if result["status"] != WAITING:
                break
            for esc in result["escalations"]:  # paused again: answer the new questions too
                answers[esc["escalation_id"]] = esc["choices"][0]
                db.answer_escalation(concept_id, esc["escalation_id"], esc["choices"][0])
        assert result["status"] == "done", result["status"]
        expert = expert_refs(result["fields"])
        missing = set(answers) - expert
        assert not missing, f"answers not in the result as expert facts: {sorted(missing)}"
        step(f"the phase finished; all {len(answers)} answers are expert facts in the result")

        saved_result = await env.run(save_phase_result, result)
        if isinstance(saved_result, dict):
            latest = db.get_latest_phase_result(concept_id, PhaseName.research)
            assert latest is not None and latest.version == saved_result["version"], latest
            step(f"save_phase_result saved it in `phase_results` (version {latest.version})")
        else:
            print("  --  save_phase_result does not save yet: `phase_results` not checked")

        for name, field in sorted(result["fields"].items()):
            if isinstance(field["value"], dict) and field["value"].get("summary"):
                print(f"\n{name} summary:\n{field['value']['summary']}")
        print()

        if rerun:
            print("  ..  running the same concept again (stored answers should be reused)")
            again = await env.run(run_phase, concept_id, "research", {"site": site})
            if again["status"] == WAITING:
                repeated = sorted({e["escalation_id"] for e in again["escalations"]} & set(answers))
                assert not repeated, f"answered questions were asked again: {repeated}"
                step("the rerun reused every stored answer (it only asked new questions)")
            else:
                step("the rerun reused every stored answer: no question asked, it finished")
            if "fields" in again:
                reused = expert_refs(again["fields"])
                assert set(answers) <= reused, sorted(set(answers) - reused)
                step("the reused answers are expert facts with their original escalation ids")
    finally:
        db.get_client().table("concepts").delete().eq("id", concept_id).execute()
        client = db.get_client()
        left = client.table("escalations").select("escalation_id").eq("concept_id", concept_id)
        gone = not left.execute().data
        print(f"\n  {'OK ' if gone else 'BAD'} test concept deleted (with its rows)")
    print("All checks passed.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the research pause and resume")
    parser.add_argument("input_file", type=Path, help="Test site JSON file")
    parser.add_argument(
        "--rerun",
        action="store_true",
        help="run the same concept again and check the answers are reused (one more research run)",
    )
    args = parser.parse_args()
    run = check(args.input_file, args.rerun)
    if sys.platform == "win32":  # psycopg (the Postgres checkpointer) needs this loop on Windows
        asyncio.run(run, loop_factory=asyncio.SelectorEventLoop)
    else:
        asyncio.run(run)


if __name__ == "__main__":
    main()
