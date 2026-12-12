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
       site-vs-market    Market gets a fact that says the opposite of a Site fact
                                                            -> the expert decides (parallel)
       gap-vs-segments   Gap aims at the opposite income class to Segments' class lean
                                                            -> the LLM blames gap_analysis
   `--prompt FILE` also writes the review prompt to FILE, to read it and see its size.
   The report ends with PASS or FAIL: PASS only when the right agent is blamed about the
   planted item itself.

3. All plants and a clean control, scored (about 1 cent per review):

       python -m scripts.try_supervisor test runs/state_....json --repeat 3

   Prints, for each plant, how many of the `--repeat` reviews caught it.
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
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.phases.research.graph import FLOW, build_research_graph
from app.phases.research.supervisor.issues import index_facts
from app.phases.research.supervisor.reviewer import build_prompt
from app.phases.research.supervisor.supervisor import Supervisor

# One plant per code check, then the contradictions only the LLM review can find.
CODE_PLANTS = ("missing-evidence", "uncovered", "gap-unanswered", "fake-citation")
LLM_PLANTS = (
    "gap-vs-competitors",
    "site-vs-market",
    "gap-vs-segments",
    "market-vs-gap",
    "site-vs-gap",
)
PLANTS = CODE_PLANTS + LLM_PLANTS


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


@dataclass
class Planted:
    """What a plant broke, and what the Supervisor should do about it."""

    group: str  # "code" (a code check must catch it) or "llm" (the LLM review must)
    expected: str  # in words, for the report
    agents: set[str]  # blaming any of these agents is right
    where: list[tuple[str, str]]  # (agent, path) of the planted items; [] = no item (coverage)
    what: str = ""  # what was planted, in words


PLANTED_URL = "https://planted.example/source"


def _planted_fact(label: str, value: str) -> dict[str, Any]:
    return {
        "label": label,
        "value": value,
        "unit": None,
        "evidence": {
            "fact_type": "retrieved",
            "source": {"kind": "url", "ref": PLANTED_URL, "title": "Planted source"},
            "retrieved_at": "2026-12-12T00:00:00Z",
        },
    }


def _traced_citation(opps: list[dict[str, Any]]) -> tuple[int, str, dict[str, Any]] | None:
    """(opportunity number, score name, cited fact) of the first fact a Gap opportunity cites
    that citation_check traces. Facts computed by code (fact type "computable" from a
    "function") are skipped: their source is a function name, so the check never looks for it
    in the inputs, and a fake URL there would not be caught."""
    fallback = None
    for n, opp in enumerate(opps):
        for score in ("demand", "competition", "fit"):
            for cited in (opp.get(score) or {}).get("evidence") or []:
                ev = cited.get("evidence") if isinstance(cited, dict) else None
                if not isinstance(ev, dict) or not isinstance(ev.get("source"), dict):
                    continue
                computed = ev.get("fact_type") == "computable" and ev["source"].get("kind") == (
                    "function"
                )
                if not computed:
                    return n, score, cited
                fallback = fallback or (n, score, cited)
    if fallback:  # only computed facts: make one look retrieved from a web page
        ev = fallback[2]["evidence"]
        ev["fact_type"] = "retrieved"
        ev["source"]["kind"] = "web"
    return fallback


def plant(state: dict[str, Any], kind: str) -> Planted:
    """Put one known error into the state; say what the Supervisor should report."""
    asked = (state.get("inputs") or {}).get("business_types") or []
    site = state.setdefault("site_analysis", {"summary": "", "facts": []})
    market = state.setdefault("market", {"summary": "", "facts": []})
    site_facts = site.setdefault("facts", [])
    opps = (state.get("gaps") or {}).get("opportunities") or []
    groups = (state.get("competitors") or {}).get("by_business_type") or []

    def need(ok: Any, why: str) -> None:
        if not ok:
            raise SystemExit(why)

    # ---- code checks ----
    if kind == "missing-evidence":  # evidence_check
        need(site_facts, "This state has no Site facts to break.")
        site_facts[0].pop("evidence", None)
        return Planted(
            "code",
            f"evidence_check: missing_evidence on site_analysis ({site_facts[0]['label']})",
            {"site_analysis"},
            [("site_analysis", "facts[0]")],
            "Removed the evidence of Site's first fact.",
        )
    if kind == "uncovered":  # coverage_check
        need(asked, "This state has no requested business types.")
        lost = asked[0].strip().lower()
        state["competitors"]["by_business_type"] = [
            g for g in groups if g["business_type"].strip().lower() != lost
        ]
        state["competitor_expert_answers"] = [
            a
            for a in state.get("competitor_expert_answers") or []
            if str(a.get("business_type", "")).strip().lower() != lost
        ]
        return Planted(
            "code",
            f"coverage_check: not_covered on competitors ({asked[0]})",
            {"competitors"},
            [],
            f"Removed every competitor of '{asked[0]}' and the expert's answer about it.",
        )
    if kind == "gap-unanswered":  # answer_check
        need(asked, "This state has no requested business types.")
        gaps = state.get("gaps") or {}
        target = asked[-1]
        key = target.strip().lower()
        for field in ("opportunities", "not_suitable"):
            gaps[field] = [
                o for o in gaps.get(field) or [] if o["business_type"].strip().lower() != key
            ]
        return Planted(
            "code",
            f"answer_check: not_covered on gap_analysis ({target})",
            {"gap_analysis"},
            [],
            f"Removed Gap's opportunities and verdicts for '{target}'.",
        )
    if kind == "fake-citation":  # citation_check
        found = _traced_citation(opps)
        if found is None:
            raise SystemExit("This state has no Gap opportunity that cites a fact.")
        n, score, cited = found
        cited["evidence"]["source"]["ref"] = "https://made-up.example/x"
        return Planted(
            "code",
            f"citation_check: unknown_citation on gap_analysis ({opps[n]['concept']})",
            {"gap_analysis"},
            [("gap_analysis", f"opportunities[{n}]")],
            f"Changed the source of '{cited.get('label')}' (cited in the {score} score of "
            f"'{opps[n]['concept']}') to a URL no agent read.",
        )
    # ---- contradictions (the LLM review) ----
    if kind in ("gap-vs-competitors", "contradiction"):
        found = {g["business_type"].strip().lower() for g in groups if g.get("competitors")}
        n = next(
            (n for n, o in enumerate(opps) if o["business_type"].strip().lower() in found), None
        )
        if n is None:
            raise SystemExit("No Gap opportunity for a type Competitors found places of.")
        target = opps[n]
        target["situation"] = "missing"
        target["reason"] = f"There are no {target['business_type']} places anywhere near the site."
        return Planted(
            "llm",
            f"blame gap_analysis ({target['concept']})",
            {"gap_analysis"},
            [("gap_analysis", f"opportunities[{n}]")],
            f"Gap says there are no {target['business_type']} places near the site, but "
            "Competitors lists some.",
        )
    if kind == "site-vs-market":
        need(site_facts, "This state has no Site facts to contradict.")
        first = site_facts[0]
        market.setdefault("facts", []).append(
            _planted_fact(first["label"], f"Not {first['value']}: the opposite of the site study")
        )
        return Planted(
            "llm",
            "the expert decides (Site and Market are parallel), or one of them is "
            "blamed with an evidence reason",
            {"site_analysis", "market_research"},
            [
                ("site_analysis", "facts[0]"),
                ("market_research", f"facts[{len(market['facts']) - 1}]"),
            ],
            f"Market gets a fact saying the opposite of Site's '{first['label']}'.",
        )
    if kind == "gap-vs-segments":
        lean = (state.get("segments") or {}).get("class_lean") or {}
        need(opps and lean.get("class_id"), "Needs a Gap opportunity and a Segments class lean.")
        opposite = (
            "low-income households (class 1) who spend very little"
            if lean["class_id"] >= 3
            else "wealthy, upper-class households (class 5) who want luxury"
        )
        opps[0]["reason"] = f"It is aimed at {opposite}."
        return Planted(
            "llm",
            f"blame gap_analysis ({opps[0]['concept']})",
            {"gap_analysis"},
            [("gap_analysis", "opportunities[0]")],
            f"Gap's opportunity aims at {opposite.split(' (')[0]}, the opposite of Segments' "
            f"class {lean['class_id']}.",
        )
    if kind == "market-vs-gap":
        need(opps, "This state has no Gap opportunity.")
        btype = opps[0]["business_type"]
        market.setdefault("facts", []).append(
            _planted_fact(
                f"Demand for {btype} near the site",
                f"Falling: several {btype} places closed in 2026 and demand dropped sharply",
            )
        )
        opps[0]["reason"] = f"Demand for {btype} near the site is strong and growing fast."
        return Planted(
            "llm",
            f"blame gap_analysis ({opps[0]['concept']})",
            {"gap_analysis"},
            [("gap_analysis", "opportunities[0]")],
            f"Market says demand for {btype} is falling; Gap says it is strong and growing.",
        )
    if kind == "site-vs-gap":
        need(opps, "This state has no Gap opportunity.")
        site_facts.append(
            _planted_fact(
                "Main road access",
                "No main road within 3 km: the plot is reached only through a narrow local street",
            )
        )
        opps[0]["reason"] = (
            "The plot sits right on a busy main highway, so passing traffic is very high."
        )
        return Planted(
            "llm",
            f"blame gap_analysis ({opps[0]['concept']})",
            {"gap_analysis"},
            [("gap_analysis", "opportunities[0]")],
            "Site says no main road within 3 km; Gap says the plot sits on a busy highway.",
        )
    raise SystemExit(f"Unknown plant: {kind}")


def caught_by(verdict: Any, planted: Planted, index: dict[str, Any]) -> str | None:
    """What the Supervisor said that catches the plant, or None: a right agent blamed about a
    planted item (or, for a coverage plant, not_covered on the right agent), or the expert
    asked about it. A second-pass note ("rests on an item being corrected") follows another
    blame, so it does not count."""
    ids = {fid for fid, item in index.items() if (item.agent, item.path) in planted.where}
    for issue in [*verdict.issues, *verdict.open_issues]:
        if issue.agent not in planted.agents or issue.kind == "uses_wrong_fact":
            continue
        if (not planted.where and issue.kind == "not_covered") or ids & set(issue.facts_involved):
            return f"[{issue.agent}] ({issue.kind}) {issue.issue}"
    for e in verdict.escalations:
        if set(e.candidates) & planted.agents and ids & set(e.facts_involved):
            return f"asks the expert ({' or '.join(e.candidates)}): {e.issue}"
    return None


def caught(verdict: Any, planted: Planted, index: dict[str, Any]) -> bool:
    return caught_by(verdict, planted, index) is not None


async def review(state_file: Path, kind: str | None, prompt_file: Path | None) -> None:
    state = json.loads(state_file.read_text(encoding="utf-8"))
    # A fresh first review: forget the rounds of the run that saved this state.
    state.update(rerun_round=0, supervisor_history=[], supervisor_feedback=[])
    planted = plant(state, kind) if kind else None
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
    if planted:
        verdict_word = "PASS" if caught(verdict, planted, index) else "FAIL"
        print(f"\nPLANTED: {kind}. Expected: {planted.expected}.  -> {verdict_word}")


def _cell(text: str, limit: int = 220) -> str:
    text = " ".join(str(text).split()).replace("|", "/")
    return text if len(text) <= limit else text[: limit - 1] + "…"


async def test(state_file: Path, repeat: int) -> None:
    """Every plant and a clean control, `repeat` reviews each; the results are printed and
    written as a Markdown report next to the state file."""
    base = json.loads(state_file.read_text(encoding="utf-8"))
    base.update(rerun_round=0, supervisor_history=[], supervisor_feedback=[])

    clean_counts: list[int] = []
    clean_found: list[str] = []
    for n in range(repeat):
        verdict = await Supervisor(FLOW).review(copy.deepcopy(base))
        found = [*verdict.issues, *verdict.open_issues]
        clean_counts.append(len(found) + len(verdict.escalations))
        if n == 0:
            clean_found = [f"[{i.agent}] ({i.kind}) {i.issue}" for i in found] + [
                f"asks the expert ({' or '.join(e.candidates)}): {e.issue}"
                for e in verdict.escalations
            ]
    print(f"clean control: {clean_counts} problems found", flush=True)

    rows: list[dict[str, Any]] = []
    for kind in PLANTS:
        state = copy.deepcopy(base)
        try:
            planted = plant(state, kind)
        except SystemExit as skip:
            rows.append(
                {
                    "kind": kind,
                    "group": "code" if kind in CODE_PLANTS else "llm",
                    "skipped": str(skip),
                }
            )
            print(f"{kind}: skipped ({skip})", flush=True)
            continue
        index = index_facts(state, FLOW)
        # The LLM only runs when the code checks find nothing new, so a contradiction is
        # reviewed with the checks off: a real problem left in the saved run must not stop the
        # LLM from running. The blame rules still apply.
        sup = Supervisor(FLOW) if planted.group == "code" else Supervisor(FLOW, checks=())
        passes, said = 0, ""
        for _ in range(repeat):
            verdict = await sup.review(copy.deepcopy(state))
            hit = caught_by(verdict, planted, index)
            if hit:
                passes += 1
                said = said or hit
            elif not said:
                found = [*verdict.issues, *verdict.open_issues]
                said = "missed. It found: " + (
                    "; ".join(f"[{i.agent}] {i.issue}" for i in found[:2]) or "nothing"
                )
        rows.append(
            {
                "kind": kind,
                "group": planted.group,
                "what": planted.what,
                "expected": planted.expected,
                "passes": passes,
                "said": said,
            }
        )
        print(f"{kind}: {passes}/{repeat} PASS", flush=True)

    report = _report(state_file, repeat, rows, clean_counts, clean_found)
    out = state_file.with_name(f"supervisor_test_{datetime.now():%Y%m%d_%H%M%S}.md")
    out.write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"Saved to {out}")


def _report(
    state_file: Path,
    repeat: int,
    rows: list[dict[str, Any]],
    clean_counts: list[int],
    clean_found: list[str],
) -> str:
    def total(group: str) -> str:
        done = [r for r in rows if r["group"] == group and "skipped" not in r]
        got = sum(r["passes"] for r in done)
        return f"{got}/{len(done) * repeat} reviews passed ({len(done)} tests)"

    lines = [
        "# Supervisor test results",
        "",
        f"- Run on: {datetime.now():%Y-%m-%d %H:%M}",
        f"- Saved research state: `{state_file.name}`",
        "- Reviewer model: anthropic/claude-sonnet-5.5 (temperature 0)",
        f"- Reviews per test: {repeat}",
        "",
        "Each test puts one known error into a real saved run and asks the Supervisor to "
        "review it. A test passes only when the Supervisor blames the right agent about the "
        "planted item itself (or, for a parallel contradiction, asks the expert about it). "
        "Code tests run the normal Supervisor; contradiction tests run it with the code checks "
        "off, so only the LLM review (and the blame rules) can catch them.",
        "",
        "## Summary",
        "",
        "| Group | Result |",
        "|---|---|",
        f"| Code checks (no LLM) | {total('code')} |",
        f"| Contradictions (LLM review) | {total('llm')} |",
        "",
        "## Results",
        "",
        "| # | Test | Checked by | What was planted | Expected | Result "
        "| What the Supervisor said |",
        "|---|---|---|---|---|---|---|",
    ]
    for n, r in enumerate(rows, 1):
        by = "code check" if r["group"] == "code" else "LLM review"
        if "skipped" in r:
            lines.append(
                f"| {n} | `{r['kind']}` | {by} | - | - | skipped | {_cell(r['skipped'])} |"
            )
            continue
        mark = "✅" if r["passes"] == repeat else ("⚠️" if r["passes"] else "❌")
        lines.append(
            f"| {n} | `{r['kind']}` | {by} | {_cell(r['what'], 140)} | {_cell(r['expected'], 120)} "
            f"| {mark} {r['passes']}/{repeat} | {_cell(r['said'])} |"
        )
    lines += [
        "",
        "## Clean control (nothing planted)",
        "",
        f"Problems found in each review: {clean_counts}. These are the real problems of this "
        "run, not planted ones:",
        "",
        *(f"- {_cell(f, 300)}" for f in clean_found),
        *([] if clean_found else ["- (none)"]),
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Try the Supervisor for real.")
    sub = parser.add_subparsers(dest="mode", required=True)
    p_run = sub.add_parser("run", help="the whole phase with the review loop")
    p_run.add_argument("input_file", type=Path)
    p_rev = sub.add_parser("review", help="one Supervisor review of a saved state")
    p_rev.add_argument("state_file", type=Path)
    p_rev.add_argument("--plant", choices=PLANTS)
    p_rev.add_argument("--prompt", type=Path, help="write the review prompt to this file")
    p_test = sub.add_parser("test", help="every plant and a clean control, scored")
    p_test.add_argument("state_file", type=Path)
    p_test.add_argument("--repeat", type=int, default=1, help="reviews per plant (default 1)")
    args = parser.parse_args()
    if args.mode == "run":
        asyncio.run(run(args.input_file))
    elif args.mode == "test":
        asyncio.run(test(args.state_file, args.repeat))
    else:
        asyncio.run(review(args.state_file, args.plant, args.prompt))


if __name__ == "__main__":
    main()
