"""LLM judge for saved site analysis runs. Run it after the agent, on your own machine.

    python -m experiments.site_analysis.judge --judge-model anthropic/claude-sonnet-5-5

Per run: precision, recall and F1 over small facts (judge), NumGround (code), unknown lines, and
coherence, consistency, fluency, relevance 1-5 (SummEval definitions, G-Eval style, one call
each, without G-Eval's probability weighting). Writes judge.csv and judge_details/*.json.

The "actual" set is built from the tool facts alone (the judge does not see the summary) and saved
in judge_atoms/, so every model with the same facts is measured against the same set. Check those
files by hand; an edited file is reused.
Use ONE judge model for all runs, from a different family than the agent models.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any
from functools import partial

from experiments.shared.llm import LLM, chat, parse_json
from experiments.site_analysis.checks import CITATION, _numbers

HERE = Path(__file__).resolve().parent
LABELS = ("supported", "contradicted", "assumption")

ATOMS_PROMPT = """Split each tool fact into small facts, one piece of information each (for
example one destination with its drive time, or one road class with its count). Keep names,
numbers, directions and words like "mapped" exactly. Add nothing and drop nothing.
Return only JSON: {"atoms": [{"fact": "F1", "text": "..."}]}"""

CLAIMS_PROMPT = """You check a site analysis summary against tool facts.
For each statement line: split it into small claims (one piece of information each). Label each
claim using ONLY the facts that its line cites:
"supported" (the cited facts say it, including every number, name and direction),
"contradicted" (the cited facts say something different),
"assumption" (the cited facts do not say it: opinions, causes, judgements, extra detail).
Do not use what you know about the place.
Then for EVERY id in actual_facts say whether the whole summary states it correctly
(found: true or false). A wrong number, name or direction means false.
Then for EVERY question id say whether an unknown line ("?") covers it (true or false).
List unknown lines that match no question or that state something as true.
Return only JSON:
{"claims": [{"line": 1, "claim": "...", "label": "...", "why": "..."}],
 "actual": [{"id": "A1", "found": true, "why": "..."}],
 "questions": [{"id": "Q1", "covered": true}],
 "bad_unknown_lines": ["..."]}"""

METRICS = {
    "coherence": "The collective quality of all sentences. The summary should be well-structured "
    "and well-organized, not a heap of related information.",
    "consistency": "Factual alignment between the summary and the source. Only statements entailed "
    "by the source. Penalize hallucinated facts.",
    "fluency": "The quality of individual sentences. No formatting problems, capitalization errors "
    "or obviously ungrammatical sentences that make the text hard to read.",
    "relevance": "Selection of important content from the source. Only important information. "
    "Penalize redundancy and excess information.",
}
RATING_PROMPT = """You rate one quality of a site analysis summary written for a consultant.
Quality: {name}. Definition: {definition}
The required format is: lines starting "- " with citations like [F1], then lines starting "? "
for unknowns. Do not penalize this format itself.
First reason step by step, then give an integer score from 1 (worst) to 5 (best).
Return only JSON: {{"reason": "...", "score": 3}}"""


def statement_lines(summary: str) -> list[str]:
    return [ln.strip() for ln in summary.splitlines() if ln.strip().startswith("- ")]


def cited_ids(line: str) -> list[str]:
    return [i.strip() for group in CITATION.findall(line) for i in group.split(",")]


def num_ground(summary: str, facts: dict[str, str]) -> float | str:
    """Share of statement lines with numbers whose numbers are all in the facts they cite."""
    total = good = 0
    for line in statement_lines(summary):
        said = _numbers(CITATION.sub("", line))
        if not said:
            continue
        total += 1
        good += said <= _numbers(" ".join(facts.get(i, "") for i in cited_ids(line)))
    return round(good / total, 3) if total else ""


def _ask(llm: LLM, model: str, system: str, payload: dict) -> tuple[dict[str, Any], float]:
    reply = llm(model, system, json.dumps(payload, ensure_ascii=False))
    return parse_json(reply.text), reply.cost_usd or 0.0


def actual_set(facts: dict[str, str], model: str, llm: LLM, cache: Path | None) -> tuple[dict, float]:
    """The small facts the summary should contain. Built once per list of facts."""
    key = hashlib.sha256(json.dumps(facts, ensure_ascii=False).encode()).hexdigest()[:16]
    path = cache / f"{key}.json" if cache else None
    if path and path.exists():
        return json.loads(path.read_text(encoding="utf-8")), 0.0
    reply, cost = _ask(llm, model, ATOMS_PROMPT, {"facts": facts})
    atoms = reply["atoms"]
    if {a["fact"] for a in atoms} != set(facts):
        raise ValueError("the actual set does not cover exactly the tool facts")
    actual = {f"A{i}": a["text"] for i, a in enumerate(atoms, 1)}
    if path:
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(actual, indent=2, ensure_ascii=False), encoding="utf-8")
    return actual, cost


def judge_run(
    output: dict[str, Any], model: str, llm: LLM = chat, cache: Path | None = None
) -> tuple[dict, dict]:
    summary = output["summary"]
    facts = {f"F{i}": f["claim"] for i, f in enumerate(output["facts"], 1)}
    questions = {f"Q{i}": e["question"] for i, e in enumerate(output["escalations"], 1)}
    lines = [
        {"line": n, "text": ln, "cited_facts": {i: facts.get(i, "(no such fact)") for i in cited_ids(ln)}}
        for n, ln in enumerate(statement_lines(summary), 1)
    ]
    unknown = [ln.strip() for ln in summary.splitlines() if ln.strip().startswith("?")]
    source = output.get("site_facts") or output["facts"]  # grid runs: every tool's facts
    wanted = {f"F{i}": claim for i, claim in enumerate(sorted(f["claim"] for f in source), 1)}
    actual, atoms_cost = actual_set(wanted, model, llm, cache)
    # LLM evaluates claims and atomic facts 
    checked, cost = _ask(
        llm,
        model,
        CLAIMS_PROMPT,
        {"statement_lines": lines, "all_facts": facts, "actual_facts": actual, "questions": questions, "unknown_lines": unknown},
    )
    # python calculates Precision, Recall, F1
    # but it depends on the judge's evaluated claims and facts
    labels = [c["label"] for c in checked["claims"]]
    if not labels or any(x not in LABELS for x in labels):
        raise ValueError("judge returned no claims or an unknown label")
    found = {a["id"]: a["found"] for a in checked["actual"]}
    covered = {q["id"]: q["covered"] for q in checked["questions"]}
    if set(found) != set(actual) or set(covered) != set(questions):
        raise ValueError("judge did not answer for every actual fact and question")
    precision = labels.count("supported") / len(labels)
    recall = sum(bool(v) for v in found.values()) / len(actual)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    cost += atoms_cost

    row: dict[str, Any] = {
        "num_ground": num_ground(summary, facts),
        "claims": len(labels),
        **{x: labels.count(x) for x in LABELS},
        "precision": round(precision, 3),
        "actual_facts": len(actual),
        "actual_found": sum(bool(v) for v in found.values()),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "unknown_recall": round(sum(bool(v) for v in covered.values()) / len(questions), 3)
        if questions
        else "",
        "bad_unknown_lines": len(checked["bad_unknown_lines"]),
    }
    details: dict[str, Any] = {"actual": actual, "check": checked, "ratings": {}}
    for name, definition in METRICS.items():
        rating, spent = _ask(
            llm,
            model,
            RATING_PROMPT.format(name=name, definition=definition),
            {"source_facts": facts, "unknown_questions": questions, "summary": summary},
        )
        score = rating["score"]
        if score not in (1, 2, 3, 4, 5):
            raise ValueError(f"{name}: score must be 1-5, got {score!r}")
        row[name] = score
        details["ratings"][name] = rating
        cost += spent
    row["judge_cost_usd"] = round(cost, 6)
    return row, details


def main(folder: Path = HERE, llm: LLM = partial(chat, temperature=0.0)) -> None:
    p = argparse.ArgumentParser(description="Judge saved Site analysis runs")
    p.add_argument("--judge-model", required=True)
    p.add_argument("--runs", default="*", help="glob over runs/ file names, without .json")
    p.add_argument("--folder", type=Path, default=folder, help="folder that holds runs/")
    a = p.parse_args()
    folder = a.folder
    out_file = folder / "judge.csv"
    done = set()
    if out_file.exists():
        with out_file.open(encoding="utf-8", newline="") as f:
            done = {(r["output_file"], r["judge_model"]) for r in csv.DictReader(f)}
    (folder / "judge_details").mkdir(exist_ok=True)
    for path in sorted((folder / "runs").glob(f"{a.runs}.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        config = run["config"]
        if config["model"] == "none" or (path.name, a.judge_model) in done:
            continue
        try:
            scores, details = judge_run(run["output"], a.judge_model, llm, folder / "judge_atoms")
        except Exception as exc:  # one bad reply must not lose the other runs
            print(f"{path.name}: FAILED {exc}")
            continue
        row = {
            "output_file": path.name,
            "site": run["site_id"],
            "model": config["model"],
            "prompt": config["prompt_version"],
            "judge_model": a.judge_model,
            **scores,
        }
        new = not out_file.exists()
        with out_file.open("a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if new:
                writer.writeheader()
            writer.writerow(row)
        slug = a.judge_model.replace("/", "-")
        (folder / "judge_details" / f"{path.stem}__{slug}.json").write_text(
            json.dumps(details, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"{path.name}: precision={row['precision']} recall={row['recall']}")


if __name__ == "__main__":
    main()