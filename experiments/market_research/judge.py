"""The LLM judge: the checks code can't do. Run it after the runs you want to compare.

For each fact of a run it asks: does the cited source (title + snippet) support this claim?
(support rate, after ALCE citation precision, Gao et al. 2023, and FActScore, Min et al.
2023). For each expected fact in the test site file, it asks whether the output found it
(expected recall; needs `expected.market_research` filled in, plan X0).

Use a judge model from a different family than the models being compared, so it doesn't
favour its own family. Spot-check its verdicts by hand (and with Ali Ashraf) before
trusting it.

    python -m experiments.market_research.judge --judge-model openrouter/openai/gpt-4.1 \
        --runs "2026120*"          # glob over runs/; writes judge.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from experiments.shared.llm import LLM, chat, parse_json
from experiments.shared.runner import load_site

HERE = Path(__file__).resolve().parent
JUDGE_FILE = HERE / "judge.csv"
VERDICTS_FILE = HERE / "judge_verdicts.jsonl"
COLUMNS = [
    "output_file",
    "variant",
    "site_id",
    "judge_model",
    "facts_judged",
    "supported",
    "partial",
    "unsupported",
    "support_rate",
    "expected",
    "expected_found",
    "expected_recall",
    "judge_cost_usd",
]

SUPPORT_PROMPT = """You check citations. For each claim you get the sources it cites (title,
snippet, date). Answer whether the sources, as given, state the claim:
"supported" (all of it, including any number), "partial" (part of it, or a number differs),
"unsupported" (not stated, or only implied). Judge only from the text given; don't use what
you know. Return JSON: {"verdicts": [{"id": "<claim id>", "verdict": "...", "why": "<short>"}]}"""

RECALL_PROMPT = """You compare a market research output with facts an expert expected it to
find. For each expected fact, say whether the output states it (same meaning; numbers may be
rounded). Return JSON:
{"found": [{"expected": "<text>", "found": true|false, "fact_id": "<id or null>"}]}"""


def append_verdicts(
    verdicts: list[dict[str, Any]], verdicts_file: Path = VERDICTS_FILE
) -> None:
    """Append per-fact judge verdicts as JSONL so an expert can spot-check them later."""
    if not verdicts:
        return
    with verdicts_file.open("a", encoding="utf-8") as f:
        for item in verdicts:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def judge_run_detailed(
    run: dict[str, Any],
    judge_model: str,
    llm: LLM = chat,
    output_file: str = "",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Judge one run and return both the aggregate judge.csv row and per-fact verdicts."""
    out = run["output"]
    by_id = {s["id"]: s for s in out.get("evidence_pack") or []}
    facts = out.get("facts") or []
    cost = 0.0
    counts = {"supported": 0, "partial": 0, "unsupported": 0}
    fact_verdicts: list[dict[str, Any]] = []
    if facts:
        items = [
            {
                "id": f["id"],
                "claim": f["claim"],
                "value": f.get("value"),
                "sources": [
                    {k: by_id[i].get(k) for k in ("title", "snippet", "date")}
                    for i in f["valid_source_ids"]
                ],
            }
            for f in facts
        ]
        reply = llm(judge_model, SUPPORT_PROMPT, json.dumps(items, ensure_ascii=False))
        cost += reply.cost_usd or 0
        verdict_by_id: dict[str, dict[str, Any]] = {}
        for verdict in parse_json(reply.text).get("verdicts") or []:
            v_label = verdict.get("verdict")
            if v_label in counts:
                counts[v_label] += 1
                verdict_by_id[str(verdict.get("id") or "")] = verdict
        for f in facts:
            fid = str(f.get("id") or "")
            verdict = verdict_by_id.get(fid)
            if not verdict:
                continue
            srcs = [by_id[i] for i in f.get("valid_source_ids") or [] if i in by_id]
            fact_verdicts.append(
                {
                    "output_file": output_file,
                    "variant": out["variant"]["key"],
                    "site_id": run["site_id"],
                    "judge_model": judge_model,
                    "fact_id": fid,
                    "group": f.get("group") or "",
                    "claim": f.get("claim") or "",
                    "value": f.get("value") if f.get("value") is not None else "",
                    "unit": f.get("unit") or "",
                    "sources": [
                        {
                            "id": s.get("id") or "",
                            "title": s.get("title") or "",
                            "date": s.get("date") or "",
                            "snippet": s.get("snippet") or "",
                            "url": s.get("url") or "",
                        }
                        for s in srcs
                    ],
                    "judge_verdict": verdict["verdict"],
                    "judge_why": verdict.get("why") or "",
                }
            )

    expected = load_site(run["site_id"]).get("expected", {}).get("market_research") or []
    found = 0
    if expected and facts:
        user = json.dumps(
            {
                "expected": expected,
                "output_facts": [{"id": f["id"], "claim": f["claim"]} for f in facts],
            },
            ensure_ascii=False,
        )
        reply = llm(judge_model, RECALL_PROMPT, user)
        cost += reply.cost_usd or 0
        found = sum(bool(x.get("found")) for x in parse_json(reply.text).get("found") or [])

    judged = sum(counts.values())
    row = {
        "variant": out["variant"]["key"],
        "site_id": run["site_id"],
        "judge_model": judge_model,
        "facts_judged": judged,
        **counts,
        "support_rate": round(counts["supported"] / judged, 3) if judged else "",
        "expected": len(expected),
        "expected_found": found if expected else "",
        "expected_recall": round(found / len(expected), 3) if expected else "",
        "judge_cost_usd": round(cost, 6),
    }
    return row, fact_verdicts


def judge_run(run: dict[str, Any], judge_model: str, llm: LLM = chat) -> dict[str, Any]:
    return judge_run_detailed(run, judge_model, llm=llm)[0]


def main() -> None:
    p = argparse.ArgumentParser(description="Judge saved Market research runs")
    p.add_argument("--judge-model", required=True)
    p.add_argument("--runs", default="*", help="glob over runs/ file names")
    a = p.parse_args()
    done = set()
    if JUDGE_FILE.exists():
        with JUDGE_FILE.open(encoding="utf-8") as f:
            done = {(r["output_file"], r["judge_model"]) for r in csv.DictReader(f)}
    files = sorted(
        (HERE / "runs").glob(f"{a.runs}.json" if not a.runs.endswith(".json") else a.runs)
    )
    new = not JUDGE_FILE.exists()
    with JUDGE_FILE.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        for path in files:
            if (path.name, a.judge_model) in done:
                continue
            run = json.loads(path.read_text(encoding="utf-8"))
            if not run["output"].get("facts"):
                continue
            summary, verdicts = judge_run_detailed(run, a.judge_model, output_file=path.name)
            row = {"output_file": path.name, **summary}
            w.writerow(row)
            append_verdicts(verdicts)
            print(f"{path.name}: support={row['support_rate']} recall={row['expected_recall']}")


if __name__ == "__main__":
    main()
