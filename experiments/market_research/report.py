"""Turn metrics.csv (and judge.csv, if any) into one ranked table per variant.

    python -m experiments.market_research.report            # prints, writes report.md
    python -m experiments.market_research.report --filter "loop"

Per variant: how many runs, how many passed every gate, then the mean (± spread over runs)
of the main numbers. Variants that failed a gate in any run are listed last, unranked.

Ranking:
  - stage A variants (no synthesis) by topics covered, then relevant citable sources in
    total, then fewer invalid tool calls, then cost;
  - full variants by judge support rate when judged, else by number_grounded, then
    expected recall, then cost.
The weights are deliberately simple; agree on them as a team before the spec 6.2 PR.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SHOW = [
    "tool_calls",
    "invalid_tool_calls",
    "agent_turns",
    "questions",
    "groups_covered",
    "sources_relevant_citable",
    "relevant_citable_per_question",
    "wasted_questions",
    "facts",
    "number_grounded",
    "facts_fresh_source",
    "escalations",
    "support_rate",
    "expected_recall",
    "cost_usd",
    "llm_seconds",
]


def _rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _stat(values: list[str]) -> tuple[float | None, float | None]:
    nums = [float(v) for v in values if v not in ("", None)]
    if not nums:
        return None, None
    return statistics.mean(nums), (statistics.pstdev(nums) if len(nums) > 1 else 0.0)


# Errors that say nothing about the model: dropped connections, our timeout, rate limits,
# exhausted free quotas, provider outages. Such runs are counted as "setup failures" and left
# out of the ranking, so a quota or a Wi-Fi drop can't push a good model out of first place.
SETUP_ERRORS = (
    "ReadError",
    "ConnectError",
    "RemoteProtocolError",
    "Timeout",
    "HTTP 429",
    "HTTP 500",
    "HTTP 502",
    "HTTP 503",
    "HTTP 504",
    "quota",
    "is not set in .env",
)


def run_error(output_file: str, runs_dir: Path | None = None) -> str:
    path = (runs_dir or HERE / "runs") / output_file
    if not path.exists():
        return ""
    return json.loads(path.read_text(encoding="utf-8"))["output"].get("error", "")


def is_setup_failure(row: dict[str, str], runs_dir: Path | None = None) -> bool:
    if row.get("gate_errors") != "False":
        return False
    error = run_error(row["output_file"], runs_dir)
    return any(marker in error for marker in SETUP_ERRORS)


def build(
    metrics: list[dict[str, str]],
    judged: list[dict[str, str]],
    filt: str = "",
    runs_dir: Path | None = None,
) -> list[dict[str, Any]]:
    judge_by_file = {r["output_file"]: r for r in judged}
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    setup_failures: dict[str, int] = defaultdict(int)
    for r in metrics:
        if filt and filt not in r["variant"]:
            continue
        if is_setup_failure(r, runs_dir):
            setup_failures[r["variant"]] += 1
            continue
        j = judge_by_file.get(r["output_file"], {})
        groups[r["variant"]].append(
            {
                **r,
                "support_rate": j.get("support_rate", ""),
                "expected_recall": j.get("expected_recall", ""),
            }
        )
    for variant in setup_failures:  # a variant whose every run failed for setup reasons
        groups.setdefault(variant, [])
    table = []
    for variant, rows in groups.items():
        entry: dict[str, Any] = {
            "variant": variant,
            "setup_failures": setup_failures.get(variant, 0),
            "runs": len(rows),
            "sites": len({r["site_id"] for r in rows}),
            "gates_passed": sum(r["gate_ok"] == "True" for r in rows),
        }
        for col in SHOW:
            entry[col] = _stat([r.get(col, "") for r in rows])
        stops = [r.get("stop_reason", "") for r in rows if r.get("stop_reason")]
        entry["stops"] = ", ".join(f"{s} ×{stops.count(s)}" for s in sorted(set(stops)))
        table.append(entry)

    def mean(e: dict[str, Any], col: str) -> float:
        return e[col][0] if e[col][0] is not None else -1.0

    def rank_key(e: dict[str, Any]) -> tuple:
        failed = e["runs"] == 0 or e["gates_passed"] < e["runs"]
        stage_a_only = "B[-]" in e["variant"]
        cost = e["cost_usd"][0] if e["cost_usd"][0] is not None else 1e9
        if stage_a_only:
            # Coverage first: sources per call alone rewards a model that stops early
            # (round 1: Flash-Lite "won" with 3 of 6 topics). Then total useful sources,
            # then fewer bad calls, then cost.
            return (
                failed,
                -mean(e, "groups_covered"),
                -mean(e, "sources_relevant_citable"),
                mean(e, "invalid_tool_calls") if e["invalid_tool_calls"][0] is not None else 0,
                cost,
            )
        quality = (
            mean(e, "support_rate")
            if e["support_rate"][0] is not None
            else mean(e, "number_grounded")
        )
        return (failed, -quality, -mean(e, "expected_recall"), cost)

    return sorted(table, key=rank_key)


def to_markdown(table: list[dict[str, Any]]) -> str:
    def cell(v: tuple[float | None, float | None]) -> str:
        m, s = v
        if m is None:
            return ""
        return f"{m:.2f}" + (f" ±{s:.2f}" if s else "")

    head = ["#", "variant", "runs", "setup failures", "sites", "gates"] + SHOW + ["stops"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for i, e in enumerate(table, start=1):
        rank = str(i) if e["runs"] and e["gates_passed"] == e["runs"] else "✗"
        lines.append(
            "| "
            + " | ".join(
                [
                    rank,
                    f"`{e['variant']}`",
                    str(e["runs"]),
                    str(e["setup_failures"]),
                    str(e["sites"]),
                    f"{e['gates_passed']}/{e['runs']}",
                ]
                + [cell(e[c]) for c in SHOW]
            )
            + " |"
        )
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Rank Market research variants")
    p.add_argument("--filter", default="", help="only variants whose id contains this text")
    a = p.parse_args()
    table = build(_rows(HERE / "metrics.csv"), _rows(HERE / "judge.csv"), a.filter)
    md = (
        "# Market research variants, ranked\n\n"
        + to_markdown(table)
        + "\n\n✗ = failed a gate in at least one run, or no run completed (unranked). Setup"
        " failures (network drops, timeouts, rate limits, quotas) are left out of the runs"
        " and the ranking.\n"
    )
    (HERE / "report.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
