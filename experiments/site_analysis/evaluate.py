"""Code-only evaluation of saved site analysis runs. No LLM, no network.

    python -m experiments.site_analysis.evaluate

Reads experiments/site_analysis/runs/*.json and writes evaluation.csv.
It does not judge meaning: invented words next to a real citation still need a judge or a human.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

from experiments.site_analysis.checks import CITATION, check_summary

HERE = Path(__file__).resolve().parent
TOOLS = ("get_map_data", "get_terrain", "get_sun", "get_travel_times")
MAX_WORDS = 150
DIRECTION = re.compile(r"\b(?:north|south)(?:-(?:east|west))?\b|\b(?:east|west)\b", re.I)
MINUTES = re.compile(r"(\d+)(?:\s*(?:to|-)\s*(\d+))?\s*min")


def tool_scores(chosen: list[str]) -> dict[str, Any]:
    valid = [c for c in chosen if c in TOOLS]
    return {
        "tool_recall": round(len(set(valid)) / len(TOOLS), 2),
        "invalid_calls": len(chosen) - len(valid),
        "repeated_calls": len(valid) - len(set(valid)),
    }


def wrong_directions(lines: list[str], facts: list[dict]) -> list[str]:
    """A compass word must appear in a fact that the same line cites."""
    bad = []
    for line in lines:
        ids = [int(i) for i in re.findall(r"F(\d+)", " ".join(CITATION.findall(line)))]
        cited = " ".join(facts[i - 1]["claim"] for i in ids if 0 < i <= len(facts))
        allowed = {d.lower() for d in DIRECTION.findall(cited)}
        said = {d.lower() for d in DIRECTION.findall(CITATION.sub("", line))}
        if said - allowed:
            bad.append(line)
    return bad


def wrong_drive_times(lines: list[str], facts: list[dict]) -> list[str]:
    """The minutes written after a destination must be that destination's own minutes.

    Only checks places written with their exact name and followed by "... min".
    """
    places: dict[str, dict] = {}
    for f in facts:
        value = f.get("value")
        if isinstance(value, dict):
            places.update(
                {k: v for k, v in value.items() if isinstance(v, dict) and "min_minutes" in v}
            )
    bad = []
    for line in lines:
        found = sorted((line.find(name), name) for name in places if name in line)
        for n, (start, name) in enumerate(found):
            end = found[n + 1][0] if n + 1 < len(found) else len(line)
            match = MINUTES.search(line[start + len(name) : end])
            if not match:
                continue
            own = {places[name]["min_minutes"], places[name]["max_minutes"]}
            if {int(x) for x in match.groups() if x} - own:
                bad.append(f"{name}: {match.group(0)}")
    return bad


def evaluate(output: dict[str, Any]) -> dict[str, Any]:
    facts, summary = output["facts"], output["summary"]
    lines = [ln.strip() for ln in summary.splitlines() if ln.strip()]
    statements = [ln for ln in lines if ln.startswith("- ")]
    unknowns = [ln for ln in lines if ln.startswith("?")]
    checks = check_summary(summary, facts)
    cited = {
        int(i)
        for ln in statements
        for i in re.findall(r"F(\d+)", " ".join(CITATION.findall(ln)))
        if 0 < int(i) <= len(facts)
    }
    dropped_mapped = [
        ln
        for ln in statements
        if "mapped" not in ln.lower()
        and any(
            "mapped within" in facts[int(i) - 1]["claim"]
            for i in re.findall(r"F(\d+)", " ".join(CITATION.findall(ln)))
            if 0 < int(i) <= len(facts)
        )
    ]
    words = len([w for w in CITATION.sub("", summary).split() if w not in ("-", "?")])
    asked = len(output["escalations"])
    result: dict[str, Any] = {
        **tool_scores(output.get("tools_chosen", [])),
        "citation_check": checks["passed"],
        "fact_coverage": round(len(cited) / len(facts), 2) if facts else 0.0,
        "unknown_coverage": round(min(len(unknowns), asked) / asked, 2) if asked else 1.0,
        "wrong_directions": len(wrong_directions(statements, facts)),
        "wrong_drive_times": len(wrong_drive_times(statements, facts)),
        "dropped_mapped": len(dropped_mapped),
        "words": words,
        "under_limit": words < MAX_WORDS,
    }
    result["passed"] = bool(
        result["tool_recall"] == 1.0
        and result["invalid_calls"] == 0
        and result["citation_check"]
        and result["fact_coverage"] == 1.0
        and result["unknown_coverage"] == 1.0
        and result["wrong_directions"] == 0
        and result["wrong_drive_times"] == 0
        and result["dropped_mapped"] == 0
        and result["under_limit"]
    )
    return result


def main(folder: Path = HERE) -> None:
    rows = []
    for path in sorted((folder / "runs").glob("*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        config = run["config"]
        if config["model"] == "none":
            continue
        rows.append(
            {
                "site": run["site_id"],
                "model": config["model"],
                "prompt": config["prompt_version"],
                **evaluate(run["output"]),
                "output_file": path.name,
            }
        )
    if not rows:
        print("No model runs found in runs/.")
        return
    with (folder / "evaluation.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    setups: dict[tuple[str, str], list[bool]] = {}
    for r in rows:
        setups.setdefault((r["model"], r["prompt"]), []).append(r["passed"])
    for (model, prompt), passed in sorted(setups.items()):
        print(f"{model} {prompt}: {sum(passed)}/{len(passed)} runs passed")


if __name__ == "__main__":
    # optional argument: the folder that holds runs/
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE)