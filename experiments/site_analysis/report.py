"""Write one comparison table: comparison.csv and comparison.md, one row per setup.

Run:  python -m experiments.site_analysis.report
A setup is a site, model, prompt and pattern. The table shows its newest run and how many
times it ran. Automatic columns come from the run files. Hand scores come from scores.csv,
which this script only reads. Run files are not changed.
"""

import csv
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
TECHNIQUE = {"agent_zero": "zero-shot", "agent_one": "one-shot", "agent_few": "few-shot"}
SCORES = ["accuracy_4", "coverage_2", "clarity_2", "instructions_2"]
COLUMNS = [
    "site", "model", "prompt", "technique", "pattern", "runs", "elevation", "passed",
    "facts_cited", "uncited", "bad_ids", "bad_numbers", "bad_format", "dropped_mapped",
    "words", "under_150", "evidence_coverage", "questions", "seconds", "cost_usd",
    *SCORES, "total_10", "comment", "output_file",
]  # fmt: skip


def row(path: Path, scores: dict[str, str]) -> dict[str, object]:
    run = json.loads(path.read_text(encoding="utf-8"))
    config, output, checks = run["config"], run["output"], run["output"]["checks"]
    lines = [line.strip() for line in output["summary"].splitlines() if line.strip()]
    cited = set(re.findall(r"F\d+", output["summary"]))
    # Facts that describe only what is mapped: their IDs differ from site to site.
    mapped = {f"F{i}" for i, f in enumerate(output["facts"], 1) if "mapped within" in f["claim"]}
    dropped = sum(
        1
        for line in lines
        if line.startswith("-")
        and mapped & set(re.findall(r"F\d+", line))
        and "mapped" not in line.lower()
    )
    words = checks["words"] - sum(1 for line in lines if line[0] in "-?")
    total = sum(int(scores[s]) for s in SCORES) if all(scores.get(s) for s in SCORES) else ""
    return {
        "site": run["site_id"],
        "model": config["model"],
        "prompt": config["prompt_version"],
        "technique": TECHNIQUE.get(config["prompt_version"], ""),
        "pattern": config["pattern"],
        "elevation": "yes" if any("slope" in f["claim"] for f in output["facts"]) else "no",
        "passed": "yes" if checks["passed"] else "no",
        "facts_cited": f"{len(cited)} of {len(output['facts'])}",
        "uncited": len(checks["uncited_lines"]),
        "bad_ids": len(checks["unknown_fact_ids"]),
        "bad_numbers": len(checks["unsupported_numbers"]),
        "bad_format": len(checks["wrong_format_lines"]),
        "dropped_mapped": dropped,
        "words": words,
        "under_150": "yes" if words < 150 else "no",
        "evidence_coverage": run["score"]["evidence_coverage"],
        "questions": run["score"]["escalations"],
        "seconds": output["model_seconds"],
        "cost_usd": output["cost_usd"],
        **{s: scores.get(s, "") for s in SCORES},
        "total_10": total,
        "comment": scores.get("comment", ""),
        "output_file": path.name,
    }


def build(folder: Path = HERE) -> list[dict[str, object]]:
    scores: dict[str, dict[str, str]] = {}
    if (folder / "scores.csv").exists():
        with (folder / "scores.csv").open(newline="", encoding="utf-8") as f:
            scores = {r["output_file"]: r for r in csv.DictReader(f)}
    rows = [row(p, scores.get(p.name, {})) for p in sorted((folder / "runs").glob("*.json"))]
    rows = [r for r in rows if r["model"] != "none"]
    keys = ("site", "model", "prompt", "pattern")
    latest: dict[tuple[object, ...], dict[str, object]] = {}
    for r in rows:  # file names start with the time, so a newer run comes later
        setup = tuple(r[k] for k in keys)
        r["runs"] = int(str(latest[setup]["runs"])) + 1 if setup in latest else 1
        latest[setup] = r
    return sorted(latest.values(), key=lambda r: tuple(str(r[k]) for k in keys))


def write(rows: list[dict[str, object]], folder: Path = HERE) -> None:
    with (folder / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    shown = [c for c in COLUMNS if c != "output_file"]
    table = ["| " + " | ".join(shown) + " |", "|" + "---|" * len(shown)]
    table += ["| " + " | ".join(str(r[c]) for c in shown) + " |" for r in rows]
    text = "# Site analysis: one row per setup\n\n" + "\n".join(table) + "\n"
    (folder / "comparison.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    result = build()
    write(result)
    print(f"Wrote {len(result)} setups to comparison.csv and comparison.md in {HERE}")
