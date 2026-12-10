"""Compare models on both parts of the segment step: the instalment step (run.py) and the
audience step (audience.py). Runs every model several times and writes one table.

Usage (from the gp-backend root folder):
    python -m experiments.segments.compare run --tag cmp1 --runs 3 \
        --housing-run experiments/segments/runs/<an instalment run of site_01>.json
    python -m experiments.segments.compare table --tag cmp1

`run` calls the two steps as commands, so every run is saved the usual way (runs/ and
audience_runs/) with the tag in its notes. `table` reads the runs with that tag and writes
experiments/segments/comparisons/<tag>.md. Every audience run gets the same housing signal
(--housing-run), so the audience models are compared on the same evidence.
"""

import argparse
import json
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
RUNS = HERE / "runs"
AUDIENCE_RUNS = HERE / "audience_runs"
OUT = HERE / "comparisons"

# The models compared. Names are OpenRouter ids as the experiments write them. "@low" limits
# how much a thinking model reasons (see experiments/shared/llm.py).
MODELS = [
    "openrouter/anthropic/claude-haiku-5.5",
    "openrouter/anthropic/claude-sonnet-5.5",
    "openrouter/anthropic/claude-opus-5.5",
    "openrouter/google/gemini-4-hydrogen@low",
    "openrouter/openai/gpt-oss-120b",
]
REQUIRED = {"compounds", "listings", "escalations", "summary"}
FIELDS = ["price_total", "down_payment", "instalment_years", "instalment_amount"]
DETAILS = ["finishing", "amenities", "interest"]
TIMING = ["search_pass_1", "model_call_1", "search_pass_2", "model_call_2"]


# ---------------------------------------------------------------- running


def commands(part, model, args):
    python = [sys.executable, "-m"]
    if part == "segments":
        return python + [
            "experiments.segments.run",
            "--site", args.site,
            "--prompt", args.prompt,
            "--model", model,
            "--notes", args.tag,
        ], RUNS  # fmt: skip
    return python + [
        "experiments.segments.audience",
        "--site", args.audience_site,
        "--prompt", args.audience_prompt,
        "--model", model,
        "--housing-run", args.housing_run,
        "--notes", args.tag,
    ], AUDIENCE_RUNS  # fmt: skip


def run_batch(args):
    parts = ["segments", "audience"] if args.parts == "both" else [args.parts]
    models = args.models or MODELS
    OUT.mkdir(exist_ok=True)
    log_path = OUT / f"{args.tag}_log.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else []
    lock = threading.Lock()
    claimed = {e["file"] for e in log if e.get("file")}

    def one(job):
        part, model, number = job
        command, folder = commands(part, model, args)
        with lock:
            print(f"[{part}] {model} run {number}/{args.runs} started", flush=True)
        started = time.time()
        try:
            done = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=args.timeout,
                check=False,
            )
            code, error = done.returncode, done.stderr[-600:]
        except subprocess.TimeoutExpired:
            code, error = -1, "timed out"
        with lock:  # the run file is the newest unclaimed one of this model
            name = None
            for path in sorted(folder.glob("*.json"), key=lambda p: p.stat().st_mtime):
                if path.name in claimed or path.stat().st_mtime < started - 1:
                    continue
                try:
                    record = json.loads(path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    continue
                if (
                    record.get("model") or record.get("config", {}).get("model")
                ) == model:
                    name = path.name
                    claimed.add(name)
                    break
            log.append(
                {
                    "part": part,
                    "model": model,
                    "run": number,
                    "seconds": round(time.time() - started),
                    "returncode": code,
                    "file": name,
                    "error": error if code else "",
                }
            )
            log_path.write_text(json.dumps(log, indent=2), encoding="utf-8")
            status = "ok" if code == 0 else "FAILED"
            print(
                f"[{part}] {model} run {number}: {status} in {log[-1]['seconds']} s",
                flush=True,
            )

    jobs = [(p, m, n) for m in models for n in range(1, args.runs + 1) for p in parts]
    if args.dry_run:
        for part, model, number in jobs:
            print(f"[{part}] {model} run {number}")
            print("   ", " ".join(commands(part, model, args)[0]))
        return
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        list(pool.map(one, jobs))
    print(
        f"Log: {log_path}. Next: python -m experiments.segments.compare table --tag {args.tag}"
    )


# ---------------------------------------------------------------- reading


def count_statements(node):
    """How many statements an audience output holds (every list under a `statements` key)."""
    if isinstance(node, dict):
        own = len(node["statements"]) if isinstance(node.get("statements"), list) else 0
        return own + sum(
            count_statements(v) for k, v in node.items() if k != "statements"
        )
    if isinstance(node, list):
        return sum(count_statements(v) for v in node)
    return 0


def segments_metrics(record):
    out = record["output"]
    lean = out["class_lean"]
    coverage = out["field_coverage"]
    return {
        "complete": REQUIRED <= set(out.get("answer_keys", [])),
        "cost": out.get("cost_usd") or 0.0,
        "calls": out.get("model_calls"),
        "records": coverage.get("records", 0),
        **{f: coverage.get(f, 0) for f in FIELDS + DETAILS},
        "units": lean.get("units_used"),
        "rejected": lean.get("units_rejected_total_over_price", 0),
        "class": lean["class"]["id"] if lean.get("class") else None,
        "confidence": lean.get("confidence"),
        "escalations": len(out.get("escalations", [])),
        "compounds": len(out.get("compounds_searched", [])),
        **{k: out.get("timing_seconds", {}).get(k) for k in TIMING},
    }


def audience_metrics(record):
    out = record["output"]
    audience = out["audience"]
    return {
        "cost": out.get("cost_usd") or 0.0,
        "searches": out.get("searches_used"),
        "places": len(out.get("well_known_places", [])),
        "statements": count_statements(
            {"p": out.get("well_known_places"), "a": audience}
        ),
        "dropped": len(out.get("statements_dropped", [])),
        "supported": bool(out.get("audience_supported")),
        "fit": audience.get("housing_fit", {}).get("agreement"),
        "gender": audience.get("gender", {}).get("lean"),
        "escalations": len(out.get("escalations", [])),
        "has_summary": bool(out.get("summary")),
    }


def load_runs(folder, tag, part):
    """{model: [(file name, metrics, record)]} for the runs of this folder with this tag."""
    found = {}
    for path in sorted(folder.glob("*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        notes = record.get("notes") or record.get("config", {}).get("notes")
        if notes != tag:
            continue
        model = record.get("model") or record.get("config", {}).get("model")
        try:
            metrics = (segments_metrics if part == "segments" else audience_metrics)(
                record
            )
        except KeyError:
            continue
        found.setdefault(model, []).append((path.name, metrics, record))
    return found


# ---------------------------------------------------------------- tables


def mean(values, digits=1):
    values = [v for v in values if v is not None]
    return round(statistics.mean(values), digits) if values else "-"


def each(values):
    """Per-run values in one cell: 4,4,3."""
    return ",".join("-" if v is None else str(v) for v in values)


def table(header, rows):
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join(["---"] * len(header)) + "|",
    ]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def seconds_by(log, part):
    out = {}
    for entry in log:
        if entry["part"] == part and entry["returncode"] == 0:
            out.setdefault(entry["model"], []).append(entry["seconds"])
    return out


def failures_by(log, part):
    out = {}
    for entry in log:
        if entry["part"] == part and entry["returncode"] != 0:
            out[entry["model"]] = out.get(entry["model"], 0) + 1
    return out


def build_tables(args):
    log_path = OUT / f"{args.tag}_log.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else []
    seg = load_runs(args.seg_dir, args.tag, "segments")
    aud = load_runs(args.aud_dir, args.tag, "audience")
    text = [f"# Model comparison: {args.tag}\n"]

    text.append("## Instalment step (run.py)\n")
    rows, class_rows = [], []
    secs, failed = seconds_by(log, "segments"), failures_by(log, "segments")
    for model in sorted(seg):
        runs = [m for _, m, _ in seg[model]]
        ok = f"{len(runs)}" + (
            f" (+{failed[model]} failed)" if failed.get(model) else ""
        )
        rows.append(
            [
                model,
                ok,
                f"{sum(r['complete'] for r in runs)}/{len(runs)}",
                mean([r["cost"] for r in runs], 3),
                mean([r["calls"] for r in runs]),
                mean([r["records"] for r in runs]),
                *[mean([r[f] for r in runs]) for f in FIELDS + DETAILS],
                mean(secs.get(model, [])),
            ]
        )
        class_rows.append(
            [
                model,
                mean([r["units"] for r in runs]),
                mean([r["rejected"] for r in runs]),
                each([r["class"] for r in runs]),
                each([(r["confidence"] or "-")[:3] for r in runs]),
                mean([r["escalations"] for r in runs]),
                mean([r["compounds"] for r in runs]),
            ]
        )
    header = ["model", "runs", "complete answers", "cost $", "model calls", "records"]
    header += ["price total", "down payment", "years", "instalment", "finishing"]
    header += ["amenities", "interest", "seconds"]
    text.append(
        "Averages per run. The columns from `records` to `interest` count records "
        "that have the field.\n"
    )
    text.append(table(header, rows))
    text.append("\n### Class result, one value per run\n")
    text.append(table(
        ["model", "units used", "units rejected", "class", "confidence",
         "escalations", "compounds searched"],
        class_rows,
    ))  # fmt: skip

    text.append("\n### Where the time goes, average seconds per run\n")
    text.append(table(
        ["model", "search pass 1", "model call 1", "search pass 2", "model call 2"],
        [[m] + [mean([r[k] for _, r, _ in seg[m]]) for k in TIMING] for m in sorted(seg)],
    ))  # fmt: skip

    text.append("\n## Audience step (audience.py)\n")
    rows = []
    secs, failed = seconds_by(log, "audience"), failures_by(log, "audience")
    for model in sorted(aud):
        runs = [m for _, m, _ in aud[model]]
        ok = f"{len(runs)}" + (
            f" (+{failed[model]} failed)" if failed.get(model) else ""
        )
        rows.append(
            [
                model,
                ok,
                mean([r["cost"] for r in runs], 3),
                mean([r["searches"] for r in runs]),
                mean([r["places"] for r in runs]),
                mean([r["statements"] for r in runs]),
                mean([r["dropped"] for r in runs]),
                f"{sum(r['supported'] for r in runs)}/{len(runs)}",
                each([r["fit"] for r in runs]),
                each([r["gender"] for r in runs]),
                mean([r["escalations"] for r in runs]),
                f"{sum(r['has_summary'] for r in runs)}/{len(runs)}",
                mean(secs.get(model, [])),
            ]
        )
    text.append(table(
        ["model", "runs", "cost $", "searches", "well-known places", "statements kept",
         "dropped", "audience backed", "housing fit", "gender", "escalations", "summary",
         "seconds"],
        rows,
    ))  # fmt: skip

    text.append("\n### What each audience run concluded\n")
    for model in sorted(aud):
        for name, _, record in aud[model]:
            summary = (
                record["output"].get("audience", {}).get("summary") or ""
            ).strip()
            text.append(f"- **{model}**, `{name}`: {summary[:400] or '(no summary)'}")
    text.append(
        "\nFailed runs and their errors are in the log file next to this table."
    )
    return "\n".join(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run every model several times")
    run.add_argument(
        "--tag", required=True, help="label saved in the notes of every run"
    )
    run.add_argument("--runs", type=int, default=3)
    run.add_argument("--models", nargs="*", help="default: the list in this file")
    run.add_argument(
        "--parts", choices=["both", "segments", "audience"], default="both"
    )
    run.add_argument("--site", default="site_01")
    run.add_argument("--prompt", default="v15")
    run.add_argument("--audience-site", default="site_01v2")
    run.add_argument("--audience-prompt", default="audience_v4")
    run.add_argument("--housing-run", help="instalment run used by every audience run")
    run.add_argument("--timeout", type=int, default=1800, help="seconds for one run")
    run.add_argument("--parallel", type=int, default=1, help="runs at the same time")
    run.add_argument("--dry-run", action="store_true", help="print the commands only")

    tab = sub.add_parser("table", help="write the comparison table")
    tab.add_argument("--tag", required=True)
    tab.add_argument("--seg-dir", type=Path, default=RUNS)
    tab.add_argument("--aud-dir", type=Path, default=AUDIENCE_RUNS)

    arguments = parser.parse_args()
    if arguments.command == "run":
        if arguments.parts != "segments" and not arguments.housing_run:
            parser.error("--housing-run is needed for the audience runs")
        run_batch(arguments)
    else:
        result = build_tables(arguments)
        OUT.mkdir(exist_ok=True)
        path = OUT / f"{arguments.tag}.md"
        path.write_text(result, encoding="utf-8")
        print(result)
        print(f"\nSaved {path}")
