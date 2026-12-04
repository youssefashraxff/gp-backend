"""Market research experiment (plan X2, spec section 6.2): one variant on one or all sites.

The search tool is already decided (Serper v5, see search.py). What this tests is what is
left of X2: the query-writing prompt and model, the call limit, and the synthesis prompt
and model. See README.md in this folder for the whole workflow.

    # whole pipeline on every test site
    python -m experiments.market_research.run --site all \
        --query-model openrouter/google/gemini-2.5-flash --query-prompt queries_v1 \
        --synthesis-model openrouter/anthropic/claude-sonnet-4.5 --synthesis-prompt synthesis_v1

    # stage A only (test query writing; no synthesis cost)
    python -m experiments.market_research.run --site all --stop-after search ...

    # stage B only, on the exact sources of an earlier run (fair synthesis comparison)
    python -m experiments.market_research.run --site site_01 \
        --evidence-from experiments/market_research/runs/<file>.json \
        --synthesis-model ... --synthesis-prompt synthesis_v1

Each run: the full output and trace in runs/, the shared row in results.csv, and every
metric (metrics.py) in metrics.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from experiments.market_research.metrics import METRIC_COLUMNS, compute
from experiments.market_research.pipeline import Variant, run_pipeline
from experiments.shared.llm import LLMReply, chat
from experiments.shared.runner import RunConfig, run_experiment, site_ids

AGENT = "market_research"
HERE = Path(__file__).resolve().parent
METRICS_FILE = HERE / "metrics.csv"
ID_COLUMNS = ["run_at", "site_id", "repeat", "variant", "output_file", "notes"]


def append_metrics(
    run_file: Path, repeat: int, notes: str, metrics_file: Path = METRICS_FILE
) -> dict[str, Any]:
    run = json.loads(run_file.read_text(encoding="utf-8"))
    row = {
        "run_at": run_file.name.split("__")[0],
        "site_id": run["site_id"],
        "repeat": repeat,
        "variant": run["output"]["variant"]["key"],
        "output_file": run_file.name,
        "notes": notes,
        **compute(run),
    }
    columns = ID_COLUMNS + METRIC_COLUMNS
    if metrics_file.exists() and metrics_file.stat().st_size:
        with metrics_file.open(encoding="utf-8") as f:
            header = next(csv.reader(f), [])
        if header != columns:  # the metrics changed: keep the old file, start a new one
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
            metrics_file.rename(metrics_file.with_name(f"metrics_old_{stamp}.csv"))
    new = not metrics_file.exists() or metrics_file.stat().st_size == 0
    with metrics_file.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        if new:
            w.writeheader()
        w.writerow(row)
    return row


def run_variant(v: Variant, site_id: str, repeat: int = 1, notes: str = "") -> dict[str, Any]:
    config = RunConfig(
        agent=AGENT,
        prompt_version=f"{v.query_prompt}+{v.synthesis_prompt}",
        model=f"{v.query_model} -> {v.synthesis_model}",
        tools=f"{v.search_strategy} (3 searches per question)",
        pattern=f"{v.pattern}, limit {v.call_limit}"
        + (", preprocessed" if v.preprocess else "")
        + (", frozen evidence" if v.evidence_from else ""),
        notes=notes,
    )
    def llm(model: str, system: str, user: str) -> LLMReply:
        if model != v.synthesis_model:
            return chat(model, system, user)
        return chat(
            model,
            system,
            user,
            max_tokens=v.max_tokens,
            reasoning_max_tokens=v.reasoning_max_tokens,
        )

    run_file = run_experiment(lambda site, _c: run_pipeline(site, v, llm), config, site_id)
    return append_metrics(run_file, repeat, notes)


def main() -> None:
    p = argparse.ArgumentParser(description="Run one Market research variant")
    p.add_argument("--site", required=True, help="site_01, ... or 'all'")
    p.add_argument("--query-model", default="")
    p.add_argument("--query-prompt", default="queries_v1")
    p.add_argument("--synthesis-model", default="")
    p.add_argument("--synthesis-prompt", default="synthesis_v1")
    p.add_argument("--pattern", choices=["plan", "loop", "tools"], default="plan")
    p.add_argument("--call-limit", type=int, default=6)
    p.add_argument("--search-mode", choices=["cache", "live", "replay"], default="cache")
    p.add_argument("--stop-after", choices=["search", "synthesis"], default="synthesis")
    p.add_argument("--evidence-from", default=None)
    p.add_argument("--checklist", default="checklist_v1")
    p.add_argument(
        "--no-parallel-tools",
        action="store_true",
        help="Send parallel_tool_calls=false (one tool call per turn at provider level)",
    )
    p.add_argument(
        "--max-calls-per-turn",
        type=int,
        default=None,
        help="Cap tool calls executed in a single turn (e.g. 1 for sequential, 3 for 2-wave)",
    )
    p.add_argument(
        "--strict-arabic",
        action="store_true",
        help="Reject web_search calls whose `ar` contains Latin letters before calling Serper",
    )
    p.add_argument(
        "--search-strategy",
        default="serper_v5",
        help="Serper settings file in tools/web_search/settings/ (e.g. serper_v5, serper_v6)",
    )
    p.add_argument(
        "--dedup-queries",
        action="store_true",
        help="Reject near-duplicate Wave-2 queries via cosine similarity (>= 0.88)",
    )
    p.add_argument(
        "--preprocess",
        action="store_true",
        help="Filter, rank, deduplicate, and budget-cap the evidence pack before Stage B",
    )
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--notes", default="")
    a = p.parse_args()

    v = Variant(
        a.query_model,
        a.query_prompt,
        a.synthesis_model,
        a.synthesis_prompt,
        a.pattern,
        a.call_limit,
        a.search_mode,
        a.stop_after,
        a.evidence_from,
        checklist=a.checklist,
        parallel_tool_calls=False if a.no_parallel_tools else None,
        max_calls_per_turn=a.max_calls_per_turn,
        strict_arabic=a.strict_arabic,
        search_strategy=a.search_strategy,
        preprocess=a.preprocess,
        dedup_queries=a.dedup_queries,
    )
    for site_id in site_ids(a.site):
        for repeat in range(1, a.repeats + 1):
            row = run_variant(v, site_id, repeat, a.notes)
            print(
                f"{site_id} #{repeat}: gate_ok={row['gate_ok']} questions={row['questions']} "
                f"relevant_citable={row['sources_relevant_citable']} facts={row['facts']} "
                f"cost={row['cost_usd']} → {row['output_file']}"
            )


if __name__ == "__main__":
    main()
