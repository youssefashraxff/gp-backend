"""Run every combination in a grid file, on every site, N times. Then see report.py.

    python -m experiments.market_research.grid grids/a1_query_models.json
    python -m experiments.market_research.grid grids/a1_query_models.json --dry-run

A grid file lists the values to try; every list is crossed with every other:

    {"name": "a1_query_models", "sites": "all", "repeats": 3, "notes": "...",
     "pattern": ["plan"], "call_limit": [6],
     "query_model": ["openrouter/...", "openrouter/..."], "query_prompt": ["queries_v1"],
     "synthesis_model": [""], "synthesis_prompt": ["synthesis_v1"],
     "stop_after": "search", "search_mode": "cache"}

Keep each grid to ONE question (e.g. "which query model?"): vary one list, fix the rest.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

from experiments.market_research.pipeline import Variant
from experiments.market_research.run import run_variant
from experiments.shared.runner import site_ids

HERE = Path(__file__).resolve().parent
AXES = [
    "pattern",
    "call_limit",
    "query_model",
    "query_prompt",
    "synthesis_model",
    "synthesis_prompt",
]


def variants(grid: dict) -> list[Variant]:
    lists: list[list] = [grid[a] if isinstance(grid.get(a), list) else [grid.get(a)] for a in AXES]
    defaults = {
        "pattern": "plan",
        "call_limit": 6,
        "query_prompt": "queries_v1",
        "synthesis_prompt": "synthesis_v1",
        "query_model": "",
        "synthesis_model": "",
    }
    out = []
    for combo in itertools.product(*lists):
        values = {
            a: (c if c is not None else defaults[a]) for a, c in zip(AXES, combo, strict=True)
        }
        out.append(
            Variant(
                **values,
                search_mode=grid.get("search_mode", "cache"),
                stop_after=grid.get("stop_after", "synthesis"),
                evidence_from=grid.get("evidence_from"),
            )
        )
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Run a grid of Market research variants")
    p.add_argument("grid", help="path to a grid JSON file")
    p.add_argument("--dry-run", action="store_true", help="list the runs without running")
    a = p.parse_args()
    path = Path(a.grid) if Path(a.grid).exists() else HERE / a.grid
    grid = json.loads(path.read_text(encoding="utf-8"))
    vs, sites, repeats = variants(grid), site_ids(grid.get("sites", "all")), grid.get("repeats", 3)
    print(
        f"{grid['name']}: {len(vs)} variants x {len(sites)} sites x {repeats} repeats "
        f"= {len(vs) * len(sites) * repeats} runs"
    )
    for v in vs:
        print("  ", v.key())
    if a.dry_run:
        return
    for v in vs:
        for site_id in sites:
            for r in range(1, repeats + 1):
                row = run_variant(v, site_id, r, f"{grid['name']}: {grid.get('notes', '')}")
                print(
                    f"{v.key()} {site_id} #{r}: gate_ok={row['gate_ok']} "
                    f"relevant_citable={row['sources_relevant_citable']} cost={row['cost_usd']}"
                )


if __name__ == "__main__":
    main()
