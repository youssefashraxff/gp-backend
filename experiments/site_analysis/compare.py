"""Compare all saved site analysis runs in one table. Reads files only.

python -m experiments.site_analysis.compare
"""

import json
from pathlib import Path
from typing import Any

RUNS = Path(__file__).resolve().parent / "runs"


def rows(runs_dir: Path = RUNS) -> list[dict[str, Any]]:
    """One row per (prompt, model, pattern), over all its saved model runs."""
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for path in sorted(runs_dir.glob("*.json")):
        saved = json.loads(path.read_text(encoding="utf-8"))
        config, output = saved["config"], saved["output"]
        if config["model"] == "none":
            continue
        group = (config["prompt_version"], config["model"], config["pattern"] or "workflow")
        groups.setdefault(group, []).append(output)
    table = []
    for (prompt, model, pattern), outputs in sorted(groups.items()):
        n = len(outputs)
        table.append(
            {
                "prompt": prompt,
                "model": model,
                "pattern": pattern,
                "runs": n,
                "passed": sum(o["checks"]["passed"] for o in outputs),
                "bad_numbers": sum(len(o["checks"]["unsupported_numbers"]) for o in outputs),
                "uncited": sum(len(o["checks"]["uncited_lines"]) for o in outputs),
                "avg_words": round(sum(o["checks"]["words"] for o in outputs) / n),
                "avg_cost_usd": round(sum(o["cost_usd"] for o in outputs) / n, 6),
                "avg_seconds": round(sum(o["model_seconds"] for o in outputs) / n, 1),
            }
        )
    return table


def main() -> None:
    table = rows()
    if not table:
        print("No model runs saved yet.")
        return
    widths = {k: max(len(k), *(len(str(r[k])) for r in table)) for k in table[0]}
    print("  ".join(k.ljust(w) for k, w in widths.items()))
    for r in table:
        print("  ".join(str(r[k]).ljust(w) for k, w in widths.items()))


if __name__ == "__main__":
    main()
