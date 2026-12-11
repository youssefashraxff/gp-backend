"""Charts of the judge's scores, for slides. Run it after judge.py:

    python -m experiments.site_analysis.plot_judge
    python -m experiments.site_analysis.plot_judge --judge-model openrouter/meta-llama/llama-3.3-70b-instruct

Reads judge.csv and saves PNG files in figures/:
    1_overview.png           every model x the 0-1 metrics (mean over prompts)
    2_f1_by_prompt.png       F1 for every model x prompt (hatched = not run)
    3_precision_recall.png   precision and recall per model (mean over prompts)
Coherence and fluency (1-5) are printed, not drawn: they use another scale, and almost all are 5.

Only one judge model is used (the one with the most rows, unless --judge-model is given):
scores from different judges are not comparable (judge.py: "Use ONE judge model for all runs").
Needs matplotlib (pip install matplotlib; experiments only).
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")  # files only, no window
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent

# One blue ramp for magnitude (light = low, dark = high); blue + orange for the two-measure
# chart (checked for colour-blind readers). Text stays grey or black, never a series colour.
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK_2, GRID = "#191919", "#666666", "#e7e7e7"

METRICS = {  # column in judge.csv -> label on the chart (all 0-1, higher is better)
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
    "num_ground": "NumGround",
    "unknown_recall": "Unknown recall",
}


def short(model: str) -> str:
    """openrouter/google/gemini-2.5-flash-lite -> gemini-2.5-flash-lite"""
    return model.split("/")[-1]


def number(value: str | None) -> float | None:
    return float(value) if value not in ("", None) else None


def load(path: Path, judge_model: str | None) -> tuple[list[dict], str]:
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"{path} has no rows")
    judge = judge_model or Counter(r["judge_model"] for r in rows).most_common(1)[0][0]
    kept = [r for r in rows if r["judge_model"] == judge]
    print(f"Judge: {judge} ({len(kept)} runs; {len(rows) - len(kept)} by other judges left out)")
    return kept, judge


def by_model(rows: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[short(r["model"])].append(r)
    return groups


def model_mean(runs: list[dict], column: str) -> float | None:
    values = [v for r in runs if (v := number(r[column])) is not None]
    return mean(values) if values else None


def new_figure(width: float, rows: int, title: str, subtitle: str, header: float = 0.9):
    """A figure with the title and subtitle at its top-left, above the plot (in inches, so the
    space is the same whatever the number of rows)."""
    height = 0.55 * rows + 1.2 + header
    fig, ax = plt.subplots(figsize=(width, height))
    fig.text(0.015, 1 - 0.18 / height, title, fontsize=14, color=INK, fontweight="bold", va="top")
    fig.text(0.015, 1 - 0.5 / height, subtitle, fontsize=9.5, color=INK_2, va="top")
    return fig, ax, 1 - header / height


def finish(fig, ax, top: float, out: Path) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=10, length=0)
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


def heatmap(ax, values: list[list[float | None]], rows: list[str], cols: list[str]) -> None:
    """Blue cells with the value written in each; a hatched cell means no run."""
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    for i, row in enumerate(values):
        for j, v in enumerate(row):
            if v is None:
                ax.add_patch(Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False,
                                       edgecolor=GRID, hatch="///", linewidth=0))
                ax.text(j, i, "not run", ha="center", va="center", fontsize=8.5, color=INK_2)
                continue
            ax.add_patch(Rectangle((j - 0.48, i - 0.48), 0.96, 0.96,
                                   facecolor=cmap(v), edgecolor="white", linewidth=2))
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=10,
                    color="white" if v >= 0.6 else INK)
    ax.set_xlim(-0.5, len(cols) - 0.5)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)
    ax.xaxis.tick_top()
    for spine in ax.spines.values():
        spine.set_visible(False)


def overview(rows: list[dict], out: Path, note: str) -> list[str]:
    groups = by_model(rows)
    order = sorted(groups, key=lambda m: -(model_mean(groups[m], "f1") or 0))
    values = [[model_mean(groups[m], c) for c in METRICS] for m in order]
    fig, ax, top = new_figure(9, len(order), "Site analysis: judge scores per model",
                              f"Mean over prompts, sorted by F1. {note}")
    heatmap(ax, values, order, list(METRICS.values()))
    finish(fig, ax, top, out)
    return order


def f1_by_prompt(rows: list[dict], order: list[str], out: Path, note: str) -> None:
    prompts = sorted({r["prompt"] for r in rows})
    cell = {(short(r["model"]), r["prompt"]): number(r["f1"]) for r in rows}
    values = [[cell.get((m, p)) for p in prompts] for m in order]
    fig, ax, top = new_figure(7.5, len(order), "F1 by model and prompt version",
                              f"One run per cell. {note}")
    heatmap(ax, values, order, prompts)
    finish(fig, ax, top, out)


def precision_recall(rows: list[dict], order: list[str], out: Path, note: str) -> None:
    """Per model: a blue precision dot just above an orange recall dot (so equal scores stay
    visible), joined by a grey line that shows the gap. Values are written next to the dots."""
    groups = by_model(rows)
    fig, ax, top = new_figure(9, len(order), "Precision and recall per model",
                              f"Mean over prompts, same order as the overview. {note}", header=1.5)
    lows = []
    for i, m in enumerate(order):
        p, r = model_mean(groups[m], "precision"), model_mean(groups[m], "recall")
        if p is None or r is None:
            continue
        lows.append(min(p, r))
        ax.plot([p, r], [i - 0.14, i + 0.14], color=GRID, linewidth=2, zorder=1)
        for value, y, color in ((p, i - 0.14, BLUE), (r, i + 0.14, ORANGE)):
            ax.scatter(value, y, s=80, color=color, edgecolor="white", linewidth=2, zorder=2)
            ax.text(value + 0.009, y, f"{value:.2f}", ha="left", va="center",
                    fontsize=8.5, color=INK_2)
    ax.set_yticks(range(len(order)), order)
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xlim(max(0.0, round(min(lows, default=0.5) - 0.06, 1)), 1.06)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Score (0-1, higher is better)", color=INK_2)
    handles = [
        Line2D([], [], marker="o", linestyle="", markersize=9, color=BLUE,
               label="Precision: share of the summary's claims that the facts support"),
        Line2D([], [], marker="o", linestyle="", markersize=9, color=ORANGE,
               label="Recall: share of the tool facts that the summary states"),
    ]
    height = fig.get_figheight()
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.005, 1 - 0.78 / height),
               frameon=False, fontsize=9.5, labelcolor=INK_2, handletextpad=0.3)
    finish(fig, ax, top, out)


def print_ratings(rows: list[dict]) -> None:
    print("\nCoherence and fluency (1-5, mean over prompts):")
    for m, runs in sorted(by_model(rows).items()):
        c, f = model_mean(runs, "coherence"), model_mean(runs, "fluency")
        print(f"  {m:32} coherence {c or 0:.1f}   fluency {f or 0:.1f}")


def main() -> None:
    p = argparse.ArgumentParser(description="Charts of judge.csv for slides")
    p.add_argument("--folder", type=Path, default=HERE, help="folder that holds judge.csv")
    p.add_argument("--judge-model", help="judge to show (default: the one with the most rows)")
    a = p.parse_args()

    rows, judge = load(a.folder / "judge.csv", a.judge_model)
    sites = sorted({r["site"] for r in rows})
    note = f"Sites: {', '.join(sites)}. Judge: {short(judge)}."
    out = a.folder / "figures"
    out.mkdir(exist_ok=True)

    order = overview(rows, out / "1_overview.png", note)
    f1_by_prompt(rows, order, out / "2_f1_by_prompt.png", note)
    precision_recall(rows, order, out / "3_precision_recall.png", note)
    print_ratings(rows)
    print(f"\nSaved 3 charts in {out}")


if __name__ == "__main__":
    main()
