"""Charts of the competitors judge's scores, for slides. Run it after judge.py:

    python -m experiments.competitors.plot_judge
    python -m experiments.competitors.plot_judge --since 20261211      # only runs from that day on

Reads judge.csv and saves PNG files in figures/:
    1_overview.png           variant x classification, summary and escalation scores (sites with
                             business types)
    2_precision_recall.png   classification precision and recall per variant
    3_general_mode.png       sites without business types: analysis support, summary, escalations
    4_cost.png               mean cost of a run per variant
A variant is one model + classification prompt version. Charts with no data are skipped.

Only one judge model is used (the one with the most rows, unless --judge-model is given):
scores from different judges are not comparable (judge.py: "Use ONE judge model for all runs").
--since keeps runs whose file name starts at or after that timestamp (YYYYMMDD or longer), so
older runs made with an earlier pipeline can be left out.
Needs matplotlib (pip install matplotlib; experiments only).
"""

from __future__ import annotations

import argparse
import csv
import re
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

# column in judge.csv -> (label, text when there is no value). All 0-1, higher is better.
CLASSIFICATION = {
    "precision": ("Precision", "no score"),
    "recall": ("Recall", "no score"),
    "f1": ("F1", "no score"),
    "pooled_recall": ("Pooled recall", "no score"),
    "kappa": ("Kappa", "no score"),
    "summary_completeness": ("Summary complete", "can't read"),
    "esc_f1": ("Escalation F1", "nothing to ask"),
}
GENERAL = {
    "analysis_support": ("Analysis support", "no analysis"),
    "summary_completeness": ("Summary complete", "can't read"),
    "esc_f1": ("Escalation F1", "nothing to ask"),
}


def number(value: str | None) -> float | None:
    return float(value) if value not in ("", None) else None


def model_name(model: str) -> str:
    """openrouter/anthropic/claude-haiku-5-5 and .../claude-haiku-5.5 are the same model:
    both become claude-haiku-5.5."""
    return re.sub(r"(\d)-(\d)(?!\d)", r"\1.\2", model.split("/")[-1])


def variant(row: dict) -> str:
    return f"{model_name(row['model'])} · {row['prompt']}"


def plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def load(path: Path, judge_model: str | None, since: str | None) -> tuple[list[dict], str]:
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if since:
        rows = [r for r in rows if r["output_file"][: len(since)] >= since]
    if not rows:
        raise SystemExit("no runs to draw (check --since and judge.csv)")
    judge = judge_model or Counter(r["judge_model"] for r in rows).most_common(1)[0][0]
    kept = [r for r in rows if r["judge_model"] == judge]
    print(f"Judge: {judge} ({len(kept)} runs; {len(rows) - len(kept)} by other judges left out)")
    return kept, judge


def groups_of(rows: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[variant(r)].append(r)
    return groups


def mean_of(runs: list[dict], column: str) -> float | None:
    values = [v for r in runs if (v := number(r[column])) is not None]
    return mean(values) if values else None


def new_figure(width: float, rows: int, title: str, subtitle: str, header: float = 1.0):
    """A figure with the title and subtitle at its top-left (sizes in inches)."""
    height = 0.6 * rows + 1.2 + header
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
    print(f"  saved {out.name}")


def grid(rows: list[dict], columns: dict[str, tuple[str, str]], title: str, subtitle: str,
         out: Path, sort_by: str) -> list[str]:
    """Variant x score grid, best `sort_by` first. A hatched cell says why there is no number.
    Right of each row: how many runs, and how many found no business at all."""
    groups = groups_of(rows)
    order = sorted(groups, key=lambda v: -(mean_of(groups[v], sort_by) or -1))
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    fig, ax, top = new_figure(2.0 + 1.45 * len(columns) + 2.2, len(order), title, subtitle)
    for i, name in enumerate(order):
        runs = groups[name]
        for j, (column, (_, missing)) in enumerate(columns.items()):
            value = mean_of(runs, column)
            if value is None:
                ax.add_patch(Rectangle((j - 0.48, i - 0.46), 0.96, 0.92, fill=False,
                                       edgecolor=GRID, hatch="///", linewidth=0))
                ax.text(j, i, missing, ha="center", va="center", fontsize=8, color=INK_2)
                continue
            shade = max(0.0, min(1.0, value))  # kappa can be below 0: lightest colour
            ax.add_patch(Rectangle((j - 0.48, i - 0.46), 0.96, 0.92, facecolor=cmap(shade),
                                   edgecolor="white", linewidth=2))
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=10,
                    color="white" if shade >= 0.6 else INK)
        empty = sum(1 for r in runs if int(r["businesses"] or 0) == 0)
        note = plural(len(runs), "run") + (f"\n{empty} found nothing" if empty else "")
        ax.text(len(columns) - 0.4, i, note, va="center", fontsize=8.5, color=INK_2)
    ax.set_xlim(-0.5, len(columns) + 0.6)
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xticks(range(len(columns)), [label for label, _ in columns.values()])
    ax.set_yticks(range(len(order)), order)
    ax.xaxis.tick_top()
    for spine in ax.spines.values():
        spine.set_visible(False)
    finish(fig, ax, top, out)
    return order


def precision_recall(rows: list[dict], order: list[str], out: Path, note: str) -> None:
    """Per variant: blue precision dot just above an orange recall dot, joined by a grey line."""
    groups = groups_of(rows)
    drawn = [v for v in order
             if mean_of(groups[v], "precision") is not None and mean_of(groups[v], "recall") is not None]
    if not drawn:
        return
    fig, ax, top = new_figure(9.5, len(drawn), "Classification: precision and recall per variant",
                              f"Mean over runs, same order as the overview. {note}", header=1.5)
    lows = []
    for i, name in enumerate(drawn):
        p, r = mean_of(groups[name], "precision"), mean_of(groups[name], "recall")
        assert p is not None and r is not None
        lows.append(min(p, r))
        ax.plot([p, r], [i - 0.14, i + 0.14], color=GRID, linewidth=2, zorder=1)
        for value, y, color in ((p, i - 0.14, BLUE), (r, i + 0.14, ORANGE)):
            ax.scatter(value, y, s=80, color=color, edgecolor="white", linewidth=2, zorder=2)
            ax.text(value + 0.012, y, f"{value:.2f}", ha="left", va="center", fontsize=8.5, color=INK_2)
    ax.set_yticks(range(len(drawn)), drawn)
    ax.set_ylim(len(drawn) - 0.5, -0.5)
    ax.set_xlim(max(0.0, round(min(lows) - 0.1, 1)), 1.08)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Score (0-1, higher is better)", color=INK_2)
    handles = [
        Line2D([], [], marker="o", linestyle="", markersize=9, color=BLUE,
               label="Precision: of the competitors the agent named, share the judge agrees with"),
        Line2D([], [], marker="o", linestyle="", markersize=9, color=ORANGE,
               label="Recall: of the competitors the judge found, share the agent named"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.005, 1 - 0.78 / fig.get_figheight()),
               frameon=False, fontsize=9.5, labelcolor=INK_2, handletextpad=0.3)
    finish(fig, ax, top, out)


def cost(rows: list[dict], out: Path, note: str) -> None:
    """Mean cost of a run per variant (runs with no recorded cost are left out)."""
    groups = groups_of(rows)
    costs = {v: [c for r in runs if (c := number(r["cost_usd"])) is not None and c > 0]
             for v, runs in groups.items()}
    order = sorted((v for v in costs if costs[v]), key=lambda v: mean(costs[v]))
    if not order:
        return
    fig, ax, top = new_figure(9.5, len(order), "Cost of one run per variant",
                              f"Mean in US dollars, runs with a recorded cost only. {note}")
    top_value = max(mean(costs[v]) for v in order)
    for i, name in enumerate(order):
        m = mean(costs[name])
        ax.barh(i, m, height=0.55, color=BLUE_RAMP[5])
        ax.text(m + top_value * 0.015, i, f"${m:.3f}  ({plural(len(costs[name]), 'run')})",
                va="center", fontsize=9, color=INK_2)
    ax.set_yticks(range(len(order)), order)
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xlim(0, top_value * 1.45)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("US dollars per run (lower is cheaper)", color=INK_2)
    finish(fig, ax, top, out)


def main() -> None:
    p = argparse.ArgumentParser(description="Charts of the competitors judge.csv for slides")
    p.add_argument("--folder", type=Path, default=HERE, help="folder that holds judge.csv")
    p.add_argument("--judge-model", help="judge to show (default: the one with the most rows)")
    p.add_argument("--since", help="only runs whose file name starts at or after this, e.g. 20261211")
    a = p.parse_args()

    rows, judge = load(a.folder / "judge.csv", a.judge_model, a.since)
    out = a.folder / "figures"
    out.mkdir(exist_ok=True)
    when = f"Runs since {a.since}. " if a.since else ""

    # Sites with business types (classification) vs without (general mode): different scores.
    typed = [r for r in rows if r["f1"] != "" or r["classified_pairs"] != ""]
    general = [r for r in rows if r not in typed and r["analysis_claims"] != ""]

    if typed:
        sites = ", ".join(sorted({r["site"] for r in typed}))
        note = f"{when}Sites: {sites}. Judge: {model_name(judge)}."
        order = grid(typed, CLASSIFICATION, "Competitors: judge scores per variant",
                     f"Sites with business types. Mean over runs, sorted by F1. {note}",
                     out / "1_overview.png", sort_by="f1")
        precision_recall(typed, order, out / "2_precision_recall.png", note)
    if general:
        sites = ", ".join(sorted({r["site"] for r in general}))
        note = f"{when}Sites: {sites}. Judge: {model_name(judge)}."
        grid(general, GENERAL, "Competitors, general mode: judge scores per variant",
             f"Sites with no business types. Mean over runs, sorted by analysis support. {note}",
             out / "3_general_mode.png", sort_by="analysis_support")
    cost(rows, out / "4_cost.png", f"{when}All sites.")

    print("\nRuns per variant:")
    for name, runs in sorted(groups_of(rows).items()):
        print(f"  {name:34} {plural(len(runs), 'run'):8} sites {sorted({r['site'] for r in runs})}")


if __name__ == "__main__":
    main()
