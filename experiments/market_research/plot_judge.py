"""Charts of the market research judge's scores, for slides. Run it after judge.py:

    python -m experiments.market_research.plot_judge

Reads judge.csv and saves PNG files in figures/, ONE SET PER JUDGE MODEL (scores from different
judges are not comparable, so they are never drawn together):
    <judge>__1_overview.png        every variant x support rate, runs with facts, expected recall
    <judge>__2_verdicts.png        share of facts supported / partial / unsupported per variant
    <judge>__3_support_per_run.png support rate of every run, per variant and site
    <judge>__4_expected_recall.png expected facts found / expected, only once they are filled in

Expected recall needs the expert's expected facts in the test site files (plan X0). Until then
judge.csv has expected = 0 and no recall: the overview shows "not measured" instead of hiding it.

A variant is one model + synthesis prompt (from the "variant" column). Runs with no facts
(facts_judged = 0) have no support rate: they are counted and written on the charts, not hidden.
Needs matplotlib (pip install matplotlib; experiments only).
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")  # files only, no window
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent

# Verdicts are ordered, so one blue from dark (supported) to light (unsupported) - checked
# as an ordinal scale. Sites use blue + orange (checked for colour-blind readers).
VERDICTS = {"supported": "#1757ac", "partial": "#338ced", "unsupported": "#84b9f3"}
SITE_COLORS = ["#257de0", "#f47230", "#00b894"]  # site 1, 2, 3 (fixed order)
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
INK, INK_2, GRID = "#191919", "#666666", "#e7e7e7"


def number(value: str | None) -> float | None:
    return float(value) if value not in ("", None) else None


def variant_name(variant: str) -> str:
    """'A[frozen] B[openrouter/google/gemini-4-hydrogen@low|synthesis_v2]'
    -> 'gemini-4-hydrogen@low · synthesis_v2'"""
    match = re.search(r"B\[([^|\]]+)\|([^\]]+)\]", variant)
    if not match:
        return variant
    model, prompt = match.groups()
    return f"{model.split('/')[-1]} · {prompt}"


def plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def short(model: str) -> str:
    return model.split("/")[-1]


def new_figure(width: float, rows: int, title: str, subtitle: str, header: float = 1.2):
    """A figure with the title, subtitle and legend space at the top (sizes in inches)."""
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


def legend(fig, handles: list, top_inches: float = 0.82) -> None:
    fig.legend(handles=handles, loc="upper left",
               bbox_to_anchor=(0.005, 1 - top_inches / fig.get_figheight()),
               ncol=len(handles), frameon=False, fontsize=9.5, labelcolor=INK_2,
               handletextpad=0.4, columnspacing=1.4)


def runs_with_facts(runs: list[dict]) -> float:
    return sum(1 for r in runs if int(r["facts_judged"] or 0) > 0) / len(runs)


def mean_of(runs: list[dict], column: str) -> float | None:
    values = [v for r in runs if (v := number(r[column])) is not None]
    return mean(values) if values else None


def overview(rows: list[dict], order: list[str], out: Path, note: str) -> None:
    """Like the site analysis overview: every variant x the 0-1 scores (higher is better).
    A hatched cell says why there is no number: no facts to judge, or recall not measured yet."""
    groups = defaultdict(list)
    for r in rows:
        groups[variant_name(r["variant"])].append(r)
    columns = ["Support rate", "Runs with facts", "Expected recall"]
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    fig, ax, top = new_figure(10.5, len(order), "Market research: judge scores per model",
                              f"Mean over runs, sorted by support rate. {note}", header=1.0)
    for i, name in enumerate(order):
        runs = groups[name]
        cells = [
            (mean_of(runs, "support_rate"), "no facts to judge"),
            (runs_with_facts(runs), ""),
            (mean_of(runs, "expected_recall"), "not measured yet"),
        ]
        for j, (value, missing) in enumerate(cells):
            if value is None:
                ax.add_patch(Rectangle((j - 0.48, i - 0.46), 0.96, 0.92, fill=False,
                                       edgecolor=GRID, hatch="///", linewidth=0))
                ax.text(j, i, missing, ha="center", va="center", fontsize=8.5, color=INK_2)
                continue
            ax.add_patch(Rectangle((j - 0.48, i - 0.46), 0.96, 0.92, facecolor=cmap(value),
                                   edgecolor="white", linewidth=2))
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=10,
                    color="white" if value >= 0.6 else INK)
        facts = sum(int(r["facts_judged"] or 0) for r in runs)
        ax.text(len(columns) - 0.4, i, f"{plural(len(runs), 'run')}\n{plural(facts, 'fact')}",
                va="center", fontsize=8.5, color=INK_2)
    ax.set_xlim(-0.5, len(columns) + 0.2)
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xticks(range(len(columns)), columns)
    ax.set_yticks(range(len(order)), order)
    ax.xaxis.tick_top()
    for spine in ax.spines.values():
        spine.set_visible(False)
    finish(fig, ax, top, out)


def verdict_shares(rows: list[dict], order: list[str], out: Path, note: str) -> None:
    """100% bars: of all facts judged for a variant, the share in each verdict."""
    groups = defaultdict(list)
    for r in rows:
        groups[variant_name(r["variant"])].append(r)
    fig, ax, top = new_figure(10, len(order), "Market research: are the facts supported by their sources?",
                              f"Share of all facts judged, per variant. {note}")
    for i, name in enumerate(order):
        runs = groups[name]
        totals = {v: sum(int(r[v] or 0) for r in runs) for v in VERDICTS}
        judged = sum(totals.values())
        empty = sum(1 for r in runs if int(r["facts_judged"] or 0) == 0)
        info = f"{plural(len(runs), 'run')}, {plural(judged, 'fact')}" + (
            f", {plural(empty, 'run')} with no facts" if empty else "")
        ax.text(1.01, i, info, va="center", fontsize=8.5, color=INK_2)
        if not judged:
            ax.text(0.01, i, "no facts to judge", va="center", fontsize=9, color=INK_2)
            continue
        left = 0.0
        for verdict, color in VERDICTS.items():
            share = totals[verdict] / judged
            if share == 0:
                continue
            ax.barh(i, share, left=left, height=0.55, color=color, edgecolor="white", linewidth=2)
            if share >= 0.07:  # a label only where it fits
                ax.text(left + share / 2, i, f"{share:.0%}", ha="center", va="center", fontsize=9,
                        color="white" if verdict != "unsupported" else INK)
            left += share
    ax.set_yticks(range(len(order)), order)
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    legend(fig, [Patch(color=c, label=v.capitalize()) for v, c in VERDICTS.items()])
    finish(fig, ax, top, out)


def support_per_run(rows: list[dict], order: list[str], sites: list[str], out: Path, note: str) -> None:
    """One dot per run (colour = site), a short black line at the variant's mean."""
    groups = defaultdict(list)
    for r in rows:
        groups[variant_name(r["variant"])].append(r)
    fig, ax, top = new_figure(10, len(order), "Support rate of every run",
                              f"Supported facts / facts judged. Runs with no facts are not drawn. {note}")
    all_rates = [v for r in rows if (v := number(r["support_rate"])) is not None]
    x_min = max(0.0, round(min(all_rates, default=0.5) - 0.1, 1))
    for i, name in enumerate(order):
        rates = []
        per_site = defaultdict(list)
        for r in groups[name]:
            if (rate := number(r["support_rate"])) is not None:
                per_site[r["site_id"]].append(rate)
                rates.append(rate)
        for s_index, site in enumerate(sites):
            values = per_site.get(site, [])
            offset = (s_index - (len(sites) - 1) / 2) * 0.18  # sites side by side in the row
            for k, rate in enumerate(values):
                ax.scatter(rate, i + offset + (k - (len(values) - 1) / 2) * 0.05, s=70,
                           color=SITE_COLORS[s_index % len(SITE_COLORS)], edgecolor="white",
                           linewidth=1.5, zorder=3)
        if rates:
            m = mean(rates)
            ax.plot([m, m], [i - 0.32, i + 0.32], color=INK, linewidth=2, zorder=2)
            ax.text(m, i - 0.38, f"mean {m:.2f}", ha="center", va="bottom", fontsize=8.5, color=INK_2)
        else:
            ax.text((x_min + 1.03) / 2, i, "no facts in any run", va="center", ha="center",
                    fontsize=9, color=INK_2)
    ax.set_yticks(range(len(order)), order)
    ax.set_ylim(len(order) - 0.5, -0.6)
    ax.set_xlim(x_min, 1.03)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Support rate (0-1, higher is better)", color=INK_2)
    handles = [Line2D([], [], marker="o", linestyle="", markersize=8,
                      color=SITE_COLORS[k % len(SITE_COLORS)], label=site)
               for k, site in enumerate(sites)]
    handles.append(Line2D([], [], color=INK, linewidth=2, label="Mean of the variant"))
    legend(fig, handles)
    finish(fig, ax, top, out)


def expected_recall(rows: list[dict], order: list[str], out: Path, note: str) -> bool:
    """Mean expected recall per variant. Returns False when no run has expected facts."""
    groups = defaultdict(list)
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # found, expected
    for r in rows:
        if (v := number(r["expected_recall"])) is not None:
            name = variant_name(r["variant"])
            groups[name].append(v)
            counts[name][0] += int(number(r["expected_found"]) or 0)
            counts[name][1] += int(number(r["expected"]) or 0)
    if not groups:
        return False
    fig, ax, top = new_figure(10, len(order), "Expected recall per variant",
                              f"Share of the expert's expected facts the output found (mean of runs). {note}",
                              header=1.1)
    for i, name in enumerate(order):
        if name not in groups:
            ax.text(0.01, i, "no expected facts", va="center", fontsize=9, color=INK_2)
            continue
        m = mean(groups[name])
        ax.barh(i, m, height=0.55, color=VERDICTS["supported"])
        found, expected = counts[name]
        ax.text(m + 0.01, i, f"{m:.2f}  ({found} / {expected} expected facts, "
                f"{plural(len(groups[name]), 'run')})", va="center", fontsize=9, color=INK_2)
    ax.set_yticks(range(len(order)), order)
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xlim(0, 1.4)  # room for the labels; the scale itself stops at 1
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    finish(fig, ax, top, out)
    return True


def main() -> None:
    p = argparse.ArgumentParser(description="Charts of the market research judge.csv for slides")
    p.add_argument("--folder", type=Path, default=HERE, help="folder that holds judge.csv")
    a = p.parse_args()

    with (a.folder / "judge.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit("judge.csv has no rows")
    out = a.folder / "figures"
    out.mkdir(exist_ok=True)

    by_judge = defaultdict(list)
    for r in rows:
        by_judge[r["judge_model"]].append(r)
    for judge, judged_rows in by_judge.items():
        groups = defaultdict(list)
        for r in judged_rows:
            groups[variant_name(r["variant"])].append(r)

        def score(name: str) -> float:  # best support rate first; variants with no facts last
            rates = [v for r in groups[name] if (v := number(r["support_rate"])) is not None]
            return -mean(rates) if rates else 1.0

        order = sorted(groups, key=score)
        sites = sorted({r["site_id"] for r in judged_rows})
        note = f"Sites: {', '.join(sites)}. Judge: {short(judge)}."
        prefix = short(judge).replace(".", "-")
        overview(judged_rows, order, out / f"{prefix}__1_overview.png", note)
        verdict_shares(judged_rows, order, out / f"{prefix}__2_verdicts.png", note)
        support_per_run(judged_rows, order, sites, out / f"{prefix}__3_support_per_run.png", note)
        recall = expected_recall(judged_rows, order, out / f"{prefix}__4_expected_recall.png", note)

        print(f"\nJudge {judge}: {len(judged_rows)} runs")
        for name in order:
            runs = groups[name]
            empty = sum(1 for r in runs if int(r["facts_judged"] or 0) == 0)
            rates = [v for r in runs if (v := number(r["support_rate"])) is not None]
            mean_text = f"{mean(rates):.2f}" if rates else "-"
            expected = sum(int(number(r["expected"]) or 0) for r in runs)
            found = sum(int(number(r["expected_found"]) or 0) for r in runs)
            print(f"  {name:48} runs {len(runs)}  no facts {empty}  mean support {mean_text}"
                  f"  expected found {found}/{expected}")
        if not recall:
            print("  Expected recall: no expected facts yet (plan X0): shown as 'not measured yet'"
                  " in the overview, no recall chart.")

    if len(by_judge) > 1:
        print("\nNote: more than one judge. Each judge has its own charts: don't compare scores across judges.")
    print(f"\nSaved charts in {out}")


if __name__ == "__main__":
    main()
