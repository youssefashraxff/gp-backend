"""Export a blind ~20-fact review pack for the domain expert and score agreement vs the judge.

The LLM judge (judge.py) writes per-fact verdicts to judge_verdicts.jsonl. Before trusting
its support_rate in the spec 6.2 PR, a domain expert marks ~20 facts blind (without seeing
the judge's verdict), then `score` measures exact and binary agreement.

    # 1. Export a blind 20-fact review pack (CSV + readable Markdown + separate key JSON)
    python -m experiments.market_research.spot_check export --name round4_check --n 20

    # 2. After the expert fills the `expert_verdict` column (supported | partial | unsupported):
    python -m experiments.market_research.spot_check score \
        --csv experiments/market_research/spot_checks/round4_check_blind.csv \
        --key experiments/market_research/spot_checks/round4_check_key.json
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from experiments.market_research.judge import VERDICTS_FILE

HERE = Path(__file__).resolve().parent
SPOT_CHECKS_DIR = HERE / "spot_checks"
LABELS = ("supported", "partial", "unsupported")
_ALIASES = {
    "supported": "supported",
    "support": "supported",
    "s": "supported",
    "yes": "supported",
    "right": "supported",
    "true": "supported",
    "1": "supported",
    "partial": "partial",
    "p": "partial",
    "partly": "partial",
    "unsupported": "unsupported",
    "u": "unsupported",
    "no": "unsupported",
    "wrong": "unsupported",
    "false": "unsupported",
    "0": "unsupported",
}


def load_verdicts(
    verdicts_file: Path = VERDICTS_FILE,
    judge_model: str = "",
    variant_filter: str = "",
    site_id: str = "",
) -> list[dict[str, Any]]:
    """Read judge_verdicts.jsonl, keeping the latest verdict per (output_file, fact_id, judge)."""
    if not verdicts_file.exists():
        return []
    dedup: dict[tuple[str, str, str], dict[str, Any]] = {}
    with verdicts_file.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if judge_model and item.get("judge_model") != judge_model:
                continue
            if variant_filter and variant_filter not in (item.get("variant") or ""):
                continue
            if site_id and item.get("site_id") != site_id:
                continue
            key = (
                str(item.get("output_file") or ""),
                str(item.get("fact_id") or ""),
                str(item.get("judge_model") or ""),
            )
            dedup[key] = item
    return list(dedup.values())


def stratified_sample(
    items: list[dict[str, Any]], n: int = 20, seed: int = 42
) -> list[dict[str, Any]]:
    """Sample up to `n` verdicts, ensuring partial/unsupported cases are included when present."""
    if len(items) <= n:
        out = list(items)
        random.Random(seed).shuffle(out)
        return out

    rng = random.Random(seed)
    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        label = item.get("judge_verdict") or ""
        by_label[label].append(item)
    for bucket in by_label.values():
        rng.shuffle(bucket)

    chosen: list[dict[str, Any]] = []
    # Guarantee minority classes (unsupported / partial) get representation so we test both
    # judge leniency and judge strictness.
    for minority in ("unsupported", "partial"):
        bucket = by_label.get(minority) or []
        take = min(len(bucket), max(1, n // 4)) if bucket else 0
        chosen.extend(bucket[:take])
        by_label[minority] = bucket[take:]

    leftovers = [x for label in LABELS for x in by_label.get(label, [])]
    rng.shuffle(leftovers)
    chosen.extend(leftovers[: max(0, n - len(chosen))])
    rng.shuffle(chosen)
    return chosen[:n]


def _format_sources(sources: list[dict[str, Any]]) -> tuple[str, str]:
    blocks: list[str] = []
    urls: list[str] = []
    for s in sources:
        sid = s.get("id") or ""
        date = s.get("date") or "undated"
        title = s.get("title") or ""
        snippet = s.get("snippet") or ""
        blocks.append(f"[{sid}] ({date}) {title} — {snippet}".strip())
        if s.get("url"):
            urls.append(str(s["url"]))
    return " || ".join(blocks), " | ".join(urls)


def export_spot_check(
    verdicts_file: Path = VERDICTS_FILE,
    out_dir: Path = SPOT_CHECKS_DIR,
    name: str = "spot_check",
    sample_size: int = 20,
    judge_model: str = "",
    variant_filter: str = "",
    site_id: str = "",
    seed: int = 42,
) -> tuple[Path, Path, Path]:
    """Write `<name>_blind.csv`, `<name>_blind.md`, and `<name>_key.json`."""
    items = load_verdicts(verdicts_file, judge_model, variant_filter, site_id)
    if not items:
        raise SystemExit(
            f"No verdicts found in {verdicts_file}. Run judge.py or run_all --steps 4 first."
        )
    sample = stratified_sample(items, sample_size, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{name}_blind.csv"
    md_path = out_dir / f"{name}_blind.md"
    key_path = out_dir / f"{name}_key.json"

    fields = [
        "sample_id",
        "site_id",
        "group",
        "claim",
        "value",
        "unit",
        "sources_summary",
        "source_urls",
        "expert_verdict",
        "expert_notes",
    ]
    key_rows: dict[str, dict[str, Any]] = {}
    md_lines = [
        f"# Judge Spot-Check Pack: `{name}` ({len(sample)} facts)",
        "",
        "Mark each fact in the CSV `expert_verdict` column as `supported`, `partial`, or "
        "`unsupported` based **only** on the cited title/snippet/date shown below.",
        "",
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for idx, item in enumerate(sample, start=1):
            sid = f"SC{idx:02d}"
            sources_summary, source_urls = _format_sources(item.get("sources") or [])
            w.writerow(
                {
                    "sample_id": sid,
                    "site_id": item.get("site_id") or "",
                    "group": item.get("group") or "",
                    "claim": item.get("claim") or "",
                    "value": item.get("value") or "",
                    "unit": item.get("unit") or "",
                    "sources_summary": sources_summary,
                    "source_urls": source_urls,
                    "expert_verdict": "",
                    "expert_notes": "",
                }
            )
            key_rows[sid] = {
                "output_file": item.get("output_file") or "",
                "variant": item.get("variant") or "",
                "site_id": item.get("site_id") or "",
                "fact_id": item.get("fact_id") or "",
                "claim": item.get("claim") or "",
                "judge_model": item.get("judge_model") or "",
                "judge_verdict": item.get("judge_verdict") or "",
                "judge_why": item.get("judge_why") or "",
            }
            md_lines.extend(
                [
                    f"## {sid} — `{item.get('site_id')}` · `{item.get('group')}`",
                    f"- **Claim:** {item.get('claim')}",
                    f"- **Value:** `{item.get('value')}` {item.get('unit') or ''}".strip(),
                    f"- **Cited sources:** {sources_summary or '(none)'}",
                    "- **Expert verdict:** `[ ] supported  [ ] partial  [ ] unsupported`",
                    "",
                ]
            )

    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    key_path.write_text(json.dumps(key_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return csv_path, md_path, key_path


def _normalize_label(raw: str) -> str:
    cleaned = (raw or "").strip().lower()
    if not cleaned:
        return ""
    if cleaned not in _ALIASES:
        raise ValueError(
            f"Unrecognized expert_verdict '{raw}'. "
            "Expected supported, partial, or unsupported."
        )
    return _ALIASES[cleaned]


def score_spot_check(blind_csv: Path, key_json: Path) -> dict[str, Any]:
    """Compare the expert's filled blind CSV against the judge key JSON."""
    key = json.loads(key_json.read_text(encoding="utf-8"))
    confusion: dict[str, dict[str, int]] = {
        j: {e: 0 for e in LABELS} for j in LABELS
    }
    reviewed = exact_matches = binary_matches = lenient = strict = 0
    disagreements: list[dict[str, str]] = []

    with blind_csv.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sid = (row.get("sample_id") or "").strip()
            expert = _normalize_label(row.get("expert_verdict") or "")
            if not sid or not expert or sid not in key:
                continue
            judge = key[sid]["judge_verdict"]
            if judge not in LABELS:
                continue
            reviewed += 1
            confusion[judge][expert] += 1
            if judge == expert:
                exact_matches += 1
            else:
                disagreements.append(
                    {
                        "sample_id": sid,
                        "claim": key[sid].get("claim") or row.get("claim") or "",
                        "judge_verdict": judge,
                        "judge_why": key[sid].get("judge_why") or "",
                        "expert_verdict": expert,
                        "expert_notes": (row.get("expert_notes") or "").strip(),
                    }
                )
            judge_ok = judge == "supported"
            expert_ok = expert == "supported"
            if judge_ok == expert_ok:
                binary_matches += 1
            elif judge_ok and not expert_ok:
                lenient += 1
            else:
                strict += 1

    return {
        "reviewed": reviewed,
        "exact_matches": exact_matches,
        "exact_agreement": round(exact_matches / reviewed, 3) if reviewed else 0.0,
        "binary_matches": binary_matches,
        "binary_agreement": round(binary_matches / reviewed, 3) if reviewed else 0.0,
        "judge_too_lenient": lenient,
        "judge_too_strict": strict,
        "confusion": confusion,
        "disagreements": disagreements,
    }


def format_score_report(result: dict[str, Any]) -> str:
    lines = [
        "# Judge vs Expert Spot-Check Agreement",
        "",
        f"- **Reviewed facts:** {result['reviewed']}",
        f"- **Exact agreement (3-way):** {result['exact_matches']}/{result['reviewed']} "
        f"({result['exact_agreement'] * 100:.1f}%)",
        f"- **Binary agreement (supported vs not):** "
        f"{result['binary_matches']}/{result['reviewed']} "
        f"({result['binary_agreement'] * 100:.1f}%)",
        f"- **Judge too lenient** (judge=supported, expert!=supported): "
        f"{result['judge_too_lenient']}",
        f"- **Judge too strict** (judge!=supported, expert=supported): "
        f"{result['judge_too_strict']}",
        "",
        "## Confusion Matrix (rows = judge, cols = expert)",
        "",
        "| Judge \\\\ Expert | supported | partial | unsupported |",
        "| --- | --- | --- | --- |",
    ]
    for j in LABELS:
        c = result["confusion"][j]
        lines.append(f"| {j} | {c['supported']} | {c['partial']} | {c['unsupported']} |")
    if result["disagreements"]:
        lines.extend(["", "## Disagreements", ""])
        for d in result["disagreements"]:
            lines.append(
                f"- **{d['sample_id']}** (`judge={d['judge_verdict']}` vs "
                f"`expert={d['expert_verdict']}`): {d['claim']} "
                f"— judge why: _{d['judge_why']}_"
                + (f" · expert notes: _{d['expert_notes']}_" if d["expert_notes"] else "")
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="Export and score expert spot-checks of judge verdicts")
    sub = p.add_subparsers(dest="cmd", required=True)

    ex = sub.add_parser("export", help="Export a blind CSV + Markdown review sheet and key JSON")
    ex.add_argument("--name", default="spot_check")
    ex.add_argument("--n", type=int, default=20)
    ex.add_argument("--judge-model", default="")
    ex.add_argument("--filter", default="", help="substring filter on variant key")
    ex.add_argument("--site", default="")
    ex.add_argument("--seed", type=int, default=42)
    ex.add_argument("--verdicts-file", default=str(VERDICTS_FILE))
    ex.add_argument("--out-dir", default=str(SPOT_CHECKS_DIR))

    sc = sub.add_parser("score", help="Score a completed blind CSV against its key JSON")
    sc.add_argument("--csv", required=True)
    sc.add_argument("--key", required=True)
    sc.add_argument("--out", default="", help="optional path to write markdown agreement report")

    a = p.parse_args()
    if a.cmd == "export":
        csv_p, md_p, key_p = export_spot_check(
            verdicts_file=Path(a.verdicts_file),
            out_dir=Path(a.out_dir),
            name=a.name,
            sample_size=a.n,
            judge_model=a.judge_model,
            variant_filter=a.filter,
            site_id=a.site,
            seed=a.seed,
        )
        print(f"Blind CSV: {csv_p}")
        print(f"Blind MD:  {md_p}")
        print(f"Key JSON:  {key_p}")
    else:
        res = score_spot_check(Path(a.csv), Path(a.key))
        report = format_score_report(res)
        print(report)
        if a.out:
            Path(a.out).write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
