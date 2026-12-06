"""Export a blind ~20-fact review pack for the domain expert and score agreement vs the judge.

python -m experiments.market_research.spot_check export --name round5_check --n 20
python -m experiments.market_research.spot_check score --csv <blind.csv> --key <key.json>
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
    "s": "supported",
    "yes": "supported",
    "partial": "partial",
    "p": "partial",
    "unsupported": "unsupported",
    "u": "unsupported",
    "no": "unsupported",
}
_CSV_FIELDS = (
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
)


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
    for line in verdicts_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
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
    """Sample up to `n` verdicts, guaranteeing minority (unsupported/partial) representation."""
    rng = random.Random(seed)
    if len(items) <= n:
        out = list(items)
        rng.shuffle(out)
        return out
    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        by_label[item.get("judge_verdict") or ""].append(item)
    for bucket in by_label.values():
        rng.shuffle(bucket)
    chosen: list[dict[str, Any]] = []
    for minority in ("unsupported", "partial"):
        bucket = by_label.get(minority, [])
        take = min(len(bucket), max(1, n // 4)) if bucket else 0
        chosen.extend(bucket[:take])
        by_label[minority] = bucket[take:]
    rest = [x for label in LABELS for x in by_label.get(label, [])]
    rng.shuffle(rest)
    chosen.extend(rest[: max(0, n - len(chosen))])
    rng.shuffle(chosen)
    return chosen[:n]


def _format_sources(sources: list[dict[str, Any]]) -> tuple[str, str]:
    blocks = [
        f"[{s.get('id') or ''}] ({s.get('date') or 'undated'}) "
        f"{s.get('title') or ''} — {s.get('snippet') or ''}".strip()
        for s in sources
    ]
    urls = [str(s["url"]) for s in sources if s.get("url")]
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
        raise SystemExit(f"No verdicts found in {verdicts_file}. Run judge.py first.")
    sample = stratified_sample(items, sample_size, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path, md_path, key_path = (
        out_dir / f"{name}_blind.csv",
        out_dir / f"{name}_blind.md",
        out_dir / f"{name}_key.json",
    )
    key_rows: dict[str, dict[str, Any]] = {}
    md_lines = [
        f"# Judge Spot-Check Pack: `{name}` ({len(sample)} facts)",
        "",
        "Mark `expert_verdict` in the CSV as `supported`, `partial`, or `unsupported`.",
        "",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=_CSV_FIELDS)
        w.writeheader()
        for idx, item in enumerate(sample, start=1):
            sid = f"SC{idx:02d}"
            summary, urls = _format_sources(item.get("sources") or [])
            w.writerow(
                {
                    "sample_id": sid,
                    "site_id": item.get("site_id") or "",
                    "group": item.get("group") or "",
                    "claim": item.get("claim") or "",
                    "value": item.get("value") or "",
                    "unit": item.get("unit") or "",
                    "sources_summary": summary,
                    "source_urls": urls,
                    "expert_verdict": "",
                    "expert_notes": "",
                }
            )
            key_rows[sid] = {
                k: item.get(k) or ""
                for k in (
                    "output_file",
                    "variant",
                    "site_id",
                    "fact_id",
                    "claim",
                    "judge_model",
                    "judge_verdict",
                    "judge_why",
                )
            }
            md_lines.append(
                f"## {sid} — `{item.get('site_id')}` · `{item.get('group')}`\n"
                f"- **Claim:** {item.get('claim')}\n"
                f"- **Value:** `{item.get('value')}` {item.get('unit') or ''}\n"
                f"- **Sources:** {summary or '(none)'}\n"
            )
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    key_path.write_text(json.dumps(key_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return csv_path, md_path, key_path


def score_spot_check(blind_csv: Path, key_json: Path) -> dict[str, Any]:
    """Compare the expert's filled blind CSV against the judge key JSON."""
    key = json.loads(key_json.read_text(encoding="utf-8"))
    confusion = {j: {e: 0 for e in LABELS} for j in LABELS}
    reviewed = exact = binary = lenient = strict = 0
    disagreements: list[dict[str, str]] = []
    with blind_csv.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sid = (row.get("sample_id") or "").strip()
            raw = (row.get("expert_verdict") or "").strip().lower()
            if not sid or not raw or sid not in key:
                continue
            if raw not in _ALIASES:
                raise ValueError(f"Unrecognized expert_verdict '{raw}'.")
            expert, judge = _ALIASES[raw], key[sid]["judge_verdict"]
            if judge not in LABELS:
                continue
            reviewed += 1
            confusion[judge][expert] += 1
            if judge == expert:
                exact += 1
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
            j_ok, e_ok = judge == "supported", expert == "supported"
            binary += j_ok == e_ok
            lenient += j_ok and not e_ok
            strict += (not j_ok) and e_ok
    if reviewed:
        p_o = exact / reviewed
        p_e = sum(
            (sum(confusion[lbl].values()) / reviewed)
            * (sum(confusion[j][lbl] for j in LABELS) / reviewed)
            for lbl in LABELS
        )
        kappa = (
            round((p_o - p_e) / (1.0 - p_e), 3)
            if (1.0 - p_e) > 1e-12
            else (1.0 if p_o == 1.0 else 0.0)
        )
    else:
        kappa = 0.0
    return {
        "reviewed": reviewed,
        "exact_matches": exact,
        "exact_agreement": round(exact / reviewed, 3) if reviewed else 0.0,
        "binary_matches": binary,
        "binary_agreement": round(binary / reviewed, 3) if reviewed else 0.0,
        "cohen_kappa": kappa,
        "judge_too_lenient": lenient,
        "judge_too_strict": strict,
        "confusion": confusion,
        "disagreements": disagreements,
    }


def format_score_report(result: dict[str, Any]) -> str:
    n = result["reviewed"]
    lines = [
        "# Judge vs Expert Spot-Check Agreement",
        f"- **Reviewed:** {n} | **Exact:** {result['exact_matches']}/{n} "
        f"({result['exact_agreement'] * 100:.1f}%) | **Binary:** {result['binary_matches']}/{n} "
        f"({result['binary_agreement'] * 100:.1f}%) | **Cohen's κ:** {result['cohen_kappa']:.3f}",
        f"- **Lenient:** {result['judge_too_lenient']} | **Strict:** {result['judge_too_strict']}",
        "",
        "## Confusion Matrix (rows = judge, cols = expert)",
        "| Judge \\\\ Expert | supported | partial | unsupported |",
        "| --- | --- | --- | --- |",
        *(
            f"| {j} | {c['supported']} | {c['partial']} | {c['unsupported']} |"
            for j in LABELS
            for c in [result["confusion"][j]]
        ),
    ]
    if result["disagreements"]:
        lines.append("\n## Disagreements")
        for d in result["disagreements"]:
            lines.append(
                f"- **{d['sample_id']}** (`{d['judge_verdict']}` vs `{d['expert_verdict']}`): "
                f"{d['claim']} — _{d['judge_why']}_"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="Export and score expert spot-checks of judge verdicts")
    sub = p.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("export")
    ex.add_argument("--name", default="spot_check")
    ex.add_argument("--n", type=int, default=20)
    ex.add_argument("--judge-model", default="")
    ex.add_argument("--filter", default="")
    ex.add_argument("--site", default="")
    ex.add_argument("--seed", type=int, default=42)
    ex.add_argument("--verdicts-file", default=str(VERDICTS_FILE))
    ex.add_argument("--out-dir", default=str(SPOT_CHECKS_DIR))
    sc = sub.add_parser("score")
    sc.add_argument("--csv", required=True)
    sc.add_argument("--key", required=True)
    sc.add_argument("--out", default="")
    a = p.parse_args()
    if a.cmd == "export":
        paths = export_spot_check(
            Path(a.verdicts_file),
            Path(a.out_dir),
            a.name,
            a.n,
            a.judge_model,
            a.filter,
            a.site,
            a.seed,
        )
        print("Exported:", ", ".join(str(x) for x in paths))
    else:
        report = format_score_report(score_spot_check(Path(a.csv), Path(a.key)))
        print(report)
        if a.out:
            Path(a.out).write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
