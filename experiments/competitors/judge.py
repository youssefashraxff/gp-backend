"""LLM judge for saved competitor runs. Run it after the agent, on your own machine.

    python -m experiments.competitors.judge --judge-model anthropic/claude-sonnet-5-5

Per run:
- Classification precision / recall / F1 / kappa (judge). The judge labels every business against
  every requested category WITHOUT seeing the agent's labels.
- pooled_recall: confirmed competitors found, out of all relevant ones found by ANY judged run
  of the same site.
- Summary faithfulness (code): no place dropped from, or added to, the summary text.
- Escalation precision / recall and unknown recall (code).
- Cost per valid competitor (code).
- General mode (no business types): support rate of the LLM analysis claims (judge).

Labels are saved in judge_labels/<site>__<judge>.json so every model is measured against the same set.
Check them by hand; an edited label is reused. To add a competitor you see on Google Maps that
no run found, add an entry with a made-up id (e.g. "manual_1"): it then counts in pooled_recall.
Without that, these are agreement-with-judge scores, not scores against ground truth.
Use ONE judge model for all runs, from a different family than the agent models.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from functools import partial
from pathlib import Path
from typing import Any

from experiments.competitors.summary import _distance_value, _format_distance, _search_matches_category
from experiments.shared.llm import LLM, chat, parse_json

HERE = Path(__file__).resolve().parent
STATUSES = ("relevant", "not_relevant", "uncertain")
CLAIM_LABELS = ("supported", "contradicted", "assumption")
INFO_FIELDS = ("name", "primary_type", "types", "address", "price_level", "opening_hours", "business_status")
BATCH = 10

LABEL_PROMPT = """You label businesses as competitors for planned project categories.
For EVERY business and EVERY category give one status, using only the supplied data:
"relevant" (the data supports that it provides the same or a substantially equivalent service),
"not_relevant" (the data indicates it does not),
"uncertain" (not enough information).
Google Places types are clues, not proof: a cafe is not automatically a drive-thru coffee, and a
sports club or tennis court is not automatically a padel court.
Return only JSON: {"results": [{"place_id": "...", "labels": {"<category>": "relevant"}}]}"""

CLAIMS_PROMPT = """You check a commercial analysis against the business data it was written from.
Split the analysis into small claims (one piece of information each). Label each claim using ONLY
the data: "supported" (the data says it, including every number and name),
"contradicted" (the data says something different),
"assumption" (the data does not say it: demand, causes, judgements, extra detail).
Return only JSON: {"claims": [{"claim": "...", "label": "...", "why": "..."}]}"""


def _ratio(a: float, b: float) -> float | str:
    return round(a / b, 3) if b else ""


def _f1(p: float | str, r: float | str) -> float | str:
    if isinstance(p, str) or isinstance(r, str):  # "" means the score could not be computed
        return ""
    return round(2 * p * r / (p + r), 3) if p + r else 0.0


def _ask(llm: LLM, model: str, system: str, payload: dict) -> tuple[dict[str, Any], float]:
    reply = llm(model, system, json.dumps(payload, ensure_ascii=False, default=str))
    return parse_json(reply.text), reply.cost_usd or 0.0


def categories_of(output: dict) -> list[str]:
    return [s["business_type"] for s in output["results"]["summaries"] if s.get("business_type")]


def agent_labels(output: dict) -> dict[tuple[str, str], str]:
    return {
        (b["place_id"], c["business_type"]): c["status"]
        for b in output["results"]["classified_businesses"]
        for c in b.get("classifications", [])
    }


# ---------------------------------------------------------------- judge labels

def label_businesses(
    output: dict, path: Path, model: str, llm: LLM
) -> tuple[dict, float]:
    """Add the judge's labels for businesses not labelled yet. Saved after every batch."""
    store = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    categories = categories_of(output)
    todo = [
        b for b in output["results"]["businesses"]
        if b.get("place_id") and set(categories) - set(store.get(b["place_id"], {}).get("labels", {}))
    ] if categories else []
    cost = 0.0
    for start in range(0, len(todo), BATCH):
        batch = todo[start : start + BATCH]
        payload = {
            "categories": categories,
            "businesses": [{"place_id": b["place_id"], **{k: b.get(k) for k in INFO_FIELDS}} for b in batch],
        }
        reply, spent = _ask(llm, model, LABEL_PROMPT, payload)
        cost += spent
        got = {r["place_id"]: r["labels"] for r in reply["results"]}
        for b in batch:
            labels = got.get(b["place_id"], {})
            if any(labels.get(c) not in STATUSES for c in categories):
                raise ValueError(f"judge did not label {b['place_id']} for every category")
            entry = store.setdefault(b["place_id"], {"name": b.get("name"), "labels": {}})
            for c in categories:
                entry["labels"].setdefault(c, labels[c])  # never overwrite a hand edit
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(store, indent=2, ensure_ascii=False), encoding="utf-8")
    return store, cost


def classification_scores(output: dict, store: dict) -> tuple[dict, list[dict]]:
    categories = categories_of(output)
    said = agent_labels(output)
    ids = [b["place_id"] for b in output["results"]["businesses"] if b.get("place_id")]
    # A pair the agent never classified is not in its competitor list: count it as not_relevant.
    pairs = [(said.get((i, c), "not_relevant"), store[i]["labels"][c], i, c) for i in ids for c in categories]
    tp = sum(a == j == "relevant" for a, j, *_ in pairs)
    precision = _ratio(tp, sum(a == "relevant" for a, *_ in pairs))
    recall = _ratio(tp, sum(j == "relevant" for _, j, *_ in pairs))
    pool = sum(e["labels"].get(c) == "relevant" for e in store.values() for c in categories)

    # Cohen's kappa only on pairs the classifier really labelled.
    both = [(said[(i, c)], store[i]["labels"][c]) for i in ids for c in categories if (i, c) in said]
    kappa: float | str = ""
    if both:
        n = len(both)
        observed = sum(a == j for a, j in both) / n
        a_count, j_count = Counter(a for a, _ in both), Counter(j for _, j in both)
        expected = sum(a_count[s] * j_count[s] for s in STATUSES) / n**2
        kappa = round((observed - expected) / (1 - expected), 3) if expected < 1 else ""

    candidates = {
        (b.get("place_id"), c)
        for b in output["results"]["classified_businesses"] for c in b.get("candidate_categories", [])
    }
    wrong = [
        {"place_id": i, "name": store[i]["name"], "category": c, "agent": a, "judge": j,
         "never_candidate": (i, c) not in candidates}
        for a, j, i, c in pairs if a != j
    ]
    row = {
        "classified_pairs": len(both),
        "tp": tp,
        "precision": precision,
        "recall": recall,
        "f1": _f1(precision, recall),
        "pooled_recall": _ratio(tp, pool),
        "kappa": kappa,
        # relevant for the judge, but the Google-type mapping never sent it to the classifier
        "missed_by_mapping": sum(w["never_candidate"] and w["judge"] == "relevant" for w in wrong),
        # sent to the classifier but got no label back (failed batch)
        "failed_pairs": sum((i, c) in candidates and (i, c) not in said for i in ids for c in categories),
    }
    return row, wrong


# ---------------------------------------------------------------- code checks

def _place_line(b: dict) -> str:
    return f"{b.get('name') or 'Unknown business'} — {_format_distance(_distance_value(b))}"


def summary_faithfulness(output: dict) -> tuple[dict, dict]:
    """Does the summary text list exactly the places in the results? (name and distance)"""
    results, text = output["results"], output["summary"]
    expected: Counter = Counter()
    actual: Counter = Counter()
    categories = categories_of(output)
    if categories:
        for b in results["classified_businesses"]:
            for c in b.get("classifications", []):
                group = {"relevant": "Confirmed", "uncertain": "Possible"}.get(c["status"])
                if group and c["business_type"] in categories:
                    expected[(c["business_type"], group, _place_line(b))] += 1
        if not any(line.startswith(f"{c} (") for c in categories for line in text.splitlines()):
            # An older summary layout: the check can't read it, so give no score, not 0.
            empty = {"summary_completeness": "", "dropped_places": "", "extra_places": ""}
            return empty, {"summary_format": "not recognised"}
        category = group = None
        for line in text.splitlines():
            header = next((c for c in categories if line.startswith(f"{c} (")), None)
            if header:
                category, group = header, None
            elif line.startswith(("Confirmed (", "Possible (")):
                group = line.split(" ")[0]
            elif line.startswith("Limitations:"):
                group = None
            elif group and line.startswith("- ") and line != "- None":
                actual[(category, group, line[2:])] += 1
    else:
        expected = Counter(("general", "all", _place_line(b)) for b in results["businesses"])
        actual = Counter(
            ("general", "all", ln[4:].split(" — Rating:")[0])
            for ln in text.splitlines() if ln.startswith("  - ")
        )
    missing, extra = expected - actual, actual - expected
    row = {
        "summary_completeness": _ratio(sum((expected & actual).values()), sum(expected.values())),
        "dropped_places": sum(missing.values()),
        "extra_places": sum(extra.values()),
    }
    return row, {"dropped": list(missing.elements()), "extra": list(extra.elements())}


def escalation_scores(output: dict) -> tuple[dict, dict]:
    """The needed questions come from the run itself, following escalation.py's rules: no
    search radius, or nothing discovered (then that one question covers everything, as in
    build_escalations), else a category with no confirmed competitor, a failed Places search,
    businesses that could not be classified, or a general analysis that could not be written."""
    results = output["results"]
    needs: dict[str, str] = {}  # label -> word an escalation about it must contain
    if results.get("search_radius_m") is None:
        needs["no search radius"] = "density"
    elif not results["businesses"]:
        needs["no businesses discovered"] = "no_businesses"
    else:
        for s in results["summaries"]:
            if s.get("business_type") and not s.get("confirmed_count"):
                needs[f"no confirmed {s['business_type']}"] = s["business_type"]
        for s in results["searches"]:
            if s.get("status") == "error":
                needs[f"failed search {s['google_type']}"] = s["google_type"]
        if any(not b.get("classification_complete", True) for b in results["classified_businesses"]):
            needs["classification failed"] = "classification_failed"
        if any(
            s.get("commercial_analysis") is not None and not s["commercial_analysis"].get("observations")
            for s in results["summaries"]
        ):
            needs["general analysis failed"] = "general_analysis_failed"

    escalations = output["escalations"]
    # Only an entry with choices asks the human something; the rest are log lines.
    texts = [json.dumps(e, ensure_ascii=False).lower() for e in escalations if e.get("choices")]
    asked = [n for n, word in needs.items() if any(word.lower() in t for t in texts)]
    useful = sum(any(word.lower() in t for word in needs.values()) for t in texts)
    limited = {
        f"no confirmed {s['business_type']}"
        for s in results["summaries"] if s.get("business_type") and s.get("limitations")
    }
    surfaced = set(asked) | (limited & set(needs))
    precision, recall = _ratio(useful, len(texts)), _ratio(len(asked), len(needs))
    structured = sum(
        bool(e.get("question")) and 2 <= len(e.get("choices") or []) <= 4 for e in escalations
    )
    row = {
        "escalations": len(escalations),
        "questions": len(texts),  # the entries with choices: what precision is measured on
        "needed_questions": len(needs),
        "esc_precision": precision,
        "esc_recall": recall,
        "esc_f1": _f1(precision, recall),
        "unknown_recall": _ratio(len(surfaced), len(needs)),
        "structured_rate": _ratio(structured, len(escalations)),
    }
    return row, {"needed": list(needs), "not_surfaced": [n for n in needs if n not in surfaced]}


def search_coverage(output: dict) -> float | str:
    categories = categories_of(output)
    searched = [s for s in output["results"]["searches"] if s.get("status") != "error"]
    return _ratio(
        sum(any(_search_matches_category(s, c) for s in searched) for c in categories),
        len(categories),
    )


# ---------------------------------------------------------------- general mode

def analysis_scores(output: dict, cached: dict | None, model: str, llm: LLM) -> tuple[dict, dict, float]:
    empty = {"analysis_claims": "", "analysis_support": "", "contradicted": "", "wrong_type_counts": ""}
    item = next((s for s in output["results"]["summaries"] if s.get("commercial_analysis")), None)
    if not item:
        return empty, {}, 0.0
    analysis = item["commercial_analysis"]
    # The fallback text of a failed LLM call is not an analysis: do not score it.
    if str(analysis.get("overall_summary", "")).startswith("General commercial analysis could not be generated"):
        return {**empty, "analysis_claims": 0}, {"analysis_failed": analysis.get("limitations")}, 0.0
    groups = item["business_groups"]
    cost = 0.0
    claims = (cached or {}).get("claims")
    if claims is None:
        data = [
            {"google_type": g["google_type"], "count": g["count"],
             "places": [{k: p.get(k) for k in ("name", "distance", "rating", "review_count", "price_level")}
                        for p in g["places"]]}
            for g in groups
        ]
        written = {
            "overall_summary": analysis.get("overall_summary"),
            "observations": [o.get("observation") if isinstance(o, dict) else o
                             for o in analysis.get("observations", [])],
        }
        reply, cost = _ask(llm, model, CLAIMS_PROMPT, {"data": data, "analysis": written})
        claims = reply["claims"]
        if not claims or any(c["label"] not in CLAIM_LABELS for c in claims):
            raise ValueError("judge returned no claims or an unknown label")
    counts = {g["google_type"]: g["count"] for g in groups}
    labels = [c["label"] for c in claims]
    row = {
        "analysis_claims": len(labels),
        "analysis_support": _ratio(labels.count("supported"), len(labels)),
        "contradicted": labels.count("contradicted"),
        "wrong_type_counts": sum(
            counts.get(t.get("google_type")) != t.get("count")
            for t in analysis.get("notable_business_types", [])
        ),
    }
    return row, {"claims": claims}, cost


# ---------------------------------------------------------------- main

def main(folder: Path = HERE, llm: LLM = partial(chat, temperature=0.0)) -> None:
    p = argparse.ArgumentParser(description="Judge saved Competitors runs")
    p.add_argument("--judge-model", required=True)
    p.add_argument("--runs", default="*", help="glob over runs/ file names, without .json")
    p.add_argument("--folder", type=Path, default=folder, help="folder that holds runs/")
    a = p.parse_args()
    folder, model = a.folder, a.judge_model
    slug = model.replace("/", "-").replace(":", "-")  # ":free" is not a valid Windows file name
    details_dir = folder / "judge_details"
    details_dir.mkdir(exist_ok=True)

    # Pass 1: label every run first, so pooled_recall uses the same pool for all of them.
    judged = []
    for path in sorted((folder / "runs").glob(f"{a.runs}.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        if run["config"]["model"] == "none" or "results" not in run["output"]:
            continue
        labels_file = folder / "judge_labels" / f"{run['site_id']}__{slug}.json"
        try:
            _, cost = label_businesses(run["output"], labels_file, model, llm)
        except Exception as exc:  # one bad reply must not lose the other runs
            print(f"{path.name}: FAILED {exc}")
            continue
        judged.append((path, run, labels_file, cost))

    # Pass 2: score. judge.csv is rewritten, because the pool grows with new runs.
    rows = []
    for path, run, labels_file, cost in judged:
        output, config = run["output"], run["config"]
        details_file = details_dir / f"{path.stem}__{slug}.json"
        cached = json.loads(details_file.read_text(encoding="utf-8")) if details_file.exists() else None
        try:
            analysis, analysis_details, spent = analysis_scores(output, cached, model, llm)
            store = json.loads(labels_file.read_text(encoding="utf-8")) if labels_file.exists() else {}
            scores, wrong = classification_scores(output, store) if categories_of(output) else ({}, [])
            summary, summary_details = summary_faithfulness(output)
            escalation, escalation_details = escalation_scores(output)
        except Exception as exc:
            print(f"{path.name}: FAILED {exc}")
            continue
        usage = output.get("usage") or {}
        run_cost = output.get("cost_usd")
        valid = scores.get("tp", 0)
        # judge cost is kept from the first time this run was judged
        judge_cost = round((cached or {}).get("judge_cost_usd", 0.0) + cost + spent, 6)
        row = {
            "output_file": path.name,
            "site": run["site_id"],
            "model": config["model"],
            "prompt": config["prompt_version"],
            "judge_model": model,
            "businesses": len(output["results"]["businesses"]),
            "search_coverage": search_coverage(output),
            **{k: scores.get(k, "") for k in (
                "classified_pairs", "tp", "precision", "recall", "f1",
                "pooled_recall", "kappa", "missed_by_mapping", "failed_pairs")},
            **summary,
            **escalation,
            **analysis,
            "input_tokens": usage.get("input_tokens", ""),
            "output_tokens": usage.get("output_tokens", ""),
            "seconds": usage.get("seconds", ""),
            "cost_usd": "" if run_cost is None else run_cost,
            "cost_per_valid_competitor": round(run_cost / valid, 6) if run_cost and valid else "",
            "judge_cost_usd": judge_cost,
        }
        rows.append(row)
        details_file.write_text(
            json.dumps(
                {"disagreements": wrong, **summary_details, **escalation_details,
                 **analysis_details, "judge_cost_usd": judge_cost},
                indent=2, ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(f"{path.name}: precision={row['precision']} recall={row['recall']} "
              f"completeness={row['summary_completeness']} esc_recall={row['esc_recall']}")

    if rows:
        name = "judge.csv" if a.runs == "*" else "judge_subset.csv"
        with (folder / name).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()