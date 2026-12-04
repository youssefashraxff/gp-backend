"""The numbers every Market research run gets, computed in code from the saved run (free,
no LLM). The judge (judge.py) adds the ones that need reading: is a claim really supported
by its source, and were the expected facts found.

Gates: a run that fails any of them is out of the ranking, whatever its other scores.
"""

from __future__ import annotations

import re
from decimal import Decimal
from typing import Any

from experiments.market_research.search import GROUPS
from experiments.tools.web_search.relevance import load_relevance, normalize_text

RELEVANCE = load_relevance()
# Test site -> keyword set in tools/web_search/relevance.json ("place"). Add new sites here.
PLACE_KEYS = {"site_01": "new_obour", "site_02": "new_obour"}
_ARABIC = re.compile("[؀-ۿ]")
_LATIN = re.compile(r"[A-Za-z]")
_NUMBER = re.compile(r"\d[\d,.]*")
# Arabic-Indic digits and separators -> ASCII, so "٤٥٬٠٠٠" matches "45,000"
_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٬٫", "0123456789,.")


def is_arabic_query(text: str) -> bool:
    """True when `text` uses Arabic script with no Latin letters (catches mixed-script
    queries such as 'مدينة obour الجديدة'). Digits and punctuation are allowed."""
    return bool(_ARABIC.search(text or "")) and not bool(_LATIN.search(text or ""))

METRIC_COLUMNS = [
    # gates
    "gate_ok",
    "gate_errors",
    "gate_evidence",
    "gate_call_limit",
    "gate_citations",
    "gate_searched",
    # stage A: how the model used the search tool
    "questions",
    "serper_requests",
    "groups_covered",
    "duplicate_questions",
    "arabic_ok",
    "sources",
    "sources_citable",
    "sources_relevant_citable",
    "relevant_citable_per_question",
    "wasted_questions",
    "unresolved_redirects",
    # pattern "tools" only: how the model handled the tool itself
    "tool_calls",
    "invalid_tool_calls",
    "over_limit_calls",
    "parallel_turns",
    "agent_turns",
    "stop_reason",
    # preprocessor (when Variant.preprocess=True)
    "pre_sources_kept",
    "pre_dups_removed",
    "pre_signal_retention",
    "pre_token_reduction",
    # stage B: what it made of the sources
    "facts",
    "facts_citable_source",
    "facts_fresh_source",
    "number_grounded",
    "invalid_citations",
    "escalations",
    "sources_used",
    # cost and speed
    "llm_calls",
    "input_tokens",
    "output_tokens",
    "llm_seconds",
    "cost_usd",
]


# "59 ألف" = 59,000 and "2.9 million" = 2,900,000: a number followed by one of these words
# also counts as the expanded number, so Arabic and worded figures still match.
_SCALE = {
    "ألف": 1_000,
    "الف": 1_000,
    "آلاف": 1_000,
    "الاف": 1_000,
    "thousand": 1_000,
    "مليون": 1_000_000,
    "ملايين": 1_000_000,
    "million": 1_000_000,
    "مليار": 1_000_000_000,
    "مليارات": 1_000_000_000,
    "billion": 1_000_000_000,
    "bn": 1_000_000_000,
}
_SCALED = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(" + "|".join(_SCALE) + r")\b", re.IGNORECASE)


def _canon(n: str) -> str:
    """'45,000' -> '45000', '2.50' -> '2.5', '59000.0' -> '59000'."""
    n = n.replace(",", "").rstrip(".")
    if "." in n:
        n = n.rstrip("0").rstrip(".")
    return n


def _num(text: str) -> set[str]:
    text = normalize_text(text or "").translate(_AR_DIGITS)
    found = {_canon(n) for n in _NUMBER.findall(text)}
    for n, word in _SCALED.findall(text):
        value = Decimal(n.replace(",", "")) * _SCALE[word.lower()]
        found.add(_canon(format(value.normalize(), "f")))
    return found


def number_grounded(fact: dict[str, Any], by_id: dict[str, dict[str, Any]]) -> bool | None:
    """Does every number in the fact's value appear in a cited title or snippet?
    None when the value has no number. A cheap check that catches invented figures."""
    wanted = _num(str(fact.get("value") or ""))
    if not wanted:
        return None
    seen: set[str] = set()
    for sid in fact.get("valid_source_ids") or []:
        s = by_id[sid]
        seen |= _num(f"{s.get('title')} {s.get('snippet')}")
    return wanted <= seen


def _ratio(a: int, b: int) -> float | str:
    return round(a / b, 3) if b else ""


def compute(run: dict[str, Any]) -> dict[str, Any]:
    out = run["output"]
    v = out["variant"]
    site = run["site_id"]
    questions = out.get("questions") or []
    pack = out.get("evidence_pack") or []
    facts = out.get("facts") or []
    by_id = {s["id"]: s for s in pack}
    place = PLACE_KEYS.get(site, "")

    def relevant(r: dict[str, Any], group: str) -> bool:
        return bool(RELEVANCE and RELEVANCE.is_relevant(r, place, group))

    wasted, seen_good = 0, set()
    for q in questions:
        new_good = {
            r["url"]
            for r in q["results"]
            if r["citable_type"] and relevant(r, q["question"]["group"])
        } - seen_good
        wasted += not new_good
        seen_good |= new_good
    rel_cit = [s for s in pack if s["citable_type"] and any(relevant(s, g) for g in s["groups"])]

    grounded = [g for f in facts if (g := number_grounded(f, by_id)) is not None]
    invalid = sum(len(set(f["source_ids"]) - set(f["valid_source_ids"])) for f in facts)
    used = {sid for f in facts for sid in f["valid_source_ids"]}
    with_evidence = sum(bool(f["evidence"]["source"]) for f in facts)

    def fresh(s: dict[str, Any]) -> bool:
        return bool(RELEVANCE) and RELEVANCE.freshness(s.get("date"), s["retrieved_at"]) == "fresh"  # type: ignore[union-attr]

    steps = [t for t in out.get("trace") or [] if "input_tokens" in t]
    summary = next((t for t in out.get("trace") or [] if t.get("step") == "search_summary"), {})
    pre = next((t for t in out.get("trace") or [] if t.get("step") == "preprocess"), {})
    synthesized = v["stop_after"] == "synthesis"

    gate_errors = not out.get("error")
    gate_evidence = (not synthesized) or (bool(facts) and with_evidence == len(facts))
    gate_limit = len(questions) <= v["call_limit"]
    gate_cit = invalid == 0
    # a run that searched nothing proves nothing (frozen-evidence runs searched earlier)
    gate_searched = bool(questions)
    return {
        "gate_ok": gate_errors and gate_evidence and gate_limit and gate_cit and gate_searched,
        "gate_searched": gate_searched,
        "gate_errors": gate_errors,
        "gate_evidence": gate_evidence,
        "gate_call_limit": gate_limit,
        "gate_citations": gate_cit,
        "questions": len(questions),
        "serper_requests": out.get("serper_requests", ""),
        "groups_covered": len({q["question"]["group"] for q in questions} & set(GROUPS)),
        "duplicate_questions": summary.get("duplicates", ""),
        "arabic_ok": all(is_arabic_query(q["question"]["ar"]) for q in questions)
        if questions
        else "",
        "sources": len(pack),
        "sources_citable": sum(s["citable_type"] for s in pack),
        "sources_relevant_citable": len(rel_cit),
        # per call the model made (invalid calls count: they cost a turn and a call)
        "relevant_citable_per_question": _ratio(
            len(rel_cit), summary.get("tool_calls") or len(questions)
        ),
        "wasted_questions": wasted,
        "unresolved_redirects": sum(not s["citable_url"] for s in pack),
        "tool_calls": summary.get("tool_calls", ""),
        "invalid_tool_calls": summary.get("invalid_tool_calls", ""),
        "over_limit_calls": summary.get("over_limit_calls", ""),
        "parallel_turns": summary.get("parallel_turns", ""),
        "agent_turns": summary.get("agent_turns", ""),
        "stop_reason": summary.get("stop", ""),
        "pre_sources_kept": pre.get("kept_count", ""),
        "pre_dups_removed": pre.get("duplicates_removed", ""),
        "pre_signal_retention": pre.get("signal_retention", ""),
        "pre_token_reduction": pre.get("token_reduction", ""),
        "facts": len(facts) if synthesized else "",
        "facts_citable_source": _ratio(
            sum(any(by_id[i]["citable_type"] for i in f["valid_source_ids"]) for f in facts),
            len(facts),
        ),
        "facts_fresh_source": _ratio(
            sum(any(fresh(by_id[i]) for i in f["valid_source_ids"]) for f in facts), len(facts)
        ),
        "number_grounded": _ratio(sum(grounded), len(grounded)),
        "invalid_citations": invalid if synthesized else "",
        "escalations": len(out.get("escalations") or []) if synthesized else "",
        "sources_used": len(used) if synthesized else "",
        "llm_calls": len(steps),
        "input_tokens": sum(t["input_tokens"] for t in steps),
        "output_tokens": sum(t["output_tokens"] for t in steps),
        "llm_seconds": round(sum(t["seconds"] for t in steps), 2),
        "cost_usd": out.get("cost_usd") if out.get("cost_usd") is not None else "",
    }
