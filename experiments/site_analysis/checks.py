"""Code checks on the model's summary, so prompts and models can be compared.

The summary format (set by the prompt): "- sentence [F1]" for statements and
"? question" for what is still unknown.
"""

from __future__ import annotations

import re
from typing import Any

CITATION = re.compile(r"\[\s*(F\d+(?:\s*,\s*F\d+)*)\s*\]")
NUMBER = re.compile(r"\d+(?:\.\d+)?")


def numbered(facts: list[dict[str, Any]]) -> dict[str, str]:
    return {f"F{i}": f["claim"] for i, f in enumerate(facts, 1)}


def _numbers(text: str) -> set[float]:
    return {float(n) for n in NUMBER.findall(re.sub(r"(?<=\d),(?=\d{3})", "", text))}


def check_summary(summary: str, facts: list[dict[str, Any]]) -> dict[str, Any]:
    known = numbered(facts)
    uncited, bad_ids, bad_numbers, wrong_format = [], [], [], []
    for line in (ln.strip() for ln in summary.splitlines()):
        if not line or line.startswith("?"):
            continue
        if not line.startswith("- "):
            wrong_format.append(line)
            continue
        ids = [i.strip() for group in CITATION.findall(line) for i in group.split(",")]
        if not ids:
            uncited.append(line)
        bad_ids += [i for i in ids if i not in known]
        # A number must appear in one of the facts this very line cites.
        allowed = _numbers(" ".join(known.get(i, "") for i in ids))
        bad_numbers += sorted(_numbers(CITATION.sub("", line)) - allowed)
    words = len(CITATION.sub("", summary).split())
    passed = bool(summary) and not (uncited or bad_ids or bad_numbers or wrong_format)
    return {
        "passed": passed,
        "uncited_lines": uncited,
        "unknown_fact_ids": bad_ids,
        "unsupported_numbers": bad_numbers,
        "wrong_format_lines": wrong_format,
        "words": words,
    }
