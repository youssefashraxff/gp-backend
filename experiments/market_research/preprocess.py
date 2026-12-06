"""Deterministic preprocessing and pre-Stage-B gate between Stage A (search) and Stage B
(synthesis).

Instead of handing raw search outputs directly from LLM to LLM (a cascading-error pattern
flagged in MetaGPT, ICLR 2024), this module:
  1. Drops unresolved redirects (`citable_url == False`).
  2. Assigns authority tier (official/consultancy > citable news/portal > unlisted),
     relevance (`relevance.py`), and freshness (`fresh | old | undated`).
  3. Filters out off-topic unlisted noise (preserving all sources on unknown/unseen sites so
     the filter never overfits to known test sites).
  4. Deduplicates near-identical copy-pasted snippets via cosine similarity (`>= 0.85`),
     keeping the highest-authority and freshest version.
  5. Ranks sources and applies a token/character budget before Stage B.
  6. Emits a Pre-Stage-B Gate report (`missing_groups`, `signal_retention`, `token_reduction`).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from experiments.market_research.metrics import PLACE_KEYS, RELEVANCE
from experiments.market_research.search import GROUPS
from experiments.market_research.semantic_metrics import (
    Embedder,
    cosine_similarity,
    openrouter_embedder,
)

TIER1_TYPES = frozenset({"official", "intl_official", "consultancy_report", "data_aggregator"})
TIER1_DOMAINS = (
    ".gov.eg",
    "savills.",
    "jll.",
    "knightfrank.",
    "colliers.",
    "untourism.",
    "worldbank.",
    "imf.org",
)


def authority_tier(source: dict[str, Any]) -> int:
    """1 = official gov / top consultancy, 2 = citable news/portal, 3 = unlisted."""
    stype = (source.get("source_type") or "").lower()
    domain = (source.get("domain") or "").lower()
    if stype in TIER1_TYPES or any(tok in domain for tok in TIER1_DOMAINS):
        return 1
    if source.get("citable_type"):
        return 2
    return 3


def _source_chars(sources: Sequence[dict[str, Any]]) -> int:
    return sum(
        len(
            json.dumps(
                {
                    k: s.get(k)
                    for k in ("id", "groups", "domain", "source_type", "title", "snippet", "date")
                },
                ensure_ascii=False,
            )
        )
        for s in sources
    )


@dataclass(frozen=True)
class PreprocessResult:
    """Cleaned evidence pack plus quantitative preprocessing and pre-gate metrics."""

    kept: list[dict[str, Any]]
    raw_citable_url_count: int
    kept_count: int
    dropped_irrelevant_unlisted: int
    duplicates_removed: int
    dropped_by_budget: int
    useful_raw: int
    useful_kept: int
    signal_retention: float
    chars_raw: int
    chars_kept: int
    token_reduction: float
    missing_groups: tuple[str, ...]

    def as_trace(self) -> dict[str, Any]:
        return {
            "step": "preprocess",
            "raw_citable_url_count": self.raw_citable_url_count,
            "kept_count": self.kept_count,
            "dropped_irrelevant_unlisted": self.dropped_irrelevant_unlisted,
            "duplicates_removed": self.duplicates_removed,
            "dropped_by_budget": self.dropped_by_budget,
            "useful_raw": self.useful_raw,
            "useful_kept": self.useful_kept,
            "signal_retention": self.signal_retention,
            "chars_raw": self.chars_raw,
            "chars_kept": self.chars_kept,
            "token_reduction": self.token_reduction,
            "missing_groups": list(self.missing_groups),
        }


def preprocess_evidence_pack(
    pack: Sequence[dict[str, Any]],
    site_id: str,
    *,
    embedder: Embedder | None = None,
    dup_threshold: float = 0.85,
    max_sources: int = 35,
    max_chars: int = 16_000,
) -> PreprocessResult:
    """Filter, rank, deduplicate, and budget-cap `pack` before sending it to Stage B."""
    citable_urls = [s for s in pack if s.get("citable_url")]
    chars_raw = _source_chars(citable_urls)
    place = PLACE_KEYS.get(site_id, "")
    has_place_rules = bool(place and RELEVANCE and place in RELEVANCE.place)

    def _is_relevant(s: dict[str, Any]) -> bool:
        if not has_place_rules or RELEVANCE is None:
            return True  # never drop sources on unseen sites lacking keyword rules
        return any(RELEVANCE.is_relevant(s, place, g) for g in s.get("groups") or [])

    def _is_fresh(s: dict[str, Any]) -> bool:
        if RELEVANCE is None or not s.get("retrieved_at"):
            return False
        return RELEVANCE.freshness(s.get("date"), s["retrieved_at"]) == "fresh"

    annotated: list[dict[str, Any]] = []
    dropped_noise = 0
    for idx, s in enumerate(citable_urls):
        rel = _is_relevant(s)
        fresh = _is_fresh(s)
        tier = authority_tier(s)
        useful = bool(s.get("citable_type")) and rel
        if has_place_rules and not s.get("citable_type") and not rel:
            dropped_noise += 1
            continue
        annotated.append(
            {
                "source": s,
                "idx": idx,
                "tier": tier,
                "relevant": rel,
                "fresh": fresh,
                "useful": useful,
            }
        )

    useful_raw = sum(1 for s in citable_urls if s.get("citable_type") and _is_relevant(s))

    # Rank relevant citable ("useful") sources first, then authority tier, relevance, and freshness
    # so on-topic authoritative sources always win cosine deduplication and budget selection.
    annotated.sort(
        key=lambda a: (
            0 if a["useful"] else 1,
            a["tier"],
            0 if a["relevant"] else 1,
            0 if a["fresh"] else 1,
            a["idx"],
        )
    )

    # Deduplicate near-identical snippets (e.g. copy-pasted Egyptian press releases).
    texts = [
        f"{a['source'].get('title') or ''} {a['source'].get('snippet') or ''}".strip()
        for a in annotated
    ]
    vecs = (embedder or openrouter_embedder())(texts) if texts else []

    deduped: list[dict[str, Any]] = []
    kept_vecs: list[list[float]] = []
    dups_removed = 0
    for item, vec in zip(annotated, vecs, strict=True):
        is_dup = any(cosine_similarity(vec, kv) >= dup_threshold for kv in kept_vecs)
        if is_dup:
            dups_removed += 1
            continue
        deduped.append(item)
        kept_vecs.append(vec)

    # Enforce source count & character budget while ensuring at least 1 source per covered group.
    kept_items: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    used_chars = 0

    def _try_add(item: dict[str, Any]) -> bool:
        nonlocal used_chars
        sid = item["source"]["id"]
        if sid in used_ids:
            return False
        cost = _source_chars([item["source"]])
        if kept_items and (len(kept_items) >= max_sources or used_chars + cost > max_chars):
            return False
        kept_items.append(item)
        used_ids.add(sid)
        used_chars += cost
        return True

    # Pass 1: guarantee top source for each represented group before filling by global rank.
    for g in GROUPS:
        for item in deduped:
            if g in (item["source"].get("groups") or []) and _try_add(item):
                break
    # Pass 2: fill remaining budget in rank order.
    for item in deduped:
        _try_add(item)

    dropped_budget = len(deduped) - len(kept_items)
    kept_sources = [item["source"] for item in kept_items]

    # Measure retention on unique useful sources (after duplicate removal, a copy-paste isn't
    # distinct signal, so cap retention cleanly at 1.0).
    useful_unique_raw = sum(1 for item in deduped if item["useful"])
    useful_kept = sum(1 for item in kept_items if item["useful"])
    if useful_unique_raw > 0:
        retention = round(min(1.0, useful_kept / useful_unique_raw), 3)
    else:
        retention = 1.0 if useful_raw == 0 else 0.0

    chars_kept = _source_chars(kept_sources)
    token_reduction = round(1.0 - (chars_kept / chars_raw), 3) if chars_raw > 0 else 0.0

    # Pre-Stage-B Gate: groups with zero kept relevant/citable sources.
    covered_groups = {
        g
        for item in kept_items
        if item["useful"] or (not has_place_rules and item["source"].get("citable_type"))
        for g in (item["source"].get("groups") or [])
    }
    missing_groups = tuple(g for g in GROUPS if g not in covered_groups)

    return PreprocessResult(
        kept=kept_sources,
        raw_citable_url_count=len(citable_urls),
        kept_count=len(kept_sources),
        dropped_irrelevant_unlisted=dropped_noise,
        duplicates_removed=dups_removed,
        dropped_by_budget=dropped_budget,
        useful_raw=useful_raw,
        useful_kept=useful_kept,
        signal_retention=retention,
        chars_raw=chars_raw,
        chars_kept=chars_kept,
        token_reduction=token_reduction,
        missing_groups=missing_groups,
    )
