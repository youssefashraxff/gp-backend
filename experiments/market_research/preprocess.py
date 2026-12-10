"""Deduplicate near-identical search snippets between Stage A (search) and Stage B (synthesis).

Drops unresolved redirects (`citable_url == False`, same as raw Stage B) and removes
near-duplicate reposted snippets (`cosine_similarity >= dup_threshold`) using the shared
OpenRouter embedder, keeping one copy of each story (preferring a citable source on a tie).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from app.shared.dedup import DUPLICATE_AT
from experiments.market_research.search import GROUPS
from experiments.market_research.semantic_metrics import (
    Embedder,
    cosine_similarity,
    openrouter_embedder,
)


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
    """Deduplicated evidence pack plus honest before/after size metrics."""

    kept: list[dict[str, Any]]
    raw_citable_url_count: int
    kept_count: int
    duplicates_removed: int
    chars_raw: int
    chars_kept: int
    token_reduction: float
    missing_groups: tuple[str, ...]

    def as_trace(self) -> dict[str, Any]:
        return {
            "step": "preprocess",
            "raw_citable_url_count": self.raw_citable_url_count,
            "kept_count": self.kept_count,
            "duplicates_removed": self.duplicates_removed,
            "chars_raw": self.chars_raw,
            "chars_kept": self.chars_kept,
            "token_reduction": self.token_reduction,
            "missing_groups": list(self.missing_groups),
        }


def preprocess_evidence_pack(
    pack: Sequence[dict[str, Any]],
    *,
    embedder: Embedder | None = None,
    dup_threshold: float = DUPLICATE_AT,
) -> PreprocessResult:
    """Remove unresolved redirects and near-duplicate snippets (`cosine >= dup_threshold`)."""
    citable_urls = [s for s in pack if s.get("citable_url")]
    chars_raw = _source_chars(citable_urls)

    texts = [f"{s.get('title') or ''} {s.get('snippet') or ''}".strip() for s in citable_urls]
    vecs = (embedder or openrouter_embedder())(texts) if texts else []

    kept: list[dict[str, Any]] = []
    kept_vecs: list[list[float]] = []
    dups_removed = 0

    for src, vec in zip(citable_urls, vecs, strict=True):
        dup_idx = next(
            (i for i, kv in enumerate(kept_vecs) if cosine_similarity(vec, kv) >= dup_threshold),
            None,
        )
        if dup_idx is not None:
            dups_removed += 1
            merged_groups = sorted(
                {*(kept[dup_idx].get("groups") or []), *(src.get("groups") or [])}
            )
            winner = (
                src
                if (src.get("citable_type") and not kept[dup_idx].get("citable_type"))
                else kept[dup_idx]
            )
            kept[dup_idx] = {**winner, "groups": merged_groups}
            if winner is src:
                kept_vecs[dup_idx] = vec
            continue
        kept.append(dict(src))
        kept_vecs.append(vec)

    chars_kept = _source_chars(kept)
    token_reduction = round(1.0 - (chars_kept / chars_raw), 3) if chars_raw > 0 else 0.0
    covered = {g for s in kept for g in (s.get("groups") or [])}
    missing_groups = tuple(g for g in GROUPS if g not in covered)

    return PreprocessResult(
        kept=kept,
        raw_citable_url_count=len(citable_urls),
        kept_count=len(kept),
        duplicates_removed=dups_removed,
        chars_raw=chars_raw,
        chars_kept=chars_kept,
        token_reduction=token_reduction,
        missing_groups=missing_groups,
    )
