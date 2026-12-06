"""Non-LLM semantic evaluation metrics using cosine similarity over OpenRouter embeddings.

Measures three dimensions that citation entailment alone does not capture:
  1. Query Redundancy (`query_redundancy`)      — near-duplicate Stage A searches (`cos >= 0.88`)
  2. Checklist Alignment (`checklist_alignment`) — semantic coverage of `checklist_v1` items
  3. Duplicate Fact Rate (`duplicate_fact_rate`) — repeated Stage B facts (`cos >= 0.85`)

All embedding API calls go through `experiments.shared.llm.embed()` and are disk-cached by SHA-1
in `embedding_cache/` so repeated scoring costs $0. Fails loudly if `OPENROUTER_API_KEY` is missing.

    python -m experiments.market_research.semantic_metrics --runs "20261201*"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from experiments.shared import llm

HERE = Path(__file__).resolve().parent
EMBEDDING_CACHE_DIR = HERE / "embedding_cache"
DEFAULT_EMBED_MODEL = "openrouter/openai/text-embedding-3-small"

Embedder = Callable[[Sequence[str]], list[list[float]]]

_CHECKLIST_ITEM_RE = re.compile(r"^-\s+([A-Z]{2}\d+)\s+(.+)$")
_GROUP_HEADING_RE = re.compile(r"^###\s+(\w+)")


def cosine_similarity(u: Sequence[float], v: Sequence[float]) -> float:
    """Cosine similarity in `[-1.0, 1.0]` (0.0 if either vector is empty or zero-norm)."""
    if len(u) != len(v) or not u:
        return 0.0
    dot = sum(a * b for a, b in zip(u, v, strict=True))
    nu = math.sqrt(sum(a * a for a in u))
    nv = math.sqrt(sum(b * b for b in v))
    return dot / (nu * nv) if nu > 0.0 and nv > 0.0 else 0.0


def openrouter_embedder(
    model: str = DEFAULT_EMBED_MODEL,
    cache_dir: Path = EMBEDDING_CACHE_DIR,
) -> Embedder:
    """Return a disk-cached multilingual embedder routed through `experiments.shared.llm.embed`."""
    cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_file(text: str) -> Path:
        digest = hashlib.sha1(f"{model}\n{text}".encode()).hexdigest()[:20]
        return cache_dir / f"{digest}.json"

    def embed_cached(texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        out: list[list[float]] = [[] for _ in texts]
        missing: dict[str, list[int]] = {}
        for i, raw in enumerate(texts):
            text = (raw or "").strip() or " "
            cpath = _cache_file(text)
            if cpath.exists():
                out[i] = json.loads(cpath.read_text(encoding="utf-8"))["embedding"]
            else:
                missing.setdefault(text, []).append(i)
        if missing:
            unique = list(missing)
            for txt, vec in zip(unique, llm.embed(unique, model=model), strict=True):
                for pos in missing[txt]:
                    out[pos] = vec
                _cache_file(txt).write_text(
                    json.dumps({"model": model, "embedding": vec}), encoding="utf-8"
                )
        return out

    return embed_cached


def _resolve(embedder: Embedder | None) -> Embedder:
    return embedder if embedder is not None else openrouter_embedder()


def parse_checklist_items(checklist_text: str) -> list[dict[str, str]]:
    """Extract `[{id, group, question, expected}]` items from a checklist markdown file."""
    items: list[dict[str, str]] = []
    group = ""
    for line in checklist_text.splitlines():
        s = line.strip()
        if m_group := _GROUP_HEADING_RE.match(s):
            group = m_group.group(1)
        elif m_item := _CHECKLIST_ITEM_RE.match(s):
            parts = [p.strip() for p in m_item.group(2).replace("**", "").split("·")]
            expected = parts[2] if len(parts) >= 3 else (parts[1] if len(parts) == 2 else "")
            items.append(
                {"id": m_item.group(1), "group": group, "question": parts[0], "expected": expected}
            )
    return items


def query_redundancy(
    questions: Sequence[dict[str, Any]],
    embedder: Embedder | None = None,
    *,
    threshold: float = 0.88,
) -> dict[str, Any]:
    """Measure pairwise cosine redundancy across Stage A search queries."""
    texts, labels = [], []
    for i, entry in enumerate(questions, start=1):
        nested = entry.get("question")
        q: dict[str, Any] = nested if isinstance(nested, dict) else entry
        en, ar = (q.get("en") or "").strip(), (q.get("ar") or "").strip()
        texts.append(f"{en} {ar}".strip())
        labels.append(f"Q{i}[{q.get('group', '')}]: {en}")

    n = len(texts)
    total_pairs = n * (n - 1) // 2
    if total_pairs == 0:
        return {
            "queries": n,
            "total_pairs": 0,
            "redundant_pairs": 0,
            "redundancy_rate": 0.0,
            "max_similarity": 0.0,
            "flagged_pairs": [],
        }

    vecs = _resolve(embedder)(texts)
    flagged, max_sim = [], 0.0
    for i in range(n):
        for j in range(i + 1, n):
            sim = cosine_similarity(vecs[i], vecs[j])
            max_sim = max(max_sim, sim)
            if sim >= threshold:
                flagged.append(
                    {"i": i, "j": j, "a": labels[i], "b": labels[j], "cos": round(sim, 3)}
                )
    return {
        "queries": n,
        "total_pairs": total_pairs,
        "redundant_pairs": len(flagged),
        "redundancy_rate": round(len(flagged) / total_pairs, 3),
        "max_similarity": round(max_sim, 3),
        "flagged_pairs": flagged,
    }


def _align_checklist(
    items: Sequence[dict[str, str]],
    target_texts: Sequence[str],
    target_ids: Sequence[str | None],
    id_key: str,
    embedder: Embedder | None,
    threshold: float,
) -> dict[str, Any]:
    if not items:
        return {
            "total_items": 0,
            "matched_items": 0,
            "alignment_rate": 0.0,
            "mean_max_similarity": 0.0,
            "weak_items": [],
            "per_item": [],
        }
    if not target_texts:
        return {
            "total_items": len(items),
            "matched_items": 0,
            "alignment_rate": 0.0,
            "mean_max_similarity": 0.0,
            "weak_items": [it["id"] for it in items],
            "per_item": [
                {"id": it["id"], "group": it["group"], "max_cos": 0.0, id_key: None} for it in items
            ],
        }

    item_texts = [
        f"{it['group'].replace('_', ' ')}: {it['question']}"
        + (f" ({it['expected']})" if it.get("expected") else "")
        for it in items
    ]
    vecs = _resolve(embedder)([*item_texts, *target_texts])
    item_vecs, target_vecs = vecs[: len(item_texts)], vecs[len(item_texts) :]

    per_item, weak, matched = [], [], 0
    for it, iv in zip(items, item_vecs, strict=True):
        best_sim, best_id = 0.0, None
        for tid, tv in zip(target_ids, target_vecs, strict=True):
            sim = cosine_similarity(iv, tv)
            if sim > best_sim:
                best_sim, best_id = sim, tid
        if best_sim >= threshold:
            matched += 1
        else:
            weak.append(it["id"])
        per_item.append(
            {"id": it["id"], "group": it["group"], "max_cos": round(best_sim, 3), id_key: best_id}
        )

    mean_sim = sum(x["max_cos"] for x in per_item) / len(per_item)
    return {
        "total_items": len(items),
        "matched_items": matched,
        "alignment_rate": round(matched / len(items), 3),
        "mean_max_similarity": round(mean_sim, 3),
        "weak_items": weak,
        "per_item": per_item,
    }


def checklist_query_alignment(
    checklist_items: Sequence[dict[str, str]],
    questions: Sequence[dict[str, Any]],
    embedder: Embedder | None = None,
    *,
    threshold: float = 0.40,
) -> dict[str, Any]:
    """Measure how well Stage A search queries semantically cover the checklist items."""
    texts, labels = [], []
    for i, entry in enumerate(questions, start=1):
        nested = entry.get("question")
        q: dict[str, Any] = nested if isinstance(nested, dict) else entry
        texts.append(f"{(q.get('en') or '').strip()} {(q.get('ar') or '').strip()}".strip())
        labels.append(f"Q{i}[{q.get('group', '')}]")
    return _align_checklist(checklist_items, texts, labels, "best_query", embedder, threshold)


def checklist_alignment(
    checklist_items: Sequence[dict[str, str]],
    pack: Sequence[dict[str, Any]],
    embedder: Embedder | None = None,
    *,
    threshold: float = 0.40,
) -> dict[str, Any]:
    """Measure how well retrieved evidence snippets semantically cover the checklist items."""
    citable = [s for s in pack if s.get("citable_url", True)]
    texts = [f"{s.get('title') or ''} {s.get('snippet') or ''}".strip() for s in citable]
    ids = [s.get("id") for s in citable]
    return _align_checklist(checklist_items, texts, ids, "best_source", embedder, threshold)


def duplicate_fact_rate(
    facts: Sequence[dict[str, Any]],
    embedder: Embedder | None = None,
    *,
    threshold: float = 0.85,
) -> dict[str, Any]:
    """Detect semantically duplicate facts in Stage B output (`cos >= threshold`)."""
    n = len(facts)
    if n == 0:
        return {
            "total_facts": 0,
            "duplicate_facts": 0,
            "unique_facts": 0,
            "duplicate_fact_rate": 0.0,
            "flagged_pairs": [],
        }

    texts = [
        f"{f.get('claim') or ''} {f.get('value') or ''} {f.get('unit') or ''}".strip()
        for f in facts
    ]
    vecs = _resolve(embedder)(texts)
    flagged, dup_count = [], 0
    for i in range(1, n):
        best_j, best_sim = max(
            ((j, cosine_similarity(vecs[i], vecs[j])) for j in range(i)), key=lambda x: x[1]
        )
        if best_sim >= threshold:
            dup_count += 1
            flagged.append(
                {
                    "dup_id": facts[i].get("id") or f"F{i + 1}",
                    "of_id": facts[best_j].get("id") or f"F{best_j + 1}",
                    "cos": round(best_sim, 3),
                    "dup_claim": (facts[i].get("claim") or "")[:120],
                    "of_claim": (facts[best_j].get("claim") or "")[:120],
                }
            )
    return {
        "total_facts": n,
        "duplicate_facts": dup_count,
        "unique_facts": n - dup_count,
        "duplicate_fact_rate": round(dup_count / n, 3),
        "flagged_pairs": flagged,
    }


def score_run_semantics(
    run: dict[str, Any],
    embedder: Embedder | None = None,
    *,
    checklist_name: str = "checklist_v1",
    query_threshold: float = 0.88,
    checklist_threshold: float = 0.40,
    fact_threshold: float = 0.85,
) -> dict[str, Any]:
    """Compute all cosine-similarity metrics for one saved Market research run."""
    emb = _resolve(embedder)
    out = run["output"]
    checklist_path = HERE / "prompts" / f"{checklist_name}.md"
    items = (
        parse_checklist_items(checklist_path.read_text(encoding="utf-8"))
        if checklist_path.exists()
        else []
    )
    q_res = query_redundancy(out.get("questions") or [], emb, threshold=query_threshold)
    cq_res = checklist_query_alignment(
        items, out.get("questions") or [], emb, threshold=checklist_threshold
    )
    c_res = checklist_alignment(
        items, out.get("evidence_pack") or [], emb, threshold=checklist_threshold
    )
    f_res = duplicate_fact_rate(out.get("facts") or [], emb, threshold=fact_threshold)
    return {
        "variant": out["variant"]["key"],
        "site_id": run["site_id"],
        "query_redundancy_pairs": q_res["redundant_pairs"],
        "query_redundancy_rate": q_res["redundancy_rate"],
        "query_max_cos": q_res["max_similarity"],
        "checklist_query_matched": cq_res["matched_items"],
        "checklist_query_alignment": cq_res["alignment_rate"],
        "checklist_query_mean_cos": cq_res["mean_max_similarity"],
        "checklist_matched": c_res["matched_items"],
        "checklist_total": c_res["total_items"],
        "checklist_alignment": c_res["alignment_rate"],
        "checklist_mean_cos": c_res["mean_max_similarity"],
        "facts_total": f_res["total_facts"],
        "duplicate_facts": f_res["duplicate_facts"],
        "unique_facts": f_res["unique_facts"],
        "duplicate_fact_rate": f_res["duplicate_fact_rate"],
        "details": {"query": q_res, "checklist_query": cq_res, "checklist": c_res, "facts": f_res},
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Compute semantic cosine metrics on saved X2 runs")
    p.add_argument("--runs", default="*", help="glob pattern inside runs/")
    p.add_argument("--model", default=DEFAULT_EMBED_MODEL)
    args = p.parse_args()

    emb = openrouter_embedder(args.model)
    pattern = args.runs if args.runs.endswith(".json") else f"{args.runs}.json"
    files = sorted((HERE / "runs").glob(pattern))
    if not files:
        print(f"No runs matching {pattern}")
        return
    for path in files:
        res = score_run_semantics(json.loads(path.read_text(encoding="utf-8")), emb)
        print(
            f"{path.name}: q_dup={res['query_redundancy_pairs']} (max={res['query_max_cos']}) | "
            f"chk={res['checklist_matched']}/{res['checklist_total']} "
            f"(mean={res['checklist_mean_cos']}) | "
            f"facts={res['facts_total']} dup={res['duplicate_facts']} "
            f"({res['duplicate_fact_rate'] * 100:.1f}%)"
        )


if __name__ == "__main__":
    main()
