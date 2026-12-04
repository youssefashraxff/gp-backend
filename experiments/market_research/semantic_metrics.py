"""Non-LLM semantic evaluation metrics using cosine similarity over embeddings.

Complements citation verification (ALCE / FActScore) by measuring three dimensions that
entailment checks alone do not capture:

  1. Query Redundancy (`query_redundancy`)      — did Stage A waste calls on near-duplicate
     queries in different words?
  2. Checklist Alignment (`checklist_alignment`) — do the retrieved snippets semantically cover
     the 15 `checklist_v1` research questions?
  3. Duplicate Fact Rate (`duplicate_fact_rate`) — did Stage B repeat the same fact twice to
     inflate its fact count?

Supports two embedders behind one `Embedder` interface:
  - `openrouter_embedder()` — multilingual embeddings (`openai/text-embedding-3-small` via
    OpenRouter, disk-cached by SHA-1 so repeated scoring costs $0; handles Arabic + English).
  - `ngram_embedder()` — zero-dependency offline word + character-trigram TF-IDF vectors for
    unit tests and offline CI.

CLI (score saved runs):
    python -m experiments.market_research.semantic_metrics --runs "20261201*"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import httpx

from experiments.shared.llm import LLMError, _Keys
from experiments.tools.web_search.relevance import normalize_text

HERE = Path(__file__).resolve().parent
EMBEDDING_CACHE_DIR = HERE / "embedding_cache"
DEFAULT_EMBED_MODEL = "openai/text-embedding-3-small"
OPENROUTER_EMBED_URL = "https://openrouter.ai/api/v1/embeddings"

Embedder = Callable[[Sequence[str]], list[list[float]]]

_TOKEN_RE = re.compile(r"[a-z0-9\u0600-\u06ff]+")
_CHECKLIST_ITEM_RE = re.compile(r"^-\s+([A-Z]{2}\d+)\s+(.+)$")
_GROUP_HEADING_RE = re.compile(r"^###\s+(\w+)")


def cosine_similarity(u: Sequence[float], v: Sequence[float]) -> float:
    """Cosine similarity in `[-1.0, 1.0]` (0.0 if either vector has zero norm)."""
    if len(u) != len(v) or not u:
        return 0.0
    dot = sum(a * b for a, b in zip(u, v, strict=True))
    nu = math.sqrt(sum(a * a for a in u))
    nv = math.sqrt(sum(b * b for b in v))
    if nu == 0.0 or nv == 0.0:
        return 0.0
    return dot / (nu * nv)


def _features(text: str) -> Counter[str]:
    norm = normalize_text(text or "")
    words = _TOKEN_RE.findall(norm)
    feats: Counter[str] = Counter()
    for w in words:
        feats[f"w:{w}"] += 2
        if len(w) >= 3:
            for i in range(len(w) - 2):
                feats[f"c:{w[i : i + 3]}"] += 1
    return feats


def ngram_embedder(texts: Sequence[str]) -> list[list[float]]:
    """Deterministic offline TF-IDF word + character-trigram embedder (Arabic + English)."""
    if not texts:
        return []
    docs = [_features(t) for t in texts]
    df: Counter[str] = Counter()
    for d in docs:
        for feat in d:
            df[feat] += 1
    vocab = sorted(df)
    idx = {feat: i for i, feat in enumerate(vocab)}
    n_docs = len(docs)
    vectors: list[list[float]] = []
    for d in docs:
        vec = [0.0] * len(vocab)
        for feat, count in d.items():
            idf = math.log((n_docs + 1) / (df[feat] + 1)) + 1.0
            vec[idx[feat]] = count * idf
        norm = math.sqrt(sum(x * x for x in vec))
        if norm > 0:
            vec = [x / norm for x in vec]
        vectors.append(vec)
    return vectors


def openrouter_embedder(
    model: str = DEFAULT_EMBED_MODEL,
    cache_dir: Path = EMBEDDING_CACHE_DIR,
    *,
    timeout: float = 30.0,
) -> Embedder:
    """Return a disk-cached multilingual embedder backed by OpenRouter `/embeddings`."""
    cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_file(text: str) -> Path:
        digest = hashlib.sha1(f"{model}\n{text}".encode()).hexdigest()[:20]
        return cache_dir / f"{digest}.json"

    def embed(texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        out: list[list[float] | None] = [None] * len(texts)
        missing_by_text: dict[str, list[int]] = {}

        for i, raw in enumerate(texts):
            text = (raw or "").strip() or " "
            cpath = _cache_file(text)
            if cpath.exists():
                out[i] = json.loads(cpath.read_text(encoding="utf-8"))["embedding"]
            else:
                missing_by_text.setdefault(text, []).append(i)

        unique_missing = list(missing_by_text)
        if unique_missing:
            secret = _Keys().openrouter_api_key
            if secret is None or not secret.get_secret_value():
                raise LLMError("OPENROUTER_API_KEY is not set in .env")
            # Batch in chunks of 64 to stay comfortably inside payload limits.
            for start in range(0, len(unique_missing), 64):
                chunk_txt = unique_missing[start : start + 64]
                resp = httpx.post(
                    OPENROUTER_EMBED_URL,
                    headers={"Authorization": f"Bearer {secret.get_secret_value()}"},
                    json={"model": model, "input": chunk_txt},
                    timeout=timeout,
                )
                if resp.is_error:
                    raise LLMError(
                        f"openrouter embeddings HTTP {resp.status_code}: {resp.text[:200]}"
                    )
                data = resp.json().get("data") or []
                data.sort(key=lambda item: int(item.get("index", 0)))
                for txt, item in zip(chunk_txt, data, strict=True):
                    vec = [float(x) for x in item["embedding"]]
                    for pos in missing_by_text[txt]:
                        out[pos] = vec
                    _cache_file(txt).write_text(
                        json.dumps({"model": model, "embedding": vec}), encoding="utf-8"
                    )

        return [v if v is not None else [] for v in out]

    return embed


def parse_checklist_items(checklist_text: str) -> list[dict[str, str]]:
    """Extract `[{id, group, question, expected}]` items from a checklist markdown file."""
    items: list[dict[str, str]] = []
    group = ""
    for line in checklist_text.splitlines():
        stripped = line.strip()
        if m_group := _GROUP_HEADING_RE.match(stripped):
            group = m_group.group(1)
        elif m_item := _CHECKLIST_ITEM_RE.match(stripped):
            body = m_item.group(2).replace("**", "").strip()
            parts = [p.strip() for p in body.split("·")]
            question = parts[0]
            expected = parts[2] if len(parts) >= 3 else (parts[1] if len(parts) == 2 else "")
            items.append(
                {
                    "id": m_item.group(1),
                    "group": group,
                    "question": question,
                    "expected": expected,
                }
            )
    return items


def query_redundancy(
    questions: Sequence[dict[str, Any]],
    embedder: Embedder = ngram_embedder,
    *,
    threshold: float = 0.88,
) -> dict[str, Any]:
    """Measure pairwise cosine redundancy across Stage A search queries."""
    texts = []
    labels = []
    for i, entry in enumerate(questions, start=1):
        nested = entry.get("question")
        q: dict[str, Any] = nested if isinstance(nested, dict) else entry
        en = (q.get("en") or "").strip()
        ar = (q.get("ar") or "").strip()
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

    vecs = embedder(texts)
    flagged: list[dict[str, Any]] = []
    max_sim = 0.0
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


def _checklist_text(item: dict[str, str]) -> str:
    base = f"{item['group'].replace('_', ' ')}: {item['question']}"
    if item.get("expected"):
        return f"{base} ({item['expected']})"
    return base


def checklist_query_alignment(
    checklist_items: Sequence[dict[str, str]],
    questions: Sequence[dict[str, Any]],
    embedder: Embedder = ngram_embedder,
    *,
    threshold: float = 0.40,
) -> dict[str, Any]:
    """Measure how well Stage A search queries semantically cover the checklist items."""
    if not checklist_items:
        return {
            "total_items": 0,
            "matched_items": 0,
            "alignment_rate": 0.0,
            "mean_max_similarity": 0.0,
            "weak_items": [],
            "per_item": [],
        }
    if not questions:
        return {
            "total_items": len(checklist_items),
            "matched_items": 0,
            "alignment_rate": 0.0,
            "mean_max_similarity": 0.0,
            "weak_items": [item["id"] for item in checklist_items],
            "per_item": [
                {"id": item["id"], "group": item["group"], "max_cos": 0.0, "best_query": None}
                for item in checklist_items
            ],
        }

    item_texts = [_checklist_text(item) for item in checklist_items]
    q_texts: list[str] = []
    q_labels: list[str] = []
    for i, entry in enumerate(questions, start=1):
        nested = entry.get("question")
        q: dict[str, Any] = nested if isinstance(nested, dict) else entry
        en = (q.get("en") or "").strip()
        ar = (q.get("ar") or "").strip()
        q_texts.append(f"{en} {ar}".strip())
        q_labels.append(f"Q{i}[{q.get('group', '')}]")

    vecs = embedder([*item_texts, *q_texts])
    item_vecs = vecs[: len(item_texts)]
    q_vecs = vecs[len(item_texts) :]

    per_item: list[dict[str, Any]] = []
    weak: list[str] = []
    matched = 0
    for item, iv in zip(checklist_items, item_vecs, strict=True):
        best_sim = -1.0
        best_q: str | None = None
        for label, qv in zip(q_labels, q_vecs, strict=True):
            sim = cosine_similarity(iv, qv)
            if sim > best_sim:
                best_sim = sim
                best_q = label
        best_sim = max(0.0, best_sim)
        if best_sim >= threshold:
            matched += 1
        else:
            weak.append(item["id"])
        per_item.append(
            {
                "id": item["id"],
                "group": item["group"],
                "max_cos": round(best_sim, 3),
                "best_query": best_q,
            }
        )

    mean_sim = sum(x["max_cos"] for x in per_item) / len(per_item)
    return {
        "total_items": len(checklist_items),
        "matched_items": matched,
        "alignment_rate": round(matched / len(checklist_items), 3),
        "mean_max_similarity": round(mean_sim, 3),
        "weak_items": weak,
        "per_item": per_item,
    }


def checklist_alignment(
    checklist_items: Sequence[dict[str, str]],
    pack: Sequence[dict[str, Any]],
    embedder: Embedder = ngram_embedder,
    *,
    threshold: float = 0.40,
) -> dict[str, Any]:
    """Measure how well retrieved evidence snippets semantically cover the checklist items."""
    if not checklist_items:
        return {
            "total_items": 0,
            "matched_items": 0,
            "alignment_rate": 0.0,
            "mean_max_similarity": 0.0,
            "weak_items": [],
            "per_item": [],
        }
    citable = [s for s in pack if s.get("citable_url", True)]
    if not citable:
        return {
            "total_items": len(checklist_items),
            "matched_items": 0,
            "alignment_rate": 0.0,
            "mean_max_similarity": 0.0,
            "weak_items": [item["id"] for item in checklist_items],
            "per_item": [
                {"id": item["id"], "group": item["group"], "max_cos": 0.0, "best_source": None}
                for item in checklist_items
            ],
        }

    item_texts = [_checklist_text(item) for item in checklist_items]
    src_texts = [f"{s.get('title') or ''} {s.get('snippet') or ''}".strip() for s in citable]
    vecs = embedder([*item_texts, *src_texts])
    item_vecs = vecs[: len(item_texts)]
    src_vecs = vecs[len(item_texts) :]

    per_item: list[dict[str, Any]] = []
    weak: list[str] = []
    matched = 0
    for item, iv in zip(checklist_items, item_vecs, strict=True):
        best_sim = -1.0
        best_sid: str | None = None
        for src, sv in zip(citable, src_vecs, strict=True):
            sim = cosine_similarity(iv, sv)
            if sim > best_sim:
                best_sim = sim
                best_sid = src.get("id")
        best_sim = max(0.0, best_sim)
        if best_sim >= threshold:
            matched += 1
        else:
            weak.append(item["id"])
        per_item.append(
            {
                "id": item["id"],
                "group": item["group"],
                "max_cos": round(best_sim, 3),
                "best_source": best_sid,
            }
        )

    mean_sim = sum(x["max_cos"] for x in per_item) / len(per_item)
    return {
        "total_items": len(checklist_items),
        "matched_items": matched,
        "alignment_rate": round(matched / len(checklist_items), 3),
        "mean_max_similarity": round(mean_sim, 3),
        "weak_items": weak,
        "per_item": per_item,
    }


def duplicate_fact_rate(
    facts: Sequence[dict[str, Any]],
    embedder: Embedder = ngram_embedder,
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
    vecs = embedder(texts)
    flagged: list[dict[str, Any]] = []
    dup_count = 0
    for i in range(1, n):
        best_j = -1
        best_sim = 0.0
        for j in range(i):
            sim = cosine_similarity(vecs[i], vecs[j])
            if sim > best_sim:
                best_sim = sim
                best_j = j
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
    embedder: Embedder = ngram_embedder,
    *,
    checklist_name: str = "checklist_v1",
    query_threshold: float = 0.88,
    checklist_threshold: float = 0.40,
    fact_threshold: float = 0.85,
) -> dict[str, Any]:
    """Compute all cosine-similarity metrics for one saved Market research run."""
    out = run["output"]
    checklist_path = HERE / "prompts" / f"{checklist_name}.md"
    items = (
        parse_checklist_items(checklist_path.read_text(encoding="utf-8"))
        if checklist_path.exists()
        else []
    )
    q_res = query_redundancy(out.get("questions") or [], embedder, threshold=query_threshold)
    cq_res = checklist_query_alignment(
        items, out.get("questions") or [], embedder, threshold=checklist_threshold
    )
    c_res = checklist_alignment(
        items, out.get("evidence_pack") or [], embedder, threshold=checklist_threshold
    )
    f_res = duplicate_fact_rate(out.get("facts") or [], embedder, threshold=fact_threshold)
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
    p.add_argument(
        "--backend",
        choices=["openrouter", "ngram"],
        default="openrouter",
        help="Embedding backend (openrouter multilingual or offline ngram)",
    )
    p.add_argument("--model", default=DEFAULT_EMBED_MODEL)
    args = p.parse_args()

    embedder = openrouter_embedder(args.model) if args.backend == "openrouter" else ngram_embedder
    pattern = args.runs if args.runs.endswith(".json") else f"{args.runs}.json"
    files = sorted((HERE / "runs").glob(pattern))
    if not files:
        print(f"No runs matching {pattern}")
        return
    for path in files:
        run = json.loads(path.read_text(encoding="utf-8"))
        res = score_run_semantics(run, embedder)
        print(
            f"{path.name}: q_dup={res['query_redundancy_pairs']} "
            f"(max={res['query_max_cos']}) | "
            f"chk={res['checklist_matched']}/{res['checklist_total']} "
            f"(mean={res['checklist_mean_cos']}) | "
            f"facts={res['facts_total']} dup={res['duplicate_facts']} "
            f"({res['duplicate_fact_rate'] * 100:.1f}%)"
        )


if __name__ == "__main__":
    main()
