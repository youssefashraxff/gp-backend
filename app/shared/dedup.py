"""Drop search results that repeat a story already kept (the same press release reposted
on several sites), by comparing the meaning of their title + snippet.

X2 round 6 (PR 37) tested this between search and fact writing: it removed only reposted
copies, never a unique source, and the reports kept the same facts and support rate.
"""

import math
from collections.abc import Sequence

from langchain_core.embeddings import Embeddings

DUPLICATE_AT = 0.85  # cosine similarity from the X2 round 6 test


def cosine_similarity(u: Sequence[float], v: Sequence[float]) -> float:
    """1.0 = same direction (same meaning), 0.0 = unrelated or an empty vector."""
    if len(u) != len(v) or not u:
        return 0.0
    dot = sum(a * b for a, b in zip(u, v, strict=True))
    nu = math.sqrt(sum(a * a for a in u))
    nv = math.sqrt(sum(b * b for b in v))
    return dot / (nu * nv) if nu > 0.0 and nv > 0.0 else 0.0


class DuplicateFilter:
    """Remembers the results kept so far in one run; `keep` returns only the new results
    that are not near-copies (cosine >= `threshold`) of one already kept."""

    def __init__(self, embeddings: Embeddings, threshold: float = DUPLICATE_AT) -> None:
        self.embeddings = embeddings
        self.threshold = threshold
        self.kept_vectors: list[list[float]] = []
        self.removed = 0

    async def keep(self, results: list[dict]) -> list[dict]:
        if not results:
            return []
        texts = [f"{r.get('title') or ''} {r.get('snippet') or ''}".strip() for r in results]
        vectors = await self.embeddings.aembed_documents(texts)
        kept = []
        for result, vector in zip(results, vectors, strict=True):
            if any(cosine_similarity(vector, k) >= self.threshold for k in self.kept_vectors):
                self.removed += 1
                continue
            self.kept_vectors.append(vector)
            kept.append(result)
        return kept
