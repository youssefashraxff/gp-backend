import asyncio

from langchain_core.embeddings import Embeddings

from app.shared.dedup import DuplicateFilter, cosine_similarity


class FakeEmbeddings(Embeddings):
    """Recorded vectors by text: the two press-release copies point the same way."""

    VECTORS = {
        "Obour launch A ministry launches 1,138 buildings": [1.0, 0.0, 0.0],
        "Obour launch B ministry launches 1,138 buildings": [0.98, 0.1, 0.0],
        "Prices in Obour 25,000 EGP per m2": [0.0, 1.0, 0.0],
    }

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.VECTORS[t] for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self.VECTORS[text]


def result(title: str, snippet: str) -> dict:
    return {"title": title, "snippet": snippet, "url": f"https://ex.com/{title}"}


def test_cosine_similarity() -> None:
    assert cosine_similarity([1, 0], [2, 0]) == 1.0
    assert cosine_similarity([1, 0], [0, 1]) == 0.0
    assert cosine_similarity([], []) == 0.0


def test_filter_drops_reposted_copies_across_searches() -> None:
    dedup = DuplicateFilter(FakeEmbeddings())
    first = asyncio.run(
        dedup.keep([result("Obour launch A", "ministry launches 1,138 buildings")])
    )
    second = asyncio.run(
        dedup.keep(
            [
                result("Obour launch B", "ministry launches 1,138 buildings"),
                result("Prices in Obour", "25,000 EGP per m2"),
            ]
        )
    )
    assert [r["title"] for r in first] == ["Obour launch A"]
    assert [r["title"] for r in second] == ["Prices in Obour"]
    assert dedup.removed == 1
    assert asyncio.run(dedup.keep([])) == []
