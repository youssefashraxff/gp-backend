"""Classification runs in small batches with only the fields it needs, so a site with
hundreds of places can't overflow the model's input or output (Ivoire East, 2026-12-11)."""

from app.phases.research.competitor import competitor_analysis as agent
from app.phases.research.competitor.competitor_analysis import (
    BusinessClassification,
    ClassificationResponse,
    ClassifiedBusiness,
)


class EchoClassifier:
    """Classifies every business in the prompt as a direct competitor; records each prompt."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def with_structured_output(self, schema):
        return self

    async def ainvoke(self, messages):
        text = messages[0].content
        self.prompts.append(text)
        ids = [part.split("'")[0] for part in text.split("'place_id': '")[1:]]
        return ClassificationResponse(
            results=[
                ClassifiedBusiness(
                    place_id=pid,
                    classifications=[
                        BusinessClassification(
                            business_type="cafe",
                            kind="direct",
                            confidence=1,
                            reason="r",
                            evidence=[],
                        )
                    ],
                )
                for pid in ids
            ]
        )


async def test_classifies_in_batches_without_reviews():
    businesses = [
        {"place_id": f"p{i}", "name": f"Place {i}", "types": ["cafe"], "reviews": ["LONG REVIEW"]}
        for i in range(60)
    ]
    model = EchoClassifier()
    classify = agent.make_classification_node(model, "Classify.")

    out = await classify({"businesses": businesses, "business_types": ["cafe"]})

    assert len(model.prompts) == 3  # 25 + 25 + 10
    assert all("LONG REVIEW" not in p for p in model.prompts)
    assert sorted(c["place_id"] for c in out["classifications"]) == sorted(
        f"p{i}" for i in range(60)
    )
