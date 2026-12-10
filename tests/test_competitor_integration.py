from pydantic import BaseModel
import pytest

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from app.shared.tools.base import result
from app.phases.research.competitor import competitor_analysis as agent
from app.phases.research.competitor.competitor_analysis import (
    ClassificationResponse,
    ClassifiedBusiness,
    BusinessClassification,
)

from app.phases.research.competitor.tools import places as places_tools
from app.phases.research.competitor import reviews as reviews_tools

class FakeModel(GenericFakeChatModel):
    structured: BaseModel | None = None

    def bind_tools(self, tools, **kwargs):
        return self

    def with_structured_output(self, schema, **kwargs):
        return RunnableLambda(lambda _: self.structured)


@pytest.mark.asyncio
async def test_competitor_workflow_without_network(monkeypatch):

    # 1. Fake radius
    async def fake_radius(**kwargs):
        return 1000, [], [], []

    # 2. Recorded Google Places nearby response
    async def fake_places_nearby(**kwargs):
        return result(
            "places_nearby",
            "fake",
            kwargs,
            [
                {
                    "place_id": "place_1",
                    "name": "Test Pharmacy",
                    "lat": 30.001,
                    "lng": 31.001,
                    "address": "Test Street",
                    "primary_type": "pharmacy",
                    "business_status": "OPERATIONAL",  
                    "rating": 4.2,
                    "review_count": 50,
                }
            ],
        )

    # 3. Recorded Place Details response
    async def fake_place_details(place_id):
        return result(
            "place_details",
            "fake",
            {"place_id": place_id},
            {
                "place_id": place_id,
                "rating": 4.5,
                "review_count": 60,
                "reviews": [
                    {"rating": 5, "text": "Excellent service"}
                ],
            },
        )

    # 4. Recorded Serper response
    async def fake_search_en_ar(*args, **kwargs):
        return (
            [
                {
                    "url": "https://example.com/reviews",
                    "title": "Customer Reviews",
                    "snippet": "Customers mention good service.",
                    "date": None,
                }
            ],
            [],
        )

    # 5. Recorded page content
    async def fake_fetch_page(url, focus):
        return result(
            "read_page",
            "fake",
            {"url": url},
            "Customers report positive service.",
        )

    monkeypatch.setattr(agent, "competitor_radius", fake_radius)
    monkeypatch.setattr(
        places_tools, "places_nearby", fake_places_nearby
    )
    monkeypatch.setattr(agent, "place_details", fake_place_details)
    monkeypatch.setattr(
        reviews_tools, "search_en_ar", fake_search_en_ar
    )
    monkeypatch.setattr(
        reviews_tools, "fetch_page", fake_fetch_page
    )

    # 6. Fake LLM responses
    model = FakeModel(
        structured=ClassificationResponse(
            results=[
                ClassifiedBusiness(
                    place_id="place_1",
                    classifications=[
                        BusinessClassification(
                            business_type="pharmacy",
                            kind="direct",
                            confidence=0.95,
                            reason="Matches the target category.",
                            evidence=["Business name and Google type"],
                        )
                    ],
                )
            ]
        ),
        messages=iter([
            # Discovery: call Google Places tool
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_nearby_places",
                        "args": {
                            "google_type": "pharmacy",
                            "lat": 30.0,
                            "lng": 31.0,
                            "radius_m": 500,
                        },
                        "id": "places_1",
                    }
                ],
            ),
            AIMessage(content="Found one pharmacy."),

            # Reviews: search
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search",
                        "args": {
                            "en": "Test Pharmacy customer reviews Egypt",
                            "ar": "تقييمات صيدلية",
                        },
                        "id": "review_search_1",
                    }
                ],
            ),

            # Reviews: read the returned page
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "read_review_page",
                        "args": {
                            "source_id": "R1",
                            "focus": "customer feedback",
                        },
                        "id": "review_read_1",
                    }
                ],
            ),

            AIMessage(content="Customers report positive service [R1]."),
        ]),
    )

    graph = agent.build_competitor_graph(
        llm=model,
        discovery_prompt="Discover competitors.",
        classification_prompt="Classify competitors.",
        reviews_prompt="Research customer reviews.",
    )

    out = await graph.ainvoke({
        "site": {"lat": 30.0, "lng": 31.0},
        "business_types": ["pharmacy"],
    })

    # Radius
    assert out["search_radius_m"] == 1000

    # Discovery
    assert len(out["businesses"]) == 1
    assert out["businesses"][0]["place_id"] == "place_1"

    # Enrichment
    assert out["businesses"][0]["review_count"] == 60
    assert out["businesses"][0]["reviews"][0]["text"] == "Excellent service"

    # Classification
    assert out["classifications"][0]["place_id"] == "place_1"
    assert out["classifications"][0]["classifications"][0]["kind"] == "direct"
    # Inventory
    assert len(out["inventory"]) == 1
    assert out["inventory"][0]["classifications"][0]["business_type"] == "pharmacy"

    # Reviews
    assert len(out["review_research"]) == 1
    assert "positive service" in out["review_research"][0]["research"]
    assert out["review_research"][0]["source_ids"] == ["R1"]

    # Sources
    assert len(out["review_sources"]) == 1
    assert out["review_sources"][0]["url"] == "https://example.com/reviews"

    assert out["output"].by_business_type
    assert out["output"].by_business_type[0].business_type == "pharmacy"
    assert out["output"].by_business_type[0].competitors