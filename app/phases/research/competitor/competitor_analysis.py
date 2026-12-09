"""Competitor analysis workflow."""
import asyncio
from pathlib import Path
from typing import Any, Literal, TypedDict
from datetime import date
from pydantic import BaseModel, Field
from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, START, END

from app.shared.tools.base import ToolRun
from app.shared.tools.places import place_details
from app.shared.schemas_generated.research_result_schema import (
    CompetitorsOutput,
    CompetitorsForType,
    Competitor,
    Place,
    SourcedValue,
    Swot,
    Kind5,
    Method,
    Kind,
)
from .config import MAX_TOOL_CALLS
from .tools.places import build_places_tool
from .tools.radius import competitor_radius, ask
from .reviews import make_reviews_node
from .review_selection import review_selection_node

PROMPT_FILE = Path(__file__).parent / "prompts" / "analysis_v1.md"

class CompetitorInput(TypedDict):
    site: dict[str, Any]
    business_types: list[str]


class CompetitorState(TypedDict, total=False):
    site: dict[str, Any]
    business_types: list[str]
    search_radius_m: int | None
    businesses: list[dict[str, Any]]
    facts: list[Any]
    escalations: list[dict[str, Any]]
    radius_log: list[dict[str, Any]]
    discovery_log: list[dict[str, Any]]
    details_log: list[dict[str, Any]]
    discovery_summary: str
    enrichment_issues: list[dict[str, Any]]
    classifications: list[dict[str, Any]]
    inventory: list[dict[str, Any]]
    review_candidates: list[dict[str, Any]]
    review_selection_summary: dict[str, int]
    review_research: list[dict[str, Any]]
    review_sources: list[dict[str, Any]]
    output: CompetitorsOutput


class BusinessClassification(BaseModel):
    business_type: str
    kind: Literal["direct", "substitute", "uncertain"]
    confidence: float = Field(ge=0, le=1)
    reason: str
    evidence: list[str]

class ClassifiedBusiness(BaseModel):
    place_id: str
    classifications: list[BusinessClassification]


class ClassificationResponse(BaseModel):
    results: list[ClassifiedBusiness]


def load_prompt_sections() -> tuple[str, str, str]:
    content = PROMPT_FILE.read_text(encoding="utf-8")
    headings = ["## 2. Classification", "## 3. Reviews"]

    for heading in headings:
        if heading not in content:
            raise ValueError(f"Missing prompt section: {heading}")

    discovery, remaining = content.split(headings[0], 1)
    classification, reviews = remaining.split(headings[1], 1)

    return (
        discovery.strip(),
        f"{headings[0]}\n{classification}".strip(),
        f"{headings[1]}\n{reviews}".strip(),
    )


def normalize_business_types(business_types: list[str]) -> list[str]:
    """Normalize whitespace and remove duplicates without restricting categories."""
    normalized = []
    seen = set()

    for business_type in business_types:
        cleaned = business_type.strip()
        key = cleaned.casefold()

        if cleaned and key not in seen:
            normalized.append(cleaned)
            seen.add(key)

    return normalized


async def calculate_radius(state: CompetitorState) -> dict[str, Any]:
    site = state.get("site")

    if not site or site.get("lat") is None or site.get("lng") is None:
        return {
            "search_radius_m": None,
            "facts": [],
            "escalations": [
                ask(
                    "Can we confirm the site's coordinates?",
                    "Competitor analysis cannot calculate a search radius without valid site latitude and longitude.",
                    [
                        "Provide valid site coordinates",
                        "Check the site location data",
                    ],
                )
            ],
            "radius_log": [],
        }

    run = ToolRun()
    radius_m, facts, escalations, log = await competitor_radius(
        lat=site["lat"],
        lng=site["lng"],
        run=run,
    )

    return {
        "search_radius_m": radius_m,
        "facts": facts,
        "escalations": escalations,
        "radius_log": log,
    }


def route_after_radius(state: CompetitorState) -> str:
    return "stop" if state.get("search_radius_m") is None else "continue"



def make_discovery_node(llm, discovery_prompt: str):
    async def discover(state: CompetitorState) -> dict[str, Any]:
        site = state.get("site")
        radius = state.get("search_radius_m")
        business_types = state.get("business_types", [])

        # 1. Validate the site and search radius.
        if not site or radius is None:
            return {
                "businesses": [],
                "discovery_summary": (
                    "Discovery skipped because site coordinates "
                    "or search radius are unavailable."
                ),
                "discovery_log": [],
                "facts": state.get("facts", []),
            }

        # 2. Prepare the Google Places tools.
        run = ToolRun()

        tools, businesses, escalations, discovery_facts = build_places_tool(
            site_lat=site["lat"],
            site_lng=site["lng"],
            max_radius_m=radius,
            run=run,
        )

        # 3. Create the discovery agent.
        agent = create_agent(
            llm,
            tools=tools,
            system_prompt=discovery_prompt,
            middleware=[
                ToolCallLimitMiddleware(
                    run_limit=MAX_TOOL_CALLS,
                    exit_behavior="continue",
                )
            ],
        )

        # 4. Choose the discovery mode.
        if business_types:
            discovery_instruction = f"""
MODE: SPECIFIC BUSINESS DISCOVERY

The user requested these business types:
{business_types}

Find existing businesses matching the requested types.
Search for each relevant business type using the available tools.
Do not search for unrelated categories.
"""
        else:
            discovery_instruction = """
MODE: GENERAL COMMERCIAL AREA DISCOVERY

The user did not specify business types.

Your task is to discover the existing commercial environment
around the site.

Do not ask the user to provide business types.
Do not stop discovery because the business types list is empty.

Search for a diverse range of existing commercial categories,
including:

- Restaurants and cafes
- Fast food and takeaway
- Supermarkets and grocery stores
- Retail shops and shopping centres
- Pharmacies and healthcare services
- Gyms and sports facilities
- Education and childcare
- Beauty salons and personal care
- Entertainment and leisure
- Other relevant commercial services

Use the available Google Places tools to discover businesses
within the maximum search radius.
"""

        # 5. Ask the agent to discover businesses.
        result = await agent.ainvoke({
            "messages": [
                HumanMessage(content=f"""
Site: {site}

Maximum search radius: {radius} meters.

{discovery_instruction}

Discovery rules:
- Use the available Google Places tools.
- Do not repeat identical searches.
- Keep searches within the maximum search radius.
- If a search is capped, split the remaining area into
  smaller, different search circles.
- Do not invent businesses or search results.
""")
            ]
        })

        # 6. Extract the agent's final response.
        messages = result.get("messages", [])

        summary = (
            str(messages[-1].content) if messages else ""
        )

        # 7. Return the discovery results to the graph state.
        return {
            "businesses": list(businesses.values()),
            "discovery_summary": summary,
            "discovery_log": run.log,
            "escalations": state.get("escalations", []) + escalations,
            "facts": state.get("facts", []) + discovery_facts,
        }

    return discover


async def enrich_businesses(state: CompetitorState) -> dict[str, Any]:
    """Retrieve Place Details concurrently and attach its review records."""
    businesses = state.get("businesses", [])
    run = ToolRun()

    valid_businesses = []
    issues = []

    for business in businesses:
        if not business.get("place_id"):
            issues.append({
                "business": business.get("name"),
                "reason": "Missing place_id; Place Details could not be retrieved.",
            })
        else:
            valid_businesses.append(business)

    async def get_details(business: dict[str, Any]):
        return await run.call(
            place_details,
            place_id=business["place_id"],
        )

    # The shared provider tool applies its own concurrency throttle.
    results = await asyncio.gather(
        *(get_details(business) for business in valid_businesses)
    )

    enriched = []
    new_facts = []

    for business, details_result in zip(valid_businesses, results):
        if (
            details_result.status != "ok"
            or not isinstance(details_result.data, dict)
        ):
            issues.append({
                "business": business.get("name"),
                "reason": (
                    details_result.error
                    or "Place Details were unavailable."
                ),
            })
            enriched.append(business)
            continue

        details = {
            key: value
            for key, value in details_result.data.items()
            if value is not None
        }

        reviews = []
        for review in details.get("reviews", []):
            review_record = {
                "text": review.get("text"),
                "rating": review.get("rating"),
                "date": review.get("published_at"),
                "source": details_result.source,
            }
            reviews.append(review_record)

            # Keep the original review fields and their API provenance.
            if (
                review_record["text"]
                or review_record["rating"] is not None
                or review_record["date"]
            ):
                new_facts.append(
                    details_result.fact(
                        label=f"Customer review for {business.get('name') or business['place_id']}.",
                        value=review_record,
                    )
                )

        enriched_business = {
            **business,
            **details,
            "reviews": reviews,
        }
        enriched.append(enriched_business)

        new_facts.append(
            details_result.fact(
                label=f"Place details retrieved for {business.get('name') or business['place_id']}.",
                value={
                    "place_id": business["place_id"],
                    "business_status": details.get("business_status"),
                    "rating": details.get("rating"),
                    "review_count": details.get("review_count"),
                    "price_level": details.get("price_level"),
                    "opening_hours": details.get("opening_hours"),
                },
            )
        )

    return {
        "businesses": enriched,
        "enrichment_issues": issues,
        "details_log": run.log,
        "facts": state.get("facts", []) + new_facts,
    }


def make_classification_node(llm, classification_prompt: str):
    async def classify(state: CompetitorState) -> dict[str, Any]:
        businesses = state.get("businesses", [])
        business_types = state.get("business_types", [])

        if not businesses or not business_types:
            return {"classifications": []}

        structured_llm = llm.with_structured_output(ClassificationResponse)

        result = await structured_llm.ainvoke([
            HumanMessage(content=f"""
{classification_prompt}

Target business types:
{business_types}

Businesses:
{businesses}
""")
        ])

        return {
            "classifications": [
                item.model_dump()
                for item in result.results
            ]
        }

    return classify

async def build_inventory_node(state: CompetitorState) -> dict[str, Any]:
    classifications = {
        item["place_id"]: item.get("classifications", [])
        for item in state.get("classifications", [])
        if item.get("place_id")
    }

    inventory = [
        {
            **business,
            "classifications": classifications.get(
                business.get("place_id"), []
            ),
        }
        for business in state.get("businesses", [])
    ]

    return {"inventory": inventory}


async def build_output_node(state: CompetitorState) -> dict[str, Any]:
    """Build the schema-compliant competitor research output."""
    businesses = state.get("businesses", [])
    inventory = state.get("inventory", [])
    review_research = state.get("review_research", [])
    review_sources = state.get("review_sources", [])

    today = date.today()

    source_map = {
        source.get("id"): source
        for source in review_sources
        if source.get("id")
    }

    business_map = {
        business.get("place_id"): business
        for business in businesses
        if business.get("place_id")
    }

    review_map = {
        review.get("place_id"): review
        for review in review_research
        if review.get("place_id")
    }

    def make_value(
        value: Any,
        source: str,
        method: Method,
        confidence: float,
        kind: Kind,
    ) -> SourcedValue:
        return SourcedValue(
            value=value,
            source=source,
            retrieved_at=today,
            method=method,
            confidence=max(0.0, min(1.0, confidence)),
            kind=kind,
        )

    def unavailable(label: str) -> SourcedValue:
        return make_value(
            value=f"{label} not available from collected evidence.",
            source="expert",
            method=Method.expert_answer,
            confidence=0.0,
            kind=Kind.assumption,
        )

    def research_value(
        finding: dict[str, Any] | None,
        default_label: str,
    ) -> SourcedValue:
        if not finding:
            return unavailable(default_label)

        value = finding.get("value")
        source_ids = finding.get("source_ids", [])
        confidence = finding.get("confidence", 0.0)

        source = next(
            (
                source_map[source_id].get("url")
                for source_id in source_ids
                if source_id in source_map
                and source_map[source_id].get("url")
            ),
            None,
        )

        if not source or not value or not source_ids:
            return unavailable(default_label)

        return make_value(
            value=value,
            source=source,
            method=Method.web_search,
            confidence=confidence,
            kind=Kind.fact,
        )

    def make_swot(research: dict[str, Any]) -> Swot:
        swot_data = research.get("swot") or {}

        def convert_findings(items: list[dict[str, Any]]) -> list[SourcedValue]:
            return [
                research_value(item, "SWOT finding")
                for item in items
                if item.get("value")
                and item.get("source_ids")
            ]

        return Swot(
            strengths=convert_findings(swot_data.get("strengths", [])),
            weaknesses=convert_findings(swot_data.get("weaknesses", [])),
            opportunities=convert_findings(swot_data.get("opportunities", [])),
            threats=convert_findings(swot_data.get("threats", [])),
        )

    grouped: dict[str, list[Competitor]] = {}

    for item in inventory:
        place_id = item.get("place_id")
        business = business_map.get(place_id, item)

        name = business.get("name") or "Unknown business"
        lat = business.get("lat")
        lng = business.get("lng")

        if lat is None or lng is None:
            continue

        review = review_map.get(place_id, {})
        research = review.get("structured_research") or {}

        place_url = (
            f"https://www.google.com/maps/search/?api=1"
            f"&query_place_id={place_id}"
        )

        rating = business.get("rating")
        price_level = business.get("price_level")
        review_count = business.get("review_count")

        rating_value = (
            make_value(
                rating,
                place_url,
                Method.google_places,
                1.0,
                Kind.fact,
            )
            if rating is not None
            else unavailable("Rating")
        )

        price_level_value = (
            make_value(
                price_level,
                place_url,
                Method.google_places,
                1.0,
                Kind.fact,
            )
            if price_level is not None
            else None
        )

        count_value = (
            make_value(
                review_count,
                place_url,
                Method.google_places,
                1.0,
                Kind.fact,
            )
            if review_count is not None
            else unavailable("Review count")
        )

        for classification in item.get("classifications", []):
            kind = classification.get("kind")

            if kind not in ("direct", "substitute"):
                continue

            business_type = classification.get(
                "business_type", "unknown"
            )

            competitor = Competitor(
                name=name,
                kind=Kind5(kind),
                location=Place(
                    lat=lat,
                    lng=lng,
                    address=business.get("address"),
                ),
                rating=rating_value,
                price_level=price_level_value,
                review_count=count_value,
                review_themes=[],
                popular_times=research_value(
                    research.get("popular_times"),
                    "Popular times",
                ),
                 promise=unavailable("Promise"),
                 history=research_value(
                    research.get("history"),
                    "Business history",
                ),
                barriers=[],
                swot=make_swot(research),
            )

            grouped.setdefault(business_type, []).append(competitor)

    by_business_type = [
        CompetitorsForType(
            business_type=business_type,
            competitors=competitors,
        )
        for business_type, competitors in sorted(grouped.items())
    ]

    output = CompetitorsOutput(
        by_business_type=by_business_type,
    )

    return {"output": output}


def build_competitor_graph(
    llm,
    discovery_prompt: str,
    classification_prompt: str,
    reviews_prompt: str,
):
    workflow = StateGraph(CompetitorState)

    workflow.add_node("radius", calculate_radius)
    workflow.add_node(
        "discovery",
        make_discovery_node(llm, discovery_prompt),
    )
    workflow.add_node("enrichment", enrich_businesses)
    workflow.add_node(
        "classification",
        make_classification_node(llm, classification_prompt),
    )
    workflow.add_node("inventory", build_inventory_node)
    workflow.add_node("review_selection", review_selection_node)
    workflow.add_node("reviews", make_reviews_node(llm, reviews_prompt))
    workflow.add_node("build_output", build_output_node)

    workflow.add_edge(START, "radius")
    workflow.add_conditional_edges(
        "radius",
        route_after_radius,
        {
            "stop": "build_output",
            "continue": "discovery",
        },
    )
    workflow.add_edge("discovery", "enrichment")
    workflow.add_edge("enrichment", "classification")
    workflow.add_edge("classification", "inventory")
    workflow.add_edge("inventory", "review_selection")
    workflow.add_edge("review_selection", "reviews")
    workflow.add_edge("reviews", "build_output")
    workflow.add_edge("build_output", END)

    return workflow.compile()


def create_competitor_analysis(llm):
    discovery_prompt, classification_prompt, reviews_prompt = (
        load_prompt_sections()
    )

    graph = build_competitor_graph(
        llm=llm,
        discovery_prompt=discovery_prompt,
        classification_prompt=classification_prompt,
        reviews_prompt=reviews_prompt,
    )

    async def run(inputs: CompetitorInput):
        original_types = inputs.get("business_types", [])
        normalized = normalize_business_types(original_types)
        result = await graph.ainvoke({
            **inputs,
            "business_types": normalized,
        })


        return result
    return run

