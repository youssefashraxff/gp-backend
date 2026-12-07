
from pathlib import Path
from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field
from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, START, END

from app.shared.tools.base import ToolRun
from app.shared.tools.places import place_details

from .tools.config import BUSINESS_CATEGORIES, MAX_TOOL_CALLS
from .tools.places import build_places_tool
from .tools.radius import competitor_radius
from .tools.inventory import build_inventory
from .tools.reviews import make_reviews_node


PROMPT_FILE = Path(__file__).parent / "prompts" / "analysis_v1.md"


class CompetitorInput(TypedDict):
    site: dict[str, Any]
    business_types: list[str]


class CompetitorState(TypedDict, total=False):
    site: dict[str, Any]
    business_types: list[str]

    search_radius_m: int | None
    businesses: list[dict[str, Any]]

    facts: list
    escalations: list

    radius_log: list
    discovery_log: list
    details_log: list

    discovery_summary: str
    enrichment_issues: list
    classifications: list[dict[str, Any]]
    inventory: list[dict[str, Any]]

    review_research: list[dict[str, Any]]
    review_sources: list[dict[str, Any]]


class BusinessClassification(BaseModel):
    business_type: str
    status: Literal["relevant", "not_relevant", "uncertain"]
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

    headings = [
        "## 2. Classification",
        "## 3. Reviews",
    ]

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
    categories = set(BUSINESS_CATEGORIES)

    aliases = {
        "padel": "padel courts",
        "arcade": "arcade / kids activities",
        "kids activities": "arcade / kids activities",
    }

    normalized = []

    for business_type in business_types:
        key = business_type.strip().lower()
        key = aliases.get(key, key)

        if key in categories and key not in normalized:
            normalized.append(key)

    return normalized

# OSM density measurement
DENSITY_PROBE_RADIUS_M = 7000
DENSE_MIN = 50
SUBURBAN_MIN = 15

# Maximum competitor search radius based on area density
RADIUS_BY_DENSITY_M = {
    "dense": 2000,
    "suburban": 4000,
    "sparse": 6000,
}

# Discovery limits
MAX_PLACES_PER_SEARCH = 20
MAX_TOOL_CALLS = 30
MIN_SEARCH_RADIUS_M = 100
MAX_SEARCH_RADIUS_M = 50000


async def calculate_radius(state: CompetitorState) -> dict:
    site = state["site"]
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

    async def discover(state: CompetitorState) -> dict:
        site = state["site"]
        radius = state.get("search_radius_m")

        if radius is None:
            return {
                "businesses": [],
                "discovery_summary": "Discovery skipped: search radius unavailable.",
                "discovery_log": [],
            }

        run = ToolRun()

        tools, businesses, escalations = build_places_tool(
            site_lat=site["lat"],
            site_lng=site["lng"],
            max_radius_m=radius,
            run=run,
        )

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

        result = await agent.ainvoke({
            "messages": [
                HumanMessage(content=f"""
Site: {site}
Target business types: {state.get("business_types", [])}
Maximum search radius: {radius} meters.

Discover businesses around this site.
""")
            ]
        })

        messages = result["messages"]

        return {
            "businesses": list(businesses.values()),
            "discovery_summary": messages[-1].content if messages else "",
            "discovery_log": run.log,
            "escalations": state.get("escalations", []) + escalations,
        }

    return discover


async def enrich_businesses(state: CompetitorState) -> dict:
    run = ToolRun()
    enriched = []
    issues = []

    for business in state.get("businesses", []):
        place_id = business.get("place_id")

        if not place_id:
            enriched.append(business)
            issues.append({
                "business": business.get("name"),
                "reason": "Missing place_id.",
            })
            continue

        result = await run.call(place_details, place_id=place_id)

        if result.status != "ok" or not isinstance(result.data, dict):
            enriched.append(business)
            issues.append({
                "business": business.get("name"),
                "reason": result.error or "Place details unavailable.",
            })
            continue

        details = {
            key: value
            for key, value in result.data.items()
            if value is not None
        }

        enriched.append({**business, **details})

    return {
        "businesses": enriched,
        "enrichment_issues": issues,
        "details_log": run.log,
    }


def make_classification_node(llm, classification_prompt: str):

    async def classify(state: CompetitorState) -> dict:
        businesses = state.get("businesses", [])
        business_types = state.get("business_types", [])

        if not businesses or not business_types:
            return {"classifications": []}

        structured_llm = llm.with_structured_output(
            ClassificationResponse
        )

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


async def build_inventory_node(state: CompetitorState) -> dict:
    inventory = build_inventory(
        businesses=state.get("businesses", []),
        classifications=state.get("classifications", []),
    )

    return {"inventory": inventory}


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
    workflow.add_node(
        "reviews",
        make_reviews_node(llm, reviews_prompt),
    )

    workflow.add_edge(START, "radius")
    workflow.add_conditional_edges(
        "radius",
        route_after_radius,
        {
            "stop": END,
            "continue": "discovery",
        },
    )
    workflow.add_edge("discovery", "enrichment")
    workflow.add_edge("enrichment", "classification")
    workflow.add_edge("classification", "inventory")
    workflow.add_edge("inventory", "reviews")
    workflow.add_edge("reviews", END)

    return workflow.compile()


# ENTRY POINT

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

        valid_inputs = set(BUSINESS_CATEGORIES) | {
            "padel",
            "arcade",
            "kids activities",
        }

        unsupported = [
            item for item in original_types
            if item.strip().lower() not in valid_inputs
        ]

        result = await graph.ainvoke({
            **inputs,
            "business_types": normalized,
        })

        if unsupported:
            result.setdefault("escalations", []).extend([
                {
                    "question": f"How should we research {item}?",
                    "reason": f"Unsupported business category: {item}.",
                    "choices": [
                        "Map to an existing category",
                        "Use another data source",
                        "Confirm manually",
                    ],
                }
                for item in unsupported
            ])

        return result
    return run