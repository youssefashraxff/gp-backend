"""Competitor analysis workflow."""
import asyncio
from pathlib import Path
from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field
from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, START, END

from app.shared.tools.base import ToolRun
from app.shared.tools.places import place_details
from app.shared.schemas_generated.research_output_schema import (
    AgentOutput,
    Fact as OutputFact,
)
from .tools.config import BUSINESS_CATEGORIES, MAX_TOOL_CALLS
from .tools.places import build_places_tool
from .tools.radius import competitor_radius, ask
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
    facts: list[Any]
    escalations: list[dict[str, Any]]
    radius_log: list[dict[str, Any]]
    discovery_log: list[dict[str, Any]]
    details_log: list[dict[str, Any]]
    discovery_summary: str
    enrichment_issues: list[dict[str, Any]]
    classifications: list[dict[str, Any]]
    inventory: list[dict[str, Any]]
    review_research: list[dict[str, Any]]
    review_sources: list[dict[str, Any]]
    output: AgentOutput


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
    """Normalize names and aliases once, before the agent starts searching."""
    aliases = {
        "padel": "padel courts",
        "arcade": "arcade / kids activities",
        "kids activities": "arcade / kids activities",
    }

    normalized = []

    for business_type in business_types:
        key = business_type.strip().lower()
        key = aliases.get(key, key)

        if key in BUSINESS_CATEGORIES and key not in normalized:
            normalized.append(key)

    return normalized


def unsupported_business_types(business_types: list[str]) -> list[str]:
    """Return requested types that cannot be mapped to a configured category."""
    aliases = {
        "padel",
        "arcade",
        "kids activities",
    }
    valid = set(BUSINESS_CATEGORIES) | aliases

    return [
        item
        for item in business_types
        if item.strip().lower() not in valid
    ]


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

        if not site or radius is None:
            return {
                "businesses": [],
                "discovery_summary": "Discovery skipped because site coordinates or search radius are unavailable.",
                "discovery_log": [],
                "facts": state.get("facts", []),
            }

        run = ToolRun()

        tools, businesses, escalations, discovery_facts = build_places_tool(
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
Do not repeat identical searches. If a search is capped, split the
remaining area into smaller, different search circles.
""")
            ]
        })

        messages = result.get("messages", [])

        return {
            "businesses": list(businesses.values()),
            "discovery_summary": (
                str(messages[-1].content) if messages else ""
            ),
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
    inventory = build_inventory(
        businesses=state.get("businesses", []),
        classifications=state.get("classifications", []),
    )
    return {"inventory": inventory}


async def build_output_node(state: CompetitorState) -> dict[str, Any]:
    """Build a deterministic summary. No LLM is used for this step."""
    businesses = state.get("businesses", [])
    radius = state.get("search_radius_m")
    facts = state.get("facts", [])

    groups: dict[str, int] = {}
    for business in businesses:
        group = business.get("discovered_with_type") or "unclassified"
        groups[group] = groups.get(group, 0) + 1

    if radius is None:
        summary = (
            "Competitor discovery could not be completed because "
            "a search radius was not established."
        )
    elif not businesses:
        summary = (
            f"The selected competitor search radius was {radius} m. "
            "No businesses were verified by the searches performed."
        )
    else:
        group_summary = ", ".join(
            f"{name}: {count}"
            for name, count in sorted(groups.items())
        )
        summary = (
            f"The selected competitor search radius was {radius} m. "
            f"{len(businesses)} unique businesses were discovered. "
            f"Results by searched category: {group_summary}."
        )

    output_facts = [
        OutputFact.model_validate(
            fact.model_dump() if hasattr(fact, "model_dump") else fact
        )
        for fact in facts
    ]

    output = AgentOutput(
        summary=summary,
        facts=output_facts,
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
    workflow.add_edge("inventory", "reviews")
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
        unsupported = unsupported_business_types(original_types)

        result = await graph.ainvoke({
            **inputs,
            "business_types": normalized,
        })

        if unsupported:
            result.setdefault("escalations", []).extend([
                ask(
                    f"How should we research {item}?",
                    f"Unsupported business category: {item}.",
                    [
                        "Map to an existing category",
                        "Use another data source",
                        "Confirm manually",
                    ],
                )
                for item in unsupported
            ])

        return result

    return run
