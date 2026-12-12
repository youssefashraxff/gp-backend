"""Competitor analysis workflow.

radius -> (ask the expert if the radius is unknown) -> discovery -> enrichment -> classification
-> inventory -> (ask the expert about business types with no competitor) -> reviews -> output.
The two pauses are explained in escalation.py.
"""
import asyncio
from collections import Counter
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict
from datetime import UTC, date, datetime
from pydantic import BaseModel, Field
from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.types import Checkpointer

from app.phases.research.feedback import with_feedback, with_feedback_model
from app.shared.hitl.escalation import AnswerLookup, ExpertAnswer
from app.shared.llm import openrouter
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
from .config import CATEGORIES, CATEGORY_OF_TYPE, MAX_TOOL_CALLS
from .tools.places import build_places_tool
from .tools.radius import choose_radius, competitor_radius, computable_fact
from .reviews import make_reviews_node
from .escalation import (
    AREA_DENSITY,
    ESCALATOR,
    SITE_COORDINATES,
    answer_fact,
    ask,
    ask_missing_type,
    density_from_answer,
)

PROMPT_FILE = Path(__file__).parent / "prompts" / "analysis_v1.md"

class CompetitorInput(TypedDict):
    site: dict[str, Any]
    business_types: list[str]
    concept_id: NotRequired[str]  # keys the expert's answers; local runs may leave it out
    # The Supervisor's problems with the last answer, on a rerun only (feedback.feedback_for)
    supervisor_feedback: NotRequired[list[dict[str, Any]]]


class CompetitorState(TypedDict, total=False):
    concept_id: str
    site: dict[str, Any]
    business_types: list[str]
    supervisor_feedback: list[dict[str, Any]]
    search_radius_m: int | None
    businesses: list[dict[str, Any]]
    facts: list[Any]  # gp-schemas Facts; the expert's answers are added as "expert" facts
    radius_facts: list[Any]  # the radius and its inputs: the context the expert sees
    escalations: list[dict[str, Any]]  # every question the agent raised: {field, question, ...}
    radius_questions: list[dict[str, Any]]  # pause 1: why the radius is unknown
    to_ask: list[dict[str, Any]]  # queued for the expert by the Escalator: {field, escalation}
    search_issues: list[dict[str, Any]]  # problems of single Places searches (not questions)
    radius_log: list[dict[str, Any]]
    discovery_log: list[dict[str, Any]]
    details_log: list[dict[str, Any]]
    discovery_summary: str
    enrichment_issues: list[dict[str, Any]]
    classifications: list[dict[str, Any]]
    inventory: list[dict[str, Any]]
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
        questions = [
            ask(
                SITE_COORDINATES,
                "Can we confirm the site's coordinates?",
                "Competitor analysis cannot calculate a search radius without valid site latitude and longitude.",
                [
                    "I will send the coordinates",
                    "Check the site location data",
                ],
            )
        ]
        return {
            "search_radius_m": None,
            "facts": [],
            "radius_facts": [],
            "escalations": questions,
            "radius_questions": questions,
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
        "radius_facts": facts,
        "escalations": escalations,
        "radius_questions": escalations,
        "radius_log": log,
    }


def route_after_radius(state: CompetitorState) -> str:
    if state.get("search_radius_m") is not None:
        return "continue"
    return "ask" if state.get("radius_questions") else "stop"


def route_after_radius_answer(state: CompetitorState) -> str:
    return "stop" if state.get("search_radius_m") is None else "continue"


def radius_from_answers(
    state: CompetitorState, answers: list[ExpertAnswer]
) -> dict[str, Any]:
    """The expert's answers as facts and, when they name a density, the radius it gives.
    Coordinates given as free text are not parsed: the run then stops (no radius)."""
    update: dict[str, Any] = {
        "facts": state.get("facts", []) + [answer_fact(a) for a in answers],
    }
    for answer in answers:
        density = density_from_answer(answer.value) if answer.field == AREA_DENSITY else None
        if density is None:
            continue
        radius_m = choose_radius(density)
        radius_fact = computable_fact(
            label=(
                f"Maximum competitor search radius: {radius_m} m "
                f"(area density: {density}, from the expert's answer)."
            ),
            value={"density": density, "radius_m": radius_m, "radius_km": radius_m / 1000},
            source=f"choose_radius({answer.escalation_id})",
            retrieved_at=answer.answered_at,
        )
        update["search_radius_m"] = radius_m
        update["facts"] = update["facts"] + [radius_fact]
        update["radius_facts"] = state.get("radius_facts", []) + [radius_fact]
    return update


def make_radius_escalation_nodes(lookup: AnswerLookup | None):
    """Pause 1: decide (reuse an earlier answer, or queue) and ask, in two nodes: LangGraph
    re-runs the paused node from its first line, so nothing may come before ask()."""

    def decide_radius(state: CompetitorState) -> dict[str, Any]:
        reused, to_ask = ESCALATOR.decide(
            state.get("radius_questions", []),
            concept_id=concept_key(state),
            lookup=lookup,
        )
        return {**radius_from_answers(state, reused), "to_ask": to_ask}

    def ask_radius(state: CompetitorState) -> dict[str, Any]:
        answers = ESCALATOR.ask(state.get("to_ask", []))  # the graph pauses here
        return {**radius_from_answers(state, answers), "to_ask": []}

    return decide_radius, ask_radius


def missing_business_types(state: CompetitorState) -> list[str]:
    """The requested business types with no direct or substitute competitor."""
    found = {
        str(c.get("business_type", "")).casefold()
        for item in state.get("inventory", [])
        for c in item.get("classifications", [])
        if c.get("kind") in ("direct", "substitute")
    }
    return [t for t in state.get("business_types", []) if t.casefold() not in found]


NEAREST_SHOWN = 5


def nearest_places(state: CompetitorState) -> list[Any]:
    """The discovery facts of the NEAREST_SHOWN closest places found (any type)."""
    found = [
        f
        for f in state.get("facts", [])
        if isinstance(getattr(f, "value", None), dict)
        and "distance_from_site_m" in f.value
    ]
    found.sort(key=lambda f: f.value["distance_from_site_m"])
    return found[:NEAREST_SHOWN]


def make_type_escalation_nodes(lookup: AnswerLookup | None):
    """Pause 2 (spec 6.5): a requested business type with zero competitors. The expert sees
    the radius facts and the nearest places found, not every place and review collected."""

    def decide_types(state: CompetitorState) -> dict[str, Any]:
        questions = [
            ask_missing_type(t, state.get("search_radius_m") or 0, state.get("search_issues", []))
            for t in missing_business_types(state)
        ]
        reused, to_ask = ESCALATOR.decide(
            questions,
            concept_id=concept_key(state),
            context=state.get("radius_facts", []) + nearest_places(state),
            lookup=lookup,
        )
        return {
            "escalations": state.get("escalations", []) + questions,
            "facts": state.get("facts", []) + [answer_fact(a) for a in reused],
            "to_ask": to_ask,
        }

    def ask_types(state: CompetitorState) -> dict[str, Any]:
        answers = ESCALATOR.ask(state.get("to_ask", []))  # the graph pauses here
        return {"to_ask": [], "facts": state.get("facts", []) + [answer_fact(a) for a in answers]}

    return decide_types, ask_types


def route_after_enrichment(state: CompetitorState) -> str:
    """No business types: there is nothing to classify against, so the run keeps only the
    places found (general commercial-area mode of the discovery prompt) and skips
    classification, the business-type questions and the reviews."""
    return "classify" if state.get("business_types") else "places_only"


def route_to_expert(state: CompetitorState) -> str:
    return "ask" if state.get("to_ask") else "skip"


def concept_key(state: CompetitorState) -> str:
    """The concept the answers belong to. Local runs without one use the coordinates."""
    concept_id = state.get("concept_id")
    if concept_id:
        return concept_id
    site = state.get("site") or {}
    return f"local_{site.get('lat')}_{site.get('lng')}"


def category_fact(businesses: dict[str, dict[str, Any]]) -> Any:
    """How many places the search found per category (fixed order, then "other")."""
    counts = Counter(b.get("category", "other") for b in businesses.values())
    order = [c for c in [*CATEGORIES, "other"] if counts[c]]
    listed = ", ".join(f"{c} {counts[c]}" for c in order)
    return computable_fact(
        f"Places found by category: {listed}",
        {c: counts[c] for c in order},
        "category_fact()",
        datetime.now(UTC).isoformat(),
    )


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

        # The fixed sweep first: the same types every run, each over the whole radius.
        search = tools[0].coroutine
        assert search is not None
        await asyncio.gather(
            *(
                search(google_type=t, lat=site["lat"], lng=site["lng"], radius_m=radius)
                for t in CATEGORY_OF_TYPE
            )
        )

        agent = create_agent(
            llm,
            tools=tools,
            system_prompt=with_feedback(discovery_prompt, state.get("supervisor_feedback")),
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

These Google types were already searched over the whole radius: {sorted(CATEGORY_OF_TYPE)}.
Search only the other Table A types the target business types need, if any.
Do not repeat identical searches.
""")
            ]
        })

        messages = result.get("messages", [])
        discovery_facts.append(category_fact(businesses))

        return {
            "businesses": list(businesses.values()),
            "discovery_summary": (
                str(messages[-1].content) if messages else ""
            ),
            "discovery_log": run.log,
            # Problems of single searches: shown in the business-type question, not asked.
            "search_issues": state.get("search_issues", []) + escalations,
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


# Businesses per classification call. One call for every business found (about 200 around a
# New Cairo site, with their reviews) sent ~148k tokens and needed more than the model's 65k
# output tokens, so the whole phase failed (Ivoire East benchmark, 2026-12-11).
CLASSIFY_BATCH = 25
CLASSIFY_PARALLEL = 4
# What the classifier needs to judge a business; reviews and hours are left out.
CLASSIFY_FIELDS = ("place_id", "name", "primary_type", "types", "address")


def classification_batches(businesses: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """The businesses, trimmed to CLASSIFY_FIELDS, in batches of CLASSIFY_BATCH."""
    trimmed = [{k: b.get(k) for k in CLASSIFY_FIELDS} for b in businesses]
    return [trimmed[i : i + CLASSIFY_BATCH] for i in range(0, len(trimmed), CLASSIFY_BATCH)]


def make_classification_node(llm, classification_prompt: str):
    base_llm = llm

    async def classify(state: CompetitorState) -> dict[str, Any]:
        # On a rerun every classification call also gets the Supervisor's feedback.
        llm = with_feedback_model(base_llm, state.get("supervisor_feedback"))
        businesses = state.get("businesses", [])
        business_types = state.get("business_types", [])

        if not businesses or not business_types:
            return {"classifications": []}

        structured_llm = llm.with_structured_output(ClassificationResponse)
        limit = asyncio.Semaphore(CLASSIFY_PARALLEL)

        async def classify_batch(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
            async with limit:
                result = await structured_llm.ainvoke([
                    HumanMessage(content=f"""
{classification_prompt}

Target business types:
{business_types}

Businesses:
{batch}
""")
                ])
            return [item.model_dump() for item in result.results]

        results = await asyncio.gather(
            *(classify_batch(batch) for batch in classification_batches(businesses))
        )
        return {"classifications": [item for batch in results for item in batch]}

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
    *,
    lookup: AnswerLookup | None = None,
    checkpointer: Checkpointer = None,
):
    """`lookup`: finds answers the expert gave before, reused instead of asking again.
    `checkpointer`: needed to pause for the expert. Leave it None when this graph is a
    subgraph: it then uses the parent graph's checkpointer."""
    workflow = StateGraph(CompetitorState, input_schema=CompetitorInput)
    decide_radius, ask_radius = make_radius_escalation_nodes(lookup)
    decide_types, ask_types = make_type_escalation_nodes(lookup)

    workflow.add_node("radius", calculate_radius)
    workflow.add_node("decide_radius_escalations", decide_radius)
    workflow.add_node("ask_expert_radius", ask_radius)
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
    workflow.add_node("decide_type_escalations", decide_types)
    workflow.add_node("ask_expert_types", ask_types)
    workflow.add_node("reviews", make_reviews_node(llm, reviews_prompt))
    workflow.add_node("build_output", build_output_node)

    workflow.add_edge(START, "radius")
    workflow.add_conditional_edges(
        "radius",
        route_after_radius,
        {
            "stop": "build_output",
            "ask": "decide_radius_escalations",
            "continue": "discovery",
        },
    )
    # Pause 1: only when the radius is unknown. A density answer gives the radius.
    workflow.add_conditional_edges(
        "decide_radius_escalations",
        lambda state: "ask" if state.get("to_ask") else route_after_radius_answer(state),
        {
            "ask": "ask_expert_radius",
            "stop": "build_output",
            "continue": "discovery",
        },
    )
    workflow.add_conditional_edges(
        "ask_expert_radius",
        route_after_radius_answer,
        {
            "stop": "build_output",
            "continue": "discovery",
        },
    )
    workflow.add_edge("discovery", "enrichment")
    workflow.add_conditional_edges(
        "enrichment",
        route_after_enrichment,
        {
            "classify": "classification",
            "places_only": "build_output",
        },
    )
    workflow.add_edge("classification", "inventory")
    # Pause 2: one question per requested business type with no competitor (spec 6.5).
    workflow.add_edge("inventory", "decide_type_escalations")
    workflow.add_conditional_edges(
        "decide_type_escalations",
        route_to_expert,
        {
            "ask": "ask_expert_types",
            "skip": "reviews",
        },
    )
    workflow.add_edge("ask_expert_types", "reviews")
    workflow.add_edge("reviews", "build_output")
    workflow.add_edge("build_output", END)

    return workflow.compile(checkpointer=checkpointer)


def competitor_llm():
    """The model for discovery, classification and reviews (spec 6.5: cheap tier)."""
    return openrouter("anthropic/claude-haiku-5-5")


def create_competitor_analysis(
    llm=None,
    *,
    lookup: AnswerLookup | None = None,
    checkpointer: Checkpointer = None,
):
    """The competitor graph with its prompts, and a run() that normalizes the business types.
    To pause for the expert, pass a checkpointer here (or none inside a parent graph) and a
    config with a thread_id to run()."""
    discovery_prompt, classification_prompt, reviews_prompt = (
        load_prompt_sections()
    )

    graph = build_competitor_graph(
        llm=llm if llm is not None else competitor_llm(),
        discovery_prompt=discovery_prompt,
        classification_prompt=classification_prompt,
        reviews_prompt=reviews_prompt,
        lookup=lookup,
        checkpointer=checkpointer,
    )

    async def run(inputs: CompetitorInput, config: Any = None):
        original_types = inputs.get("business_types", [])
        normalized = normalize_business_types(original_types)
        return await graph.ainvoke(
            {**inputs, "business_types": normalized},
            config,
        )

    return run
