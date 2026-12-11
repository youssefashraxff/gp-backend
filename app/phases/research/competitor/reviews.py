
"""Research history, SWOT, and popular times for discovered competitors."""

import asyncio
import json
import re
from datetime import date
from typing import Any

from pydantic import BaseModel, Field

from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool

from app.shared.tools.read_page import read_page as fetch_page
from app.shared.tools.web_search import search_en_ar


LATIN = re.compile(r"[A-Za-z]")

EN_SITES = ["tripadvisor.com", "facebook.com", "instagram.com", "reddit.com"]
AR_SITES = ["facebook.com", "instagram.com", "tripadvisor.com"]


# Web research per competitor costs up to 3 searches (9 Serper queries), 3 page reads and
# several model calls. Around a dense site (about 200 places in New Cairo) researching every
# place one by one took hours (Ivoire East benchmark, 2026-12-11). Only the most-reviewed
# competitors of each business type are researched, several at a time.
REVIEW_TOP_PER_TYPE = 10
REVIEW_PARALLEL = 5


def businesses_to_research(state: Any) -> list[dict[str, Any]]:
    """The top REVIEW_TOP_PER_TYPE direct or substitute competitors of each business type, by
    number of Google reviews; without classifications, the top ones overall. Each place once."""

    def reviews(business: dict[str, Any]) -> int:
        return int(business.get("review_count") or 0)

    inventory = state.get("inventory") or []
    chosen: dict[str, dict[str, Any]] = {}
    by_type: dict[str, list[dict[str, Any]]] = {}
    for business in inventory:
        for item in business.get("classifications") or []:
            if item.get("kind") in ("direct", "substitute"):
                by_type.setdefault(str(item.get("business_type")), []).append(business)
    if by_type:
        for group in by_type.values():
            for business in sorted(group, key=reviews, reverse=True)[:REVIEW_TOP_PER_TYPE]:
                chosen.setdefault(str(business.get("place_id")), business)
        return list(chosen.values())
    everyone = sorted(state.get("businesses") or [], key=reviews, reverse=True)
    return everyone[:REVIEW_TOP_PER_TYPE]


class ResearchFinding(BaseModel):
    value: str
    source_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class CompetitorSWOT(BaseModel):
    strengths: list[ResearchFinding] = Field(default_factory=list)
    weaknesses: list[ResearchFinding] = Field(default_factory=list)
    opportunities: list[ResearchFinding] = Field(default_factory=list)
    threats: list[ResearchFinding] = Field(default_factory=list)


class CompetitorResearch(BaseModel):
    history: ResearchFinding
    popular_times: ResearchFinding
    swot: CompetitorSWOT


def make_reviews_node(llm, reviews_prompt: str):
    async def reviews_node(state: Any) -> dict[str, Any]:
        structured_llm = llm.with_structured_output(CompetitorResearch)
        limit = asyncio.Semaphore(REVIEW_PARALLEL)

        async def research_one(business: dict[str, Any]) -> tuple[dict[str, Any], list]:
            name = business.get("name", "Unknown business")
            place_id = business.get("place_id")
            location = business.get("address") or business.get("vicinity") or ""

            if not place_id:
                skipped = {
                    "place_id": None,
                    "business_name": name,
                    "research": "Research skipped: missing place_id.",
                    "structured_research": None,
                    "source_ids": [],
                }
                return skipped, []

            known_sources: dict[str, dict[str, Any]] = {}
            page_cache: dict[str, str] = {}
            next_id = [1]

            @tool(response_format="content_and_artifact", parse_docstring=True)
            async def search(en: str, ar: str):
                """Search for competitor information in Egypt.

                Args:
                    en: Short English Google search query.
                    ar: The same query written in Arabic script only.
                """
                if LATIN.search(ar):
                    return (
                        "Rewrite the Arabic query using Arabic script only.",
                        [],
                    )

                pages, errors = await search_en_ar(
                    en,
                    ar,
                    en_sites=EN_SITES,
                    ar_sites=AR_SITES,
                    months=24,
                )

                results = []
                for page in pages:
                    source = {
                        "id": f"R{next_id[0]}",
                        **page,
                    }
                    next_id[0] += 1
                    known_sources[source["id"]] = source
                    results.append(source)

                content = (
                    json.dumps(results, ensure_ascii=False)
                    if results
                    else "; ".join(errors) or "No results found."
                )
                return content, results

            @tool(parse_docstring=True)
            async def read_review_page(source_id: str, focus: str) -> str:
                """Read a source page for relevant competitor information.

                Args:
                    source_id: A source ID returned by search, such as R1.
                    focus: What information to look for.
                """
                source = known_sources.get(source_id)
                if not source:
                    return f"Unknown source ID: {source_id}"

                cache_key = f"{source['url']}#{focus}"

                if cache_key not in page_cache:
                    page = await fetch_page(source["url"], focus)
                    source.setdefault("read", []).append({
                        "focus": focus,
                        "ok": bool(page.data),
                    })

                    page_cache[cache_key] = (
                        f"[{source_id}] {page.data}"
                        if page.data
                        else (
                            f"[{source_id}] "
                            f"{page.error or 'No relevant text found. Keep the snippet.'}"
                        )
                    )

                return page_cache[cache_key]

            agent = create_agent(
                llm,
                tools=[search, read_review_page],
                middleware=[
                    ToolCallLimitMiddleware(
                        tool_name="search",
                        run_limit=3,
                        exit_behavior="continue",
                    ),
                    ToolCallLimitMiddleware(
                        tool_name="read_review_page",
                        run_limit=3,
                        exit_behavior="continue",
                    ),
                ],
            )

            task = (
                f"{reviews_prompt}\n\n"
                f"Research this competitor:\n"
                f"Name: {name}\n"
                f"Location: {location}\n"
                f"Place ID: {place_id}\n"
                f"Today: {date.today().isoformat()}\n\n"
                "Use the search and page-reading tools. Focus only on "
                "history, popular times, and SWOT. Cite findings using "
                "source IDs. Do not invent information."
            )

            async with limit:
                result = await agent.ainvoke({
                    "messages": [HumanMessage(content=task)]
                })

            research_text = (
                str(result["messages"][-1].content)
                if result.get("messages")
                else ""
            )

            async with limit:
                structured_research = await structured_llm.ainvoke(
                    f"""
                    Convert the competitor research below into the required
                    structured format.

                    Competitor: {name}
                    Location: {location}

                    Research:
                    {research_text}

                    Available sources:
                    {json.dumps(list(known_sources.values()), ensure_ascii=False)}

                    Rules:
                    - Use only findings supported by the research and sources.
                    - Use only the provided source IDs.
                    - Include source IDs for every supported finding.
                    - Never invent facts, dates, or source IDs.
                    - If history or popular times are unavailable, say so
                      explicitly, use an empty source_ids list, and set
                      confidence to 0.
                    - Do not invent SWOT findings. Leave unsupported SWOT
                      categories empty.
                    """
                )

            sources = []
            for message in result["messages"]:
                if isinstance(message, ToolMessage) and message.artifact:
                    sources.extend(message.artifact)

            review = {
                "place_id": place_id,
                "business_name": name,
                "research": research_text,
                "structured_research": structured_research.model_dump(),
                "source_ids": list(dict.fromkeys(
                    source["id"] for source in sources if source.get("id")
                )),
            }
            return review, sources

        done = await asyncio.gather(
            *(research_one(business) for business in businesses_to_research(state))
        )
        reviews = [review for review, _ in done]
        all_sources = [source for _, sources in done for source in sources]

        return {
            "review_research": reviews,
            "review_sources": all_sources,
        }

    return reviews_node
