
"""Research customer reviews and reputation for discovered competitors."""

import json
import re
from datetime import date
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool

from app.shared.tools.read_page import read_page as fetch_page
from app.shared.tools.web_search import search_en_ar

LATIN = re.compile(r"[A-Za-z]")

EN_SITES = ["tripadvisor.com", "facebook.com", "instagram.com", "reddit.com"]
AR_SITES = ["facebook.com", "instagram.com", "tripadvisor.com"]


def make_reviews_node(llm, reviews_prompt: str):
    async def reviews_node(state: Any) -> dict[str, Any]:
        reviews = []
        all_sources = []

        for business in state.get("businesses", []):
            name = business.get("name", "Unknown business")
            place_id = business.get("place_id")
            location = business.get("address") or business.get("vicinity") or ""

            if not place_id:
                reviews.append({
                    "place_id": None,
                    "business_name": name,
                    "research": "Review research skipped: missing place_id.",
                    "source_ids": [],
                })
                continue

            known_sources: dict[str, dict[str, Any]] = {}
            page_cache: dict[str, str] = {}
            next_id = [1]

            @tool(response_format="content_and_artifact", parse_docstring=True)
            async def search(en: str, ar: str):
                """Search for customer reviews and reputation in Egypt.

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
                """Read a review page when its search snippet needs more detail.

                Args:
                    source_id: A source ID returned by search, such as R1.
                    focus: What review information to look for.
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
                "Use the search and page-reading tools. Cite findings using "
                "source IDs. Distinguish actual customer feedback from "
                "promotional content. If evidence is unavailable, say so; "
                "do not invent reviews, ratings, or dates."
            )

            result = await agent.ainvoke({
                "messages": [HumanMessage(content=task)]
            })

            sources = []
            for message in result["messages"]:
                if isinstance(message, ToolMessage) and message.artifact:
                    sources.extend(message.artifact)

            all_sources.extend(sources)

            reviews.append({
                "place_id": place_id,
                "business_name": name,
                "research": (
                    str(result["messages"][-1].content)
                    if result.get("messages")
                    else ""
                ),
                "source_ids": list(dict.fromkeys(
                    source["id"] for source in sources if source.get("id")
                )),
            })

        return {
            "review_research": reviews,
            "review_sources": all_sources,
        }

    return reviews_node
