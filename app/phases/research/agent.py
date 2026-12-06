"""Generic planning-pattern agent: plan -> solve each subproblem in order -> synthesize.

Not tied to any research agent yet; models are fixed: Haiku plans and solves (with web
search), Hydrogen synthesizes.
"""

import asyncio
import json
import operator
import re
from datetime import date
from pathlib import Path
from typing import Annotated, Literal, TypedDict
from urllib.parse import urlsplit

import httpx

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain_core.tools import tool


from app.shared.settings import settings
from app.shared.tools.read_page import read_page as fetch_page
from app.shared.tools.web_search import web_search

MAX_SUBPROBLEMS = 7  # 14 non-expert items in checklist_v4, at most 2 per subproblem
PROMPTS = Path(__file__).parent / "prompts"
# X2 search decision (serper_v5): per checklist group, the Arabic and English site lists.
SEARCH_SITES = json.loads((Path(__file__).parent / "search_sites.json").read_text("utf-8"))[
    "groups"
]
Group = Literal[
    "strategy_fit", "market_division", "area_projects", "demand_seasonality", "supply", "prices"
]
LATIN = re.compile(r"[A-Za-z]")


def page_key(url: str) -> str:
    """Two URLs are the same page when host (without www.) and path match; scheme, query
    and fragment are ignored (as experiments/tools/web_search/merge.py normalize_url)."""
    parts = urlsplit(url.strip())
    return (parts.hostname or "").lower().removeprefix("www.") + parts.path.rstrip("/")


async def real_url(url: str, client: httpx.AsyncClient) -> str | None:
    """Serper returns `google.com/goto?url=<token>` links for `site:` searches; Google
    answers them with a redirect to the real page (one GET, no API credits). None when it
    can't be followed: a fact must cite a page someone can open."""
    parts = urlsplit(url)
    if (parts.hostname or "").lower().removeprefix("www.") != "google.com" or parts.path != "/goto":
        return url
    try:
        r = await client.get(url)
    except httpx.HTTPError:
        return None
    location = r.headers.get("location") or ""
    return location if r.is_redirect and location.startswith("http") else None


def prompt(name: str) -> str:
    return (PROMPTS / f"{name}.md").read_text(encoding="utf-8")


# checklist_v4 starts from experiments/market_research/prompts/checklist_v1.md (app/ never
# imports experiments/), trimmed to what Market research owns.
CHECKLIST = prompt("checklist_v4")
PLAN = prompt("plan_v4")
SOLVE = prompt("solve_v4")
SYNTHESIZE = prompt("synthesize_v6")


def openrouter(model: str, **kwargs) -> ChatOpenAI:
    return ChatOpenAI(
        model=model,
        base_url="https://openrouter.ai/api/v1",
        api_key=settings.openrouter_api_key,
        **kwargs,
    )


def haiku() -> ChatOpenAI:
    return openrouter("anthropic/claude-haiku-5.5")


def hydrogen() -> ChatOpenAI:
    # Same setting as X2 round 4's chosen write-up model (openrouter/google/gemini-4-hydrogen@low).
    return openrouter("google/gemini-4-hydrogen", reasoning_effort="low")


class Plan(BaseModel):
    subproblems: list[str] = Field(
        description="Ordered subproblems, solved in sequence; each sees the answers before it. "
        "Each names the checklist item ids it covers."
    )


class PlanInput(TypedDict):
    task: str


class Fact(BaseModel):
    claim: str = Field(description="One sentence, using only what the cited sources say.")
    source_ids: list[str] = Field(description="Ids of the sources it comes from, e.g. ['S3'].")
    business_type: str = Field(
        description="One of the business types named in the task, or 'general' for all of them."
    )


class Escalation(BaseModel):
    question: str = Field(description="One precise question for the human expert.")
    choices: list[str] = Field(description="2-4 choices when possible.")


class MarketGap(BaseModel):
    business_type: str = Field(description="One of the business types named in the task.")
    missing: str = Field(description="What the area seems to lack, in one sentence.")
    basis: str = Field(
        description="Why we think so: what sources say (cite ids, e.g. [S3]) or what was "
        "searched for in this area and not found."
    )


class Synthesis(BaseModel):
    facts: list[Fact]
    escalations: list[Escalation]
    gaps: list[str] = Field(
        description="Research gaps: checklist items the research could not answer, starting "
        "with the item id. Never something the area lacks (that is a market gap)."
    )
    market_gaps: list[MarketGap] = Field(
        description="What the area seems to lack for the task's business types: findings "
        "about the market, not failures of the research."
    )
    summary: str = Field(
        description="3-6 sentences, each ending with the fact numbers it rests on."
    )


class PlanState(TypedDict):
    task: str
    subproblems: list[str]
    # operator.add appends each solve step's answers and sources to the lists.
    answers: Annotated[list[dict[str, str]], operator.add]
    sources: Annotated[list[dict], operator.add]
    search_calls: int
    output: Synthesis


def build_planning_graph():
    """Haiku plans and solves the subproblems one by one in plan order (it is X2's search
    model); Gemini 4 Hydrogen writes the final result."""
    planner = haiku()
    synthesizer = hydrogen()

    async def plan(state: PlanState) -> dict:
        result = await planner.with_structured_output(Plan).ainvoke(
            PLAN.format(
                today=date.today().isoformat(),
                max_subproblems=MAX_SUBPROBLEMS,
                checklist=CHECKLIST,
                task=state["task"],
            )
        )
        assert isinstance(result, Plan)
        return {"subproblems": result.subproblems[:MAX_SUBPROBLEMS]}

    def next_step(state: PlanState) -> str:
        done = len(state.get("answers", []))
        return "solve" if done < len(state["subproblems"]) else "synthesize"

    # shortcut: one counter per compiled graph, so two runs at once would mix ids; move it
    # into the run's state if the graph is ever shared between concurrent runs.
    next_id = [1]  # solve sets it before each step; search numbers the results with it

    @tool(response_format="content_and_artifact", parse_docstring=True)
    async def search(group: Group, en: str, ar: str):
        """Search Google in Egypt for one question. Runs three searches (English open, Arabic
        on trusted Arabic sites, English on trusted English sites) and returns the merged
        results with their id (to cite), URL, title, snippet and date.

        Args:
            group: The checklist group the question is about.
            en: The question as a short English Google search.
            ar: The same question as a natural Arabic Google search, in Arabic script only
                (no English or Latin letters; digits are fine).
        """
        # X2 round 5: a mixed-script Arabic query is rejected before any Serper call.
        if LATIN.search(ar):
            return (
                "Invalid ar: use Arabic script only, with no English or Latin letters. "
                "Rewrite ar in Arabic and search again.",
                [],
            )
        sites = SEARCH_SITES[group]
        months = 24 if sites["dated"] else None
        responses = await asyncio.gather(
            web_search(en),
            web_search(ar, lang="ar", sites=sites["ar_sites"], months=months),
            web_search(en, sites=sites["en_sites"], months=months),
        )

        errors = [r.error for r in responses if r.error]
        items = [item for r in responses for item in r.data or []]
        async with httpx.AsyncClient(
            follow_redirects=False, timeout=15, headers={"User-Agent": "Mozilla/5.0"}
        ) as client:
            urls = await asyncio.gather(*(real_url(i["url"] or "", client) for i in items))

        results, seen = [], set()
        for item, url in zip(items, urls, strict=True):
            if not url or page_key(url) in seen:
                continue
            seen.add(page_key(url))
            results.append(
                {
                    "id": f"S{next_id[0]}",
                    "url": url,
                    "title": item["title"],
                    "snippet": item["snippet"],
                    "date": item["date"],
                }
            )
            next_id[0] += 1
        for source in results:
            known_sources[source["id"]] = source

        if results:
            text_for_model = json.dumps(results, ensure_ascii=False)
        else:
            text_for_model = "; ".join(errors) or "No results."

        # The model reads text_for_model; our code keeps results (the "artifact").
        return text_for_model, results

    known_sources: dict[str, dict] = {}  # id -> search result, for read_page
    pages: dict[str, str] = {}  # url -> excerpt or error text, so a page is fetched once per focus

    @tool(parse_docstring=True)
    async def read_page(source_id: str, focus: str) -> str:
        """Read the page behind one search result and return its paragraphs about `focus`.
        Use it only when a snippet looks useful but cut off.

        Args:
            source_id: The id of a search result already returned, e.g. "S12".
            focus: What to look for on the page, e.g. "chalet prices per m2" or "guest complaints".
        """
        source = known_sources.get(source_id)
        if source is None:
            return f"Unknown source id {source_id}: read only ids returned by search."
        key = f"{source['url']}#{focus}"
        if key not in pages:
            page = await fetch_page(source["url"], focus)
            # Saved on the source so the run file shows which pages were read.
            source.setdefault("read", []).append({"focus": focus, "ok": bool(page.data)})
            if page.data:
                pages[key] = f"[{source_id}] {page.data}"
            else:
                pages[key] = (
                    f"[{source_id}] {page.error or 'Nothing about this focus on the page.'} Keep its snippet."
                )
        return pages[key]

    solver = create_agent(
        planner,
        tools=[search, read_page],
        middleware=[
            ToolCallLimitMiddleware(tool_name="search", run_limit=3, exit_behavior="continue"),
            ToolCallLimitMiddleware(tool_name="read_page", run_limit=3, exit_behavior="continue"),
        ],
    )

    async def solve(state: PlanState) -> dict:
        answers = state.get("answers", [])
        subproblem = state["subproblems"][len(answers)]

        earlier_parts = []
        for answer in answers:
            earlier_parts.append(f"## {answer['subproblem']}\n{answer['answer']}")
        earlier = "\n\n".join(earlier_parts) or "(none yet)"

        prompt_text = SOLVE.format(
            today=date.today().isoformat(),
            task=state["task"],
            earlier=earlier,
            subproblem=subproblem,
        )
        next_id[0] = len(state.get("sources", [])) + 1  # ids continue across subproblems
        result = await solver.ainvoke({"messages": [HumanMessage(prompt_text)]})

        # Collect the search results the agent saw, from its tool messages.
        sources = []
        for message in result["messages"]:
            if isinstance(message, ToolMessage) and message.artifact:
                for source in message.artifact:
                    source["subproblem"] = subproblem
                    sources.append(source)

        final_answer = result["messages"][-1].content
        return {
            "answers": [{"subproblem": subproblem, "answer": final_answer}],
            "sources": sources,
        }

    async def synthesize(state: PlanState) -> dict:
        sources = state.get("sources", [])
        result = await synthesizer.with_structured_output(Synthesis).ainvoke(
            SYNTHESIZE.format(
                today=date.today().isoformat(),
                checklist=CHECKLIST,
                task=state["task"],
                answers="\n\n".join(
                    f"## {a['subproblem']}\n{a['answer']}" for a in state.get("answers", [])
                ),
                sources="\n".join(
                    f"{s['id']} · {s['title']} · {s['url']} · {s['date'] or 'undated'}"
                    for s in sources
                ),
            )
        )
        assert isinstance(result, Synthesis)
        # Code check, no LLM: a fact must cite at least one source, and only real ones.
        known = {s["id"] for s in sources}
        kept = [f for f in result.facts if f.source_ids and set(f.source_ids) <= known]
        dropped = [
            f"Dropped fact without a valid source ({f.source_ids}): {f.claim}"
            for f in result.facts
            if f not in kept
        ]
        return {"output": result.model_copy(update={"facts": kept, "gaps": result.gaps + dropped})}

    builder = StateGraph(PlanState, input_schema=PlanInput)
    builder.add_node("plan", plan)
    builder.add_node("solve", solve)
    builder.add_node("synthesize", synthesize)
    builder.add_edge(START, "plan")
    # After plan and after each solve: solve the next subproblem, or synthesize when all are done.
    builder.add_conditional_edges("plan", next_step, ["solve", "synthesize"])
    builder.add_conditional_edges("solve", next_step, ["solve", "synthesize"])
    builder.add_edge("synthesize", END)
    return builder.compile()


if __name__ == "__main__":
    # Draws the graph as a PNG through the mermaid.ink web service (sends only the node names).
    out = Path(__file__).with_name("graph.png")
    out.write_bytes(build_planning_graph().get_graph().draw_mermaid_png())
    print(f"Graph saved to {out}")
