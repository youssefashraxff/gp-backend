"""Market research (spec 6.2), a planning-pattern agent:
plan -> solve each subproblem in order -> synthesize -> decide_escalations -> (ask_expert).

Haiku plans and solves (with web search), Hydrogen synthesizes. The questions the synthesis
raises go to the expert through the shared Escalator (app/shared/hitl/), so the run pauses
for them like the other agents. agent_output() turns the result into the research output
shape {summary, facts}.
"""

import json
import operator
import re
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Annotated, Any, Literal, NotRequired, TypedDict

from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from app.phases.research.feedback import feedback_text, with_feedback
from app.shared.dedup import DuplicateFilter
from app.shared.hitl.escalation import AnswerLookup, Escalator, ExpertAnswer
from app.shared.llm import openrouter, openrouter_embeddings
from app.shared.schemas_generated.escalation_schema import PhaseName
from app.shared.schemas_generated.evidence_schema import Evidence, FactType, Kind, Source
from app.shared.schemas_generated.evidence_schema import Fact as SchemaFact
from app.shared.schemas_generated.research_output_schema import AgentOutput
from app.shared.tools.read_page import read_page as fetch_page
from app.shared.tools.web_search import search_en_ar

MAX_SUBPROBLEMS = 8  # 15 non-expert items in checklist_v5, at most 2 per subproblem
PROMPTS = Path(__file__).parent / "prompts"
# X2 search decision (serper_v5): per checklist group, the Arabic and English site lists.
SEARCH_SITES = json.loads((Path(__file__).parent / "search_sites.json").read_text("utf-8"))[
    "groups"
]
Group = Literal[
    "strategy_fit", "market_division", "area_projects", "demand_seasonality", "supply", "prices"
]
LATIN = re.compile(r"[A-Za-z]")
SOURCE_ID = re.compile(r"\bS\d+\b")

ESCALATOR = Escalator(phase=PhaseName.research, agent="market_research")
# Fallback when the escalation choices from the model are too few (the schema needs 2-4).
DEFAULT_CHOICES = ["I will answer", "A field check is needed"]


def prompt(name: str) -> str:
    return (PROMPTS / f"{name}.md").read_text(encoding="utf-8")


# checklist_v5 descends from experiments/market_research/prompts/checklist_v1.md (app/ never
# imports experiments/), trimmed to what Market research owns.
CHECKLIST = prompt("checklist_v5")
PLAN = prompt("plan_v4")
SOLVE = prompt("solve_v4")
SYNTHESIZE = prompt("synthesize_v6")


def haiku() -> ChatOpenAI:
    return openrouter("anthropic/claude-haiku-5.5")


def hydrogen() -> ChatOpenAI:
    # Same setting as X2 round 4's chosen write-up model (openrouter/google/gemini-4-hydrogen@low).
    return openrouter("google/gemini-4-hydrogen", reasoning_effort="low")


def text_embedding_3_small() -> OpenAIEmbeddings:
    # Spec 6.2: compares search results by meaning to drop reposted copies.
    return openrouter_embeddings("openai/text-embedding-3-small")


class Plan(BaseModel):
    subproblems: list[str] = Field(
        description="Ordered subproblems, solved in sequence; each sees the answers before it. "
        "Each names the checklist item ids it covers."
    )


class PlanInput(TypedDict):
    task: str
    concept_id: NotRequired[str]  # keys the expert's answers; local runs may leave it out
    # The Supervisor's problems with the last answer, on a rerun only (feedback.feedback_for)
    supervisor_feedback: NotRequired[list[dict[str, Any]]]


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
    concept_id: NotRequired[str]
    to_ask: NotRequired[list[dict[str, Any]]]  # queued for the expert by the Escalator
    expert_answers: NotRequired[list[dict[str, str]]]  # answers given now or reused
    supervisor_feedback: NotRequired[list[dict[str, Any]]]


def task_from_input(inputs: dict[str, Any]) -> str:
    """The agent's task from the concept input: only what a real user enters."""
    site = inputs["site"]
    name = site.get("name") or "Unnamed site"
    lines = [f"Site: {name} ({site['lat']}, {site['lng']})"]
    if site.get("area"):
        # From the map, so the searches name the right district (not a guess from coordinates).
        lines.append(f"Area: {site['area']}")
    business_types = inputs.get("business_types") or []
    if business_types:
        lines.append("Business types: " + ", ".join(business_types))
    preferences = inputs.get("preferences")
    if preferences:
        lines.append(f"Preferences: {preferences}")
    return "\n".join(lines)


def synthesis_of(state: dict[str, Any]) -> Synthesis:
    """The synthesis from the state. A paused run loaded back from the checkpointer has it as
    a plain dict (only gp-schemas models are restored as models), so it is validated again."""
    return Synthesis.model_validate(state["output"])


def questions(synthesis: Synthesis) -> list[dict[str, Any]]:
    """The synthesis's questions in the Escalator's shape. The field is the question's
    position (market_q1, ...), like Segments' audience questions."""
    asked = []
    for n, item in enumerate(synthesis.escalations, 1):
        choices = list(dict.fromkeys(c for c in item.choices if c.strip()))[:4]
        if len(choices) < 2:
            choices = DEFAULT_CHOICES
        asked.append(
            {
                "field": f"market_q{n}",
                "question": item.question,
                "reason": "Market research needs the expert (spec 6.2)",
                "choices": choices,
            }
        )
    return asked


def schema_fact(claim: str, source: dict[str, Any] | None, retrieved_at: datetime) -> SchemaFact:
    """One market fact as a gp-schemas Fact. Its evidence is the first source it cites."""
    if source is None:
        raise ValueError(f"A market fact needs a source: {claim}")
    return SchemaFact(
        label=claim,
        value=claim,
        evidence=Evidence(
            fact_type=FactType.retrieved,
            source=Source(kind=Kind.url, ref=source["url"], title=source.get("title")),
            retrieved_at=retrieved_at,
        ),
    )


def expert_fact(answer: dict[str, str]) -> SchemaFact:
    """The expert's answer as a fact, sourced to its escalation (spec 5.4 step 6)."""
    return SchemaFact(
        label=answer["question"],
        value=answer["value"],
        evidence=Evidence(
            fact_type=FactType.expert,
            source=Source(kind=Kind.escalation, ref=answer["escalation_id"], title=None),
            retrieved_at=datetime.fromisoformat(answer["answered_at"]),
        ),
    )


def answer_row(answer: ExpertAnswer) -> dict[str, str]:
    return {
        "field": answer.field,
        "question": answer.question,
        "value": answer.value,
        "escalation_id": answer.escalation_id,
        "answered_at": answer.answered_at,
    }


def output_facts(result: dict[str, Any], retrieved_at: datetime) -> list[SchemaFact]:
    """The research facts, then the market gaps that cite a source, then the expert's answers.
    The facts keep their order: the summary cites them by number."""
    synthesis = synthesis_of(result)
    by_id = {s["id"]: s for s in result.get("sources", [])}
    facts = [
        schema_fact(f.claim, by_id.get(f.source_ids[0]), retrieved_at) for f in synthesis.facts
    ]
    for gap in synthesis.market_gaps:
        cited = [i for i in SOURCE_ID.findall(gap.basis) if i in by_id]
        if cited:  # a gap without a source is the Gap agent's to judge, not a fact
            claim = f"Market gap ({gap.business_type}): {gap.missing} {gap.basis}"
            facts.append(schema_fact(claim, by_id[cited[0]], retrieved_at))
    facts += [expert_fact(a) for a in result.get("expert_answers", [])]
    return facts


def agent_output(result: dict[str, Any]) -> dict[str, Any]:
    """The finished market result in the research output shape, `{summary, facts}`."""
    synthesis = synthesis_of(result)
    facts = [f.model_dump(mode="json") for f in output_facts(result, datetime.now(UTC))]
    output = AgentOutput(summary=synthesis.summary, facts=facts)  # type: ignore[arg-type]
    return output.model_dump(mode="json")


def build_planning_graph(lookup: AnswerLookup | None = None):
    """Haiku plans and solves the subproblems one by one in plan order (it is X2's search
    model); Gemini 4 Hydrogen writes the final result. `lookup`: finds answers the expert
    gave before. No checkpointer: as a subgraph it uses the research graph's."""
    planner = haiku()
    synthesizer = hydrogen()
    # Like next_id, it lives with the compiled graph (one graph per run): a result that
    # repeats a story already returned (the same press release on several sites) is dropped
    # before the model sees it (spec 6.2, X2 round 6).
    duplicates = DuplicateFilter(text_embedding_3_small())

    async def plan(state: PlanState) -> dict:
        result = await planner.with_structured_output(Plan).ainvoke(
            with_feedback(
                PLAN.format(
                    today=date.today().isoformat(),
                    max_subproblems=MAX_SUBPROBLEMS,
                    checklist=CHECKLIST,
                    task=state["task"],
                ),
                state.get("supervisor_feedback"),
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

    # The model's view of search: the searching itself is shared (search_en_ar); this adds
    # only what is Market research's own: its site lists per group, the S1, S2... ids it
    # cites, and the Arabic-script check. The docstring is what the model reads.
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
        pages, errors = await search_en_ar(
            en,
            ar,
            en_sites=sites["en_sites"],
            ar_sites=sites["ar_sites"],
            months=24 if sites["dated"] else None,
        )
        unique = await duplicates.keep(pages)
        results = []
        for page in unique:
            results.append({"id": f"S{next_id[0]}", **page})
            next_id[0] += 1
        for source in results:
            known_sources[source["id"]] = source

        if results:
            text_for_model = json.dumps(results, ensure_ascii=False)
        else:
            text_for_model = "; ".join(errors) or (
                "Only repeats of results already returned." if pages else "No results."
            )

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
            + feedback_text(state.get("supervisor_feedback") or [])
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

    def decide_escalations(state: PlanState) -> dict:
        # Context for the expert: the facts found so far, with their sources.
        sources = {s["id"]: s for s in state.get("sources", [])}
        now = datetime.now(UTC)
        synthesis = synthesis_of(dict(state))
        context = [schema_fact(f.claim, sources.get(f.source_ids[0]), now) for f in synthesis.facts]
        reused, to_ask = ESCALATOR.decide(
            questions(synthesis),
            concept_id=state.get("concept_id") or "local",
            context=context,
            lookup=lookup,
        )
        return {"expert_answers": [answer_row(a) for a in reused], "to_ask": to_ask}

    def ask_expert(state: PlanState) -> dict:
        answers = ESCALATOR.ask(state.get("to_ask", []))  # the graph pauses here until resumed
        return {
            "to_ask": [],
            "expert_answers": state.get("expert_answers", []) + [answer_row(a) for a in answers],
        }

    builder = StateGraph(PlanState, input_schema=PlanInput)
    builder.add_node("plan", plan)
    builder.add_node("solve", solve)
    builder.add_node("synthesize", synthesize)
    builder.add_node("decide_escalations", decide_escalations)
    builder.add_node("ask_expert", ask_expert)
    builder.add_edge(START, "plan")
    # After plan and after each solve: solve the next subproblem, or synthesize when all are done.
    builder.add_conditional_edges("plan", next_step, ["solve", "synthesize"])
    builder.add_conditional_edges("solve", next_step, ["solve", "synthesize"])
    builder.add_edge("synthesize", "decide_escalations")
    # All questions are asked in one pause (one interrupt), then the agent ends.
    builder.add_conditional_edges(
        "decide_escalations",
        lambda state: "ask_expert" if state.get("to_ask") else END,
        ["ask_expert", END],
    )
    builder.add_edge("ask_expert", END)
    return builder.compile()


if __name__ == "__main__":
    # Draws the graph as a PNG through the mermaid.ink web service (sends only the node names).
    out = Path(__file__).with_name("graph.png")
    out.write_bytes(build_planning_graph().get_graph().draw_mermaid_png())
    print(f"Graph saved to {out}")
