"""Gap analysis (spec 6.3): the ranked list of business opportunities for the site.

A fixed workflow with one model call:

    build_sheet -> score -> check_and_rank

`build_sheet` (code) gives every fact from Site, Market, Competitors and Segments a short id.
`score` (Claude Opus, one structured call) finds the opportunities, tags each `saturated` or
`missing`, and gives Demand, Competition and Fit a 1-5 score, each citing ids. `check_and_rank`
(code) drops what the evidence doesn't back, adds the three scores and sorts. The model never
ranks and never computes; it has no tools.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.types import Checkpointer
from pydantic import BaseModel, Field

from app.phases.research.feedback import with_feedback
from app.phases.research.gap.evidence import build_sheet, nearest
from app.shared.llm import openrouter
from app.shared.schemas_generated.research_output_schema import GapsOutput

PROMPT = Path(__file__).parent / "prompts" / "score_v1.md"
CRITERIA = ("demand", "competition", "fit")


def opus() -> ChatOpenAI:
    """The main reasoning step of the phase (Youssef's choice, 2026-12-11)."""
    return openrouter("anthropic/claude-opus-5.5", max_tokens=16000)


# ---- what the model returns ------------------------------------------------------------------


class ScoreReply(BaseModel):
    score: int = Field(description="1 (weak) to 5 (strong).")
    reason: str = Field(description="One sentence.")
    cites: list[str] = Field(description="Sheet ids, at least one, e.g. ['W12', 'N3'].")


class OpportunityReply(BaseModel):
    business_type: str = Field(
        description="The user's business type, exactly as written, or a new one."
    )
    concept: str = Field(description="The specific form: format, size, price position, audience.")
    situation: Literal["saturated", "missing"]
    reason: str = Field(description="How it wins (saturated) or why demand is there (missing).")
    place_types: list[str] = Field(
        description="Google types of places of the same kind (from the N lines)."
    )
    demand: ScoreReply
    competition: ScoreReply
    fit: ScoreReply


class NotSuitableReply(BaseModel):
    business_type: str
    reason: str
    cites: list[str]


class GapReply(BaseModel):
    opportunities: list[OpportunityReply]
    not_suitable: list[NotSuitableReply]


# ---- state -----------------------------------------------------------------------------------


class GapInput(TypedDict):
    """The research state keys Gap reads (spec 6.3)."""

    inputs: dict[str, Any]  # the concept input: site, business_types, preferences
    site_analysis: NotRequired[dict[str, Any]]
    market: NotRequired[dict[str, Any]]
    competitors: NotRequired[dict[str, Any]]
    competitor_places: NotRequired[dict[str, Any]]
    segments: NotRequired[dict[str, Any]]
    # The Supervisor's problems with the last answer, on a rerun only (feedback.feedback_for)
    supervisor_feedback: NotRequired[list[dict[str, Any]]]


class GapState(GapInput):
    sheet: dict[str, dict[str, Any]]  # set by build_sheet
    reply: dict[str, Any]  # set by score
    output: dict[str, Any]  # set by check_and_rank


def request_text(inputs: dict[str, Any]) -> str:
    site = inputs.get("site") or {}
    lines = [f"Site: {site.get('name') or 'unnamed'} ({site.get('lat')}, {site.get('lng')})"]
    types = inputs.get("business_types") or []
    lines.append("Business types asked about: " + (", ".join(types) if types else "none named"))
    if inputs.get("preferences"):
        lines.append(f"Preferences: {inputs['preferences']}")
    return "\n".join(lines)


def sheet_text(sheet: dict[str, dict[str, Any]]) -> str:
    return "\n".join(f"{i}: {item['text']}" for i, item in sheet.items())


# ---- the code checks and the ranking ---------------------------------------------------------


def _cited(ids: list[str], sheet: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """The facts behind the ids that are really in the sheet, each once."""
    return [sheet[i]["fact"] for i in dict.fromkeys(ids) if i in sheet]


def check_and_rank(
    reply: GapReply, state: dict[str, Any], sheet: dict[str, dict[str, Any]], now: datetime
) -> dict[str, Any]:
    """The model's reply as gp-schemas GapsOutput: checked, scored and sorted by the code."""
    asked = {t.strip().lower(): t for t in (state.get("inputs") or {}).get("business_types") or []}
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []

    for opp in reply.opportunities:

        def drop(why: str, opp: OpportunityReply = opp) -> None:
            dropped.append({"business_type": opp.business_type, "concept": opp.concept, "why": why})

        scores: dict[str, Any] = {}
        for name in CRITERIA:
            item: ScoreReply = getattr(opp, name)
            evidence = _cited(item.cites, sheet)
            if not 1 <= item.score <= 5:
                break
            if not evidence:
                break
            scores[name] = {"score": item.score, "reason": item.reason, "evidence": evidence}
        if len(scores) < len(CRITERIA):
            drop(f"the {name} score has no valid evidence or is outside 1-5")
            continue
        near = nearest(state, opp.place_types, now)
        if opp.situation == "missing" and near is not None:
            drop(f"called missing, but Competitors found: {near['label']}")
            continue
        entry = {
            "business_type": asked.get(opp.business_type.strip().lower(), opp.business_type),
            "concept": opp.concept,
            "situation": opp.situation,
            "origin": "user" if opp.business_type.strip().lower() in asked else "research",
            "reason": opp.reason,
            **scores,
            "total": sum(scores[c]["score"] for c in CRITERIA),
        }
        if near is not None:
            entry["nearest_competitor"] = near
        kept.append(entry)

    # Equal criteria (no weights): the total, then the weakest score, then demand.
    kept.sort(
        key=lambda o: (
            -o["total"],
            -min(o[c]["score"] for c in CRITERIA),
            -o["demand"]["score"],
        )
    )
    for rank, entry in enumerate(kept, 1):
        entry["rank"] = rank

    not_suitable = []
    for verdict in reply.not_suitable:
        evidence = _cited(verdict.cites, sheet)
        if evidence:
            name = asked.get(verdict.business_type.strip().lower(), verdict.business_type)
            not_suitable.append(
                {"business_type": name, "reason": verdict.reason, "evidence": evidence}
            )
        else:
            dropped.append(
                {
                    "business_type": verdict.business_type,
                    "concept": "(not suitable)",
                    "why": "no valid evidence",
                }
            )

    answered = {o["business_type"].lower() for o in kept} | {
        n["business_type"].lower() for n in not_suitable
    }
    for key, name in asked.items():
        if key not in answered:
            dropped.append(
                {
                    "business_type": name,
                    "concept": "",
                    "why": "no opportunity or verdict with valid evidence",
                }
            )

    output = GapsOutput.model_validate(
        {
            "summary": summary(kept, not_suitable, dropped),
            "opportunities": kept,
            "not_suitable": not_suitable,
            "dropped": dropped,
        }
    )
    return output.model_dump(mode="json", exclude_none=True)


def summary(kept: list[dict], not_suitable: list[dict], dropped: list[dict]) -> str:
    """Written by the code from the ranked list, so it says nothing the list doesn't."""
    if not kept:
        return "No opportunity is backed by the evidence."
    top = "; ".join(
        f"{o['rank']}. {o['concept']} ({o['business_type']}, {o['situation']}, "
        f"{o['total']}/15: demand {o['demand']['score']}, competition {o['competition']['score']}, "
        f"fit {o['fit']['score']})"
        for o in kept[:3]
    )
    text = f"{len(kept)} opportunities. Best: {top}."
    if not_suitable:
        text += " Not suitable: " + ", ".join(n["business_type"] for n in not_suitable) + "."
    if dropped:
        text += f" {len(dropped)} dropped by the evidence checks."
    return text


# ---- the graph -------------------------------------------------------------------------------


def build_gap_graph(model: BaseChatModel | None = None, *, checkpointer: Checkpointer = None):
    """`model`: for tests (defaults to opus()). No checkpointer: as a subgraph it uses the
    research graph's."""
    scorer = (model or opus()).with_structured_output(GapReply)
    prompt = PROMPT.read_text(encoding="utf-8")

    def sheet_node(state: GapState) -> dict[str, Any]:
        return {"sheet": build_sheet(dict(state), datetime.now(UTC))}

    async def score_node(state: GapState) -> dict[str, Any]:
        reply = await scorer.ainvoke(
            with_feedback(
                prompt.format(
                    request=request_text(state["inputs"]), sheet=sheet_text(state["sheet"])
                ),
                state.get("supervisor_feedback"),
            )
        )
        assert isinstance(reply, GapReply)
        return {"reply": reply.model_dump(mode="json")}

    def check_node(state: GapState) -> dict[str, Any]:
        reply = GapReply.model_validate(state["reply"])
        return {"output": check_and_rank(reply, dict(state), state["sheet"], datetime.now(UTC))}

    builder = StateGraph(GapState)
    builder.add_node("build_sheet", sheet_node)
    builder.add_node("score", score_node)
    builder.add_node("check_and_rank", check_node)
    builder.add_edge(START, "build_sheet")
    builder.add_edge("build_sheet", "score")
    builder.add_edge("score", "check_and_rank")
    builder.add_edge("check_and_rank", END)
    return builder.compile(checkpointer=checkpointer)


def gap_input(state: dict[str, Any], feedback: list[dict[str, Any]] | None = None) -> GapInput:
    """The research state keys Gap reads, and the Supervisor's feedback on a rerun."""
    keys = ("inputs", "site_analysis", "market", "competitors", "competitor_places", "segments")
    out = {k: state[k] for k in keys if k in state}
    if feedback:
        out["supervisor_feedback"] = feedback
    return out  # type: ignore[return-value]


def agent_output(result: dict[str, Any]) -> dict[str, Any]:
    """The finished result in the research output shape (gp-schemas `GapsOutput`)."""
    return GapsOutput.model_validate(result["output"]).model_dump(mode="json", exclude_none=True)
