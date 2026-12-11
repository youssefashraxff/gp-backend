"""The Supervisor's last step (spec 6.6): the recommended business types, with reasons.

One strong LLM call reads Gap's ranked opportunities and not-suitable verdicts, the agents'
summaries and the issues still open, and picks which business types to recommend. It may only
pick opportunities (by their `O` ids); code then builds each gp-schemas
`RecommendedBusinessType` with the evidence of the opportunity it picked. So a recommendation
always rests on facts Gap already checked; the model never cites anything itself.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from app.shared.schemas_generated.research_output_schema import RecommendedBusinessType

from .reviewer import strong

PROMPT = Path(__file__).parent / "prompts" / "recommend_v1.md"
MAX_EVIDENCE = 6  # facts copied per recommendation, from its opportunity's three scores
CRITERIA = ("demand", "competition", "fit")


class Pick(BaseModel):
    opportunity: str = Field(description="The O id of an opportunity, e.g. O2.")
    reason: str = Field(description="Why to recommend it, in one or two sentences.")


class RecommendOut(BaseModel):
    picks: list[Pick]


class Recommender(Protocol):
    async def recommend(
        self, state: dict[str, Any], summaries: str, open_issues: Sequence[str]
    ) -> list[dict[str, Any]]: ...


def opportunities(state: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """O id -> opportunity, in Gap's rank order."""
    gaps = state.get("gaps") or {}
    ranked = sorted(gaps.get("opportunities") or [], key=lambda o: o.get("rank", 0))
    return {f"O{n}": o for n, o in enumerate(ranked, 1)}


def evidence_of(opportunity: dict[str, Any]) -> list[dict[str, Any]]:
    """The opportunity's cited facts, each once, the strongest scores first."""
    seen: set[tuple[str, str]] = set()
    out: list[dict[str, Any]] = []
    for name in CRITERIA:
        for fact in (opportunity.get(name) or {}).get("evidence") or []:
            key = (fact.get("label", ""), str((fact.get("evidence") or {}).get("source")))
            if key not in seen:
                seen.add(key)
                out.append(fact)
    return out[:MAX_EVIDENCE]


def build(picks: Sequence[Pick], options: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """The picks as gp-schemas RecommendedBusinessType, one per business type. A pick of an id
    that doesn't exist is dropped."""
    out: list[dict[str, Any]] = []
    taken: set[str] = set()
    for pick in picks:
        opp = options.get(pick.opportunity.strip())
        if opp is None or opp["business_type"].lower() in taken:
            continue
        evidence = evidence_of(opp)
        if not evidence:
            continue
        taken.add(opp["business_type"].lower())
        rec = RecommendedBusinessType.model_validate(
            {
                "business_type": opp["business_type"],
                "origin": opp.get("origin", "research"),
                "reason": pick.reason.strip() or opp.get("reason", ""),
                "evidence": evidence,
            }
        )
        out.append(rec.model_dump(mode="json", exclude_none=True))
    return out


def options_text(options: dict[str, dict[str, Any]], state: dict[str, Any]) -> str:
    lines = [
        f"{oid}: {o['concept']} ({o['business_type']}, {o['situation']}, origin {o.get('origin')}; "
        f"total {o.get('total')}/15: demand {o['demand']['score']}, competition "
        f"{o['competition']['score']}, fit {o['fit']['score']}). {o.get('reason', '')}"
        for oid, o in options.items()
    ]
    for n in (state.get("gaps") or {}).get("not_suitable") or []:
        lines.append(f"Not suitable: {n['business_type']}: {n['reason']}")
    return "\n".join(lines)


class LLMRecommender:
    def __init__(self, model: BaseChatModel | None = None):
        self.model = model

    async def recommend(
        self, state: dict[str, Any], summaries: str, open_issues: Sequence[str]
    ) -> list[dict[str, Any]]:
        options = opportunities(state)
        if not options:
            return []  # nothing backed by evidence: recommend nothing rather than guess
        asked = (state.get("inputs") or {}).get("business_types") or []
        prompt = (
            PROMPT.read_text(encoding="utf-8")
            .replace("{asked}", ", ".join(asked) or "none named")
            .replace("{summaries}", summaries)
            .replace("{options}", options_text(options, state))
            .replace("{open_issues}", "\n".join(f"- {i}" for i in open_issues) or "(none)")
        )
        model = self.model or strong()
        result = await model.with_structured_output(RecommendOut).ainvoke(prompt)
        out = result if isinstance(result, RecommendOut) else RecommendOut.model_validate(result)
        return build(out.picks, options)
