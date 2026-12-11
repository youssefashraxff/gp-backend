"""Step 2 of the review: the LLM reviewer. It looks for problems between agents and says
which agent is wrong, pointing at fact IDs. Its answer is checked by code (blame.py).

`Reviewer` is the interface: `SingleReviewer` now; a debate reviewer (proposer, critic,
judge) can replace it later with no other change, if X6 shows the single reviewer misses
things (spec 6.6).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from app.phases.research.flow import AgentSpec, direct_inputs, upstream
from app.shared.evidence import source_of
from app.shared.llm import openrouter

from .blame import Finding
from .issues import IndexedFact

PROMPTS = Path(__file__).parent / "prompts"
PROMPT_VERSION = "review_v1"


def strong():
    """Strong tier: the Supervisor judges the other agents' work (spec 6.6).
    A starting choice; X6 decides the final model."""
    return openrouter("anthropic/claude-sonnet-5.5", temperature=0)


class Reviewer(Protocol):
    async def review(
        self,
        state: dict[str, Any],
        agents: Sequence[AgentSpec],
        index: dict[str, IndexedFact],
    ) -> list[Finding]: ...


# ------------------------------------------------------------------- structured output
# THE EXACT SHAPE THE THE LLM MUST ANSWER IN

class FindingOut(BaseModel):
    blamed_agent: str = Field(description="The agent that must fix it; owns one of the facts.")
    issue: str = Field(description="What is wrong, in one or two sentences.")
    facts_involved: list[str] = Field(description="Fact IDs exactly as given, e.g. gaps.f1.")
    evidence_reason: str = Field(
        "",
        description="Only when not following the 'later agent first' rule, or for parallel "
        "agents: which evidence shows this agent is wrong.",
    )
    unsure: bool = Field(False, description="True if you can't tell which agent is wrong.")


class ReviewOut(BaseModel):
    findings: list[FindingOut]


# ------------------------------------------------------------------- the prompt


def describe_flow(agents: Sequence[AgentSpec]) -> str:
    lines = []
    for a in agents:
        before = sorted(upstream(agents, a.name))
        direct = sorted(direct_inputs(agents, a.name))
        reads = ", ".join(a.reads)
        after = f"; comes after: {', '.join(before)}" if before else "; comes after: nobody"
        lines.append(
            f"- {a.name}: read [{reads}], wrote `{a.writes}`{after}"
            + (f" (directly: {', '.join(direct)})" if direct else "")
        )
    return "\n".join(lines)


def describe_summaries(state: dict[str, Any], agents: Sequence[AgentSpec]) -> str:
    lines = []
    for a in agents:
        output = state.get(a.writes)
        summary = output.get("summary") if isinstance(output, dict) else None
        lines.append(f"- {a.name}: {summary or '(no summary)'}")
    return "\n".join(lines)


def describe_facts(index: dict[str, IndexedFact]) -> str:
    lines = []
    for fact_id, item in index.items():
        f = item.fact
        value = json.dumps(f.get("value"), ensure_ascii=False, default=str)
        unit = f" {f['unit']}" if f.get("unit") else ""
        ev = f.get("evidence")
        if isinstance(ev, dict):  # gp-schemas Fact
            src = ev.get("source")
            src = src if isinstance(src, dict) else {}
            kind = f"{ev.get('fact_type', '?')}, {src.get('kind', '?')}"
            source = src.get("title") or source_of(f) or "no source"
        else:  # SourcedValue
            kind = f"{f.get('kind', '?')}, {f.get('method', '?')}"
            source = source_of(f) or "no source"
        lines.append(f"- `{fact_id}` ({item.agent}) {item.label}: {value}{unit} [{kind}: {source}]")
    return "\n".join(lines) or "(no facts)"


def build_prompt(
    state: dict[str, Any],
    agents: Sequence[AgentSpec],
    index: dict[str, IndexedFact],
    version: str = PROMPT_VERSION,
) -> str:
    text = (PROMPTS / f"{version}.md").read_text(encoding="utf-8")
    return (
        text.replace("{flow}", describe_flow(agents))
        .replace("{summaries}", describe_summaries(state, agents))
        .replace("{facts}", describe_facts(index))
    )


# ------------------------------------------------------------------- the reviewer


class SingleReviewer:
    """The actual call, One strong LLM call per review round."""

    def __init__(self, model: BaseChatModel | None = None, prompt_version: str = PROMPT_VERSION):
        self.model = model
        self.prompt_version = prompt_version

    async def review(
        self,
        state: dict[str, Any],
        agents: Sequence[AgentSpec],
        index: dict[str, IndexedFact],
    ) -> list[Finding]:
        if not index:
            return []
        model = self.model or strong()
        prompt = build_prompt(state, agents, index, self.prompt_version)
        # It calls the LLM, forcing the ReviewOut form
        result = await model.with_structured_output(ReviewOut).ainvoke(prompt)
        out = result if isinstance(result, ReviewOut) else ReviewOut.model_validate(result)
        # returns the LLM's answer into Finding objects, which blame.py can check by resolve()
        return [Finding(**f.model_dump()) for f in out.findings]
