"""Step 2 of the review: the LLM reviewer, in two passes (EDGE, section 3.4: a first pass over
everything, then a second pass that only checks what the first pass makes likely).

    pass 1 `review`: find problems between agents, blame an agent, point at item IDs;
    pass 2 `verify`: given the problems found, and the later items that cite one of the wrong
        items (found by code from the citations), say which of those really rely on the wrong
        fact. Only those agents get told; the others still rerun on the fixed inputs.

The first pass sees a compact view (one line per competitor, long values cut); the second sees
only the few items involved. EDGE found that putting everything in one static prompt works
worse than a targeted second pass (its Table 2), and long inputs hurt.

Answers are checked by code (blame.py). `Reviewer` is the interface: `SingleReviewer` now; a
debate reviewer can replace it later with no other change, if X6 shows the single reviewer
misses things (spec 6.6).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Protocol

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from app.phases.research.flow import AgentSpec, direct_inputs, upstream
from app.shared.evidence import source_of
from app.shared.llm import openrouter

from .blame import Finding
from .issues import IndexedItem, Issue

PROMPTS = Path(__file__).parent / "prompts"
PROMPT_VERSION = "review_v1"
VERIFY_VERSION = "verify_v1"
# A long value (a business history, a SWOT point) is cut here in the prompt; the item keeps its
# full value in the state.
MAX_VALUE_CHARS = 160


def strong() -> ChatOpenAI:
    """Strong tier: the Supervisor judges the other agents' work (spec 6.6)."""
    return openrouter("anthropic/claude-sonnet-5.5", temperature=0, max_tokens=16000)


class Reviewer(Protocol):
    async def review(
        self, state: dict[str, Any], agents: Sequence[AgentSpec], index: dict[str, IndexedItem]
    ) -> list[Finding]: ...

    async def verify(
        self,
        agents: Sequence[AgentSpec],
        index: dict[str, IndexedItem],
        issues: Sequence[Issue],
        candidates: Sequence[str],
    ) -> list[str]: ...


# ------------------------------------------------------------------- structured output


class FindingOut(BaseModel):
    kind: Literal["contradiction", "built_on_wrong_fact", "unsupported", "other"] = Field(
        description="contradiction: two items disagree. built_on_wrong_fact: a later item used "
        "an earlier item that is wrong. unsupported: a summary or claim its cited items don't "
        "back. other: anything else."
    )
    blamed_agent: str = Field(description="The agent that must fix it; owns one of the items.")
    issue: str = Field(description="What is wrong, in one or two sentences.")
    facts_involved: list[str] = Field(description="Item IDs exactly as given, e.g. gaps.f1.")
    evidence_reason: str = Field(
        "",
        description="Only when your pick differs from the rule for its kind, or the agents are "
        "parallel: which evidence shows this agent is wrong.",
    )
    unsure: bool = Field(False, description="True if you can't tell which agent is wrong.")


class ReviewOut(BaseModel):
    findings: list[FindingOut]


class VerifyOut(BaseModel):
    affected: list[str] = Field(
        description="IDs of the candidate items that really rely on a wrong item. [] if none."
    )


# ------------------------------------------------------------------- the prompt


def short(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    text = " ".join(text.split())
    return text if len(text) <= MAX_VALUE_CHARS else text[: MAX_VALUE_CHARS - 1] + "…"


def describe_flow(agents: Sequence[AgentSpec]) -> str:
    lines = []
    for a in agents:
        before = sorted(upstream(agents, a.name))
        direct = sorted(direct_inputs(agents, a.name))
        after = f"; comes after: {', '.join(before)}" if before else "; comes after: nobody"
        lines.append(
            f"- {a.name}: read [{', '.join(a.reads)}], wrote `{a.writes}`{after}"
            + (f" (directly: {', '.join(direct)})" if direct else "")
        )
    return "\n".join(lines)


def find_summary(output: Any) -> str | None:
    """The output's summary, at the top or one level down (Segments: audience.summary)."""
    if not isinstance(output, dict):
        return None
    if isinstance(output.get("summary"), str):
        return output["summary"]
    for value in output.values():
        if isinstance(value, dict) and isinstance(value.get("summary"), str):
            return value["summary"]
    return None


# Competitors never writes a summary (CompetitorsOutput is only the list of places), and
# Segments has one only when its audience step answered. Saying so keeps the LLM from
# reporting the missing summary as a problem.
NO_SUMMARY = "(this agent writes no summary; its items are listed below. This is normal.)"


def describe_summaries(state: dict[str, Any], agents: Sequence[AgentSpec]) -> str:
    return "\n".join(
        f"- {a.name}: {find_summary(state.get(a.writes)) or NO_SUMMARY}" for a in agents
    )


def claim_text(node: dict[str, Any]) -> str:
    """A claim in one line: what it says, with its scores when it has them."""
    if "concept" in node and "situation" in node:  # a Gap opportunity
        scores = ", ".join(
            f"{c} {node[c]['score']}"
            for c in ("demand", "competition", "fit")
            if isinstance(node.get(c), dict)
        )
        return (
            f"opportunity #{node.get('rank', '?')}: {node['concept']} "
            f"({node.get('business_type')}, {node['situation']}, total {node.get('total')}; "
            f"{scores}). {node.get('reason', '')}"
        )
    if "text" in node and "based_on" in node:  # a Segments statement
        return f"{node['text']} ({node.get('kind')}, {node.get('confidence')})"
    if "class_id" in node:
        return (
            f"class {node.get('class_id')} ({node.get('category')}), "
            f"confidence {node.get('confidence')}, {node.get('units_used')} units used"
        )
    if "business_type" in node and "reason" in node:
        return f"{node['business_type']}: {node['reason']}"
    return str(node.get("reason") or node.get("text") or "")


def describe_item(fact_id: str, item: IndexedItem) -> str:
    """One item on its own line (facts and claims)."""
    node = item.node
    if item.kind == "claim":
        cites = f" [cites: {', '.join(item.cites)}]" if item.cites else ""
        return f"- `{fact_id}` ({item.agent}) {item.label}: {short(claim_text(node))}{cites}"
    raw_ev = node.get("evidence")
    ev: dict[str, Any] = raw_ev if isinstance(raw_ev, dict) else {}
    raw_src = ev.get("source")
    src: dict[str, Any] = raw_src if isinstance(raw_src, dict) else {}
    kind = f"{ev.get('fact_type', '?')}, {src.get('kind', '?')}"
    source = src.get("title") or source_of(node) or "no source"
    unit = f" {node['unit']}" if node.get("unit") else ""
    return (
        f"- `{fact_id}` ({item.agent}) {item.label}: {short(node.get('value'))}{unit} "
        f"[{kind}: {source}]"
    )


def describe_items(index: dict[str, IndexedItem], only: set[str] | None = None) -> str:
    """Facts and claims one per line. SourcedValues (one per field of each competitor) are
    grouped: one line per thing they describe, each value keeping its own ID, e.g.
    `- Cafe One (competitors): rating 4.3 [`competitors.f0`, fact, google_places]; ...`."""
    lines: list[str] = []
    group: tuple[str, str] | None = None
    parts: list[str] = []

    def flush() -> None:
        if group is not None and parts:
            lines.append(f"- {group[1]} ({group[0]}): " + "; ".join(parts))

    for fact_id, item in index.items():
        if only is not None and fact_id not in only:
            continue
        if item.kind != "sourced":
            flush()
            group, parts = None, []
            lines.append(describe_item(fact_id, item))
            continue
        thing, _, field_name = item.label.rpartition(": ")
        key = (item.agent, thing or item.label)
        if key != group:
            flush()
            group, parts = key, []
        node = item.node
        parts.append(
            f"{(field_name or 'value').replace('_', ' ')} {short(node.get('value'))} "
            f"[`{fact_id}`, {node.get('kind', '?')}, {node.get('method', '?')}]"
        )
    flush()
    return "\n".join(lines) or "(no items)"


def build_prompt(
    state: dict[str, Any],
    agents: Sequence[AgentSpec],
    index: dict[str, IndexedItem],
    version: str = PROMPT_VERSION,
) -> str:
    text = (PROMPTS / f"{version}.md").read_text(encoding="utf-8")
    return (
        text.replace("{flow}", describe_flow(agents))
        .replace("{summaries}", describe_summaries(state, agents))
        .replace("{facts}", describe_items(index))
    )


def build_verify_prompt(
    agents: Sequence[AgentSpec],
    index: dict[str, IndexedItem],
    issues: Sequence[Issue],
    candidates: Sequence[str],
    version: str = VERIFY_VERSION,
) -> str:
    text = (PROMPTS / f"{version}.md").read_text(encoding="utf-8")
    blocks = []
    for i in issues:
        if not i.facts_involved:
            continue
        items = describe_items(index, set(i.facts_involved)).splitlines()
        blocks.append("\n".join([f"- {i.agent} ({i.kind}): {i.issue}", *("  " + x for x in items)]))
    problems = "\n".join(blocks)
    return (
        text.replace("{flow}", describe_flow(agents))
        .replace("{problems}", problems or "(none)")
        .replace("{candidates}", describe_items(index, set(candidates)))
    )


# ------------------------------------------------------------------- the reviewer


class SingleReviewer:
    """One strong LLM call per pass."""

    def __init__(self, model: BaseChatModel | None = None, prompt_version: str = PROMPT_VERSION):
        self.model = model
        self.prompt_version = prompt_version

    def _model(self) -> BaseChatModel:
        if self.model is None:
            self.model = strong()
        return self.model

    async def review(
        self, state: dict[str, Any], agents: Sequence[AgentSpec], index: dict[str, IndexedItem]
    ) -> list[Finding]:
        if not index:
            return []
        prompt = build_prompt(state, agents, index, self.prompt_version)
        result = await self._model().with_structured_output(ReviewOut).ainvoke(prompt)
        out = result if isinstance(result, ReviewOut) else ReviewOut.model_validate(result)
        return [Finding(**f.model_dump()) for f in out.findings]

    async def verify(
        self,
        agents: Sequence[AgentSpec],
        index: dict[str, IndexedItem],
        issues: Sequence[Issue],
        candidates: Sequence[str],
    ) -> list[str]:
        if not candidates:
            return []
        prompt = build_verify_prompt(agents, index, issues, candidates)
        result = await self._model().with_structured_output(VerifyOut).ainvoke(prompt)
        out = result if isinstance(result, VerifyOut) else VerifyOut.model_validate(result)
        allowed = set(candidates)
        return [fid for fid in out.affected if fid in allowed]  # never an ID it wasn't shown
