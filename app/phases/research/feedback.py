"""What the Supervisor sends back to an agent it wants rerun (spec 5.9), and how the agent
reads it.

The Supervisor (spec 6.6) writes `FeedbackItem`s into the `supervisor_feedback` state key.
Every agent node calls `feedback_for(state, <its name>)` and passes the items into its input;
the agent adds `feedback_text(items)` to its main prompt. On a first run there is no feedback,
so the input and the prompts stay exactly as they were.

Each kind of problem comes with a short repair instruction and what the agent must not do
while fixing it (the per-category "patch library" idea of the EDGE paper, Hou et al.,
Findings of EMNLP 2026, appendix A.2): a rerun should fix the named problem and nothing else,
and never by inventing evidence.
"""

from __future__ import annotations

import operator
from collections.abc import Sequence
from typing import Annotated, Any, Literal, NotRequired, TypedDict

from langchain_core.messages import HumanMessage

# The kinds of problems the Supervisor raises.
FeedbackKind = Literal[
    "missing_evidence",  # a fact or claim with no usable source
    "not_covered",  # a business type the user asked for has no answer
    "unknown_citation",  # a claim cites something its agent never read
    "contradiction",  # two agents disagree, and this agent's fact is the one to fix
    "built_on_wrong_fact",  # this agent's fact is wrong, and a later agent built on it
    "uses_wrong_fact",  # this agent's claim rests on an earlier fact that is being corrected
    "expert_corrected",  # the expert changed an answer this agent used
    "unsupported",  # a summary sentence or claim that none of its cited facts backs
    "other",
]


class FeedbackFact(TypedDict):
    id: str  # the Supervisor's own fact id, e.g. "competitors.f3" (the agent never sees it)
    label: str  # how the fact reads, e.g. "Cafe One: rating"
    path: str  # where it sits in the agent's output, e.g. "by_business_type[0].competitors[1]"


class FeedbackItem(TypedDict):
    """One problem for one agent (spec 5.9: {agent, issue, facts_involved}, plus the rest)."""

    round: int  # the rerun round it is for (1 or 2)
    agent: str  # the agent that must fix it
    kind: FeedbackKind
    issue: str  # what is wrong, in one or two sentences
    facts_involved: list[str]  # fact ids
    facts: list[FeedbackFact]  # the same facts, by label and path
    reason: str  # why this agent was blamed


class FeedbackState(TypedDict):
    """The state keys the feedback travels in. A phase's state type inherits these."""

    # grows over the rounds (list reducer, spec 5.7); each item says its round
    supervisor_feedback: NotRequired[Annotated[list[dict[str, Any]], operator.add]]
    rerun_round: NotRequired[int]  # 0 on the first pass, then 1, 2


# kind -> (what to do, what not to do)
REPAIR: dict[str, tuple[str, list[str]]] = {
    "missing_evidence": (
        "Give each fact named below a real source from your tools, or ask the expert instead "
        "of stating it.",
        ["Do not invent a source, a URL or a number.", "Do not remove facts that are fine."],
    ),
    "not_covered": (
        "Cover each business type named below, or ask the expert if none exist near the site.",
        ["Do not list a place that your tools did not return.", "Do not drop types you found."],
    ),
    "unknown_citation": (
        "Cite only facts from your inputs. Replace or remove the citations named below.",
        ["Do not cite a fact that is not in your inputs."],
    ),
    "contradiction": (
        "Another agent's evidence disagrees with the fact named below. Check it against your "
        "sources and correct it, or say why your source is right.",
        ["Do not copy the other agent's value without a source of your own."],
    ),
    "built_on_wrong_fact": (
        "A later agent built on the fact named below, and the evidence shows it is wrong. "
        "Check it against your sources and correct it.",
        ["Do not change facts that were not named."],
    ),
    "uses_wrong_fact": (
        "A fact from an earlier agent that the item below rests on is being corrected. Rebuild "
        "the item on your corrected input, or drop it if that no longer supports it.",
        ["Do not keep a claim whose support was removed.", "Do not invent new support."],
    ),
    "expert_corrected": (
        "The expert changed an answer you used (below). Rebuild your answer with the new one: "
        "it is reused automatically, so do not ask the same question again.",
        ["Do not keep anything that rested only on the old answer."],
    ),
    "unsupported": (
        "Make the summary or claim named below say only what its facts show, or add the "
        "fact that supports it.",
        ["Do not add a claim without a fact behind it."],
    ),
    "other": ("Fix the problem below.", ["Do not invent evidence."]),
}


def feedback_for(state: Any, agent: str) -> list[dict[str, Any]]:
    """This agent's feedback from the current round only ([] on a first run): the items of
    earlier rounds were already handled by the earlier reruns. Each item has the
    `FeedbackItem` shape; it is typed as a plain dict because the state stores it as one."""
    current = state.get("rerun_round", 0)
    return [
        item
        for item in state.get("supervisor_feedback", [])
        if item.get("agent") == agent and item.get("round") == current
    ]


def feedback_text(items: Sequence[dict[str, Any]]) -> str:
    """The feedback as a block for the agent's prompt ("" when there is none). Facts are named
    by label and path: the agents never see the Supervisor's fact ids."""
    if not items:
        return ""
    lines = [
        "## The Supervisor reviewed your last answer and found these problems",
        "Fix each one in this answer. Keep everything else as it was.",
    ]
    for item in items:
        kind = str(item.get("kind") or "other")
        todo, dont = REPAIR.get(kind, REPAIR["other"])
        lines.append(f"- Problem ({kind}): {item.get('issue', '')}")
        for fact in item.get("facts") or []:
            lines.append(f"  - fact: {fact.get('label', '?')} (at {fact.get('path', '?')})")
        lines.append(f"  - What to do: {todo}")
        lines.extend(f"  - {rule}" for rule in dont)
    return "\n".join(lines)


def with_feedback(text: str, items: Sequence[dict[str, Any]] | None) -> str:
    """`text` with the feedback block added at the end; unchanged when there is none."""
    block = feedback_text(items or [])
    return f"{text}\n\n{block}" if block else text


def with_feedback_model(model: Any, items: Sequence[dict[str, Any]] | None) -> Any:
    """`model` that also sends the feedback block as one more message on every call, for an
    agent that builds its prompts deep inside a node (Competitors' classification). Without
    feedback it is `model` itself, unchanged."""
    block = feedback_text(items or [])
    return _FeedbackModel(model, block) if block else model


class _FeedbackModel:
    def __init__(self, model: Any, block: str):
        self.model = model
        self.block = block

    def with_structured_output(self, schema: Any, **kwargs: Any) -> _FeedbackCall:
        return _FeedbackCall(self.model.with_structured_output(schema, **kwargs), self.block)


class _FeedbackCall:
    def __init__(self, runnable: Any, block: str):
        self.runnable = runnable
        self.block = block

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> Any:
        if isinstance(messages, list):
            messages = [*messages, HumanMessage(content=self.block)]
        else:
            messages = f"{messages}\n\n{self.block}"
        return await self.runnable.ainvoke(messages, config, **kwargs)
