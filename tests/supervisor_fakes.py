"""Fake agents and a scripted reviewer for the Supervisor tests (no LLM, no network)."""

from __future__ import annotations

from collections import Counter
from typing import Any, NotRequired

from langgraph.graph import END, StateGraph

from app.phases.research.feedback import feedback_for
from app.phases.research.flow import LoopState
from app.phases.research.flow_graph import wire_review_loop
from app.phases.research.graph import FLOW
from app.phases.research.supervisor.supervisor import Supervisor


def fact(label: str, value: Any, *, evidence: bool = True, ref: str = "fake://source") -> dict:
    out: dict[str, Any] = {"label": label, "value": value, "unit": None}
    if evidence:
        out["evidence"] = {
            "fact_type": "retrieved",
            "source": {"kind": "api", "ref": ref, "title": None},
            "retrieved_at": "2026-12-10T12:00:00Z",
        }
    return out


class FakeState(LoopState):
    concept_id: str
    inputs: dict[str, Any]
    site_analysis: NotRequired[Any]
    market: NotRequired[Any]
    competitors: NotRequired[Any]
    competitor_places: NotRequired[Any]
    competitor_expert_answers: NotRequired[Any]
    segments: NotRequired[Any]
    gaps: NotRequired[Any]


class FakeAgents:
    """One fake node per agent in FLOW. Counts real runs, records the feedback each run got,
    and returns `outputs[name]` (a dict, or a function of (feedback, run number))."""

    def __init__(self, outputs: dict[str, Any] | None = None):
        self.calls: Counter[str] = Counter()
        self.feedback: dict[str, list[list[dict]]] = {}
        self.outputs = outputs or {}

    def node_for(self, name: str, writes: str, also_writes: tuple[str, ...]):
        async def node(state, config):
            self.calls[name] += 1
            feedback = feedback_for(state, name)
            self.feedback.setdefault(name, []).append(feedback)
            out = self.outputs.get(name)
            if callable(out):
                out = out(feedback, self.calls[name])
            if out is None:
                out = {"summary": f"{name} ok", "facts": [fact(f"{name} fact", self.calls[name])]}
            return {
                writes: out,
                **{k: {"from": name, "run": self.calls[name]} for k in also_writes},
            }

        return node

    def nodes(self):
        return {a.name: self.node_for(a.name, a.writes, a.also_writes) for a in FLOW}


def build_fake_graph(agents: FakeAgents, supervisor: Supervisor, checkpointer=None):
    builder = StateGraph(FakeState)
    wire_review_loop(
        builder,
        FLOW,
        agents.nodes(),
        supervisor=supervisor.review_node,
        decide=supervisor.decide_node(None),
        ask=supervisor.ask_node,
        recommend=supervisor.recommend_node,
        done_node="finish",
    )
    builder.add_node("finish", lambda state: {})
    builder.add_edge("finish", END)
    return builder.compile(checkpointer=checkpointer)


class ScriptedReviewer:
    """Returns the next list of findings on each call (the last one repeats). The second pass
    returns `affected` (default: every candidate it is shown) and records what it was shown."""

    def __init__(self, *rounds: list, affected: list[str] | None = None):
        self.rounds = list(rounds) or [[]]
        self.calls = 0
        self.affected = affected
        self.verified: list[list[str]] = []

    async def review(self, state, agents, index):
        result = self.rounds[min(self.calls, len(self.rounds) - 1)]
        self.calls += 1
        return result

    async def verify(self, agents, index, issues, candidates):
        self.verified.append(list(candidates))
        if self.affected is None:
            return list(candidates)
        return [c for c in candidates if c in self.affected]


class FixedRecommender:
    """Recommends nothing (or a fixed list) and records the open issues it was given."""

    def __init__(self, recs: list | None = None):
        self.recs = recs or []
        self.seen: list[list[str]] = []

    async def recommend(self, state, summaries, open_issues):
        self.seen.append(list(open_issues))
        return self.recs
