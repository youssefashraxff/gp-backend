"""
Static Human-in-the-Loop (HITL) for the Site Analysis Agent: the site-specific part.

The pause/resume logic itself is shared by every agent and lives in
`app/shared/hitl/escalation.py` (`Escalator`). This module only adapts it to the site
agent's state:
    - its questions are plain dicts made by `tools/facts.ask()` (field, question, reason,
      choices, human_only), with no candidate facts: the site agent only raises a question
      when it has no grounded fact for that field;
    - its facts are its own dicts ({claim, value, type, evidence}), so `schema_fact()` turns
      them into gp-schemas Facts (the context the expert sees) and `answer_fact()` turns an
      expert answer back into a site fact.

Workflow:
    1. analyse (site_analysis.py): the costly LLM/API work; raises the open questions.
    2. decide_node: shared Escalator.decide() -> reused answers become facts now, the rest
       is queued in `to_ask`, every decision goes into `escalation_log`.
    3. next_step: questions queued -> ask_expert, otherwise -> summarise.
    4. ask_node: shared Escalator.ask() -> ONE interrupt with all questions; on resume the
       checked answers become expert facts, sourced to their escalation ids.
    5. summarise: rewrites the summary with the expert's answers.

Graph flow:
    analyse -> decide_escalations --(questions?)--> ask_expert -> summarise
                                  \\----(none)----------------->/
"""

from __future__ import annotations

from typing import Any

from app.phases.research.site.tools.facts import fact
from app.shared.hitl import (
    Escalator,
    ExpertAnswer,
    ExpertAnswerStore,
    answered_rows,
    route_if_questions,
)
from app.shared.schemas_generated.escalation_schema import PhaseName
from app.shared.schemas_generated.evidence_schema import Evidence, Fact, FactType, Kind, Source

AGENT = "site_analysis"
# The shared flow for this agent: ids look like "<concept_id>:research:site_analysis:<field>".
ESCALATOR = Escalator(phase=PhaseName.research, agent=AGENT)

_SOURCE_KIND = {
    "retrieved": Kind.api,
    "computable": Kind.function,
    "expert": Kind.escalation,
}


# Identify the current concept
def concept_of(state: Any) -> str:
    """The concept id, or the site name for local runs that have no concept yet."""
    return state.get("concept_id") or state["site"]["name"]


def escalation_id(concept_id: str, field: str) -> str:
    """Stable id of a site question (kept for callers; the shared Escalator makes it)."""
    return ESCALATOR.escalation_id(concept_id, field)


# Convert site facts into the shared Fact schema
def schema_fact(site_fact: dict[str, Any]) -> Fact:
    """Only converts the agent's fact dict to the shared schema representation."""
    kind = site_fact["type"]
    return Fact(
        label=site_fact["claim"],
        value=site_fact["value"],
        evidence=Evidence(
            fact_type=FactType(kind),
            source=Source(kind=_SOURCE_KIND[kind], ref=site_fact["evidence"]["source"], title=None),
            retrieved_at=site_fact["evidence"]["retrieved_at"],
        ),
    )


# The expert's answer becomes a new fact, sourced to the escalation (spec 5.4 step 6).
def answer_fact(answer: ExpertAnswer) -> dict[str, Any]:
    """The expert's answer as a site fact, sourced to its escalation.
    `field` says which question it answers, so the final summary can drop that "?" line."""
    found = fact(
        f"{answer.question} Expert answer: {answer.value}",
        answer.value,
        "expert",
        answer.escalation_id,
        answer.answered_at,
    )
    return {**found, "field": answer.field}


# Decide which questions to ask, and which are answered from the store.
def make_decide_node(store: ExpertAnswerStore | None):
    def decide_node(state: Any) -> dict[str, Any]:
        plan = ESCALATOR.decide(
            state["escalations"],  # the site's question dicts
            concept_id=concept_of(state),
            site_name=state["site"]["name"],
            context=[schema_fact(f) for f in state["facts"]],
            store=store,
        )
        return {
            "facts": list(state["facts"]) + [answer_fact(a) for a in plan.reused],
            "to_ask": plan.to_ask,
            "expert_answers": [],
            "escalation_log": plan.log,
        }

    return decide_node


# Ask all the queued questions in one pause; the answers become new facts.
def ask_node(state: Any) -> dict[str, Any]:
    answers = ESCALATOR.ask(state["to_ask"])  # the graph pauses here until resumed
    return {
        "to_ask": [],
        "facts": list(state["facts"]) + [answer_fact(a) for a in answers],
        "expert_answers": answered_rows(answers),
    }


# Conditional edge: ask the queued questions (one pause), or go straight to the final summary.
next_step = route_if_questions("ask_expert", "summarise")
