"""The site agent's side of the shared "ask the expert" flow (app/shared/hitl/escalation.py).

    analyse -> decide_escalations --(questions?)--> ask_expert -> summarise
                                  \\----(none)----------------->/

The site agent never has candidate facts: it raises a question only when it found nothing.
Its facts are its own dicts, so schema_fact() turns them into gp-schemas Facts and
answer_fact() turns an expert answer back into a site fact.
"""

from __future__ import annotations

from typing import Any

from app.phases.research.site.tools.facts import fact
from app.shared.hitl.escalation import AnswerLookup, Escalator, ExpertAnswer
from app.shared.schemas_generated.escalation_schema import PhaseName
from app.shared.schemas_generated.evidence_schema import Evidence, Fact, FactType, Kind, Source

ESCALATOR = Escalator(phase=PhaseName.research, agent="site_analysis")

_SOURCE_KIND = {"retrieved": Kind.api, "computable": Kind.function, "expert": Kind.escalation}


def schema_fact(site_fact: dict[str, Any]) -> Fact:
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


def answer_fact(answer: ExpertAnswer) -> dict[str, Any]:
    """The answer as a site fact sourced to its escalation (spec 5.4 step 6). `field` lets the
    final summary drop the "?" line it answers."""
    claim = f"{answer.question} Expert answer: {answer.value}"
    found = fact(claim, answer.value, "expert", answer.escalation_id, answer.answered_at)
    return {**found, "field": answer.field}


def make_decide_node(lookup: AnswerLookup | None):
    def decide_node(state: Any) -> dict[str, Any]:
        reused, to_ask = ESCALATOR.decide(
            state["escalations"],
            # local runs have no concept yet: the site name stands in
            concept_id=state.get("concept_id") or state["site"]["name"],
            context=[schema_fact(f) for f in state["facts"]],
            lookup=lookup,
        )
        return {"facts": state["facts"] + [answer_fact(a) for a in reused], "to_ask": to_ask}

    return decide_node


def ask_node(state: Any) -> dict[str, Any]:
    answers = ESCALATOR.ask(state["to_ask"])  # the graph pauses here until resumed
    return {"to_ask": [], "facts": state["facts"] + [answer_fact(a) for a in answers]}


def next_step(state: Any) -> str:
    return "ask_expert" if state.get("to_ask") else "summarise"
