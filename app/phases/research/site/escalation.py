"""Site analysis -> human expert: decide with should_escalate(), then pause ONCE with interrupt().

Two graph nodes, used by `site_analysis.build_site_graph`:

- `decide_node` runs once. For every open question the agent raised, it calls
  `should_escalate()`. If the expert already answered that field (the answer store), the
  stored answer becomes an `expert` fact and nobody is asked. Otherwise the question is
  queued as a gp-schemas `Escalation` row.
- `ask_node` sends ALL queued questions in one `interrupt()` (decided: one pause, one card
  with every question). The interrupt payload is an envelope:

      {"type": "escalations", "agent": "site_analysis",
       "escalations": [{"field": "zoning", "escalation": {...escalation row...}}, ...]}

  and the graph continues with one answer per question:

      Command(resume={"answers": [{"escalation_id": ..., "answer": ...}, ...]})

The graph never writes to the database. On resume LangGraph re-runs the paused node from its
first line, so a write there would run twice; the `run_phase` activity saves the rows instead
(spec 5.4 step 2). The costly `analyse` node (LLM + paid APIs) is a separate node, so it is
never re-run on resume.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any

from langgraph.types import interrupt

from app.phases.research.site.tools.facts import fact
from app.shared.hitl import (
    DecisionLogEntry,
    EscalationContext,
    ExpertAnswerStore,
    should_escalate,
)
from app.shared.schemas_generated.escalation_schema import Escalation, PhaseName, Status
from app.shared.schemas_generated.evidence_schema import Evidence, Fact, FactType, Kind, Source

AGENT = "site_analysis"
_SOURCE_KIND = {
    "retrieved": Kind.api,
    "computable": Kind.function,
    "expert": Kind.escalation,
}


def concept_of(state: Any) -> str:
    """The concept id, or the site name for local runs that have no concept yet."""
    return state.get("concept_id") or state["site"]["name"]


def escalation_id(concept_id: str, field: str) -> str:
    """Stable id: the same question for the same concept always has the same id, so a
    replayed node and the expert's answer refer to the same escalation."""
    return f"{concept_id}:research:{AGENT}:{field}"


def schema_fact(site_fact: dict[str, Any]) -> Fact:
    """A site fact dict (tools/facts.py) as a gp-schemas `Fact`, for the escalation context."""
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


def answer_fact(field: str, question: str, answer: Any, esc_id: str, at: str) -> dict[str, Any]:
    """The expert's answer as a site fact, sourced to the escalation (spec 5.4 step 6).
    `field` says which question it answers, so the final summary can drop that "?" line."""
    found = fact(f"{question} Expert answer: {answer}", answer, "expert", esc_id, at)
    return {**found, "field": field}


def _log_row(entry: DecisionLogEntry) -> dict[str, Any]:
    row = asdict(entry)
    row["action"] = entry.action.value  # plain values, so the checkpointer can save it
    return row

# This node for the agent to decide which questions to escalate, and which to answer from the store.
def make_decide_node(store: ExpertAnswerStore | None):
    def decide_node(state: Any) -> dict[str, Any]:
        concept_id = concept_of(state)
        site_name = state["site"]["name"]
        context = [schema_fact(f) for f in state["facts"]]
        facts = list(state["facts"])
        to_ask: list[dict[str, Any]] = []
        log: list[DecisionLogEntry] = []
        seen: set[str] = set()

        for question in state["escalations"]:
            field = question["field"]
            if field in seen:  # one escalation per field, so its id stays unique
                continue
            seen.add(field)

            # candidate_value=None: the agent raises a question only when it has no
            # grounded fact for that field.
            decision = should_escalate(
                AGENT,
                field,
                None,
                EscalationContext(
                    concept_id=concept_id,
                    site_name=site_name,
                    human_only=question.get("human_only", False),
                    suggested_question=question["question"],
                    suggested_choices=question["choices"],
                    evidence_context=context,
                ),
                store=store,
                on_decision=log.append,
            )

            if decision.stored_answer is not None:  # answered before: reuse, don't ask again
                stored = decision.stored_answer
                facts.append(
                    answer_fact(
                        field,
                        question["question"],
                        stored.value,
                        stored.evidence.source.ref,
                        stored.evidence.retrieved_at.isoformat(),
                    )
                )
            elif decision.escalate:
                payload = Escalation(
                    escalation_id=escalation_id(concept_id, field),
                    concept_id=concept_id,
                    phase=PhaseName.research,
                    agent=AGENT,
                    question=decision.question or question["question"],
                    reason=question["reason"],
                    context=[c.model_dump(mode="json") for c in context],  # type: ignore[misc]
                    choices=list(decision.choices),
                    allow_free_text=decision.allow_free_text,
                    scorer_score=decision.scorer_score,
                    status=Status.open,
                    created_at=datetime.now(UTC),
                )
                to_ask.append({"field": field, "escalation": payload.model_dump(mode="json")})

        return {
            "facts": facts,
            "to_ask": to_ask,
            "expert_answers": [],
            "escalation_log": [_log_row(e) for e in log],
        }

    return decide_node


INTERRUPT_TYPE = "escalations"

# checks the answers in the resume value, and returns them as {escalation_id: answer} dict.
def _answers(resume: Any, queued: list[dict[str, Any]]) -> dict[str, str]:
    """Check the resume value and return {escalation_id: answer}.

    It must answer every queued question exactly once, with non-empty text that is one of the
    choices when free text is not allowed."""
    rows = resume.get("answers") if isinstance(resume, dict) else None
    if not isinstance(rows, list):
        raise ValueError(f'Resume with {{"answers": [...]}}, got {resume!r}')
    by_id = {item["escalation"]["escalation_id"]: item["escalation"] for item in queued}
    answers: dict[str, str] = {}
    for row in rows:
        esc_id = row.get("escalation_id") if isinstance(row, dict) else None
        text = row.get("answer") if isinstance(row, dict) else None
        if not isinstance(esc_id, str) or esc_id not in by_id:
            raise ValueError(f"Answer for an unknown escalation: {esc_id!r}")
        if esc_id in answers:
            raise ValueError(f"Two answers for escalation {esc_id!r}")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"The answer to {esc_id!r} must be non-empty text, got {text!r}")
        esc = by_id[esc_id]
        if not esc["allow_free_text"] and text.strip() not in esc["choices"]:
            raise ValueError(f"The answer to {esc_id!r} must be one of {esc['choices']}")
        answers[esc_id] = text.strip()
    missing = set(by_id) - set(answers)
    if missing:
        raise ValueError(f"No answer for: {sorted(missing)}")
    return answers

# Sends all the queued questions in one pause, 
# and returns the expert's answers as new facts and answered escalations.
def ask_node(state: Any) -> dict[str, Any]:
    queued = state["to_ask"]
    envelope = {"type": INTERRUPT_TYPE, "agent": AGENT, "escalations": queued}

    answers = _answers(interrupt(envelope), queued)  # the graph pauses here until resumed

    at = datetime.now(UTC).isoformat()
    facts = list(state["facts"])
    answered = []
    for item in queued:  # in the order asked, so the fact numbers are stable
        esc = item["escalation"]
        answer = answers[esc["escalation_id"]]
        facts.append(answer_fact(item["field"], esc["question"], answer, esc["escalation_id"], at))
        answered.append(
            {**esc, "status": Status.answered.value, "answer": answer, "answered_at": at}
        )
    return {"to_ask": [], "facts": facts, "expert_answers": answered}


def next_step(state: Any) -> str:
    """Ask the queued questions (one pause), or go straight to the final summary."""
    return "ask_expert" if state.get("to_ask") else "summarise"
