"""
Static Human-in-the-Loop (HITL) workflow for the Site Analysis Agent.

This module handles unresolved site analysis questions by reusing
previously stored expert answers or requesting human intervention.

Workflow:
    1. Receive site facts and unresolved questions from the analyse node.

    2. Decide (decide_node):
       - Remove duplicate questions by field.
       - Call should_escalate() for each unresolved question.
       - Reuse previously stored expert answers as grounded facts.
       - Build escalation payloads for questions requiring human input.
       - Record escalation decisions for traceability.

    3. Route (next_step):
       - If questions are queued, proceed to ask_expert.
       - Otherwise, proceed directly to summarise.

    4. Interrupt (ask_node):
       - Group all queued escalations into one interruption payload.
       - Pause LangGraph execution using interrupt().
       - Preserve graph state through the configured checkpointer.

    5. Resume (ask_node):
       - Receive expert answers through Command(resume=...).
       - Validate that every queued question is answered exactly once.
       - Convert expert answers into evidence-backed facts.
       - Mark returned escalation records as answered.
       - Clear the pending escalation queue.

    6. Continue to the summarise node:
       - Incorporate expert facts into the final site analysis summary.

Graph flow:
    analyse -> decide_node -> next_step
                                  |
                    +-------------+-------------+
                    |                           |
              Questions queued           No questions queued
                    |                           |
                ask_expert                      |
              (interrupt/resume)                |
                    |                           |
                    +----------> summarise <----+

Design decisions:
    - Static HITL: unresolved questions are evaluated after analysis,
      rather than interrupting individual tool calls.

    - Single interruption: all required questions are presented
      together in one pause.

    - Stable escalation IDs: the same concept and field always
      generate the same escalation ID.

    - Answer reuse: previously answered questions are not asked again.

    - Evidence traceability: expert answers become facts sourced
      to their corresponding escalation IDs.

    - Replay safety: LangGraph re-executes the interrupted node
      from its beginning on resume. Therefore, expensive LLM/API
      calls remain in the separate analyse node.

    - Database separation: this module does not write to the database.
      Escalation records are persisted by the run_phase activity,
      while expert answers are saved through the escalation API.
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

# Identify the current concept
# This function retrieves the concept ID from the LangGraph state.
def concept_of(state: Any) -> str:
    """The concept id, or the site name for local runs that have no concept yet."""
    return state.get("concept_id") or state["site"]["name"]

# This function generates a stable escalation ID for a given concept and field.
def escalation_id(concept_id: str, field: str) -> str:
    """Stable id: the same question for the same concept always has the same id, so a
    replayed node and the expert's answer refer to the same escalation."""
    return f"{concept_id}:research:{AGENT}:{field}"

# Convert site facts into the shared Fact schema
def schema_fact(site_fact: dict[str, Any]) -> Fact:
    """This function only converts the data representaion of the fact from the agent to 
    the shared schema representation."""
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
# Convert expert answers into site facts
def answer_fact(field: str, question: str, answer: Any, esc_id: str, at: str) -> dict[str, Any]:
    """The expert's answer as a site fact, sourced to the escalation (spec 5.4 step 6).
    `field` says which question it answers, so the final summary can drop that "?" line."""
    found = fact(f"{question} Expert answer: {answer}", answer, "expert", esc_id, at)
    return {**found, "field": field}


def _log_row(entry: DecisionLogEntry) -> dict[str, Any]:
    """Convert a DecisionLogEntry to a dict for the checkpointer."""
    row = asdict(entry) # convert the dataclass to a dict
    row["action"] = entry.action.value  # plain values, so the checkpointer can save it
    return row

# This node for the agent to decide which questions to escalate, and which to answer from the store.
def make_decide_node(store: ExpertAnswerStore | None):
    def decide_node(state: Any) -> dict[str, Any]:
        # First initialize the required infromation 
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
                """This is the Escalation Payload It contains everything needed to represent an individual question, 
                including its evidence, available choices, status and reason for escalation."""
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
                # The question is queued to be asked in the next node, and the log records the decision.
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
    """This function validates the human responses before allowing them to become facts
    Check the resume value and return {escalation_id: answer}.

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
    """The envelope is the interruption payload,
      which contains all the queued questions to be asked to the expert."""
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

# This is a conditionale edge: if there are queued questions, go to the ask_node; 
# otherwise go straight to the final summary.
def next_step(state: Any) -> str:
    """Ask the queued questions (one pause), or go straight to the final summary."""
    return "ask_expert" if state.get("to_ask") else "summarise"
