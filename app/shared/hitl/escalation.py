"""The shared "ask the expert" flow (spec 5.4): every agent imports it to pause once for the expert.

    decide(): for each question, reuse an earlier answer, or queue it (decide.should_escalate()).
    ask():    one interrupt() with all queued questions; returns the checked answers.
    nodes():  the two graph nodes built from them, for an agent's graph.

decide() and ask() must sit in DIFFERENT graph nodes, and nothing costly may come before ask()
in its node: LangGraph re-runs the paused node from its first line on resume.
No database writes here: run_phase saves the escalation rows, the API saves the answers.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from langgraph.types import interrupt

from app.shared.hitl.decide import should_escalate
from app.shared.schemas_generated.escalation_schema import Escalation, PhaseName, Status
from app.shared.schemas_generated.evidence_schema import Fact

# The interrupt payload type for "questions for the expert". The phase interface looks for it.
INTERRUPT_TYPE = "escalations"

# (concept_id, field) -> the newest answered escalation row, or None (db.latest_answer).
AnswerLookup = Callable[[str, str], dict[str, Any] | None]


@dataclass(frozen=True)
class ExpertAnswer:
    """An answer from the expert, given now (after the pause) or earlier (reused)."""

    field: str
    question: str
    value: str
    escalation_id: str  # the fact's source: Kind.escalation, ref=escalation_id
    answered_at: str  # ISO time


@dataclass(frozen=True)
class Escalator:
    """The shared escalation flow for one agent of one phase."""

    phase: PhaseName
    agent: str

    def escalation_id(self, concept_id: str, field: str) -> str:
        """Stable id: a replayed node and the expert's answer refer to the same escalation."""
        return f"{concept_id}:{self.phase.value}:{self.agent}:{field}"

    def decide(
        self,
        questions: Sequence[dict[str, Any]],
        *,
        concept_id: str,
        context: Sequence[Fact] = (),
        lookup: AnswerLookup | None = None,
    ) -> tuple[list[ExpertAnswer], list[dict[str, Any]]]:
        """(answers reused from earlier, questions to ask). One question per field.

        `questions`: {field, question, reason, choices, candidates?}; `context`: the facts the
        agent has so far, shown to the expert with each question."""
        reused: list[ExpertAnswer] = []
        to_ask: list[dict[str, Any]] = []
        seen: set[str] = set()
        context_rows = [c.model_dump(mode="json") for c in context]
        for q in questions:
            field = q["field"]
            if field in seen:
                continue
            seen.add(field)
            row = lookup(concept_id, field) if lookup else None
            if row is not None:
                reused.append(
                    ExpertAnswer(
                        field,
                        q["question"],
                        row["answer"],
                        row["escalation_id"],
                        row["answered_at"],
                    )
                )
            elif should_escalate(q.get("candidates", ())):
                esc = Escalation(
                    escalation_id=self.escalation_id(concept_id, field),
                    concept_id=concept_id,
                    phase=self.phase,
                    agent=self.agent,
                    question=q["question"],
                    reason=q["reason"],
                    context=context_rows,  # type: ignore[arg-type]
                    choices=list(q["choices"]),
                    allow_free_text=True,
                    status=Status.open,
                    created_at=datetime.now(UTC),
                )
                to_ask.append({"field": field, "escalation": esc.model_dump(mode="json")})
        return reused, to_ask

    def ask(self, to_ask: list[dict[str, Any]]) -> list[ExpertAnswer]:
        """Pause with every queued question; on resume, return the checked answers in order."""
        if not to_ask:
            return []
        envelope = {"type": INTERRUPT_TYPE, "agent": self.agent, "escalations": to_ask}
        answers = validate_answers(interrupt(envelope), to_ask)
        at = datetime.now(UTC).isoformat()
        return [
            ExpertAnswer(
                item["field"],
                item["escalation"]["question"],
                answers[item["escalation"]["escalation_id"]],
                item["escalation"]["escalation_id"],
                at,
            )
            for item in to_ask
        ]

    def nodes(
        self,
        lookup: AnswerLookup | None,
        *,
        to_fact: Callable[[ExpertAnswer], Any],
        to_schema: Callable[[Any], Fact],
    ):
        """(decide_node, ask_node) for an agent's graph. They read the state keys `escalations`
        (the agent's questions), `facts`, `concept_id` (or `site.name` in local runs) and
        `to_ask`. `to_fact` turns an answer into one of the agent's facts; `to_schema` turns
        one of its facts into a gp-schemas Fact (the context the expert sees)."""

        def decide_node(state: Any) -> dict[str, Any]:
            reused, to_ask = self.decide(
                state["escalations"],
                concept_id=state.get("concept_id") or state["site"]["name"],
                context=[to_schema(f) for f in state["facts"]],
                lookup=lookup,
            )
            return {"facts": state["facts"] + [to_fact(a) for a in reused], "to_ask": to_ask}

        def ask_node(state: Any) -> dict[str, Any]:
            answers = self.ask(state["to_ask"])  # the graph pauses here until resumed
            return {"to_ask": [], "facts": state["facts"] + [to_fact(a) for a in answers]}

        return decide_node, ask_node


def validate_answers(resume: Any, queued: list[dict[str, Any]]) -> dict[str, str]:
    """Check the resume value {"answers": [{escalation_id, answer}]} and return
    {escalation_id: answer}: every queued question answered once, with non-empty text."""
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
        answers[esc_id] = text.strip()
    missing = set(by_id) - set(answers)
    if missing:
        raise ValueError(f"No answer for: {sorted(missing)}")
    return answers
