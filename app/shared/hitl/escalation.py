"""
Shared escalation flow for every agent: decide, pause once for the expert, resume.

Any agent (site, market, segments, competitors, gaps, and later phases) uses this module to
turn its open questions into ONE pause for the expert (spec 5.4). It moved here from
`app/phases/research/site/escalation.py`, so every agent pauses, resumes and checks answers
the same way.

What is shared, and what stays in the agent:
    Shared (this module)                    | Agent (its own folder)
    ----------------------------------------+------------------------------------------------
    should_escalate() for each question     | which questions it has (EscalationRequest)
    one question per field (no duplicates)  | what it already found, as gp-schemas Facts
    stable escalation ids                   |   (the `context` the expert sees)
    the Escalation rows + interrupt envelope| how an answer becomes one of ITS facts
    interrupt() + checking the answers      |   (site: its own fact dicts; others may use
    the decision log rows                   |   ExpertAnswer.as_fact() directly)
                                            | the graph nodes, its state keys, the routing

Agents are not all like site analysis, so nothing here reads the agent's state:
    - A question may come WITH candidate facts (e.g. two sources disagree on a rent): pass
      them in `EscalationRequest.candidates`. should_escalate() then decides "proceed",
      "assume_and_flag" (grounded but thin) or "ask_human" (conflict, ungrounded).
      Site analysis never has candidates: it only raises a question when it has no fact.
    - Every question needs a `field` (the agent's key for it, e.g. "zoning"): it is saved in
      the escalations table, and should_escalate() and the answer store work by it. Build
      question dicts with the shared `ask(..., field=...)` (app/shared/helpers.py).
    - The agent may be in any phase (`Escalator.phase`), and the expert may be shown any
      facts (`context`).
    - Answers come back as neutral `ExpertAnswer`s; the agent turns them into its own facts.

How to use it in an agent (two nodes, so the costly work is never re-run on resume):

    ESCALATOR = Escalator(phase=PhaseName.research, agent="market_research")

    def decide_node(state):                       # cheap, runs once
        plan = ESCALATOR.decide(
            [EscalationRequest(field="avg_rent", question=..., reason=..., choices=[...],
                               candidates=[fact_a, fact_b])],
            concept_id=state["concept_id"], site_name=..., context=state_facts, store=store,
        )
        new = [a.as_fact() for a in plan.reused]  # answered before: no question
        return {"to_ask": plan.to_ask, "escalation_log": plan.log, ...}

    def ask_node(state):                          # re-run from its first line on resume
        answers = ESCALATOR.ask(state["to_ask"])  # pauses here until the expert answers
        return {"to_ask": [], "expert_answers": answered_rows(answers), ...}

    builder.add_conditional_edges("decide", route_if_questions("ask_expert", "next"), ...)

Design decisions (unchanged from the site version):
    - One pause per agent, with all its questions (one interrupt()).
    - Stable escalation ids: `<concept_id>:<phase>:<agent>:<field>`, so a replayed node and
      the expert's answer refer to the same escalation.
    - Answer reuse: a field already answered (the answer store) is not asked again.
    - Replay safety: LangGraph re-runs the paused node from its first line on resume, so
      `decide()` and `ask()` must be in DIFFERENT nodes, and no LLM/API call may sit before
      `ask()` in its node.
    - No database writes here: run_phase saves the escalation rows, the API saves answers.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any, NotRequired, TypedDict

from langgraph.types import interrupt

from app.shared.hitl.decide import (
    DecisionLogEntry,
    EscalationAction,
    EscalationContext,
    EscalationStrategy,
    should_escalate,
)
from app.shared.hitl.store import ExpertAnswerStore, expert_fact
from app.shared.schemas_generated.escalation_schema import Escalation, PhaseName, Status
from app.shared.schemas_generated.evidence_schema import Fact
from app.shared.tools.base import ToolResult

# The interrupt payload type for "questions for the expert". The phase interface looks for it.
INTERRUPT_TYPE = "escalations"


class EscalationState(TypedDict):
    """State keys the shared flow uses. An agent's state can add them (inherit, or copy them).

    All are JSON-friendly, so the checkpointer can save them while the graph is paused."""

    to_ask: NotRequired[list]  # envelope items still waiting for the expert: {field, escalation}
    expert_answers: NotRequired[list]  # answered escalation rows (gp-schemas Escalation dicts)
    escalation_log: NotRequired[list]  # one should_escalate() decision per field


@dataclass(frozen=True)
class EscalationRequest:
    """One open question an agent raises. `field` is the agent's key for it (e.g. "zoning"):
    the answer store looks earlier answers up by it, and the log groups decisions by it."""

    field: str
    question: str
    reason: str
    choices: Sequence[str]
    human_only: bool = False  # no public source can ever answer it (e.g. zoning)
    # What the agent found for this field, if anything. Two that disagree -> ask the expert.
    candidates: Sequence[Fact] = ()
    tool_results: Sequence[ToolResult] = ()  # the lookups behind it (errors, empty, capped)
    conflicting: bool = False  # the agent already knows its sources disagree
    unverified: bool = False  # grounded but thin: proceed with a visible flag
    unverified_note: str | None = None

    @classmethod
    def from_dict(cls, item: dict[str, Any]) -> EscalationRequest:
        """From a plain question dict {field, question, reason, choices, human_only?}, as made
        by the shared `ask(..., field=...)` (app/shared/helpers.py).

        `field` is required: it is saved in the escalations table, and should_escalate() and
        the expert-answer store work by it."""
        field = item.get("field")
        if not isinstance(field, str) or not field.strip():
            raise ValueError(
                f"Question has no `field`: {item.get('question')!r}. Create it with "
                'ask(question, reason, choices, field="<your key, e.g. cafe_search>").'
            )
        return cls(
            field=field.strip(),
            question=item["question"],
            reason=item["reason"],
            choices=list(item["choices"]),
            human_only=item.get("human_only", False),
        )


@dataclass(frozen=True)
class ExpertAnswer:
    """An answer from the expert: given now (after the pause) or earlier (the answer store).

    Neutral on purpose: each agent turns it into its own kind of fact."""

    field: str
    question: str
    value: Any
    escalation_id: str  # the fact's source: Kind.escalation, ref=escalation_id
    answered_at: str  # ISO time
    reused: bool  # True: from the answer store, nothing was asked this run
    escalation: dict[str, Any] | None = None  # the answered row; None when reused

    def as_fact(self, label: str | None = None, *, unit: str | None = None) -> Fact:
        """The answer as a gp-schemas `expert` Fact sourced to its escalation."""
        return expert_fact(
            label or f"{self.question} Expert answer: {self.value}",
            self.value,
            self.escalation_id,
            unit=unit,
            retrieved_at=datetime.fromisoformat(self.answered_at),
        )


@dataclass
class EscalationPlan:
    """What `Escalator.decide()` found for one batch of questions."""

    to_ask: list[dict[str, Any]] = field(default_factory=list)  # for ask(): {field, escalation}
    reused: list[ExpertAnswer] = field(default_factory=list)  # answered before: don't ask
    proceed: list[str] = field(default_factory=list)  # fields whose candidates are fine
    flagged: list[dict[str, str]] = field(default_factory=list)  # [{field, note}]: keep + flag
    log: list[dict[str, Any]] = field(default_factory=list)  # one row per decision

    @property
    def has_questions(self) -> bool:
        return bool(self.to_ask)


def log_row(entry: DecisionLogEntry) -> dict[str, Any]:
    """A decision log entry as plain values, so the checkpointer can save it."""
    row = asdict(entry)
    row["action"] = entry.action.value
    return row


@dataclass(frozen=True)
class Escalator:
    """The shared escalation flow for one agent of one phase."""

    phase: PhaseName
    agent: str
    strategy: EscalationStrategy | None = None  # None -> the default rule-based strategy

    def escalation_id(self, concept_id: str, field: str) -> str:
        """Stable id: the same question for the same concept always has the same id."""
        return f"{concept_id}:{self.phase.value}:{self.agent}:{field}"

    def decide(
        self,
        requests: Sequence[EscalationRequest | dict[str, Any]],
        *,
        concept_id: str,
        site_name: str,
        context: Sequence[Fact] = (),
        store: ExpertAnswerStore | None = None,
    ) -> EscalationPlan:
        """Run should_escalate() once per field and sort the questions.

        `context`: the facts the agent has so far; the expert sees them with the question.
        No interrupt and no database write here, so it is safe in any node."""
        plan = EscalationPlan()
        decisions: list[DecisionLogEntry] = []
        seen: set[str] = set()
        context_rows = [c.model_dump(mode="json") for c in context]

        for raw in requests:
            request = (
                raw if isinstance(raw, EscalationRequest) else EscalationRequest.from_dict(raw)
            )
            if request.field in seen:  # one escalation per field, so its id stays unique
                continue
            seen.add(request.field)

            decision = should_escalate(
                self.agent,
                request.field,
                list(request.candidates) or None,
                EscalationContext(
                    concept_id=concept_id,
                    site_name=site_name,
                    tool_results=request.tool_results,
                    human_only=request.human_only,
                    conflicting=request.conflicting,
                    unverified=request.unverified,
                    unverified_note=request.unverified_note,
                    suggested_question=request.question,
                    suggested_choices=request.choices,
                    evidence_context=context,
                ),
                store=store,
                strategy=self.strategy,
                on_decision=decisions.append,
            )

            if decision.stored_answer is not None:  # answered before: reuse, don't ask again
                stored = decision.stored_answer
                plan.reused.append(
                    ExpertAnswer(
                        field=request.field,
                        question=request.question,
                        value=stored.value,
                        escalation_id=stored.evidence.source.ref,
                        answered_at=stored.evidence.retrieved_at.isoformat(),
                        reused=True,
                    )
                )
            elif decision.escalate:
                row = Escalation(
                    escalation_id=self.escalation_id(concept_id, request.field),
                    concept_id=concept_id,
                    phase=self.phase,
                    agent=self.agent,
                    question=decision.question or request.question,
                    reason=request.reason,
                    context=context_rows,  # type: ignore[arg-type]
                    choices=list(decision.choices),
                    allow_free_text=decision.allow_free_text,
                    scorer_score=decision.scorer_score,
                    status=Status.open,
                    created_at=datetime.now(UTC),
                )
                plan.to_ask.append(
                    {"field": request.field, "escalation": row.model_dump(mode="json")}
                )
            elif decision.action == EscalationAction.ASSUME_AND_FLAG:
                plan.flagged.append({"field": request.field, "note": decision.flag_note or ""})
            else:
                plan.proceed.append(request.field)

        plan.log = [log_row(e) for e in decisions]
        return plan

    def envelope(self, to_ask: list[dict[str, Any]]) -> dict[str, Any]:
        """The interrupt payload: every queued question of this agent, in one pause."""
        return {"type": INTERRUPT_TYPE, "agent": self.agent, "escalations": to_ask}

    def ask(self, to_ask: list[dict[str, Any]]) -> list[ExpertAnswer]:
        """Pause the graph with all the queued questions; return the checked answers.

        Must run inside a LangGraph node with a checkpointer. On resume the node runs again
        from its first line, and this call returns the resume value instead of pausing.
        Nothing queued -> no pause, no answers."""
        if not to_ask:
            return []
        answers = validate_answers(interrupt(self.envelope(to_ask)), to_ask)
        at = datetime.now(UTC).isoformat()
        out = []
        for item in to_ask:  # in the order asked, so fact numbers stay stable
            esc = item["escalation"]
            value = answers[esc["escalation_id"]]
            out.append(
                ExpertAnswer(
                    field=item["field"],
                    question=esc["question"],
                    value=value,
                    escalation_id=esc["escalation_id"],
                    answered_at=at,
                    reused=False,
                    escalation={
                        **esc,
                        "status": Status.answered.value,
                        "answer": value,
                        "answered_at": at,
                    },
                )
            )
        return out


def validate_answers(resume: Any, queued: list[dict[str, Any]]) -> dict[str, str]:
    """Check the resume value and return {escalation_id: answer}.

    Expected: {"answers": [{"escalation_id", "answer"}]}. It must answer every queued
    question exactly once, with non-empty text that is one of the choices when free text is
    not allowed. Anything else raises ValueError before an answer can become a fact."""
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


def answered_rows(answers: Sequence[ExpertAnswer]) -> list[dict[str, Any]]:
    """The answered escalation rows (for the state's `expert_answers`); reused ones have none."""
    return [a.escalation for a in answers if a.escalation is not None]


def route_if_questions(
    ask_node: str, otherwise: str, *, key: str = "to_ask"
) -> Callable[[Any], str]:
    """A conditional edge: go to `ask_node` when questions are queued in `state[key]`."""

    def route(state: Any) -> str:
        return ask_node if state.get(key) else otherwise

    return route
