"""

The Supervisor: one review = code checks, then the LLM review, then the decision.

    1. checks (no LLM): problems with only one possible owner. Any found: rerun those agents
       without calling the LLM (cheap, certain).
    2. LLM review: problems between agents, each blamed on an agent by fact ID.
    3. blame check (code): the LLM's blame is validated with the flow rule; contradictions
       between parallel agents that the evidence can't settle go to the expert.
    4. decision (code, never the LLM): finish, rerun or escalate. Stop rule: at most
       `max_rounds` rerun rounds, then finish and list what is still wrong in `open_issues`.

The Supervisor gets the agents list; it never names an agent itself.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from app.phases.research.flow import AgentSpec
from app.shared.hitl.escalation import AnswerLookup, Escalator, ExpertAnswer
from app.shared.schemas_generated.escalation_schema import PhaseName
from app.shared.schemas_generated.evidence_schema import Fact

from .blame import Escalation, resolve
from .checks import DEFAULT_CHECKS, Check
from .issues import IndexedFact, Issue, index_facts
from .reviewer import Reviewer, SingleReviewer

Decision = Literal["finish", "rerun", "escalate"]
BOTH_RIGHT = "both are right"

@dataclass
class Verdict:
    """Verdict is the result of one review round: the decision, 
    the issues found, and any escalations to the expert."""
    decision: Decision
    issues: list[Issue] = field(default_factory=list)
    escalations: list[Escalation] = field(default_factory=list)
    used_llm: bool = False


class Supervisor:
    def __init__(
        self,
        agents: Sequence[AgentSpec], # The Flow List: the agents and what they read/write
        *,
        checks: Sequence[Check] = DEFAULT_CHECKS, 
        reviewer: Reviewer | None = None, # the LLM reviewer
        max_rounds: int = 2, # the stop rule (supervisor only runs twice)
    ):
        self.agents = list(agents)
        self.checks = list(checks)
        self.reviewer = reviewer or SingleReviewer()
        self.max_rounds = max_rounds
        self.escalator = Escalator(phase=PhaseName.research, agent="supervisor")

    # ----------------------------------------------------------------- one review

    async def review(self, state: dict[str, Any]) -> Verdict:
        # Step 1: Number the facts
        index = index_facts(state, self.agents)
        round_ = state.get("rerun_round", 0)

        # Step 2: Run the checks 
        issues = [i for check in self.checks for i in check(state, self.agents, index)]
        used_llm = False
        escalations: list[Escalation] = []

        # Step 3: call the LLM, but only if the ckecks found nothing
        if not issues:  # only spend the strong model when the code checks pass
            findings = await self.reviewer.review(state, self.agents, index)
            issues, escalations = resolve(findings, self.agents, index)
            used_llm = True

        if not issues and not escalations: # (a) nothing wrong
            return Verdict("finish", used_llm=used_llm)
        if round_ >= self.max_rounds:  # stop rule: no more reruns, report what is left
            return Verdict("finish", issues, escalations, used_llm) 
        if escalations: # (c) need the expert -> escalate
            return Verdict("escalate", issues, escalations, used_llm) # (d) rerun the blamed agents
        return Verdict("rerun", issues, [], used_llm)

    # ----------------------------------------------------------------- graph nodes

    async def review_node(self, state: dict[str, Any]) -> dict[str, Any]:
        verdict = await self.review(state)
        round_ = state.get("rerun_round", 0)
        if verdict.decision == "rerun":
            return self._rerun_update(round_ + 1, verdict.issues)
        if verdict.decision == "escalate":
            return {
                "flagged": [],
                "pending_escalations": [
                    {"issues": [_issue_dict(i) for i in verdict.issues]},
                    *[_escalation_dict(e) for e in verdict.escalations],
                ],
            }
        open_issues = [f"{i.agent}: {i.issue}" for i in verdict.issues] + [
            f"unsettled ({', '.join(e.candidates)}): {e.issue}" for e in verdict.escalations
        ]
        return self._finish_update(round_, open_issues)

    def _rerun_update(self, new_round: int, issues: Sequence[Issue]) -> dict[str, Any]:
        flagged = sorted({i.agent for i in issues})
        return {
            "flagged": flagged,
            "rerun_round": new_round,
            "pending_escalations": [],
            "supervisor_feedback": [i.to_feedback(new_round) for i in issues],
        }

    def _finish_update(self, round_: int, open_issues: list[str]) -> dict[str, Any]:
        return {
            "flagged": [],
            "pending_escalations": [],
            "supervisor_review": {
                "decision": "finish",
                "rounds": round_,
                "open_issues": open_issues,
            },
            # TODO(B6 next step): the LLM recommendation over all fields (spec 6.6).
            "recommended_business_types": [],
        }

    # The expert step uses the shared hitl flow: decide() and ask() in DIFFERENT nodes, and
    # nothing costly before ask() (LangGraph re-runs the paused node from its first line).

    def escalation_questions(self, state: dict[str, Any]) -> list[dict[str, Any]]:
        round_ = state.get("rerun_round", 0)
        questions = []
        for n, item in enumerate(state.get("pending_escalations", [])):
            if "candidates" not in item:
                continue
            questions.append(
                {
                    "field": f"supervisor.round{round_}.q{n}",
                    "question": f"These agents disagree: {item['issue']} Which one is wrong?",
                    "reason": "The sources of both agents look equally good, so the "
                    "Supervisor can't tell which one to correct.",
                    "choices": [*item["candidates"], BOTH_RIGHT],
                    "item": item,
                }
            )
        return questions

    def decide_node(self, lookup: AnswerLookup | None):
        def node(state: dict[str, Any]) -> dict[str, Any]:
            questions = self.escalation_questions(state)
            index = index_facts(state, self.agents)
            context = _context_facts(questions, index)
            reused, to_ask = self.escalator.decide(
                questions,
                concept_id=state.get("concept_id", "local"),
                context=context,
                lookup=lookup,
            )
            return {
                "supervisor_answers": [_answer_dict(a) for a in reused],
                "supervisor_to_ask": to_ask,
            }

        return node

    def ask_node(self, state: dict[str, Any]) -> dict[str, Any]:
        answers = self.escalator.ask(state.get("supervisor_to_ask", []))  # pauses here
        all_answers = [*state.get("supervisor_answers", []), *map(_answer_dict, answers)]
        questions = {q["field"]: q for q in self.escalation_questions(state)}
        issues = [Issue(**d) for d in _carried_issues(state)]
        open_issues: list[str] = []
        for a in all_answers:
            q = questions.get(a["field"])
            if q is None:
                continue
            item = q["item"]
            picked = a["value"].strip()
            if picked in item["candidates"]:
                issues.append(
                    Issue(
                        agent=picked,
                        kind="contradiction",
                        issue=f"{item['issue']} The expert says your fact is the wrong one.",
                        facts_involved=item["facts_involved"],
                        reason=f"expert answer ({a['escalation_id']})",
                    )
                )
            elif picked.lower() != BOTH_RIGHT:
                open_issues.append(f"expert note on '{item['issue']}': {picked}")
        round_ = state.get("rerun_round", 0)
        if issues and round_ < self.max_rounds:
            update = self._rerun_update(round_ + 1, issues)
        else:
            update = self._finish_update(
                round_, open_issues + [f"{i.agent}: {i.issue}" for i in issues]
            )
        return {**update, "supervisor_to_ask": [], "supervisor_answers": []}


def route_after_review(state: dict[str, Any]) -> str:
    if state.get("pending_escalations"):
        return "escalate"
    if state.get("flagged"):
        return "rerun"
    return "finish"


def route_after_expert(state: dict[str, Any]) -> str:
    return "rerun" if state.get("flagged") else "finish"


# ----------------------------------------------------------------- small helpers


def _issue_dict(i: Issue) -> dict[str, Any]:
    return asdict(i)


def _escalation_dict(e: Escalation) -> dict[str, Any]:
    return {"issue": e.issue, "candidates": e.candidates, "facts_involved": e.facts_involved}


def _carried_issues(state: dict[str, Any]) -> list[dict[str, Any]]:
    for item in state.get("pending_escalations", []):
        if "issues" in item:
            return list(item["issues"])
    return []


def _answer_dict(a: ExpertAnswer) -> dict[str, Any]:
    return {"field": a.field, "value": a.value, "escalation_id": a.escalation_id}


def _context_facts(
    questions: Sequence[dict[str, Any]], index: dict[str, IndexedFact]
) -> list[Fact]:
    """The facts behind the questions, shown to the expert. Facts that don't match the
    gp-schemas Fact shape are left out (the expert still sees the question)."""
    facts: list[Fact] = []
    for q in questions:
        for fid in q["item"]["facts_involved"]:
            if fid in index:
                try:
                    facts.append(Fact.model_validate(index[fid].fact))
                except ValueError:
                    pass
    return facts
