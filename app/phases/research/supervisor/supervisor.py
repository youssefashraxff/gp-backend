"""The Supervisor: one review = code checks, then the LLM review, then the decision.

    1. checks (no LLM): problems with only one possible owner. Any found before the last
       round: rerun those agents without calling the LLM (cheap, certain).
    2. LLM review, pass 1: problems between agents, each blamed on an agent by item ID.
       In the last round it always runs, so contradictions are reported even when a check
       keeps failing.
    3. blame check (code): the LLM's blame is validated with the flow rules (blame.py);
       problems between parallel agents that the evidence can't settle go to the expert.
    4. LLM review, pass 2: the later items that cite one of the wrong items (found by code)
       are checked; the ones that rely on it are told so when they rerun.
    5. rerun as a test (EDGE, section 3.3): a problem still there after its agent reran means
       the blame was probably wrong. It is not sent to the same agent again: it goes to the
       expert when another agent could be the cause, or stays as an open issue.
    6. decision (code, never the LLM): finish, rerun or escalate. Stop rule: at most
       `max_rounds` rerun rounds, then finish and list what is still wrong in `open_issues`.
    7. after finishing: the recommended business types (recommend.py).

The Supervisor gets the agents list; it never names an agent itself (the checks have
defaults for the research flow's names).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Literal

from app.phases.research.flow import AgentSpec, dependents
from app.shared.hitl.escalation import AnswerLookup, Escalator, ExpertAnswer
from app.shared.schemas_generated.escalation_schema import PhaseName
from app.shared.schemas_generated.evidence_schema import Fact
from app.shared.schemas_generated.research_output_schema import Decision as ReviewDecision
from app.shared.schemas_generated.research_output_schema import SupervisorReview

from .blame import Escalation, merge_issues, resolve
from .checks import DEFAULT_CHECKS, Check
from .issues import IndexedItem, Issue, expert_answer_of, index_facts
from .recommend import LLMRecommender, Recommender
from .reviewer import Reviewer, SingleReviewer, describe_summaries

Decision = Literal["finish", "rerun", "escalate"]
BOTH_RIGHT = "both are right"

# How the expert sees each agent in a question (never its code name).
AGENT_LABELS = {
    "site_analysis": "Site analysis",
    "market_research": "Market research",
    "competitors": "Competitors",
    "segments": "Segments",
    "gap_analysis": "Gap analysis",
}


def wrong_choice(agent: str) -> str:
    """The choice that blames one agent, in plain words: "Market research is wrong"."""
    return f"{AGENT_LABELS.get(agent, agent.replace('_', ' ').capitalize())} is wrong"


def blamed_agent(picked: str, candidates: list[str]) -> str | None:
    """The agent a picked choice blames (the plain choice, or the agent's own name)."""
    for agent in candidates:
        if picked.casefold() in (agent.casefold(), wrong_choice(agent).casefold()):
            return agent
    return None


@dataclass
class Verdict:
    """The result of one review: the decision, the issues to rerun for, the problems for the
    expert, the issues that stay open, and what became of the last round's issues."""

    decision: Decision
    issues: list[Issue] = field(default_factory=list)
    escalations: list[Escalation] = field(default_factory=list)
    open_issues: list[Issue] = field(default_factory=list)
    outcomes: list[dict[str, Any]] = field(default_factory=list)
    used_llm: bool = False


class Supervisor:
    def __init__(
        self,
        agents: Sequence[AgentSpec],
        *,
        checks: Sequence[Check] = DEFAULT_CHECKS,
        reviewer: Reviewer | None = None,
        recommender: Recommender | None = None,
        max_rounds: int = 2,
    ):
        self.agents = list(agents)
        self.checks = list(checks)
        self.reviewer = reviewer or SingleReviewer()
        self.recommender = recommender or LLMRecommender()
        self.max_rounds = max_rounds
        self.escalator = Escalator(phase=PhaseName.research, agent="supervisor")

    # ----------------------------------------------------------------- one review

    async def review(self, state: dict[str, Any]) -> Verdict:
        index = index_facts(state, self.agents)
        round_ = state.get("rerun_round", 0)
        last = round_ >= self.max_rounds

        issues = [i for check in self.checks for i in check(state, self.agents, index)]
        escalations: list[Escalation] = []
        used_llm = False
        # A check issue the last rerun already failed to fix won't be sent again, so it must
        # not keep the LLM from reviewing either.
        tried = _sent_for(state, round_)
        fresh = [i for i in issues if not any(_same_problem(h, i, index) for h in tried)]
        if not fresh or last:  # spend the strong model when the checks pass, and at the end
            findings = await self.reviewer.review(state, self.agents, index)
            found, escalations = resolve(findings, self.agents, index)
            issues = merge_issues(issues + found)
            used_llm = True

        outcomes, stuck, escalations = self._test_the_last_rerun(state, index, issues, escalations)
        issues = [i for i in issues if i not in stuck]
        # A problem with an item that comes from the expert's own answer: a rerun would only
        # reuse that answer, so ask the expert instead (or, once asked, leave it open).
        issues, confirm, asking, settled = self._ask_the_expert_instead(state, index, issues)
        stuck += settled
        if last:
            stuck += asking  # no time left to rerun: listed as open issues
        else:
            escalations += confirm

        if last or (not issues and not escalations):
            return Verdict("finish", [], escalations, issues + stuck, outcomes, used_llm)
        if used_llm and issues:
            issues = merge_issues(issues + await self._second_pass(index, issues))
        if escalations:
            return Verdict("escalate", issues, escalations, stuck, outcomes, used_llm)
        return Verdict("rerun", issues, [], stuck, outcomes, used_llm)

    def _test_the_last_rerun(
        self,
        state: dict[str, Any],
        index: dict[str, IndexedItem],
        issues: list[Issue],
        escalations: list[Escalation],
    ) -> tuple[list[dict[str, Any]], list[Issue], list[Escalation]]:
        """Compare with the issues the last rerun was for. Each one is "fixed" or "still
        there"; an issue still there is not sent to the same agent again."""
        round_ = state.get("rerun_round", 0)
        sent = _sent_for(state, round_)
        if not sent:
            return [], [], escalations
        matches = {id(h): [i for i in issues if _same_problem(h, i, index)] for h in sent}
        outcomes = [
            {
                "round": round_,
                "key": h["key"],
                "agent": h["agent"],
                "outcome": "still there" if matches[id(h)] else "fixed",
            }
            for h in sent
        ]
        stuck: list[Issue] = []
        escalations = list(escalations)
        for issue in (i for h in sent for i in matches[id(h)]):
            if issue in stuck:
                continue
            stuck.append(issue)
            others = sorted(
                {index[f].agent for f in issue.facts_involved if f in index} - {issue.agent}
            )
            if others:  # another agent could be the cause: the expert decides
                escalations.append(
                    Escalation(
                        f"{issue.issue} (Rerunning {issue.agent} did not fix it.)",
                        sorted({issue.agent, *others}),
                        issue.facts_involved,
                    )
                )
        return outcomes, stuck, escalations

    def _ask_the_expert_instead(
        self, state: dict[str, Any], index: dict[str, IndexedItem], issues: list[Issue]
    ) -> tuple[list[Issue], list[Escalation], list[Issue], list[Issue]]:
        """Split off the issues whose blamed agent's items come from an expert answer.
        Returns (issues still to rerun for, questions for the expert, the issues those
        questions are about, issues the expert already answered about in this run: left open,
        never asked twice)."""
        asked = {
            h["asked_field"]: h for h in state.get("supervisor_history", []) if "asked_field" in h
        }
        rerun: list[Issue] = []
        confirm: list[Escalation] = []
        asking: list[Issue] = []
        settled: list[Issue] = []
        for issue in issues:
            refs = [
                ref
                for f in issue.facts_involved
                if f in index
                and index[f].agent == issue.agent
                and (ref := expert_answer_of(index[f])) is not None
            ]
            if not refs:
                rerun.append(issue)
                continue
            ref = refs[0]
            if ref.field in asked:
                answer = asked[ref.field]["answer"]
                note = (
                    f"The expert kept the answer '{answer}'."
                    if answer.casefold() == ref.current.strip().casefold()
                    else f"The expert's answer is now '{answer}'; it is still flagged."
                )
                settled.append(replace(issue, issue=f"{issue.issue} ({note})"))
                continue
            asking.append(issue)
            if ref.field in {c.field for c in confirm}:
                continue  # one question per answer
            confirm.append(
                Escalation(
                    issue.issue,
                    [issue.agent],
                    issue.facts_involved,
                    kind="confirm_answer",
                    field=ref.field,
                    current=ref.current,
                )
            )
        return rerun, confirm, asking, settled

    async def _second_pass(self, index: dict[str, IndexedItem], issues: list[Issue]) -> list[Issue]:
        """The later items that cite a wrong item: the reviewer says which really rely on
        it, and those agents are told (they rerun anyway, on the fixed inputs)."""
        wrong: dict[str, Issue] = {f: i for i in issues for f in i.facts_involved}
        later = {d for i in issues for d in dependents(self.agents, i.agent)}
        candidates = [
            fid
            for fid, item in index.items()
            if item.agent in later and any(c in wrong for c in item.cites)
        ]
        if not candidates:
            return []
        affected = await self.reviewer.verify(self.agents, index, issues, candidates)
        out = []
        for fid in affected:
            item = index[fid]
            causes = [c for c in item.cites if c in wrong]
            labels = ", ".join(index[c].label for c in causes if c in index)
            out.append(
                Issue(
                    agent=item.agent,
                    kind="uses_wrong_fact",
                    issue=f"'{item.label}' rests on an item that is being corrected ({labels}). "
                    "Rebuild it on the corrected input, or drop it if that no longer supports it.",
                    facts_involved=[fid, *causes],
                    reason="it cites an item another issue found wrong (second pass)",
                )
            )
        return out

    # ----------------------------------------------------------------- graph nodes

    async def review_node(self, state: dict[str, Any]) -> dict[str, Any]:
        verdict = await self.review(state)
        round_ = state.get("rerun_round", 0)
        index = index_facts(state, self.agents)
        history = verdict.outcomes
        if verdict.decision == "rerun":
            return {
                **self._rerun_update(round_ + 1, verdict.issues, index),
                "supervisor_history": history + self._sent(round_ + 1, verdict.issues, index),
            }
        if verdict.decision == "escalate":
            return {
                "flagged": [],
                "supervisor_history": history,
                "pending_escalations": [
                    {
                        "issues": [asdict(i) for i in verdict.issues],
                        "open": [asdict(i) for i in verdict.open_issues],
                    },
                    *[_escalation_dict(e) for e in verdict.escalations],
                ],
            }
        notes = [h["note"] for h in state.get("supervisor_history", []) if "note" in h]
        open_issues = (
            notes
            + _describe(verdict.open_issues)
            + [f"unsettled ({', '.join(e.candidates)}): {e.issue}" for e in verdict.escalations]
        )
        return {**self._finish_update(round_, open_issues), "supervisor_history": history}

    def _sent(
        self, new_round: int, issues: Sequence[Issue], index: dict[str, IndexedItem]
    ) -> list[dict[str, Any]]:
        """History entries for the issues sent with this rerun: the next review tests them."""
        return [
            {
                "sent_in": new_round,
                "agent": i.agent,
                "kind": i.kind,
                "key": i.key(index),
                "paths": own_paths(i, index),
                "issue": i.issue,
            }
            for i in issues
        ]

    def _rerun_update(
        self, new_round: int, issues: Sequence[Issue], index: dict[str, IndexedItem]
    ) -> dict[str, Any]:
        """`index`: the items of the reviewed state, so each feedback item names its items by
        label and path (the agents don't know the IDs)."""
        return {
            "flagged": sorted({i.agent for i in issues}),
            "rerun_round": new_round,
            "pending_escalations": [],
            "supervisor_feedback": [i.to_feedback(new_round, index) for i in issues],
        }

    def _finish_update(self, round_: int, open_issues: list[str]) -> dict[str, Any]:
        review = SupervisorReview(
            decision=ReviewDecision.finish, rounds=round_, open_issues=open_issues
        )
        return {
            "flagged": [],
            "pending_escalations": [],
            "supervisor_review": review.model_dump(mode="json"),
        }

    async def recommend_node(self, state: dict[str, Any]) -> dict[str, Any]:
        """After the review finished: the recommended business types."""
        open_issues = (state.get("supervisor_review") or {}).get("open_issues") or []
        summaries = describe_summaries(state, self.agents)
        recs = await self.recommender.recommend(state, summaries, open_issues)
        return {"recommended_business_types": recs}

    # The expert step uses the shared hitl flow: decide() and ask() in DIFFERENT nodes, and
    # nothing costly before ask() (LangGraph re-runs the paused node from its first line).

    def escalation_questions(self, state: dict[str, Any]) -> list[dict[str, Any]]:
        round_ = state.get("rerun_round", 0)
        questions = []
        for n, item in enumerate(state.get("pending_escalations", [])):
            if "candidates" not in item:
                continue
            if item.get("kind") == "confirm_answer":
                questions.append(confirm_question(item))
                continue
            questions.append(
                {
                    "field": f"supervisor.round{round_}.q{n}",
                    "question": f"Two findings don't agree: {item['issue']} Which one is wrong?",
                    "reason": "The sources of both look equally good, so we can't tell which "
                    "one to correct.",
                    "choices": [*map(wrong_choice, item["candidates"]), BOTH_RIGHT.capitalize()],
                    "item": item,
                }
            )
        return questions

    def decide_node(self, lookup: AnswerLookup | None):
        def node(state: dict[str, Any]) -> dict[str, Any]:
            questions = self.escalation_questions(state)
            index = index_facts(state, self.agents)
            concept_id = state.get("concept_id", "local")
            which = [q for q in questions if q["item"].get("kind") != "confirm_answer"]
            confirm = [q for q in questions if q["item"].get("kind") == "confirm_answer"]
            reused, to_ask = self.escalator.decide(
                which, concept_id=concept_id, context=_context_facts(which, index), lookup=lookup
            )
            # Never reuse for a confirm question: its field is the earlier question's, whose
            # old answer is exactly what is being asked about. Its id names the round, so the
            # same field can be asked about in another run without clashing.
            round_escalator = RoundEscalator(
                phase=PhaseName.research, agent="supervisor", round_=state.get("rerun_round", 0)
            )
            _, to_confirm = round_escalator.decide(
                confirm, concept_id=concept_id, context=_context_facts(confirm, index)
            )
            return {
                "supervisor_answers": [_answer_dict(a) for a in reused],
                "supervisor_to_ask": to_ask + to_confirm,
            }

        return node

    def ask_node(self, state: dict[str, Any]) -> dict[str, Any]:
        answers = self.escalator.ask(state.get("supervisor_to_ask", []))  # pauses here
        all_answers = [*state.get("supervisor_answers", []), *map(_answer_dict, answers)]
        questions = {q["field"]: q for q in self.escalation_questions(state)}
        carried = _carried(state)
        issues = [Issue(**d) for d in carried.get("issues", [])]
        open_issues = _describe([Issue(**d) for d in carried.get("open", [])])
        asked: list[dict[str, Any]] = []
        for a in all_answers:
            q = questions.get(a["field"])
            if q is None:
                continue
            item = q["item"]
            picked = a["value"].strip()
            if item.get("kind") == "confirm_answer":
                asked.append({"asked_field": item["field"], "answer": picked})
                agent = item["candidates"][0]
                if picked.casefold() == item["current"].strip().casefold():
                    open_issues.append(
                        f"{agent}: {item['issue']} (The expert kept the answer "
                        f"'{item['current']}'.)"
                    )
                else:
                    issues.append(
                        Issue(
                            agent=agent,
                            kind="expert_corrected",
                            issue=f"The expert changed the answer '{item['current']}' to "
                            f"'{picked}' after the review found: {item['issue']}",
                            facts_involved=item["facts_involved"],
                            reason=f"expert answer ({a['escalation_id']})",
                        )
                    )
                continue
            if agent := blamed_agent(picked, item["candidates"]):
                issues.append(
                    Issue(
                        agent=agent,
                        kind="contradiction",
                        issue=f"{item['issue']} The expert says your item is the wrong one.",
                        facts_involved=item["facts_involved"],
                        reason=f"expert answer ({a['escalation_id']})",
                    )
                )
            elif picked.lower() != BOTH_RIGHT:
                open_issues.append(f"expert note on '{item['issue']}': {picked}")
        round_ = state.get("rerun_round", 0)
        index = index_facts(state, self.agents)
        if issues and round_ < self.max_rounds:
            update = {
                **self._rerun_update(round_ + 1, issues, index),
                "supervisor_history": asked
                + [{"note": text} for text in open_issues]  # shown when the review finishes
                + self._sent(round_ + 1, issues, index),
            }
        else:
            update = {
                **self._finish_update(round_, open_issues + _describe(issues)),
                "supervisor_history": asked,
            }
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


def own_paths(issue: Issue, index: dict[str, IndexedItem]) -> list[str]:
    """Where the blamed agent's own items of an issue sit in its output (e.g. `class_lean`).
    Positions stay the same across reruns more often than the LLM's labels and wording."""
    return sorted(
        {
            index[f].path
            for f in issue.facts_involved
            if f in index and index[f].agent == issue.agent
        }
    )


def _same_problem(sent: dict[str, Any], issue: Issue, index: dict[str, IndexedItem]) -> bool:
    """Is `issue` the problem the last rerun was sent for? The same agent, blamed again about
    any of the same items of its own, whatever kind the LLM gives it this time (a contradiction
    in one round can come back as "unsupported" in the next). An issue without items (a
    coverage check) is the same when its kind and text are the same."""
    if sent.get("agent") != issue.agent:
        return False
    before, now = set(sent.get("paths") or []), set(own_paths(issue, index))
    if before or now:
        return bool(before & now)
    return sent.get("kind") == issue.kind and sent.get("issue") == issue.issue


def _sent_for(state: dict[str, Any], round_: int) -> list[dict[str, Any]]:
    """The issues sent with the rerun that led to this round."""
    return [h for h in state.get("supervisor_history", []) if h.get("sent_in") == round_]


def _describe(issues: Sequence[Issue]) -> list[str]:
    return [f"{i.agent}: {i.issue}" for i in issues]


def _escalation_dict(e: Escalation) -> dict[str, Any]:
    return {
        "issue": e.issue,
        "candidates": e.candidates,
        "facts_involved": e.facts_involved,
        "kind": e.kind,
        "field": e.field,
        "current": e.current,
    }


@dataclass(frozen=True)
class RoundEscalator(Escalator):
    """The Supervisor's escalator for "confirm your answer" questions: the id names the
    round, because the field is the earlier question's own."""

    round_: int = 0

    def escalation_id(self, concept_id: str, field: str) -> str:
        return f"{concept_id}:{self.phase.value}:{self.agent}:round{self.round_}:{field}"


KEEP_OR_CHECK = "A field check is needed"


def confirm_question(item: dict[str, Any]) -> dict[str, Any]:
    """Ask the expert to keep or correct an answer the review found a problem with. The
    question uses the earlier question's field, so a corrected answer is the one the agent
    reuses when it reruns; keeping it stores the same answer again, which changes nothing."""
    current = item["current"]
    choices = [current, *(c for c in (KEEP_OR_CHECK, "Not sure") if c != current)][:3]
    return {
        "field": item["field"],
        "question": f'Your earlier answer was "{current}" ({item["candidates"][0]} used it). '
        f"The review found a problem with it: {item['issue']} Keep your answer, or type a "
        "corrected one?",
        "reason": "This comes from your own answer, so rerunning the agent would only reuse "
        "it. Only you can change it.",
        "choices": choices,
        "item": item,
    }


def _carried(state: dict[str, Any]) -> dict[str, Any]:
    for item in state.get("pending_escalations", []):
        if "issues" in item:
            return item
    return {}


def _answer_dict(a: ExpertAnswer) -> dict[str, Any]:
    return {"field": a.field, "value": a.value, "escalation_id": a.escalation_id}


def _context_facts(
    questions: Sequence[dict[str, Any]], index: dict[str, IndexedItem]
) -> list[Fact]:
    """The facts behind the questions, shown to the expert. Items that are not gp-schemas
    Facts are left out (the expert still sees the question)."""
    facts: list[Fact] = []
    for q in questions:
        for fid in q["item"]["facts_involved"]:
            if fid in index:
                try:
                    facts.append(Fact.model_validate(index[fid].node))
                except ValueError:
                    pass
    return facts
