"""Temporal workflows: the flow *between* phases.

Owns: phase order, approval waits between phases, retries/timeouts,
waiting for the expert's answer during a mid-phase escalation (then
resuming from the LangGraph checkpoint), and rerunning stale phases.

Does NOT own anything inside a phase — that is LangGraph, behind each
phase's interface.py.

Phase order (a phase starts only after the previous one is done):
"""

from datetime import timedelta  # for timeouts
from typing import Any

from temporalio import workflow
from temporalio.common import RetryPolicy  # for return policy

with workflow.unsafe.imports_passed_through():  # making sure no heavy imports
    from app.orchestrator.activities import (
        mark_escalations,
        resume_phase,
        run_phase,
        save_phase_result,
    )

PHASE_ORDER: tuple[str, ...] = ("research", "brand_design", "visuals", "investment")

# Escalation timers (spec 5.4, Q4; plan C2). Workflow timers cost nothing while waiting.
REMIND_AFTER = timedelta(minutes=30)
GIVE_UP_AFTER = timedelta(hours=24)

# The phase activities (run_phase, resume_phase) share these limits.
PHASE_ACTIVITY = {
    # The whole research phase runs in one activity: six agents, with Market research and
    # Segments searching for minutes each. 10 minutes was too short for real runs.
    "start_to_close_timeout": timedelta(minutes=30),
    # ye3mel singal eno lesa sha8al
    "heartbeat_timeout": timedelta(minutes=2),
    "retry_policy": RetryPolicy(
        # yegrab kol ad eh
        initial_interval=timedelta(seconds=3),
        maximum_interval=timedelta(seconds=15),
        maximum_attempts=3,
    ),
}


# defining that this class will be a workflow
@workflow.defn
class ConceptWorkflow:
    def __init__(self):
        # Start with values ProgressEvent accepts, so a query sent before the
        # first phase begins still returns a valid event.
        self.current_phase = PHASE_ORDER[0]
        self.status = "queued"
        self.step = "starting"
        # The questions the run is waiting on, and every answer received (by escalation id).
        # Answers are kept even if they arrive before the run starts waiting for them.
        self.pending: list[str] = []
        self.answers: dict[str, str] = {}
        # The run log (gp-schemas RunEvent): agents starting and finishing (reported by the
        # phase activities), questions, answers and the end. The WebSocket streams it.
        self.events: list[dict[str, Any]] = []
        # Each finished agent's result, by output field, for the chat before the phase is done.
        self.outputs: dict[str, Any] = {}
        self.replies: dict[str, str] = {}  # each result's chat reply (reply.py)
        # Why the run failed, in words the browser can show (None while it hasn't).
        self.error: str | None = None

    @workflow.run  # entry point for the workflow
    async def run(self, concept_id: str, inputs: dict):
        self.status = "running"
        self.step = "starting"
        try:
            for phase in PHASE_ORDER:  # hena for changing each phase
                self.current_phase = phase
                self.step = "running"
                # executing the run_phase activity
                result = await workflow.execute_activity(
                    run_phase, args=[concept_id, phase, inputs], **PHASE_ACTIVITY
                )
                self._log_activity(result)
                # An agent paused to ask the expert: wait, then resume from the checkpoint.
                # Loop, because the resumed phase can pause again with new questions.
                while result["status"] == "waiting_for_expert":
                    answers = await self._wait_for_expert(
                        [e["escalation_id"] for e in result["escalations"]]
                    )
                    if answers is None:  # no answer in time: the run stops (decided, Q4)
                        self.status = "failed"
                        self.step = "expert_timed_out"
                        self._log("run_failed", message="The expert did not answer in time.")
                        return
                    self.status = "running"
                    self.step = "running"
                    result = await workflow.execute_activity(
                        resume_phase, args=[concept_id, phase, answers], **PHASE_ACTIVITY
                    )
                    self._log_activity(result)
                # save_phase_result never heartbeats, so the query is the only
                # place the API can see that we're saving.
                self.step = "saving"
                await workflow.execute_activity(
                    save_phase_result,
                    args=[result],
                    # waiting for confirmation
                    start_to_close_timeout=timedelta(minutes=2),
                    # check after 1 min
                    heartbeat_timeout=timedelta(minutes=1),
                    retry_policy=RetryPolicy(
                        initial_interval=timedelta(seconds=3),
                        maximum_interval=timedelta(seconds=15),
                        maximum_attempts=3,
                    ),
                )
                if phase == "research":  # STOP after research for this sprint only
                    break
            # mark workflow as finished
            self.status = "done"
            self.step = "completed"
            self._log("run_done", phase_percent=100)

        except Exception as error:
            self.status = "failed"
            self.step = "failed"
            self.error = failure_reason(error)
            self._log("run_failed", message=self.error)
            raise

    def _log(self, kind: str, **data: Any) -> None:
        # workflow.now(), not datetime.now(): workflow code must be deterministic.
        self.events.append({"type": kind, "t": workflow.now().isoformat(), **data})

    def _log_activity(self, result: dict[str, Any]) -> None:
        """Move the phase activity's progress entries into the run log, then log the questions
        it paused on. "events" is taken out so the result saved is only the PhaseResult."""
        self.events.extend(result.pop("events", []))
        self.outputs.update(result.pop("outputs", None) or {})
        self.replies.update(result.pop("replies", None) or {})
        for e in result.get("escalations", []) if result["status"] == "waiting_for_expert" else []:
            question = {
                k: e[k] for k in ("escalation_id", "agent", "question", "choices") if k in e
            }
            self._log("question", **question, **({"why": e["reason"]} if e.get("reason") else {}))

    async def _wait_for_expert(self, escalation_ids: list[str]) -> dict[str, str] | None:
        """Wait until every question has an answer. A reminder after REMIND_AFTER; None after
        GIVE_UP_AFTER (the open escalations are then marked timed_out)."""
        self.pending = escalation_ids
        self.status = "waiting_for_expert"
        self.step = "waiting_for_expert"

        def all_answered() -> bool:
            return all(e in self.answers for e in self.pending)

        def still_open() -> list[str]:
            return [e for e in self.pending if e not in self.answers]

        try:
            await workflow.wait_condition(all_answered, timeout=REMIND_AFTER)
        except TimeoutError:
            await workflow.execute_activity(
                mark_escalations,
                args=[still_open(), "reminded"],
                start_to_close_timeout=timedelta(minutes=1),
            )
            self.step = "expert_reminded"
            try:
                await workflow.wait_condition(all_answered, timeout=GIVE_UP_AFTER - REMIND_AFTER)
            except TimeoutError:
                await workflow.execute_activity(
                    mark_escalations,
                    args=[still_open(), "timed_out"],
                    start_to_close_timeout=timedelta(minutes=1),
                )
                self.pending = []
                return None

        answers = {e: self.answers[e] for e in self.pending}
        self.pending = []
        return answers

    @workflow.signal
    def expert_answer(self, answer: dict[str, Any]) -> None:
        """Sent by POST /concept/{id}/escalation/{escalation_id}/answer:
        {"escalation_id": ..., "answer": ...}."""
        # The first answer counts (the API already rejects a second one).
        if answer["escalation_id"] not in self.answers:
            self.answers[answer["escalation_id"]] = answer["answer"]
            self._log("answer", escalation_id=answer["escalation_id"], answer=answer["answer"])

    @workflow.query
    def progress(self) -> dict:
        return {
            "current_phase": self.current_phase,
            "status": self.status,
            "step": self.step,
            # The open questions while waiting for the expert (else empty).
            "escalation_ids": list(self.pending),
            "error": self.error,
        }

    @workflow.query
    def run_outputs(self) -> dict[str, Any]:
        """The finished agents' results and their chat replies so far, from finished activities
        (the running one's are in its heartbeat)."""
        return {"outputs": self.outputs, "replies": self.replies}

    @workflow.query
    def run_events(self) -> list[dict[str, Any]]:
        """The run log so far (finished activities only; the running one's entries are in its
        heartbeat). Kept apart from `progress` so that query stays small."""
        return self.events


def failure_reason(error: BaseException) -> str:
    """The deepest cause of a failed activity, as one readable line: an activity error wraps
    the retry error, which wraps the agent's own exception (e.g. an OpenRouter 402)."""
    cause: BaseException = error
    while cause.__cause__ is not None:
        cause = cause.__cause__
    text = " ".join(str(getattr(cause, "message", None) or cause).split())
    if "402" in text or "credits" in text.lower():
        return "The research stopped: the model provider is out of credits (OpenRouter 402)."
    if len(text) > 240:
        text = text[:239] + "…"
    return (
        f"The research stopped because of an error: {text}"
        if text
        else ("The research stopped because of an error.")
    )
