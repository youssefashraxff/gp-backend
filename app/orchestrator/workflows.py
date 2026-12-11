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
                # An agent paused to ask the expert: wait, then resume from the checkpoint.
                # Loop, because the resumed phase can pause again with new questions.
                while result["status"] == "waiting_for_expert":
                    answers = await self._wait_for_expert(
                        [e["escalation_id"] for e in result["escalations"]]
                    )
                    if answers is None:  # no answer in time: the run stops (decided, Q4)
                        self.status = "failed"
                        self.step = "expert_timed_out"
                        return
                    self.status = "running"
                    self.step = "running"
                    result = await workflow.execute_activity(
                        resume_phase, args=[concept_id, phase, answers], **PHASE_ACTIVITY
                    )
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

        except Exception:
            self.status = "failed"
            self.step = "failed"
            raise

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
        self.answers.setdefault(answer["escalation_id"], answer["answer"])

    @workflow.query
    def progress(self) -> dict:
        return {
            "current_phase": self.current_phase,
            "status": self.status,
            "step": self.step,
            # The open questions while waiting for the expert (else empty).
            "escalation_ids": list(self.pending),
        }
