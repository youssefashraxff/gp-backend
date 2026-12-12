import asyncio

import pytest
from temporalio import activity
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker

from app.orchestrator.constants import TASK_QUEUE
from app.orchestrator.workflows import ConceptWorkflow


# define an asyn test function
@pytest.mark.asyncio
async def test_concept_workflow():
    # to advance it's test clock instead of waiting
    async with await WorkflowEnvironment.start_time_skipping() as env:
        calls = []

        @activity.defn(name="run_phase")  # defines that the funtion below is an activity
        async def fake_run_phase(concept_id: str, phase: str, inputs: dict):
            calls.append(("run_phase", phase))

            return {
                "concept_id": concept_id,
                "phase": phase,
                "status": "done",
                "inputs": inputs,
            }

        @activity.defn(name="save_phase_result")
        async def fake_save_phase_result(result: dict):
            calls.append(("save_phase_result", result["phase"]))
            return {**result, "version": 1}

        # start a worker to exectue
        async with Worker(
            env.client,
            task_queue=TASK_QUEUE,
            workflows=[ConceptWorkflow],
            activities=[fake_run_phase, fake_save_phase_result],
        ):
            handle = await env.client.start_workflow(
                ConceptWorkflow.run,
                args=["C001", {"location": "New Cairo"}],
                id="test-concept-workflow",
                task_queue=TASK_QUEUE,
            )

            await handle.result()  # to get a return value
            assert calls == [
                ("run_phase", "research"),
                ("save_phase_result", "research"),
            ]  # to check that activity order is correct or not
            progress = await handle.query(ConceptWorkflow.progress)
            assert progress == {
                "current_phase": "research",
                "status": "done",
                "step": "completed",
                "escalation_ids": [],
                "error": None,
            }


# --- escalation: wait for the expert, then resume (plan C2) ------------------------------

ESCALATIONS = [
    {
        "escalation_id": "e-zoning",
        "agent": "site_analysis",
        "question": "Zoning?",
        "reason": "No plan",
    },
    {"escalation_id": "e-boundary", "agent": "site_analysis", "question": "Boundary?"},
]
SITE_STARTED = {
    "type": "progress",
    "t": "2026-12-11T19:00:00+00:00",
    "phase_step_agent": "site_analysis",
}


def escalation_activities(calls: list):
    """Fake activities: run_phase pauses with two questions, resume_phase finishes."""

    @activity.defn(name="run_phase")
    async def fake_run_phase(concept_id: str, phase: str, inputs: dict):
        calls.append(("run_phase", phase))
        return {
            "status": "waiting_for_expert",
            "escalations": ESCALATIONS,
            "events": [SITE_STARTED],
        }

    @activity.defn(name="resume_phase")
    async def fake_resume_phase(concept_id: str, phase: str, answers: dict):
        calls.append(("resume_phase", answers))
        return {"concept_id": concept_id, "phase": phase, "status": "done", "events": []}

    @activity.defn(name="mark_escalations")
    async def fake_mark_escalations(escalation_ids: list, status: str):
        calls.append(("mark_escalations", escalation_ids, status))

    @activity.defn(name="save_phase_result")
    async def fake_save_phase_result(result: dict):
        assert "events" not in result  # the run log is not saved with the result
        calls.append(("save_phase_result", result["phase"]))
        return {**result, "version": 1}

    return [fake_run_phase, fake_resume_phase, fake_mark_escalations, fake_save_phase_result]


async def wait_until_waiting(handle) -> dict:
    """Poll the progress query until the workflow waits for the expert."""
    for _ in range(100):
        progress = await handle.query(ConceptWorkflow.progress)
        if progress["status"] == "waiting_for_expert":
            return progress
        await asyncio.sleep(0.05)
    raise AssertionError("the workflow never waited for the expert")


@pytest.mark.asyncio
async def test_answers_resume_the_phase_from_the_pause():
    async with await WorkflowEnvironment.start_time_skipping() as env:
        calls: list = []
        async with Worker(
            env.client,
            task_queue=TASK_QUEUE,
            workflows=[ConceptWorkflow],
            activities=escalation_activities(calls),
        ):
            handle = await env.client.start_workflow(
                ConceptWorkflow.run,
                args=["C002", {}],
                id="test-escalation-answered",
                task_queue=TASK_QUEUE,
            )
            progress = await wait_until_waiting(handle)
            assert progress["escalation_ids"] == ["e-zoning", "e-boundary"]

            await handle.signal(
                ConceptWorkflow.expert_answer, {"escalation_id": "e-zoning", "answer": "Commercial"}
            )
            await handle.signal(
                ConceptWorkflow.expert_answer, {"escalation_id": "e-boundary", "answer": "Plan"}
            )
            await handle.result()

            assert calls == [
                ("run_phase", "research"),
                ("resume_phase", {"e-zoning": "Commercial", "e-boundary": "Plan"}),
                ("save_phase_result", "research"),
            ]
            assert (await handle.query(ConceptWorkflow.progress))["status"] == "done"
            log = await handle.query(ConceptWorkflow.run_events)
            assert [(e["type"], e.get("escalation_id")) for e in log] == [
                ("progress", None),
                ("question", "e-zoning"),
                ("question", "e-boundary"),
                ("answer", "e-zoning"),
                ("answer", "e-boundary"),
                ("run_done", None),
            ]
            assert log[1]["why"] == "No plan" and "why" not in log[2]
            assert log[3]["answer"] == "Commercial"


@pytest.mark.asyncio
async def test_no_answer_reminds_then_times_out():
    async with await WorkflowEnvironment.start_time_skipping() as env:
        calls: list = []
        async with Worker(
            env.client,
            task_queue=TASK_QUEUE,
            workflows=[ConceptWorkflow],
            activities=escalation_activities(calls),
        ):
            handle = await env.client.start_workflow(
                ConceptWorkflow.run,
                args=["C003", {}],
                id="test-escalation-timed-out",
                task_queue=TASK_QUEUE,
            )
            # Only one of the two questions is ever answered.
            await handle.signal(
                ConceptWorkflow.expert_answer, {"escalation_id": "e-zoning", "answer": "Commercial"}
            )
            await handle.result()  # the test clock skips the 30 min and 24 h timers

            assert calls == [
                ("run_phase", "research"),
                ("mark_escalations", ["e-boundary"], "reminded"),
                ("mark_escalations", ["e-boundary"], "timed_out"),
            ]
            progress = await handle.query(ConceptWorkflow.progress)
            assert progress["status"] == "failed" and progress["step"] == "expert_timed_out"


def test_failure_reason_reads_the_deepest_cause():
    from temporalio.exceptions import ApplicationError

    from app.orchestrator.workflows import failure_reason

    def chain(inner: BaseException) -> BaseException:
        outer = RuntimeError("Activity task failed")
        outer.__cause__ = inner
        return outer

    credits = chain(ApplicationError("Error code: 402 - exceed your available credits"))
    assert "out of credits" in failure_reason(credits)
    other = chain(ApplicationError("KeyError: 'summary'"))
    assert failure_reason(other) == "The research stopped because of an error: KeyError: 'summary'"
