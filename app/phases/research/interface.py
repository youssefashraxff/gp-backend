"""Phase 1 — Research. The only entry point other code may import.

Inside: one LangGraph with the six agents (graph.py): Site analysis, Market research and
Competitors in parallel, then Segments (after Competitors), then Gap analysis and the
Supervisor, which may send agents back to rerun (at most 2 rounds) and then recommends the
business types.

run() and resume() return the phase output, or WaitingForExpert when an agent paused to ask
the expert (spec 5.4). The paused graph is kept in the checkpointer under the thread
`<concept_id>:research`, so resume() can continue it in another activity or worker.
"""

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from app.shared import db
from app.shared.hitl.checkpointer import open_checkpointer
from app.shared.hitl.escalation import INTERRUPT_TYPE, AnswerLookup
from app.shared.phase_contract import PhaseOutcome, ProgressCallback, WaitingForExpert
from app.shared.settings import settings

from .graph import ResearchState, build_research_graph

NAME: str = "research"

# Research reads only the concept input, Research depends on zero output fields from earlier phases.
READS: tuple[str, ...] = ()

# Tests set this to a fake chat model; None means the site agent's real model.
site_model: BaseChatModel | None = None
# Tests set this to a fake chat model; None means the competitor agent's real model.
competitor_model: BaseChatModel | None = None


def thread_config(concept_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": f"{concept_id}:{NAME}"}}


def _answer_lookup() -> AnswerLookup | None:
    """Earlier answers from the escalations table, when the database is configured."""
    return db.latest_answer if settings.supabase_url else None


def _outcome(result: dict[str, Any]) -> PhaseOutcome:
    """The output, or the questions the graph paused on (from every pending interrupt)."""
    interrupts = result.get("__interrupt__") or []
    if not interrupts:
        return result["output"]
    waiting = _waiting(interrupts)
    if not waiting.escalations:
        raise RuntimeError(f"The research graph paused for an unknown reason: {interrupts!r}")
    return waiting


def _waiting(interrupts) -> WaitingForExpert:
    return WaitingForExpert(
        escalations=[
            item
            for pending in interrupts
            if isinstance(pending.value, dict) and pending.value.get("type") == INTERRUPT_TYPE
            for item in pending.value["escalations"]
        ]
    )


async def run(
    concept_id: str,
    inputs: dict[str, Any],
    on_progress: ProgressCallback | None = None,
) -> PhaseOutcome:
    """Run the research phase: its output, or WaitingForExpert if an agent paused.

    Safe to retry (Temporal retries a failed activity): a thread that is already paused
    returns its questions again, and a thread stopped half-way continues from its last
    checkpoint, instead of paying for the LLM and APIs again."""
    config = thread_config(concept_id)
    async with open_checkpointer() as checkpointer:
        graph = build_research_graph(
            on_progress,
            checkpointer=checkpointer,
            lookup=_answer_lookup(),
            site_model=site_model,
            competitor_model=competitor_model,
        )
        snapshot = await graph.aget_state(config)
        if snapshot.interrupts:
            return _waiting(snapshot.interrupts)
        if snapshot.next:
            return _outcome(await graph.ainvoke(None, config))
        initial_state = ResearchState(concept_id=concept_id, inputs=inputs)
        return _outcome(await graph.ainvoke(initial_state, config))


async def resume(
    concept_id: str,
    answers: dict[str, str],
    on_progress: ProgressCallback | None = None,
) -> PhaseOutcome:
    """Continue the paused research phase with {escalation_id: answer}.

    Each pending interrupt gets the answers to its own questions, so this also works when
    several agents paused at the same time. Safe to retry: if the answers were already taken
    and the run stopped later (for example the final summary call failed), it continues."""
    config = thread_config(concept_id)
    async with open_checkpointer() as checkpointer:
        graph = build_research_graph(
            on_progress,
            checkpointer=checkpointer,
            lookup=_answer_lookup(),
            site_model=site_model,
            competitor_model=competitor_model,
        )
        snapshot = await graph.aget_state(config)
        if not snapshot.interrupts:
            if snapshot.next:
                return _outcome(await graph.ainvoke(None, config))
            raise RuntimeError(f"The research phase of {concept_id} is not waiting for answers")
        resume_by_interrupt = {
            pending.id: {
                "answers": [
                    {
                        "escalation_id": item["escalation"]["escalation_id"],
                        "answer": answers[item["escalation"]["escalation_id"]],
                    }
                    for item in pending.value["escalations"]
                    if item["escalation"]["escalation_id"] in answers
                ]
            }
            for pending in snapshot.interrupts
        }
        return _outcome(await graph.ainvoke(Command(resume=resume_by_interrupt), config))
