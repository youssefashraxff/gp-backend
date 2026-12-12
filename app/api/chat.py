"""POST /concept/{concept_id}/chat: the chat assistant on top of the agents.

The person can type anything in the chat, during a run or after it: "what did Competitors
find near the site?", "why is a gym ranked first?", or a general question. A cheap model
answers like a normal chat assistant, streamed word by word. It reads what the run has so far:
the site and goal, where the run is, and every finished agent's result (the same material
the agents' chat replies are written from). Answers to an agent's question do not come here:
the chat sends those to the escalation.

It only talks about the results; it never changes them, and it adds no facts to them. When
the results don't hold an answer, it says so, and anything it says from general knowledge is
marked as such (the "no estimated facts" rule stays with the agents' saved results).
"""

from collections.abc import AsyncIterator
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field
from temporalio.client import Client
from temporalio.service import RPCError

from app.api.deps import get_temporal_client
from app.api.progress import latest_heartbeat, run_outputs
from app.phases.research.reply import NAMES, material
from app.shared import db
from app.shared.llm import openrouter
from app.shared.schemas_generated.concept_schema import Concept
from app.shared.schemas_generated.phase_result_schema import PhaseName

router = APIRouter()

MAX_HISTORY = 12  # earlier chat turns the model sees
MAX_MESSAGE = 4000  # characters of one message

PROMPT = """You are the assistant in a chat where six research agents study a site in
Egypt for a business owner (Site analysis, Market research, Competitors, Segments, Gap
analysis, Supervisor). The person can ask you anything, during the research or after it.

How to answer:
- Questions about the site or the research: answer ONLY from the research below. Say which
  agent found it, e.g. "(Competitors)". Copy numbers exactly as written there; never add a
  number, a place or an estimate that is not in it.
- If the research doesn't hold the answer yet: say so plainly. If an agent is still working
  on it, say which one and that its result will appear in the chat when it finishes.
- General questions (what a term means, how something usually works): answer briefly and
  say it is general knowledge, not from this study.
- If the run is waiting for the person's answer to a question, remind them in one line
  to answer it on the question card.
- Never write internal ids such as F1, D7, P126, Q3 or S12.
- Reply in the person's language (Arabic or English). Plain words, short paragraphs or
  bullets, no tables. At most 200 words unless they ask for more."""


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    text: str = Field(max_length=MAX_MESSAGE)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=MAX_MESSAGE)
    history: list[ChatTurn] = []


def assistant():
    """The chat model: cheap and quick, it reads results and answers."""
    return openrouter("anthropic/claude-haiku-5.5", temperature=0.2, max_tokens=1500)


def run_context(concept: Concept, run: dict[str, Any] | None, outputs: dict[str, Any]) -> str:
    """What the assistant knows: the site, where the run is, and each finished result."""
    site = concept.input.site
    types = [str(getattr(b, "root", b)) for b in concept.input.business_types or []]
    lines = [
        f"Site: {site.name or 'unnamed'} at {site.lat}, {site.lng}",
        f"Goal: {concept.input.preferences or 'not given'}",
        f"Business types asked about: {', '.join(types) or 'none'}",
    ]
    if run:
        lines.append(f"Run status: {run.get('status')} ({run.get('step') or ''})")
        if run.get("agent"):
            lines.append(f"Working now: {run['agent']}")
        if run.get("escalation_ids"):
            lines.append(
                f"Waiting for the person's answer to {len(run['escalation_ids'])} question(s)."
            )
        if run.get("error"):
            lines.append(f"Problem: {run['error']}")
    else:
        lines.append(f"Run status: {concept.status.value}")
    done = [f for f in NAMES if isinstance(outputs.get(f), dict)]
    waiting = [NAMES[f] for f in NAMES if f not in done]
    lines.append(f"Finished agents: {', '.join(NAMES[f] for f in done) or 'none yet'}")
    if waiting:
        lines.append(f"Not finished: {', '.join(waiting)}")
    for field in done:
        text, _ = material(field, outputs[field])
        lines += ["", f"=== {NAMES[field]} ===", text]
    return "\n".join(lines)


def messages(context: str, request: ChatRequest) -> list[BaseMessage]:
    out: list[BaseMessage] = [SystemMessage(PROMPT + "\n\nThe research so far:\n" + context)]
    for turn in request.history[-MAX_HISTORY:]:
        out.append(HumanMessage(turn.text) if turn.role == "user" else AIMessage(turn.text))
    out.append(HumanMessage(request.message))
    return out


async def live_run(client: Client, concept_id: str) -> tuple[dict | None, dict[str, Any]]:
    """Where the run is and its finished results, from Temporal; (None, {}) once Temporal no
    longer has it (e.g. its history expired)."""
    handle = client.get_workflow_handle(concept_id)
    try:
        query = await handle.query("progress")
        finished = await handle.query("run_outputs")
        heartbeat = await latest_heartbeat(await handle.describe(), client.data_converter)
    except RPCError:
        return None, {}
    run = {**query, "agent": (heartbeat or {}).get("phase_step_agent")}
    return run, run_outputs(finished, heartbeat, "outputs")


@router.post("/concept/{concept_id}/chat")
async def chat(
    concept_id: str,
    request: ChatRequest,
    client: Annotated[Client, Depends(get_temporal_client)],
) -> StreamingResponse:
    """The assistant's answer as plain text, streamed as it is written."""
    concept = db.get_concept(concept_id)
    if concept is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No concept with this id.")
    run, outputs = await live_run(client, concept_id)
    if not outputs:  # Temporal forgot the run: use the saved result
        saved = db.get_latest_phase_result(concept_id, PhaseName.research)
        outputs = {k: f.value for k, f in saved.fields.items()} if saved else {}
    prompt = messages(run_context(concept, run, outputs), request)

    async def stream() -> AsyncIterator[str]:
        try:
            async for chunk in assistant().astream(prompt):
                if isinstance(chunk.content, str) and chunk.content:
                    yield chunk.content
        except Exception:  # noqa: BLE001 - the person sees a short note, not a broken stream
            yield "\n\nSorry, I couldn't answer just now. Try again in a moment."

    return StreamingResponse(stream(), media_type="text/plain; charset=utf-8")
