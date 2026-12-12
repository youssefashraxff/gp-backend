"""WS /ws/concept/{concept_id}: push a concept's progress to the browser.

The API never receives progress from the worker directly. Instead it polls
Temporal every POLL_SECONDS (queries + describe), turns that into a
ProgressEvent, and sends it only when something changed. Polling keeps the
load on Temporal fixed and predictable, however often the agent heartbeats.

Each message also carries the run-log entries that are new since the last one
(`events`). The first message after connecting carries the whole log, so a
browser that reconnects or opens a running concept catches up at once.
"""

import asyncio
from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, WebSocket
from temporalio.client import Client
from temporalio.service import RPCError, RPCStatusCode

from app.api.deps import get_temporal_client
from app.api.progress import (
    build_event,
    has_changed,
    latest_heartbeat,
    new_events,
    new_outputs,
    retry_message,
    run_log,
    run_outputs,
)
from app.shared.schemas_generated.progress_event_schema import (
    PhaseName,
    PhaseStatus,
    ProgressEvent,
)

router = APIRouter()

# How often we ask Temporal for progress. 1-2 s is plenty for a progress bar.
POLL_SECONDS = 1.5

# Once the run reaches one of these, nothing more will change: close the socket.
FINAL_STATUSES = {PhaseStatus.done, PhaseStatus.failed}

# Errors that mean "Temporal is briefly unreachable", worth retrying.
TRANSIENT_ERRORS = {RPCStatusCode.UNAVAILABLE, RPCStatusCode.DEADLINE_EXCEEDED}
MAX_CONSECUTIVE_FAILURES = 3

# Close codes. 4000-4999 are free for apps; 4404 mirrors HTTP 404.
# 1013 is the standard "try again later" code.
CLOSE_NOT_FOUND = 4404
CLOSE_TRY_AGAIN_LATER = 1013


@router.websocket("/ws/concept/{concept_id}")
async def concept_progress(
    websocket: WebSocket,
    concept_id: str,
    client: Annotated[Client, Depends(get_temporal_client)],
) -> None:
    await websocket.accept()

    # Two tasks side by side: one polls and sends, the other only watches for
    # the browser leaving. Without the second one, a closed tab would leave the
    # poll loop calling Temporal forever, because we only notice a disconnect
    # when we read from the socket, and the poll loop never reads.
    poll = asyncio.create_task(_send_progress(websocket, client, concept_id))
    disconnect = asyncio.create_task(_wait_for_disconnect(websocket))
    tasks = {poll, disconnect}

    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    finally:
        # Whichever finished first, stop the other one and wait until it has
        # stopped. This runs in `finally` so the tasks are also stopped if this
        # handler is itself cancelled (e.g. server shutdown). asyncio.wait, not
        # gather: gather would hide that cancellation from the server.
        for task in tasks:
            task.cancel()
        await asyncio.wait(tasks)

    # If the poll loop ended (normally or with an error), call result() so an
    # unexpected exception is raised and logged instead of silently swallowed.
    if poll in done:
        poll.result()


async def _send_progress(websocket: WebSocket, client: Client, concept_id: str) -> None:
    handle = client.get_workflow_handle(concept_id)  # workflow id == concept id
    previous: ProgressEvent | None = None
    sent = 0  # run-log entries already sent
    sent_outputs: set[str] = set()  # agent results already sent
    sent_replies: set[str] = set()  # their chat replies already sent
    failures = 0

    while True:
        try:
            # Query by name: importing workflows.py here would pull LangGraph
            # into the API process.
            query = await handle.query("progress")
            finished = await handle.query("run_events")  # before describe(): see run_log
            finished_outputs = await handle.query("run_outputs")
            description = await handle.describe()
        except RPCError as error:
            if error.status == RPCStatusCode.NOT_FOUND:
                # Nothing will ever exist under this id: tell the browser and stop.
                await _send_not_found(websocket, concept_id)
                return
            if error.status not in TRANSIENT_ERRORS:
                raise

            # Temporal is briefly unreachable. The run itself is probably fine
            # (only our view of it is missing), so retry a few times instead
            # of sending a "failed" event.
            failures += 1
            if failures >= MAX_CONSECUTIVE_FAILURES:
                await websocket.close(
                    code=CLOSE_TRY_AGAIN_LATER,
                    reason="Progress is temporarily unavailable",
                )
                return
            await asyncio.sleep(POLL_SECONDS)
            continue

        failures = 0  # count only failures in a row

        # Phase-level state comes from the query, in-phase detail from the heartbeat.
        heartbeat = await latest_heartbeat(description, client.data_converter)
        log = run_log(finished, heartbeat)
        outputs = new_outputs(run_outputs(finished_outputs, heartbeat, "outputs"), sent_outputs)
        replies = new_outputs(run_outputs(finished_outputs, heartbeat, "replies"), sent_replies)
        current = build_event(
            concept_id,
            query,
            heartbeat,
            new_events(log, sent),
            retry_message(description),
            outputs,
            replies,
        )

        # Skip duplicates: most ticks nothing has changed.
        if has_changed(previous, current):
            message = current.model_dump(mode="json")
            if current.events:  # each entry uses only a few of RunEvent's fields
                message["events"] = [
                    e.model_dump(mode="json", exclude_none=True) for e in current.events
                ]
            await websocket.send_json(message)
            previous = current
            sent = max(sent, len(log))
            sent_outputs.update(outputs)
            sent_replies.update(replies)

        if current.progress_status in FINAL_STATUSES:
            await websocket.close()
            return

        # asyncio.sleep, not time.sleep: time.sleep would freeze every other
        # connection served by this process.
        await asyncio.sleep(POLL_SECONDS)


async def _send_not_found(websocket: WebSocket, concept_id: str) -> None:
    event = ProgressEvent(
        concept_id=concept_id,
        progress_phase=PhaseName.research,
        progress_status=PhaseStatus.failed,
        progress_step="not_found",
        progress_agent=None,
        progress_percent=None,
        escalation_id=None,
        message="Unknown concept id",
        outputs=None,
        replies=None,
        timestamp=datetime.now(UTC),
        events=None,
    )
    await websocket.send_json(event.model_dump(mode="json"))
    await websocket.close(code=CLOSE_NOT_FOUND)


async def _wait_for_disconnect(websocket: WebSocket) -> None:
    # The browser doesn't send us anything; we read only to notice when it leaves.
    while True:
        message = await websocket.receive()
        if message["type"] == "websocket.disconnect":
            return
