"""Worker process entry point.

Run locally:  python -m app.worker.main

The worker polls Temporal for concept workflows and their activities.
"""

import asyncio
from datetime import timedelta

from temporalio.client import Client
from temporalio.worker import Worker

from app.orchestrator.activities import (
    mark_escalations,
    resume_phase,
    run_phase,
    save_phase_result,
)
from app.orchestrator.constants import TASK_QUEUE
from app.orchestrator.workflows import ConceptWorkflow
from app.shared.hitl.checkpointer import setup_checkpointer
from app.shared.settings import settings


# The longest a progress heartbeat waits before Temporal sends it on.
HEARTBEAT_THROTTLE = timedelta(seconds=2)


def main() -> None:
    asyncio.run(run_worker())


async def run_worker() -> None:
    # Creates/upgrades the LangGraph checkpointer tables (paused runs live there).
    await setup_checkpointer()
    # sends server address and namespace to Temporal server, then starts polling for tasks
    client = await Client.connect(
        settings.temporal_address,
        namespace=settings.temporal_namespace,
    )
    worker = Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[ConceptWorkflow],
        activities=[run_phase, resume_phase, mark_escalations, save_phase_result],
        # Temporal holds heartbeats back for up to 60 s by default, so the WebSocket would see
        # an agent start or finish up to a minute late (spec FR-3 asks for a change every ~5 s).
        max_heartbeat_throttle_interval=HEARTBEAT_THROTTLE,
        default_heartbeat_throttle_interval=HEARTBEAT_THROTTLE,
    )
    await worker.run()


if __name__ == "__main__":
    main()
