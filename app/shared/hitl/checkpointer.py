"""The LangGraph checkpointer that keeps a paused graph between Temporal activities.

`run_phase` pauses the graph and `resume_phase` continues it, possibly on another worker or
after a restart, so the paused state must live in Postgres (spec 5.4, decided Q2). Without
DATABASE_URL an in-memory checkpointer is used: fine for tests and a single local worker,
but a paused run is lost when that worker stops.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver

from app.shared.settings import settings

logger = logging.getLogger(__name__)

_memory = InMemorySaver()  # one per process, so run_phase and resume_phase share it locally


# Determine whether PostgreSQL is configured.
def _database_url() -> str:
    """This function checks whether a database connection URL has been configured."""
    """DATABASE_URL, or "" when it is unset or empty (an empty line in .env)."""
    return settings.database_url.get_secret_value() if settings.database_url else ""


# Select and provide the appropriate checkpointer based on the configuration.
@asynccontextmanager
async def open_checkpointer() -> AsyncIterator[BaseCheckpointSaver]:
    """The checkpointer to compile a phase graph with, open for the duration of one run."""
    url = _database_url()
    if not url:
        yield _memory
        return
    # Lazy Import the library is imported only when needed
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

    # Establish the database connection
    async with AsyncPostgresSaver.from_conn_string(url) as saver:
        yield saver


# Initialize the persistent checkpoint infrastructure.
async def setup_checkpointer() -> None:
    """Create or upgrade the checkpointer tables. Safe to run on every worker start."""
    url = _database_url()
    if not url:
        logger.warning("DATABASE_URL is not set: paused runs are kept in memory only")
        return
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

    async with AsyncPostgresSaver.from_conn_string(url) as saver:
        await saver.setup()
