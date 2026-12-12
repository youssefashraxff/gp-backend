"""The LangGraph checkpointer that keeps a paused graph between Temporal activities.

`run_phase` pauses the graph and `resume_phase` continues it, possibly on another worker or
after a restart, so the paused state must live in Postgres (spec 5.4, decided Q2). Without
DATABASE_URL an in-memory checkpointer is used: fine for tests and a single local worker,
but a paused run is lost when that worker stops.
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from enum import Enum

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from pydantic import BaseModel

from app.shared import schemas_generated
from app.shared.schemas_generated import (
    escalation_schema,
    evidence_schema,
    research_output_schema,
    research_result_schema,
)
from app.shared.settings import settings

logger = logging.getLogger(__name__)


def _schema_types() -> list[type]:
    """Every gp-schemas model and enum. Agents keep them in their state (the competitor agent's
    facts are gp-schemas Facts), so a paused graph must be able to load them back. LangGraph
    warns about unlisted types and will block them in a future version."""
    modules = (escalation_schema, evidence_schema, research_output_schema, research_result_schema)
    return [
        obj
        for module in modules
        for _, obj in inspect.getmembers(module, inspect.isclass)
        if obj.__module__.startswith(schemas_generated.__name__)
        and issubclass(obj, BaseModel | Enum)
    ]


# The agents' own pydantic models that sit in their graph state (named, not imported: shared
# code doesn't import the phases). Without them a paused Market run could not be loaded back
# ("Blocked deserialization of ...Synthesis"). A test checks each name still exists.
AGENT_STATE_TYPES = (
    [
        ("app.phases.research.market.market_research", name)
        for name in ("Plan", "Fact", "Escalation", "MarketGap", "Synthesis")
    ]
    + [
        ("app.phases.research.gap.gap_analysis", name)
        for name in ("ScoreReply", "OpportunityReply", "NotSuitableReply", "GapReply")
    ]
    + [
        ("app.phases.research.competitor.reviews", name)
        for name in ("ResearchFinding", "CompetitorSWOT", "CompetitorResearch")
    ]
    + [
        ("app.phases.research.competitor.competitor_analysis", name)
        for name in ("BusinessClassification", "ClassifiedBusiness", "ClassificationResponse")
    ]
)

# The safe types LangGraph already allows, plus ours.
SERDE = JsonPlusSerializer(allowed_msgpack_modules=None).with_msgpack_allowlist(
    [*_schema_types(), *AGENT_STATE_TYPES]
)

_memory = InMemorySaver(serde=SERDE)  # one per process: run_phase and resume_phase share it locally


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
    async with AsyncPostgresSaver.from_conn_string(url, serde=SERDE) as saver:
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
