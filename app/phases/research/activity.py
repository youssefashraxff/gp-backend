"""What each research agent is doing right now, as short sentences for the live chat.

The agents only report "started" and "done", so a long agent (Market research can take
10+ minutes) looked frozen. This callback handler watches an agent's own LangGraph run: each
step it enters (its graph nodes) and each tool it calls (a Google search, a page read, a map
lookup) becomes one line, like "Searching the web: office rents New Cairo". The lines go out
through the phase's progress callback as the step name, so they reach the run log and the
WebSocket like any other progress report (spec 5.8, finer steps).

It reads only names and tool arguments, never model output, so it adds no cost and no facts.
"""

from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse

from langchain_core.callbacks import BaseCallbackHandler, BaseCallbackManager
from langchain_core.runnables import RunnableConfig

# A step each agent's graph enters, as the user reads it. Unknown nodes say nothing.
NODE_TEXT = {
    # Site analysis
    "analyse": "Looking at the map around the pin",
    "summarise": "Writing the site summary",
    "check": "Checking every fact has a source",
    # Market research
    "plan": "Planning what to find out about the market",
    "solve": "Researching each market question",
    "synthesize": "Putting the market findings together",
    # Competitors
    "radius": "Choosing how far to look for competitors",
    "inventory": "Listing the businesses around the site",
    "enrichment": "Collecting ratings and reviews counts",
    "reviews": "Reading what customers say",
    "build_output": "Writing the summary",
    # Segments
    "search_housing": "Searching homes for sale and rent nearby",
    "read_housing": "Reading the listings",
    "search_compounds": "Looking up the nearby compounds",
    "read_again": "Reading the compound listings",
    "classify_housing": "Working out the income level of the area",
    "audience_plan": "Planning who the customers are",
    "audience_search": "Searching for who lives and works here",
    "audience_final": "Describing the audience",
    "audience_check": "Checking the audience against the sources",
    # Gap analysis
    "build_sheet": "Lining up demand, competition and fit",
    "score": "Scoring each opportunity",
    "check_and_rank": "Ranking the opportunities",
    # Every agent that can ask
    "decide_escalations": "Checking what is still unknown",
    "ask_expert": "Preparing questions for you",
    "ask_expert_radius": "Preparing a question for you",
    "ask_expert_types": "Preparing a question for you",
}

SITE_TOOLS = {
    "get_map_data": "Reading the map: roads, landmarks and land use",
    "get_terrain": "Measuring ground height and slope",
    "get_sun": "Working out the sun path",
    "get_travel_times": "Estimating drive times",
}

MAX_TEXT = 110


def _short(text: str) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= MAX_TEXT else text[: MAX_TEXT - 1].rstrip() + "…"


def tool_text(name: str, args: dict[str, Any]) -> str | None:
    """A tool call as the user reads it, with its query where it has one."""
    if name in SITE_TOOLS:
        return SITE_TOOLS[name]
    if name == "search":
        query = args.get("en") or args.get("query") or args.get("q")
        return _short(f"Searching the web: {query}") if query else "Searching the web"
    if name == "read_page":
        focus = args.get("focus")
        return _short(f"Reading a source about {focus}") if focus else "Reading a source"
    if name == "read_review_page":
        host = urlparse(str(args.get("url") or "")).netloc
        return _short(f"Reading reviews on {host}") if host else "Reading reviews"
    if name == "search_nearby_places":
        kind = args.get("place_type") or args.get("type") or args.get("query")
        return _short(f"Searching Google Maps for {kind}") if kind else "Searching Google Maps"
    return _short(f"Using {name.replace('_', ' ')}")


class ActivityHandler(BaseCallbackHandler):
    """Turns one agent's node starts and tool calls into `say(text)` lines, without repeats."""

    run_inline = True  # called in the agent's own task, so the heartbeat sees it at once

    def __init__(self, say: Callable[[str], None]) -> None:
        self.say = say
        self.last: str | None = None

    def _emit(self, text: str | None) -> None:
        if text and text != self.last:
            self.last = text
            self.say(text)

    def on_chain_start(self, serialized: dict[str, Any] | None, inputs: Any, **kwargs: Any) -> None:
        # A node's own run is named after the node; its inner runnables have other names.
        node = (kwargs.get("metadata") or {}).get("langgraph_node")
        if node and kwargs.get("name") == node:
            self._emit(NODE_TEXT.get(node))

    def on_tool_start(
        self,
        serialized: dict[str, Any] | None,
        input_str: str,
        *,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        name = kwargs.get("name") or (serialized or {}).get("name") or "tool"
        self._emit(tool_text(name, inputs or {}))


def with_activity(config: RunnableConfig, say: Callable[[str], None]) -> RunnableConfig:
    """`config` with an ActivityHandler added for one agent's subgraph call."""
    handler = ActivityHandler(say)
    callbacks = config.get("callbacks")
    if isinstance(callbacks, BaseCallbackManager):
        callbacks = callbacks.copy()
        callbacks.add_handler(handler, inherit=True)
    else:
        callbacks = [*(callbacks or []), handler]
    return {**config, "callbacks": callbacks}
