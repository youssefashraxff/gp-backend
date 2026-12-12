"""Autonomous business discovery agent for Competitors (X5)."""

import asyncio
import json
import math
import re
from typing import Any

from app.shared.tools.base import ToolRun
from app.shared.tools.places import places_nearby

from experiments.shared.llm import chat_tools

from experiments.competitors.config import (
    BUSINESS_CATEGORIES,
    MAX_TOOL_CALLS,
    MAX_MODEL_TURNS,
    MIN_SEARCH_RADIUS_M,
    MAX_SEARCH_RADIUS_M,
)


# ---------------------------------------------------------
# Google Places tool definition
# ---------------------------------------------------------

PLACES_TOOL = {
    "type": "function",
    "function": {
        "name": "search_nearby_places",
        "description": (
            "Search Google Places for businesses of one Google Places "
            "includedType around a coordinate. Returns up to 20 places. "
            "Choose the type, center and radius. Every search circle "
            "must remain fully inside the original site search circle."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "google_type": {
                    "type": "string",
                    "description": "A valid Google Places includedType.",
                },
                "lat": {
                    "type": "number",
                    "description": "Latitude of the search center.",
                },
                "lng": {
                    "type": "number",
                    "description": "Longitude of the search center.",
                },
                "radius_m": {
                    "type": "number",
                    "description": "Search radius in meters.",
                },
            },
            "required": [
                "google_type",
                "lat",
                "lng",
                "radius_m",
            ],
            "additionalProperties": False,
        },
    },
}


# ---------------------------------------------------------
# Distance calculation
# ---------------------------------------------------------

def haversine_m(
    lat1: float,
    lng1: float,
    lat2: float,
    lng2: float,
) -> float:
    """Calculate straight-line distance between two coordinates."""

    earth_radius = 6_371_000

    lat1, lng1, lat2, lng2 = map(
        math.radians,
        [lat1, lng1, lat2, lng2],
    )

    dlat = lat2 - lat1
    dlng = lng2 - lng1

    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1)
        * math.cos(lat2)
        * math.sin(dlng / 2) ** 2
    )

    return earth_radius * 2 * math.atan2(
        math.sqrt(a),
        math.sqrt(1 - a),
    )


# ---------------------------------------------------------
# Search validation
# ---------------------------------------------------------

def validate_search(
    arguments: dict[str, Any],
    site_lat: float,
    site_lng: float,
    original_radius_m: float,
) -> tuple[bool, str]:
    """
    Validate an autonomous search request.

    Every search circle must remain completely inside
    the original site search circle.
    """

    if not isinstance(arguments, dict):
        return False, "Arguments must be a JSON object."

    google_type = arguments.get("google_type")

    if (
        not isinstance(google_type, str)
        or not google_type.strip()
    ):
        return False, "google_type must be a non-empty string."

    if not re.fullmatch(r"[a-z][a-z0-9_]*", google_type):
        return False, "Invalid Google Places type format."

    try:
        lat = float(arguments["lat"])
        lng = float(arguments["lng"])
        radius = float(arguments["radius_m"])

    except (KeyError, TypeError, ValueError):
        return False, "Invalid coordinates or radius."

    if not all(
        math.isfinite(value)
        for value in [lat, lng, radius]
    ):
        return False, "Coordinates and radius must be finite."

    if not -90 <= lat <= 90:
        return False, "Latitude must be between -90 and 90."

    if not -180 <= lng <= 180:
        return False, "Longitude must be between -180 and 180."

    if radius < MIN_SEARCH_RADIUS_M:
        return False, (
            f"Radius cannot be below {MIN_SEARCH_RADIUS_M}m."
        )

    if radius > MAX_SEARCH_RADIUS_M:
        return False, (
            f"Radius cannot exceed {MAX_SEARCH_RADIUS_M}m."
        )

    if radius > original_radius_m:
        return False, (
            "Search radius cannot exceed the original site radius."
        )

    distance_from_site = haversine_m(
        site_lat,
        site_lng,
        lat,
        lng,
    )

    if distance_from_site + radius > original_radius_m + 1:
        return False, (
            "Search circle must remain fully inside the original "
            "site search circle."
        )

    return True, ""


# ---------------------------------------------------------
# Autonomous discovery system prompt
# ---------------------------------------------------------

def build_system_prompt(
    site_lat: float,
    site_lng: float,
    radius_m: float,
    business_types: list[str],
) -> str:
    """
    Build the autonomous discovery agent prompt.

    When project business types exist, they are used as
    discovery hints.

    When they are empty, the agent performs general commercial
    discovery around the site.
    """

    suggested_types = {
        category: BUSINESS_CATEGORIES.get(
            category,
            {},
        ).get("google_types", [])
        for category in business_types
    }

    if business_types:
        discovery_mode = """
DISCOVERY MODE: PROJECT-SPECIFIC

The site has requested project business types.

Use them as important discovery priorities, but do not restrict
your searches to their suggested Google Places types.

You should also consider indirect competitors and other
businesses that may compete for the same customers, spending,
leisure time, commercial activity, or footfall.

The separate Classification stage will determine which
discovered businesses are relevant to the requested project types.
"""
    else:
        discovery_mode = """
DISCOVERY MODE: GENERAL AREA EXPLORATION

No project business types were provided.

This means you must NOT stop or skip discovery.

Your task is to investigate the surrounding environment
around the proposed site.

Explore the existing places, facilities, organizations,
services, and activities in the surrounding area.

Do not assume that the area is primarily commercial.
Determine what types of places are present based on
the location and the results of your searches.

You must independently decide:
- Which Google Places types are relevant to this location.
- Which types deserve more search coverage.
- Whether additional searches are likely to discover useful places.
- Whether the surrounding area has different types of places
  that deserve investigation.
- When the available discovery coverage is sufficient.

Do not rely on a predefined list of business categories.
Do not follow a fixed search sequence.
Do not assume that every discovered place is a business
or a competitor.

There is no specified target project category in this mode.

The final output should preserve all discovered places
so the reporting stage can organize them by their Google
Places types and describe the surrounding environment.

Do not classify places against invented project categories.
"""

    return f"""
You are an autonomous business discovery agent.

Your task is to discover businesses and commercial activities
around a proposed commercial development site.

SITE:
- Latitude: {site_lat}
- Longitude: {site_lng}
- Maximum search radius: {radius_m} meters

PROJECT BUSINESS TYPES:
{json.dumps(business_types, ensure_ascii=False)}

SUGGESTED GOOGLE PLACES TYPES:
{json.dumps(suggested_types, ensure_ascii=False)}

IMPORTANT DISTINCTION:

Project business types and Google Places types are not equivalent.

For example:
- "drive-thru coffee" is a project business type.
- "cafe" and "coffee_shop" are Google Places types.

{discovery_mode}

YOUR RESPONSIBILITIES:

You independently decide:

1. Which Google Places types to search.
2. Which locations deserve additional searches.
3. Whether to split the area into smaller search circles.
4. Whether a capped result justifies another search.
5. Whether additional Google Places types may reveal
   relevant businesses or commercial activity.
6. When you have enough information and should stop.

SEARCH RULES:

1. There is no fixed search order.
2. Do not restrict discovery to suggested types.
3. You may search additional Google Places types when useful.
4. Every search circle must remain fully inside the
   original site search circle.
5. Use only the provided Google Places tool to retrieve businesses.
6. Never invent businesses or business details.
7. Do not claim that an unsearched category has zero businesses.
8. Avoid repeating exactly the same search.
9. A capped result may be incomplete. Consider whether
   another smaller or differently centered search is useful.
10. Use your tool-call budget carefully.
11. You may stop early when further searches are unlikely
    to add meaningful information.
12. Preserve discovery coverage across different business types.
13. Do not spend the entire search budget repeatedly searching
    one type when other relevant types remain unexplored.

SEARCH STRATEGY:

Consider the site's surrounding commercial environment.

Depending on the discovery mode, investigate:
- Businesses serving nearby residents and visitors.
- Businesses attracting customers from outside the immediate area.
- Places competing for customer spending.
- Leisure, entertainment, and sports activities.
- Commercial destinations that may generate nearby footfall.
- Other relevant businesses that help describe the local market.

Do not assume that every discovered business is a direct competitor.

The discovery stage retrieves businesses.
A separate Classification stage may evaluate relevance when
specific project business types have been provided.

WHEN FINISHED:

Provide a concise final response describing:
- What you investigated.
- Which Google Places types you searched.
- What you found at a high level.
- Important coverage limitations.
- Why you decided to stop.

Do not include invented business records in your final response.
"""


# ---------------------------------------------------------
# Places response helpers
# ---------------------------------------------------------

def _extract_places(result: Any) -> list[dict]:
    """Extract place records from the Places ToolResult."""

    data = getattr(result, "data", None)

    if isinstance(data, list):
        return [
            item for item in data
            if isinstance(item, dict)
        ]

    if isinstance(data, dict):
        places = data.get("places", [])

        if isinstance(places, list):
            return [
                item for item in places
                if isinstance(item, dict)
            ]

    return []


def _place_id(place: dict) -> str | None:
    """Return the Google Place ID."""

    return place.get("place_id") or place.get("id")


def _compact_places(places: list[dict]) -> list[dict]:
    """What the model needs to choose its next search.

    The whole conversation is sent again on every turn, so full records
    are paid for many times. The saved businesses keep every field.
    """

    fields = ("name", "primary_type", "lat", "lng")

    return [{key: place.get(key) for key in fields} for place in places]


# ---------------------------------------------------------
# Usage tracking
# ---------------------------------------------------------

def _add_usage(
    usage: dict,
    reply: Any,
) -> None:
    """Accumulate LLM token, time and cost usage."""

    if reply is None:
        return

    usage["input_tokens"] += (
        getattr(reply, "input_tokens", 0) or 0
    )

    usage["output_tokens"] += (
        getattr(reply, "output_tokens", 0) or 0
    )

    usage["seconds"] += (
        getattr(reply, "seconds", 0) or 0
    )

    cost = getattr(reply, "cost_usd", None)

    if cost is None:
        usage["cost_known"] = False
    else:
        usage["cost_usd"] += cost


# ---------------------------------------------------------
# Tool message helper
# ---------------------------------------------------------

def _tool_message(
    call_id: str,
    content: dict,
) -> dict:
    """Create a tool response message for the LLM."""

    return {
        "role": "tool",
        "tool_call_id": call_id,
        "content": json.dumps(
            content,
            ensure_ascii=False,
            default=str,
        ),
    }


# ---------------------------------------------------------
# LLM call helper
# ---------------------------------------------------------

async def _call_chat_tools(**kwargs):
    """Run the synchronous chat_tools function without blocking."""

    result = await asyncio.to_thread(
        chat_tools,
        **kwargs,
    )

    if asyncio.iscoroutine(result):
        result = await result

    return result


# ---------------------------------------------------------
# Autonomous discovery loop
# ---------------------------------------------------------

async def discover_with_agent(
    *,
    site_lat: float,
    site_lng: float,
    radius_m: float,
    business_types: list[str],
    model: str,
    max_tool_calls: int = MAX_TOOL_CALLS,
    max_turns: int = MAX_MODEL_TURNS,
    tool_runner: ToolRun | None = None,
) -> dict[str, Any]:
    """
    Run autonomous discovery and return all unique businesses.

    The LLM decides which searches to perform and when to stop.

    This function does NOT:
    - Classify businesses.
    - Rank businesses.
    - Filter businesses by a top-N limit.
    - Generate competitive summaries.

    Those responsibilities belong to separate pipeline stages.
    """

    tool_runner = tool_runner or ToolRun()

    businesses: dict[str, dict] = {}
    searches: list[dict] = []
    escalations: list[dict] = []

    usage = {
        "input_tokens": 0,
        "output_tokens": 0,
        "seconds": 0.0,
        "cost_usd": 0.0,
        "cost_known": True,
    }

    seen_searches = set()

    # ---------------------------------------------------------
    # 1. Initialize conversation.
    # ---------------------------------------------------------

    messages = [
        {
            "role": "system",
            "content": build_system_prompt(
                site_lat=site_lat,
                site_lng=site_lng,
                radius_m=radius_m,
                business_types=business_types,
            ),
        },
        {
            "role": "user",
            "content": (
                "Start autonomous discovery. Decide which searches "
                "are useful, use the tool when needed, and stop "
                "when you have enough information."
            ),
        },
    ]

    tool_call_count = 0
    model_turn_count = 0

    finished = False
    final_response = ""

    # ---------------------------------------------------------
    # 2. Autonomous model/tool loop.
    # ---------------------------------------------------------

    while model_turn_count < max_turns:

        model_turn_count += 1

        try:
            turn = await _call_chat_tools(
                model=model,
                messages=messages,
                tools=[PLACES_TOOL],
                tool_choice="auto",
            )

        except Exception as exc:
            escalations.append({
                "type": "discovery_llm_error",
                "reason": str(exc),
            })
            break

        _add_usage(
            usage,
            getattr(turn, "reply", None),
        )

        assistant_message = turn.message
        tool_calls = turn.tool_calls or []

        messages.append(assistant_message)

        # The model decided to finish without more tool calls.
        if not tool_calls:
            finished = True

            final_response = (
                getattr(turn.reply, "text", "") or ""
            )

            break

        # -----------------------------------------------------
        # 3. Execute each requested Places search.
        # -----------------------------------------------------

        for call in tool_calls:

            call_id = call.get("id")
            tool_name = call.get("name")

            if not isinstance(call_id, str) or not call_id:
                escalations.append({
                    "type": "invalid_tool_call_id",
                    "tool_name": tool_name,
                    "reason": "Tool call is missing a valid ID.",
                })
                continue

            # Enforce the maximum number of Places calls.
            if tool_call_count >= max_tool_calls:
                messages.append(
                    _tool_message(
                        call_id,
                        {
                            "status": "budget_exceeded",
                            "error": (
                                "Maximum tool-call budget reached."
                            ),
                        },
                    )
                )

                escalations.append({
                    "type": "discovery_tool_budget_reached",
                    "limit": max_tool_calls,
                })

                continue

            # Parse tool arguments.
            try:
                arguments = json.loads(call["arguments"])

            except (
                KeyError,
                TypeError,
                json.JSONDecodeError,
            ):
                messages.append(
                    _tool_message(
                        call_id,
                        {
                            "status": "rejected",
                            "error": "Invalid JSON tool arguments.",
                        },
                    )
                )
                continue

            # Validate search request.
            valid, error = validate_search(
                arguments=arguments,
                site_lat=site_lat,
                site_lng=site_lng,
                original_radius_m=radius_m,
            )

            if not valid:
                messages.append(
                    _tool_message(
                        call_id,
                        {
                            "status": "rejected",
                            "error": error,
                        },
                    )
                )

                escalations.append({
                    "type": "invalid_discovery_search",
                    "arguments": arguments,
                    "reason": error,
                })

                continue

            google_type = arguments["google_type"]

            lat = float(arguments["lat"])
            lng = float(arguments["lng"])
            search_radius = float(arguments["radius_m"])

            # Create a normalized key to avoid exact duplicate searches.
            search_key = (
                google_type,
                round(lat, 6),
                round(lng, 6),
                round(search_radius, 1),
            )

            if search_key in seen_searches:
                messages.append(
                    _tool_message(
                        call_id,
                        {
                            "status": "duplicate_search",
                            "message": (
                                "This exact search was already executed."
                            ),
                        },
                    )
                )
                continue

            seen_searches.add(search_key)
            tool_call_count += 1

            # -------------------------------------------------
            # 4. Execute Google Places search.
            # -------------------------------------------------

            try:
                result = await tool_runner.call(
                    places_nearby,
                    lat=lat,
                    lng=lng,
                    radius_m=search_radius,
                    types=[google_type],
                )

                places = _extract_places(result)

                search_record = {
                    "google_type": google_type,
                    "center": {
                        "lat": lat,
                        "lng": lng,
                    },
                    "radius_m": search_radius,
                    "status": result.status,
                    "returned_count": len(places),
                    "capped": result.capped,
                    "source": result.source,
                    "retrieved_at": result.retrieved_at,
                    "error": result.error or None,
                }

                searches.append(search_record)

                # -------------------------------------------------
                # 5. Deduplicate businesses by Google Place ID.
                # -------------------------------------------------

                new_businesses = 0

                for place in places:

                    place_id = _place_id(place)

                    if not place_id:
                        escalations.append({
                            "type": "missing_place_id",
                            "place": place,
                        })
                        continue

                    if place_id not in businesses:
                        businesses[place_id] = {
                            **place,
                            "place_id": place_id,
                            "discovered_google_types": [],
                            "discovery_mode": "autonomous_agent",
                        }

                        new_businesses += 1

                    discovered_types = businesses[
                        place_id
                    ]["discovered_google_types"]

                    if google_type not in discovered_types:
                        discovered_types.append(google_type)

                # -------------------------------------------------
                # 6. Send results back to the discovery agent.
                # -------------------------------------------------

                messages.append(
                    _tool_message(
                        call_id,
                        {
                            "status": result.status,
                            "google_type": google_type,
                            "returned_count": len(places),
                            "new_unique_businesses": new_businesses,
                            "capped": result.capped,
                            "places": _compact_places(places),
                            "error": result.error or None,
                        },
                    )
                )

                if result.status == "error":
                    escalations.append({
                        "type": "places_api_error",
                        "search": search_record,
                        "reason": result.error,
                    })

                if result.capped:
                    escalations.append({
                        "type": "possibly_incomplete_search",
                        "search": search_record,
                        "reason": (
                            "The Places result may be incomplete. "
                            "A capped result does not prove more "
                            "businesses exist."
                        ),
                    })

            except Exception as exc:

                messages.append(
                    _tool_message(
                        call_id,
                        {
                            "status": "error",
                            "error": str(exc),
                        },
                    )
                )

                escalations.append({
                    "type": "places_search_execution_error",
                    "arguments": arguments,
                    "reason": str(exc),
                })

    # ---------------------------------------------------------
    # 7. Handle agent termination.
    # ---------------------------------------------------------

    if not finished:
        escalations.append({
            "type": "agent_stopped_without_final_response",
            "model_turns": model_turn_count,
            "tool_calls": tool_call_count,
        })

    # ---------------------------------------------------------
    # 8. Calculate distance for every discovered business.
    # ---------------------------------------------------------

    for place in businesses.values():

        lat = place.get("lat")
        lng = place.get("lng")

        try:
            if lat is None or lng is None:
                raise ValueError("Missing coordinates.")

            lat = float(lat)
            lng = float(lng)

            if not math.isfinite(lat) or not math.isfinite(lng):
                raise ValueError("Invalid coordinates.")

            place["distance_from_site_m"] = round(
                haversine_m(
                    site_lat,
                    site_lng,
                    lat,
                    lng,
                ),
                1,
            )

        except (TypeError, ValueError):
            place["distance_from_site_m"] = None

            escalations.append({
                "type": "business_distance_unavailable",
                "place_id": place.get("place_id"),
                "name": place.get("name"),
                "reason": "Business coordinates are missing or invalid.",
            })

    # ---------------------------------------------------------
    # 9. Return discovery results.
    # ---------------------------------------------------------

    return {
        "businesses": list(businesses.values()),
        "business_count": len(businesses),

        "searches": searches,
        "search_count": len(searches),

        "agent": {
            "finished": finished,
            "final_response": final_response,
            "model_turns": model_turn_count,
            "tool_calls": tool_call_count,
        },

        "usage": {
            **usage,
            "seconds": round(usage["seconds"], 3),
            "cost_usd": (
                round(usage["cost_usd"], 6)
                if usage["cost_known"]
                else None
            ),
        },

        "escalations": escalations,
        "tool_log": tool_runner.log,
    }