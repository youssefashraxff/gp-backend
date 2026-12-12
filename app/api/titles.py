"""A short title for each study in the chat's list, like a chat assistant names its chats:
the area the site is in and what was asked, e.g. "New Cairo City: best business for this
plot". Never the coordinates.

The area comes from the local OpenStreetMap copy (no network, no model), the ask from the
goal the person typed (coordinates and map links taken out). Titles are worked out when a
study is listed or opened and kept in memory; nothing is stored.
"""

import re

from app.shared.schemas_generated.concept_schema import Concept
from app.shared.tools.osm import areas_containing

MAX_GOAL = 48  # characters of the ask in a title

# What the person may have pasted with their goal: map links, DMS and decimal coordinates.
LINK = re.compile(r"https?://\S+")
DMS = re.compile(r"\d{1,3}°\s*\d{1,2}'\s*[\d.]+\"?\s*[NSEW]", re.I)
DECIMAL = re.compile(r"-?\d{1,3}\.\d+\s*,\s*-?\d{1,3}\.\d+")

_titles: dict[str, str] = {}


def short_goal(text: str | None) -> str:
    """The goal without coordinates or links, cut at a word to MAX_GOAL characters."""
    text = DECIMAL.sub(" ", DMS.sub(" ", LINK.sub(" ", text or "")))
    text = re.sub(r"\s{2,}", " ", text).strip(" ,.-:;")
    # "what can I open at <pin>?" leaves "at ?": drop the word that pointed at the pin.
    text = re.sub(r"\s+(?:at|in|on|near|for)\s*([?!.]?)$", r"\1", text, flags=re.I)
    if len(text) > MAX_GOAL:
        text = text[:MAX_GOAL].rsplit(" ", 1)[0].rstrip(" ,.-:;") + "…"
    return text[:1].upper() + text[1:]


def make_title(area: str | None, concept: Concept) -> str:
    ask = short_goal(concept.input.preferences)
    if not ask:
        types = [str(getattr(b, "root", b)) for b in concept.input.business_types or []]
        ask = ", ".join(types[:3])
    place = area or short_goal(concept.input.site.name)
    if place and ask:
        return f"{place}: {ask}"
    return place or ask or "Pinned site"


async def with_title(concept: Concept) -> Concept:
    if concept.concept_id not in _titles:
        site = concept.input.site
        areas = await areas_containing(site.lat, site.lng)
        _titles[concept.concept_id] = make_title(areas[0] if areas else None, concept)
    return concept.model_copy(update={"title": _titles[concept.concept_id]})
