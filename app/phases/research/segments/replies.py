"""Ask a model for a JSON reply and read it. Prompts here ask for "JSON only"."""

import json
import re
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

ATTEMPTS = 3
FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I)


class ReplyError(Exception):
    """The model gave no reply that could be read."""


def parse_json(text: str) -> dict[str, Any]:
    """The JSON object in a reply, tolerating ```json fences and text around it."""
    cleaned = FENCE.sub("", text.strip())
    try:
        found = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise ReplyError("The reply has no JSON object") from None
        try:
            found = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ReplyError(f"The reply's JSON is invalid: {exc}") from None
    if not isinstance(found, dict):
        raise ReplyError("The reply's JSON is not an object")
    return found


async def ask_json(
    model: BaseChatModel, system: str, user: str, needed: set[str] | None = None
) -> tuple[dict[str, Any], int]:
    """(answer, number of calls). A reply with no JSON, or without the `needed` keys, is asked
    again, up to ATTEMPTS calls, the later ones at temperature 0. The fullest answer is kept."""
    messages = [SystemMessage(system), HumanMessage(user)]
    best: dict[str, Any] | None = None
    last_error: ReplyError | None = None
    for attempt in range(1, ATTEMPTS + 1):
        llm = model.bind(temperature=0) if attempt > 1 else model
        reply = await llm.ainvoke(messages)
        try:
            answer = parse_json(reply.text)
        except ReplyError as error:
            last_error = ReplyError(f"{error}. Reply starts: {reply.text[:300]!r}")
            continue
        if best is None or len(answer) > len(best):
            best = answer
        if needed is None or needed <= set(answer):
            return answer, attempt
    if best is None:
        raise last_error or ReplyError("The model gave no usable reply")
    return best, ATTEMPTS
