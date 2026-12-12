"""Each agent's result as a short chat reply, written as soon as the agent finishes.

The saved results are data (summaries, fact lists, scores) and read badly as they are: raw
text, internal ids like F3 or P126, long lists. So a cheap model rewrites each result into
a short Markdown reply, like a chat assistant would: one opening line, a few topics in bold,
and bullets under each. It works only from the agent's own result:

- every bullet ends with the numbers of the facts it uses, like [2][5], so the chat can link
  each one to its source;
- code checks that every number in the reply appears in the result; if not, or if the model
  fails, the reply is built by code from the summary and the first facts instead.

So the reply adds no facts and no estimates (the "no estimated facts" rule). It is only for
the chat: the saved result does not change.
"""

import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from app.shared.llm import openrouter

MAX_FACTS = 80  # facts the writer sees, numbered [1]..[n]
MAX_TEXT = 300  # characters of one fact's value
MAX_EXTRA = 12_000  # characters of the rest of the result

NAMES = {
    "site_analysis": "Site analysis",
    "market": "Market research",
    "competitors": "Competitors",
    "segments": "Segments",
    "gaps": "Gap analysis",
    "supervisor_review": "Supervisor",
}

# Internal ids the agents use (F3, D7, P126, Q2, S12...), alone or as a list in brackets.
CODE_LIST = re.compile(r"\s*\((?:\s*[A-Z]{1,3}\d{1,4}\s*,?)+\)")
CODE = re.compile(r"\b[A-Z]{1,2}\d{1,4}\b")
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
REF = re.compile(r"\[(\d+)\]")

PROMPT = """You turn one research agent's result into a short chat reply for a business
owner who is not an expert. Write Markdown:
- one or two plain sentences that say what the agent found and why it matters;
- then 2 to 5 topics, each a line in bold (like **Roads and access**) followed by 2 to 5
  bullets (`- `). A bullet may have sub-bullets (two spaces then `- `).
- End every bullet that states a fact with the numbers of the facts it uses, like [3] or
  [3][7], taken from the numbered facts below.
Rules:
- Use ONLY what is in the result. Copy every number exactly as it is written there. Never
  add a number, a name or an estimate that is not in the result.
- Never write internal ids such as F1, D7, P126, Q3 or S12: name the thing instead.
- When the result names places (e.g. "Sports: Wadi Degla Club"), give 2 or 3 by name under
  their topic, with their distance.
- Plain words, short sentences, no tables, no headings with #, no closing remarks.
- At most 220 words."""


def writer():
    """The model that writes the replies: cheap and quick, it only rewords."""
    return openrouter("anthropic/claude-haiku-5.5", temperature=0, max_tokens=2000)


def scrub(text: str) -> str:
    """Text without internal ids (F3, P126...) and the empty brackets they leave."""
    text = CODE_LIST.sub("", text)
    text = CODE.sub("", text)
    return re.sub(r"\s{2,}", " ", re.sub(r"\(\s*\)", "", text)).strip()


def short(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return text if len(text) <= MAX_TEXT else text[:MAX_TEXT] + "…"


def facts_of(value: dict[str, Any]) -> list[dict[str, Any]]:
    """The result's facts, in order: its own `facts`, then the evidence behind Gap scores."""
    facts = list(value.get("facts") or [])
    for o in value.get("opportunities") or []:
        for key in ("demand", "competition", "fit"):
            facts += (o.get(key) or {}).get("evidence") or []
    for n in value.get("not_suitable") or []:
        facts += n.get("evidence") or []
    return [f for f in facts if isinstance(f, dict) and f.get("label")][:MAX_FACTS]


def without_evidence(v: Any) -> Any:
    return {k: x for k, x in v.items() if k != "evidence"} if isinstance(v, dict) else v


def material(field: str, value: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    """What the writer reads: the summary, the numbered facts and the rest of the result."""
    facts = facts_of(value)
    rest = {k: v for k, v in value.items() if k not in ("summary", "facts")}
    # The evidence is already in the facts. Copies: the result itself must not change.
    rest["opportunities"] = [
        {k: without_evidence(v) for k, v in o.items()} for o in rest.get("opportunities") or []
    ]
    lines = [f"Agent: {NAMES.get(field, field)}", f"Summary: {value.get('summary') or ''}"]
    lines += ["Facts:"] + [
        f"[{i}] {f['label']}: {short(f.get('value'))}{' ' + f['unit'] if f.get('unit') else ''}"
        for i, f in enumerate(facts, 1)
    ]
    extra = json.dumps(rest, ensure_ascii=False, default=str)
    if extra not in ("{}", "null"):
        lines.append("Rest of the result: " + extra[:MAX_EXTRA])
    return "\n".join(lines), facts


def numbers_ok(reply: str, source: str) -> bool:
    """Every number in the reply (fact references aside) is written in the result too."""
    known = {n.replace(",", "") for n in NUMBER.findall(REF.sub("", source))}
    said = NUMBER.findall(REF.sub("", reply))
    return all(n.replace(",", "") in known for n in said)


def refs_ok(reply: str, facts: list[dict[str, Any]]) -> bool:
    return all(1 <= int(n) <= len(facts) for n in REF.findall(reply))


def fact_line(fact: dict[str, Any]) -> str:
    """One fact as plain words: "Search radius: 7000 m". A count table reads "food 96, retail
    71"; a label that already says its value (e.g. "Places found by category: food 96") stays
    as it is."""
    value = fact.get("value")
    if isinstance(value, dict):
        text = ", ".join(f"{k} {v}" for k, v in value.items())
    elif isinstance(value, list):
        text = ", ".join(str(v) for v in value)
    else:
        text = short(value)
    label = scrub(str(fact["label"]))
    if ":" in label or not text:
        return label
    unit = f" {fact['unit']}" if fact.get("unit") else ""
    return f"{label}: {scrub(text)}{unit}"


def plain_reply(field: str, value: dict[str, Any]) -> str:
    """The reply built by code: the summary, then the first facts as bullets."""
    audience = value.get("audience") or {}
    summary = scrub(str(value.get("summary") or audience.get("summary") or ""))
    facts = facts_of(value)[:6]
    lines = [summary or f"{NAMES.get(field, field)} is done."]
    if facts:
        lines += ["", "**Key facts**"] + [f"- {fact_line(f)} [{i}]" for i, f in enumerate(facts, 1)]
    for key, title in (("age_groups", "Ages"), ("household_types", "Households")):
        groups = audience.get(key) or []
        said = [
            f"- {scrub(g['label'])}: {scrub(g['statements'][0]['text'])}"
            for g in groups
            if g.get("statements")
        ]
        if said:
            lines += ["", f"**{title}**", *said[:4]]
    return "\n".join(lines)


async def write_reply(field: str, value: Any, model=None) -> str:
    """The chat reply for one agent's result (Markdown with [n] fact references)."""
    if not isinstance(value, dict):
        return f"{NAMES.get(field, field)} is done."
    if field == "supervisor_review":
        issues = [scrub(str(i)) for i in value.get("open_issues") or []]
        rounds = value.get("rounds") or 0
        head = f"The Supervisor checked the agents' work ({rounds} rerun rounds)."
        return "\n".join([head, *(f"- {i}" for i in issues)]) if issues else head
    source, facts = material(field, value)
    try:
        answer = await (model or writer()).ainvoke([SystemMessage(PROMPT), HumanMessage(source)])
        reply = scrub_reply(str(answer.content))
    except Exception:  # noqa: BLE001 - the reply is a nicety: fall back, never fail the run
        return plain_reply(field, value)
    if reply and numbers_ok(reply, source) and refs_ok(reply, facts):
        return reply
    return plain_reply(field, value)


def scrub_reply(reply: str) -> str:
    """The model's reply without ids, keeping its line breaks and [n] references."""
    lines = []
    for line in reply.strip().splitlines():
        indent = line[: len(line) - len(line.lstrip())]
        lines.append(indent + scrub(line) if line.strip() else "")
    return "\n".join(lines)
