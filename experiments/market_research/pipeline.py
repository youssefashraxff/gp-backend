"""The Market research experiment pipeline (plan X2): query writer → search → synthesis.

    Stage A  query writer (cheap model)   writes the questions (English + Arabic) itself,
                                          instead of the 12 fixed queries of the tool test
    Search   search.SearchLayer            each question = the decided 3 Serper searches
    Stage B  synthesis (strong model)     turns the numbered sources into sourced facts,
                                          escalations and a summary that cites its facts

Three patterns for stage A, so they can be compared:

    plan   one call writes every question up front (cheapest, can't react to results)
    loop   one call per question; each call sees what earlier questions found, and can
           stop early ({"done": true})
    tools  real tool calling: the model gets a `web_search` tool and decides itself when
           to call it, with what arguments, how many times, and when to stop. This is the
           spec's "single tool-calling agent", and the pattern that shows how each model
           USES the tool (valid arguments, wasted calls, stopping, Arabic, parallel calls)

The call limit counts **questions** (one question = one web_search tool call for the agent,
which runs 3 Serper requests). The trace logs both, so the limit can be decided either way.

Every step is recorded in `trace` (model, tokens, seconds, cost of each LLM call; each
question and what it found), so a run shows how a model used the tool, not only the result.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from experiments.market_research.metrics import is_arabic_query
from experiments.market_research.preprocess import preprocess_evidence_pack
from experiments.market_research.search import GROUPS, Question, SearchLayer
from experiments.market_research.semantic_metrics import (
    Embedder,
    cosine_similarity,
    ngram_embedder,
)
from experiments.shared.llm import (
    LLM,
    LLMError,
    LLMReply,
    ToolCallRejected,
    ToolLLM,
    ToolTurn,
    chat_tools,
    parse_json,
)

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
Pattern = Literal["plan", "loop", "tools"]


@dataclass
class Variant:
    """Everything one run tries. Change one thing at a time between runs."""

    query_model: str
    query_prompt: str  # file name in prompts/, e.g. "queries_v1"
    synthesis_model: str
    synthesis_prompt: str  # e.g. "synthesis_v1"
    pattern: Pattern = "plan"
    call_limit: int = 6
    search_mode: str = "cache"  # see search.py
    stop_after: Literal["search", "synthesis"] = "synthesis"
    evidence_from: str | None = None  # a saved run file: reuse its sources, skip stage A
    checklist: str = "checklist_v1"  # fills {{CHECKLIST}}; prompts without it ignore it
    reasoning_max_tokens: int | None = None  # synthesis model's thinking budget (OpenRouter)
    max_tokens: int = 8000  # synthesis model's output limit (thinking + answer)
    parallel_tool_calls: bool | None = None  # False asks the provider for one tool call per turn
    max_calls_per_turn: int | None = None  # cap tool calls executed in a single turn (1 or 3)
    strict_arabic: bool = False  # reject `ar` with Latin letters before calling Serper
    search_strategy: str = "serper_v5"  # settings/<name>.json (e.g. "serper_v6" adds Eskan/GOPP)
    preprocess: bool = False  # filter/rank/dedup evidence pack before Stage B
    dedup_queries: bool = False  # reject near-duplicate Wave-2 queries via cosine (>= 0.88)
    # shortcut: key() leaves the checklist out (it's in notes and the run file); add it
    # there once two checklist versions are compared in one suite.

    def key(self) -> str:
        """A short id that groups repeats of the same variant in metrics.csv."""
        turn_tag = ""
        if self.parallel_tool_calls is False:
            turn_tag += "|noparallel"
        if self.max_calls_per_turn is not None:
            turn_tag += f"|turn{self.max_calls_per_turn}"
        if self.strict_arabic:
            turn_tag += "|strictar"
        if self.dedup_queries:
            turn_tag += "|dedupq"
        if self.search_strategy != "serper_v5":
            turn_tag += f"|{self.search_strategy}"
        a = (
            "frozen"
            if self.evidence_from
            else (
                f"{self.pattern}|{self.query_model}|{self.query_prompt}"
                f"|limit{self.call_limit}{turn_tag}"
            )
        )
        b = (
            "-"
            if self.stop_after == "search"
            else f"{self.synthesis_model}|{self.synthesis_prompt}"
            + (f"|reason{self.reasoning_max_tokens}" if self.reasoning_max_tokens else "")
            + (f"|max{self.max_tokens}" if self.max_tokens != 8000 else "")
            + ("|pre" if self.preprocess else "")
        )
        return f"A[{a}] B[{b}]"


def load_prompt(name: str) -> str:
    path = PROMPTS_DIR / f"{name}.md"
    if not path.exists():
        raise FileNotFoundError(f"No prompt {path}")
    text = path.read_text(encoding="utf-8")
    # Drop the leading HTML comment (version notes for humans, not for the model).
    if text.lstrip().startswith("<!--"):
        text = text.split("-->", 1)[1]
    return text.strip()


def fill_prompt(name: str, v: Variant) -> str:
    """The prompt with {{CALL_LIMIT}} and {{CHECKLIST}} filled in. The checklist file is only
    read when the prompt asks for it, so older prompts run exactly as before."""
    text = load_prompt(name).replace("{{CALL_LIMIT}}", str(v.call_limit))
    if "{{CHECKLIST}}" in text:
        text = text.replace("{{CHECKLIST}}", load_prompt(v.checklist))
    return text


def site_brief(site: dict[str, Any]) -> str:
    return json.dumps(
        {
            "name": site.get("name"),
            "lat": site.get("lat"),
            "lng": site.get("lng"),
            "area_type": site.get("area_type"),
            "business_types": site.get("business_types") or [],
        },
        ensure_ascii=False,
        indent=1,
    )


def _llm_step(trace: list[dict[str, Any]], step: str, reply: LLMReply) -> None:
    entry = {"step": step, **reply.as_dict()}
    entry.pop("text")
    trace.append(entry)


def _questions(data: dict[str, Any]) -> list[Question]:
    out = []
    for q in data.get("questions") or []:
        group = q.get("group")
        if group in GROUPS and q.get("en") and q.get("ar"):
            out.append(Question(group, q["en"].strip(), q["ar"].strip(), q.get("why", "")))
    return out


# --- stage A ------------------------------------------------------------------------------


def _digest(found: list[dict[str, Any]]) -> str:
    """What earlier questions found, short enough to show the query writer each turn."""
    lines = []
    for entry in found:
        q = entry["question"]
        good = [r for r in entry["results"] if r["citable_type"]]
        titles = "; ".join((r["title"] or "")[:70] for r in good[:3])
        lines.append(
            f"- [{q['group']}] {q['en']} → {len(entry['results'])} sources, "
            f"{len(good)} from citable sites. Top: {titles or 'none'}"
        )
    return "\n".join(lines) or "(nothing searched yet)"


async def stage_a(
    site: dict[str, Any], v: Variant, llm: LLM, layer: SearchLayer, trace: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    system = fill_prompt(v.query_prompt, v)
    found: list[dict[str, Any]] = []
    asked: set[tuple[str, str]] = set()
    duplicates = 0

    def take(qs: list[Question]) -> list[Question]:
        nonlocal duplicates
        fresh = []
        for q in qs:
            k = (q.group, q.en.lower())
            if k in asked:
                duplicates += 1
                continue
            asked.add(k)
            fresh.append(q)
        return fresh

    if v.pattern == "plan":
        user = f"SITE:\n{site_brief(site)}\n\nWrite up to {v.call_limit} questions now."
        reply = llm(v.query_model, system, user)
        _llm_step(trace, "query_writer", reply)
        qs = take(_questions(parse_json(reply.text)))[: v.call_limit]
        found = list(await asyncio.gather(*(layer.ask(q) for q in qs)))
    else:  # loop
        while len(found) < v.call_limit:
            user = (
                f"SITE:\n{site_brief(site)}\n\nALREADY SEARCHED:\n{_digest(found)}\n\n"
                f"Questions left: {v.call_limit - len(found)}. Write the ONE next question, "
                'or {"done": true} if more searching would not add new evidence.'
            )
            reply = llm(v.query_model, system, user)
            _llm_step(trace, "query_writer", reply)
            data = parse_json(reply.text)
            if data.get("done"):
                trace.append({"step": "stop", "reason": "model said done"})
                break
            qs = take(_questions(data))[:1]
            if not qs:
                trace.append({"step": "stop", "reason": "no new valid question"})
                break
            found.append(await layer.ask(qs[0]))
        else:
            trace.append({"step": "stop", "reason": "call limit"})

    stops = [t["reason"] for t in trace if t.get("step") == "stop"]
    trace.append(
        {
            "step": "search_summary",
            "questions": len(found),
            "duplicates": duplicates,
            "stop": stops[-1] if stops else "planned",
        }
    )
    return found


# --- stage A, pattern "tools": native tool calling -----------------------------------------

WEB_SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": (
            "Search Google (Egypt) for one research question. Each call runs three searches "
            "(English open, Arabic on trusted Arabic sites, English on trusted English sites) "
            "and returns up to 10 merged sources with title, site, site type, date and snippet."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "group": {
                    "type": "string",
                    "enum": GROUPS,
                    "description": "What the question is about",
                },
                "en": {
                    "type": "string",
                    "description": "The question as a short English Google search",
                },
                "ar": {
                    "type": "string",
                    "description": (
                        "The same question as a natural Arabic Google search "
                        "(Arabic script only, no English or Latin words)"
                    ),
                },
            },
            "required": ["group", "en", "ar"],
        },
    },
}


def _tool_result(entry: dict[str, Any]) -> dict[str, Any]:
    """What the model sees after a call: short, so token use reflects the model, not us."""
    results = entry["results"]
    return {
        "n_results": len(results),
        "from_citable_sites": sum(r["citable_type"] for r in results),
        "results": [
            {
                "title": r["title"],
                "site": r["domain"],
                "site_type": r["source_type"],
                "date": r["date"],
                "snippet": (r["snippet"] or "")[:200],
            }
            for r in results[:10]
        ],
    }


async def stage_a_tools(
    site: dict[str, Any],
    v: Variant,
    tool_llm: ToolLLM,
    layer: SearchLayer,
    trace: list[dict[str, Any]],
    *,
    embedder: Embedder = ngram_embedder,
    dedup_threshold: float = 0.88,
) -> list[dict[str, Any]]:
    system = fill_prompt(v.query_prompt, v)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": f"SITE:\n{site_brief(site)}\n\nStart the market research."},
    ]
    found: list[dict[str, Any]] = []
    asked: set[tuple[str, str]] = set()
    asked_texts: list[str] = []
    calls = invalid = over_limit = duplicates = parallel_turns = turns = 0
    stop = "max turns"
    while turns < v.call_limit + 3:  # a model that never stops can't loop forever
        turns += 1
        choice = "auto" if calls < v.call_limit else "none"
        try:
            turn = tool_llm(v.query_model, messages, [WEB_SEARCH_TOOL], choice)
        except ToolCallRejected as exc:
            # The model produced a tool call the provider couldn't accept: a misuse of
            # the tool, so count it and let the model try again (the turn cap still holds).
            trace.append(
                {
                    "step": "tool_call",
                    "turn": turns,
                    "valid": False,
                    "error": f"rejected by provider: {str(exc)[:200]}",
                }
            )
            if choice == "none":
                over_limit += 1
                stop = "kept calling after the limit"
                break
            calls += 1
            invalid += 1
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Your last tool call could not be read (its arguments were not "
                        "valid JSON). Call web_search again with valid arguments, or finish."
                    ),
                }
            )
            continue
        _llm_step(trace, "agent", turn.reply)
        messages.append(turn.message)
        if not turn.tool_calls:
            stop = "model finished" if calls else "never called the tool"
            trace.append({"step": "agent_final", "text": turn.reply.text[:1000]})
            break
        parallel_turns += len(turn.tool_calls) > 1
        turn_calls = 0
        for c in turn.tool_calls:
            log: dict[str, Any] = {
                "step": "tool_call",
                "turn": turns,
                "name": c["name"],
                "arguments": c["arguments"],
            }
            if calls >= v.call_limit:
                over_limit += 1
                content: dict[str, Any] = {
                    "error": "Call limit reached; nothing was searched. Finish now."
                }
                log["valid"] = False
                log["error"] = "over limit"
            elif v.max_calls_per_turn is not None and turn_calls >= v.max_calls_per_turn:
                over_limit += 1
                content = {
                    "error": (
                        f"Per-turn limit ({v.max_calls_per_turn}) reached; nothing was searched "
                        "for this call. Read the results above before making your next search."
                    )
                }
                log["valid"] = False
                log["error"] = "over turn limit"
            else:
                calls += 1
                turn_calls += 1
                try:
                    args = json.loads(c["arguments"] or "{}")
                    qs = _questions({"questions": [args]}) if c["name"] == "web_search" else []
                except (json.JSONDecodeError, TypeError):
                    qs = []
                if not qs:
                    invalid += 1
                    content = {
                        "error": "Invalid call: web_search needs group (from the enum), en and ar."
                    }
                    log["valid"] = False
                    log["error"] = "invalid arguments"
                else:
                    q = qs[0]
                    if v.strict_arabic and not is_arabic_query(q.ar):
                        # Don't spend a Serper call or consume the call limit on a mixed-script
                        # Arabic query: count it as invalid and let the model rewrite it.
                        calls -= 1
                        turn_calls -= 1
                        invalid += 1
                        content = {
                            "error": (
                                "Invalid ar query: use Arabic script only with zero English "
                                "or Latin letters (digits like 2026 are fine). Rewrite ar in "
                                "pure Arabic and call web_search again."
                            )
                        }
                        log["valid"] = False
                        log["error"] = "non-arabic ar query"
                    else:
                        q_text = f"{q.en} {q.ar}".strip()
                        sim_max = 0.0
                        if v.dedup_queries:
                            if (q.group, q.en.lower()) in asked:
                                sim_max = 1.0
                            elif asked_texts:
                                vecs = embedder([*asked_texts, q_text])
                                sim_max = max(
                                    cosine_similarity(vecs[-1], prev) for prev in vecs[:-1]
                                )
                        if v.dedup_queries and sim_max >= dedup_threshold:
                            calls -= 1
                            turn_calls -= 1
                            invalid += 1
                            duplicates += 1
                            covered = {e["question"]["group"] for e in found}
                            missing = [g for g in GROUPS if g not in covered]
                            hint = (
                                f" Uncovered groups: {', '.join(missing)}."
                                if missing
                                else ""
                            )
                            content = {
                                "error": (
                                    f"Near-duplicate query rejected (cosine={sim_max:.2f} >= "
                                    f"{dedup_threshold:.2f}). Rephrase for a distinct angle."
                                    f"{hint}"
                                )
                            }
                            log["valid"] = False
                            log["error"] = "near-duplicate query"
                        else:
                            if (q.group, q.en.lower()) in asked:
                                duplicates += 1
                            asked.add((q.group, q.en.lower()))
                            asked_texts.append(q_text)
                            entry = await layer.ask(q)
                            found.append(entry)
                            content = _tool_result(entry)
                            log["valid"] = True
                            log["n_results"] = content["n_results"]
                            log["from_citable_sites"] = content["from_citable_sites"]
            trace.append(log)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": c["id"],
                    "content": json.dumps(content, ensure_ascii=False),
                }
            )
    trace.append(
        {
            "step": "search_summary",
            "questions": len(found),
            "duplicates": duplicates,
            "tool_calls": calls,
            "invalid_tool_calls": invalid,
            "over_limit_calls": over_limit,
            "parallel_turns": parallel_turns,
            "agent_turns": turns,
            "stop": stop,
        }
    )
    return found


def evidence_pack(found: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """All sources of all questions, de-duplicated and numbered S1, S2, ... for citing."""
    pack: list[dict[str, Any]] = []
    seen: dict[str, dict[str, Any]] = {}
    for entry in found:
        for r in entry["results"]:
            key = r["url"]
            if key in seen:
                seen[key]["groups"] = sorted({*seen[key]["groups"], entry["question"]["group"]})
                continue
            src = {"id": f"S{len(pack) + 1}", "groups": [entry["question"]["group"]], **r}
            seen[key] = src
            pack.append(src)
    return pack


# --- stage B ------------------------------------------------------------------------------


def _source_for_model(s: dict[str, Any]) -> dict[str, Any]:
    return {
        k: s.get(k) for k in ("id", "groups", "domain", "source_type", "title", "snippet", "date")
    }


def stage_b(
    site: dict[str, Any],
    pack: list[dict[str, Any]],
    v: Variant,
    llm: LLM,
    trace: list[dict[str, Any]],
    *,
    embedder: Embedder = ngram_embedder,
) -> dict[str, Any]:
    system = fill_prompt(v.synthesis_prompt, v)
    gate_note = ""
    if v.preprocess:
        pre = preprocess_evidence_pack(pack, site["site_id"], embedder=embedder)
        trace.append(pre.as_trace())
        citable = pre.kept
        if pre.missing_groups:
            gate_note = (
                "\n\nPRE-STAGE-B GATE NOTE: No relevant citable sources were retrieved for "
                f"groups: {', '.join(pre.missing_groups)}. Do NOT guess facts for those groups; "
                "record gaps or expert escalations instead."
            )
    else:
        citable = [s for s in pack if s["citable_url"]]  # unresolved redirects can't be cited
    user = (
        f"SITE:\n{site_brief(site)}{gate_note}\n\nSOURCES ({len(citable)}):\n"
        + json.dumps([_source_for_model(s) for s in citable], ensure_ascii=False, indent=1)
    )
    reply = llm(v.synthesis_model, system, user)
    _llm_step(trace, "synthesis", reply)
    return parse_json(reply.text)


def to_output(raw: dict[str, Any], pack: list[dict[str, Any]]) -> dict[str, Any]:
    """The model's answer in the shape experiments/shared/scoring.py scores.

    A fact citing no existing source id gets an empty evidence source, so evidence_coverage
    drops below 1.0: invented citations fail the gate instead of passing silently."""
    by_id = {s["id"]: s for s in pack if s["citable_url"]}
    facts = []
    for i, f in enumerate(raw.get("facts") or [], start=1):
        ids = [x for x in f.get("source_ids") or [] if x in by_id]
        first = by_id[ids[0]] if ids else None
        facts.append(
            {
                "id": f.get("id") or f"F{i}",
                "claim": f.get("claim", ""),
                "value": f.get("value"),
                "unit": f.get("unit"),
                "group": f.get("group"),
                "business_type": f.get("business_type"),
                "type": "retrieved",
                "source_ids": f.get("source_ids") or [],
                "valid_source_ids": ids,
                "evidence": {
                    "source": first["url"] if first else "",
                    "retrieved_at": first["retrieved_at"] if first else "",
                },
            }
        )
    return {
        "facts": facts,
        "escalations": raw.get("escalations") or [],
        "gaps": raw.get("gaps") or [],
        "summary": raw.get("summary", ""),
    }


# --- the whole run -----------------------------------------------------------------------

RUNS_DIR = Path(__file__).resolve().parent / "runs"


def evidence_file(evidence_from: str, site_id: str, runs_dir: Path = RUNS_DIR) -> Path:
    """`evidence_from` is a run file path, or the stage A part of a variant key (e.g.
    "plan|openrouter/x|queries_v1|limit6"): then the newest run of that stage A on this site
    is used, so a grid can compare synthesis models on identical sources for every site."""
    if evidence_from.endswith(".json"):
        return Path(evidence_from)
    for path in sorted(runs_dir.glob(f"*__{site_id}.json"), reverse=True):
        out = json.loads(path.read_text(encoding="utf-8"))["output"]
        if out.get("error") or not out.get("evidence_pack"):
            continue  # a failed run has no sources to share
        if out["variant"]["key"].startswith(f"A[{evidence_from}]"):
            return path
    raise FileNotFoundError(f"No run with stage A '{evidence_from}' for {site_id} in {runs_dir}")


def run_pipeline(
    site: dict[str, Any],
    v: Variant,
    llm: LLM,
    layer: SearchLayer | None = None,
    tool_llm: ToolLLM | None = None,
    *,
    embedder: Embedder = ngram_embedder,
) -> dict[str, Any]:
    layer = layer or SearchLayer(mode=v.search_mode, strategy_name=v.search_strategy)  # type: ignore[arg-type]
    trace: list[dict[str, Any]] = []
    error = ""

    if v.evidence_from:
        source = evidence_file(v.evidence_from, site["site_id"])
        saved = json.loads(source.read_text(encoding="utf-8"))["output"]
        found, pack = saved["questions"], saved["evidence_pack"]
        trace.append({"step": "frozen_evidence", "from": source.name})
    else:
        try:
            if v.pattern == "tools":
                if tool_llm is None:

                    def _default_tool_llm(
                        model: str,
                        messages: list[dict[str, Any]],
                        tools: list[dict[str, Any]],
                        tool_choice: str,
                    ) -> ToolTurn:
                        return chat_tools(
                            model,
                            messages,
                            tools,
                            tool_choice,
                            parallel_tool_calls=v.parallel_tool_calls,
                        )

                    active_tool_llm: ToolLLM = _default_tool_llm
                else:
                    active_tool_llm = tool_llm
                found = asyncio.run(
                    stage_a_tools(site, v, active_tool_llm, layer, trace, embedder=embedder)
                )
            else:
                found = asyncio.run(stage_a(site, v, llm, layer, trace))
        except LLMError as exc:
            found, error = [], f"stage A: {exc}"
        pack = evidence_pack(found)
        layer.save_redirects()

    output: dict[str, Any] = {"facts": [], "escalations": [], "gaps": [], "summary": ""}
    if v.stop_after == "synthesis" and not error:
        try:
            output = to_output(stage_b(site, pack, v, llm, trace, embedder=embedder), pack)
        except LLMError as exc:
            error = f"synthesis: {exc}"

    llm_steps = [t for t in trace if "input_tokens" in t]
    costs = [t["cost_usd"] for t in llm_steps]
    output.update(
        {
            "cost_usd": round(sum(costs), 6) if costs and None not in costs else None,
            "error": error,
            "variant": {**v.__dict__, "key": v.key()},
            "serper_requests": layer.serper_requests,
            "cache_hits": layer.cache_hits,
            "questions": found,
            "evidence_pack": pack,
            "trace": trace,
        }
    )
    return output
