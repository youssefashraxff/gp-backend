"""Segment analysis (spec 6.4): who the site's customers are.

A fixed workflow with one agent step, as decided in X4:

    search_housing -> read_housing -> search_compounds -> read_again -> classify_housing
        -> audience_plan -> (audience_search -> audience_final) -> audience_check
        -> collect_questions -> decide_escalations -> (ask_expert) -> build_output

The steps in code: the property-site searches, the checks, the class lean (the only arithmetic)
and the audience checks. The models only read: the strong model reads the listings, the audience
model reads the Competitors places and may ask for web searches once. No model calculates.
Every model goes through openrouter().
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, NotRequired, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.types import Checkpointer

from app.phases.research.feedback import with_feedback
from app.phases.research.segments import audience as aud
from app.phases.research.segments.audience_input import build_input
from app.phases.research.segments.checks import check, field_ok
from app.phases.research.segments.classify import BANDS, classify
from app.phases.research.segments.gather import area_name, gather, gather_compounds
from app.phases.research.segments.replies import ReplyError, ask_json
from app.shared.hitl.escalation import AnswerLookup, Escalator, ExpertAnswer
from app.shared.llm import openrouter
from app.shared.schemas_generated.escalation_schema import PhaseName
from app.shared.schemas_generated.evidence_schema import Evidence, FactType, Kind, Source
from app.shared.schemas_generated.evidence_schema import Fact as SchemaFact
from app.shared.schemas_generated.research_result_schema import SegmentsOutput

PROMPTS = Path(__file__).parent / "prompts"
ESCALATOR = Escalator(phase=PhaseName.research, agent="segments")
MAX_COMPOUNDS = 12
REQUIRED_KEYS = {"compounds", "listings", "escalations", "summary"}
# A reply with these two is usable. A missing `escalations` or `summary` is filled by the code
# instead of asking the model again, which costs a whole new call.
NEEDED_KEYS = {"compounds", "listings"}
CLASS_FIELD = "class_lean"
PRICE_FIELD = "housing_prices"
AUDIENCE_FIELD = "audience"


def prompt(name: str) -> str:
    return (PROMPTS / f"{name}.md").read_text(encoding="utf-8")


def sonnet() -> ChatOpenAI:
    """Reads the listings: the only model with a stable class on both test sites (X4)."""
    return openrouter("anthropic/claude-sonnet-5.5", max_tokens=16000)


def hydrogen() -> ChatOpenAI:
    """Writes the audience: the only model that asked for searches (X4)."""
    return openrouter("google/gemini-4-hydrogen", reasoning_effort="low", max_tokens=16000)


class SegmentsInput(TypedDict):
    site: dict[str, Any]  # name, lat, lng, optional area
    competitors: dict[str, Any]  # the Competitors result: businesses, search_radius_m, summaries
    concept_id: NotRequired[str]
    # The Supervisor's problems with the last answer, on a rerun only (feedback.feedback_for)
    supervisor_feedback: NotRequired[list[dict[str, Any]]]


class SegmentsState(SegmentsInput):
    known: dict[str, dict[str, Any]]  # retrieved facts: T.. (pass 1), C.. (pass 2), S.. (audience)
    seen: list[list[str]]  # (page, snippet) pairs already kept, so no result comes twice
    answer: dict[str, Any]  # the model's reading of the listings
    compounds: list[str]
    search_log: list[dict[str, Any]]
    model_calls: int
    facts: list[dict[str, Any]]  # the checked housing records (the expert's context)
    lean: dict[str, Any]
    housing_summary: NotRequired[dict[str, Any] | None]
    audience_data: dict[str, Any]
    audience_reply: dict[str, Any]
    audience_searches: int
    audience: dict[str, Any]  # the checked audience result
    escalations: list[dict[str, Any]]
    to_ask: NotRequired[list[dict[str, Any]]]
    output: NotRequired[dict[str, Any]]


# ---- facts the expert sees and the expert's answers ------------------------------------------

_SOURCE_KIND = {"retrieved": Kind.api, "computable": Kind.function, "expert": Kind.escalation}


def schema_fact(fact: dict[str, Any]) -> SchemaFact:
    """One of this agent's facts as a gp-schemas Fact (what the expert sees)."""
    return SchemaFact(
        label=fact["claim"],
        value=fact["value"],
        evidence=Evidence(
            fact_type=FactType(fact["type"]),
            source=Source(
                kind=_SOURCE_KIND[fact["type"]], ref=fact["evidence"]["source"], title=None
            ),
            retrieved_at=fact["evidence"]["retrieved_at"],
        ),
    )


def answer_fact(answer: ExpertAnswer) -> dict[str, Any]:
    """The expert's answer as a fact, sourced to its escalation (spec 5.4 step 6)."""
    return {
        "claim": f"{answer.question} {answer.value}",
        "value": answer.value,
        "type": "expert",
        "field": answer.field,
        "evidence": {"source": answer.escalation_id, "retrieved_at": answer.answered_at},
    }


def expert_answer(facts: list[dict[str, Any]], field: str) -> dict[str, Any] | None:
    return next((f for f in facts if f["type"] == "expert" and f.get("field") == field), None)


# ---- reading the listings --------------------------------------------------------------------


def reading_input(site: dict[str, Any], known: dict[str, dict[str, Any]]) -> str:
    listed = "\n".join(f"{i} [{f['source']}]: {f['claim']}" for i, f in known.items())
    place = f" ({site['lat']}, {site['lng']})" if "lat" in site and "lng" in site else ""
    return f"Site: {site['name']}{place}\nArea searched: {area_name(site)}\nFacts:\n{listed}"


def compound_names(answer: dict[str, Any], known: dict[str, dict[str, Any]]) -> list[str]:
    """Compound names from the first reading: the `compounds` list, plus the compound of each
    record. A name counts only if its fact really contains it."""
    found = list(answer.get("compounds", []))
    found += [x["compound"] for x in answer.get("listings", []) if x.get("compound")]
    names: dict[str, str] = {}
    for item in found:
        if field_ok(item, known, False):
            names.setdefault(item["value"].strip().lower(), item["value"].strip())
    return list(names.values())[:MAX_COMPOUNDS]


# ---- questions for the expert ----------------------------------------------------------------


def class_question(site_name: str, lean: dict[str, Any]) -> dict[str, Any]:
    """The income-class question, laid out to be read: a short question, then the classes one
    per line (the chat shows lines after the first as a list), and the reason on its own."""

    def egp(n: int | None) -> str:
        return f"{n:,}" if n is not None else ""

    def band(c: dict[str, Any]) -> str:
        r = c["monthly_net_income_egp"]
        return (
            f"{egp(r['min'])}+ EGP" if r["max"] is None else f"{egp(r['min'])}-{egp(r['max'])} EGP"
        )

    lines = [f"- Class {c['id']}: {band(c)} a month" for c in BANDS["categories"]]
    by_id = {c["id"]: c for c in BANDS["categories"]}
    found = lean["units_used"]
    return {
        "field": CLASS_FIELD,
        "question": "\n".join(
            [
                f"Which income class fits the people around {site_name}?",
                "Net monthly household income:",
                *lines,
            ]
        ),
        "reason": (
            "We work this out from the monthly instalments of homes for sale nearby, and we need "
            f"at least {lean['min_units']}. "
            + ("We found none." if not found else f"We found only {found}.")
        ),
        "choices": [f"Class {i} ({band(by_id[i])})" for i in (3, 4, 5)]
        + ["A field check is needed"],
    }


def class_from_answer(text: str) -> int | None:
    """The class the expert named: exactly one digit 1-5 in the answer, else None. The
    income range in brackets after a choice ("Class 3 (25,000-50,000 EGP)") doesn't count."""
    digits = set(re.findall(r"[1-5]", re.sub(r"\(.*?\)", "", text)))
    return int(digits.pop()) if len(digits) == 1 else None


def question_fields(found: list[dict[str, Any]], prefix: str) -> list[dict[str, Any]]:
    """Questions the model raised, one field each (the expert is asked once per field)."""
    return [{**q, "field": f"{prefix}_{n}"} for n, q in enumerate(found, 1)]


def to_escalation(question: dict[str, Any], field: str) -> dict[str, Any]:
    return {
        "field": field,
        "question": question["question"],
        "reason": question.get("reason") or "needs the expert",
        "choices": question.get("choices") or ["I will answer", "A field check is needed"],
    }


# ---- the output ------------------------------------------------------------------------------


def class_lean_output(state: SegmentsState) -> dict[str, Any]:
    lean = state["lean"]
    given = expert_answer(state.get("facts", []), CLASS_FIELD)
    named = class_from_answer(given["value"]) if given else None
    assumptions = list(lean.get("assumptions") or [])
    income = None
    if lean.get("class") is not None:
        needed = lean["standard"]["income_needed_monthly_egp"]
        income = {k: needed[k] for k in ("low", "median", "high")}
        check_price = lean.get("price_check") or {}
        if check_price.get("agrees") is False:
            assumptions.append("a second reading from total prices points to another class")
    else:
        assumptions.append(
            f"fewer than {lean['min_units']} sale units had a monthly instalment with a "
            "readable plan length"
        )
    if named is not None and given:
        category = next(c for c in BANDS["categories"] if c["id"] == named)
        assumptions.append(f"class given by the expert (escalation {given['evidence']['source']})")
        return {
            "class_id": named,
            "category": category["working_name"],
            "confidence": "high",
            "units_used": lean["units_used"],
            "reference_plan_years": lean.get("reference_plan_years"),
            "income_needed_monthly_egp": income,
            "assumptions": assumptions,
        }
    return {
        "class_id": lean["class"]["id"] if lean.get("class") else None,
        "category": lean["class"]["working_name"] if lean.get("class") else None,
        "confidence": lean["confidence"],
        "units_used": lean["units_used"],
        "reference_plan_years": lean.get("reference_plan_years"),
        "income_needed_monthly_egp": income,
        "assumptions": assumptions,
    }


def group_output(groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for item in groups:
        label = next((item[k] for k in ("label", "group", "type", "theme") if item.get(k)), "")
        out.append({"label": str(label), "statements": item["statements"]})
    return out


def audience_output(state: SegmentsState) -> dict[str, Any]:
    checked = state["audience"]
    profile = checked["audience"]
    lifestyle = group_output(profile["lifestyle_and_spending"])
    for field in [e["field"] for e in state.get("escalations", [])]:
        given = expert_answer(state.get("facts", []), field)
        if given and field != CLASS_FIELD:
            lifestyle.append(
                {
                    "label": "Given by the expert",
                    "statements": [
                        {
                            "text": given["value"],
                            "kind": "fact",
                            "based_on": [given["evidence"]["source"]],
                            "confidence": "medium",
                        }
                    ],
                }
            )
    fit = profile["housing_fit"]
    agreement = fit["agreement"]
    if agreement not in ("agrees", "partly", "disagrees", "no housing signal"):
        agreement = "no housing signal"
    gender = profile["gender"]
    lean = gender["lean"]
    if lean not in ("mixed", "mostly male", "mostly female", "not enough evidence"):
        lean = "not enough evidence"
    return {
        "summary": profile["summary"] or checked["summary"],
        "age_groups": group_output(profile["age_groups"]),
        "gender": {"lean": lean, "statements": gender["statements"]},
        "household_types": group_output(profile["household_types"]),
        "lifestyle_and_spending": lifestyle,
        "housing_fit": {"agreement": agreement, "statements": fit["statements"]},
    }


def agent_output(result: dict[str, Any]) -> dict[str, Any]:
    """The finished result in the research output shape (gp-schemas `SegmentsOutput`)."""
    return SegmentsOutput.model_validate(result["output"]).model_dump(mode="json")


# ---- the graph -------------------------------------------------------------------------------


def build_segments_graph(
    reader: BaseChatModel | None = None,
    writer: BaseChatModel | None = None,
    *,
    lookup: AnswerLookup | None = None,
    checkpointer: Checkpointer = None,
):
    """`reader` reads the listings, `writer` writes the audience (both default to the models of
    spec 6.4). `lookup`: finds answers the expert gave before, reused instead of asking again.
    `checkpointer`: needed to pause for the expert (interrupt). Leave it None when this graph is
    a subgraph: it then uses the parent graph's checkpointer."""
    read_model = reader or sonnet()
    write_model = writer or hydrogen()
    listings_prompt = prompt("listings_v15")
    audience_prompt = prompt("audience_v4")

    async def search_housing(state: SegmentsState) -> dict:
        known, log, seen = await gather(state["site"])
        return {"known": known, "search_log": log, "seen": [list(k) for k in seen]}

    async def read_housing(state: SegmentsState) -> dict:
        answer, calls = await ask_json(
            read_model,
            listings_prompt,
            with_feedback(
                reading_input(state["site"], state["known"]), state.get("supervisor_feedback")
            ),
            NEEDED_KEYS,
        )
        return {
            "answer": answer,
            "compounds": compound_names(answer, state["known"]),
            "model_calls": calls,
        }

    async def search_compounds(state: SegmentsState) -> dict:
        if not state["compounds"]:
            return {}
        seen = {tuple(k) for k in state["seen"]}
        more, more_log = await gather_compounds(state["compounds"], state["site"], seen)
        return {
            "known": {**state["known"], **more},
            "search_log": state["search_log"] + more_log,
            "seen": [list(k) for k in seen],
        }

    async def read_again(state: SegmentsState) -> dict:
        if not state["compounds"]:  # nothing new was searched: the first reading stands
            return {}
        answer, calls = await ask_json(
            read_model,
            listings_prompt,
            with_feedback(
                reading_input(state["site"], state["known"]), state.get("supervisor_feedback")
            ),
            NEEDED_KEYS,
        )
        return {"answer": answer, "model_calls": state["model_calls"] + calls}

    def classify_housing(state: SegmentsState) -> dict:
        answer = dict(state["answer"])
        answer.setdefault("escalations", [])
        answer.setdefault("summary", "")
        out = check(answer, state["known"], state["site"]["name"])
        lean = classify(out["facts"], state["known"], area_name(state["site"]))
        data = build_input(state["competitors"], state["site"]["name"], state["site"]["name"])
        return {"facts": out["facts"], "lean": lean, "audience_data": data, "answer": out}

    def housing_for_model(state: SegmentsState) -> tuple[str | None, dict | None]:
        lean = state["lean"]
        return aud.housing_signal(lean) if lean else (None, None)

    async def audience_plan(state: SegmentsState) -> dict:
        data = state["audience_data"]
        places_text, _ = aud.place_lines(data)
        housing, summary = housing_for_model(state)
        user = aud.build_user(data, places_text, {}, 0, 1, False, housing)
        user = with_feedback(user, state.get("supervisor_feedback"))
        reply, calls = await ask_json(write_model, audience_prompt, user)
        return {
            "audience_reply": reply,
            "housing_summary": summary,
            "model_calls": state["model_calls"] + calls,
            "audience_searches": 0,
        }

    def plan_gave_final(state: SegmentsState) -> str:
        reply = state["audience_reply"]
        asked = [q for q in reply.get("searches") or [] if isinstance(q, dict) and q.get("query")]
        if "final" in reply or "audience" in reply or "well_known_places" in reply or not asked:
            return "audience_final"
        return "audience_search"

    async def audience_search(state: SegmentsState) -> dict:
        asked = [q for q in state["audience_reply"].get("searches") or [] if q.get("query")]
        queries = asked[: min(aud.MAX_PER_ROUND, aud.MAX_SEARCHES)]
        facts, log = await aud.search_facts(queries, 1, set())
        return {
            "known": {**state["known"], **facts},
            "search_log": state["search_log"] + log,
            "audience_searches": len(queries),
        }

    async def audience_final(state: SegmentsState) -> dict:
        reply = state["audience_reply"]
        if "final" in reply or "audience" in reply or "well_known_places" in reply:
            return {"audience_reply": reply.get("final", reply)}
        data = state["audience_data"]
        places_text, _ = aud.place_lines(data)
        housing, _ = housing_for_model(state)
        searched = {i: f for i, f in state["known"].items() if i.startswith("S")}
        user = aud.build_user(
            data, places_text, searched, state["audience_searches"], 2, True, housing
        )
        user = with_feedback(user, state.get("supervisor_feedback"))
        try:
            final, calls = await ask_json(write_model, audience_prompt, user)
        except ReplyError:
            return {"audience_reply": {}}  # no answer: the check turns it into a question
        return {
            "audience_reply": final.get("final", final),
            "model_calls": state["model_calls"] + calls,
        }

    def audience_check(state: SegmentsState) -> dict:
        _, refs = aud.place_lines(state["audience_data"])
        known = {i: f for i, f in state["known"].items() if i.startswith("S")}
        housing = state.get("housing_summary") is not None
        checked = aud.check(
            state["audience_reply"], refs, known, extra_ids=["H1"] if housing else []
        )
        return {"audience": checked}

    def collect_questions(state: SegmentsState) -> dict:
        site_name = state["site"]["name"]
        questions: list[dict[str, Any]] = []
        lean = state["lean"]
        if lean["class"] is None:
            questions.append(class_question(site_name, lean))
        priced = state["answer"]
        for item in priced["escalations"]:  # no sourced price, or a figure that cannot be read
            if item.get("about"):
                questions.append(to_escalation(item, f"{PRICE_FIELD}_{len(questions)}"))
        if not state["facts"]:
            questions.append(
                to_escalation(
                    {
                        "question": f"No sourced housing price or rent was found for {site_name}. "
                        "Which range should be used?",
                        "reason": "no source",
                        "choices": ["I will give the prices", "A field check is needed"],
                    },
                    PRICE_FIELD,
                )
            )
        for n, item in enumerate(state["audience"]["escalations"], 1):
            questions.append(to_escalation(item, f"{AUDIENCE_FIELD}_{n}"))
        return {"escalations": questions}

    def build_output(state: SegmentsState) -> dict:
        output = {
            "by_business_type": [],
            "class_lean": class_lean_output(state),
            "audience": audience_output(state),
        }
        return {"output": SegmentsOutput.model_validate(output).model_dump(mode="json")}

    builder = StateGraph(SegmentsState, input_schema=SegmentsInput)
    decide_node, ask_node = ESCALATOR.nodes(lookup, to_fact=answer_fact, to_schema=schema_fact)
    for name, node in [
        ("search_housing", search_housing),
        ("read_housing", read_housing),
        ("search_compounds", search_compounds),
        ("read_again", read_again),
        ("classify_housing", classify_housing),
        ("audience_plan", audience_plan),
        ("audience_search", audience_search),
        ("audience_final", audience_final),
        ("audience_check", audience_check),
        ("collect_questions", collect_questions),
        ("decide_escalations", decide_node),
        ("ask_expert", ask_node),
        ("build_output", build_output),
    ]:
        builder.add_node(name, node)
    builder.add_edge(START, "search_housing")
    builder.add_edge("search_housing", "read_housing")
    builder.add_edge("read_housing", "search_compounds")
    builder.add_edge("search_compounds", "read_again")
    builder.add_edge("read_again", "classify_housing")
    builder.add_edge("classify_housing", "audience_plan")
    builder.add_conditional_edges(
        "audience_plan", plan_gave_final, ["audience_search", "audience_final"]
    )
    builder.add_edge("audience_search", "audience_final")
    builder.add_edge("audience_final", "audience_check")
    builder.add_edge("audience_check", "collect_questions")
    builder.add_edge("collect_questions", "decide_escalations")
    # All queued questions are asked in one pause (one interrupt), then the output is built.
    builder.add_conditional_edges(
        "decide_escalations",
        lambda state: "ask_expert" if state.get("to_ask") else "build_output",
        ["ask_expert", "build_output"],
    )
    builder.add_edge("ask_expert", "build_output")
    builder.add_edge("build_output", END)
    return builder.compile(checkpointer=checkpointer)


if __name__ == "__main__":
    # Draws the graph as a PNG through the mermaid.ink web service (sends only the node names).
    out = Path(__file__).with_name("graph.png")
    out.write_bytes(build_segments_graph().get_graph().draw_mermaid_png())
    print(f"Graph saved to {out}")
