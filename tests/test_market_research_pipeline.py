"""The X2 Market research pipeline: query writer → search → synthesis, with fakes for the
LLM and Serper (no network)."""

import json
from pathlib import Path
from typing import Any

import pytest

from app.shared.tools.base import ToolResult
from experiments.market_research import pipeline, search
from experiments.market_research.grid import variants
from experiments.market_research.metrics import compute, number_grounded
from experiments.market_research.pipeline import Variant, run_pipeline
from experiments.market_research.report import build
from experiments.market_research.search import Question, SearchLayer
from experiments.shared.llm import LLMReply, parse_json
from experiments.shared.runner import site_ids

SITE = {
    "site_id": "site_01",
    "name": "Manara, New Obour City",
    "lat": 30.3,
    "lng": 31.5,
    "area_type": "new_city",
    "business_types": ["padel courts"],
}

QUESTIONS = {
    "questions": [
        {
            "group": "prices",
            "en": "New Obour City shop prices",
            "ar": "أسعار المحلات العبور الجديدة",
        },
        {"group": "supply", "en": "New Obour City malls", "ar": "مولات العبور الجديدة"},
        {"group": "prices", "en": "New Obour City shop prices", "ar": "مكرر"},  # duplicate
        {"group": "not_a_group", "en": "x", "ar": "y"},  # invalid, dropped
    ]
}
SYNTHESIS = {
    "facts": [
        {
            "id": "F1",
            "group": "prices",
            "claim": "Shops in New Obour sell at 45,000 EGP/m2",
            "value": "45,000",
            "unit": "EGP/m2",
            "source_ids": ["S1"],
        },
        {"id": "F2", "group": "supply", "claim": "Invented", "value": "99", "source_ids": ["S99"]},
    ],
    "escalations": [
        {"question": "Which price is right?", "reason": "conflict", "choices": ["a", "b"]}
    ],
    "summary": "Prices are high [F1].",
}


def reply(data: dict[str, Any], cost: float = 0.001) -> LLMReply:
    return LLMReply(json.dumps(data, ensure_ascii=False), "fake/m", 100, 50, 0.5, cost)


class FakeLLM:
    def __init__(self, *replies: dict[str, Any]) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[str, str]] = []

    def __call__(self, model: str, system: str, user: str) -> LLMReply:
        self.calls.append((model, user))
        return reply(self.replies.pop(0))


def fake_search(calls: list[dict[str, Any]]):
    async def web_search(
        text: str, lang: str = "en", sites=None, months=None, num: int = 10
    ) -> ToolResult:
        calls.append({"text": text, "lang": lang, "sites": sites, "months": months})
        slug = "price" if "سعار" in text or "price" in text else "mall"
        data = [
            {
                "url": f"https://www.youm7.com/{slug}-obour-{lang}",
                "title": f"العبور {slug} 45,000 جنيه",
                "snippet": "سعر المتر 45,000 جنيه في العبور الجديدة",
                "date": "Nov 16, 2026",
                "displayed_link": None,
            },
            {
                "url": "https://randomblog.com/obour",
                "title": "Obour blog",
                "snippet": "",
                "date": None,
                "displayed_link": None,
            },
        ]
        return ToolResult(
            "web_search", "fake", {"text": text}, "2026-11-29T10:00:00+00:00", "ok", data
        )

    return web_search


@pytest.fixture
def layer(tmp_path: Path, monkeypatch) -> tuple[SearchLayer, list[dict[str, Any]]]:
    monkeypatch.setattr(search, "REDIRECTS_FILE", tmp_path / "redirects.json")
    calls: list[dict[str, Any]] = []
    return SearchLayer(
        search_fn=fake_search(calls), cache_dir=tmp_path / "cache", resolve=False
    ), calls


def variant(**kw: Any) -> Variant:
    base = dict(
        query_model="fake/cheap",
        query_prompt="queries_v1",
        synthesis_model="fake/strong",
        synthesis_prompt="synthesis_v1",
    )
    return Variant(**{**base, **kw})


def test_a_question_runs_the_three_decided_searches(layer) -> None:
    lay, calls = layer
    reqs = lay.searches_for(Question("prices", "shop prices", "أسعار"))
    assert [r["name"] for r in reqs] == ["en_open", "ar_sites", "en_sites"]
    assert reqs[0]["args"]["sites"] is None and reqs[0]["args"]["lang"] == "en"
    assert "aqarmap.com.eg" in reqs[1]["args"]["sites"] and reqs[1]["args"]["months"] == 24
    supply = lay.searches_for(Question("supply", "malls", "مولات"))
    assert supply[1]["args"]["months"] is None  # no date filter for supply (serper_v5)


def test_plan_pattern_end_to_end(layer) -> None:
    lay, calls = layer
    llm = FakeLLM(QUESTIONS, SYNTHESIS)
    out = run_pipeline(SITE, variant(), llm, lay)

    assert len(out["questions"]) == 2  # duplicate and invalid group dropped
    assert lay.serper_requests == 6 and len(calls) == 6  # 3 searches per question
    assert [s["id"] for s in out["evidence_pack"]][:2] == ["S1", "S2"]
    assert out["facts"][0]["evidence"]["source"].startswith("https://www.youm7.com/")
    assert out["facts"][1]["evidence"]["source"] == ""  # S99 doesn't exist
    assert out["cost_usd"] == pytest.approx(0.002)
    assert next(t for t in out["trace"] if t["step"] == "search_summary")["duplicates"] == 1


def test_searches_are_cached_and_replayable(layer, tmp_path: Path) -> None:
    lay, calls = layer
    run_pipeline(SITE, variant(stop_after="search"), FakeLLM(QUESTIONS), lay)
    replay = SearchLayer(
        mode="replay", search_fn=fake_search(calls), cache_dir=tmp_path / "cache", resolve=False
    )
    out = run_pipeline(SITE, variant(stop_after="search"), FakeLLM(QUESTIONS), replay)
    assert replay.serper_requests == 0 and replay.cache_hits == 6
    assert out["facts"] == [] and len(out["evidence_pack"]) > 0


def test_loop_pattern_stops_when_the_model_says_done(layer) -> None:
    lay, _ = layer
    one = {"questions": [QUESTIONS["questions"][0]]}
    llm = FakeLLM(one, {"done": True}, SYNTHESIS)
    out = run_pipeline(SITE, variant(pattern="loop"), llm, lay)
    assert len(out["questions"]) == 1
    assert "ALREADY SEARCHED" in llm.calls[1][1] and "1 from citable" not in llm.calls[0][1]
    assert any(t.get("reason") == "model said done" for t in out["trace"])


def test_loop_pattern_respects_the_call_limit(layer) -> None:
    lay, _ = layer
    qs = [{"questions": [{"group": "prices", "en": f"q{i}", "ar": f"س{i}"}]} for i in range(3)]
    out = run_pipeline(
        SITE, variant(pattern="loop", call_limit=2, stop_after="search"), FakeLLM(*qs), lay
    )
    assert len(out["questions"]) == 2
    assert out["trace"][-2]["reason"] == "call limit"


def test_metrics_gates_catch_invented_citations(layer) -> None:
    lay, _ = layer
    out = run_pipeline(SITE, variant(), FakeLLM(QUESTIONS, SYNTHESIS), lay)
    m = compute({"site_id": "site_01", "output": out})
    assert m["gate_citations"] is False and m["gate_evidence"] is False and m["gate_ok"] is False
    assert m["invalid_citations"] == 1
    assert m["questions"] == 2 and m["groups_covered"] == 2 and m["arabic_ok"] is True
    assert m["sources_relevant_citable"] >= 1  # youm7 is citable and names Obour + price
    assert m["number_grounded"] == 0.5  # 45,000 is in its source; 99 has no valid source


def test_number_grounding() -> None:
    by_id = {"S1": {"title": "Prices", "snippet": "متر المحل ٤٥٬٠٠٠ جنيه"}}
    assert number_grounded({"value": "45,000", "valid_source_ids": ["S1"]}, by_id)  # Arabic digits
    assert number_grounded(
        {"value": "45000", "valid_source_ids": ["S1"]}, {"S1": {"title": "45000", "snippet": ""}}
    )
    assert number_grounded({"value": "50,000", "valid_source_ids": ["S1"]}, by_id) is False
    assert number_grounded({"value": "high", "valid_source_ids": ["S1"]}, by_id) is None


def test_frozen_evidence_reuses_the_same_sources(layer, tmp_path: Path) -> None:
    lay, _ = layer
    first = run_pipeline(SITE, variant(stop_after="search"), FakeLLM(QUESTIONS), lay)
    saved = tmp_path / "20261129T100000000000__x__site_01.json"
    saved.write_text(json.dumps({"site_id": "site_01", "output": first}, ensure_ascii=False))
    out = run_pipeline(SITE, variant(evidence_from=str(saved)), FakeLLM(SYNTHESIS), lay)
    assert out["evidence_pack"] == first["evidence_pack"] and lay.serper_requests == 6
    assert out["variant"]["key"].startswith("A[frozen]")
    assert (
        pipeline.evidence_file(first["variant"]["key"][2:].split("]")[0], "site_01", tmp_path)
        == saved
    )


def test_grid_crosses_every_list() -> None:
    vs = variants(
        {
            "pattern": ["plan", "loop"],
            "call_limit": [4, 6],
            "query_model": ["a/x"],
            "stop_after": "search",
        }
    )
    assert len(vs) == 4 and {v.call_limit for v in vs} == {4, 6}
    assert all(v.stop_after == "search" for v in vs)


def test_report_ranks_passing_variants_first() -> None:
    def row(variant: str, ok: bool, total: str) -> dict[str, str]:
        return {
            "variant": variant,
            "site_id": "site_01",
            "output_file": variant,
            "gate_ok": str(ok),
            "groups_covered": "6",
            "sources_relevant_citable": total,
            "cost_usd": "0.01",
        }

    table = build(
        [row("A[x] B[-]", True, "2"), row("A[y] B[-]", True, "5"), row("A[z] B[-]", False, "9")], []
    )
    assert [e["variant"] for e in table] == ["A[y] B[-]", "A[x] B[-]", "A[z] B[-]"]


def test_site_all_skips_the_template() -> None:
    assert "site_template" not in site_ids("all") and "site_01" in site_ids("all")


def test_parse_json_tolerates_fences() -> None:
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Here you go: {"a": 2} hope it helps') == {"a": 2}


# --- pattern "tools": native tool calling -------------------------------------------------

from experiments.shared.llm import ToolTurn  # noqa: E402


def call(args: dict[str, Any] | str, cid: str = "c1") -> dict[str, Any]:
    raw = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
    return {"id": cid, "name": "web_search", "arguments": raw}


class FakeToolLLM:
    """Plays back turns; each turn is a list of tool calls ([] = final answer)."""

    def __init__(self, *turns: list[dict[str, Any]]) -> None:
        self.turns = list(turns)
        self.seen: list[tuple[list[dict[str, Any]], str]] = []

    def __call__(self, model, messages, tools, tool_choice) -> ToolTurn:
        self.seen.append((list(messages), tool_choice))
        calls = self.turns.pop(0) if self.turns else []
        msg = {"role": "assistant", "content": None if calls else "Covered prices and supply."}
        return ToolTurn(msg, calls, reply({}, cost=0.0))


PRICES = {
    "group": "prices",
    "en": "New Obour City shop prices",
    "ar": "أسعار المحلات العبور الجديدة",
}
MALLS = {"group": "supply", "en": "New Obour City malls", "ar": "مولات العبور الجديدة"}


def test_tools_pattern_logs_how_the_model_used_the_tool(layer) -> None:
    lay, _ = layer
    agent = FakeToolLLM(
        [call(PRICES, "a"), call(MALLS, "b")],  # two calls in one turn (parallel)
        [call("{not json", "c")],  # broken arguments
        [call(PRICES, "d")],  # repeats an earlier search
        [],  # done
    )
    out = run_pipeline(
        SITE,
        variant(pattern="tools", query_prompt="agent_v1", stop_after="search"),
        FakeLLM(),
        lay,
        tool_llm=agent,
    )
    m = compute({"site_id": "site_01", "output": out})
    assert m["tool_calls"] == 4 and m["invalid_tool_calls"] == 1
    assert m["questions"] == 3 and m["duplicate_questions"] == 1
    assert (
        m["parallel_turns"] == 1 and m["agent_turns"] == 4 and m["stop_reason"] == "model finished"
    )
    tool_msgs = [x for x in agent.seen[-1][0] if x["role"] == "tool"]
    assert len(tool_msgs) == 4 and "Invalid call" in tool_msgs[2]["content"]
    assert json.loads(tool_msgs[0]["content"])["n_results"] >= 1  # the model sees what it found


def test_tools_pattern_enforces_the_call_limit(layer) -> None:
    lay, _ = layer
    agent = FakeToolLLM([call(PRICES, "a"), call(MALLS, "b"), call({**PRICES, "en": "x"}, "c")], [])
    out = run_pipeline(
        SITE,
        variant(pattern="tools", query_prompt="agent_v1", call_limit=2, stop_after="search"),
        FakeLLM(),
        lay,
        tool_llm=agent,
    )
    m = compute({"site_id": "site_01", "output": out})
    assert m["tool_calls"] == 2 and m["over_limit_calls"] == 1 and m["gate_call_limit"] is True
    assert agent.seen[-1][1] == "none"  # after the limit the model may not call the tool again


def test_tools_pattern_flags_a_model_that_never_searches(layer) -> None:
    lay, _ = layer
    out = run_pipeline(
        SITE,
        variant(pattern="tools", query_prompt="agent_v1", stop_after="search"),
        FakeLLM(),
        lay,
        tool_llm=FakeToolLLM([]),
    )
    assert compute({"site_id": "site_01", "output": out})["stop_reason"] == "never called the tool"


def test_every_metric_has_a_csv_column(layer) -> None:
    from experiments.market_research.metrics import METRIC_COLUMNS

    lay, _ = layer
    out = run_pipeline(
        SITE,
        variant(pattern="tools", query_prompt="agent_v1", stop_after="search"),
        FakeLLM(),
        lay,
        tool_llm=FakeToolLLM([call(PRICES)], []),
    )
    assert set(compute({"site_id": "site_01", "output": out})) == set(METRIC_COLUMNS)


def test_suite_reads_stage_a_from_a_variant_key() -> None:
    from experiments.market_research.run_all import _parse_stage_a

    key = "A[tools|groq/openai/gpt-oss-120b|agent_v1|limit6] B[-]"
    assert _parse_stage_a(key) == ("tools", "groq/openai/gpt-oss-120b", "agent_v1", 6)


# --- round 2 fixes -------------------------------------------------------------------------


def test_a_tool_call_the_provider_rejects_counts_as_invalid(layer) -> None:
    from experiments.shared.llm import ToolCallRejected

    lay, _ = layer
    agent = FakeToolLLM([call(PRICES)], [])
    real = agent.__call__
    state = {"n": 0}

    def flaky(model, messages, tools, choice):
        state["n"] += 1
        if state["n"] == 1:  # Groq: HTTP 400 tool_use_failed on the first turn
            raise ToolCallRejected("groq: HTTP 400: tool_use_failed")
        return real(model, messages, tools, choice)

    out = run_pipeline(
        SITE,
        variant(pattern="tools", query_prompt="agent_v1", stop_after="search"),
        FakeLLM(),
        lay,
        tool_llm=flaky,
    )
    m = compute({"site_id": "site_01", "output": out})
    assert not out["error"] and m["gate_ok"] is True
    assert m["invalid_tool_calls"] == 1 and m["tool_calls"] == 2 and m["questions"] == 1


def test_number_words_count_as_numbers() -> None:
    src = {"S1": {"title": "", "snippet": "عدد السكان المستهدف 2.9 مليون نسمة المساحة 59 ألف فدان"}}
    assert number_grounded(
        {"value": "59,000 feddans, 2.9 million", "valid_source_ids": ["S1"]}, src
    )
    assert number_grounded({"value": "60,000", "valid_source_ids": ["S1"]}, src) is False


def test_stage_a_ranks_coverage_before_sources_per_call() -> None:
    def row(variant: str, groups: str, total: str, per_call: str) -> dict[str, str]:
        return {
            "variant": variant,
            "site_id": "site_01",
            "output_file": variant,
            "gate_ok": "True",
            "groups_covered": groups,
            "sources_relevant_citable": total,
            "relevant_citable_per_question": per_call,
            "cost_usd": "0.01",
        }

    early_stopper = row("A[lite] B[-]", "3", "24", "7.4")
    thorough = row("A[120b] B[-]", "6", "33", "5.8")
    assert [e["variant"] for e in build([early_stopper, thorough], [])] == [
        "A[120b] B[-]",
        "A[lite] B[-]",
    ]


# --- round 3 fixes -------------------------------------------------------------------------


def test_effort_suffix_sets_reasoning_effort_and_keeps_the_price() -> None:
    from experiments.shared.llm import price, split_effort, split_model

    assert split_effort("gemini/gemini-3.8-flash@low") == ("gemini/gemini-3.8-flash", "low")
    assert split_effort("ollama/gpt-oss:20b") == ("ollama/gpt-oss:20b", None)
    assert split_model("gemini/gemini-3.8-flash@low") == ("gemini", "gemini-3.8-flash")
    assert price("gemini/gemini-3.8-flash@low", 1_000_000, 0) == price(
        "gemini/gemini-3.8-flash", 1_000_000, 0
    )


def test_a_dropped_connection_is_retried(monkeypatch) -> None:
    import httpx

    from experiments.shared import llm

    calls = {"n": 0}

    def post(url, json, headers, timeout):
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ReadError("socket closed")
        assert json["reasoning_effort"] == "low"
        body = {"choices": [{"message": {"content": '{"ok": true}'}}], "usage": {}}
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(llm.httpx, "post", post)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    monkeypatch.setenv("GROQ_API_KEY", "test")
    assert llm.chat("groq/openai/gpt-oss-120b@low", "s", "u").text == '{"ok": true}'
    assert calls["n"] == 2


def test_setup_failures_are_left_out_of_the_ranking(tmp_path: Path) -> None:
    def run(name: str, error: str) -> None:
        (tmp_path / name).write_text(json.dumps({"output": {"error": error}}))

    run("ok.json", "")
    run("drop.json", "stage A: groq: ReadError")
    run("model.json", "synthesis: The reply has no JSON object")
    rows = [
        {
            "variant": "A[x] B[-]",
            "site_id": "site_01",
            "output_file": f,
            "gate_ok": str(ok),
            "gate_errors": str(ok),
            "groups_covered": "6",
            "sources_relevant_citable": "30",
        }
        for f, ok in [("ok.json", True), ("drop.json", False)]
    ] + [
        {
            "variant": "A[y] B[-]",
            "site_id": "site_01",
            "output_file": "model.json",
            "gate_ok": "False",
            "gate_errors": "False",
        }
    ]
    table = {e["variant"]: e for e in build(rows, [], runs_dir=tmp_path)}
    assert table["A[x] B[-]"]["runs"] == 1 and table["A[x] B[-]"]["setup_failures"] == 1
    assert table["A[x] B[-]"]["gates_passed"] == 1  # the network drop doesn't fail it
    assert table["A[y] B[-]"]["gates_passed"] == 0  # a real model error still does


def test_frozen_evidence_skips_failed_runs(tmp_path: Path) -> None:
    def run(stamp: str, error: str, pack: list) -> Path:
        path = tmp_path / f"{stamp}__x__site_01.json"
        out = {
            "error": error,
            "evidence_pack": pack,
            "variant": {"key": "A[tools|m|p|limit6] B[-]"},
        }
        path.write_text(json.dumps({"output": out}))
        return path

    good = run("20261129T100000", "", [{"id": "S1"}])
    run("20261130T100000", "stage A: groq: ReadError", [])  # newer, but failed
    assert pipeline.evidence_file("tools|m|p|limit6", "site_01", tmp_path) == good


def test_pinned_step_2_does_not_need_a_step_1_winner(monkeypatch) -> None:
    from experiments.market_research import run_all

    seen: list[Variant] = []
    monkeypatch.setattr(run_all, "_winner", lambda *a: (_ for _ in ()).throw(AssertionError("no")))
    monkeypatch.setattr(run_all, "_run", lambda v, suite, step: seen.append(v))
    suite = json.loads(
        (Path(run_all.HERE) / "suites" / "suite_round3.json").read_text(encoding="utf-8")
    )
    run_all.step_2(suite)
    assert [v.call_limit for v in seen] == [4, 6, 8]
    assert {v.query_model for v in seen} == {"groq/openai/gpt-oss-120b"} and seen[
        0
    ].pattern == "tools"


def test_checklist_fills_its_placeholder_and_old_prompts_run_unchanged(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(pipeline, "PROMPTS_DIR", tmp_path)
    (tmp_path / "new.md").write_text("<!-- notes -->\nAt most {{CALL_LIMIT}}.\n{{CHECKLIST}}")
    (tmp_path / "old.md").write_text("At most {{CALL_LIMIT}}.")
    (tmp_path / "list_v9.md").write_text("<!-- notes -->\n- PR1 price per m2")
    v = Variant("m", "new", "m", "old", call_limit=4, checklist="list_v9")
    assert pipeline.fill_prompt("new", v) == "At most 4.\n- PR1 price per m2"
    # no placeholder: the checklist file isn't even read, so a missing one can't break it
    assert pipeline.fill_prompt("old", Variant("m", "old", "m", "old", checklist="nope")) == (
        "At most 6."
    )


# --- round 4b: thinking budget ---------------------------------------------------------------


def test_reasoning_budget_is_sent_only_when_set(monkeypatch) -> None:
    from experiments.shared import llm

    bodies: list[dict[str, Any]] = []

    def fake_post(model, body):
        bodies.append(body)
        return {"choices": [{"message": {"content": "{}"}}], "usage": {}}, 0.1, "openrouter"

    monkeypatch.setattr(llm, "_post", fake_post)
    llm.chat("openrouter/deepseek/x", "s", "u", reasoning_max_tokens=2000)
    llm.chat("openrouter/deepseek/x", "s", "u")
    assert bodies[0]["reasoning"] == {"max_tokens": 2000} and bodies[0]["max_tokens"] == 8000
    assert "reasoning" not in bodies[1]
    assert variant(reasoning_max_tokens=2000).key().endswith("|synthesis_v1|reason2000]")
    assert variant(max_tokens=16000).key().endswith("|synthesis_v1|max16000]")
    assert "reason" not in variant().key() and "max" not in variant().key()  # keys unchanged


# --- round 4 fixes: strict Arabic check, turn controls, agent_v3, judge spot-check ----------


def test_arabic_query_check_catches_mixed_script_queries() -> None:
    from experiments.market_research.metrics import is_arabic_query

    assert is_arabic_query("أسعار المحلات العبور الجديدة 2026") is True
    assert is_arabic_query("مدينة obour الجديدة") is False  # round 4 Haiku failure case
    assert is_arabic_query("New Obour City shop prices") is False
    assert is_arabic_query("2026") is False
    assert is_arabic_query("") is False


def test_metrics_arabic_ok_fails_on_mixed_arabic_english(layer) -> None:
    lay, _ = layer
    mixed = {
        "group": "prices",
        "en": "New Obour City shop prices",
        "ar": "أسعار محلات مدينة obour الجديدة",
    }
    out = run_pipeline(
        SITE,
        variant(pattern="tools", query_prompt="agent_v3", stop_after="search"),
        FakeLLM(),
        lay,
        tool_llm=FakeToolLLM([call(mixed)], []),
    )
    m = compute({"site_id": "site_01", "output": out})
    assert m["arabic_ok"] is False


def test_parallel_tool_calls_flag_is_sent_only_when_set(monkeypatch) -> None:
    from experiments.shared import llm

    bodies: list[dict[str, Any]] = []

    def fake_post(model, body):
        bodies.append(body)
        return {"choices": [{"message": {"content": "done"}}], "usage": {}}, 0.1, "openrouter"

    monkeypatch.setattr(llm, "_post", fake_post)
    llm.chat_tools("openrouter/anthropic/claude-haiku-5.5", [], [], parallel_tool_calls=False)
    llm.chat_tools("openrouter/anthropic/claude-haiku-5.5", [], [])
    assert bodies[0]["parallel_tool_calls"] is False
    assert "parallel_tool_calls" not in bodies[1]


def test_max_calls_per_turn_enforces_sequential_and_two_wave_without_burning_budget(layer) -> None:
    lay, _ = layer
    q1 = {**PRICES, "en": "q1"}
    q2 = {**MALLS, "en": "q2"}
    q3 = {"group": "area_projects", "en": "q3", "ar": "مشروعات العبور الجديدة"}
    q4 = {"group": "strategy_fit", "en": "q4", "ar": "رؤية مصر 2030 العبور"}

    # 1-per-turn: turn 1 tries 2 calls -> only 1 runs, 2nd is rejected without consuming call_limit
    seq_agent = FakeToolLLM([call(q1, "a"), call(q2, "b")], [call(q2, "c")], [])
    out_seq = run_pipeline(
        SITE,
        variant(
            pattern="tools",
            query_prompt="agent_v3",
            call_limit=2,
            stop_after="search",
            parallel_tool_calls=False,
            max_calls_per_turn=1,
        ),
        FakeLLM(),
        lay,
        tool_llm=seq_agent,
    )
    m_seq = compute({"site_id": "site_01", "output": out_seq})
    assert m_seq["questions"] == 2 and m_seq["tool_calls"] == 2
    assert m_seq["over_limit_calls"] == 1 and m_seq["gate_ok"] is True
    assert out_seq["variant"]["key"].startswith(
        "A[tools|fake/cheap|agent_v3|limit2|noparallel|turn1]"
    )

    # 2-wave (max 2 per turn): turn 1 tries 3 calls -> first 2 run, 3rd rejected; turn 2 runs 2 more
    wave_agent = FakeToolLLM(
        [call(q1, "a"), call(q2, "b"), call(q3, "c")],
        [call(q3, "d"), call(q4, "e")],
        [],
    )
    out_wave = run_pipeline(
        SITE,
        variant(
            pattern="tools",
            query_prompt="agent_v3_waves",
            call_limit=4,
            stop_after="search",
            max_calls_per_turn=2,
        ),
        FakeLLM(),
        lay,
        tool_llm=wave_agent,
    )
    m_wave = compute({"site_id": "site_01", "output": out_wave})
    assert m_wave["questions"] == 4 and m_wave["tool_calls"] == 4
    assert m_wave["over_limit_calls"] == 1 and m_wave["gate_ok"] is True
    assert out_wave["variant"]["key"].startswith("A[tools|fake/cheap|agent_v3_waves|limit4|turn2]")


def test_run_all_parses_turn_controls_and_prompt_turn_modes(monkeypatch) -> None:
    from experiments.market_research import run_all

    key = "A[tools|openrouter/anthropic/claude-haiku-5.5|agent_v3|limit6|noparallel|turn1] B[-]"
    assert run_all._parse_stage_a(key) == (
        "tools",
        "openrouter/anthropic/claude-haiku-5.5",
        "agent_v3",
        6,
    )
    assert run_all._parse_turn_controls(key) == (False, 1)
    assert run_all._parse_turn_controls("A[tools|m|agent_v2|limit6] B[-]") == (None, None)

    seen: list[Variant] = []
    monkeypatch.setattr(run_all, "_run", lambda v, suite, step: seen.append(v))
    suite = json.loads(
        (Path(run_all.HERE) / "suites" / "suite_round5_search.json").read_text(encoding="utf-8")
    )
    run_all.step_1(suite)
    assert len(seen) == 2
    assert (seen[0].query_prompt, seen[0].parallel_tool_calls, seen[0].max_calls_per_turn) == (
        "agent_v3",
        False,
        1,
    )
    assert (seen[1].query_prompt, seen[1].parallel_tool_calls, seen[1].max_calls_per_turn) == (
        "agent_v3_waves",
        None,
        3,
    )


def test_agent_v3_prompts_load_with_checklist_and_limit() -> None:
    for prompt_name in ("agent_v3", "agent_v3_waves"):
        text = pipeline.fill_prompt(prompt_name, variant(query_prompt=prompt_name, call_limit=6))
        assert "{{CALL_LIMIT}}" not in text and "{{CHECKLIST}}" not in text
        assert "MD1" in text and "6" in text


def test_judge_verdicts_and_spot_check_export_score(tmp_path: Path) -> None:
    import csv

    from experiments.market_research.judge import append_verdicts, judge_run_detailed
    from experiments.market_research.spot_check import (
        export_spot_check,
        format_score_report,
        score_spot_check,
    )

    run = {
        "site_id": "site_01",
        "output": {
            "variant": {"key": "A[frozen] B[fake/strong|synthesis_v2]"},
            "evidence_pack": [
                {
                    "id": "S1",
                    "title": "Obour Prices",
                    "date": "Nov 2026",
                    "snippet": "Shop price 145,000 EGP/m2",
                    "url": "https://example.com/1",
                }
            ],
            "facts": [
                {
                    "id": "F1",
                    "group": "prices",
                    "claim": "Shop price is 145,000 EGP/m2",
                    "value": "145,000",
                    "unit": "EGP/m2",
                    "valid_source_ids": ["S1"],
                },
                {
                    "id": "F2",
                    "group": "supply",
                    "claim": "50 malls exist",
                    "value": "50",
                    "unit": "malls",
                    "valid_source_ids": ["S1"],
                },
            ],
        },
    }
    fake_judge = FakeLLM(
        {
            "verdicts": [
                {"id": "F1", "verdict": "supported", "why": "Exact match in snippet"},
                {"id": "F2", "verdict": "unsupported", "why": "Not mentioned in snippet"},
            ]
        }
    )
    summary, verdicts = judge_run_detailed(
        run, "fake/judge", llm=fake_judge, output_file="run1.json"
    )
    assert summary["supported"] == 1 and summary["unsupported"] == 1
    assert len(verdicts) == 2 and verdicts[0]["judge_verdict"] == "supported"

    verdicts_file = tmp_path / "judge_verdicts.jsonl"
    append_verdicts(verdicts, verdicts_file)
    csv_p, md_p, key_p = export_spot_check(
        verdicts_file=verdicts_file, out_dir=tmp_path / "sc", name="test_sc", sample_size=20
    )
    assert csv_p.exists() and md_p.exists() and key_p.exists()
    # Blind CSV must not expose judge verdicts
    assert "judge_verdict" not in csv_p.read_text(encoding="utf-8")

    # Fill expert verdicts: agree on F1 (supported), disagree on F2 (partial vs unsupported)
    key = json.loads(key_p.read_text(encoding="utf-8"))
    with csv_p.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        fid = key[r["sample_id"]]["fact_id"]
        r["expert_verdict"] = "supported" if fid == "F1" else "partial"
        r["expert_notes"] = "checked"
    with csv_p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    res = score_spot_check(csv_p, key_p)
    assert res["reviewed"] == 2
    assert res["exact_matches"] == 1 and res["exact_agreement"] == 0.5
    assert res["binary_matches"] == 2 and res["binary_agreement"] == 1.0
    assert len(res["disagreements"]) == 1
    assert "Confusion Matrix" in format_score_report(res)


def test_strict_arabic_guard_rejects_mixed_query_without_burning_budget_or_serper(layer) -> None:
    from experiments.market_research import run_all

    lay, calls = layer
    mixed = {
        "group": "prices",
        "en": "New Obour City shop prices",
        "ar": "مدينة obour الجديدة أسعار المحلات",
    }
    agent = FakeToolLLM([call(mixed, "bad")], [call(PRICES, "good")], [])
    out = run_pipeline(
        SITE,
        variant(
            pattern="tools",
            query_prompt="agent_v4_waves",
            call_limit=1,
            stop_after="search",
            max_calls_per_turn=3,
            strict_arabic=True,
        ),
        FakeLLM(),
        lay,
        tool_llm=agent,
    )
    m = compute({"site_id": "site_01", "output": out})
    assert m["gate_ok"] is True and m["arabic_ok"] is True
    assert m["questions"] == 1 and m["invalid_tool_calls"] == 1
    assert len(calls) == 3  # Serper ran ONLY for the clean rewrite, never for the mixed query
    assert out["variant"]["key"].startswith(
        "A[tools|fake/cheap|agent_v4_waves|limit1|turn3|strictar]"
    )
    assert run_all._parse_strict_arabic(out["variant"]["key"]) is True
    assert run_all._parse_strict_arabic("A[tools|m|agent_v3|limit6] B[-]") is False

    # Clean prompt must not contain the Latin "obour" negative example (avoids priming)
    v4_text = pipeline.fill_prompt("agent_v4_waves", variant(query_prompt="agent_v4_waves"))
    assert "obour" not in v4_text.lower() and "MD1" in v4_text
