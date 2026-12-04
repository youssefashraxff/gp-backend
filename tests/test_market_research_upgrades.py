"""Offline unit tests for Round 6 X2 Market Research upgrades:
- serper_v6 (Wezaret El Eskan / NUCA / GOPP / CAPMAS / Colliers) & egypt_sources.csv
- semantic_metrics.py (cosine similarity, query redundancy, checklist alignment, duplicate facts)
- preprocess.py (authority/relevance/freshness ranking, snippet dedup, token cap, pre-Stage-B gate)
- pipeline.py (dedup_queries Wave-2 guard, Stage B preprocessing & gate note)
- run_all.py & suite_round6_ablation.json wiring
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from app.shared.tools.base import ToolResult
from experiments.market_research import pipeline, run_all, search, semantic_metrics
from experiments.market_research.metrics import METRIC_COLUMNS, compute
from experiments.market_research.pipeline import Variant, run_pipeline
from experiments.market_research.preprocess import authority_tier, preprocess_evidence_pack
from experiments.market_research.search import GROUPS, Question, SearchLayer
from experiments.market_research.semantic_metrics import (
    checklist_alignment,
    checklist_query_alignment,
    cosine_similarity,
    duplicate_fact_rate,
    ngram_embedder,
    openrouter_embedder,
    parse_checklist_items,
    query_redundancy,
    score_run_semantics,
)
from experiments.shared.llm import LLMReply, ToolTurn
from experiments.tools.web_search.score import CITABLE, classify, load_sources

SITE = {
    "site_id": "site_01",
    "name": "Manara, New Obour City",
    "lat": 30.3,
    "lng": 31.5,
    "area_type": "new_city",
    "business_types": ["padel courts"],
}


def _reply(data: dict[str, Any], cost: float = 0.001) -> LLMReply:
    return LLMReply(json.dumps(data, ensure_ascii=False), "fake/m", 100, 50, 0.5, cost)


class _FakeLLM:
    def __init__(self, *replies: dict[str, Any]) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[str, str, str]] = []

    def __call__(self, model: str, system: str, user: str) -> LLMReply:
        self.calls.append((model, system, user))
        return _reply(self.replies.pop(0))


class _FakeToolLLM:
    def __init__(self, *turns: list[dict[str, Any]]) -> None:
        self.turns = list(turns)
        self.seen: list[list[dict[str, Any]]] = []

    def __call__(self, model, messages, tools, tool_choice) -> ToolTurn:
        self.seen.append(list(messages))
        calls = self.turns.pop(0) if self.turns else []
        msg = {"role": "assistant", "content": None if calls else "Done."}
        return ToolTurn(msg, calls, _reply({}, cost=0.0))


def _call(args: dict[str, Any], cid: str = "c1") -> dict[str, Any]:
    return {"id": cid, "name": "web_search", "arguments": json.dumps(args, ensure_ascii=False)}


def _fake_search(calls: list[dict[str, Any]]):
    async def web_search(
        text: str, lang: str = "en", sites=None, months=None, num: int = 10
    ) -> ToolResult:
        calls.append({"text": text, "lang": lang, "sites": sites, "months": months})
        data = [
            {
                "url": f"https://www.mhuc.gov.eg/news-{len(calls)}-{lang}",
                "title": "العبور الجديدة مشروعات وزارة الإسكان 2026",
                "snippet": "أعلنت وزارة الإسكان عن مشروعات العبور الجديدة بسعر 45,000 جنيه للمتر",
                "date": "Nov 15, 2026",
                "displayed_link": None,
            },
            {
                "url": f"https://randomblog.example/noise-{len(calls)}-{lang}",
                "title": "Unrelated recipe",
                "snippet": "Best pasta sauce in Rome",
                "date": None,
                "displayed_link": None,
            },
        ]
        return ToolResult(
            "web_search", "fake", {"text": text}, "2026-11-29T10:00:00+00:00", "ok", data
        )

    return web_search


# --- 1. serper_v6 & egypt_sources.csv -------------------------------------------------------


def test_serper_v6_includes_wezaret_el_eskan_and_colliers(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(search, "REDIRECTS_FILE", tmp_path / "redirects.json")
    layer_v6 = SearchLayer(
        search_fn=_fake_search([]),
        cache_dir=tmp_path / "cache",
        resolve=False,
        strategy_name="serper_v6",
    )
    reqs_proj = layer_v6.searches_for(
        Question("area_projects", "New Obour City projects", "مشروعات مدينة العبور الجديدة")
    )
    ar_sites = reqs_proj[1]["args"]["sites"]
    en_sites = reqs_proj[2]["args"]["sites"]
    for gov_domain in ("mhuc.gov.eg", "newcities.gov.eg", "gopp.gov.eg", "capmas.gov.eg"):
        assert gov_domain in ar_sites
    assert "colliers.com" in en_sites

    reqs_prices = layer_v6.searches_for(
        Question("prices", "New Obour shop prices", "أسعار المحلات العبور الجديدة")
    )
    assert "colliers.com" in reqs_prices[2]["args"]["sites"]

    # gopp.gov.eg is registered as official & citable in egypt_sources.csv
    sources = load_sources(search.WEB_SEARCH_DIR)
    domain, info = classify("https://gopp.gov.eg/strategic-plan-2026", sources)
    assert domain == "gopp.gov.eg"
    assert info is not None and info.source_type == "official" and info.source_type in CITABLE

    # Default strategy stays serper_v5 for backward compatibility
    layer_v5 = SearchLayer(
        search_fn=_fake_search([]), cache_dir=tmp_path / "cache_v5", resolve=False
    )
    assert layer_v5.strategy_name == "serper_v5"
    v5_proj = layer_v5.searches_for(Question("area_projects", "x", "س"))
    assert "gopp.gov.eg" not in v5_proj[1]["args"]["sites"]


# --- 2. semantic_metrics.py -----------------------------------------------------------------


def test_cosine_similarity_and_ngram_embedder_bilingual() -> None:
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([], []) == 0.0
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0
    assert cosine_similarity([1.0], [1.0, 2.0]) == 0.0

    vecs = ngram_embedder(
        [
            "New Obour City commercial shop prices per m2 أسعار المحلات العبور الجديدة",
            "New Obour City commercial shop prices per sqm أسعار المحلات مدينة العبور الجديدة",
            "Egypt Vision 2030 national tourism strategy رؤية مصر 2030 السياحة",
        ]
    )
    sim_near = cosine_similarity(vecs[0], vecs[1])
    sim_far = cosine_similarity(vecs[0], vecs[2])
    assert sim_near > 0.75
    assert sim_near > sim_far + 0.4


def test_parse_checklist_v1_extracts_all_15_items() -> None:
    text = (pipeline.PROMPTS_DIR / "checklist_v1.md").read_text(encoding="utf-8")
    items = parse_checklist_items(text)
    assert len(items) == 15
    assert [i["id"] for i in items] == [
        "MD1",
        "MD2",
        "MD3",
        "AP1",
        "AP2",
        "PR1",
        "PR2",
        "DS1",
        "DS2",
        "DS3",
        "DS4",
        "SU1",
        "SU2",
        "SF1",
        "SF2",
    ]
    assert {i["group"] for i in items} == set(GROUPS)


def test_query_redundancy_checklist_alignment_and_duplicate_fact_rate() -> None:
    qs = [
        {"group": "prices", "en": "New Obour City shop prices", "ar": "أسعار محلات العبور الجديدة"},
        {
            "group": "prices",
            "en": "New Obour City shop prices",
            "ar": "أسعار المحلات العبور الجديدة",
        },
        {
            "group": "strategy_fit",
            "en": "Egypt Vision 2030 New Obour",
            "ar": "رؤية مصر 2030 العبور الجديدة",
        },
    ]
    q_res = query_redundancy(qs, threshold=0.80)
    assert q_res["queries"] == 3 and q_res["total_pairs"] == 3
    assert q_res["redundant_pairs"] == 1
    assert q_res["redundancy_rate"] == pytest.approx(1 / 3, abs=0.002)

    items = [
        {"id": "PR1", "group": "prices", "question": "Commercial shop price per m2"},
        {"id": "SF1", "group": "strategy_fit", "question": "Egypt Vision 2030 national tourism"},
    ]
    pack = [
        {
            "id": "S1",
            "citable_url": True,
            "title": "Commercial shop price per m2 in New Obour",
            "snippet": "Retail shop price per m2 starts at 80,000 EGP",
        },
        {
            "id": "S2",
            "citable_url": False,  # unresolved redirect must be ignored
            "title": "Egypt Vision 2030 national tourism",
            "snippet": "Egypt Vision 2030 national tourism strategy",
        },
    ]
    c_res = checklist_alignment(items, pack, threshold=0.25)
    assert c_res["matched_items"] == 1 and c_res["total_items"] == 2
    assert c_res["weak_items"] == ["SF1"]

    cq_res = checklist_query_alignment(items, qs, threshold=0.15)
    assert cq_res["matched_items"] == 2 and cq_res["total_items"] == 2
    by_id = {x["id"]: x["best_query"] for x in cq_res["per_item"]}
    assert by_id["PR1"] in {"Q1[prices]", "Q2[prices]"}
    assert by_id["SF1"] == "Q3[strategy_fit]"

    facts = [
        {
            "id": "F1",
            "claim": "Commercial shops in New Obour sell at 80,000 EGP per m2",
            "value": "80,000",
            "unit": "EGP/m2",
        },
        {
            "id": "F2",
            "claim": "Commercial shops in New Obour sell at 80,000 EGP per m2",
            "value": "80,000",
            "unit": "EGP/m2",
        },
        {
            "id": "F3",
            "claim": "NUCA announced 3 new university campuses in New Obour",
            "value": "3",
            "unit": "universities",
        },
    ]
    f_res = duplicate_fact_rate(facts, threshold=0.85)
    assert f_res["total_facts"] == 3
    assert f_res["duplicate_facts"] == 1
    assert f_res["unique_facts"] == 2
    assert f_res["duplicate_fact_rate"] == pytest.approx(1 / 3, abs=0.002)
    assert duplicate_fact_rate([])["duplicate_fact_rate"] == 0.0

    # End-to-end score_run_semantics wrapper
    run_doc = {
        "site_id": "site_01",
        "output": {
            "variant": {"key": "A[tools|m|p|limit6] B[m2|s]"},
            "questions": [{"question": q} for q in qs],
            "evidence_pack": pack,
            "facts": facts,
        },
    }
    sem = score_run_semantics(run_doc)
    assert sem["facts_total"] == 3 and sem["duplicate_facts"] == 1 and sem["checklist_total"] == 15


def test_openrouter_embedder_caches_vectors_and_dedups_batch(tmp_path: Path, monkeypatch) -> None:
    calls: list[list[str]] = []

    class _FakeKeys:
        openrouter_api_key = SecretStr("test-key")

    def fake_post(url, headers, json, timeout):
        inputs = list(json["input"])
        calls.append(inputs)
        data = [
            {"index": i, "embedding": [float(len(t)), float(i + 1)]}
            for i, t in enumerate(inputs)
        ]
        return httpx.Response(200, json={"data": data}, request=httpx.Request("POST", url))

    monkeypatch.setattr(semantic_metrics, "_Keys", _FakeKeys)
    monkeypatch.setattr(semantic_metrics.httpx, "post", fake_post)

    embed = openrouter_embedder(model="openai/text-embedding-3-small", cache_dir=tmp_path)
    first = embed(["alpha", "beta", "alpha"])  # duplicate inside same batch
    assert len(calls) == 1 and calls[0] == ["alpha", "beta"]
    assert first[0] == first[2] and first[0] != first[1]

    # Second call with same texts hits disk cache only -> 0 new HTTP requests
    second = embed(["beta", "alpha"])
    assert len(calls) == 1
    assert second == [first[1], first[0]]


# --- 3. preprocess.py -----------------------------------------------------------------------


def test_authority_tier_and_preprocess_ranking_dedup_budget_and_unseen_site() -> None:
    assert authority_tier({"source_type": "official", "domain": "mhuc.gov.eg"}) == 1
    assert authority_tier({"source_type": "consultancy_report", "domain": "colliers.com"}) == 1
    assert authority_tier({"source_type": "news", "domain": "youm7.com", "citable_type": True}) == 2
    assert (
        authority_tier({"source_type": "unlisted", "domain": "blog.xyz", "citable_type": False})
        == 3
    )

    dup_snippet = (
        "وزارة الإسكان تعلن طرح محلات تجارية في مدينة العبور الجديدة بسعر 85,000 جنيه للمتر"
    )
    pack = [
        # Unresolved redirect -> dropped
        {
            "id": "S1",
            "url": "https://google.com/goto?x=1",
            "citable_url": False,
            "domain": "youm7.com",
            "source_type": "news",
            "citable_type": True,
            "groups": ["prices"],
            "title": "Redirect",
            "snippet": "Redirect",
            "date": "Nov 2026",
            "retrieved_at": "2026-11-29T10:00:00+00:00",
        },
        # News copy of press release (tier 2)
        {
            "id": "S2",
            "url": "https://youm7.com/obour-shops",
            "citable_url": True,
            "domain": "youm7.com",
            "source_type": "news",
            "citable_type": True,
            "groups": ["prices"],
            "title": "أسعار المحلات العبور الجديدة",
            "snippet": dup_snippet,
            "date": "Nov 15, 2026",
            "retrieved_at": "2026-11-29T10:00:00+00:00",
        },
        # Official Wezaret El Eskan copy of exact same press release (tier 1 -> MUST WIN dedup)
        {
            "id": "S3",
            "url": "https://mhuc.gov.eg/obour-shops",
            "citable_url": True,
            "domain": "mhuc.gov.eg",
            "source_type": "official",
            "citable_type": True,
            "groups": ["prices"],
            "title": "أسعار المحلات العبور الجديدة",
            "snippet": dup_snippet,
            "date": "Nov 15, 2026",
            "retrieved_at": "2026-11-29T10:00:00+00:00",
        },
        # Off-topic unlisted blog -> dropped on known site_01
        {
            "id": "S4",
            "url": "https://randomblog.com/pasta",
            "citable_url": True,
            "domain": "randomblog.com",
            "source_type": "unlisted",
            "citable_type": False,
            "groups": ["prices"],
            "title": "Best Italian pasta",
            "snippet": "Cook tomatoes with basil in Rome",
            "date": None,
            "retrieved_at": "2026-11-29T10:00:00+00:00",
        },
        # Distinct supply source -> kept
        {
            "id": "S5",
            "url": "https://newcities.gov.eg/obour-malls",
            "citable_url": True,
            "domain": "newcities.gov.eg",
            "source_type": "official",
            "citable_type": True,
            "groups": ["supply"],
            "title": "مولات مدينة العبور الجديدة",
            "snippet": "تشغيل 4 مولات تجارية في مدينة العبور الجديدة",
            "date": "Nov 10, 2026",
            "retrieved_at": "2026-11-29T10:00:00+00:00",
        },
    ]

    res = preprocess_evidence_pack(pack, "site_01", dup_threshold=0.85)
    kept_ids = [s["id"] for s in res.kept]
    assert "S3" in kept_ids and "S2" not in kept_ids  # official beat news on cosine dedup
    assert "S5" in kept_ids
    assert "S1" not in kept_ids and "S4" not in kept_ids
    assert res.dropped_irrelevant_unlisted == 1
    assert res.duplicates_removed == 1
    assert res.signal_retention == 1.0
    assert res.token_reduction > 0.0
    assert set(res.missing_groups) == {
        "market_division",
        "area_projects",
        "demand_seasonality",
        "strategy_fit",
    }

    # Unseen site (not in PLACE_KEYS): never drops unlisted sources by keyword mismatch
    res_unseen = preprocess_evidence_pack(pack, "site_99_ras_el_hekma", dup_threshold=0.85)
    assert res_unseen.dropped_irrelevant_unlisted == 0
    assert any(s["id"] == "S4" for s in res_unseen.kept)

    # Budget cap still guarantees 1 source per represented group
    res_tight = preprocess_evidence_pack(pack, "site_01", max_sources=2)
    assert len(res_tight.kept) == 2
    assert {g for s in res_tight.kept for g in s["groups"]} == {"prices", "supply"}


# --- 4. pipeline.py & metrics.py integration ------------------------------------------------


def test_dedup_queries_guard_blocks_paraphrased_repeat_without_burning_limit(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(search, "REDIRECTS_FILE", tmp_path / "redirects.json")
    calls: list[dict[str, Any]] = []
    lay = SearchLayer(search_fn=_fake_search(calls), cache_dir=tmp_path / "cache", resolve=False)

    q1 = {
        "group": "prices",
        "en": "New Obour City commercial shop prices per m2",
        "ar": "أسعار المحلات التجارية العبور الجديدة للمتر",
    }
    q1_dup = {
        "group": "prices",
        "en": "New Obour City commercial shop prices per m2 2026",
        "ar": "أسعار المحلات التجارية العبور الجديدة للمتر",
    }
    q2 = {
        "group": "supply",
        "en": "New Obour City malls and cafes",
        "ar": "مولات وكافيهات العبور الجديدة",
    }
    agent = _FakeToolLLM([_call(q1, "a")], [_call(q1_dup, "b")], [_call(q2, "c")], [])
    v = Variant(
        query_model="fake/q",
        query_prompt="agent_v4_waves",
        synthesis_model="",
        synthesis_prompt="synthesis_v2",
        pattern="tools",
        call_limit=2,
        stop_after="search",
        max_calls_per_turn=3,
        strict_arabic=True,
        dedup_queries=True,
        search_strategy="serper_v6",
    )
    out = run_pipeline(SITE, v, _FakeLLM(), lay, tool_llm=agent)
    m = compute({"site_id": "site_01", "output": out})

    assert m["questions"] == 2 and m["tool_calls"] == 2
    assert m["invalid_tool_calls"] == 1 and m["duplicate_questions"] == 1
    assert len(calls) == 6  # 2 accepted questions x 3 searches (duplicate never hit Serper)
    assert any(t.get("error") == "near-duplicate query" for t in out["trace"])
    tool_msgs = [msg["content"] for msg in agent.seen[-1] if msg["role"] == "tool"]
    assert "Near-duplicate query rejected" in tool_msgs[1]
    assert "Uncovered groups:" in tool_msgs[1]
    assert out["variant"]["key"] == (
        "A[tools|fake/q|agent_v4_waves|limit2|turn3|strictar|dedupq|serper_v6] B[-]"
    )


def test_stage_b_preprocess_injects_gate_note_and_populates_metrics(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(search, "REDIRECTS_FILE", tmp_path / "redirects.json")
    calls: list[dict[str, Any]] = []
    lay = SearchLayer(search_fn=_fake_search(calls), cache_dir=tmp_path / "cache", resolve=False)

    q1 = {
        "group": "prices",
        "en": "New Obour City commercial shop prices",
        "ar": "أسعار المحلات التجارية العبور الجديدة",
    }
    synth_reply = {
        "facts": [
            {
                "id": "F1",
                "group": "prices",
                "claim": "New Obour projects list retail units at 45,000 EGP/m2",
                "value": "45,000",
                "unit": "EGP/m2",
                "source_ids": ["S1"],
            }
        ],
        "escalations": [],
        "gaps": [],
        "summary": "Prices are 45,000 EGP/m2 [F1].",
    }
    synth_llm = _FakeLLM(synth_reply)
    agent = _FakeToolLLM([_call(q1, "a")], [])
    v = Variant(
        query_model="fake/q",
        query_prompt="agent_v4_waves",
        synthesis_model="fake/s",
        synthesis_prompt="synthesis_v2",
        pattern="tools",
        call_limit=2,
        stop_after="synthesis",
        preprocess=True,
    )
    out = run_pipeline(SITE, v, synth_llm, lay, tool_llm=agent)
    m = compute({"site_id": "site_01", "output": out})

    assert set(m) == set(METRIC_COLUMNS)
    assert out["variant"]["key"].endswith("|pre]")
    assert "PRE-STAGE-B GATE NOTE" in synth_llm.calls[0][2]
    assert "supply" in synth_llm.calls[0][2]
    assert "randomblog.example" not in synth_llm.calls[0][2]
    assert m["pre_sources_kept"] >= 1
    assert isinstance(m["pre_signal_retention"], float)
    assert isinstance(m["pre_token_reduction"], float)
    assert m["gate_ok"] is True


# --- 5. run_all.py & suite_round6_ablation.json ---------------------------------------------


def test_run_all_round6_ablation_suite_parsing_and_variant_generation(monkeypatch) -> None:
    key = (
        "A[tools|openrouter/anthropic/claude-haiku-5.5|agent_v4_waves"
        "|limit6|turn3|strictar|dedupq|serper_v6] B[-]"
    )
    assert run_all._parse_strict_arabic(key) is True
    assert run_all._parse_dedup_queries(key) is True
    assert run_all._parse_search_strategy(key) == "serper_v6"
    assert run_all._parse_dedup_queries("A[tools|m|p|limit6] B[-]") is False
    assert run_all._parse_search_strategy("A[tools|m|p|limit6] B[-]") == "serper_v5"

    suite = json.loads(
        (Path(run_all.HERE) / "suites" / "suite_round6_ablation.json").read_text(encoding="utf-8")
    )

    # Step 1 produces baseline serper_v5 vs upgraded serper_v6 + dedup_queries
    seen_s1: list[Variant] = []
    monkeypatch.setattr(run_all, "_run", lambda v, s, step: seen_s1.append(v))
    run_all.step_1(suite)
    assert len(seen_s1) == 2
    assert (seen_s1[0].search_strategy, seen_s1[0].dedup_queries, seen_s1[0].strict_arabic) == (
        "serper_v5",
        False,
        True,
    )
    assert (seen_s1[1].search_strategy, seen_s1[1].dedup_queries, seen_s1[1].strict_arabic) == (
        "serper_v6",
        True,
        True,
    )

    # Step 2 inherits dedup_queries and search_strategy from Step 1 winner
    seen_s2: list[Variant] = []
    monkeypatch.setattr(run_all, "_winner", lambda s, step: {"variant": key})
    monkeypatch.setattr(run_all, "_run", lambda v, s, step: seen_s2.append(v))
    run_all.step_2(suite)
    assert len(seen_s2) == 1
    assert (seen_s2[0].search_strategy, seen_s2[0].dedup_queries, seen_s2[0].strict_arabic) == (
        "serper_v6",
        True,
        True,
    )

    # Step 3 produces 2 models x 2 preprocess options (False, True) = 4 variants
    seen_s3: list[Variant] = []
    monkeypatch.setattr(run_all, "_step_rows", lambda s, step: [])
    monkeypatch.setattr(run_all, "_run", lambda v, s, step: seen_s3.append(v))
    run_all.step_3(suite)
    assert len(seen_s3) == 4
    assert [v.preprocess for v in seen_s3] == [False, True, False, True]
    assert sum("|pre]" in v.key() for v in seen_s3) == 2
