"""Offline unit tests for Round 6 X2 upgrades (serper_v6, llm.embed, semantic_metrics,
preprocess, dedup_queries guard, and suite_round6_ablation wiring)."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from app.shared.tools.base import ToolResult
from experiments.market_research import pipeline, run_all, search
from experiments.market_research.metrics import METRIC_COLUMNS, compute
from experiments.market_research.pipeline import Variant, run_pipeline
from experiments.market_research.preprocess import authority_tier, preprocess_evidence_pack
from experiments.market_research.search import GROUPS, Question, SearchLayer
from experiments.market_research.semantic_metrics import (
    checklist_alignment,
    checklist_query_alignment,
    cosine_similarity,
    duplicate_fact_rate,
    openrouter_embedder,
    parse_checklist_items,
    query_redundancy,
    score_run_semantics,
)
from experiments.shared import llm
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


def _fake_embedder(texts: Sequence[str]) -> list[list[float]]:
    """Tiny offline bag-of-words unit-vector embedder for tests only."""
    toks = [Counter(re.findall(r"[a-z0-9\u0600-\u06ff]+", t.lower())) for t in texts]
    vocab = sorted({w for c in toks for w in c})
    out: list[list[float]] = []
    for c in toks:
        v = [float(c.get(w, 0)) for w in vocab]
        norm = math.sqrt(sum(x * x for x in v))
        out.append([x / norm for x in v] if norm else v)
    return out


def _reply(data: dict[str, Any]) -> LLMReply:
    return LLMReply(json.dumps(data, ensure_ascii=False), "fake/m", 100, 50, 0.5, 0.001)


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
        return ToolTurn(msg, calls, _reply({}))


def _call(args: dict[str, Any], cid: str = "c1") -> dict[str, Any]:
    return {"id": cid, "name": "web_search", "arguments": json.dumps(args, ensure_ascii=False)}


def _fake_search(calls: list[dict[str, Any]]):
    async def web_search(
        text: str, lang: str = "en", sites=None, months=None, num: int = 10
    ) -> ToolResult:
        calls.append({"text": text, "lang": lang, "sites": sites})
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


def test_serper_v6_official_sources_and_gopp_classification(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(search, "REDIRECTS_FILE", tmp_path / "redirects.json")
    lay = SearchLayer(
        search_fn=_fake_search([]),
        cache_dir=tmp_path / "c",
        resolve=False,
        strategy_name="serper_v6",
    )
    reqs = lay.searches_for(Question("area_projects", "Obour projects", "مشروعات العبور"))
    for domain in ("mhuc.gov.eg", "newcities.gov.eg", "gopp.gov.eg", "capmas.gov.eg"):
        assert domain in reqs[1]["args"]["sites"]
    assert "colliers.com" in reqs[2]["args"]["sites"]

    domain, info = classify("https://gopp.gov.eg/plan", load_sources(search.WEB_SEARCH_DIR))
    assert domain == "gopp.gov.eg" and info is not None and info.source_type in CITABLE

    v5 = SearchLayer(search_fn=_fake_search([]), cache_dir=tmp_path / "c5", resolve=False)
    assert (
        "gopp.gov.eg"
        not in v5.searches_for(Question("area_projects", "x", "س"))[1]["args"]["sites"]
    )


def test_llm_embed_and_cached_openrouter_embedder(tmp_path: Path, monkeypatch) -> None:
    calls: list[list[str]] = []

    class _FakeKeys:
        openrouter_api_key = SecretStr("test-key")

    def fake_post(url, json, headers, timeout):
        assert url == "https://openrouter.ai/api/v1/embeddings"
        inputs = list(json["input"])
        calls.append(inputs)
        data = [
            {"index": i, "embedding": [float(len(t)), float(i + 1)]} for i, t in enumerate(inputs)
        ]
        return httpx.Response(200, json={"data": data}, request=httpx.Request("POST", url))

    monkeypatch.setattr(llm, "_Keys", _FakeKeys)
    monkeypatch.setattr(llm.httpx, "post", fake_post)

    emb = openrouter_embedder(cache_dir=tmp_path)
    first = emb(["alpha", "beta", "alpha"])  # dedups within batch
    assert calls == [["alpha", "beta"]] and first[0] == first[2]
    assert emb(["beta", "alpha"]) == [first[1], first[0]]
    assert len(calls) == 1  # second call hits disk cache only


def test_semantic_metrics_checklist_redundancy_and_duplicate_facts() -> None:
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == 0.0 and cosine_similarity([], []) == 0.0

    items = parse_checklist_items(
        (pipeline.PROMPTS_DIR / "checklist_v1.md").read_text(encoding="utf-8")
    )
    assert len(items) == 15 and {i["group"] for i in items} == set(GROUPS)

    qs = [
        {"group": "prices", "en": "New Obour shop prices", "ar": "أسعار محلات العبور"},
        {"group": "prices", "en": "New Obour shop prices", "ar": "أسعار محلات العبور"},
        {"group": "strategy_fit", "en": "Egypt Vision 2030", "ar": "رؤية مصر 2030"},
    ]
    assert query_redundancy(qs, _fake_embedder, threshold=0.88)["redundant_pairs"] == 1

    small_items = [
        {"id": "PR1", "group": "prices", "question": "shop price per m2"},
        {"id": "SF1", "group": "strategy_fit", "question": "Egypt Vision 2030"},
    ]
    pack = [
        {"id": "S1", "citable_url": True, "title": "shop price per m2", "snippet": "80,000 EGP"},
        {"id": "S2", "citable_url": False, "title": "Egypt Vision 2030", "snippet": "ignored"},
    ]
    assert checklist_alignment(small_items, pack, _fake_embedder, threshold=0.3)["weak_items"] == [
        "SF1"
    ]
    assert (
        checklist_query_alignment(small_items, qs, _fake_embedder, threshold=0.2)["matched_items"]
        == 2
    )

    facts = [
        {"id": "F1", "claim": "Shops sell at 80,000 EGP/m2", "value": "80,000", "unit": "EGP/m2"},
        {"id": "F2", "claim": "Shops sell at 80,000 EGP/m2", "value": "80,000", "unit": "EGP/m2"},
        {
            "id": "F3",
            "claim": "NUCA announced 3 universities",
            "value": "3",
            "unit": "universities",
        },
    ]
    f_res = duplicate_fact_rate(facts, _fake_embedder, threshold=0.85)
    assert (f_res["duplicate_facts"], f_res["unique_facts"]) == (1, 2)
    sem = score_run_semantics(
        {
            "site_id": "site_01",
            "output": {
                "variant": {"key": "A[x] B[y]"},
                "questions": qs,
                "evidence_pack": pack,
                "facts": facts,
            },
        },
        _fake_embedder,
    )
    assert sem["facts_total"] == 3 and sem["duplicate_facts"] == 1


def test_preprocess_ranking_dedup_budget_and_unseen_site() -> None:
    assert authority_tier({"source_type": "official", "domain": "mhuc.gov.eg"}) == 1
    assert authority_tier({"source_type": "news", "domain": "youm7.com", "citable_type": True}) == 2
    assert (
        authority_tier({"source_type": "unlisted", "domain": "blog.xyz", "citable_type": False})
        == 3
    )

    dup = "وزارة الإسكان تعلن طرح محلات في العبور الجديدة بسعر 85,000 جنيه للمتر"
    pack = [
        {
            "id": "S1",
            "citable_url": False,
            "domain": "youm7.com",
            "source_type": "news",
            "citable_type": True,
            "groups": ["prices"],
            "title": "x",
            "snippet": "x",
            "date": None,
            "retrieved_at": "2026-11-29T10:00:00+00:00",
        },
        {
            "id": "S2",
            "citable_url": True,
            "domain": "youm7.com",
            "source_type": "news",
            "citable_type": True,
            "groups": ["prices"],
            "title": "أسعار العبور",
            "snippet": dup,
            "date": "Nov 15, 2026",
            "retrieved_at": "2026-11-29T10:00:00+00:00",
        },
        {
            "id": "S3",
            "citable_url": True,
            "domain": "mhuc.gov.eg",
            "source_type": "official",
            "citable_type": True,
            "groups": ["prices"],
            "title": "أسعار العبور",
            "snippet": dup,
            "date": "Nov 15, 2026",
            "retrieved_at": "2026-11-29T10:00:00+00:00",
        },
        {
            "id": "S4",
            "citable_url": True,
            "domain": "blog.com",
            "source_type": "unlisted",
            "citable_type": False,
            "groups": ["prices"],
            "title": "Pasta",
            "snippet": "Rome",
            "date": None,
            "retrieved_at": "2026-11-29T10:00:00+00:00",
        },
        {
            "id": "S5",
            "citable_url": True,
            "domain": "newcities.gov.eg",
            "source_type": "official",
            "citable_type": True,
            "groups": ["supply"],
            "title": "مولات العبور",
            "snippet": "4 مولات في العبور الجديدة",
            "date": "Nov 10, 2026",
            "retrieved_at": "2026-11-29T10:00:00+00:00",
        },
    ]
    res = preprocess_evidence_pack(pack, "site_01", embedder=_fake_embedder, dup_threshold=0.85)
    assert [s["id"] for s in res.kept] == ["S3", "S5"]  # official beats news on dedup; junk dropped
    assert (
        res.signal_retention == 1.0
        and res.token_reduction > 0.0
        and "supply" not in res.missing_groups
    )

    # Unseen site never drops sources by city keywords
    unseen = preprocess_evidence_pack(pack, "site_99_unseen", embedder=_fake_embedder)
    assert unseen.dropped_irrelevant_unlisted == 0 and any(s["id"] == "S4" for s in unseen.kept)


def test_pipeline_dedup_queries_preprocess_gate_and_round6_suite(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(search, "REDIRECTS_FILE", tmp_path / "redirects.json")
    calls: list[dict[str, Any]] = []
    lay = SearchLayer(search_fn=_fake_search(calls), cache_dir=tmp_path / "cache", resolve=False)

    q1 = {"group": "prices", "en": "New Obour shop prices", "ar": "أسعار محلات العبور الجديدة"}
    q1_dup = {
        "group": "prices",
        "en": "New Obour shop prices 2026",
        "ar": "أسعار محلات العبور الجديدة",
    }
    q2 = {"group": "supply", "en": "New Obour malls", "ar": "مولات العبور الجديدة"}
    synth = _FakeLLM(
        {
            "facts": [
                {
                    "id": "F1",
                    "group": "prices",
                    "claim": "45,000 EGP/m2",
                    "value": "45,000",
                    "source_ids": ["S1"],
                }
            ],
            "escalations": [],
            "gaps": [],
            "summary": "Prices 45,000 [F1].",
        }
    )
    out = run_pipeline(
        SITE,
        Variant(
            "fake/q",
            "agent_v4_waves",
            "fake/s",
            "synthesis_v2",
            pattern="tools",
            call_limit=2,
            max_calls_per_turn=3,
            strict_arabic=True,
            dedup_queries=True,
            preprocess=True,
            search_strategy="serper_v6",
        ),
        synth,
        lay,
        tool_llm=_FakeToolLLM([_call(q1, "a")], [_call(q1_dup, "b")], [_call(q2, "c")], []),
        embedder=_fake_embedder,
    )
    m = compute({"site_id": "site_01", "output": out})
    assert set(m) == set(METRIC_COLUMNS) and m["gate_ok"] is True
    assert m["questions"] == 2 and m["invalid_tool_calls"] == 1 and len(calls) == 6
    assert "PRE-STAGE-B GATE NOTE" in synth.calls[0][2] and "randomblog" not in synth.calls[0][2]
    assert "|dedupq|serper_v6]" in out["variant"]["key"] and out["variant"]["key"].endswith("|pre]")

    suite = json.loads(
        (Path(run_all.HERE) / "suites" / "suite_round6_ablation.json").read_text(encoding="utf-8")
    )
    seen_s1, seen_s3 = [], []
    monkeypatch.setattr(
        run_all, "_run", lambda v, s, step: (seen_s1 if step == 1 else seen_s3).append(v)
    )
    monkeypatch.setattr(run_all, "_step_rows", lambda s, step: [])
    monkeypatch.setattr(
        run_all, "_winner", lambda s, step: {"variant": "A[tools|m|p|limit6|dedupq|serper_v6] B[-]"}
    )
    run_all.step_1(suite)
    run_all.step_3(suite)
    assert [(v.search_strategy, v.dedup_queries) for v in seen_s1] == [
        ("serper_v5", False),
        ("serper_v6", True),
    ]
    assert [v.preprocess for v in seen_s3] == [False, True, False, True]
