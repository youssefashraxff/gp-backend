"""The search layer of the Market research experiment: one "question" = the decided
Serper v5 design (X2 tool decision), i.e. 3 searches merged into one list of sources.

    1. en_open   the English query, no site filter
    2. ar_sites  the Arabic query, restricted to the Arabic site group of the question's group
    3. en_sites  the English query, restricted to the English site group

The site groups and the date filter per group are read straight from
`experiments/tools/web_search/settings/serper_v5.json`, so this always runs exactly what
the tool comparison decided. The calls go through the shared tool `app.shared.tools.web_search`.

Searches are cached on disk (`search_cache/`), keyed by the exact request. That makes reruns
free and lets two models be compared on the same search results:

    mode "cache"  (default) use the cached result if there is one, else search and save it
    mode "live"   always search, and update the cache
    mode "replay" never search: use only the cache (a missing entry is an error result)
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from app.shared.tools.base import ToolResult, failed
from app.shared.tools.web_search import web_search
from experiments.tools.web_search.merge import normalize_url
from experiments.tools.web_search.resolve import is_google_redirect, load_redirects, resolve_one
from experiments.tools.web_search.score import CITABLE, classify, load_sources

HERE = Path(__file__).resolve().parent
WEB_SEARCH_DIR = HERE.parent / "tools" / "web_search"
STRATEGY_FILE = WEB_SEARCH_DIR / "settings" / "serper_v5.json"
CACHE_DIR = HERE / "search_cache"
REDIRECTS_FILE = HERE / "redirects.json"

GROUPS = [
    "market_division",
    "area_projects",
    "prices",
    "demand_seasonality",
    "supply",
    "strategy_fit",
]

SearchFn = Callable[..., Awaitable[ToolResult]]
Mode = Literal["cache", "live", "replay"]


@dataclass
class Question:
    """One question the query writer asked: the same thing in English and Arabic."""

    group: str
    en: str
    ar: str
    why: str = ""


@dataclass
class SearchLayer:
    """Runs questions, counts calls, caches searches and resolves Google redirect links."""

    mode: Mode = "cache"
    search_fn: SearchFn = web_search
    cache_dir: Path = CACHE_DIR
    resolve: bool = True  # follow google.com/goto links to the real page (one GET each)
    strategy_name: str = "serper_v5"
    strategy: dict[str, Any] = field(default_factory=dict)
    serper_requests: int = 0  # real API calls (cache hits don't count)
    cache_hits: int = 0
    log: list[dict[str, Any]] = field(default_factory=list)
    _sources: dict[str, Any] = field(default_factory=lambda: load_sources(WEB_SEARCH_DIR))
    _redirects: dict[str, str | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.strategy:
            sfile = WEB_SEARCH_DIR / "settings" / f"{self.strategy_name}.json"
            self.strategy = json.loads(sfile.read_text(encoding="utf-8"))
        self._redirects = {**load_redirects(WEB_SEARCH_DIR)}
        if REDIRECTS_FILE.exists():
            self._redirects.update(json.loads(REDIRECTS_FILE.read_text(encoding="utf-8")))

    # --- one search ------------------------------------------------------------------

    def searches_for(self, q: Question) -> list[dict[str, Any]]:
        """The 3 search requests for a question, per serper_v5.json."""
        lists = self.strategy["site_lists"]
        requests = []
        for s in self.strategy["searches"]:
            text = q.ar if s["hl"] == "ar" else q.en
            sites = lists[s["sites_by_group"][q.group]] if "sites_by_group" in s else None
            dated = bool((s.get("tbs_by_group") or {}).get(q.group))
            requests.append(
                {
                    "name": s["name"],
                    "args": {
                        "text": text,
                        "lang": s["hl"],
                        "sites": sites,
                        "months": 24 if dated else None,
                    },
                }
            )
        return requests

    def _cache_path(self, args: dict[str, Any]) -> Path:
        digest = hashlib.sha1(
            json.dumps(args, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        return self.cache_dir / f"{digest[:16]}.json"

    async def _one(self, args: dict[str, Any]) -> ToolResult:
        path = self._cache_path(args)
        if self.mode != "live" and path.exists():
            self.cache_hits += 1
            return ToolResult(**json.loads(path.read_text(encoding="utf-8")))
        if self.mode == "replay":
            return failed("web_search", "cache", args, "replay mode: not in the search cache")
        self.serper_requests += 1
        res = await self.search_fn(**args)
        if res.status != "error":
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            payload = {k: getattr(res, k) for k in ToolResult.__dataclass_fields__}
            path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        return res

    # --- one question ----------------------------------------------------------------

    def _real_url(self, url: str) -> tuple[str, bool]:
        """(page URL, resolved?). Google redirect links are followed once and cached."""
        if not is_google_redirect(url):
            return url, True
        if url not in self._redirects or (self._redirects[url] is None and self.mode != "replay"):
            self._redirects[url] = resolve_one(url) if self.resolve else None
        real = self._redirects.get(url)
        return (real, True) if real else (url, False)

    def save_redirects(self) -> None:
        mine = {k: v for k, v in self._redirects.items() if v is not None}
        REDIRECTS_FILE.write_text(json.dumps(mine, ensure_ascii=False, indent=1), encoding="utf-8")

    async def ask(self, q: Question) -> dict[str, Any]:
        """Run the 3 searches of a question and merge them into one list of sources."""
        requests = self.searches_for(q)
        results = await asyncio.gather(*(self._one(r["args"]) for r in requests))
        merged: dict[str, dict[str, Any]] = {}
        per_search = []
        for req, res in zip(requests, results, strict=True):
            per_search.append(
                {
                    "name": req["name"],
                    "args": req["args"],
                    "status": res.status,
                    "error": res.error,
                    "n_results": len(res.data or []),
                }
            )
            for item in res.data or []:
                url, resolved = self._real_url(item.get("url") or "")
                domain_from = url if resolved else (item.get("displayed_link") or "")
                domain, source = classify(domain_from.split(" ")[0], self._sources)
                key = (
                    normalize_url(url)
                    if resolved
                    else f"{domain}#{(item.get('title') or '').lower()}"
                )
                if key in merged:
                    merged[key]["found_by"].append(req["name"])
                    continue
                merged[key] = {
                    "url": url,
                    "citable_url": resolved,  # an unresolved redirect can't be cited
                    "domain": domain,
                    "source_type": source.source_type if source else "unlisted",
                    "citable_type": bool(source and source.source_type in CITABLE),
                    "title": item.get("title"),
                    "snippet": item.get("snippet"),
                    "date": item.get("date"),
                    "retrieved_at": res.retrieved_at,
                    "found_by": [req["name"]],
                }
        entry = {
            "question": q.__dict__,
            "searches": per_search,
            "results": list(merged.values()),
        }
        self.log.append(entry)
        return entry
