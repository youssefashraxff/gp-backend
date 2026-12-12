"""Web search through Serper (Google Search), chosen in X2 over Tavily
(experiments/tools/web_search/reports/2026-11-28_web_search_decision.md).

`sites` restricts the search with Google `site:` operators; the same call with social
domains is the social search (posts are leads, not facts: most are undated).
`search_en_ar` is X2's chosen search (serper_v5): one question searched three ways, English
and Arabic, with Google's redirect links resolved and each page kept once.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from urllib.parse import urlsplit

import httpx

from app.shared.settings import settings
from app.shared.tools.base import ToolError, ToolResult, failed, key, ok_json, request, result

TIMEOUT = 15.0  # spec 5.6
URL = "https://google.serper.dev/search"
SOURCE = "Serper (Google Search API)"
SOCIAL_SITES = ["facebook.com", "instagram.com", "x.com", "tiktok.com"]


class SearchUnavailable(Exception):
    """Search itself is down (no key, a rejected key, or no credits left), not "no results".

    Raised instead of returned as an error result, so the run stops with this message: an
    agent given failed searches would report "nothing found", which looks like a real finding
    (the 2026-12-11 Ivoire East run lost all of Market and Segments' web facts this way)."""


def account_problem(r: httpx.Response) -> str | None:
    """Why Serper refuses every search from this account, or None for any other answer."""
    if r.status_code in (401, 403):
        return f"Serper rejected the API key (HTTP {r.status_code}): check SERPER_API_KEY"
    if r.status_code == 400 and "credit" in r.text.lower():
        return "Serper has no credits left: top up the account or set a new SERPER_API_KEY"
    return None


def build_query(text: str, sites: list[str] | None) -> str:
    if not sites:
        return text
    return f"{text} (" + " OR ".join(f"site:{s}" for s in sites) + ")"


async def web_search(
    text: str,
    lang: str = "en",
    sites: list[str] | None = None,
    months: int | None = None,
    num: int = 10,
) -> ToolResult:
    """Results in Egypt (`gl=eg`), in `lang` ("en" or "ar"); `months` keeps only pages
    dated within that many months."""
    query = {"text": text, "lang": lang, "sites": sites, "months": months, "num": num}
    body: dict = {"q": build_query(text, sites), "gl": "eg", "hl": lang, "num": num}
    if months:
        start = datetime.now(UTC) - timedelta(days=30 * months)
        today = datetime.now(UTC)
        body["tbs"] = (
            f"cdr:1,cd_min:{start.month}/{start.day}/{start.year},"
            f"cd_max:{today.month}/{today.day}/{today.year}"
        )
    if not (settings.serper_api_key and settings.serper_api_key.get_secret_value()):
        raise SearchUnavailable("SERPER_API_KEY is not set")
    try:
        r = await request(
            "serper",
            "POST",
            URL,
            timeout=TIMEOUT,
            json=body,
            headers={"X-API-KEY": key(settings.serper_api_key, "SERPER_API_KEY")},
        )
        if problem := account_problem(r):
            raise SearchUnavailable(problem)
        organic = ok_json(r, "serper").get("organic", [])
    except ToolError as exc:
        return failed("web_search", SOURCE, query, str(exc))
    data = [
        {
            "url": o.get("link"),
            "title": o.get("title"),
            "snippet": o.get("snippet"),
            "date": o.get("date"),
            # With `site:` Google often returns a google.com/goto redirect as the link;
            # displayedLink still names the real site (X2 report, "Google redirect links").
            "displayed_link": o.get("displayedLink"),
        }
        for o in organic
    ]
    return result("web_search", SOURCE, query, data)


def page_key(url: str) -> str:
    """Two URLs are the same page when host (without www.) and path match; scheme, query
    and fragment are ignored (as experiments/tools/web_search/merge.py normalize_url)."""
    parts = urlsplit(url.strip())
    return (parts.hostname or "").lower().removeprefix("www.") + parts.path.rstrip("/")


async def real_url(url: str, client: httpx.AsyncClient) -> str | None:
    """Serper returns `google.com/goto?url=<token>` links for `site:` searches; Google
    answers them with a redirect to the real page (one GET, no API credits). None when it
    can't be followed: a fact must cite a page someone can open."""
    parts = urlsplit(url)
    if (parts.hostname or "").lower().removeprefix("www.") != "google.com" or parts.path != "/goto":
        return url
    try:
        r = await client.get(url)
    except httpx.HTTPError:
        return None
    location = r.headers.get("location") or ""
    return location if r.is_redirect and location.startswith("http") else None


async def search_en_ar(
    en: str,
    ar: str,
    en_sites: list[str],
    ar_sites: list[str],
    months: int | None = None,
) -> tuple[list[dict], list[str]]:
    """Three searches at once: `en` open, `ar` on `ar_sites`, `en` on `en_sites` (`months`
    limits the two site searches). Returns the merged pages (url, title, snippet, date),
    each page once and only with a real URL, and the error texts of failed searches."""
    responses = await asyncio.gather(
        web_search(en),
        web_search(ar, lang="ar", sites=ar_sites, months=months),
        web_search(en, sites=en_sites, months=months),
    )
    errors = [r.error for r in responses if r.error]
    items = [item for r in responses for item in r.data or []]
    async with httpx.AsyncClient(
        follow_redirects=False, timeout=TIMEOUT, headers={"User-Agent": "Mozilla/5.0"}
    ) as client:
        urls = await asyncio.gather(*(real_url(i["url"] or "", client) for i in items))

    pages, seen = [], set()
    for item, url in zip(items, urls, strict=True):
        if not url or page_key(url) in seen:
            continue
        seen.add(page_key(url))
        pages.append(
            {"url": url, "title": item["title"], "snippet": item["snippet"], "date": item["date"]}
        )
    return pages, errors
