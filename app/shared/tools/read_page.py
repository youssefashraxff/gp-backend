"""Read one web page and keep only the paragraphs about what the caller is looking for.

Free and local: one GET (httpx) and text extraction with trafilatura, no API key. Pages that
need JavaScript or a login (often Facebook) come back empty; the caller then keeps the search
snippet. Returning a few matching paragraphs instead of the whole page keeps the model's
input small.
"""

from __future__ import annotations

import re

import trafilatura

from app.shared.tools.base import ToolError, ToolResult, failed, request, result

TIMEOUT = 15.0
SOURCE = "Web page (httpx + trafilatura)"
MAX_CHARS = 2500  # what the model gets back per page
MIN_TEXT = 200  # less than this after extraction: login wall, JavaScript page or empty
HEADERS = {"User-Agent": "Mozilla/5.0", "Accept-Language": "en,ar;q=0.8"}
WORD = re.compile(r"\w{3,}")


def relevant_paragraphs(text: str, focus: str, max_chars: int = MAX_CHARS) -> str:
    """The paragraphs sharing the most words with `focus`, in page order, up to max_chars.
    Paragraphs with numbers get a small bonus: prices, counts and dates are what we read for."""
    words = set(WORD.findall(focus.lower()))
    paragraphs = [p.strip() for p in text.split("\n") if len(p.strip()) > 40]
    scored = []
    for i, p in enumerate(paragraphs):
        score = len(words & set(WORD.findall(p.lower()))) + (0.5 if re.search(r"\d", p) else 0)
        if score:
            scored.append((score, i))
    picked: list[int] = []
    used = 0
    for _, i in sorted(scored, key=lambda s: (-s[0], s[1])):
        if used + len(paragraphs[i]) > max_chars:
            continue
        picked.append(i)
        used += len(paragraphs[i])
    return "\n\n".join(paragraphs[i] for i in sorted(picked))


async def read_page(url: str, focus: str) -> ToolResult:
    query = {"url": url, "focus": focus}
    try:
        r = await request(
            "pages", "GET", url, timeout=TIMEOUT, headers=HEADERS, follow_redirects=True
        )
    except ToolError as exc:
        return failed("read_page", SOURCE, query, str(exc))
    if r.status_code >= 400:
        return failed("read_page", SOURCE, query, f"HTTP {r.status_code}")
    text = trafilatura.extract(r.text, include_comments=True, favor_recall=True) or ""
    if len(text) < MIN_TEXT:
        return failed(
            "read_page", SOURCE, query, "No readable text (login wall or JavaScript page)."
        )
    excerpt = relevant_paragraphs(text, focus)
    if not excerpt:
        return result("read_page", SOURCE, query, None)
    return result("read_page", SOURCE, query, excerpt)
