"""Collect housing prices with fixed searches on five property sites. No model here.

Nearby places, schools, universities and restaurants wait for the Competitors output.
Salary is left out on purpose.
"""

import asyncio
import re

import httpx

from app.shared.tools.web_search import page_key, real_url, web_search

MAX_ROWS = 6  # results kept per search, to keep the model's input small

# Site name -> domain, for Google's `site:` filter.
PROPERTY_SITES = {
    "aqarmap": "aqarmap.com.eg",
    "property_finder": "propertyfinder.eg",
    "dubizzle": "dubizzle.com.eg",
    "bayut": "bayut.eg",
    "nawy": "nawy.com",
}


def area_names(site):
    """The place to search for, from the test site file: its optional `area` and `area_ar`
    fields, else the last part of its name ("Manara / M Hub, New Obour City" -> "New Obour
    City"). The Arabic search falls back to the English name."""
    name = re.sub(r"\s*\(.*?\)", "", site["name"]).split(",")[-1].strip()
    area = site.get("area") or name
    return area, site.get("area_ar") or area


def search_plan(site):
    """(label, query, language, domain): one English and one Arabic search per site."""
    area, area_ar = area_names(site)
    plan = []
    for name, domain in PROPERTY_SITES.items():
        plan.append(
            (
                f"{name}_en",
                f"apartments for sale and for rent in {area} price per m2 EGP",
                "en",
                domain,
            )
        )
        plan.append((f"{name}_ar", f"شقق للبيع والإيجار {area_ar} سعر المتر", "ar", domain))
    return plan


async def gather(site):
    plan = search_plan(site)
    results = await asyncio.gather(
        *(web_search(text, lang=lang, sites=[domain]) for _, text, lang, domain in plan)
    )
    facts, log, seen = {}, [], set()
    async with httpx.AsyncClient(
        follow_redirects=False, timeout=15.0, headers={"User-Agent": "Mozilla/5.0"}
    ) as client:
        for n, ((label, _, _, _), res) in enumerate(zip(plan, results, strict=True), 1):
            items = (res.data or [])[:MAX_ROWS] if res.status == "ok" else []
            # `site:` searches return Google redirect links; a fact must cite the real page.
            urls = await asyncio.gather(*(real_url(i["url"] or "", client) for i in items))
            kept = 0
            for item, url in zip(items, urls, strict=True):
                if not url or page_key(url) in seen:
                    continue
                seen.add(page_key(url))
                kept += 1
                facts[f"T{n}-{kept}"] = {
                    "claim": f"{item['title']}: {item['snippet']} ({item['date'] or 'undated'})",
                    "source": url,
                    "retrieved_at": res.retrieved_at,
                }
            log.append(
                {"id": f"T{n}", "label": label, "status": res.status, "n": kept, "error": res.error}
            )
    return facts, log
