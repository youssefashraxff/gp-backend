"""Collect housing prices, payment plans and unit details with fixed searches on five property
sites. No model here.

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


def area_name(site):
    """The place to search for, from the test site file: its optional `area` field, else the
    last part of its name ("Manara / M Hub, New Obour City" -> "New Obour City")."""
    name = re.sub(r"\s*\(.*?\)", "", site["name"]).split(",")[-1].strip()
    return site.get("area") or name


def search_plan(site):
    """(label, query, domain): three English searches per site. Each steers the snippet
    towards one kind of information, because one query cannot bring them all."""
    area = area_name(site)
    plan = []
    for name, domain in PROPERTY_SITES.items():
        plan.append(
            (
                f"{name}_price",
                f"apartments for sale and for rent in {area} price per m2 EGP",
                domain,
            )
        )
        plan.append(
            (
                f"{name}_plan",
                f"{area} apartment down payment instalments years monthly installment EGP",
                domain,
            )
        )
        plan.append(
            (
                f"{name}_details",
                f"{area} apartment fully finished size m2 compound amenities",
                domain,
            )
        )
    return plan


async def collect(plan, prefix, seen):
    """Run searches (label, query, domain or None) and keep their results as facts with ids
    like T3-2 (prefix T, search 3, result 2). `seen` stops the same page and snippet twice."""
    results = await asyncio.gather(
        *(
            web_search(text, lang="en", sites=[domain] if domain else None)
            for _, text, domain in plan
        )
    )
    facts, log = {}, []
    async with httpx.AsyncClient(
        follow_redirects=False, timeout=15.0, headers={"User-Agent": "Mozilla/5.0"}
    ) as client:
        # Google gives redirect links; a fact must cite the real page. Every link of every
        # search is resolved at once, not one search after the other.
        kept_items = [
            (res.data or [])[:MAX_ROWS] if res.status == "ok" else [] for res in results
        ]
        flat = await asyncio.gather(
            *(real_url(i["url"] or "", client) for items in kept_items for i in items)
        )
        position = 0
        for n, ((label, _, _), res, items) in enumerate(
            zip(plan, results, kept_items, strict=True), 1
        ):
            urls = flat[position : position + len(items)]
            position += len(items)
            kept = 0
            for item, url in zip(items, urls, strict=True):
                # The same page may come back for another query with a different snippet:
                # keep it, since the snippet is what differs.
                key = (page_key(url), item["snippet"]) if url else None
                if not url or key in seen:
                    continue
                seen.add(key)
                kept += 1
                facts[f"{prefix}{n}-{kept}"] = {
                    "claim": f"{item['title']}: {item['snippet']} ({item['date'] or 'undated'})",
                    "source": url,
                    "retrieved_at": res.retrieved_at,
                }
            log.append(
                {
                    "id": f"{prefix}{n}",
                    "label": label,
                    "status": res.status,
                    "n": kept,
                    "error": res.error,
                }
            )
    return facts, log


def compound_plan(names, site):
    """One search per compound or project name found in the first pass."""
    area = area_name(site)
    return [
        (
            f"compound_{name}",
            f"{name} {area} fully finished amenities down payment installment years interest",
            None,
        )
        for name in names
    ]


async def gather(site):
    """Pass 1: three searches on each of the five property sites. Returns facts, log, seen."""
    seen = set()
    facts, log = await collect(search_plan(site), "T", seen)
    return facts, log, seen


async def gather_compounds(names, site, seen):
    """Pass 2: one search for each compound name. Returns facts (ids C1-1...) and a log."""
    return await collect(compound_plan(names, site), "C", seen)
