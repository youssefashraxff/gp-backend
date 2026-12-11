"""The evidence sheet (spec 6.3): every fact Gap may cite, each with a short id.

The model sees one line per item (`M4: ...`) and cites ids; the code turns the cited ids back
into gp-schemas facts for the output. So an opportunity can only rest on facts the earlier
agents produced, plus counts the code makes from Competitors' places.

Ids: S site, M market, L class lean, A audience, C competitor, W weakness or review theme,
R low-star review, N count of one Google type around the site (and the nearest).
"""

from __future__ import annotations

from collections import defaultdict
from datetime import UTC, datetime
from typing import Any

from app.shared.helpers import haversine_m

# Low-star Google reviews: the complaints that prove a `saturated` opportunity.
LOW_STARS = 2
REVIEWS_PER_PLACE = 2
REVIEW_CHARS = 280
INVENTORY_FN = "gap.evidence.inventory over Competitors' places (Google Places)"


def _fact(label: str, fact_type: str, kind: str, ref: str, at: datetime | str, title=None):
    """A gp-schemas Fact as JSON."""
    when = at if isinstance(at, str) else at.isoformat()
    return {
        "label": label,
        "value": label,
        "evidence": {
            "fact_type": fact_type,
            "source": {"kind": kind, "ref": ref, "title": title},
            "retrieved_at": when,
        },
    }


def _day(value: str | None, now: datetime) -> str:
    """A date or a timestamp as a UTC datetime (Competitors keeps dates only)."""
    if not value:
        return now.isoformat()
    return datetime.fromisoformat(value[:10]).replace(tzinfo=UTC).isoformat()


def _usable(item: dict[str, Any]) -> bool:
    """A Competitors value that is real evidence: not a "not available" placeholder (source
    `expert`, confidence 0) and not the Competitors model's own reasoning ("Analytical:")."""
    value = str(item.get("value") or "")
    return (
        item.get("kind") == "fact"
        and str(item.get("source", "")).startswith("http")
        and not value.startswith("Analytical")
        and bool(value.strip())
    )


def _sourced(item: dict[str, Any], label: str, now: datetime) -> dict[str, Any]:
    method = item.get("method")
    return _fact(
        label,
        "retrieved",
        "url",
        item["source"],
        _day(item.get("retrieved_at"), now),
        title="Google Maps" if method == "google_places" else None,
    )


def build_sheet(state: dict[str, Any], now: datetime) -> dict[str, dict[str, Any]]:
    """id -> {"text": the line the model reads, "fact": the gp-schemas Fact}."""
    sheet: dict[str, dict[str, Any]] = {}
    counts: dict[str, int] = defaultdict(int)

    def add(prefix: str, text: str, fact: dict[str, Any]) -> None:
        counts[prefix] += 1
        sheet[f"{prefix}{counts[prefix]}"] = {"text": text, "fact": fact}

    for key, prefix in (("site_analysis", "S"), ("market", "M")):
        for fact in (state.get(key) or {}).get("facts", []):
            value = fact.get("value")
            # An expert's answer keeps the question as its label and the answer as its value.
            if isinstance(value, str) and value != fact["label"]:
                add(prefix, f"{fact['label']} Answer: {value}", fact)
            else:
                add(prefix, fact["label"], fact)

    segments = state.get("segments") or {}
    lean = segments.get("class_lean")
    if lean and lean.get("class_id"):
        income = lean.get("income_needed_monthly_egp") or {}
        text = (
            f"Housing class lean around the site: class {lean['class_id']} "
            f"({lean.get('category')}), confidence {lean.get('confidence')}"
            + (
                f"; monthly family income needed {income['low']:,.0f} to {income['high']:,.0f} EGP"
                if income
                else ""
            )
        )
        add("L", text, _fact(text, "computable", "function", "segments.classify", now))
    audience = segments.get("audience") or {}
    groups = [
        *audience.get("age_groups", []),
        *audience.get("household_types", []),
        *audience.get("lifestyle_and_spending", []),
    ]
    for group in groups:
        for st in group.get("statements", []):
            text = f"Audience, {group['label']} ({st['kind']}, {st['confidence']}): {st['text']}"
            ref = "segments audience step, based on " + ", ".join(st.get("based_on", []))
            add("A", text, _fact(text, "computable", "function", ref, now))

    site = (state.get("inputs") or {}).get("site") or {}
    for group in (state.get("competitors") or {}).get("by_business_type", []):
        btype = group["business_type"]
        for c in group.get("competitors", []):
            loc = c.get("location") or {}
            where = ""
            if site.get("lat") is not None and loc.get("lat") is not None:
                where = (
                    f", {haversine_m(site['lat'], site['lng'], loc['lat'], loc['lng']):,.0f} m away"
                )
            rating, count = c.get("rating") or {}, c.get("review_count") or {}
            if _usable(rating):
                text = (
                    f"{btype} competitor ({c['kind']}): {c['name']}{where}, "
                    f"rating {rating['value']} from {count.get('value')} reviews"
                )
                add("C", text, _sourced(rating, text, now))
            for item in (c.get("swot") or {}).get("weaknesses", []):
                if _usable(item):
                    text = f"Weakness of {c['name']} ({btype}): {item['value']}"
                    add("W", text, _sourced(item, text, now))
            for theme in c.get("review_themes", []):
                if _usable(theme.get("evidence") or {}):
                    text = (
                        f"Review theme of {c['name']} ({btype}), "
                        f"{theme['theme']}: {theme['summary']}"
                    )
                    add("W", text, _sourced(theme["evidence"], text, now))

    places = (state.get("competitor_places") or {}).get("businesses", [])
    for place in places:
        low = [r for r in place.get("reviews") or [] if (r.get("rating") or 5) <= LOW_STARS]
        for review in low[:REVIEWS_PER_PLACE]:
            body = " ".join(str(review.get("text") or "").split())[:REVIEW_CHARS]
            if not body:
                continue
            kind = place.get("primary_type")
            text = f"{review['rating']}-star review of {place['name']} ({kind}): {body}"
            ref = f"Google Places API (New): Place Details, place_id {place.get('place_id')}"
            add("R", text, _fact(text, "retrieved", "api", ref, _day(review.get("date"), now)))

    for text in inventory_lines(state):
        add("N", text, _fact(text, "computable", "function", INVENTORY_FN, now))
    return sheet


def inventory(state: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Competitors' places by Google type (primary type and the other types), nearest first."""
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for place in (state.get("competitor_places") or {}).get("businesses", []):
        if place.get("business_status") not in (None, "OPERATIONAL"):
            continue
        for t in {place.get("primary_type"), *(place.get("types") or [])} - {None}:
            by_type[t].append(place)
    for t in by_type:
        by_type[t].sort(key=lambda p: p.get("distance_from_site_m") or 0)
    return dict(by_type)


def inventory_lines(state: dict[str, Any]) -> list[str]:
    """The N lines: what was searched, then one line per Google type found."""
    found = (state.get("competitor_places") or {}).get("businesses", [])
    if not found:
        return []
    radius = (state.get("competitor_places") or {}).get("search_radius_m")
    searched = sorted({p["discovered_with_type"] for p in found if p.get("discovered_with_type")})
    lines = [
        f"Competitors searched Google Places within {radius} m of the site for these types: "
        + ", ".join(searched)
        + ". A type not listed was not searched, so its absence is not known."
    ]
    for t, places in sorted(inventory(state).items(), key=lambda kv: -len(kv[1])):
        near = places[0]
        lines.append(
            f"{t}: {len(places)} operating within {radius} m; nearest {near['name']} "
            f"at {near.get('distance_from_site_m')} m (rating {near.get('rating')}, "
            f"{near.get('review_count')} reviews)"
        )
    return lines


def nearest(state: dict[str, Any], types: list[str], now: datetime) -> dict[str, Any] | None:
    """The nearest operating place of any of these Google types, as a computable fact."""
    by_type = inventory(state)
    places = [p for t in types for p in by_type.get(t, [])]
    if not places:
        return None
    near = min(places, key=lambda p: p.get("distance_from_site_m") or 0)
    count = len({p.get("place_id") or p["name"] for p in places})
    radius = (state.get("competitor_places") or {}).get("search_radius_m")
    text = (
        f"Nearest of {', '.join(types)}: {near['name']} at {near.get('distance_from_site_m')} m; "
        f"{count} within {radius} m"
    )
    fact = _fact(text, "computable", "function", INVENTORY_FN, now)
    fact["value"] = {
        "name": near["name"],
        "distance_m": near.get("distance_from_site_m"),
        "count_in_radius": count,
        "radius_m": radius,
    }
    fact["unit"] = "m"
    return fact
