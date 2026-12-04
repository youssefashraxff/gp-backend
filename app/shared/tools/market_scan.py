"""Local reference lookup over the cleaned Egypt Real Estate Market Scan (May–June 2026).

Returns nearby residential/office developments and area-level socioeconomic proxies
(`median_price_per_m2_egp`, `median_monthly_installment_egp`, `affluence_tier`,
`unit_mix_shares`, `delivery_year_counts`) for a site pin.

Runs completely offline against `data/market_scan/` (zero network calls). When a site falls
outside the dataset's geographic coverage (e.g. New Obour or Ain Sokhna), returns a
`ToolResult` with `status="empty"` so the agent can escalate or rely on web search (spec 5.6).
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import median
from typing import Any

from app.shared.tools.base import ToolResult, failed, result

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "market_scan"
CLEAN_CSV = DATA_DIR / "market_scan_clean.csv"
SUMMARIES_JSON = DATA_DIR / "market_scan_summaries.json"
SOURCE_NAME = "Egypt Real Estate Market Scan (May–June 2026)"


def _haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    radius = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(a))


def _to_float(val: str | None) -> float | None:
    if not val:
        return None
    try:
        return float(val)
    except ValueError:
        return None


def _to_int(val: str | None) -> int | None:
    num = _to_float(val)
    return int(round(num)) if num is not None else None


def _affluence_tier(median_pm2: float | None, median_monthly: float | None) -> str:
    if median_pm2 is None:
        return "unknown"
    if median_pm2 >= 200_000 or (median_monthly is not None and median_monthly >= 250_000):
        return "ultra_prime_A+"
    if median_pm2 >= 130_000 or (median_monthly is not None and median_monthly >= 130_000):
        return "prime_A"
    if median_pm2 >= 80_000:
        return "upper_mid_B+"
    return "mid_market_B"


@lru_cache(maxsize=1)
def _load_data() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    with CLEAN_CSV.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    summaries = json.loads(SUMMARIES_JSON.read_text(encoding="utf-8"))
    return rows, summaries


def _summarize_nearby(
    nearby_rows: list[dict[str, Any]],
    projects: list[dict[str, Any]],
    summaries: dict[str, Any],
) -> dict[str, Any]:
    pm2s = [v for r in nearby_rows if (v := _to_float(r.get("price_per_m2_egp"))) is not None]
    monthlies = [
        v for r in nearby_rows if (v := _to_float(r.get("monthly_installment_egp"))) is not None
    ]
    entries = [v for r in nearby_rows if (v := _to_float(r.get("entry_ticket_egp"))) is not None]

    res_rows = [r for r in nearby_rows if r.get("asset_class") != "office"]
    mix: Counter[str] = Counter()
    for r in res_rows:
        utype = r.get("unit_type", "")
        bed = _to_int(r.get("bedrooms"))
        if utype in ("Villa", "Twin House", "Townhouse", "Mansion"):
            mix["villas_and_townhouses"] += 1
        elif bed in (0, 1):
            mix["studio_and_1br"] += 1
        elif bed == 2:
            mix["2br"] += 1
        elif bed is not None and bed >= 3:
            mix["3br_plus"] += 1
        else:
            mix["other_residential"] += 1

    unit_mix_shares = (
        {k: round(v / len(res_rows), 3) for k, v in sorted(mix.items())} if res_rows else {}
    )

    delivery_curve = Counter(
        int(round(y)) for r in nearby_rows if (y := _to_float(r.get("delivery_year"))) is not None
    )
    destinations = Counter(r["destination"] for r in nearby_rows if r.get("destination"))
    primary_dest = destinations.most_common(1)[0][0] if destinations else None
    area_summary = summaries.get("areas", {}).get(primary_dest) if primary_dest else None

    med_pm2 = round(median(pm2s), 0) if pm2s else None
    med_monthly = round(median(monthlies), 0) if monthlies else None

    return {
        "scan_dates": sorted({r["scan_date"] for r in nearby_rows if r.get("scan_date")}),
        "primary_destination": primary_dest,
        "seasonality": nearby_rows[0].get("seasonality") if nearby_rows else None,
        "nearby_project_count": len(projects),
        "nearby_unit_rows": len(nearby_rows),
        "office_projects_nearby": sum(1 for p in projects if "office" in p["asset_classes"]),
        "affluence_tier": _affluence_tier(med_pm2, med_monthly),
        "median_price_per_m2_egp": med_pm2,
        "median_entry_ticket_egp": round(median(entries), 0) if entries else None,
        "median_monthly_installment_egp": med_monthly,
        "unit_mix_shares": unit_mix_shares,
        "delivery_year_counts": {str(k): v for k, v in sorted(delivery_curve.items())},
        "nearby_projects": projects,
        "destination_summary": area_summary,
        "market_premiums": summaries.get("premiums", {}),
    }


async def market_scan(
    lat: float,
    lng: float,
    radius_km: float = 10.0,
    *,
    asset_class: str | None = None,
) -> ToolResult:
    """Look up nearby projects and socioeconomic/delivery benchmarks within `radius_km`.

    Optional `asset_class` filters rows to one of: `"office"`, `"multi_family"`,
    `"single_family"`, `"sea_front"`.
    """
    query: dict[str, Any] = {"lat": lat, "lng": lng, "radius_km": radius_km}
    if asset_class is not None:
        query["asset_class"] = asset_class

    if radius_km <= 0:
        return failed("market_scan", SOURCE_NAME, query, "radius_km must be positive")

    try:
        rows, summaries = _load_data()
    except OSError as exc:
        return failed("market_scan", SOURCE_NAME, query, f"dataset unavailable: {exc}")

    by_project: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    project_dist: dict[tuple[str, str, str], float] = {}
    nearby_rows: list[dict[str, Any]] = []

    for r in rows:
        if asset_class is not None and r.get("asset_class") != asset_class:
            continue
        p_lat = _to_float(r.get("lat"))
        p_lng = _to_float(r.get("lng"))
        if p_lat is None or p_lng is None:
            continue
        dist = _haversine_km(lat, lng, p_lat, p_lng)
        if dist <= radius_km:
            key = (r["destination"], r["developer"], r["project"])
            by_project[key].append(r)
            project_dist[key] = dist
            nearby_rows.append(r)

    if not nearby_rows:
        return result("market_scan", SOURCE_NAME, query, None)

    projects: list[dict[str, Any]] = []
    for key, p_rows in sorted(by_project.items(), key=lambda kv: project_dist[kv[0]]):
        dest, dev, proj = key
        pm2s = [v for r in p_rows if (v := _to_float(r.get("price_per_m2_egp"))) is not None]
        prices = [v for r in p_rows if (v := _to_float(r.get("average_price_egp"))) is not None]
        entries = [v for r in p_rows if (v := _to_float(r.get("entry_ticket_egp"))) is not None]
        monthlies = [
            v for r in p_rows if (v := _to_float(r.get("monthly_installment_egp"))) is not None
        ]
        deliv_years = [v for r in p_rows if (v := _to_float(r.get("delivery_year"))) is not None]
        projects.append(
            {
                "project": proj,
                "developer": dev,
                "developer_tier": p_rows[0].get("developer_tier"),
                "destination": dest,
                "asset_classes": sorted({r["asset_class"] for r in p_rows}),
                "distance_km": round(project_dist[key], 2),
                "lat": _to_float(p_rows[0].get("lat")),
                "lng": _to_float(p_rows[0].get("lng")),
                "geocode_precision": p_rows[0].get("geocode_precision"),
                "scan_date": max(r["scan_date"] for r in p_rows),
                "unit_rows": len(p_rows),
                "median_price_per_m2_egp": round(median(pm2s), 0) if pm2s else None,
                "median_price_egp": round(median(prices), 0) if prices else None,
                "median_entry_ticket_egp": round(median(entries), 0) if entries else None,
                "median_monthly_installment_egp": (
                    round(median(monthlies), 0) if monthlies else None
                ),
                "delivery_year_min": min(deliv_years) if deliv_years else None,
                "delivery_year_max": max(deliv_years) if deliv_years else None,
                "is_branded": any(r.get("is_branded") == "True" for r in p_rows),
            }
        )

    payload = _summarize_nearby(nearby_rows, projects, summaries)
    return result("market_scan", SOURCE_NAME, query, payload)
