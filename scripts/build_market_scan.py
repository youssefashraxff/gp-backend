"""Rebuild `data/market_scan/market_scan_clean.csv` and `market_scan_summaries.json` from the
four raw brokerage `.xlsx` scans placed in a local, gitignored folder (`data/market_scan/raw/`).

    python scripts/build_market_scan.py --raw-dir data/market_scan/raw
    python scripts/build_market_scan.py --raw-dir data/market_scan/raw --geocode

Uses stdlib only for cleaning/feature engineering; `--geocode` uses `SERPER_API_KEY` from `.env`.
Raw `.xlsx` files contain broker PII (`MANAGER`, `Brokers Commission`) and are never committed.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DIR = ROOT / "data" / "market_scan" / "raw"
DEFAULT_OUT_DIR = ROOT / "data" / "market_scan"

_NS = {
    "main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}

DEV_CANON = {
    "haasan allam properties": "Hassan Allam Properties",
    "hassan allam properties": "Hassan Allam Properties",
    "hassan allam holding": "Hassan Allam Properties",
    "hassan allam": "Hassan Allam Properties",
    "hydepark": "Hyde Park",
    "hyde park": "Hyde Park",
    "la vista": "La Vista Developments",
    "la vista developments": "La Vista Developments",
    "lake view": "Lake View",
    "lakeview": "Lake View",
    "ora": "ORA",
    "royaa": "Roya Developments",
    "roya": "Roya Developments",
    "people & places": "People & Places",
    "sodic": "SODIC",
    "sed": "SED",
    "park st.": "Park St.",
    "pre": "PRE Developments",
    "sabbour": "Al Ahly Sabbour",
    "g developments": "G Developments",
    "emaar": "Emaar Misr",
    "palm hills": "Palm Hills",
    "tatweer misr": "Tatweer Misr",
    "marakez": "Marakez",
    "marasem": "Al Marasem",
    "lmd": "LMD",
    "horizon": "Horizon Egypt",
    "waterway": "The Waterway Developments",
    "madaar": "Madaar",
    "modon": "Modon",
    "mountain view": "Mountain View",
    "travco": "Travco Properties",
    "m2": "M2 Developments",
    "misr italia": "Misr Italia",
    "il cazar": "IL Cazar",
    "nations of sky": "Nations of Sky",
    "sky ad": "Sky AD",
    "vie communities": "VIE Communities",
    "cred": "Cred",
    "al jazi": "Al Jazi",
    "the ark": "The Ark",
}
TIER_A_DEVS = {
    "Emaar Misr",
    "SODIC",
    "ORA",
    "Palm Hills",
    "Hassan Allam Properties",
    "Tatweer Misr",
    "La Vista Developments",
    "Marakez",
    "Hyde Park",
    "Mountain View",
    "The Waterway Developments",
    "Misr Italia",
    "Travco Properties",
    "Modon",
    "LMD",
    "Al Ahly Sabbour",
}
SWAPPED_DEV_PROJ = {
    ("solana east", "ora"): ("ORA", "Solana East"),
    ("zed east clubside residences", "ora"): ("ORA", "Zed East Clubside Residences"),
    ("zed east tower x", "ora"): ("ORA", "Zed East Tower X"),
    ("solare", "misr italia"): ("Misr Italia", "Solare"),
}
PROJ_CANON = {
    "sea shell ras el hekma": "Sea Shell Ras El Hekma",
    "seashell ras el hekma": "Sea Shell Ras El Hekma",
    "ras elhekma": "Modon Ras El Hekma",
    "saada sahel": "Saada Sahel",
    "the med": "The Med",
    "waterway north coast": "Waterway North Coast",
    "bloom fields": "Bloomfields",
    "bloomfields": "Bloomfields",
    "el patio oro": "Patio Oro",
    "patio oro": "Patio Oro",
    "steight": "Stei8ht",
    "eastside stei8ht": "Eastside Stei8ht",
    "solana east": "Solana East",
    "the mornings": "The Mornings",
    "ever west": "Ever West",
    "botique": "LakeView Boutique",
    "sea shore": "Sea Shore",
    "almasyaf": "AlMasyaf",
    "village de le capital": "Village De La Capitale",
    "hydepark new cairo": "Hyde Park New Cairo",
    "hydepark central": "Hyde Park Central",
    "lakeview boutique villas": "LakeView Boutique Villas",
    "waterway villas admin offices": "Waterway Villas Admin Offices",
    "one ninety \"cdd''": "One Ninety (CDD)",
}
EAST_CAIRO_DEST = {
    "Bloomfields": "Mostakbal City",
    "Park Central": "Mostakbal City",
    "Valleys": "Mostakbal City",
    "EastVale": "Mostakbal City",
    "Village De La Capitale": "New Administrative Capital",
}
REGION_BOXES = {
    "East Cairo": (29.85, 30.25, 31.30, 31.85),
    "West Cairo": (29.85, 30.20, 30.80, 31.20),
    "North Coast": (30.75, 31.40, 27.20, 29.20),
}
_UNIT_TYPE_RULES = (
    (r"mansion", "Mansion"),
    (r"cabana", "Cabana"),
    (r"twin|\b(?:tv|tv1|tv2)\b", "Twin House"),
    (r"town|\bth\b|th-", "Townhouse"),
    (r"villa|\b(?:sv|mv|lv|v|v f|s3|s4|r\d-v)\b", "Villa"),
    (r"loft", "Loft"),
    (r"duplex", "Duplex"),
    (r"penthouse|\+ ph", "Penthouse"),
    (r"studio", "Studio"),
    (r"serviced|hotel", "Serviced Apartment"),
    (r"family ho(?:use|me)", "Family House"),
    (r"chalet", "Chalet"),
    (r"apartment", "Apartment"),
)
_VARIANT_RULES = (
    (r"ultra luxury", "ultra_luxury"),
    (r"roof duplex", "roof_duplex"),
    (r"ground duplex", "ground_duplex"),
    (r"penthouse|\+ ph", "penthouse"),
    (r"ground|garden", "ground_garden"),
    (r"one stor(?:ey|y)", "one_storey"),
    (r"corner|th-c", "corner"),
    (r"middle|midlle|th-m", "middle"),
    (r"duplex", "duplex"),
)
_FINISHING_RULES = (
    (r"armani|montage|branded", "branded_luxury", True),
    (r"core", "core_and_shell", False),
    (r"flexi", "flexi", False),
    (r"furnish", "fully_finished_furnished", False),
    (r"ac|kitchen|appliance", "fully_finished_acs", False),
    (r"fully", "fully_finished", False),
    (r"semi", "semi_finished", False),
)
_RECORD_DEFAULTS: dict[str, Any] = {
    "sub_phase": None,
    "sales_status": "active",
    "location_km": None,
    "community": None,
    "sea_row": None,
    "sea_row_label": None,
    "beachfront_m": None,
    "unit_type": "Residential Unit",
    "bedrooms": None,
    "unit_variant": "standard",
    "building_type": None,
    "bua_m2": None,
    "outdoor_min_m2": None,
    "outdoor_max_m2": None,
    "average_price_egp": None,
    "price_per_m2_egp": None,
    "finishing": "unknown",
    "is_branded": False,
    "delivery_years_min": None,
    "delivery_years_max": None,
    "down_payment_pct": None,
    "contract_payment_pct": None,
    "installment_years": None,
    "maintenance_pct": None,
    "maintenance_fee_per_m2_egp": None,
    "maintenance_note": None,
    "ytd_sales_egp": None,
}


def read_xlsx(path: Path) -> dict[str, list[list[str]]]:
    """Minimal stdlib `.xlsx` reader returning `{sheet_name: [[cell_str, ...], ...]}`."""
    with zipfile.ZipFile(path) as zf:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            shared = [
                "".join(t.text or "" for t in si.iter(f"{{{_NS['main']}}}t"))
                for si in root.findall("main:si", _NS)
            ]
        wb = ET.fromstring(zf.read("xl/workbook.xml"))
        rels = {
            r.attrib["Id"]: r.attrib["Target"]
            for r in ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        }
        sheets: dict[str, list[list[str]]] = {}
        for sheet in wb.findall(".//main:sheet", _NS):
            target = rels[sheet.attrib[f"{{{_NS['r']}}}id"]].lstrip("/")
            ws = ET.fromstring(zf.read(target if target.startswith("xl/") else f"xl/{target}"))
            rows: list[list[str]] = []
            for row_el in ws.findall(".//main:sheetData/main:row", _NS):
                vals: dict[int, str] = {}
                for c in row_el.findall("main:c", _NS):
                    idx = 0
                    for ch in "".join(x for x in c.attrib.get("r", "A1") if x.isalpha()):
                        idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
                    t, v_el = c.attrib.get("t", ""), c.find("main:v", _NS)
                    if t == "s" and v_el is not None and v_el.text is not None:
                        vals[idx - 1] = shared[int(v_el.text)]
                    elif t == "inlineStr":
                        vals[idx - 1] = "".join(x.text or "" for x in c.iter(f"{{{_NS['main']}}}t"))
                    else:
                        vals[idx - 1] = v_el.text if (v_el is not None and v_el.text) else ""
                if vals:
                    rows.append([vals.get(i, "") for i in range(max(vals) + 1)])
            sheets[sheet.attrib["name"]] = rows
        return sheets


def _clean(val: str) -> str:
    return " ".join(val.replace("\xa0", " ").strip().split())


def _get(row: list[str], idx: int) -> str:
    return row[idx] if idx < len(row) else ""


def _num(val: str) -> float | None:
    s = _clean(val)
    if not s or s.lower() in ("n/a", "na", "nan", "-", "none", "direct only"):
        return None
    m = re.search(r"-?\d+(?:\.\d+)?(?:e[+-]?\d+)?", s.replace(",", ""), flags=re.I)
    return float(m.group(0)) if m else None


def _price(val: str) -> tuple[float | None, list[str]]:
    s = _clean(val)
    if re.fullmatch(r"\d{2},\d{2},\d{3}", s):
        fixed = float(s.replace(",", "")) * 10
        return fixed, [f"malformed_price_fixed:{s}->{int(fixed)}"]
    return _num(s), []


def _range_m2(val: str) -> tuple[float | None, float | None]:
    txt = re.sub(r"(?i)(m2|m²|penthouse|garden|sqm)", "", _clean(val))
    nums = [float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*(?:\.\d+)?", txt)]
    return (min(nums), max(nums)) if nums else (None, None)


def _delivery(val: str) -> tuple[float | None, float | None]:
    s = _clean(val).lower()
    if not s:
        return None, None
    if any(k in s for k in ("rtd", "rtm", "ready")):
        return 0.0, 0.0
    if "month" in s and (m := re.search(r"\d+(?:\.\d+)?", s)):
        yrs = round(float(m.group(0)) / 12.0, 2)
        return yrs, yrs
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", s)]
    return (min(nums), max(nums)) if nums else (None, None)


def _dp(val: str) -> tuple[float | None, list[str]]:
    s = _clean(val).lower()
    if not s:
        return None, []
    if "cash" in s:
        return 1.0, []
    if "or" in s and (nums := [float(x) for x in re.findall(r"\d+(?:\.\d+)?", s)]):
        hi = max(nums)
        return (hi / 100.0 if ("%" in s or hi > 1) else hi), [f"dp_range_parsed:{s}"]
    n = _num(s)
    return ((n / 100.0 if ("%" in s or n > 1.0) else n), []) if n is not None else (None, [])


def _maint(val: str) -> tuple[float | None, float | None, str | None]:
    s = _clean(val)
    if not s or s.lower() in ("n/a", "na"):
        return None, None, None
    low = s.lower()
    if "$" in low or "usd" in low:
        return None, None, s
    if any(k in low for k in ("egp", "meter", "sqm", "/m2")):
        return None, _num(s), s
    n = _num(s)
    return ((n / 100.0 if n > 1.0 else n), None, None) if n is not None else (None, None, s)


def _finishing(val: str, proj: str = "") -> tuple[str, bool]:
    s = _clean(val).lower()
    branded = bool(
        re.search(r"branded|armani|montage|hotel apartment|serviced", f"{s} {proj.lower()}")
    )
    if not s:
        return "unknown", branded
    for pat, label, force_b in _FINISHING_RULES:
        if re.search(pat, s):
            return label, branded or force_b
    return s, branded


def _sea_row(row_text: str, type_text: str = "") -> tuple[int | None, str | None]:
    m = re.search(r"\b([1-6])(?:st|nd|rd|th|s)?\s*row\b", f"{row_text} {type_text}".lower())
    if not m:
        return None, None
    n = int(m.group(1))
    return n, f"{ {1: '1st', 2: '2nd', 3: '3rd'}.get(n, f'{n}th') } Row"


def _unit_info(raw_bed: str, raw_type: str, asset_class: str) -> tuple[int | None, str, str]:
    if asset_class == "office":
        return None, "Office", "standard"
    bl, tl = _clean(raw_bed).lower(), _clean(raw_type).lower()
    comb = f"{bl} {tl}".strip()
    m_bed = re.search(r"\b([0-5])\b", bl) or re.search(r"\b([1-5])\s*(?:br|bed)", comb)
    bed = 0 if "studio" in comb else (int(m_bed.group(1)) if m_bed else None)
    default_ut = (
        "Apartment" if asset_class == "multi_family" else (_clean(raw_type) or "Residential Unit")
    )
    utype = next((lbl for pat, lbl in _UNIT_TYPE_RULES if re.search(pat, comb)), default_ut)
    var = next((lbl for pat, lbl in _VARIANT_RULES if re.search(pat, comb)), "standard")
    return bed, utype, var


def _canon_dev_proj(
    raw_dev: str, raw_proj: str, prev: str = ""
) -> tuple[str, str, str | None, str, list[str]]:
    flags: list[str] = []
    d, p = _clean(raw_dev), _clean(raw_proj)
    if not p and prev:
        p, flags = prev, ["project_forward_filled"]
    if (d.lower(), p.lower()) in SWAPPED_DEV_PROJ:
        d, p = SWAPPED_DEV_PROJ[(d.lower(), p.lower())]
        flags.append("swapped_dev_proj_fixed")
    status = "on_hold" if "(on hold)" in p.lower() else "active"
    p = _clean(re.sub(r"\(on hold\)", "", p, flags=re.I))
    dev, pl, sub = DEV_CANON.get(d.lower(), d), p.lower(), None
    if dev == "Modon" and pl in ("ras el hekma", "ras elhekma"):
        proj = "Modon Ras El Hekma"
    elif dev == "Mountain View" and pl == "ras el hekma":
        proj = "Mountain View Ras El Hekma"
    elif dev == "ORA" and pl.startswith("silversands "):
        proj, sub = "Silversands", _clean(p[len("Silversands ") :])
    elif dev == "Tatweer Misr" and pl.startswith("fouka bay "):
        proj, sub = "Fouka Bay", _clean(p[len("Fouka Bay ") :])
    elif dev == "Hyde Park" and pl in ("park central", "hyde park"):
        proj = "Hyde Park Central" if pl == "park central" else "Hyde Park New Cairo"
    elif "one" in pl and "ninety" in pl:
        proj = "One Ninety (CDD)"
    else:
        proj = PROJ_CANON.get(pl, p)
    return dev, proj, sub, status, flags


def _nc_dest(dest: str, km: float | None, proj: str) -> str:
    if proj in ("Silversands", "Soul"):
        return "Sidi Heneish" if proj == "Silversands" else "Dabaa"
    if d := _clean(dest):
        return d
    if km is None:
        return "North Coast"
    if km >= 242:
        return "Sidi Heneish"
    if km >= 180:
        return "Ras El Hekma"
    return "Dabaa" if km >= 160 else "Sidi Abdel Rahman / Alamein"


def _make_record(base: dict[str, Any], flags: list[str]) -> dict[str, Any]:
    r = {**_RECORD_DEFAULTS, **base}
    bua, avg_p, pm2 = r["bua_m2"], r["average_price_egp"], r["price_per_m2_egp"]
    dp, cp, inst = r["down_payment_pct"], r["contract_payment_pct"], r["installment_years"]
    if avg_p is not None and bua and bua > 0:
        pm2 = round(avg_p / bua, 2)
    elif avg_p is None and pm2 is not None and bua:
        avg_p = round(pm2 * bua, 2)
        flags.append("starting_price_computed_from_pm2")
    y, m = (int(x) for x in r["scan_date"].split("-"))
    d_min = r["delivery_years_min"]
    r.update(
        {
            "seasonality": "seasonal" if r["region"] == "North Coast" else "permanent",
            "developer_tier": "A" if r["developer"] in TIER_A_DEVS else "B",
            "average_price_egp": avg_p,
            "price_per_m2_egp": round(pm2, 2) if pm2 is not None else None,
            "delivery_year": round(y + (m - 1) / 12.0 + d_min, 1) if d_min is not None else None,
            "entry_ticket_egp": round(avg_p * dp, 2) if (avg_p and dp is not None) else None,
            "monthly_installment_egp": (
                round(avg_p * max(0.0, 1.0 - dp - (cp or 0.0)) / (inst * 12.0), 2)
                if (avg_p and dp is not None and inst and inst > 0)
                else None
            ),
            "data_quality_flags": ";".join(flags),
        }
    )
    return r


def _discover_workbooks(raw_dir: Path) -> dict[str, dict[str, list[list[str]]]]:
    found: dict[str, dict[str, list[list[str]]]] = {}
    for p in sorted(raw_dir.glob("*.xlsx")):
        sheets = read_xlsx(p)
        names = set(sheets)
        if "Sea view " in names:
            found["nc_older"] = sheets
        elif "Sea Community" in names:
            found["nc_june"] = sheets
        elif "Multiple Family" in names:
            found["may_res"] = sheets
        elif "Sheet1" in names:
            found["may_admin"] = sheets
    missing = {"may_admin", "may_res", "nc_june", "nc_older"} - set(found)
    if missing:
        raise FileNotFoundError(f"Missing expected .xlsx workbooks in {raw_dir}: {sorted(missing)}")
    return found


def parse_all(raw_dir: Path) -> list[dict[str, Any]]:
    """Parse, clean, anonymize, and deduplicate all four brokerage spreadsheets."""
    wb = _discover_workbooks(raw_dir)
    rows: list[dict[str, Any]] = []

    # 1. Admin Offices (May 2026 — Sheet1 only; Sheet2 is a 2-row scratch duplicate)
    for r in wb["may_admin"]["Sheet1"][1:]:
        if not any(c.strip() for c in r):
            continue
        dest = _clean(_get(r, 0))
        dev, proj, sub, st, fl = _canon_dev_proj(_get(r, 1), _get(r, 2))
        fin, br = _finishing(_get(r, 4), proj)
        dp, dp_f = _dp(_get(r, 6))
        cp, _ = _dp(_get(r, 7))
        mp, mf, mn = _maint(_get(r, 8))
        dmin, dmax = _delivery(_get(r, 10))
        ym = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([BMK])?", _clean(_get(r, 11)).upper())
        ytd = (
            float(ym.group(1)) * {"B": 1e9, "M": 1e6, "K": 1e3}.get(ym.group(2) or "", 1.0)
            if ym
            else None
        )
        rows.append(
            _make_record(
                {
                    "scan_date": "2026-05",
                    "source_file": "Admin Offices Market Scan (2026-05)",
                    "region": "West Cairo" if dest == "West Cairo" else "East Cairo",
                    "destination": dest,
                    "asset_class": "office",
                    "developer": dev,
                    "project": proj,
                    "sub_phase": sub,
                    "sales_status": st,
                    "unit_type": "Office",
                    "bua_m2": _num(_get(r, 3)),
                    "price_per_m2_egp": _num(_get(r, 5)),
                    "finishing": fin,
                    "is_branded": br,
                    "delivery_years_min": dmin,
                    "delivery_years_max": dmax,
                    "down_payment_pct": dp,
                    "contract_payment_pct": cp,
                    "installment_years": _num(_get(r, 9)),
                    "maintenance_pct": mp,
                    "maintenance_fee_per_m2_egp": mf,
                    "maintenance_note": mn,
                    "ytd_sales_egp": ytd,
                },
                [*fl, *dp_f],
            )
        )

    # 2. East Cairo Residential (May 2026 — Multi Family + Single Family)
    for r in wb["may_res"]["Multiple Family"][1:]:
        if not (_get(r, 0).strip() or _get(r, 1).strip()):
            continue
        dev, proj, sub, st, fl = _canon_dev_proj(_get(r, 0), _get(r, 1))
        bt = _clean(_get(r, 2))
        bed, ut, uv = _unit_info(_get(r, 3), bt, "multi_family")
        omin, omax = _range_m2(_get(r, 5))
        avg_p, pf = _price(_get(r, 6))
        fin, br = _finishing(_get(r, 7), f"{proj} {bt}")
        dmin, dmax = _delivery(_get(r, 8))
        dp, dp_f = _dp(_get(r, 9))
        cp, _ = _dp(_get(r, 10))
        mp, mf, mn = _maint(_get(r, 12))
        rows.append(
            _make_record(
                {
                    "scan_date": "2026-05",
                    "source_file": "East Cairo Residential Market Scan (2026-05)",
                    "region": "East Cairo",
                    "destination": EAST_CAIRO_DEST.get(proj, "New Cairo"),
                    "asset_class": "multi_family",
                    "developer": dev,
                    "project": proj,
                    "sub_phase": sub,
                    "sales_status": st,
                    "unit_type": ut,
                    "bedrooms": bed,
                    "unit_variant": uv,
                    "building_type": bt or None,
                    "bua_m2": _num(_get(r, 4)),
                    "outdoor_min_m2": omin,
                    "outdoor_max_m2": omax,
                    "average_price_egp": avg_p,
                    "price_per_m2_egp": _num(_get(r, 13)),
                    "finishing": fin,
                    "is_branded": br,
                    "delivery_years_min": dmin,
                    "delivery_years_max": dmax,
                    "down_payment_pct": dp,
                    "contract_payment_pct": cp,
                    "installment_years": _num(_get(r, 11)),
                    "maintenance_pct": mp,
                    "maintenance_fee_per_m2_egp": mf,
                    "maintenance_note": mn,
                },
                [*fl, *pf, *dp_f],
            )
        )

    for r in wb["may_res"]["Single Family"][1:]:
        if not (_get(r, 0).strip() or _get(r, 1).strip()):
            continue
        dev, proj, sub, st, fl = _canon_dev_proj(_get(r, 0), _get(r, 1))
        bed, ut, uv = _unit_info("", _get(r, 2), "single_family")
        avg_p, pf = _price(_get(r, 4))  # col 4 mislabeled 'Price/Sqm' holds total price
        dp, dp_f = _dp(_get(r, 5))
        cp, _ = _dp(_get(r, 6))
        fin, br = _finishing(_get(r, 8), proj)
        dmin, dmax = _delivery(_get(r, 9))
        rows.append(
            _make_record(
                {
                    "scan_date": "2026-05",
                    "source_file": "East Cairo Residential Market Scan (2026-05)",
                    "region": "East Cairo",
                    "destination": EAST_CAIRO_DEST.get(proj, "New Cairo"),
                    "asset_class": "single_family",
                    "developer": dev,
                    "project": proj,
                    "sub_phase": sub,
                    "sales_status": st,
                    "unit_type": ut,
                    "bedrooms": bed,
                    "unit_variant": uv,
                    "bua_m2": _num(_get(r, 3)),
                    "average_price_egp": avg_p,
                    "finishing": fin,
                    "is_branded": br,
                    "delivery_years_min": dmin,
                    "delivery_years_max": dmax,
                    "down_payment_pct": dp,
                    "contract_payment_pct": cp,
                    "installment_years": _num(_get(r, 7)),
                },
                [*fl, "mislabeled_total_price_col_fixed", *pf, *dp_f],
            )
        )

    # 3. North Coast June Final (2026-06 — authoritative for every project it covers)
    june_keys: set[tuple[str, str]] = set()
    for sname, cls in (
        ("Multi Family", "multi_family"),
        ("Sea Community", "sea_front"),
        ("Single Family", "single_family"),
    ):
        for r in wb["nc_june"][sname][3:]:
            if not (_get(r, 0).strip() or _get(r, 1).strip()):
                continue
            dev, proj, sub, st, fl = _canon_dev_proj(_get(r, 0), _get(r, 1))
            june_keys.add((dev.lower(), proj.lower()))
            km = _num(_get(r, 2))
            if sname == "Multi Family":
                bed, ut, uv = _unit_info(_get(r, 3), f"{proj} {sub or ''}", cls)
                bua, avg_p, pf, fin_s, del_s, dp_s, in_s, m_s, dest_s = (
                    _num(_get(r, 4)),
                    *_price(_get(r, 5)),
                    _get(r, 6),
                    _get(r, 7),
                    _get(r, 8),
                    _get(r, 9),
                    _get(r, 10),
                    _get(r, 12),
                )
                comm = srow = slbl = None
            else:
                comm = _clean(_get(r, 3)) or None
                tc, rc = (4, 5) if sname == "Sea Community" else (5, 4)
                srow, slbl = _sea_row(_get(r, rc), _get(r, tc))
                bed, ut, uv = _unit_info("", _get(r, tc), cls)
                bua, avg_p, pf, fin_s, del_s, dp_s, in_s, m_s = (
                    _num(_get(r, 6)),
                    *_price(_get(r, 7)),
                    _get(r, 8),
                    _get(r, 9),
                    _get(r, 10),
                    _get(r, 11),
                    _get(r, 12),
                )
                dest_s = _get(r, 14 if sname == "Sea Community" else 13)
            fin, br = _finishing(fin_s, f"{proj} {sub or ''}")
            dmin, dmax = _delivery(del_s)
            dp, dp_f = _dp(dp_s)
            mp, mf, mn = _maint(m_s)
            rows.append(
                _make_record(
                    {
                        "scan_date": "2026-06",
                        "source_file": "North Coast Market Scan (2026-06)",
                        "region": "North Coast",
                        "destination": _nc_dest(dest_s, km, proj),
                        "asset_class": cls,
                        "developer": dev,
                        "project": proj,
                        "sub_phase": sub,
                        "sales_status": st,
                        "location_km": km,
                        "community": comm,
                        "sea_row": srow,
                        "sea_row_label": slbl,
                        "unit_type": ut,
                        "bedrooms": bed,
                        "unit_variant": uv,
                        "bua_m2": bua,
                        "average_price_egp": avg_p,
                        "finishing": fin,
                        "is_branded": br,
                        "delivery_years_min": dmin,
                        "delivery_years_max": dmax,
                        "down_payment_pct": dp,
                        "installment_years": _num(in_s),
                        "maintenance_pct": mp,
                        "maintenance_fee_per_m2_egp": mf,
                        "maintenance_note": mn,
                    },
                    [*fl, *pf, *dp_f],
                )
            )

    # 4. North Coast May Scan (2026-05 — keep ONLY projects absent from June Final)
    for sname, cls in (
        ("Multi Family ", "multi_family"),
        ("Single Family ", "single_family"),
        ("Sea view ", "sea_front"),
    ):
        prev = ""
        for r in wb["nc_older"][sname][2:]:
            if not (_get(r, 0).strip() or _get(r, 1).strip()):
                continue
            dev, proj, sub, st, fl = _canon_dev_proj(_get(r, 0), _get(r, 1), prev)
            prev = proj
            if (dev.lower(), proj.lower()) in june_keys:
                continue
            km, (omin, omax) = _num(_get(r, 2)), _range_m2(_get(r, 6))
            avg_p, pf = _price(_get(r, 7))
            fin, br = _finishing(_get(r, 8), f"{proj} {sub or ''}")
            dmin, dmax = _delivery(_get(r, 9))
            dp, dp_f = _dp(_get(r, 10))
            cp, _ = _dp(_get(r, 11))
            mp, mf, mn = _maint(_get(r, 13))
            if sname == "Multi Family ":
                bt = _clean(_get(r, 3))
                bed, ut, uv = _unit_info(_get(r, 4), f"{proj} {sub or ''} {bt}", cls)
                bm = srow = slbl = comm = None
                use_cls = cls
            else:
                bt = None
                bm_m = re.search(r"(\d+(?:\.\d+)?)\s*(km|m)?", _clean(_get(r, 3)).lower())
                bm = (
                    float(bm_m.group(1)) * (1000.0 if bm_m.group(2) == "km" else 1.0)
                    if bm_m
                    else None
                )
                raw_t = _get(r, 4)
                srow, slbl = _sea_row("", raw_t)
                bed, ut, uv = _unit_info("", raw_t, cls)
                comm = "Sea Front" if (sname == "Sea view " and srow is not None) else None
                use_cls = (
                    "single_family"
                    if (sname == "Sea view " and srow is None and "sea" not in raw_t.lower())
                    else cls
                )
            rows.append(
                _make_record(
                    {
                        "scan_date": "2026-05",
                        "source_file": "North Coast Market Scan (2026-05)",
                        "region": "North Coast",
                        "destination": _nc_dest("", km, proj),
                        "asset_class": use_cls,
                        "developer": dev,
                        "project": proj,
                        "sub_phase": sub,
                        "sales_status": st,
                        "location_km": km,
                        "community": comm,
                        "sea_row": srow,
                        "sea_row_label": slbl,
                        "beachfront_m": bm,
                        "unit_type": ut,
                        "bedrooms": bed,
                        "unit_variant": uv,
                        "building_type": bt or None,
                        "bua_m2": _num(_get(r, 5)),
                        "outdoor_min_m2": omin,
                        "outdoor_max_m2": omax,
                        "average_price_egp": avg_p,
                        "finishing": fin,
                        "is_branded": br,
                        "delivery_years_min": dmin,
                        "delivery_years_max": dmax,
                        "down_payment_pct": dp,
                        "contract_payment_pct": cp,
                        "installment_years": _num(_get(r, 12)),
                        "maintenance_pct": mp,
                        "maintenance_fee_per_m2_egp": mf,
                        "maintenance_note": mn,
                    },
                    [*fl, *pf, *dp_f],
                )
            )

    dedup: dict[tuple[Any, ...], dict[str, Any]] = {}
    key_cols = (
        "scan_date",
        "developer",
        "project",
        "sub_phase",
        "asset_class",
        "bedrooms",
        "sea_row",
        "bua_m2",
        "outdoor_min_m2",
        "average_price_egp",
        "finishing",
        "delivery_years_min",
        "installment_years",
    )
    for row in rows:
        if row["price_per_m2_egp"] is not None and row["price_per_m2_egp"] > 2_000_000:
            continue
        key = tuple(row[k] for k in key_cols)
        if key not in dedup or (
            dedup[key]["unit_variant"] == "standard" and row["unit_variant"] != "standard"
        ):
            dedup[key] = row
    clean = list(dedup.values())
    for i, row in enumerate(clean, start=1):
        row["record_id"] = f"MS-{i:04d}"
    return clean


def _quantile(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    pos = (len(s) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return round(s[lo] + (s[hi] - s[lo]) * (pos - lo), 2)


def _affluence_tier(pm2: float | None, monthly: float | None) -> str:
    if pm2 is None:
        return "unknown"
    if pm2 >= 200_000 or (monthly is not None and monthly >= 250_000):
        return "ultra_prime_A+"
    if pm2 >= 130_000 or (monthly is not None and monthly >= 130_000):
        return "prime_A"
    return "upper_mid_B+" if pm2 >= 80_000 else "mid_market_B"


def build_summaries(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute per-area benchmarks (single source of truth for `affluence_tier`) and premiums."""
    by_dest: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_dest[r["destination"]].append(r)

    areas: dict[str, Any] = {}
    for dest, grp in sorted(by_dest.items()):
        by_cls: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in grp:
            by_cls[r["asset_class"]].append(r)
        cls_stats = {}
        for cname, sub in sorted(by_cls.items()):
            pm2s = [r["price_per_m2_egp"] for r in sub if r["price_per_m2_egp"] is not None]
            ps = [r["average_price_egp"] for r in sub if r["average_price_egp"] is not None]
            es = [r["entry_ticket_egp"] for r in sub if r["entry_ticket_egp"] is not None]
            ms = [
                r["monthly_installment_egp"]
                for r in sub
                if r["monthly_installment_egp"] is not None
            ]
            cls_stats[cname] = {
                "rows": len(sub),
                "projects": len({r["project"] for r in sub}),
                "median_price_per_m2_egp": round(median(pm2s), 0) if pm2s else None,
                "p25_price_per_m2_egp": _quantile(pm2s, 0.25),
                "p75_price_per_m2_egp": _quantile(pm2s, 0.75),
                "min_price_per_m2_egp": round(min(pm2s), 0) if pm2s else None,
                "max_price_per_m2_egp": round(max(pm2s), 0) if pm2s else None,
                "median_price_egp": round(median(ps), 0) if ps else None,
                "median_entry_ticket_egp": round(median(es), 0) if es else None,
                "median_monthly_installment_egp": round(median(ms), 0) if ms else None,
            }
        all_pm2 = [r["price_per_m2_egp"] for r in grp if r["price_per_m2_egp"] is not None]
        all_m = [
            r["monthly_installment_egp"] for r in grp if r["monthly_installment_egp"] is not None
        ]
        res = [r for r in grp if r["asset_class"] != "office"]
        mix: Counter[str] = Counter()
        for r in res:
            if r["unit_type"] in ("Villa", "Twin House", "Townhouse", "Mansion"):
                mix["villas_and_townhouses"] += 1
            elif r["bedrooms"] in (0, 1):
                mix["studio_and_1br"] += 1
            elif r["bedrooms"] == 2:
                mix["2br"] += 1
            elif r["bedrooms"] is not None and r["bedrooms"] >= 3:
                mix["3br_plus"] += 1
            else:
                mix["other_residential"] += 1
        dcurve = Counter(
            int(round(r["delivery_year"])) for r in grp if r["delivery_year"] is not None
        )
        areas[dest] = {
            "region": grp[0]["region"],
            "seasonality": grp[0]["seasonality"],
            "scan_dates": sorted({r["scan_date"] for r in grp}),
            "total_rows": len(grp),
            "project_count": len({r["project"] for r in grp}),
            "developer_count": len({r["developer"] for r in grp}),
            "tier_a_share": round(sum(r["developer_tier"] == "A" for r in grp) / len(grp), 3),
            "affluence_tier": _affluence_tier(
                median(all_pm2) if all_pm2 else None, median(all_m) if all_m else None
            ),
            "median_price_per_m2_egp": round(median(all_pm2), 0) if all_pm2 else None,
            "median_monthly_installment_egp": round(median(all_m), 0) if all_m else None,
            "unit_mix_shares": {k: round(v / len(res), 3) for k, v in sorted(mix.items())}
            if res
            else {},
            "delivery_year_counts": {str(k): v for k, v in sorted(dcurve.items())},
            "by_asset_class": cls_stats,
            "developers": sorted({r["developer"] for r in grp}),
            "projects": sorted({r["project"] for r in grp}),
        }

    def _paired(variant: str) -> dict[str, Any]:
        by_p: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for r in rows:
            if (
                r["region"] == "East Cairo"
                and r["asset_class"] == "multi_family"
                and r["price_per_m2_egp"]
            ):
                by_p[r["project"]][r["unit_variant"]].append(r["price_per_m2_egp"])
        pairs = {
            p: round((median(v[variant]) / median(v["standard"]) - 1) * 100, 1)
            for p, v in sorted(by_p.items())
            if v.get("standard") and v.get(variant)
        }
        return {
            "median_within_project_premium_pct": round(median(pairs.values()), 1)
            if pairs
            else None,
            "projects_compared": len(pairs),
            "by_project_pct": pairs,
        }

    def _pm2s(cond: Any) -> list[float]:
        return [r["price_per_m2_egp"] for r in rows if cond(r) and r["price_per_m2_egp"]]

    r12 = _pm2s(lambda r: r["asset_class"] == "sea_front" and r["sea_row"] in (1, 2))
    r56 = _pm2s(lambda r: r["asset_class"] == "sea_front" and r["sea_row"] in (5, 6))
    ec_cs = _pm2s(
        lambda r: (
            r["region"] == "East Cairo"
            and r["asset_class"] == "multi_family"
            and r["finishing"] == "core_and_shell"
        )
    )
    ec_ff = _pm2s(
        lambda r: (
            r["region"] == "East Cairo"
            and r["asset_class"] == "multi_family"
            and r["finishing"] in ("fully_finished", "fully_finished_acs")
        )
    )
    return {
        "areas": areas,
        "premiums": {
            "north_coast_sea_front_row_1_2_vs_5_6": {
                "row_1_2_median_egp_m2": round(median(r12), 0) if r12 else None,
                "row_5_6_median_egp_m2": round(median(r56), 0) if r56 else None,
                "ratio": round(median(r12) / median(r56), 2) if (r12 and r56) else None,
                "n_row_1_2": len(r12),
                "n_row_5_6": len(r56),
            },
            "east_cairo_ground_garden_vs_standard_paired": _paired("ground_garden"),
            "east_cairo_penthouse_vs_standard_paired": _paired("penthouse"),
            "east_cairo_fully_finished_vs_core_shell": {
                "fully_finished_median_egp_m2": round(median(ec_ff), 0) if ec_ff else None,
                "core_shell_median_egp_m2": round(median(ec_cs), 0) if ec_cs else None,
                "premium_pct": round((median(ec_ff) / median(ec_cs) - 1) * 100, 1)
                if (ec_ff and ec_cs)
                else None,
            },
        },
    }


def _attach_coordinates(rows: list[dict[str, Any]], out_csv: Path, do_geocode: bool) -> None:
    """Reuse existing verified `(lat, lng, geocode_precision)` or refresh via Serper `/places`."""
    pins: dict[tuple[str, str], tuple[str, str, str]] = {}
    if out_csv.exists():
        with out_csv.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("lat") and r.get("lng"):
                    pins[(r["developer"], r["project"])] = (
                        r["lat"],
                        r["lng"],
                        r.get("geocode_precision") or "exact_project",
                    )
    if do_geocode:
        import httpx

        from app.shared.settings import settings

        if not settings.serper_api_key:
            raise SystemExit("SERPER_API_KEY is missing in .env")
        headers = {"X-API-KEY": settings.serper_api_key.get_secret_value()}
        seen = {(r["developer"], r["project"]): (r["region"], r["destination"]) for r in rows}
        for (dev, proj), (reg, dest) in seen.items():
            if (dev, proj) in pins:
                continue
            lat_lo, lat_hi, lng_lo, lng_hi = REGION_BOXES.get(reg, (29.5, 31.5, 27.0, 32.0))
            resp = httpx.post(
                "https://google.serper.dev/places",
                headers=headers,
                json={"q": f"{proj} {dev} {dest} Egypt", "gl": "eg"},
                timeout=20.0,
            )
            for p in resp.json().get("places") or []:
                lat, lng = p.get("latitude"), p.get("longitude")
                if lat and lng and lat_lo <= lat <= lat_hi and lng_lo <= lng <= lng_hi:
                    pins[(dev, proj)] = (f"{lat:.6f}", f"{lng:.6f}", "exact_project")
                    break
    for row in rows:
        row["lat"], row["lng"], row["geocode_precision"] = pins.get(
            (row["developer"], row["project"]), ("", "", "unmatched")
        )


def main() -> None:
    p = argparse.ArgumentParser(description="Rebuild data/market_scan/ from raw brokerage .xlsx")
    p.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR))
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p.add_argument("--geocode", action="store_true", help="Look up missing pins via Serper /places")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "market_scan_clean.csv"
    rows = parse_all(Path(args.raw_dir))
    _attach_coordinates(rows, csv_path, args.geocode)
    summaries = build_summaries(rows)

    fields = ["record_id"] + [k for k in rows[0] if k != "record_id"]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    (out_dir / "market_scan_summaries.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    n_proj = len({(r["developer"], r["project"]) for r in rows})
    print(f"Wrote {len(rows)} rows across {n_proj} projects -> {out_dir}")


if __name__ == "__main__":
    main()
