"""Tests for the cleaned Market Scan dataset (`data/market_scan/`) and lookup tool."""

from __future__ import annotations

import csv
import json

import pytest

from app.shared.schemas_generated.evidence_schema import FactType, Kind
from app.shared.tools import ToolRun, market_scan
from app.shared.tools.market_scan import CLEAN_CSV, SUMMARIES_JSON


class TestDatasetIntegrity:
    def test_clean_csv_has_no_pii_and_valid_ranges(self) -> None:
        with CLEAN_CSV.open(encoding="utf-8") as f:
            reader = csv.DictReader(f)
            headers = set(reader.fieldnames or [])
            rows = list(reader)

        assert len(rows) == 684
        # Zero broker / sales-manager PII columns
        assert "MANAGER" not in headers
        assert "Brokers Commission" not in headers
        assert "manager" not in {h.lower() for h in headers}

        coords_present = 0
        projects: dict[tuple[str, str], bool] = {}
        for r in rows:
            assert r["developer"].strip()
            assert r["project"].strip()
            assert r["scan_date"] in ("2026-05", "2026-06")
            bua = float(r["bua_m2"])
            assert bua > 0

            if r["price_per_m2_egp"]:
                pm2 = float(r["price_per_m2_egp"])
                assert 20_000 <= pm2 <= 2_000_000

            if r["average_price_egp"] and r["down_payment_pct"]:
                expected_entry = float(r["average_price_egp"]) * float(r["down_payment_pct"])
                assert float(r["entry_ticket_egp"]) == pytest.approx(expected_entry, rel=1e-3)

            has_coords = bool(r["lat"] and r["lng"])
            projects[(r["developer"], r["project"])] = (
                projects.get((r["developer"], r["project"]), False) or has_coords
            )
            if has_coords:
                coords_present += 1
                lat, lng = float(r["lat"]), float(r["lng"])
                assert 29.8 <= lat <= 31.4
                assert 27.2 <= lng <= 32.0

        assert coords_present >= 660
        assert len(projects) == 91
        assert sum(projects.values()) == 89

    def test_summaries_consistent(self) -> None:
        summaries = json.loads(SUMMARIES_JSON.read_text(encoding="utf-8"))
        assert "New Cairo" in summaries["areas"]
        assert "Ras El Hekma" in summaries["areas"]
        assert summaries["areas"]["Ras El Hekma"]["affluence_tier"] == "ultra_prime_A+"
        assert summaries["premiums"]["north_coast_sea_front_row_1_2_vs_5_6"]["ratio"] > 2.0


class TestMarketScanTool:
    async def test_new_cairo_pin_returns_nearby_projects_and_grounded_fact(self) -> None:
        run = ToolRun()
        res = await run.call(market_scan, lat=30.02, lng=31.52, radius_km=10.0)

        assert res.status == "ok"
        assert res.data["primary_destination"] == "New Cairo"
        assert res.data["seasonality"] == "permanent"
        assert res.data["nearby_project_count"] >= 20
        assert res.data["office_projects_nearby"] >= 10
        assert res.data["median_price_per_m2_egp"] > 90_000
        assert res.data["median_monthly_installment_egp"] > 100_000

        # Projects sorted nearest-first
        distances = [p["distance_km"] for p in res.data["nearby_projects"]]
        assert distances == sorted(distances)

        fact = res.fact(
            "nearby median price per m2",
            res.data["median_price_per_m2_egp"],
            unit="EGP/m2",
        )
        assert fact.evidence.fact_type == FactType.retrieved
        assert fact.evidence.source.kind == Kind.api
        assert "Market Scan" in fact.evidence.source.ref

    async def test_ras_el_hekma_pin_returns_seasonal_coastal_projects(self) -> None:
        res = await market_scan(lat=31.08, lng=28.00, radius_km=15.0)

        assert res.status == "ok"
        assert res.data["primary_destination"] == "Ras El Hekma"
        assert res.data["seasonality"] == "seasonal"
        assert res.data["affluence_tier"] == "ultra_prime_A+"
        names = {p["project"] for p in res.data["nearby_projects"]}
        assert {"La Vista Ras El Hekma", "Caesar", "Ogami", "Solare"} <= names

    async def test_asset_class_filter_office_only(self) -> None:
        res = await market_scan(lat=30.02, lng=31.50, radius_km=8.0, asset_class="office")

        assert res.status == "ok"
        for p in res.data["nearby_projects"]:
            assert p["asset_classes"] == ["office"]

    async def test_uncovered_site_returns_empty_without_guessing(self) -> None:
        # New Obour (site_01) is outside New Cairo/North Coast scan coverage
        res = await market_scan(lat=30.23, lng=31.48, radius_km=5.0)

        assert res.status == "empty"
        assert res.data is None

    async def test_invalid_radius_returns_error(self) -> None:
        res = await market_scan(lat=30.02, lng=31.52, radius_km=0)

        assert res.status == "error"
        assert "positive" in res.error
