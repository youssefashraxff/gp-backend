# Egypt Real Estate Market Scan Dataset (May–June 2026)

Cleaned, deduplicated, anonymized, and geocoded reference dataset built from four real-estate
brokerage market scans covering **East Cairo (New Cairo, Mostakbal City, New Administrative
Capital)**, **West Cairo**, and the **North Coast (Sidi Abdel Rahman / Alamein, Dabaa,
Ras El Hekma, Sidi Heneish)**.

## Purpose in the GP

Used as a **dated local reference tool** (`app.shared.tools.market_scan`) and as **independent
real-world ground truth** (beyond Ali Ashraf) for evaluation:

- **Segments (`B4`):** `price_per_m2_egp`, `entry_ticket_egp`, `monthly_installment_egp`,
  `affluence_tier`, and `unit_mix_shares` provide grounded buyer-income and household-type proxies
  that web search rarely finds in Egypt.
- **Gap analysis (`B3`):** `delivery_year` curves show incoming future population (e.g. heavy
  2028–2030 deliveries in New Cairo and Ras El Hekma).
- **Market research (`B2`) & Evaluation:** Supplies real area-level supply/pricing benchmarks on
  held-out test sites (New Cairo & Ras El Hekma).
  - **Anti-leakage rule:** When evaluating `B2`'s web search against this dataset as ground truth,
    do **not** expose `market_scan()` to `B2` during the evaluation run.

## Files

| File | Description |
| --- | --- |
| `market_scan_clean.csv` | **684** cleaned unit-level rows across **91** canonical projects (`666` rows / `89` projects with verified `lat`/`lng`, `2` projects honestly left unmatched), zero PII |
| `market_scan_summaries.json` | Per-destination medians, `affluence_tier` (single source of truth for `market_scan.py`), unit mix shares, delivery-year curves, and paired premiums |

## Reproducing the Dataset

Place the four raw `.xlsx` brokerage market scans in `data/market_scan/raw/` (gitignored — never
commit raw files because they contain broker PII) and run:

```bash
python scripts/build_market_scan.py --raw-dir data/market_scan/raw
# Optional: refresh Google Maps coordinates via Serper /places (requires SERPER_API_KEY in .env)
python scripts/build_market_scan.py --raw-dir data/market_scan/raw --geocode
```

## Cleaning & Feature Engineering Applied

1. **Privacy:** Stripped `MANAGER` and `Brokers Commission` columns completely; raw `.xlsx` files
   are never committed.
2. **Version deduplication:** Where `North Coast Market Scan (2026-06)` covered a project, earlier
   `2026-05` rows for that project were dropped (255 rows) to eliminate conflicting payment plans.
   Projects unique to the `2026-05` scan were retained with `scan_date = "2026-05"`.
3. **Schema & typo fixes:**
   - Renamed and recomputed `price_per_m2_egp = average_price_egp / bua_m2` for 108 East Cairo
     Single Family rows whose source header was mislabeled `Price/Sqm` while holding total prices.
   - Fixed 34 swapped `(Developer, Project)` pairs (`Solana East / ORA`, `Zed East / Ora`,
     `Solare / Misr Italia`), standardized developer/project names, split `bedrooms` from
     `unit_variant` (`ground_garden`, `penthouse`, `duplex`, `corner`, `middle`, `one_storey`),
     and parsed mixed units (`RTD/RTM -> 0`, `1.5 KM -> 1500 m`, maintenance `%` vs per-m² fee).
   - Collapsed 25 exact/enriched duplicate rows and 2 scratch-tab rows (`Admin Sheet2`).
4. **Geocoding (`Google Maps via Serper /places`):** Every coordinate was validated against strict
   regional bounding boxes and audited by name to reject out-of-area sales offices/HQs.
5. **Engineered features:**
   - `entry_ticket_egp = average_price_egp * down_payment_pct`
   - `monthly_installment_egp = average_price_egp * (1 - down_payment_pct - contract_payment_pct) / (installment_years * 12)`
   - `delivery_year = scan_year + delivery_years_min`
   - `developer_tier` (`A` vs `B`), `is_branded`, `seasonality` (`permanent` vs `seasonal`),
     `affluence_tier`, paired within-project `ground_garden`/`penthouse` premiums, and
     North Coast sea-front row premiums (`2.22x` for rows 1–2 vs rows 5–6).

## Coverage Limits

This snapshot covers **May–June 2026** in East/West Cairo and the North Coast only (not New Obour
or Ain Sokhna). When a site pin falls outside coverage, `market_scan()` returns `status="empty"`
so the calling agent falls back or escalates cleanly per `spec.md` §5.6.
