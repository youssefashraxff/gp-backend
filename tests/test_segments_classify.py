"""Tests for the class lean of the segments experiment (no model, no network)."""

import pytest

from experiments.segments.classify import (
    MIN_MONTHLY,
    classify,
    lower_confidence,
    monthly_amounts,
)

# Snippets where a number after "monthly" is not an instalment amount.
MISREAD = [
    "Pay monthly 10% down payment over 8 years",
    "Monthly installments 5 years, prices from 3,000,000",
    "apartment 2,500,000 EGP, monthly 1 bedroom",
]


@pytest.mark.parametrize("text", MISREAD)
def test_small_number_after_monthly_is_not_an_instalment(text):
    assert monthly_amounts(text) == []


def test_real_instalments_are_still_read():
    assert monthly_amounts("EGP 113,000 monthly / 3 years")[0]["amount"] == 113000
    assert (
        monthly_amounts("monthly installment of only 18,000 EGP")[0]["amount"] == 18000
    )
    assert (
        monthly_amounts("monthly installment of only 1,000 EGP")[0]["amount"]
        == MIN_MONTHLY
    )


def test_cut_off_number_is_not_read():
    assert monthly_amounts("monthly installments from EGP 10, ...") == []


def _facts(monthly, price, years=6, count=4):
    """`count` units, each its own page: price, monthly amount and plan length in one fact."""
    known, records = {}, []
    for n in range(1, count + 1):
        fact_id = f"T{n}-1"
        known[fact_id] = {
            "claim": f"Apartment in Obour {price:,} EGP. {monthly:,} EGP monthly / {years} years",
            "source": f"https://example.com/{n}",
            "retrieved_at": "2026-12-10",
        }
        records.append(
            {
                "value": {
                    "kind": "sale",
                    "record_type": "unit",
                    "source": f"https://example.com/{n}",
                    "price_total": {"value": f"{price:,}", "id": fact_id},
                }
            }
        )
    return records, known


def test_units_below_the_floor_do_not_pull_the_class_down():
    records, known = _facts(30_000, 3_000_000)
    for n in range(
        5, 8
    ):  # misread snippets that used to count as 10, 5 and 1 EGP a month
        known[f"T{n}-1"] = {
            "claim": f"Obour: {MISREAD[n - 5]}",
            "source": f"https://example.com/{n}",
            "retrieved_at": "2026-12-10",
        }
    lean = classify(records, known, "Obour")
    assert lean["units_used"] == 4
    assert lean["class"]["id"] == 4  # 30,000 / 0.5 = 60,000 a month


def test_price_check_agreeing_keeps_the_confidence():
    records, known = _facts(30_000, 3_000_000)  # price reading: 83,333 a month, class 4
    lean = classify(records, known, "Obour")
    assert lean["price_check"]["class"]["id"] == lean["class"]["id"] == 4
    assert lean["price_check"]["agrees"] is True
    assert lean["confidence"] == lean["confidence_from_instalments"] == "high"


def test_price_check_disagreeing_lowers_the_confidence():
    records, known = _facts(
        30_000, 9_000_000
    )  # price reading: 250,000 a month, class 5
    lean = classify(records, known, "Obour")
    assert lean["class"]["id"] == 4
    assert lean["price_check"]["class"]["id"] == 5
    assert lean["price_check"]["agrees"] is False
    assert lean["confidence_from_instalments"] == "high"
    assert lean["confidence"] == "medium"


def test_price_check_needs_enough_prices():
    records, known = _facts(30_000, 3_000_000)
    lean = classify(
        records[:2], known, "Obour"
    )  # only 2 prices: the check says nothing
    assert lean["price_check"]["class"] is None
    assert lean["price_check"]["agrees"] is None
    assert lean["confidence"] == lean["confidence_from_instalments"]


def test_lower_confidence_steps_down_once():
    assert lower_confidence("high") == "medium"
    assert lower_confidence("medium") == "low"
    assert lower_confidence("low") == "low"
    assert lower_confidence("unknown") == "unknown"
