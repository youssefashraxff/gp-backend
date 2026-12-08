import pytest

from app.phases.research.competitor.competitor_analysis import (
    normalize_business_types,
)


@pytest.mark.parametrize(
    "input_types, expected",
    [
        (["Padel"], ["Padel"]),
        (["PADel Courts"], ["PADel Courts"]),
        (["Pharmacy "], ["Pharmacy"]),
        (["Drive-Thru Coffee"], ["Drive-Thru Coffee"]),
        (["beach resort", "chalets", "restaurant"], [
            "beach resort",
            "chalets",
            "restaurant",
        ]),
        (["Padel", "padel"], ["Padel"]),
        (["Pharmacy", "gym"], ["Pharmacy", "gym"]),
        (["  cafe  ", "Cafe", "restaurant"], ["cafe", "restaurant"]),
        ([], []),
    ],
)
def test_normalize_business_types(input_types, expected):
    assert normalize_business_types(input_types) == expected