import pytest

from app.phases.research.competitor.competitor_analysis import (
    normalize_business_types,
)


@pytest.mark.parametrize(
    "input_types, expected",
    [
        (["Padel"], ["padel courts"]),
        (["PADel Courts"], ["padel courts"]),
        (["Pharmacy "], ["pharmacy"]),
        (["Drive-Thru Coffee"], ["drive-thru coffee"]),
        (["Padel", "padel courts"], ["padel courts"]),
        (["gym"], []),
        (["Pharmacy", "gym"], ["pharmacy"]),
    ],
)
def test_normalize_business_types(input_types, expected):
    assert normalize_business_types(input_types) == expected