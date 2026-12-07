
import pytest
import math
from app.phases.research.competitor.tools.places import validate_search


SITE_LAT = 30.0
SITE_LNG = 31.0
MAX_RADIUS = 6000
SEARCH_RADIUS = 2000

# Google type supported by competitor configuration.
GOOGLE_TYPE = next(iter(
    __import__(
        "app.phases.research.competitor.tools.places",
        fromlist=["allowed_google_types"],
    ).allowed_google_types()
))


def make_search(lat, lng):
    return validate_search(
        google_type=GOOGLE_TYPE,
        lat=lat,
        lng=lng,
        radius_m=SEARCH_RADIUS,
        site_lat=SITE_LAT,
        site_lng=SITE_LNG,
        max_radius_m=MAX_RADIUS,
    )


def test_search_circle_inside_site_radius():
    error = make_search(SITE_LAT, SITE_LNG)
    assert error is None


def test_search_circle_touching_site_boundary():
    # Exact latitude offset for the intended distance.
    offset_m = MAX_RADIUS - SEARCH_RADIUS
    offset_lat = math.degrees(offset_m / 6_371_000)

    error = make_search(SITE_LAT + offset_lat, SITE_LNG)

    assert error is None


def test_search_circle_crossing_site_boundary():
    offset_m = MAX_RADIUS - SEARCH_RADIUS + 100
    offset_lat = math.degrees(offset_m / 6_371_000)

    error = make_search(SITE_LAT + offset_lat, SITE_LNG)

    assert error is not None
    assert "extends outside the allowed site search area" in error