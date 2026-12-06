
"""Configuration for the Competitors experiment (X5)."""

# Project categories and suggested Google Places discovery types.
# These are hints for the autonomous discovery agent, not restrictions.


BUSINESS_CATEGORIES = {
    "drive-thru coffee": {
        "google_types": [
            "coffee_shop",
            "cafe",
            "fast_food_restaurant",
            "restaurant",
        ],
    },
    "padel courts": {
        "google_types": [
            "sports_complex",
            "sports_club",
            "sports_activity_location",
            "tennis_court",
        ],
    },
    "coworking": {
        "google_types": [
            "coworking_space",
            "business_center",
            "corporate_office",
        ],
    },
    "convenience store": {
        "google_types": [
            "convenience_store",
            "grocery_store",
            "supermarket",
            "food_store",
        ],
    },
    "pharmacy": {
        "google_types": [
            "pharmacy",
            "drugstore",
        ],
    },
    "arcade / kids activities": {
        "google_types": [
            "amusement_center",
            "video_arcade",
            "indoor_playground",
        ],
    },
}

BROAD_GOOGLE_TYPE_CANDIDATES = {
    "restaurant": ["drive-thru coffee"],
    "fast_food_restaurant": ["drive-thru coffee"],
    "sports_complex": ["padel courts"],
    "sports_club": ["padel courts"],
    "sports_activity_location": ["padel courts"],
    "store": ["convenience store"],
    "supermarket": ["convenience store"],
    "grocery_store": ["convenience store"],
}

# ---------------------------------------------------------
# OSM density measurement
# ---------------------------------------------------------

DENSITY_PROBE_RADIUS_M = 7000

DENSE_MIN = 50
SUBURBAN_MIN = 15

# ---------------------------------------------------------
# Competitor search radius
# ---------------------------------------------------------

RADIUS_BY_DENSITY_M = {
    "dense": 2000,
    "suburban": 4000,
    "sparse": 6000,
}

# ---------------------------------------------------------
# Discovery agent limits
# ---------------------------------------------------------

MAX_PLACES_PER_SEARCH = 20
MAX_TOOL_CALLS = 30
MAX_MODEL_TURNS = 35
MIN_SEARCH_RADIUS_M = 100
MAX_SEARCH_RADIUS_M = 50000
