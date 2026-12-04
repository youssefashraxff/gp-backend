"""Configuration for the Competitors experiment."""

# Project-level categories supplied by the site or concept.
BUSINESS_CATEGORIES = {
    "drive-thru coffee": {
        "google_types": [
            "coffee_shop",
            "cafe",
            "fast_food_restaurant",
        ],
    },
    "padel courts": {
        "google_types": [
            "sports_complex",
            "sports_club",
            "tennis_court",
        ],
    },
    "coworking": {
        "google_types": [
            "coworking_space",
            "business_center",
        ],
    },
    "convenience store": {
        "google_types": [
            "convenience_store",
            "grocery_store",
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

# Proposed radius ranges from specification 6.5.
# Density thresholds still need calibration against the test sites.
RADIUS_RANGES_M = {
    "dense": (500, 1000),
    "suburban": (2000, 3000),
    "sparse": (5000, 10000),
}

MAX_PLACES_PER_SEARCH = 20