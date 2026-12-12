
"""Configuration for competitor research."""

# OSM density measurement
DENSITY_PROBE_RADIUS_M = 7000
DENSE_MIN = 50
SUBURBAN_MIN = 15

# Maximum competitor search radius based on area density
RADIUS_BY_DENSITY_M = {
    "dense": 7000,
    "suburban": 8000,
    "sparse": 12000,
}

# Discovery limits. Each search returns the most popular places of one type, so a type
# with hundreds of places (clinics, cafes) adds at most this many.
MAX_PLACES_PER_SEARCH = 10
MAX_TOOL_CALLS = 8  # the model's extra searches for requested types the sweep misses
MIN_SEARCH_RADIUS_M = 100
MAX_SEARCH_RADIUS_M = 50000

# The fixed sweep: every run searches these Google Places (New) Table A types over the whole
# radius, so each run sees the same variety of businesses, grouped by category.
CATEGORIES: dict[str, list[str]] = {
    "food and drink": ["restaurant", "cafe", "coffee_shop", "fast_food_restaurant", "bakery"],
    "retail": [
        "shopping_mall",
        "supermarket",
        "clothing_store",
        "electronics_store",
        "furniture_store",
        "home_goods_store",
    ],
    "health": ["hospital", "doctor", "dental_clinic", "pharmacy", "medical_lab"],
    "offices": ["corporate_office", "coworking_space"],
    "entertainment": [
        "movie_theater",
        "amusement_center",
        "bowling_alley",
        "amusement_park",
        "event_venue",
    ],
    "education": ["university", "school", "preschool"],
    "fitness and sports": ["gym", "sports_club", "fitness_center"],
    "hotels": ["hotel"],
    "services": ["bank", "beauty_salon", "car_wash"],
}
CATEGORY_OF_TYPE = {t: category for category, types in CATEGORIES.items() for t in types}
