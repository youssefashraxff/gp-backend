
"""Configuration for competitor research."""

# OSM density measurement
DENSITY_PROBE_RADIUS_M = 7000
DENSE_MIN = 50
SUBURBAN_MIN = 15

# Maximum competitor search radius based on area density
RADIUS_BY_DENSITY_M = {
    "dense": 2000,
    "suburban": 4000,
    "sparse": 6000,
}

# Discovery limits
MAX_PLACES_PER_SEARCH = 20
MAX_TOOL_CALLS = 30
MIN_SEARCH_RADIUS_M = 100
MAX_SEARCH_RADIUS_M = 50000
