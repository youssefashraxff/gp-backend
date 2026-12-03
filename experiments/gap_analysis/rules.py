
"""
Rules and configuration for Gap Analysis.

These rules define what evidence is needed before the system
can classify a market gap or suggest a business opportunity.
"""

BUSINESS_TYPES = {
    "drive_thru_coffee": {
        "name": "Drive-through Coffee",
        "market_evidence_needed": [
            "local_competitors",
            "customer_demand",
            "traffic_volume",
            "retail_rental_rates",
        ],
        "site_evidence_needed": [
            "zoning",
            "plot_boundary",
            "entrances",
            "road_access",
        ],
    },

    "padel_courts": {
        "name": "Padel Courts",
        "market_evidence_needed": [
            "local_competitors",
            "court_pricing",
            "customer_demand",
        ],
        "site_evidence_needed": [
            "zoning",
            "plot_area",
            "accessibility",
        ],
    },

    "coworking": {
        "name": "Coworking Space",
        "market_evidence_needed": [
            "existing_spaces",
            "occupancy_or_demand",
            "pricing",
        ],
        "site_evidence_needed": [
            "zoning",
            "plot_area",
            "accessibility",
        ],
    },

    "convenience_store": {
        "name": "Convenience Store",
        "market_evidence_needed": [
            "existing_stores",
            "customer_demand",
            "geographic_coverage",
        ],
        "site_evidence_needed": [
            "zoning",
            "plot_boundary",
            "road_access",
        ],
    },

    "pharmacy": {
        "name": "Pharmacy",
        "market_evidence_needed": [
            "operating_pharmacies",
            "customer_demand",
            "geographic_coverage",
        ],
        "site_evidence_needed": [
            "zoning",
            "plot_boundary",
            "road_access",
        ],
    },

    "arcade_kids_activities": {
        "name": "Arcade / Kids Activities",
        "market_evidence_needed": [
            "existing_competitors",
            "family_demand",
            "pricing",
        ],
        "site_evidence_needed": [
            "zoning",
            "plot_area",
            "accessibility",
        ],
    },
}


# Possible classifications
GAP_CATEGORIES = [
    "market_gap",
    "information_gap",
    "site_constraint",
]

OPPORTUNITY_STATUSES = [
    "candidate",
    "unconfirmed",
    "blocked_pending_validation",
    "not_supported",
]


# Site conditions that must be validated before
# an opportunity can be considered site-compatible.
CRITICAL_SITE_CHECKS = [
    "zoning",
    "plot_boundary",
    "entrances",
]


# Rules for interpreting evidence
EVIDENCE_RULES = {
    "missing_data_is_not_a_gap": True,
    "no_competitors_found_is_not_zero_competitors": True,
    "asking_prices_are_not_achieved_prices": True,
    "claimed_footfall_is_not_measured_footfall": True,
    "road_proximity_is_not_direct_access": True,
    "unconfirmed_zoning_blocks_site_approval": True,
}
