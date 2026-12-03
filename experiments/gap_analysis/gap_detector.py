# Run:
# python -m experiments.gap_analysis.gap_detector
#
# Works on the compact structure produced by data_loader.py:
#   data["site"]["facts" | "gaps" | "escalations"]
#   data["market"]["facts" | "gaps" | "escalations"]
#   data["sources"], data["problems"]

import re


# ==================================================
# 1. GENERAL HELPERS
# ==================================================

def get_fact_text(fact):
    """Convert a normalized fact into searchable text."""

    parts = [
        fact.get("claim"),
        fact.get("value"),
        fact.get("unit"),
        fact.get("group"),
        fact.get("type"),
        fact.get("business_type"),
    ]

    return " ".join(
        str(part)
        for part in parts
        if part is not None
    ).lower()


def get_gap_text(gap):
    """Extract text from a normalized gap or escalation."""

    if isinstance(gap, str):
        return gap

    if not isinstance(gap, dict):
        return str(gap)

    return " ".join(
        str(gap.get(key, ""))
        for key in (
            "text",          # gaps from data_loader
            "question",      # escalations from data_loader
            "reason",
        )
        if gap.get(key)
    )


def get_fact_ids(facts):
    return [
        fact.get("id")
        for fact in facts
        if fact.get("id")
    ]


def contains_any(text, keywords):
    return any(keyword in text for keyword in keywords)


# ==================================================
# 2. CLASSIFICATION
# ==================================================

def classify_gap(text, source):
    """
    Classify an existing gap.

    Missing information is not automatically a market gap.
    """

    text = text.lower()

    site_keywords = [
        "zoning",
        "permitted use",
        "plot boundary",
        "property boundary",
        "plot dimensions",
        "site entrance",
        "plot entrance",
        "road access",
        "site access",
        "land use restriction",
        "military land",
    ]

    actual_market_gap_keywords = [
        "unmet demand",
        "underserved",
        "underserved market",
        "market gap",
        "demand exceeds supply",
        "insufficient supply",
    ]

    if contains_any(text, site_keywords):
        return "site_constraint"

    if contains_any(text, actual_market_gap_keywords):
        return "market_gap"

    # Not finding evidence is an information gap,
    # not proof that a market opportunity exists.
    return "information_gap"


# ==================================================
# 3. GEOGRAPHIC ANALYSIS
# ==================================================

def extract_site_location(site_facts):
    """
    Extract the site's administrative location
    from an explicit site-analysis fact.
    """

    for fact in site_facts:

        claim = str(fact.get("claim", "")).lower()

        if "pin lies inside" not in claim:
            continue

        value = fact.get("value")

        if isinstance(value, list):
            return ", ".join(str(item) for item in value)

        if isinstance(value, str):
            return value

        return fact.get("claim")

    return None


def extract_market_location(market_facts):
    """
    Identify the most frequently mentioned city or
    governorate in market-research claims.

    This avoids hardcoding a particular city.
    """

    location_counts = {}

    pattern = re.compile(
        r"\b(?:in|within|across|for)\s+"
        r"([A-Z][A-Za-z0-9&'.-]*"
        r"(?:\s+[A-Z][A-Za-z0-9&'.-]*){0,4}"
        r"\s+(?:City|Governorate|District))\b"
    )

    for fact in market_facts:

        claim = str(fact.get("claim", ""))

        matches = pattern.findall(claim)

        for match in matches:

            location = match.strip()

            location_counts[location] = (
                location_counts.get(location, 0) + 1
            )

    if not location_counts:
        return None

    return max(
        location_counts,
        key=location_counts.get,
    )


def check_geography(site_facts, market_facts):
    """
    Compare the geographic scope of both analyses.

    Different administrative levels do not automatically
    mean that the locations are incompatible.
    """

    site_location = extract_site_location(site_facts)
    market_location = extract_market_location(market_facts)

    if not site_location or not market_location:

        status = "unknown"
        reason = "Could not extract both geographic scopes."

    elif site_location.casefold() == market_location.casefold():

        status = "matched"
        reason = "Both analyses identify the same location."

    else:

        status = "needs_validation"
        reason = (
            "The site and market analyses identify different "
            "geographic scopes. Their spatial relationship "
            "must be verified before applying market findings "
            "to the site."
        )

    return {
        "status": status,
        "site_location": site_location,
        "market_location": market_location,
        "reason": reason,
    }


# ==================================================
# 4. FINDING GENERATOR
# ==================================================

def create_finding(
    category,
    title,
    description,
    source,
    evidence_fact_ids=None,
    severity="medium",
    confidence="medium",
    validation_required=True,
):
    return {
        "category": category,
        "title": title,
        "description": description,
        "source": source,
        "evidence_fact_ids": evidence_fact_ids or [],
        "severity": severity,
        "confidence": confidence,
        "validation_required": validation_required,
    }


def add_finding(findings, finding):
    """Avoid adding duplicate findings."""

    key = (
        finding["category"],
        finding["title"].strip().lower(),
    )

    for existing in findings:

        existing_key = (
            existing["category"],
            existing["title"].strip().lower(),
        )

        if existing_key == key:

            # Combine supporting fact IDs.
            existing["evidence_fact_ids"] = list(
                dict.fromkeys(
                    existing["evidence_fact_ids"]
                    + finding["evidence_fact_ids"]
                )
            )

            return

    findings.append(finding)


# ==================================================
# 5. ANALYZE EXISTING GAPS
# ==================================================

def analyze_existing_gaps(gaps):
    """
    Preserve gaps already identified by the agents
    and classify them.

    gaps = {"site_analysis": [...], "market_research": [...]}
    """

    findings = []

    for source, source_gaps in gaps.items():

        for gap in source_gaps:

            description = get_gap_text(gap)

            if not description.strip():
                continue

            category = classify_gap(description, source)

            finding = create_finding(
                category=category,
                title=description[:100],
                description=description,
                source=source,
                confidence="medium",
            )

            add_finding(findings, finding)

    return findings


# ==================================================
# 6. ANALYZE EVIDENCE QUALITY
# ==================================================

def analyze_evidence_quality(market_facts, existing_gaps):
    """
    Identify weak or insufficient market evidence.

    This does not treat weak evidence as confirmed facts.
    """

    findings = []

    existing_text = " ".join(
        get_gap_text(gap).lower()
        for source_gaps in existing_gaps.values()
        for gap in source_gaps
    )

    # ----------------------------------------------
    # A. Undated evidence
    # ----------------------------------------------

    undated_facts = []

    for fact in market_facts:

        text = get_fact_text(fact)

        if contains_any(text, [
            "undated",
            "without a date",
            "no date",
            "not dated",
        ]):
            undated_facts.append(fact)

    if undated_facts:

        add_finding(
            findings,
            create_finding(
                category="information_gap",
                title="Undated market evidence",
                description=(
                    f"{len(undated_facts)} market facts contain "
                    "undated or weakly dated information. "
                    "Their current relevance should be verified "
                    "before using them in feasibility analysis."
                ),
                source="market_research",
                evidence_fact_ids=get_fact_ids(undated_facts),
                severity="medium",
                confidence="high",
            ),
        )

    # ----------------------------------------------
    # B. Asking and launch prices
    # ----------------------------------------------

    asking_price_facts = []

    for fact in market_facts:

        text = get_fact_text(fact)

        if contains_any(text, [
            "asking price",
            "asking prices",
            "launch price",
            "launch prices",
            "listed for sale",
        ]):
            asking_price_facts.append(fact)

    if asking_price_facts:

        add_finding(
            findings,
            create_finding(
                category="information_gap",
                title="Asking prices are not achieved transaction prices",
                description=(
                    "The available property-price evidence includes "
                    "asking or launch prices. These values should not "
                    "be treated as confirmed transaction prices."
                ),
                source="market_research",
                evidence_fact_ids=get_fact_ids(asking_price_facts),
                severity="medium",
                confidence="high",
            ),
        )

    # ----------------------------------------------
    # C. Claimed versus measured foot traffic
    # ----------------------------------------------

    footfall_facts = []

    for fact in market_facts:

        text = get_fact_text(fact)

        if (
            contains_any(text, ["foot traffic", "footfall"])
            and contains_any(text, ["claim", "developer", "broker"])
            and not contains_any(text, [
                "measured count",
                "measured footfall",
                "actual count",
            ])
        ):
            footfall_facts.append(fact)

    if footfall_facts and not contains_any(
        existing_text,
        ["foot-traffic counts", "footfall counts", "measured footfall"],
    ):

        add_finding(
            findings,
            create_finding(
                category="information_gap",
                title="Foot traffic is not supported by measured counts",
                description=(
                    "Some sources describe foot traffic or demand, "
                    "but the available claims do not provide measured "
                    "footfall counts."
                ),
                source="market_research",
                evidence_fact_ids=get_fact_ids(footfall_facts),
                severity="medium",
                confidence="high",
            ),
        )

    # ----------------------------------------------
    # D. Explicitly undocumented supply
    # ----------------------------------------------

    undocumented_facts = []

    for fact in market_facts:

        text = get_fact_text(fact)

        if contains_any(text, [
            "no sources found",
            "not specifically documented",
            "no documented",
            "no evidence found",
        ]):
            undocumented_facts.append(fact)

    for fact in undocumented_facts:

        claim = fact.get("claim", "Undocumented market information.")

        add_finding(
            findings,
            create_finding(
                category="information_gap",
                title="Market supply is not sufficiently documented",
                description=(
                    f"{claim} This indicates missing research evidence, "
                    "not proof that the businesses do not exist."
                ),
                source="market_research",
                evidence_fact_ids=get_fact_ids([fact]),
                severity="medium",
                confidence="high",
            ),
        )

    return findings


# ==================================================
# 7. ANALYZE SITE CONDITIONS
# ==================================================

def analyze_site_conditions(site_facts, site_escalations):
    """
    Identify site issues that need validation.

    Nearby conditions are treated as investigation alerts,
    not automatically as restrictions on the plot.

    site_escalations = list of {"id", "question", "reason"}
    """

    findings = []

    # ----------------------------------------------
    # A. Site escalations
    # ----------------------------------------------

    for escalation in site_escalations:

        description = get_gap_text(escalation)

        if not description.strip():
            continue

        # The question is part of the title. A shared title would make
        # add_finding() merge all site escalations into the first one.
        question = escalation.get("question") or "unspecified"

        add_finding(
            findings,
            create_finding(
                category="site_constraint",
                title=f"Site validation required: {question}"[:100],
                description=description,
                source="site_analysis_escalation",
                severity="high",
                confidence="high",
            ),
        )

    # ----------------------------------------------
    # B. Military land use nearby
    # ----------------------------------------------

    for fact in site_facts:

        text = get_fact_text(fact)

        if "military" not in text:
            continue

        add_finding(
            findings,
            create_finding(
                category="site_constraint",
                title="Military land use mapped near the site",
                description=(
                    "Military land use is mapped within the studied "
                    "area. This does not establish that the plot itself "
                    "is restricted, but the nearby land use should be "
                    "checked against official planning information."
                ),
                source="site_analysis",
                evidence_fact_ids=get_fact_ids([fact]),
                severity="high",
                confidence="high",
            ),
        )

    # ----------------------------------------------
    # C. Road proximity versus direct access
    # ----------------------------------------------

    road_facts = [
        fact for fact in site_facts
        if (
            "road" in get_fact_text(fact)
            and (
                "distance_m" in str(fact.get("value", ""))
                or "nearest major road" in get_fact_text(fact)
                or "closest mapped road" in get_fact_text(fact)
            )
        )
    ]

    direct_access_confirmed = any(
        contains_any(
            get_fact_text(fact),
            [
                "direct road access confirmed",
                "direct access confirmed",
                "road frontage confirmed",
            ],
        )
        for fact in site_facts
    )

    if road_facts and not direct_access_confirmed:

        add_finding(
            findings,
            create_finding(
                category="information_gap",
                title="Direct road access is not confirmed",
                description=(
                    "The site analysis identifies nearby roads, "
                    "but road proximity alone does not prove that "
                    "the plot has direct vehicle access or road frontage."
                ),
                source="site_analysis",
                evidence_fact_ids=get_fact_ids(road_facts),
                severity="high",
                confidence="high",
            ),
        )

    return findings


# ==================================================
# 8. MAIN DETECTOR
# ==================================================

def detect_gaps(data):
    """Run evidence-based Gap Analysis on data_loader output."""

    site = data.get("site", {})
    market = data.get("market", {})

    site_facts = site.get("facts", [])
    market_facts = market.get("facts", [])

    gaps = {
        "site_analysis": site.get("gaps", []),
        "market_research": market.get("gaps", []),
    }

    escalations = {
        "site_analysis": site.get("escalations", []),
        "market_research": market.get("escalations", []),
    }

    problems = data.get("problems", [])

    # Geographic comparison.
    geography = check_geography(
        site_facts,
        market_facts,
    )

    findings = []

    # 1. Existing agent gaps.
    for finding in analyze_existing_gaps(gaps):
        add_finding(findings, finding)

    # 2. Evidence quality.
    for finding in analyze_evidence_quality(market_facts, gaps):
        add_finding(findings, finding)

    # 3. Site conditions.
    for finding in analyze_site_conditions(
        site_facts,
        escalations["site_analysis"],
    ):
        add_finding(findings, finding)

    # 4. Geographic uncertainty.
    if geography["status"] != "matched":

        add_finding(
            findings,
            create_finding(
                category="information_gap",
                title="Geographic compatibility needs verification",
                description=geography["reason"],
                source="geographic_analysis",
                severity="high",
                confidence="high",
            ),
        )

    # Separate results by category.
    market_gaps = [
        finding for finding in findings
        if finding["category"] == "market_gap"
    ]

    information_gaps = [
        finding for finding in findings
        if finding["category"] == "information_gap"
    ]

    site_constraints = [
        finding for finding in findings
        if finding["category"] == "site_constraint"
    ]

    summary = {
        "total_findings": len(findings),
        "market_gaps": len(market_gaps),
        "information_gaps": len(information_gaps),
        "site_constraints": len(site_constraints),
        "geographic_compatibility": geography["status"],
        "loader_problems": len(problems),
    }

    return {
        "site_id": data.get("site_id"),

        # Problems found by data_loader (failed market run, empty inputs, ...)
        "problems": problems,

        "geographic_compatibility": geography,

        "market_gaps": market_gaps,

        "information_gaps": information_gaps,

        "site_constraints": site_constraints,

        "all_findings": findings,

        "escalations": escalations,

        "summary": summary,
    }


# ==================================================
# 9. TEST
# ==================================================

if __name__ == "__main__":

    from .data_loader import prepare_gap_analysis_data

    data = prepare_gap_analysis_data()

    result = detect_gaps(data)

    print("\n========== GAP ANALYSIS ==========")

    print("Site ID:", result["site_id"])

    if result["problems"]:
        print("\n!! LOADER PROBLEMS (results may be incomplete):")
        for problem in result["problems"]:
            print("  -", problem)

    print("\nGeographic Compatibility:")

    print(result["geographic_compatibility"])

    print("\nSummary:")

    for key, value in result["summary"].items():
        print(f"- {key}: {value}")

    for category in (
        "market_gaps",
        "information_gaps",
        "site_constraints",
    ):

        print(f"\n========== {category.upper()} ==========")

        for finding in result[category]:

            print(f"\nTitle: {finding['title']}")
            print(f"Description: {finding['description']}")
            print(f"Source: {finding['source']}")
            print(
                "Supporting facts:",
                finding["evidence_fact_ids"],
            )
            print("Severity:", finding["severity"])
            print("Confidence:", finding["confidence"])

    print("\n========== COMPLETE ==========")
