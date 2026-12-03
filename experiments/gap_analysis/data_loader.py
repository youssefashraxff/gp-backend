# Run:
# python -m experiments.gap_analysis.data_loader
#
# Loads one Site Analysis run and one Market Research run and keeps ONLY what
# the rule-based gap analysis needs: ids, claims, values, gaps, escalations,
# and the metadata of the sources that facts actually cite.
# Everything else (raw copies, snippets, search traces, tool logs) is dropped.

import json
import re
from pathlib import Path


# ==================================================
# PATHS AND INPUT FILES  (edit these when files change)
# ==================================================

AGENT_DIR = Path(__file__).resolve().parent
EXPERIMENTS_DIR = AGENT_DIR.parent

SITE_ANALYSIS_FILE = (
    "20261202T204332244945__v2__gemini-3.5-flash-lite__site_01.json"
)

MARKET_RESEARCH_FILE = (
    "20261130T115807374700__synthesis-v1__gemini-gemini-4-hydrogen-low__site_01.json"
)

SITE_ANALYSIS_PATH = (
    EXPERIMENTS_DIR / "site_analysis" / "runs" / SITE_ANALYSIS_FILE
)

MARKET_RESEARCH_PATH = (
    EXPERIMENTS_DIR / "market_research" / "runs" / MARKET_RESEARCH_FILE
)

OUTPUT_FILE = AGENT_DIR / "normalized_gap_analysis_input.json"


# ==================================================
# 1. LOAD JSON FILES
# ==================================================

def load_json_file(file_path: Path) -> dict:
    """Load and validate a JSON run file."""

    if not file_path.exists():
        raise FileNotFoundError(f"Input file not found: {file_path}")

    with file_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError(f"Invalid JSON object: {file_path.name}")

    if not isinstance(data.get("output"), dict):
        raise ValueError(f"Missing output section: {file_path.name}")

    return data


# ==================================================
# 2. SITE FACT KEYS
# ==================================================
# Site facts have no key, only a sentence. A short label (key) lets the
# rules ask for "relief" or "nearest_road" instead of searching text.

SITE_FACT_KEYS = [
    ("drives",       r"^Predicted drive"),
    ("nearest_road", r"^Nearest major road"),
    ("closest_road", r"^Closest mapped road"),
    ("road_classes", r"^Road segments mapped"),
    ("admin_area",   r"^The pin lies inside"),
    ("land_use",     r"^Land use mapped"),
    ("poi",          r"^Points of interest"),
    ("elevation",    r"^Ground height"),
    ("relief",       r"^Height difference"),
    ("sun_june",     r"^Sun on 21 June"),
    ("sun_december", r"^Sun on 21 December"),
]


def site_fact_key(claim: str):
    """Return the label of a site fact, or None if not recognised."""

    for key, pattern in SITE_FACT_KEYS:
        if re.search(pattern, claim or ""):
            return key

    return None


# ==================================================
# 3. EXTRACT FACTS
# ==================================================

def extract_site_facts(facts: list) -> list:
    """Keep id, key, claim, value, type of each site fact."""

    result = []

    for index, fact in enumerate(facts or [], start=1):
        if not isinstance(fact, dict):
            continue

        result.append({
            "id": f"SITE_F{index}",
            "key": site_fact_key(fact.get("claim")),
            "claim": fact.get("claim"),
            "value": fact.get("value"),
            "type": fact.get("type"),
        })

    return result


def extract_market_facts(facts: list) -> list:
    """Keep id, claim, value, unit, group, business_type, source_ids."""

    result = []

    for index, fact in enumerate(facts or [], start=1):
        if not isinstance(fact, dict):
            continue

        source_ids = list(dict.fromkeys(
            (fact.get("source_ids") or [])
            + (fact.get("valid_source_ids") or [])
        ))

        result.append({
            "id": f"MKT_{fact.get('id') or f'F{index}'}",
            "claim": fact.get("claim"),
            "value": fact.get("value"),
            "unit": fact.get("unit"),
            "group": fact.get("group"),
            "business_type": fact.get("business_type"),
            "source_ids": source_ids,
        })

    return result


# ==================================================
# 4. EXTRACT GAPS AND ESCALATIONS
# ==================================================

def extract_gaps(gaps: list, prefix: str) -> list:
    """Keep id and text of each gap."""

    result = []

    for index, gap in enumerate(gaps or [], start=1):

        if isinstance(gap, str):
            text = gap
        elif isinstance(gap, dict):
            text = gap.get("description") or gap.get("claim") or gap.get("gap")
        else:
            continue

        result.append({"id": f"{prefix}_G{index}", "text": text})

    return result


def extract_escalations(escalations: list, prefix: str) -> list:
    """Keep id, question, reason of each escalation."""

    result = []

    for index, item in enumerate(escalations or [], start=1):
        if not isinstance(item, dict):
            continue

        result.append({
            "id": f"{prefix}_E{index}",
            "question": item.get("question"),
            "reason": item.get("reason"),
        })

    return result


# ==================================================
# 5. EXTRACT ONLY THE SOURCES THAT FACTS CITE
# ==================================================

def extract_cited_sources(market_facts: list, evidence_pack: list) -> dict:
    """Return {source_id: small metadata} for cited sources only."""

    pack = {
        source.get("id"): source
        for source in (evidence_pack or [])
        if isinstance(source, dict)
    }

    cited = {}

    for fact in market_facts:
        for source_id in fact["source_ids"]:
            source = pack.get(source_id)

            if source is None or source_id in cited:
                continue

            cited[source_id] = {
                "domain": source.get("domain"),
                "source_type": source.get("source_type"),
                "citable_type": source.get("citable_type"),
                "date": source.get("date"),
                "retrieved_at": source.get("retrieved_at"),
            }

    return cited


# ==================================================
# 6. PROBLEMS FOUND WHILE LOADING
# ==================================================

def find_problems(site_run, market_run, site_facts, market_facts, sources):
    """List things that make the inputs unusable or incomplete."""

    problems = []

    market_error = (market_run["output"].get("error") or "").strip()
    if market_error:
        problems.append(
            "Market Research run has an error: " + market_error[:150]
        )

    if not site_facts:
        problems.append("Site Analysis has 0 facts.")

    if not market_facts:
        problems.append("Market Research has 0 facts.")

    for fact in market_facts:
        for source_id in fact["source_ids"]:
            if source_id not in sources:
                problems.append(
                    f"{fact['id']} cites {source_id}, which is not in the "
                    "evidence pack."
                )

    return problems


# ==================================================
# 7. MAIN FUNCTION
# ==================================================

def prepare_gap_analysis_data() -> dict:
    """Load both runs and return the compact input for the rules."""

    site_run = load_json_file(SITE_ANALYSIS_PATH)
    market_run = load_json_file(MARKET_RESEARCH_PATH)

    site_id = site_run.get("site_id")

    if not site_id:
        raise ValueError("Site Analysis file has no site_id.")

    if market_run.get("site_id") != site_id:
        raise ValueError(
            "Site Analysis and Market Research site IDs do not match: "
            f"{site_id} vs {market_run.get('site_id')}"
        )

    site = site_run["output"]
    market = market_run["output"]

    site_facts = extract_site_facts(site.get("facts"))
    market_facts = extract_market_facts(market.get("facts"))
    sources = extract_cited_sources(market_facts, market.get("evidence_pack"))

    return {
        "site_id": site_id,

        "problems": find_problems(
            site_run, market_run, site_facts, market_facts, sources
        ),

        "site": {
            "file": SITE_ANALYSIS_PATH.name,
            "model": (site_run.get("config") or {}).get("model"),
            "facts": site_facts,
            "gaps": extract_gaps(site.get("gaps"), "SITE"),
            "escalations": extract_escalations(site.get("escalations"), "SITE"),
        },

        "market": {
            "file": MARKET_RESEARCH_PATH.name,
            "model": (market_run.get("config") or {}).get("model"),
            "facts": market_facts,
            "gaps": extract_gaps(market.get("gaps"), "MKT"),
            "escalations": extract_escalations(market.get("escalations"), "MKT"),
        },

        # only sources cited by market facts, not the whole evidence pack
        "sources": sources,
    }


def save_json_output(data: dict) -> Path:
    """Save the compact Gap Analysis input as a JSON file."""

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)

    return OUTPUT_FILE


# ==================================================
# 8. TEST
# ==================================================

if __name__ == "__main__":

    try:
        data = prepare_gap_analysis_data()
        output_path = save_json_output(data)

        print("\n========== GAP ANALYSIS INPUT CHECK ==========")
        print("Site ID:", data["site_id"])

        print("\nFacts:")
        print("Site Analysis  :", len(data["site"]["facts"]))
        print("Market Research:", len(data["market"]["facts"]))

        print("\nGaps:")
        print("Site Analysis  :", len(data["site"]["gaps"]))
        print("Market Research:", len(data["market"]["gaps"]))

        print("\nEscalations:")
        print("Site Analysis  :", len(data["site"]["escalations"]))
        print("Market Research:", len(data["market"]["escalations"]))

        print("\nCited sources:", len(data["sources"]))

        if data["problems"]:
            print("\n!! PROBLEMS:")
            for problem in data["problems"]:
                print("  -", problem)

        print("\n========== INPUT CHECK COMPLETE ==========")
        print(f"\nJSON file saved at:\n{output_path}")

    except (FileNotFoundError, ValueError, json.JSONDecodeError) as error:
        print(f"\nERROR: {error}")