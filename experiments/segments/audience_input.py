"""Turn a competitors run into a small input for the audience model.

In a pipeline call build_input(results, site_id) with the competitors result in memory.

Usage (from the gp-backend root folder):
    python -m experiments.segments.audience_input RUN.json [SUMMARY.json]

RUN.json is a file from experiments/competitors/runs/. SUMMARY.json is the matching
file from experiments/competitors/summary/ (it only adds the site name). The input is
written to experiments/segments/audience_inputs/<site_id>.json.

The input lists every place by name, grouped by what kind of place it is, with only
what helps judge who it serves: price level, rating, how many reviews, review texts,
distance and area. Names and review texts are copied exactly; nothing is estimated.
"""

import argparse
import json
from pathlib import Path

OUT_FOLDER = Path(__file__).parent / "audience_inputs"
MAX_REVIEWS = 5
MAX_REVIEW_CHARS = 300


def area_of(address):
    """The district and city from a Google address, e.g. 'Al Adleyah, Bilbeis'."""
    parts = [p.strip() for p in (address or "").replace("،", ",").split(",")]
    for index, part in enumerate(parts):
        if "Governorate" in part and index >= 2:
            return f"{parts[index - 2]}, {parts[index - 1]}"
    return None


def review_texts(business):
    """Reviews that have text: the star rating and the text, shortened."""
    kept = []
    for review in business.get("reviews") or []:
        text = (review.get("text") or "").strip()
        if text:
            kept.append(
                {"rating": review.get("rating"), "text": text[:MAX_REVIEW_CHARS]}
            )
    return kept[:MAX_REVIEWS]


def place_record(business):
    """One place. Empty fields are left out so the model sees only what exists."""
    distance = business.get("distance_from_site_m")
    record = {
        "id": business.get("place_id"),
        "name": business.get("name"),
        "price_level": business.get("price_level"),
        "rating": business.get("rating"),
        "review_count": business.get("review_count"),
        "distance_km": round(distance / 1000, 1) if distance is not None else None,
        "area": area_of(business.get("address")),
        "reviews": review_texts(business),
    }
    return {k: v for k, v in record.items() if v not in (None, [])}


def build_input(results, site_id, site_name=None):
    """The model's input from the competitors result, as the step returns it (a dict with
    `businesses`, `search_radius_m` and `summaries`). Nothing is read from files here."""
    businesses = results["businesses"]

    groups = {}
    for business in businesses:
        kind = business.get("primary_type") or "unknown"
        groups.setdefault(kind, []).append(place_record(business))
    for places in groups.values():
        places.sort(key=lambda p: p.get("distance_km", 999))

    return {
        "site_id": site_id,
        "site_name": site_name,
        "search_radius_m": results.get("search_radius_m"),
        "business_types_searched": sorted(
            {s.get("business_type") for s in results.get("summaries", [])} - {None}
        ),
        "data_quality": {
            "places": len(businesses),
            "with_price_level": sum(1 for b in businesses if b.get("price_level")),
            "with_rating": sum(1 for b in businesses if b.get("rating") is not None),
            "with_review_text": sum(1 for b in businesses if review_texts(b)),
            "note": "price_level is Google's coarse level and is often empty.",
        },
        "places_by_type": dict(sorted(groups.items(), key=lambda kv: -len(kv[1]))),
    }


def from_files(run_path, summary_path=None):
    """The same input from a saved competitors run (and its summary file, for the site name)."""
    run = json.loads(Path(run_path).read_text(encoding="utf-8"))
    site_name = None
    if summary_path:
        summary_file = json.loads(Path(summary_path).read_text(encoding="utf-8"))
        site_name = summary_file.get("metadata", {}).get("site_name")
    return build_input(run["output"]["results"], run.get("site_id"), site_name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_file", type=Path)
    parser.add_argument("summary_file", type=Path, nargs="?")
    arguments = parser.parse_args()

    data = from_files(arguments.run_file, arguments.summary_file)
    OUT_FOLDER.mkdir(exist_ok=True)
    out_file = OUT_FOLDER / f"{data['site_id']}.json"
    text = json.dumps(data, ensure_ascii=False, indent=2)
    out_file.write_text(text, encoding="utf-8")
    print(f"Saved {out_file}")
    print(json.dumps(data["data_quality"], ensure_ascii=False, indent=2))
