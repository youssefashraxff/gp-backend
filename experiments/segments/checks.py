"""Code checks on the model's answer. No model here."""

import re

NUMBER_FIELDS = [
    "price_total",
    "price_per_m2",
    "down_payment",
    "instalment_years",
    "instalment_amount",
    "size",
]
TEXT_FIELDS = ["area", "compound", "description", "finishing", "amenities", "interest"]
FIELDS = NUMBER_FIELDS + TEXT_FIELDS
PROJECT_FIELDS = [
    "down_payment",
    "instalment_years",
    "instalment_amount",
    "finishing",
    "amenities",
    "interest",
]


def flat(text):
    """Lower case, no commas or spaces: '3,008,320 EGP' and '3008320 egp' compare equal."""
    return str(text).lower().replace(",", "").replace(" ", "")


NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
PERIODS = ("month", "quarter", "year")


def numbers(text):
    """The numbers written in `text`, without commas: '3,008,320 EGP' gives {'3008320'}."""
    return {n.replace(",", "").rstrip(".") for n in NUMBER.findall(str(text))}


def field_ok(field, known, number):
    """A field counts only if what it says is in the fact it cites.
    Text field: its words appear as written in the fact.
    Number field: it holds a number, and every number in it is a number of the fact. The
    model may word it differently ("18,000 EGP per month" for "monthly installment of only
    18,000 EGP"), but it cannot give a number the fact does not have. If the value names a
    period (month, quarter, year) the fact must not name only other periods."""
    if not isinstance(field, dict) or not field.get("value"):
        return False
    value = str(field["value"])
    claim = known.get(field.get("id"), {}).get("claim", "")
    if not number:
        return flat(value) in flat(claim)
    given = numbers(value)
    if not given or not given <= numbers(claim):
        return False
    wanted = {p for p in PERIODS if p in value.lower()}
    present = {p for p in PERIODS if p in claim.lower()}
    return not (wanted and present and not wanted & present)


def title_of(fact):
    return fact["claim"].split(": ", 1)[0]


def check(answer, known, site_name):
    records, dropped = [], []
    coverage = dict.fromkeys(FIELDS, 0)
    for listing in answer.get("listings", []):
        record = {
            "kind": listing.get("kind"),
            "property_type": listing.get("property_type"),
            "date": listing.get("date"),
        }
        for name in FIELDS:
            ok = field_ok(listing.get(name), known, name in NUMBER_FIELDS)
            record[name] = listing[name] if ok else None
        # A unit record needs a sale or rent label and a valid price or instalment. A project
        # record has a valid compound name and at least one valid detail about it.
        main = next(
            (record[n] for n in ("price_total", "price_per_m2", "instalment_amount") if record[n]),
            None,
        )
        details = [record[n] for n in PROJECT_FIELDS if record[n]]
        project = main is None and record["compound"] and details
        if record["kind"] not in ("sale", "rent") or not (main or project):
            dropped.append(listing)
            continue
        record["record_type"] = "project" if project else "unit"
        for name in FIELDS:
            coverage[name] += record[name] is not None
        first = main or record["compound"]
        fact = known[first["id"]]
        records.append(
            {
                "claim": f"{record['kind']} {record['record_type']} "
                f"{record['property_type'] or 'unknown type'}: "
                f"{first['value']} {first.get('unit') or ''}".strip(),
                "value": {**record, "title": title_of(fact), "source": fact["source"]},
                "type": "retrieved",
                "evidence": {k: fact[k] for k in ("source", "retrieved_at")},
            }
        )
    questions, vague = [], []
    for q in answer.get("escalations", []):
        fact = known.get(q.get("id"))
        if not fact:
            vague.append(q)  # a question that names no fact cannot be answered
            continue
        questions.append(
            {
                **q,
                "about": {"title": title_of(fact), "text": fact["claim"], "source": fact["source"]},
            }
        )
    if not records:
        questions.append(
            {
                "question": f"No sourced housing price or rent was found for {site_name}. "
                "Which range should be used?",
                "reason": "no source",
                "choices": ["I will give the prices", "A field check is needed"],
            }
        )
    return {
        "facts": records,
        "escalations": questions,
        "summary": answer.get("summary", ""),
        "field_coverage": {"records": len(records), **coverage},
        "dropped": dropped,
        "vague_questions_removed": vague,
    }
