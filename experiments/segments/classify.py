"""Class lean of a segment from the monthly instalments of its sale units. No model here.

The only arithmetic in the agent: monthly instalment / share of income = income needed, then
the income is placed in the categories of class_bands.json. Every instalment comes from the
text of a retrieved fact (its id and link are kept), and the bands from class_bands.json.

Instalments are read from two places, so one model miss does not hide a unit: the records the
model wrote, and the retrieved facts themselves.
"""

import json
import re
import statistics
from pathlib import Path

BANDS = json.loads(
    (Path(__file__).parent / "class_bands.json").read_text(encoding="utf-8")
)
MIN_UNITS = (
    3  # below this many sale units with a monthly instalment the answer is "unknown"
)
MIN_PRICE = 100_000  # a number this large in a fact may be a price (EGP)
MIN_MONTHLY = 1_000  # a monthly instalment below this is a misread ("monthly 10% down", "monthly 1 bedroom")
MAX_TOTAL_VS_PRICE = 2  # a plan may add interest, but not more than double the price

NUM = r"(\d[\d,]*(?:\.\d+)?)\s*(k|thousand)?"
# "32K monthly", "102,462EGP/month", "139,616 quarterly", "1,200,000 per year"
AFTER = re.compile(
    NUM
    + r"\s*(?:egp|pounds?|le)?\s*"
    + r"(?:(?:/|per|a|each)\s*(month|quarter|year)|(monthly|quarterly|yearly|annually))",
    re.I,
)
# "monthly installment of only 18,000 EGP", "lowest monthly installment (18,007 EGP)"
BEFORE = re.compile(
    r"monthly\s*(?:installments?|instalments?|payments?)?\s*"
    r"(?:(?:of|starting at|starting from|from|only|:|\()\s*)*(?:egp|le)?\s*" + NUM,
    re.I,
)
# "starting at 9,750", "from 9,750", "lowest monthly installment": a minimum, not one unit's
# figure. "only" is just wording ("monthly installment of only 18,000"), so it is not here.
LOW_OFFER = re.compile(r"starting|starts?|\bfrom\b|lowest", re.I)
RENT = re.compile(r"\brent(al|ing)?\b|إيجار", re.I)
INSTALMENT = re.compile(r"install?ment|instal|تقسيط|قسط", re.I)
PERIOD_DIVISOR = {"month": 1, "quarter": 3, "year": 12}
WORD_PERIOD = {
    "monthly": "month",
    "quarterly": "quarter",
    "yearly": "year",
    "annually": "year",
}
GENERIC_WORDS = {
    "new",
    "city",
    "district",
    "el",
    "al",
    "the",
    "of",
    "and",
    "compound",
    "area",
}


def cut_off(digits, text, end):
    """Is the number that ends at `end` in `text` cut short? A snippet that stops in the middle
    of a figure ("from EGP 10, ...", "from EGP 10...", or a value that ends "EGP 10,") shows
    only part of it. Such a number is not read: guessing the rest would be an estimate."""
    rest = text[end:]
    if re.match(r"\s*(\.\.\.|…)", rest):
        return True
    return digits.endswith(",") and not rest.strip()


def to_number(digits, kilo):
    return float(digits.replace(",", "")) * (1000 if kilo else 1)


YEARS = re.compile(r"(\d+(?:\.\d+)?)\s*[- ]?\s*(years?|yrs?|months?|سنوات|سنة)", re.I)
MAX_PLAN_YEARS = 30
# "delivered in 3 years", "handover within 2 years": time to delivery, not a payment plan
DELIVERY = re.compile(
    r"deliver|handover|hand over|receiv|ready in|completion|within|built", re.I
)


DOWN_PAYMENT = re.compile(r"down\s*payment|deposit|مقدم", re.I)


def price_numbers(text):
    """Numbers in `text` that may be a price: large, and not an instalment amount or a down
    payment (those would make the check pass or fail for the wrong reason)."""
    skip = [m.span() for m in AFTER.finditer(text)] + [
        m.span() for m in BEFORE.finditer(text)
    ]
    skip += [(m.end(), m.end() + 25) for m in DOWN_PAYMENT.finditer(text)]
    prices = []
    for m in re.finditer(NUM, text):
        inside = any(start <= m.start() < end for start, end in skip)
        value = to_number(m.group(1), m.group(2))
        if not inside and value >= MIN_PRICE and not cut_off(m.group(1), text, m.end()):
            prices.append(value)
    return prices


def total_check(amount, years, text):
    """Is the monthly amount possible next to the prices written in the same text?
    Over the whole plan it must not come to more than MAX_TOTAL_VS_PRICE times the largest price
    in the text. Otherwise it is probably not a monthly instalment (for example the amount left
    after the down payment, written next to the word monthly).
    Returns "ok", "too large", "no plan length to check" or "no price to check against"."""
    if not years:
        return "no plan length to check"
    prices = price_numbers(text)
    if not prices:
        return "no price to check against"
    return (
        "too large" if amount * years * 12 > MAX_TOTAL_VS_PRICE * max(prices) else "ok"
    )


def plan_years(text):
    """Every plan length written in `text`, in years: '7 years' gives 7, '96 months' gives 8."""
    found = []
    for m in YEARS.finditer(text):
        number = float(m.group(1))
        years = number / 12 if m.group(2).lower().startswith("month") else number
        before = text[max(0, m.start() - 30) : m.start()]
        if 0 < years <= MAX_PLAN_YEARS and not DELIVERY.search(before):
            found.append((years, m.start()))
    return found


def monthly_amounts(text):
    """Every monthly instalment written in `text`, as dicts with the amount per month,
    whether it is a lowest offer, and where it ends in the text. Quarterly and yearly amounts
    are used only when the text gives no monthly one, so the same unit is not counted twice
    ("46,538 monthly or 139,616 quarterly")."""
    found = {"month": [], "quarter": [], "year": []}
    for m in AFTER.finditer(text):
        if cut_off(m.group(1), text, m.start(1) + len(m.group(1))):
            continue
        period = (m.group(3) or WORD_PERIOD[m.group(4).lower()]).lower()
        low = bool(LOW_OFFER.search(text[max(0, m.start() - 25) : m.end()]))
        found[period].append((to_number(m.group(1), m.group(2)), low, m.end()))
    for m in BEFORE.finditer(text):
        if cut_off(m.group(1), text, m.end()):
            continue
        low = bool(LOW_OFFER.search(text[max(0, m.start() - 25) : m.end()]))
        found["month"].append((to_number(m.group(1), m.group(2)), low, m.end()))
    for period in ("month", "quarter", "year"):
        kept = [
            {"amount": a / PERIOD_DIVISOR[period], "low": low, "end": end}
            for a, low, end in found[period]
            if a / PERIOD_DIVISOR[period] >= MIN_MONTHLY
        ]
        if kept:
            return kept
    return []


def monthly_amount(text):
    """The first monthly instalment in `text`, or None."""
    amounts = monthly_amounts(text)
    return amounts[0]["amount"] if amounts else None


def years_for(text, item):
    """The plan length that belongs to one instalment of a fact: the one written right after
    it ('32,010 monthly / 7 years'); else the only plan length of the fact; else None."""
    lengths = plan_years(text)
    after = [y for y, pos in lengths if 0 <= pos - item["end"] <= 40]
    if after:
        return after[0]
    distinct = {y for y, _ in lengths}
    return distinct.pop() if len(distinct) == 1 else None


def confidence_of(category_ids):
    """High if lowest and highest units are in the same category, medium if
    1-2 categories apart, low if 3-4 apart."""
    order = [c["id"] for c in BANDS["categories"]]
    steps = order.index(category_ids["high"]) - order.index(category_ids["low"])
    if steps == 0:
        return "high"
    return "medium" if steps <= 2 else "low"


def category_of(income):
    for category in BANDS["categories"]:
        top = category["monthly_net_income_egp"]["max"]
        if top is None or income < top:
            return category
    return BANDS["categories"][-1]


def area_words(area):
    """The words of the area name that identify it: 'New Obour City' gives {'obour'}."""
    words = re.findall(r"[a-z؀-ۿ]+", area.lower())
    return {w for w in words if w not in GENERIC_WORDS and len(w) > 2}


def about_area(fact, words):
    text = f"{fact['claim']} {fact['source']}".lower()
    return not words or any(w in text for w in words)


def price_of(field):
    """The total price written in a record's price_total field, or None. A number cut short or
    below MIN_PRICE is not a price."""
    text = str(field["value"]) if field else ""
    for m in re.finditer(NUM, text):
        value = to_number(m.group(1), m.group(2))
        if value >= MIN_PRICE and not cut_off(m.group(1), text, m.end()):
            return value
    return None


def price_check(records, reference, share):
    """A second reading of the class from total prices, with no new assumption:
        income needed = total price / (reference plan years x 12) / housing share
    It spreads the whole price over the reference plan and ignores the down payment, so it
    reads a little high. Each (source, price) counts once. Needs MIN_UNITS prices."""
    prices = {}
    for record in records:
        value = record["value"]
        if value.get("kind") != "sale" or value.get("record_type") != "unit":
            continue
        price = price_of(value.get("price_total"))
        if price:
            prices[(value.get("source"), round(price))] = price
    result = {"records_used": len(prices), "min_records": MIN_UNITS, "class": None}
    if len(prices) < MIN_UNITS:
        return result
    incomes = [p / (reference * 12) / share for p in prices.values()]
    low, median, high = min(incomes), statistics.median(incomes), max(incomes)
    pick = category_of(median)
    return {
        **result,
        "income_needed_monthly_egp": {
            "low": round(low),
            "median": round(median),
            "high": round(high),
        },
        "category_ids": {
            "low": category_of(low)["id"],
            "median": pick["id"],
            "high": category_of(high)["id"],
        },
        "class": {"id": pick["id"], "working_name": pick["working_name"]},
        "note": "total price over the reference plan; ignores the down payment, so it reads a little high",
    }


def lower_confidence(confidence):
    """One step down: high to medium, medium to low. Low and unknown stay."""
    return {"high": "medium", "medium": "low"}.get(confidence, confidence)


def collect_units(records, known, area):
    """{(source, rounded amount): unit} from the model's records and from the facts."""
    units, words = {}, area_words(area)

    def add(item, years, fact_id, origin, price_text=""):
        fact = known.get(fact_id)
        text = (fact["claim"] if fact else "") + " " + price_text
        key = (fact["source"] if fact else fact_id, round(item["amount"]))
        unit = units.setdefault(
            key,
            {
                "monthly_advertised_egp": item["amount"],
                "plan_years": None,
                "lowest_offer": item["low"],
                "fact_id": fact_id,
                "source": fact["source"] if fact else None,
                "from": origin,
                "total_check": total_check(item["amount"], years, text),
            },
        )
        if unit["plan_years"] is None and years:
            unit["plan_years"] = years
            unit["total_check"] = total_check(item["amount"], years, text)

    for record in records:  # what the model wrote and the checks accepted
        value = record["value"]
        field = value.get("instalment_amount")
        if (
            value.get("kind") != "sale"
            or value.get("record_type") != "unit"
            or not field
        ):
            continue
        written = value.get("instalment_years")
        lengths = plan_years(str(written["value"])) if written else []
        for item in monthly_amounts(str(field["value"])):
            years = lengths[0][0] if lengths else years_for(str(field["value"]), item)
            price = value.get("price_total")
            add(
                item, years, field["id"], "record", str(price["value"]) if price else ""
            )
    for (
        fact_id,
        fact,
    ) in known.items():  # what the facts say, whether or not the model used it
        text = fact["claim"]
        if RENT.search(text) and not INSTALMENT.search(text):
            continue
        if not about_area(fact, words):
            continue
        for item in monthly_amounts(text):
            add(item, years_for(text, item), fact_id, "fact")
    return list(units.values())


def classify(records, known, area):
    """records: the output `facts`; known: the retrieved facts; area: the area searched.

    The class comes from the standard instalment: every advertised monthly amount brought to
    one reference plan length, the median of all plan lengths found for the area (units and
    projects, so a few short plans do not set it). A short plan
    makes the monthly amount large for the same unit, and this removes that effect.
        standard monthly = advertised monthly x plan years / reference years
    This holds for interest-free plans (the amount to repay stays the same).
    """
    share = BANDS["chosen_housing_share"]["value"]
    units = collect_units(records, known, area)
    too_large = [u for u in units if u["total_check"] == "too large"]
    candidates = [
        u for u in units if not u["lowest_offer"] and u["total_check"] != "too large"
    ]
    with_years = [u for u in candidates if u["plan_years"]]
    result = {
        "units_found": len(units),
        "units_lowest_offer_excluded": sum(1 for u in units if u["lowest_offer"]),
        "units_rejected_total_over_price": len(too_large),
        "units_without_plan_years": len(candidates) - len(with_years),
        "units_used": len(with_years),
        "min_units": MIN_UNITS,
        "housing_share": share,
        "category_names_are_placeholders": True,
    }
    project_years = []
    for record in records:
        value = record["value"]
        field = value.get("instalment_years")
        if (
            value.get("record_type") == "project"
            and field
            and plan_years(str(field["value"]))
        ):
            project_years.append(plan_years(str(field["value"]))[0][0])
    all_years = [u["plan_years"] for u in with_years] + project_years
    reference = statistics.median(all_years) if len(all_years) >= MIN_UNITS else None
    result["reference_plan_years"] = reference
    result["plan_lengths_seen"] = {
        "units": len(with_years),
        "projects": len(project_years),
    }
    for unit in units:
        usable = (
            not unit["lowest_offer"]
            and unit["total_check"] != "too large"
            and unit["plan_years"]
            and reference
        )
        unit["monthly_standard_egp"] = (
            round(unit["monthly_advertised_egp"] * unit["plan_years"] / reference)
            if usable
            else None
        )
    result["units"] = sorted(units, key=lambda u: u["monthly_advertised_egp"])
    if len(with_years) < MIN_UNITS or reference is None:
        return {**result, "class": None, "confidence": "unknown"}

    def summary(values):
        low, median, high = min(values), statistics.median(values), max(values)
        needed = {"low": low / share, "median": median / share, "high": high / share}
        return {
            "monthly_egp": {
                "low": round(low),
                "median": round(median),
                "high": round(high),
            },
            "income_needed_monthly_egp": {k: round(v) for k, v in needed.items()},
            "category_ids": {k: category_of(v)["id"] for k, v in needed.items()},
        }

    standard = summary([u["monthly_standard_egp"] for u in with_years])
    advertised = summary([u["monthly_advertised_egp"] for u in with_years])
    spans = sorted(set(standard["category_ids"].values()))
    pick = next(
        c for c in BANDS["categories"] if c["id"] == standard["category_ids"]["median"]
    )
    confidence = confidence_of(standard["category_ids"])
    check_price = price_check(records, reference, share)
    check_price["agrees"] = (
        check_price["class"]["id"] == pick["id"] if check_price["class"] else None
    )
    if check_price["agrees"] is False:  # the two readings disagree: less sure
        confidence = lower_confidence(confidence)
    return {
        **result,
        "class": {"id": pick["id"], "working_name": pick["working_name"]},
        "class_is_from": "standard instalment",
        "also_possible": [c for c in spans if c != pick["id"]],
        "confidence": confidence,
        "confidence_from_instalments": confidence_of(standard["category_ids"]),
        "price_check": check_price,
        "standard": standard,
        "advertised_for_comparison": advertised,
        "boundaries_used": [
            {
                "id": c["id"],
                "range": c["monthly_net_income_egp"],
                "boundary_status": c["boundary_status"],
            }
            for c in BANDS["categories"]
        ],
        "assumptions": [
            "asking-price instalments from developer plans, not paid prices",
            "plans are interest-free, so the amount to repay is the same whatever the plan length",
            "the 50% housing share is an assumption, not a rule for developer plans",
            "income is net monthly income of a family, household size not defined",
        ],
    }
