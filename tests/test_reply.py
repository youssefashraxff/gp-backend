"""Each agent's result as a chat reply (reply.py): checked by code, never adds a number."""

from langchain_core.messages import AIMessage

from app.phases.research.reply import numbers_ok, plain_reply, scrub, write_reply

EV = {
    "fact_type": "retrieved",
    "source": {"kind": "url", "ref": "https://x"},
    "retrieved_at": "2026-12-12T00:00:00Z",
}
MARKET = {
    "summary": "Office rents rose (F1, F3). Demand is strong.",
    "facts": [
        {"label": "Office rent", "value": 1200, "unit": "EGP/m2", "evidence": EV},
        {"label": "Vacancy", "value": "8%", "evidence": EV},
    ],
}


class Model:
    def __init__(self, text: str) -> None:
        self.text = text

    async def ainvoke(self, messages):
        return AIMessage(content=self.text)


def test_scrub_removes_internal_ids() -> None:
    assert scrub("Rents rose (F1, F3). Near P126 and Q2.") == "Rents rose. Near and ."


def test_numbers_must_come_from_the_result() -> None:
    assert numbers_ok("- Rent is 1,200 EGP [1]", "Office rent: 1200")
    assert not numbers_ok("- Rent is 1,500 EGP [1]", "Office rent: 1200")
    # A fact reference is not a number the reply states.
    assert not numbers_ok("- 2 malls [1]", "[2] Vacancy")


async def test_a_good_reply_is_kept() -> None:
    text = "Rents are high.\n\n**Offices**\n- Rent is 1,200 EGP/m2 [1]\n  - Vacancy 8% [2]"
    assert await write_reply("market", MARKET, Model(text)) == text


async def test_an_invented_number_or_reference_falls_back_to_code() -> None:
    bad_number = await write_reply("market", MARKET, Model("- Rent is 900 EGP [1]"))
    bad_ref = await write_reply("market", MARKET, Model("- Rent is high [7]"))
    assert bad_number == bad_ref == plain_reply("market", MARKET)
    assert "F1" not in bad_number and "- Office rent: 1200 EGP/m2 [1]" in bad_number


async def test_ids_in_the_reply_are_removed() -> None:
    reply = await write_reply("market", MARKET, Model("- Rents rose (F1, F3) [1]"))
    assert reply == "- Rents rose [1]"


def test_a_count_table_reads_as_words() -> None:
    from app.phases.research.reply import fact_line

    radius = {"label": "Search radius", "value": 7000, "unit": "m", "evidence": EV}
    counts = {"label": "Places found by category: food 96", "value": {"food": 96}, "evidence": EV}
    assert fact_line(radius) == "Search radius: 7000 m"
    assert fact_line(counts) == "Places found by category: food 96"


async def test_the_result_is_not_changed_and_gap_evidence_counts() -> None:
    gaps = {
        "summary": "Cafe is best.",
        "opportunities": [
            {"business_type": "cafe", "demand": {"score": 4, "evidence": [MARKET["facts"][0]]}}
        ],
    }
    reply = await write_reply("gaps", gaps, Model(""))
    assert gaps["opportunities"][0]["demand"]["evidence"]  # untouched
    assert "- Office rent: 1200 EGP/m2 [1]" in reply


async def test_segments_fall_back_to_the_audience() -> None:
    seg = {
        "audience": {
            "summary": "Young families (P12).",
            "age_groups": [
                {"label": "25-40", "statements": [{"text": "Many young couples (P3, P4)"}]}
            ],
        }
    }
    reply = await write_reply("segments", seg, Model(""))
    assert reply == "Young families.\n\n**Ages**\n- 25-40: Many young couples"


def test_competitors_name_the_busiest_places_per_category() -> None:
    from app.phases.research.graph import competitors_overview

    def found(pid: str, name: str, reviews: int) -> dict:
        value = {
            "place_id": pid,
            "name": name,
            "rating": 4.5,
            "review_count": reviews,
            "distance_from_site_m": 900,
        }
        return {"label": f"Competitor discovered: {name}.", "value": value, "evidence": EV}

    places = [found(f"p{i}", f"Club {i}", i) for i in range(5)]
    result = {
        "facts": places,
        "businesses": [{"place_id": f"p{i}", "category": "sports"} for i in range(5)],
        "search_radius_m": 7000,
    }
    labels = [f["label"] for f in competitors_overview(result)["facts"]]
    assert labels == ["Sports: Club 4", "Sports: Club 3", "Sports: Club 2"]
    first = competitors_overview(result)["facts"][0]
    assert first["value"] == "900 m from the site, rated 4.5 (4 reviews)"
    assert first["evidence"] == EV
