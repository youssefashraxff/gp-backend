"""Only the most-reviewed competitors of each business type get web research, so a dense site
doesn't take hours (Ivoire East benchmark, 2026-12-11)."""

from app.phases.research.competitor import reviews


def place(i: int, kind: str | None = "direct", business_type: str = "cafe") -> dict:
    classes = [{"business_type": business_type, "kind": kind}] if kind else []
    return {"place_id": f"p{i}", "review_count": i, "classifications": classes}


def test_top_ten_per_type_by_reviews():
    inventory = [place(i) for i in range(30)] + [
        place(100 + i, business_type="gym") for i in range(3)
    ]
    state = {"inventory": inventory, "businesses": inventory}

    chosen = {b["place_id"] for b in reviews.businesses_to_research(state)}

    assert chosen == {f"p{i}" for i in range(20, 30)} | {"p100", "p101", "p102"}


def test_uncertain_places_are_not_researched():
    inventory = [place(1, kind="uncertain"), place(2)]
    chosen = reviews.businesses_to_research({"inventory": inventory, "businesses": inventory})
    assert [b["place_id"] for b in chosen] == ["p2"]


def test_without_classifications_the_most_reviewed_overall():
    businesses = [place(i, kind=None) for i in range(15)]
    chosen = reviews.businesses_to_research({"inventory": [], "businesses": businesses})
    assert [b["place_id"] for b in chosen] == [f"p{i}" for i in range(14, 4, -1)]
