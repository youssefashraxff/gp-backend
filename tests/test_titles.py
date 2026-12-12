"""Titles for the chat's list of studies: area + ask, never coordinates."""

from app.api.titles import make_title, short_goal
from app.shared.schemas_generated.concept_schema import Concept


def concept(preferences: str | None = None, name: str | None = None, types=None) -> Concept:
    site = {"lat": 29.98, "lng": 31.53, **({"name": name} if name else {})}
    inp = {"site": site, "business_types": types or []}
    if preferences:
        inp["preferences"] = preferences
    return Concept.model_validate(
        {
            "concept_id": "c",
            "input": inp,
            "status": "created",
            "current_phase": "research",
            "created_at": "2026-12-12T10:00:00Z",
        }
    )


def test_short_goal_drops_coordinates_and_links() -> None:
    assert (
        short_goal("29.9885, 31.5398 best business for this plot") == "Best business for this plot"
    )
    assert short_goal("""29°59'18.6"N 31°32'23.3"E gym or cafe?""") == "Gym or cafe?"
    assert short_goal("https://maps.app.goo.gl/abc what fits here") == "What fits here"
    assert short_goal("what can I open at 30.0074, 31.4913?") == "What can I open?"


def test_short_goal_cuts_long_goals_at_a_word() -> None:
    goal = short_goal(
        "I want to know the best business to open on this empty plot near the ring road"
    )
    assert len(goal) <= 49 and goal.endswith("…") and "  " not in goal


def test_title_is_area_and_ask() -> None:
    assert make_title("New Cairo City", concept("best business")) == "New Cairo City: Best business"
    assert (
        make_title("New Cairo City", concept(types=["gym", "cafe"])) == "New Cairo City: gym, cafe"
    )
    assert (
        make_title(None, concept("best business", name="Ivoire East"))
        == "Ivoire East: Best business"
    )
    assert make_title(None, concept()) == "Pinned site"
