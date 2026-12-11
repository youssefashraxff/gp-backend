import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.phases.research.site import site_analysis
from app.phases.research.site.tools.facts import road_facts
from app.shared.schemas_generated.escalation_schema import Escalation
from app.shared.tools import ToolResult
from tests.site_fakes import CONCEPT, FIELDS, FINAL, SITE, sun_only_model


def config(thread: str = "t1") -> RunnableConfig:
    return {"configurable": {"thread_id": thread}}


def esc_id(field: str) -> str:
    return f"{CONCEPT}:research:site_analysis:{field}"


def resume_all(answers: dict[str, str]) -> Command:
    """The resume value: one answer per escalation id."""
    return Command(
        resume={"answers": [{"escalation_id": esc_id(f), "answer": a} for f, a in answers.items()]}
    )


async def test_model_chooses_tools_and_skipped_ones_escalate():
    graph = site_analysis.build_site_graph(sun_only_model(), checkpointer=InMemorySaver())

    out = await graph.ainvoke({"site": SITE, "concept_id": CONCEPT}, config())

    assert out["tools_chosen"] == ["get_sun"]
    assert len(out["facts"]) == 2
    assert [e["field"] for e in out["escalations"]] == FIELDS
    # ONE pause for all five questions
    assert len(out["__interrupt__"]) == 1


async def test_one_pause_carries_every_question_as_a_valid_escalation():
    graph = site_analysis.build_site_graph(sun_only_model(), checkpointer=InMemorySaver())

    out = await graph.ainvoke({"site": SITE, "concept_id": CONCEPT}, config())
    envelope = out["__interrupt__"][0].value

    assert envelope["type"] == "escalations" and envelope["agent"] == "site_analysis"
    assert [item["field"] for item in envelope["escalations"]] == FIELDS
    rows = [Escalation.model_validate(item["escalation"]) for item in envelope["escalations"]]
    zoning = rows[0]
    assert zoning.escalation_id == esc_id("zoning")
    assert zoning.question == "What is the zoning / permitted use of this plot?"
    assert all(2 <= len(r.choices) <= 4 and r.status == "open" for r in rows)
    assert len(zoning.context) == 2  # the sun facts found so far, with their sources


async def test_one_resume_answers_everything_and_rewrites_the_summary():
    model = sun_only_model()
    graph = site_analysis.build_site_graph(model, checkpointer=InMemorySaver())
    answers = {f: f"answer for {f}" for f in FIELDS}

    await graph.ainvoke({"site": SITE, "concept_id": CONCEPT}, config())
    out = await graph.ainvoke(resume_all(answers), config())

    assert "__interrupt__" not in out and out["to_ask"] == []
    expert = [f for f in out["facts"] if f["type"] == "expert"]
    assert [f["value"] for f in expert] == list(answers.values())
    assert expert[0]["evidence"]["source"] == esc_id("zoning")
    # the final summary is rewritten with the answers, and it passes the checks
    assert out["summary"] == FINAL
    assert out["checks"]["passed"]
    final_prompt = model.prompts[-1][-1].content
    assert (
        "F3: What is the zoning / permitted use of this plot? Expert answer: answer for zoning"
        in final_prompt
    )
    assert "Still unknown:\n(none)" in final_prompt


async def test_the_result_has_the_research_output_shape():
    graph = site_analysis.build_site_graph(sun_only_model(), checkpointer=InMemorySaver())
    await graph.ainvoke({"site": SITE, "concept_id": CONCEPT}, config())
    out = await graph.ainvoke(resume_all({f: "x" for f in FIELDS}), config())

    agent_out = site_analysis.agent_output(out)

    assert agent_out["summary"] == FINAL
    assert len(agent_out["facts"]) == 7  # same order as the F-numbers in the summary
    assert agent_out["facts"][2]["evidence"]["source"] == {
        "kind": "escalation",
        "ref": esc_id("zoning"),
        "title": None,
    }


async def test_stored_answers_are_reused_without_asking():
    def lookup(concept_id: str, field: str) -> dict:
        assert concept_id == CONCEPT
        return {
            "answer": f"known {field}",
            "escalation_id": f"old-{field}",
            "answered_at": "2026-12-01T00:00:00+00:00",
        }

    graph = site_analysis.build_site_graph(
        sun_only_model(), lookup=lookup, checkpointer=InMemorySaver()
    )

    out = await graph.ainvoke({"site": SITE, "concept_id": CONCEPT}, config())

    assert "__interrupt__" not in out
    expert = [f for f in out["facts"] if f["type"] == "expert"]
    assert [f["evidence"]["source"] for f in expert] == [f"old-{f}" for f in FIELDS]
    assert out["summary"] == FINAL  # stored answers also go into the final summary


@pytest.mark.parametrize(
    ("resume", "message"),
    [
        ("Commercial", "answers"),  # not the {"answers": [...]} shape
        ({"answers": [{"escalation_id": esc_id("zoning"), "answer": "  "}]}, "non-empty"),
        ({"answers": [{"escalation_id": "nope", "answer": "x"}]}, "unknown escalation"),
        ({"answers": [{"escalation_id": esc_id("zoning"), "answer": "x"}]}, "No answer for"),
    ],
)
async def test_bad_answers_are_rejected(resume, message):
    graph = site_analysis.build_site_graph(sun_only_model(), checkpointer=InMemorySaver())
    await graph.ainvoke({"site": SITE, "concept_id": CONCEPT}, config())

    with pytest.raises(ValueError, match=message):
        await graph.ainvoke(Command(resume=resume), config())


def test_road_facts_list_main_roads_and_landmarks_by_kind() -> None:
    data = {
        "inside": [],
        "nearest_major_road": None,
        "roads": [],
        "landuse": {},
        "pois": [],
        "main_roads": [{"name": "South 90", "highway": "primary", "distance_m": 300}],
        "landmarks": [
            {"name": "Mivida", "kind": "compound", "distance_m": 1500},
            {"name": "Point 90", "kind": "mall", "distance_m": 4800},
        ],
    }
    res = ToolResult("osm_around", "OSM", {}, "2026-12-11T00:00:00+00:00", "ok", data)
    facts, _ = road_facts(res)
    claims = [f["claim"] for f in facts]
    assert "Main roads within 5 km, closest first: South 90 (primary, 300 m)" in claims
    assert any("compound (1 mapped)" in c and "Mivida (1500 m)" in c for c in claims)
    assert any("mall (1 mapped)" in c and "Point 90 (4800 m)" in c for c in claims)
