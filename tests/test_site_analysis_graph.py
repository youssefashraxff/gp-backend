from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.phases.research.site import site_analysis
from app.shared.hitl import InMemoryExpertAnswerStore
from app.shared.schemas_generated.escalation_schema import Escalation

SITE = {"name": "Test", "lat": 30.3, "lng": 31.5}
CONCEPT = "c-1"
# get_sun is the only tool called: 2 always-asked + 3 skipped tools = 5 questions
FIELDS = ["zoning", "plot_boundary", "access_roads", "terrain", "drive_times"]


class FakeModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def sun_only_model() -> FakeModel:
    call = {"name": "get_sun", "args": {}, "id": "1"}
    return FakeModel(
        messages=iter(
            [
                AIMessage(content="", tool_calls=[call]),
                AIMessage(content="- Sun data. [F1, F2]"),
            ]
        )
    )


def config(thread: str = "t1") -> RunnableConfig:
    return {"configurable": {"thread_id": thread}}


async def run_answering(graph, cfg, answers: dict[str, str]) -> tuple[dict, list[dict]]:
    """Start the graph, then answer every pause from `answers` (by field)."""
    asked = []
    out = await graph.ainvoke({"site": SITE, "concept_id": CONCEPT}, cfg)
    while out.get("__interrupt__"):
        esc = out["__interrupt__"][0].value
        asked.append(esc)
        field = esc["escalation_id"].rsplit(":", 1)[1]
        out = await graph.ainvoke(Command(resume=answers[field]), cfg)
    return out, asked


async def test_model_chooses_tools_and_skipped_ones_escalate():
    graph = site_analysis.build_site_graph(sun_only_model(), checkpointer=InMemorySaver())

    out = await graph.ainvoke({"site": SITE, "concept_id": CONCEPT}, config())

    assert out["tools_chosen"] == ["get_sun"]
    assert len(out["facts"]) == 2
    assert [e["field"] for e in out["escalations"]] == FIELDS
    assert out["checks"]["passed"]
    # every question went through should_escalate() and was logged
    assert [row["field"] for row in out["escalation_log"]] == FIELDS
    assert all(row["action"] == "ask_human" for row in out["escalation_log"])
    # the graph is paused on the first question
    assert len(out["__interrupt__"]) == 1


async def test_pause_payload_is_a_valid_escalation():
    graph = site_analysis.build_site_graph(sun_only_model(), checkpointer=InMemorySaver())

    out = await graph.ainvoke({"site": SITE, "concept_id": CONCEPT}, config())
    esc = Escalation.model_validate(out["__interrupt__"][0].value)

    assert esc.escalation_id == f"{CONCEPT}:research:site_analysis:zoning"
    assert esc.agent == "site_analysis"
    assert esc.question == "What is the zoning / permitted use of this plot?"
    assert 2 <= len(esc.choices) <= 4
    assert len(esc.context) == 2  # the sun facts found so far, with their sources
    assert esc.status == "open"


async def test_answers_resume_one_by_one_and_become_expert_facts():
    store = InMemoryExpertAnswerStore()
    model = sun_only_model()
    graph = site_analysis.build_site_graph(model, store=store, checkpointer=InMemorySaver())
    answers = {f: f"answer for {f}" for f in FIELDS}

    out, asked = await run_answering(graph, config(), answers)

    assert [e["escalation_id"].rsplit(":", 1)[1] for e in asked] == FIELDS
    assert "__interrupt__" not in out and out["to_ask"] == []
    expert = [f for f in out["facts"] if f["type"] == "expert"]
    assert [f["value"] for f in expert] == list(answers.values())
    assert expert[0]["evidence"]["source"] == f"{CONCEPT}:research:site_analysis:zoning"
    assert [a["status"] for a in out["expert_answers"]] == ["answered"] * 5
    assert out["summary"] == "- Sun data. [F1, F2]"  # analyse was not re-run on resume
    saved = store.get(CONCEPT, "zoning")
    assert saved is not None and saved.value == "answer for zoning"


async def test_stored_answers_are_reused_without_asking():
    store = InMemoryExpertAnswerStore()
    for f in FIELDS:
        store.save_answer(CONCEPT, f, f"known {f}", escalation_id=f"old-{f}")
    graph = site_analysis.build_site_graph(
        sun_only_model(), store=store, checkpointer=InMemorySaver()
    )

    out = await graph.ainvoke({"site": SITE, "concept_id": CONCEPT}, config())

    assert "__interrupt__" not in out
    assert all(row["action"] == "proceed" for row in out["escalation_log"])
    expert = [f for f in out["facts"] if f["type"] == "expert"]
    assert [f["evidence"]["source"] for f in expert] == [f"old-{f}" for f in FIELDS]


async def test_empty_answer_is_rejected():
    graph = site_analysis.build_site_graph(sun_only_model(), checkpointer=InMemorySaver())
    await graph.ainvoke({"site": SITE, "concept_id": CONCEPT}, config())

    try:
        await graph.ainvoke(Command(resume="   "), config())
    except ValueError as exc:
        assert "non-empty" in str(exc)
    else:
        raise AssertionError("an empty answer must not be accepted")
