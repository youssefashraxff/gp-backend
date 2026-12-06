from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from app.phases.research.agents.site import site_analysis


class FakeModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


async def test_model_chooses_tools_and_skipped_ones_escalate():
    call = {"name": "get_sun", "args": {}, "id": "1"}
    model = FakeModel(messages=iter([
        AIMessage(content="", tool_calls=[call]),
        AIMessage(content="- Sun data. [F1, F2]"),
    ]))
    site = {"name": "Test", "lat": 30.3, "lng": 31.5}

    out = await site_analysis.build_site_graph(model).ainvoke({"site": site})

    assert out["tools_chosen"] == ["get_sun"]
    assert len(out["facts"]) == 2
    assert len(out["escalations"]) == 5
    assert out["checks"]["passed"]
