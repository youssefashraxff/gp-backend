"""A fake chat model for the site agent: calls get_sun (no network), then writes the summaries."""

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

SITE = {"name": "Test", "lat": 30.3, "lng": 31.5}
CONCEPT = "c-1"
# get_sun is the only tool called: 2 always-asked + 3 skipped tools = 5 questions
FIELDS = ["zoning", "plot_boundary", "access_roads", "terrain", "drive_times"]


class FakeModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


DRAFT = "- Sun data. [F1, F2]\n? Zoning and permitted use are not known."
# F1-F2 are the sun facts, F3-F7 the five expert answers
FINAL = "- Sun data. [F1, F2]\n- The expert confirmed the zoning. [F3]"


class RecordingModel(FakeModel):
    """Also keeps every prompt it received, so a test can read what the model was given."""

    prompts: list = []

    def _generate(self, messages, *args, **kwargs):
        self.prompts.append(messages)
        return super()._generate(messages, *args, **kwargs)


def sun_only_model() -> RecordingModel:
    """Calls get_sun, writes the draft summary, then (after the answers) the final one.
    Exactly three replies: if `analyse` ran again on resume, the model would run out."""
    call = {"name": "get_sun", "args": {}, "id": "1"}
    return RecordingModel(
        messages=iter(
            [
                AIMessage(content="", tool_calls=[call]),
                AIMessage(content=DRAFT),
                AIMessage(content=FINAL),
            ]
        ),
        prompts=[],
    )
