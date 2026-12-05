import json

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from experiments.shared.llm import LLMReply
from experiments.site_analysis import grid, judge


class FakeModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def build_model(name):
    if name == "bad/model":
        raise RuntimeError("no such model")
    call = {"name": "get_sun", "args": {}, "id": "1"}
    return FakeModel(
        messages=iter([AIMessage(content="", tool_calls=[call]), AIMessage(content="- Sun fact. [F1]")])
    )


async def fake_tool(name, site, tools):
    return [{"claim": f"{name} fact", "value": {}}], []


def fake_llm(model, system, user):
    data = json.loads(user)
    if system == judge.ATOMS_PROMPT:
        body = {"atoms": [{"fact": i, "text": t} for i, t in data["facts"].items()]}
    elif system == judge.CLAIMS_PROMPT:
        body = {
            "claims": [{"line": 1, "claim": "sun", "label": "supported"}],
            "actual": [{"id": i, "found": "sun" in t} for i, t in data["actual_facts"].items()],
            "questions": [{"id": i, "covered": False} for i in data["questions"]],
            "bad_unknown_lines": [],
        }
    else:
        body = {"reason": "ok", "score": 3}
    return LLMReply(json.dumps(body), model, 0, 0, 0.0, 0.0)


def test_grid_builds_a_table_and_resumes(tmp_path):
    args = grid.parse(
        [
        "--name", "t",
        "--sites", "site_01",
        "--models", "a/one", "bad/model",
        "--prompts", "v1", "v3",
        "--repeats", "2",
        "--judge-model", "fake/judge",
    ])
    
    table = grid.grid(args, tmp_path, build_model, fake_llm, fake_tool)
    good = [r for r in table if r["model"] == "a/one"]
    assert [r["runs"] for r in good] == [2, 2]
    # one tool of four was called, so recall counts the three skipped ones
    assert good[0]["precision"] == 1.0 and good[0]["recall"] == 0.25
    assert [r["failed"] for r in table if r["model"] == "bad/model"] == [2, 2]
    folder = tmp_path / "site_analysis" / "grid" / "t"
    assert (folder / "table.md").exists()
    assert len(list((folder / "judge_atoms").glob("*.json"))) == 1
    grid.grid(args, tmp_path, build_model, fake_llm, fake_tool)
    assert len(list((folder / "runs").glob("*.json"))) == 4