"""Print the summary of every setup (newest run each) and save them to summaries.md.

python -m experiments.site_analysis.summaries
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]  # Arabic names
    newest = {}
    # File names start with the time, so a later run replaces an earlier one.
    for path in sorted((HERE / "runs").glob("*.json")):
        saved = json.loads(path.read_text(encoding="utf-8"))
        config = saved["config"]
        setup = (saved["site_id"], config["prompt_version"], config["model"], config["pattern"])
        newest[setup] = saved["output"]

    blocks = []
    for (site, prompt, model, pattern), output in sorted(newest.items()):
        checks = output["checks"]
        info = f"passed: {checks['passed']}, words: {checks['words']}"
        if "tools_chosen" in output:
            info += f", tools: {', '.join(output['tools_chosen']) or 'none'}"
        blocks.append(
            f"## {site} | {prompt} | {model} | {pattern or 'workflow'}\n"
            f"{info}\n\n{output['summary']}\n"
        )

    text = "\n".join(blocks) or "No runs saved yet.\n"
    print(text)
    (HERE / "summaries.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
