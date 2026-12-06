"""Run the site analysis agent on a test site file and save the run.

Usage (from the gp-backend root folder):
    python -m scripts.try_site_agent experiments/test_sites/site_01.json
"""

import argparse
import asyncio
import json
from datetime import datetime
from pathlib import Path

from app.phases.research.agents.site.site_analysis import build_site_graph


async def main(input_file: Path) -> None:
    data = json.loads(input_file.read_text(encoding="utf-8"))
    site = data.get("site", data)  # market input shape, or a flat test site file
    started_at = datetime.now()
    result = await build_site_graph().ainvoke({"site": site})

    run_folder = Path("runs") / "site"
    run_folder.mkdir(parents=True, exist_ok=True)
    run_file = run_folder / f"{input_file.stem}_{started_at.strftime('%Y-%m-%d_%H-%M-%S')}.json"
    run_file.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print(result["summary"])
    print(f"\nRun saved to {run_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input_file", type=Path, help="Test site JSON file")
    asyncio.run(main(parser.parse_args().input_file))
