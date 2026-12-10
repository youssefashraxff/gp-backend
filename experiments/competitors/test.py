
import argparse
import asyncio
import json
from datetime import datetime
from pathlib import Path

from app.shared.llm import openrouter
from app.phases.research.competitor.competitor_analysis import (
    create_competitor_analysis,
)


async def main(input_file: Path) -> None:
    data = json.loads(input_file.read_text(encoding="utf-8"))

    site = {
        "name": data.get("name", "Test site"),
        "lat": data["lat"],
        "lng": data["lng"],
    }

    business_types = data.get("business_types", [])

    llm = openrouter("openai/gpt-oss-120b")

    competitor_agent = create_competitor_analysis(llm)

    print("\nStarting Competitor Analysis...")
    print(f"Site: {site['name']}")
    print(f"Business types: {business_types}")

    result = await competitor_agent({
        "site": site,
        "business_types": business_types,
    })

    output = result["output"].model_dump(mode="json")

    print("\n========== COMPETITOR OUTPUT ==========")
    print(json.dumps(output, indent=2, ensure_ascii=False))

    print("\n========== RUN SUMMARY ==========")
    print(f"Search radius: {result.get('search_radius_m')} m")
    print(f"Discovered businesses: {len(result.get('businesses', []))}")
    print(f"Classifications: {len(result.get('classifications', []))}")
    print(f"Review research: {len(result.get('review_research', []))}")
    print(f"Escalations: {len(result.get('escalations', []))}")

    run_folder = Path("runs/competitor")
    run_folder.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_file = run_folder / f"{input_file.stem}_{timestamp}.json"

    saved_result = {
        key: (
            value.model_dump(mode="json")
            if hasattr(value, "model_dump")
            else value
        )
        for key, value in result.items()
    }

    run_file.write_text(
        json.dumps(saved_result, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    print(f"\nFull run saved to: {run_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "input_file",
        type=Path,
        help="Path to test site JSON",
    )

    args = parser.parse_args()
    asyncio.run(main(args.input_file))
