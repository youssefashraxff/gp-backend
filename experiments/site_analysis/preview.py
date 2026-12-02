"""Print the facts and questions for one site. Calls no model and saves nothing, so use it
while you are still fixing the data.

    python -m experiments.site_analysis.preview site_01
"""

import asyncio
import sys

from experiments.shared.runner import load_site
from experiments.site_analysis.checks import numbered
from experiments.site_analysis.facts import collect


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]  # Arabic names
    site = load_site(sys.argv[1] if len(sys.argv) > 1 else "site_01")
    facts, escalations, log = asyncio.run(collect(site))
    print(f"{site['name']}\n\nFACTS")
    for fact_id, claim in numbered(facts).items():
        print(f"  {fact_id}: {claim}")
    print("\nQUESTIONS FOR THE EXPERT")
    for e in escalations:
        print(f"  - {e['question']}  ({e['reason']})")
    print("\nTOOL CALLS")
    for entry in log:
        print(f"  {entry['tool']}: {entry['status']}")


if __name__ == "__main__":
    main()
