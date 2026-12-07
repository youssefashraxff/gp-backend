"""Site analysis experiment (plan X1, spec section 6.1), agent pattern.

The model chooses which tools to call (see agent.py).

Run:  python -m experiments.site_analysis.run --site site_01 --prompt v4 \
          --model gemini-3.5-flash-lite
"""

from typing import Any

from experiments.shared.runner import RunConfig, main
from experiments.site_analysis.agent import run_agent

AGENT = "site_analysis"


def run(site: dict[str, Any], config: RunConfig) -> dict[str, Any]:
    if config.pattern not in ("", "agent"):
        raise ValueError(f"unknown pattern '{config.pattern}'. Only 'agent' is supported")
    config.pattern = "agent"  # so the saved run and results.csv say what really ran
    return run_agent(site, config)


if __name__ == "__main__":
    main(AGENT, run)
