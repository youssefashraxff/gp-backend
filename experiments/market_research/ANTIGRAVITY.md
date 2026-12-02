# Brief for the Antigravity agent: run the X2 market research comparison

Paste this file into Antigravity (or point the agent at it) from the gp-backend folder.

## Goal

Compare models and prompts for the Market research agent (plan task X2) and produce one
results zip. **Do not choose a winner, and don't change any code.** The decision is made
afterwards from the zip, weighing quality against price.

## Rules

1. Work only in `experiments/market_research/` and `.env`. Don't edit `app/` or other folders.
2. Never edit a prompt file that has already been run. A new idea becomes a new file
   (`prompts/agent_v2.md`, `prompts/synthesis_v2.md`), added to the lists in `suite.json`.
3. Never delete anything in `runs/`, `metrics.csv`, `results.csv` or `search_cache/`.
4. Never print or commit API keys.
5. If a step fails, stop and report the error. Don't work around it by changing the pipeline.

## Steps

1. Set up (once):
   ```bash
   python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
   pip install -e ".[dev]"
   cp .env.example .env   # if .env doesn't exist yet
   ```
   In `.env`, set `SERPER_API_KEY`, `GOOGLE_API_KEY` (Google AI Studio, free tier) and
   `GROQ_API_KEY` (console.groq.com, free plan). Add other keys only for models in suite.json.
2. Check that everything answers:
   ```bash
   python -m experiments.market_research.run_all --check
   ```
   Every line must be ✓. If a model is ✗, report it: don't swap in another model.
3. Run the suite:
   ```bash
   python -m experiments.market_research.run_all
   ```
   Free tiers are rate limited, so this is slow. Waits on HTTP 429 are expected. If it stops
   midway, continue with the remaining steps, e.g. `--steps 2,3,4`.
4. Report back: the path of the zip printed at the end (`bundles/<suite>_<time>.zip`), the
   step 1–3 tables from its `report.md`, and any errors or ✗ lines.

## Round 3 (use this one)

Settings: `experiments/market_research/suites/suite_round3.json` (suite name `x2_suite_3`). Run it
after 10:00 Cairo, when the Gemini free quotas reset, and **run steps 3 and 4 first**, while
the Gemini quota is fresh:

```bash
python -m experiments.market_research.run_all --suite experiments/market_research/suites/suite_round3.json --check
python -m experiments.market_research.run_all --suite experiments/market_research/suites/suite_round3.json --steps 3,4
python -m experiments.market_research.run_all --suite experiments/market_research/suites/suite_round3.json --steps 1,2
```

- Step 3 uses the sources of the newest *successful* gpt-oss-120b run per site, which round 2
  already has, so it doesn't need steps 1–2 first.
- Network drops are retried. Timeouts, rate limits and quota errors are counted in a
  "setup failures" column and left out of the ranking, so they no longer stop the suite.
- `@low` after a model name (e.g. `gemini/gemini-3.8-flash@low`) caps its thinking effort.
- Don't delete the `x2_suite_1` or `x2_suite_2` rows or runs: round 3 has its own name.

## What the steps test (X2 items left)

| Step | Tests | X2 item |
|---|---|---|
| 1 Tool use | each model × agent prompt with a real `web_search` tool | query-writing prompt and model |
| 2 Call limit | the step 1 winner at 4, 6 and 8 calls | the 6-call limit |
| 3 Synthesis | each synthesis model × prompt on identical sources | synthesis prompt + model (its supply facts inform Q9) |
| 4 Judge | optional: checks facts against sources | evidence for the spec 6.2 PR |

## Trying a new prompt (only if asked)

Copy the latest version (`prompts/agent_v1.md` → `prompts/agent_v2.md`), change the copy,
add `"agent_v2"` to `step_1_tool_use.prompts` in suite.json, and run `--steps 1` again.
Old and new runs then sit side by side in the step 1 table.
