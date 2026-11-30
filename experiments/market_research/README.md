# X2 Market research: test pipeline

The **search tool is decided** (Serper v5, 3 searches per question, see
[`../tools/web_search/reports/2026-11-28_web_search_decision.md`](../tools/web_search/reports/2026-11-28_web_search_decision.md)).
This folder tests what is left of X2:

| X2 item left | Tested by |
|---|---|
| The prompt that writes the search queries | `prompts/queries_vN.md`, grid `a1` |
| The model that writes them (cheap tier) | grid `a1` |
| The 6-call limit (and plan vs loop) | grid `a2` |
| Synthesis prompt + model (strong tier) | `prompts/synthesis_vN.md`, grid `b1` |
| Q9: does Market research bring supply-side info? | the `supply` group: look at its facts in the `b1` runs, then decide with the Gap owner |
| Spec 6.2 PR | `report.md` + `judge.csv` are the evidence |

## Quickest path: the whole comparison in one command

`suite.json` lists the models and prompts to compare; `run_all.py` runs every step in
order, using each step's winner for the next, and packs everything into one zip:

```bash
python -m experiments.market_research.run_all --check   # keys + one tiny call per model
python -m experiments.market_research.run_all           # steps 1-4, then the zip
```

| Step | Tests | X2 item |
|---|---|---|
| 1 Tool use | each model × agent prompt, real `web_search` tool | query prompt + model |
| 2 Call limit | the step 1 winner at 4 / 6 / 8 calls | the 6-call limit |
| 3 Synthesis | each model × prompt on identical sources | synthesis prompt + model (Q9 from its supply facts) |
| 4 Judge | optional LLM check of facts against sources | evidence for spec 6.2 |

To run it from Antigravity, give the agent [`ANTIGRAVITY.md`](ANTIGRAVITY.md).
The sections below are the same pieces run by hand.

## Start here: how free models use the tool (grid `a0`)

`a0_free_tool_use.json` gives 5 free models a real `web_search` tool (pattern `tools`) and
records how each one uses it. It is search only, so it costs nothing but rate limits:

| Model | Free through | Key |
|---|---|---|
| `gemini/gemini-3.1-flash-lite`, `gemini/gemini-2.5-flash`, `gemini/gemini-4-hydrogen` | Gemini API free tier (Google AI Studio) | `GOOGLE_API_KEY` |
| `groq/openai/gpt-oss-120b`, `groq/openai/gpt-oss-20b` | Groq free plan | `GROQ_API_KEY` |

Optional: `openrouter/<model>:free` models (check openrouter.ai/models?pricing=free for ones
that support tools; don't use `openrouter/free`, it picks a random model each call) and
`ollama/<model>` on your own machine. Free tiers have low per-minute limits: the client waits
and retries on HTTP 429, so a grid is slow, not broken. Free-tier prompts may be used by the
provider for training; that's fine here (public search results only).

What it shows per model (in `metrics.csv` and `report.md`):

| Metric | What it tells you about the model |
|---|---|
| `tool_calls`, `agent_turns` | how many calls it made, and in how many turns |
| `invalid_tool_calls` | calls with broken or missing arguments |
| `duplicate_questions` | searches it repeated |
| `wasted_questions` | calls that found nothing new and useful |
| `parallel_turns` | turns where it made several calls at once |
| `stop_reason` | `model finished`, `max turns`, or `never called the tool` |
| `arabic_ok`, `groups_covered` | whether its Arabic queries are Arabic; how many topics it covered |
| `relevant_citable_per_question` | useful sources per call: the efficiency number |
| `input_tokens`, `output_tokens`, `llm_seconds` | how many tokens and how long it needed |

```bash
python -m experiments.market_research.grid grids/a0_free_tool_use.json --dry-run
python -m experiments.market_research.grid grids/a0_free_tool_use.json
python -m experiments.market_research.report --filter "tools|"
```

Each run file in `runs/` keeps every call the model made (its exact arguments) and what it
got back, in `trace`: read a few to see *why* a model scored as it did.

## How one run works

```
site file ──► Stage A: query writer (cheap model)  writes questions {group, en, ar}
                 │      plan = all at once · loop = one at a time, sees what was found
              │      tools = real tool calling: the model calls web_search itself
                 ▼
              Search: each question = 3 Serper searches (serper_v5), merged,
                 │    cached on disk, Google redirect links resolved
                 ▼
              Evidence pack: every source numbered S1, S2, ...
                 ▼
          Stage B: synthesis (strong model)  facts citing S-ids, escalations, summary
                 ▼
          runs/<file>.json (output + full trace) · results.csv · metrics.csv
```

**Call limit = questions.** One question is one web search tool call for the agent, which
runs 3 Serper requests. Both counts are logged (`questions`, `serper_requests`).

## Setup

1. In `.env`: `SERPER_API_KEY` and one LLM key. **OpenRouter is the easiest**
   (`OPENROUTER_API_KEY`): one key for every model, and it reports the real cost.
   Direct keys also work (`OPENAI_API_KEY`, `GOOGLE_API_KEY`, `ANTHROPIC_API_KEY`,
   `DEEPSEEK_API_KEY`); then add prices to `../shared/model_prices.json`.
2. A model is written `<provider>/<model id>`, e.g. `openrouter/<id from openrouter.ai/models>`.
3. Put the real model ids into the grid files (they hold placeholders like `CHEAP_MODEL_1`).

## The order (one question at a time)

```bash
# 1. Which cheap model writes the best questions? (no synthesis cost)
python -m experiments.market_research.grid grids/a1_query_models.json --dry-run
python -m experiments.market_research.grid grids/a1_query_models.json
python -m experiments.market_research.report

# 2. With the a1 winner: how many questions, plan or loop?
python -m experiments.market_research.grid grids/a2_limit_and_pattern.json

# 3. On the a2 winner's exact sources: which strong model synthesizes best?
python -m experiments.market_research.grid grids/b1_synthesis_models.json
python -m experiments.market_research.judge --judge-model <a family not in b1>
python -m experiments.market_research.report
```

Prompt changes go between these steps: a new `queries_v2.md` or `synthesis_v2.md` (never
edit a version that has run), then rerun the grid with the new version added to its list.

Single runs, for trying something quickly:

```bash
python -m experiments.market_research.run --site site_01 --stop-after search \
    --query-model openrouter/... --pattern loop --call-limit 6
python -m experiments.market_research.run --site all \
    --query-model openrouter/... --synthesis-model openrouter/... --repeats 3
```

## Search modes (credits)

Searches are cached in `search_cache/`, keyed by the exact request.
`--search-mode cache` (default) reuses a search if the same one ran before; `live` always
searches again; `replay` never spends a credit (missing searches become errors). Synthesis
comparisons (`b1`) use frozen evidence, so they spend no Serper credits at all.

## What gets measured

**Gates** (a run failing any of them is unranked): no error · every fact has evidence ·
at most the call limit · no citation of a source id that doesn't exist.

| Stage | Metric | Meaning |
|---|---|---|
| A | `groups_covered` | how many of the 6 question groups the questions covered |
| A | `sources_relevant_citable`, `relevant_citable_per_question` | relevant sources from citable sites (the X2 tool test's main number), in total and per question |
| A | `wasted_questions` | questions that added no new relevant citable source |
| A | `duplicate_questions`, `arabic_ok` | repeated questions; whether every Arabic query is in Arabic |
| B | `number_grounded` | share of facts whose number appears in their cited source (catches invented figures) |
| B | `facts_citable_source`, `facts_fresh_source` | share of facts citing a citable / dated-within-24-months source |
| B | `escalations`, `sources_used` | questions for the expert; how many sources the facts used |
| B (judge) | `support_rate` | share of facts the judge says their sources support (ALCE / FActScore idea) |
| B (judge) | `expected_recall` | share of the site file's expected facts found (needs `expected.market_research`, X0) |
| both | `cost_usd`, `llm_seconds`, tokens | cost and speed |

Every run repeats 3 times (Google results drift and models aren't deterministic), and
`report.md` shows the mean ± spread per variant.

## Before the results mean much

- `expected.market_research` is empty in both site files: fill it in with Toqa (X0) from
  Ali Ashraf's concepts, or `expected_recall` stays blank.
- `site_02` is a control site with no business types; Ain Sokhna (used in the tool test) has
  no site file yet. Two concept sites would make the comparison much stronger.
- Code relevance is rough (place + topic keyword). Read a few runs by hand, and spot-check
  the judge's verdicts.
