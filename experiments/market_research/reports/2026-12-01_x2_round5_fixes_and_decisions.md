# X2 Market Research Experiment — Round 5 Fixes, Evaluation Plan & Decisions

Dec 1, 2026 · Ali Nasr · Branch: `feature/123tcvwqvyy-x2-round4-fixes` (off `feature/123tcvwqvyy-x2-round4`)

## Summary

Round 5 directly addressed the technical issues flagged in the Round 4 report (`2026-12-01_x2_round4_results.md`): Haiku sending all 6 searches blind in one turn, mixed Arabic/English queries slipping past `arabic_ok`, Round 4 synthesis running on 8-search sources instead of 6, and `judge.py` discarding per-fact verdicts needed for spot-checking.

**Proposed decisions for your sign-off:**

| Part | Proposed Choice | Why |
| --- | --- | --- |
| Search pattern | **2-wave adaptive (`3+3`, `max_calls_per_turn=3`)** | 2.7× faster (29s vs 79s), half the cost ($0.003 vs $0.006), 6/6 topics, 100% clean Arabic, and reads Wave 1 before Wave 2 |
| Search prompt + guard | **`agent_v4_waves` + `strict_arabic=True` code guard** | Removes the `"obour"` negative example that primed Haiku, and blocks any Latin letters in `ar` before hitting Serper without burning `call_limit` |
| Search model & limit | **Claude Haiku 5.5 · 6 searches/site** | Unchanged from Round 4 |
| Write-up model | **Decide after blind 20-fact spot-check** (`Hydrogen@low` vs `GPT-6 Luna`) | On 6-search sources: **0 hallucinated facts** for either model; Luna hit **98.7%** strict support ($0.003) but over-escalated (5.5/site), while Hydrogen wrote richer/fresher facts (17.2/site, 57% fresh, 1.3 escalations) with 19 `partial` verdicts (81.6%) |
| Judge spot-check (Ali Ashraf unavailable now) | **Team blind spot-check first** (`round5_check_blind.csv`) | `SUPPORT_PROMPT` grades strictly against snippet text, not domain knowledge — we can validate Sonnet today without waiting for Ali Ashraf |
| Minor doc note | `checklist_v1` has **15** items, not 17 | 3 MD + 2 AP + 2 PR + 4 DS + 2 SU + 2 SF = 15 items |

---

## 1. Search Fix: 1-per-turn vs 2-wave (3+3) + Mixed-Arabic Catch

To stop Haiku firing all 6 searches in Turn 1 without reading any results, we added optional `parallel_tool_calls` (`experiments/shared/llm.py`) and `max_calls_per_turn` (`experiments/market_research/pipeline.py`), plus a strict `is_arabic_query()` check (`metrics.py` — requires Arabic script **and** zero Latin letters `[A-Za-z]`).

We tested two new prompts side-by-side in `suites/suite_round5_search.json` (Haiku 5.5, limit 6, 3 repeats × 2 sites = 6 runs each, **0 setup failures, 12/12 gate pass**):

| Setup | Gates | Topics (of 6) | Useful Sources | `arabic_ok` | Turns | Over-limit | LLM Time | Cost / Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **1-per-turn** (`agent_v3`, `noparallel\|turn1`) | 6/6 | **6.0** | **29.2** (±7.0) | 4/6 *(2 mixed slips)* | 7.0 | 0 | 79.0s *(median ~42s)* | $0.006 |
| **2-wave 3+3** (`agent_v3_waves`, `turn3`) | 6/6 | **6.0** | 26.8 (±7.0) | **6/6 (100%)** | **3.0** | 0 | **29.1s** | **$0.003** |

**What this settled:**
- **2-wave (`3+3`) is the practical winner:** Wave 1 runs 3 high-signal searches → reads titles/dates/snippets → Wave 2 runs the remaining 3 searches (covering remaining groups + rewording weak Wave 1 queries). It matches 1-per-turn on topic coverage (6/6), stays within variance on sources (26.8 vs 29.2, ±7.0), runs **2.7× faster**, and costs **half as much**.
- **Why prompt-only Arabic enforcement wasn't enough (Fix #1 implemented):**
  - Our new `is_arabic_query()` immediately caught Haiku slipping `"مدينة obour الجديدة"` on Turn 1 in 2 of 6 `agent_v3` runs — caused in part by including the negative example `"NEVER مدينة obour الجديدة"` in the prompt (priming).
  - **Permanent fix now in code:** `strict_arabic=True` in `stage_a_tools()` rejects any `web_search` call whose `ar` contains `[A-Za-z]` **before calling Serper and without consuming `call_limit`**, logging it in `invalid_tool_calls` and instructing the model to rewrite in pure Arabic. Paired with clean `prompts/agent_v4_waves.md` (which removes the Latin `"obour"` example) and ready-to-run `suites/suite_round5b_final_waves.json`.
  - Recommend carrying the same `is_arabic_query()` guard directly into production `B2`.

---

## 2. Synthesis Check on 6-Search Sources (`Hydrogen` vs `Luna`)

Round 4 synthesis ran on 8-search source pools. Round 5 Step 3 froze **6-search** sources from Step 1 (`site_01`: 23 useful sources, `site_02`: 30 useful sources) and ran `gemini-4-hydrogen@low` and `gpt-6-luna` with `synthesis_v2` (3 repeats × 2 sites = 12 runs), judged by `claude-sonnet-5.5` (179 facts total, all per-fact verdicts persisted in `judge_verdicts.jsonl`):

| Model (`synthesis_v2`, 6-search pool) | Facts / Site | Judge Support | `unsupported` (Wrong) | `partial` | Escalations / Site | Fresh Sources | Cost / Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **GPT-6 Luna** | 12.7 (±1.8) | **98.7%** (75/76) | **0** | **1** | 5.5 (±2.4) | 28% | **$0.003** |
| **Gemini 4 Hydrogen (`@low`)** | **17.2** (±1.1) | 81.6% (84/103) | **0** | 19 | **1.3** (±0.8) | **57%** | $0.052 |

**What inspecting `judge_verdicts.jsonl` revealed:**
- **Zero hallucinated facts (`0/179` `unsupported`) across both models.**
- **Why Hydrogen had 19 `partial` verdicts:** Hydrogen synthesizes multi-snippet statements (e.g., *"demand is driven by factories and residential districts"* when the snippets only say those exist nearby, or *"New Obour aligns with Vision 2030"* from a general Vision 2030 snippet). Sonnet strictly marks implied causal links as `partial`.
- **Why Luna had 98.7% support — and its hidden risk:** Luna stays ultra-literal to snippets and costs 17× less ($0.003), but it emitted **5.5 escalations per site** (up to 10 in one `site_01` run) and cited fewer fresh-dated sources (28% vs 57%). Asking the expert 5–10 questions from Market Research alone risks approval fatigue.
- **Next step before choosing between them:** Grade the 20-fact blind spot-check pack below (10 Hydrogen + 10 Luna) to see if Hydrogen's `partial` claims are real flaws (fixable with one rule in `synthesis_v3`: *"do not state causal drivers or alignment unless explicitly stated by the snippet"*) or just overly strict judging.

---

## 3. Recommended Evaluation Method for Each Part

To keep X2 rigorous without slowing down Sprint 3, evaluate each stage with the cheapest check that catches its real failure mode:

| Part | What We Need to Prove | Best Evaluation Method |
| --- | --- | --- |
| **1. Search (`Stage A`)** | Covers all 6 topics, pure Arabic queries, adapts after Wave 1, stays within 6 calls & low latency/cost | **Code metrics (free, every run):** `gate_ok`, `groups_covered` (`6/6`), `arabic_ok` (`100%` guaranteed by `strict_arabic`), `invalid_tool_calls` (counts rewrites), `wasted_questions`, `sources_relevant_citable`, `agent_turns`, `llm_seconds`, `cost_usd`. **Manual check (once per prompt change):** read 1 `trace` per site to confirm Wave 2 adapts to Wave 1. |
| **2. Synthesis Precision (`Stage B`)** | Zero invented numbers, zero unsupported claims, sources are fresh & citable | **Code gates (free, every run):** `gate_evidence` (`100%`), `gate_citations` (`0` fake IDs), `number_grounded`, `facts_fresh_source`. **Cross-family LLM judge (`judge.py`, Sonnet 5.5):** per-fact `support_rate` (`supported` / `partial` / `unsupported`) saved to `judge_verdicts.jsonl` (ALCE citation precision). |
| **3. Synthesis Recall (`Stage B`)** | Finds the facts a concept designer actually needs, and drops zero checklist items | **`expected_recall` (`judge.py` `RECALL_PROMPT`)** against `expected.market_research` on `site_01` + `site_03` (Ain Sokhna). **Checklist coverage check:** every one of the 15 `checklist_v1` items appears in `facts`, `gaps`, or `escalations`. |
| **4. Escalation Quality (`Stage B`)** | Asks only when key facts are missing/conflicting; never asks commissioned-work questions or floods the expert | Track **escalations per site** (target ~1–3, not 5–10) and spot-check questions against Ali Ashraf's P1 rules in ClickUp's `ali_escalation_dataset.csv` (`ALI-028`–`ALI-038`: e.g. never ask the client for target audience/best use; flag broker claims as unverified; keep benchmarks dated). |
| **5. Judge Validation (`Step 4`)** | Sonnet's `support_rate` matches human judgment | **Blind 20-fact spot-check via `spot_check.py`** (exact 3-way agreement, binary `supported` vs not agreement, and judge lenient/strict bias). |

### Handling Ali Ashraf Being Unavailable Right Now
- **Judge spot-check does NOT need to block on Ali Ashraf:** `SUPPORT_PROMPT` explicitly instructs *"Judge only from the text given; don't use what you know."* Verifying whether a snippet literally states a claim is a pure text-entailment check.
- **Ready right now:** We exported a stratified blind 20-fact pack (10 Hydrogen + 10 Luna; 14 `supported` + 6 `partial`, Sonnet verdicts hidden in a separate key):
  - `experiments/market_research/spot_checks/round5_check_blind.csv` (and readable `round5_check_blind.md`)
  - `experiments/market_research/spot_checks/round5_check_key.json`
- **Proposal:** Ali Nasr + Youssef (or Toqa) mark those 20 rows blind today and run `python -m experiments.market_research.spot_check score --csv ... --key ...` so we validate Sonnet and resolve Hydrogen vs Luna immediately. Save Ali Ashraf's limited time for domain-only checks (confirming answer keys + live Seminar 2 test `F2`).

---

## 4. ClickUp Data Audit for `site_01` Answer Key & Ain Sokhna (`site_03`)

We audited the ClickUp attachments under `Ali's documents for old workflows` (`Ali_Ashraf_Workflow_and_Knowledge_Export_2026-10-14 (1).md` and `ali_escalation_dataset.csv`):

- **Found for Ain Sokhna (`NAWA` — §4.17 & baseline notes):**
  - Concept & business types: `boutique hotel / cabanas`, `restaurant`, `gym`, `wellness`, `events` (coastal cliff waterfront, private beach, all-year, no-alcohol).
  - *(Also found §4.5 `Sokhna / Zaafarana arrival & EV-charging hub` near the Galala interchange: coffee venue, kids area, sales office, EV charging.)*
  - **Missing:** No Google Maps pin (`lat`/`lng`) exists in ClickUp for NAWA (or any Sokhna site) — only Manara's pin (`maps.app.goo.gl/NakRM7a4CNTsVnNo9`) is in the export. We did **not** invent coordinates in `experiments/test_sites/` so we don't pollute `X1`/`X5` geospatial tests.
- **Found for `site_01` (`Manara / M Hub`) answer key:**
  - ClickUp's `manara-new-obour.md` baseline explicitly states *"No completed market study was read during setup"* and only references external filenames (`Manara_Research_SWOT_2026-09-15.pdf`, `Yodeero_Hyperlocal_Market_Assessment_2026-09-15.md`) that are not uploaded to ClickUp.
- **Found for Escalation evaluation (`ali_escalation_dataset.csv`):**
  - 62 real labeled cases/rules from Ali Ashraf, including 11 Phase-1 rules (`ALI-028`–`ALI-038`) useful for both X2 escalation review and Sprint 3 `C1 should_escalate()`.

---

## 5. Decisions Needed From Youssef to Close X2

1. **Approve Search Setup:** Lock **Haiku 5.5 + 2-wave (`3+3`, `max_calls_per_turn=3`) + `agent_v4_waves` + `strict_arabic=True` hard guard** at 6 calls/site?
2. **Unblock Judge Spot-Check & Pick Writer:** OK for Ali Nasr + you/Toqa to blind-grade `round5_check_blind.csv` (20 facts) now while Ali Ashraf is unavailable, and use that to decide between **Hydrogen@low** (optionally tightened with a 1-line `synthesis_v3` no-implied-causation rule) vs **GPT-6 Luna**?
3. **Ain Sokhna (`site_03.json`) & `site_01` Answer Key:**
   - Do you have NAWA's real pin or the `Manara_Research_SWOT` / `Yodeero_Hyperlocal_Market_Assessment` files?
   - If not, should we create `site_03.json` for NAWA using its ClickUp business types + a provisional Ain Sokhna/Galala coordinate (for X2 web search only, clearly marked provisional), and draft starter `expected.market_research` lists from `checklist_v1` for Ali Ashraf to review when available?
4. **Close X2 (once #1–#3 are decided):**
   - Run `suites/suite_round5b_final_waves.json` on both real sites (`site_01` + `site_03`) with answer keys.
   - Confirm **Q9** with Nour (*Market covers area-level supply: malls, new projects, occupancy; Competitors covers specific businesses*).
   - Open the **Spec §6.2 + Q9 PR** (`Status: decided`) and close X2 in ClickUp.
