# Phase 1 Evaluation Decisions

**Status:** Decided · **Owner:** Ali Nasr · **Date:** 2026-12-07

---

## 1. How Phase 1 Works & Where Checks Happen

A user drops a pin on a map in Egypt, and **6 agents** research the site in staged order (matching `spec.md` PR #49):

```
Site Analysis ──────────────────────┐
                                    ├──► Segments ──┐
Market Research (Search→Filter→Write) ┘             ├──► Gap Analysis ──► [Supervisor] ──► Final Output
Competitors ────────────────────────────────────────┘
```

`Site Analysis`, `Market Research`, and `Competitors` start in parallel. `Segments` starts once `Site` and `Market` finish, `Gap Analysis` compares demand (`Site`, `Market`, `Segments`) against real supply (`Competitors`), and the `Supervisor` audits all outputs at the end.

Our quality controls have two distinct jobs:
1. **Runtime Pipeline Checks (Section 2):** Designed to run automatically during a user request to reject bad queries, filter noisy web results, prevent guessing, and fix contradictions before returning an answer. *(Built & tested in `experiments/market_research/` and `app/shared/hitl/`; ready to wire into `app/phases/research/`.)*
2. **Offline Evaluation Metrics (Section 3):** Run on test sites to compare LLMs/settings objectively and prove system quality for Seminar 2.

---

## 2. Runtime Pipeline Checks (Implemented in Experiments / HITL; Target for Live Phase 1)

Every runtime check has one clear job and one concrete action if it fails:

1. **Search Query Guard (during Market Search — `experiments/market_research/pipeline.py`):**
   - Checks that Arabic queries contain **pure Arabic script** (no mixed English letters) and that a new query is **not a near-duplicate** of an earlier query (embedding cosine similarity `< 0.88`).
   - *If it fails:* Rejected *before* calling Google/Serper (does not waste one of the 6 allowed searches), and the agent rewrites the query.
2. **Evidence Deduplication (between Search and Fact Writing — `experiments/market_research/preprocess.py`):**
   - Drops unresolved redirect links (`citable_url == False`) and removes near-duplicate reposted snippets (`cosine similarity >= 0.85`), keeping one copy of each story (preferring a citable domain on a tie) without dropping unique sources.
   - *If a research topic has zero valid sources:* Injects a warning note telling the writer **not to guess** and to flag a gap or escalate instead.
   - *(Note: Trust-tier ranking, keyword-based dropping, and hard source/char caps are intentionally paused until live A/B testing proves they improve quality without dropping useful cited sources.)*
3. **Source & Number Verification (after every agent — pure code):**
   - Hard rule: **100%** of facts must attach a real source URL or tool output (no invented links, no LLM estimates).
   - Every number inside a fact's value is checked against its cited source text (`Numeric Grounding`).
4. **Human Escalation & Cross-Agent Supervisor (`app/shared/hitl/decide.py` + Supervisor):**
   - Whenever required data is missing or sources conflict, `should_escalate()` pauses the run and asks the human expert a targeted question with 2–4 choices instead of letting the LLM guess.
   - After `Gap Analysis` finishes, the **Supervisor** reviews all 5 agents for contradictions (for example, `Gaps` claiming *"no cafes nearby"* when `Competitors` found 6) and reruns **only** the flagged agent and its dependents (capped at **2 rounds**).

---

## 3. Our 6 Final Evaluation Metrics (Offline Benchmarking & Seminar 2)

### Metric 1 — Citation Groundedness (Are the facts actually true?)
- **What it measures:** Whether facts match their cited numbers (code check) and whether the cited source actually supports the claim (*FActScore* & *ALCE*, EMNLP 2023).
- **Formulas:**
  $$\text{Numeric Grounding} = \frac{\text{Numeric facts whose numbers appear in their cited source}}{\text{Total numeric facts}}$$
  $$\text{Factual Support Rate} = \frac{\text{Facts supported by their cited source}}{\text{Total facts}}$$
- **How we avoid circularity ("LLM judging LLM"):** A different model family (`Claude Sonnet 5.5`) grades `Gemini` and `GPT` outputs, and we calibrate the judge against a blind human spot-check (`experiments/market_research/spot_check.py`) using **Cohen's kappa** ($\kappa \ge 0.61$ = *Substantial Agreement*, Landis & Koch, 1977; *MT-Bench*, 2023).
- **Targets:** `100%` valid source links (hard rule) · `Numeric Grounding >= 85%` · `Factual Support Rate`: **Good >= 75% | Great >= 85% | Best 90–95%**.
- **Why this (and what we rejected):** We **rejected `BERTScore`** for factuality because published benchmarks (*FRANK*, 2021; *FActScore*, 2023) proved it gives ~`0.95` even to wrong numbers (e.g., `135,000` vs. `660,000`). We also do not target 100% support because human experts themselves agree **88%–96%** of the time (*FActScore*).

### Metric 2 — Search Diversity, Checklist Coverage & Duplicate Facts (Cosine Similarity)
- **What it measures:** Whether the search agent wasted calls repeating itself, how well web snippets cover our 15-item concept checklist, and whether the writer repeated the same fact twice (`experiments/market_research/semantic_metrics.py`).
- **Formulas** (computed via OpenRouter `openai/text-embedding-3-small` through `experiments/shared/llm.py:embed()`, disk-cached):
  $$\text{Cosine Similarity}(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|\,\|\mathbf{v}\|}$$
  $$\text{Duplicate Fact Rate} = \frac{\text{Facts with similarity} \ge 0.85 \text{ to an earlier fact}}{\text{Total facts}}, \qquad \text{Unique Facts} = \text{Total Facts} - \text{Duplicates}$$
- **Targets:** `0%` duplicate search queries (threshold `0.88`) · `6/6` research topics covered · `Duplicate Fact Rate <= 5%`. **Checklist Coverage** is used as a **diagnostic** (not a pass/fail gate) to identify which topics open Egyptian web search cannot answer and therefore require `data/market_scan/` or human escalation.
- **Why this (and what we rejected):** Cosine similarity is ideal for **duplication and topic coverage** (*STORM*, 2024), just not for numeric truth. We use a single multilingual embedding model (no separate TF-IDF fallback) so all similarity scores stay directly comparable.

### Metric 3 — Preprocessing Effectiveness (Does cleaning improve Stage B without losing real facts?)
- **What it measures:** Real end-to-end impact of Stage A → Stage B preprocessing (*MetaGPT*, ICLR 2024) by comparing **raw vs. preprocessed** Stage B runs on the exact same frozen evidence pack (`suite_round6_ablation.json`).
- **Formulas:**
  $$\text{Char Reduction} = 1 - \frac{\text{Characters sent to Stage B (cleaned)}}{\text{Characters sent to Stage B (raw)}}$$
  $$\text{End-to-End Check} = \text{Compare raw vs. cleaned on: Unique Facts, Support Rate, Hallucinations, Cost}$$
- **Decision rule:** Keep a preprocessing rule **only** if live A/B testing maintains fact count and `Factual Support Rate` while reducing duplicate text or cost. *(We explicitly rejected offline keyword-based `Signal Retention` because sorting by the same keyword list made `100%` circular while dropping cited citable sources.)*

### Metric 4 — Token & Cost Efficiency (Did token management justify our model choices?)
- **What it measures:** Real dollar cost per verified, non-duplicate fact — combining quality and token economics in one number.
- **Formula:**
  $$\text{Cost per Valid Fact} = \frac{\text{Total Run Cost (USD)}}{\text{Unique Facts} \times \text{Factual Support Rate}}$$
- **Goal:** Minimize cost per valid fact while maintaining `Factual Support Rate >= 80%`.

### Metric 5 — Human Escalation Quality (Did we ask the expert at the right time?)
- **What it measures:** Whether `should_escalate()` asks for help when information is genuinely missing or conflicting, without spamming the expert.
- **Formulas** (measured on `ASK_HUMAN` decisions):
  $$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}, \qquad \text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}, \qquad F_1 = \frac{2 \times \text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$
- **Targets:** **Recall >= 85%** (don't guess; *HiL-Bench*, 2026) · **Precision >= 70%** and **1–3 questions per run** (avoid expert fatigue; *Oversight Has a Capacity*, 2026) · **$F_1 \ge 77\%$** · `100%` structured 2–4 choices (*AIPOM*, 2025).
- **Why this (and what we rejected):** We **rejected plain Accuracy** because ~80% of steps do not need escalation — a broken system that *never* escalates would still score ~80% accuracy while failing every blocker (*Supervised Uncertainty*, 2024).

### Metric 6 — System & Agent Validation + Overfitting Check (Does the whole phase generalize?)
- **What it measures:** End-to-end reliability across all 6 agents and proof that our prompts/filters didn't overfit to our development sites.
- **Checks & Formula:**
  1. **Site Analysis (deterministic GIS):** Elevation and road-distance accuracy against Google Maps / OSM reference, sun path against NOAA, and `100%` escalation for zoning/permits (*LocationReasoner*, 2025).
  2. **Gap Analysis (evidence-enforced):** Runs after `Site`, `Market`, `Segments`, and `Competitors` so it compares demand against real supply; `100%` of gaps must cite `>= 1` valid upstream fact (code gate), and contradictions with `Competitors` are dropped or flagged by the Supervisor.
  3. **Competitors (`F1 >= 0.75`):** Compare retrieved nearby businesses against hand-verified Google Maps lists (*CityU*, 2024).
  4. **Supervisor Planted-Error Recall (`>= 80%`) & False-Alarm Rate (`<= 15%`):** Inject deliberate contradictions across agent outputs (e.g., `Gaps` vs. `Competitors`) and verify the Supervisor catches them and reruns only the flagged agent and its dependents (*MAST*, 2025).
  5. **Single-LLM Baseline Comparison:** Run the same site through a plain single LLM (no tools/agents) to prove the multi-agent pipeline improves groundedness.
  6. **Overfitting Check (Dev vs. Held-Out Gap):**
     $$\text{Generalization Gap } (\Delta) = \text{Score on Dev Sites} - \text{Score on Held-Out Sites}$$
     - **Dev Sites (existing):** New Obour (`site_01`), El Obour Control (`site_02`).
     - **Held-Out Sites (to be added before final Seminar 2 run):** New Cairo & Ras El Hekma (verified against our cleaned June 2026 Market Scan dataset — with `market_scan()` **disabled** during web-search testing to prevent data leakage) plus a live unseen site chosen during Seminar 2.
     - **Rule:** $|\Delta| \le 10\%$ = **Healthy** · $\Delta > 15\%$ = **Overfitting** · Both below `Good` = **Underfitting**.

---

## 4. Real Results Behind Our Decisions

All numbers below come from our logged Market Research experiments (24 Round 5 runs + Round 3 thinking-budget runs):

| Decision | What We Tested | Real Measured Result |
|---|---|---|
| **Cap model thinking tokens (`@low`)** | Unbudgeted `Gemini Hydrogen` vs. `@low` thinking cap | Unbudgeted failed **0/6 runs** (thinking ate the output limit, leaving 3 tokens); `@low` passed **6/6 (100%)**. |
| **Search in 2 adaptive waves (`3 + 3`)** | 1 search per turn (7 LLM turns) vs. 2 waves of 3 (3 LLM turns) | **56.7% fewer input tokens** (`49,284 → 21,343`), **42.4% lower cost** (`$0.0060 → $0.0035`), **100% pure Arabic** (`6/6`), and **0 duplicate queries** (`max cosine = 0.65–0.72`). |
| **Deduplicate evidence before fact writing** | Dedup-only `preprocess.py` (`cos >= 0.85`) vs. raw Stage B on `Hydrogen@low` (`site_01`, `site_02`, judged by `Sonnet 5.5`) | Across 12 Round 5 packs, removes **0–4** reposted duplicates (`0.0%–4.0%` char reduction) with **0** unique sources dropped. Live A/B (`n=1`/site): **0** hallucinations on all 4 runs, `-2.1%` to `-2.8%` input tokens (`site_02` matched raw at `17` facts / `88.2%` support; `site_01` cut duplicate facts `1 → 0` with normal `n=1` phrasing variance). Trust tiers, keyword drops, and hard caps were paused after cross-check showed they dropped cited citable sources. |
| **Model selection & duplicate fact check** | `Gemini Hydrogen@low` vs. `GPT-6 Luna` (6 runs each, graded by `Sonnet 5.5`) | **Hydrogen@low (chosen writer):** `17.2` unique facts (`0%` dup), `91.2%` numeric grounding, `81.6%` support, `0%` hallucinated, `57%` fresh sources, **`1.3` escalations/site**, `$0.0516/run`.<br>**GPT-6 Luna:** `12.2` unique facts (`4.3%` dup — caught 3 repeated factory/job facts at `cos = 0.86–0.92`), `87.7%` numeric grounding, `98.7%` support, `0%` hallucinated, `$0.0031/run`, but over-escalated (`5.5` escalations/site) with fewer fresh sources (`28%`). *(20-fact blind spot-check exported via `spot_check.py`, pending human labels to record $\kappa$.)* |
| **Pair web search with Market Scan + Escalation** | 15-item checklist coverage of web snippets | Open Egyptian web search covered projects, prices, and Vision 2030 (`38%–40%` of items), while demographics, seasonality, delivery dates, and vacancy rates stayed weak in **6/6 runs** — proving why we need both `data/market_scan/` and live human escalation. |
| **Add Wezaret El Eskan & official sources** | `serper_v5` vs. `serper_v6` | Expanded `mhuc.gov.eg`, `newcities.gov.eg`, `gopp.gov.eg`, `capmas.gov.eg`, and `colliers.com` into project, supply, and market queries (ready for side-by-side Round 6 run). |

---

## 5. Key References

- **FActScore** — Min et al. (EMNLP 2023), <https://arxiv.org/abs/2305.14251>
- **ALCE** — Gao et al. (EMNLP 2023), <https://arxiv.org/abs/2305.14627>
- **FRANK** — Pagnoni et al. (NAACL 2021)
- **MT-Bench** — Zheng et al. (NeurIPS 2023) & **Landis & Koch (1977)**, *Biometrics* 33(1)
- **MAST** — Cemri et al. (2025), <https://arxiv.org/abs/2503.13657>
- **STORM** — Shao et al. (NAACL 2024) & **MetaGPT** — Hong et al. (ICLR 2024), <https://arxiv.org/abs/2308.00352>
- **LocationReasoner** (2025), <https://arxiv.org/abs/2506.13841> & **Retail Store Location Screening** (CityU, 2024)
- **ARIA** (<https://arxiv.org/abs/2507.17131>), **Supervised Uncertainty** (<https://arxiv.org/abs/2404.15993>), **HiL-Bench** (<https://www.alphaxiv.org/abs/2604.09408>), **Oversight Has a Capacity** (2026), **AIPOM** (2025)
