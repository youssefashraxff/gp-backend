# Evaluation Specification: Phase 1 — Research

Status: **draft (aligned for Seminar 2)** · Owner: Ali Nasr · Date: 2026-12-04
Reads: [`spec.md`](spec.md), [`plan.md`](plan.md) · Supports: Seminar 2 (`AC-1`–`AC-4`), Experiments `X0`–`X6`, `C1` (`should_escalate()`)

This specification defines a focused **3-Gate, 6-Metric** evaluation framework for Phase 1. Every metric has a formal formula, a peer-reviewed reference, a concrete ground truth, and realistic thresholds (no fake 100% accuracy claims on generative outputs).

---

## 0. Evaluation Research Summary (What We Looked Into, Found, and Decided)

Before finalizing the metrics and code in Round 6, we researched five evaluation problems raised during supervisor review and cross-checked our literature sheet against our saved Round 3–5 experiment data:

| Area Investigated | What We Found (Literature + Round 5 Data) | What We Decided |
|---|---|---|
| **Factuality: `BERTScore` vs. Atomic Entailment (`FActScore` / `ALCE`)** | *FRANK* (NAACL 2021) and *FActScore* (EMNLP 2023) show embedding metrics like `BERTScore` score ~`0.95` even on severe numeric hallucinations (`135,000` vs. `660,000`). *ALCE* (2023) shows plain GPT-4 lacks citation support ~50% of the time, while *FActScore* shows human–human agreement caps at **88%–96%**. | Reject `BERTScore` for factuality. Use deterministic `NumGround` + atomic `SupportRate` (`FActScore`/`ALCE`), with realistic bands (**Good ≥ 75%, Great ≥ 85%, Best 90–95%**). |
| **Breaking LLM-Judge Circularity** | *MT-Bench* (NeurIPS 2023) and *MAST* (2025) show cross-family LLM judges track humans closely (*MAST*: 94% acc, $\kappa = 0.77$) once calibrated against blind human labels (*Landis & Koch*, 1977: $\kappa \ge 0.61$). | Use a cross-family judge (`Sonnet 5.5` judging `Hydrogen`/`Luna`) calibrated via blind expert spot-checks (`spot_check.py`). |
| **Non-LLM Query Diversity, Checklist Alignment & Duplicate Facts** | *FActScore* notes factual precision alone misses redundancy; *STORM* (NAACL 2024) shows multi-perspective coverage boosts breadth (+10%). Scoring our 24 Round 5 runs with `openai/text-embedding-3-small` showed **0** redundant queries (`max_cos = 0.65–0.72`), caught **3 real duplicate facts** in `GPT-6 Luna` (`cos = 0.858–0.917`), and exposed scarce Egyptian online data on `MD1–MD3`, `DS1–DS4`, `AP2`, `SU2`. | Add `semantic_metrics.py` (via shared `llm.embed()`, disk-cached) strictly for diversity, checklist alignment, and duplicate-fact detection, plus an optional Wave-2 `dedup_queries` guard. |
| **Raw LLM-to-LLM Handoff vs. Deterministic Preprocessing** | *MetaGPT* (ICLR 2024) shows cleaned structured artifacts prevent cascading errors. Round 5 Stage A passed ~85 raw URLs (~30k chars) straight to Stage B (which even cited a `scribd.com` grammar PDF). | Add `preprocess.py` (3-tier authority ranking, cosine dedup $\ge 0.85$, 35-source/16k-char budget, unseen-site safe fallback, Pre-Stage-B missing-group gate). Achieved **100% signal retention** and **55%–61% token reduction** on Round 5 packs. |
| **Escalation Metrics & Overfitting Control** | Plain accuracy fails under class imbalance (~80% `PROCEED` vs. ~20% `ASK_HUMAN`; *Supervised Uncertainty*, 2024). *HiL-Bench* (2026) demands high Recall; *Oversight Has a Capacity* (2026) proves excessive asking degrades safety. | Score `should_escalate()` with `ASK_HUMAN` **Precision, Recall, $F_1$**, and **Interrupt Burden (1–3/run)**. Separate **Dev** (`New Obour`/`Sokhna`) from **Held-Out** (`New Cairo`/`Ras El Hekma` vs. `data/market_scan/`, zero leakage) with $|\Delta_{\text{gen}}| \le 10\%$. |

---

## 1. Where Quality Is Checked (3 Checkpoints Across Parallel Agents)

Because `Site || Market` and `Segments || Competitors` run in parallel, we evaluate at **3 natural gates** rather than after every individual node:

```
Site ──────────┐
               ├──► [Gate 1: Data Gate] ──► Gaps ──► Segments ────┐
Market (A→F→B) ┘                                 ──► Competitors ─┴──► [Gate 2: Supervisor] ──► [Gate 3: Phase Outcome]
```

*(In Market Research, `A → F → B` = Stage A Search → **Filter/Preprocess** → Stage B Synthesis.)*

| Gate | When It Runs | What It Prevents / Proves |
|---|---|---|
| **Gate 1 — Data Gate** *(mostly code)* | After `Site \|\| Market` | Stops bad, duplicate, or ungrounded upstream data before `Gaps`, `Segments`, and `Competitors` build on it (`Metrics 1, 2, 3`). |
| **Gate 2 — Cross-Agent Supervisor** | After `Segments \|\| Competitors` | Catches contradictions across parallel branches (e.g. `Gaps` claims *"no cafes"* while `Competitors` found 6) and reruns only the broken branch (`Metric 6`). |
| **Gate 3 — Final Phase Evaluation** | Offline benchmarks & Seminar 2 | Evaluates escalation decisions, token/cost efficiency, Single-LLM baseline lift, and generalization on unseen sites (`Metrics 4, 5, 6`). |

### Valid `Fact` Rule (`FR-5`)
A claim $f$ is a valid `Fact` only if it carries an explicit `fact_type` (`computable | retrieved | expert` — **never `estimated`**), links to a real tool/URL/escalation `evidence` object, matches its cited numbers (`NumGround`), and is entailed by its source.

---

## 2. The 6 Scientific Metrics

### Metric 1 — Citation Groundedness (`NumGround` + `FActScore` / `ALCE`)
*Answers: "Are the facts actually true and backed by sources?"*

- **Deterministic Numeric Grounding** (pure code, zero LLM):
  $$\text{NumGround} = \frac{|\{f \in F_{\text{num}} : \text{nums}(f) \subseteq \text{nums}(\text{cited}(f))\}|}{|F_{\text{num}}|}$$
- **Atomic Fact Support Rate** (*FActScore*, EMNLP 2023; *ALCE*, EMNLP 2023):
  $$\text{SupportRate} = \frac{|\{f \in F : \text{entailed}(f, \text{cited}(f))\}|}{|F|}$$
- **Anti-circularity validation:** Scored by a **cross-family** LLM judge (`Claude Sonnet 5.5` judging `Gemini Hydrogen` / `GPT-6 Luna`) calibrated against a blind human spot-check (`spot_check.py`) requiring **Cohen's $\kappa \ge 0.61$** (*Landis & Koch*, 1977; *MT-Bench*, NeurIPS 2023; *MAST*, 2025).
- **Threshold justification:** *ALCE* showed plain GPT-4 lacks citation support ~50% of the time (baseline floor); *FActScore* showed human experts themselves agree **88%–96%** of the time (realistic ceiling).
- **Targets:** `100%` valid URLs (hard gate) · `NumGround` $\ge 85\%$ · `SupportRate`: **Good $\ge 75\%$ | Great $\ge 85\%$ | Best $90\text{–}95\%$**.

---

### Metric 2 — Semantic Redundancy & Checklist Alignment (Cosine Similarity)
*Answers: "Did Stage A waste duplicate searches, cover the checklist, or did Stage B repeat facts?"*

- Uses one multilingual embedding geometry (`openai/text-embedding-3-small`, cached):
  $$\cos(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|\,\|\mathbf{v}\|}$$
- **Query Redundancy Rate:** Fraction of Stage A query pairs with $\cos \ge 0.88$.
- **Duplicate Fact Rate ($R_{\text{dup}}$):** Fraction of Stage B facts with $\max_{j < i} \cos(f_i, f_j) \ge 0.85$, yielding true **Unique Facts** $= |F|(1 - R_{\text{dup}})$.
- **Checklist Alignment:** Mean max cosine between the 15 `checklist_v1` items and retrieved snippets (`@0.40` match diagnostic).
- **Why NOT `BERTScore` for factual correctness?** *FRANK* (NAACL 2021) and *FActScore* (2023) proved surface/embedding scores give `~0.95` to wrong numbers (e.g., `"135,000"` vs `"660,000"`). We therefore use **entailment + `NumGround`** for truth, and **cosine similarity** strictly for diversity, coverage, and deduplication (*STORM*, NAACL 2024).
- **Targets:** `0%` redundant query pairs · `6/6` checklist groups · `Duplicate Fact Rate` $\le 5\%$.

---

### Metric 3 — Inter-Agent Filtering Efficiency (`Signal Retention` & `Token Reduction`)
*Answers: "Did our Stage A → Stage B preprocessor filter cleanly without losing useful sources?"*

- Backed by *MetaGPT* (ICLR 2024 — passing cleaned structured artifacts between agents stops cascading errors):
  $$\text{Signal Retention} = \frac{|U_{\text{kept}}|}{|U_{\text{unique, raw}}|}, \qquad \text{Token Reduction} = 1 - \frac{\text{chars}_{\text{kept}}}{\text{chars}_{\text{raw}}}$$
- Both metrics are reported together: dropping everything saves tokens trivially, while keeping everything saves nothing. Unseen sites auto-disable site keyword filtering so the preprocessor cannot overfit.
- **Targets:** **Signal Retention $\ge 95\%$** at **Token Reduction $\ge 40\%$**, plus `100%` Pre-Stage-B flagging of missing groups.

---

### Metric 4 — Token & Cost Efficiency (`Cost per Unique Supported Fact`)
*Answers: "Did token management justify our model and turn-architecture decisions?"*

$$\text{Cost / Valid Fact} = \frac{\text{Total Run Cost (USD)}}{F_{\text{unique}} \times \text{SupportRate}}$$

- Measured across controlled before/after ablations: thinking budgets (`unbudgeted` vs `@low`), turn batching (`1-per-turn` vs `2-wave 3+3`), raw vs. preprocessed Stage B input, and synthesis model tiers (`GPT-6 Luna` vs `Gemini Hydrogen@low`).

---

### Metric 5 — Escalation Classification Performance (`Precision`, `Recall`, `$F_1$` & `Interrupt Burden`)
*Answers: "Did `should_escalate()` ask the expert at the right moments without spamming?"*

- **Why NOT plain Accuracy?** Escalation is class-imbalanced (~80% `PROCEED`, ~20% `ASK_HUMAN`); a broken *"never escalate"* policy achieves ~80% accuracy while missing 100% of critical blockers (*Supervised Uncertainty*, `arXiv:2404.15993`).
- Standard classification metrics on `ASK_HUMAN`:
  $$P = \frac{\text{TP}}{\text{TP}+\text{FP}}, \qquad R = \frac{\text{TP}}{\text{TP}+\text{FN}}, \qquad F_1 = \frac{2PR}{P+R}$$
- Backed by *HiL-Bench* (2026 — high **Recall** so agents do not guess), *Oversight Has a Capacity* (2026 — **Precision** + **Interrupt Burden** cap to avoid reviewer fatigue), *ARIA* (`arXiv:2507.17131`), and *AIPOM* (2025 — structured choices cut false acceptance `22% → 0%`).
- **Targets:** **Recall $\ge 0.85$** · **Precision $\ge 0.70$** · **$F_1 \ge 0.77$** · **1–3 escalations/run** · `100%` valid 2–4 structured choices.

---

### Metric 6 — Phase-Level Validation & Generalization (`Planted-Error Recall`, `Baseline Lift`, $\Delta_{\text{gen}}$)
*Answers: "Is the whole Phase 1 output actually good — and free of overfitting?"*

1. **Cross-Agent Verification (*MAST*, 2025):** Supervisor **Planted-Error Recall** ($\ge 80\%$) & **False-Alarm Rate** ($\le 15\%$) on injected contradictions between parallel branches (e.g., `Gaps` vs `Competitors`), plus **Competitor POI $F_1 \ge 0.75$** against hand-verified Google Maps lists (*CityU*, 2024) and deterministic GIS math for `Site Analysis` (*LocationReasoner*, 2025).
2. **Single-LLM Baseline Lift:** Compare our Phase 1 system against a plain single LLM (no tools/agents) on Metric 1 (`SupportRate` & `Evidence Coverage`) on identical sites.
3. **Generalization Gap (Overfitting / Underfitting Check):**
   $$\Delta_{\text{gen}} = S_{\text{dev}} - S_{\text{held-out}}$$
   - **Dev Set:** `site_01` (New Obour), `site_02` (El Obour Control), `site_03` (Ain Sokhna).
   - **Held-Out Test Set:** `site_04` (New Cairo) & `site_05` (Ras El Hekma), graded against our cleaned June 2026 Market Scan (`data/market_scan/`, 684 rows / 91 projects) — **with `market_scan()` disabled during `B2` web-search benchmarks to prevent data leakage** (and tested separately as a controlled ablation on `B4` Segments / `B3` Gaps) — plus Ali Ashraf's live unseen site in Seminar 2 (`AC-1`).
   - **Diagnostic bands:** $|\Delta_{\text{gen}}| \le 10\%$ = **Healthy** · $\Delta_{\text{gen}} > 15\%$ = **Overfitting** · Both below `Good` = **Underfitting**.

---

## 3. Real Empirical Snapshot (Round 3–5 Runs + Preprocessor & Cosine Audit)

Measured directly on `experiments/market_research/metrics.csv`, `judge.csv`, and the 24 saved Round 5 runs (`20261201*.json`):

| Area | Comparison | Real Measured Result |
|---|---|---|
| **Token Management — Thinking Budget** | Unbudgeted `gemini-4-hydrogen` vs `@low` | Unbudgeted failed **0/6** (thinking consumed budget, leaving 3 output tokens); `@low` passed **6/6** (`100%`). |
| **Token Management — Turn Batching** | `agent_v3` (1-per-turn) vs `agent_v3_waves` (3+3) | 2-wave cut Stage A input tokens by **56.7%** (`49,284 → 21,343`), cut cost by **42.4%** (`$0.00604 → $0.00348`), lifted `arabic_ok` to **100%** (`6/6`), with **0.00** redundant query pairs (`max_cos = 0.653–0.686 < 0.88`). |
| **Stage A → Stage B Preprocessing** | Raw Stage A packs vs `preprocess_evidence_pack()` (`n = 12`) | **100.0% Signal Retention** (min `100.0%`) while cutting raw input characters/tokens by **55.5%–61.4%** (`80–91 → 35` sources) and flagging missing groups before Stage B. |
| **Stage B Synthesis Frontier** | `gemini-4-hydrogen@low` vs `gpt-6-luna` (`n = 6` each, `Sonnet 5.5` judge) | **Hydrogen@low:** `17.17` unique facts (`0.0%` dup), `91.2%` `NumGround`, `81.6%` support, `0%` halluc., `$0.0516/run` (**`$0.00369` / valid fact**).<br>**GPT-6 Luna:** `12.17` unique facts (`4.3%` dup — caught 3 genuine factory/job duplicates at `cos = 0.858–0.917`), `87.7%` `NumGround`, **`98.7%` support**, `0%` halluc., **`$0.00306/run`** (**`$0.00025` / valid fact — ~14.5× cheaper**). |
| **Checklist Alignment Diagnostic** | `checklist_v1` (15 items) vs Round 5 snippets (`@0.40`) | Open web search covered `37.8%–40.0%` (`AP1`, `PR1`, `PR2`, `SF1`, `SF2`, `SU1`), while `MD1–MD3`, `DS1–DS4`, `AP2`, and `SU2` stayed `< 0.40` in `6/6` runs — empirically proving why `data/market_scan/` and HITL escalation (`C1`) are needed. |

---

## 4. References

1. **FActScore** — Min et al. (EMNLP 2023). *FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation.* <https://arxiv.org/abs/2305.14251>
2. **ALCE** — Gao et al. (EMNLP 2023). *Enabling Large Language Models to Generate Text with Citations.* <https://arxiv.org/abs/2305.14627>
3. **FRANK** — Pagnoni et al. (NAACL 2021). *Understanding Factuality in Abstractive Summarization with FRANK.*
4. **MT-Bench** — Zheng et al. (NeurIPS 2023). *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.*
5. **Landis & Koch (1977)** — *The Measurement of Observer Agreement for Categorical Data.* Biometrics, 33(1), 159–174.
6. **MAST** — Cemri et al. (2025). *Why Do Multi-Agent LLM Systems Fail?* <https://arxiv.org/abs/2503.13657>
7. **STORM (`P5`)** — Shao et al. (NAACL 2024). *Assisting in Writing Wikipedia-like Articles From Scratch with Large Language Models.*
8. **MetaGPT (`P14`)** — Hong et al. (ICLR 2024). *MetaGPT: Meta Programming for A Multi-Agent Collaborative Framework.* <https://arxiv.org/abs/2308.00352>
9. **LocationReasoner (`P1`)** — Spatial site-selection LLM benchmark (2025). <https://arxiv.org/abs/2506.13841>
10. **Retail Store Location Screening (`P3`)** — CityU (2024). <https://scholars.cityu.edu.hk/en/publications/retail-store-location-screening-a-machine-learning-based-approach/>
11. **ARIA (`P16`)** — *Enabling Self-Improving Agents to Learn at Test Time With Human-In-The-Loop Guidance* (2025). <https://arxiv.org/abs/2507.17131>
12. **Supervised Uncertainty (`P17`)** — *Uncertainty Estimation and Quantification for LLMs: A Simple Supervised Approach* (2024). <https://arxiv.org/abs/2404.15993>
13. **HiL-Bench (`P19`)** — Scale AI (2026). *HiL-Bench: Do Agents Know When to Ask for Help?* <https://www.alphaxiv.org/abs/2604.09408>
14. **Oversight Has a Capacity (`P20`, 2026)** & **AIPOM (`P21`, 2025)** — ClickUp GP Papers sheet (*Seminar 1 — Points 2 & 3*).
