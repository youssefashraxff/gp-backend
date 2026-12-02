# X2 Market Research Experiment: Results and Decisions

Dec 1, 2026 · Youssef Ashraf

## Summary

Market research will use **Claude Haiku 5.5 to search** and **Gemini 4 Hydrogen to write up the results**, with up to 6 searches per site. Four rounds of tests (about $2 in total) settled the models, prompts and call limit; X2 still needs an answer key, a second real site, Q9 and the spec PR.

| Part | Choice | Backup |
| --- | --- | --- |
| Search tool | Serper v5 (3 Google searches per question) | none |
| Search model | Claude Haiku 5.5 | Qwen 3.8 Flash |
| Search prompt | agent_v2 (uses the checklist) | agent_v1 |
| Searches per site | 6 | none |
| Write-up model | Gemini 4 Hydrogen (low thinking) | GPT-6 Luna (25x cheaper) |
| Write-up prompt | synthesis_v2 (uses the checklist) | synthesis_v1 |
| Checklist | checklist_v1 (6 topics, 17 questions) | none |

## How market research works

Two models do the work, one after the other. Both read the same checklist of what market research must answer.

1. **The checklist** lists 17 questions in 6 topics: market, area projects, prices, demand and seasons, supply, and fit with Vision 2030.
2. **The search model** reads the site and the checklist, then searches Google up to 6 times in English and Arabic. It only collects sources.
3. **The write-up model** reads only those sources. It writes facts with a source for each, lists what is missing, and writes questions for the expert. It cannot search.

A third model, the judge (Claude Sonnet 5.5), is used only in testing. It checks each fact against its source and is not part of the product.

## What we tested

Rounds 1 to 3 (Ali Nasr) used free tiers; round 4 used OpenRouter to reach every company's models. Every setup ran 3 times on 2 sites: site_01 (Manara / M Hub, New Obour) and site_02 (a control site with no business types).

| Round | Tested | Result |
| --- | --- | --- |
| 1 to 3 | gpt-oss-120b, gpt-oss-20b and Gemini models; one prompt each | gpt-oss-120b searched best; Gemini 4 Hydrogen wrote best; limit 6 |
| 4 | 7 search models, 5 write-up models, prompts v1 and v2, limits 4/6/8 | Choices in the summary |
| 4b | DeepSeek and Haiku write-ups with a 2,000-token thinking limit | All 24 runs cut off at 8,000 tokens |
| 4c | The same with 16,000 tokens | Still cut off in about half the runs |

Total cost of round 4 was about $1.90 on OpenRouter (models $1.20, judge $0.70), plus Serper search credits.

## Search model: Claude Haiku 5.5 with agent_v2

Haiku covered all 6 topics in every run and found as many useful sources as the best model. With agent_v2 it lost nothing against v1, while most other models found fewer sources with v2.

| Model + prompt | Topics (of 6) | Useful sources | Seconds | Cost per run |
| --- | --- | --- | --- | --- |
| gpt-oss-120b + v1 | 5.3 | 34.7 | 12 | $0.002 |
| Qwen 3.8 Flash + v1 | 5.7 | 33.3 | 22 | $0.003 |
| Claude Haiku 5.5 + v1 | 6.0 | 33.2 | 7 | $0.002 |
| **Claude Haiku 5.5 + v2** | **6.0** | **33.0** | 13 | $0.003 |
| Mistral Small + v1 | 5.3 | 28.2 | 5 | $0.001 |
| DeepSeek V4.1 Flash + v1 | 6.0 | 27.5 | 8 | $0.001 |
| gpt-oss-120b + v2 | 5.3 | 24.7 | 44 | $0.002 |
| GPT-6.1 Terra + v1 | 5.7 | 23.8 | 20 | $0.011 |
| Gemini 3.5 Flash-Lite + v2 | 4.3 | 26.0 | 8 | $0.006 |

**Why agent_v2:** it reads the shared checklist, and it ends with a per-topic report (covered, partly, missing), which makes gaps easy to see.

**What reading the real outputs showed:**

- **Haiku** wrote short, current searches (2025 to 2026) and an honest, detailed coverage report with names, numbers and dates.
- **gpt-oss-120b with v2** was unreliable: it skipped topics in 2 of 3 runs, once stopped after 4 searches, crammed 6 to 8 questions into one search, and claimed topics were covered when they were not.

## Searches per site: 6

6 searches is the right limit, the same result Ali Nasr found in round 3. Fewer searches lose topics; more add only wasted searches.

| Limit | Topics (of 6) | Useful sources |
| --- | --- | --- |
| 4 | 4.0 | 25.2 |
| **6** | **5.7** | **33.3** |
| 8 | 5.7 | 32.5 |

## Write-up model: Gemini 4 Hydrogen with synthesis_v2

Hydrogen wrote the most facts, and the judge found none of them wrong. GPT-6 Luna is the cheap fallback: just as accurate, about 25 times cheaper, but with about half the facts.

A fact is one sentence with a source, for example: "Ground-floor shop prices in Bazar Mall Obour are EGP 145,000 to 190,000 per m² (Nov 2026)."

| Model | Facts per site (v1 / v2) | Expert questions (v1 / v2) | Facts the judge supports (v1 / v2) | Wrong facts | Cost per run |
| --- | --- | --- | --- | --- | --- |
| **Gemini 4 Hydrogen** | **19 / 15.5** | 2 / 2 | 86% / 91% | 0 | $0.053 |
| GPT-6 Luna | 10.8 / 8 | 2.5 / 3.5 | 91% / 94% | 0 | $0.002 |
| Gemini 3.1 Flash-Lite | 6.5 / 6.7 | 1 / 1.2 | 85% / 68% | 1 | $0.003 |
| Claude Haiku 5.5 | failed | | | | |
| DeepSeek V4.1 Flash | failed | | | | |

**Why synthesis_v2:** both top models were more accurate with it. Hydrogen with v1 listed two conflicting population figures (135,312 and 660,000) without flagging them; with v2 it asked the expert which to use.

**Why the others were dropped:**

- **Flash-Lite** gave few facts and invented a date: it wrote "660,000 people as of 2026" from an undated source.
- **Haiku and DeepSeek** write answers too long to finish. Hydrogen needs about 5,000 tokens per write-up; these two needed 8,000 to 16,000 or more, and were cut off in about half the runs even with 16,000. The problem was the answer length, not their thinking.

Haiku stays as the search model; this only rules it out for the write-up.

## Known issues

| Issue | What happens | Status |
| --- | --- | --- |
| Haiku sends all searches at once | It sends all 6 searches in one turn without reading any results first, so it can't reword a weak search | Flagged; design choice deferred (one search per turn, or plan-and-execute with re-planning) |
| Arabic mixed with English | Haiku writes "مدينة obour الجديدة" with a Latin word, unlike how Egyptians search; the test's Arabic check missed it | Fix in agent_v3: Arabic script only, plus a code check |
| No answer key | We check that facts match their sources, not that the model found the facts that matter | Needs the expected facts per site |
| One real site | site_02 has no business types, so the results rest on site_01 | Add Ain Sokhna |
| Judge not checked | Nobody has compared Sonnet's verdicts with an expert's | Expert checks about 20 facts |
| Round 4 write-ups used 8-search sources | All writers got the same sources, so the comparison is fair, but it was not the chosen limit of 6 | Noted; 4b and 4c used 6-search sources |

## What is left to close X2

- [ ] **Answer key:** Ali Ashraf writes the facts a good market research for site_01 should contain (`expected.market_research`)
- [ ] **Second real site:** add Ain Sokhna as a site file, with its answer key
- [ ] **Check the judge:** Ali Ashraf marks about 20 facts right or wrong, to compare with Sonnet
- [ ] **Final write-up check:** rerun Hydrogen and Luna with synthesis_v2 on both real sites, scored against the answer key
- [ ] **Q9 with Nour:** market research brings area-level supply (malls, new projects); the Competitors agent brings specific businesses
- [ ] **Spec 6.2 PR:** write the choices into the spec with `Status: decided`, then close the ClickUp task

Later, not blocking: agent_v3 (Arabic script only) and the search design choice.
