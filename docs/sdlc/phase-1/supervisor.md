# How the Supervisor works (B6)

The Supervisor reviews the research agents' work after they finish. It finds problems, says
which agent must fix each one, reruns only those agents, and asks the human expert when it
can't decide. At the end it recommends the best business types for the site.

This page explains the flow, the code checks, the LLM review, and how we test that it works.
The design decisions are in [spec.md](spec.md) section 6.6. The code is in
`app/phases/research/supervisor/`.

## 1. Where it sits in the flow

```mermaid
flowchart LR
    I[inputs] --> S[Site analysis]
    I --> M[Market research]
    I --> C[Competitors]
    C --> P[Competitor places]
    S --> SG[Segments]
    M --> SG
    S --> G[Gap analysis]
    M --> G
    C --> G
    P --> G
    SG --> G
    G --> R{Supervisor review}
    R -- "rerun: problems found" --> X[restart: only the flagged agents<br/>and the agents after them run again]
    X --> S
    R -- "expert needed" --> E[ask the expert<br/>pause / resume]
    E --> R
    R -- "finish" --> REC[recommend business types] --> END[done]
```

- The flow is data (`FLOW` in `graph.py`): each agent says what it writes and what it reads.
  "A comes after B" means A read B's output. The Supervisor uses this for its blame rules.
- On a rerun, every agent is wrapped by `skip_if_unchanged`: it runs again only if it was
  flagged, or if something it reads changed. Agents that are fine are not rerun.
- A flagged agent gets the Supervisor's feedback in its prompt (`feedback.py`): what is wrong,
  which facts, what to do, and what not to do.
- Stop rule: at most 2 reruns. In the last round nothing reruns: problems still there are
  reported as open issues.

## 2. Step 0: every item gets an ID

Before checking anything, `index_facts()` (in `issues.py`) walks every agent's output and gives
each reviewable thing an ID like `competitors.f3` or `gaps.f0`. There are three kinds:

| Kind | What it is | Example |
|---|---|---|
| fact | A fact an agent retrieved or computed, with evidence | Site: "Zoning: Mixed use" |
| sourced | One field of a place with its source | Competitors: "Cafe One: rating 4.3" |
| claim | Something an agent concluded, citing other items | Gap: opportunity "Quiet work cafe" |

For each claim the index also traces where the facts it cites came from (which agent first
wrote them). This is what makes the citation check and the blame rules possible.

## 3. Step 1: the code checks (no LLM)

These are plain code. Each problem they find has only one possible owner, so they blame that
agent directly. They are fast, free and give the same result every time.

| Check | What it looks for | Who is blamed | Example |
|---|---|---|---|
| `evidence_check` | An item with no usable evidence: no source, no fact type, or a claim that cites nothing | The agent that wrote it | Site writes "Zoning: Mixed use" with no source |
| `coverage_check` | A requested business type with no competitor at all (and no expert answer saying "there are none nearby") | Competitors | User asked for "cafe" and "bakery"; Competitors found no bakeries |
| `answer_check` | A requested business type with no opportunity and no "not suitable" verdict | Gap analysis | Gap says nothing about "bakery" |
| `citation_check` | A claim cites a fact whose source is in nothing its agent read | The citing agent (it made the citation up) | Gap cites `https://made-up.example/x`, which no agent read |

Details that matter:
- Business types are compared as values, not text search: `"Café "`, `"cafe"` and `"Cafes"`
  match, but a place called "Gym Juice Cafe" does not cover "gym".
- If Competitors missed a type, `answer_check` does not also blame Gap for it: the earlier
  agent is fixed first, and Gap reruns after it anyway (fix the cause, not the symptom).

## 4. Step 2: the LLM review (two passes)

Some problems need reading and understanding: one agent says something that disagrees with
another agent. Code can't see that. This is the LLM's job.

**When does it run?** Only when the code checks found nothing new, and always in the last
round. The strong model costs money, so we don't spend it while there are simple problems to
fix first.

**Model:** `anthropic/claude-sonnet-5.5` on OpenRouter, temperature 0.

### Pass 1: find problems (`prompts/review_v1.md`)

The prompt has the flow (who read what), each agent's summary, and every indexed item with its
ID, owner and source. Long values are cut at 160 characters, and the sourced fields of one
place are grouped together, so the prompt stays small (a real run with 2 business types was
12,408 characters, about 3,100 tokens).

The LLM returns a list of findings. Each one has:
- `facts_involved`: item IDs from the prompt (it can't invent IDs; unknown IDs are dropped),
- `kind`: `contradiction`, `built_on_wrong_fact`, `unsupported` or `other`,
- `blamed_agent`, an optional `evidence_reason`, and `unsure`.

The prompt tells it NOT to report what code already checks (sources, coverage, citations).

### Step 3: code checks the LLM's blame (`blame.py`)

The LLM's pick is not trusted blindly. Code applies the flow rules:

| Kind of problem | Who is blamed | Why |
|---|---|---|
| `built_on_wrong_fact` | The earliest owner (the cause) | Rerunning it reruns every agent after it, so the later items are rebuilt on the fixed fact |
| `contradiction` | The later agent | It read the other agent's fact and still disagreed. The LLM can pick the other one only with an evidence reason |
| `unsupported` / `other` | The owner of the claim | Only that agent wrote it |
| Between parallel agents (e.g. Site vs Market) | The expert decides | Neither read the other. Without an evidence reason, the LLM's pick is a guess |

Also: the blamed agent must own one of the items involved. If only one agent's items are
involved, that agent is blamed even if the LLM named another one.

### Pass 2: what else is affected (`prompts/verify_v1.md`)

After pass 1, the LLM is shown the problems and the later items that cite the wrong items. It
says which of those later items rest on the wrong part. Those agents get a `uses_wrong_fact`
note, so they rebuild on the fixed fact when they rerun.

## 5. Reruns are a test of the blame

After a rerun, the Supervisor compares the new problems with the ones it sent:
- **fixed**: the problem is gone.
- **still there**: the same agent is blamed again about overlapping items (any kind). It is
  not sent to the same agent again: rerunning would give the same result. If other agents'
  items are involved, the expert decides; if not, it becomes an open issue.

Everything is saved in `supervisor_history` (what was sent, in which round, and the outcome),
so the final report shows what happened.

## 6. When the expert is asked

The run pauses (LangGraph interrupt) and the expert answers. This happens when:
1. **Parallel agents disagree** (Site vs Market): "which one is wrong?"
2. **A rerun did not fix it** and another agent could be the cause.
3. **The problem is about the expert's own answer.** Rerunning the agent would only reuse the
   same answer. So the Supervisor asks the expert to confirm or change it ("You said the
   zoning is Commercial, but ... Keep it or change it?"). If the expert keeps it, the note
   "The expert kept the answer 'X'." is saved and the problem is not raised again. If they
   change it, the owning agent reruns with the new answer.

## 7. Recommendations

When the review finishes, the Supervisor picks the best business types from Gap's
opportunities (`prompts/recommend_v1.md`). The LLM only picks opportunity IDs (`O1`, `O2`, ...)
and writes a short reason. The evidence is copied by code from the opportunity (up to 6
facts), so the LLM can't make up evidence. Open issues are given to it so it can lower its
confidence.

## 8. What an agent receives (feedback example)

```text
## The Supervisor reviewed your last answer and found these problems
Fix each one in this answer. Keep everything else as it was.
- Problem (contradiction): Gap says demand for cafe is strong and growing, but Market says it is falling.
  - fact: Quiet work cafe (at opportunities[0])
  - fact: Demand for cafe near the site (at facts[2])
  - What to do: Another agent's evidence disagrees with the fact named below. Check it against your sources and correct it, or say why your source is right.
  - Do not copy the other agent's value without a source of your own.
```

Each kind of problem has its own "do" and "don't" list (`REPAIR` in `feedback.py`), based on
the per-category repair instructions in the EDGE paper.

## 9. How we test it

### Unit and flow tests (no LLM, run in CI)

- `tests/test_supervisor.py`: each check, the blame rules, the two passes, the rerun test,
  the stop rule, the expert questions and the recommendations, with a scripted reviewer.
- `tests/test_supervisor_flow.py`: the whole research graph end to end with fake agents.
- `tests/test_supervisor_plants.py`: the planted-error test below, without an LLM. It proves
  that each code plant is caught by the code checks alone, that no contradiction is caught by
  the code checks (so they really test the LLM), and that the scoring only gives a PASS for the
  right agent and the right item.

### The planted-error test (real LLM)

We take a real finished run, plant one known error in it, and ask the Supervisor to review
it. We know the right answer, so we can score it.

```powershell
python -m scripts.try_supervisor test runs\state_<your run>.json --repeat 3
```

| Test | Checked by | What is planted | Right answer |
|---|---|---|---|
| `missing-evidence` | code | Site's first fact loses its evidence | `missing_evidence` on Site |
| `uncovered` | code | All competitors of one requested type are removed | `not_covered` on Competitors |
| `gap-unanswered` | code | Gap's opportunities and verdicts for one type are removed | `not_covered` on Gap |
| `fake-citation` | code | A fact Gap cites gets a URL no agent read | `unknown_citation` on Gap |
| `gap-vs-competitors` | LLM | Gap: "there are no cafe places near the site"; Competitors lists some | blame Gap |
| `site-vs-market` | LLM | Market gets a fact that says the opposite of a Site fact | ask the expert (parallel agents) |
| `gap-vs-segments` | LLM | Gap aims at the opposite social class to Segments' class lean | blame Gap |
| `market-vs-gap` | LLM | Market: demand is falling; Gap: demand is strong and growing | blame Gap |
| `site-vs-gap` | LLM | Site: no main road within 3 km; Gap: the plot is on a busy highway | blame Gap |

Scoring rules (strict on purpose):
- PASS only when the right agent is blamed **about the planted item itself**. A finding about
  something else in the run does not count.
- For a coverage plant, `not_covered` on the right agent counts (there is no item to point at).
- A pass-2 `uses_wrong_fact` note alone does not count: it only follows another blame.
- Contradiction tests run with the code checks off, so only the LLM review (and the blame
  rules) can catch them. Code tests run the normal Supervisor.
- A **clean control** (nothing planted) is reviewed too. It shows the real problems already in
  the run, so they are not confused with the planted ones.
- Each test runs `--repeat` times, because an LLM can give different answers.

The command prints the table and saves it as `runs/supervisor_test_<time>.md`.

### Results

Without an LLM (empty reviewer, small test state, `--repeat 2`):

| Group | Result |
|---|---|
| Code checks | 8/8 reviews passed (4 tests) |
| Contradictions | 0/10 reviews passed (5 tests) |

This is expected: code checks can't see contradictions. So any contradiction caught with the
real model is caught by the LLM review.

With the real model (Sonnet 5.5) on our real run: _paste the table from
`runs/supervisor_test_<time>.md` here after running the command above._

## 10. What we saw in a real run

A real run with 2 business types (about 17 minutes):
- The LLM found that Gap called the market "saturated" while the expert had said there was a
  lack of such places. Gap was rerun and fixed it.
- It flagged Segments' class 5 lean resting on 0 units, which came from the expert's own
  answer. This led to the rule in section 6 (ask the expert instead of rerunning).

## 11. Limits

- The LLM only sees the agents' outputs. It can't tell if a well-sourced fact is true in the
  real world.
- It can miss a contradiction or report a false one; the repeat count in the test shows how
  often.
- Business types are matched by name: synonyms ("gym" vs "fitness center") don't match.
- At most 2 reruns, so some problems end as open issues in the report.
