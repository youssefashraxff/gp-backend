# Spec: Phase 1 — Research

Status: **draft** (merging this PR = accepted) · Owner: Youssef · Date: 2026-11-25
Reads: [`intent.md`](intent.md) · Follows: `.claude/skills/gp-system-design`

How to read this file:
- **Sections 1–4:** *what* we build and how we know it's done.
- **Section 5:** the design of the whole phase. **Read 5.9 first** if you own an agent: it
  says how the agents share state and how the Supervisor's review loop works.
- **Section 6:** the design of each agent. Each agent section is a **draft for its owner to
  review and change**: the owner decides the agent's internal pattern, model and cost.
- **Section 7:** the decisions made on the open questions.

---

## 1. Summary

The user drops a pin on a map and can name the business types they're considering. Six
agents research the site:

```
Site analysis ─────────────────┐
Market research ───────────────┼─► Gap analysis ─► Supervisor ─► Research result
Competitors ──► Segments ──────┘
```

Site analysis, Market research and Competitors start together. Segments starts when
Competitors finishes, because it reads what Competitors found around the site (section 6.4).
Gap analysis runs last among the research agents, so it compares demand (site, market,
segments) against the supply that already exists around the site (competitors) before it
names a gap.

The system handles **two kinds of project** (section 5.10): a **new concept** on an empty
site, and an **existing place to re-innovate** (e.g. Heaven Beach, Ain Sokhna). Both run
the **same base**: the six agents, their order and their outputs don't change. An existing
place only adds a few steps on top, which study the place itself and compare it with its
competitors.

Each step streams live into the chat. Every claim links to its source. When an agent lacks
grounded information, it asks the expert mid-task instead of guessing, and then continues.
The user can edit any result; only what depends on the edit reruns.

## 2. Requirements

### Functional

| ID | Requirement |
|---|---|
| FR-1 | **Input:** a site pin (name + lat/lng), optional business type(s), plus the existing optional client name, budget and preferences. A `project_type` (`new` or `existing`); for `existing`, the place's name and links (section 5.10). |
| FR-2 | **Run:** `POST /concept` starts the run. The six agents run in the order in section 1, inside one LangGraph per phase. |
| FR-3 | **Live progress:** the WebSocket streams which agent is working and what it's doing. The user never waits more than ~5 s without a visible change. |
| FR-4 | **Output:** findings from each agent, plus business types recommended by the research (alongside any the user entered). |
| FR-5 | **Evidence:** every fact in the output carries its type (computable / retrieved / expert), its source and its time. No fact is estimated by an LLM. |
| FR-6 | **Live escalation:** any agent can pause mid-task and ask the expert a question with 2–4 suggested answers plus free text. The run resumes from that point with the answer. |
| FR-7 | **Escalation scorer:** a small supervised classifier decides when to escalate. Until it's trained, a rule decides: missing or conflicting sources → escalate. |
| FR-8 | **Edit and rerun:** the user edits a result field; the fields that depend on it rerun; a new version is saved. Fields whose inputs didn't change are not rerun. |
| FR-10 | **Existing place:** when `project_type = existing`, the agents also research the place itself (current offer, prices, ratings, review themes and complaints, how busy it is) and compare it with its competitors; the output says what to keep, fix and add (section 5.10). Owner-only data (occupancy, real prices) is asked for, never estimated. |
| FR-9 | **Presentation (frontend):** summary cards in the chat, the full report opens in the chat, a Sources tab (the clicked source's details and a link to the original) and a Documents tab (this chat's input/output docs). The screen design is owned by the frontend spec. |

### Non-functional

| ID | Requirement |
|---|---|
| NFR-1 | Follows Part A of gp-system-design (modular monolith, Temporal between phases, LangGraph inside, phase contract, schemas first, naming). |
| NFR-2 | Every external call has a timeout, retry rules and a message the user sees when it fails (section 5.6). |
| NFR-3 | Each LLM node states its model tier; strong models only where a cheap one can't do the job. |
| NFR-4 | Survives a worker restart mid-run, including while waiting for the expert. |
| NFR-5 | CI passes (Ruff, schema check, Pyright, pytest); no real network calls in tests. |

## 3. Acceptance criteria (from intent "Done means")

Tested live with Ali, on Youssef's laptop.

| ID | Check | Proved by |
|---|---|---|
| AC-1 | A full run finishes on a site **Ali picks**, not one we prepared | Demo + an integration test on a fixed recorded site |
| AC-2 | At least one agent escalates to Ali live, and his answer is used | Demo + the escalation resume test (section 5.4) |
| AC-3 | Ali edits one result and the dependent steps rerun | Demo + the edit propagation test (section 5.5) |
| AC-4 | Every claim on the summary cards links to a real source | The evidence-completeness test (every output fact has evidence) + demo |
| AC-5 | A run on an **existing place** (e.g. Heaven Beach) finishes and says what to keep, fix and add, each citing reviews or competitor facts | Demo + an integration test on a fixed recorded existing place |

## 4. Scope ranking (proposal: what gets cut first if we fall behind)

Intent constraint: *any part can be simplified if we fall behind.* This ranking decides the
order in advance.

| Level | Items |
|---|---|
| **Must** (needed for AC-1–AC-5) | All six agents with web search, Google Places and OSM. Evidence on every fact. Live escalation with resume. Edit and rerun. Step-level progress. Summary cards with sources. The must-have existing-place steps (section 5.10). |
| **Should** | The trained escalation scorer (fallback: the rule in FR-7). Recommended business types. The Documents tab. |
| **Could** | The could-have existing-place steps (Market and Segments, section 5.10). Community and social sources (Facebook, Instagram, X). Token streaming inside steps. Polish on the full report view. |

Cut from the bottom up: Could → Should. Never cut a Must.

---

## 5. Phase design

### 5.1 Placement

| Part | Module |
|---|---|
| Graph, agents, prompts | `app/phases/research/` (`interface.py` stays the only entry point); one folder per agent, `app/phases/research/<agent>/` (plan section 1, "Agent structure") |
| Tools: Places, OSM (local copy), web search (Serper), elevation, drive times (Q10); social = web search with social `site:` filters | `app/shared/tools/`, since later phases reuse them |
| Escalation interrupt helper (`escalation.py`: `Escalator`, shared by every agent), scorer client | `app/shared/hitl/` |
| Model access (all LLM calls through OpenRouter) | `app/shared/llm.py` |
| Waiting for the expert, rerun on edit | `app/orchestrator/` |
| New routes | `app/api/routes/` |

### 5.2 Contracts: gp-schemas changes

| Schema file | Change |
|---|---|
| `concept_input` | Add `business_types: string[]` (optional, may be empty). Add `project_type: new \| existing` (default `new`) and, for `existing`, `existing_place: { name, links: string[] }` (Google Maps, Booking, website, social pages). |
| `progress_event` | Rename the fields to the decided names: `progress_phase`, `progress_status`, `progress_step`, `progress_percent`. Add `progress_agent` (which agent) and an optional `escalation_id` while waiting. Add `events: RunEvent[]`: the run-log entries new since the last message (agent started/done, question, answer, run_done, run_failed; same shape as the benchmark runner's `events.jsonl`), so the UI sees every agent in a parallel stage, not only the last heartbeat. |
| `evidence` **(new)** | `{ fact_type: computable \| retrieved \| expert, source: { kind: url \| api \| function \| escalation, ref, title? }, retrieved_at }`. |
| `escalation` **(new)** | `escalation_id, concept_id, phase, agent, question, context (facts with evidence), choices[2–4], allow_free_text, scorer_score?, status: open \| reminded \| answered \| timed_out, answer?, created_at, reminded_at?, answered_at?` |
| `research_output` **(new)** | The six output fields in section 5.7; every fact inside them embeds an `evidence` object. `gaps` is `GapsOutput`: ranked opportunities (section 6.3). For an existing place, `site_analysis.current_place` and `recommended_changes` (section 5.10). |

The backend heartbeat also renames its fields: `phase_step_agent`, `phase_percent`. It also
carries the running activity's run-log entries (`events`); the workflow keeps the finished
activities' entries (query `run_events`), and the WebSocket sends both. The worker sends
heartbeats at most 2 s late (Temporal's default holds them up to 60 s, which breaks FR-3).

### 5.3 API (singular `/concept` for one concept)

| Route | Purpose | Status |
|---|---|---|
| `POST /concept` | Start a run (now accepts `business_types`) | exists, small change |
| `WS /ws/concept/{concept_id}` | Progress events, including escalation events, with the run log (`events`; the first message after connecting carries all of it) | exists, renamed fields |
| `GET /concepts` | The latest 50 concepts, newest first: the chat's list of studies, to reopen any run; each has a `title` (area from the local OSM copy + the goal, never coordinates) (no login yet, so everyone on the server sees them) | new |
| `POST /concept/{id}/chat` | The chat assistant: `{message, history}` in, a plain-text answer streamed back. A cheap model (Haiku via OpenRouter) answers any question during or after the run from the run's finished results (Temporal, else the saved result); it changes nothing and marks general knowledge as such. Answers to an agent's question still go to the escalation route | new |
| `GET /concept/{concept_id}` | The concept (site input, status): the browser reopens a run after a refresh with it, then follows the WebSocket | new |
| `GET /concept/{concept_id}/phase/research` | Latest research result (all fields, with evidence) | new |
| `GET /concept/{concept_id}/escalations` | The open questions (one pause can ask several) | new |
| `GET /concept/{concept_id}/escalation/{escalation_id}` | The escalation question, context and choices | new |
| `POST /concept/{concept_id}/escalation/{escalation_id}/answer` | The expert's answer → Temporal signal | new |
| `PATCH /concept/{concept_id}/phase/research/field/{field_path}` | Edit a field → new version + rerun of its dependents | new |

### 5.4 Escalation, end to end

The rule is already decided: LangGraph pauses at a checkpoint and Temporal waits for the
expert's signal. The design:

1. The agent node calls `interrupt(payload)`. The graph stops and returns the interrupt.
2. `run_phase` (the activity) returns `{status: waiting_for_expert, escalation}` instead of
   a result. The escalation row is saved.
3. `ConceptWorkflow` sets `workflow_status = waiting_for_expert` and waits for the
   `expert_answer` signal. **Decided (Q4):** if there's no answer after the reminder time,
   it sends Ali a reminder and keeps waiting. If there's still no answer after the long
   limit, it **stops waiting**: the escalation is marked `timed_out`, the run stops with
   that status, and the WebSocket closes. Both times are workflow timers, so they cost
   nothing while waiting.
4. The WebSocket shows the escalation, and the UI shows the question card.
5. Ali answers → `POST …/answer` → the workflow receives the signal → it runs a
   `resume_phase` activity, which calls the graph with `Command(resume=answer)` on the
   same thread (`thread_id = concept_id + ":research"`).
6. The graph continues from the paused node. The answer becomes an `expert` fact, with the
   escalation id as its source.

**Payloads (decided 2026-12-08):**

- **One pause per agent, with all its questions.** The interrupt payload is an envelope:
  `{type: "escalations", agent, escalations: [{field, escalation}]}`, where `escalation` is the
  shared `escalation` row (status `open`) and `field` is the agent's key for the question
  (`zoning`, `terrain`, ...).
- **The graph never writes to the database:** LangGraph re-runs a paused node from its first
  line on resume, so a write there would run twice and could overwrite the expert's answer.
  `run_phase` / `resume_phase` save the rows (ignoring rows that already exist).
- **`field` is a database column only** (`escalations.field`), not in the shared schema: the
  frontend doesn't need it; a rerun uses it to find an earlier answer
  (`db.latest_answer`). The `escalation_id` is stable:
  `<concept_id>:<phase>:<agent>:<field>`.
- **Resume:** `Command(resume={"answers": [{escalation_id, answer}]})`, one answer per question,
  checked against the questions asked. `POST …/answer` takes one answer at a time: it saves it
  (a second answer gets 409) and signals `{escalation_id, answer}`; the workflow resumes once
  every question of the pause has an answer.
- **WebSocket:** while waiting, `progress_status = waiting_for_expert` and `escalation_id` is the
  first open question; the frontend lists them all with `GET /concept/{id}/escalations`.

**Checkpointer (decided, Q2):** a Postgres checkpointer on the Supabase database, so a
paused run survives a worker restart (NFR-4).

**Stored for later:** the question, context, answer and scorer features. They are retrieved
as memory in later runs and used as training data for the scorer.

### 5.5 Edit and rerun

Dependencies inside Phase 1:

```
site_analysis ───────────────┐
market ──────────────────────┼─► gaps ─► supervisor_review, recommended_business_types
competitors ─► segments ─────┘
```

(Gap also reads `competitors` directly.) Competitors reads only the concept input (the pin
and the business types the user named), and Segments reads only Competitors' result
(section 6.4), so an edit to Site or Market reruns neither of them.

| Field edited | Reruns |
|---|---|
| `site_analysis` or `market` | gaps → supervisor |
| `competitors` | segments → gaps → supervisor |
| `segments` | gaps → supervisor |
| `gaps` | supervisor |
| `supervisor_review` / `recommended_business_types` | nothing |

**How (proposal):** the edit saves a new version with the user's value (as an `expert` fact,
sourced to the user). The workflow then reruns the graph, passing the already-saved fields
in its state. Nodes whose inputs' hashes didn't change return their saved value without
running. Every rerun saves a new version.

### 5.6 Failure handling (shared by all agents)

| External call | Timeout | Retry on | Final failure → |
|---|---|---|---|
| LLM | 60 s | timeout, 429, 5xx (3 attempts, backoff) | the step fails → Temporal retries the activity |
| Google Places | 10 s | timeout, 429, 5xx | the fact becomes human-only → escalate |
| Google Routes, Google Elevation | 10 s | timeout, 429, 5xx | escalate |
| Web search (Serper) | 15 s | timeout, 429, 5xx | escalate |
| OSM (local copy, no network) | n/a | n/a | site outside the copy's coverage, or nothing mapped → escalate |

- **Idempotent saves:** a phase result is keyed by (concept, phase, version); the unique
  constraint already exists in `app/shared/db.py`.
- **Parallel branches:** one branch failing retries only that branch inside the graph. If it
  still fails, it escalates rather than failing the whole phase.
- **Rate limits:** parallel calls to the same provider are throttled in `app/shared/tools/`.

### 5.7 Research output fields

| Field | Produced by | Read by (in Phase 1) | Read by (later phases) |
|---|---|---|---|
| `site_analysis` | Site analysis | gaps | brand_design, investment |
| `market` | Market research | gaps | brand_design, investment |
| `segments` | Segments | gaps | brand_design, visuals |
| `competitors` | Competitors | segments, gaps | brand_design, investment |
| `gaps` | Gap analysis | supervisor | brand_design |
| `supervisor_review` + `recommended_business_types` | Supervisor | — | brand_design |

Research `READS` stays `()`: it reads only the concept input.

**Graph state:** the parallel branches (Site + Market + Competitors, then Segments after
Competitors) each write their own key, so they don't collide. Competitors also writes
`competitor_places` (the businesses it found and its radius), Segments' input, which stays in
the state and is not saved. The keys that several nodes append to (`escalations`,
`supervisor_feedback`) use a list reducer (`Annotated[list[...], operator.add]`).

### 5.8 Progress steps

| Agent | `progress_agent` | Example `progress_step` values |
|---|---|---|
| Site analysis | `site_analysis` | `fetching_roads`, `computing_sun_path`, `summarizing` |
| Market research | `market_research` | `searching`, `reading_sources`, `summarizing` |
| Gap analysis | `gap_analysis` | `comparing`, `checking_evidence` |
| Segments | `segments` | `searching`, `matching_to_site` |
| Competitors | `competitors` | `searching_places`, `classifying` |
| Supervisor | `supervisor` | `reviewing`, `rerunning:<agent>`, `recommending` |

Every step change heartbeats. Token streaming is a **Could** (section 4).

**As built (2026-12-12):** besides `started` and `done`, each agent reports what it is doing
as a short readable sentence in `phase_step`, for the live chat: every node of its graph it
enters ("Researching each market question") and every tool it calls, with the query where
there is one ("Searching the web: office rents New Cairo"). `app/phases/research/activity.py`
reads them from the agent's LangGraph callbacks (names and tool arguments only, never model
output), so no agent code changes and no model cost. Repeats are dropped. A retried attempt
keeps the previous attempt's log (from its last heartbeat), and while a phase is retried after
an error the WebSocket's `message` says why (e.g. "out of credits (OpenRouter 402)").

**Each result as it finishes (2026-12-12):** when an agent finishes, its result goes out at
once in `ProgressEvent.outputs` (the chat no longer waits for the whole phase). A few seconds
later its chat reply follows in `ProgressEvent.replies`: `app/phases/research/reply.py` has a
cheap model (Haiku) reword the result as short Markdown (an opening line, bold topics,
bullets), each bullet ending with `[n]` = the result's n-th fact, so the chat links it to its
source. Code checks that every number in the reply is written in the result and that every
`[n]` exists, and strips internal ids (F3, P126); otherwise the reply is built by code from the
summary and the first facts. The reply adds no facts and is not saved in the phase result.
Competitors also saves `summary` and `facts` (radius, places per category, expert answers), so
a run with no business types still shows what was found around the site.

### 5.9 How the agents work together

**Shared state, not hand-offs.** Agents don't pass their output to the next agent like a
relay. Each agent reads the state keys it needs and returns **only its own key** (e.g. Gap
analysis returns `{"gaps": ...}`); LangGraph merges it into the shared state. The arrows in
section 1 show **order**, not who can see what. So the Supervisor reads the whole state:
`site_analysis`, `market`, `segments`, `competitors` and `gaps`, not just the last agent (Gap).

**The Supervisor reviews once, at the end.** It doesn't review after each agent, because:
- the most important problems are **contradictions between agents** (e.g. Gap says "no cafés
  nearby" but Competitors found 6), and those only show once every agent is done;
- each agent already runs its own code checks (below), so a per-agent LLM review would
  mostly find nothing and only add cost and waiting time.

**The review loop:**
1. The Supervisor writes its findings into `supervisor_feedback` as
   `{agent, issue, facts_involved}` items (list reducer, section 5.7).
2. It routes back to the flagged agent(s). Each agent reads the feedback addressed to it.
   **The feedback item** (`app/phases/research/feedback.py`, decided 2026-12-11): `{round,
   agent, kind, issue, facts_involved, facts: [{id, label, path}], reason}`. `facts` names
   each item by its label and where it sits in the agent's output, because the item IDs are
   the Supervisor's own numbering and the agents never see them. `kind` is one of
   `missing_evidence`, `not_covered`, `unknown_citation`, `contradiction`,
   `built_on_wrong_fact`, `uses_wrong_fact`, `expert_corrected`, `unsupported`, `other`; each
   kind comes with a
   short repair instruction and what the agent must not do while fixing it (never invent a
   source). Every agent node calls `feedback_for(state, agent)` (its own items of the current
   round) and adds `feedback_text(items)` to its main prompt. On a first run there is no
   feedback, so inputs and prompts are exactly as before. Competitors also writes
   `competitor_expert_answers` (the requested types the expert already answered for, e.g.
   "none nearby"), kept in the state only, so the Supervisor doesn't ask it again.
3. The flagged agent **and everything that depends on it** rerun, using the table in
   section 5.5. A parallel sibling whose inputs didn't change does **not** rerun (fixing
   Site reruns Gap but not Competitors or Segments; fixing Competitors reruns Segments and
   Gap; fixing Segments reruns Gap but not Competitors; fixing Gaps reruns neither).
4. The Supervisor reviews again. Stop rule: at most 2 rounds (section 6.6). A problem that
   is still there after its agent reran is not sent to that agent again (section 6.6).

**Where the state lives.** The state is a normal Python `TypedDict` in memory. We don't
design SQL tables for it:
- the **Postgres checkpointer** (Q2) saves a snapshot after every node automatically. This
  is what lets a run pause for the expert and survive a restart;
- when the phase finishes, the final state is saved **once** as the versioned research
  result (section 5.6, idempotent saves). Edit and rerun (section 5.5) works on that.

**Where quality is checked (three layers):**

| Layer | Who | Checks | LLM cost |
|---|---|---|---|
| 1. Code checks | **every** agent, including Gap | output matches the schema; `check_evidence` (every fact has evidence) | none |
| 2. Careful sourcing | the data-gathering agents: Site, Market, Segments, Competitors | right tool use, stop rules, escalate when sources are missing or conflict | per agent design |
| 3. Cross-agent review | Supervisor | coverage, contradictions between agents, recommendations | strong model |

Site and Market need the most care inside the agent: everything else is built on them, and an
error caught only by the Supervisor means rerunning almost the whole chain. The reasoning
agent (Gap) skips extra LLM self-checks and relies on layer 1 plus the Supervisor.

**What the Supervisor can't catch:** it only sees the state, so it catches *inconsistency*
(agents disagree, a fact has no source). It can't tell whether a well-sourced fact is *true
in the real world*, e.g. a source that was read wrong but still cited. Accuracy against the
real world has to come from the agents that touch the sources (layer 2).

### 5.10 Existing place (re-innovation)

A run is either a **new concept** (`project_type = new`) or an **existing place**
(`project_type = existing`). **The base is the same for both:** the same six agents, order,
outputs and evidence rules. An existing place only adds the extra steps below, which study
the place itself. Keep them small: they reuse the tools the base already has.

**Input:** the pin, plus `existing_place.name` and its links. The links are where the
agents start reading (they're sources like any other).

**Extra steps for an existing place** (Must = needed for the Seminar 2 demo, AC-5):

| Agent | Adds | Where the data comes from | Level |
|---|---|---|---|
| Site analysis | `current_place`: what it offers today (rooms/chalets, beach, F&B, activities), its listed prices, ratings and review counts per platform, the main review themes (praise and complaints, each with example reviews), and how busy it is | Google Places details (rating, reviews, hours); the given links and review pages via web search + `read_page` (Booking, TripAdvisor, Facebook); occupancy and real prices: asked (below) | Must |
| Market research | How the place's offer and prices sit against the area's market | web search, as today | Could |
| Competitors | The place side by side with its competitors: offer, prices, ratings, top complaints | Places + review pages, same as for the place | Must |
| Gap analysis | Two kinds of gap: what the **area** lacks (as today), and what the **place** lacks or does badly compared with competitors and its own complaints | the facts above, no tools (as today) | Must |
| Segments | Who visits today (from reviews) and who it could attract | reviews + search | Could |
| Supervisor | `recommended_changes`: what to **keep**, **fix** and **add**, each citing facts (complaints, competitor offers, gaps) | all fields | Must |

**Owner-only data:** occupancy, real (not listed) prices and revenue are usually not
public. The agent asks for them through an escalation addressed to the user (the owner),
with "unknown" as an allowed answer. It never estimates them (FR-5).

**Review themes:** an LLM groups reviews into themes, but every theme cites the reviews it
came from, with platform and date. A theme backed by only one or two reviews is marked
weak. Google Places returns only a few reviews per place, so the review pages are the main
source.

**New concept runs are unchanged:** none of the above runs when `project_type = new`.

---

## 6. Agent designs (drafts: each owner reviews and changes theirs)

**How an agent section gets updated:**
1. The owner runs their agent's experiment first (plan X1–X6, in `experiments/`): the draft
   below is the starting point, and the experiment on the shared test sites decides the
   pattern, model, prompt, tools and stop rule (using gp-system-design Part B, Step 3).
2. **Before writing the agent's code**, the owner opens a PR that updates *only their
   section* here, with the experiment's results (the chosen prompt version, model and the
   scores from `results.csv`). It changes `Status: draft` → `Status: decided` and records the pattern
   and why the simpler option wasn't enough.
3. Youssef reviews and merges it. The section is now the agent's contract.
4. The code PR links to the section. If the code needs a different design, update the
   section first (in that PR or a separate one), never just the code.

So the spec always says how each agent actually works.

**Guidance for owners (the drafts below follow it; your section can change it):**
- **Use a fixed workflow when you already know the steps.** It's cheaper, faster and easier
  to test. Use a tool-calling (ReAct) loop only when the next search depends on what the
  last one returned. Add a planning step only for long, open-ended tasks (in Phase 1, Market
  research comes closest).
- **Not every agent needs ReAct.** Competitors is a fixed workflow (Site analysis was decided as a tool-calling loop, 6.1); Gap
  analysis is one structured LLM call.
- **Every agent keeps the layer-1 code checks** (section 5.9) whatever pattern it uses.
- **Write down for your agent:** pattern (and why the simpler row wasn't enough), tools and
  the max number of tool calls, when it escalates, model tier, the exact state key it writes
  (its output schema), the main tests, and what it adds for an existing place (section 5.10).
- Output schemas come first (plan A1/A6): every agent and the Supervisor build against them,
  so once they're fixed, all owners can build in parallel.

### 6.1 Site analysis · Owner: TBD · Status: decided

| Fact | Type | Produced by | Source |
|---|---|---|---|
| Nearby roads, road types, access points, land use, points of interest | retrieved | `get_map_data`: OSM tool (local copy of Geofabrik's Egypt extract, Q10) | data date + query |
| Distance to main roads and to the coastline (OSM `natural=coastline`) | computable | `get_map_data`: geometry function on OSM data | function name |
| Named main roads (motorway to secondary) and named landmarks within 5 km (compounds, business areas, malls, universities, hospitals, cinemas, venues), closest first, one per name | computable | `get_map_data`: `main_roads()` / `landmarks()` on OSM data | function name |
| Totals and counts (e.g. road segments within 1 km) | computable | the tool that returns the facts, never the model | function name |
| Sun path / orientation through the year | computable | `get_sun`: `astral` | function name |
| Terrain / elevation, slope | retrieved / computable | `get_terrain`: Google Elevation API (Q6) + grid maths | API + query |
| Drive times from where customers come, by time of day | retrieved | `get_travel_times`: Google Routes, traffic-aware (Q10) | API + query + departure time |
| Zoning / building regulations, exact plot boundary and entrances | human-only | escalation | escalation id |
| Short site summary | LLM over the facts above | cheap model | the facts it cites |

- **Pattern:** tool-calling loop (as built in `app/phases/research/site/site_analysis.py`). The
  model reads the four tool descriptions and chooses which to call; code computes every fact
  and numbers them F1, F2, ... The model then writes the summary from those facts. A tool the
  model did not call becomes an escalation. Why not the fixed workflow first drafted here: the
  agent was built and tested this way, and letting the model skip a tool keeps the run cheap
  when a fact does not apply; the skipped-tool escalation keeps it from silently missing one.
- **Stop rule:** at most 7 model calls per run (`ModelCallLimitMiddleware`); each tool can be
  called once.
- **No model math:** the model never adds, subtracts or otherwise computes a number. Every
  number in the summary is copied from a fact it cites; any total or difference is returned
  by a tool. The layer-1 check (`checks.py`) fails a line with a number not found in its
  cited facts.
- **Coastline:** `get_map_data` also returns the distance from the pin to the nearest OSM
  `natural=coastline` within the cached box (and its direction), so coastal sites say how far
  the sea is. No coastline nearby → no fact, nothing invented.
- **Escalation:** zoning and the exact plot boundary are always escalated in v1 (no reliable
  source). Also escalates if OSM returns nothing around the pin, a tool fails, or the model
  skips a tool.
- **How it escalates:** after the agent's summary, every open question goes through
  `should_escalate()` (`app/shared/hitl/`), keyed by a field name (`zoning`, `plot_boundary`,
  `access_roads`, `major_road`, `local_access`, `land_use`, `terrain`, `sun`, `drive_times`).
  A field the expert already answered (`db.latest_answer`) becomes an `expert` fact without
  asking. All the other questions are sent together in ONE `interrupt()` (the envelope in
  section 5.4; the shared `Escalator` in `app/shared/hitl/escalation.py`, adapted to the site
  agent's facts with `answer_fact` / `schema_fact` in `site/tools/facts.py`); each answer becomes an `expert` fact sourced to its
  escalation id. When there is at least one expert fact, one
  more cheap-model call (`prompts/summarise_with_answers_v1.md`) rewrites the summary over all
  facts, so answered questions become cited statements; the checks run on that final summary.
- **Drive times:** asked at a few fixed departure times (Sunday morning and evening peak,
  Friday midday) and reported as a range: in the A3 experiment, traffic changed them by
  8–27 %. Origins come from the places customers would travel from (e.g. nearby cities).
- **Model:** cheap tier, `google/gemini-3.5-flash-lite` through the shared `openrouter()`
  helper (`app/shared/llm.py`). Prompt: `prompts/analyse_v2.md`.
- **Tests:** unit tests for the distance, coastline and sun-path functions with known answers;
  a small recorded OSM cache; a recorded Routes response; "empty OSM → escalates"; the
  summary checks.

### 6.2 Market research · Owner: TBD · Status: decided

| Fact | Type | Produced by | Source |
|---|---|---|---|
| Market trends, projects, prices, supply and demand for the area and the business types | retrieved | `search` tool (shared `search_en_ar`: English + Arabic Google searches on trusted site lists per checklist group, X2) | URLs |
| Relevance to Egypt Vision 2030 and the tourism strategy | retrieved | `search` (official sites first in the site lists) | URLs |
| Detail cut off in a snippet | retrieved | `read_page` tool (the page's paragraphs about one focus) | URL |
| What the area seems to lack (`market_gaps`) | LLM over the facts above | strong model | the source ids it cites |
| Market summary | LLM over the facts above | strong model | the facts it cites |

- **Pattern:** planning (as built in `app/phases/research/market/market_research.py`): plan →
  solve each subproblem in order → synthesize. The cheap model splits the checklist
  (`prompts/checklist_v5.md`) into at most 8 subproblems, then solves them one by one with a
  tool-calling loop; each subproblem sees the answers before it. The strong model writes the
  result. Decided as built (like 6.1) instead of the single tool-calling agent first drafted
  here: the checklist has 15 searchable items in 5 sections, and solving them in order lets later
  searches build on earlier answers.
- **Stop rule:** at most 7 subproblems; per subproblem at most 3 `search` and 3 `read_page`
  calls (`ToolCallLimitMiddleware`), then it answers with what it has.
- **Duplicate removal:** `search` drops a result whose title + snippet means nearly the same
  (embedding cosine >= 0.85, `app/shared/dedup.py`) as one already returned in this run, so the
  same press release reposted on several sites reaches the models once. Only that rule: no
  trust ranking, keyword dropping or source cap, because X2 round 6 (PR 37) showed those
  dropped sources the model cited, while dedup alone kept every unique source with the same
  facts and support rate.
- **Escalation:** an `[expert-only]` checklist item whose answer would change the
  recommendation; conflicting sources or a missing key fact; a developer/client plan, a rule
  that could block the concept, or same-type facilities in the site's compound (asked as
  "include, complement or compete?"). Each is one question with 2–4 choices.
- **Code checks:** Arabic queries must be in Arabic script (rejected before any search); a fact
  must cite at least one source id returned in this run, otherwise it is dropped and listed as a
  research gap.
- **Model:** cheap tier `anthropic/claude-haiku-5.5` plans and solves; strong tier
  `google/gemini-4-hydrogen` (reasoning effort low) synthesizes, both through `openrouter()`.
  Embeddings: `openai/text-embedding-3-small` through `openrouter_embeddings()`. Prompts:
  `plan_v4`, `solve_v4`, `synthesize_v6`.
- **Tests:** recorded search responses; the Arabic-script check; facts without a valid source
  are dropped; duplicate results are removed across searches.

### 6.3 Gap analysis · Owner: TBD · Status: decided

Gap turns the four research results into a **ranked list of opportunities** (gp-schemas
`GapsOutput`). Design agreed with Youssef on 2026-12-11, after comparing with how Savills does
"site suitability per use" (absence, crowded → differentiate, format and price verdicts, each
naming the nearest competitor and its distance).

**Two situations.** Each opportunity is tagged with one, and one business type can appear in
both (cafés `saturated`, specialty coffee `missing`):

| Situation | Meaning | The proof it needs |
|---|---|---|
| `saturated` | Demand is already proven by the places that exist, so the concept wins by being different | Competitors' weak points and what customers complain about (SWOT weaknesses, low-star reviews) |
| `missing` | The area lacks it | That demand still exists: the nearest one is far, the segments fit, Market's market gaps support it |

**Three scores, kept separate (no weights).** For each opportunity the model gives 1–5 for:

| Criterion | 5 means | Typical evidence |
|---|---|---|
| `demand` | Strong demand, proven or clearly supported | market facts, segments, review counts of existing places |
| `competition` | Competitors are weak or far away | nearest place and count of the same kind, weaknesses, complaints |
| `fit` | Matches the segments and the site | class lean, audience, roads, landmarks, zoning |

Each score has a short reason and cites at least one id from the evidence sheet (below).
**Code** adds the three (`total`, 3–15) and sorts: total, then the weakest of the three scores,
then demand. The model never ranks and never computes. Adding them is the plain combination:
the three criteria count the same, as decided; no weights are invented.

| Fact | Type | Produced by | Source |
|---|---|---|---|
| Evidence sheet: every input fact with a short id (`S` site, `M` market, `L`/`A` segments, `C` competitor, `W` weakness, `R` low-star review, `N` count of places of a Google type and the nearest) | as in the input; `N` is computable | code (`gap/evidence.py`) | the input facts; `N` from `competitor_places` |
| Opportunities with situation, reason and three 1–5 scores | LLM reasoning over the sheet | strong model, one structured call | the ids it cites (≥ 1 per score) |
| `total` and `rank` | computable | code | the three scores |
| Nearest competitor of the same kind | computable | code, from the Google types the model names for the opportunity | `competitor_places` |

- **Pattern:** fixed workflow: `build_sheet` (code) → `score` (one structured LLM call) →
  `check_and_rank` (code). Not a critic loop: the Supervisor already reviews (5.9).
- **Input and tools:** reads `site_analysis`, `market`, `competitors`, `segments` and
  `competitor_places` from the state; **no tools**. Market's market gaps reach Gap as market
  facts (`Market gap (...)`), so only the ones with a source are used. Competitor items that
  say "not available" (placeholder values with source `expert` and confidence 0) and
  "Analytical:" lines (the Competitors model's own reasoning) are left out: they are not evidence.
- **Code checks:** an id that is not in the sheet is removed; a score left with no valid id
  drops the opportunity; a `missing` opportunity is dropped when Competitors found places of
  the same Google types inside the search radius (Q9: the inventory wins); an opportunity for a
  type outside the user's list is `origin = research`. Dropped ones are listed in `dropped`
  with the reason, for the Supervisor.
- **Every requested business type gets an answer:** at least one opportunity, or an entry in
  `not_suitable` with its reason and evidence. A requested type with neither (everything for
  it was dropped) is named in `dropped`; the Supervisor decides (rerun or escalate). Gap itself
  doesn't escalate: its inputs are already checked facts, and a missing one is an earlier
  agent's gap.
- **Model:** Claude Opus 5.5 through `openrouter()` (Youssef's choice, 2026-12-11): this is
  the main reasoning step and the input is large (a few hundred places).
- **Progress steps:** `comparing` (the model call), `checking_evidence`.
- **Existing place (5.10):** not built yet; the same two situations apply to the place
  itself (what it lacks vs. what it does badly against competitors).
- **Tests:** "an opportunity without valid evidence is dropped"; "a missing opportunity the
  inventory contradicts is dropped"; "code ranks by total, not the model's order"; a fixed
  model reply gives the same output.
- **Not yet measured:** no X3 experiment was run before the code; the first real run (run 5's
  saved input, Ivoire East) waits for OpenRouter credits.

### 6.4 Segments · Owner: TBD · Status: decided

| Fact | Type | Produced by | Source |
|---|---|---|---|
| Asking prices, instalments and plan lengths of apartments for sale in the area | retrieved | fixed searches on five property sites (`search`), read by the strong model | URLs (each value must be written in the fact it cites) |
| Standard monthly instalment, income needed, class lean (1–5) and its confidence | computable | `classify.py` over the facts above (only arithmetic in the agent; bands from `class_bands.json`) | function name + the cited facts |
| Who the surrounding places serve: age groups, gender lean, household types, lifestyle and spending, and whether this agrees with the housing signal | LLM reasoning over the Competitors places, the housing signal (H1) and the web facts it asked for | strong model | place ids (P…), web fact ids (S…), H1 |
| Segment size or share | retrieved or expert **only**, never estimated; this agent does not produce one | — | — |

- **Pattern (decided from X4, instead of the single tool-calling agent first drafted here):** a
  fixed workflow with one agent step. Fixed steps in code: 15 property-site searches → read →
  one search per compound found → read again → checks → class lean. Then the agent step: the
  model reads the Competitors places and the class lean and may ask for web searches **once**;
  code runs them; the model gives the final answer; code checks it. The model never calculates
  and never chooses the property searches.
- **Input and order:** the site, plus the Competitors result (`businesses`, `search_radius_m`,
  `summaries`) passed in by the caller; it does not run Competitors itself. It starts after
  Competitors finishes (the draft said after Site and Market: Segments no longer reads them).
  It runs before Gap.
- **Stop rule:** at most 15 + 12 property searches; at most 12 compound names; the model reads
  twice (a reply without `compounds` and `listings` is asked again, at most 3 calls per read);
  in the audience step one round of at most 16 searches.
- **Code checks:** a field counts only if what it says is in the fact it cites (text as written;
  numbers: every number is in the fact, and the period must not be only other periods); a
  monthly amount below 1,000 EGP is a misread; a number cut off by "..." is not read; a plan
  whose total (amount × years × 12) is over twice the largest price is rejected; a second
  reading from total prices (`price_check`) lowers the confidence one step when it points to
  another class; fewer than 3 usable sale units gives no class; an audience statement needs a
  kind (fact or inference), text and at least one id that exists, and its confidence never goes
  above medium.
- **Escalation:** (1) no class (fewer than 3 usable units) → asks for the class; (2) no housing
  price found; (3) no audience statement backed by an id; (4) a question the model raised about
  ids it cites. Each is one question with 2–4 choices; the expert's answer is kept as an `expert`
  fact. Demographic figures are not retrieved by this agent, so no share is estimated.
- **Output:** `SegmentsOutput` of gp-schemas: `class_lean` and `audience`; `by_business_type`
  stays empty until the per-type profiles (a later task) exist.
- **Model:** through `openrouter()`: strong tier `anthropic/claude-sonnet-5.5` reads the listings
  (X4 model comparison: the only model with a stable class on both test sites);
  `google/gemini-4-hydrogen` (reasoning effort low) writes the audience (the only one that
  searched). Prompts: `v15` (listings), `audience_v4`.
- **Tests:** "no usable instalment → asks for the class"; "no audience statement without a
  valid id"; "small numbers and cut-off numbers are not read"; "total over price is rejected";
  the model's searches are limited to one round; the expert's class becomes the output.

### 6.5 Competitors · Owner: TBD · Status: decided

| Fact | Type | Produced by | Source |
|---|---|---|---|
| Businesses within the search radius (the area's inventory, grouped by Google type) | retrieved | Google Places nearby search | Places API + query |
| Rating, price level, opening hours | retrieved | Places details | Places API |
| Search radius | computable | `competitor_radius(lat, lng)`, dynamic per location (**decided, Q7**) | function name |
| Category per business type the user named | LLM classification over retrieved data | cheap model | the place ids |
| Competitive summary per business type the user named | LLM over the facts above | cheap model | cited place ids |

- **Radius (decided: dynamic per location):** computed from how built-up the area around
  the pin is. Count the places/points of interest near the pin (OSM), then map that density
  to a radius: dense city streets get a small radius, while suburbs, new cities and desert
  roads get a larger one. The radius and its inputs are saved as a computable fact, so the
  user sees why it was chosen. (Proposal for the ranges, to tune with Ali: dense ≈ 0.5–1 km,
  suburban ≈ 2–3 km, desert road/highway ≈ 5–10 km.)
- **Pattern:** fixed workflow (row 2): radius → search → details → classify → summarize.
- **Search (fixed sweep):** every run searches the same Google types, grouped in categories
  (food and drink, retail, health, offices, entertainment, education, fitness and sports,
  hotels, services; `CATEGORIES` in `competitor/config.py`), each over the whole radius,
  ranked by popularity and capped at 10 per type. So each run sees the same variety, the
  best-known places come first, and a crowded type (clinics, cafes) cannot flood the
  output. The model then adds at most 8 searches for requested types the sweep misses.
  Radii: dense 7 km, suburban 8 km, sparse 12 km.
- **Escalation:** zero results for a requested business type (is it truly absent, or is the
  data missing?).
- **Model:** cheap tier throughout. Places results are cached by (lat/lng, radius, type).
- **Tests:** recorded Places responses; classification on fixed data; "zero results →
  escalates".

### 6.6 Supervisor · Owner: TBD · Status: decided

| Fact | Type | Produced by | Source |
|---|---|---|---|
| Review: coverage, contradictions, missing evidence, made-up citations | code checks + LLM review | functions + strong model | the items reviewed |
| `supervisor_review` (decision, rounds, open issues) | computable | code | the review |
| Recommended business types (with reasons) | LLM picks from Gap's ranked opportunities | strong model | the picked opportunity's evidence, copied by code |

Design decided 2026-12-11. It follows the EDGE paper (Hou et al., *EDGE: Error Dependency
Graph-Guided Multi-Error Attribution in Multi-Agent LLM Systems*, Findings of EMNLP 2026)
where it fits our case: our dependency graph is not learned from data, it is the flow itself
(who reads what), which we already know.

- **The flow as data** (`flow.py`): each agent says what it reads and writes. The graph's
  edges, "who comes before whom" for blame, and what reruns all come from that one list, so
  the Supervisor never names an agent and keeps working when the graph changes. A rerun starts
  again from the first agents; every agent node does real work only if it has no saved answer,
  its inputs changed, or it was flagged. Otherwise it keeps its saved answer at once.
- **Items.** The Supervisor numbers every item of every agent (`site_analysis.f0`, ...):
  facts (gp-schemas `Fact`), sourced values (Competitors' `SourcedValue`s) and claims (Gap's
  opportunities and verdicts, Segments' statements and class lean). A claim's cited facts are
  copies of what its agent read; code traces each one to the earlier item with the same
  source. "Not available" placeholders (source `expert`, confidence 0) are not items.
- **Step 1, code checks (no LLM):** every item has usable evidence (an expert fact must name
  its escalation); every requested business type has competitors or an expert answer; Gap
  answers every covered requested type (an opportunity or a not-suitable verdict); every cited
  fact comes from something its agent read. Each check has one possible owner, so it blames
  that agent directly. Before the last round, a failed check reruns the agent without calling
  the LLM (cheap, certain).
- **Step 2, LLM review in two passes.** Pass 1 sees the flow, every summary and every item in
  a compact form (one line per competitor, long values cut) and reports problems between
  agents, each with a kind: `contradiction`, `built_on_wrong_fact`, `unsupported` or
  `other`. Pass 2 runs only when pass 1 found problems: code finds the later items that cite
  a wrong item, and the LLM says which of those really rely on it; those agents are told
  (`uses_wrong_fact`). EDGE found that a targeted second pass works better than putting
  everything in one static prompt (its Table 2), and long inputs hurt.
- **Step 3, blame (code):** IDs the LLM made up are dropped, and the blamed agent must own one
  of the items. `built_on_wrong_fact` blames the earliest owner (the cause; the agents after it
  rerun anyway: EDGE's "repair the upstream node, not the symptom"). `contradiction` blames
  the later owner, which read the other's item and still disagreed, unless the LLM gives an
  evidence reason. Between parallel agents, without an evidence reason, the expert decides.
- **Step 4, a rerun is a test of the blame** (EDGE's counterfactual check, section 3.3): each
  issue sent with a rerun is marked `fixed` or `still there` at the next review
  (`supervisor_history`). It is still there when the same agent is blamed again about any of
  the same items (found by where they sit in its output), whatever kind of problem the LLM
  calls it this time: in the first real run, a contradiction about Segments' class lean came
  back as "unsupported". An issue still there is not sent to the same agent again: it goes to
  the expert when another agent could be the cause, otherwise it stays as an open issue.
- **The expert's own answers** (decided 2026-12-12, after the first real run): when the
  blamed agent's item comes from an answer the expert gave (found by the escalation id it
  carries: an expert fact's source, a Segments statement's `based_on`, the class lean's note),
  a rerun can't fix it: the agent would only reuse the same answer. So the Supervisor asks the
  expert instead: "Your earlier answer was X. The review found this problem. Keep it, or give
  a corrected one?" The question uses the earlier question's field, so a corrected answer is
  the one the agent reuses when it reruns (feedback kind `expert_corrected`). A kept answer
  means no rerun; the problem is listed as an open issue, noting the expert kept it. The
  expert is never asked twice about the same answer in a run, and in the last round the
  problem is only listed. Example: Segments found 0 housing units, so the expert named class
  5; the review found budget-friendly customers; the expert is asked to keep class 5 or
  correct it.
- **Stop rule:** at most 2 rerun rounds; then it finishes and lists the open issues in
  `supervisor_review`. The last round always runs the LLM review, so contradictions are
  reported even when a code check keeps failing.
- **Escalation:** problems between agents it can't settle (parallel agents without evidence,
  or a rerun that didn't fix it): the expert picks the wrong agent or says both are right.
  And problems with the expert's own answers (above): the expert keeps or corrects them.
- **Recommendations:** after finishing, one call picks the opportunities to recommend from
  Gap's ranked list (by id, at most one per business type) and writes the reasons, knowing the
  open issues. Code builds each `RecommendedBusinessType` with the evidence of the
  opportunity it picked, so a recommendation always rests on facts Gap already checked. No
  opportunity: no recommendation.
- **Model:** Claude Sonnet 5.5 through `openrouter()` (strong tier) for both passes and the
  recommendation. X6 may change it.
- **Calls per run:** 1 review per round (0 while a check fails before the last round), plus
  1 second pass when there are candidates, plus 1 recommendation: 2–7 calls.
- **Tests:** "a fact without evidence triggers a rerun" (without the LLM); the stop rule at 2
  rounds; a problem still there after its rerun is not sent again; the blame rules; the
  second pass; a parallel contradiction goes to the expert; recommendations only from real
  opportunities.
- **Option for later: debate for the judgment calls.** Inside the LLM review, a multi-agent
  debate (one agent argues for a conclusion, one attacks it, a judge decides) can catch weak
  reasoning a single reviewer misses. Add it **only** for contradictions and recommendations,
  and only if X6 test cases show the single reviewer missing things. The code checks never go
  through debate. Comparing the two on the same cases is a useful result for the report.

---

## 7. Decisions (were open questions)

| # | Question | Options | Decision |
|---|---|---|---|
| Q1 | Evidence schema in section 5.2 | — | **Decided: as proposed** |
| Q2 | Checkpointer for paused runs | — | **Decided: Postgres on Supabase** |
| Q3 | Scope ranking in section 4 | — | **Decided: as proposed** |
| Q4 | Expert doesn't answer in time | — | **Decided: remind, then stop waiting.** Defaults: reminder after **30 min**, stop after **24 h**, reminder in the app only for v1 (email/WhatsApp later), and a stopped run **can be restarted** from its saved checkpoint. Tune the times after the first test with Ali |
| Q5 | Agent owners | — | **Decided: assign at the Sprint 2 meeting**; each owner then updates their section 6 section (see section 6 process) |
| Q6 | Elevation data source | — | **Decided: Google Elevation API** (same key as Places) |
| Q7 | Competitor search radius | — | **Decided: dynamic per location** (density-based, section 6.5); start with the ranges in section 6.5 and tune them with Ali |
| Q8 | Progress rename | — | **Decided: first in Sprint 2.** gp-schemas done; backend and frontend follow with the submodule bump |
| Q10 | Research tools (A3 experiments, `experiments/tools/*/reports/`) | — | **Decided:** Google Places (New) for businesses (not Foursquare); OpenStreetMap from a local copy of Geofabrik's Egypt extract for roads and land use (the public Overpass servers answered 7 of 80 calls); Google Routes with traffic for drive times (added to A3); Google Elevation (Q6); Serper for web and social search (not Tavily). OSM covers Greater Cairo, the Sokhna coast, New Mansoura and New Sohag; add an area by adding a box and rebuilding |
| Q9 | Supply-side data for Gap analysis (section 6.3) | (a) Market research collects basic supply info (what already exists in the area); (b) move a light Places count before Gap; (c) leave Gap demand-only and let the Supervisor check gaps against Competitors | **Decided: Segments and Competitors run before Gap.** Gap reads the full Competitors inventory (a fuller form of option b), so it compares demand against real supply |
| Q11 | Where review data comes from for an existing place (section 5.10) | (a) Places details + web search + `read_page` on review pages; (b) a reviews scraper/API (e.g. for Booking, TripAdvisor) | **Open:** start with (a), since it reuses tools we have; move to (b) only if (a) misses most reviews on the test place |
