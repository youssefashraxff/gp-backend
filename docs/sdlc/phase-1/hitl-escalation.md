# Human-in-the-loop escalation: how it works and how to use it

This document explains how an agent asks the expert a question in the middle of a phase, how
the run waits for the answer, and how it continues. It also records the decisions we made and
explains how to connect another agent.

Read it with `spec.md` section 5.4 (the design) and `plan.md` tasks A6, A7, C1–C3.

---

## 1. In one paragraph

When an agent can't get a fact from a source (for example the zoning of a plot, or a tool that
failed), it does **not guess**. It asks the expert. All the questions of one agent go into
**one pause**. The LangGraph graph stops and is kept in a checkpointer. The Temporal workflow
waits for the answers (a reminder after 30 minutes, it gives up after 24 hours). The expert
answers through the API, one question at a time. When every question is answered, the
workflow resumes the graph from where it stopped, each answer becomes an `expert` fact (cited
like any other fact), and the result is saved.

---

## 2. Who owns what

| Part | Owns | Code |
|---|---|---|
| **Agent (LangGraph)** | Which questions it has, and what it does with the answers | `app/phases/research/<agent>/` |
| **Shared escalation module** | Deciding (`should_escalate()`), one pause (`interrupt()`), checking answers | `app/shared/hitl/` |
| **Phase interface** | Running and resuming the phase's graph with the checkpointer | `app/phases/research/interface.py` |
| **Activities (Temporal)** | **All database writes** for the run: the questions, the result | `app/orchestrator/activities.py` |
| **Workflow (Temporal)** | Waiting for the answers, reminder, timeout, resuming | `app/orchestrator/workflows.py` |
| **API (FastAPI)** | Listing the questions, saving an answer, signalling the workflow | `app/api/routes/escalations.py` |
| **Database (Supabase)** | `concepts`, `escalations`, `phase_results`, and the checkpointer tables | `supabase/migrations/` |

---

## 3. The flow, step by step

```mermaid
sequenceDiagram
    participant UI as Frontend
    participant API as FastAPI
    participant WF as Temporal workflow
    participant ACT as Activities
    participant G as Research graph (LangGraph)
    participant DB as Supabase

    UI->>API: POST /concept
    API->>DB: save the concept row
    API->>WF: start workflow (id = concept_id)
    WF->>ACT: run_phase(research)
    ACT->>G: run the graph
    G->>G: agent works, then decide: should_escalate() per field
    G->>DB: (read only) earlier answer for this field?
    G-->>ACT: interrupt(): all the agent's questions
    ACT->>DB: save the escalation rows (status open)
    ACT-->>WF: waiting_for_expert + questions
    UI->>API: GET /concept/{id}/escalations
    UI->>API: POST .../escalation/{escalation_id}/answer (one per question)
    API->>DB: save the answer (status answered)
    API->>WF: signal expert_answer
    WF->>ACT: resume_phase(answers) once ALL are answered
    ACT->>G: resume from the checkpoint
    G-->>ACT: finished output (answers are expert facts)
    WF->>ACT: save_phase_result
    ACT->>DB: new row in phase_results (version 1, 2, ...)
```

1. `POST /concept`: FastAPI makes the `concept_id` (`c_<uuid>`), saves the concept row, and
   starts the workflow with the same id.
2. The workflow calls the `run_phase` activity, which runs the research graph.
3. Each agent does its work. For every open question it calls `Escalator.decide()`, which runs
   `should_escalate()`:
   - a field already answered **for this concept** → the stored answer is reused, nothing is
     asked;
   - otherwise the question is queued.
4. `Escalator.ask()` makes **one** `interrupt()` with all the agent's questions. The whole
   research graph pauses and is kept in the checkpointer.
5. `run_phase` saves the questions in the `escalations` table (status `open`) and returns
   `waiting_for_expert`.
6. The workflow waits. After 30 minutes the open questions become `reminded`; after 24 hours
   they become `timed_out` and the run stops as failed.
7. The frontend lists the questions (`GET /concept/{id}/escalations`) and sends one answer at a
   time (`POST .../answer`). The API saves the answer (status `answered`), then signals the
   workflow.
8. When **every** question of the pause has an answer, the workflow calls `resume_phase`. The
   graph continues from the checkpoint (the costly analysis is not run again).
9. Each answer becomes an `expert` fact whose source is its `escalation_id`. The agent rewrites
   its summary with the answers.
10. The resumed phase may pause again with new questions; the workflow then waits again (steps
    5–9).
11. When the phase is done, `save_phase_result` saves the result in `phase_results`.

---

## 4. Decisions and why

| Decision | Why |
|---|---|
| **One pause per agent, with all its questions** | The expert answers once instead of being interrupted for each question. |
| **The graph never writes to the database** | LangGraph re-runs a paused node from its first line on resume. A write inside the graph would run twice and could overwrite the expert's answer. The activities and the API write instead. The graph only *reads* (earlier answers). |
| **`decide` and `ask` are separate nodes** | Same reason: the node that pauses is re-run on resume, so nothing costly (LLM, APIs) may come before `ask()` in that node. |
| **Every question needs a `field`** | It is the agent's short, stable key for the question (`zoning`, `drive_times`, ...). It is saved in the table, and earlier answers are found by it. |
| **`field` is a database column only** | The frontend doesn't need it, so it is not in the shared escalation schema. |
| **We don't make a field from the question text** | Wording changes would lose earlier answers, text with changing values never matches, and cut-off text can give two questions the same field (a wrong answer reused). |
| **Stable `escalation_id`: `<concept_id>:<phase>:<agent>:<field>`** | A retried node and the expert's answer always refer to the same question. |
| **Answers are reused per concept and field** | A field answered before is not asked again on a rerun. Answers are never reused across concepts (another site needs its own answer). |
| **One answer per API request** | Keeps the frontend simple (one question card at a time). The workflow resumes only when all questions of the pause are answered. |
| **The API saves the answer, then signals the workflow** | If the signal fails, the answer is undone so the expert can try again. A second answer to the same question is refused (409). |
| **Reminder after 30 min, give up after 24 h** | Workflow timers cost nothing while waiting. A timed-out run stops as failed (spec Q4). |
| **Escalation rows are never deleted** | They are the record of what was asked and what happened (needed for evaluation). They only go when their concept is deleted (ON DELETE CASCADE). |
| **Postgres checkpointer** (`DATABASE_URL`) | A run can wait hours, so the paused graph must survive a worker restart. Without `DATABASE_URL`, an in-memory checkpointer is used (local runs and tests only). |
| **FastAPI makes the `concept_id`** | The same id is needed at once by the workflow, the escalation ids, the URLs and the database rows. In the database the column is `id`; in the schema it is `concept_id`. |
| **`save_phase_result` saves a new version each time, and is safe to retry** | Old versions are kept. If Temporal retries after a save that worked, the newest version is returned instead of saving a copy. |
| **Tests never use the real Supabase or Postgres** | `tests/conftest.py` turns them off even when `.env` has the keys. |
| **The decision is one small function** | `should_escalate(candidates)` asks when there is no source or the sources disagree (spec FR-7). The three escalation papers (ARIA, DiverseAgentEntropy, supervised uncertainty) plug in there later, so no agent changes when they arrive. |

---

## 5. Code map

| File | What it does |
|---|---|
| `app/shared/hitl/decide.py` | **`should_escalate()`**: the one central decision. The escalation papers are added here. |
| `app/shared/hitl/escalation.py` | **`Escalator(phase, agent)`**: `decide()` (reuse an earlier answer, or queue the question), `ask()` (one pause) and `nodes()` (the two graph nodes). Every agent imports it. |
| `app/shared/hitl/checkpointer.py` | The LangGraph checkpointer (Postgres or in memory). |
| `app/shared/phase_contract.py` | `WaitingForExpert`, `PhaseOutcome`, `run()` and `resume()`. |
| `app/shared/db.py` | Concept, phase result and escalation functions (`latest_answer()` finds an earlier answer). |
| `app/phases/research/site/site_analysis.py` | Example user: `ESCALATOR.nodes(...)` with the site's `answer_fact` / `schema_fact` (in `site/tools/facts.py`). |
| `app/phases/research/graph.py` | The research graph; the site agent is a real node, the others are still the stub. |
| `app/phases/research/interface.py` | `run()` / `resume()` for the research phase. |
| `app/orchestrator/activities.py` | `run_phase`, `resume_phase`, `mark_escalations`, `save_phase_result`. |
| `app/orchestrator/workflows.py` | `ConceptWorkflow`: the wait, reminder, timeout and resume. |
| `app/api/routes/escalations.py` | The escalation routes. |
| `supabase/migrations/20261208150000_escalations.sql` | The `escalations` table. |

---

## 6. Database

**`escalations`**: one row per question.

| Column | Meaning |
|---|---|
| `escalation_id` | `<concept_id>:<phase>:<agent>:<field>` (primary key) |
| `concept_id` | The concept (deleted with it) |
| `phase`, `agent`, `field` | Where it comes from; `field` is the agent's key |
| `question`, `reason`, `context`, `choices`, `allow_free_text` | What the expert sees (`context` = the agent's facts with their sources; 2–4 choices) |
| `status` | `open` → `reminded` → `answered` or `timed_out` |
| `answer`, `answered_at`, `reminded_at`, `created_at` | What happened and when |

Row Level Security is on with no rules: the frontend's public key can't read it; the backend's
service key can.

**`phase_results`**: one row per saved version of a phase result (version 1, 2, ...).

**Checkpointer tables** (`checkpoints`, `checkpoint_writes`, ...): created by the worker at
start-up when `DATABASE_URL` is set. Not in our migrations: the library owns their layout.

---

## 7. API for the frontend

| Endpoint | Use |
|---|---|
| `GET /concept/{id}/escalations` | The open questions (one pause can ask several). |
| `GET /concept/{id}/escalation/{escalation_id}` | One question (404 if unknown). |
| `POST /concept/{id}/escalation/{escalation_id}/answer` | Body `{"answer": "..."}`. Empty → 422; not one of the choices when free text isn't allowed → 422; already answered or timed out → 409; the run can't be reached → 503 (the answer is undone). |
| `WS /ws/concept/{id}` | While waiting: `progress_status = waiting_for_expert`, `escalation_id` = the first open question. |

---

## 8. How to test

**Automated (CI):** `pytest` and `pyright`. The tests use fakes: no network, no real database.

**Try the site agent alone** (asks the questions in the terminal, no database):
`python -m scripts.try_site_agent experiments/test_sites/site_01.json`

**Full end-to-end test (API + worker + Temporal):**
1. `docker compose up -d` (Temporal; UI on http://localhost:8233).
2. `uvicorn app.api.main:app --reload` and, in another terminal, `python -m app.worker.main`.
3. `POST /concept` with a site → the workflow (id = concept id) shows `waiting_for_expert`.
4. `GET /concept/{id}/escalations` → answer each with `POST .../answer`.
5. The workflow resumes, saves the result and completes; `phase_results` has a row.

---

## 9. How to connect another agent

Everything is in `app/shared/hitl/`; an agent only imports it. The site agent is the example
(`site/site_analysis.py`).

**1. Give every question a `field`**: short, stable, describing *what is unknown*, so one
stored answer covers every case that asks the same thing. Keep them in `state["escalations"]`:

```python
{"field": "area_density", **ask("Can we confirm the area's density?", reason, choices)}
```

Add `"candidates": [fact_a, fact_b]` when the agent found values: it then asks only if they
disagree. Once field names are saved in the database, changing them loses earlier answers.

**2. Add the two shared nodes** to your graph:

```python
from app.shared.hitl.escalation import Escalator

ESCALATOR = Escalator(phase=PhaseName.research, agent="competitors")
decide_node, ask_node = ESCALATOR.nodes(lookup, to_fact=my_answer_fact, to_schema=my_schema_fact)
builder.add_node("decide_escalations", decide_node)
builder.add_node("ask_expert", ask_node)  # pauses here; runs after "decide_escalations" if
                                          # state["to_ask"] is not empty
```

`to_fact` turns an expert answer into one of your facts; `to_schema` turns one of your facts
into a gp-schemas Fact (what the expert sees).

**3. Make your agent a real node of the research graph** (`app/phases/research/graph.py`),
like `site_analysis`, with `checkpointer=None` (it uses the parent's).

Don't write to the database from your agent: the activities and the API do it.

---

## 10. Setup

`.env`:

| Variable | Needed for |
|---|---|
| `SUPABASE_URL`, `SUPABASE_SERVICE_KEY` | The database (concepts, escalations, results, earlier answers) |
| `DATABASE_URL` | The Postgres checkpointer (Project Settings → Database → Connection string, session pooler). Empty: in-memory checkpointer. Never commit it. |
| `TEMPORAL_ADDRESS`, `TEMPORAL_NAMESPACE` | The workflow (`localhost:7233`, `default`) |
| Model and tool keys | The agents |

The migration `supabase/migrations/20261208150000_escalations.sql` must be applied on the
Supabase project (SQL editor, or `supabase db push` if the team uses the CLI).

---

## 11. Known issues and open work

| Item | State |
|---|---|
| **Windows + `DATABASE_URL`** | psycopg can't use Windows' default event loop, so the worker crashes at start-up with the Postgres checkpointer. Without `DATABASE_URL` it works. Fix: run the worker with `asyncio.SelectorEventLoop` on Windows (a small `run_async()` helper). |
| **Concept status** | `concepts.status` is never updated (stays `created`). Needs an activity calling `db.update_concept_status`, and a team decision: after research, `awaiting_approval` or `completed`? |
| **Other research agents** | Market, segments, competitors and gaps are still the stub in the research graph (their owners connect them, section 9). |
| **Competitors `field`** | A patch adds `field=` to all competitors questions (`area_density`, `site_coordinates`, `competitors_<type>`, `competitors_<type>_skipped`). To be agreed with the competitors owner. |
| **The papers** | `should_escalate()` is the spec FR-7 rule for now. Next: a disagreement score (DiverseAgentEntropy), a trained scorer (supervised uncertainty) filling `scorer_score`, and saving every decision as training data. All plug into `should_escalate()`. |

---

## 12. The PRs, in merge order

| PR | Branch | Plan task |
|---|---|---|
| 0 | `feature/123tcvwqu9b-should-escalate` | C1 (the decision) |
| 1 | `feature/A7-C1-escalation-module` | A7, C1 (table, shared module) |
| 2 | `feature/B1-site-agent-escalation` | B1 (site agent uses the module) |
| 3 | `feature/A6-site-in-research-phase` | A6, C1 (research phase, activities save questions and result) |
| 4 | `feature/C2-C3-workflow-and-escalation-routes` | C2, C3 (workflow wait, routes) |

Each PR is built on the one before, so they must be merged in this order.
