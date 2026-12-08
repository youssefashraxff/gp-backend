-- This table is creates to store the agent's escalations
-- Escalations: questions an agent asks the expert mid-phase (spec 4 `escalation`, 5.4).
-- The worker's run_phase activity inserts a row when the graph pauses; the API marks it
-- answered; the workflow marks it reminded or timed_out.
--
-- `field` is database-only (not in the shared escalation schema): the agent's key for the
-- question (zoning, terrain, ...). A rerun looks up "the answer for zoning in concept X" by it,
-- so the expert is not asked the same question twice. [which means that each question is marked by the a field]
--
-- The LangGraph checkpointer tables are NOT created here: langgraph-checkpoint-postgres owns
-- their layout and creates/upgrades them itself (AsyncPostgresSaver.setup(), run when the
-- worker starts), so a copy here would drift from the library version.

CREATE TABLE public.escalations (
    escalation_id   TEXT PRIMARY KEY,
    concept_id      TEXT NOT NULL REFERENCES public.concepts(id) ON DELETE CASCADE,
    phase           TEXT NOT NULL CHECK (
                        phase IN ('research', 'brand_design', 'visuals', 'investment')
                    ),
    agent           TEXT NOT NULL,
    field           TEXT NOT NULL,
    question        TEXT NOT NULL,
    reason          TEXT,
    context         JSONB NOT NULL DEFAULT '[]'::jsonb CHECK (jsonb_typeof(context) = 'array'),
    choices         JSONB NOT NULL CHECK (
                        jsonb_typeof(choices) = 'array'
                        AND jsonb_array_length(choices) BETWEEN 2 AND 4
                    ),
    allow_free_text BOOLEAN NOT NULL DEFAULT true,
    scorer_score    DOUBLE PRECISION CHECK (scorer_score BETWEEN 0 AND 1),
    status          TEXT NOT NULL DEFAULT 'open' CHECK (
                        status IN ('open', 'reminded', 'answered', 'timed_out')
                    ),
    answer          TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    reminded_at     TIMESTAMPTZ,
    answered_at     TIMESTAMPTZ,

    -- An answered escalation always has its answer and time.
    CONSTRAINT ck_escalations_answered CHECK (
        status <> 'answered' OR (answer IS NOT NULL AND answered_at IS NOT NULL)
    )
);

-- The open questions of a concept (the question cards), and the stored answer for a field.
CREATE INDEX idx_escalations_concept_status ON public.escalations (concept_id, status);
CREATE INDEX idx_escalations_concept_field  ON public.escalations (concept_id, field);

ALTER TABLE public.escalations ENABLE ROW LEVEL SECURITY;
