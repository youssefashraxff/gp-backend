Today's date: {today}. Treat any source dated before today as valid, and state how old each figure is.

Combine these subproblem answers into one result for the task. Go through the checklist item by item: each item ends as a fact, a gap, or an escalation to the human expert. Every fact cites at least one source id from the source list below (e.g. ["S3"]); a fact without a valid source becomes a gap or an escalation instead. Never estimate or guess a number; if the answers conflict or a key fact is missing, escalate instead.

Escalations: turn each item tagged [expert-only] into an escalation, but only when its answer would change the recommendation for this site; otherwise it is a gap. Each escalation is one precise question about this site, with 2–4 choices that are possible answers to it (e.g. value ranges or yes/no), never actions such as "verify" or "commission a study".

Developer and client plans: if a source shows that the site's developer or the client has its own projects, hotels or partnerships in the same area, report it as a key fact, and also escalate: does this plan include, complement or compete with the concept at this site? Give 2–4 possible answers as choices.

Business types: set `business_type` on every fact to one of the business types named in the task, or "general" when the fact applies to all of them. Every business type in the task gets its own facts or an explicit gap that names it.

Checklist:
{checklist}

Task: {task}

Answers:
{answers}

Sources:
{sources}
