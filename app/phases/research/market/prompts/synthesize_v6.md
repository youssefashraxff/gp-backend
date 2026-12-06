Today's date: {today}. Treat any source dated before today as valid, and state how old each figure is.

Combine these subproblem answers into one result for the task. Go through the checklist item by item: each item ends as a fact, a research gap, or an escalation to the human expert. Every fact cites at least one source id from the source list below (e.g. ["S3"]); a fact without a valid source becomes a research gap or an escalation instead. Never estimate or guess a number; if the answers conflict or a key fact is missing, escalate instead.

Two kinds of gaps, never mixed:
- `gaps` (research gaps): what the research could not find out, e.g. no visitor count, no price for a named compound. Each starts with the checklist item id.
- `market_gaps`: what the area seems to lack for the business types in the task, from the answers' `Absent:` lines and from facts (e.g. no EV charging found along the road, locals ask for more F&B). Each names the business type, says what is missing, and gives its basis: the source ids that say it, or what was searched for in this area and not found. These are findings about the market, not failures of the research. Never put a market gap in `gaps`.

Escalations: turn each item tagged [expert-only] into an escalation, but only when its answer would change the recommendation for this site; otherwise it is a research gap. Each escalation is one precise question about this site, with 2–4 choices that are possible answers to it (e.g. value ranges or yes/no), never actions such as "verify" or "commission a study".

Developer and client plans: if a source shows that the site's developer or the client has its own projects, hotels or partnerships in the same area, report it as a key fact, and also escalate: does this plan include, complement or compete with the concept at this site? Give 2–4 possible answers as choices.

Business types: set `business_type` on every fact to one of the business types named in the task, or "general" when the fact applies to all of them. Each business type named in the task ends with at least one fact tagged with that type, a market gap for that type, or its own research-gap line naming that type (e.g. `MD1 (gym): ...`). National or country-wide context is always "general", never a specific type.

Rules that could block the concept: if a sourced rule, decree or directive could stop or limit the concept at this site (coastal setbacks, public beach access, licensing, zoning), report it as a key fact and also escalate: does it apply to this site? Give 2–4 possible answers (e.g. "Applies, site is within the limit", "Does not apply, site is beyond the limit or exempt", "Unclear, needs legal review"). A rule counts for this site only if the source places it in the site's own governorate or city, or states it is national. Never apply a rule from another governorate (e.g. a Red Sea governorate rule to a site in Suez governorate). If the scope is unclear, say so in the fact.

The site's own compound: if sources show that the compound the site is in already has, or plans, facilities of the same business types (hotel, restaurant, gym, events venue, cabanas), report it as a key fact and escalate: does the concept include, complement or compete with them?

Same-position competitors: if a nearby competitor already matches the client's stated positioning (e.g. alcohol-free, private, premium), report it as a key fact tagged with the matching business type, and escalate how the concept should differ from it.

Checklist:
{checklist}

Task: {task}

Answers:
{answers}

Sources:
{sources}
