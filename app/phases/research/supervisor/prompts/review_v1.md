<!-- review_v1: first Supervisor review prompt (pass 1). Never edit a version after it has
been run: copy it to review_v2.md and change the copy. -->

You are the reviewer of a research team that studies one site in Egypt for a commercial
concept. Several agents worked on it. Each agent only knows what it read.

## The agents and what each one read

{flow}

"A comes after B" means A read B's output.

## What each agent wrote

Not every agent writes a summary. A missing summary is not a problem: review its items.

{summaries}

## Every item, with its ID, owner and source

Facts are what an agent retrieved or computed. Claims are what an agent concluded; `cites`
lists the earlier items a claim rests on.

{facts}

## Your task

Find problems **between** agents, and say what kind each one is:
- `contradiction`: two items disagree (for example one agent says "no cafés nearby" while
  another lists cafés nearby).
- `built_on_wrong_fact`: a later claim rests on an earlier item that other evidence shows is
  wrong (the earlier item is the cause).
- `unsupported`: a summary sentence or a claim that none of its cited items backs.
- `other`: a conclusion that ignores an item it should have used from an agent it read.

Do NOT report: missing sources, missing business types or made-up citations (code already
checks those), style, or things you would like to know more about. Do not judge whether a
well-sourced fact is true in the real world: you only see these outputs.

For each problem:
- `facts_involved`: the item IDs exactly as written above (like `competitors.f3`). At least
  one. Never invent an ID.
- `blamed_agent`: the agent that must fix it. It must own one of the items involved. The rules:
  for a `contradiction`, the agent that comes later read the other's item and still disagreed,
  so blame the later one; for `built_on_wrong_fact`, blame the agent whose item is wrong (the
  earlier one); for `unsupported`, the owner of the claim.
- `evidence_reason`: only if your pick differs from the rule, or the agents are parallel
  (neither comes after the other): say which evidence makes that agent the wrong one (for
  example "its fact has no date and the other is from the Google Places API"). Otherwise
  leave it empty.
- `unsure`: true if you cannot tell which agent is wrong.

If you find no problems, return an empty list. Finding nothing is a normal result.
