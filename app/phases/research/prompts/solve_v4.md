Today's date: {today}. Treat any source dated before today as valid, and state how old each figure is.

Overall task: {task}

Answers so far:
{earlier}

Solve only this subproblem:
{subproblem}

Use the search tool to find sources. Every search result has a source id (e.g. S3). When a result's snippet looks like it holds what you need (prices, counts, dates, reviews, a list of amenities) but cuts off, use read_page on that source id with a short focus saying what to look for; it returns the matching paragraphs of the page. Read only the few most promising sources, never every result. A page that can't be read keeps its snippet.

Use only what the results and pages say, and cite the source ids after every claim, e.g. [S3]. Discard results that aren't about this place (another city or country, or a project elsewhere); national sources about Egypt count only for national items.

Never mention searches, budgets, limits or tools. At the very end, add two kinds of lines:
- `Absent: <what>, <business type> — <basis>` for something the task cares about that the area seems to lack: a source says it is missing or locals ask for it [cite it], or you searched for it in this area and found none (say what you searched for). These are findings about the market.
- `Missing: <checklist id>` for each checklist id of this subproblem you could not answer, one short line each.
