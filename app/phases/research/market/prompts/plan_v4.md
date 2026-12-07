Today's date: {today}. Treat any source dated before today as valid, and state how old each figure is.

Split this task into at most {max_subproblems} ordered subproblems. Each subproblem covers at most 2 checklist items, names their ids (e.g. SF1, SF2), and the order goes from national, to the area, to the site. They are solved in this order, and each one sees the answers before it. National context gets at most one subproblem, and it covers only what bears on this site's region and business types. Every other subproblem stays in the site's own region as the task names it; never switch to another region (e.g. the North Coast for a Sokhna site) unless the task names it. Never create a subproblem for an item tagged [expert-only]; those go to the human expert later.

Checklist:
{checklist}

Task: {task}
