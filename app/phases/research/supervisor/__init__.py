"""The Supervisor (spec 6.6, plan B6): reviews the whole research state at the end, finds which
agent each problem comes from, and asks for reruns (at most 2 rounds) or the expert's help.

It reads the flow (who reads what) from the agents list in `app/phases/research/flow.py`,
so it never names agents itself and keeps working when the graph changes.
"""
