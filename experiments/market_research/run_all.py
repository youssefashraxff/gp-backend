"""Run the whole X2 comparison from one file (suite.json) and pack the results into a zip.

    python -m experiments.market_research.run_all --check           # keys + one tiny call per model
    python -m experiments.market_research.run_all                   # every step, in order
    python -m experiments.market_research.run_all --steps 1         # only step 1
    python -m experiments.market_research.run_all --steps 2,3       # continue later
    python -m experiments.market_research.run_all --suite path/to/suites/my_suite.json

The steps (each answers one X2 item left; each one uses the winner of the one before it,
unless suite.json names a model):

    1 tool use     every model x agent prompt, real tool calling, search only
    2 call limit   the step 1 winner at each call limit
    3 synthesis    every synthesis model x prompt on the SAME sources (the step 2 winner's)
    4 judge        optional: an LLM judge checks each fact against its sources

At the end: bundles/<suite>_<time>/ with report.md (one ranked table per step), the CSVs,
suite.json and the run files, zipped. Hand that zip back for the decision.

Costs in the report are at list price (model_prices.json) even when a free tier was used,
so quality can be weighed against what the model would cost in production.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.shared.settings import settings
from experiments.market_research.judge import (
    COLUMNS as JUDGE_COLUMNS,
)
from experiments.market_research.judge import (
    JUDGE_FILE,
    VERDICTS_FILE,
    append_verdicts,
    judge_run_detailed,
)
from experiments.market_research.pipeline import Variant
from experiments.market_research.report import _rows, build, to_markdown
from experiments.market_research.run import METRICS_FILE, run_variant
from experiments.shared.llm import LLMError, chat, parse_json
from experiments.shared.runner import site_ids

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
BUNDLES = HERE / "bundles"


def _checklist(suite: dict[str, Any]) -> str:
    return suite.get("checklist", "checklist_v1")


def _reasoning(suite: dict[str, Any], model: str) -> int | None:
    """The model's thinking budget from suite["reasoning_max_tokens"], if it has one."""
    return suite.get("reasoning_max_tokens", {}).get(model)


def _tag(suite: dict[str, Any], step: int) -> str:
    return f"suite:{suite['name']}:step{step}"


def _step_rows(suite: dict[str, Any], step: int) -> list[dict[str, str]]:
    return [r for r in _rows(METRICS_FILE) if r["notes"].startswith(_tag(suite, step))]


def _winner(suite: dict[str, Any], step: int) -> dict[str, Any]:
    table = build(_step_rows(suite, step), _rows(JUDGE_FILE))
    passing = [e for e in table if e["runs"] and e["gates_passed"] == e["runs"]]
    if not passing:
        raise SystemExit(f"Step {step} has no variant that passed every gate: check report.md")
    return passing[0]


def _parse_stage_a(variant_key: str) -> tuple[Any, str, str, int]:
    """'A[tools|gemini/x|agent_v1|limit6] B[-]' -> ('tools', 'gemini/x', 'agent_v1', 6).
    Extra turn-control tags (|noparallel, |turn1) are parsed by _parse_turn_controls."""
    inner = variant_key.split("A[", 1)[1].split("]", 1)[0]
    pattern, model, prompt, limit = inner.split("|")[:4]
    return pattern, model, prompt, int(limit.removeprefix("limit"))


def _parse_turn_controls(variant_key: str) -> tuple[bool | None, int | None]:
    """Read optional '|noparallel' and '|turnN' suffixes from a stage A variant key."""
    inner = variant_key.split("A[", 1)[1].split("]", 1)[0]
    parallel: bool | None = None
    max_per_turn: int | None = None
    for part in inner.split("|")[4:]:
        if part == "noparallel":
            parallel = False
        elif part.startswith("turn") and part[4:].isdigit():
            max_per_turn = int(part[4:])
    return parallel, max_per_turn


def _parse_strict_arabic(variant_key: str) -> bool:
    """True when a stage A variant key carries the '|strictar' guard suffix."""
    inner = variant_key.split("A[", 1)[1].split("]", 1)[0]
    return "strictar" in inner.split("|")[4:]


def _parse_dedup_queries(variant_key: str) -> bool:
    """True when a stage A variant key carries the '|dedupq' guard suffix."""
    inner = variant_key.split("A[", 1)[1].split("]", 1)[0]
    return "dedupq" in inner.split("|")[4:]


def _parse_search_strategy(variant_key: str) -> str:
    """Read optional '|serper_vN' strategy suffix from a stage A variant key."""
    inner = variant_key.split("A[", 1)[1].split("]", 1)[0]
    for part in inner.split("|")[4:]:
        if part.startswith("serper_"):
            return part
    return "serper_v5"


def _turn_modes_for(step_cfg: dict[str, Any], prompt: str) -> list[dict[str, Any]]:
    """Turn control configs for one prompt in step 1.

    Supports either:
    - `prompt_turn_modes`: map of prompt name -> turn/guard/strategy options
    - `turn_modes`: [{parallel_tool_calls?, max_calls_per_turn?, strict_arabic?,
                      dedup_queries?, search_strategy?}, ...]
    - top-level flags on `step_1_tool_use`
    """
    by_prompt = step_cfg.get("prompt_turn_modes") or {}
    if prompt in by_prompt:
        mode = by_prompt[prompt]
        return mode if isinstance(mode, list) else [mode]
    if "turn_modes" in step_cfg:
        return list(step_cfg["turn_modes"])
    return [
        {
            "parallel_tool_calls": step_cfg.get("parallel_tool_calls"),
            "max_calls_per_turn": step_cfg.get("max_calls_per_turn"),
            "strict_arabic": step_cfg.get("strict_arabic", False),
            "dedup_queries": step_cfg.get("dedup_queries", False),
            "search_strategy": step_cfg.get("search_strategy", "serper_v5"),
        }
    ]


def _run(v: Variant, suite: dict[str, Any], step: int) -> None:
    sites, repeats = site_ids(suite.get("sites", "all")), suite.get("repeats", 3)
    for site_id in sites:
        for r in range(1, repeats + 1):
            started = time.perf_counter()
            row = run_variant(
                v, site_id, r, f"{_tag(suite, step)}: {v.key()} checklist={v.checklist}"
            )
            calls = row["tool_calls"] or row["questions"]
            useful = row["relevant_citable_per_question"]
            secs = time.perf_counter() - started
            print(
                f"  {site_id} #{r}: gate_ok={row['gate_ok']} calls={calls} "
                f"invalid={row['invalid_tool_calls']} useful/call={useful} "
                f"facts={row['facts']} cost=${row['cost_usd']} ({secs:.0f}s)"
            )


# --- the steps ----------------------------------------------------------------------------


def step_1(suite: dict[str, Any]) -> None:
    s = suite["step_1_tool_use"]
    for model in s["models"]:
        for prompt in s["prompts"]:
            for mode in _turn_modes_for(s, prompt):
                v = Variant(
                    model,
                    prompt,
                    "",
                    "synthesis_v1",
                    s.get("pattern", "tools"),  # type: ignore[arg-type]  # "plan" | "loop" | "tools"
                    s.get("call_limit", 6),
                    stop_after="search",
                    checklist=_checklist(suite),
                    parallel_tool_calls=mode.get("parallel_tool_calls"),
                    max_calls_per_turn=mode.get("max_calls_per_turn"),
                    strict_arabic=bool(mode.get("strict_arabic", s.get("strict_arabic", False))),
                    search_strategy=mode.get(
                        "search_strategy", s.get("search_strategy", "serper_v5")
                    ),
                    dedup_queries=bool(mode.get("dedup_queries", s.get("dedup_queries", False))),
                )
                print(f"[step 1] {v.key()}")
                _run(v, suite, 1)


def step_2(suite: dict[str, Any]) -> None:
    s = suite["step_2_call_limit"]
    model, prompt = s.get("model", "auto"), s.get("prompt", "auto")
    pattern = suite["step_1_tool_use"].get("pattern", "tools")
    parallel: bool | None = s.get("parallel_tool_calls")
    max_per_turn: int | None = s.get("max_calls_per_turn")
    strict_ar: bool | None = s.get("strict_arabic")
    dedup_q: bool | None = s.get("dedup_queries")
    strategy: str | None = s.get("search_strategy")
    if "auto" in (model, prompt):  # only then does step 2 depend on step 1
        winner_key = _winner(suite, 1)["variant"]
        w_pattern, w_model, w_prompt, _ = _parse_stage_a(winner_key)
        w_parallel, w_max_turn = _parse_turn_controls(winner_key)
        pattern = w_pattern
        model = w_model if model == "auto" else model
        prompt = w_prompt if prompt == "auto" else prompt
        if parallel is None:
            parallel = w_parallel
        if max_per_turn is None:
            max_per_turn = w_max_turn
        if strict_ar is None:
            strict_ar = _parse_strict_arabic(winner_key)
        if dedup_q is None:
            dedup_q = _parse_dedup_queries(winner_key)
        if strategy is None:
            strategy = _parse_search_strategy(winner_key)
    print(f"[step 2] model {model}, prompt {prompt}")
    for limit in s["call_limits"]:
        v = Variant(
            model,
            prompt,
            "",
            "synthesis_v1",
            pattern,
            limit,
            stop_after="search",
            checklist=_checklist(suite),
            parallel_tool_calls=parallel,
            max_calls_per_turn=max_per_turn,
            strict_arabic=bool(strict_ar),
            search_strategy=strategy or "serper_v5",
            dedup_queries=bool(dedup_q),
        )
        print(f"[step 2] {v.key()}")
        _run(v, suite, 2)


def step_3(suite: dict[str, Any]) -> None:
    s = suite["step_3_synthesis"]
    if s.get("evidence_from", "auto") == "auto":
        best = _winner(suite, 2) if _step_rows(suite, 2) else _winner(suite, 1)
        evidence = best["variant"].split("A[", 1)[1].split("]", 1)[0]
    else:
        evidence = s["evidence_from"]
    preprocess_opts: list[bool] = (
        [bool(x) for x in s["preprocess_options"]]
        if "preprocess_options" in s
        else [bool(s.get("preprocess", False))]
    )
    print(f"[step 3] every model gets the sources of: {evidence}")
    for model in s["models"]:
        for prompt in s["prompts"]:
            for pre in preprocess_opts:
                v = Variant(
                    "",
                    "",
                    model,
                    prompt,
                    evidence_from=evidence,
                    checklist=_checklist(suite),
                    reasoning_max_tokens=_reasoning(suite, model),
                    max_tokens=s.get("max_tokens", 8000),
                    preprocess=pre,
                )
                print(f"[step 3] {v.key()}")
                _run(v, suite, 3)


def step_4(suite: dict[str, Any]) -> None:
    judges = suite.get("step_4_judge", {}).get("models") or []
    if not judges:
        print("[step 4] no judge models in suite.json: skipped")
        return
    files = {r["output_file"] for r in _step_rows(suite, 3)}
    new = not JUDGE_FILE.exists()
    with JUDGE_FILE.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=JUDGE_COLUMNS)
        if new:
            w.writeheader()
        for judge in judges:
            for name in sorted(files):
                run = json.loads((RUNS / name).read_text(encoding="utf-8"))
                summary, verdicts = judge_run_detailed(run, judge, output_file=name)
                row = {"output_file": name, **summary}
                w.writerow(row)
                append_verdicts(verdicts)
                print(f"[step 4] {judge} on {name}: support={row['support_rate']}")


STEPS = {1: step_1, 2: step_2, 3: step_3, 4: step_4}


# --- checks and the bundle ----------------------------------------------------------------


def check(suite: dict[str, Any]) -> bool:
    """Every key present and every model answering, before spending hours on a grid."""
    ok = True
    if not settings.serper_api_key:
        print("✗ SERPER_API_KEY is missing in .env (needed by steps 1 and 2)")
        ok = False
    else:
        print("✓ SERPER_API_KEY set")
    models = {
        *suite["step_1_tool_use"]["models"],
        *suite["step_3_synthesis"]["models"],
        *(suite.get("step_4_judge", {}).get("models") or []),
    }
    for s in ("step_2_call_limit",):
        if suite.get(s, {}).get("model", "auto") != "auto":
            models.add(suite[s]["model"])
    for model in sorted(models):
        try:
            budget = _reasoning(suite, model)  # sent here too, so the check proves it's accepted
            reply = chat(
                model,
                'Reply with the JSON {"ok": true} only.',
                "ping",
                max_tokens=2000 + (budget or 0),
                reasoning_max_tokens=budget,
            )
            parse_json(reply.text)
            # cost None = price unknown: add the model to ../shared/model_prices.json
            print(f"✓ {model} ({reply.seconds}s, cost ${reply.cost_usd})")
        except LLMError as exc:
            print(f"✗ {model}: {exc}")
            ok = False
    prompts = [*suite["step_1_tool_use"]["prompts"], *suite["step_3_synthesis"]["prompts"]]
    for p in [*prompts, _checklist(suite)]:
        if not (HERE / "prompts" / f"{p}.md").exists():
            print(f"✗ prompt file prompts/{p}.md is missing")
            ok = False
    print("All good: run without --check." if ok else "Fix the ✗ lines first.")
    return ok


def bundle(suite: dict[str, Any], suite_file: Path) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M")
    out = BUNDLES / f"{suite['name']}_{stamp}"
    (out / "runs").mkdir(parents=True, exist_ok=True)
    judged = _rows(JUDGE_FILE)
    parts = [f"# {suite['name']}: results\n", suite.get("description", ""), ""]
    for step, key in [(1, "step_1_tool_use"), (2, "step_2_call_limit"), (3, "step_3_synthesis")]:
        rows = _step_rows(suite, step)
        if not rows:
            continue
        parts += [
            f"## Step {step}",
            f"_{suite[key].get('question', '')}_",
            "",
            to_markdown(build(rows, judged)),
            "",
        ]
        for r in rows:
            shutil.copy(RUNS / r["output_file"], out / "runs" / r["output_file"])
    parts.append(
        "✗ = failed a gate in at least one run, or no run completed (unranked). Setup failures"
        " (network drops, timeouts, rate limits, quotas) are counted apart and left out of the"
        " ranking. Costs are list prices."
    )
    (out / "report.md").write_text("\n".join(parts), encoding="utf-8")
    for name in ("metrics.csv", "judge.csv", VERDICTS_FILE.name, "results.csv"):
        if (HERE / name).exists():
            shutil.copy(HERE / name, out / name)
    shutil.copy(suite_file, out / "suite.json")
    for p in (HERE / "prompts").glob("*.md"):
        (out / "prompts").mkdir(exist_ok=True)
        shutil.copy(p, out / "prompts" / p.name)
    archive = shutil.make_archive(str(out), "zip", out)
    return Path(archive)


def main() -> None:
    p = argparse.ArgumentParser(description="Run the X2 comparison suite")
    p.add_argument("--suite", default=str(HERE / "suites" / "suite.json"))
    p.add_argument("--steps", default="1,2,3,4", help="e.g. 1 or 2,3")
    p.add_argument("--check", action="store_true", help="only check keys and models")
    p.add_argument("--bundle-only", action="store_true", help="only rebuild the zip")
    a = p.parse_args()
    suite_file = Path(a.suite)
    suite = json.loads(suite_file.read_text(encoding="utf-8"))
    if a.check:
        raise SystemExit(0 if check(suite) else 1)
    if not a.bundle_only:
        for step in [int(x) for x in a.steps.split(",") if x.strip()]:
            STEPS[step](suite)
    print(f"\nHand this back: {bundle(suite, suite_file)}")


if __name__ == "__main__":
    main()
