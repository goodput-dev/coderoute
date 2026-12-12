#!/usr/bin/env python3
"""Run tokenworm's eval tasks through coderoute, and against fixed-model baselines.

    # preflight: what is actually runnable
    python run.py --list

    # one task, one harness, baseline vs routed
    python run.py --task tb-config-parser --harness tokenworm --via both --trials 3

    # the headline comparison
    python run.py --task all --harness all --via both --trials 3

Success is decided by tokenworm's objective verifier, never by an agent's
self-report — the agent's claim that it succeeded is precisely what is under test.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import adapters as ca  # noqa: E402  (sets up sys.path for tokenworm's harness)

from harness.report import write_report  # noqa: E402
from harness.runner import PACING_S, run_matrix, run_one  # noqa: E402
from harness.task import Task  # noqa: E402

import os
import time
import urllib.error
import urllib.request
import uuid


def _report_outcome(base_url: str, api_key: str, run_tag: str, task_id: str,
                    success: bool, errored: bool, detail: str) -> str:
    """Tell coderoute what the verifier decided, so it can learn from it.

    This is the only way ``P̂(success | model)`` can exist. coderoute chose the model but
    cannot see the tests; this rig ran the tests but asked for ``model: "auto"`` and so does
    not know the model. Neither side can compute it alone.

    An *errored* run reports ``inconclusive`` rather than ``rejected``. A throttle exhaustion
    or a crashed harness is not the model failing the task, and counting it would penalise
    whichever model happened to be routed to during an upstream outage — the eval run had a
    task "fail" in 0.295 s having never reached a model.
    """
    verdict = "inconclusive" if errored else ("accepted" if success else "rejected")
    origin = base_url.split("/r/")[0].rstrip("/")
    body = json.dumps({
        "run_tag": run_tag,
        "verdict": verdict,
        "task_class": task_id,
        "detail": detail[:400],
    }).encode()
    req = urllib.request.Request(
        f"{origin}/v1/outcomes",
        data=body,
        headers={"content-type": "application/json",
                 "authorization": f"Bearer {api_key}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            payload = json.loads(resp.read() or b"{}")
        attached = payload.get("models_attributed", 0)
        if attached == 0:
            # Said plainly rather than counted as success: a report that matched no decisions
            # taught the router nothing, and silently accepting it would make the learning
            # look healthier than it is.
            return f"{verdict}, but matched no decisions — nothing learned"
        return f"{verdict} → {attached} model attribution(s)"
    except (urllib.error.URLError, OSError, ValueError) as e:
        # Never fatal. A failed report costs a learning opportunity; aborting the eval over it
        # would cost the measurement too.
        return f"{verdict}, report failed: {e}"


def run_matrix_reporting(
    task: Task,
    adapters,
    trials: int,
    results_dir,
    *,
    report_outcomes: bool = True,
):
    """As tokenworm's ``run_matrix``, plus a per-trial run tag and an outcome report.

    Reimplemented here rather than patched into tokenworm, which stays unmodified. The tag
    travels in ``base_url`` as ``/r/<tag>/v1`` because that is the *only* integration point a
    bench rig controls — a harness cannot be asked to send a custom header. It gives an exact
    join between this trial and the decisions it caused, rather than correlating by time,
    which mis-attributes under concurrency.
    """
    api_key = os.environ.get(ca.DEFAULT_KEY_ENV, "")
    out = []
    cells = [(a, i) for a in adapters for i in range(1, trials + 1)]
    for i, (adapter, trial) in enumerate(cells):
        tagged = getattr(adapter, "base_url", None)
        run_tag = f"t{uuid.uuid4().hex[:16]}"
        origin = None
        if tagged and "/v1" in tagged and "coderoute" in adapter.name:
            origin = tagged
            adapter.base_url = tagged.replace("/v1", f"/r/{run_tag}/v1", 1)

        print(f"  → {adapter.name} [{adapter.model}] trial {trial}/{trials} ...", flush=True)
        m = run_one(task, adapter, trial, results_dir)
        status = "ok" if m.success else ("ERR" if m.error else "fail")
        extra = f"{m.wall_time_s}s" if m.wall_time_s else ""
        line = f"     {status}  {extra}  tokens={m.total_tokens} tools={m.tool_calls_total}"

        if origin is not None:
            run_dir = Path(results_dir) / task.id / adapter.name / f"trial-{trial}"
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "coderoute_run_tag.txt").write_text(run_tag + "\n")

        if origin is not None and report_outcomes:
            reported = _report_outcome(
                adapter.base_url, api_key, run_tag, task.id,
                bool(m.success), bool(m.error), str(m.error or ""),
            )
            line += f"\n     learned: {reported}"

        if origin is not None:
            adapter.base_url = origin

        print(line, flush=True)
        out.append(m)
        if PACING_S > 0 and i < len(cells) - 1:
            time.sleep(PACING_S)
    return out

HERE = Path(__file__).resolve().parent
TASKS_DIR = ca.TOKENWORM_EVALS / "tasks"


def resolve_tasks(arg: str) -> list[Task]:
    if arg == "all":
        return [Task.load(p) for p in sorted(TASKS_DIR.iterdir()) if p.is_dir()]
    p = Path(arg)
    if p.is_dir():
        return [Task.load(p)]
    candidate = TASKS_DIR / arg
    if candidate.is_dir():
        return [Task.load(candidate)]
    known = ", ".join(sorted(d.name for d in TASKS_DIR.iterdir() if d.is_dir()))
    raise SystemExit(f"task not found: {arg}\nknown tasks: {known}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", default="all", help="task id under tokenworm/evals/tasks, a path, or 'all'")
    ap.add_argument(
        "--harness",
        default="all",
        help="'all' or comma-separated: " + ",".join(ca.HARNESSES),
    )
    ap.add_argument(
        "--via",
        default="both",
        choices=("coderoute", "direct", "both"),
        help="'direct' is the fixed-model baseline; 'both' is the comparison",
    )
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument(
        "--no-report-outcomes",
        action="store_true",
        help="do not feed verifier results back to CodeRoute; use for frozen comparisons",
    )
    ap.add_argument("--results-dir", default=str(HERE / "results"))
    ap.add_argument(
        "--model",
        default=None,
        help="pin a model. Pinning a coderoute run turns it into a baseline "
        "measurement rather than a routing one.",
    )
    ap.add_argument("--list", action="store_true", help="show availability and exit")
    args = ap.parse_args()

    if args.list:
        print(f"tokenworm harness: {ca.TOKENWORM_EVALS}")
        print(f"tasks:             {TASKS_DIR}")
        print()
        for harness, via, ok, reason in ca.describe_availability():
            status = "available" if ok else f"UNAVAILABLE: {reason}"
            print(f"  {harness:14s} via {via:10s} {status}")
        print()
        print("tasks:")
        for d in sorted(TASKS_DIR.iterdir()):
            if d.is_dir():
                meta = json.loads((d / "task.json").read_text())
                print(f"  {d.name:24s} {meta.get('description', '')[:60]}")
        return 0

    harnesses = list(ca.HARNESSES) if args.harness == "all" else [
        h.strip() for h in args.harness.split(",")
    ]
    vias = ["direct", "coderoute"] if args.via == "both" else [args.via]

    built = []
    for via in vias:
        for harness in harnesses:
            try:
                built.append(ca.build(harness, via, model=args.model))
            except (KeyError, SystemExit) as e:
                print(f"  skipping {harness} via {via}: {e}", file=sys.stderr)

    if not built:
        raise SystemExit("no runnable adapters; try --list")

    tasks = resolve_tasks(args.task)
    results_dir = Path(args.results_dir)

    print(f"tasks:     {', '.join(t.id for t in tasks)}")
    print(f"adapters:  {', '.join(f'{a.name}[{a.model}]' for a in built)}")
    print(f"trials:    {args.trials}")
    print(f"results:   {results_dir}")
    print()

    all_results = []
    for task in tasks:
        print(f"=== {task.id} — {task.description or '(no description)'}")
        print(f"    verifier: {task.verify_cmd}")
        results = run_matrix_reporting(
            task,
            built,
            args.trials,
            results_dir,
            report_outcomes=not args.no_report_outcomes,
        )
        all_results.extend(results)
        print("\n" + write_report(results, results_dir / task.id))

    if len(tasks) > 1:
        print("\n=== combined")
        print(write_report(all_results, results_dir / "_combined"))

    # The headline: cost per *accepted* patch, which is only defined over runs the
    # verifier passed. A cost-per-run figure would flatter a router that got cheaper
    # by getting worse.
    print()
    _cost_per_accepted(all_results)

    print(f"\nartifacts: {results_dir}")
    return 0


def _cost_per_accepted(results: list) -> None:
    by_adapter: dict[str, list] = {}
    for r in results:
        by_adapter.setdefault(r.harness, []).append(r)

    print(f"{'adapter':26s} {'runs':>5s} {'passed':>7s} {'cost$':>10s} {'$/accepted':>11s}")
    for name, runs in sorted(by_adapter.items()):
        passed = [r for r in runs if r.success]
        costs = [r.cost_usd for r in runs if isinstance(r.cost_usd, (int, float))]
        total = sum(costs) if costs else None

        if total is None:
            # Several harnesses do not report a USD cost. Saying so is the honest
            # output; a fabricated 0.00 would silently win every comparison.
            cost_s, per_s = "n/r", "n/r"
        elif passed:
            cost_s, per_s = f"{total:.4f}", f"{total / len(passed):.4f}"
        else:
            cost_s, per_s = f"{total:.4f}", "no passes"

        print(f"{name:26s} {len(runs):5d} {len(passed):7d} {cost_s:>10s} {per_s:>11s}")

    if any(
        not isinstance(r.cost_usd, (int, float)) for rs in by_adapter.values() for r in rs
    ):
        print()
        print(
            "  n/r = harness does not report USD cost. Once routing is live, "
            "coderoute's own trace store is the authoritative per-request cost "
            "(see docs/multi-tenancy.md — under pooled keys it is the only "
            "attribution that exists)."
        )


if __name__ == "__main__":
    raise SystemExit(main())
