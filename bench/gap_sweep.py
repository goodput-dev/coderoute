#!/usr/bin/env python3
"""How large must a capability gap be before switching model mid-session is worth it?

The positive control planted a gap of 0.65 and showed the router capturing 80% of the available gain.
That establishes the machinery works. It does not establish that the machinery is *worth having*: on the
real OpenCode fleet the top three models sat within 0.03 of each other, and a router that switches
between near-tied models pays a cold prefill on every switch to buy nothing.

So sweep the gap and measure the curve. For each planted gap this:

  1. replants the stub's capability structure,
  2. wipes the learned store and re-grinds, because rates learned under one structure would poison the
     next point and produce a curve that is mostly memory,
  3. runs the session benchmark with `auto` against every fixed arm,
  4. records auto, the best fixed arm, the best-fixed-per-kind ceiling, and switching prefill.

The number that matters is `auto - best_fixed`. Positive means switching paid; negative means it cost
more than it bought, which is the outcome worth finding, and the reason gap=0 is in the sweep: with no
structure at all, a router that still switches is strictly worse than one that does not, and if this
harness cannot show that it cannot show anything.

    python3 bench/gap_sweep.py --gaps 0,0.05,0.1,0.2,0.4,0.65 --rounds 2
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent


def sh(cmd: list[str], cwd: pathlib.Path = ROOT, **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, **kw)


def port_holder(port: int) -> int | None:
    out = sh(["ss", "-tlnp"]).stdout
    for line in out.splitlines():
        if f":{port} " in line and "pid=" in line:
            return int(line.split("pid=")[1].split(",")[0])
    return None


def stop(port: int) -> None:
    pid = port_holder(port)
    if pid:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        time.sleep(1.5)


def start_stub(port: int, gap: float, log: pathlib.Path) -> None:
    stop(port)
    with log.open("w") as f:
        subprocess.Popen(
            [sys.executable, "bench/stub_upstream.py", "--port", str(port), "--gap", str(gap)],
            cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, start_new_session=True,
        )
    for _ in range(60):
        time.sleep(0.25)
        if port_holder(port):
            return
    raise SystemExit(f"stub did not come up on {port}")


def start_router(config: str, log: pathlib.Path) -> None:
    with log.open("w") as f:
        subprocess.Popen(
            ["bench/serve.sh"], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
            start_new_session=True, env={**os.environ, "CODEROUTE_CONFIG": config},
        )
    # The readiness helper, not a healthz loop: a poll can be answered by the server serve.sh is about to
    # kill, and the run then fails against a gap that closes before anyone investigates.
    r = sh(["bench/wait_ready.sh", "127.0.0.1:8787", "40", "400"])
    if r.returncode != 0:
        raise SystemExit(f"router did not come up: {r.stdout}{r.stderr}")


def wipe_store(store: pathlib.Path) -> None:
    """Learned rates must not survive a replanting.

    Without this the sweep measures how well the router remembers the *previous* gap. It is the single
    easiest way to produce a beautiful curve that means nothing.
    """
    for suffix in ("", "-wal", "-shm"):
        p = pathlib.Path(str(store) + suffix)
        if p.exists():
            p.unlink()


def parse_summary(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    in_summary = False
    for line in text.splitlines():
        if line.startswith("--- summary"):
            in_summary = True
            continue
        if not in_summary:
            continue
        parts = line.split()
        if len(parts) >= 2 and parts[-1].startswith("(n="):
            name = " ".join(parts[:-2])
            try:
                out[name] = float(parts[-2])
            except ValueError:
                pass
    return out


def switching_prefill(records_path: pathlib.Path) -> int:
    """Prefill tokens `auto` spent on switches — the cost side of the trade."""
    if not records_path.exists():
        return 0
    recs = json.loads(records_path.read_text())
    total, prev, key = 0, None, None
    for r in sorted(recs, key=lambda r: (r["arm"], r["arc"], r["round"], r["turn"])):
        if r["arm"] != "auto":
            continue
        this_key = (r["arc"], r["round"])
        if this_key != key:
            prev, key = None, this_key
        served = r.get("served_by")
        if served is None:
            continue
        if prev is not None and served != prev:
            total += r.get("prompt_tokens") or 0
        prev = served
    return total


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gaps", default="0,0.05,0.1,0.2,0.4,0.65")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--grind-rounds", type=int, default=300)
    ap.add_argument("--config", required=True, help="config pointing at the stub upstream")
    ap.add_argument("--store", default="data/stub/stub.sqlite")
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    scratch = pathlib.Path(args.scratch)
    models = "opencode_go:alpha,opencode_go:beta,opencode_go:gamma"
    rows = []

    for gap in [float(g) for g in args.gaps.split(",")]:
        print(f"\n=== planted gap {gap} " + "=" * 46, flush=True)
        start_stub(8899, gap, scratch / f"stub_g{gap}.log")
        wipe_store(ROOT / args.store)
        start_router(args.config, scratch / f"serve_g{gap}.log")

        g = sh([sys.executable, "grind.py", "--models", models, "--rounds", str(args.grind_rounds),
                "--pace", "0", "--timeout", "60", "--split", "train"], cwd=ROOT / "bench")
        if g.returncode != 0:
            print(f"  grind failed: {g.stderr[-300:]}")
            continue

        # Restart the router so it loads what was just learned at startup.
        #
        # Without this the session races the periodic re-application. Measured: the router started at
        # 09:06:45, the session finished at 09:06:52, and the first learned-rate application landed at
        # 09:07:45 — 53 seconds too late. Every arm was then scored against a router running on declared
        # facts alone, which falls back to "subscription upstream preferred" and takes the first feasible
        # model for every turn. The whole first sweep reported `auto` never switching at any gap, prefill
        # zero throughout, and it was measuring a router that had not learned yet.
        #
        # Waiting for the reload instead would make the measurement depend on a timer, which is exactly
        # the kind of dependency that produces a plausible curve for the wrong reason.
        start_router(args.config, scratch / f"serve_g{gap}_post.log")

        out_json = scratch / f"session_g{gap}.json"
        s = sh([sys.executable, "session.py", "--models", models, "--rounds", str(args.rounds),
                "--timeout", "60", "--split", "test", "--out", str(out_json)], cwd=ROOT / "bench")
        summary = parse_summary(s.stdout)
        if not summary:
            print(f"  session produced no summary: {s.stdout[-300:]}{s.stderr[-300:]}")
            continue

        auto = summary.get("auto", float("nan"))
        ceiling = summary.get("ceiling (best fixed per kind)", float("nan"))
        fixed = {k: v for k, v in summary.items() if k.startswith("opencode_go:")}
        best_fixed = max(fixed.values()) if fixed else float("nan")
        rows.append({
            "gap": gap, "auto": auto, "best_fixed": best_fixed, "ceiling": ceiling,
            "gain": auto - best_fixed, "headroom": ceiling - best_fixed,
            "switch_prefill": switching_prefill(out_json),
        })
        print(f"  auto={auto:.3f}  best_fixed={best_fixed:.3f}  ceiling={ceiling:.3f}  "
              f"gain={auto - best_fixed:+.3f}", flush=True)

    print("\n" + "=" * 74)
    print(f"{'gap':>6}{'auto':>9}{'best fixed':>12}{'ceiling':>9}{'gain':>9}{'headroom':>10}{'prefill':>10}")
    for r in rows:
        print(f"{r['gap']:>6.2f}{r['auto']:>9.3f}{r['best_fixed']:>12.3f}{r['ceiling']:>9.3f}"
              f"{r['gain']:>+9.3f}{r['headroom']:>10.3f}{r['switch_prefill']:>10}")
    print("\ngain = auto - best_fixed. Negative means switching cost more than it bought.")
    print("headroom = best-fixed-per-kind ceiling - best_fixed: how much was there to win at all.")

    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(rows, indent=1))
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
