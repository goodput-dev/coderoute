#!/usr/bin/env python3
"""Measure whether switching model *within* a session beats staying with one.

This is the claim the whole router rests on: a long agentic session is not one kind of work. It plans,
makes mechanical edits, hits a hard bug, writes tests — and the right model differs at each step. Every
measurement in this project so far is a one- or two-turn trial, which cannot speak to it either way.

The design follows from what would make the claim false rather than true:

**A session is an arc, not a repetition.** Turns are drawn from *different* task kinds, in an order real
work takes. If every turn were the same kind there would be nothing to switch for, and a benchmark that
cannot express the hypothesis cannot test it.

**The prefix is shared and stable.** One system message and the union of every tool the arc needs, fixed
for the whole session, so the prefix genuinely accumulates and a switch genuinely costs something. Varying
the tool list per turn would break the prompt cache on every turn and make switching look free — which is
precisely the error that would manufacture a positive result.

**Arms are routing policies over identical traffic.** `auto` lets coderoute route each turn and switch;
each explicit model pins that model for the whole session. The same session, same bytes, same order. The
achievable ceiling is the best fixed model per task kind, estimated from held-out fixed runs. A per-item
oracle uses future luck no router can observe and is therefore not reported.

**Switching is charged.** On a subscription upstream a switch costs no money — it costs one uncached
prefill, because the new model holds no warm prefix. Reported in tokens, because that is the unit the cost
actually exists in.

Outcomes are deliberately **not** reported to the verifier channel during a run: the arms must differ only
in routing policy, and letting one arm teach the router mid-measurement would confound them. coderoute
still records implicit evidence from tool results, which is what it would do in production.

Usage:
    python3 bench/session.py --split test --rounds 3
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request

from grind import (  # same judges and tag encoding, so trials stay comparable and attributable
    in_split,
    judge,
    prompt_text,
    run_tag,
    would_apply,
)

# Arcs of work a real session takes. Each entry is a sequence of task kinds; setups are drawn per kind at
# run time. Deliberately several shapes rather than one, because a single arc would let a model that
# happens to suit that arc look like a general result.
ARCS = [
    ["plan", "implement", "debug", "test"],
    ["architect", "implement", "review"],
    ["review", "debug", "refactor"],
    ["debug", "test", "document"],
    ["architect", "plan", "implement", "debug", "review"],
]

SYSTEM = (
    "You are a coding agent working in an existing repository. "
    "Use the provided tools to carry out each request. "
    "Call exactly one tool per turn."
)


def load_corpus(binary: str) -> list[dict]:
    out = subprocess.run(
        [binary, "corpus", "--json"], capture_output=True, text=True, check=False
    )
    if out.returncode != 0:
        raise SystemExit(f"could not read the corpus:\n{out.stderr.strip()}")
    return json.loads(out.stdout)


def user_text(setup: dict) -> str:
    """The task text for one turn, taken from the corpus body rather than a duplicate field."""
    return prompt_text(setup)


def build_session(corpus: list[dict], arc: list[str], seed: int) -> list[dict] | None:
    """Pick one setup per kind in the arc. Returns None if a kind has no setup to offer."""
    turns = []
    for i, kind in enumerate(arc):
        candidates = [s for s in corpus if s["kind"] == kind]
        if not candidates:
            return None
        turns.append(candidates[(seed + i) % len(candidates)])
    return turns


def union_tools(turns: list[dict]) -> list[dict]:
    """Every tool the arc needs, declared once and held constant.

    A harness declares its toolset up front and does not re-declare it per turn. Holding it fixed is both
    what real traffic looks like and what makes the shared prefix real: a tool list that changed each turn
    would invalidate the prompt cache every turn and hide the cost of switching.
    """
    seen: dict[str, dict] = {}
    for t in turns:
        for tool in t["body"].get("tools", []):
            name = (tool.get("function") or {}).get("name")
            if name and name not in seen:
                seen[name] = tool
    return list(seen.values())


def tool_result_for(setup: dict, call: dict) -> str:
    """What a harness would send back after executing the call.

    Reuses the grind's applicability check so a turn is judged the same way in both benchmarks. For tools
    the check does not model, the result is a neutral acknowledgement rather than an invented failure.
    """
    fn = call.get("function") or {}
    raw = fn.get("arguments")
    try:
        args = raw if isinstance(raw, dict) else json.loads(raw or "{}")
    except (ValueError, TypeError):
        args = {}
    applied = would_apply(args, setup) if isinstance(args, dict) else None
    if applied is None:
        return "Recorded."
    if applied:
        return f"Applied 1 edit to {args.get('path', 'the file')}"
    return "Error: string not found in file"


def run_session(
    origin: str, key: str, model: str, turns: list[dict], timeout: int, tag: str
) -> list[dict]:
    """Drive one session under one routing policy. Returns a record per turn."""
    tools = union_tools(turns)
    messages: list[dict] = [{"role": "system", "content": SYSTEM}]
    records = []

    for i, setup in enumerate(turns):
        marker = f"[session {tag}]\n" if i == 0 else ""
        messages.append({"role": "user", "content": marker + user_text(setup)})
        body = {
            "model": model,
            "max_tokens": setup["body"].get("max_tokens", 900),
            "stream": False,
            "tools": tools,
            "messages": messages,
        }
        req = urllib.request.Request(
            f"{origin}/r/{tag}-t{i}/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"content-type": "application/json", "authorization": f"Bearer {key}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = resp.read()
        except urllib.error.HTTPError as e:
            records.append(
                {
                    "turn": i,
                    "kind": setup["kind"],
                    "verdict": "inconclusive",
                    "reason": f"http {e.code}",
                    "served_by": None,
                    "prompt_tokens": None,
                }
            )
            # The session cannot continue honestly without the model's own reply in the history, and
            # inventing one would make every later turn a measurement of a transcript we fabricated.
            return records
        except (urllib.error.URLError, OSError) as e:
            records.append(
                {
                    "turn": i,
                    "kind": setup["kind"],
                    "verdict": "inconclusive",
                    "reason": str(e)[:60],
                    "served_by": None,
                    "prompt_tokens": None,
                }
            )
            return records

        verdict, reason = judge(payload, setup)
        data = json.loads(payload)
        message = (data.get("choices") or [{}])[0].get("message") or {}
        calls = message.get("tool_calls") or []
        records.append(
            {
                "turn": i,
                "kind": setup["kind"],
                "verdict": verdict,
                "reason": reason,
                # The upstream model name the response came back as: how a switch becomes visible.
                "served_by": data.get("model"),
                "prompt_tokens": (data.get("usage") or {}).get("prompt_tokens"),
            }
        )

        # Extend the transcript exactly as a harness would, so the next turn's prefix is real.
        if calls:
            messages.append({"role": "assistant", "content": None, "tool_calls": calls})
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": calls[0].get("id", f"call_{i}"),
                    "content": tool_result_for(setup, calls[0]),
                }
            )
        else:
            messages.append(
                {"role": "assistant", "content": message.get("content") or ""}
            )

    return records


def switches(records: list[dict]) -> tuple[int, int]:
    """Model changes across a session, and the prefill tokens they cost.

    A switch is charged the *incoming* turn's prompt tokens, because the model taking over holds no warm
    prefix and must process the whole thing cold. That is the entire cost of a switch on a subscription
    upstream, and counting it as zero is how switching would look free.
    """
    n, cost, prev = 0, 0, None
    for r in records:
        served = r.get("served_by")
        if served is None:
            continue
        if prev is not None and served != prev:
            n += 1
            cost += r.get("prompt_tokens") or 0
        prev = served
    return n, cost


def accepted(records: list[dict]) -> tuple[int, int]:
    ok = sum(1 for r in records if r["verdict"] == "accepted")
    judged = sum(1 for r in records if r["verdict"] in ("accepted", "rejected"))
    return ok, judged


def best_fixed_per_kind_ceiling(records: list[dict]) -> tuple[float, int] | None:
    """Weighted success ceiling available to a policy that observes task kind, not future verdicts."""
    by_kind_model: dict[tuple[str, str], list[int]] = {}
    positions_by_kind: dict[str, set[tuple[int, int, int]]] = {}
    for record in records:
        if record["arm"] == "auto" or record["verdict"] not in ("accepted", "rejected"):
            continue
        by_kind_model.setdefault((record["kind"], record["arm"]), []).append(
            1 if record["verdict"] == "accepted" else 0
        )
        positions_by_kind.setdefault(record["kind"], set()).add(
            (record["arc"], record["round"], record["turn"])
        )

    weighted = count = 0.0
    for kind, positions in positions_by_kind.items():
        rates = [
            sum(values) / len(values)
            for (observed_kind, _), values in by_kind_model.items()
            if observed_kind == kind and values
        ]
        if rates:
            weighted += max(rates) * len(positions)
            count += len(positions)
    return (weighted / count, int(count)) if count else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--origin", default="http://127.0.0.1:8787")
    ap.add_argument("--binary", default="../target/release/coderoute")
    ap.add_argument("--rounds", type=int, default=3, help="sessions per arc")
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument(
        "--models",
        default="hetzner:DeepSeek-V4-Flash-0731,hetzner:GLM-5.2-NVFP4,"
        "hetzner:Kimi-K2.7-Code,hetzner:Qwen/Qwen3.6-35B-A3B-FP8",
        help="fixed-model arms used to estimate the best-fixed-per-kind ceiling",
    )
    ap.add_argument("--split", default="all", choices=["all", "train", "test"],
                    help="evaluate on one half of the corpus; pair with the grind's other half")
    ap.add_argument("--out", default="", help="write per-turn records as JSON")
    args = ap.parse_args()

    key = os.environ.get("CODEROUTE_API_KEY", "")
    if not key:
        print("CODEROUTE_API_KEY is not set", file=sys.stderr, flush=True)
        return 2

    corpus = load_corpus(args.binary)
    corpus = [x for x in corpus if in_split(x, args.split)]
    fixed = [m.strip() for m in args.models.split(",") if m.strip()]
    arms = ["auto"] + fixed

    all_records: list[dict] = []
    for arc_i, arc in enumerate(ARCS):
        for rnd in range(args.rounds):
            turns = build_session(corpus, arc, seed=arc_i * 7 + rnd)
            if turns is None:
                continue
            names = "/".join(arc)
            print(f"\narc {arc_i}.{rnd}  {names}", flush=True)
            for arm in arms:
                tag = run_tag("sess", f"a{arc_i}", f"r{rnd}", arm)
                recs = run_session(
                    args.origin, key, arm, turns, args.timeout, tag
                )
                ok, judged = accepted(recs)
                nsw, cost = switches(recs)
                served = [
                    (r.get("served_by") or "-").split("/")[-1] for r in recs
                ]
                print(
                    f"  {arm:<34} {ok}/{judged} accepted  "
                    f"switches={nsw} prefill={cost:>6}  {' -> '.join(served)}"
                , flush=True)
                for r in recs:
                    r.update({"arc": arc_i, "round": rnd, "arm": arm})
                all_records.extend(recs)

    # The achievable ceiling: best fixed model per *kind*, estimated from all held-out fixed runs.
    # A per-item maximum includes luck no policy can predict and was measured inflating the ceiling by
    # 39x on the zero-structure control. A router sees the kind, not the future verdict of each item.
    print("\n--- summary -------------------------------------------------------", flush=True)
    by_arm: dict[str, list[int]] = {}
    for r in all_records:
        if r["verdict"] in ("accepted", "rejected"):
            by_arm.setdefault(r["arm"], []).append(1 if r["verdict"] == "accepted" else 0)
    for arm, vals in sorted(by_arm.items(), key=lambda kv: -sum(kv[1]) / max(len(kv[1]), 1)):
        rate = sum(vals) / len(vals) if vals else float("nan")
        print(f"  {arm:<34} {rate:.3f}  (n={len(vals)})")

    ceiling = best_fixed_per_kind_ceiling(all_records)
    if ceiling:
        ceiling_rate, ceiling_n = ceiling
        print(
            f"  {'ceiling (best fixed per kind)':<34} "
            f"{ceiling_rate:.3f}  (n={ceiling_n})",
            flush=True,
        )

    if args.out:
        with open(args.out, "w") as f:
            json.dump(all_records, f, indent=1)
        print(f"\nwrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
