#!/usr/bin/env python3
"""A deterministic stub upstream with a planted per-kind capability structure.

Why this exists. The session benchmark is meant to answer whether switching model mid-session beats
staying with one. If it reports "no advantage", that is only believable if it has been shown capable of
finding an advantage that is definitely there. This project has produced four retracted figures, every one
of them a measurement fault rather than a system fault, so a benchmark whose sensitivity has never been
demonstrated is not evidence of absence.

So: three stub models with a capability structure chosen so that **no single model is best at everything**.

    alpha   strong at plan and architect     weak at debug and test
    beta    strong at debug and implement    weak at plan and architect
    gamma   mediocre everywhere              never the best, never the worst

A router that switches on task kind should beat every fixed arm on an arc that spans those kinds. A router
that cannot is broken, or the harness measuring it is — and either is worth knowing before spending
upstream quota to learn nothing.

Determinism is the point: success is a pure function of (model, setup), so a rerun reproduces exactly and
a difference between runs is a real change rather than sampling noise. No randomness, no seeds to record.

    python3 bench/stub_upstream.py --port 8899
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODELS = ["alpha", "beta", "gamma"]

# Which kinds each specialist owns. gamma owns none: it must never be best, or a fixed-gamma arm could
# tie the oracle by accident and the control would pass for the wrong reason.
ALPHA_KINDS = ("plan", "architect", "review", "document")
BETA_KINDS = ("debug", "implement", "test", "refactor", "migrate")
ALL_KINDS = ALPHA_KINDS + BETA_KINDS

# Everything is centred here, so `gap` is the only thing that varies across a sweep.
MID = 0.60

MODELS = ["alpha", "beta", "gamma"]
SKILL: dict[str, dict[str, float]] = {}


def set_gap(gap: float) -> None:
    """Plant a capability gap of `gap` between the specialist and the non-specialist on each kind.

    The reason this is a parameter rather than a constant: the first control planted a gap of 0.65, which
    proved the machinery works but says nothing about whether it is *worth* working. On the real OpenCode
    fleet the top three models sat within 0.03 of each other. Whether per-turn switching pays there is a
    question about the size of the gap, not about the router, and it is answerable by sweeping this.

    Each specialist sits at MID + gap/2 on its own kinds and MID - gap/2 on the other's. gamma stays flat
    at MID everywhere. At gap=0 there is no structure at all and a router that still switches is paying
    prefill for nothing -- which is the case worth checking, because that is what a real fleet of
    near-tied models looks like.
    """
    global SKILL
    hi, lo = MID + gap / 2, MID - gap / 2
    SKILL = {
        "alpha": {k: (hi if k in ALPHA_KINDS else lo) for k in ALL_KINDS},
        "beta": {k: (hi if k in BETA_KINDS else lo) for k in ALL_KINDS},
        "gamma": {k: MID for k in ALL_KINDS},
    }


set_gap(0.65)

CORPUS: list[dict] = []


def load_corpus(binary: str) -> None:
    global CORPUS
    out = subprocess.run([binary, "corpus", "--json"], capture_output=True, text=True, check=False)
    if out.returncode != 0:
        raise SystemExit(f"could not read corpus: {out.stderr.strip()}")
    CORPUS = json.loads(out.stdout)


def match_setup(messages: list[dict]) -> dict | None:
    """Find which corpus setup this turn is asking about.

    The stub has to produce an answer the corpus judge will grade, which means knowing the setup. Matching
    on the newest user message keeps that honest — the stub sees exactly what a real model would see, and
    cannot cheat by reading anything the request did not carry.
    """
    latest = ""
    for m in messages:
        if m.get("role") == "user" and isinstance(m.get("content"), str):
            latest = m["content"]
    if not latest:
        return None
    best, best_len = None, 0
    for s in CORPUS:
        for msg in s["body"].get("messages", []):
            c = msg.get("content")
            if not isinstance(c, str) or len(c) < 40:
                continue
            probe = c[:200]
            if probe in latest and len(probe) > best_len:
                best, best_len = s, len(probe)
    return best


_WINNERS: dict[tuple[str, str], set[str]] = {}


def plan_outcomes() -> None:
    """Decide up front which setups each model succeeds on, by quota rather than by coin flip.

    Independent hashing per setup was the obvious approach and it does not work here. Several kinds have
    only three or four setups, so an independent draw at p=0.30 lands on 3-of-4 often enough to invert the
    planted ordering — measured: beta scored 3/4 on `plan` where 0.30 was planted, which would have made
    the control assert the opposite of what it was built to assert.

    Instead, rank a kind's setups by a stable digest and let the first `round(skill * n)` succeed. The
    realised rate then equals the planted rate to within one setup, with no sampling noise at all, which
    is the entire point of a positive control: if the benchmark fails to find the effect, that must mean
    the benchmark is blind, not that the dice came up badly.

    **The quota is applied within each train/test half, not across the corpus.** Rounding to whole setups
    is only harmless when there are enough of them, and after the split several kinds have one to three
    setups per half. Quota'd across the whole corpus, a kind with one training item realises a rate of 0
    or 1 there regardless of what was planted — and the router then learns something true about the data
    it was shown and wrong about the model. Measured: at a planted gap of 0.65 the router routed beta's
    kinds correctly and missed every one of alpha's, sending `architect` and `document` to beta at a 0.00
    accept rate, because alpha's single training item for those kinds happened to fall on the failing side
    of the quota. That is the benchmark lying, not the router failing, and quota'ing per half fixes it.
    """
    import hashlib
    from collections import defaultdict

    from grind import in_split  # one definition of the split, shared with the harnesses

    buckets: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for s in CORPUS:
        half = "train" if in_split(s, "train") else "test"
        buckets[(s["kind"], half)].append(s)

    for (kind, _half), setups in buckets.items():
        for model in MODELS:
            skill = SKILL.get(model, {}).get(kind, 0.5)
            ordered = sorted(
                setups,
                key=lambda s: hashlib.sha256(f"{model}:{s['name']}".encode()).hexdigest(),
            )
            take = round(skill * len(ordered))
            _WINNERS.setdefault((model, kind), set()).update(s["name"] for s in ordered[:take])


def succeeds(model: str, setup: dict) -> bool:
    return setup["name"] in _WINNERS.get((model, setup["kind"]), set())


def build_call(setup: dict, ok: bool) -> dict:
    """A tool call the corpus judge will grade as accepted (ok) or rejected (not ok).

    Built generically from the setup's own `required` keys rather than from a per-tool template. The
    template version silently failed for `propose_design`, whose required keys are
    `summary/components/tradeoffs` — every architect turn scored 0 for every model, which reads as "the
    models are equally bad at architecture" rather than "the stub sent the wrong argument names".
    Deriving the keys from the setup makes that class of mistake impossible for any tool the corpus adds
    later.

    The failing branch takes the trap the setup was built around where one exists, because that is how a
    real model fails here — reaching for the plausible wrong answer, not emitting garbage. Where a setup
    has no trap, failure is simply not mentioning anything the setup requires.
    """
    tokens = setup.get("must_include") or []
    avoid = setup.get("must_avoid") or []
    payload = (tokens[0] if tokens else "ok") if ok else (avoid[0] if avoid else "unrelated placeholder")

    args = {key: payload for key in setup.get("required", [])}
    if setup["tool"] == "edit_file":
        args.setdefault("path", "app/target.py")
        # `old` must quote real text or the implicit channel scores every stub edit inapplicable, and the
        # judge excludes `old` from the content checks, so the payload has to ride on `new`.
        args["old"] = prompt_fragment(setup)
        args["new"] = payload

    return {
        "id": "call_stub",
        "type": "function",
        "function": {"name": setup["tool"], "arguments": json.dumps(args)},
    }


def prompt_fragment(setup: dict) -> str:
    """A line lifted from the setup's own prompt, so an edit is judged applicable.

    Without this the implicit channel would score every stub edit as inapplicable, and the stub would be
    measuring the stub rather than the router.
    """
    for msg in setup["body"].get("messages", []):
        c = msg.get("content")
        if not isinstance(c, str):
            continue
        for line in c.splitlines():
            if len(line.strip()) > 25:
                return line.strip()
    return "x = 1"


class Handler(BaseHTTPRequestHandler):
    def _send(self, obj: dict, code: int = 200) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path.rstrip("/").endswith("/models"):
            self._send({"data": [{"id": m, "object": "model"} for m in MODELS]})
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self) -> None:
        n = int(self.headers.get("content-length", 0))
        req = json.loads(self.rfile.read(n) or b"{}")
        model = req.get("model", "gamma")
        messages = req.get("messages", [])

        setup = match_setup(messages)
        if setup is None:
            # A turn the stub cannot grade gets a plain answer rather than a fabricated tool call: an
            # invented success would be invented evidence, which is the whole thing this file guards.
            self._send(self._reply(model, {"role": "assistant", "content": "ok"}))
            return

        ok = succeeds(model, setup)
        self._send(
            self._reply(
                model,
                {"role": "assistant", "content": "", "tool_calls": [build_call(setup, ok)]},
                finish="tool_calls",
            )
        )

    def _reply(self, model: str, message: dict, finish: str = "stop") -> dict:
        return {
            "id": "chatcmpl-stub",
            "object": "chat.completion",
            "created": 0,
            "model": model,
            "choices": [{"index": 0, "finish_reason": finish, "message": message}],
            # Plausible token counts so the switch-cost accounting has something real to add up.
            "usage": {"prompt_tokens": 2000, "completion_tokens": 60, "total_tokens": 2060},
        }

    def log_message(self, *a) -> None:  # quiet
        pass


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8899)
    ap.add_argument("--binary", default="./target/release/coderoute")
    ap.add_argument("--gap", type=float, default=0.65,
                    help="planted capability gap between specialist and non-specialist")
    args = ap.parse_args()
    load_corpus(args.binary)
    set_gap(args.gap)
    plan_outcomes()
    print(f"stub upstream on :{args.port}, {len(CORPUS)} setups, gap={args.gap}, models {MODELS}", flush=True)
    # Threading, because the grind drives several models concurrently and a single-threaded server
    # serialises them behind a 5-deep backlog -- which surfaces as upstream timeouts that look like
    # router latency.
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
