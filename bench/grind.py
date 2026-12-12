#!/usr/bin/env python3
"""Learn across the embedded benchmark corpus, slowly.

Why this exists
---------------
The learning loop is complete — join key, Beta-Bernoulli posterior, the ecosystem x kind rollup
hierarchy with backoff, the k-anonymity floor, trace-independence — but it had never been shown
*changing a decision*, because that needs several judged trials on each of at least two models and
Ollama Cloud throttles 40-60% of requests. Full agentic tasks cost ~150 s each and fail outright after
three throttled retries, so the corpus route cannot get there.

This grinds instead: one setup per request, heavily paced, rotated across models, run for as long as
you leave it. Slow is the point — a throttled request teaches nothing, so pacing under the limit
accumulates evidence faster than retrying through it.

Where the corpus comes from
---------------------------
`coderoute corpus --json`, which is the compiled-in benchmark, request bodies included. This file
holds no setups of its own on purpose: a Python copy would be a second definition, and it would drift
from what the service's own tests assert until a bucket quietly filled with the wrong evidence.

What a verdict means
--------------------
`accepted` means a well-formed call to the setup's tool, carrying its required arguments, mentioning
one of its `must_include` targets. Stronger than "it called a tool"; weaker than a test suite; and
mechanical either way — no prose is graded and no model judges another.

`inconclusive` covers a throttle, a transport error or an unparseable response — the upstream's state
rather than the model's answer. The posterior excludes those, because counting an outage as a model
failure would penalise whichever model happened to be scheduled during it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
import urllib.error
import urllib.request

# Spanning roughly 20B to 400B across distinct families, so a capability difference has room to show.
# All declare tool support in the catalogue, which is what makes a decline attributable to the model
# rather than to a missing feature.
MODELS = [
    # Hetzner's complete experimental fleet. Keeping the provider prefix is load-bearing: the same
    # weights may appear on another upstream, and observations belong to the serving product as well as
    # the model. These exact ids are verified against the authenticated `/models` endpoint.
    "hetzner:DeepSeek-V4-Flash-0731",
    "hetzner:GLM-5.2-NVFP4",
    "hetzner:Kimi-K2.7-Code",
    "hetzner:Qwen/Qwen3.6-35B-A3B-FP8",
]

MAX_RUN_TAG_LEN = 60


def run_tag(*parts: object) -> str:
    """A bounded URL component whose suffix identifies every untruncated input.

    The outcomes endpoint joins on this value. Truncating a readable tag after appending the model can
    erase the model entirely for long setup names, causing different arms to share attribution. Hash the
    complete identity first and reserve its suffix before truncating the readable prefix.
    """
    raw = "|".join(str(part) for part in parts)
    readable = "-".join(c if c.isalnum() else "-" for c in raw).strip("-") or "run"
    digest = hashlib.sha256(raw.encode()).hexdigest()[:12]
    prefix_len = MAX_RUN_TAG_LEN - len(digest) - 1
    return f"{readable[:prefix_len].rstrip('-')}-{digest}"


def load_corpus(binary: str) -> list[dict]:
    out = subprocess.run(
        [binary, "corpus", "--json"], capture_output=True, text=True, check=False
    )
    if out.returncode != 0:
        raise SystemExit(f"could not read the corpus:\n{out.stderr.strip()}")
    return json.loads(out.stdout)


def prompt_text(setup: dict) -> str:
    """The task text a model was given, concatenated across messages.

    Every corpus entry carries its prompt inside the request body rather than in a top-level field,
    because the body is what actually goes on the wire and duplicating it would let the two drift.
    """
    parts = []
    for m in setup["body"].get("messages", []):
        content = m.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            # Anthropic-shaped content blocks; only the text ones carry the task.
            parts.extend(b.get("text", "") for b in content if isinstance(b, dict))
    return "\n".join(parts)


def in_split(setup: dict, part: str) -> bool:
    """Whether a setup belongs to the `train` or `test` half. `all` keeps everything.

    Why a split is not optional here. The stub upstream decides success as a deterministic function of
    (model, setup), so a router trained and then evaluated on the *same* setups can score well by
    memorising which model happens to pass which item, without learning anything about kinds of work.
    Measured, and this is the reason the control exists: with a planted capability gap of exactly zero —
    every model identical on every kind — the gap sweep still reported `auto` beating the best fixed arm
    by +0.203. There was no structure to find, so the entire figure was per-item recall leaking from
    training into evaluation.

    Splitting on a stable digest of the name keeps the halves disjoint and reproducible, so a gain can
    only come from structure that generalises across items.
    """
    if part == "all":
        return True
    import hashlib

    digest = hashlib.sha256(setup["name"].encode()).digest()[0]
    return (digest % 2 == 0) if part == "train" else (digest % 2 == 1)


def would_apply(args: dict, setup: dict) -> bool | None:
    """Whether this edit would actually apply, independent of whether it is the *right* edit.

    This is the signal coderoute's implicit channel claims to read: not "did the model solve the task"
    but "did the tool call execute". A real harness discovers it by trying — `edit_file` fails when the
    `old` text is not present in the file, however sensible the intent was.

    Deliberately independent of `must_include`. Deriving the tool result from the verdict would make the
    two evidence channels agree by construction, and the whole point of measuring their agreement is that
    it might be bad news. A model can name exactly the right target and still quote text that does not
    exist — that is a real and common failure, and it is the one this catches.

    `None` when the setup shows no code to check against, in which case nothing honest can be said.
    """
    if setup["tool"] != "edit_file":
        return None
    old = args.get("old")
    if not isinstance(old, str) or not old.strip():
        return False
    # The prompt's fenced fragment is the only "file" that exists here, so it is what an edit has to
    # match. Whitespace-insensitive on the line, because a harness applying a patch would not reject an
    # edit over indentation the prompt itself reflowed.
    #
    # The text lives in the request body, not a `prompt` key — corpus entries are
    # `{name, stack, kind, tool, required, must_include, must_avoid, body}`. This function read
    # `setup["prompt"]` and raised `KeyError` on its first execution: reaching it needs a model that
    # both answers and emits a tool call, and while Ollama Cloud was throttling every request none
    # ever got here. A second upstream ran it once and it failed immediately.
    haystack = " ".join(prompt_text(setup).split())
    needle = " ".join(old.split())
    if not needle:
        return False
    return needle in haystack


def judge(body: bytes, setup: dict) -> tuple[str, str]:
    """Decide the verdict mechanically. Returns (verdict, reason)."""
    try:
        payload = json.loads(body)
    except (ValueError, TypeError):
        return "inconclusive", "response was not JSON"

    choices = payload.get("choices") or []
    if not choices:
        err = (payload.get("error") or {}).get("message", "no choices")
        return "inconclusive", str(err)[:80]

    message = choices[0].get("message") or {}
    calls = message.get("tool_calls") or []
    if not calls:
        # A real capability failure, and the one that was invisible until `declined_tools` existed:
        # asked outright for a tool call, the model answered in prose.
        return "rejected", "declined to call the tool"

    fn = calls[0].get("function") or {}
    if fn.get("name") != setup["tool"]:
        return "rejected", f"called {fn.get('name')!r} instead of {setup['tool']}"

    raw = fn.get("arguments")
    if isinstance(raw, dict):
        args = raw
    else:
        try:
            args = json.loads(raw or "{}")
        except (ValueError, TypeError):
            return "rejected", "arguments were not valid JSON"
    if not isinstance(args, dict):
        return "rejected", "arguments were not an object"

    missing = [k for k in setup["required"] if k not in args]
    if missing:
        return "rejected", f"missing argument(s): {','.join(missing)}"

    # The correctness check. Without it a model could score by emitting a valid call about anything at
    # all, and the numbers would measure schema compliance rather than whether it found the problem.
    # `old` is excluded from both checks. It is the text the model was asked to *quote*, so it
    # necessarily contains the buggy code — and a trap matched against it fires on every correct answer.
    # The Terraform trap `count =` did exactly that: the old span is the `count = length(...)` line.
    # What is being judged is what the model authored, which is `new` and `path`.
    authored = {k: v for k, v in args.items() if k != "old"}
    blob = json.dumps(authored).lower()
    if not any(token in blob for token in setup["must_include"]):
        return "rejected", f"does not mention any of {setup['must_include']}"
    # The negative check, and the discriminating half. `must_include` alone saturated: held-out regret
    # showed 7 of 8 classes at an oracle rate of 1.00, because every model can edit a file. What
    # separates them is knowing the plausible answer is wrong — reaching for `count` in Terraform, or
    # adding the missing React dependency and creating an infinite render loop.
    for trap in setup.get("must_avoid", []):
        if trap in blob:
            return "rejected", f"took the bait: {trap!r}"
    return "accepted", "well-formed call naming the right target, trap avoided"


def one_trial(
    origin: str, key: str, model: str, setup: dict, timeout: int, tag: str,
    report_outcome: bool = True,
) -> tuple[str, str]:
    # The body comes from the corpus so the bytes classified are the bytes sent; only the model
    # changes — and the session marker below, for a reason worth stating.
    #
    # Session identity is derived from the request prefix, so replaying a setup byte-for-byte puts
    # every trial of it in the *same* session. coderoute's implicit channel keeps a per-session
    # watermark and refuses to count the same turn twice, which is correct — without it a rig that
    # replays a transcript would manufacture evidence out of one observation. The consequence here is
    # that a replayed session yields at most one implicit observation ever. Measured: implicit rows
    # stopped at 25 and stayed there while the verifier channel ran on to 152, because every session
    # the grind knew how to create had already been counted.
    #
    # Real sessions differ, so the fix is to make these differ too. The per-trial tag is already
    # unique; carrying it in the first message makes each trial its own session, which is both what
    # production looks like and what lets the implicit channel keep learning.
    body = dict(setup["body"])
    body["model"] = model
    messages = [dict(m) for m in body["messages"]]
    for m in messages:
        if m.get("role") == "user" and isinstance(m.get("content"), str):
            m["content"] = f"[session {tag}]\n{m['content']}"
            break
    body["messages"] = messages
    # A per-trial run tag, which is what makes attribution exact.
    #
    # Reporting against the session alone is not enough here. Session identity is derived from the
    # request prefix, so every trial of the same setup is the *same session* — and a throttled request
    # creates a decision but never gets reported, so the next verdict swept up every model throttled in
    # between. Measured: one report writing three rows for three models, only one of which answered.
    request = urllib.request.Request(
        f"{origin}/r/{tag}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"content-type": "application/json", "authorization": f"Bearer {key}"},
        method="POST",
    )

    calls = None
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            payload = resp.read()
            verdict, reason = judge(payload, setup)
            try:
                calls = (json.loads(payload).get("choices") or [{}])[0] \
                    .get("message", {}).get("tool_calls")
            except (ValueError, TypeError, IndexError, AttributeError):
                calls = None
    except urllib.error.HTTPError as e:
        # A 429 is an upstream condition, not the model failing the task. Reported all the same, as
        # `inconclusive`, so the attempt is closed out — an unreported attempt is what let the previous
        # verdict absorb it.
        verdict, reason = "inconclusive", f"http {e.code}"
    except (urllib.error.URLError, OSError) as e:
        return "inconclusive", str(e)[:60]

    if report_outcome:
        report = urllib.request.Request(
            f"{origin}/v1/outcomes",
            data=json.dumps({"run_tag": tag, "verdict": verdict, "detail": reason}).encode(),
            headers={"content-type": "application/json", "authorization": f"Bearer {key}"},
            method="POST",
        )
        try:
            urllib.request.urlopen(report, timeout=15).read()
        except (urllib.error.URLError, OSError):
            # Never fatal: a lost report costs one observation, not the run.
            pass

    # A second turn carrying the tool result, which is what a real harness sends and what coderoute's
    # implicit channel reads. Without it the benchmark exercises only the reported channel, and the
    # agreement between the two — which decides whether production learning is trustworthy — cannot be
    # measured at all.
    if calls:
        send_tool_result(origin, key, model, setup, body, calls, timeout, tag)
    return verdict, reason


def send_tool_result(
    origin: str, key: str, model: str, setup: dict, body: dict,
    calls: list, timeout: int, tag: str,
) -> None:
    """Send the turn a harness would send back: the model's call, then its result.

    coderoute reads the result and records an implicit outcome for the model that made the call. Nothing
    is reported here — that is the point of the channel.
    """
    fn = (calls[0].get("function") or {})
    raw = fn.get("arguments")
    args = raw if isinstance(raw, dict) else _loads(raw)
    applied = would_apply(args, setup) if isinstance(args, dict) else False

    if applied is None:
        # Nothing honest to say about a tool this check does not model, so no second turn: an invented
        # result would be invented evidence.
        return
    result = (
        f"Applied 1 edit to {args.get('path', 'the file')}"
        if applied
        else "Error: string not found in file"
    )

    follow = dict(body)
    follow["messages"] = list(body["messages"]) + [
        {"role": "assistant", "content": None, "tool_calls": calls},
        {"role": "tool", "tool_call_id": calls[0].get("id", "call_0"), "content": result},
        {"role": "user", "content": "continue"},
    ]
    follow["model"] = model
    request = urllib.request.Request(
        f"{origin}/r/{tag}-t2/v1/chat/completions",
        data=json.dumps(follow).encode(),
        headers={"content-type": "application/json", "authorization": f"Bearer {key}"},
        method="POST",
    )
    try:
        urllib.request.urlopen(request, timeout=timeout).read()
    except (urllib.error.HTTPError, urllib.error.URLError, OSError):
        # A throttled second turn costs one implicit observation, not the trial.
        pass


def _loads(raw):
    try:
        return json.loads(raw or "{}")
    except (ValueError, TypeError):
        return {}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--origin", default="http://127.0.0.1:8787")
    ap.add_argument("--binary", default="../target/release/coderoute")
    ap.add_argument("--pace", type=float, default=60.0,
                    help="seconds between requests; the point is to stay under the throttle "
                         "rather than retry through it")
    ap.add_argument("--rounds", type=int, default=0, help="0 = until stopped")
    ap.add_argument("--timeout", type=int, default=150)
    ap.add_argument("--stacks", default="", help="comma-separated ecosystems to restrict to")
    ap.add_argument("--kinds", default="", help="comma-separated kinds of work to restrict to")
    ap.add_argument("--names", default="",
                    help="comma-separated setup names, or substrings of them, to restrict to")
    ap.add_argument("--split", default="all", choices=["all", "train", "test"],
                    help="restrict to one half of the corpus; see in_split")
    ap.add_argument("--models", default="",
                    help="comma-separated model substrings to restrict to.\n"
                         "Deliberately sampling a thin arm is not cheating: regret's oracle is a maximum "
                         "over arms and is inflated in proportion to how noisy the thinnest one is, so "
                         "balancing arms reduces bias rather than introducing it. Every trial remains an "
                         "independent observation of that model on that task.")
    ap.add_argument(
        "--report-outcomes",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="report mechanical verdicts to coderoute; use --no-report-outcomes on held-out traffic",
    )
    args = ap.parse_args()

    key = os.environ.get("CODEROUTE_API_KEY", "")
    if not key:
        print("CODEROUTE_API_KEY is not set", file=sys.stderr)
        return 2

    models = MODELS
    if args.models:
        wanted = [m.strip() for m in args.models.split(",") if m.strip()]
        # A token carrying an upstream prefix is an explicit id, not a filter, so a model can be
        # ground without first being added to MODELS. Anything else stays a substring match, which is
        # what makes `--models opencode_go` select a whole upstream.
        explicit = [w for w in wanted if (":" in w or w == "auto") and w not in MODELS]
        models = [m for m in MODELS if any(w in m for w in wanted)] + explicit
        if not models:
            print(f"no model matches {wanted}", file=sys.stderr)
            return 2

    corpus = load_corpus(args.binary)
    corpus = [x for x in corpus if in_split(x, args.split)]
    if args.stacks:
        wanted = {s.strip() for s in args.stacks.split(",")}
        corpus = [s for s in corpus if s["stack"] in wanted]
    if args.kinds:
        wanted = {k.strip() for k in args.kinds.split(",")}
        corpus = [s for s in corpus if s["kind"] in wanted]
    if args.names:
        wanted = [n.strip() for n in args.names.split(",") if n.strip()]
        corpus = [s for s in corpus if any(w in s["name"] for w in wanted)]
    if not corpus:
        print("no setups match the given filters", file=sys.stderr)
        return 2

    tally: dict[tuple[str, str, str], dict[str, int]] = {}
    cells = {(s["stack"], s["kind"]) for s in corpus}
    print(f"grinding {len(models)} models over {len(corpus)} setups in {len(cells)} "
          f"ecosystem/kind cells at {args.pace}s pacing", flush=True)

    round_no = 0
    while args.rounds == 0 or round_no < args.rounds:
        round_no += 1
        setup = corpus[(round_no - 1) % len(corpus)]
        # Shuffled so a model is not systematically the one hitting a throttle window, which would
        # turn an upstream pattern into an apparent capability difference.
        order = models[:]
        random.shuffle(order)
        for model in order:
            # Unique per trial: setup, model and round. Two trials must never share a tag, or one
            # verdict would attribute to both.
            tag = run_tag(f"g{round_no}", setup["name"], model)
            verdict, reason = one_trial(
                args.origin, key, model, setup, args.timeout, tag, args.report_outcomes
            )
            slot = tally.setdefault((model, setup["stack"], setup["kind"]), {})
            slot[verdict] = slot.get(verdict, 0) + 1
            short = model.removeprefix("ollama_cloud:")
            print(f"  r{round_no:<3} {setup['stack']:<7} {setup['kind']:<9} {short:<22} "
                  f"{verdict:<13} {reason}", flush=True)
            time.sleep(args.pace)

        print(f"  --- after round {round_no} ({setup['name']}) " + "-" * 24, flush=True)
        for (model, stack, kind), t in sorted(tally.items()):
            judged = t.get("accepted", 0) + t.get("rejected", 0)
            if not judged:
                continue
            short = model.removeprefix("ollama_cloud:")
            print(f"      {short:<22} {stack}/{kind:<12} {t.get('accepted', 0)}/{judged} judged"
                  f"  ({t.get('inconclusive', 0)} inconclusive)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
