#!/usr/bin/env python3
"""Reduce a raw wire capture to a committable *shape* summary.

Raw captures under ``fixtures/raw/`` contain real prompts, tool schemas, and
repository contents, so they are git-ignored. What the dialect translators actually
need to be tested against is the request's *shape*: which keys are present, how many
tools, how many system blocks, where the cache breakpoints sit and with what TTL.

This script extracts exactly that and drops the content, producing an artefact that
is safe to commit and diff.

    python shape_summary.py fixtures/raw/anthropic_messages/*.json
    python shape_summary.py --out fixtures/golden fixtures/raw/**/*.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

# Keys whose *values* are prompt content and must never be copied into a summary.
CONTENT_KEYS = {
    "content", "text", "system", "messages", "input", "instructions",
    "arguments", "input_schema", "description", "tool_result", "thinking",
}


def find_breakpoints(obj: Any, path: str = "", out: list | None = None) -> list[dict]:
    """Locate every `cache_control` breakpoint and its path.

    Placement is part of the cache key, so *where* a breakpoint sits matters as
    much as how many there are.
    """
    out = [] if out is None else out
    if isinstance(obj, dict):
        if "cache_control" in obj:
            out.append({"at": path or "<root>", "cache_control": obj["cache_control"]})
        for k, v in obj.items():
            find_breakpoints(v, f"{path}.{k}", out)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            find_breakpoints(v, f"{path}[{i}]", out)
    return out


def summarise(record: dict) -> dict:
    body = record["request"]["body"]
    if not isinstance(body, dict):
        body = {}
    resp = record["response"]["body"]

    system = body.get("system")
    tools = body.get("tools") or []

    return {
        "_note": (
            "Shape summary of a real wire request captured by `coderoute capture`. "
            "Prompt content is deliberately excluded — raw captures stay under "
            "fixtures/raw/ (git-ignored). Used by dialect-conformance tests."
        ),
        "dialect": record["dialect"],
        "harness": record["harness"],
        "captured_at": record["captured_at"],
        "response": {
            "status": record["response"]["status"],
            "kind": resp.get("kind"),
            "sse_event_count": len(resp.get("events", [])),
            # Anthropic names its SSE events; OpenAI does not. Which of those is
            # true is the single most load-bearing fact for M3's stream synthesis.
            "sse_event_names": sorted(
                {e["event"] for e in resp.get("events", []) if e.get("event")}
            ),
        },
        "request": {
            "method": record["request"]["method"],
            "path": record["request"]["path"],
            "body_bytes": record["request"]["body_bytes"],
            "model": body.get("model"),
            "stream": body.get("stream"),
            "max_tokens": body.get("max_tokens"),
            "top_level_keys": sorted(body.keys()),
            "n_tools": len(tools),
            "tool_names": [t.get("name") for t in tools if isinstance(t, dict)],
            "n_system_blocks": len(system) if isinstance(system, list) else None,
            "system_is_string": isinstance(system, str),
            "n_messages": len(body.get("messages") or body.get("input") or []),
            "cache_breakpoints": find_breakpoints(body),
        },
        "headers_present": sorted(k for k, _ in record["request"]["headers"]),
    }


def assert_no_content_leaked(summary: dict, raw: dict) -> None:
    """Fail loudly if a summary picked up prompt text.

    The whole reason this file exists is that the raw capture is sensitive. A
    summary that quietly carried content through would defeat it, so the check is
    an assertion rather than a code review.
    """
    blob = json.dumps(summary)
    body = raw["request"]["body"]
    if isinstance(body, dict):
        for key in CONTENT_KEYS:
            value = body.get(key)
            if isinstance(value, str) and len(value) > 40 and value[:40] in blob:
                raise SystemExit(f"content leaked into summary via `{key}`")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("captures", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("fixtures/golden"))
    ap.add_argument(
        "--largest-only",
        action="store_true",
        help="per dialect, summarise only the largest request — usually the "
        "interesting one, since it carries the full tool set",
    )
    args = ap.parse_args()

    records = []
    for path in args.captures:
        if not path.is_file():
            continue
        try:
            records.append((path, json.load(open(path))))
        except json.JSONDecodeError as e:
            print(f"  skipping {path}: {e}")

    if not records:
        raise SystemExit("no readable captures")

    if args.largest_only:
        by_dialect: dict[str, tuple[Path, dict]] = {}
        for path, rec in records:
            d = rec["dialect"]
            if d not in by_dialect or (
                rec["request"]["body_bytes"] > by_dialect[d][1]["request"]["body_bytes"]
            ):
                by_dialect[d] = (path, rec)
        records = list(by_dialect.values())

    args.out.mkdir(parents=True, exist_ok=True)
    for path, rec in records:
        summary = summarise(rec)
        assert_no_content_leaked(summary, rec)

        name = f"{rec['harness']}-{rec['dialect']}.shape.json"
        dest = args.out / name
        dest.write_text(json.dumps(summary, indent=2) + "\n")

        req = summary["request"]
        bps = req["cache_breakpoints"]
        ttls = sorted({b["cache_control"].get("ttl", "default") for b in bps})
        print(f"{dest}")
        print(f"    body {req['body_bytes']:>9,} bytes   tools {req['n_tools']:>3}   "
              f"messages {req['n_messages']:>3}   breakpoints {len(bps)}  ttl={ttls}")
        if summary["response"]["sse_event_names"]:
            print(f"    sse events named: {', '.join(summary['response']['sse_event_names'])}")
        elif summary["response"]["sse_event_count"]:
            print(f"    sse events unnamed: {summary['response']['sse_event_count']} "
                  f"(OpenAI style)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
