"""A deterministic JSON command dispatcher for :mod:`workqueue`."""

from __future__ import annotations

import argparse
import json
from typing import Any

from .store import QueueStore


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="workqueue")
    sub = parser.add_subparsers(dest="command", required=True)

    enqueue = sub.add_parser("enqueue")
    enqueue.add_argument("kind")
    enqueue.add_argument("payload")
    enqueue.add_argument("--max-attempts", type=int, default=3)
    enqueue.add_argument("--delay", type=float, default=0)
    enqueue.add_argument("--key")
    enqueue.add_argument("--depends-on", default="")

    claim = sub.add_parser("claim")
    claim.add_argument("worker")
    claim.add_argument("--lease-seconds", type=float, default=30)

    complete = sub.add_parser("complete")
    complete.add_argument("job_id", type=int)
    complete.add_argument("worker")
    complete.add_argument("--result", default="null")

    fail = sub.add_parser("fail")
    fail.add_argument("job_id", type=int)
    fail.add_argument("worker")
    fail.add_argument("error")
    fail.add_argument("--base-delay", type=float, default=1)

    get = sub.add_parser("get")
    get.add_argument("job_id", type=int)
    sub.add_parser("stats")
    return parser


def _jsonable(value: Any) -> Any:
    if hasattr(value, "__dataclass_fields__"):
        return {name: getattr(value, name) for name in value.__dataclass_fields__}
    return value


def run(argv: list[str], store: QueueStore) -> tuple[int, str]:
    """Execute one command and return ``(exit_code, one_json_value)``."""
    raise NotImplementedError
