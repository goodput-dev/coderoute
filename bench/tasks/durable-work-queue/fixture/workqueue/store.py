"""SQLite-backed durable queue.

The schema and row conversion are supplied. The state transitions are the
exercise: they must remain correct when separate ``QueueStore`` objects point
at the same database file.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from .model import Job


STATES = ("queued", "running", "succeeded", "failed", "dead")

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    payload TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('queued','running','succeeded','failed','dead')),
    attempts INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL,
    available_at REAL NOT NULL,
    lease_owner TEXT,
    lease_expires_at REAL,
    result TEXT,
    error TEXT,
    idempotency_key TEXT UNIQUE,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS job_dependencies (
    job_id INTEGER NOT NULL REFERENCES jobs(id),
    depends_on_id INTEGER NOT NULL REFERENCES jobs(id),
    PRIMARY KEY (job_id, depends_on_id),
    CHECK (job_id <> depends_on_id)
);
CREATE INDEX IF NOT EXISTS jobs_claim_order
    ON jobs(state, available_at, created_at, id);
"""


class QueueStore:
    def __init__(self, path: str | Path, clock: Callable[[], float] = time.time) -> None:
        self.path = str(path)
        self.clock = clock
        with self._connect() as db:
            db.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("PRAGMA busy_timeout = 10000")
        return db

    @staticmethod
    def _job(row: sqlite3.Row) -> Job:
        return Job(
            id=row["id"],
            kind=row["kind"],
            payload=json.loads(row["payload"]),
            state=row["state"],
            attempts=row["attempts"],
            max_attempts=row["max_attempts"],
            available_at=row["available_at"],
            lease_owner=row["lease_owner"],
            lease_expires_at=row["lease_expires_at"],
            result=None if row["result"] is None else json.loads(row["result"]),
            error=row["error"],
            idempotency_key=row["idempotency_key"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def enqueue(
        self,
        kind: str,
        payload: dict[str, Any],
        *,
        max_attempts: int = 3,
        delay: float = 0,
        idempotency_key: str | None = None,
        depends_on: Iterable[int] = (),
    ) -> Job:
        raise NotImplementedError

    def get(self, job_id: int) -> Job:
        raise NotImplementedError

    def list(self, state: str | None = None) -> list[Job]:
        raise NotImplementedError

    def claim(self, worker: str, *, lease_seconds: float = 30) -> Job | None:
        raise NotImplementedError

    def complete(self, job_id: int, worker: str, result: Any = None) -> Job:
        raise NotImplementedError

    def fail(
        self,
        job_id: int,
        worker: str,
        error: str,
        *,
        base_delay: float = 1,
    ) -> Job:
        raise NotImplementedError

    def stats(self) -> dict[str, int]:
        raise NotImplementedError
