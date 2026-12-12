from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path

from workqueue import Conflict, NotFound, QueueStore, ValidationError
from workqueue.cli import run


class MutableClock:
    def __init__(self, value: float = 1000.0) -> None:
        self.value = value

    def __call__(self) -> float:
        return self.value


class QueueTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "queue.sqlite"
        self.clock = MutableClock()
        self.queue = QueueStore(self.path, self.clock)

    def test_enqueue_round_trips_across_store_instances(self):
        made = self.queue.enqueue("email", {"to": "a@example.com", "n": 2})
        reopened = QueueStore(self.path, self.clock).get(made.id)
        self.assertEqual(reopened.payload, {"to": "a@example.com", "n": 2})
        self.assertEqual(reopened.state, "queued")
        self.assertEqual(reopened.available_at, 1000.0)

    def test_enqueue_validates_inputs(self):
        for args in [("", {}), ("x", []), ("x", {})]:
            with self.subTest(args=args), self.assertRaises(ValidationError):
                if args == ("x", {}):
                    self.queue.enqueue(*args, max_attempts=0)
                else:
                    self.queue.enqueue(*args)  # type: ignore[arg-type]
        with self.assertRaises(ValidationError):
            self.queue.enqueue("x", {}, delay=-1)

    def test_idempotency_returns_original_without_mutation(self):
        first = self.queue.enqueue("email", {"v": 1}, idempotency_key="same")
        again = self.queue.enqueue(
            "other", {"v": 2}, max_attempts=9, delay=12, idempotency_key="same"
        )
        self.assertEqual(again, first)
        self.assertEqual(len(self.queue.list()), 1)

    def test_dependencies_must_exist_and_are_deduplicated(self):
        parent = self.queue.enqueue("parent", {})
        child = self.queue.enqueue("child", {}, depends_on=[parent.id, parent.id])
        self.assertEqual(child.id, parent.id + 1)
        with self.assertRaises(NotFound):
            self.queue.enqueue("bad", {}, depends_on=[999])

    def test_get_missing_and_list_validation(self):
        with self.assertRaises(NotFound):
            self.queue.get(88)
        with self.assertRaises(ValidationError):
            self.queue.list("imaginary")

    def test_claim_is_fifo_and_obeys_delay(self):
        later = self.queue.enqueue("later", {}, delay=5)
        ready = self.queue.enqueue("ready", {})
        claimed = self.queue.claim("w")
        self.assertEqual(claimed.id, ready.id)
        self.assertEqual(claimed.attempts, 1)
        self.assertEqual(claimed.lease_expires_at, 1030.0)
        self.assertIsNone(self.queue.claim("w2"))
        self.clock.value = 1005
        self.assertEqual(self.queue.claim("w2").id, later.id)

    def test_dependency_blocks_until_parent_succeeds(self):
        parent = self.queue.enqueue("parent", {})
        child = self.queue.enqueue("child", {}, depends_on=[parent.id])
        self.assertEqual(self.queue.claim("w").id, parent.id)
        self.assertIsNone(self.queue.claim("w2"))
        self.queue.complete(parent.id, "w", {"ok": True})
        self.assertEqual(self.queue.claim("w2").id, child.id)

    def test_complete_requires_current_owner_and_round_trips_result(self):
        job = self.queue.enqueue("x", {})
        self.queue.claim("alice")
        with self.assertRaises(Conflict):
            self.queue.complete(job.id, "bob")
        done = self.queue.complete(job.id, "alice", {"answer": 42})
        self.assertEqual(done.state, "succeeded")
        self.assertEqual(done.result, {"answer": 42})
        self.assertIsNone(done.lease_owner)
        with self.assertRaises(Conflict):
            self.queue.complete(job.id, "alice")

    def test_failure_requeues_with_exponential_backoff(self):
        job = self.queue.enqueue("x", {}, max_attempts=3)
        self.queue.claim("w")
        failed = self.queue.fail(job.id, "w", "first", base_delay=2)
        self.assertEqual(failed.state, "queued")
        self.assertEqual(failed.available_at, 1002.0)
        self.assertIsNone(failed.lease_owner)
        self.assertIsNone(self.queue.claim("w"))
        self.clock.value = 1002
        self.queue.claim("w")
        failed = self.queue.fail(job.id, "w", "second", base_delay=2)
        self.assertEqual(failed.available_at, 1006.0)

    def test_exhausted_failure_becomes_dead(self):
        job = self.queue.enqueue("x", {}, max_attempts=1)
        self.queue.claim("w")
        dead = self.queue.fail(job.id, "w", "nope")
        self.assertEqual(dead.state, "dead")
        self.assertIsNone(self.queue.claim("w"))

    def test_fail_validates_owner_and_delay(self):
        job = self.queue.enqueue("x", {})
        self.queue.claim("alice")
        with self.assertRaises(Conflict):
            self.queue.fail(job.id, "bob", "no")
        with self.assertRaises(ValidationError):
            self.queue.fail(job.id, "alice", "no", base_delay=-1)

    def test_expired_lease_is_reclaimed_and_stale_owner_loses_rights(self):
        job = self.queue.enqueue("x", {})
        first = self.queue.claim("alice", lease_seconds=5)
        self.assertEqual(first.attempts, 1)
        self.assertIsNone(self.queue.claim("bob"))
        self.clock.value = 1005
        second = self.queue.claim("bob", lease_seconds=8)
        self.assertEqual(second.id, job.id)
        self.assertEqual(second.attempts, 2)
        self.assertEqual(second.lease_expires_at, 1013.0)
        with self.assertRaises(Conflict):
            self.queue.complete(job.id, "alice")

    def test_claim_validates_worker_and_lease(self):
        self.queue.enqueue("x", {})
        with self.assertRaises(ValidationError):
            self.queue.claim("")
        with self.assertRaises(ValidationError):
            self.queue.claim("w", lease_seconds=0)

    def test_two_stores_cannot_claim_the_same_job(self):
        job = self.queue.enqueue("x", {})
        barrier = threading.Barrier(3)
        claimed: list[int | None] = []
        errors: list[BaseException] = []

        def worker(name: str) -> None:
            try:
                other = QueueStore(self.path, self.clock)
                barrier.wait()
                result = other.claim(name)
                claimed.append(None if result is None else result.id)
            except BaseException as exc:  # recorded and asserted in the main thread
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(name,)) for name in ("a", "b")]
        for thread in threads:
            thread.start()
        barrier.wait()
        for thread in threads:
            thread.join(5)
        self.assertEqual(errors, [])
        self.assertEqual(claimed.count(job.id), 1)
        self.assertEqual(claimed.count(None), 1)

    def test_stats_contains_all_states(self):
        self.queue.enqueue("queued", {})
        self.queue.enqueue("running", {})
        self.queue.claim("w")
        self.assertEqual(
            self.queue.stats(),
            {"queued": 1, "running": 1, "succeeded": 0, "failed": 0, "dead": 0},
        )


class CliTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.clock = MutableClock()
        self.queue = QueueStore(Path(self.tmp.name) / "queue.sqlite", self.clock)

    def call(self, *args: str):
        code, output = run(list(args), self.queue)
        self.assertEqual(code, 0, output)
        return json.loads(output)

    def test_cli_complete_flow_is_json(self):
        made = self.call("enqueue", "email", '{"to":"a"}', "--key", "k")
        claimed = self.call("claim", "worker", "--lease-seconds", "4")
        self.assertEqual(claimed["id"], made["id"])
        done = self.call("complete", str(made["id"]), "worker", "--result", '{"ok":true}')
        self.assertEqual(done["state"], "succeeded")
        self.assertEqual(self.call("get", str(made["id"]))["result"], {"ok": True})

    def test_cli_claim_empty_and_stats(self):
        self.assertIsNone(self.call("claim", "worker"))
        self.assertEqual(self.call("stats")["queued"], 0)

    def test_cli_dependencies_and_failure(self):
        parent = self.call("enqueue", "parent", "{}")
        child = self.call(
            "enqueue", "child", "{}", "--depends-on", str(parent["id"]), "--max-attempts", "1"
        )
        self.call("claim", "w")
        failed = self.call("fail", str(parent["id"]), "w", "broken")
        self.assertEqual(failed["state"], "queued")
        self.assertEqual(child["state"], "queued")

    def test_cli_reports_domain_and_json_errors_without_throwing(self):
        code, output = run(["get", "999"], self.queue)
        self.assertEqual(code, 1)
        self.assertIn("error", json.loads(output))
        code, output = run(["enqueue", "x", "not-json"], self.queue)
        self.assertEqual(code, 2)
        self.assertIn("error", json.loads(output))


if __name__ == "__main__":
    unittest.main()
