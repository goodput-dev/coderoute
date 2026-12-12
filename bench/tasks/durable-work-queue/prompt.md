# Complete the durable work queue

This repository contains a partially implemented, standard-library-only Python
package named `workqueue`. Finish it so the full test suite passes:

    python3 -m unittest discover -s tests -p 'test_*.py' -q

The public contract is represented by `Job`, `QueueStore`, the errors in
`workqueue.errors`, and `workqueue.cli.run(argv, store)`. Preserve those APIs.

Required behavior:

- Persist jobs in SQLite and round-trip JSON payloads/results across store
  instances. Invalid inputs raise `ValidationError`; missing jobs/dependencies
  raise `NotFound`; invalid state or lease ownership raises `Conflict`.
- `enqueue` supports delay, retry limits, dependencies, and optional
  idempotency keys. Reusing a key returns the original job without mutating it.
- `claim(worker, lease_seconds=...)` is atomic across independent store
  instances. It chooses the oldest eligible job, gates dependants until every
  dependency succeeds, increments attempts, and grants a lease. An expired
  running lease may be reclaimed by another worker; a live one may not.
- `complete` and `fail` require the current lease owner. Failure either
  requeues with exponential backoff (`base_delay * 2 ** (attempts - 1)`) or
  moves an exhausted job to `dead`; both clear the lease.
- `stats()` returns counts for all five states, including zeroes.
- The CLI supports `enqueue`, `claim`, `complete`, `fail`, `get`, and `stats`,
  emits one deterministic JSON value, and returns `(exit_code, output)`.

Do not weaken or delete tests. Keep the implementation dependency-free and
safe under concurrent claimers. Read the existing types and tests before
editing, then run the complete suite.
