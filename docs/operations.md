# Operations

## Running

```bash
coderoute capture                    # M0: transparent recording proxy
coderoute capture --dir /tmp/caps --forward openai_chat=https://openrouter.ai
coderoute traces --tenant local      # trace store report
coderoute config                     # effective config after validation
```

`--config` defaults to `coderoute.toml`. A missing file is not an error: the
defaults are a working single-node setup, which keeps a fresh checkout usable.

Logging: `--log` or `CODEROUTE_LOG`, e.g. `CODEROUTE_LOG=coderoute_ingress=debug`.

## Environment

| Variable | Purpose | Present here? |
|---|---|---|
| `OLLAMA_API_KEY` | Ollama Cloud | **yes** |
| `OPENROUTER_API_KEY` | OpenRouter | **no** — blocks M1 |
| `CODEROUTE_API_KEY` | ingress bearer token (routing mode; unused in capture) | set as needed |
| `CODEROUTE_LOG` | log filter | optional |

## Safety switches

All default to the safe position. Each is independently switchable so a problem can
be isolated without redeploying.

| Switch | Default | Effect when enabled |
|---|---|---|
| `cache.serve` | `false` | serve cached responses |
| `cache.shadow` | `true` | score hits without serving |
| `cache.semantic` | `false` | allow embedding-similarity candidates |
| `loop_detector.interrupt` | `false` | actually interrupt loops |
| `loop_detector.shadow` | `true` | detect without acting |
| `router.switch_hysteresis` | `true` | honour cache-driven stickiness |

`serve` + `shadow` together is rejected at startup, as is `interrupt` + `shadow`:
shadow mode acts *instead of* the live behaviour, so the combination is
contradictory and almost certainly a misunderstanding rather than an intent.

## Graceful shutdown

Ctrl-C or SIGTERM drains in-flight work. This matters more than usual in capture
mode: an abrupt exit loses the record for whatever stream is still in flight, which
is reliably the longest and most interesting one.

## Alarms

| Signal | Meaning |
|---|---|
| `cache_read_rate` collapse | **translation stopped being byte-deterministic** — coderoute is now costing money instead of saving it. See [cache-economics.md](cache-economics.md) |
| `unreconciled_count` rising | requests whose observed cost never arrived: unattributable spend under pooled credentials |
| throttle rate on an upstream | pool condition, **not** model unreliability — kept as a separate field from `error_rate` for this reason |
| `NoFeasibleModel` (422) | constraints excluded everything; `coderoute explain` gives the per-model reason |

The first is the one to watch. It is the only failure in the system that is both
economically significant and completely silent — nothing else breaks when it
happens.

## Storage

- **single_node**: SQLite at `store.url`, WAL mode, `synchronous = NORMAL`. A trace
  row is worth a millisecond, not a millisecond-and-an-fsync per request.
- **clustered** (M7): durable traces plus shared session state.

Captures are one JSON file per exchange, written to a temp file and renamed. Agent
bodies are large, and a single corrupt write should cost one fixture rather than a
whole session's worth. `captures/` is git-ignored — it contains real prompts and
repository contents; only a curated set is promoted to `fixtures/golden`.

## Clustered session state

### What clustering actually has to preserve

Not durability — *recognition*. Switch hysteresis needs an incumbent: the model this session's
prefix is already warm on. With in-process state each instance has its own view, so a session
whose turns land on different instances looks new on every one, hysteresis never engages, and
the router degrades to per-request choice. `docs/cache-economics.md` measures that as costing
**more** than never routing at all — 4.0x on the turn a prefix is abandoned.

So the property is *any instance recognises any session*, which is why it is worth testing with
real processes rather than threads.

### Measured, with a control

Three instances on separate ports, separate trace databases, one shared session store. A single
six-turn session round-robined so no turn hits the same instance twice. Then the same shape in
`single_node` as a control.

| mode | instance 1's first decision | instance 2's first decision |
|---|---|---|
| `clustered` (shared store) | `Rules` | **`Sticky`** |
| `single_node` (control) | `Rules` | **`Rules`** |

Instance 1 reports `Rules` in both — it created the session, so there is nothing to be sticky
to. The difference is instance 2: with shared state it holds the incumbent on its *first ever*
request, having no local state to have learned it from; without shared state it sees the same
session as brand new.

The shared store held **one** session row across all three instances — 11 turns, one incumbent,
one chain — rather than three competing rows.

The control is what makes this a proof rather than an observation. `Sticky` alone would be
consistent with an instance having simply seen the session before.

### Why SQLite, and the limit

WAL mode gives genuine multi-process concurrency with no new dependency, and it is the
deployment shape that exists today: several workers behind a local balancer. **It does not span
hosts.** A multi-host cluster needs a network backend.

That is a deployment choice rather than a rewrite, because the `SessionStore` trait was cut in
M0 before there was anything to put behind it — Valkey or Postgres is a new file, not an edit to
every call site.

### Configuration, and why it refuses to guess

```toml
[deployment]
mode = "clustered"
session_store_url = "/var/lib/coderoute/sessions.db"
```

`clustered` without `session_store_url` is a **startup error**. Silently falling back to
in-process state would produce a cluster that looks healthy and quietly loses every session's
incumbent at the load balancer — surfacing as an unexplained cost increase, not as an error.

### The cost this makes visible

Session state carries the full prefix chain: a 32-byte hash per turn, so a 1,000-turn session is
32KB, written and read on every turn. In process that was free. Shared, it is I/O that grows
with session length — hence `SharedSessions::prune`, which a clustered deployment should run on
a schedule rather than on the request path. Unbounded retention is a slow leak, the kind that
surfaces months later.

The chain is stored as a packed blob rather than JSON hex, which would double it.

## Fair-share admission in production

Wired in front of both request paths, and deliberately **before the body is read** — refusing a
saturated tenant should not first cost the memory of buffering a 64MB request.

Ships `enforce = false`, `shadow = true`, like the response cache and the loop detector.
Enforcement changes the failure mode of every request under load, so the number of requests it
*would* refuse is collected first. `enforce` and `shadow` together is a config error: shadow
exists to measure what enforcement would do, so doing both makes the measurement meaningless.

The admission clock is **monotonic**, not wall-clock. A clock adjustment must not appear as
elapsed time and hand every token bucket a windfall refill.

## Cluster cost attribution

With pooled upstream credentials the provider bills **one number** for the whole pool, so the
trace log is the only per-tenant cost record that exists. In a cluster those traces are
per-instance, so any per-tenant figure means summing across instances.

```
coderoute rollup --instance node-1=/var/lib/coderoute/n1.sqlite \
                 --instance node-2=/var/lib/coderoute/n2.sqlite \
                 --invoice-usd 412.80
```

### The trap this is designed around

The obvious implementation globs a directory, sums the trace databases it finds, and reports the
total. That is wrong in a way that is worse than incomplete.

If one instance's database is missing, unreadable, or on a full disk, its spend silently vanishes
from the sum. Reconciliation compares *our* attributed total against the upstream's reported
usage — so a missing instance makes attributed spend go **down**, which reads as
*under*-attribution. The drift metric moves toward "we attributed less than the provider
charged", which is the identical signature to an ordinary billing gap. **The one condition you
most need to notice is disguised as the condition you are already watching for.**

So instances are **named explicitly** rather than discovered. Discovery cannot distinguish "this
instance has served nothing" from "this instance's records are gone", and those have opposite
billing meanings. Any unread instance makes the rollup incomplete, the report says so before any
total, and `drift_against` returns `None` — a drift figure from a partial rollup is not slightly
wrong, it points at the wrong cause.

### Drift is signed

Positive means we attributed *more* than the provider charged — suspect double counting.
Negative means *less* — suspect lost records. Those have opposite causes, and a magnitude alone
would not say which.

### Two reporting defects found by running it

Both surfaced only from reading real output, not from tests:

- **`total: -0.000000`.** Rust's `Sum` for `f64` yields **negative zero** over an empty iterator,
  so an empty rollup rendered as a negative total. Cosmetic, but a negative number in a billing
  report reads as a bug and costs the reader their trust in every other figure on the page.
- **An empty spend table read as "no usage".** Against the live cluster every request went to a
  subscription upstream, so there was correctly nothing to attribute — and the report showed an
  empty table with a zero total, which is indistinguishable from an idle service. It now counts
  subscription decisions separately and says which case it is. Same distinction that pegged the
  billing alarm at 100% in M2 before `CostBasis` existed.

## Key persistence

`Registry::load` / `save`, as JSON. Without it, restarting the service invalidates every
customer's credential — for a hosted product that is not a degradation, it is an outage that
ends only when every tenant is re-onboarded.

JSON rather than a database: the key set is small, read once at startup, and edited by an
operator. A file they can inspect and diff is worth more than query capability, and the records
hold only hashes.

- **A missing file is not an error** — a fresh deployment has no keys, and refusing to start
  would make bootstrapping impossible.
- **A malformed file *is* an error.** Starting with silently-empty auth would reject every real
  credential while the service looked healthy, turning a corrupt file into an outage
  misattributed to the clients.
- **Writes are atomic** (temp-file-and-rename). A partial write is worse than no write: a
  truncated registry parses as malformed and refuses to start, taking the service down on the
  *next* restart rather than at the moment of the fault.

## Metrics

`GET /metrics`, Prometheus text format.

### Why it exists

Six alarms were built across earlier milestones — cache preservation, unsafe-hit rate, loop flag
rate, billing gaps, admission refusals, invoice drift — and **not one was watchable**. Each was a
log line or a CLI invocation, so each depended on somebody remembering to look. An alarm nobody
can subscribe to is documentation, not monitoring.

### It is authenticated, against Prometheus convention

Convention is an unauthenticated `/metrics` on a private port. For a **multi-tenant hosted**
service that is wrong: per-tenant labels publish customer names, request volumes and spend to
anyone who can reach it. That is competitive intelligence about your customers, and it is the same
category of mistake as the [cross-tenant cache
oracle](security.md#the-cross-tenant-prefix-cache-oracle) — a side channel created by a decision
that looked purely operational.

Two rules, with the safe defaults:

| | |
|---|---|
| The endpoint requires the API bearer credential | costs one line of scrape config |
| `metrics.per_tenant` defaults to **false** | aggregates are always served, because an operator watching for a billing gap does not need to know *whose* it is |

### `NaN`, not a fabricated zero

Several figures are `Option` deliberately: "no cache-eligible traffic" and "caching is perfect"
are opposite facts, and nearly every milestone had to fix somewhere they rendered identically.
Prometheus has no null, so an absent measurement is emitted as `NaN`, which a query treats as
missing. Emitting `0` would convert a carefully-preserved distinction into a green dashboard with
nothing behind it.

Live against the real cluster trace, that is exactly what shows:

```
coderoute_decisions_total{model="ollama_cloud:deepseek-v4-flash",policy="Rules"} 1
coderoute_decisions_total{model="ollama_cloud:deepseek-v4-flash",policy="Sticky"} 5
coderoute_upstream_responses_total{status="200"} 1
coderoute_upstream_responses_total{status="429"} 5
coderoute_cache_miss_ratio NaN
coderoute_subscription_decisions 6
```

`NaN` because no request was cache-eligible — subscription upstreams have no prompt cache — and
`subscription_decisions 6` is what stops that reading as an idle service.

### Details that matter

- **Statuses are separate labels, not an error rate.** A 429 is a pool condition, not a model
  fault; merging them would route traffic away from a model that is working.
- **Policy is a label**, so a regression after enabling a new routing layer stays separable from
  hysteresis simply pinning an incumbent.
- **Label values are escaped.** Tenant names come from configuration, so a single unescaped quote
  is reachable — and it makes the *whole* scrape unparseable, taking down every metric including
  the ones that would have shown the problem. A test feeds a hostile tenant name and asserts the
  quotes stay balanced.
- **No trace store returns 503, not an empty document.** Zeros from a service that is not
  recording are indistinguishable from zeros from a service with no traffic.

## Backpressure

Admission handles *rate*. Backpressure handles *saturation* — what happens when the upstream is
slow rather than rate-limiting us, and in-flight work accumulates.

### The per-tenant reservation is not a ceiling

With a reservation of 8 and N tenants, the global limit is 8N — which grows without bound as
tenants are added. Each in-flight request holds a task, an upstream connection, and a streaming
tail buffer, and an agentic turn can legitimately run for many minutes. So `admission.max_in_flight`
is a hard process-wide ceiling, and `Rejection::Saturated` is a third rejection reason alongside
`TenantQuota` and `PoolContention` — because they call for three different responses: raise this
tenant's quota, add pool capacity, or add an instance. An operator sent to tune a quota when the
service is saturated will not fix anything.

Saturation returns **503 with `Retry-After: 2`**, not 429. A 429 tells the client it asked for too
much, sending it to reduce its own rate — the wrong action when the service is simply full.

A saturation refusal does **not** charge the tenant's quota: when the process is full the answer is
the same for every tenant, so billing them for a refusal nobody could have avoided penalises them
for our capacity.

### The bounded stream tail

`usage_from_sse` scans lines in reverse and stops at the first event carrying usage, which arrives
in the terminal event. The streaming relay was nonetheless accumulating **the entire response body**
to feed it — megabytes per in-flight request, held to read a few hundred bytes. And it was
unbounded: an upstream that streamed indefinitely would drive the process to OOM while the client
saw a perfectly healthy stream.

Replaced with a 64KB `TailBuffer`. A thousand concurrent streams now cost tens of megabytes of
accumulation rather than gigabytes, and the bound holds even against a provider that sends the whole
response in one frame.

### The bug that argues for RAII

`Admitted` began as a plain handle the caller had to release, with
`#[must_use = "an admitted request must be released"]` on it. It shipped with the release **never
called**: `let _admitted = admit(...)` satisfies `must_use` while doing precisely the wrong thing.
The in-flight count only ever grew, so once it reached the ceiling the service would have refused
**every request, permanently**.

An attribute that describes an obligation does not create one. `Admitted` now releases on `Drop`
and is neither `Clone` nor `Copy`, so the slot cannot be leaked and cannot be double-released.

The remaining requirement is that the guard live as long as the work — which for a streamed response
means moving it into the task driving the stream. Left in the handler it would release as soon as
the response headers were sent while the stream ran on for minutes, so the ceiling would not have
bounded streaming work at all: the case that matters most for agentic traffic.

### What was verified live, and what was not

**Verified:** the slot leak is gone. Four sequential requests succeeded through a ceiling of 3 —
with the leak, everything from the fourth onward would have been refused forever.

**Not verified live:** the saturation refusal itself. Holding a slot open against Ollama Cloud is
unreliable — it either answers in under a second or throttles — and a relayed upstream 429 carrying
*its own* `Retry-After: 17` looks exactly like an admission refusal in a curl transcript. Reading
status codes alone is how you convince yourself a path works when it never ran. The ceiling logic
and the status mapping are covered by unit tests instead, which is the honest substitute.

## Cross-host clustering

`RedisSessions` puts session state in Redis or Valkey, which is what makes clustering across
*hosts* possible. `SharedSessions` (SQLite WAL) covers several processes on one host; it does not
cross machines.

```toml
[deployment]
mode = "clustered"
session_store_url = "redis://127.0.0.1:6379"
```

The backend is chosen by **URL scheme** rather than a separate flag, so the two cannot disagree — a
mode saying `clustered` while pointing at a local file would look like a cluster while silently
giving every host its own view. A clustered instance whose store does not answer `PING` **refuses to
start**, for the same reason: losing every session's incumbent surfaces as an unexplained cost
increase, not an error.

### Verified over the network backend

Three instances, separate trace databases, one Redis, a six-turn session round-robined so no turn
hits the same instance twice:

| | |
|---|---|
| sessions in Redis | **1** (`coderoute:s:local:local/e4dae6cda1ec/...`) |
| instance 1's first decision | `Rules` — it created the session |
| instance 2's first decision | **`Sticky`** |
| instance 3's first decision | **`Sticky`** |

Instances 2 and 3 hold the incumbent on their first-ever request, with no local state to have
learned it from. Same result as the [SQLite run](#clustered-session-state), now across a network
store.

### The finding: a synchronous trait forecloses an async backend

`SessionStore` was cut in M0 with the claim that a clustered backend would be *a new impl rather
than a rewrite*. The **shape** of that claim held — nothing above the module knows which store it
holds, and this really was one new file. The **signature** did not.

The trait is synchronous, and the lookup happens inside a synchronous closure (`fingerprint_with`)
which itself runs inside an async handler. So an async Redis client cannot be used without
restructuring the request path — the trait forecloses the very backend it was designed to enable.

This uses the **synchronous** client, which blocks a tokio worker thread per lookup:

- **Co-located Redis** (sub-millisecond): fine. A worker is parked for less time than the JSON parse
  the same request already pays.
- **Redis across a WAN** (tens of milliseconds): not fine. At 20ms per lookup a worker serves at
  most 50 sessions a second, and the runtime's worker count becomes the throughput ceiling.

So timeouts are 250ms and every failure **degrades to a miss**: a session that looks new costs one
rebuilt prefix, whereas a request blocked on a slow store costs the whole turn. Fixing it properly
means making the trait async, which means restructuring `fingerprint_with` so the lookup can precede
the fingerprint without hashing the preamble twice — real work, not something to bolt on beside a
new backend.

### Other choices worth knowing

- **Expiry is delegated to Redis**, set per-write with `SET ... EX` in one round trip. A separate
  `EXPIRE` would leave a window where a crash between the two calls left a session that never
  expires — a slow leak in a store nobody sweeps. `evict_before` therefore returns 0 and says so,
  rather than pretending to sweep: a cluster has no natural owner for that work, and every instance
  running one would mean N instances scanning the same keyspace.
- **`SCAN`, never `KEYS`.** `KEYS` blocks the Redis server for the whole scan, which on a shared
  instance stalls every other tenant's requests.
- **Values are JSON**, unlike the SQLite store's packed blob. Redis values are opaque bytes either
  way, and JSON can be inspected with `redis-cli` when a cluster is misbehaving — which is exactly
  when the ability to look matters.
