# Roadmap

Milestones M0–M5 build and prove the router on a single node; M6–M7 turn it into
the hosted multi-tenant service. That ordering is deliberate: building tenancy and
clustering before the router is shown to beat a fixed model would be building on
sand.

The tenant and session **seams** are cut in M0 — `tenant_id` in every cache,
session and trace key; session state behind a trait — so M6–M7 add backends rather
than rewrite key construction, which is the highest-risk place to retrofit.

---

## M0 — scaffold, capture, bootstrap corpus — **done except the corpus**

Workspace, config, docs, tenant/session seams, and
`coderoute capture`: a transparent recording proxy that forwards each harness's
traffic — credential included — to the vendor it already talks to, recording every
exchange as a test fixture.

Capture comes before any translator on purpose. Translators built against a
reading of three specifications are translators built against a guess; these
recordings are the ground truth they get developed and tested against.

**Done**
- Cargo workspace, 12 crates, clean build
- `coderoute-core`: `TurnIR`, `ModelCard`, `Constraints`, `Decision`, ids, config
- `coderoute-tenant`: tenant policy, constant-time auth, bearer extraction
- `coderoute-store`: capture recorder, SSE event parsing, trace store with billing
  and cache-rate queries
- `coderoute-ingress`: capture proxy across all three dialects
- 75 unit tests passing
- Verified against Ollama Cloud: GET forwarding, non-streaming POST, streaming POST
  (80 SSE events relayed, `[DONE]` preserved), credentials redacted from records

- `bench/`: adapters subclassing tokenworm's with env injection only, matrix runner
  with a cost-per-*accepted*-patch table, and a shape-summary extractor that asserts
  no prompt content leaks into a committable fixture
- Pipeline smoke-tested end to end: workspace → adapter → throttle detected →
  retried → verifier → report
- **Anthropic Messages fixture harvested** from a real `claude -p` run, which
  produced the measured evidence in [cache-economics.md](cache-economics.md):
  103,872-byte request, 29 tools, 37,805 cached prefix tokens at 1-hour TTL, $0.38
  for a one-word reply. The multipliers reproduce the reported invoice to five
  significant figures — and show the pre-measurement estimate *understated* the
  switch penalty (4.0× and ~3.75 turns, not 2.5× and ~1.9).

**Remaining**
- `openai_chat` fixture from tokenworm — needs a window where Ollama Cloud is not
  throttling
- `openai_responses` fixture from Codex — **blocked**, see below
- Bootstrap corpus: 8 tasks × candidate models × 3 trials, same throttling
  dependency

**Blocked:** Codex in the development environment used ChatGPT OAuth with no `OPENAI_API_KEY`, and
pointed at a custom provider it issues no HTTP request at all. So the Responses
surface cannot be captured or exercised here without an API-key credential — which
makes `wire_api = "chat"` the practical default for the Codex path rather than a
fallback. Details in [harnesses.md](harnesses.md).

**Done when** fixtures exist for all three dialects and `bench/corpus/` holds
labelled runs.

---

## M1 — model awareness — **Ollama Cloud live; OpenRouter unverified**

**Done**
- three-layer overlay (`defaults` ← `family` ← exact id), `deny_unknown_fields`
- Ollama Cloud `/v1/models` plus an `/api/show` enrichment pass; OpenRouter
  `/models` written and unit-tested against recorded shapes
- merge (upstream ← overlay ← measured), snapshot cache, drift diff
- `coderoute models --diff / --offline / --upstream / --json`

**Verified live** — 18 Ollama Cloud models; enrichment took the context-window gap
from 18 unknown to 0 (131k–1M, tool support on all 18); `--diff` caught a simulated
context shrink, price change, and pricing-known transition; `--offline` labels cached
output as cached rather than fetched.

**The finding this produced:** Ollama Cloud publishes no per-token pricing anywhere,
because it bills by subscription. `E[cost | m]` therefore cannot compare an Ollama
route against an OpenRouter one. Handled with `Pricing::known`, and the resulting
routing shape is written up in [routing.md](routing.md).

**Blocked:** `OPENROUTER_API_KEY` is not set, so the metered half has never run live —
provider-pinning and data-collection field names remain unverified and are deliberately
not asserted in the docs.

---

## M2 — egress + OpenAI ingress — **routing path verified**

`coderoute serve` routes `/v1/chat/completions` today.

**Done**
- `coderoute-egress`: `Target` resolution per upstream, both Ollama Cloud surfaces
  (`ollama.com/v1` plus the `api.ollama.com/api/chat` fallback), throttle-vs-error
  separation, and **byte-preserving `rewrite_model`** — a surgical string edit rather
  than a deserialise/reserialise round trip, verified to leave a 100KB body identical
  apart from the model value
- `coderoute-router`: two-stage feasibility + preference, implementing the
  lexicographic **subscription-first** ordering the M1 finding called for
- routed ingress: authenticate → peek → resolve → select → rewrite → forward → record,
  with streaming relayed chunk by chunk
- `GET /v1/models` advertising `auto`; `/v1/messages` and `/v1/responses` return 501
  naming M3 rather than a plausible-looking error

**Verified live**
- `model: "auto"` → 18 feasible → chose `ollama_cloud:deepseek-v4-flash`,
  `byte_preserving=true`, correct reply
- explicit `ollama_cloud:glm-5.2` honoured; upstream received `glm-5.2`
- streaming: 31 SSE events relayed with `[DONE]` intact
- unknown model → 404 naming the fix; oversized request → 422 listing **every** model
  with its exact numbers
- traces record chosen model, policy, rationale, all 18 candidates, byte-preservation,
  and latency
- **tokenworm through the router**: requests reached coderoute, were routed
  (`requested=auto chosen=ollama_cloud:deepseek-v4-flash byte_preserving=true`), and
  Ollama's throttle was relayed back verbatim. The integration is proven; the task did
  not complete because Ollama Cloud throttled all three attempts.

**Remaining** — task completion through the router, which needs a window where Ollama
Cloud is not throttling. Not a coderoute defect: the same throttle appears with the
proxy out of the path.

---

## M3 — Anthropic + Responses ingress — **Anthropic done; Responses credential-blocked**

**Done — `/v1/messages` and `/v1/messages/count_tokens`**
- `dialects::anthropic`: request/response translation. System-block flattening, tool
  schemas, `tool_use` → `tool_calls`, `tool_result` → `role: "tool"` messages, images
  → data URLs, tool-choice mapping, `finish_reason` → `stop_reason`. Unportable fields
  (`thinking`, `top_k`, `metadata`, `output_config`) are **reported**, not swallowed.
- `dialects::sse`: the event-sequence synthesiser. Emits `message_start`,
  `content_block_start/delta/stop`, `message_delta`, `message_stop`, and `ping` — the
  names taken from the M0 fixture rather than the specification.
- Deterministic by construction: fixed field order, preserved tool order, and a test
  that translates one request 50× asserting byte-identical output.

**Verified live — Claude Code driven by an Ollama Cloud model**

```
requested=claude-opus-5  →  chosen=ollama_cloud:deepseek-v4-flash
feasible=18   stream=true   dropped=3   byte_preserving=false
```

`claude -p` returned `is_error: false`, `stop_reason: end_turn`, `num_turns: 1`, and
parsed the synthesised stream cleanly — including a `thinking` block followed by a
`text` block. The three dropped fields were named in the log:
`thinking config`, `metadata`, `output_config`.

**The unavoidable fidelity gap:** Anthropic reports `input_tokens` in `message_start`
(first event); OpenAI reports `prompt_tokens` last, if at all. Emitting `message_start`
late would stall the stream and defeat streaming entirely. So it carries the router's
estimate, and `Synth::input_token_gap()` records the difference once the real figure
arrives — measurable rather than silently wrong.

**Blocked — `/v1/responses`.** Codex here authenticates via ChatGPT OAuth with no
`OPENAI_API_KEY` and issues no HTTP request at all when pointed at a custom provider,
so the dialect cannot be exercised or even captured. The 501 says so explicitly and
points at `wire_api = "chat"`, which routes over the working chat surface.

---

## M4 — fingerprints, hysteresis, explain — **core done; cache/loop deferred**

The milestone that makes the measured cache economics an actual routing input. Before
it, the session key was a hash of the whole request body — so every turn looked like a
new session, there was never an incumbent, and switch hysteresis could not run at all.

**Done**
- `coderoute-fingerprint`: tiers 0–1. Preamble hash (tools then system, mirroring the
  provider's render order), anchor (first user turn), and a cumulative per-message
  chain. `continues()` recognises a continuation by prefix containment; editing history
  correctly forks the session.
- `coderoute-store::session`: `SessionStore` trait plus an in-process `DashMap` impl
  holding the incumbent, turn count, prefix size, and chain tip. Behind a trait so M7
  adds a shared backend rather than rewriting call sites.
- `coderoute-router::switch_arithmetic` and hysteresis in `select()`. A challenger must
  repay its cache write inside the session's expected remaining life, else the incumbent
  is held with `PolicySource::Sticky`.
- `coderoute explain` — every CLI subcommand is now implemented.

**Verified**
- A unit test reproduces the measured figures exactly: a 37,805-token prefix at 1-hour
  TTL makes a $5→$1/MTok move cost **4.00× more** on the switching turn and take
  **3.75 turns** to repay.
- Live session continuity across three real requests:

  | turn | session key | policy |
  |---|---|---|
  | opening | `local/d3bcd6fa9d74/f40c386d1090` | `Rules` |
  | same convo, appended | `local/d3bcd6fa9d74/f40c386d1090` (identical) | `Sticky` |
  | same preamble, new opening | `local/d3bcd6fa9d74/cabf03d85c25` | `Rules` |

- `coderoute explain` on the real 103,872-byte Claude Code capture: 29 tools, 3 of 4
  breakpoints used, ~23,866-token cacheable prefix, all 18 models feasible, plus the
  stay-or-switch verdict when given `--incumbent`.

**Known gap:** the bytes÷4 prefix estimator reports ~23,866 tokens where the harness
measured 37,805 — a ~37% undercount, which understates the switch penalty. `Synth::
input_token_gap()` already records the discrepancy per request; M5 feeds it back through
`ModelCard::measured.tokenizer_expansion` so the estimate self-corrects.

**Deferred to a later iteration:** TinyLFU response cache and loop detection. Both are
shadow-mode-first features that need trace data to tune, and neither is on the path to
the M5 measurement.

---

## M5 — learned router + measurement — **core loop built; real-fleet win unproven**

Verifier-backed online learning, an opt-in UCB policy, live measurement, and five routing properties. Offline GBDT artifact training/loading remains unimplemented and `policy = "gbdt"` is rejected rather than silently behaving like rules.

### Done: the declared/measured feedback loop

`Measured` had been permanently default since M1 — structurally the same latent
problem hysteresis had before M4: a designed-in feature that no code path could
ever activate. It is now fed from traces and applied per candidate in the
feasibility filter.

Doing this exposed the estimator as wrong in **both** directions, and fixing it
properly meant two layers rather than a fudge factor — see
[model-awareness.md](model-awareness.md#token-estimation-a-structural-estimate-plus-a-measured-residual).
Structural estimation now lands within 0.3% on the 103KB Claude Code capture
(37,707 vs 37,805, from 23,866), and the measured two-term fit reproduces live
Ollama Cloud usage to within one token across a 587× size range.

The finding worth carrying forward: a single `tokenizer_expansion` scalar **cannot**
correct a size-dependent error. The needed correction was 0.37× on a 76-byte
request and 1.46× on a 103KB one, so the fit has an additive term as well, and
`measured_stats` refuses to fit at all unless request sizes span 4×.

### Done: preflight overhead, measured flat

Marginal preflight cost is 38µs → 50µs as context grows 1k → 608k tokens: sublinear in
total context, linear in changed state, as
[benchmarks.md](benchmarks.md#4-preflight-overhead--measured) records. Asserted in CI on
a deterministic work counter; a `preflight_sweep` example prints the timings.

Getting there meant making fingerprinting genuinely incremental — `SessionState` now
carries the cumulative chain and a `Carried` struct of exact tier-0 totals, and the
resumed path adopts the prefix in bulk rather than walking it. Verified live: a five-turn
session logged `reused` climbing 1→3→5→7→9 with `hashed` steady at 2, held one incumbent
throughout, and the policy went `Rules` on turn one then `Sticky` after.

Three defects surfaced on the way, none of which any existing test could have caught:
the request body was being parsed **three times** per request; `has_images` was a
substring search, so a request merely *discussing* `image_url` had every non-vision model
struck from its feasible set; and an approximated byte count made `total_bytes` depend on
which code path computed it.

### Done: the cache-preservation gate

Static half in `crates/coderoute-ingress/tests/cache_preservation.rs` (determinism and,
more importantly, **prefix stability** — which determinism does not imply); runtime half
as `TraceStore::cache_alarm`, surfaced by `coderoute traces`. Detail in
[benchmarks.md](benchmarks.md#5-cache-preservation--gate-built).

The gate earned itself immediately by failing: translation took **3 `cache_control`
breakpoints in and emitted 0**, while reporting four *other* dropped fields and not that
one — the single lossy field that costs money was the one not mentioned. Two further
defects came out of building it: the cache alarm was documented as "the alarm metric" but
nothing fired, and the trace store had **no schema migration at all**, so every column
added this session reached fresh installs only and failed on existing databases with
"no such column".

### Done: the response cache and the unsafe-hit measurement

`coderoute-cache` is built — tenant-scoped keys enforced by the key *type* (it cannot be
constructed without a `TenantId`, so isolation is impossible to violate by omission),
TinyLFU admission so a stream of unique agent prompts cannot flush the cache, TTL expiry
distinguished from misses, and per-tenant eviction for offboarding. Shadow scoring is wired
into the live request path; serving stays off.

It immediately produced a finding that **invalidated the gate's central premise**:
`temperature: 0` does not make a reasoning model reproducible. See
[cache.md](cache.md#measured-temperature-0-does-not-mean-reproducible).

**The honest ceiling:** `NotCacheable::HasTools` refuses essentially all of coderoute's
real traffic, because a tool call's correctness depends on a repository the key does not
cover. That is not a limitation to work around — it is why `cache.serve` defaults off, and
it is pinned by a test so nobody relaxes it without first solving environment keying.

### Done: loop detection, and the fourth property

`coderoute-loop` is built and wired into both request paths, before the upstream call — a
loop caught after the tokens are spent has saved nothing. Three detectors (repeated action,
oscillation, error cycle), shadow-mode by default, every verdict carrying its evidence.
Measured at **100% recall and 0% false positives** over 13 labelled cases; detail in
[loop-detection.md](loop-detection.md).

It found a real bug in its own normalisation: collapsing digit runs made `5 failed` /
`3 failed` / `1 failed` identical, so a run whose failures were falling was flagged as a
loop. The unit tests missed it because they did not normalise; the recall corpus did.

This clears the last M4 deferral. Both deferred features shipped shadow-first, and both
justified that posture by producing a finding that changed their own design before anything
was ever acted on.

### Done: routing regret, and what it says

All five properties are now built. Regret is cross-validated over five striped folds, so every
observation is scored by a rule that never saw it, and it refuses to report a conclusion it cannot
support:

```
$ coderoute regret
  571 judged outcomes, 5-fold cross-validated
  oracle 0.953   routed 0.916   fixed 0.944
  regret 0.036   gain over fixed -0.028
```

**Getting this measurement right took four corrections, and three reported numbers were retracted.** That
history is the useful part:

- A 50/50 time split wasted half the data. Five-fold cross-validation made the effective evaluation set
  the whole dataset.
- The power criterion averaged observations per cell and certified 6.00 when the oracle was one model's
  2-of-3 — and the oracle is a maximum over six arms, so it was the luckiest of six thin samples. The
  criterion is now the **minimum per arm**.
- `routed` and `fixed` were scored on different samples, so the rule picking the baseline model scored
  0.29 against its 0.55. Both are now averaged over the same folds.
- Thin per-class evidence outranked well-evidenced rollups, which cost 0.127 of gain until hierarchical
  shrinkage was added.

**The honest position: per-class routing has neither been shown to beat a fixed model nor shown to lose
to one.** Regret is small — the rule matches hindsight closely — but the classes where routing would have
something to do are the ones still short of evidence.

### Done: learning that runs on ordinary traffic

Every outcome came from a benchmark POSTing to `/v1/outcomes`, and no real harness does that — so the
learning path was complete, correct, tested, and had no source of evidence in production. It now reads
tool results out of the next turn (see [learned-router.md](learned-router.md#implicit-outcomes)), kept in
a channel that never merges with verifier verdicts.

The loop also closes without a restart: learned rates reached the router once at startup and the
catalogue was then frozen for the process lifetime.

### Done: switching model as the context changes

The crux of the product, and it was impossible in every runnable configuration — the switch bar was money
only, and abandoned the comparison entirely when pricing was unknown, which is true of every Ollama Cloud
model. See [routing.md](routing.md#switching-model-as-the-context-changes).

### Remaining

**No longer blocked on upstream capacity.** For most of this project the only reachable fleet was Ollama
Cloud, which refused continuously — 1,056 consecutive requests at one point — so the implicit channel had
exactly zero rows and everything downstream of it was unmeasurable. Adding OpenCode Go as a third upstream
(20 servable models, tool support established by probe rather than by declaration) produced the first
implicit evidence the project has ever collected.

That one upstream was carrying more than its share is now on the record twice over: the Ollama key is
today rejected outright — `401` direct to ollama.com with no coderoute in the path, a dead credential
rather than the throttling logged before — and the same week, the *first* real tool call from a working
upstream crashed the benchmark's implicit judge on a line that had never executed. A single-upstream fleet
does not just measure less; it hides which of its own parts have never run.

Still open, in order:

- Decline accounting is now wired end to end: nullable observations survive both ingress dialects and
  streaming modes, migrate on old databases, travel on measured model cards, and appear per class with
  their sample count in `coderoute regret --agreement`. Re-run the powered comparison to determine
  whether this context recovers verifier ordering; no correction is claimed yet.
- Implicit outcomes remain collected but are shadow-only by default: the powered comparison found a missing-not-at-random bias large enough to rank the fleet backwards.
- `RouterPolicy::Ucb` remains opt-in. Exploration acting on evidence of unknown quality is the failure this ordering is designed to prevent.
- Five of the 25 catalogued OpenCode models cannot be served at all (two deprecated, one model
  unavailable, two endpoint unavailable). The catalogue advertises them; the learning loop discovers them
  as failures instead of being told.

**Done when** a report shows cost per accepted patch for coderoute vs each fixed-model baseline across the
three harnesses.

**Credential-blocked:** the headline cost-per-accepted-patch comparison needs `OPENROUTER_API_KEY`, and
restoring the Ollama arm needs a working `OLLAMA_API_KEY`. Without the former the metered half of the
router has never run live, so the *priced* branch of the switch decision remains exercised only by tests —
every upstream reachable today is a subscription, where the cost of a switch is one uncached prefill and
no money at all.

---

## M6 — multi-tenancy — **done**

Tenant model, API-key issuance and auth, quotas, per-tenant policy and profile, fair-share
admission before egress, trust-domain key pools, `dedicated_key` escape hatch, tenant-scoped
cache proof test.

**Done when** two tenants share a pool with isolated caches, independent budgets, and neither
can starve the other under load — asserted clause by clause in
`crates/coderoute-tenant/tests/two_tenants.rs`, seven tests, because they fail independently
and a single "multi-tenancy works" test would say nothing about which broke.

The finding: pooled credentials create a **cross-tenant prefix-cache oracle**. Upstream caches
are keyed on `(credential, prefix)`, so tenants in one pool share a namespace we cannot
partition — and the upstream reports `cache_read_input_tokens` numerically, answering "did
someone else on this key just send these exact bytes?" in one request with no statistics
needed. Mitigated by suppressing figures the tenant did not earn, which forces a real trade:
closing the oracle also means forgoing pooled cache savings, because the saving is itself the
signal. `dedicated_key` is the only configuration that gets both. Full treatment in
[security.md](security.md#the-cross-tenant-prefix-cache-oracle).

---

## M7 — clustered deployment — **done**

**Done: shared session state**, which is the load-bearing part. Three instances, separate trace
databases, one shared store, a single session round-robined so no turn hits the same instance
twice — and instances 2 and 3 hold the incumbent on their *first ever* request. A `single_node`
control run shows them reporting `Rules` instead, which is what makes it a proof rather than an
observation. Numbers and method in
[operations.md](operations.md#clustered-session-state).

**Also done:** fair-share admission wired in front of both request paths, shadow-first.

**Also done: cluster cost attribution and billing reconciliation.** `coderoute rollup` sums
per-tenant spend across named instances and reports signed drift against the pooled invoice,
refusing to compute drift at all when any instance is unread — see
[operations.md](operations.md#cluster-cost-attribution) for the trap that shapes it.

**Also done: key persistence.** Issued keys and tenants survive a restart, written atomically,
with a malformed registry refusing to start rather than starting with empty auth.

**Also done: a metrics endpoint**, which is what finally makes the six alarms built across
earlier milestones watchable rather than merely logged. Authenticated against Prometheus
convention, because per-tenant labels on an open scrape endpoint publish customer data — see
[operations.md](operations.md#metrics).

**Also done: key rotation and a hash-chained audit log.** `coderoute keys` issues, rotates with
an overlapping grace period, revokes immediately, and audits. Rotation and revocation are
deliberately different operations — see
[security.md](security.md#key-rotation). The audit chain's blind spot (tail truncation) is
documented and tested rather than glossed, because a log believed tamper-proof is one nobody
anchors.

**Also done: per-tenant policy editing, applied without a restart.** `coderoute tenant set`
changes ZDR, allowlists, pools, dedicated keys and quotas, and running instances pick the change up
within 5 seconds. Loading the registry once at boot had made `zdr_required = true` a compliance
failure that read as success — see
[security.md](security.md#per-tenant-policy-and-why-it-reloads).

**Also done: backpressure.** A hard process-wide in-flight ceiling, 503 with `Retry-After` for
saturation, and a bounded streaming tail buffer replacing an unbounded accumulator — see
[operations.md](operations.md#backpressure). Wiring it exposed that admission slots were never
released at all, which would have made the service refuse everything permanently once it reached
the ceiling.

**Also done: cross-host clustering.** `RedisSessions` puts session state in Redis/Valkey, verified
with three instances over one Redis: one session row, and instances 2 and 3 holding the incumbent on
their first request. It also surfaced a real limit of the M0 trait design — see
[operations.md](operations.md#cross-host-clustering).

**Outstanding:** SQLite WAL shares across processes on one host, not across hosts;
  a network backend is a new impl behind `SessionStore`.
- **ZDR is enforceable but not serviceable:** no provider has a verified zero-retention posture, so
  every `data_policy` is `Unknown` and enabling `--zdr` refuses every model. Fixing that means
  establishing each vendor's terms in `models.overlay.toml` — a factual question, not a code
  change.

**Done when** three instances behind a load balancer serve one Claude Code session with a cache
hit rate matching single-node. The session-identity half is verified; the cache-hit-rate half
needs an upstream that reports cache reads, so it is `OPENROUTER_API_KEY`-blocked.

---

## What the CLI does today

```
coderoute capture    # M0 — transparent recording proxy      [built]
coderoute traces     # local trace store report               [built]
coderoute config     # effective config after validation      [built]
coderoute models     # M1 — refuses with its milestone
coderoute serve      # M2 — refuses with its milestone
coderoute explain    # M4 — refuses with its milestone
```

Unimplemented subcommands fail with the milestone that will deliver them and what
that milestone needs. They do not print plausible-looking empty output — an empty
model table is indistinguishable from a working one that found nothing.
