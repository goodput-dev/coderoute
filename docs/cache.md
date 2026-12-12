# Response cache

**Milestone M4.** Distinct from *upstream prompt* caching — see
[cache-economics.md](cache-economics.md) for that, which is where most of the
economic value is.

## Off by default, shadowed first

```toml
[cache]
serve   = false   # an unsafe hit returns a WRONG ANSWER
shadow  = true    # evaluate hits, record what would have been served
semantic = false  # the riskiest tier, separately gated
```

The asymmetry is the whole argument. A cache miss costs money. A cache *hit that
should have been a miss* returns incorrect output to a coding agent, which then
commits it. No cost saving justifies that until the trace data shows the hit
criteria are sound — and shadow mode measures the unsafe-hit rate at zero risk,
which is why it is the default rather than a debugging aid.

`config.validate()` rejects `serve = true` together with `shadow = true`: shadow
mode scores hits *instead of* serving them, so the combination is meaningless and
almost certainly a misunderstanding.

## Tenant scoping is structural

Cache keys are `(tenant_id, model, prefix_hash, …)`. A cross-tenant hit is a data
leak, not a wrong answer, so the tenant is part of the key type rather than a
filter applied afterwards — the compiler prevents constructing an unscoped key.

M6 ships the direct proof: fuzz two tenants with identical requests, assert zero
cross-hits.

## Candidate tiers

| Tier | Basis | Safety |
|---|---|---|
| exact | blake3 over the canonicalised request | safe |
| structural | AST / canonical-JSON equivalence after normalising UUIDs, timestamps, temp paths | safe with care |
| semantic | embedding similarity above `semantic_threshold` | **candidate generation only** |

The critical rule: **embeddings never decide a hit.** They propose a candidate
which must then pass a strict check. Similarity above a threshold means "these
might be the same request", not "the answer transfers" — and for a coding agent the
gap between those two is a wrong patch.

## Admission

TinyLFU. An agent session generates many unique requests; admitting everything
evicts the entries that would actually have been reused. Frequency-aware admission
keeps the reusable working set instead of churning it.

## Measured: `temperature: 0` does not mean reproducible

The cacheability gate was built on the obvious premise — deterministic sampling means an
identical request yields an identical response, so it is safe to store. Shadow mode
measured that premise against live traffic and it is **false**.

Two byte-identical requests to `ollama_cloud:deepseek-v4-flash`, `temperature: 0`, no
tools, non-streaming. Same `content`. Different `reasoning`:

```
A: We are asked to reply with exactly "
B: We need to respond with exactly "ok
```

The provider samples chain-of-thought independently of the temperature setting. Storing
such a response and replaying it would serve reasoning the model never produced for that
request — fabricated, not merely stale. So `NotCacheable::SampledReasoning` refuses any
response carrying a `reasoning` / `thinking` field, checked on the **response** because a
model may reason on one turn and not the next.

This is what shadow mode is for. The premise was wrong, the measurement caught it, and
`cache.serve` was never on.

### A false alarm on the way there, worth recording

The first shadow run reported a **100% unsafe-hit rate** — and that number was worthless.
The comparison was over whole response bodies, and `id` and `created` differ on every
response by design, so a byte comparison reports 100% unsafe *by construction*, on any
provider, however deterministic the model. A metric that cannot vary is not a measurement.

Acting on that 100% would have meant permanently disabling a feature for a reason that was
an artefact of its own instrumentation. `compare::equivalent` now compares what a client's
correctness depends on, with `VOLATILE_FIELDS` excluded — and `compare::restamp` is the
other half of that decision: a cache that ignores those fields when matching **must**
rewrite them when serving, or a hit replays a stale `id` and breaks any client correlating
by it. `cache.serve` must not be enabled until `restamp` is on the serve path.

The real difference only became visible once the artificial one was removed.

