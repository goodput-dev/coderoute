# Architecture

## The shape

```
claude -p ──Anthropic /v1/messages──┐
codex ──────OpenAI /v1/responses────┤   tenant auth ─┐
tokenworm ──OpenAI /v1/chat/compl.──┤                │
                                    ▼                ▼
                        ┌──────────────────────────────────┐
                        │ ingress: authenticate, normalise │ keeps raw bytes + dialect
                        └───────────────┬──────────────────┘
                                        ▼
                        ┌──────────────────────────────────┐
                        │ TurnIR  (+ tenant, session key)  │
                        └───────────────┬──────────────────┘
                    ┌───────────────────┼───────────────────┐
                    ▼                   ▼                   ▼
              fingerprint          capability          cache / loop
              tiers 0–5             filter              (tenant-scoped)
                    └───────────────────┼───────────────────┘
                                        ▼
                        ┌──────────────────────────────────┐
                        │ router: feasible set → scored    │
                        │ pick → switch hysteresis →       │
                        │ escalation                       │
                        └───────────────┬──────────────────┘
                                        ▼
                        ┌──────────────────────────────────┐
                        │ egress: fair-share admission,    │
                        │ pooled key selection, provider   │
                        │ pinning                          │
                        └───────────────┬──────────────────┘
                    ┌───────────────────┴───────────────────┐
                    ▼                                       ▼
            OpenRouter /api/v1                       Ollama Cloud
                    └───────────────────┬───────────────────┘
                                        ▼
                     response → re-render in ingress dialect
                                        ▼
                          trace → store → learn / bill
```

## Why one internal representation

Three ingress dialects and two egress formats is six pairs if translated
directly. Normalising into a single `TurnIR` makes it `3 + 2 = 5` modules, and
more importantly gives one place where the union of what the dialects can express
is defined — so normalising never has to discard structure it does not recognise.

`TurnIR` carries two fields that exist purely to protect the upstream cache:

- `raw` — the original bytes, so an ingress-equals-egress route can forward them
  untouched. This is the only path that keeps a prefix cache *perfectly* intact.
- explicit `CacheControl` breakpoints, carried rather than re-derived, because
  their *placement* is part of the cache key.

## Two fidelity modes

| Mode | When | Cache impact |
|---|---|---|
| **byte-preserving** | ingress dialect == egress dialect and the provider accepts the body | Optimal — the prefix is bit-identical to last turn's |
| **translated** | e.g. Claude Code (Anthropic) → OpenRouter (OpenAI schema) | Structurally lossless, not byte-identical; **must be deterministic** or it silently kills the cache |

Neither mode does semantic compaction — no summarisation, truncation, or history
rewriting. That stays behind an explicit per-tenant opt-in and is off, because it
changes what the model sees and therefore what it produces.

## Crates

| Crate | Responsibility | Milestone |
|---|---|---|
| `coderoute-core` | `TurnIR`, `ModelCard`, `Constraints`, `Decision`, ids, config | **built** |
| `coderoute-tenant` | tenant identity, auth, quota, per-tenant policy | **built (single-tenant)** |
| `coderoute-store` | wire captures, decision traces, session state | **built (capture + traces)** |
| `coderoute-ingress` | axum routers per dialect, SSE synthesis, Responses state | **capture built**; routing M2–M3 |
| `coderoute-catalog` | model discovery, overlay merge, health | M1 |
| `coderoute-egress` | OpenRouter + Ollama Cloud clients, key pools, pinning | M2 |
| `coderoute-fingerprint` | tiers 0–5 | M4 |
| `coderoute-router` | feasibility, scoring, hysteresis, escalation | M4 |
| `coderoute-cache` | exact / structural / semantic tiers, TinyLFU | M4 |
| `coderoute-loop` | trajectory and patch-error-cycle detection | M4 |
| `coderoute-learn` | online bandit + offline GBDT | M5 |
| `coderoute-cli` | `serve`, `capture`, `models`, `explain`, `traces` | **capture/traces/config built** |

## The two-stage router

Feasibility and scoring are kept strictly apart:

1. **Feasibility** — hard constraints. Context window, declared capabilities, data
   policy, tenant allowlist, health floor. Failing one means the model *cannot*
   serve this request.
2. **Scoring** — expected cost to a *successful* outcome among the feasible,
   including the cache term that makes switch hysteresis fall out of the
   arithmetic rather than being bolted on.

The separation is what lets a rejection be explained precisely
(`RejectReason::explain()` states the numbers that caused it) instead of
disappearing into an opaque score. It also matters for a subtler reason: a model
with a poor *measured* record still **declares** its capabilities and stays
feasible. Its record makes it expensive, not invisible. Conflating the two would
silently remove models from consideration in a way no trace would show.

## The Decision record

`Decision` is the product, not a debug aid. It is simultaneously:

- the explanation surfaced by `coderoute explain`,
- the training row for the learned router (`features, prediction, outcome`),
- and — under pooled upstream credentials, where the provider invoice is a single
  number — **the only per-tenant cost record that exists.**

That third role is why traces are written synchronously, before the upstream call,
and never sampled. Sampling them means being unable to bill or to attribute a
regression.

## Deployment

One binary, two configurations:

- **`single_node`** — in-process session state, SQLite traces. What the eval rig
  runs against, and what proves the router beats a fixed model.
- **`clustered`** — shared session state and durable traces, so prefix-chain
  session identity survives across instances without the load balancer having to
  inspect request bodies (M7).

The seams for the second are cut now — `tenant_id` in every key, session state
behind a trait — so M6–M7 add backends rather than rewrite key construction. That
ordering is deliberate: building tenancy and clustering before the router is shown
to work would be building on sand.
