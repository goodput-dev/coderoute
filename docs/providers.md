# Upstreams

Two upstreams, each with a quirk that shapes the client rather than being a
footnote.

## Ollama Cloud — two hosts, two wire shapes

The same credential behaves differently depending on the host:

| Host | Endpoint | Works with an Ollama Cloud key? |
|---|---|---|
| `ollama.com` | `/v1/chat/completions` (OpenAI-compatible) | yes |
| `api.ollama.com` | `/api/chat` (Ollama native) | yes |
| `api.ollama.com` | `/v1/chat/completions` | **no** — rejected |

So both paths are needed, and which one to use is not a preference. This is
documented from the inside in `../../tokenworm/src/providers/mod.zig`, where the
provider registry carries the same note — tokenworm's `ollama_native` provider
targets `ollama.com/v1` while `ollama_native_api` targets `api.ollama.com/api/chat`
for exactly this reason.

Config reflects it:

```toml
[upstreams.ollama_cloud]
base_url = "https://ollama.com/v1"
native_fallback_url = "https://api.ollama.com"   # for /api/chat
api_key_env = "OLLAMA_API_KEY"
```

The native API also differs in response shape: tool-call `arguments` arrive as a
JSON **object**, not a stringified string as in OpenAI. Re-serialisation is
required, and it must be deterministic or it breaks prefix stability.

### Throttling is normal, not a fault

Ollama Cloud intermittently returns:

```json
{"error":"too many concurrent requests"}
```

This is unrelated to the request's content and surfaces identically with or
without coderoute in the path — it was observed during M0 verification against a
bare relay. tokenworm's runner already handles it
(`evals/harness/runner.py:35-46`): it detects the signature and retries on a fresh
workspace with env-tunable backoff (`EVAL_MAX_ATTEMPTS`, `EVAL_RETRY_BACKOFF_S`,
`EVAL_PACING_S`).

coderoute must not treat it as a model-health signal — a throttle is a pool
condition, not evidence that a model is unreliable. `Reliability` keeps
`throttle_rate` and `error_rate` as separate fields for this reason.

## OpenRouter — one model, many providers, many caches

OpenRouter fans a single model out across several serving providers. Each keeps
its **own** prompt cache, so unpinned traffic bounces between them and thrashes
the cache — the cost of which is quantified in
[cache-economics.md](cache-economics.md).

Consequences:

- `ModelCard::pinned_provider` exists, and provider pinning is a routing output,
  not a config nicety.
- `GET /api/v1/models/:author/:slug/endpoints` is a distinct catalog source (merge
  step 2) precisely because per-provider variance drives the pin.
- Data policy is expressible per request through OpenRouter's provider
  preferences, which is what lets a single pooled credential serve both
  ZDR-requiring and ordinary tenants.

**Exact field names for provider preferences and data-collection control are
verified against the live API in M1, not asserted here.** Verifying them needs an
`OPENROUTER_API_KEY`.

## Pooled credentials

Tenants share upstream credentials by default. Three consequences follow, and all
three are consequences of the *upstream* cache living with the credential rather
than with us:

1. **Shared cache namespace.** Tenants in one pool share an upstream prefix-cache
   namespace. A cache read is timing-observable, so this is a low-bandwidth
   cross-tenant signal on prefix content. Pools are therefore segmented by trust
   domain, and `Tenant::dedicated_key` is the escape hatch for tenants that cannot
   share one.
2. **Shared rate limits.** One tenant's burst consumes the pool's RPM/TPM.
   Fair-share admission runs *before* egress, so this is bounded rather than
   first-come-first-served.
3. **One invoice.** The provider bill is a single number, so
   `TraceStore` rows are the only per-tenant cost attribution that exists. That is
   why `store.retain_all_decisions` defaults to true and traces are never sampled,
   and why `unreconciled_count()` — requests whose observed cost never arrived — is
   a billing-integrity alarm rather than a curiosity.

## Adding an upstream

1. Add an `[upstreams.<name>]` block. **Only the env var name** goes in config,
   never the key itself.
2. Add a `[family.<name>]` overlay in `models.overlay.toml`. Omitting it means the
   pessimistic `[defaults]` apply: no prompt cache, `data_policy = "unknown"`.
   That is intentional — an unmapped model is never credited with savings or
   guarantees it cannot deliver, and `unknown` never satisfies a ZDR requirement.
3. Implement the client in `coderoute-egress`, including whatever the vendor's
   equivalent of the Ollama two-host quirk turns out to be.
