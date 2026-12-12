# Multi-tenancy

**Milestone M6**, with the seams cut in M0 so it is additive rather than surgical.

## Why the seams come first

`tenant_id` appears in every cache, session and trace key from the first commit,
and `SessionKey` takes it as a constructor argument rather than accepting an
unscoped key. Retrofitting a tenant into key construction later means editing every
key site — and a single missed site is an isolation bug that no test is looking for.
The cost of doing it now is a few type parameters. The cost of doing it later is a
security review.

## Tenant policy

```rust
pub struct Tenant {
    id, profile,
    zdr_required,          // only Deny-policy providers may serve this tenant
    model_allowlist,       // empty means unrestricted, not unroutable
    latency_budget_ms,
    key_pool,              // trust domain for pooled credentials
    dedicated_key,         // escape hatch out of a shared pool
}
```

An empty allowlist means **unrestricted**. The opposite reading would make every
default-configured tenant unroutable, and the failure would look like a routing bug
rather than a config one.

## Pooled credentials: the trust boundary

Tenants share upstream credentials by default. The consequence that matters is not
obvious:

> The *upstream* prompt cache lives with the credential, not with coderoute.

So tenants in one pool share an upstream cache namespace. A cache read is
timing-observable, which makes this a low-bandwidth cross-tenant signal on prefix
content — and prefix content is the customer's prompt and repository. Salting
coderoute's own cache keys does not help, because the exposure is on the provider's
side.

Three mitigations, in order of preference:

1. **Trust-domain pools.** `Tenant::key_pool` segments credentials so a namespace
   is shared only among tenants that already trust each other.
2. **`dedicated_key`.** A per-tenant credential. Loses aggregate cache efficiency,
   gains complete namespace isolation.
3. **Documentation.** For tenants where the residual signal is acceptable, it is
   stated rather than hidden.

## Fair-share admission

Pooled credentials mean shared upstream RPM/TPM. Admission control runs **before**
egress: per-tenant token buckets plus fair queueing against
`UpstreamConfig::rpm_limit`. Without it, one tenant's burst starves everyone else
on a first-come-first-served basis, which is the classic noisy-neighbour failure.

## Billing integrity

One pooled credential means one provider invoice. So:

- `store.retain_all_decisions = true` and traces are **never sampled** — they are
  the only per-tenant attribution that exists.
- `TraceStore::tenant_cost_usd()` sums **observed** cost only. Predictions are never
  summed into an invoice.
- `TraceStore::unreconciled_count()` counts requests whose observed cost never
  arrived. That is unattributable spend, so the count is a billing-integrity alarm
  with a drift metric, not a curiosity.

Tests assert the obvious-but-critical property directly: one tenant is never billed
for another's spend, and spend outside a billing window is excluded.

## ZDR under a shared credential

A pooled key cannot carry per-tenant account-level data policy. It works anyway
because OpenRouter's data-collection control is expressible **per request**, so one
credential can serve both ZDR-requiring and ordinary tenants — the enforcement
happens at route selection (`RejectReason::DataPolicy`) rather than at credential
selection. `DataPolicy::Unknown` fails closed.
