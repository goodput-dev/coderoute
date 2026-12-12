# Security model

## Trust boundaries

| Zone | Contents |
|---|---|
| trusted | coderoute process: tenant registry, credential pools, trace store |
| semi-trusted | harnesses. Authenticated, but their *content* is model output and user data |
| untrusted | request bodies. Prompts, repository contents, tool results |
| external | upstream providers |

## Credentials

**Config files never contain keys** — only the name of the environment variable
holding one. `Config::validate()` rejects an upstream with an empty `api_key_env`,
with the reason spelled out. Config files get pasted into issues; credentials
should not travel with them.

**Captures never contain keys.** Redaction happens at the point of capture, in
`redact_headers()`, not as a step before sharing. A redaction step you have to
remember is one you will forget, and captures are *intended* to be shared as
fixtures. A test asserts no captured header value contains the secret substring.

**Comparison is constant-time**, including in the single-tenant build. A timing
oracle on the eval rig's token is still a timing oracle, and this code path
graduates to production unchanged.

## The capture-mode exception, stated plainly

In capture mode coderoute forwards **the client's own credential** to the vendor
verbatim. That is deliberate and is what makes the mode work without any coderoute
credential — but it means the process is briefly in the path of a real Anthropic or
OpenAI token. Consequences:

- capture mode binds to `127.0.0.1` by default;
- credentials are redacted from records but **are** in process memory in transit;
- do not run capture mode on a shared host, and do not point it at an origin you
  do not control.

## Tenant isolation

Enforced by the type system rather than by review. `SessionKey` requires a
`TenantId` to construct; cache keys are `(tenant_id, …)`. There is no unscoped key
to accidentally use.

The pooled-credential caveat is the real residual risk and is documented in
[multi-tenancy.md](multi-tenancy.md): the upstream prefix cache lives with the
credential, so a shared pool shares a timing-observable namespace. Mitigated by
trust-domain pools and `dedicated_key`, not eliminated.

## Fail-closed defaults

| Unknown | Treated as |
|---|---|
| `DataPolicy::Unknown` | does **not** satisfy ZDR |
| unmapped model's cache params | `supported: false`, `min_prefix_tokens: u32::MAX` |
| unknown config key | rejected, not ignored |
| unmodelled request field | refused or carried through and logged, never silently dropped |

The config case is worth calling out: a silently-ignored typo in `cache.serve` is
how an unsafe cache ends up enabled in production. `deny_unknown_fields` makes it a
startup error.

## What coderoute deliberately does not do

- **No semantic modification** of requests — no summarisation, truncation, or
  history rewriting. Behind an explicit per-tenant opt-in, off by default. Silently
  changing what a model sees changes what it produces.
- **No behavioural branching on the harness.** `harness_from_user_agent()` names
  fixture files and nothing else. Branching on it would make coderoute stop being a
  transparent proxy.
- **No sampling of traces.** They are the billing record.

## The cross-tenant prefix-cache oracle

The most consequential finding of the pooled-key design, and it follows from the same fact
that makes prompt caching valuable in the first place.

Upstream prompt caches are keyed on `(credential, prefix bytes)`. With **pooled** credentials
tenants in one pool therefore share an upstream cache namespace — that cache lives with the
credential, not with us, so nothing on our side can partition it. The result is a confirmation
oracle:

1. Tenant A sends prefix `P`. The upstream caches it under the pooled key.
2. Tenant B sends the same `P`.
3. The upstream reports `cache_read_input_tokens > 0`, forwarded in `usage`.
4. B now knows `P` was recently sent by someone else on that key.

B cannot *read* A's data. B can **confirm a guess** about it. Guessing a 40KB system prompt
byte-for-byte is infeasible; confirming that a particular short file, customer name, or tool
schema is in play is not — and confirmation is frequently the step an attacker actually needs.

What makes this worse than an ordinary timing side channel: **the upstream states the answer
numerically**, in a field forwarded straight to the client. No statistics, no repeated trials,
no noise to average out. One request, one exact answer.

### The mitigation, and the trade it forces

Report a cache read only when the tenant demonstrably warmed that prefix itself. Session state
is keyed `(tenant, preamble, anchor)`, so "has this tenant sent this prefix" is a lookup already
performed on every request — a recognised continuation means yes.

**Suppressing the number is not sufficient on its own.** If the cost saving is passed through,
the saving *is* the oracle: a cheaper-than-expected turn on a prefix you never warmed says
exactly as much as the field did. Closing the oracle therefore also means billing that turn as
a cache write.

Which leaves a genuine trade that cannot be engineered away:

| configuration | oracle closed | pooled savings passed on |
|---|---|---|
| pooled + suppress + bill as write | **yes** | no |
| pooled + report honestly | no | **yes** |
| `dedicated_key` | **yes** | **yes** |

`dedicated_key` is the only option that gets both, which is why it exists as an escape hatch
rather than a nicety. Within a pool, `disclosure::disclose_cache_read` chooses the first row:
tenants sharing a pool are in one trust domain by configuration, but a trust domain is a
statement about intent, not a licence to probe.

Implemented in `coderoute_tenant::disclosure` and applied on the response path by
`close_cache_oracle`, which rewrites the wire body. The trace keeps the true figure — it is the
billing record — while the client sees zero. Suppressing one without the other would either
leave the oracle open or corrupt the accounting.

**Not exercised against a live upstream**, and worth stating plainly: Ollama Cloud reports no
cache fields at all, and OpenRouter needs `OPENROUTER_API_KEY`. The mitigation is covered by
unit tests over both dialects' spellings (`cache_read_input_tokens` and
`prompt_tokens_details.cached_tokens`), because a path no current upstream can trigger still
ships and still has to be right.

## API keys

Format `cr_<public_id>_<secret>`. The public id is stored in the clear and indexed; the secret
exists only as a BLAKE3 hash.

That split is what makes verification both safe and O(1). Without a prefix there are only bad
options: store keys reversibly, so a database read is a full compromise; or hash-compare the
presented key against every record, which is O(tenants) on the hot path and leaks the tenant
count through timing.

- **The secret is returned exactly once.** "Show me my key again" is not a feature that can be
  offered safely.
- **Every authentication failure returns one identical error.** Distinguishing "unknown key"
  from "wrong secret" would let an attacker enumerate valid public ids, which is the first step
  of a targeted attack. Asserted by a test that collects the messages from seven distinct
  failure modes into a set and requires it to have one element.
- **Comparison is constant-time** via fixed-width XOR accumulation, with no early exit.
- **Revocation is by removal, not a flag.** A flag can be flipped back by a bug or resurrected
  by a stale replica; an absent row cannot authenticate.
- **A key whose tenant no longer exists stops working.** Failing closed — the permissive
  reading, falling back to a default tenant, would silently grant access.
- **The `cr_` prefix is deliberate**, so a leaked credential is findable by a secret scanner in
  a log or a commit. An unprefixed random string sits in a repository unnoticed.

## Fair-share admission

Tenants sharing a pooled credential share its rate limit, so one tenant's burst must not starve
the rest — and a plain global limiter does exactly that, admitting whoever arrives first until
the pool is empty.

Two gates, both needed. A **per-tenant bucket** caps any one tenant's rate; a **pool
reservation** guarantees every *active* tenant a share even while another saturates the pool.
The second is what actually prevents starvation: a per-tenant bucket alone still lets a tenant
with a generous quota drain a small pool.

Two details that only show up under load:

- The reservation binds **only while the pool is contended**. With capacity to spare there is
  nobody to starve, and refusing then would waste the pool to enforce a fairness nobody needs.
- A pool-level rejection **refunds the tenant's token**. Otherwise a tenant is penalised twice
  for one pool-wide problem: refused now, and refused again on the retry because the refusal
  drained their bucket.

`TenantQuota` and `PoolContention` are separate rejection reasons because they call for
different responses — one says raise this tenant's quota, the other says the pool needs more
capacity or another key.

## Key rotation

```
coderoute keys issue acme --label prod
coderoute keys rotate <public_id> --grace-days 7
coderoute keys revoke <public_id>      # for a compromised key
coderoute keys list
coderoute keys audit
```

### Rotation and revocation are different operations

**Rotation** issues a replacement and puts the old key on a grace period. Both work until it
expires. That overlap is the whole point: without it every rotation is an outage, so rotation gets
deferred, so keys live for years. **A rotation mechanism nobody uses is worse than none, because it
looks like the problem is solved.**

**Revocation** is immediate removal, for a leaked credential. Grace on a compromised key extends
the breach, so the two are not the same call and `revoke` overrides any grace still running.

Other properties:

- **A new key has no expiry.** A credential that silently stops working on a date nobody remembers
  is an outage waiting for a quiet weekend. Expiry is set deliberately, by rotation.
- **Expiry is indistinguishable from any other auth failure.** An attacker holding a
  leaked-but-expired key must not learn it was once valid, or that it belongs to a real tenant
  worth attacking.
- **Expiry survives a save/load**, or a restart mid-grace would resurrect a retired key.
- **Rotating an unknown id is an error**, because a typo would otherwise silently issue a *second*
  live credential while the operator believed they had replaced one.

### A bug worth recording

`keys issue` originally added the key and **not** the tenant. Authentication resolves a key to a
tenant record and fails closed when there is none — correct behaviour — so every credential the CLI
issued returned 401, with nothing in either log to explain it.

Every unit test registered the tenant by hand, which is exactly why none of them caught it. It was
found by running issue → rotate → authenticate against a live server and reading
`keys=2 tenants=0` in the startup log. `keys issue` now creates the tenant when absent, audits it
as `tenant.created`, and **says so on stdout** — because a typo in the tenant name silently makes a
new tenant with the *default* policy, which does not require ZDR.

## Audit log

Append-only JSON lines. Records what changes who can do what — keys issued, rotated, revoked,
tenants created — not request traffic, which is the decision trace.

Each entry hashes its own fields **and its predecessor's hash**, so altering or removing any
historical entry breaks every hash after it. `coderoute keys audit` reports the first break.

### What that buys, stated exactly

"Tamper-proof audit log" is a claim this is not:

| tampering | detected? |
|---|---|
| editing an entry | **yes** — its own hash stops matching its contents |
| deleting a middle entry | **yes** — the survivor's `seq` no longer matches its position |
| corrupting a line into unparseability | **yes** — a malformed line is an error, never a skip |
| **truncating the tail** | **no** — a shorter chain is internally consistent |

Verified against a real log: editing entry 3 → `BROKEN at entry 3`; deleting entry 2 →
`BROKEN at entry 2`; truncating → `intact across 2 entries`, **with a different tip**.

That last row is the honest limit. The service can write the log, so it can rewrite an entry and
recompute every subsequent hash, leaving a valid chain. Chaining defeats *casual* tampering and
nothing more.

**Only external anchoring makes it evidence.** `coderoute keys audit` prints the tip; copy it
somewhere the service cannot reach — another system's log, an operator's inbox, a git commit. Then
a rewritten or truncated history contradicts an anchor it cannot alter. Anchoring is an operational
practice this code cannot enforce, and the CLI says so every time it prints the tip.

Claiming more would be worse than claiming nothing, because an audit log believed to be
tamper-proof is one nobody bothers to anchor.

## Per-tenant policy, and why it reloads

```
coderoute tenant list
coderoute tenant set acme --zdr
coderoute tenant set acme --allow-model ollama_cloud:glm-5.2 --pool enterprise
coderoute tenant set acme --dedicated-key --quota-rate 50 --quota-burst 150
```

### Loading the registry once at startup was a compliance failure that read as success

Before this, a running instance held whatever policy it loaded at boot. An operator could set
`zdr_required = true`, see the CLI confirm it, and the service would keep routing that tenant's
traffic to providers that retain data — for hours, or until somebody happened to redeploy.

**A control that appears to be applied and is not is worse than an absent one, because nobody goes
looking for it.**

`ReloadingRegistry` checks the file's mtime at most once every 5 seconds and reloads only on
change. So the cost is one `stat` per interval rather than a file read per request, and the
staleness window is bounded and stated rather than unbounded and implicit. Revocations take effect
in the same window.

Verified against a running instance: a request routed normally, then `tenant set acme --zdr` with
no restart, and the next request was refused —

```
422  no model satisfies this request (18 considered):
     ollama_cloud:deepseek-v4-flash: data policy is Unknown, tenant requires zero retention
```

— alongside `reloaded key registry after an on-disk change` in the log.

### Failure modes chosen deliberately

- **A corrupt registry keeps the previously loaded copy.** Dropping to an empty registry would
  reject every credential in the system, which is far worse than briefly serving a stale policy and
  would look to every client like their key had been revoked.
- **A failed load does not advance the mtime marker**, so a file that was briefly corrupt mid-write
  is retried rather than accepted as the new state of the world.
- **`tenant set` refuses an unknown tenant.** A typo would otherwise create a *new* tenant with
  default policy while the operator believed they had tightened an existing one — and for `--zdr`
  that is precisely the compliance failure this section is about.

### Tightening ZDR costs money, and the CLI says so

A ZDR requirement can make a live session's warm model infeasible. The next turn moves to a
compliant model and rebuilds its prefix cache, costing up to 4.0× on that turn per
[cache-economics.md](cache-economics.md). That is correct — policy beats cache economics — but the
cost is invisible otherwise, and somebody will eventually ask why a tenant's bill jumped on the day
their policy changed. `coderoute tenant set --zdr` prints the warning.

### What ZDR enforcement currently means in practice

**No provider in the catalogue has a verified zero-retention posture.** Every `data_policy` is
`Unknown`, which does not satisfy a ZDR requirement — fail-closed by design since M1. So enabling
`--zdr` today refuses *every* model, as the 422 above shows.

That is the correct behaviour and not a useful one. Making ZDR serviceable needs the posture
established per provider in `models.overlay.toml`, which is a factual question about each vendor's
terms rather than a code change.
