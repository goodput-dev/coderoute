# Session identity

Routing is a session-level decision (see
[cache-economics.md](cache-economics.md)), which requires knowing which session a
request belongs to. **No harness sends a session identifier.** So coderoute derives
one.

## The mechanism

A conversation grows strictly by appending. That gives a usable identity: hash the
invariant head of the prompt, then chain each message onto the accumulator.

```rust
SessionKey {
    tenant:   TenantId,     // isolation, always part of the key
    preamble: PrefixHash,   // hash(tools, then system) — the invariant head
    anchor:   PrefixHash,   // hash(first user turn)
}
```

And per request:

```rust
TurnIR::prefix_chain() -> Vec<PrefixHash>   // chain[i] identifies the conversation through message i
```

Two consecutive turns of one session share a **prefix** of that vector. Two
unrelated conversations that happen to share a system prompt and tool set diverge
at the anchor.

The preamble hash mirrors the provider's own render order — `tools` → `system` →
`messages` — so it changes exactly when the upstream cached prefix would be
invalidated. That is the property that makes it useful for hysteresis and not just
for grouping: the same hash answers "is this the same session?" and "is the cache
still warm?".

## Why the fingerprint does double duty

The prefix-chain hashes were already needed for fingerprinting — tier 1 exact
identity. Reusing them for session identity means no extra work per request and no
second mechanism that can disagree with the first.

Chaining is deliberately **not** the same as hashing the concatenation:

```rust
PrefixHash::of(b"a").chain(b"b") != PrefixHash::of(b"ab")
```

A test asserts this. Without it, two different turn splits of the same byte
sequence would collide, and a session boundary would land in the wrong place.

## Anchoring on the first user turn, not the last

```rust
fn anchor_hash(&self) -> PrefixHash   // first Role::User message
```

Using the *last* turn would give every turn of one conversation a different
anchor, which defeats the purpose. Using the first means all turns of a
conversation anchor identically — verified by a test that gives two turns the same
opening and different continuations and asserts equal anchors.

A request with no user turn cannot be placed in a conversation, so it gets a
distinct anchor derived from its request id rather than colliding every such
request into one pseudo-session.

## The stateful exception: Codex Responses

`POST /v1/responses` carries `store: true` and `previous_response_id`. That is an
explicit session chain — better than a derived one — but **no upstream implements
it**. OpenRouter has no concept of `previous_response_id`.

So for that dialect coderoute holds the conversation state itself: map
`previous_response_id` to the stored turns, reconstruct the full context, and
render it into whatever the chosen upstream accepts. `Dialect::is_stateful()`
marks it, and it is the only dialect for which that returns true.

This is a genuine cost of choosing the Responses surface, not a formality — it
means coderoute is a stateful service on that path whether or not it wants to be.

## Tenant scoping is part of the key type

```rust
SessionKey::new(TenantId::new("t1"), preamble, anchor)
 != SessionKey::new(TenantId::new("t2"), preamble, anchor)
```

Two tenants sending byte-identical prompts get different session keys, and a test
asserts it. The tenant is a field of the key **type**, not a filter applied
afterwards — so the compiler prevents constructing an unscoped key, rather than a
code review catching it.

## Affinity across instances

In `single_node` mode session state is in-process and affinity is free.

In `clustered` mode it is not, and the derived key creates a specific problem: the
key comes from the request *body*, which a load balancer cannot cheaply inspect.
Three options, and only one works:

| Option | Verdict |
|---|---|
| Consistent-hash on a derived key at the LB | Needs body inspection at L7 — impractical |
| Have the client echo a session cookie/header | Harnesses will not cooperate; only tokenworm is configurable |
| **Shared session state** | Works. Any instance can resolve any session. |

Hence M7's `clustered` store: session state moves to a shared backend so
prefix-chain identity survives across instances. The `SessionStore` trait exists
now, with an in-process implementation, so this is an added backend rather than a
rewrite.

The M7 acceptance test is the direct one: three instances behind a load balancer
serving one Claude Code session, with a cache hit rate matching single-node.
