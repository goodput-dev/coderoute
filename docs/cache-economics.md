# Cache economics, and why routing is session-level

This is the most consequential document in `docs/`. It explains why the obvious
design for a model router — inspect each request, send it to the cheapest capable
model — is not merely suboptimal but can cost **more** than never routing at all.

## The mechanism

Provider prompt caches have three properties that together make model choice
path-dependent:

1. **They are keyed on an exact prefix-byte match.** Any byte change anywhere in
   the prefix invalidates everything after it. Render order is
   `tools` → `system` → `messages`.
2. **They are model-scoped.** A cache entry warm on model A is worth nothing to
   model B. There is no escape hatch for this.
3. **Writes cost more than fresh input; reads cost far less.** Observed
   multipliers on base input price: **1.25×** to write a 5-minute entry, **2×**
   for a 1-hour entry, and **~0.1×** to read either.

An agent session re-sends a large stable prefix on every turn — system prompt
plus tool schemas, commonly 10–20k tokens for a coding harness. Once that prefix
is cached, each subsequent turn pays ~0.1× for it. Switching models throws that
away and pays a *write* on the new model.

## Measured, not estimated

On 2026-08-03 a single trivial prompt — *"Reply with exactly the word PONG"* — was
sent through `coderoute capture` to a real Claude Code session. The captured
request and the harness's own usage report give the real figures:

| | measured |
|---|---|
| request body | **103,872 bytes** |
| tool schemas | **29** |
| system blocks | 3 |
| `cache_control` breakpoints | **3 of the 4 available**, every one `ttl: "1h"` |
| `cache_creation_input_tokens` | **37,805** |
| `cache_read_input_tokens` | 0 (cold) |
| billable `input_tokens` | 2 |
| `output_tokens` | 5 |
| **reported cost** | **$0.382155** |

A one-word answer cost 38 cents, and essentially all of it was the cache write.
Checking the model against the invoice, at Opus-tier $5/MTok input and the 2×
write multiplier for a 1-hour entry:

```
37,805 × $5/MTok × 2.0   = $0.37805    cache write
   721 × $5/MTok         = $0.00361    uncached input
    20 × $25/MTok        = $0.00050    output
                         ───────────
                           $0.38216    vs $0.382155 reported
```

The multipliers reproduce the invoice to five significant figures. Two things
follow that the estimate below got wrong, both in the direction of making
hysteresis *more* important:

- **The real prefix is 37.8k tokens, not ~15k** — 2.5× larger.
- **Claude Code uses 1-hour TTL, so the write multiplier is 2×, not 1.25×.**

## The arithmetic, with the measured prefix

A move from a $5/MTok model to a $1/MTok one — 5× cheaper, apparently an obvious
win — on a 37,805-token 1-hour-TTL prefix:

| | prefix cost, this turn |
|---|---|
| **Stay** — cache read on the $5 model | 37,805 × $5 × 0.1 = **$0.0189** |
| **Switch** — cache write on the $1 model | 37,805 × $1 × 2.0 = **$0.0756** |

The 5×-cheaper model costs **4.0× more** on the turn you switch to it.

It does pay back. Subsequent turns on the challenger read at
37,805 × $1 × 0.1 = $0.0038, saving $0.0151/turn against the incumbent's $0.0189:

```
payback_turns = ($0.0756 − $0.0189) / $0.0151 ≈ 3.75
```

Nearly four further turns on the challenger before the switch breaks even. For
comparison, the original estimate using a 15k prefix and a 5-minute TTL gave 2.5×
and ~1.9 turns. The measured effect is roughly twice as strong.

The general shape is unchanged and is what the code implements: a switch costs a
write now and repays a read-differential later, so it is only correct when the
session has enough turns left to collect.

## The rule that follows

```
a switch pays for itself iff  expected_remaining_turns × saving_per_turn
                            > prefix_tokens × price_in(challenger) × (write_mult − read_mult)
```

- **A switch with no per-turn saving never pays for itself**, regardless of payback.
- **A session about to end must not pay a penalty it cannot recoup** — which is why
  `expected_remaining_turns` is part of the condition rather than an afterthought.

### This is one term of three, not the decision

The arithmetic above is about *money*, and it used to be the whole of
`SwitchArithmetic::is_justified`. That was wrong in two ways worth recording here, because this document
is where the reasoning that produced it lives.

A challenger had to be **cheaper per turn** to be admitted, so a model that was better but dearer could
never win — and capability is the entire reason to switch when the work changes. Worse, the comparison was
abandoned altogether when either model lacked published pricing, and **no Ollama Cloud model publishes
any**, so on the whole reachable fleet every mid-session switch was refused before capability was
considered.

Under a subscription a cache write costs **no money at all**. It costs one uncached prefill of latency and
throughput — which is a real cost and belongs in the decision, but expressed in units that exist. So the
restraint there is a capability margin scaled by prefix size and divided by expected remaining turns,
which is this same amortisation argument carried into a setting with no prices.

The decision now weighs session evidence, then capability, then this. See
[routing.md](routing.md#switching-model-as-the-context-changes).

## What this means for the routing policy

The naive policy ("route every step independently") is actively harmful on a
cached session. The policy that follows from the arithmetic is:

- **Pin one model for the cached hot path.** This is the session's incumbent, and
  displacing it requires clearing the bar above.
- **Peel off steps that are cheap *and* prefix-independent.** A standalone
  summarisation or search-query generation carries no prefix worth preserving, so
  routing it to a cheap model costs nothing in cache terms. A mid-conversation
  edit is the opposite.
- **The clearest early win needs no hysteresis at all**: Claude Code's
  `ANTHROPIC_SMALL_FAST_MODEL` requests are separate, short, and prefix-
  independent. Routing those is free money.

`router.switch_hysteresis` is a config switch rather than a hard-coded behaviour
specifically so the bench can quantify the harm of turning it off.

## Three ways coderoute can destroy the value it exists to capture

Being a proxy in the path makes coderoute capable of breaking caching in ways the
harness cannot see. Each of these fails silently — no error, no warning, just a
bill that goes up.

### 1. Non-deterministic translation

Claude Code speaks Anthropic; OpenRouter speaks OpenAI. That path requires
translation, which is structurally lossless but **not byte-identical**. If the
translation output varies at all between two turns that should share a prefix —
JSON key order, tool array order, incidental whitespace, breakpoint placement —
the prefix hash changes and the cache misses.

Mitigations, all enforced in code:

- `serde_json` is built with `preserve_order`, so map serialisation is insertion-
  ordered rather than hash-ordered.
- Tool order is preserved explicitly; `TurnIR::preamble_hash` is order-sensitive,
  and a test asserts that reordering tools changes it.
- A determinism test (M3) translates one fixture 1000× and asserts byte-identical
  output.

### 2. Breakpoint limits — tighter than they look

Anthropic permits at most **4** `cache_control` breakpoints per request. The
measured Claude Code request already uses **3**, placed at:

```
.system[1]                    ttl 1h
.system[2]                    ttl 1h
.messages[1].content[0]       ttl 1h
```

So there is exactly **one spare slot**, not four. Two consequences for M3's
translator:

- It cannot freely add breakpoints. `TurnIR::breakpoint_count()` must be checked
  before inserting one, or the request is rejected outright.
- The third breakpoint is on a *message*, not the preamble — Claude Code caches the
  conversation prefix as well as the system-plus-tools head. A translator that
  preserved only the system breakpoints would silently halve the cached span.

### 3. The 20-block lookback window

A breakpoint searches back at most **20 content blocks** for a prior cache entry.
A turn that appends more than that in one go — routine for an agentic turn full of
`tool_use`/`tool_result` pairs — silently misses the cache even though a
breakpoint is present and correctly placed. The fix is an intermediate breakpoint
roughly every 15 blocks; `TurnIR::content_block_count()` exists to detect the
condition.

## The alarm metric

Because all three failures are silent, the only defence is to measure the thing
directly:

> **`usage.cache_read_input_tokens` must be non-zero across turns that share a
> prefix.**

This is wired in at three levels:

- `Decision::cache_assumption_held()` — per request: did we predict a warm read
  and get none?
- `TraceStore::cache_read_rate()` — per model: the rolling hit rate, which
  collapses if determinism regresses.
- The M5 **cache-preservation property**: run one session direct-to-upstream and
  again through coderoute, and assert the cache-read token counts match within
  tolerance. This is a CI gate, not a dashboard.

A collapse in that metric is the signal that coderoute has started costing money
rather than saving it, and nothing else visibly breaks when it happens.

## The non-monotonic minimum

One more per-model fact worth stating because it defeats the obvious
implementation: the **minimum cacheable prefix** varies by model over observed
values of 512 / 1024 / 2048 / 4096 tokens, and it is **not monotonic across
generations** — a newer model can require fewer tokens than an older one.

Below that minimum a breakpoint is accepted and does nothing. So it lives on
`ModelCard` as `CacheParams::min_prefix_tokens` rather than as a global constant:
a constant would mispredict for entire model families at once, and because the
failure is silent, nothing would surface the error.

## Measured against a real harness: the preamble is not always stable

Everything above assumes a **stable preamble**. The first end-to-end eval run through coderoute
showed that assumption does not hold for tokenworm, and the way it fails is worth stating precisely.

Session identity is `(tenant, preamble, anchor)`. The **anchor** is the hash of the first user turn,
so the same anchor means the same conversation. Across one eval run coderoute recorded:

| anchor | distinct preambles | decisions |
|---|---|---|
| `2ac53911de91` | **5** | 13 |
| `5a03514df3e2` | **4** | 5 |
| `7dec6c442d9b` | 2 | 6 |
| `4cde1a0ed982` | 1 | 2 |

One conversation, five different preambles. The harness changed its tools-or-system **between turns
of a single task**, five times. Context grew within each fragment (3,174 → 3,307 → 3,497 → 3,717 →
4,003 estimated tokens) and then reset to ~3,161 as a new preamble began.

### Why this matters more than a routing bug would

Twenty decisions fragmented into **nine sessions**, averaging 2.2 turns each. Hysteresis engaged for
11 of 20 (`Sticky`) and could not for the other 9 (`Rules`) — each of those is a warm prefix
abandoned.

But coderoute did not cause this and cannot fix it. **A prefix cache is keyed on exact prefix bytes,
so a harness that varies its preamble mid-task has already destroyed the prefix before the proxy
sees the request.** The 4.0× saving is simply unavailable, however good the router is.

That makes preamble stability a **precondition** the harness must meet, not an optimisation the
router can deliver — and it is the first thing to check before attributing a disappointing cache hit
rate to the proxy. Session fragmentation is the measurement that reveals it: nine sessions where
there should have been two or three.

### What would have to change

Either the harness holds its tools and system prompt fixed for the life of a task, or the saving is
forfeit. Which of the two tokenworm varies is not yet established — capturing it needs
`coderoute capture` to forward the *upstream* credential rather than the bench rig's own token, and
the bench adapter injects `CODEROUTE_API_KEY`, so that capture path did not work here.

## The 4.0x switching penalty is not a law — it depends on the price ratio

The arithmetic above was worked with one price pair ($5 → $1/MTok) and produced a switch penalty of
4.0x repaying in 3.75 turns. Run against the real OpenRouter catalogue, the same formula gives the
opposite verdict, and the reason matters.

Incumbent `anthropic/claude-opus-5` at $5.00/MTok, challenger `nex-agi/nex-n2-mini` at ~$0.025/MTok,
on the measured 35,584-token cacheable prefix:

| | |
|---|---|
| stay (cache read on opus) | 35,584 × $5.00 × 0.1 = **$0.017792** |
| switch (cache write on the challenger) | 35,584 × $0.025 × 1.0 = **$0.000890** |
| switch penalty | **0.05×** the cost of staying |
| payback | **0.00 turns** — immediate |

Switching is *twenty times cheaper than staying*, even paying a full-rate cache write against a
discounted cache read. Hysteresis correctly recommends the switch at 30 turns remaining and at 2.

The general shape: a switch is penalised when `price_new × write_mult > price_old × read_mult`. With
`write_mult = 1.0` and `read_mult = 0.1` that is a penalty only while the challenger is **less than
10× cheaper**. The $5 → $1 example sits inside that window; a 200× price gap does not. **So the
penalty exists over a bounded price range, and the catalogue spans 55× on input price** — much of
it outside that range.

This does not weaken hysteresis; it is hysteresis working. But the headline "switching costs 4.0×"
should be read as *"switching cost 4.0× for that pair"*, not as a property of switching — and the same
caution applies to this whole document once prices are absent, which on the reachable fleet they always
are.

### What this now exposes as the real gap

Cost minimisation works, and that is the problem. `cheapest-known` will select a model 200× cheaper
regardless of whether it can do the job, and a model that fails the task is **infinitely** more
expensive per accepted patch than one that succeeds.

The objective was always `E[cost | m] / P̂(success | features, m)`. The numerator is now real. The
denominator is still `1.0` for every model, because `P̂` needs the labelled bootstrap corpus that
does not exist. Until it does, the router minimises cost per *token*, which
[routing.md](routing.md) is explicit about being the wrong objective.
