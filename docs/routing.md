# Routing

Route selection is constrained optimisation, not classification. Two stages,
kept strictly apart.

## Stage 1 — feasibility (hard constraints)

A model is excluded, with its reason recorded, unless all of these hold:

```
est_input_tokens + reserved_output + provider_overhead  ≤  context_window(m)
reserved_output                                        ≤  max_output_tokens(m)
requires_tools            → declares Tools
requires_vision           → declares Vision
requires_json_schema      → declares StructuredOutput
requires_reasoning        → declares Reasoning
tenant.zdr_required       → data_policy == Deny
m ∈ tenant.allowlist
health(m)                 ≥ router.health_floor
predicted_latency(m)      ≤ tenant.latency_budget
m ∉ already_failed_this_request
```

Three details that are easy to get wrong:

- **Output reservation counts against the window.** A model whose context can hold
  the input but not input-plus-output is infeasible. Checking input alone produces
  a request that passes preflight and fails at the provider boundary.
- **`provider_overhead_tokens`** covers tokens the provider adds that never appear
  in the request body — envelope, injected markers. Ignoring it produces the same
  boundary failure, just less often and therefore harder to diagnose.
- **Feasibility reads *declared* facts only.** A model with a poor measured record
  is expensive, not excluded. See [model-awareness.md](model-awareness.md).

Every exclusion produces a `RejectReason` that states the numbers:

```
openrouter:vendor/small   needs 300000 tokens of context, window is 200000
openrouter:vendor/nano    does not support tools
ollama:some-model         data policy is Unknown, tenant requires zero retention
```

That precision is the point of separating the stages. A rejection folded into a
score is unexplainable.

## Stage 2 — scoring (expected cost to success)

Among the feasible:

```
E[cost | m] = ( cached_prefix_cost(m, session) + new_token_cost(m) ) / P̂(success | features, m)
            + (1 − P̂(success | features, m)) · escalation_cost

subject to  E[latency | m] ≤ tenant.latency_budget
```

Two things make this the right objective rather than "cheapest per token":

1. **Dividing by `P̂(success)`** makes escalation fall out of the arithmetic. A
   model that is half the price and fails a third of the time is not cheaper once
   the retry is priced in.
2. **`cached_prefix_cost` is session-dependent** — a cache read on the incumbent,
   a cache write on a challenger. This is what turns the naive per-request policy
   into a correct session-level one. See
   [cache-economics.md](cache-economics.md).

## Switching model as the context changes

This is the crux of the product, and the case worth stating plainly: **a long agentic session is not one
kind of work.** It plans, makes mechanical edits, hits a hard concurrency bug, writes tests. The class is
re-derived every turn, so the model chosen on turn 1 may be the wrong model by turn 20, and the value is
in tracking that *inside* one session.

Three terms decide, in this order:

| priority | term | why it outranks what follows |
|---|---|---|
| 1 | **this session's** record of the incumbent | the only term describing *this* context rather than an average over contexts |
| 2 | capability on this turn's class | real evidence, averaged across every tenant |
| 3 | price | a cheaper model is worth having; one that can do the work is worth more |

```rust
pub struct SwitchArithmetic {
    incumbent, prefix_tokens, expected_cache_read_tokens,
    stay_cost_usd, switch_cost_usd,
    saving_per_turn_usd, payback_turns, expected_remaining_turns,
    incumbent_success, challenger_success, required_gain,   // capability
    incumbent_failing_here,                                 // session evidence
    switched,
}
```

`SwitchArithmetic::reason()` returns `SessionEvidence | Capability | Price | Held`, and the rationale
names it — so a switch is auditable against the term that actually decided rather than against arithmetic
that did not apply.

### Session evidence

`SessionState` counts consecutive turns on which the incumbent's tool calls came back as errors, read from
the next turn's tool results (see [learned-router.md](learned-router.md#implicit-outcomes)). Three in a row
overrides the economics entirely.

A global posterior says *"this model succeeds 55% of the time at `rust/debug` across every tenant"* — an
average over contexts. Session evidence says *"it has failed the last three tool calls in **this** session,
on **this** codebase"*. Only the router can see the second, and preserving a warm prefix on a model that
cannot do the work optimises the wrong quantity: the prefix is worth something only if the turn using it
succeeds.

This is checked *before* the arithmetic, which it has to be. The arithmetic is consulted only once
preference has already moved, and a failing incumbent with a good class-wide rate is still the preferred
pick — which is precisely how a session gets stuck.

### Capability, and what restrains it

```
E[cost | m] = (prefix_cost(m) + new_token_cost(m)) / P̂(success | class, m)
            + (1 − P̂) · escalation_cost

switch iff  E[cost | challenger] + switch_penalty < E[cost | incumbent]
```

**On an unpriced upstream the money terms are all zero**, and that is the common case rather than an edge
one — no Ollama Cloud model publishes per-token pricing. A cache write there costs no money at all; it
costs one uncached prefill of latency and throughput. So the restraint is expressed in the units that do
exist: a capability margin, scaled by prefix size and **divided by expected remaining turns**.

That division is the point. A prefill is paid once and amortised over every remaining turn, so a session
with forty turns left has forty turns to recover it and one with two has two. **Switching gets easier as a
session lengthens** — which is the case that matters, because long sessions are where the work changes
character.

### What this replaced

The bar used to be money only:

```rust
saving_per_turn_usd > 0.0 && payback_turns < expected_remaining_turns
```

with no reference to success anywhere in the switch path. Two consequences, both fatal to the crux: a
challenger had to be *cheaper per turn*, so a better-but-dearer model could never win; and
`switch_arithmetic` returned `None` without known pricing, whereupon the caller held the incumbent — so on
the entire reachable fleet every mid-session switch was refused before capability was considered.

`router.switch_hysteresis = false` still disables the whole comparison. That exists so the bench can
measure the harm: routing every step independently thrashes the upstream prefix cache and can cost more
than a fixed model.

## Policy layers

`PolicySource` records which layer produced each pick, so a regression can be
attributed:

| Source | What it is |
|---|---|
| `Rules` | Hand-written prior. Also the fallback whenever a learned policy is unavailable. |
| `Bandit` | An exploration policy chose. Today that is UCB (`router.policy = "ucb"`), off by default. |
| `Gbdt` | Reserved for offline-trained success/difficulty prediction; configuration rejects it until artifact loading exists. |
| `Sticky` | Held to the session's incumbent — on the numbers, with the reason recorded. |
| `Escalation` | Forced after a cheaper model failed. |
| `Pinned` | Tenant configuration; no choice was made. |

The layering is deliberate. A learned router cannot be trained before a labelled
corpus exists, so "learned" is delivered as three strict improvements rather than
a replacement: rules → bandit warm-started at rules → GBDT trained on collected
traces. `router.policy = "rules"` reverts to the prior at any time.

## Escalation

Triggers (coding profile): malformed tool call, non-applying patch, repeated
identical error, unchanged diff, verifier regression.

Escalation is capped at `router.max_escalations_per_session` and its cost is
attributed to the decision that caused it — otherwise a policy that escalates
constantly looks cheap per request while being expensive per accepted patch, which
is the exact failure the objective function was chosen to avoid.

A model that already failed on this request is excluded via
`RejectReason::AlreadyFailed`, so escalation cannot loop back to it.

## Open design question: the two upstreams are not priced the same way

Surfaced by the M1 catalogue, and it changes the shape of the objective rather than
just a coefficient.

**Ollama Cloud publishes no per-token pricing at all.** `/v1/models` returns bare
ids, and `/api/show` — which does supply context windows and capabilities — carries
no rates either. That is not an omission to be filled in from a doc page: Ollama
Cloud bills by *subscription*, so a per-token price does not exist to be looked up.

Consequences:

- Every Ollama model carries `Pricing::unknown()`, and
  `ModelCard::pricing_is_known()` returns false. This is deliberate. A defaulted
  `0.0` would make every model it serves look **free**, and a cost-minimising router
  would pick it unconditionally while reporting savings that do not exist.
- So `E[cost | m]` is **undefined across upstreams**. Minimising expected USD cannot
  compare a subscription model against a metered one, because the two quantities are
  not the same kind of number.

The correct shape is therefore not pure cost minimisation. It is closer to:

> **Prefer the subscription upstream while it is feasible and within quota; escalate
> to the metered upstream when it is not.**

Which makes the real constraint on Ollama routes a **rate/quota budget**, not a price
— and makes its frequent `too many concurrent requests` a first-class routing signal
rather than a nuisance to retry through.

Two candidate resolutions for M4, neither yet chosen:

1. **Two-currency scoring.** Score subscription routes in quota units and metered
   routes in USD, with an explicit exchange rate the operator sets ("a subscription
   request is worth $X of metered spend"). Honest, and it makes the tradeoff a
   policy decision rather than an accident.
2. **Lexicographic preference.** Try the subscription upstream first among the
   feasible; fall through to metered on infeasibility, quota exhaustion, or a
   failed escalation trigger. Simpler, and probably right for the first version.

Whichever is chosen, `Pricing::known` has to stay checked rather than inferred from
the number — which is why it is a separate field and not a sentinel value.

## Profiles

Selected per tenant or by `router.profile`. The public API is identical either way.

| | `coding` (default) | `hermes` |
|---|---|---|
| primary state | repository + build state | goal + tool trajectory |
| semantic budget | 8192 | 4096 |
| fingerprinting | git / AST / lockfile hashes | tool-sequence sketches |
| loop detector | patch-error cycle | repeated tool action |
| success signal | verifier / tests / patch applied | goal completion |
| cost metric | cost per accepted patch | cost per completed task |

The coding profile is first because its feedback is objective: a verifier passes
or it does not. That gives high-quality labels for the learned router, which is
why `bench/` decides success with tokenworm's `run_verifier` rather than any
self-report.

## Status

Milestone M4. The types, the cache arithmetic, and the `Decision` record are built
and tested in `coderoute-core`; the selection loop is not. `coderoute explain`
will surface the whole thing — feasible set, every rejection reason, the pick, and
the switch arithmetic — on a captured request.

## The denominator: a capability floor, not a success predictor

The objective is `E[cost | m] / P̂(success | features, m)`. Once the OpenRouter catalogue was priced
the numerator became real — and that made the missing denominator dangerous rather than merely
incomplete.

`predicted_success` was a hardcoded `1.0` for this project's entire history. With a catalogue spanning
**55× on input price**, `cheapest-known` will take a model 200× cheaper regardless of whether it can
do the job. **A model that cannot participate is infinitely more expensive per accepted patch than
one that can**, so cost minimisation without a denominator is worse than not routing.

### What coderoute can actually observe

Task success lives in the harness. tokenworm's verifier decides whether a patch is accepted, and
coderoute never sees that. So the denominator cannot be task success without the harness reporting
back.

What coderoute *can* see is whether a response was **structurally usable** — did the model emit a
tool call a harness could execute? Three ways it cannot, all observed from weaker models:

| defect | why it is unambiguous |
|---|---|
| no function name | nothing to dispatch to |
| `arguments` is not valid JSON | the field is a JSON string *containing* JSON; truncated or unescaped objects are the commonest failure |
| `arguments` parses to a non-object | a bare string or array cannot bind to named parameters |

That yields `tool_call_malform_rate`, aggregated per model from traces, and
`ModelCard::predicted_capability` = `1 - malform_rate`. `cmp_price` then ranks on
`price / capability` rather than raw price.

CodeRoute also records `tool_decline_rate`: among valid, assessable responses where tools were actually
offered, how often did the model emit no call? The denominator is deliberately nullable. Tool-free chat,
error bodies, invalid response envelopes and unassessable streams do not count as accepted tool use.
The rate is exposed on `ModelCard::measured`, in `coderoute models`, in learned-rate logs, and per class
by `coderoute regret --agreement`.

It does **not** enter `predicted_capability`. A tools-offered turn can correctly end in prose, so treating
every decline as a task failure would manufacture labels. The rate is selection-bias context for the
implicit tool-result channel; a test locks in that even a 100% decline rate changes no route by itself.

**This is a capability floor, not a success predictor**, and the distinction is not pedantic: a model
can form perfect tool calls and still fail every task. It fixes the actively-harmful case — a cheap
model that cannot participate winning on price — while leaving the harder question open.

### Guards, each because the permissive version is worse

- **Five samples minimum.** One malformed call is not evidence; acting on it would let a transient
  upstream hiccup exile a good model.
- **Unmeasured means `1.0`.** Assuming a new model is bad would freeze the catalogue at whatever was
  measured first and give nothing a way in.
- **Capability floors at 0.05, never 0.** A zero makes the effective price infinite and removes the
  model permanently with no way to earn back in.
- **`None`, not `0`, where the response could not be inspected.** A streamed body is reassembled from
  a bounded tail, so its tool calls may have scrolled out of the buffer — recording a zero would
  credit a model with a clean record it never earned.
- **An unparseable body blames nobody.** It could be a gateway error page or our own bug, and this
  feeds model selection, so a false signal is worse than none.
- **Declines are context, not verdicts.** They are reported with their own denominator and never folded
  into task success or tool-call malformation.

### What is still missing

`P̂(success)` proper — will this model *complete the task* — needs the labelled bootstrap corpus and
the harness reporting verifier outcomes back. Until then the router minimises
`cost / can-it-participate`, which is a strict improvement on `cost` alone and still not the stated
objective.

### Streamed responses: accumulate the arguments, not the stream

Most agentic traffic streams, so a capability signal that only worked on complete bodies would be
measuring the minority. But a bounded tail of the raw stream is the wrong instrument, and the reason
is specific: tool-call `arguments` arrive as **deltas**.

```
data: {..."tool_calls":[{"index":0,"function":{"name":"get_weather","arguments":""}}]}
data: {..."tool_calls":[{"index":0,"function":{"arguments":"{\"city\""}}]}
data: {..."tool_calls":[{"index":0,"function":{"arguments":":\"Paris\"}"}}]}
```

Each fragment alone is invalid JSON; only the concatenation parses. A tail buffer can hold the second
half and none of the first, and would then report a perfectly good call as malformed — inventing a
defect against a working model.

`StreamQuality` accumulates the *arguments* instead, keyed on `index` rather than `id` (the id appears
only on the opening delta; the index is on every one). Memory is bounded by tool-call payload rather
than stream length, and it buffers an incomplete trailing line across chunk boundaries, because TCP
does not respect them.

**Exceeding our own limits reports `None` — not assessable — never "malformed."** Truncating the
arguments ourselves and then failing to parse them would blame the model for our bound. Since this
feeds model selection, a fabricated defect is worse than no measurement.

Verified live against streamed Ollama traffic: two successful streams recorded `tool_calls=1,
malformed=0` with the argument genuinely split across chunks, and a throttled request recorded
`NULL` — see below.

### Quality is attributed only to a successful response

A 429 or 5xx never reached the model, so there is nothing of the model's to assess. `inspect` on an
error body returns a clean default, so without a status guard a refused request records "0 tool
calls, 0 malformed" — reading as the model having been observed behaving well.

This was not hypothetical. A live run threw four consecutive throttles and each logged a clean
observation, which is the absence-of-evidence-as-evidence mistake this section's own guards warn
about. The guard has to be the status, not the body.
