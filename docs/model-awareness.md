# Model awareness

The catalog is what makes routing *informed* rather than a guess. It answers
three questions per model: what can it do, what does it cost, and how has it
actually behaved.

## Declared vs measured

`ModelCard` splits strictly in two, and they are never merged into a single
number.

```
declared (provider APIs + overlay)      measured (our own traces)
  context_window                          latency_p50_ms / p95
  max_output_tokens                       throughput_tok_s
  supports_tools                          tokenizer_expansion
                                          overhead_tokens
  supports_vision                         cache_read_rate          <- alarm metric
  supports_structured_output              tool_call_malform_rate
  supports_reasoning                      json_schema_violation_rate
  pricing (in/out/cache read/write)       error_rate, throttle_rate
  cache params (see below)                success_by_class
  data_policy, moderated
  tokenizer_family
```

A declared context window is a **contract** — trustworthy until it changes. A
measured latency is a **sample**. Averaging them produces a number that is
neither, and it destroys exactly the information that matters most: the
disagreements. A model that declares tool support and malforms 8% of tool calls is
feasible *and* bad, and the router needs both facts to price it correctly.

This has a direct consequence in the feasibility filter: `ModelCard::declares()`
reads declared fields only. A model with a terrible measured record stays
**feasible** and becomes **expensive**. It never becomes invisible. Conflating the
two would silently remove models from consideration in a way no trace would show.

`Measured` fields are all `Option`. Absent means unmeasured, which is never the
same as zero — `TraceStore::cache_read_rate()` returns `None` for no samples
rather than reporting a 0% hit rate, because those two facts lead to opposite
decisions.

## Cache parameters are per-model

```rust
pub struct CacheParams {
    pub supported: bool,
    pub min_prefix_tokens: u32,   // below this, breakpoints silently do nothing
    pub write_multiplier: f64,    // on base input price
    pub read_multiplier: f64,
    pub max_breakpoints: u8,
    pub lookback_blocks: u16,
}
```

These drive the switch-hysteresis arithmetic (see
[cache-economics.md](cache-economics.md)), so they belong on the card rather than
being global constants. `min_prefix_tokens` in particular is **not monotonic
across model generations** — observed values span 512 / 1024 / 2048 / 4096, and a
newer model can require *fewer* tokens than an older one. A global constant would
mispredict for whole families at once, and since a below-minimum breakpoint fails
silently, nothing would surface the error.

`CacheParams::default()` is deliberately pessimistic: `supported: false` and
`min_prefix_tokens: u32::MAX`. An unmapped model is never credited with savings it
cannot deliver.

## Merge order

Later sources win:

1. **OpenRouter `GET /api/v1/models`** — context length, pricing,
   `supported_parameters`, `top_provider.max_completion_tokens`.
2. **OpenRouter `GET /api/v1/models/:author/:slug/endpoints`** — per-provider
   variance. This is what drives provider pinning: one model served by several
   providers means several independent caches.
3. **Ollama Cloud `GET /api/tags` + `POST /api/show`** — cloud model list, family,
   context length.
4. **`models.overlay.toml`** — curated facts no API exposes: data policy, cache
   parameters, tool-call reliability grades, family aliases.
5. **Measured statistics** from the trace store.

The overlay beats the provider APIs because it carries facts they do not publish;
measurement beats the overlay because an observation beats a declaration.

## Fail-closed defaults

`DataPolicy` has three states, and `Unknown` is **not** treated as permissive:

```rust
DataPolicy::Deny.satisfies_zdr()     // true
DataPolicy::Allow.satisfies_zdr()    // false
DataPolicy::Unknown.satisfies_zdr()  // false  <- fails closed
```

A tenant that requires zero data retention cannot be served by a provider whose
policy was never established. `Unknown` is also the `Default`, so a model added
without overlay data cannot accidentally satisfy a compliance requirement.

## Drift detection

```bash
coderoute models          # the merged table
coderoute models --diff   # what changed since the last refresh
```

An upstream can change a price or a context window without telling anyone. The
`--diff` view makes that visible rather than surprising — a silent context-window
reduction would otherwise show up as unexplained request failures, and a silent
price rise as a bill.

`catalog.serve_stale_on_error = true` means a failed refresh serves the cached
catalogue rather than failing requests. A stale price is far better than an
outage.

## Token estimation: a structural estimate plus a measured residual

Every routing decision needs an input-token count *before* the request is sent,
because the context-window check is a hard feasibility gate. There is no
tokenizer for most of these models, so the count is estimated — and getting the
estimate wrong in the optimistic direction sends a request to a model that cannot
hold it.

The estimator has two layers, and the split matters.

### Layer 1 — structural, in `coderoute-fingerprint`

`estimate_input_tokens(body, dialect)` sums content-bearing spans with a divisor
per content class: ~2.6 bytes/token for tool schemas, ~3.6 for prose, plus a
small per-message allowance for role markers and chat-template scaffolding. The
JSON envelope is not counted, because it is not text the model reads.

This replaced a flat `total_bytes / 4`, which was wrong in **both directions**:

| request | bytes | flat ÷4 | structural | actual |
|---|---|---|---|---|
| Claude Code capture | 103,872 | 25,968 | **37,707** | 37,807 |
| three-word prompt | 76 | 19 | **5** | 6 |

The flat divisor undercounted the schema-heavy capture by 31% and overcounted the
tiny prompt by 2.7×, for two independent reasons: the envelope dominates a small
body, and tool schemas tokenize far denser than prose.

### Layer 2 — measured residual, on the card

The structural estimate is model-agnostic; what a given upstream actually charges
is not. `Measured` therefore carries **two** coefficients, fitted from traces:

```
reported_tokens  ≈  overhead_tokens  +  tokenizer_expansion × structural_estimate
```

A single ratio was tried first and cannot work. Measured against live traffic the
correction the router needed was **0.37× on a 76-byte request and 1.46× on a
103KB one** — because the residual is dominated by a *fixed* per-request cost
(rendered system scaffolding, `output_config`, `thinking`) that is proportionally
enormous when the prompt is small and negligible when it is large. Any single
scalar fitted in one regime is wrong in the other, and averaging the two is wrong
everywhere.

Fitted by least squares in `TraceStore::measured_stats`, which **refuses to fit**
unless the observed request sizes span at least 4×. A line through tightly
clustered points has an essentially arbitrary slope, and a confident-looking wrong
slope is worse than admitting there is no fit yet; in that case it reports the
ratio of totals and leaves `overhead_tokens` as `None`. A fit whose slope comes
out non-positive is rejected outright — larger requests cannot cost fewer tokens,
so that is noise or a mislabelled trace, and propagating it would make big
requests look small.

Measured live against `ollama_cloud:deepseek-v4-flash` over a 587× size range,
the recovered fit was **0.73× + 3 tokens**:

| structural | corrected | actual |
|---|---|---|
| 5 | 6 | 6 |
| 1,079 | 791 | 792 |
| 4,812 | 3,522 | 3,522 |

The 0.73× says this model's tokenizer is looser than the divisors calibrated on
the Anthropic captures — which is exactly the deviation the declared/measured
split exists to hold, rather than something to fix by retuning the constants.

### Applied per candidate, not once per request

`ModelCard::correct_estimate` is called inside the feasibility filter, once per
candidate. The same request genuinely costs a different number of tokens on
different models, so correcting once before the candidate loop would apply one
model's tokenizer to all of them — and the obvious shortcut is wrong in a way
that only shows up as a mysterious over-context failure.

A card with nothing measured returns the estimate unchanged. Borrowing another
model's correction would be worse than not correcting.

## Status

Milestone M1. `ModelCard` and its arithmetic are built and tested in
`coderoute-core`; the fetch-and-merge layer is not.

**Prerequisite:** the API key environment variable for each enabled upstream
(for example `OPENROUTER_API_KEY`) must be set before the live catalogue is fetched.

Every value currently in `models.overlay.toml` is a fail-safe starting point, not
a measurement — the file says so at the top. Anything wrong there should surface as
a `cache_read_rate` collapse in the bench, which is what the M5 cache-preservation
property exists to catch.
