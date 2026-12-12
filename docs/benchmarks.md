# Benchmarks

The measurement rig is the point of the project, not a validation step at the end.
A router nobody has measured against a fixed model is a hypothesis.

## The harness

`../tokenworm`'s eval framework, with **zero modifications**:

- 8 fixture tasks, each a prompt + starting repo + an **objective verifier**
- `run_matrix(task, adapters, trials, results_dir)` over (task × adapter × trial)
- normalised `RunMetrics`: success, wall time, tokens, tool calls, turns, cost,
  diff size
- success decided by `run_verifier`, **never** by agent self-report
- throttle-retry for Ollama Cloud's transient concurrency errors
  (`runner.py:35-46`, env-tunable)

`bench/adapters.py` subclasses `ClaudeCodeAdapter`, `CodexAdapter`, and
`TokenwormAdapter`, injecting environment only — `base.py:77` already overlays
`CommandSpec.env` onto `os.environ`.

## The headline number

**Cost per accepted patch**, coderoute vs each fixed-model baseline, across all
three harnesses. Not cost per token, and not cost per request: a router that halves
token spend while halving success rate has achieved nothing, and per-request cost
hides exactly that.

## The five properties

### 1. Routing regret
Realised cost and quality against the best route in hindsight. Preferred over
"accuracy" because picking the second-best model every time can be near-optimal,
while high accuracy on easy requests can coexist with terrible regret on hard ones.

### 2. Unsafe cache rate — **measured, and it changed the design**
Fraction of served hits that should have been misses. Measured in **shadow mode**, so the
number is obtained at zero risk before serving is ever enabled. This gates `cache.serve`.

Run against live traffic, it did its job immediately: it showed that `temperature: 0` does
**not** make a reasoning model reproducible, invalidating the premise the cacheability gate
was built on. Detail and the measured evidence in
[cache.md](cache.md#measured-temperature-0-does-not-mean-reproducible).

Two lessons about the metric itself:

- **A byte comparison makes it unfalsifiable.** `id` and `created` differ on every
  response, so comparing whole bodies reports 100% unsafe by construction. The first run
  did exactly that, and acting on the number would have disabled a feature over an
  artefact of its own instrumentation.
- **`None` is not `0.0`.** `ShadowStats::unsafe_hit_rate` returns `None` with no hits
  behind it, because "no hits yet" and "every hit was correct" are opposite facts and a
  gate that read them the same would green-light serving on no evidence.

### 3. Loop-detection recall — **measured**
Fraction of runaway sequences caught before excess spend, reported **with** false-positive
rate. Recall alone is trivially gamed by flagging everything, and a false positive kills a
working run.

`cargo test -p coderoute-loop --test recall -- --nocapture`, over 13 hand-labelled cases:

```
recall              100%  (5 of 5 loops caught)
false-positive rate   0%  (0 of 8 productive runs flagged)
```

The corpus is deliberately weighted toward the negatives, and a separate test asserts that —
otherwise the gate could be passed by a detector that always says yes.

It earned itself immediately: it caught an over-normalisation bug that flagged a run whose
test failures were *falling* as a loop. The unit tests missed it because they did not
normalise; the corpus does, exactly as production does. See
[loop-detection.md](loop-detection.md#normalisation-and-the-bug-it-caused).

**What the score claims:** the corpus is synthetic, so 100% means "no known case is
mishandled", not "the detector works". Real agent behaviour needs the M0 bootstrap corpus.

### 4. Preflight overhead — **measured**
CPU as context grows 1k → 1M tokens. The target is not "fast" but a *shape*:
**sublinear in total context, linear in changed state**. Linear-in-total overhead
means the incremental fingerprinting is not actually incremental, however fast it
looks at small sizes.

Asserted in CI on a deterministic work counter (`Work`), not on elapsed time — a
wall-clock assertion is either flaky under load or so loose that a quadratic
implementation passes it. `cargo run --release --example preflight_sweep -p
coderoute-fingerprint` prints the same sweep with timings, appending one turn to a
session of N turns:

```
  turns   body bytes    ~tokens |   cold bytes   cold us |   warm bytes   warm us |  parse us  marginal
      8        18042       5597 |         2262       112 |           34       103 |        61       38
     32        24772       7353 |         8968       145 |           34       115 |        72       39
    128        51728      14384 |        35828       258 |           34       156 |       113       39
    512       159824      42587 |       143540       724 |           34       323 |       278       40
   2048       593256     155689 |       575436      2954 |           34      1397 |      1311       40
   8192      2328936     608638 |      2304972     13069 |           34      6258 |      6006       50
```

`marginal` — 38µs to 50µs across a 129× range — is the number the claim is about:
preflight on an already-parsed request, which is what coderoute actually adds. It is
flat.

Three things that column deliberately excludes, each for a stated reason:

- **The JSON parse** (`parse us`, 61µs → 6ms) is O(body) and cannot be made
  incremental. It is excluded because the ingress must parse the body anyway to
  translate it and read `max_tokens` — so fingerprinting does not cause it. Getting
  this honest required fixing a real problem: each request previously parsed its body
  **three times**. Compare `marginal` against `parse us`, never against zero.
- **The preamble re-hash** is inside `marginal` and is constant, not growing. It cannot
  be skipped: the preamble hash is precisely what establishes that the upstream's
  cached prefix is still valid.
- **The cold column** is the first turn of a session, which must hash everything. It is
  the baseline, not a regression.

Reaching flat took four rounds, each removing one O(total context) term that the work
counter alone would have called clean: re-canonicalising reused messages, then walking
them for prose length and block counts, then *iterating* them at all, and finally the
`has_images` scan — which short-circuits only on a hit, so the common no-image case
walked the whole conversation.

### 5. Cache preservation — **gate built**
A **CI gate**, not a dashboard. It is the only check that catches non-deterministic
translation, and non-deterministic translation is the one failure that is both
expensive and completely silent: nothing errors, the upstream simply stops reusing a
prefix already paid for, and every turn is billed at full price.

It has two halves, because a single check cannot cover both static and runtime failure.

**Static — `crates/coderoute-ingress/tests/cache_preservation.rs`.** Runs in
`cargo test` with no credentials.

| Property | Why it is separate |
|---|---|
| Determinism | The same request must translate to the same bytes. 200 iterations on a 29-tool, 30-turn request — the toy five-field fixture would not surface a map-ordering regression. |
| **Prefix stability** | Translating turn N+1 must not change the bytes of turns 0..N. This is the property that actually preserves a cache, and it is *not* implied by determinism: a translator can be flawlessly deterministic and still re-render earlier messages once a later one arrives. |
| Sensitivity | Editing the system prompt *must* change the rendered prefix, so the test above cannot pass by the translator ignoring its input. |
| Breakpoint accounting | Dropped `cache_control` markers must be reported. |
| Real capture | Determinism on the captured wire body, when `fixtures/raw` is present locally. |

**Runtime — the cache alarm**, in `TraceStore::cache_alarm`, printed by
`coderoute traces`. Counts requests that *should* have read a cached prefix against
those that did.

Eligibility is recorded at decision time, not derived later, and is deliberately
narrow — a recognised continuation, on a model declaring cache support, with a prefix
above that model's minimum. Widening it would peg the alarm at 100% on subscription
upstreams that have no prompt cache at all, which is precisely how the billing alarm
became noise in M2 before `CostBasis` existed. Three exclusions matter:

- **First turns** write the prefix; there is nothing to read yet.
- **429s and 5xx** never reached the model. On Ollama Cloud, which throttles routinely,
  counting them would make upstream rate limiting look like a coderoute regression.
- **A NULL cache figure counts as a miss**, not as missing data. The upstream answered
  and reported no cache read, which for an eligible request is the failure being looked
  for — treating it as unmeasured would let a provider silence the alarm by dropping the
  field.

`eligible == 0` reports **n/a**, never a reassuring 0%. That is the current state: every
catalogue model is a subscription route with no declared prompt cache, so the alarm is
inert by construction, and `coderoute traces` says so in those words.

**Still credential-blocked:** the live direct-to-upstream vs through-coderoute
`cache_read_input_tokens` comparison needs an upstream that both reports the field and
honours `cache_control`. That is OpenRouter, and `OPENROUTER_API_KEY` is not set. The
properties above are what can be established without it — and they are the ones that
catch a coderoute bug rather than measure an upstream.

## The bootstrap corpus

M0 generates it: 8 tasks × candidate models × 3 trials, run directly against
upstreams. It serves two purposes — the fixed-model baselines every later comparison
is measured against, and the labelled training set the GBDT needs. Neither exists
otherwise, which is why corpus generation is milestone zero rather than a
prerequisite of M5.

## Live Hetzner train/held-out check (2026-08-13)

This is the smallest live experiment that establishes all of catalogue discovery, tool capability,
verifier attribution, posterior admission, catalogue reload, and a changed `auto` decision. It is not a
powered estimate of general routing gain.

The provider token is supplied only through `HETZNER_API_KEY`. First discover the exact model ids and
measure tool acceptance; the resulting snapshot carries those probe results into `serve --offline`:

```bash
export HETZNER_API_KEY='<token>'
export CODEROUTE_API_KEY='local-eval-token'

cargo build --release -p coderoute-cli
./target/release/coderoute models --upstream hetzner --probe-tools
./target/release/coderoute serve --offline
```

Use a fresh trace database. Train on one side of the deterministic 33/35 corpus split, then restart the
router so evaluation cannot race the 60-second learning refresh:

```bash
python3 bench/grind.py --binary ./target/release/coderoute \
  --split train --kinds debug --rounds 5 --pace 0.5

# Restart `coderoute serve --offline`, then evaluate without feeding labels back.
python3 bench/grind.py \
  --binary ./target/release/coderoute \
  --split test --kinds debug --rounds 5 --pace 0.5 \
  --models auto,hetzner:DeepSeek-V4-Flash-0731,hetzner:GLM-5.2-NVFP4,hetzner:Kimi-K2.7-Code,hetzner:Qwen/Qwen3.6-35B-A3B-FP8 \
  --no-report-outcomes
```

All four live tool probes passed. Training produced at least five judged verifier observations per arm
at the debug rollup; inconclusive transport/provider outcomes were excluded. On five disjoint held-out
setups:

| arm | accepted | rejected | inconclusive |
|---|---:|---:|---:|
| `auto` (GLM on all five) | 5 | 0 | 0 |
| DeepSeek V4 Flash | 5 | 0 | 0 |
| GLM 5.2 | 5 | 0 | 0 |
| Kimi K2.7 Code | 4 | 0 | 1 |
| Qwen 3.6 35B A3B | 0 | 5 | 0 |

The counterfactual used the same held-out request and catalogue twice. An empty outcome database chose
`hetzner:DeepSeek-V4-Flash-0731`; the trained database chose `hetzner:GLM-5.2-NVFP4`, which then passed
all five held-out cases. The gain over the best fixed arm was exactly zero. The justified claim is that
live verifier evidence changed routing and avoided the measured weak arm—not that five debug tasks show
the router beats a strong fixed model.

Run tags reserve a hash of the complete `(round, setup, arm)` identity before truncation. This is
load-bearing for Hetzner's slash-bearing Qwen id and long setup names: two arms must never share an
outcome join key. The benchmark unit tests also lock the best-fixed-per-kind ceiling; the retracted
per-item oracle is not available to a real policy because it depends on each future verdict.

## Reading results honestly

- **Report the baseline alongside every number.** A cost figure with no baseline is
  unfalsifiable.
- **Report `n` and variance.** Three trials on eight tasks is a small sample;
  agentic runs are high-variance.
- **Distinguish unmeasured from zero.** `Measured` fields are `Option` and
  `cache_read_rate()` returns `None` for no samples, precisely so an absent
  measurement cannot be read as a good one.
- **Attribute regressions.** `PolicySource` on every decision says which layer
  chose, so a regression after enabling the bandit is separable from hysteresis
  pinning an incumbent.
