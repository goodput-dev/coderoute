# Learned routing

**Milestone M5**, and it cannot exist before the corpus does.

## The honest constraint

A learned router needs labelled outcomes: this request, routed to that model,
succeeded or did not. No such dataset exists at the start of the project. So
"learned router in v1" is delivered as three layers, each a strict improvement on
the one before rather than a replacement.

## The three layers

**1. Rules — the prior.** Hand-written policy: capability filter, cheapest feasible
model, escalate on failure. Ships first, works immediately, and remains the
permanent fallback whenever a learned policy is unavailable or disabled
(`router.policy = "rules"`).

**2. Online UCB — explicit and opt-in.** The deterministic first-turn exploration policy reallocates traffic as evidence accumulates. Exploration can be worse than the prior in the short run by construction, so it is never enabled implicitly. Arms are models; context is the fingerprint feature set; outcomes come from the verifier-backed channel unless an operator explicitly admits observational evidence.

**3. Offline GBDT — planned, not implemented.** It is intended to predict `P̂(success | features, model)` and difficulty from collected traces. Configuration now rejects `router.policy = "gbdt"` until artifact training and loading exist, so an unavailable learned policy cannot silently behave like rules.

## Where the training data comes from

`Decision` rows. Each carries the full candidate set, every rejection reason, the
predictions made, and — once the response lands — the actuals. The training row and
the audit record are the *same object*, deliberately: splitting them would let
them drift, and then the model would be trained on something other than what was
actually served.

Labels are verifier-decided. `bench/` uses tokenworm's `run_verifier`, never an
agent self-report — an agent's claim that it succeeded is exactly the thing under
test.

## Attribution

`PolicySource` on every decision records which layer produced the pick — `Rules`,
`Bandit`, `Gbdt`, `Sticky`, `Escalation`, `Pinned`. Without it, a regression after
enabling the bandit is unattributable: you cannot tell whether the bandit chose
badly or whether hysteresis pinned an incumbent that the bandit would have replaced.

## The metric that matters

**Routing regret** — realised cost and quality against the best route in hindsight.
Not accuracy: a router that picks the second-cheapest capable model every time can
have poor "accuracy" and near-zero regret, and a router with high accuracy on easy
requests can have terrible regret if it fails the hard ones.

## The loop is closed

`P̂(success | m)` was `1.0` for every model for this project's whole history, and once the catalogue
was priced that became dangerous rather than merely incomplete. It is now learned from real outcomes.

**And it closes without a restart.** Learned rates used to reach the router exactly once, at startup, with
the catalogue then frozen for the process lifetime — so every outcome recorded during a run sat in the
database changing nothing until somebody redeployed. A learning *line*, not a cycle.

A background task probes the outcome count every 60s and, only when it moves, re-derives the catalogue
from a pristine base and swaps it. Re-deriving rather than mutating matters: a class that stops appearing
in the evidence must revert to the capability floor rather than keep a stale rate forever. The request
path clones an `Arc` under a read lock and drops it immediately, so routing never holds the lock and a
swap is invisible to a decision already in progress.

The argument is `coderoute-tenant`'s, and it holds word for word here: *a control that appears to be
applied and is not is worse than an absent one, because nobody goes looking for it.*

### The join problem, and why it needed solving first

Neither side could compute it alone:

| | knows the model | knows the verdict |
|---|---|---|
| coderoute | **yes** | no — the tests run in the harness |
| the harness | no — it sent `model: "auto"` | **yes** |

And there was no shared identifier. So coderoute now returns `x-coderoute-session` on every routed
response, and a reporter posts the verdict back against it:

```
POST /v1/outcomes
{"session":"local/3dd9095821f2/137871e7187a","verdict":"rejected","task_class":"bugfix"}
→ {"decisions_attributed":1}
```

An **exact** join. Correlating by time window would mis-attribute silently under concurrency, which
is the worst failure mode available here — quietly teaching the router the wrong thing.

### Implicit outcomes

Every outcome described above needs somebody to report it. **No real harness does.** For most of this
project's life the learning path was complete, correct, tested — and had no source of evidence in
production. It would have run for a year and learned nothing.

The evidence was already on the wire. In an agentic session the harness sends turn N+1 containing the
*tool results for turn N*, which is a verdict on the previous turn delivered as a matter of course, and
coderoute knows which model served it. So the join is exact, with no reporter, no header and no
cooperation.

```
turn N     model emits edit_file(...)
turn N+1   {"role": "tool", "content": "Error: string not found in src/lib.rs"}
           → (0 accepted, 1 rejected) for that model, source = implicit
```

Both dialects are read: Anthropic's `tool_result` blocks with `is_error`, and OpenAI's `role: "tool"`
messages. Three restraints keep it honest:

- **Error signatures match only at the start of the first line.** A result that *quotes* an error — a grep
  hit for `Error:`, a log tail, a test listing — worked. That false positive would penalise models for
  successfully finding errors, which is the opposite of what is wanted.
- **Bounded by the previous turn's chain length**, so one failure is judged once rather than once per
  remaining turn. Unbounded, a single bad call dominates the posterior.
- **A clean result is recorded as *executable*, never as *solved*.** A model can call `edit_file` with
  valid arguments and make the code worse, and no tool result will say so.

#### The two channels never merge

`Source::{Verifier, Implicit}` is stamped on every outcome row and the two are kept in separate buckets,
with separate shrinkage parents. A verifier verdict says tests passed; an implicit one says a tool call was
executable, which is a far weaker claim about a different thing — and implicit evidence arrives on *every
agentic turn* while a verifier verdict needs a test suite and a reporter.

Pooled, the weak would swamp the strong by sheer volume and quietly redefine what the success rate means,
with nothing in the number to show it had happened. Routing always prefers verifier evidence. Implicit evidence is collected into its own channel but defaults to **shadow-only**: it remains available for agreement and bias measurement without changing a route. An operator may set `router.implicit_outcomes = "route"` to use it only where no verifier rate exists, but that is an explicit risk decision rather than a fallback hidden in the loader.

Keeping them apart is also what makes `coderoute regret --agreement` possible. The first powered comparison found the missing-not-at-random failure the measurement was designed to catch: a high-decline model had verifier success around 0.63 while its conditional implicit rate was around 0.95, and the two channels ranked the six-model fleet nearly backwards. That result is why implicit evidence now defaults to shadow rather than driving routing merely because verifier evidence is absent.

#### Decline context, without an invented label

The missing turns are now observable. For every valid, assessable response where tools were offered,
CodeRoute persists whether the model emitted no call. `NULL` means there was no measured opportunity —
ordinary tool-free chat, an upstream error, an invalid envelope, or a stream that exceeded the bounded
inspector. This is captured on both OpenAI Chat and translated Anthropic Messages paths, streaming and
non-streaming, and old trace databases gain the nullable column through an additive migration.

The aggregate `tool_decline_rate` travels on the model's measured reliability and appears in catalogue
output and learned-rate logs. `coderoute regret --agreement` carries the class-specific rate and its
observation count directly beside each implicit rate. If the underlying decision traces were pruned, it
prints the context as unavailable rather than zero.

No correction is applied yet. A decline can mean "refused to act", but it can also mean "answered
correctly in prose". Multiplying implicit success by `1 - decline_rate` would silently assume the former
for every turn. The implemented route therefore adds no inference: a safety test proves that even a 100%
decline rate does not change the capability floor. The remaining experiment is whether this separate
context is sufficient to recover verifier ordering out of sample; implicit evidence stays shadow-only by
default until that is shown.

#### The watermark is per channel

The outcome watermark — "decisions since the last verdict for this session" — is scoped **per source**. It
was shared, and the two channels then blocked each other: a verifier report closed out the session's
decisions, so the implicit reading of the very next turn found nothing left to attribute. Measured on the
live database as 2,742 verifier outcomes and *exactly zero* implicit ones, with the reader running
correctly the whole time.

### A posterior, not a ratio

A ratio treats one observation as certain: with three trials, one failure makes a model look 33%
worse than a clean one and the router acts on noise. A Beta-Bernoulli posterior makes the *strength*
of evidence explicit, so an unproven model reads as **uncertain** rather than **bad**.

The prior is `Beta(3, 2)` — mean 0.6 — **calibrated against measured data**. It was `Beta(4, 1)`, mean
0.8, chosen believing a capable model passes roughly four in five on the strength of a five-task eval run.
Measured over 571 judged outcomes the pooled base rate is **0.609**, with a per-model spread of 0.19 to
0.94, so the guess was twenty points optimistic.

That mattered more than the number suggests. The conservative estimate of the old prior was 0.473, which
sat at the very *top* of the measured per-class range — so a model with **no** evidence outranked models
with real evidence, and the router systematically preferred what it knew nothing about. That is
exploration, done by the prior: uncontrolled, unattributable, and happening whether or not any exploration
policy was enabled.

`Beta(1, 1)` remains wrong in the other direction: it would let a single failure drop a model to 0.33 and
exile it on one bad trial.

#### Why it is a constant and not self-calibrating

The obvious next step is to derive the prior from the pooled base rate at load time so it tracks the
traffic. That is a feedback loop, and it closes the wrong way.

The prior sets how attractive an unproven model looks. As the router improves it routes to better models,
the pooled rate rises, the prior rises with it, unproven models look better, more traffic goes to them —
and the pooled rate moves again. Nothing in that loop is damped, and its equilibrium depends on how much
the router explores rather than on how good the models are. A number that drifts because the router is
working is not a calibration.

So re-deriving stays a deliberate act, and drift is made **visible** instead:

```
$ coderoute regret --calibration
  prior mean       0.600   (Beta(3, 2), compiled in)
  observed rate    0.609   over 571 judged verifier outcomes
  drift            -0.009   positive means the prior is optimistic
  Within tolerance. Nothing to do.
```

It flags a re-derivation only past 100 observations and 10 points of drift. Below either, a prior fitted
to the data would be a prior fitted to noise — and that is worse than a guess, because it carries the
authority of having been measured. Implicit outcomes are excluded: they measure whether a tool call
executed, which is a different and much easier question, and pooling them would recalibrate the prior for
a question nobody asked.

Routing uses the **conservative** end of the interval rather than the mean, because over-estimating a
model costs a failed task while under-estimating costs a slightly dearer one:

| evidence | mean | conservative |
|---|---|---|
| nothing known | 0.60 | **0.20** |
| 0 accepted / 1 rejected | 0.50 | 0.16 |
| 3 / 0 | 0.75 | 0.48 |
| 20 / 2 | 0.85 | 0.72 |

Uncertainty penalises; evidence resolves it. A model with three successes is still ranked cautiously, and
one with twenty converges toward its observed rate.

`nothing known` is 0.20 and deliberately pessimistic, which is the right shape *now that exploration
exists as a policy*. Under the greedy `Rules` policy an untried model should look unattractive, because a
wrong pick costs a failed patch. Trying unknowns is UCB's job, where the bonus is explicit and bounded.
One number was doing both jobs and doing neither well.

The consequence is worth naming: a model **measured** at 0.23 now outranks an unknown. Under a policy that
does not explore, evidence of mediocrity beats absence of evidence.

### Superseding, not multiplying

There are two success signals: the [observable capability
floor](routing.md#the-denominator-a-capability-floor-not-a-success-predictor) and reported outcomes.
Reported outcomes **supersede** the floor for a class where they exist.

Multiplying would be wrong, because the two are not independent: a model that malforms half its tool
calls is already failing tasks, so its measured success rate *contains* its capability problem.
Counting both would penalise the same defect twice and push a merely-mediocre model below a genuinely
broken one.

### Per class, deliberately

A model good at a one-line fix may be poor at a multi-file refactor, and one pooled rate produces a
number describing neither. Clients declare the class with `x-coderoute-task-class`; the label is
length-capped and character-restricted, because an unbounded label from a header means an unbounded
number of buckets each too thin to be worth anything — a denial of *learning*.

### Exploration: UCB, off by default

`router.policy = "ucb"` picks `argmax(rate + c·√(ln N / n))` over feasible models, with `c = 0.5` rather
than the textbook `√2`. That constant is derived for bandits whose regret is foregone reward; here a wrong
pull buys a **failed patch** and a forfeited prefix, which is a far worse outcome than a slightly lower
score.

**UCB rather than Thompson sampling**, for one decisive reason: it is deterministic. The standing rule in
this codebase — written into every tie-break — is that a router picking differently on identical input
cannot be debugged. Thompson sampling needs a seeded RNG and the draw recorded on every decision to be
auditable at all; UCB needs neither. Both explore what is *uncertain* rather than what looks bad: a model
at 0/50 has a tight interval and is essentially never chosen.

Two constraints keep it affordable. Exploration happens **only on a first turn** — mid-session it would
forfeit a prefix already paid for to test something the switch arithmetic did not ask for, and that
arithmetic has a capability margin precisely so switching is *justified* rather than tried. And
feasibility stays hard: an infeasible model can never be explored into, because that would be a
correctness bug wearing exploration's clothes.

`policy = "bandit"` is a deprecated alias behaving as `rules` — which is what it always did, since
**nothing ever read the field**. It was the default, and its documentation claimed a bandit "is never
worse than the prior it starts from", which is false: exploration is worse in the short run by
construction. Mapping it to `ucb` on upgrade would have silently switched exploration on for every
deployment that had asked for a bandit and never had one.

The conservative bound still matters for the same reason it always did: it is the place uncertainty
influences
the choice.

### Guards

- **`Inconclusive` verdicts are excluded from the posterior.** A throttle exhaustion is not the model
  failing the task. The eval run made this concrete: one of five tasks "failed" in 0.295s having never
  reached a model, and counting it would penalise whichever model was routed to during an upstream
  outage. It is still recorded, so unjudgeable traffic stays visible.
- **An outcome is attributed to every model that served the session.** Hysteresis holds an incumbent,
  but a mid-session switch is possible; the task's success is a joint product and there is no basis
  for apportioning credit.
- **A report against an unknown session returns `202` with `decisions_attributed: 0`.** Reported
  honestly, because a reporter posting a stale or mistyped id would otherwise believe it was teaching
  the router something.
- **A report naming another tenant's session is `403`.** One tenant poisoning a rival's model
  reputation is cheap to prevent and the sort of thing nobody notices is missing.
- **Learning is not gated on the measured-stats sample floor.** It was, at first — nested inside the
  branch that needs three decisions for latency estimation — so a reported outcome was silently
  ignored until unrelated data accumulated. The two signals are independent and are now applied
  independently.

## Learning is independent of trace retention, and pools across tenants

Two constraints reshaped this, and together they determine the architecture:

- **Traces are temporary and per-user.** They hold prompts, model choices and per-tenant spend, and a
  deployment may keep them only for the life of a session.
- **Learning must be independent of them**, and must pool across everyone's sessions — one tenant's
  traffic is far too thin to learn anything from.

### The artifact that outlives the trace

An outcome row is self-contained and non-identifying:

```
session_hash      chosen_model                    context_class      verdict
884467615dc14fc0  ollama_cloud:deepseek-v4-flash  xs/fewtools/first  rejected
```

No tenant. No prompt. No session key — only a truncated hash of it, which exists solely to count
distinct sessions for the k-anonymity floor. Five columns are the entire durable state.

The first design joined outcomes to `decisions` at read time, and that is wrong under this
constraint. Pruning traces would make every posterior **evaporate** — not fail loudly, but report
zero observations as though nothing had ever been learned. So the model and class are resolved at
*write* time.

Demonstrated: three sessions reported, then every trace row deleted.

```
before:  decisions 3, outcomes 3
         learned success rates: ...deepseek-v4-flash[xs/fewtools/first]=0.17(0/3)
after:   decisions 0, outcomes 3
         learned success rates: ...deepseek-v4-flash[xs/fewtools/first]=0.17(0/3)
```

### Context understanding without content

Success has to be learned per *kind of work*, but a client-declared label needs the client to
cooperate, agree a vocabulary, and be honest — most callers send nothing. So the class is **derived**
from structural facts coderoute already computes: prompt-size bucket, tool-count bucket, whether this
is a continuation, whether images are present.

`xs/fewtools/first`, `md/manytools/cont`, `lg/notools/first/img` — 48 buckets in total. Those
correlate with difficulty (a 100KB prompt with 29 tools mid-conversation is a different problem from a
2KB question) while carrying no prompt text, no file names, no tenant.

That content-freeness is what makes pooling across tenants acceptable. Two tenants on entirely
unrelated codebases land in the same bucket whenever their requests are structurally alike, so what
accumulates is knowledge about **the shape of the work, not anyone's work**.

Coarseness is deliberate: a fine-grained class makes buckets small enough to be attributable to one
tenant's traffic, which is the k-anonymity failure that turns a harmless aggregate into a disclosure.
`MIN_SESSIONS_FOR_LEARNING` guards the remainder — a bucket below the floor is withheld from routing
entirely, serving as both an evidence floor and a privacy floor.

### The flaw that made learning inert

`effective_price` was `price / P̂(success)`. Every model this deployment can actually reach is a
subscription route with `input_per_mtok == 0.0`, and **`0.0 / 0.95` equals `0.0 / 0.17` exactly** — so
learning was mathematically incapable of changing a decision for 100% of reachable traffic. Every
reported outcome taught the router something it could not act on.

The objective now has two regimes. Where both models are comparable on cost, rank by
`price / P̂(success)`. Otherwise rank by `P̂(success)` alone, descending — because when cost carries no
information, success is the only axis that does, and that is what the objective reduces to.
