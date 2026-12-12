# Claim ledger

Every claim the paper makes, the evidence behind it, and what would falsify it. Numbers are as of
2026-08-06 from `data/go.sqlite`; regenerate with `figures/export.py` rather than editing by hand.

Status vocabulary: **analytic** (true by construction, no `n` required) · **measured** (supported at the
stated `n`) · **underpowered** (directionally observed, not yet claimable) · **open**.

---

## C1 — Observational feedback in agentic routing is conditioned on the model having acted

**Status: analytic.**

An implicit observation is produced by reading the result of a tool call in the following turn. If the
model emitted no tool call there is no result to read, so no observation exists. The observed population is
therefore exactly the turns in which the model chose to act.

Falsified by: a feedback design that produces an observation for a turn with no tool call. Note the paper
must address the obvious counter — record "no tool call" as a failure — and explain why that is wrong in
general: in production, answering in prose is frequently the *correct* response, so the signal would
punish correct behaviour. See C5.

No `n` needed. This is the paper's spine; the measurements establish that it matters, not that it is true.

---

## C2 — The conditioning correlates with capability, so implicit rates are not comparable across models

**Status: measured, one class, six models.**

`direct/k8s/debug/xs/fewtools/first/nothink`:

| model | verifier | implicit | divergence | decline rate |
|---|---|---|---|---|
| kimi-k2.7-code | 0.55 (47) | 0.96 (26) | **+0.41** | 0.373 |
| minimax-m2.7 | 0.98 (53) | 0.76 (50) | −0.22 | 0.007 |
| qwen3.8-max | 0.97 (40) | 0.79 (38) | −0.19 | 0.000 |
| gpt-5.6-luna | 0.96 (48) | 0.78 (46) | −0.18 | 0.035 |
| glm-5.2 | 0.90 (51) | 0.82 (45) | −0.08 | 0.092 |
| deepseek-v4-flash | 0.84 (49) | 0.80 (46) | −0.03 | 0.014 |

Decline rates are over all trials (n=122–142 per model), not just this class.

The single model with a large positive divergence is the single model that declines often. Its implicit
`n` of 26 is exactly its non-declines: 47 verifier observations, 21 rejections, **all 21 of them
declines**. That identity is the cleanest evidence in the paper — the missing observations are not merely
correlated with the failures, they *are* the failures.

**Weakness to state plainly:** one model carries the effect. With six points and one high-decline model,
this is an existence proof plus a mechanism, not a dose-response curve. The paper should claim exactly
that and no more.

Falsified by: a high-decline model whose implicit rate does *not* exceed its verified rate.
Strengthened by: more models spanning the decline range — see `experiments.md` E1.

---

## C2b — The two channels rank models in near-inverse order

**Status: measured, one class, six models. This is the paper's strongest single result.**

Divergence per model understates the problem, because a router does not consume rates — it consumes an
*ordering*. Ranked within `direct/k8s/debug/xs/fewtools/first/nothink`:

| by verified task success | | by observational feedback | |
|---|---|---|---|
| minimax-m2.7 | 0.98 | kimi-k2.7-code | 0.93 |
| qwen3.8-max | 0.96 | glm-5.2 | 0.84 |
| gpt-5.6-luna | 0.95 | gpt-5.6-luna | 0.79 |
| deepseek-v4-flash | 0.90 | qwen3.8-max | 0.79 |
| glm-5.2 | 0.87 | minimax-m2.7 | 0.76 |
| kimi-k2.7-code | 0.62 | deepseek-v4-flash | 0.75 |

**Spearman ρ(verified, observational) = −0.657 over 6 models.** The best model by verified success is
fifth by observational; the worst is first.

The consequence is the one that matters for deployment: the single most valuable decision available in
this fleet is to *exclude* the 0.62 model, and that is precisely the decision observational feedback gets
most confidently wrong. It ranks that model first.

**Not entirely explained by declines.** Excluding the high-decline outlier, ρ is still **−0.400** over the
remaining five, whose decline rates are all under 0.11. Something beyond abstention is contributing. One
hypothesis worth testing rather than asserting: conditional on acting, *what* a model attempts varies with
capability — a stronger model may attempt more precise or more ambitious edits that are likelier to fail a
literal-match executability check. At n=5 this is a direction to investigate, not a finding.

**Scope, stated because the magnitude is judge-specific.** The observational judge here asks a narrow
question: does the quoted `old` text appear in the file. Production tool feedback is broader — compile
errors, test failures, missing paths. The *mechanism* (an observation requires the model to have acted)
is general and applies to all of those. The *magnitude* of −0.657 is specific to this judge, and the paper
must say so rather than imply every implicit signal is inverted.

---

## C3 — The mean divergence hides the failure it was built to detect

**Status: measured.**

Mean divergence over the six pairs is **−0.048**, which reads as "the channels roughly agree". The
per-model view contains a +0.41. A summary statistic over models with different decline rates averages
two different biases and reports neither.

This also documents a real error made during development: at 6–11 observations per pair every divergence
was negative, and the conclusion recorded at the time was that implicit feedback is uniformly the stricter
channel. At 26–53 observations that reversed. The paper should carry this as a methodological point about
sample size in feedback-channel comparisons rather than bury it.

---

## C4 — Per-class routing did not beat the best single fixed model

**Status: measured but narrow. The claim most at risk.**

816 judged outcomes, 5-fold striped cross-validation, 61.83 held-out observations per (model, class) cell:

```
oracle 0.919   routed 0.839   fixed 0.904
regret 0.081   gain over fixed  -0.065
```

The routing rule picks `minimax-m2.7`; the oracle picks `qwen3.8-max` in both scored classes.

**Weakness:** two scored classes, one ecosystem, one task kind, one upstream. A negative result from a
narrow slice is a negative result about that slice. The paper must either widen it (`experiments.md` E2)
or scope the claim to the slice explicitly.

Falsified by: the gain turning positive once more classes are scored — which is the point of E2, and
should be run before writing the result up either way.

---

## C4b — Mid-session switching reaches its ceiling when capability structure exists

**Status: measured on a planted structure, held-out items, powered.**

C4 reports that per-class routing lost to the best fixed model on the live fleet. That is a measurement of
*single-turn* trials on a fleet whose top three models sat within 0.03 of each other. It says nothing
about the paper's actual subject — switching *within* a session as the work changes — because no
measurement in this project addressed it until now.

A deterministic stub upstream with a planted per-kind capability structure makes the question answerable
without upstream quota, and makes a null result interpretable: a benchmark that has never been shown to
find an effect cannot be evidence of absence.

Powered sweep, ~360 judged turns per arm, evaluated on a held-out half of the corpus:

| planted gap | auto | best fixed | gain | achievable headroom |
|---|---|---|---|---|
| 0.00 | 0.628 | 0.617 | +0.011 | 0.006 |
| 0.65 | 0.922 | 0.758 | **+0.164** | 0.164 |

At a large gap the router lands on 0.922 — exactly the ceiling a perfect per-kind router reaches —
capturing all of the available gain, with per-kind routing correct on 8 of 8 kinds. At zero gap the gain
is +0.011 against 0.006 of real headroom, which is the control behaving as a control must.

**What this licenses and what it does not.** It establishes that the mechanism works and that the
benchmark detects both the presence and the absence of an effect. It does *not* establish that real
fleets have such structure. The same sweep shows the gain is indistinguishable from zero at gaps below
about 0.1, and the live fleet's top three models were within 0.03. So the honest reading is: switching
pays when models genuinely differ on a kind of work, and the open question is whether they do.

**Three bugs had to be fixed before any of this was measurable**, and each is worth a sentence in the
paper because each is a way a router can compute the right answer and discard it:

1. The kind axis was read from the head of the request body, so every turn in a session inherited the
   kind of whichever turn last fit inside the scan window.
2. Knowledge domains accumulated across the transcript, and capability across domains is scored as a
   minimum — so a decisive 0.90-against-0.14 gap became an exact 0.05-against-0.05 tie.
3. The backoff chain put `*/*/kind/*` fifth, behind levels that drop the kind while keeping ecosystem.
   Those are dominated by whichever kind is most common in that ecosystem, so an architecture request
   read a debugging rate and routed to the debugger.

**Four measurement faults were found and fixed in building the sweep**, listed in C6 — including a
train/test leak that inflated an earlier version of this very result to +0.203, which is retracted.

---

## C5 — Accounting for declines is not free

**Status: partial as of 2026-08-11. Route 2 is implemented; its powered evaluation is still open.**

Two routes, neither clean:

1. **Treat a tools-offered turn with no call as an implicit failure.** Restores the missing observations,
   but in production prose is often correct, so it would manufacture failures for well-behaved models.
   Would need to separate "declined the task" from "answered the question", which is a judgement the
   channel was designed to avoid making.
2. **Carry decline rate alongside the implicit rate** so consumers can see the conditioning. Guesses at
   nothing and is cheap to compute, but leaves the correction to whoever reads it.

Route 2 is now implemented precisely because it adds no inference. Decline observations are nullable,
reported with their denominator beside implicit rates, and locked out of routing by test. The remaining
claim is empirical: measure whether that view removes the +0.41 and report the result — including if it
does not.

---

## C6 — Methodological contributions

**Status: implemented, and worth reporting because each came from a specific error.**

- **Per-channel evidence watermarks.** Prevents a replayed transcript manufacturing evidence from one
  observation. Discovered when a benchmark replaying byte-identical sessions stopped producing implicit
  rows — the watermark was right and the rig was wrong.
- **Minimum-per-arm power criterion.** Averaging observations per cell certified a cell at 6.00 when the
  oracle rested on one model's 2-of-3. The oracle is a maximum over arms, so power must be the minimum
  over arms.
- **Striped k-fold over a time split.** A 50/50 time split discarded half the data and scored `routed`
  and `fixed` on different samples — the same model scored 0.29 against its own 0.55.
- **A train/test leak in the switching benchmark.** The no-structure control reported a +0.203 gain where
  nothing was there to find: the stub decides success per (model, setup) and the session was evaluated on
  the setups the grind trained on, so the router scored by recalling items rather than learning kinds.
- **A race with the learning loop.** The session finished 53 seconds before the router's first
  learned-rate application, so every arm was scored against a router still running on declared facts.
- **An inflated ceiling.** "Best fixed arm per turn" is a maximum over arms per *item* and includes luck
  no policy can predict; it claimed 0.233 of headroom where the achievable headroom was 0.006.
- **Five retracted figures.** −0.127, −0.214, −0.027, one power figure, and the +0.203 above — each
  retracted after the measurement rather than the router turned out to be at fault. Reporting this is not throat-clearing:
  the paper's own headline is a negative result, and its credibility rests on showing the rig was
  audited rather than trusted.

---

## Explicitly not claimed

- That routing cannot beat a fixed model. Two classes in one ecosystem cannot support that.
- That implicit feedback is useless. The bias has a sign and a mechanism; that makes it correctable.
- Anything about cost per accepted patch. Every reachable upstream is a subscription, so the priced
  branch of the switch decision has never run against live traffic.
- Anything about the three-harness dialect handling. Implemented, but not evaluated here.
