# Paper — target venue and current state

**Target:** MLSys. Inference serving and routing are squarely in scope, and the community credits real
deployment measurement and negative results rather than treating them as failed positives.

**Framing:** a measurement paper. The claim is about a *feedback signal*, not about the router. coderoute
is the instrument that made the signal observable; it is not the contribution.

**Deadline:** not recorded here on purpose — check the current MLSys CFP rather than trusting a number
written down months earlier. The style files must come from the current year's CFP too; `main.tex`
assumes `mlsys.sty` sits alongside it and does not vendor a copy.

## The claim, in one paragraph

Routers for agentic LLM systems increasingly learn from *observational* feedback: whether the tool call a
model emitted actually executed. It is attractive because it needs no verifier, no human label and no
cooperation from the harness, so in production it is nearly all the evidence there is. It is also
selection-biased in a way that has not been reported: **feedback exists only when the model emitted a tool
call at all.** A model that declines — that answers in prose when a tool was required — produces no
observation, so its worst failures are invisible to the channel that is supposed to be watching it. The
conditioning is not missing-at-random, because declining *is* a capability failure, so the bias grows with
exactly the thing being measured.

## Why this is more than a bug report

The mechanism is analytic rather than empirical: an implicit observation requires a tool call by
construction, so the observed population is the non-declines. What the measurement supplies is the
magnitude, and the magnitude is not small — a 0.41 divergence on one model, in the direction that makes a
weak model look strong.

The connection that makes it a paper rather than an anecdote: this is missing-not-at-random feedback,
which implicit-feedback recommender systems and off-policy evaluation have studied for a decade. What is
new is the selection mechanism. In recsys the analyst does not observe what the user did not see; here the
*model under evaluation chooses whether to generate an observation about itself*, and it chooses to abstain
more often precisely when it is doing worse. See `related.md`.

## Honest state of the evidence

Not submittable yet, and `claims.md` records why per claim. The short version:

| | current | needed |
|---|---|---|
| upstreams | 1 (OpenCode Go) | ≥2, to separate a model effect from a vendor effect |
| models | 6 | more, and ideally overlapping across upstreams |
| scored classes | 2 | enough to claim the routing result generalises |
| task kinds | debug only | the corpus has 7; one is not a finding |
| ecosystems | k8s dominant | the corpus has many |
| decline-rate spread | 1 model carries the effect | more high-decline models, or the effect is one anecdote |

`experiments.md` is the plan that closes these. The routing negative result (−0.065) is the claim most at
risk from the narrowness: it is measured on two classes in one ecosystem.

## Files

- `outline.md` — section-by-section argument
- `claims.md` — every claim, its number, its `n`, and what would falsify it
- `related.md` — positioning, especially against the MNAR literature
- `experiments.md` — what must run before submission
- `main.tex` — MLSys skeleton
- `figures/export.py` — regenerates every table in the paper from the trace store, so no number is
  transcribed by hand

## A standing rule for this directory

This project has retracted four measured figures, each because a number was read past its power. Every
number that enters the paper arrives via `figures/export.py` with its `n` attached, and every claim in
`claims.md` names what would falsify it. A figure without an `n` next to it does not go in.
