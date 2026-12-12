# Related work and positioning

The paper sits at the intersection of three literatures. The first two it borrows from; the third is where
it claims novelty.

## 1. LLM routing and model selection

Routing a request to one of several models by predicted quality and cost is well covered: cascade
approaches that escalate on low confidence, learned routers that predict which model suffices, and
benchmarks that compare routing policies offline on logged responses.

**What this paper does not contest.** It does not claim a better routing algorithm. Its routing result is
negative and narrow (`claims.md` C4).

**Where it differs.** Almost all of this work evaluates offline, on datasets where a ground-truth quality
label exists for *every* model on *every* item — a fully observed matrix. That design assumption is what
makes the bias reported here invisible: an offline benchmark never has missing feedback, because the
labels were collected independently of what the model chose to do. The bias appears only when feedback is
harvested from a running agentic loop, which is how deployed routers actually learn.

To position against: routing work that specifically claims to learn online from production traffic.
Those systems have this problem; the paper should identify which of them harvest tool-execution signals
and say so precisely rather than in general.

## 2. Bandits with switching costs

Mid-session model switching is a bandit problem with a switching cost, and the cost here is concrete: a
switch discards a warm prompt-cache prefix, so it is paid in one uncached prefill. The block/batched
commitment result — commit for a run of pulls, re-evaluate at boundaries — maps onto prefix economics,
where the block is the natural amortisation unit.

Relevant to a design decision worth one paragraph: UCB over Thompson sampling, chosen for determinism. A
router that picks differently on identical input cannot be debugged, and TS requires the seed and the draw
to be logged on every decision to be auditable at all. This is a systems argument rather than a regret
argument, which is why it belongs at MLSys.

## 3. Missing-not-at-random feedback — the novelty claim

This is the closest literature and the one to engage seriously.

Implicit-feedback recommender systems have studied exactly this shape for over a decade: clicks are
observed only for items that were shown, exposure correlates with the quality estimate, and naive
estimates on observed feedback are biased. The standard remedies — inverse-propensity weighting,
doubly-robust estimators, modelling the exposure mechanism — all require an exposure model. Off-policy
evaluation from logged bandit feedback has the same structure with the logging policy in place of
exposure.

**The claim to novelty is the selection mechanism, and it should be stated narrowly.**

In recsys, exposure is chosen by *the system* — a ranker, a slate, a UI position — and is therefore
loggable, and in principle randomisable. That is what makes propensities estimable at all.

Here, the decision to generate an observation is made by *the model being evaluated*. It emits a tool call
or it does not, and if it does not there is nothing to observe. Three consequences that the recsys
machinery does not directly cover:

1. **The propensity is the treatment.** Declining is not a neutral gate on observation; it is itself the
   capability failure being measured. Exposure in recsys is a nuisance parameter. Here it is the outcome.
2. **It cannot be randomised.** The usual escape — randomise exposure on a small traffic slice to estimate
   propensities — has no analogue. There is no intervention that makes a model call a tool it decided not
   to call, short of changing the request, which changes the item.
3. **The bias direction is adversarial to the router's purpose.** A model that abstains more looks better,
   so a router learning from this signal drifts toward models that decline — the opposite of what an
   agentic deployment wants.

Point 2 is the strongest claim and also the one most likely to be challenged. The paper should look hard
for counterexamples — prompt-level interventions that force a tool call, or treating tool-choice forcing
(`tool_choice: required`) as a randomisation instrument. If forcing works, that is a *contribution*, not a
threat: it would be the propensity estimate the recsys literature needs. Worth trying before claiming
inestimability. Added as `experiments.md` E4.

## 4. Adjacent, cite but do not lean on

- Prompt-cache economics and prefix reuse in serving systems: motivates why switching costs are real, and
  supplies the units the switch decision is expressed in on subscription upstreams.
- Agentic benchmarks for code: the corpus here is a means, not a contribution, and the paper should say
  so rather than invite comparison.
- Evaluation-harness reliability work: supports C6, that measurement rigs are a common source of reported
  gains.

## Positioning sentence

> Deployed LLM routers increasingly learn from whether a model's tool call executed, because that signal
> needs no verifier and no human. We show that signal is missing-not-at-random with the model's own
> abstention as the selection mechanism, that the resulting bias reaches 0.41 in the direction that makes
> a weak model look strong, and that unlike the exposure bias studied in recommender systems this one
> cannot obviously be randomised away.
