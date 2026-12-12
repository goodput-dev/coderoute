# Experiments needed before submission

Ordered by what the paper cannot go without. Each says what it establishes and what result would be bad
news for the current draft — the second matters more, because a plan that cannot come out badly is not a
plan.

---

## E1 — Widen the decline-rate range (blocks C2)

**Why.** One model carries the effect. Six points with a single high-decline model support "this happens
and here is the mechanism", not "the bias scales with decline rate". The paper currently claims the former,
but a reviewer will ask for the latter.

**Do.** Grind the remaining OpenCode Go models — 20 are servable, 6 have been used — over the same class,
to at least 40 verifier observations each. Then plot divergence against decline rate.

**Bad news.** A high-decline model with a *negative* divergence would falsify the mechanism as stated and
send the paper back to the drawing board. This is the single most valuable experiment for that reason.

**Cost.** Roughly one model-day each at current pacing; parallel across models.

---

## E2 — Widen beyond one ecosystem and one task kind (blocks C4)

**Why.** The routing negative result rests on two scored classes, both `k8s/debug`. As written it is a
claim about k8s debugging, not about routing.

**Do.** Grind `aws/debug` (6 setups), `gcp/debug` (4), `web/debug` (3) to the same depth, then the
non-debug kinds the corpus already carries — architecture, review, documentation, testing, test
generation. Score with the same 5-fold striped CV and minimum-per-arm criterion.

**Bad news — and the likelier outcome than it looks.** The gain turning positive on wider classes would
mean the −0.065 was a slice artifact. That must be reported if it happens; the paper survives it, because
C1–C3 do not depend on C4. Better to find it now than in review.

---

## E3 — Implement decline accounting and measure whether it removes the bias (closes C5)

**Status (2026-08-11): measurement plumbing implemented; powered re-run pending.** Nullable decline
observations now survive both API dialects and streaming modes, migrate onto existing trace databases,
travel on measured model cards and learned-rate logs, and appear per `(model, class)` with their sample
count in `regret --agreement`. They do not alter routing: that would assume every prose answer failed.

**Why.** A paper that reports a bias and no remedy is weaker, and this remedy is cheap.

**Do next.** Re-run E1's comparison with this decline-aware view and report whether the +0.41 is
explained. Route 2 from `claims.md` C5 is now present in `regret --agreement`, learned-rate application,
and the router's capability-floor context.

**Bad news.** If reporting decline rate alongside does *not* let a consumer recover the verified ordering,
route 2 is insufficient and route 1 (with all its judgement problems) becomes necessary. Say so.

---

## E4 — Can the selection be randomised after all? (tests the strongest novelty claim)

**Why.** `related.md` claims this bias cannot be randomised away, unlike exposure bias in recsys. That is
the paper's sharpest claim and therefore the one to attack hardest before a reviewer does.

**Do.** Test `tool_choice: "required"` (and equivalents per dialect) as a forcing instrument on a sample
of turns where the model would otherwise decline. Two questions: does forcing produce a usable
observation, and is a forced call's outcome informative about the counterfactual free-choice turn?

**Either outcome is publishable.** If forcing works it is a propensity instrument and becomes a
contribution rather than a threat. If forced calls are systematically malformed — a model made to call a
tool it judged inapplicable — that is direct evidence for inestimability and strengthens the claim.

---

## E5 — Second upstream (blocks generalisation of everything)

**Why.** Every current number comes from one vendor. A vendor-side artifact — routing, quantisation,
serving configuration — is indistinguishable from a model effect with one upstream.

**Status (2026-08-13): partially unblocked on Hetzner; powered replication still open.** Hetzner's
authenticated catalogue exposed four models, all accepted the tool-capability probe, and a disjoint
train/held-out debug check exercised verifier-backed routing end to end. Empty evidence chose DeepSeek;
trained evidence chose GLM. `auto` scored 5/5, tying fixed GLM and DeepSeek; Kimi had 4 judged passes plus
one inconclusive, and Qwen scored 0/5 by declining every tool. No verifier labels were reported during
evaluation.

This closes the integration blocker, not the generalisation claim: five held-out items from one kind are
far below E1/E2 power, and Hetzner's variant ids do not establish identical weights/quantisation across
vendors. Replicate the powered agreement and multi-kind runs on this fleet, then use genuinely matched
weights on two vendors for the serving-control comparison.

---

## E6 — Re-derive every number through `figures/export.py`

**Why.** Four figures have been retracted in this project, each from the measurement rather than the
system. No number should reach the paper by hand.

**Do.** Every table in `main.tex` generated by the exporter, with `n` attached, from a database snapshot
committed by hash. Rerun end-to-end before submission and diff against the draft.

---

## Sequencing

E1 and E2 can run concurrently — different classes, same rig. E3 depends on E1's fuller picture. E4 is
independent and should start early, since a positive result there restructures the paper. E5 waits on a
credential. E6 is last and mechanical.

The honest read: E1 and E2 are each a few days of grinding, E4 is a day, E3 is a day of implementation.
The paper is roughly two weeks of measurement from being writable, assuming E1 and E2 do not overturn it —
and the plan is built so that finding out is fast.
