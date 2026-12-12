# Outline

Working title:

> **Your Router Cannot See What the Model Declined to Do: Selection Bias in Observational Feedback for
> Agentic LLM Routing**

Alternative, less pointed: *Missing-Not-at-Random Feedback in Agentic LLM Routing*.

MLSys length: ~10 pages excluding references and appendices. Budget below is in pages.

---

## 1. Introduction (1.25)

The setup: a router in front of several models must learn which model suits which work. Verified labels
are expensive and rare; observational feedback — did the tool call execute — is free and abundant, needs
no verifier, no human, and no cooperation from the harness. So deployed routers learn from it, and in
production it is nearly all the evidence there is.

The finding, stated immediately: that signal exists only when the model emitted a tool call. A model that
declines produces nothing to observe, and declining is itself a capability failure. The channel is blind
exactly where the model is worst.

Lead with the number and the identity that explains it: implicit 0.96 against verified 0.55 for one model,
whose implicit sample size is *exactly* its non-declines because all 21 of its verified failures were
declines.

Contributions, stated at the size they are:
1. The mechanism (analytic) and its magnitude (measured, six models, one class).
2. Evidence that summarising across models hides it — the mean divergence is −0.048.
3. A negative routing result on the same instrument, scoped to its slice.
4. Measurement practice that produced four retractions before it stabilised.

## 2. Background (1)

Agentic loops and where feedback appears. Why prompt-cache prefixes make mid-session switching costly, and
why on subscription upstreams that cost is one uncached prefill rather than money — this is what lets the
paper talk about switching cost without talking about price.

The two channels: verified (a reporter states an outcome) and observational (read the next turn's tool
results). Why they must never be pooled: implicit arrives in far greater volume and says something much
weaker, so pooling lets the weak swamp the strong.

## 3. The bias (2) — the core

3.1 Analytic statement. An implicit observation requires a tool call, so the observed population is the
non-declines. Present as a short derivation, not prose.

3.2 Why it is not missing-at-random. Declining is a capability failure, so the selection indicator is a
function of the outcome being estimated.

3.3 Why the obvious fix is wrong in general. Recording "no tool call" as failure punishes prose answers
that are correct — which in production is common. This is the paragraph that earns the paper's remedy
section.

3.4 Direction of harm. A router learning from this drifts toward models that abstain, which is precisely
opposite to what an agentic deployment wants. State plainly that this is the reason it matters for
systems and not only for statistics.

## 4. Instrument (1.25)

coderoute, described only as far as needed to trust the numbers: proxy in front of multiple upstreams,
byte-preserving forwarding, per-request class derivation, two evidence channels kept separate, per-channel
watermarks.

The benchmark: corpus of setups across ecosystems and task kinds, each with a trap — a plausible wrong
answer — so that a decline and a wrong answer are distinguishable from a correct one.

Threats the instrument itself introduced, and how they were closed. This is short but must be here; see
§7.

## 5. Measurements (2.5)

5.1 **Divergence by model** (Table 1) with decline rate alongside. The +0.41, and the identity that
explains it.

5.2 **The mean hides it** (§C3). Include the sample-size reversal: at 6–11 observations per pair every
divergence was negative and the opposite conclusion was recorded at the time. Presented as a finding about
measuring feedback channels, not as a confession.

5.3 **Routing regret** (Table 2). 816 outcomes, 5-fold striped CV, 61.83 held-out per cell.
`gain over fixed = −0.065`. Scoped explicitly to two classes in one ecosystem — the scoping sentence goes
in the caption, not only the text.

5.4 **Remedy** (E3), if it lands in time: decline rate carried alongside the implicit rate, and whether it
recovers the verified ordering.

## 6. What we could not establish (0.75)

A real section, not a disclaimer paragraph. One upstream, so vendor and model effects are confounded. Two
scored classes. One task kind. Cost per accepted patch never measured live, because every reachable
upstream is a subscription. Six models, one of which carries the effect.

Reviewers will find these. Finding them first is cheaper and more convincing.

## 7. Measurement practice (0.75)

Four retracted figures and what each taught: averaging power per cell when the oracle is a maximum over
arms; a time split that scored `routed` and `fixed` on different samples; thin per-class evidence
outranking well-evidenced rollups; a stale release binary diagnosed three times as a logic bug.

Argued as a contribution: a paper whose headline is a negative result stands on whether its rig was
audited, and this is the audit.

## 8. Related work (0.75)

Per `related.md`. The weight goes on MNAR feedback in recommender systems and off-policy evaluation, and
on the one distinction being claimed: the selection mechanism is the evaluated model's own abstention,
which is the treatment rather than a nuisance, and has no obvious randomisation.

## 9. Conclusion (0.25)

---

## Figures and tables

- **Table 1** — divergence and decline rate per model, with `n` per cell. The paper's centre.
- **Figure 1** — divergence against decline rate, six points. Honest scatter; do not fit a line through
  one outlier.
- **Table 2** — regret: oracle / routed / fixed per class, with held-out `n`.
- **Figure 2** — the sample-size reversal: mean divergence and per-model spread at increasing `n`,
  showing the sign flip at the model level while the mean converges toward zero.

Figure 2 is the one a reader will remember, and it is the argument for reporting per-arm rather than
aggregate agreement. Worth building even though it costs a re-run at intermediate sample sizes.

## Artifact

coderoute, the corpus, the exporter and the trace database. MLSys takes artifacts seriously and every
number here is reproducible from a database snapshot, so this should be claimed.
