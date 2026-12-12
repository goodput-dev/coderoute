//! Route selection.
//!
//! Two stages, kept strictly apart:
//!
//! 1. **Feasibility** — hard constraints. Failing one means the model *cannot* serve
//!    the request, and the reason is recorded.
//! 2. **Preference** — ordering among the feasible.
//!
//! Separating them is what lets a rejection be explained precisely instead of
//! vanishing into a score.
//!
//! ## Why preference is lexicographic rather than a cost minimum
//!
//! Ollama Cloud publishes no per-token pricing, because it bills by subscription. So
//! `E[cost | m]` cannot compare an Ollama route against an OpenRouter one — the two
//! are not the same kind of number, and a defaulted zero would make every Ollama
//! model look free and win every comparison.
//!
//! The shape that *is* well defined: prefer the subscription upstream while it is
//! feasible, and fall through to the metered one otherwise. That is what
//! [`Preference`] encodes. `docs/routing.md` records the alternative (two-currency
//! scoring with an operator-set exchange rate) and why this one was chosen first.
//!
//! Expected-cost scoring, switch hysteresis, and the learned policy arrive in M4/M5.
//! This module is the prior they warm-start from, not a placeholder.

use coderoute_core::{
    Candidate, Constraints, Decision, ModelCard, ModelId, RejectReason, RequestId, SessionKey,
    SwitchArithmetic, decision::PolicySource,
};

/// Ordering among feasible models.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Preference {
    /// Subscription upstreams first, then metered ones. The M2 default.
    ///
    /// "Subscription" is inferred from absent pricing, which is exactly what
    /// `Pricing::known == false` means for Ollama Cloud.
    #[default]
    SubscriptionFirst,
    /// Cheapest known price first. Only meaningful among models that publish rates —
    /// unpriced models sort last rather than first, because unknown is not free.
    CheapestKnown,
    /// Largest declared context window first. Useful when a request barely fits.
    WidestContext,
}

/// What a session already has warm.
///
/// Present only on a recognised continuation. Its absence is the honest signal that
/// this is a first turn and there is nothing to switch *from*.
#[derive(Clone, Debug)]
pub struct Incumbent {
    /// The incumbent has failed repeatedly on **this** session.
    ///
    /// Carried on the incumbent rather than looked up, because it is a fact about the session and the
    /// router should not be reaching into the session store mid-decision. See
    /// `coderoute_store::SessionState::incumbent_is_failing` for why a run of failures here outranks any
    /// global success rate.
    pub failing_here: bool,
    pub model: ModelId,
    /// Cacheable prefix size in tokens — the quantity a switch penalty is priced on.
    pub prefix_tokens: u32,
    /// Turns the session is expected to have left.
    pub expected_remaining_turns: f64,
}

/// Price a stay-or-switch decision.
///
/// The arithmetic behind `docs/cache-economics.md`, with the measured figures as the
/// worked example: a 37,805-token prefix at 1-hour TTL makes a $5→$1/MTok move cost
/// **4× more** on the switching turn and take ~3.75 turns to repay.
///
/// Returns `None` when the comparison is not meaningful — either model unpriced, or no
/// cacheable prefix. That is deliberately distinct from "switching is free": a
/// subscription upstream has no per-token rate, so there is no USD arithmetic to do,
/// and the caller falls back to preferring the incumbent (which is also the
/// cache-preserving choice).
pub fn switch_arithmetic(
    incumbent_card: &ModelCard,
    challenger: &ModelCard,
    incumbent: &Incumbent,
    class: &str,
    domains: &[String],
) -> Option<SwitchArithmetic> {
    if incumbent_card.id == challenger.id {
        return None; // not a switch
    }
    let prefix = incumbent.prefix_tokens;

    // Unknown pricing no longer aborts the comparison, and this is the change that makes mid-session
    // switching possible at all. It used to return `None` here, and the caller's `None` branch held the
    // incumbent — so with **no Ollama Cloud model publishing pricing**, every switch on the entire
    // reachable fleet was refused before capability was considered.
    //
    // Unknown price is not unknown capability. Where prices exist the money terms below are real; where
    // they do not they are zero, and the capability comparison carries the decision on its own.
    let priced = incumbent_card.pricing_is_known() && challenger.pricing_is_known();
    // A prefix below the model's minimum never cached, so there is nothing to forfeit and nothing to
    // charge for switching.
    let warm = prefix > 0 && incumbent_card.prefix_is_cacheable(prefix);

    let (stay, switch, saving_per_turn) = if priced && warm {
        let stay = incumbent_card.cache_read_cost(prefix);
        // The switching turn pays a cache *write* on the challenger, which is the whole asymmetry:
        // 1.25× input price at 5-minute TTL, 2× at one hour, against 0.1× for a read on the incumbent.
        let switch = challenger.cache_write_cost(prefix);
        (stay, switch, stay - challenger.cache_read_cost(prefix))
    } else {
        (0.0, 0.0, 0.0)
    };

    let payback = if saving_per_turn > 0.0 {
        ((switch - stay) / saving_per_turn).max(0.0)
    } else {
        f64::INFINITY
    };

    Some(SwitchArithmetic {
        incumbent: incumbent_card.id.clone(),
        prefix_tokens: prefix,
        expected_cache_read_tokens: if warm { prefix } else { 0 },
        stay_cost_usd: stay,
        switch_cost_usd: switch,
        saving_per_turn_usd: saving_per_turn,
        payback_turns: payback,
        expected_remaining_turns: incumbent.expected_remaining_turns,
        incumbent_success: success_for(incumbent_card, class, domains),
        challenger_success: success_for(challenger, class, domains),
        required_gain: required_capability_gain(prefix, warm, incumbent.expected_remaining_turns),
        incumbent_failing_here: incumbent.failing_here,
        switched: false,
    })
}

/// How much better a challenger must be, on this turn's class, to justify forfeiting a warm prefix.
///
/// ## Why a margin at all
///
/// Under a subscription a cache write costs no money, so the money arithmetic above is all zeros and
/// cannot restrain anything. That does **not** make switching free: it costs one uncached prefill, which
/// the user waits for and which consumes the subscription's throughput. Re-deciding every turn on a
/// hair's-breadth difference would thrash the upstream prefix cache, which `docs/cache-economics.md`
/// shows can cost more than a fixed model.
///
/// So the restraint is expressed in the units that exist without prices: a capability gain. A bigger warm
/// prefix means a more expensive prefill, so it demands a bigger gain.
///
/// ## Why it shrinks as the session lengthens
///
/// A prefill is paid once and amortised over every remaining turn. A session with forty turns left has
/// forty turns to recover it; one with two has two. So switching should get **easier** as a session runs
/// on, which is the case that matters most — long sessions are where the work changes character.
fn required_capability_gain(prefix_tokens: u32, warm: bool, expected_remaining_turns: f64) -> f32 {
    if !warm {
        // Nothing to forfeit. A first turn, or a prefix too short to have cached: switch on any
        // improvement at all.
        return 0.0;
    }
    // Scaled by prefix size against a reference of 32k tokens, which is roughly a large Claude Code
    // preamble — so a typical agentic session sits near the full margin and a small one well below it.
    let size = (f64::from(prefix_tokens) / 32_768.0).clamp(0.0, 1.0);
    let amortised = size * (BASE_SWITCH_MARGIN / expected_remaining_turns.max(1.0));
    (amortised as f32).clamp(0.0, BASE_SWITCH_MARGIN as f32)
}

/// The capability gain a full-sized warm prefix demands on a one-turn horizon.
///
/// Fifteen points. Chosen so that a genuine capability difference — the kind the corpus shows between
/// models on the same ecosystem, where spreads of 0.4 and more are routine — clears it easily, while
/// noise between two similar models does not. On a long session the amortised margin falls well below
/// this, which is the intent.
const BASE_SWITCH_MARGIN: f64 = 0.15;

/// What the caller needs routed.
#[derive(Clone, Debug)]
pub struct RouteRequest<'a> {
    pub request_id: RequestId,
    pub session: SessionKey,
    /// The model string the client sent, verbatim.
    pub requested_model: &'a str,
    pub constraints: Constraints,
    /// Models already tried and failed on this request, excluded from selection.
    pub failed: &'a [String],
    pub preference: Preference,
    /// Which policy chooses among feasible models.
    ///
    /// Defaults to `Rules` — greedy, always the best-known model. `Ucb` adds an exploration bonus sized by
    /// how little is known about each arm. This field previously existed on the config and was read by
    /// nothing, so the policy a deployment thought it had ran the same either way.
    pub policy: coderoute_core::config::RouterPolicy,
    /// Minimum health for a model to stay feasible.
    pub health_floor: f32,
    /// Tokens the provider adds that never appear in the request body.
    pub provider_overhead_tokens: u32,
    /// Task class, for per-class success prediction.
    ///
    /// A model good at a one-line fix may be poor at a multi-file refactor; a single pooled rate
    /// averages them into a number describing neither. `unclassified` when the caller has not said.
    pub task_class: &'a str,
    /// One class key per knowledge domain the request draws on, strongest first.
    ///
    /// `task_class` is the primary and keys the learning bucket. This is the full set, and it is what
    /// scoring uses: capability across domains is conjunctive, so a request needing AWS *and* Kubernetes
    /// is only as likely to succeed as the model's weaker domain. Empty means no recognised domain, and
    /// scoring falls back to `task_class` alone.
    pub domain_classes: &'a [String],
    /// Upstreams that currently have a usable credential.
    ///
    /// A model on any other upstream is rejected with `UpstreamUnavailable`. Empty means "assume
    /// everything is reachable", which keeps existing callers and tests working — but the request
    /// path passes the real set, because a catalogue can now contain models whose prices are public
    /// and whose inference is not.
    pub usable_upstreams: &'a [coderoute_core::Upstream],
    /// What this session already has warm, if it is a recognised continuation.
    pub incumbent: Option<Incumbent>,
    /// Honour cache-driven switch hysteresis.
    ///
    /// Switchable so the bench can measure the harm of routing every step
    /// independently — which thrashes the upstream cache and can cost more than a
    /// fixed model.
    pub switch_hysteresis: bool,
}

/// Evaluate one model against the hard constraints.
///
/// Reads **declared** facts only. A model with a poor measured record stays feasible
/// and becomes expensive; it never becomes invisible. Conflating the two would remove
/// models from consideration in a way no trace would show.
pub fn feasibility(card: &ModelCard, req: &RouteRequest<'_>) -> Option<RejectReason> {
    if req.failed.iter().any(|f| f == card.id.as_str()) {
        return Some(RejectReason::AlreadyFailed);
    }

    // Checked early: a model we cannot reach is not a candidate, however cheap or capable. An
    // empty list means the caller has not told us, so nothing is filtered.
    if !req.usable_upstreams.is_empty() && !req.usable_upstreams.contains(&card.upstream) {
        return Some(RejectReason::UpstreamUnavailable {
            upstream: card.upstream,
        });
    }

    // Corrected against *this* card's measured residual before being compared with
    // *this* card's window. A structural estimate is model-agnostic; what fits in a
    // context window is not.
    let mut constraints = req.constraints.clone();
    constraints.estimated_input_tokens = card.correct_estimate(constraints.estimated_input_tokens);
    let needed = constraints.total_context_needed(req.provider_overhead_tokens);
    // A zero window means "never learned", not "zero capacity". Excluding those
    // would quietly shrink the candidate set with nothing in the trace to show it.
    if card.declared.context_window > 0 && needed > card.declared.context_window {
        return Some(RejectReason::ContextTooSmall {
            needed,
            window: card.declared.context_window,
        });
    }

    if card.declared.max_output_tokens > 0
        && req.constraints.reserved_output_tokens > card.declared.max_output_tokens
    {
        return Some(RejectReason::OutputTooSmall {
            needed: req.constraints.reserved_output_tokens,
            max: card.declared.max_output_tokens,
        });
    }

    for cap in &req.constraints.required {
        if !card.declares(*cap) {
            return Some(RejectReason::MissingCapability { capability: *cap });
        }
    }

    // Fails closed: `DataPolicy::Unknown` does not satisfy a ZDR requirement, so a
    // provider whose policy was never established cannot serve such a tenant.
    if req.constraints.zdr_required && !card.declared.data_policy.satisfies_zdr() {
        return Some(RejectReason::DataPolicy {
            policy: card.declared.data_policy,
        });
    }

    if card.health < req.health_floor {
        return Some(RejectReason::Unhealthy {
            health: card.health,
            floor: req.health_floor,
        });
    }

    None
}

/// Choose a model, recording every candidate and every rejection reason.
///
/// An explicit `requested_model` that resolves is honoured — a client naming a model
/// is stating a requirement, not offering a hint. Only `auto` hands over the choice.
///
/// On failure returns the full candidate list with reasons, so the caller can explain
/// precisely why nothing was usable.
pub fn select(
    pool: &[ModelCard],
    resolved: Option<&ModelCard>,
    req: &RouteRequest<'_>,
) -> std::result::Result<Decision, Vec<Candidate>> {
    // An explicit model still has to be feasible: silently substituting one the
    // client did not ask for would be worse than refusing.
    if let Some(card) = resolved {
        return match feasibility(card, req) {
            None => Ok(decision(
                card,
                vec![Candidate::feasible(card.id.clone(), 0.0, 1.0)],
                format!("client requested {} explicitly", card.id),
                PolicySource::Pinned,
                req,
            )),
            Some(reason) => Err(vec![Candidate::rejected(card.id.clone(), reason)]),
        };
    }

    let mut feasible: Vec<&ModelCard> = Vec::new();
    let mut candidates: Vec<Candidate> = Vec::new();

    for card in pool {
        match feasibility(card, req) {
            None => {
                feasible.push(card);
                candidates.push(Candidate::feasible(card.id.clone(), 0.0, 1.0));
            }
            Some(reason) => candidates.push(Candidate::rejected(card.id.clone(), reason)),
        }
    }

    if feasible.is_empty() {
        return Err(candidates);
    }

    sort_by_preference(
        &mut feasible,
        req.preference,
        req.task_class,
        req.domain_classes,
    );
    let mut chosen = feasible[0];
    let mut switch: Option<SwitchArithmetic> = None;
    let mut policy = PolicySource::Rules;

    // --- exploration ----------------------------------------------------------
    //
    // Applied after preference has ordered the feasible set, so it can only move the choice *within*
    // what is already allowed: feasibility stays hard, and an infeasible model can never be explored.
    //
    // Only on a first turn. Mid-session, an exploratory pick would forfeit a warm prefix to test
    // something the switch arithmetic did not ask for — and that arithmetic already has a capability
    // margin for exactly this reason. Exploration is free at the start of a session and expensive later,
    // so it happens at the start.
    if req.policy.explores()
        && req.incumbent.is_none()
        && let Some(explored) = ucb_pick(&feasible, req.task_class)
        && explored.id != chosen.id
    {
        policy = PolicySource::Bandit;
        chosen = explored;
    }

    // --- switch hysteresis ----------------------------------------------------
    //
    // Preference alone would re-pick a model every turn. On a session with a warm
    // prefix that is actively harmful: the challenger pays a cache *write* while the
    // incumbent would only pay a read. So a challenger has to clear the bar of
    // repaying that write inside the session's expected remaining life.
    if req.switch_hysteresis {
        if let Some(inc) = &req.incumbent {
            let incumbent_still_feasible = feasible.iter().any(|c| c.id == inc.model);

            // The incumbent is failing on *this* session, so its class-wide rate does not describe it
            // here. Preference ranks on that rate, so a model with an excellent average can be chosen
            // again on the very turn after it failed three times — which is how a session gets stuck.
            //
            // Handled before the arithmetic rather than inside it, because the arithmetic is only
            // consulted when preference has *already* moved. When the failing incumbent is still the
            // preferred pick, nothing downstream would ever look.
            //
            // Falls through when there is no alternative: leaving the only feasible model would refuse
            // the request, which is worse than a turn on a model that is struggling.
            if incumbent_still_feasible && chosen.id == inc.model && inc.failing_here {
                if let Some(alternative) = feasible.iter().find(|c| c.id != inc.model).copied() {
                    chosen = alternative;
                }
            }

            if incumbent_still_feasible && chosen.id != inc.model {
                let incumbent_card = feasible
                    .iter()
                    .find(|c| c.id == inc.model)
                    .copied()
                    .expect("checked feasible above");

                match switch_arithmetic(
                    incumbent_card,
                    chosen,
                    inc,
                    req.task_class,
                    req.domain_classes,
                ) {
                    Some(mut arithmetic) => {
                        if arithmetic.is_justified() {
                            arithmetic.switched = true;
                            switch = Some(arithmetic);
                        } else {
                            // Staying is cheaper over the session's remaining life.
                            chosen = incumbent_card;
                            policy = PolicySource::Sticky;
                            switch = Some(arithmetic);
                        }
                    }
                    None => {
                        // Only reachable when the two models are the same, which the branch above
                        // already excluded — so this is unreachable in practice and holding the
                        // incumbent is the correct degenerate answer.
                        //
                        // It used to be reached whenever pricing was unknown, and holding the incumbent
                        // there was the second blocker on mid-session switching: with no Ollama Cloud
                        // model publishing pricing, every switch on the reachable fleet landed here and
                        // was refused before capability was considered. The comment called that "the
                        // cache-preserving choice and the honest one". It was neither, once the objective
                        // includes success.
                        chosen = incumbent_card;
                        policy = PolicySource::Sticky;
                    }
                }
            } else if incumbent_still_feasible {
                // Preference already agrees with the incumbent.
                policy = PolicySource::Sticky;
            }
        }
    }

    // The rationale names the term that actually decided, which is what makes the choice auditable.
    // It used to report payback arithmetic for every switch, so a capability-driven switch read
    // "repays in inf turns" — a price framing on a decision no price was involved in.
    let rationale = if policy == PolicySource::Sticky {
        match &switch {
            Some(a) if a.challenger_success > a.incumbent_success => format!(
                "held incumbent {}: the challenger is {:.2} better on this class but the {}-token \
                 warm prefix demands {:.2} with ~{:.0} turns left",
                a.incumbent,
                a.challenger_success - a.incumbent_success,
                a.prefix_tokens,
                a.required_gain,
                a.expected_remaining_turns
            ),
            Some(a) => format!(
                "held incumbent {}: switching costs ${:.4} vs ${:.4} to stay and would take {:.1} \
                 turns to repay, with ~{:.0} expected",
                a.incumbent,
                a.switch_cost_usd,
                a.stay_cost_usd,
                a.payback_turns,
                a.expected_remaining_turns
            ),
            None => format!("held incumbent {}", chosen.id),
        }
    } else if let Some(a) = &switch {
        use coderoute_core::decision::SwitchReason;
        match a.reason() {
            SwitchReason::SessionEvidence => format!(
                "switched to {}: incumbent {} failed repeatedly on this session, so its class rate of \
                 {:.2} does not describe it here",
                chosen.id, a.incumbent, a.incumbent_success
            ),
            SwitchReason::Capability => format!(
                "switched to {}: {:.2} better than {} on this class ({:.2} vs {:.2}), clearing the \
                 {:.2} the {}-token warm prefix demands",
                chosen.id,
                a.challenger_success - a.incumbent_success,
                a.incumbent,
                a.challenger_success,
                a.incumbent_success,
                a.required_gain,
                a.prefix_tokens
            ),
            SwitchReason::Price => format!(
                "switched to {}: repays in {:.1} turns with ~{:.0} expected",
                chosen.id, a.payback_turns, a.expected_remaining_turns
            ),
            SwitchReason::Held => format!("switched to {}", chosen.id),
        }
    } else {
        match req.preference {
            Preference::SubscriptionFirst if !chosen.pricing_is_known() => format!(
                "subscription upstream preferred while feasible ({} of {} feasible)",
                feasible.len(),
                candidates.len()
            ),
            Preference::SubscriptionFirst => format!(
                "no feasible subscription route; cheapest metered of {} feasible",
                feasible.len()
            ),
            Preference::CheapestKnown => format!("cheapest of {} feasible", feasible.len()),
            Preference::WidestContext => format!("widest context of {} feasible", feasible.len()),
        }
    };

    let mut d = decision(chosen, candidates, rationale, policy, req);
    d.switch = switch;
    Ok(d)
}

/// The arm with the highest upper confidence bound, or `None` when nothing is known about any of them.
///
/// `argmax(rate + c·√(ln N / n))`. The bonus is wide for an arm tried rarely and collapses as evidence
/// accumulates, so this explores what is *uncertain* rather than what looks bad — a model at 0/50 has a
/// tight interval and is essentially never chosen, while one with three observations is.
///
/// Deterministic, which is the reason it is UCB and not Thompson sampling: the standing rule here is that
/// a router picking differently on identical input cannot be debugged. Same catalogue, same class, same
/// choice, with no seed to record and no draw to reproduce.
///
/// `None` when no arm has any evidence at all. Exploration between arms that are all equally unknown is
/// not exploration, it is a coin toss, and preference's deterministic order is a better answer than that.
fn ucb_pick<'a>(feasible: &[&'a ModelCard], class: &str) -> Option<&'a ModelCard> {
    let rates: Vec<Option<coderoute_core::model::ClassRate>> =
        feasible.iter().map(|c| c.class_rate(class)).collect();
    let total: u32 = rates.iter().filter_map(|r| r.map(|r| r.observations)).sum();
    if total == 0 {
        return None;
    }

    feasible
        .iter()
        .zip(&rates)
        .map(|(card, rate)| {
            // An arm with no evidence for this class scores the prior rate plus the full bonus: never
            // having been tried is the state exploration exists to resolve, so it must be attractive
            // rather than invisible.
            let (rate, observations) = match rate {
                Some(r) => (f64::from(r.rate), r.observations),
                None => (f64::from(coderoute_core::model::UNPROVEN_SUCCESS), 0),
            };
            let bonus = coderoute_core::model::ClassRate::new(0.0, observations)
                .exploration_bonus(total, UCB_EXPLORATION);
            (*card, rate + bonus)
        })
        // Ties break on model id so the choice is reproducible, matching every other tie-break here.
        .max_by(|a, b| {
            a.1.total_cmp(&b.1)
                .then_with(|| b.0.id.as_str().cmp(a.0.id.as_str()))
        })
        .map(|(card, _)| card)
}

/// How much the bonus is worth relative to the rate itself.
///
/// `c = 0.5`, deliberately below the textbook `√2 ≈ 1.41`. That constant is derived for bandits whose
/// regret is measured in foregone reward; here a wrong pull buys a *failed patch* and a forfeited prefix,
/// which is a far worse outcome than a slightly lower score. At 0.5 an arm with three observations carries
/// a bonus of roughly 0.2 — enough to be tried ahead of a marginally better-looking arm, not enough to
/// displace one that is clearly better.
const UCB_EXPLORATION: f64 = 0.5;

/// A model's predicted success for a request, across every domain it draws on.
///
/// Falls back to the primary class when no domain was recognised, so a request the vocabulary does not
/// cover is scored as it was before rather than not at all.
fn success_for(card: &ModelCard, class: &str, domains: &[String]) -> f32 {
    if domains.is_empty() {
        card.predicted_success(class, MIN_SAMPLES_FOR_CAPABILITY)
    } else {
        card.predicted_success_across(domains, MIN_SAMPLES_FOR_CAPABILITY)
    }
}

fn sort_by_preference(
    feasible: &mut [&ModelCard],
    preference: Preference,
    class: &str,
    domains: &[String],
) {
    match preference {
        Preference::SubscriptionFirst => feasible.sort_by(|a, b| {
            // Unpriced (subscription) first, then by price among the metered. Ties
            // break on id so the choice is deterministic — a router that picks
            // differently on identical input cannot be debugged.
            a.pricing_is_known()
                .cmp(&b.pricing_is_known())
                .then_with(|| cmp_price(a, b, class, domains))
                .then_with(|| a.id.as_str().cmp(b.id.as_str()))
        }),
        Preference::CheapestKnown => feasible.sort_by(|a, b| {
            // Two groups sort last, for different reasons.
            //
            // *Unpriced* (subscription) because unknown is not free, and a cost-ordered list must
            // not be led by models whose cost nobody knows.
            //
            // *Free tier* because $0.000000 is a different product, not a bargain: OpenRouter's
            // free models carry their own rate limits, retention terms and no availability
            // commitment. Ranked on price they win every request, and a router that selects them
            // for everything gets throttled into uselessness — having optimised exactly the number
            // it was given. Preferring a real metered model at a real price is the whole difference
            // between cost-per-token and cost-per-accepted-patch.
            b.declared
                .pricing
                .comparable_on_cost()
                .cmp(&a.declared.pricing.comparable_on_cost())
                .then_with(|| cmp_price(a, b, class, domains))
                .then_with(|| a.id.as_str().cmp(b.id.as_str()))
        }),
        Preference::WidestContext => feasible.sort_by(|a, b| {
            b.declared
                .context_window
                .cmp(&a.declared.context_window)
                .then_with(|| a.id.as_str().cmp(b.id.as_str()))
        }),
    }
}

/// Minimum observations before a model's measured capability is trusted.
///
/// One malformed tool call is not evidence. Acting on a single sample would let a transient upstream
/// hiccup exile a good model from the catalogue.
pub const MIN_SAMPLES_FOR_CAPABILITY: u64 = 5;

/// Order two models by the routing objective, `E[cost] / P̂(success)`.
///
/// Two regimes, because the objective degenerates when cost carries no information.
///
/// **Both comparable on cost** — rank by `price / P̂(success)`, ascending. Without the denominator
/// `cheapest-known` prefers a model 200x cheaper even if it cannot form a tool call, and a model
/// that cannot participate is infinitely more expensive per accepted patch than one that can.
///
/// **Otherwise** — rank by `P̂(success)` alone, descending. This case is not an edge case: a
/// subscription upstream publishes no per-token rate, so `input_per_mtok` is `0.0`, and
/// `0.0 / 0.95` equals `0.0 / 0.17` exactly. Dividing would make **learning mathematically inert
/// for every subscription model** — every reported outcome teaching the router something it could
/// not act on. Since cost cannot discriminate, success is the only axis carrying information, and
/// maximising it is what the objective reduces to.
fn cmp_price(a: &ModelCard, b: &ModelCard, class: &str, domains: &[String]) -> std::cmp::Ordering {
    let (sa, sb) = (success_of(a, class, domains), success_of(b, class, domains));
    if a.declared.pricing.comparable_on_cost() && b.declared.pricing.comparable_on_cost() {
        return (a.declared.pricing.input_per_mtok / sa)
            .total_cmp(&(b.declared.pricing.input_per_mtok / sb));
    }
    // Descending: higher predicted success sorts first.
    sb.total_cmp(&sa)
}

fn success_of(card: &ModelCard, class: &str, domains: &[String]) -> f64 {
    f64::from(success_for(card, class, domains)).max(0.05)
}

/// The objective's value for one model.
///
/// Test-only for now: `cmp_price` computes the comparison directly rather than materialising this,
/// because the two regimes compare different quantities. Kept because it is the clearest statement
/// of what the ordering means, and a test asserting on it is worth more than one asserting on an
/// ordering.
#[cfg(test)]
fn effective_price(card: &ModelCard, class: &str) -> f64 {
    card.declared.pricing.input_per_mtok / success_of(card, class, &[])
}

fn decision(
    chosen: &ModelCard,
    candidates: Vec<Candidate>,
    rationale: String,
    policy: PolicySource,
    req: &RouteRequest<'_>,
) -> Decision {
    let input = req.constraints.estimated_input_tokens;
    let output = req.constraints.reserved_output_tokens;

    // Predicted cost is only meaningful when the model publishes rates. For a
    // subscription route it stays zero, and `pricing_is_known` on the card records
    // why — a reader is never told a guess is a forecast.
    let predicted_cost_usd = if chosen.pricing_is_known() {
        chosen.input_cost(input) + chosen.output_cost(output)
    } else {
        0.0
    };

    // A cache read is expected only when all three hold. Any looser and the alarm
    // reports misses that were never possible; any tighter and a real break hides.
    let expected_cache_read = chosen.declared.cache.supported
        // A continuation. The first turn of a session *writes* the prefix; there is
        // nothing to read yet, so counting it as a miss would flag every new session.
        && req.incumbent.as_ref().is_some_and(|i| i.model == chosen.id)
        // Above this model's minimum cacheable prefix, which is per-model and
        // non-monotonic across the catalogue — a short prompt is not cached at all, and
        // that is the provider working as documented rather than a break.
        && input >= chosen.declared.cache.min_prefix_tokens;

    Decision {
        request_id: req.request_id.clone(),
        session: req.session.clone(),
        chosen: chosen.id.clone(),
        candidates,
        rationale,
        estimated_input_tokens: input,
        switch: None,
        expected_cache_read,
        predicted_cost_usd,
        predicted_latency_ms: chosen.measured.latency_p50_ms.unwrap_or(0),
        // The observable capability floor, not a task-success prediction. `1.0` until enough
        // samples exist, which is why it read as a hardcoded 1.0 for this project's whole history.
        predicted_success: success_for(chosen, req.task_class, req.domain_classes),
        actual_cost_usd: None,
        actual_latency_ms: None,
        cache_read_tokens: None,
        cache_write_tokens: None,
        policy,
        cost_basis: if chosen.pricing_is_known() {
            coderoute_core::CostBasis::Metered
        } else {
            // Absent pricing on these upstreams means subscription billing, not a
            // missing lookup — see the module docs.
            coderoute_core::CostBasis::Subscription
        },
        byte_preserving: false, // the caller sets this once the body is built
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use coderoute_core::model::ClassRate;
    use coderoute_core::{
        CacheParams, DataPolicy, Declared, Measured, ModelId, PrefixHash, Pricing,
        RequiredCapability, TenantId, Upstream,
    };

    fn card(id: &str, upstream: Upstream, ctx: u32, price: Option<f64>, tools: bool) -> ModelCard {
        ModelCard {
            id: ModelId::new(id),
            upstream,
            upstream_model: id.split(':').next_back().unwrap().to_owned(),
            pinned_provider: None,
            family: "test".into(),
            declared: Declared {
                context_window: ctx,
                max_output_tokens: 8_192,
                supports_tools: tools,
                supports_vision: false,
                supports_structured_output: false,
                supports_reasoning: false,
                pricing: match price {
                    Some(p) => Pricing::known(p, p * 5.0),
                    None => Pricing::unknown(),
                },
                cache: CacheParams::default(),
                data_policy: DataPolicy::Unknown,
                moderated: false,
                tokenizer_family: String::new(),
            },
            measured: Measured::default(),
            health: 1.0,
        }
    }

    fn request<'a>(constraints: Constraints, failed: &'a [String]) -> RouteRequest<'a> {
        RouteRequest {
            // Greedy, so these tests measure the rules policy rather than exploration; UCB has its own.
            policy: coderoute_core::config::RouterPolicy::Rules,
            // Empty: these tests exercise the single-domain path, and a request drawing on no
            // recognised domain must still score exactly as it did before.
            domain_classes: &[],
            request_id: RequestId::new("r1"),
            session: SessionKey::new(
                TenantId::local(),
                PrefixHash::of(b"p"),
                PrefixHash::of(b"a"),
            ),
            requested_model: "auto",
            constraints,
            failed,
            preference: Preference::SubscriptionFirst,
            health_floor: 0.5,
            provider_overhead_tokens: 512,
            task_class: "unclassified",
            usable_upstreams: &[],
            incumbent: None,
            switch_hysteresis: true,
        }
    }

    fn caching_params() -> CacheParams {
        CacheParams {
            supported: true,
            min_prefix_tokens: 1024,
            // 2.0 is the 1-hour TTL multiplier, which is what Claude Code actually
            // uses — measured, see docs/cache-economics.md.
            write_multiplier: 2.0,
            read_multiplier: 0.1,
            max_breakpoints: 4,
            lookback_blocks: 20,
        }
    }

    fn priced_card(id: &str, per_mtok: f64) -> ModelCard {
        let mut c = card(id, Upstream::OpenRouter, 1_000_000, Some(per_mtok), true);
        c.declared.cache = caching_params();
        c
    }

    fn small() -> Constraints {
        Constraints {
            estimated_input_tokens: 1_000,
            reserved_output_tokens: 4_096,
            ..Default::default()
        }
    }

    #[test]
    fn subscription_route_wins_while_feasible() {
        // The M1 finding, encoded: an unpriced Ollama route beats a cheap metered
        // one, because the two are not comparable on price at all.
        let cards = vec![
            card(
                "openrouter:cheap",
                Upstream::OpenRouter,
                200_000,
                Some(0.1),
                true,
            ),
            card(
                "ollama_cloud:glm",
                Upstream::OllamaCloud,
                200_000,
                None,
                true,
            ),
        ];
        let d = select(&cards, None, &request(small(), &[])).unwrap();

        assert_eq!(d.chosen.as_str(), "ollama_cloud:glm");
        assert!(d.rationale.contains("subscription"));
        assert_eq!(
            d.predicted_cost_usd, 0.0,
            "a subscription route has no per-token forecast to give"
        );
    }

    #[test]
    fn metered_route_is_used_when_no_subscription_route_fits() {
        let cards = vec![
            card(
                "ollama_cloud:small",
                Upstream::OllamaCloud,
                128_000,
                None,
                true,
            ),
            card(
                "openrouter:big",
                Upstream::OpenRouter,
                1_000_000,
                Some(5.0),
                true,
            ),
        ];
        let constraints = Constraints {
            estimated_input_tokens: 500_000,
            reserved_output_tokens: 4_096,
            ..Default::default()
        };
        let d = select(&cards, None, &request(constraints, &[])).unwrap();

        assert_eq!(d.chosen.as_str(), "openrouter:big");
        assert!(d.rationale.contains("no feasible subscription"));
        assert!(
            d.predicted_cost_usd > 0.0,
            "a metered route can be forecast"
        );

        let rejected = d.candidates.iter().find(|c| !c.is_feasible()).unwrap();
        assert!(matches!(
            rejected.rejected,
            Some(RejectReason::ContextTooSmall { .. })
        ));
    }

    #[test]
    fn cheapest_known_never_leads_with_an_unpriced_model() {
        let cards = vec![
            card(
                "ollama_cloud:freeq",
                Upstream::OllamaCloud,
                200_000,
                None,
                true,
            ),
            card(
                "openrouter:mid",
                Upstream::OpenRouter,
                200_000,
                Some(3.0),
                true,
            ),
            card(
                "openrouter:cheap",
                Upstream::OpenRouter,
                200_000,
                Some(1.0),
                true,
            ),
        ];
        let mut req = request(small(), &[]);
        req.preference = Preference::CheapestKnown;

        assert_eq!(
            select(&cards, None, &req).unwrap().chosen.as_str(),
            "openrouter:cheap"
        );
    }

    #[test]
    fn output_reservation_counts_against_the_window() {
        // Input alone would fit; input plus reserved output does not.
        let cards = vec![card("a:m", Upstream::OpenRouter, 10_000, Some(1.0), true)];
        let constraints = Constraints {
            estimated_input_tokens: 9_000,
            reserved_output_tokens: 4_096,
            ..Default::default()
        };
        let rejected = select(&cards, None, &request(constraints, &[])).unwrap_err();
        assert!(matches!(
            rejected[0].rejected,
            Some(RejectReason::ContextTooSmall { .. })
        ));
    }

    #[test]
    fn an_unknown_context_window_does_not_reject() {
        let cards = vec![card("a:m", Upstream::OllamaCloud, 0, None, true)];
        assert_eq!(
            select(&cards, None, &request(small(), &[]))
                .unwrap()
                .chosen
                .as_str(),
            "a:m"
        );
    }

    #[test]
    fn a_required_capability_is_enforced() {
        let cards = vec![card(
            "a:notools",
            Upstream::OpenRouter,
            200_000,
            Some(1.0),
            false,
        )];
        let mut constraints = small();
        constraints.require(RequiredCapability::Tools);

        let rejected = select(&cards, None, &request(constraints, &[])).unwrap_err();
        assert_eq!(
            rejected[0].rejected,
            Some(RejectReason::MissingCapability {
                capability: RequiredCapability::Tools
            })
        );
    }

    #[test]
    fn zdr_fails_closed_on_unknown_policy() {
        let mut c = card("a:m", Upstream::OpenRouter, 200_000, Some(1.0), true);
        c.declared.data_policy = DataPolicy::Unknown;
        let mut constraints = small();
        constraints.zdr_required = true;

        let rejected = select(&[c], None, &request(constraints, &[])).unwrap_err();
        assert!(matches!(
            rejected[0].rejected,
            Some(RejectReason::DataPolicy { .. })
        ));
    }

    #[test]
    fn an_explicit_model_is_honoured_but_still_checked() {
        // Honoured: a client naming a model is stating a requirement.
        let roomy = card("a:roomy", Upstream::OpenRouter, 200_000, Some(1.0), true);
        let d = select(&[], Some(&roomy), &request(small(), &[])).unwrap();
        assert_eq!(d.chosen.as_str(), "a:roomy");
        assert_eq!(d.policy, PolicySource::Pinned);

        // Still checked: an explicitly-named model that cannot hold the request is
        // refused, not silently swapped for one the client did not ask for.
        let tiny = card("a:tiny", Upstream::OpenRouter, 1_000, Some(1.0), true);
        let rejected = select(&[], Some(&tiny), &request(small(), &[])).unwrap_err();
        assert!(matches!(
            rejected[0].rejected,
            Some(RejectReason::ContextTooSmall { .. })
        ));
    }

    #[test]
    fn a_failed_model_is_excluded_from_escalation() {
        let cards = vec![
            card("ollama_cloud:a", Upstream::OllamaCloud, 200_000, None, true),
            card(
                "openrouter:b",
                Upstream::OpenRouter,
                200_000,
                Some(1.0),
                true,
            ),
        ];
        let failed = vec!["ollama_cloud:a".to_owned()];
        let d = select(&cards, None, &request(small(), &failed)).unwrap();

        assert_eq!(
            d.chosen.as_str(),
            "openrouter:b",
            "escalation must not loop back to the model that just failed"
        );
        let a = d
            .candidates
            .iter()
            .find(|c| c.model.as_str() == "ollama_cloud:a")
            .unwrap();
        assert_eq!(a.rejected, Some(RejectReason::AlreadyFailed));
    }

    #[test]
    fn an_unhealthy_model_drops_out() {
        let mut c = card("a:m", Upstream::OpenRouter, 200_000, Some(1.0), true);
        c.health = 0.2;
        let rejected = select(&[c], None, &request(small(), &[])).unwrap_err();
        assert!(matches!(
            rejected[0].rejected,
            Some(RejectReason::Unhealthy { .. })
        ));
    }

    #[test]
    fn selection_is_deterministic_on_ties() {
        // A router that picks differently on identical input cannot be debugged.
        let cards = vec![
            card(
                "ollama_cloud:zzz",
                Upstream::OllamaCloud,
                200_000,
                None,
                true,
            ),
            card(
                "ollama_cloud:aaa",
                Upstream::OllamaCloud,
                200_000,
                None,
                true,
            ),
        ];
        for _ in 0..8 {
            assert_eq!(
                select(&cards, None, &request(small(), &[]))
                    .unwrap()
                    .chosen
                    .as_str(),
                "ollama_cloud:aaa"
            );
        }
    }

    #[test]
    fn every_candidate_is_recorded_even_when_rejected() {
        // The decision record is both the explanation and the training row; a
        // dropped candidate is a hole in both.
        let cards = vec![
            card(
                "ollama_cloud:ok",
                Upstream::OllamaCloud,
                200_000,
                None,
                true,
            ),
            card("a:tiny", Upstream::OpenRouter, 100, Some(1.0), true),
            card("a:notools", Upstream::OpenRouter, 200_000, Some(1.0), false),
        ];
        let mut constraints = small();
        constraints.require(RequiredCapability::Tools);

        let d = select(&cards, None, &request(constraints, &[])).unwrap();
        assert_eq!(d.candidates.len(), 3);
        assert_eq!(d.feasible_count(), 1);
        for c in d.candidates.iter().filter(|c| !c.is_feasible()) {
            assert!(!c.rejected.as_ref().unwrap().explain().is_empty());
        }
    }

    #[test]
    fn nothing_feasible_returns_every_reason() {
        let cards = vec![
            card("a:tiny", Upstream::OpenRouter, 100, Some(1.0), true),
            card("b:tiny", Upstream::OllamaCloud, 200, None, true),
        ];
        let reasons = select(&cards, None, &request(small(), &[])).unwrap_err();
        assert_eq!(
            reasons.len(),
            2,
            "a 422 must be able to name every exclusion"
        );
    }

    // --- switch hysteresis -------------------------------------------------

    #[test]
    fn the_measured_switch_penalty_is_reproduced() {
        // The project's central finding, as arithmetic: a 37,805-token prefix at
        // 1-hour TTL makes a $5 -> $1/MTok move cost 4x more on the switching turn and
        // take ~3.75 turns to repay.
        let incumbent_card = priced_card("expensive", 5.0);
        let challenger = priced_card("cheap", 1.0);
        let inc = Incumbent {
            // These tests exercise the price and capability arithmetic; the session-evidence override has
            // its own tests, and leaving it false here keeps them measuring what they claim to.
            failing_here: false,
            model: incumbent_card.id.clone(),
            prefix_tokens: 37_805,
            expected_remaining_turns: 8.0,
        };

        let a = switch_arithmetic(&incumbent_card, &challenger, &inc, "unclassified", &[]).unwrap();

        assert!(
            (a.stay_cost_usd - 0.0189025).abs() < 1e-6,
            "stay: {}",
            a.stay_cost_usd
        );
        assert!(
            (a.switch_cost_usd - 0.07561).abs() < 1e-6,
            "switch: {}",
            a.switch_cost_usd
        );
        assert!(
            (a.switch_cost_usd / a.stay_cost_usd - 4.0).abs() < 0.01,
            "the cheaper model must cost 4x more on the switching turn, got {:.2}x",
            a.switch_cost_usd / a.stay_cost_usd
        );
        assert!(
            (a.payback_turns - 3.75).abs() < 0.05,
            "payback should be ~3.75 turns, got {:.2}",
            a.payback_turns
        );
        assert!(a.is_justified(), "8 expected turns is more than 3.75");
    }

    #[test]
    fn a_short_session_holds_the_incumbent() {
        // The same switch, on a session with only two turns left, cannot repay itself.
        let incumbent_card = priced_card("expensive", 5.0);
        let challenger = priced_card("cheap", 1.0);
        let inc = Incumbent {
            // These tests exercise the price and capability arithmetic; the session-evidence override has
            // its own tests, and leaving it false here keeps them measuring what they claim to.
            failing_here: false,
            model: incumbent_card.id.clone(),
            prefix_tokens: 37_805,
            expected_remaining_turns: 2.0,
        };
        let a = switch_arithmetic(&incumbent_card, &challenger, &inc, "unclassified", &[]).unwrap();
        assert!(
            !a.is_justified(),
            "payback {:.2} exceeds 2 turns",
            a.payback_turns
        );
    }

    #[test]
    fn select_holds_the_incumbent_when_a_switch_cannot_repay() {
        let incumbent_card = priced_card("openrouter:expensive", 5.0);
        let challenger = priced_card("openrouter:cheap", 1.0);
        let cards = vec![incumbent_card.clone(), challenger.clone()];

        let mut req = request(small(), &[]);
        req.preference = Preference::CheapestKnown; // would pick the cheap one
        req.incumbent = Some(Incumbent {
            // These tests exercise the price and capability arithmetic; the session-evidence override has
            // its own tests, and leaving it false here keeps them measuring what they claim to.
            failing_here: false,
            model: incumbent_card.id.clone(),
            prefix_tokens: 37_805,
            expected_remaining_turns: 2.0,
        });

        let d = select(&cards, None, &req).unwrap();
        assert_eq!(
            d.chosen.as_str(),
            "openrouter:expensive",
            "preference alone would switch; hysteresis must stop it"
        );
        assert_eq!(d.policy, PolicySource::Sticky);
        let a = d.switch.unwrap();
        assert!(!a.switched);
        assert!(
            d.rationale.contains("held incumbent"),
            "got: {}",
            d.rationale
        );
    }

    #[test]
    fn select_switches_when_the_session_is_long_enough() {
        let incumbent_card = priced_card("openrouter:expensive", 5.0);
        let challenger = priced_card("openrouter:cheap", 1.0);
        let cards = vec![incumbent_card.clone(), challenger.clone()];

        let mut req = request(small(), &[]);
        req.preference = Preference::CheapestKnown;
        req.incumbent = Some(Incumbent {
            // These tests exercise the price and capability arithmetic; the session-evidence override has
            // its own tests, and leaving it false here keeps them measuring what they claim to.
            failing_here: false,
            model: incumbent_card.id.clone(),
            prefix_tokens: 37_805,
            expected_remaining_turns: 40.0,
        });

        let d = select(&cards, None, &req).unwrap();
        assert_eq!(d.chosen.as_str(), "openrouter:cheap");
        assert!(d.switch.unwrap().switched);
        assert!(d.rationale.contains("repays in"), "got: {}", d.rationale);
    }

    #[test]
    fn disabling_hysteresis_lets_preference_win() {
        // The switch that exists so the bench can measure the harm of routing every
        // step independently.
        let incumbent_card = priced_card("openrouter:expensive", 5.0);
        let cards = vec![incumbent_card.clone(), priced_card("openrouter:cheap", 1.0)];

        let mut req = request(small(), &[]);
        req.preference = Preference::CheapestKnown;
        req.switch_hysteresis = false;
        req.incumbent = Some(Incumbent {
            // These tests exercise the price and capability arithmetic; the session-evidence override has
            // its own tests, and leaving it false here keeps them measuring what they claim to.
            failing_here: false,
            model: incumbent_card.id.clone(),
            prefix_tokens: 37_805,
            expected_remaining_turns: 2.0,
        });

        assert_eq!(
            select(&cards, None, &req).unwrap().chosen.as_str(),
            "openrouter:cheap"
        );
    }

    #[test]
    fn an_unpriced_incumbent_is_no_longer_held_merely_for_being_unpriced() {
        // This test previously asserted the blocker, and its reasoning was the mistake: *"a subscription
        // upstream has no per-token rate, so there is no arithmetic to perform"*.
        //
        // There is. Unknown price is not unknown capability. **No Ollama Cloud model publishes pricing**,
        // so refusing to compare on that basis meant every mid-session switch on the entire reachable
        // fleet was declined before capability was considered — which is the crux of the product.
        //
        // The arithmetic is now always available. With capability equal it still holds the incumbent, and
        // that is the honest reason to stay: nothing better was on offer, not that nothing could be
        // compared.
        let mut incumbent_card = card(
            "ollama_cloud:a",
            Upstream::OllamaCloud,
            1_000_000,
            None,
            true,
        );
        incumbent_card.declared.cache = caching_params();
        let cards = vec![incumbent_card.clone(), priced_card("openrouter:cheap", 1.0)];

        let mut req = request(small(), &[]);
        req.preference = Preference::CheapestKnown;
        req.incumbent = Some(Incumbent {
            failing_here: false,
            model: incumbent_card.id.clone(),
            prefix_tokens: 37_805,
            expected_remaining_turns: 100.0,
        });

        let d = select(&cards, None, &req).unwrap();
        assert_eq!(
            d.chosen.as_str(),
            "ollama_cloud:a",
            "equal capability, so staying is right"
        );
        assert_eq!(d.policy, PolicySource::Sticky);
        let switch = d
            .switch
            .expect("the comparison is now performed and recorded");
        assert_eq!(
            switch.reason(),
            coderoute_core::decision::SwitchReason::Held,
            "held on the numbers, not for want of a price"
        );
    }

    #[test]
    fn an_infeasible_incumbent_does_not_block_a_switch() {
        // A grown conversation can outgrow its own model. Holding it then would refuse
        // a request that a bigger model could serve.
        let mut small_incumbent = priced_card("openrouter:small", 1.0);
        small_incumbent.declared.context_window = 10_000;
        let big = priced_card("openrouter:big", 5.0);
        let cards = vec![small_incumbent.clone(), big.clone()];

        let constraints = Constraints {
            estimated_input_tokens: 500_000,
            reserved_output_tokens: 4_096,
            ..Default::default()
        };
        let mut req = request(constraints, &[]);
        req.incumbent = Some(Incumbent {
            // These tests exercise the price and capability arithmetic; the session-evidence override has
            // its own tests, and leaving it false here keeps them measuring what they claim to.
            failing_here: false,
            model: small_incumbent.id.clone(),
            prefix_tokens: 37_805,
            expected_remaining_turns: 2.0,
        });

        let d = select(&cards, None, &req).unwrap();
        assert_eq!(d.chosen.as_str(), "openrouter:big");
    }

    // --- UCB exploration ------------------------------------------------------

    /// Two unpriced subscription models with given rates and evidence, as the reachable fleet looks.
    fn arm(id: &str, class: &str, rate: f32, observations: u32) -> ModelCard {
        let mut c = card(id, Upstream::OllamaCloud, 1_000_000, None, true);
        c.measured.success_by_class = vec![(class.to_owned(), ClassRate::new(rate, observations))];
        c
    }

    fn ucb_request<'a>(class: &'a str) -> RouteRequest<'a> {
        let mut req = request(small(), &[]);
        req.task_class = class;
        req.policy = coderoute_core::config::RouterPolicy::Ucb;
        req
    }

    #[test]
    fn ucb_is_deterministic() {
        // The reason this is UCB and not Thompson sampling. The standing rule here, written into every
        // tie-break, is that a router picking differently on identical input cannot be debugged — so
        // exploration must not need a seed to be reproducible.
        let class = "direct/rust/debug/xs/fewtools/first/nothink";
        let cards = vec![
            arm("ollama_cloud:a", class, 0.60, 50),
            arm("ollama_cloud:b", class, 0.55, 4),
            arm("ollama_cloud:c", class, 0.50, 9),
        ];
        let req = ucb_request(class);
        let first = select(&cards, None, &req).unwrap().chosen;
        for _ in 0..500 {
            assert_eq!(select(&cards, None, &req).unwrap().chosen, first);
        }
    }

    #[test]
    fn ucb_tries_a_thinly_evidenced_arm_ahead_of_a_marginally_better_known_one() {
        // If it never did this, it would not be exploring. `b` looks slightly worse and has been tried
        // four times against fifty, so the uncertainty is worth resolving.
        let class = "direct/rust/debug/xs/fewtools/first/nothink";
        let cards = vec![
            arm("ollama_cloud:a", class, 0.60, 50),
            arm("ollama_cloud:b", class, 0.55, 4),
        ];
        let d = select(&cards, None, &ucb_request(class)).unwrap();
        assert_eq!(
            d.chosen.as_str(),
            "ollama_cloud:b",
            "the uncertain arm should be tried"
        );
        assert_eq!(
            d.policy,
            PolicySource::Bandit,
            "and the decision must be attributable to exploration, not reported as a rules pick"
        );
    }

    #[test]
    fn ucb_does_not_try_an_arm_that_is_clearly_worse() {
        // Explores what is *uncertain*, not what is bad. `b` at 0 of 60 has a tight interval, so no
        // bonus can rescue it — which is the property that makes exploration affordable at all.
        let class = "direct/rust/debug/xs/fewtools/first/nothink";
        let cards = vec![
            arm("ollama_cloud:a", class, 0.85, 60),
            arm("ollama_cloud:b", class, 0.02, 60),
        ];
        let d = select(&cards, None, &ucb_request(class)).unwrap();
        assert_eq!(d.chosen.as_str(), "ollama_cloud:a");
        assert_eq!(
            d.policy,
            PolicySource::Rules,
            "no exploration was warranted"
        );
    }

    #[test]
    fn ucb_never_displaces_an_incumbent() {
        // Mid-session an exploratory pick would forfeit a prefix already paid for, to test something the
        // switch arithmetic did not ask for — and that arithmetic has a capability margin precisely so
        // switching is justified rather than tried. Exploration is free at the start of a session and
        // expensive later, so it happens at the start.
        let class = "direct/rust/debug/xs/fewtools/first/nothink";
        let mut a = arm("ollama_cloud:a", class, 0.60, 50);
        a.declared.cache = caching_params();
        let cards = vec![a.clone(), arm("ollama_cloud:b", class, 0.55, 2)];

        let mut req = ucb_request(class);
        req.incumbent = Some(Incumbent {
            failing_here: false,
            model: a.id.clone(),
            prefix_tokens: 37_805,
            expected_remaining_turns: 20.0,
        });

        let d = select(&cards, None, &req).unwrap();
        assert_eq!(
            d.chosen.as_str(),
            "ollama_cloud:a",
            "the warm prefix is not a thing to gamble"
        );
        assert_ne!(d.policy, PolicySource::Bandit);
    }

    #[test]
    fn ucb_never_reaches_an_infeasible_model() {
        // Feasibility stays hard. Exploring into a model that cannot serve the request would be a
        // correctness bug wearing exploration's clothes.
        let class = "direct/rust/debug/xs/fewtools/first/nothink";
        // `b` is untried — maximally attractive to UCB — and cannot do tools, which the request needs.
        let mut b = arm("ollama_cloud:b", class, 0.9, 1);
        b.declared.supports_tools = false;
        let cards = vec![arm("ollama_cloud:a", class, 0.30, 40), b];

        let mut req = ucb_request(class);
        req.constraints.require(RequiredCapability::Tools);

        let d = select(&cards, None, &req).unwrap();
        assert_eq!(
            d.chosen.as_str(),
            "ollama_cloud:a",
            "the infeasible arm must be unreachable"
        );
    }

    #[test]
    fn ucb_is_inert_when_nothing_has_been_learned() {
        // With no evidence anywhere, every arm has the same unknown rate and the same full bonus, so a
        // "choice" between them is a coin toss. Preference's deterministic order is a better answer, and
        // the policy must say so rather than manufacture a preference.
        let class = "direct/rust/debug/xs/fewtools/first/nothink";
        let cards = vec![
            card(
                "ollama_cloud:a",
                Upstream::OllamaCloud,
                1_000_000,
                None,
                true,
            ),
            card(
                "ollama_cloud:b",
                Upstream::OllamaCloud,
                1_000_000,
                None,
                true,
            ),
        ];
        let d = select(&cards, None, &ucb_request(class)).unwrap();
        assert_eq!(
            d.policy,
            PolicySource::Rules,
            "nothing to explore between two unknowns"
        );
    }

    #[test]
    fn the_rules_policy_never_explores() {
        // The escape hatch has to actually work: the same catalogue that UCB explores must be routed
        // greedily under `Rules`.
        let class = "direct/rust/debug/xs/fewtools/first/nothink";
        let cards = vec![
            arm("ollama_cloud:a", class, 0.60, 50),
            arm("ollama_cloud:b", class, 0.55, 4),
        ];
        let mut req = ucb_request(class);
        req.policy = coderoute_core::config::RouterPolicy::Rules;
        let d = select(&cards, None, &req).unwrap();
        assert_eq!(d.chosen.as_str(), "ollama_cloud:a");
        assert_eq!(d.policy, PolicySource::Rules);
    }

    #[test]
    fn a_capability_gap_justifies_leaving_a_warm_prefix_on_an_unpriced_upstream() {
        // THE CRUX. Two subscription models, neither priced, a large warm prefix, and the work has moved
        // to something the incumbent is bad at. Before this change the decision never got as far as
        // looking: `switch_arithmetic` bailed on the missing price and the caller held the incumbent.
        let class = "direct/rust/debug/xs/fewtools/cont/nothink";
        let mut weak = card(
            "ollama_cloud:weak",
            Upstream::OllamaCloud,
            1_000_000,
            None,
            true,
        );
        weak.declared.cache = caching_params();
        weak.measured.success_by_class = vec![(class.to_owned(), ClassRate::new(0.2, 20))];
        let mut strong = card(
            "ollama_cloud:strong",
            Upstream::OllamaCloud,
            1_000_000,
            None,
            true,
        );
        strong.declared.cache = caching_params();
        strong.measured.success_by_class = vec![(class.to_owned(), ClassRate::new(0.8, 20))];

        let cards = vec![weak.clone(), strong.clone()];
        let mut req = request(small(), &[]);
        req.task_class = class;
        req.incumbent = Some(Incumbent {
            failing_here: false,
            model: weak.id.clone(),
            prefix_tokens: 37_805,
            expected_remaining_turns: 10.0,
        });

        let d = select(&cards, None, &req).unwrap();
        assert_eq!(
            d.chosen.as_str(),
            "ollama_cloud:strong",
            "a 0.6 capability gap must outweigh a warm prefix on an unpriced upstream"
        );
        assert_eq!(
            d.switch.expect("recorded").reason(),
            coderoute_core::decision::SwitchReason::Capability
        );
    }

    #[test]
    fn a_marginal_capability_gap_does_not_justify_thrashing_the_prefix() {
        // The mirror, and the reason a margin exists at all. Without it the router would re-decide every
        // turn on noise, abandoning a prefix it paid for — which `docs/cache-economics.md` measures as
        // costing more than never routing.
        let class = "direct/rust/debug/xs/fewtools/cont/nothink";
        let mut incumbent = card(
            "ollama_cloud:a",
            Upstream::OllamaCloud,
            1_000_000,
            None,
            true,
        );
        incumbent.declared.cache = caching_params();
        incumbent.measured.success_by_class = vec![(class.to_owned(), ClassRate::new(0.55, 20))];
        let mut challenger = card(
            "ollama_cloud:b",
            Upstream::OllamaCloud,
            1_000_000,
            None,
            true,
        );
        challenger.declared.cache = caching_params();
        challenger.measured.success_by_class = vec![(class.to_owned(), ClassRate::new(0.60, 20))];

        let cards = vec![incumbent.clone(), challenger.clone()];
        let mut req = request(small(), &[]);
        req.task_class = class;
        req.incumbent = Some(Incumbent {
            failing_here: false,
            model: incumbent.id.clone(),
            prefix_tokens: 37_805,
            // A short horizon, so the prefill has few turns to amortise over and the margin is at its
            // widest. The same gap on a long session is a different question — see the next test.
            expected_remaining_turns: 1.0,
        });

        let d = select(&cards, None, &req).unwrap();
        assert_eq!(
            d.chosen.as_str(),
            "ollama_cloud:a",
            "five points is not worth abandoning a 37k-token prefix with one turn left"
        );
        assert_eq!(
            d.switch.expect("recorded").reason(),
            coderoute_core::decision::SwitchReason::Held
        );
    }

    #[test]
    fn a_long_session_makes_the_same_switch_easier() {
        // Long sessions are the case that matters: they are where the work changes character, and they
        // have the most turns to amortise a prefill over. So the same gap that is refused with one turn
        // left must be accepted with forty.
        let class = "direct/rust/debug/xs/fewtools/cont/nothink";
        let mut incumbent = card(
            "ollama_cloud:a",
            Upstream::OllamaCloud,
            1_000_000,
            None,
            true,
        );
        incumbent.declared.cache = caching_params();
        incumbent.measured.success_by_class = vec![(class.to_owned(), ClassRate::new(0.55, 20))];
        let mut challenger = card(
            "ollama_cloud:b",
            Upstream::OllamaCloud,
            1_000_000,
            None,
            true,
        );
        challenger.declared.cache = caching_params();
        challenger.measured.success_by_class = vec![(class.to_owned(), ClassRate::new(0.60, 20))];
        let cards = vec![incumbent.clone(), challenger.clone()];

        let switch_at = |remaining: f64| {
            let mut req = request(small(), &[]);
            req.task_class = class;
            req.incumbent = Some(Incumbent {
                failing_here: false,
                model: incumbent.id.clone(),
                prefix_tokens: 37_805,
                expected_remaining_turns: remaining,
            });
            select(&cards, None, &req)
                .unwrap()
                .chosen
                .as_str()
                .to_owned()
        };

        assert_eq!(switch_at(1.0), "ollama_cloud:a", "held early");
        assert_eq!(
            switch_at(40.0),
            "ollama_cloud:b",
            "switched once there is time to repay it"
        );
    }

    #[test]
    fn repeated_failure_on_this_session_overrides_the_global_rate() {
        // The signal no global posterior can reach. The incumbent has the *better* class-wide rate, and
        // has failed three turns running on this session — on this codebase, with this context. Local
        // evidence wins, because the global rate is an average over contexts and this is the context.
        let class = "direct/rust/debug/xs/fewtools/cont/nothink";
        let mut incumbent = card(
            "ollama_cloud:a",
            Upstream::OllamaCloud,
            1_000_000,
            None,
            true,
        );
        incumbent.declared.cache = caching_params();
        incumbent.measured.success_by_class = vec![(class.to_owned(), ClassRate::new(0.90, 20))];
        let mut challenger = card(
            "ollama_cloud:b",
            Upstream::OllamaCloud,
            1_000_000,
            None,
            true,
        );
        challenger.declared.cache = caching_params();
        challenger.measured.success_by_class = vec![(class.to_owned(), ClassRate::new(0.50, 20))];

        let cards = vec![incumbent.clone(), challenger.clone()];
        let mut req = request(small(), &[]);
        req.task_class = class;
        req.incumbent = Some(Incumbent {
            failing_here: true,
            model: incumbent.id.clone(),
            prefix_tokens: 37_805,
            expected_remaining_turns: 20.0,
        });

        let d = select(&cards, None, &req).unwrap();
        assert_eq!(
            d.chosen.as_str(),
            "ollama_cloud:b",
            "a model failing repeatedly here must be left, whatever its average says"
        );
        assert_eq!(
            d.switch.expect("recorded").reason(),
            coderoute_core::decision::SwitchReason::SessionEvidence
        );
    }

    #[test]
    fn a_prefix_below_the_cacheable_minimum_costs_nothing_to_leave() {
        // Below the minimum a breakpoint silently does nothing, so there is no warm prefix to forfeit.
        //
        // This used to return `None` — no arithmetic — which meant the caller held the incumbent. That is
        // backwards: nothing to forfeit makes a switch *free*, so it should be the easiest case to
        // justify, not a case that is skipped. `required_gain` is zero here for exactly that reason.
        let incumbent_card = priced_card("a", 5.0);
        let challenger = priced_card("b", 1.0);
        let inc = Incumbent {
            failing_here: false,
            model: incumbent_card.id.clone(),
            prefix_tokens: 100, // below min_prefix_tokens = 1024
            expected_remaining_turns: 8.0,
        };
        let a = switch_arithmetic(&incumbent_card, &challenger, &inc, "unclassified", &[])
            .expect("a comparison is still available without a warm prefix");
        assert_eq!(
            a.expected_cache_read_tokens, 0,
            "nothing was cached, so nothing is read"
        );
        assert_eq!(
            a.required_gain, 0.0,
            "nothing to forfeit, so no capability margin is demanded"
        );
        assert_eq!(a.stay_cost_usd, 0.0, "and no cache cost either way");
    }

    #[test]
    fn switching_to_the_same_model_is_not_a_switch() {
        let c = priced_card("a", 5.0);
        let inc = Incumbent {
            // These tests exercise the price and capability arithmetic; the session-evidence override has
            // its own tests, and leaving it false here keeps them measuring what they claim to.
            failing_here: false,
            model: c.id.clone(),
            prefix_tokens: 37_805,
            expected_remaining_turns: 8.0,
        };
        assert!(switch_arithmetic(&c, &c, &inc, "unclassified", &[]).is_none());
    }

    #[test]
    fn a_more_expensive_challenger_never_repays() {
        let cheap_incumbent = priced_card("a", 1.0);
        let dear = priced_card("b", 5.0);
        let inc = Incumbent {
            // These tests exercise the price and capability arithmetic; the session-evidence override has
            // its own tests, and leaving it false here keeps them measuring what they claim to.
            failing_here: false,
            model: cheap_incumbent.id.clone(),
            prefix_tokens: 37_805,
            expected_remaining_turns: 1000.0,
        };
        let a = switch_arithmetic(&cheap_incumbent, &dear, &inc, "unclassified", &[]).unwrap();
        assert!(a.saving_per_turn_usd < 0.0);
        assert!(
            !a.is_justified(),
            "no number of turns repays a costlier model"
        );
    }

    #[test]
    fn the_token_correction_is_applied_per_candidate() {
        // Two models with the same declared window, but one has measured itself as
        // charging far more than preflight estimates. The request fits the honest model
        // and not the expensive one. Correcting once before the candidate loop — the
        // obvious shortcut — would apply one model's tokenizer to both and get one of
        // the two answers wrong.
        let mut honest = card("a", Upstream::OpenRouter, 10_000, Some(1.0), false);
        honest.measured.tokenizer_expansion = Some(1.0);

        let mut expensive = card("b", Upstream::OpenRouter, 10_000, Some(1.0), false);
        expensive.measured.tokenizer_expansion = Some(3.0);

        // 5,000 estimated + 1,000 reserved + 512 provider overhead.
        let req = request(
            Constraints {
                estimated_input_tokens: 5_000,
                reserved_output_tokens: 1_000,
                ..Default::default()
            },
            &[],
        );

        assert_eq!(feasibility(&honest, &req), None, "6,512 of 10,000 fits");
        assert!(
            matches!(
                feasibility(&expensive, &req),
                Some(RejectReason::ContextTooSmall { needed: 16_512, .. })
            ),
            "the same request is 16,512 on a model that expands 3x, got {:?}",
            feasibility(&expensive, &req)
        );
    }

    #[test]
    fn a_measured_overhead_can_push_a_marginal_request_over_the_window() {
        // The additive term has to reach feasibility too, or the fit is decorative.
        let mut card = card("a", Upstream::OpenRouter, 10_000, Some(1.0), false);
        // 9,400 + 512 overhead = 9,912, just inside a 10,000 window.
        let req = request(
            Constraints {
                estimated_input_tokens: 9_400,
                reserved_output_tokens: 0,
                ..Default::default()
            },
            &[],
        );
        assert_eq!(feasibility(&card, &req), None);

        card.measured.overhead_tokens = Some(250.0);
        assert!(
            matches!(
                feasibility(&card, &req),
                Some(RejectReason::ContextTooSmall { .. })
            ),
            "a measured 250-token floor must be counted against the window"
        );
    }

    // --- capability-adjusted cost ---------------------------------------------

    #[test]
    fn a_cheap_model_that_cannot_form_a_tool_call_stops_winning_on_price() {
        // The actively-harmful case, and the reason the objective has a denominator. With
        // `predicted_success` hardcoded to 1.0 — which it was for this project's entire history —
        // `cheapest-known` prefers a model 200x cheaper even when it malforms every tool call. A
        // model that cannot participate is infinitely more expensive per accepted patch than one
        // that can.
        let mut cheap_broken = card("cheap", Upstream::OpenRouter, 200_000, Some(0.02), true);
        cheap_broken.measured.samples = 50;
        cheap_broken.measured.reliability.tool_call_malform_rate = Some(0.9);

        // Measured as working, rather than merely unmeasured. Comparing against an unmeasured model
        // would make this test depend on `UNPROVEN_SUCCESS` instead of on the principle: malformation
        // outweighs price.
        let mut dearer_working = card("dear", Upstream::OpenRouter, 200_000, Some(0.10), true);
        dearer_working.measured.samples = 50;
        dearer_working.measured.reliability.tool_call_malform_rate = Some(0.0);

        let mut feasible = vec![&cheap_broken, &dearer_working];
        sort_by_preference(
            &mut feasible,
            Preference::CheapestKnown,
            "unclassified",
            &[],
        );
        assert_eq!(
            feasible[0].id.as_str(),
            "dear",
            "0.02 / 0.1 capability = 0.20 effective, which is worse than 0.10 / 1.0"
        );
    }

    #[test]
    fn a_cheap_model_that_works_still_wins() {
        // The adjustment must not simply punish cheapness — that would replace one wrong objective
        // with another.
        let mut cheap_good = card("cheap", Upstream::OpenRouter, 200_000, Some(0.02), true);
        cheap_good.measured.samples = 50;
        cheap_good.measured.reliability.tool_call_malform_rate = Some(0.0);

        let dearer = card("dear", Upstream::OpenRouter, 200_000, Some(0.10), true);
        let mut feasible = vec![&dearer, &cheap_good];
        sort_by_preference(
            &mut feasible,
            Preference::CheapestKnown,
            "unclassified",
            &[],
        );
        assert_eq!(feasible[0].id.as_str(), "cheap");
    }

    #[test]
    fn one_bad_sample_cannot_exile_a_model() {
        // A transient upstream hiccup must not remove a good model from the catalogue. Below the
        // sample floor the measurement is ignored entirely.
        let mut barely_sampled = card("cheap", Upstream::OpenRouter, 200_000, Some(0.02), true);
        barely_sampled.measured.samples = 1;
        barely_sampled.measured.reliability.tool_call_malform_rate = Some(1.0);

        // Below the sample floor the measurement is ignored entirely, so this reads as unproven — not
        // as the 100% malformation rate its single observation would suggest.
        assert_eq!(
            barely_sampled.predicted_capability(MIN_SAMPLES_FOR_CAPABILITY),
            coderoute_core::model::UNPROVEN_SUCCESS,
            "one observation is not evidence"
        );
        let dearer = card("dear", Upstream::OpenRouter, 200_000, Some(0.10), true);
        let mut feasible = vec![&dearer, &barely_sampled];
        sort_by_preference(
            &mut feasible,
            Preference::CheapestKnown,
            "unclassified",
            &[],
        );
        assert_eq!(
            feasible[0].id.as_str(),
            "cheap",
            "still cheapest on one sample"
        );
    }

    #[test]
    fn a_totally_broken_model_is_penalised_not_removed() {
        // The floor at 0.05. A zero would make the effective price infinite and exile the model
        // permanently with no way to earn its way back — and the sample may still be unrepresentative.
        let mut hopeless = card("hopeless", Upstream::OpenRouter, 200_000, Some(0.01), true);
        hopeless.measured.samples = 100;
        hopeless.measured.reliability.tool_call_malform_rate = Some(1.0);

        let capability = hopeless.predicted_capability(MIN_SAMPLES_FOR_CAPABILITY);
        assert!(
            (capability - 0.05).abs() < 1e-6,
            "floored, got {capability}"
        );
        assert!(
            effective_price(&hopeless, "unclassified").is_finite(),
            "an effective price of infinity would remove it from consideration forever"
        );
    }

    #[test]
    fn an_unmeasured_model_is_uncertain_rather_than_optimal() {
        // The catalogue must not freeze at whatever was measured first, so an unmeasured model cannot be
        // assumed bad. It must not be assumed *best* either: at 1.0 it outranked a model scoring 0.81 on
        // nineteen of twenty successes, so the router preferred whatever it knew least about and never
        // converged. See `coderoute_core::model::UNPROVEN_SUCCESS`.
        let fresh = card("fresh", Upstream::OpenRouter, 200_000, Some(0.05), true);
        assert_eq!(fresh.measured.samples, 0);
        assert_eq!(
            fresh.predicted_capability(MIN_SAMPLES_FOR_CAPABILITY),
            coderoute_core::model::UNPROVEN_SUCCESS
        );
        assert!(
            fresh.predicted_capability(MIN_SAMPLES_FOR_CAPABILITY) > 0.05,
            "not assumed bad"
        );
        assert!(
            fresh.predicted_capability(MIN_SAMPLES_FOR_CAPABILITY) < 0.9,
            "not assumed best"
        );
    }

    #[test]
    fn the_decision_reports_the_capability_it_used() {
        // `predicted_success` was a hardcoded 1.0, so a trace could not show whether capability had
        // been considered. It has to carry the figure actually applied, or the learned-router work
        // has no baseline to compare against.
        let mut chosen = card("m", Upstream::OpenRouter, 200_000, Some(0.05), false);
        chosen.measured.samples = 20;
        chosen.measured.reliability.tool_call_malform_rate = Some(0.25);

        let req = request(Constraints::default(), &[]);
        let d = select(std::slice::from_ref(&chosen), None, &req).expect("a feasible model");
        assert!(
            (d.predicted_success - 0.75).abs() < 1e-6,
            "expected 1 - 0.25, got {}",
            d.predicted_success
        );
    }

    #[test]
    fn a_reported_success_rate_supersedes_the_capability_floor() {
        // The hierarchy: real verifier outcomes beat the observable proxy. Superseding rather than
        // multiplying, because a model that malforms tool calls is already failing tasks — so its
        // measured success rate *contains* its capability problem, and multiplying would count the
        // same defect twice.
        let mut card = card("m", Upstream::OpenRouter, 200_000, Some(1.0), true);
        card.measured.samples = 50;
        card.measured.reliability.tool_call_malform_rate = Some(0.5);
        assert!(
            (card.predicted_success("unclassified", MIN_SAMPLES_FOR_CAPABILITY) - 0.5).abs() < 1e-6,
            "with no outcomes it falls back to the capability floor"
        );

        card.measured
            .success_by_class
            .push(("bugfix".to_owned(), ClassRate::new(0.9, 20)));
        assert!(
            (card.predicted_success("bugfix", MIN_SAMPLES_FOR_CAPABILITY) - 0.9).abs() < 1e-6,
            "a reported rate for this class wins outright"
        );
        assert!(
            (card.predicted_success("refactor", MIN_SAMPLES_FOR_CAPABILITY) - 0.5).abs() < 1e-6,
            "and does not leak into a class it was not measured on"
        );
    }

    #[test]
    fn success_ranking_is_per_class() {
        // A model good at a one-line fix may be poor at a multi-file refactor. Pooling them into one
        // rate would produce a number describing neither, and route both classes on it.
        let mut specialist = card("specialist", Upstream::OpenRouter, 200_000, Some(1.0), true);
        specialist.measured.success_by_class = vec![
            ("bugfix".to_owned(), ClassRate::new(0.95, 20)),
            ("refactor".to_owned(), ClassRate::new(0.20, 20)),
        ];
        let generalist = {
            let mut c = card("generalist", Upstream::OpenRouter, 200_000, Some(1.5), true);
            c.measured.success_by_class = vec![
                ("bugfix".to_owned(), ClassRate::new(0.70, 20)),
                ("refactor".to_owned(), ClassRate::new(0.70, 20)),
            ];
            c
        };

        let mut on_bugfix = vec![&generalist, &specialist];
        sort_by_preference(&mut on_bugfix, Preference::CheapestKnown, "bugfix", &[]);
        assert_eq!(
            on_bugfix[0].id.as_str(),
            "specialist",
            "1.0/0.95 beats 1.5/0.70"
        );

        let mut on_refactor = vec![&specialist, &generalist];
        sort_by_preference(&mut on_refactor, Preference::CheapestKnown, "refactor", &[]);
        assert_eq!(
            on_refactor[0].id.as_str(),
            "generalist",
            "1.0/0.20 = 5.0 effective loses to 1.5/0.70 = 2.14"
        );
    }

    #[test]
    fn learning_changes_the_ranking_of_subscription_models() {
        // The flaw this fixes. Every model this deployment can actually reach is a subscription
        // route with `input_per_mtok == 0.0`, and `0.0 / 0.95` equals `0.0 / 0.17` exactly — so
        // dividing made learning MATHEMATICALLY INERT for 100% of reachable traffic. Every reported
        // verifier outcome was teaching the router something it could not act on.
        let mut weak = card("weak", Upstream::OllamaCloud, 200_000, None, true);
        weak.measured.success_by_class = vec![("bugfix".to_owned(), ClassRate::new(0.17, 20))];

        let mut strong = card("strong", Upstream::OllamaCloud, 200_000, None, true);
        strong.measured.success_by_class = vec![("bugfix".to_owned(), ClassRate::new(0.95, 20))];

        assert!(!weak.pricing_is_known(), "both are subscription routes");

        // Presented worst-first, so a sort that ignored success would leave it unchanged.
        let mut feasible = vec![&weak, &strong];
        sort_by_preference(&mut feasible, Preference::SubscriptionFirst, "bugfix", &[]);
        assert_eq!(
            feasible[0].id.as_str(),
            "strong",
            "with no cost axis, success is the only information available"
        );

        // And it must still be per-class: with no outcomes for `refactor` both fall back to the
        // same capability floor, so the learned bugfix rates must not leak across and the tie
        // breaks on id — "strong" before "weak" alphabetically, not because it was learned better.
        let mut on_other = vec![&weak, &strong];
        sort_by_preference(
            &mut on_other,
            Preference::SubscriptionFirst,
            "refactor",
            &[],
        );
        assert_eq!(
            on_other[0].id.as_str(),
            "strong",
            "an unmeasured class must tie and break on id, not inherit another class's rate"
        );
        assert!(
            (weak.predicted_success("refactor", MIN_SAMPLES_FOR_CAPABILITY)
                - coderoute_core::model::UNPROVEN_SUCCESS)
                .abs()
                < 1e-6,
            "on a class it was never measured on, the weak model reads as unproven — not as its \
             bugfix rate, and not as perfect"
        );
    }

    #[test]
    fn a_priced_model_still_ranks_on_cost_over_success() {
        // The fix must not discard the cost axis where one exists.
        let mut dear_reliable = card("dear", Upstream::OpenRouter, 200_000, Some(5.0), true);
        dear_reliable.measured.success_by_class =
            vec![("bugfix".to_owned(), ClassRate::new(1.0, 20))];
        let mut cheap_ok = card("cheap", Upstream::OpenRouter, 200_000, Some(0.10), true);
        cheap_ok.measured.success_by_class = vec![("bugfix".to_owned(), ClassRate::new(0.8, 20))];

        let mut feasible = vec![&dear_reliable, &cheap_ok];
        sort_by_preference(&mut feasible, Preference::CheapestKnown, "bugfix", &[]);
        assert_eq!(
            feasible[0].id.as_str(),
            "cheap",
            "0.10/0.8 = 0.125 beats 5.0/1.0 = 5.0"
        );
    }

    #[test]
    fn success_only_ranking_still_prefers_subscription_first() {
        // The preference's primary key must survive: a subscription route stays ahead of a metered
        // one while feasible, whatever their success rates.
        let mut metered_perfect = card("metered", Upstream::OpenRouter, 200_000, Some(1.0), true);
        metered_perfect.measured.success_by_class =
            vec![("bugfix".to_owned(), ClassRate::new(1.0, 20))];
        let mut sub_poor = card("sub", Upstream::OllamaCloud, 200_000, None, true);
        sub_poor.measured.success_by_class = vec![("bugfix".to_owned(), ClassRate::new(0.3, 20))];

        let mut feasible = vec![&metered_perfect, &sub_poor];
        sort_by_preference(&mut feasible, Preference::SubscriptionFirst, "bugfix", &[]);
        assert_eq!(feasible[0].id.as_str(), "sub");
    }
}
