//! The record of one routing decision.
//!
//! This type is the product, not a debug aid. It is simultaneously:
//!
//! * the explanation surfaced by `coderoute explain`,
//! * the training row for the learned router (features, prediction, outcome),
//! * and — under pooled upstream keys, where the invoice is one number — the
//!   only per-tenant cost record that exists.
//!
//! So every rejection carries its reason and every prediction is stored
//! alongside the actual, rather than being discarded once the request is served.

use serde::{Deserialize, Serialize};

use crate::{
    constraints::RequiredCapability,
    ids::{ModelId, RequestId, SessionKey},
};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Decision {
    pub request_id: RequestId,
    pub session: SessionKey,

    /// The model chosen.
    pub chosen: ModelId,

    /// Every model considered, feasible or not, with its reason or score.
    pub candidates: Vec<Candidate>,

    /// Why this pick over the runner-up.
    pub rationale: String,

    /// Cache arithmetic behind a stay-or-switch call. `None` when this is the
    /// session's first turn and there is nothing to switch from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub switch: Option<SwitchArithmetic>,

    /// Input tokens preflight estimated, before the request went out.
    ///
    /// Stored so it can be compared against what the upstream actually reported. The
    /// ratio is the tokenizer-expansion correction that keeps preflight estimation from
    /// drifting — without the prediction on record there is nothing to correct against.
    #[serde(default)]
    pub estimated_input_tokens: u32,

    /// Predicted at decision time.
    pub predicted_cost_usd: f64,
    pub predicted_latency_ms: u32,
    pub predicted_success: f32,

    /// Filled in after the response. `None` while the request is in flight.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actual_cost_usd: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actual_latency_ms: Option<u32>,

    /// Prefix tokens the upstream reported reading from cache. The alarm signal:
    /// zero across turns that share a prefix means coderoute broke prefix
    /// stability somewhere in translation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_read_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write_tokens: Option<u32>,

    /// Whether this request *should* have read its prefix from the upstream cache.
    ///
    /// Recorded at decision time rather than derived later, for two reasons. The
    /// catalogue changes — a model that gains or loses declared cache support would
    /// silently rewrite history for every past decision. And the condition depends on
    /// facts only the router holds: that this was a recognised continuation, on a model
    /// declaring cache support, with a prefix above that model's minimum.
    ///
    /// This is what makes the cache alarm mean something. Counting *every* zero-read
    /// request as a miss would peg it at 100% on subscription upstreams that have no
    /// prompt cache at all — the identical mistake the billing alarm made in M2 before
    /// `CostBasis` existed.
    #[serde(default)]
    pub expected_cache_read: bool,

    /// Which policy produced this pick, so a regression can be attributed.
    pub policy: PolicySource,

    /// Whether this route has a per-token cost at all.
    ///
    /// Load bearing for billing integrity. A subscription route has no USD figure
    /// to reconcile, so counting it as "cost missing" makes the unreconciled alarm
    /// fire at 100% forever and become noise. Distinguishing the two lets the alarm
    /// mean what it says: spend that *should* have been attributed and was not.
    #[serde(default)]
    pub cost_basis: CostBasis,

    /// True when the body was forwarded unchanged apart from the model field.
    pub byte_preserving: bool,
}

impl Decision {
    /// A decision with no candidate analysis, for callers that only need the identity and
    /// outcome fields.
    ///
    /// Deliberately *not* a `Default`: a decision with no `chosen` model or no session key is
    /// not a meaningful record, and a defaultable one invites rows that look complete while
    /// attributing spend to nobody. Every field a trace needs to be useful is a parameter.
    pub fn minimal(request_id: RequestId, session: SessionKey, chosen: ModelId) -> Self {
        Self {
            request_id,
            session,
            chosen,
            candidates: Vec::new(),
            rationale: String::new(),
            estimated_input_tokens: 0,
            switch: None,
            predicted_cost_usd: 0.0,
            predicted_latency_ms: 0,
            predicted_success: 0.0,
            actual_cost_usd: None,
            actual_latency_ms: None,
            cache_read_tokens: None,
            cache_write_tokens: None,
            expected_cache_read: false,
            policy: PolicySource::Rules,
            cost_basis: CostBasis::Unknown,
            byte_preserving: false,
        }
    }

    /// Prediction error as a signed ratio, once the actual is known.
    ///
    /// Feeds the routing-regret metric; `None` while in flight.
    pub fn cost_error_ratio(&self) -> Option<f64> {
        let actual = self.actual_cost_usd?;
        if self.predicted_cost_usd <= 0.0 {
            return None;
        }
        Some((actual - self.predicted_cost_usd) / self.predicted_cost_usd)
    }

    /// Whether the upstream cache behaved as the decision assumed.
    ///
    /// `false` means we predicted a warm read and got none — the signal that the
    /// proxy is destroying the value it exists to capture.
    pub fn cache_assumption_held(&self) -> bool {
        match (self.switch.as_ref(), self.cache_read_tokens) {
            (Some(s), Some(read)) if s.expected_cache_read_tokens > 0 => read > 0,
            _ => true,
        }
    }

    pub fn feasible_count(&self) -> usize {
        self.candidates.iter().filter(|c| c.is_feasible()).count()
    }
}

/// Whether a route's cost is expressible in USD per token.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CostBasis {
    /// The upstream publishes per-token rates; an actual cost is expected.
    Metered,
    /// The upstream bills by subscription, so there is no per-token cost to
    /// record. Absence of a USD figure here is correct, not a gap.
    Subscription,
    /// Not established — the model's pricing was never determined.
    #[default]
    Unknown,
}

impl CostBasis {
    /// Whether an actual USD cost is expected to arrive for this route.
    pub fn expects_actual_cost(self) -> bool {
        matches!(self, Self::Metered)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Metered => "metered",
            Self::Subscription => "subscription",
            Self::Unknown => "unknown",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PolicySource {
    /// Hand-written rules. The prior, and the fallback whenever a learned
    /// policy is unavailable or disabled.
    Rules,
    /// Online contextual bandit, warm-started from the rules prior.
    Bandit,
    /// Offline-trained gradient-boosted model.
    Gbdt,
    /// Held to the session's existing model by cache hysteresis.
    Sticky,
    /// Forced by an escalation trigger after a cheaper model failed.
    Escalation,
    /// Pinned by tenant configuration; no choice was made.
    Pinned,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Candidate {
    pub model: ModelId,
    /// `None` when feasible; `Some` names the single hard constraint that
    /// excluded it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rejected: Option<RejectReason>,
    /// Expected cost to a successful outcome. Only meaningful when feasible.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predicted_success: Option<f32>,
}

impl Candidate {
    pub fn feasible(model: ModelId, score: f64, predicted_success: f32) -> Self {
        Self {
            model,
            rejected: None,
            score: Some(score),
            predicted_success: Some(predicted_success),
        }
    }

    pub fn rejected(model: ModelId, reason: RejectReason) -> Self {
        Self {
            model,
            rejected: Some(reason),
            score: None,
            predicted_success: None,
        }
    }

    pub fn is_feasible(&self) -> bool {
        self.rejected.is_none()
    }
}

/// Why a model could not serve this request.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "reason", rename_all = "snake_case")]
pub enum RejectReason {
    /// Input plus reserved output plus overhead exceeds the context window.
    ContextTooSmall {
        needed: u32,
        window: u32,
    },
    /// The request needs more output than the model can produce.
    OutputTooSmall {
        needed: u32,
        max: u32,
    },
    MissingCapability {
        capability: RequiredCapability,
    },
    /// Tenant requires zero data retention; this provider does not offer it.
    DataPolicy {
        policy: crate::model::DataPolicy,
    },
    NotInTenantAllowlist,
    /// This model's upstream has no usable credential, so a request to it would fail at egress.
    ///
    /// Separate from every other reason because the model is otherwise perfectly suitable — it is
    /// *we* who cannot reach it. Without this, a priced catalogue fetched from a public endpoint
    /// makes the router pick a model it cannot call: OpenRouter publishes its model list without a
    /// key, so the cheapest feasible model was selected and would then have 401'd at egress.
    UpstreamUnavailable {
        upstream: crate::model::Upstream,
    },
    /// Health below the configured floor (recent errors or throttling).
    Unhealthy {
        health: f32,
        floor: f32,
    },
    /// Predicted latency exceeds the tenant's budget.
    LatencyBudget {
        predicted_ms: u32,
        budget_ms: u32,
    },
    /// Already tried and failed for this request; excluded from escalation.
    AlreadyFailed,
}

impl RejectReason {
    /// One-line explanation for `coderoute explain` and trace output.
    pub fn explain(&self) -> String {
        match self {
            Self::ContextTooSmall { needed, window } => {
                format!("needs {needed} tokens of context, window is {window}")
            }
            Self::OutputTooSmall { needed, max } => {
                format!("needs {needed} output tokens, max is {max}")
            }
            Self::MissingCapability { capability } => {
                format!("does not support {}", capability.as_str())
            }
            Self::DataPolicy { policy } => {
                format!("data policy is {policy:?}, tenant requires zero retention")
            }
            Self::NotInTenantAllowlist => "not in the tenant's allowlist".to_owned(),
            Self::UpstreamUnavailable { upstream } => format!(
                "{} has no usable credential — its catalogue is readable but a request would fail \
                 at egress",
                upstream.as_str()
            ),
            Self::Unhealthy { health, floor } => {
                format!("health {health:.2} is below floor {floor:.2}")
            }
            Self::LatencyBudget {
                predicted_ms,
                budget_ms,
            } => format!("predicted {predicted_ms}ms exceeds budget {budget_ms}ms"),
            Self::AlreadyFailed => "already failed on this request".to_owned(),
        }
    }
}

/// The stay-or-switch arithmetic, recorded so a routing choice can be audited
/// against the cache economics that justified it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SwitchArithmetic {
    /// Model the session was already using.
    pub incumbent: ModelId,
    /// Cacheable prefix length shared across this session's turns.
    pub prefix_tokens: u32,
    /// Prefix tokens we expect the upstream to serve from cache.
    pub expected_cache_read_tokens: u32,
    /// Cost of this turn if we stay (a cache read on the incumbent).
    pub stay_cost_usd: f64,
    /// Cost of this turn if we switch (a cache write on the challenger).
    pub switch_cost_usd: f64,
    /// Per-turn saving on subsequent turns, if we do switch.
    pub saving_per_turn_usd: f64,
    /// Turns on the challenger needed to repay the switch.
    pub payback_turns: f64,
    /// Turns we expect the session to run for.
    pub expected_remaining_turns: f64,
    /// Predicted success for the incumbent **on this turn's class**.
    ///
    /// The whole reason to switch mid-session. A long session is not one kind of work — it plans, edits,
    /// debugs, writes tests — and the class is re-derived every turn, so the incumbent chosen for turn 1
    /// may be the wrong model by turn 20. Without this term the arithmetic could not see that.
    pub incumbent_success: f32,
    /// Predicted success for the challenger on this turn's class.
    pub challenger_success: f32,
    /// Capability gain the prefix demands before a switch is worth it.
    ///
    /// Under a subscription there is no per-token money cost, so a forfeited prefix cannot be priced in
    /// dollars — but it is not free either: it costs one uncached prefill of latency and throughput. This
    /// expresses that cost in the units that do exist, so a bigger warm prefix demands a bigger gain.
    pub required_gain: f32,
    /// The incumbent has failed repeatedly *on this session*, so its global rate does not describe it.
    ///
    /// Overrides the economics entirely. Preserving a warm prefix on a model that cannot do the work is
    /// optimising the wrong quantity: the prefix is worth something only if the turn using it succeeds.
    pub incumbent_failing_here: bool,
    pub switched: bool,
}

/// Why a switch happened, or did not.
///
/// Recorded so a decision is auditable after the fact. Without it, `Sticky` covers both "the economics
/// said stay" and "no comparison could be made", which are very different states and were previously
/// indistinguishable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SwitchReason {
    /// The incumbent is failing on this session, whatever its global rate says.
    SessionEvidence,
    /// The challenger is enough better on this turn's class to repay the forfeited prefix.
    Capability,
    /// The challenger is cheaper per token and repays the cache write within the session's life.
    Price,
    /// Staying is better on the numbers.
    Held,
}

impl SwitchReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SessionEvidence => "session evidence",
            Self::Capability => "capability",
            Self::Price => "price",
            Self::Held => "held",
        }
    }
}

impl SwitchArithmetic {
    /// Whether switching is justified, and why.
    ///
    /// ## What this replaced, and why it had to change
    ///
    /// The previous bar was `saving_per_turn_usd > 0.0 && payback_turns < expected_remaining_turns`.
    /// Money only. Two consequences, both fatal to switching model as the context changes:
    ///
    /// 1. A challenger had to be **cheaper per turn** to be allowed in, so a model that was better but
    ///    dearer could never win — and capability is the entire reason to switch when the work changes.
    /// 2. `switch_arithmetic` returned `None` without known pricing, and the caller then held the
    ///    incumbent. **No Ollama Cloud model publishes pricing**, so on the whole reachable fleet every
    ///    mid-session switch was refused before capability was even considered.
    ///
    /// ## The order, and why it is this order
    ///
    /// Session evidence first, because it is the only term that describes *this* context rather than an
    /// average over contexts. Then capability, then price. A cheaper model is worth having; a model that
    /// can actually do the work is worth more.
    pub fn reason(&self) -> SwitchReason {
        // Direct evidence about the session in hand beats any global rate. A model failing here is
        // failing on this codebase, and no average over other tenants' sessions can say otherwise.
        if self.incumbent_failing_here {
            return SwitchReason::SessionEvidence;
        }
        // The capability gain must clear the margin the forfeited prefix demands.
        if self.challenger_success - self.incumbent_success >= self.required_gain {
            return SwitchReason::Capability;
        }
        // The original bar, unchanged and now subordinate: a cheaper challenger that repays its cache
        // write inside the session's remaining life.
        if self.saving_per_turn_usd > 0.0 && self.payback_turns < self.expected_remaining_turns {
            return SwitchReason::Price;
        }
        SwitchReason::Held
    }

    /// Whether switching is justified.
    pub fn is_justified(&self) -> bool {
        self.reason() != SwitchReason::Held
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ids::{PrefixHash, TenantId},
        model::DataPolicy,
    };

    fn arithmetic(payback: f64, remaining: f64, saving: f64) -> SwitchArithmetic {
        SwitchArithmetic {
            // The price-only path, so capability is neutral and there is no session evidence: these tests
            // exercise the original arithmetic, which must keep working unchanged.
            incumbent_success: 0.8,
            challenger_success: 0.8,
            required_gain: 0.15,
            incumbent_failing_here: false,
            incumbent: ModelId::new("a"),
            prefix_tokens: 15_000,
            expected_cache_read_tokens: 15_000,
            stay_cost_usd: 0.0075,
            switch_cost_usd: 0.01875,
            saving_per_turn_usd: saving,
            payback_turns: payback,
            expected_remaining_turns: remaining,
            switched: false,
        }
    }

    #[test]
    fn switch_is_justified_only_when_it_repays_within_the_session() {
        assert!(arithmetic(1.9, 10.0, 0.006).is_justified());
        assert!(
            !arithmetic(1.9, 1.0, 0.006).is_justified(),
            "a session about to end must not pay a switch penalty it cannot recoup"
        );
    }

    #[test]
    fn a_switch_with_no_per_turn_saving_is_never_justified() {
        assert!(!arithmetic(0.5, 100.0, 0.0).is_justified());
        assert!(!arithmetic(0.5, 100.0, -0.01).is_justified());
    }

    fn decision(cache_read: Option<u32>, expected: u32) -> Decision {
        Decision {
            request_id: RequestId::new("r"),
            session: SessionKey::new(
                TenantId::local(),
                PrefixHash::of(b"p"),
                PrefixHash::of(b"a"),
            ),
            chosen: ModelId::new("m"),
            candidates: vec![
                Candidate::feasible(ModelId::new("m"), 0.01, 0.9),
                Candidate::rejected(
                    ModelId::new("n"),
                    RejectReason::ContextTooSmall {
                        needed: 300_000,
                        window: 200_000,
                    },
                ),
            ],
            rationale: "cheapest feasible".into(),
            estimated_input_tokens: 1_000,
            switch: Some(SwitchArithmetic {
                expected_cache_read_tokens: expected,
                ..arithmetic(1.9, 10.0, 0.006)
            }),
            predicted_cost_usd: 0.01,
            predicted_latency_ms: 2_000,
            predicted_success: 0.9,
            actual_cost_usd: Some(0.012),
            actual_latency_ms: Some(2_500),
            cache_read_tokens: cache_read,
            cache_write_tokens: None,
            expected_cache_read: false,
            policy: PolicySource::Rules,
            cost_basis: CostBasis::Metered,
            byte_preserving: true,
        }
    }

    #[test]
    fn a_missing_cache_read_is_flagged_when_one_was_expected() {
        assert!(
            !decision(Some(0), 15_000).cache_assumption_held(),
            "predicting a warm read and getting none is the signal that \
             translation broke prefix stability"
        );
        assert!(decision(Some(14_900), 15_000).cache_assumption_held());
    }

    #[test]
    fn cache_check_is_not_tripped_when_no_read_was_expected() {
        assert!(decision(Some(0), 0).cache_assumption_held());
        assert!(decision(None, 15_000).cache_assumption_held());
    }

    #[test]
    fn candidates_partition_into_feasible_and_rejected() {
        let d = decision(Some(1), 1);
        assert_eq!(d.feasible_count(), 1);
        assert_eq!(d.candidates.len(), 2);
        assert!(
            d.candidates[1]
                .rejected
                .as_ref()
                .unwrap()
                .explain()
                .contains("300000"),
            "a rejection must state the numbers that caused it"
        );
    }

    #[test]
    fn cost_error_ratio_is_signed_and_guards_zero() {
        let d = decision(Some(1), 1);
        let ratio = d.cost_error_ratio().unwrap();
        assert!((ratio - 0.2).abs() < 1e-9, "got {ratio}");

        let mut zero = decision(Some(1), 1);
        zero.predicted_cost_usd = 0.0;
        assert!(zero.cost_error_ratio().is_none());
    }

    #[test]
    fn a_subscription_route_is_not_counted_as_missing_cost() {
        // Otherwise the billing alarm fires at 100% forever and stops meaning
        // anything.
        assert!(CostBasis::Metered.expects_actual_cost());
        assert!(!CostBasis::Subscription.expects_actual_cost());
        assert!(
            !CostBasis::Unknown.expects_actual_cost(),
            "an unestablished basis must not manufacture an expectation"
        );
    }

    #[test]
    fn reject_reasons_explain_themselves() {
        let r = RejectReason::DataPolicy {
            policy: DataPolicy::Unknown,
        };
        assert!(r.explain().contains("zero retention"));
    }
}
