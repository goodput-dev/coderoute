//! [`ModelCard`] — what coderoute knows about a model.
//!
//! The card is deliberately split in two. [`Declared`] is what a provider's API
//! or our curated overlay states: a contract, trustworthy until it changes.
//! [`Measured`] is what our own traces observed: a sample, useful for prediction
//! and worthless as a promise. They are never merged into a single number,
//! because the interesting failures are exactly the disagreements — a model that
//! declares tool support and malforms 8% of tool calls is feasible but bad, and
//! the router needs to see both facts.

use serde::{Deserialize, Serialize};

use crate::{constraints::RequiredCapability, ids::ModelId};

/// What to assume about a model with no evidence at all.
///
/// ## Why not 1.0
///
/// It was 1.0, with the stated reason that an unmeasured model must be able to earn its way into the
/// catalogue rather than being frozen out by whatever happened to be measured first. That reasoning is
/// right and the number was wrong, and the combination was self-defeating.
///
/// Success is compared descending when models cannot be ranked on price — which is every Ollama model,
/// since the upstream publishes no per-token rate. So a model scoring 1.0 for having no evidence beats
/// one scoring 0.81 on nineteen successes out of twenty. The router therefore prefers whatever it knows
/// least about, every time, and never accumulates evidence on the models it has already measured. It
/// does not merely fail to exploit what it learned; it systematically prefers ignorance, and converges
/// on nothing.
///
/// Observed directly: with real rates learned for six models spanning 0.23 to 0.81, routing chose a
/// seventh variant with no evidence whatsoever.
///
/// ## Why this value
///
/// The conservative (lower-interval) estimate of the `Beta(3, 2)` prior the posterior itself uses, so "no
/// evidence" lands on the same scale as "some evidence" rather than off the top of it.
///
/// It was 0.473, from a `Beta(4, 1)` prior chosen on a guess. Measured, the pooled base rate is 0.609 and
/// the prior was optimistic by twenty points — with the consequence that 0.473 sat at the *top* of the
/// measured per-class range, so an untried model outranked every measured one and the router
/// systematically preferred what it knew nothing about.
///
/// 0.2 is deliberately pessimistic, and that is the right shape now that exploration exists as a policy.
/// Under greedy `Rules` an untried model should look unattractive, because the cost of a wrong pick is a
/// failed patch rather than a slightly worse score. Trying unknowns is `RouterPolicy::Ucb`'s job, where
/// the bonus makes it explicit, bounded and attributable — instead of the prior doing it by accident.
///
/// Kept numerically in step with `coderoute_store::outcomes::PRIOR_ALPHA` and `PRIOR_BETA` by a test in
/// that crate, which is the one place both are visible.
pub const UNPROVEN_SUCCESS: f32 = 0.2;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Upstream {
    /// Renamed to match [`Upstream::as_str`], which is what the config key, the model-id prefix and the
    /// `--upstream` filter all use. `rename_all = "snake_case"` derived `open_router`, so `models --json`
    /// printed a name that `models --upstream` would not accept.
    ///
    /// The alias keeps snapshots written before this readable. Without it every existing catalogue
    /// snapshot would fail to load, and the failure mode is a service that refuses to start because its
    /// cached catalogue is unreadable — for a cosmetic rename.
    #[serde(rename = "openrouter", alias = "open_router")]
    OpenRouter,
    OllamaCloud,
    /// OpenCode Go — a subscription over curated open models, OpenAI-compatible.
    ///
    /// Billed as a subscription with usage limits rather than per request, so it is a second
    /// `CostBasis::Subscription` upstream alongside Ollama Cloud. That matters for the benchmark: a
    /// single throttled account had become the binding constraint on every measurement, and the
    /// classes where routing would have something to prove are the ones short of evidence.
    ///
    /// Renamed explicitly: `rename_all = "snake_case"` derives `open_code_go` from `OpenCodeGo`, while
    /// `as_str` — which is what the config lookup and the model-id prefix use — returns `opencode_go`.
    /// Left alone, the same upstream would carry two names depending on whether a value had been through
    /// serde, so a snapshot written by one path would not be readable by the other.
    /// The alias covers snapshots written between this variant being added and being renamed. That was
    /// a window of one build, and it still produced an unreadable snapshot — which is the argument for
    /// aliasing on every rename rather than only when an old format is known to be in the wild.
    #[serde(rename = "opencode_go", alias = "open_code_go")]
    OpenCodeGo,
    /// Hetzner's experimental, OpenAI-compatible inference fleet.
    ///
    /// Free while experimental and governed by pooled token limits rather than a per-request price,
    /// so its models are deliberately left unpriced and use the subscription-style cost basis.
    Hetzner,
}

impl Upstream {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::OpenRouter => "openrouter",
            Self::OllamaCloud => "ollama_cloud",
            Self::OpenCodeGo => "opencode_go",
            Self::Hetzner => "hetzner",
        }
    }
}

/// Whether a provider retains request data.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DataPolicy {
    /// Provider does not retain or train on request data.
    Deny,
    /// Provider may retain request data.
    Allow,
    /// Not established. Treated as [`DataPolicy::Allow`] for feasibility —
    /// unknown must never satisfy a ZDR requirement.
    #[default]
    Unknown,
}

impl DataPolicy {
    /// Whether this policy satisfies a zero-data-retention requirement.
    pub fn satisfies_zdr(self) -> bool {
        matches!(self, Self::Deny)
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct Pricing {
    /// Whether these figures came from a source at all.
    ///
    /// Load bearing, and the reason this is not just four `f64`s. Ollama Cloud
    /// publishes no per-token pricing, so a defaulted `0.0` would make every model
    /// it serves appear **free** — and a cost-minimising router would then pick it
    /// unconditionally while reporting savings that do not exist. Unknown pricing
    /// has to be representable and distinguishable from zero.
    #[serde(default)]
    pub known: bool,
    /// A zero-cost tier rather than a cheap one.
    ///
    /// Load bearing for the same reason `known` is. A `$0.000000` rate is not the cheapest metered
    /// option — it is a *different product*: OpenRouter's free tier carries its own rate limits,
    /// data-retention terms and no availability commitment. Seventeen of 338 models quote it.
    ///
    /// Ranking it as "cheapest" is a degenerate optimum. A cost-minimising router handed a free
    /// tier will select it for every request, then be throttled into uselessness — having
    /// optimised precisely the number it was told to and produced a worse outcome, which is the
    /// failure mode `docs/routing.md` warns about for cost-per-token versus cost-per-accepted-patch.
    #[serde(default)]
    pub free_tier: bool,
    /// USD per million input tokens.
    pub input_per_mtok: f64,
    /// USD per million output tokens.
    pub output_per_mtok: f64,
    /// USD per million tokens read from cache. Where a provider quotes a
    /// multiplier rather than a rate, this is the derived rate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_read_per_mtok: Option<f64>,
    /// USD per million tokens written to cache.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write_per_mtok: Option<f64>,
}

impl Pricing {
    /// Known pricing, from explicit rates.
    pub fn known(input_per_mtok: f64, output_per_mtok: f64) -> Self {
        Self {
            known: true,
            // A rate of exactly zero is a free tier, not a bargain. Derived rather than passed so
            // no caller can construct a priced card that hides it.
            free_tier: input_per_mtok <= 0.0 && output_per_mtok <= 0.0,
            input_per_mtok,
            output_per_mtok,
            cache_read_per_mtok: None,
            cache_write_per_mtok: None,
        }
    }

    /// Whether this model can be ranked against others on cost.
    ///
    /// A free tier is excluded: it has a number, but ranking on it selects the free tier for every
    /// request and then gets throttled into uselessness.
    pub fn comparable_on_cost(&self) -> bool {
        self.known && !self.free_tier
    }

    /// Pricing that no source supplied. Not the same as free.
    pub fn unknown() -> Self {
        Self::default()
    }
}

/// Prompt-cache parameters.
///
/// These drive the switch-hysteresis arithmetic in the router, so they belong on
/// the card rather than being global constants — `min_prefix_tokens` in
/// particular is **not monotonic across model generations** (observed values
/// range over 512 / 1024 / 2048 / 4096), so a global constant would silently
/// mispredict for whole families.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct CacheParams {
    pub supported: bool,
    /// Shortest prefix that will actually cache. Below this, a breakpoint is
    /// accepted and silently does nothing.
    pub min_prefix_tokens: u32,
    /// Multiplier on input price to write an entry.
    pub write_multiplier: f64,
    /// Multiplier on input price to read an entry.
    pub read_multiplier: f64,
    /// Maximum `cache_control` breakpoints per request.
    pub max_breakpoints: u8,
    /// How far back a breakpoint searches for a prior entry, in content blocks.
    /// A turn appending more than this without an intermediate breakpoint misses
    /// the cache with no error.
    pub lookback_blocks: u16,
}

impl Default for CacheParams {
    fn default() -> Self {
        // Conservative: assume no caching until the catalog proves otherwise, so
        // an unknown model is never credited with savings it cannot deliver.
        Self {
            supported: false,
            min_prefix_tokens: u32::MAX,
            write_multiplier: 1.0,
            read_multiplier: 1.0,
            max_breakpoints: 0,
            lookback_blocks: 0,
        }
    }
}

impl CacheParams {
    /// Reads needed before a write pays for itself.
    pub fn break_even_reads(&self) -> f64 {
        let saved_per_read = 1.0 - self.read_multiplier;
        if saved_per_read <= 0.0 {
            return f64::INFINITY;
        }
        (self.write_multiplier - 1.0).max(0.0) / saved_per_read
    }
}

/// Facts a provider states.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Declared {
    pub context_window: u32,
    pub max_output_tokens: u32,
    pub supports_tools: bool,
    pub supports_vision: bool,
    pub supports_structured_output: bool,
    pub supports_reasoning: bool,
    pub pricing: Pricing,
    pub cache: CacheParams,
    pub data_policy: DataPolicy,
    #[serde(default)]
    pub moderated: bool,
    /// Tokenizer family, used to pick an estimator.
    #[serde(default)]
    pub tokenizer_family: String,
}

/// Facts our traces observed. All optional — absent means unmeasured, which is
/// never the same as zero.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Measured {
    pub samples: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latency_p50_ms: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latency_p95_ms: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub throughput_tok_s: Option<f32>,
    /// Multiplicative term of the estimator correction: how much this model's
    /// tokenizer expands content relative to our structural estimate.
    ///
    /// Paired with `overhead_tokens`, and useless without it. A single ratio was tried
    /// first and could not work — measured against real traffic the required correction
    /// was 0.37x on a 76-byte request and 1.46x on a 103KB one, because the error is
    /// dominated by a *fixed* per-request cost (rendered system scaffolding,
    /// `output_config`, `thinking`) that is proportionally huge when the prompt is small
    /// and negligible when it is large. Any single scalar fitted to one regime is wrong
    /// in the other, and averaging the two is wrong everywhere.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer_expansion: Option<f32>,
    /// Additive term: tokens this model charges for a request before any content.
    ///
    /// The term that makes the correction hold across request sizes. See
    /// `tokenizer_expansion`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overhead_tokens: Option<f32>,
    /// Fraction of responses whose cached prefix actually read from cache.
    /// The alarm metric: a collapse here means coderoute broke prefix stability.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_read_rate: Option<f32>,
    pub reliability: Reliability,
    /// Learned success rate, keyed by class.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub success_by_class: Vec<(String, ClassRate)>,
    /// Whether the upstream accepted a request carrying tools, established by probe.
    ///
    /// `Declared::supports_tools` is a `bool` with no room for "the provider did not say", so an
    /// upstream whose model list carries no capability data — OpenCode's does not — lands on `false`
    /// and every one of its models is refused as unable to use tools. For an agentic router that is
    /// the whole fleet, silently, on missing metadata rather than on any stated limitation.
    ///
    /// Observation is the tiebreak the type split already implies: absent means unprobed, and a
    /// probe that succeeded outranks a default that was never a claim.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supports_tools: Option<bool>,
}

/// What is known about one model's success on one class.
///
/// ## Why this is not just an `f32`
///
/// It was, and the missing observation count blocked three separate pieces of work: hierarchical
/// shrinkage needed it to weigh a class against its parent, the agreement report needed it to exclude a
/// channel too thin to compare, and UCB needs it to size a confidence interval. The first two were solved
/// by computing in the store and passing a number through, which worked but meant the router could not
/// tell a rate from fifty observations from one drawn from three.
///
/// A rate without its evidence is not enough to route on, so both travel together.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ClassRate {
    /// What the router should act on: the conservative estimate, already shrunk toward the class's parent.
    pub rate: f32,
    /// Judged observations behind it. Zero means the rate is entirely prior.
    #[serde(default)]
    pub observations: u32,
}

impl ClassRate {
    pub fn new(rate: f32, observations: u32) -> Self {
        Self { rate, observations }
    }

    /// The exploration bonus for this arm: `c·√(ln N / n)`.
    ///
    /// Wide when an arm has been tried rarely, narrow when it has been tried often, and it collapses to
    /// nothing as evidence accumulates — so a policy adding this to the rate explores what it does not
    /// know rather than what looks bad.
    ///
    /// An arm with no observations gets the largest bonus there is rather than a division by zero: never
    /// having been tried is precisely the state exploration exists to resolve.
    pub fn exploration_bonus(&self, total_observations: u32, c: f64) -> f64 {
        if self.observations == 0 {
            return c;
        }
        let n = f64::from(self.observations);
        let total = f64::from(total_observations.max(1));
        c * (total.ln().max(0.0) / n).sqrt()
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Reliability {
    /// Fraction of tool calls that arrived malformed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_malform_rate: Option<f32>,
    /// Fraction of assessable, tools-offered responses that emitted no tool call.
    ///
    /// Observational context, not a failure rate: prose can be the correct response. Kept separate
    /// so implicit success rates can disclose their missing-not-at-random conditioning without
    /// inventing labels for the missing turns.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_decline_rate: Option<f32>,
    /// Fraction of schema-constrained responses that violated the schema.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub json_schema_violation_rate: Option<f32>,
    /// Rolling non-throttle error rate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_rate: Option<f32>,
    /// Rolling 429 rate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub throttle_rate: Option<f32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelCard {
    pub id: ModelId,
    pub upstream: Upstream,
    /// Upstream's own identifier, as sent on the wire.
    pub upstream_model: String,
    /// Specific serving provider to pin to, where the upstream fans one model
    /// out across several. Unpinned traffic thrashes the prefix cache, since
    /// each provider keeps its own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pinned_provider: Option<String>,
    #[serde(default)]
    pub family: String,
    pub declared: Declared,
    #[serde(default)]
    pub measured: Measured,
    /// Health score in `[0, 1]`, derived from recent errors and throttling.
    #[serde(default = "one")]
    pub health: f32,
}

fn one() -> f32 {
    1.0
}

impl ModelCard {
    /// Probability this model can *participate* in an agentic turn, as far as we can observe.
    ///
    /// Explicitly **not** a task-success predictor. Task success is decided by the harness's
    /// verifier, which coderoute never sees. What it observes is whether the model emits tool calls
    /// a harness can execute — and a model that cannot do that cannot complete an agentic task at
    /// any price.
    ///
    /// So this is a capability floor. It exists because the routing objective is
    /// `E[cost | m] / P̂(success | m)` and the denominator was `1.0` for every model, which made
    /// `cheapest-known` prefer a model 200x cheaper regardless of whether it could form a tool
    /// call. Fixing that is worth doing even though the harder question — will it *succeed* —
    /// needs the labelled corpus.
    ///
    /// Returns `1.0` when nothing has been observed. An unmeasured model is not assumed bad: that
    /// would freeze the catalogue at whatever was measured first and never let a new model earn its
    /// way in.
    /// Probability this model completes a task of `class`, as far as anything is known.
    ///
    /// A strict hierarchy rather than a blend:
    ///
    /// 1. **Reported verifier outcomes for this exact class**, when any exist. This is the real
    ///    thing — tests passed or did not — and the sharpest signal available.
    /// 2. **Each level of [`crate::class::backoff_chain`]** in turn — `iac/debug/*`, then `iac/*`,
    ///    then `*/debug/*`. Progressively coarser, each a great deal better than nothing, and what
    ///    carries a newly seen shape until that shape has earned its own evidence.
    /// 3. **The observable capability floor** otherwise. Weaker still, but it is what coderoute can
    ///    see without being told.
    /// 4. **[`UNPROVEN_SUCCESS`]** when nothing is known — uncertain, not optimal.
    ///
    /// Backoff rather than a weighted blend, for the same reason the levels supersede rather than
    /// multiply: the coarse rate is not independent evidence about the fine bucket, it is the same
    /// question asked less precisely. Averaging them would let a large, mostly-irrelevant pool drag
    /// a specific measurement toward the ecosystem mean — which is exactly the averaging-away this
    /// hierarchy exists to prevent.
    ///
    /// Superseding rather than multiplying, because the two are not independent: a model that
    /// malforms half its tool calls will already be failing tasks, so its measured success rate
    /// *contains* its capability problem. Multiplying would count the same defect twice and push a
    /// merely-mediocre model below a genuinely broken one.
    pub fn predicted_success(&self, class: &str, min_samples: u64) -> f32 {
        // `min_samples` was accepted and then ignored here, which quietly disabled the backoff chain.
        //
        // Hierarchical shrinkage populates a cell whether or not anything was observed in it, so nearly
        // every key in the chain *exists*. A lookup that stops at the first key present therefore always
        // stops at level one, and the more general levels below it are unreachable. Measured on a
        // planted structure: a request for `architect` work on a stack with no architect evidence read
        // `direct/web/architect/*` — an inherited value from a debug-dominated parent, identical across
        // two unrelated stacks — at 0.81 for the weak model against 0.89 for the strong one, and routed
        // to the wrong one. `*/*/architect/*`, one level further down and carrying the real evidence,
        // said 0.88 against 0.22 and was never consulted.
        //
        // Requiring direct evidence to stop at a level is what makes the chain a chain.
        let lookup = |want: &str| {
            self.measured
                .success_by_class
                .iter()
                .find(|(c, _)| c == want)
                .filter(|(_, r)| u64::from(r.observations) >= min_samples)
                .map(|(_, r)| r.rate)
        };
        if let Some(rate) = lookup(class) {
            return rate;
        }
        // The chain is derived here rather than passed in, so no caller can forget it or supply a
        // different order than the store aggregated by.
        for level in crate::class::backoff_chain(class) {
            if let Some(rate) = lookup(&level) {
                return rate;
            }
        }
        self.predicted_capability(min_samples)
    }

    /// Probability this model completes a request that draws on **several** knowledge domains.
    ///
    /// ## Why the minimum and not the mean
    ///
    /// Capability across domains is conjunctive. Provisioning an EKS cluster with Terraform on AWS needs
    /// Kubernetes, AWS and Terraform knowledge, and the request fails if the model is weak at any one of
    /// them — a strong AWS rate does not rescue a model that cannot read a `readinessProbe`.
    ///
    /// Averaging would let a strong domain mask a weak one, which is exactly the averaging-away the
    /// ecosystem axis exists to prevent, reintroduced one level up. Multiplying would be right if the
    /// domains were independent failure modes, and they are not: the same missing knowledge usually
    /// causes one failure rather than several, so a product understates capability sharply on a
    /// three-domain request. The minimum is the honest middle — the binding constraint.
    ///
    /// `classes` is one class key per domain, each already built with that domain as the primary. Empty
    /// falls back to the capability floor, because a request drawing on no recognised domain has nothing
    /// to be conjunctive over.
    pub fn predicted_success_across(&self, classes: &[String], min_samples: u64) -> f32 {
        classes
            .iter()
            .map(|c| self.predicted_success(c, min_samples))
            .min_by(f32::total_cmp)
            .unwrap_or_else(|| self.predicted_capability(min_samples))
    }

    /// What is known about this model on a class, walking the same backoff chain as `predicted_success`.
    ///
    /// Returns the evidence as well as the rate, which is what an exploration policy needs: a rate alone
    /// cannot say whether it is worth testing.
    pub fn class_rate(&self, class: &str) -> Option<ClassRate> {
        let lookup = |want: &str| {
            self.measured
                .success_by_class
                .iter()
                .find(|(c, _)| c == want)
                .map(|(_, r)| *r)
        };
        lookup(class).or_else(|| {
            crate::class::backoff_chain(class)
                .into_iter()
                .find_map(|level| lookup(&level))
        })
    }

    pub fn predicted_capability(&self, min_samples: u64) -> f32 {
        if self.measured.samples < min_samples {
            return UNPROVEN_SUCCESS;
        }
        match self.measured.reliability.tool_call_malform_rate {
            // Floored well above zero. A model observed malforming everything so far should be
            // heavily penalised, not made infinitely expensive — the sample may be small, and a
            // zero would make the score `inf` and remove it from consideration permanently with no
            // way back.
            Some(rate) => (1.0 - rate).max(0.05),
            None => UNPROVEN_SUCCESS,
        }
    }

    /// Apply this model's measured residual to a structural token estimate.
    ///
    /// Per-model rather than global: the same request genuinely costs a different number
    /// of tokens on different models, so correcting once before the candidate loop would
    /// apply one model's tokenizer to all of them.
    ///
    /// Returns the estimate unchanged when nothing has been measured — an uncorrected
    /// estimate is honest, whereas a correction borrowed from another model is not.
    pub fn correct_estimate(&self, structural: u32) -> u32 {
        let scaled = match self.measured.tokenizer_expansion {
            Some(k) if k > 0.0 => f64::from(structural) * f64::from(k),
            _ => f64::from(structural),
        };
        let with_overhead = scaled + f64::from(self.measured.overhead_tokens.unwrap_or(0.0));
        // Saturating rather than wrapping: an absurd fitted coefficient must make a
        // model look infeasible, never make a huge request look tiny.
        with_overhead.clamp(0.0, f64::from(u32::MAX)) as u32
    }

    /// Whether the model declares the given capability.
    ///
    /// Reads declared facts only, with one exception. A model with a poor *measured* record still
    /// declares the capability and stays feasible — its record affects the score,
    /// not eligibility. Conflating the two would silently make a bad model
    /// invisible instead of expensive.
    ///
    /// The exception is tool support, where a probe outranks the declaration in *both* directions:
    /// `Declared::supports_tools` cannot express "the provider did not say", so a probe is the only
    /// evidence that exists for an upstream publishing no capability metadata, and a probe that was
    /// *refused* is direct evidence against a provider that overclaimed. See
    /// [`Measured::supports_tools`]. This is not the measured-record case above — it is a fact about
    /// the API surface, observed because it was not stated, not a judgement about quality.
    pub fn declares(&self, cap: RequiredCapability) -> bool {
        match cap {
            RequiredCapability::Tools => self
                .measured
                .supports_tools
                .unwrap_or(self.declared.supports_tools),
            RequiredCapability::Vision => self.declared.supports_vision,
            RequiredCapability::StructuredOutput => self.declared.supports_structured_output,
            RequiredCapability::Reasoning => self.declared.supports_reasoning,
            RequiredCapability::PromptCache => self.declared.cache.supported,
        }
    }

    /// Cost in USD of `tokens` fresh input tokens.
    pub fn input_cost(&self, tokens: u32) -> f64 {
        f64::from(tokens) / 1e6 * self.declared.pricing.input_per_mtok
    }

    pub fn output_cost(&self, tokens: u32) -> f64 {
        f64::from(tokens) / 1e6 * self.declared.pricing.output_per_mtok
    }

    /// Cost of reading `tokens` from an already-warm cache.
    pub fn cache_read_cost(&self, tokens: u32) -> f64 {
        if !self.declared.cache.supported {
            return self.input_cost(tokens);
        }
        match self.declared.pricing.cache_read_per_mtok {
            Some(rate) => f64::from(tokens) / 1e6 * rate,
            None => self.input_cost(tokens) * self.declared.cache.read_multiplier,
        }
    }

    /// Cost of writing `tokens` into the cache.
    pub fn cache_write_cost(&self, tokens: u32) -> f64 {
        if !self.declared.cache.supported {
            return self.input_cost(tokens);
        }
        match self.declared.pricing.cache_write_per_mtok {
            Some(rate) => f64::from(tokens) / 1e6 * rate,
            None => self.input_cost(tokens) * self.declared.cache.write_multiplier,
        }
    }

    /// Whether a prefix of `tokens` is long enough to cache at all.
    pub fn prefix_is_cacheable(&self, tokens: u32) -> bool {
        self.declared.cache.supported && tokens >= self.declared.cache.min_prefix_tokens
    }

    /// Whether this model's cost figures came from a source.
    ///
    /// A model with unknown pricing cannot be compared on cost. The router must
    /// treat it explicitly rather than reading its zeroes as "free" — see
    /// [`Pricing::known`].
    pub fn pricing_is_known(&self) -> bool {
        self.declared.pricing.known
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_upstream_serialises_as_its_own_as_str() {
        // These are two independent spellings of the same value: `as_str` names the config key and the
        // model-id prefix, serde names it in snapshots and JSON output. `rename_all = "snake_case"`
        // derived `open_code_go` from `OpenCodeGo` while `as_str` said `opencode_go`, so a catalogue
        // snapshot written by one path was unreadable by the other — silently, as an upstream nobody
        // recognised.
        for up in [
            Upstream::OpenRouter,
            Upstream::OllamaCloud,
            Upstream::OpenCodeGo,
            Upstream::Hetzner,
        ] {
            let json = serde_json::to_string(&up).unwrap();
            assert_eq!(
                json.trim_matches('"'),
                up.as_str(),
                "{up:?} serialises as {json} but as_str says {}",
                up.as_str()
            );
            // And round-trips, so a snapshot can be read back.
            let back: Upstream = serde_json::from_str(&json).unwrap();
            assert_eq!(back, up);
        }
    }

    #[test]
    fn the_sharpest_available_level_wins() {
        // Backoff, in the order it is documented. The finest evidence available wins; a coarser rate is
        // the same question asked less precisely, not independent evidence to blend in — averaging them
        // would drag a real measurement toward a mostly-irrelevant pool.
        let mut m = card(1.0, CacheParams::default());
        m.measured.samples = 100;
        m.measured.reliability.tool_call_malform_rate = Some(0.5);
        m.measured.success_by_class = vec![
            ("*/*/debug/*".into(), ClassRate::new(0.10, 20)),
            ("*/iac/*/*".into(), ClassRate::new(0.20, 20)),
            ("codex/*/*/*".into(), ClassRate::new(0.30, 20)),
            ("codex/iac/*/*".into(), ClassRate::new(0.40, 20)),
            ("codex/iac/debug/*".into(), ClassRate::new(0.50, 20)),
            (
                "codex/iac/debug/sm/fewtools/first".into(),
                ClassRate::new(0.90, 20),
            ),
        ];

        // Exact.
        let exact = "codex/iac/debug/sm/fewtools/first";
        assert!((m.predicted_success(exact, 5) - 0.90).abs() < 1e-6);

        // Then each level in turn as the finer ones are removed, which is the whole chain walked from
        // the inside out.
        // The kind rollup is consulted second, straight after the exact triple: evidence about this
        // *kind of work* outranks evidence about this harness-and-ecosystem with the kind dropped.
        let expected = [
            ("codex/iac/debug/sm/fewtools/first", 0.50),
            ("codex/iac/debug/*", 0.10),
            ("*/*/debug/*", 0.40),
            ("codex/iac/*/*", 0.30),
            ("codex/*/*/*", 0.20),
        ];
        for (remove, want) in expected {
            m.measured.success_by_class.retain(|(c, _)| c != remove);
            let got = m.predicted_success(exact, 5);
            assert!(
                (got - want).abs() < 1e-6,
                "after removing {remove}, expected {want} got {got}"
            );
        }

        // Nothing left anywhere in the chain: the capability floor, 1.0 - 0.5 malform rate.
        m.measured.success_by_class.clear();
        assert!((m.predicted_success(exact, 5) - 0.50).abs() < 1e-6);
    }

    #[test]
    fn a_multi_domain_request_is_bound_by_the_weakest_domain() {
        // The property. A model fluent in AWS and weak at Kubernetes must not be chosen for a request
        // needing both on the strength of its AWS rate.
        let mut m = card(1.0, CacheParams::default());
        m.measured.samples = 100;
        m.measured.reliability.tool_call_malform_rate = Some(0.5);
        m.measured.success_by_class = vec![
            ("*/aws/*/*".into(), ClassRate::new(0.95, 20)),
            ("*/k8s/*/*".into(), ClassRate::new(0.20, 20)),
            ("*/iac/*/*".into(), ClassRate::new(0.80, 20)),
        ];

        let single = ["direct/aws/debug/xs/fewtools/first/nothink".to_owned()];
        let across = [
            "direct/aws/debug/xs/fewtools/first/nothink".to_owned(),
            "direct/k8s/debug/xs/fewtools/first/nothink".to_owned(),
            "direct/iac/debug/xs/fewtools/first/nothink".to_owned(),
        ];

        assert!((m.predicted_success_across(&single, 5) - 0.95).abs() < 1e-6);
        assert!(
            (m.predicted_success_across(&across, 5) - 0.20).abs() < 1e-6,
            "the weakest domain binds, not the strongest and not the mean"
        );
        // Not a product: 0.95 * 0.20 * 0.80 = 0.152 would understate a model that fails for one reason.
        assert!(m.predicted_success_across(&across, 5) > 0.15);
    }

    #[test]
    fn no_domains_falls_back_to_the_capability_floor() {
        // A request drawing on no recognised domain has nothing to be conjunctive over, and must not
        // read as zero.
        let mut m = card(1.0, CacheParams::default());
        m.measured.samples = 100;
        m.measured.reliability.tool_call_malform_rate = Some(0.3);
        assert!((m.predicted_success_across(&[], 5) - 0.7).abs() < 1e-6);
    }

    #[test]
    fn a_decline_rate_is_context_not_an_automatic_capability_penalty() {
        let mut m = card(1.0, CacheParams::default());
        m.measured.samples = 100;
        let before = m.predicted_capability(5);
        m.measured.reliability.tool_decline_rate = Some(1.0);
        assert_eq!(
            m.predicted_capability(5),
            before,
            "prose can be correct; decline needs an experiment, not an invented failure label"
        );
    }

    #[test]
    fn unrelated_axes_share_nothing() {
        // The point of having three axes. Evidence about Codex doing IaC debugging must not answer a
        // question about Claude Code doing React reviews.
        let mut m = card(1.0, CacheParams::default());
        m.measured.samples = 100;
        m.measured.reliability.tool_call_malform_rate = Some(0.5);
        m.measured.success_by_class = vec![("codex/iac/debug/*".into(), ClassRate::new(0.90, 20))];
        assert!(
            (m.predicted_success("claude-code/web/review/sm/fewtools/first", 5) - 0.50).abs()
                < 1e-6,
            "an unrelated class must fall to the floor, not borrow another cell's rate"
        );
    }

    #[test]
    fn a_rollup_does_not_look_up_its_own_rollup() {
        // A rollup's chain is empty by construction. Without that, `codex/*/*/*` would derive itself —
        // a redundant lookup of the key that just missed, and an invitation to an infinite regress in
        // any future refactor.
        let mut m = card(1.0, CacheParams::default());
        m.measured.samples = 100;
        m.measured.reliability.tool_call_malform_rate = Some(0.2);
        m.measured.success_by_class = vec![("codex/*/*/*".into(), ClassRate::new(0.40, 20))];

        assert!((m.predicted_success("codex/*/*/*", 5) - 0.40).abs() < 1e-6);
        // A harness with no evidence at all: straight to the floor, no regress.
        assert!((m.predicted_success("aider/*/*/*", 5) - 0.80).abs() < 1e-6);
    }

    #[test]
    fn an_unmeasured_model_is_pessimistic_rather_than_optimistic() {
        // The property changed when the prior was recalibrated, and the change is deliberate.
        //
        // At 0.473 — the conservative estimate of a `Beta(4, 1)` prior chosen on a guess — an untried
        // model outranked every model measured on a hard class, so the router preferred what it knew
        // nothing about. That is exploration, done by the prior, uncontrolled and unattributable.
        //
        // At 0.2 an untried model is unattractive under the greedy `Rules` policy, which is correct: the
        // cost of a wrong pick is a failed patch, and a known quantity is worth more than an unknown one
        // with the same expected value. Trying unknowns is `RouterPolicy::Ucb`'s job, where the bonus is
        // explicit and bounded.
        let m = card(1.0, CacheParams::default());
        let unproven = m.predicted_success("claude-code/rust/debug/sm/fewtools/first/nothink", 5);
        assert!((unproven - UNPROVEN_SUCCESS).abs() < 1e-6);

        // Still not assumed *broken*: a model demonstrated to malform almost everything floors lower, so
        // an untried model can still earn its way in ahead of one that has proved it cannot work.
        let mut hopeless = card(1.0, CacheParams::default());
        hopeless.measured.samples = 100;
        hopeless.measured.reliability.tool_call_malform_rate = Some(1.0);
        let class = "claude-code/rust/debug/sm/fewtools/first/nothink";
        assert!(
            unproven > hopeless.predicted_success(class, 5),
            "an untried model must still beat one proved broken: {unproven} vs {}",
            hopeless.predicted_success(class, 5)
        );

        // And a proven-good model beats it comfortably.
        let mut good = card(1.0, CacheParams::default());
        good.measured.success_by_class =
            vec![("claude-code/*/*/*".into(), ClassRate::new(0.81, 40))];
        assert!(good.predicted_success(class, 5) > unproven);

        // But a model *measured* at 0.23 is now preferred to an unknown, which is the substantive
        // change: under greedy routing, evidence of mediocrity beats absence of evidence.
        let mut mediocre = card(1.0, CacheParams::default());
        mediocre.measured.success_by_class =
            vec![("claude-code/*/*/*".into(), ClassRate::new(0.23, 40))];
        assert!(
            mediocre.predicted_success(class, 5) > unproven,
            "a known 0.23 should outrank an unknown under a policy that does not explore"
        );
    }

    pub(super) fn card(input_per_mtok: f64, cache: CacheParams) -> ModelCard {
        ModelCard {
            id: ModelId::new("test:model"),
            upstream: Upstream::OpenRouter,
            upstream_model: "vendor/model".into(),
            pinned_provider: None,
            family: "test".into(),
            declared: Declared {
                context_window: 200_000,
                max_output_tokens: 32_000,
                supports_tools: true,
                supports_vision: false,
                supports_structured_output: true,
                supports_reasoning: false,
                pricing: Pricing::known(input_per_mtok, input_per_mtok * 5.0),
                cache,
                data_policy: DataPolicy::Deny,
                moderated: false,
                tokenizer_family: "cl100k".into(),
            },
            measured: Measured::default(),
            health: 1.0,
        }
    }

    fn caching() -> CacheParams {
        CacheParams {
            supported: true,
            min_prefix_tokens: 1024,
            write_multiplier: 1.25,
            read_multiplier: 0.1,
            max_breakpoints: 4,
            lookback_blocks: 20,
        }
    }

    #[test]
    fn switching_models_can_cost_more_than_staying_put() {
        // The finding that drives switch hysteresis: with a 15k stable prefix,
        // moving from a $5/MTok model to a $1/MTok one costs *more* on the
        // switching turn, because a cache write on the cheap model outweighs a
        // cache read on the expensive one.
        let expensive = card(5.0, caching());
        let cheap = card(1.0, caching());
        let prefix = 15_000;

        let stay = expensive.cache_read_cost(prefix);
        let switch = cheap.cache_write_cost(prefix);

        assert!(
            (stay - 0.0075).abs() < 1e-9,
            "cache read on $5 model: {stay}"
        );
        assert!(
            (switch - 0.01875).abs() < 1e-9,
            "cache write on $1 model: {switch}"
        );
        assert!(
            switch > stay * 2.0,
            "the cheaper model must be recognised as more expensive on the \
             switching turn, or the router will thrash"
        );
    }

    #[test]
    fn switch_pays_back_in_about_two_turns() {
        let expensive = card(5.0, caching());
        let cheap = card(1.0, caching());
        let prefix = 15_000;

        let penalty = cheap.cache_write_cost(prefix) - expensive.cache_read_cost(prefix);
        let saving_per_turn = expensive.cache_read_cost(prefix) - cheap.cache_read_cost(prefix);
        let payback = penalty / saving_per_turn;

        assert!(
            (1.0..=3.0).contains(&payback),
            "payback should land near the documented 2-read break-even, got {payback}"
        );
    }

    #[test]
    fn short_prefixes_are_not_cacheable() {
        let c = card(5.0, caching());
        assert!(!c.prefix_is_cacheable(1023));
        assert!(c.prefix_is_cacheable(1024));
    }

    #[test]
    fn non_caching_models_charge_full_input_price() {
        let c = card(5.0, CacheParams::default());
        let tokens = 10_000;
        assert_eq!(c.cache_read_cost(tokens), c.input_cost(tokens));
        assert_eq!(c.cache_write_cost(tokens), c.input_cost(tokens));
        assert!(
            !c.prefix_is_cacheable(1_000_000),
            "a model with unknown cache params must not be assumed cacheable"
        );
    }

    #[test]
    fn unknown_data_policy_does_not_satisfy_zdr() {
        assert!(DataPolicy::Deny.satisfies_zdr());
        assert!(!DataPolicy::Allow.satisfies_zdr());
        assert!(
            !DataPolicy::Unknown.satisfies_zdr(),
            "unknown must fail closed: a ZDR tenant cannot be served by a \
             provider whose policy we never established"
        );
        assert!(!DataPolicy::default().satisfies_zdr());
    }

    #[test]
    fn break_even_matches_the_five_minute_ttl() {
        assert!((caching().break_even_reads() - 0.2777).abs() < 0.01);
        assert_eq!(
            CacheParams::default().break_even_reads(),
            f64::INFINITY,
            "a model with no read discount can never amortise a write"
        );
    }

    #[test]
    fn unknown_pricing_is_distinguishable_from_free() {
        // Ollama Cloud publishes no per-token rates. If unknown collapsed to 0.0,
        // a cost-minimising router would pick it unconditionally and report savings
        // that do not exist.
        let mut c = card(5.0, caching());
        assert!(c.pricing_is_known());

        c.declared.pricing = Pricing::unknown();
        assert!(!c.pricing_is_known());
        assert_eq!(
            c.input_cost(1_000_000),
            0.0,
            "the arithmetic still yields zero — which is exactly why the `known` \
             flag has to be checked rather than inferred from the number"
        );

        let free = card(0.0, caching());
        assert!(
            free.pricing_is_known(),
            "a genuinely-zero published price is known pricing, not absent pricing"
        );
    }

    #[test]
    fn measured_weakness_does_not_remove_declared_capability() {
        let mut c = card(5.0, caching());
        c.measured.reliability.tool_call_malform_rate = Some(0.4);
        assert!(
            c.declares(RequiredCapability::Tools),
            "a flaky model is still feasible — it should be penalised by score, \
             not made invisible"
        );
    }
    #[test]
    fn an_unmeasured_card_leaves_the_estimate_alone() {
        let c = card(1.0, caching());
        assert_eq!(
            c.correct_estimate(10_000),
            10_000,
            "borrowing another model's correction would be worse than not correcting"
        );
    }

    #[test]
    fn both_correction_terms_are_applied() {
        let mut c = card(1.0, caching());
        c.measured.tokenizer_expansion = Some(1.1);
        c.measured.overhead_tokens = Some(250.0);
        assert_eq!(c.correct_estimate(1_000), 1_350);
        // The additive term is what makes a tiny request come out right.
        assert_eq!(c.correct_estimate(10), 261);
    }

    #[test]
    fn an_absurd_coefficient_cannot_make_a_huge_request_look_small() {
        // Saturating rather than wrapping. If a bad fit ever escaped the guards, the
        // failure must be "no model looks big enough", never "everything fits".
        let mut c = card(1.0, caching());
        c.measured.tokenizer_expansion = Some(f32::MAX);
        assert_eq!(c.correct_estimate(1_000_000), u32::MAX);
    }
}

#[cfg(test)]
mod backoff_tests {
    use super::*;

    fn card_with(rates: &[(&str, f32, u32)]) -> ModelCard {
        // Reuses the fixture in the sibling test module so this stays one definition of "a card".
        let mut c = super::tests::card(1.0, CacheParams::default());
        c.measured.success_by_class = rates
            .iter()
            .map(|(k, r, n)| {
                (
                    (*k).to_owned(),
                    ClassRate {
                        rate: *r,
                        observations: *n,
                    },
                )
            })
            .collect();
        c
    }

    /// A level with no direct evidence must not end the backoff.
    ///
    /// Shrinkage populates cells that were never observed, so "the key exists" is not evidence. Before
    /// this, level one always hit and every level below it was dead code — which routed an `architect`
    /// request on an unseen stack using a value inherited from a debug-dominated parent.
    #[test]
    fn backoff_skips_levels_without_direct_evidence() {
        let class = "direct/web/architect/xs/fewtools/first/nothink";
        let card = card_with(&[
            // Present but unevidenced: the inherited value, and the wrong answer.
            ("direct/web/architect/*", 0.81, 1),
            // The level that actually saw architect work.
            ("*/*/architect/*", 0.88, 36),
        ]);
        assert_eq!(card.predicted_success(class, 3), 0.88);
        // With the floor lowered to accept it, the thin level wins again -- so the chain is being
        // walked, and it is `min_samples` doing the work rather than the ordering.
        assert_eq!(card.predicted_success(class, 1), 0.81);
    }

    /// A well-evidenced specific level still beats a general one, or the fix would have thrown away the
    /// specificity the chain exists to provide.
    #[test]
    fn a_well_evidenced_specific_level_still_wins() {
        let class = "direct/web/architect/xs/fewtools/first/nothink";
        let card = card_with(&[
            ("direct/web/architect/*", 0.40, 50),
            ("*/*/architect/*", 0.88, 36),
        ]);
        assert_eq!(card.predicted_success(class, 3), 0.40);
    }
}
