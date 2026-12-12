//! Verifier-decided task outcomes, and the posterior they feed.
//!
//! ## The join problem this solves
//!
//! coderoute knows which model served which session. It does **not** know whether the task
//! succeeded — that is decided by the harness's verifier, which runs tests coderoute never sees.
//! The harness, symmetrically, does not know which model was used: it sent `model: "auto"`.
//!
//! So neither side can compute `P̂(success | m)` alone, and there was no shared identifier to join
//! on. coderoute now returns its session id on every routed response, and a reporter posts the
//! verdict back against that id. The join is exact — no time-window correlation, which would
//! silently mis-attribute under concurrency.
//!
//! ## Why a posterior rather than a running ratio
//!
//! A ratio treats one observation as certain. With three trials a model that failed once looks 33%
//! worse than one that failed none, and the router would act on noise. A Beta-Bernoulli posterior
//! makes the strength of evidence explicit, so an unproven model is *uncertain* rather than *bad*.
//!
//! The prior is `Beta(4, 1)` — mean 0.8. Chosen because a capable model on these tasks passes
//! roughly four in five (the eval run observed 4 of 5, the one failure being throttle exhaustion),
//! so it takes several genuine failures to move the estimate materially. `Beta(1, 1)` would have let
//! a single failure drop a model to 0.33 and effectively exile it on one bad trial.
//!
//! ## Learning is independent of trace retention
//!
//! Traces are temporary and per-user: they hold prompts, model choices and per-tenant spend, and a
//! deployment may keep them only for the life of a session. Learning cannot depend on them.
//!
//! So an outcome row is self-contained and non-identifying. It carries the model, the coarse content
//! free context class, the verdict, and a *hash* of the session — never the session key itself, which
//! contains the tenant. Prompts, sessions, decisions and per-tenant spend can all be discarded and
//! the counters still learn.
//!
//! The obvious alternative — joining outcomes to decisions at read time — was the first design and is
//! wrong under this constraint. Pruning traces would make every posterior *evaporate*: not fail
//! loudly, but report zero observations as though nothing had ever been learned.
//!
//! ## And it pools across tenants, deliberately
//!
//! The posterior is keyed on `(model, context class)` with no tenant. One tenant's sessions are far
//! too few to learn anything from; pooling is what makes the estimate mean something. That is
//! acceptable only because the class carries no content — see
//! `coderoute_fingerprint::context_class` — so what accumulates is knowledge about the *shape* of
//! work rather than about anyone's work. A k-anonymity floor on distinct sessions guards the
//! remaining risk, which is a bucket small enough to be attributable to one tenant's traffic.
//!
//! ## Exploration is deliberately absent here
//!
//! A bandit explores by construction, and in a coding agent an exploratory choice buys a *failed
//! patch* — orders of magnitude more expensive than a suboptimal-but-working model. So this exposes
//! the posterior and its uncertainty; whether to explore is the router's decision and is off by
//! default. That is a considered restriction, not an omission.

use coderoute_core::{ModelId, SessionKey};
use rusqlite::params;
use serde::{Deserialize, Serialize};

use crate::trace::{Error, Result, TraceStore};

/// What a verifier decided about one task.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// The task's own verifier passed — tests green, patch applied.
    Accepted,
    /// The verifier ran and failed. Attributable to the model.
    Rejected,
    /// The attempt could not be judged: throttled out, infrastructure failure, cancelled.
    ///
    /// Recorded but **excluded from the posterior**. A throttle exhaustion is not the model failing
    /// the task, and counting it would penalise whichever model happened to be routed to during an
    /// upstream outage. The eval run made this concrete: one of five tasks "failed" in 0.295s,
    /// having never reached a model.
    Inconclusive,
}

impl Verdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Accepted => "accepted",
            Self::Rejected => "rejected",
            Self::Inconclusive => "inconclusive",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "accepted" => Some(Self::Accepted),
            "rejected" => Some(Self::Rejected),
            "inconclusive" => Some(Self::Inconclusive),
            _ => None,
        }
    }

    /// Whether this verdict informs the posterior.
    pub fn is_conclusive(self) -> bool {
        !matches!(self, Self::Inconclusive)
    }
}

/// Where an outcome came from, and how much it is worth.
///
/// ## Why this is not one pool
///
/// A verifier verdict says tests passed. An implicit verdict says a tool call was executable, which is a
/// far weaker claim about a different thing — a model can call `edit_file` with valid arguments and make
/// the code worse, and no tool result will say so.
///
/// Implicit evidence also arrives in vastly greater volume: every agentic turn produces some, while a
/// verifier verdict needs a test suite and a reporter. Merged, the weak evidence would swamp the strong
/// and quietly redefine what the success rate means, with nothing in the number to show it had happened.
///
/// So the two never merge. Routing prefers verifier evidence wherever it exists and falls back to
/// implicit only in its absence — the same discipline as declared-versus-measured facts on a `ModelCard`,
/// for the same reason: the interesting failures are the disagreements.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    /// A verifier ran and decided. Tests passed or did not.
    Verifier,
    /// Read off the wire from a later turn's tool results. Nobody reported anything.
    Implicit,
}

impl Source {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Verifier => "verifier",
            Self::Implicit => "implicit",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "verifier" => Some(Self::Verifier),
            "implicit" => Some(Self::Implicit),
            _ => None,
        }
    }
}

fn default_source() -> Source {
    Source::Verifier
}

/// A reported outcome.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Report {
    /// The session id coderoute returned on the response.
    ///
    /// Either this or `run_tag` identifies what the verdict is about. A session is the natural unit
    /// when the reporter saw the response headers; a run tag is what a bench rig has, because it
    /// controls `base_url` and nothing else.
    #[serde(default)]
    pub session: String,
    /// The `/r/<tag>/` prefix the requests arrived on.
    #[serde(default)]
    pub run_tag: String,
    pub verdict: Verdict,
    /// What kind of task this was, so success can be learned per class.
    ///
    /// A model good at a one-line fix may be poor at a multi-file refactor, and a single pooled rate
    /// would average those into a number that describes neither.
    #[serde(default = "default_class")]
    pub task_class: String,
    /// Free-form context for a human reading the trace.
    #[serde(default)]
    pub detail: String,
    /// Where this came from. Defaults to `Verifier`, because anything arriving over `/v1/outcomes` was
    /// reported by something that ran a check.
    #[serde(default = "default_source")]
    pub source: Source,
}

fn default_class() -> String {
    "unclassified".to_owned()
}

/// One model's learned rate for one class, with everything needed to judge how much to trust it.
///
/// A named type rather than a tuple because the five parts mean quite different things and the
/// distinctions are the point: `posterior` is what was *observed*, `effective` is what the router should
/// *act on* after shrinkage, and `source` says which of two incomparable kinds of evidence it is.
#[derive(Clone, Debug)]
pub struct LearnedRate {
    pub model: ModelId,
    pub class: String,
    /// Raw counts, exactly as observed. A report of what happened must not be a report of what was
    /// inferred from it.
    pub posterior: Posterior,
    /// The shrunk conservative estimate — what routing uses. Differs from `posterior.conservative()`
    /// whenever the class is thin relative to its parent, which is most of the time.
    pub effective: f64,
    pub source: Source,
}

/// A Beta-Bernoulli posterior over one model's success on one task class.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Posterior {
    pub accepted: u32,
    pub rejected: u32,
}

/// Prior successes, calibrated against the measured base rate.
///
/// ## Why 3 and 2, and why it was 4 and 1
///
/// The original `Beta(4, 1)` — mean 0.8 — was chosen believing a capable model passes roughly four in
/// five of these tasks, on the strength of a five-task eval run.
///
/// Measured over 571 judged outcomes, the pooled base rate is **0.609**, and the per-model spread runs
/// from 0.19 to 0.94. So the prior was optimistic by twenty points, and the consequence was not academic:
/// its conservative estimate (0.473) sat at the very *top* of the measured per-class range, so a model
/// with no evidence outranked models with real evidence and the router systematically preferred what it
/// knew nothing about. That is exploration by prior — uncontrolled, unattributable, and happening whether
/// or not any exploration policy was enabled.
///
/// `Beta(3, 2)` has mean 0.6, matching what was measured, at the same strength of five pseudo-
/// observations. Its conservative estimate is 0.2, which is deliberately pessimistic: under the greedy
/// `Rules` policy an untried model *should* look unattractive, because the cost of a wrong pick is a
/// failed patch. Trying unknowns is `RouterPolicy::Ucb`'s job, where the exploration bonus makes it
/// explicit, bounded and attributable.
///
/// Recalibrating from data rather than guessing again is the point. If the corpus changes character, the
/// number to re-derive is `SELECT AVG(verdict = 'accepted')` over judged outcomes.
pub const PRIOR_ALPHA: f64 = 3.0;
/// Prior failures. See [`PRIOR_ALPHA`].
pub const PRIOR_BETA: f64 = 2.0;

/// How many pseudo-observations the coarser level contributes when shrinking a finer one.
///
/// ## Why shrinkage at all
///
/// The backoff chain took the finest level with any evidence, and `docs/` defended that against
/// blending on the grounds that a coarse rate is "the same question asked less precisely, not
/// independent evidence". That argument is right about *averaging two measurements* and wrong about
/// what the coarse level actually is: a prior for the fine one.
///
/// Measurement settled it. Cross-validated regret over 228 real outcomes reported gain-over-fixed of
/// **-0.127** — per-class routing doing materially *worse* than committing to one good model, because a
/// class with three observations was outranking a rollup with a hundred. Acting on thin evidence is
/// worse than not acting on it, and the plain backoff had no way to express that.
///
/// ## Why this value
///
/// Six, so a class needs roughly six of its own observations before its evidence outweighs its parent's.
/// That is a judgement call, chosen to sit just above `MIN_OBSERVATIONS_FOR_LEARNING` — a bucket that has
/// only just cleared the floor to be *reportable* should not yet be trusted over a much better-evidenced
/// generalisation of itself.
pub const PARENT_STRENGTH: f64 = 6.0;

impl Posterior {
    /// This posterior shrunk toward a coarser level's mean, as a conservative rate.
    ///
    /// The coarser level replaces the flat `Beta(4, 1)` prior with something that actually knows
    /// something: with three own observations the parent dominates, with fifty it barely registers. That
    /// is hierarchical Beta-Bernoulli, and it is what makes a fine class safe to consult before it is
    /// well evidenced.
    pub fn shrunk_toward(&self, parent_mean: Option<f64>, strength: f64) -> f64 {
        let Some(parent) = parent_mean else {
            return self.conservative();
        };
        let a = f64::from(self.accepted) + strength * parent;
        let b = f64::from(self.rejected) + strength * (1.0 - parent);
        let n = a + b;
        if n <= 0.0 {
            return self.conservative();
        }
        let mean = a / n;
        let variance = (a * b) / (n * n * (n + 1.0));
        (mean - 2.0 * variance.sqrt()).clamp(0.05, 1.0)
    }

    pub fn observations(&self) -> u32 {
        self.accepted + self.rejected
    }

    /// Posterior mean success rate.
    ///
    /// Shrunk toward the prior, so a model with one failure and no successes reads as 0.67 rather
    /// than 0.0 — uncertain, not condemned.
    pub fn mean(&self) -> f64 {
        let a = PRIOR_ALPHA + f64::from(self.accepted);
        let b = PRIOR_BETA + f64::from(self.rejected);
        a / (a + b)
    }

    /// A pessimistic estimate: roughly the lower end of the credible interval.
    ///
    /// Used for *routing* rather than the mean, because the cost of over-estimating a model is a
    /// failed task while the cost of under-estimating it is a slightly dearer one. Two standard
    /// deviations below the mean, floored — an approximation, and adequate for ranking.
    pub fn conservative(&self) -> f64 {
        let a = PRIOR_ALPHA + f64::from(self.accepted);
        let b = PRIOR_BETA + f64::from(self.rejected);
        let n = a + b;
        let mean = a / n;
        let variance = (a * b) / (n * n * (n + 1.0));
        (mean - 2.0 * variance.sqrt()).clamp(0.05, 1.0)
    }
}

/// The configured prior set against what has actually been observed.
///
/// Reported rather than acted on. See [`PRIOR_ALPHA`] for why the prior is not self-calibrating — the
/// short version is that a prior tracking the pooled rate is a feedback loop whose equilibrium depends on
/// how much the router explores, which is not a calibration.
#[derive(Clone, Copy, Debug)]
pub struct Calibration {
    /// Mean of the prior the code is compiled with.
    pub prior_mean: f64,
    /// Pooled accepted-over-judged across every outcome of the current class scheme.
    pub observed_rate: f64,
    pub observations: u32,
}

impl Calibration {
    /// How far the prior sits from what was observed. Signed: positive means the prior is optimistic.
    pub fn drift(&self) -> f64 {
        self.prior_mean - self.observed_rate
    }

    /// Observations below which the observed rate is too thin to re-derive a prior from.
    ///
    /// A hundred. The prior is worth five pseudo-observations, so re-deriving it from fewer than a few
    /// dozen real ones would be fitting the prior to noise — and a prior fitted to noise is worse than a
    /// guess, because it carries the authority of having been measured.
    pub const MIN_OBSERVATIONS: u32 = 100;

    /// Whether the drift is large enough, and evidenced enough, to be worth re-deriving the prior for.
    ///
    /// Ten points. Smaller than that moves the conservative estimate by less than the noise between
    /// adjacent models, so acting on it would be churn.
    pub fn is_worth_recalibrating(&self) -> bool {
        self.observations >= Self::MIN_OBSERVATIONS && self.drift().abs() >= 0.10
    }
}

impl TraceStore {
    /// Compare the compiled-in prior against the observed base rate.
    ///
    /// `None` when nothing has been judged: a prior cannot be checked against no evidence, and reporting
    /// a drift of "0.60 against 0.00" would read as a catastrophic miscalibration rather than as silence.
    pub fn calibration(&self) -> Result<Option<Calibration>> {
        let (ok, n): (i64, i64) = self.conn().query_row(
            "SELECT SUM(verdict = 'accepted'), COUNT(*)
               FROM outcomes
              WHERE verdict IN ('accepted', 'rejected')
                AND class_scheme = ?1
                -- Verifier evidence only. The implicit channel measures whether a tool call executed,
                -- which is a different and much easier question, so pooling it here would drag the
                -- apparent base rate up and recalibrate the prior for a question nobody asked.
                AND source = 'verifier'",
            params![coderoute_core::class::CLASS_SCHEME],
            |r| Ok((r.get(0).unwrap_or(0), r.get(1)?)),
        )?;
        if n == 0 {
            return Ok(None);
        }
        Ok(Some(Calibration {
            prior_mean: PRIOR_ALPHA / (PRIOR_ALPHA + PRIOR_BETA),
            observed_rate: ok as f64 / n as f64,
            observations: n as u32,
        }))
    }

    /// Record a reported outcome against a session.
    ///
    /// Returns how many **model attributions** it produced — one per distinct (model, class) pair
    /// that served the session, not one per request. A three-turn session on a single model is one
    /// attribution, because the verifier judged the task once.
    ///
    /// Zero means the session was not recognised, which the caller must surface rather than swallow:
    /// a reporter posting against a stale or mistyped id would otherwise appear to be learning while
    /// teaching nothing.
    pub fn record_outcome_report(&self, report: &Report, at: &str) -> Result<usize> {
        // Resolve the model and context class NOW and store them on the outcome row.
        //
        // The obvious design joins outcomes to decisions at read time, and that is what this did
        // first. It is wrong under the constraint that matters: a deployment retaining no trace data
        // would prune `decisions`, the join would find nothing, and **every posterior would silently
        // evaporate**. Not fail — evaporate, reporting zero observations as though nothing had ever
        // been learned.
        //
        // Resolving at write time makes each outcome row self-contained: four small columns that are
        // the entire durable artifact. Request bodies, sessions and decisions can all be discarded and
        // the counters still hold.
        // Two ways to say what a verdict is about, and they scope differently.
        //
        // A **run tag** is exact. The reporter controls `base_url`, so every request of one attempt
        // arrives on `/r/<tag>/`, and the tag names that attempt and nothing else. Attribution reads the
        // tagged decisions directly.
        //
        // A **session** is not exact, and this is the subtle part. Session identity is derived from the
        // request prefix, because no harness sends an id — so two runs of the same prompt are the same
        // session. Scoping to "decisions since the previous verdict for this session" is the best a
        // session-only reporter can do, and it is correct when every attempt ends in a verdict. When
        // some attempts end without one — a throttled request that never reaches a model, and so is
        // never reported — the next verdict sweeps up every model in between, crediting or blaming
        // models that produced nothing. Prefer a run tag whenever the reporter can mint one.
        let served: Vec<(String, String, String)> = if !report.run_tag.is_empty() {
            let mut stmt = self.conn().prepare(
                "SELECT DISTINCT session_key, chosen_model,
                        COALESCE(context_class, 'unclassified')
                   FROM decisions WHERE run_tag = ?1",
            )?;
            let rows = stmt.query_map(params![report.run_tag], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                ))
            })?;
            rows.collect::<std::result::Result<Vec<_>, _>>()?
        } else if report.session.is_empty() {
            Vec::new()
        } else {
            let session = report.session.clone();
            let mut stmt = self.conn().prepare(
                "SELECT DISTINCT chosen_model, COALESCE(context_class, 'unclassified')
                   FROM decisions
                  WHERE session_key = ?1
                    AND created_at > COALESCE(
                        (SELECT MAX(reported_at) FROM outcomes
                          WHERE session_hash = ?2 AND source = ?3), '')",
            )?;
            // The watermark is PER CHANNEL, and that is a correction rather than a refinement.
            //
            // A single watermark meant the two channels blocked each other: a verifier report closed out
            // the session's decisions, so the implicit reading of the very next turn found nothing left to
            // attribute and recorded silently nothing. Measured on the live grind — 2,742 verifier
            // outcomes and zero implicit ones, with the implicit reader running correctly on every turn.
            //
            // Per channel keeps what the watermark is for — one attempt is not counted twice *within* a
            // channel — while letting two independent channels observe the same attempt, which is the
            // entire point of having two.
            let rows = stmt.query_map(
                params![&session, session_hash(&session), report.source.as_str()],
                |r| {
                    Ok((
                        session.clone(),
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                    ))
                },
            )?;
            rows.collect::<std::result::Result<Vec<_>, _>>()?
        };

        let mut attached = 0usize;
        for (session, model, derived_class) in served {
            {
                // A client-declared class wins when given, because a harness that knows it is running
                // a refactor knows more than the request's shape reveals. Otherwise the derived class
                // is used, so learning happens without anyone cooperating.
                let class = if report.task_class == "unclassified" || report.task_class.is_empty() {
                    derived_class
                } else {
                    report.task_class.clone()
                };

                // Enforce the scheme stamp at the write, not only in a test.
                //
                // `matches_current_scheme` was asserted against a freshly derived class, which proved
                // the *deriving* code agreed with the constant. It did not prevent this path from
                // stamping the current scheme onto a class that came from somewhere else — a decision
                // recorded under an older shape, which is exactly what happened once the attribution
                // window let stale rows through. The result was a row claiming comparability it did not
                // have, which is the one failure the stamp exists to prevent.
                //
                // Scheme 0 means "not the current shape, not comparable". The observation is kept
                // rather than dropped, because losing it would be a second wrong answer; it is simply
                // excluded from the posterior.
                let scheme = if coderoute_core::class::matches_current_scheme(&class) {
                    coderoute_core::class::CLASS_SCHEME
                } else {
                    tracing::warn!(
                        class = %class,
                        current = coderoute_core::class::CLASS_SCHEME,
                        "outcome class does not match the current scheme; recorded as unusable"
                    );
                    0
                };
                self.conn().execute(
                    r#"
                    INSERT INTO outcomes
                        (session_hash, chosen_model, context_class, verdict, reported_at,
                         class_scheme, source)
                    VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
                    "#,
                    params![
                        // Hashed, not stored. The durable record must not be identifying, and the
                        // only thing a session id is needed for here is counting distinct sessions.
                        session_hash(&session),
                        model,
                        class,
                        report.verdict.as_str(),
                        at,
                        scheme,
                        report.source.as_str(),
                    ],
                )?;
                attached += 1;
            }
        }
        Ok(attached)
    }

    /// Posteriors per (model, task class), from reported outcomes joined to decisions.
    ///
    /// A session may have been served by more than one model — hysteresis holds an incumbent but a
    /// switch is possible mid-session. The outcome is attributed to **every** model that served it,
    /// which is the honest treatment: the task's success or failure is a joint product, and we have
    /// no basis for apportioning credit between them.
    /// Two floors, for two different questions.
    ///
    /// `min_sessions` is the **disclosure** floor: how many distinct sessions contributed. It guards
    /// k-anonymity, because a bucket built from one or two sessions could be attributable to a single
    /// tenant's traffic, and this posterior is pooled across every tenant.
    ///
    /// `min_observations` is the **evidence** floor: how many judged trials there are. It guards
    /// statistical confidence — whether the rate is worth routing on at all.
    ///
    /// They were one number, and `docs/` claimed that as a virtue: a bucket too small to publish safely
    /// is too small to trust. Running it showed the two coming apart in both directions. Session
    /// identity is derived from the request prefix, so replaying one prompt twenty times is twenty
    /// observations from *one* session — statistically respectable and not publishable. And three
    /// observations from three tenants is publishable and thin. One threshold cannot answer both.
    ///
    /// A bucket must clear both to be returned, because the result is used for routing and routing over
    /// a cross-tenant pool is itself a (weak) disclosure channel: the model chosen for one tenant is
    /// influenced by what others' outcomes revealed.
    pub fn success_posteriors(
        &self,
        min_sessions: u32,
        min_observations: u32,
    ) -> Result<Vec<LearnedRate>> {
        // Raw rows rather than SQL aggregation, because the rollup hierarchy has three levels and
        // expressing it in SQL would be a *second* implementation of `coderoute_core::class`. Two
        // implementations of a backoff order eventually disagree, and the symptom is a rate that is
        // real but answers a different question — invisible from the outside. Aggregating in Rust from
        // the one definition makes agreement structural.
        //
        // Affordable because this is the learning table, not the trace table: one row per reported
        // outcome per model, and outcomes are reported once per task rather than once per request.
        let mut stmt = self.conn().prepare(
            r#"
            SELECT chosen_model, context_class, session_hash, verdict, source
              FROM outcomes
             -- No join. The row carries its own model and class, resolved when the outcome was
             -- reported, so this survives `decisions` being pruned entirely — which is the whole
             -- point in a deployment that retains no trace data.
             --
             -- No tenant, either. This pools deliberately across every tenant's traffic: the class is
             -- a coarse structural bucket carrying no content, so what accumulates is knowledge about
             -- the *shape* of work rather than about anyone's work. One tenant's sessions are far too
             -- few to learn from alone.
             --
             -- Inconclusive verdicts are excluded rather than filtered later: a throttle exhaustion is
             -- not the model failing the task, and counting it would penalise whichever model was
             -- routed to during an upstream outage.
             --
             -- Only the current class scheme. Rows from an older one are answers to a different
             -- question, and blending them would produce a rate that is confident, plausible and
             -- wrong. Excluding them costs history; including them costs correctness.
             WHERE verdict IN ('accepted', 'rejected')
               AND class_scheme = ?1
            "#,
        )?;
        let rows = stmt
            .query_map(params![coderoute_core::class::CLASS_SCHEME], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, String>(4)?,
                ))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;

        // Distinct sessions are tracked per key, not summed from finer keys: one session can
        // contribute rows under several classes, and adding per-class counts would inflate it past the
        // k-anonymity floor without any additional tenant being involved.
        struct Bucket {
            accepted: u32,
            rejected: u32,
            sessions: std::collections::HashSet<String>,
        }
        // Keyed by source as well, so the two never mix. A single map keyed only by (model, class) is
        // what would let implicit evidence — which arrives on every agentic turn — swamp verifier
        // evidence that needs a test suite and a reporter.
        let mut buckets: std::collections::BTreeMap<(String, String, String), Bucket> =
            std::collections::BTreeMap::new();

        for (model, class, session, verdict, source) in rows {
            // The exact class plus every level above it. One outcome is evidence at every level of the
            // hierarchy simultaneously — that is what makes a rollup usable long before any specific
            // bucket clears the floor.
            let mut keys = vec![class.clone()];
            keys.extend(coderoute_core::class::backoff_chain(&class));
            for key in keys {
                let bucket = buckets
                    .entry((model.clone(), key, source.clone()))
                    .or_insert_with(|| Bucket {
                        accepted: 0,
                        rejected: 0,
                        sessions: std::collections::HashSet::new(),
                    });
                match verdict.as_str() {
                    "accepted" => bucket.accepted += 1,
                    _ => bucket.rejected += 1,
                }
                bucket.sessions.insert(session.clone());
            }
        }

        // The mean at every level, before filtering, so a fine class can be shrunk toward a parent that
        // is itself below the reporting floor. Withholding a bucket from *publication* is a disclosure
        // decision; it does not make the bucket unusable as a prior for its own children.
        let means: std::collections::HashMap<(String, String, String), f64> = buckets
            .iter()
            .map(|((m, c, src), b)| {
                let p = Posterior {
                    accepted: b.accepted,
                    rejected: b.rejected,
                };
                ((m.clone(), c.clone(), src.clone()), p.mean())
            })
            .collect();

        Ok(buckets
            .iter()
            .filter(|(_, b)| {
                b.sessions.len() as u32 >= min_sessions
                    && b.accepted + b.rejected >= min_observations
            })
            .map(|((model, class, source), b)| {
                let posterior = Posterior {
                    accepted: b.accepted,
                    rejected: b.rejected,
                };
                // Shrunk toward the nearest coarser level that has evidence. Raw counts are still
                // returned alongside, because a report of what was observed must not be a report of
                // what was inferred.
                // The parent within the same source. Shrinking verifier evidence toward an implicit
                // parent would merge the two through the back door, which is exactly what keeping them in
                // separate buckets is for.
                let parent = coderoute_core::class::backoff_chain(class)
                    .into_iter()
                    .find_map(|level| means.get(&(model.clone(), level, source.clone())).copied());
                let effective = posterior.shrunk_toward(parent, PARENT_STRENGTH);
                LearnedRate {
                    model: ModelId::new(model.clone()),
                    class: class.clone(),
                    posterior,
                    effective,
                    source: Source::parse(source).unwrap_or(Source::Verifier),
                }
            })
            .collect())
    }

    /// Every reported outcome, newest first. For `coderoute outcomes`.
    pub fn recent_outcomes(&self, limit: u32) -> Result<Vec<(String, Verdict, String, String)>> {
        let mut stmt = self.conn().prepare(
            "SELECT chosen_model, verdict, context_class, reported_at FROM outcomes
              ORDER BY rowid DESC LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit], |r| {
            Ok((
                r.get::<_, String>(0)?,
                Verdict::parse(&r.get::<_, String>(1)?).unwrap_or(Verdict::Inconclusive),
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
            ))
        })?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Error::from)
    }
}

/// A non-reversible discriminator for one session.
///
/// Truncated BLAKE3. Enough to tell two sessions apart for the k-anonymity count, and not the session
/// key — which contains the tenant and has no business in the one table that outlives the trace.
fn session_hash(session: &str) -> String {
    blake3::hash(session.as_bytes()).to_hex()[..16].to_owned()
}

/// The session id handed to clients, so an outcome can be reported against it.
///
/// The `SessionKey`'s own `Display`, which already contains the tenant — so a report can only ever
/// name a session the reporting tenant could have created. An opaque random id would need a
/// separate mapping table and would let one tenant guess another's.
pub fn session_id(key: &SessionKey) -> String {
    key.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use coderoute_core::{Decision, ModelId, PrefixHash, RequestId, TenantId};

    /// Realistic classes, in the current scheme's shape.
    ///
    /// The tests used to use bare labels like "bugfix". Those cannot occur: a class carries
    /// harness/stack/kind plus the shape, and an outcome whose class does not match the current scheme
    /// is deliberately excluded from the posterior. Testing with impossible classes meant testing a
    /// path production never takes.
    const BUGFIX: &str = "direct/web/debug/xs/fewtools/first/nothink";
    const REFACTOR: &str = "direct/web/refactor/xs/fewtools/first/nothink";

    /// One bucket's posterior, looked up by model and class.
    ///
    /// Tests used to assert on `success_posteriors().len()`. That predates the rollup hierarchy: one
    /// outcome now legitimately produces the exact class plus five coarser levels, so a count says
    /// nothing about whether the right bucket got the right evidence.
    fn bucket(s: &TraceStore, model: &str, class: &str) -> Option<Posterior> {
        s.success_posteriors(1, 1)
            .unwrap()
            .into_iter()
            .find(|r| r.model.as_str() == model && r.class == class)
            .map(|r| r.posterior)
    }

    fn store() -> TraceStore {
        TraceStore::in_memory().unwrap()
    }

    fn session(n: u8) -> SessionKey {
        SessionKey::new(
            TenantId::new("t1"),
            PrefixHash::of(&[n]),
            PrefixHash::of(b"anchor"),
        )
    }

    /// Record one decision so a reported outcome has something to join to.
    fn served(s: &TraceStore, key: &SessionKey, model: &str, request: &str) {
        let d = Decision::minimal(RequestId::new(request), key.clone(), ModelId::new(model));
        s.insert_decision(&d, "2026-08-04T00:00:00Z").unwrap();
    }

    fn report(key: &SessionKey, verdict: Verdict, class: &str) -> Report {
        Report {
            session: session_id(key),
            run_tag: String::new(),
            verdict,
            task_class: class.to_owned(),
            detail: String::new(),
            source: Source::Verifier,
        }
    }

    #[test]
    fn an_outcome_attaches_to_the_model_that_served_the_session() {
        // The join that makes learning possible. Neither side can compute this alone: coderoute
        // knows the model and not the verdict, the harness knows the verdict and not the model.
        let s = store();
        let k = session(1);
        served(&s, &k, "model-a", "r1");
        served(&s, &k, "model-a", "r2");

        let attached = s
            .record_outcome_report(
                &report(&k, Verdict::Accepted, BUGFIX),
                "2026-08-04T01:00:00Z",
            )
            .unwrap();
        assert_eq!(
            attached, 1,
            "one attribution per model, not per request — the verifier judged the task once, and \
             counting both turns would double the evidence from a single trial"
        );

        let p = bucket(&s, "model-a", BUGFIX).expect("the exact class must carry the evidence");
        assert_eq!((p.accepted, p.rejected), (1, 0));
        // And every coarser level sees the same single observation, which is what makes a rollup usable
        // before any specific bucket has enough of its own.
        for level in coderoute_core::class::backoff_chain(BUGFIX) {
            let r = bucket(&s, "model-a", &level).expect(&level);
            assert_eq!((r.accepted, r.rejected), (1, 0), "{level}");
        }
    }

    #[test]
    fn an_unknown_session_attaches_to_nothing_and_says_so() {
        // A reporter posting a stale or wrong id would otherwise appear to be learning while
        // teaching nothing at all.
        let s = store();
        let attached = s
            .record_outcome_report(
                &report(&session(9), Verdict::Accepted, BUGFIX),
                "2026-08-04T01:00:00Z",
            )
            .unwrap();
        assert_eq!(attached, 0);
        assert!(s.success_posteriors(1, 1).unwrap().is_empty());
    }

    #[test]
    fn an_inconclusive_verdict_does_not_count_against_the_model() {
        // The eval run made this concrete: one task "failed" in 0.295s having never reached a model,
        // because it was throttled out. Counting that would penalise whichever model happened to be
        // routed to during an upstream outage.
        let s = store();
        let k = session(2);
        served(&s, &k, "model-a", "r1");
        s.record_outcome_report(
            &report(&k, Verdict::Inconclusive, BUGFIX),
            "2026-08-04T01:00:00Z",
        )
        .unwrap();

        assert!(
            s.success_posteriors(1, 1).unwrap().is_empty(),
            "an unjudgeable attempt teaches nothing about the model"
        );
        // But it is still recorded, so an operator can see how much traffic was unjudgeable.
        assert_eq!(s.recent_outcomes(10).unwrap().len(), 1);
    }

    #[test]
    fn success_is_tracked_per_task_class() {
        // A model good at a one-line fix may be poor at a multi-file refactor, and one pooled rate
        // would average those into a number describing neither.
        let s = store();
        for (n, class, verdict) in [
            (1u8, BUGFIX, Verdict::Accepted),
            (2, BUGFIX, Verdict::Accepted),
            (3, REFACTOR, Verdict::Rejected),
            (4, REFACTOR, Verdict::Rejected),
        ] {
            let k = session(n);
            served(&s, &k, "model-a", &format!("r{n}"));
            s.record_outcome_report(&report(&k, verdict, class), "2026-08-04T01:00:00Z")
                .unwrap();
        }

        let by_class: std::collections::HashMap<String, Posterior> = s
            .success_posteriors(1, 1)
            .unwrap()
            .into_iter()
            .map(|r| (r.class, r.posterior))
            .collect();
        assert_eq!(by_class[BUGFIX].accepted, 2);
        assert_eq!(by_class[REFACTOR].rejected, 2);
        assert!(
            by_class[BUGFIX].mean() > by_class[REFACTOR].mean(),
            "the two classes must not be averaged together"
        );
    }

    #[test]
    fn an_outcome_is_attributed_to_every_model_that_served_the_session() {
        // Hysteresis holds an incumbent, but a switch mid-session is possible. The task's success is
        // a joint product and we have no basis for apportioning credit, so both are credited.
        let s = store();
        let k = session(3);
        served(&s, &k, "model-a", "r1");
        served(&s, &k, "model-b", "r2");
        s.record_outcome_report(
            &report(&k, Verdict::Accepted, BUGFIX),
            "2026-08-04T01:00:00Z",
        )
        .unwrap();

        let models: Vec<String> = s
            .success_posteriors(1, 1)
            .unwrap()
            .into_iter()
            // The exact class only. Each model also appears at five coarser levels, so an unfiltered
            // list counts the hierarchy rather than the attribution.
            .filter(|r| r.class == BUGFIX)
            .map(|r| r.model.as_str().to_owned())
            .collect();
        assert_eq!(models, vec!["model-a".to_owned(), "model-b".to_owned()]);
    }

    #[test]
    fn one_failure_leaves_a_model_uncertain_not_condemned() {
        // The property, which survived recalibration: one bad trial must not exile a model. A flat
        // Beta(1, 1) would put this at 0.33 and very nearly do so.
        //
        // The number moved with the prior. Beta(4, 1) gave 0.67 and was chosen believing these tasks pass
        // four in five; measured across 571 outcomes they pass 0.609, so the prior is now Beta(3, 2) and
        // one failure leaves a model at 0.5 — uncertain, which is exactly what one observation warrants.
        let one_failure = Posterior {
            accepted: 0,
            rejected: 1,
        };
        let mean = one_failure.mean();
        assert!(
            (0.45..=0.55).contains(&mean),
            "expected ~0.5 from Beta(3,2) + one failure, got {mean}"
        );
        assert!(
            mean > 0.33,
            "and well above what a flat prior would condemn it to"
        );
    }

    #[test]
    fn the_estimate_converges_as_evidence_accumulates() {
        // The point of a posterior over a ratio: the strength of evidence is explicit.
        let weak = Posterior {
            accepted: 2,
            rejected: 1,
        };
        let strong = Posterior {
            accepted: 200,
            rejected: 100,
        };
        // Both are 2:1. The strong one sits close to the observed 0.667 because the prior has been
        // swamped; the weak one is still pulled toward Beta(3, 2)'s mean of 0.6, which is *below* 0.667 —
        // so with the recalibrated prior the weak estimate is now the lower of the two. Under Beta(4, 1)
        // it was the higher. The convergence property is the same; only which side it converges from
        // changed, and that is a direct consequence of the prior no longer being optimistic.
        assert!(weak.mean() < strong.mean());
        assert!((strong.mean() - 0.667).abs() < 0.01);
        assert!(
            (weak.mean() - 0.6).abs() < 0.05,
            "a thin posterior sits near the prior mean, got {}",
            weak.mean()
        );
    }

    #[test]
    fn routing_uses_a_pessimistic_estimate() {
        // Over-estimating a model costs a failed task; under-estimating costs a slightly dearer one.
        // So ranking uses the lower end of the interval, and it must widen as evidence thins.
        let unproven = Posterior {
            accepted: 1,
            rejected: 0,
        };
        let proven = Posterior {
            accepted: 100,
            rejected: 0,
        };

        assert!(unproven.conservative() < unproven.mean());
        assert!(
            proven.conservative() > unproven.conservative(),
            "a well-evidenced model must rank above an unproven one at the same observed rate"
        );
        assert!(proven.conservative() > 0.9);
    }

    #[test]
    fn a_hopeless_model_is_floored_rather_than_zeroed() {
        // A zero would make an effective price infinite and remove the model permanently, with no
        // way to earn back in.
        let hopeless = Posterior {
            accepted: 0,
            rejected: 500,
        };
        assert!(hopeless.conservative() >= 0.05);
        assert!(hopeless.mean() < 0.02, "but it is still ranked very low");
    }

    #[test]
    fn the_session_id_carries_the_tenant() {
        // So a report can only ever name a session the reporting tenant could have created. An
        // opaque random id would need a mapping table and would let one tenant guess another's.
        let id = session_id(&session(1));
        assert!(id.starts_with("t1/"), "got {id}");
    }
    // --- learning is independent of trace retention ---------------------------

    #[test]
    fn learning_survives_traces_being_pruned_entirely() {
        // THE property the retention constraint demands. Traces are temporary and per-user; the
        // posterior must not be. The first design joined outcomes to decisions at read time, and
        // under that design this test would report zero observations — learning evaporating silently
        // rather than failing loudly.
        let s = store();
        for n in 1..=3u8 {
            let k = session(n);
            let id = format!("r{n}");
            served(&s, &k, "model-a", &id);
            s.tag_context_class(&RequestId::new(id), BUGFIX).unwrap();
            s.record_outcome_report(
                &report(&k, Verdict::Accepted, "unclassified"),
                "2026-08-04T01:00:00Z",
            )
            .unwrap();
        }
        let before = s.success_posteriors(1, 1).unwrap();
        assert_eq!(bucket(&s, "model-a", BUGFIX).unwrap().accepted, 3);

        // Discard every trace, as a deployment retaining nothing would.
        let pruned = s.prune_decisions("2099-01-01T00:00:00Z").unwrap();
        assert!(pruned >= 3, "the decisions really are gone");
        assert_eq!(s.decision_count().unwrap(), 0);

        let after = s.success_posteriors(1, 1).unwrap();
        // Compared on the parts that matter rather than by deriving PartialEq for the whole type: the
        // property is that the *evidence* survives, and an incidental field difference should not be
        // able to pass or fail that.
        let summarise = |rs: &[LearnedRate]| -> Vec<(String, String, u32, u32)> {
            rs.iter()
                .map(|r| {
                    (
                        r.model.as_str().to_owned(),
                        r.class.clone(),
                        r.posterior.accepted,
                        r.posterior.rejected,
                    )
                })
                .collect()
        };
        assert_eq!(
            summarise(&after),
            summarise(&before),
            "the posterior must be unchanged by traces being deleted"
        );
    }

    #[test]
    fn the_durable_record_contains_no_tenant_and_no_prompt() {
        // The outcome table is the one artifact that outlives the trace, so it must not be
        // identifying. The session *key* contains the tenant; only a hash of it is kept.
        let s = store();
        let k = session(1);
        served(&s, &k, "model-a", "r1");
        s.record_outcome_report(
            &report(&k, Verdict::Accepted, "unclassified"),
            "2026-08-04T01:00:00Z",
        )
        .unwrap();

        let dumped: String = s
            .conn()
            .prepare("SELECT * FROM outcomes")
            .unwrap()
            .query_map([], |r| {
                let mut row = String::new();
                for i in 0..r.as_ref().column_count() {
                    row.push_str(&r.get::<_, String>(i).unwrap_or_default());
                    row.push(' ');
                }
                Ok(row)
            })
            .unwrap()
            .map(|r| r.unwrap())
            .collect();

        assert!(
            dumped.contains("model-a"),
            "the model is needed and is not sensitive"
        );
        assert!(
            !dumped.contains("t1/"),
            "the session key contains the tenant and must not be retained: {dumped}"
        );
        assert!(!dumped.contains(&session_id(&k)), "nor the full session id");
    }

    #[test]
    fn learning_pools_across_tenants() {
        // One tenant's sessions are far too few to learn from. Pooling is what makes the estimate
        // mean anything, and it is acceptable only because the class carries no content.
        let s = store();
        for (tenant, n) in [("acme", 1u8), ("globex", 2), ("initech", 3)] {
            let k = SessionKey::new(
                TenantId::new(tenant),
                PrefixHash::of(&[n]),
                PrefixHash::of(b"anchor"),
            );
            served(&s, &k, "model-a", &format!("r{n}"));
            s.record_outcome_report(
                &Report {
                    session: session_id(&k),
                    run_tag: String::new(),
                    verdict: Verdict::Rejected,
                    task_class: BUGFIX.into(),
                    detail: String::new(),
                    source: Source::Verifier,
                },
                "2026-08-04T01:00:00Z",
            )
            .unwrap();
        }
        // Three tenants, one pooled posterior — the point being that no tenant appears in the key.
        let pooled = s
            .success_posteriors(3, 1)
            .unwrap()
            .into_iter()
            .find(|r| r.class == BUGFIX)
            .expect("the pooled bucket must clear a floor of 3");
        assert_eq!(pooled.posterior.rejected, 3);
    }

    #[test]
    fn a_bucket_below_the_session_floor_is_withheld() {
        // The k-anonymity guard. A bucket built from one or two sessions could be attributable to a
        // single tenant's traffic, which turns a harmless statistic into a disclosure — and it is
        // too little evidence to route on regardless.
        let s = store();
        let k = session(1);
        served(&s, &k, "model-a", "r1");
        s.tag_context_class(&RequestId::new("r1"), BUGFIX).unwrap();
        s.record_outcome_report(
            &report(&k, Verdict::Rejected, "unclassified"),
            "2026-08-04T01:00:00Z",
        )
        .unwrap();

        assert!(
            s.success_posteriors(5, 1).unwrap().is_empty(),
            "one session must not produce a usable posterior"
        );
        assert!(
            bucket(&s, "model-a", BUGFIX).is_some(),
            "and one is enough at a floor of 1"
        );
    }

    #[test]
    fn the_derived_class_is_used_when_the_client_declares_none() {
        // So learning happens without the harness cooperating. A declared class wins when given,
        // because a harness that knows it is running a refactor knows more than the shape reveals.
        let s = store();
        let k = session(4);
        let d = Decision::minimal(RequestId::new("r9"), k.clone(), ModelId::new("model-a"));
        s.insert_decision(&d, "2026-08-04T00:00:00Z").unwrap();
        s.tag_context_class(
            &RequestId::new("r9"),
            "codex/iac/debug/md/manytools/cont/high",
        )
        .unwrap();

        s.record_outcome_report(
            &report(&k, Verdict::Accepted, "unclassified"),
            "2026-08-04T01:00:00Z",
        )
        .unwrap();
        let classes: Vec<String> = s
            .success_posteriors(1, 1)
            .unwrap()
            .into_iter()
            .map(|r| r.class)
            .collect();
        assert!(
            classes.contains(&"codex/iac/debug/md/manytools/cont/high".to_owned()),
            "the derived class was used, got {classes:?}"
        );
    }

    #[test]
    fn every_specific_class_also_yields_an_ecosystem_rollup() {
        // The backoff target. Routing needs an answer for a shape it has never seen before, and the
        // rollup is that answer — so it must be produced alongside every specific bucket, not instead
        // of it.
        let s = store();
        for (n, shape) in [
            "codex/iac/debug/xs/fewtools/first/high",
            "codex/iac/debug/md/manytools/cont/high",
            "codex/iac/debug/lg/notools/first/high",
        ]
        .into_iter()
        .enumerate()
        {
            let k = session(n as u8 + 1);
            let id = format!("r{n}");
            served(&s, &k, "model-a", &id);
            s.tag_context_class(&RequestId::new(id), shape).unwrap();
            s.record_outcome_report(
                &report(&k, Verdict::Accepted, "unclassified"),
                "2026-08-04T01:00:00Z",
            )
            .unwrap();
        }

        let by_class: std::collections::HashMap<String, Posterior> = s
            .success_posteriors(1, 1)
            .unwrap()
            .into_iter()
            .map(|r| (r.class, r.posterior))
            .collect();

        // Each shape kept its own evidence...
        assert_eq!(
            by_class["codex/iac/debug/xs/fewtools/first/high"].accepted,
            1
        );
        assert_eq!(
            by_class["codex/iac/debug/md/manytools/cont/high"].accepted,
            1
        );
        // ...and the rollup pooled all three, which is why it clears a session floor that no
        // individual shape can.
        // Every level of the chain pooled all three, which is why a rollup is usable long before any
        // specific bucket clears the floor.
        for level in [
            "codex/iac/debug/*",
            "codex/iac/*/*",
            "codex/*/*/*",
            "*/iac/*/*",
            "*/*/debug/*",
        ] {
            assert_eq!(
                by_class[level].accepted, 3,
                "{level} must pool every shape beneath it"
            );
        }
    }

    #[test]
    fn rollups_do_not_pool_across_ecosystems() {
        // The point of the stack axis. If `iac/*` absorbed React evidence it would be the averaging
        // this hierarchy exists to prevent, and it would be invisible.
        let s = store();
        for (n, (shape, verdict)) in [
            ("codex/iac/debug/xs/fewtools/first/high", Verdict::Accepted),
            ("codex/iac/debug/sm/fewtools/first/high", Verdict::Accepted),
            ("codex/web/debug/xs/fewtools/first/high", Verdict::Rejected),
            ("codex/web/debug/sm/fewtools/first/high", Verdict::Rejected),
        ]
        .into_iter()
        .enumerate()
        {
            let k = session(n as u8 + 1);
            let id = format!("r{n}");
            served(&s, &k, "model-a", &id);
            s.tag_context_class(&RequestId::new(id), shape).unwrap();
            s.record_outcome_report(&report(&k, verdict, "unclassified"), "2026-08-04T01:00:00Z")
                .unwrap();
        }

        let by_class: std::collections::HashMap<String, Posterior> = s
            .success_posteriors(1, 1)
            .unwrap()
            .into_iter()
            .map(|r| (r.class, r.posterior))
            .collect();
        assert_eq!(
            (
                by_class["*/iac/*/*"].accepted,
                by_class["*/iac/*/*"].rejected
            ),
            (2, 0)
        );
        assert_eq!(
            (
                by_class["*/web/*/*"].accepted,
                by_class["*/web/*/*"].rejected
            ),
            (0, 2)
        );
        assert!(
            by_class["*/iac/*/*"].mean() > by_class["*/web/*/*"].mean(),
            "one model can be good at one ecosystem and bad at another, and that must survive"
        );
        // And the level that spans both correctly sees the mix rather than either extreme, because it
        // is a genuinely coarser view and not an average of averages.
        assert_eq!(
            (
                by_class["codex/*/*/*"].accepted,
                by_class["codex/*/*/*"].rejected
            ),
            (2, 2)
        );
    }

    #[test]
    fn a_thin_class_is_dominated_by_its_parent_and_a_rich_one_is_not() {
        // The behaviour that cost 0.127 of gain against a fixed model before it existed: a class with
        // three observations outranking a rollup with a hundred.
        let thin = Posterior {
            accepted: 3,
            rejected: 0,
        };
        let rich = Posterior {
            accepted: 50,
            rejected: 0,
        };
        let weak_parent = Some(0.2);

        // Three own observations against six parent pseudo-observations: the parent wins.
        let thin_shrunk = thin.shrunk_toward(weak_parent, PARENT_STRENGTH);
        assert!(
            thin_shrunk < thin.conservative(),
            "a thin class must be pulled toward a weak parent: {thin_shrunk} vs {}",
            thin.conservative()
        );
        assert!(thin_shrunk < 0.5, "and pulled substantially: {thin_shrunk}");

        // Fifty own observations against the same six: its own evidence dominates.
        let rich_shrunk = rich.shrunk_toward(weak_parent, PARENT_STRENGTH);
        assert!(
            rich_shrunk > 0.75,
            "a well-evidenced class must keep its own estimate: {rich_shrunk}"
        );
        assert!(rich_shrunk > thin_shrunk);

        // And a strong parent lifts a thin class rather than only lowering it — this is a prior, not a
        // penalty.
        assert!(thin.shrunk_toward(Some(0.95), PARENT_STRENGTH) > thin_shrunk);
        // With no parent at all it is exactly the unshrunk conservative estimate.
        assert_eq!(
            thin.shrunk_toward(None, PARENT_STRENGTH),
            thin.conservative()
        );
    }

    #[test]
    fn a_verifier_report_does_not_block_the_implicit_channel() {
        // The channels must not shut each other out. With one shared watermark, a verifier report closed
        // out the session's decisions and the implicit reading of the next turn found nothing to attribute
        // — measured live as 2,742 verifier outcomes and exactly zero implicit ones, with the reader
        // working correctly the whole time.
        let s = store();
        let k = session(1);
        served(&s, &k, "model-a", "r1");
        s.tag_context_class(&RequestId::new("r1"), BUGFIX).unwrap();

        // The verifier speaks first, as the benchmark does on every turn.
        assert_eq!(
            s.record_outcome_report(
                &Report {
                    session: session_id(&k),
                    run_tag: String::new(),
                    verdict: Verdict::Accepted,
                    task_class: "unclassified".into(),
                    detail: String::new(),
                    source: Source::Verifier,
                },
                "2026-08-05T01:00:00Z",
            )
            .unwrap(),
            1
        );

        // The implicit channel must still be able to observe the same attempt.
        assert_eq!(
            s.record_outcome_report(
                &Report {
                    session: session_id(&k),
                    run_tag: String::new(),
                    verdict: Verdict::Rejected,
                    task_class: "unclassified".into(),
                    detail: String::new(),
                    source: Source::Implicit,
                },
                "2026-08-05T02:00:00Z",
            )
            .unwrap(),
            1,
            "a verifier verdict must not consume the attempt the implicit reader is judging"
        );

        // And within each channel the watermark still prevents double counting.
        assert_eq!(
            s.record_outcome_report(
                &Report {
                    session: session_id(&k),
                    run_tag: String::new(),
                    verdict: Verdict::Rejected,
                    task_class: "unclassified".into(),
                    detail: String::new(),
                    source: Source::Implicit,
                },
                "2026-08-05T03:00:00Z",
            )
            .unwrap(),
            0,
            "the same channel must not count one attempt twice"
        );

        let rows = s.success_posteriors(1, 1).unwrap();
        assert!(
            rows.iter()
                .any(|r| r.source == Source::Verifier && r.class == BUGFIX)
        );
        assert!(
            rows.iter()
                .any(|r| r.source == Source::Implicit && r.class == BUGFIX)
        );
    }

    #[test]
    fn implicit_evidence_never_swamps_verifier_evidence() {
        // The load-bearing property of the implicit channel. Implicit outcomes arrive on every agentic
        // turn; verifier outcomes need a test suite and a reporter. Pooled, the weak evidence would
        // outvote the strong by sheer volume and quietly redefine what the success rate means, with
        // nothing in the number to show it had happened.
        let s = store();

        // One verifier verdict: this model failed the task.
        let k = session(1);
        served(&s, &k, "model-a", "r1");
        s.tag_context_class(&RequestId::new("r1"), BUGFIX).unwrap();
        s.record_outcome_report(
            &Report {
                session: session_id(&k),
                run_tag: String::new(),
                verdict: Verdict::Rejected,
                task_class: "unclassified".into(),
                detail: String::new(),
                source: Source::Verifier,
            },
            "2026-08-05T01:00:00Z",
        )
        .unwrap();

        // Thirty implicit verdicts saying its tool calls were executable — which they may well have
        // been, while the patch was still wrong.
        for n in 0..30u32 {
            let k = session((n % 200) as u8 + 2);
            let id = format!("i{n}");
            served(&s, &k, "model-a", &id);
            s.tag_context_class(&RequestId::new(&id), BUGFIX).unwrap();
            s.record_outcome_report(
                &Report {
                    session: session_id(&k),
                    run_tag: String::new(),
                    verdict: Verdict::Accepted,
                    task_class: "unclassified".into(),
                    detail: String::new(),
                    source: Source::Implicit,
                },
                &format!("2026-08-05T02:00:{:02}Z", n % 60),
            )
            .unwrap();
        }

        let rows = s.success_posteriors(1, 1).unwrap();
        let verifier: Vec<_> = rows
            .iter()
            .filter(|r| r.class == BUGFIX && r.source == Source::Verifier)
            .collect();
        let implicit: Vec<_> = rows
            .iter()
            .filter(|r| r.class == BUGFIX && r.source == Source::Implicit)
            .collect();

        assert_eq!(
            verifier.len(),
            1,
            "the verifier verdict must survive as its own bucket"
        );
        assert_eq!(
            (
                verifier[0].posterior.accepted,
                verifier[0].posterior.rejected
            ),
            (0, 1),
            "and be untouched by thirty implicit successes"
        );
        assert_eq!(implicit.len(), 1);
        assert_eq!(implicit[0].posterior.accepted, 30);
    }

    #[test]
    fn shrinkage_does_not_reach_across_sources() {
        // Keeping the buckets apart is not enough on its own: shrinking a verifier class toward an
        // implicit parent would merge them through the back door, and the volume asymmetry means the
        // implicit parent would dominate every thin verifier class.
        let s = store();

        // A thin verifier bucket for a specific class, and a large implicit bucket for the same
        // ecosystem that would make an excellent — and wrong — prior for it.
        let k = session(1);
        served(&s, &k, "model-a", "r1");
        s.tag_context_class(&RequestId::new("r1"), BUGFIX).unwrap();
        s.record_outcome_report(
            &Report {
                session: session_id(&k),
                run_tag: String::new(),
                verdict: Verdict::Rejected,
                task_class: "unclassified".into(),
                detail: String::new(),
                source: Source::Verifier,
            },
            "2026-08-05T01:00:00Z",
        )
        .unwrap();
        for n in 0..40u32 {
            let k = session((n % 200) as u8 + 2);
            let id = format!("i{n}");
            served(&s, &k, "model-a", &id);
            s.tag_context_class(&RequestId::new(&id), BUGFIX).unwrap();
            s.record_outcome_report(
                &Report {
                    session: session_id(&k),
                    run_tag: String::new(),
                    verdict: Verdict::Accepted,
                    task_class: "unclassified".into(),
                    detail: String::new(),
                    source: Source::Implicit,
                },
                &format!("2026-08-05T03:00:{:02}Z", n % 60),
            )
            .unwrap();
        }

        let rows = s.success_posteriors(1, 1).unwrap();
        let v = rows
            .iter()
            .find(|r| r.class == BUGFIX && r.source == Source::Verifier)
            .expect("verifier bucket present");
        assert!(
            v.effective < 0.5,
            "one verifier failure must not be lifted by forty implicit successes: {}",
            v.effective
        );
    }

    #[test]
    fn the_two_floors_are_independent() {
        // They were one number, and `docs/` called that a virtue: a bucket too small to publish safely
        // is too small to trust. Running it showed them coming apart in both directions, so this asserts
        // each blocks on its own.
        let s = store();

        // Twenty observations from ONE session — the shape the corpus actually produces, because session
        // identity is the request prefix and replaying a prompt does not create a new session.
        let k = session(1);
        for n in 0..20u32 {
            let id = format!("r{n}");
            s.insert_decision(
                &Decision::minimal(RequestId::new(&id), k.clone(), ModelId::new("model-a")),
                &format!("2026-08-04T{:02}:00:00Z", n % 24),
            )
            .unwrap();
            s.tag_run(&RequestId::new(&id), &format!("t{n}")).unwrap();
            s.tag_context_class(&RequestId::new(id), BUGFIX).unwrap();
            s.record_outcome_report(
                &Report {
                    session: String::new(),
                    run_tag: format!("t{n}"),
                    verdict: Verdict::Accepted,
                    task_class: "unclassified".into(),
                    detail: String::new(),
                    source: Source::Verifier,
                },
                &format!("2026-08-05T{:02}:00:00Z", n % 24),
            )
            .unwrap();
        }

        // Statistically respectable, and not publishable: the disclosure floor blocks it alone.
        let by_evidence = s.success_posteriors(1, 3).unwrap();
        assert!(
            by_evidence.iter().any(|r| r.class == BUGFIX),
            "20 observations clears an evidence floor of 3"
        );
        assert!(
            s.success_posteriors(3, 3).unwrap().is_empty(),
            "but one session cannot clear a disclosure floor of 3, however many observations it has"
        );

        // And the converse: the evidence floor blocks a bucket the disclosure floor would allow.
        assert!(
            s.success_posteriors(1, 50).unwrap().is_empty(),
            "20 observations cannot clear an evidence floor of 50"
        );
    }

    #[test]
    fn calibration_reports_drift_without_acting_on_it() {
        // The prior is deliberately not self-calibrating — a prior tracking the pooled rate is a feedback
        // loop whose equilibrium depends on how much the router explores. So drift is *reported*, and
        // re-deriving stays a deliberate act.
        let s = store();
        assert!(
            s.calibration().unwrap().is_none(),
            "no evidence is silence, not a catastrophic miscalibration"
        );

        // A hundred and twenty outcomes at a 25% rate, against a prior of 0.6.
        for n in 0..120u32 {
            let k = session((n % 200) as u8 + 1);
            let id = format!("r{n}");
            served(&s, &k, "model-a", &id);
            s.tag_context_class(&RequestId::new(&id), BUGFIX).unwrap();
            s.record_outcome_report(
                &Report {
                    session: session_id(&k),
                    run_tag: String::new(),
                    verdict: if n % 4 == 0 {
                        Verdict::Accepted
                    } else {
                        Verdict::Rejected
                    },
                    task_class: "unclassified".into(),
                    detail: String::new(),
                    source: Source::Verifier,
                },
                &format!("2026-08-06T{:02}:{:02}:00Z", n / 60, n % 60),
            )
            .unwrap();
        }

        let c = s.calibration().unwrap().expect("evidence exists");
        assert_eq!(c.observations, 120);
        assert!((c.observed_rate - 0.25).abs() < 0.01);
        assert!((c.prior_mean - 0.6).abs() < 1e-9);
        assert!(
            c.drift() > 0.3,
            "the prior is optimistic by a wide margin: {}",
            c.drift()
        );
        assert!(c.is_worth_recalibrating());

        // But nothing changed: the posteriors still use the compiled prior. Reporting drift must not
        // quietly become acting on it.
        let one_failure = Posterior {
            accepted: 0,
            rejected: 1,
        };
        assert!(
            (one_failure.mean() - 0.5).abs() < 1e-9,
            "the prior in force is still Beta(3, 2)"
        );
    }

    #[test]
    fn a_thin_or_small_drift_is_not_worth_recalibrating_for() {
        // A prior fitted to noise is worse than a guess, because it carries the authority of having been
        // measured.
        let thin = Calibration {
            prior_mean: 0.6,
            observed_rate: 0.1,
            observations: 20,
        };
        assert!(
            !thin.is_worth_recalibrating(),
            "20 observations cannot re-derive a prior"
        );

        let close = Calibration {
            prior_mean: 0.6,
            observed_rate: 0.56,
            observations: 5_000,
        };
        assert!(
            !close.is_worth_recalibrating(),
            "four points is below the noise between adjacent models"
        );

        let real = Calibration {
            prior_mean: 0.6,
            observed_rate: 0.8,
            observations: 5_000,
        };
        assert!(real.is_worth_recalibrating());
        assert!(
            real.drift() < 0.0,
            "signed: a pessimistic prior drifts negative"
        );
    }

    #[test]
    fn calibration_ignores_the_implicit_channel() {
        // Implicit evidence measures whether a tool call executed, which is a different and much easier
        // question. Pooling it here would drag the apparent base rate up and recalibrate the prior for a
        // question nobody asked.
        let s = store();
        for n in 0..40u32 {
            let k = session((n % 200) as u8 + 1);
            let id = format!("i{n}");
            served(&s, &k, "model-a", &id);
            s.tag_context_class(&RequestId::new(&id), BUGFIX).unwrap();
            s.record_outcome_report(
                &Report {
                    session: session_id(&k),
                    run_tag: String::new(),
                    verdict: Verdict::Accepted,
                    task_class: "unclassified".into(),
                    detail: String::new(),
                    source: Source::Implicit,
                },
                &format!("2026-08-06T{:02}:{:02}:00Z", n / 60, n % 60),
            )
            .unwrap();
        }
        assert!(
            s.calibration().unwrap().is_none(),
            "forty implicit successes are not evidence about the verifier base rate"
        );
    }

    #[test]
    fn the_unproven_default_matches_the_prior_it_claims_to_come_from() {
        // `coderoute_core::UNPROVEN_SUCCESS` is documented as the conservative estimate of this crate's
        // Beta(4, 1) prior, so that "no evidence" sits on the same scale as "some evidence". The two
        // constants live in different crates and nothing but this asserts they agree — and a silent
        // drift would put unproven models back above measured ones, which is the bug it was introduced
        // to fix.
        let prior = Posterior {
            accepted: 0,
            rejected: 0,
        };
        assert!(
            (prior.conservative() - f64::from(coderoute_core::model::UNPROVEN_SUCCESS)).abs()
                < 1e-6,
            "prior conservative {} != UNPROVEN_SUCCESS {}",
            prior.conservative(),
            coderoute_core::model::UNPROVEN_SUCCESS
        );
    }

    #[test]
    fn a_run_tag_attributes_to_exactly_its_own_attempt() {
        // Why the grind reports against a tag rather than a session. Session identity is the request
        // prefix, so every trial of one prompt is the same session; a tag names one attempt.
        //
        // The case that mattered in practice: a throttled request creates a decision and is never
        // reported, so a session-scoped verdict absorbed it. Measured on the live grind: one report
        // writing three rows for three models, only one of which had answered.
        let s = store();
        let k = session(1);

        // Three trials of the same prompt — same session key — each with its own tag.
        for (n, model) in [(1, "model-a"), (2, "model-b"), (3, "model-c")] {
            let id = format!("r{n}");
            s.insert_decision(
                &Decision::minimal(RequestId::new(&id), k.clone(), ModelId::new(model)),
                &format!("2026-08-04T0{n}:00:00Z"),
            )
            .unwrap();
            s.tag_run(&RequestId::new(&id), &format!("trial-{n}"))
                .unwrap();
            s.tag_context_class(&RequestId::new(id), BUGFIX).unwrap();
        }

        // Only the second trial is judged.
        let attached = s
            .record_outcome_report(
                &Report {
                    session: String::new(),
                    run_tag: "trial-2".into(),
                    verdict: Verdict::Rejected,
                    task_class: "unclassified".into(),
                    detail: String::new(),
                    source: Source::Verifier,
                },
                "2026-08-04T05:00:00Z",
            )
            .unwrap();
        assert_eq!(attached, 1, "one tag, one attempt, one attribution");

        let judged: Vec<String> = s
            .success_posteriors(1, 1)
            .unwrap()
            .into_iter()
            .filter(|r| r.class == BUGFIX)
            .map(|r| r.model.as_str().to_owned())
            .collect();
        assert_eq!(
            judged,
            vec!["model-b".to_owned()],
            "the other two trials were never judged and must carry no evidence"
        );
    }

    #[test]
    fn an_outcome_is_attributed_only_to_the_attempt_it_judged() {
        // The most consequential bug this file has had, and it corrupted every rate learned before it
        // was found. Session identity is derived from the request prefix, so two runs of the same prompt
        // are the same session. Unscoped, one verdict was attributed to every model that had ever served
        // that prompt — on the development database, 6 models and 10 rows from a single report.
        let s = store();
        let k = session(1);

        // Run one: model-a serves the prompt, and a verdict closes it out.
        s.insert_decision(
            &Decision::minimal(RequestId::new("r1"), k.clone(), ModelId::new("model-a")),
            "2026-08-04T01:00:00Z",
        )
        .unwrap();
        s.tag_context_class(
            &RequestId::new("r1"),
            "direct/web/debug/xs/fewtools/first/nothink",
        )
        .unwrap();
        assert_eq!(
            s.record_outcome_report(
                &report(&k, Verdict::Accepted, "unclassified"),
                "2026-08-04T02:00:00Z"
            )
            .unwrap(),
            1
        );

        // Run two: the *same prompt*, so the same session key, now served by model-b.
        s.insert_decision(
            &Decision::minimal(RequestId::new("r2"), k.clone(), ModelId::new("model-b")),
            "2026-08-04T03:00:00Z",
        )
        .unwrap();
        s.tag_context_class(
            &RequestId::new("r2"),
            "direct/web/debug/xs/fewtools/first/nothink",
        )
        .unwrap();
        let attached = s
            .record_outcome_report(
                &report(&k, Verdict::Rejected, "unclassified"),
                "2026-08-04T04:00:00Z",
            )
            .unwrap();
        assert_eq!(
            attached, 1,
            "the second verdict must credit only model-b, not every model that ever served this prompt"
        );

        // And the ledger reflects it: one accept for a, one reject for b, no crossover.
        let by_model: std::collections::HashMap<String, Posterior> = s
            .success_posteriors(1, 1)
            .unwrap()
            .into_iter()
            .filter(|r| r.class == "direct/web/debug/xs/fewtools/first/nothink")
            .map(|r| (r.model.as_str().to_owned(), r.posterior))
            .collect();
        assert_eq!(
            (by_model["model-a"].accepted, by_model["model-a"].rejected),
            (1, 0)
        );
        assert_eq!(
            (by_model["model-b"].accepted, by_model["model-b"].rejected),
            (0, 1)
        );
    }

    #[test]
    fn a_class_from_an_older_shape_is_never_stamped_as_current() {
        // The stamp is only worth having if the write path cannot lie. Asserting `matches_current_scheme`
        // against a freshly derived class proved the deriving code agreed with the constant; it did not
        // stop this path from stamping the current scheme onto a class that came from elsewhere.
        let s = store();
        let k = session(2);
        served(&s, &k, "model-a", "r1");
        // A class in the pre-harness shape, as a decision recorded by an older release would carry.
        s.tag_context_class(&RequestId::new("r1"), "web/xs/fewtools/first")
            .unwrap();
        s.record_outcome_report(
            &report(&k, Verdict::Accepted, "unclassified"),
            "2026-08-04T01:00:00Z",
        )
        .unwrap();

        let scheme: u32 = s
            .conn()
            .query_row("SELECT class_scheme FROM outcomes LIMIT 1", [], |r| {
                r.get(0)
            })
            .unwrap();
        assert_eq!(
            scheme, 0,
            "an old-shape class must not be stamped as current"
        );
        assert!(
            s.success_posteriors(1, 1).unwrap().is_empty(),
            "and so it must not reach the posterior"
        );
    }

    #[test]
    fn evidence_from_an_older_class_scheme_is_invisible() {
        // The guard against silently mixing schemes. When the axes change, old counts stay valid as
        // counts — they are answers to a different question, and a rate of 0.83 does not say which
        // question it answered. Blending them is worse than having no data, because it is confident.
        let s = store();
        let k = session(1);
        served(&s, &k, "model-a", "r1");
        s.tag_context_class(&RequestId::new("r1"), BUGFIX).unwrap();
        s.record_outcome_report(
            &report(&k, Verdict::Accepted, "unclassified"),
            "2026-08-04T01:00:00Z",
        )
        .unwrap();
        assert!(
            bucket(&s, "model-a", BUGFIX).is_some(),
            "current scheme is visible"
        );

        // Rewrite it as though an earlier release had recorded it.
        s.conn()
            .execute("UPDATE outcomes SET class_scheme = 1", [])
            .unwrap();
        assert!(
            s.success_posteriors(1, 1).unwrap().is_empty(),
            "an older scheme's evidence must not be blended into the current one"
        );
    }

    #[test]
    fn an_unclassified_outcome_never_reaches_the_posterior() {
        // It has no harness, no ecosystem and no kind, so there is no bucket to place it in and no
        // rollup level that reaches it. Retaining the row costs nothing; counting it would mean
        // inventing a global pool that the backoff chain deliberately does not have.
        let s = store();
        let k = session(1);
        served(&s, &k, "model-a", "r1");
        s.record_outcome_report(
            &report(&k, Verdict::Accepted, "unclassified"),
            "2026-08-04T01:00:00Z",
        )
        .unwrap();

        let stored: (String, u32) = s
            .conn()
            .query_row(
                "SELECT context_class, class_scheme FROM outcomes",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap();
        assert_eq!(
            stored,
            ("unclassified".to_owned(), 0),
            "kept, but marked unusable"
        );
        assert!(s.success_posteriors(1, 1).unwrap().is_empty());
    }
}
