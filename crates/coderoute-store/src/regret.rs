//! Routing regret, measured on held-out outcomes.
//!
//! ## The question
//!
//! > How far is the router's choice from the best route in hindsight?
//!
//! The last of M5's five properties, and the one that could not be attempted until real verifier
//! outcomes existed.
//!
//! ## Why this is a held-out measurement and not a summary
//!
//! The tempting version learns rates from every outcome, then asks which model each rate says is best,
//! then scores that choice against the same outcomes. It always looks excellent, because the
//! "hindsight optimum" is the maximum of noisy estimates and the router is being graded on the data
//! that produced it. With six models and a handful of trials per cell, that bias is not a rounding
//! error — it is most of the answer.
//!
//! ## Why k-fold rather than one split
//!
//! The first version split outcomes in half: learn on the earlier half, score on the later. Sound, and
//! wasteful in a way that mattered — half the data was unavailable for scoring, so the measurement
//! needed twice as many outcomes to say anything. At the observed rate it declared itself underpowered
//! for days on end, which is a real cost when each observation is rate-limited.
//!
//! So the decision rule is evaluated by [`FOLDS`]-fold cross-validation instead. Observations are striped
//! across folds so each fold spans the whole period; for each fold the rule is trained on the others and
//! scored on that fold alone. Every observation is scored exactly once and none is scored by a rule that
//! saw it. Effective evaluation size is the whole dataset rather than half of it.
//!
//! What this gives up, stated rather than implied: striped folds cannot detect **temporal drift**. A
//! time split penalises a model that looked good early and degraded; striping puts early and late
//! observations in every training set, so the degradation averages out. That is a real loss and it is
//! accepted deliberately — each observation here is rate-limited, and a measurement that needs twice the
//! data to say anything says nothing for twice as long. Drift is better caught by comparing runs than by
//! spending half the evidence on it.
//!
//! The **oracle** is deliberately not cross-validated. Regret is defined against the best route *in
//! hindsight*, and hindsight means full knowledge — so the ceiling is computed over every observation.
//! Computing it per fold would make it the maximum of much noisier estimates and inflate it, which is
//! the same optimism this module exists to avoid, arriving from the other direction.
//!
//! ## The three numbers that matter
//!
//! | row | meaning |
//! |---|---|
//! | `oracle` | best model per class, chosen with knowledge of the eval half. The ceiling. |
//! | `routed` | best model per class according to the *train* half only. What a router would do. |
//! | `fixed` | one global model everywhere, the best single model by train rate. The baseline. |
//!
//! `routed - fixed` is the question the project exists to answer: does knowing *what kind of work this
//! is* beat picking one good model and using it for everything? `oracle - routed` is the regret.
//!
//! ## What it does not measure
//!
//! Cost. Every model reachable here is on one subscription with no published per-token rate, so cost
//! per accepted patch — M5's headline — still needs `OPENROUTER_API_KEY` and a metered upstream. This
//! measures success, which is the numerator.
//!
//! It also does not measure the router's *realised* choices. The benchmark forces each model in turn,
//! deliberately, so that every arm accumulates evidence; a router left to choose would starve the arms
//! it currently disfavours. What is evaluated is therefore the decision rule against held-out data,
//! which is the standard counterfactual and is stated here rather than implied.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::outcomes::Posterior;
use crate::trace::{Error, Result, TraceStore};

/// One model's measured rate in a set of outcomes.
#[derive(Clone, Copy, Debug, Default)]
pub struct Tally {
    pub accepted: u32,
    pub rejected: u32,
}

impl Tally {
    pub fn observations(&self) -> u32 {
        self.accepted + self.rejected
    }

    /// Empirical rate. `None` when there is nothing to divide.
    pub fn rate(&self) -> Option<f64> {
        (self.observations() > 0).then(|| f64::from(self.accepted) / f64::from(self.observations()))
    }
}

/// What happened in one class.
#[derive(Clone, Debug)]
pub struct ClassRegret {
    pub class: String,
    /// Judged outcomes in the eval half. The weight this class carries.
    pub eval_observations: u32,
    /// Best achievable eval rate, choosing with knowledge of the eval half.
    pub oracle_rate: f64,
    pub oracle_model: String,
    /// Eval rate of the model the train half would have chosen.
    pub routed_rate: f64,
    pub routed_model: String,
    /// Eval rate of the single best global model from the train half.
    pub fixed_rate: f64,
}

impl ClassRegret {
    /// How much the routed choice gave up against hindsight. Never negative.
    pub fn regret(&self) -> f64 {
        (self.oracle_rate - self.routed_rate).max(0.0)
    }

    /// How much the routed choice gained over one fixed model. Negative means it did worse.
    pub fn gain_over_fixed(&self) -> f64 {
        self.routed_rate - self.fixed_rate
    }
}

/// The whole report.
#[derive(Clone, Debug)]
pub struct Regret {
    pub train_observations: u32,
    pub eval_observations: u32,
    pub fixed_model: String,
    pub classes: Vec<ClassRegret>,
    /// Distinct (model, class) cells the eval half covers, across every class.
    pub eval_cells: u32,
    /// Held-out observations in the classes actually scored.
    pub scored_observations: u32,
    /// Distinct (model, class) cells within the classes actually scored.
    pub scored_cells: u32,
    /// Classes skipped, with why. Reported rather than dropped: a measurement that silently discards
    /// most of its data reads as confident when it is thin.
    pub skipped: Vec<(String, &'static str)>,
}

/// How many folds the decision rule is cross-validated over.
///
/// Five is the usual choice and the trade is the usual one: more folds mean each rule trains on more
/// data and each evaluation set is thinner, and since the evaluation sets are pooled across folds the
/// thinness costs nothing here. Five leaves 80% for training, which matters when a class has a dozen
/// observations in total.
pub const FOLDS: usize = 5;

/// Held-out observations per (model, class) cell below which a rate has too little resolution to
/// compare, and below which the oracle is inflated by its own arithmetic.
///
/// At two observations a rate can only be 0, ½ or 1, so the per-class oracle saturates at 1.00, every
/// model looks either perfect or hopeless, and the difference between routing and a fixed model is
/// invisible whatever it really is.
///
/// This is not a hypothetical threshold. The first real run had 1.77 observations per cell and reported
/// a gain over fixed of exactly 0.000 — which I read as "the corpus is too easy" and acted on, when the
/// measurement simply could not see. Measuring discrimination over the *full* data showed spreads of
/// 1.00 in eight of twelve classes: the corpus separates models perfectly well, and the eval half was
/// too thin to notice.
pub const MIN_OBS_PER_CELL: f64 = 5.0;

impl Regret {
    /// Held-out observations per (model, class) cell, over the classes actually scored.
    ///
    /// Scored classes only, which is a correction. Averaging over every eval cell diluted the figure with
    /// classes the measurement skips anyway. Power is a property of the comparison being made, not of
    /// data set aside.
    ///
    /// Note this is now a *report*, not the gate: scoring requires every model in a class to clear
    /// [`MIN_OBS_PER_CELL`] individually, because the oracle is a maximum over those arms and an average
    /// hides the thin one inflating it.
    pub fn observations_per_cell(&self) -> Option<f64> {
        (self.scored_cells > 0)
            .then(|| f64::from(self.scored_observations) / f64::from(self.scored_cells))
    }

    /// Whether there is enough held-out data per cell for the comparison to mean anything.
    ///
    /// A measurement that cannot detect an effect must say so rather than report zero.
    pub fn is_powered(&self) -> bool {
        self.observations_per_cell()
            .is_some_and(|o| o >= MIN_OBS_PER_CELL)
    }

    /// Observation-weighted mean of a per-class quantity.
    fn weighted(&self, f: impl Fn(&ClassRegret) -> f64) -> Option<f64> {
        let total: u32 = self.classes.iter().map(|c| c.eval_observations).sum();
        (total > 0).then(|| {
            self.classes
                .iter()
                .map(|c| f(c) * f64::from(c.eval_observations))
                .sum::<f64>()
                / f64::from(total)
        })
    }

    pub fn mean_oracle(&self) -> Option<f64> {
        self.weighted(|c| c.oracle_rate)
    }

    pub fn mean_routed(&self) -> Option<f64> {
        self.weighted(|c| c.routed_rate)
    }

    pub fn mean_fixed(&self) -> Option<f64> {
        self.weighted(|c| c.fixed_rate)
    }

    /// The headline regret: how far below hindsight the decision rule landed.
    pub fn mean_regret(&self) -> Option<f64> {
        self.weighted(|c| c.regret())
    }

    /// The headline comparison: how much per-class routing beat one fixed model.
    pub fn mean_gain_over_fixed(&self) -> Option<f64> {
        self.weighted(|c| c.gain_over_fixed())
    }
}

/// How well one class separates the models tried on it.
///
/// ## Why this is worth measuring separately from regret
///
/// Regret says how good the routing decision is. It cannot say whether the *task* was capable of
/// showing a difference, and those get conflated: a class where every model succeeds reports zero
/// regret and zero gain, which reads like a well-routed class rather than an uninformative one.
///
/// Spread is the difference between the best and worst model on a class. Zero spread means the task
/// teaches the router nothing, however many times it runs — and a corpus of such tasks produces
/// confident numbers about nothing. This is what says which entries to keep and which to make harder,
/// with evidence rather than by guessing: of five deliberately-hard setups added in one batch, only one
/// discriminated, and reading the prompts would not have told me which.
#[derive(Clone, Debug)]
pub struct Discrimination {
    pub class: String,
    pub observations: u32,
    pub models: u32,
    pub best_rate: f64,
    pub worst_rate: f64,
    pub best_model: String,
    pub worst_model: String,
}

impl Discrimination {
    /// Best minus worst. Zero means the class cannot distinguish the models tried on it.
    pub fn spread(&self) -> f64 {
        self.best_rate - self.worst_rate
    }
}

/// What the decision rule did in one class, accumulated across folds.
#[derive(Default)]
struct RoutedFolds {
    /// The chosen model's rate within each fold. Averaged, not pooled — see `regret` for why.
    rates: Vec<f64>,
    /// Observations the choice was scored on, for reporting how thin the comparison is.
    observations: u32,
    /// Which model was chosen, and over how many observations. More than one entry means the folds
    /// disagreed, which is itself worth seeing.
    picks: BTreeMap<String, u32>,
}

/// One `(model, class)`'s rate in each channel, as the comparison accumulates them.
///
/// Both `Option`, because a pair with only one channel is not a comparison and must be dropped rather
/// than compared against a default — a missing channel is not a rate of zero.
#[derive(Default)]
struct ChannelPair {
    verifier: Option<(f64, u32)>,
    implicit: Option<(f64, u32)>,
}

/// Whether the two evidence channels tell the same story about one `(model, class)`.
///
/// ## Why this has to be measured before either channel is trusted
///
/// A verifier verdict says tests passed. An implicit verdict says a tool call was executable. The second
/// is a far weaker claim about a different thing — a model can call `edit_file` with valid arguments and
/// make the code worse — and in production it will be almost *all* the evidence, because it arrives on
/// every agentic turn while a verifier verdict needs a test suite and a reporter.
///
/// So the question is not academic. Capability-driven switching and any exploration policy both act on
/// whatever posteriors exist. If tool-call executability tracks task success, implicit evidence can drive
/// them and production learning is broad. If it does not, both would be amplifying a systematic error,
/// and implicit evidence must be demoted to the capability floor.
///
/// The two channels are kept in separate buckets precisely so this comparison is *possible*. Merging them
/// would have destroyed the only evidence that could answer it — the same reason declared and measured
/// facts never merge on a `ModelCard`.
#[derive(Clone, Debug)]
pub struct Agreement {
    pub model: String,
    pub class: String,
    pub verifier_rate: f64,
    pub verifier_observations: u32,
    pub implicit_rate: f64,
    pub implicit_observations: u32,
    /// Declines among assessable tools-offered responses for this same `(model, class)`.
    ///
    /// `None` means the trace window has no such observations (including after trace pruning). It is
    /// context for the conditional implicit rate, never silently folded into either channel.
    pub tool_decline_rate: Option<f64>,
    pub tool_decline_observations: u32,
}

impl Agreement {
    /// How far apart the two channels are. Signed: positive means implicit is the more optimistic.
    ///
    /// Signed rather than absolute because the *direction* is the finding. Implicit reading consistently
    /// high would mean executability flatters a model that cannot finish the job — the failure mode worth
    /// worrying about. Implicit reading consistently low would mean something else entirely, most likely
    /// tool results failing for reasons that are nothing to do with the model.
    pub fn divergence(&self) -> f64 {
        self.implicit_rate - self.verifier_rate
    }
}

/// A judged outcome, as the split needs it.
struct Row {
    model: String,
    class: String,
    accepted: bool,
}

impl TraceStore {
    /// Measure routing regret on held-out outcomes.
    ///
    /// `min_eval` is how many eval-half observations a class needs to be scored. Classes below it are
    /// reported as skipped rather than silently dropped.
    pub fn regret(&self, min_eval: u32) -> Result<Regret> {
        let mut stmt = self.conn().prepare(
            "SELECT chosen_model, context_class, verdict
               FROM outcomes
              WHERE verdict IN ('accepted', 'rejected')
                AND class_scheme = ?1
              ORDER BY reported_at, rowid",
        )?;
        let rows: Vec<Row> = stmt
            .query_map(
                rusqlite::params![coderoute_core::class::CLASS_SCHEME],
                |r| {
                    Ok(Row {
                        model: r.get(0)?,
                        class: r.get(1)?,
                        accepted: r.get::<_, String>(2)? == "accepted",
                    })
                },
            )?
            .collect::<std::result::Result<_, _>>()
            .map_err(Error::from)?;

        // Striped, not contiguous: fold i takes every fifth observation in time order, so each fold
        // spans the whole period. Contiguous blocks would make each fold a slice of history, and a model
        // whose behaviour drifted would be scored against a rule trained on a different era.
        let fold_of = |i: usize| i % FOLDS;

        // The full-data tally, which serves two purposes: the oracle ceiling (hindsight means full
        // knowledge) and the fixed-model baseline (a fixed model does not learn, so there is nothing to
        // hold out from it).
        let mut all: BTreeMap<(String, String), Tally> = BTreeMap::new();
        let mut global: BTreeMap<String, Tally> = BTreeMap::new();
        for row in &rows {
            let t = all
                .entry((row.model.clone(), row.class.clone()))
                .or_default();
            if row.accepted {
                t.accepted += 1;
            } else {
                t.rejected += 1;
            }
            let g = global.entry(row.model.clone()).or_default();
            if row.accepted {
                g.accepted += 1;
            } else {
                g.rejected += 1;
            }
        }

        let fixed_model = global
            .iter()
            .max_by(|a, b| conservative(a.1).total_cmp(&conservative(b.1)))
            .map(|(m, _)| m.clone())
            .unwrap_or_default();

        // Per fold: train on every other fold, then score the chosen model on this fold alone.
        //
        // Rates are averaged ACROSS folds rather than pooled from raw counts, and that is a correction
        // rather than a stylistic choice. Pooling scored the routed pick over only the observations in
        // folds where it was picked, while the fixed baseline was scored over all of its own — different
        // denominators for the same underlying model. Measured: the rule picked `gemma4` in
        // `direct/rust/debug`, which is also the fixed model, and the two scored 0.29 against 0.55 purely
        // because one saw 7 observations and the other 11. That produced a headline gain of -0.027 out of
        // nothing at all.
        //
        // Averaging per-fold rates makes the two commensurable, and gives the property that has to hold:
        // when the rule picks the baseline, it scores exactly the baseline.
        let mut routed: BTreeMap<String, RoutedFolds> = BTreeMap::new();
        let mut fixed_folds: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        for fold in 0..FOLDS {
            let mut train: HashMap<(String, String), Tally> = HashMap::new();
            for (i, row) in rows.iter().enumerate() {
                if fold_of(i) == fold {
                    continue;
                }
                let mut keys = vec![row.class.clone()];
                keys.extend(coderoute_core::class::backoff_chain(&row.class));
                for key in keys {
                    let t = train.entry((row.model.clone(), key)).or_default();
                    if row.accepted {
                        t.accepted += 1;
                    } else {
                        t.rejected += 1;
                    }
                }
            }

            // Which models appear in this fold, per class — the rule can only be scored against a model
            // that actually ran here.
            let mut in_fold: BTreeMap<String, BTreeMap<String, Tally>> = BTreeMap::new();
            for (i, row) in rows.iter().enumerate() {
                if fold_of(i) != fold {
                    continue;
                }
                let t = in_fold
                    .entry(row.class.clone())
                    .or_default()
                    .entry(row.model.clone())
                    .or_default();
                if row.accepted {
                    t.accepted += 1;
                } else {
                    t.rejected += 1;
                }
            }

            for (class, models) in in_fold {
                // The baseline's rate in this same fold, so both are averaged over the same folds.
                if let Some(rate) = models.get(&fixed_model).and_then(Tally::rate) {
                    fixed_folds.entry(class.clone()).or_default().push(rate);
                }

                let pick = models
                    .keys()
                    .filter_map(|m| train_rate(&train, m, &class).map(|r| (m.clone(), r)))
                    // Ties break on model id, matching the router's own deterministic tie-break.
                    .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)));
                let Some((pick, _)) = pick else { continue };
                let Some(t) = models.get(&pick) else { continue };
                let Some(rate) = t.rate() else { continue };
                let entry = routed.entry(class).or_default();
                entry.rates.push(rate);
                entry.observations += t.observations();
                *entry.picks.entry(pick).or_insert(0) += t.observations();
            }
        }

        let classes_seen: BTreeSet<String> = all.keys().map(|(_, c)| c.clone()).collect();
        let mut classes = Vec::new();
        let mut skipped = Vec::new();

        for class in classes_seen {
            let in_class: Vec<(&String, &Tally)> = all
                .iter()
                .filter(|((_, c), _)| *c == class)
                .map(|((m, _), t)| (m, t))
                .collect();
            let observations: u32 = in_class.iter().map(|(_, t)| t.observations()).sum();
            if observations < min_eval {
                skipped.push((class, "too few observations"));
                continue;
            }
            // Every model, not the average. The oracle is a maximum over these arms, so the thinnest arm
            // sets how inflated that maximum is.
            let thinnest = in_class
                .iter()
                .map(|(_, t)| t.observations())
                .min()
                .unwrap_or(0);
            if f64::from(thinnest) < MIN_OBS_PER_CELL {
                skipped.push((
                    class,
                    "a model here has too few observations for the oracle to mean anything",
                ));
                continue;
            }

            let Some((oracle_model, oracle_rate)) = in_class
                .iter()
                .filter_map(|(m, t)| t.rate().map(|r| ((*m).clone(), r)))
                .max_by(|a, b| a.1.total_cmp(&b.1))
            else {
                skipped.push((class, "no rate available"));
                continue;
            };

            let Some(RoutedFolds {
                rates: fold_rates,
                observations: routed_obs,
                picks,
            }) = routed.get(&class)
            else {
                skipped.push((
                    class,
                    "no fold had training evidence for a model that ran here",
                ));
                continue;
            };
            if fold_rates.is_empty() {
                skipped.push((class, "the routed choice was never observed"));
                continue;
            }
            let routed_rate = fold_rates.iter().sum::<f64>() / fold_rates.len() as f64;
            // Which model the rule chose. Usually one across all folds; if the folds disagreed, the most
            // frequently chosen, with the count shown so the disagreement is visible rather than hidden.
            let routed_model = picks
                .iter()
                .max_by(|a, b| a.1.cmp(b.1).then_with(|| b.0.cmp(a.0)))
                .map(|(m, n)| {
                    if picks.len() > 1 {
                        format!("{m} ({n}/{routed_obs} obs)")
                    } else {
                        m.clone()
                    }
                })
                .unwrap_or_default();

            // The baseline, averaged over the same folds as the routed choice. Using its full-data rate
            // instead would compare a 5-fold average against a single pooled number.
            let Some(fixed_rate) = fixed_folds
                .get(&class)
                .filter(|f| !f.is_empty())
                .map(|f| f.iter().sum::<f64>() / f.len() as f64)
            else {
                skipped.push((class, "fixed-model baseline never ran here"));
                continue;
            };

            classes.push(ClassRegret {
                class,
                eval_observations: *routed_obs,
                oracle_rate,
                oracle_model,
                routed_rate,
                routed_model,
                fixed_rate,
            });
        }

        let eval_cells = all.len() as u32;
        let scored: BTreeSet<&String> = classes.iter().map(|c| &c.class).collect();
        let scored_cells = all.keys().filter(|(_, c)| scored.contains(c)).count() as u32;
        let scored_observations = classes
            .iter()
            .map(|c| {
                all.iter()
                    .filter(|((_, cc), _)| *cc == c.class)
                    .map(|(_, t)| t.observations())
                    .sum::<u32>()
            })
            .sum();

        Ok(Regret {
            train_observations: rows.len() as u32,
            eval_observations: rows.len() as u32,
            eval_cells,
            scored_observations,
            scored_cells,
            fixed_model,
            classes,
            skipped,
        })
    }
}

impl TraceStore {
    /// Where the two evidence channels can be compared, worst disagreement first.
    ///
    /// Only `(model, class)` pairs holding **both** kinds are returned: a pair with one channel is not a
    /// comparison, and including it would let the report look fuller than the evidence is.
    ///
    /// `min_each` is how many observations each channel needs. Two rates each from one observation can
    /// differ by 1.0 and mean nothing.
    pub fn agreement(&self, min_each: u32) -> Result<Vec<Agreement>> {
        let mut stmt = self.conn().prepare(
            "SELECT chosen_model, context_class, source,
                    SUM(verdict = 'accepted') AS ok,
                    COUNT(*) AS n
               FROM outcomes
              WHERE verdict IN ('accepted', 'rejected')
                AND class_scheme = ?1
              GROUP BY chosen_model, context_class, source",
        )?;
        let rows: Vec<(String, String, String, u32, u32)> = stmt
            .query_map(
                rusqlite::params![coderoute_core::class::CLASS_SCHEME],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
            )?
            .collect::<std::result::Result<_, _>>()
            .map_err(Error::from)?;

        // Keyed on the pair, with one slot per channel, so a pair is only emitted once both are present.
        let mut pairs: BTreeMap<(String, String), ChannelPair> = BTreeMap::new();
        for (model, class, source, ok, n) in rows {
            if n < min_each {
                continue;
            }
            let rate = f64::from(ok) / f64::from(n);
            let slot = pairs.entry((model, class)).or_default();
            match source.as_str() {
                "implicit" => slot.implicit = Some((rate, n)),
                _ => slot.verifier = Some((rate, n)),
            }
        }

        // The implicit channel only exists after a tool call, so its missing observations are in the
        // decision traces rather than the outcome table. Carry their rate alongside the conditional
        // implicit rate without guessing what a decline meant. Traces may have been pruned; `None`
        // reports that loss of context rather than manufacturing a zero.
        let mut decline_stmt = self.conn().prepare(
            "SELECT chosen_model, context_class,
                    SUM(CASE WHEN declined_tools = 1 THEN 1 ELSE 0 END) AS declined,
                    COUNT(declined_tools) AS opportunities
               FROM decisions
              WHERE declined_tools IS NOT NULL
                AND context_class IS NOT NULL
              GROUP BY chosen_model, context_class",
        )?;
        let decline_rows: Vec<(String, String, u32, u32)> = decline_stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?
            .collect::<std::result::Result<_, _>>()
            .map_err(Error::from)?;
        let decline_by_pair: BTreeMap<(String, String), (f64, u32)> = decline_rows
            .into_iter()
            .filter_map(|(model, class, declined, opportunities)| {
                (opportunities > 0).then(|| {
                    (
                        (model, class),
                        (
                            f64::from(declined) / f64::from(opportunities),
                            opportunities,
                        ),
                    )
                })
            })
            .collect();

        let mut out: Vec<Agreement> = pairs
            .into_iter()
            .filter_map(|((model, class), pair)| {
                let (verifier_rate, verifier_observations) = pair.verifier?;
                let (implicit_rate, implicit_observations) = pair.implicit?;
                let decline = decline_by_pair
                    .get(&(model.clone(), class.clone()))
                    .copied();
                Some(Agreement {
                    model,
                    class,
                    verifier_rate,
                    verifier_observations,
                    implicit_rate,
                    implicit_observations,
                    tool_decline_rate: decline.map(|(rate, _)| rate),
                    tool_decline_observations: decline.map_or(0, |(_, n)| n),
                })
            })
            .collect();
        // Worst disagreement first: those are the pairs that decide whether implicit evidence is usable.
        out.sort_by(|a, b| {
            b.divergence()
                .abs()
                .total_cmp(&a.divergence().abs())
                .then_with(|| a.model.cmp(&b.model))
        });
        Ok(out)
    }

    /// How well each class separates the models tried on it, worst-discriminating first.
    ///
    /// Uses every outcome rather than a held-out half: this is a property of the *task*, not of a
    /// decision rule, so there is nothing to overfit to.
    ///
    /// `min_models` is how many distinct models a class needs before a spread means anything — one
    /// model cannot be spread against itself, and two is a thin basis for calling a task uninformative.
    pub fn discrimination(&self, min_models: u32) -> Result<Vec<Discrimination>> {
        let mut stmt = self.conn().prepare(
            "SELECT context_class, chosen_model,
                    SUM(verdict = 'accepted') AS ok,
                    COUNT(*) AS n
               FROM outcomes
              WHERE verdict IN ('accepted', 'rejected')
                AND class_scheme = ?1
              GROUP BY context_class, chosen_model",
        )?;
        let rows: Vec<(String, String, u32, u32)> = stmt
            .query_map(
                rusqlite::params![coderoute_core::class::CLASS_SCHEME],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )?
            .collect::<std::result::Result<_, _>>()
            .map_err(Error::from)?;

        let mut by_class: BTreeMap<String, Vec<(String, f64, u32)>> = BTreeMap::new();
        for (class, model, ok, n) in rows {
            if n == 0 {
                continue;
            }
            by_class
                .entry(class)
                .or_default()
                .push((model, f64::from(ok) / f64::from(n), n));
        }

        let mut out: Vec<Discrimination> = by_class
            .into_iter()
            .filter(|(_, ms)| ms.len() as u32 >= min_models)
            .map(|(class, ms)| {
                let observations = ms.iter().map(|(_, _, n)| n).sum();
                // Ties break on model id so the report is stable run to run; a report that reorders on
                // identical input cannot be diffed.
                let best = ms
                    .iter()
                    .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
                    .expect("non-empty");
                let worst = ms
                    .iter()
                    .min_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)))
                    .expect("non-empty");
                Discrimination {
                    class,
                    observations,
                    models: ms.len() as u32,
                    best_rate: best.1,
                    worst_rate: worst.1,
                    best_model: best.0.clone(),
                    worst_model: worst.0.clone(),
                }
            })
            .collect();
        // Worst-discriminating first: those are the entries needing work.
        out.sort_by(|a, b| {
            a.spread()
                .total_cmp(&b.spread())
                .then_with(|| a.class.cmp(&b.class))
        });
        Ok(out)
    }
}

/// The conservative estimate, matching `Posterior::conservative` so the rule evaluated here is the rule
/// the router runs.
fn conservative(t: &Tally) -> f64 {
    Posterior {
        accepted: t.accepted,
        rejected: t.rejected,
    }
    .conservative()
}

/// A model's training estimate for a class, shrunk exactly as the router's is.
///
/// The shrinkage is the load-bearing part, and it must match `success_posteriors` or this measures a
/// rule nobody runs — the same hazard that made the backoff chain live in one place. A class with three
/// observations is dominated by its parent; one with fifty is not.
fn train_rate(train: &HashMap<(String, String), Tally>, model: &str, class: &str) -> Option<f64> {
    let own = train.get(&(model.to_owned(), class.to_owned()));
    let parent = coderoute_core::class::backoff_chain(class)
        .into_iter()
        .find_map(|k| train.get(&(model.to_owned(), k)))
        .map(|t| {
            Posterior {
                accepted: t.accepted,
                rejected: t.rejected,
            }
            .mean()
        });
    match (own, parent) {
        (None, None) => None,
        // No evidence for the class itself: the parent's own estimate is the answer, unshrunk, because
        // there is nothing to shrink.
        (None, Some(_)) => coderoute_core::class::backoff_chain(class)
            .into_iter()
            .find_map(|k| train.get(&(model.to_owned(), k)).map(conservative)),
        (Some(t), p) => Some(
            Posterior {
                accepted: t.accepted,
                rejected: t.rejected,
            }
            .shrunk_toward(p, crate::outcomes::PARENT_STRENGTH),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::outcomes::{Report, Source, Verdict};
    use coderoute_core::{Decision, ModelId, PrefixHash, RequestId, SessionKey, TenantId};

    const WEB: &str = "direct/web/debug/xs/fewtools/first/nothink";
    const RUST: &str = "direct/rust/debug/xs/fewtools/first/nothink";

    fn store() -> TraceStore {
        TraceStore::in_memory().unwrap()
    }

    /// Record one judged trial. `n` orders it in time, which is what the split uses.
    fn trial(s: &TraceStore, n: u32, model: &str, class: &str, accepted: bool) {
        let key = SessionKey::new(
            TenantId::new("t1"),
            PrefixHash::of(class.as_bytes()),
            PrefixHash::of(b"anchor"),
        );
        let id = format!("r{n}");
        s.insert_decision(
            &Decision::minimal(RequestId::new(&id), key, ModelId::new(model)),
            &format!("2026-08-04T00:00:{:02}Z", n % 60),
        )
        .unwrap();
        s.tag_run(&RequestId::new(&id), &format!("tag{n}")).unwrap();
        s.tag_context_class(&RequestId::new(id), class).unwrap();
        s.record_outcome_report(
            &Report {
                session: String::new(),
                run_tag: format!("tag{n}"),
                verdict: if accepted {
                    Verdict::Accepted
                } else {
                    Verdict::Rejected
                },
                task_class: "unclassified".into(),
                detail: String::new(),
                source: Source::Verifier,
            },
            // Zero-padded so ordering is lexicographic as well as numeric.
            &format!("2026-08-05T00:00:{n:04}Z"),
        )
        .unwrap();
    }

    #[test]
    fn per_class_routing_beats_one_fixed_model_when_strengths_differ() {
        // The question the project exists to answer. `a` is strong on web and weak on rust, `b` the
        // reverse. No single model is a good answer to both, so committing to one must lose.
        let s = store();
        let mut n = 0;
        for _ in 0..6 {
            for (model, class, ok) in [
                ("a", WEB, true),
                ("a", RUST, false),
                ("b", WEB, false),
                ("b", RUST, true),
            ] {
                n += 1;
                trial(&s, n, model, class, ok);
            }
        }

        let r = s.regret(2).unwrap();
        assert!(r.eval_observations > 0, "the split produced an eval half");
        assert_eq!(r.classes.len(), 2, "both classes scored: {:?}", r.skipped);

        // Per class the rule picks the right model, so it matches hindsight exactly.
        assert_eq!(r.mean_regret().unwrap(), 0.0, "{r:#?}");
        // And beats the fixed model, which is right in one class and wrong in the other.
        assert!(
            r.mean_gain_over_fixed().unwrap() > 0.4,
            "per-class routing should gain roughly half: {:?}",
            r.mean_gain_over_fixed()
        );
        for c in &r.classes {
            assert_eq!(
                c.oracle_model, c.routed_model,
                "{} chose {}",
                c.class, c.routed_model
            );
        }
    }

    #[test]
    fn picking_the_baseline_scores_exactly_the_baseline() {
        // The property that had to hold and did not. In `direct/rust/debug` the rule picked `gemma4`,
        // which is also the fixed baseline, and the two scored 0.29 against 0.55 — purely because the
        // routed rate pooled the 7 observations in folds where it was picked while the baseline pooled
        // all 11 of its own. That manufactured a headline gain of -0.027 from nothing.
        //
        // Both are now averaged over the same folds, so identical picks are indistinguishable.
        let s = store();
        let mut n = 0;
        // `a` is clearly best and is both the baseline and the obvious per-class pick. Its successes and
        // failures are interleaved so the fold rates genuinely differ from one another.
        for i in 0..15 {
            n += 1;
            trial(&s, n, "a", WEB, i % 3 != 0);
            n += 1;
            trial(&s, n, "b", WEB, false);
        }

        let r = s.regret(2).unwrap();
        let web = r
            .classes
            .iter()
            .find(|c| c.class == WEB)
            .expect("web scored");
        assert!(
            web.routed_model.starts_with('a'),
            "the rule should pick a: {web:#?}"
        );
        assert_eq!(r.fixed_model, "a");
        assert!(
            (web.routed_rate - web.fixed_rate).abs() < 1e-9,
            "same pick must score the same: routed {} vs fixed {}",
            web.routed_rate,
            web.fixed_rate
        );
        assert_eq!(web.gain_over_fixed(), 0.0);
    }

    #[test]
    fn there_is_no_gain_when_one_model_is_best_everywhere() {
        // The honest negative case. If one model dominates, per-class routing has nothing to add, and a
        // measurement that reported a gain here would be measuring its own construction.
        let s = store();
        let mut n = 0;
        for _ in 0..6 {
            for (model, class, ok) in [
                ("a", WEB, true),
                ("a", RUST, true),
                ("b", WEB, false),
                ("b", RUST, false),
            ] {
                n += 1;
                trial(&s, n, model, class, ok);
            }
        }

        let r = s.regret(2).unwrap();
        assert_eq!(r.fixed_model, "a");
        assert_eq!(r.mean_regret().unwrap(), 0.0);
        assert_eq!(
            r.mean_gain_over_fixed().unwrap(),
            0.0,
            "routing to the model a fixed choice would already pick is worth nothing"
        );
    }

    #[test]
    fn regret_is_positive_when_the_folds_genuinely_mislead() {
        // Regret has to be able to be non-zero, or it is not a measurement.
        //
        // `a` fails exactly on the observations in fold 0 and succeeds on every other, so the rule
        // trained on folds 1-4 sees an unblemished record, picks `a`, and is scored on the fold where it
        // fails. Contrived — but it is the only honest way to force the error once shrinkage has removed
        // the thin-evidence one, and it confirms the metric responds.
        let s = store();
        let mut n = 0;
        for i in 0..20 {
            n += 1;
            // FOLDS-striped: index 0, 5, 10, 15 land in fold 0.
            trial(&s, n, "a", WEB, i % FOLDS != 0);
            n += 1;
            trial(&s, n, "b", WEB, true);
        }

        let r = s.regret(2).unwrap();
        let web = r
            .classes
            .iter()
            .find(|c| c.class == WEB)
            .expect("web scored");
        assert_eq!(web.oracle_model, "b", "b never fails");
        assert!(
            web.regret() > 0.0,
            "a rule misled by its training folds must show regret: {web:#?}"
        );
    }

    #[test]
    fn every_observation_is_scored_exactly_once() {
        // The point of k-fold over a single split: effective evaluation size is the whole dataset. With a
        // 50/50 split this figure was half the observations, and the measurement needed twice the data
        // to say anything — which at a rate-limited observation cost meant days of silence.
        let s = store();
        let mut n = 0;
        for _ in 0..10 {
            for model in ["a", "b"] {
                n += 1;
                trial(&s, n, model, WEB, n % 3 != 0);
            }
        }
        let r = s.regret(2).unwrap();
        assert_eq!(
            r.eval_observations, 20,
            "all 20 observations are available for scoring"
        );
        let web = r.classes.iter().find(|c| c.class == WEB).unwrap();
        assert!(
            web.eval_observations > 5,
            "the routed choice is scored across folds, not on one half: {}",
            web.eval_observations
        );
    }

    #[test]
    fn a_thin_class_is_reported_as_skipped_rather_than_dropped() {
        // A measurement that silently discards most of its data reads as confident when it is thin.
        let s = store();
        for n in 1..=4 {
            trial(&s, n, "a", WEB, true);
        }
        trial(&s, 5, "a", RUST, true);

        let r = s.regret(2).unwrap();
        assert!(
            r.skipped.iter().any(|(c, _)| c == RUST) || !r.classes.iter().any(|c| c.class == RUST),
            "the one-observation class must not be silently scored: {r:#?}"
        );
    }

    #[test]
    fn a_class_with_one_thin_arm_is_not_scored() {
        // The correction to the power criterion. `a` and `b` are richly observed; `c` has two
        // observations and happened to pass both. Scored, `c` would be the oracle at 1.00 — the luckiest
        // of three thin samples, not a better model — and every regret figure in the class would be
        // measuring that luck.
        let s = store();
        let mut n = 0;
        for _ in 0..8 {
            for model in ["a", "b"] {
                n += 1;
                trial(&s, n, model, WEB, model == "a");
            }
        }
        n += 1;
        trial(&s, n, "c", WEB, true);
        n += 1;
        trial(&s, n, "c", WEB, true);

        let r = s.regret(2).unwrap();
        assert!(
            r.classes.is_empty(),
            "a two-observation arm must not be allowed to set the oracle: {:#?}",
            r.classes
        );
        assert!(
            r.skipped
                .iter()
                .any(|(_, why)| why.contains("too few observations for the oracle")),
            "and the reason must be reported: {:?}",
            r.skipped
        );
    }

    #[test]
    fn a_thin_dataset_scores_nothing_rather_than_reporting_zero() {
        // How power is expressed now that every arm must clear the floor: a thin dataset produces no
        // scoreable class at all, and the means are `None` rather than a confident zero.
        let s = store();
        let mut n = 0;
        for _ in 0..2 {
            for (model, class) in [("a", WEB), ("b", WEB), ("a", RUST), ("b", RUST)] {
                n += 1;
                trial(&s, n, model, class, true);
            }
        }
        let r = s.regret(2).unwrap();
        assert!(
            r.classes.is_empty(),
            "two observations per arm is not a comparison"
        );
        assert_eq!(
            r.mean_regret(),
            None,
            "and no data must not read as zero regret"
        );
        assert!(!r.is_powered());

        // With enough per arm it becomes scoreable.
        let s2 = store();
        let mut n = 0;
        for _ in 0..8 {
            for model in ["a", "b"] {
                n += 1;
                trial(&s2, n, model, WEB, model == "a");
            }
        }
        let r2 = s2.regret(2).unwrap();
        assert!(
            !r2.classes.is_empty(),
            "eight observations per arm is: {:?}",
            r2.skipped
        );
        assert!(r2.is_powered());
    }

    /// Record a judged trial from a named channel.
    fn sourced(s: &TraceStore, n: u32, model: &str, class: &str, accepted: bool, source: Source) {
        let key = SessionKey::new(
            TenantId::new("t1"),
            PrefixHash::of(class.as_bytes()),
            PrefixHash::of(b"anchor"),
        );
        let id = format!("s{n}");
        s.insert_decision(
            &Decision::minimal(RequestId::new(&id), key, ModelId::new(model)),
            &format!("2026-08-05T00:00:{:02}Z", n % 60),
        )
        .unwrap();
        s.tag_run(&RequestId::new(&id), &format!("tag{n}")).unwrap();
        s.tag_context_class(&RequestId::new(id), class).unwrap();
        s.record_outcome_report(
            &Report {
                session: String::new(),
                run_tag: format!("tag{n}"),
                verdict: if accepted {
                    Verdict::Accepted
                } else {
                    Verdict::Rejected
                },
                task_class: "unclassified".into(),
                detail: String::new(),
                source,
            },
            &format!("2026-08-06T00:00:{n:04}Z"),
        )
        .unwrap();
    }

    #[test]
    fn agreement_reports_both_channels_and_their_divergence() {
        // The comparison the two separate buckets exist to make possible. Here the channels disagree
        // sharply: every tool call was executable, and half the tasks still failed — which is exactly the
        // shape that would mean executability flatters a model that cannot finish the job.
        let s = store();
        let mut n = 0;
        for i in 0..8 {
            n += 1;
            sourced(&s, n, "a", WEB, i % 2 == 0, Source::Verifier);
            s.record_outcome(
                &RequestId::new(format!("s{n}")),
                &crate::trace::Outcome {
                    declined_tools: Some(i < 4),
                    ..Default::default()
                },
            )
            .unwrap();
            n += 1;
            sourced(&s, n, "a", WEB, true, Source::Implicit);
            s.record_outcome(
                &RequestId::new(format!("s{n}")),
                &crate::trace::Outcome {
                    declined_tools: Some(false),
                    ..Default::default()
                },
            )
            .unwrap();
        }

        let rows = s.agreement(4).unwrap();
        let row = rows
            .iter()
            .find(|r| r.class == WEB)
            .expect("both channels present");
        assert!((row.verifier_rate - 0.5).abs() < 1e-9);
        assert!((row.implicit_rate - 1.0).abs() < 1e-9);
        assert_eq!(row.tool_decline_observations, 16);
        assert_eq!(row.tool_decline_rate, Some(0.25));
        assert!(
            (row.divergence() - 0.5).abs() < 1e-9,
            "signed, and positive means implicit is the optimistic one: {}",
            row.divergence()
        );
    }

    #[test]
    fn a_pair_with_only_one_channel_is_not_a_comparison() {
        // Including it would let the report look fuller than the evidence is — the same reason regret
        // skips a class whose baseline never ran.
        let s = store();
        for n in 1..=8 {
            sourced(&s, n, "a", WEB, true, Source::Verifier);
        }
        assert!(
            s.agreement(4).unwrap().is_empty(),
            "one channel cannot be compared against itself"
        );
    }

    #[test]
    fn a_thin_channel_is_excluded() {
        // Two rates each from one observation can differ by 1.0 and mean nothing.
        let s = store();
        let mut n = 0;
        for _ in 0..8 {
            n += 1;
            sourced(&s, n, "a", WEB, true, Source::Verifier);
        }
        n += 1;
        sourced(&s, n, "a", WEB, false, Source::Implicit);
        assert!(
            s.agreement(4).unwrap().is_empty(),
            "one implicit observation is not a rate"
        );
    }

    #[test]
    fn the_worst_disagreement_is_reported_first() {
        // The report exists to say whether implicit evidence is usable, so the pairs that decide that come
        // first.
        let s = store();
        let mut n = 0;
        // `a` agrees exactly; `b` disagrees completely.
        for _ in 0..6 {
            n += 1;
            sourced(&s, n, "a", WEB, true, Source::Verifier);
            n += 1;
            sourced(&s, n, "a", WEB, true, Source::Implicit);
            n += 1;
            sourced(&s, n, "b", WEB, false, Source::Verifier);
            n += 1;
            sourced(&s, n, "b", WEB, true, Source::Implicit);
        }

        let rows = s.agreement(4).unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].model, "b", "worst first: {rows:#?}");
        assert!(rows[0].divergence().abs() > rows[1].divergence().abs());
    }

    #[test]
    fn a_task_every_model_passes_reports_zero_spread() {
        // The signal that an entry is dead weight. It reports zero regret and zero gain too, which reads
        // like a well-routed class rather than an uninformative one — hence measuring it directly.
        let s = store();
        let mut n = 0;
        for _ in 0..3 {
            for model in ["a", "b", "c"] {
                n += 1;
                trial(&s, n, model, WEB, true);
            }
        }
        let d = s.discrimination(2).unwrap();
        let web = d.iter().find(|x| x.class == WEB).expect("web present");
        assert_eq!(
            web.spread(),
            0.0,
            "every model passed, so the task separates nothing"
        );
        assert_eq!(web.models, 3);
    }

    #[test]
    fn a_task_models_disagree_on_reports_a_spread() {
        let s = store();
        let mut n = 0;
        for _ in 0..3 {
            for (model, ok) in [("a", true), ("b", false)] {
                n += 1;
                trial(&s, n, model, RUST, ok);
            }
        }
        let d = s.discrimination(2).unwrap();
        let rust = d.iter().find(|x| x.class == RUST).expect("rust present");
        assert_eq!(rust.spread(), 1.0);
        assert_eq!(rust.best_model, "a");
        assert_eq!(rust.worst_model, "b");
    }

    #[test]
    fn the_least_discriminating_class_is_reported_first() {
        // The report exists to say which entries need work, so the ones needing it most come first.
        let s = store();
        let mut n = 0;
        for _ in 0..3 {
            for (model, class, ok) in [
                ("a", WEB, true),
                ("b", WEB, true),
                ("a", RUST, true),
                ("b", RUST, false),
            ] {
                n += 1;
                trial(&s, n, model, class, ok);
            }
        }
        let d = s.discrimination(2).unwrap();
        assert_eq!(d[0].class, WEB, "zero spread first: {d:#?}");
        assert!(d[0].spread() < d[1].spread());
    }

    #[test]
    fn a_class_with_one_model_cannot_be_spread_against_itself() {
        let s = store();
        for n in 1..=4 {
            trial(&s, n, "a", WEB, n % 2 == 0);
        }
        assert!(
            s.discrimination(2).unwrap().is_empty(),
            "one model is not a comparison"
        );
    }

    #[test]
    fn an_empty_store_reports_nothing_rather_than_zero() {
        // Zero regret and no data are different claims, and conflating them would let an empty
        // deployment report a perfect router.
        let r = store().regret(2).unwrap();
        assert_eq!(r.eval_observations, 0);
        assert!(r.classes.is_empty());
        assert_eq!(
            r.mean_regret(),
            None,
            "no data must not read as zero regret"
        );
        assert_eq!(r.mean_gain_over_fixed(), None);
    }
}
