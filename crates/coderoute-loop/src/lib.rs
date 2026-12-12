//! Loop detection.
//!
//! Two detectors chosen by profile — a repeated-action detector for general agent
//! trajectories, and a patch/error-cycle detector for coding work — over a trajectory read
//! out of the request body rather than tracked across requests. Harnesses send the full
//! conversation every turn, so there is no cross-request state to desynchronise.
//!
//! ## The distinction everything rests on
//!
//! **Repetition is not a loop. Repetition without progress is.** An agent reading a file
//! twice is working; running the tests five times while the failures change is working;
//! running them five times with byte-identical output is stuck. Every detector keys on a
//! repeated action whose *result* also repeats.
//!
//! ## Why interruption is off by default
//!
//! A false positive kills a working run, which corrupts a measurement more thoroughly than
//! the spend it saves. So `loop_detector.interrupt` defaults to `false` and
//! `loop_detector.shadow` to `true`: detection runs, verdicts are recorded with their
//! evidence, and nothing is killed until the recall *and* false-positive numbers justify it.
//! `docs/benchmarks.md` requires both, because recall alone is trivially gamed by flagging
//! everything.

mod detect;
mod trajectory;

pub use detect::{LoopKind, Thresholds, Verdict, detect};
pub use trajectory::{Step, Trajectory, extract, looks_like_failure, normalise};

use coderoute_core::config::LoopConfig;

/// What to do about a detected loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    /// Detection is switched off entirely.
    Disabled,
    /// Record the verdict; let the request through.
    Record,
    /// Record and refuse the request.
    Interrupt,
}

/// Decide what a verdict licenses, given configuration.
///
/// Separate from detection on purpose, and the same discipline as the response cache: the
/// measurement must be obtainable without taking the risk it measures. Folding the decision
/// into `detect` would mean the only way to learn whether interrupting is safe was to
/// interrupt.
pub fn action(config: &LoopConfig) -> Action {
    match (config.interrupt, config.shadow) {
        (true, _) => Action::Interrupt,
        (false, true) => Action::Record,
        (false, false) => Action::Disabled,
    }
}

/// Tally of shadow-mode verdicts, for the M5 recall/false-positive report.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShadowTally {
    pub requests_examined: u64,
    pub repeated_action: u64,
    pub error_cycle: u64,
    pub oscillation: u64,
}

impl ShadowTally {
    pub fn record(&mut self, verdict: Option<&Verdict>) {
        self.requests_examined += 1;
        match verdict.map(|v| v.kind) {
            Some(LoopKind::RepeatedAction) => self.repeated_action += 1,
            Some(LoopKind::ErrorCycle) => self.error_cycle += 1,
            Some(LoopKind::Oscillation) => self.oscillation += 1,
            None => {}
        }
    }

    pub fn flagged(&self) -> u64 {
        self.repeated_action + self.error_cycle + self.oscillation
    }

    /// Fraction of examined requests flagged, or `None` with nothing examined.
    ///
    /// Not a precision figure and must not be read as one — that needs labels this tally does
    /// not have. It answers only "how noisy is this detector on live traffic", which is the
    /// number that says whether enabling interruption is even worth evaluating.
    pub fn flag_rate(&self) -> Option<f64> {
        (self.requests_examined > 0).then(|| self.flagged() as f64 / self.requests_examined as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(interrupt: bool, shadow: bool) -> LoopConfig {
        LoopConfig {
            interrupt,
            shadow,
            repeat_threshold: 3,
            window: 12,
        }
    }

    #[test]
    fn the_shipped_default_records_without_interrupting() {
        assert_eq!(action(&LoopConfig::default()), Action::Record);
    }

    #[test]
    fn every_switch_combination_maps_to_one_action() {
        assert_eq!(action(&config(false, false)), Action::Disabled);
        assert_eq!(action(&config(false, true)), Action::Record);
        assert_eq!(action(&config(true, false)), Action::Interrupt);
        // Config validation rejects interrupt+shadow together; if it ever reaches here,
        // interrupting is the setting the operator asked for, so it wins.
        assert_eq!(action(&config(true, true)), Action::Interrupt);
    }

    #[test]
    fn the_tally_separates_kinds() {
        // Kept apart because they call for different responses: a repeated action suggests a
        // stuck tool, an error cycle suggests the agent needs a different model.
        let mut t = ShadowTally::default();
        let verdict = |kind| Verdict {
            kind,
            tool: "t".into(),
            occurrences: 3,
            window: 12,
            evidence: String::new(),
        };
        t.record(Some(&verdict(LoopKind::RepeatedAction)));
        t.record(Some(&verdict(LoopKind::ErrorCycle)));
        t.record(None);

        assert_eq!(t.requests_examined, 3);
        assert_eq!(t.repeated_action, 1);
        assert_eq!(t.error_cycle, 1);
        assert_eq!(t.oscillation, 0);
        assert_eq!(t.flagged(), 2);
    }

    #[test]
    fn an_unexamined_detector_reports_no_rate() {
        // `None` rather than 0.0. "Nothing examined" and "nothing flagged" are opposite
        // facts, and reading them the same would suggest a quiet detector when there is
        // simply no data.
        assert_eq!(ShadowTally::default().flag_rate(), None);

        let mut t = ShadowTally::default();
        t.record(None);
        assert_eq!(t.flag_rate(), Some(0.0));
    }
}
