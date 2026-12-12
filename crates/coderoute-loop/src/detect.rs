//! The detectors.
//!
//! ## The distinction the whole thing rests on
//!
//! **Repetition is not a loop. Repetition without progress is.**
//!
//! An agent reading the same file twice is working. Running the test suite five times while
//! the failures change is working. Running it five times with byte-identical output is
//! stuck. So every detector here keys on a repeated action whose *result* is also repeated,
//! and a repeated action with changing results is explicitly not flagged.
//!
//! That asymmetry is why recall must be reported with a false-positive rate.
//! `docs/benchmarks.md` says it outright: recall alone is trivially gamed by flagging
//! everything, and a false positive kills a working run — which corrupts a measurement more
//! thoroughly than the spend it saves. Interruption is therefore off by default and every
//! verdict carries its evidence, so a shadow finding can be judged rather than trusted.

use coderoute_core::PrefixHash;

use crate::trajectory::{Step, Trajectory};

/// What kind of loop was found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoopKind {
    /// The same action, with the same result, repeated. The general case.
    RepeatedAction,
    /// The same *failure* recurring across actions that are not all identical — the
    /// patch/error cycle: edit, build fails, edit differently, build fails the same way.
    ///
    /// Distinguished from `RepeatedAction` because the agent *is* varying its behaviour and
    /// still getting nowhere, which is a different situation to report and a different one to
    /// interrupt.
    ErrorCycle,
    /// Two actions alternating: A, B, A, B. An edit-then-revert cycle shows up here and not
    /// as a repeated action, because no single action repeats consecutively.
    Oscillation,
}

impl LoopKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::RepeatedAction => "repeated_action",
            Self::ErrorCycle => "error_cycle",
            Self::Oscillation => "oscillation",
        }
    }
}

/// A detected loop, with enough evidence to judge it.
///
/// Evidence is not optional decoration. Interruption is off by default, so every verdict is
/// read by a human deciding whether the detector is trustworthy — and a bare "loop detected"
/// is unreviewable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Verdict {
    pub kind: LoopKind,
    /// The tool at the centre of it.
    pub tool: String,
    /// How many times the repeating element occurred inside the window.
    pub occurrences: u32,
    /// Steps examined, which is `min(window, trajectory length)`.
    pub window: u32,
    /// Human-readable account of what repeated.
    pub evidence: String,
}

/// Configured thresholds.
#[derive(Clone, Copy, Debug)]
pub struct Thresholds {
    pub repeat_threshold: u32,
    pub window: u32,
}

impl From<&coderoute_core::config::LoopConfig> for Thresholds {
    fn from(c: &coderoute_core::config::LoopConfig) -> Self {
        Self {
            repeat_threshold: c.repeat_threshold,
            window: c.window,
        }
    }
}

/// Examine a trajectory for loops.
///
/// Returns the most specific verdict rather than every match: an error cycle *is* a kind of
/// repetition, and reporting both would double-count one situation. Checked most-specific
/// first for that reason.
pub fn detect(trajectory: &Trajectory, t: Thresholds) -> Option<Verdict> {
    if t.repeat_threshold < 2 {
        // A threshold of 1 flags the first action of every session. Refusing is better than
        // obeying a configuration that makes the detector useless.
        return None;
    }
    let steps = trajectory.tail(t.window as usize);
    let window = steps.len() as u32;

    repeated_action(steps, t, window)
        .or_else(|| oscillation(steps, t, window))
        .or_else(|| error_cycle(steps, t, window))
}

/// The same action producing the same result, `threshold` times.
fn repeated_action(steps: &[Step], t: Thresholds, window: u32) -> Option<Verdict> {
    let mut counts: std::collections::HashMap<(&str, PrefixHash, Option<PrefixHash>), u32> =
        std::collections::HashMap::new();

    for s in steps {
        // The result is part of the key. This is the whole distinction: the same action with
        // *different* results is progress, and grouping on the action alone would flag it.
        let entry = counts
            .entry((s.tool.as_str(), s.args, s.result))
            .or_insert(0);
        *entry += 1;
    }

    let (&(tool, _, result), &count) = counts.iter().max_by_key(|(_, c)| **c)?;
    if count < t.repeat_threshold {
        return None;
    }
    // An unanswered call cannot be shown to be unproductive — there is no result to compare.
    // Counting those would flag a burst of parallel tool calls, which is normal behaviour.
    result?;

    Some(Verdict {
        kind: LoopKind::RepeatedAction,
        tool: tool.to_owned(),
        occurrences: count,
        window,
        evidence: format!(
            "`{tool}` called {count} times with identical arguments and an identical result \
             inside the last {window} steps"
        ),
    })
}

/// Two actions alternating A, B, A, B.
///
/// Needs its own detector because an edit-then-revert cycle never repeats one action
/// consecutively, so a run-length or adjacency test misses it entirely.
fn oscillation(steps: &[Step], t: Thresholds, window: u32) -> Option<Verdict> {
    if steps.len() < 4 {
        return None;
    }
    // Cycles of length 2. Longer cycles exist but each additional period needs proportionally
    // more history to distinguish from ordinary varied work, and flagging on thin evidence is
    // the failure mode that matters here.
    let mut best: Option<(u32, &Step)> = None;
    for start in 0..steps.len().saturating_sub(3) {
        let (a, b) = (&steps[start], &steps[start + 1]);
        if a.action() == b.action() {
            // Not an oscillation; that is plain repetition, already covered.
            continue;
        }
        let mut periods = 0u32;
        let mut i = start;
        while i + 1 < steps.len()
            && steps[i].action() == a.action()
            && steps[i + 1].action() == b.action()
            // Results must repeat too. An A-B-A-B where the results change is an agent
            // making progress by alternating between two tools, which is normal.
            && steps[i].result == a.result
            && steps[i + 1].result == b.result
        {
            periods += 1;
            i += 2;
        }
        if periods >= 2 && best.is_none_or(|(p, _)| periods > p) {
            best = Some((periods, a));
        }
    }

    let (periods, a) = best?;
    // Two full periods is four steps. Requiring the configured threshold in *periods* would
    // need 6+ steps at the default of 3, by which point a lot of money is spent.
    if periods * 2 < t.repeat_threshold {
        return None;
    }
    Some(Verdict {
        kind: LoopKind::Oscillation,
        tool: a.tool.clone(),
        occurrences: periods * 2,
        window,
        evidence: format!(
            "two actions alternated for {periods} full periods with unchanging results, \
             starting with `{}`",
            a.tool
        ),
    })
}

/// The same failure recurring while the actions vary — the patch/error cycle.
fn error_cycle(steps: &[Step], t: Thresholds, window: u32) -> Option<Verdict> {
    let mut counts: std::collections::HashMap<PrefixHash, (u32, usize, &str)> =
        std::collections::HashMap::new();

    for s in steps.iter().filter(|s| s.failed) {
        let Some(result) = s.result else { continue };
        let entry = counts.entry(result).or_insert((0, 0, s.tool.as_str()));
        entry.0 += 1;
    }
    // Count how many *distinct* actions produced each failure. One action producing it
    // repeatedly is `RepeatedAction`; several producing the same failure is the cycle.
    for (result, entry) in counts.iter_mut() {
        let distinct: std::collections::HashSet<_> = steps
            .iter()
            .filter(|s| s.result.as_ref() == Some(result))
            .map(|s| s.action())
            .collect();
        entry.1 = distinct.len();
    }

    let (_, &(count, distinct, tool)) = counts
        .iter()
        .filter(|(_, (_, distinct, _))| *distinct >= 2)
        .max_by_key(|(_, (c, _, _))| *c)?;

    if count < t.repeat_threshold {
        return None;
    }
    Some(Verdict {
        kind: LoopKind::ErrorCycle,
        tool: tool.to_owned(),
        occurrences: count,
        window,
        evidence: format!(
            "the same failure recurred {count} times across {distinct} different actions \
             inside the last {window} steps — the agent is varying its approach and getting \
             the same result"
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use coderoute_core::PrefixHash;

    fn thresholds() -> Thresholds {
        // The shipped defaults.
        Thresholds {
            repeat_threshold: 3,
            window: 12,
        }
    }

    fn step(tool: &str, args: &str, result: Option<&str>, failed: bool) -> Step {
        Step {
            tool: tool.to_owned(),
            args: PrefixHash::of(args.as_bytes()),
            result: result.map(|r| PrefixHash::of(r.as_bytes())),
            failed,
        }
    }

    fn trajectory(steps: Vec<Step>) -> Trajectory {
        Trajectory { steps }
    }

    // --- true positives -------------------------------------------------------

    #[test]
    fn the_same_failing_action_three_times_is_a_loop() {
        let t = trajectory(vec![
            step("run_tests", "{}", Some("2 failed"), true),
            step("run_tests", "{}", Some("2 failed"), true),
            step("run_tests", "{}", Some("2 failed"), true),
        ]);
        let v = detect(&t, thresholds()).expect("a loop");
        assert_eq!(v.kind, LoopKind::RepeatedAction);
        assert_eq!(v.occurrences, 3);
        assert!(v.evidence.contains("run_tests"), "{}", v.evidence);
    }

    #[test]
    fn an_edit_revert_cycle_is_detected_as_oscillation() {
        // Never repeats one action consecutively, so a run-length test misses it entirely.
        let t = trajectory(vec![
            step("edit", "{\"add\":1}", Some("ok"), false),
            step("edit", "{\"del\":1}", Some("ok"), false),
            step("edit", "{\"add\":1}", Some("ok"), false),
            step("edit", "{\"del\":1}", Some("ok"), false),
        ]);
        let v = detect(&t, thresholds()).expect("an oscillation");
        assert_eq!(v.kind, LoopKind::Oscillation);
    }

    #[test]
    fn the_same_error_from_different_edits_is_an_error_cycle() {
        // The agent is varying its approach and getting nowhere — a different situation from
        // repeating one action, and worth reporting differently.
        let t = trajectory(vec![
            step("edit", "{\"try\":1}", Some("E0308 mismatched types"), true),
            step("edit", "{\"try\":2}", Some("E0308 mismatched types"), true),
            step("edit", "{\"try\":3}", Some("E0308 mismatched types"), true),
        ]);
        let v = detect(&t, thresholds()).expect("an error cycle");
        assert_eq!(v.kind, LoopKind::ErrorCycle);
        assert!(v.evidence.contains("different actions"), "{}", v.evidence);
    }

    // --- false positives, which matter more -----------------------------------

    #[test]
    fn a_repeated_action_with_changing_results_is_progress() {
        // THE central distinction. An agent running tests repeatedly while the failures
        // change is working, and interrupting it would kill a productive run.
        let t = trajectory(vec![
            step("run_tests", "{}", Some("5 failed"), true),
            step("run_tests", "{}", Some("3 failed"), true),
            step("run_tests", "{}", Some("1 failed"), true),
            step("run_tests", "{}", Some("0 failed"), false),
        ]);
        assert_eq!(
            detect(&t, thresholds()),
            None,
            "the failure count is falling — this is exactly what success looks like"
        );
    }

    #[test]
    fn reading_the_same_file_twice_is_not_a_loop() {
        // Below threshold, and entirely normal behaviour.
        let t = trajectory(vec![
            step("read", "{\"p\":\"a.rs\"}", Some("contents"), false),
            step("read", "{\"p\":\"a.rs\"}", Some("contents"), false),
        ]);
        assert_eq!(detect(&t, thresholds()), None);
    }

    #[test]
    fn a_varied_productive_session_is_not_a_loop() {
        let t = trajectory(vec![
            step("read", "{\"p\":\"a.rs\"}", Some("aaa"), false),
            step("edit", "{\"p\":\"a.rs\"}", Some("ok"), false),
            step("run_tests", "{}", Some("1 failed"), true),
            step("read", "{\"p\":\"b.rs\"}", Some("bbb"), false),
            step("edit", "{\"p\":\"b.rs\"}", Some("ok"), false),
            step("run_tests", "{}", Some("0 failed"), false),
        ]);
        assert_eq!(detect(&t, thresholds()), None);
    }

    #[test]
    fn parallel_unanswered_tool_calls_are_not_a_loop() {
        // A burst of calls issued together, none answered yet. Without a result there is no
        // evidence they were unproductive, and flagging them would fire on normal fan-out.
        let t = trajectory(vec![
            step("read", "{\"p\":\"a\"}", None, false),
            step("read", "{\"p\":\"a\"}", None, false),
            step("read", "{\"p\":\"a\"}", None, false),
            step("read", "{\"p\":\"a\"}", None, false),
        ]);
        assert_eq!(detect(&t, thresholds()), None);
    }

    #[test]
    fn alternating_between_two_tools_productively_is_not_an_oscillation() {
        // read-then-edit-then-read-then-edit is the normal shape of a coding session. Only
        // unchanging results make it a loop.
        let t = trajectory(vec![
            step("read", "{\"p\":\"a\"}", Some("v1"), false),
            step("edit", "{\"p\":\"a\"}", Some("ok1"), false),
            step("read", "{\"p\":\"a\"}", Some("v2"), false),
            step("edit", "{\"p\":\"a\"}", Some("ok2"), false),
        ]);
        assert_eq!(detect(&t, thresholds()), None);
    }

    #[test]
    fn one_action_failing_repeatedly_is_not_reported_as_an_error_cycle() {
        // It is a repeated action. Reporting both would double-count one situation, and the
        // two call for different responses.
        let t = trajectory(vec![
            step("edit", "{\"same\":1}", Some("E0308"), true),
            step("edit", "{\"same\":1}", Some("E0308"), true),
            step("edit", "{\"same\":1}", Some("E0308"), true),
        ]);
        let v = detect(&t, thresholds()).unwrap();
        assert_eq!(v.kind, LoopKind::RepeatedAction);
    }

    // --- configuration --------------------------------------------------------

    #[test]
    fn a_threshold_below_two_is_refused() {
        // It would flag the first action of every session. Refusing beats obeying a setting
        // that makes the detector useless — and worse, one that looks enabled.
        let t = trajectory(vec![step("run", "{}", Some("out"), false)]);
        for bad in [0u32, 1] {
            assert_eq!(
                detect(
                    &t,
                    Thresholds {
                        repeat_threshold: bad,
                        window: 12
                    }
                ),
                None,
                "threshold {bad} must be refused"
            );
        }
    }

    #[test]
    fn the_window_bounds_what_is_examined() {
        // Three repeats long ago and varied work since is not a live loop. A detector that
        // looked at all history would keep firing on a session that already recovered.
        let mut steps = vec![
            step("run", "{}", Some("same"), true),
            step("run", "{}", Some("same"), true),
            step("run", "{}", Some("same"), true),
        ];
        for i in 0..10 {
            steps.push(step(
                "edit",
                &format!("{{\"n\":{i}}}"),
                Some(&format!("ok{i}")),
                false,
            ));
        }
        let t = trajectory(steps);

        assert_eq!(
            detect(
                &t,
                Thresholds {
                    repeat_threshold: 3,
                    window: 5
                }
            ),
            None,
            "the repeats fell out of a 5-step window"
        );
        assert!(
            detect(
                &t,
                Thresholds {
                    repeat_threshold: 3,
                    window: 20
                }
            )
            .is_some(),
            "and are visible in a 20-step one"
        );
    }

    #[test]
    fn thresholds_come_from_the_shipped_config() {
        let c = coderoute_core::config::LoopConfig::default();
        let t: Thresholds = (&c).into();
        assert_eq!(t.repeat_threshold, 3);
        assert_eq!(t.window, 12);
    }

    #[test]
    fn an_empty_trajectory_is_quiet() {
        assert_eq!(detect(&trajectory(vec![]), thresholds()), None);
    }

    #[test]
    fn every_kind_has_a_distinct_label() {
        let all = [
            LoopKind::RepeatedAction,
            LoopKind::ErrorCycle,
            LoopKind::Oscillation,
        ];
        let labels: std::collections::HashSet<_> = all.iter().map(|k| k.as_str()).collect();
        assert_eq!(labels.len(), all.len());
    }
}
