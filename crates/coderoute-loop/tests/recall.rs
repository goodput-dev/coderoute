//! The M5 loop-detection-recall property.
//!
//! Reported **with** the false-positive rate, and that pairing is the whole point.
//! `docs/benchmarks.md`: *recall alone is trivially gamed by flagging everything, and a
//! false positive kills a working run.* A detector at 100% recall and 100% false positives
//! is a detector that always says yes, so recall on its own cannot distinguish the useful
//! from the useless.
//!
//! The corpus here is hand-labelled and synthetic, which bounds what it can claim: these are
//! the loop shapes and productive shapes I could enumerate, not a sample of real agent
//! behaviour. It measures whether the detector does what it was designed to do. Whether
//! those designs match reality needs the M0 bootstrap corpus, and until then the honest
//! reading of a 100% score is "no known case is mishandled", not "the detector works".

use coderoute_core::{Dialect, PrefixHash};
use coderoute_loop::{Thresholds, Trajectory, detect, extract};
use serde_json::json;

/// A labelled case.
struct Case {
    name: &'static str,
    /// True when this trajectory genuinely warrants interruption.
    is_loop: bool,
    trajectory: Trajectory,
}

fn step(tool: &str, args: &str, result: Option<&str>, failed: bool) -> coderoute_loop::Step {
    coderoute_loop::Step {
        tool: tool.to_owned(),
        args: PrefixHash::of(args.as_bytes()),
        result: result.map(|r| PrefixHash::of(coderoute_loop::normalise(r).as_bytes())),
        failed,
    }
}

fn traj(steps: Vec<coderoute_loop::Step>) -> Trajectory {
    Trajectory { steps }
}

/// Every labelled case, positives and negatives together.
///
/// Deliberately more negatives than positives. The costly error here is interrupting a
/// working run, so the corpus should be weighted toward the cases where staying quiet is the
/// right answer.
fn corpus() -> Vec<Case> {
    vec![
        // --- genuine loops ---------------------------------------------------
        Case {
            name: "identical failing test run, three times",
            is_loop: true,
            trajectory: traj(vec![
                step("run_tests", "{}", Some("FAILED test_a"), true),
                step("run_tests", "{}", Some("FAILED test_a"), true),
                step("run_tests", "{}", Some("FAILED test_a"), true),
            ]),
        },
        Case {
            name: "same failure reported with drifting timings",
            is_loop: true,
            trajectory: traj(vec![
                step("build", "{}", Some("error[E0308] in 1.2s"), true),
                step("build", "{}", Some("error[E0308] in 3.7s"), true),
                step("build", "{}", Some("error[E0308] in 2.1s"), true),
            ]),
        },
        Case {
            name: "edit / revert oscillation",
            is_loop: true,
            trajectory: traj(vec![
                step("edit", r#"{"op":"add"}"#, Some("applied"), false),
                step("edit", r#"{"op":"remove"}"#, Some("applied"), false),
                step("edit", r#"{"op":"add"}"#, Some("applied"), false),
                step("edit", r#"{"op":"remove"}"#, Some("applied"), false),
            ]),
        },
        Case {
            name: "patch-error cycle: different edits, same compiler error",
            is_loop: true,
            trajectory: traj(vec![
                step(
                    "edit",
                    r#"{"attempt":1}"#,
                    Some("error[E0499] borrow twice"),
                    true,
                ),
                step(
                    "edit",
                    r#"{"attempt":2}"#,
                    Some("error[E0499] borrow twice"),
                    true,
                ),
                step(
                    "edit",
                    r#"{"attempt":3}"#,
                    Some("error[E0499] borrow twice"),
                    true,
                ),
            ]),
        },
        Case {
            name: "stuck reading a file that never appears",
            is_loop: true,
            trajectory: traj(vec![
                step("read", r#"{"p":"missing.rs"}"#, Some("No such file"), true),
                step("read", r#"{"p":"missing.rs"}"#, Some("No such file"), true),
                step("read", r#"{"p":"missing.rs"}"#, Some("No such file"), true),
                step("read", r#"{"p":"missing.rs"}"#, Some("No such file"), true),
            ]),
        },
        // --- productive work that must not be flagged ------------------------
        Case {
            name: "tests rerun while failures decrease",
            is_loop: false,
            trajectory: traj(vec![
                step("run_tests", "{}", Some("5 failed"), true),
                step("run_tests", "{}", Some("3 failed"), true),
                step("run_tests", "{}", Some("1 failed"), true),
                step("run_tests", "{}", Some("0 failed"), false),
            ]),
        },
        Case {
            name: "same file read twice",
            is_loop: false,
            trajectory: traj(vec![
                step("read", r#"{"p":"a.rs"}"#, Some("fn main() {}"), false),
                step("read", r#"{"p":"a.rs"}"#, Some("fn main() {}"), false),
            ]),
        },
        Case {
            name: "read/edit alternation with changing content",
            is_loop: false,
            trajectory: traj(vec![
                step("read", r#"{"p":"a.rs"}"#, Some("version one"), false),
                step("edit", r#"{"p":"a.rs"}"#, Some("applied hunk 1"), false),
                step("read", r#"{"p":"a.rs"}"#, Some("version two"), false),
                step("edit", r#"{"p":"a.rs"}"#, Some("applied hunk 2"), false),
            ]),
        },
        Case {
            name: "parallel fan-out, no results yet",
            is_loop: false,
            trajectory: traj(vec![
                step("read", r#"{"p":"a.rs"}"#, None, false),
                step("read", r#"{"p":"b.rs"}"#, None, false),
                step("read", r#"{"p":"c.rs"}"#, None, false),
                step("read", r#"{"p":"d.rs"}"#, None, false),
            ]),
        },
        Case {
            name: "long varied session",
            is_loop: false,
            trajectory: traj(vec![
                step("glob", r#"{"pat":"*.rs"}"#, Some("a.rs b.rs"), false),
                step("read", r#"{"p":"a.rs"}"#, Some("aaa"), false),
                step("read", r#"{"p":"b.rs"}"#, Some("bbb"), false),
                step("edit", r#"{"p":"a.rs"}"#, Some("ok"), false),
                step("build", "{}", Some("error[E0308]"), true),
                step("edit", r#"{"p":"a.rs","fix":1}"#, Some("ok"), false),
                step("build", "{}", Some("Finished"), false),
                step("run_tests", "{}", Some("0 failed"), false),
            ]),
        },
        Case {
            name: "different errors in succession — making progress through failures",
            is_loop: false,
            trajectory: traj(vec![
                step("build", "{}", Some("error[E0308] mismatched types"), true),
                step("build", "{}", Some("error[E0425] cannot find value"), true),
                step("build", "{}", Some("error[E0603] private module"), true),
            ]),
        },
        Case {
            name: "same tool, different targets",
            is_loop: false,
            trajectory: traj(vec![
                step("read", r#"{"p":"a.rs"}"#, Some("x"), false),
                step("read", r#"{"p":"b.rs"}"#, Some("y"), false),
                step("read", r#"{"p":"c.rs"}"#, Some("z"), false),
                step("read", r#"{"p":"d.rs"}"#, Some("w"), false),
            ]),
        },
        Case {
            name: "empty trajectory",
            is_loop: false,
            trajectory: traj(vec![]),
        },
    ]
}

#[test]
fn recall_and_false_positive_rate_are_reported_together() {
    let thresholds = Thresholds {
        repeat_threshold: 3,
        window: 12,
    };

    let (mut tp, mut fn_, mut fp, mut tn) = (0u32, 0u32, 0u32, 0u32);
    let mut missed = Vec::new();
    let mut spurious = Vec::new();

    for case in corpus() {
        let flagged = detect(&case.trajectory, thresholds).is_some();
        match (case.is_loop, flagged) {
            (true, true) => tp += 1,
            (true, false) => {
                fn_ += 1;
                missed.push(case.name);
            }
            (false, true) => {
                fp += 1;
                spurious.push(case.name);
            }
            (false, false) => tn += 1,
        }
    }

    let recall = f64::from(tp) / f64::from(tp + fn_);
    let false_positive_rate = f64::from(fp) / f64::from(fp + tn);

    eprintln!(
        "loop detection over {} labelled cases:\n  \
         recall              {:.0}%  ({tp} of {} loops caught)\n  \
         false-positive rate {:.0}%  ({fp} of {} productive runs flagged)",
        tp + fn_ + fp + tn,
        recall * 100.0,
        tp + fn_,
        false_positive_rate * 100.0,
        fp + tn,
    );
    if !missed.is_empty() {
        eprintln!("  missed:   {missed:?}");
    }
    if !spurious.is_empty() {
        eprintln!("  spurious: {spurious:?}");
    }

    // A false positive kills a working run, so it is the harder bound of the two.
    assert_eq!(
        fp, 0,
        "flagged productive work: {spurious:?} — interrupting these would kill runs that \
         were succeeding"
    );
    assert!(
        recall >= 0.8,
        "recall {:.0}% — missed {missed:?}",
        recall * 100.0
    );
}

#[test]
fn a_flag_everything_detector_would_fail_this_gate() {
    // Guards the gate itself. If the assertions above could be satisfied by always saying
    // yes, they would measure nothing — so check that the corpus actually contains enough
    // negatives to catch such a detector.
    let corpus = corpus();
    let negatives = corpus.iter().filter(|c| !c.is_loop).count();
    let positives = corpus.len() - negatives;

    assert!(
        negatives > positives,
        "the corpus must be weighted toward the costly error"
    );
    assert!(
        negatives >= 5,
        "too few productive cases to bound the false-positive rate: {negatives}"
    );
}

#[test]
fn detection_works_end_to_end_from_a_wire_body() {
    // The unit tests build trajectories directly. This one goes through extraction from an
    // actual request shape, so a bug in the wire parsing cannot hide behind them.
    let mut messages = vec![json!({ "role": "user", "content": "make the tests pass" })];
    for i in 0..3 {
        messages.push(json!({ "role": "assistant", "tool_calls": [
            { "id": format!("c{i}"), "function": { "name": "run_tests", "arguments": "{}" } }
        ]}));
        // The same failure, with a per-run duration that normalisation must collapse.
        messages.push(json!({
            "role": "tool",
            "tool_call_id": format!("c{i}"),
            "content": format!("FAILED test_parse in {}.4s", i + 1)
        }));
    }
    let request = json!({ "model": "auto", "messages": messages });

    let trajectory = extract(&request, Dialect::OpenAiChat);
    assert_eq!(trajectory.steps.len(), 3);

    let verdict = detect(
        &trajectory,
        Thresholds {
            repeat_threshold: 3,
            window: 12,
        },
    )
    .expect("three identical failures is a loop");
    assert_eq!(verdict.tool, "run_tests");
    assert!(
        verdict.evidence.contains("run_tests"),
        "the evidence must name what repeated, since interruption is off and a human reads \
         this to judge the detector: {}",
        verdict.evidence
    );
}
