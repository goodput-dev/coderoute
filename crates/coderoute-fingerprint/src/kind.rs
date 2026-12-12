//! What *kind* of work a request is, independent of what stack it is in.
//!
//! ## Why this is a separate axis from the stack
//!
//! [`crate::stack`] answers "which ecosystem". It does not answer "doing what". People point coding
//! agents at a wide range of work — designing a system, reviewing a diff, writing documentation,
//! hunting a bug, generating tests, planning a migration — and those draw on genuinely different
//! abilities. A model that writes clean code can be poor at critiquing someone else's; a model that
//! debugs well can produce documentation that is confidently wrong.
//!
//! The two axes are close to independent, which is exactly why both are needed. Knowing a request is
//! `rust` tells you nothing about whether it is a review or a rewrite, and one success rate spanning
//! both describes neither.
//!
//! ## Why `implement` is checked last
//!
//! Implementation vocabulary — "add", "create", "support" — appears in nearly every request,
//! including reviews and migrations, because most work eventually writes something. Checked first it
//! would absorb everything. Checked last it means what it should: the request asked for new
//! behaviour and did not look like any of the more specific kinds.
//!
//! `debug` sits just above it for the same reason in weaker form: describing a symptom is common to
//! many requests, so more distinctive kinds get first refusal.
//!
//! ## The same content-free discipline as the stack
//!
//! Output is one of [`KINDS`]' labels or [`OTHER`], always `&'static str`, never a substring of the
//! request. Detection reuses the bounded window and the shared automaton so adding this axis costs one
//! pass rather than two.

/// The vocabulary, in tie-break priority order: most distinctive first.
///
/// Markers are phrases a person actually writes when asking for that kind of work, not formal
/// keywords. That is a deliberate choice and it is where the first version of the stack vocabulary
/// went wrong — naming canonical import paths that appear in code but never in the sentence
/// describing the task.
pub const KINDS: &[(&str, &[&str])] = &[
    (
        "test",
        &[
            "write a test",
            "write tests",
            "unit test",
            "integration test",
            "test case",
            "test coverage",
            "pytest",
            "jest",
            "rspec",
            "junit",
            "assert",
            "mock",
            "fixture",
            "test suite",
            "regression test",
        ],
    ),
    (
        "review",
        &[
            "review",
            "code review",
            "critique",
            "feedback on",
            "is this correct",
            "any issues",
            "what is wrong with",
            "pull request",
            "this diff",
            "before i merge",
            "sanity check",
            "look over",
        ],
    ),
    (
        "document",
        &[
            "document",
            "documentation",
            "docstring",
            "readme",
            "changelog",
            // Bare stem, not a phrase: "explain what" matched neither "explaining what it does" nor
            // "explains how", which is most of the ways anyone writes it.
            "explain",
            "write up",
            "comment on each",
            "api docs",
            "walk me through",
            "summarise",
            "summarize",
        ],
    ),
    (
        // Planning, which is not architecture. Architecture chooses between designs; planning
        // decomposes an already-chosen piece of work into ordered steps against a real codebase, and
        // usually under an explicit instruction to change nothing yet. Claude Code exposes it as a mode
        // of its own, which is a fair signal that users treat it as a distinct request.
        //
        // Checked before `architect` because its markers are the more specific of the two — "do not
        // make any changes" admits one reading, while "which approach" admits several.
        //
        // Note the absence of a bare "plan" marker. `terraform plan` is one of the most common phrases
        // in infrastructure work, and this corpus's own IaC bug report opens "Every plan wants to
        // destroy and recreate the bucket" — which is a bug report, not a planning request.
        "plan",
        &[
            "plan mode",
            "a plan",
            "the plan",
            "plan for",
            "planning",
            "break this down",
            "break it down",
            "into steps",
            "step by step plan",
            "do not make any changes",
            "do not change anything",
            "before writing any code",
            "what order",
            "sequence the work",
            "milestones",
        ],
    ),
    (
        "architect",
        &[
            "architecture",
            "design a",
            "design the",
            "trade-off",
            "tradeoff",
            "should we use",
            "which approach",
            "propose",
            "high level",
            "scale to",
            "options are",
            "recommend an",
            "pros and cons",
        ],
    ),
    (
        "migrate",
        &[
            "migrate",
            "migration to",
            "upgrade",
            "port to",
            "bump",
            "deprecated",
            "breaking change",
            "end of life",
            "move off",
            "replace the library",
            "version 2",
        ],
    ),
    (
        "refactor",
        &[
            "refactor",
            "clean up",
            "extract",
            "rename",
            "simplify",
            "deduplicate",
            "split up",
            "restructure",
            "tidy",
            "without changing behaviour",
            "without changing behavior",
        ],
    ),
    (
        "debug",
        &[
            // Explicit
            "traceback",
            "stack trace",
            "reproduce",
            "why does",
            "the bug",
            "regression",
            "fix it",
            "fix the",
            // How people actually describe a symptom. The first version of this list had only the
            // explicit terms above, and nine of the corpus's own bug reports scored a single marker
            // and fell through to `any` — "every plan wants to destroy and recreate the bucket" reads
            // as unmistakably a bug report to a person and matched nothing but "fix it".
            "instead of",
            "instead",
            "fails",
            "failing",
            "crashes",
            "panics",
            "exception",
            "silently",
            "hangs",
            "leaks",
            "vanish",
            "discarded",
            "ignored",
            "never ",
            "no longer",
            "does not",
            "doesn't",
            "wants to",
            "returns 200",
            "returns 500",
            "broken",
            "wrong",
            "unexpected",
            "but it",
            "stops",
            "flickers",
            "duplicate",
            "misses",
            "short by",
            "disappears",
            "not atomic",
            "too long",
            "refused",
            // How infrastructure failures in particular get described. The list above was written from
            // application bugs and missed most of these: fourteen cloud and Kubernetes setups reported
            // a plainly-worded symptom and matched nothing.
            "throttled",
            "times out",
            "timed out",
            "time out",
            "502",
            "503",
            "504",
            "403",
            "404",
            "twice",
            "by hand",
            "cut off",
            "keeps serving",
            "never scales",
            "are blocked",
            "hangs forever",
            "shows none",
            "bills for",
            "tripled",
        ],
    ),
    (
        "implement",
        &[
            "implement",
            "add support",
            "add a",
            "create a",
            "build a",
            "write a function",
            "new endpoint",
            "new feature",
            "make it possible",
            "should also",
        ],
    ),
];

/// A request whose kind is unrecognised. A real bucket that learns like any other.
pub const OTHER: &str = "any";

/// How many markers a kind needs before it is claimed. See [`crate::stack::MIN_MARKERS`] — one
/// marker is coincidence, especially here where the vocabulary is ordinary English.
pub const MIN_MARKERS: usize = 2;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stack::detect_stack_and_kind;

    fn kind(text: &str) -> &'static str {
        detect_stack_and_kind(text.as_bytes()).1
    }

    #[test]
    fn the_common_kinds_of_agent_work_are_recognised() {
        // One case per kind, phrased the way someone would actually ask. People point coding agents
        // at all of these, and a corpus of only bug fixes would learn about only one of them.
        let cases: &[(&str, &str)] = &[
            (
                "architect",
                "We need to design the ingest pipeline to scale to 50k events a second. \
                 What are the trade-offs between Kafka and SQS here, and which approach do you \
                 recommend?",
            ),
            (
                "review",
                "Please review this diff before I merge it. Any issues with the locking, and \
                 is this correct for the retry path?",
            ),
            (
                "document",
                "Write the README section for the auth module and add a docstring to each public \
                 function explaining what it does.",
            ),
            (
                "test",
                "Write tests for the discount calculator. Use pytest, include a fixture for the \
                 cart, and assert the boundary cases.",
            ),
            (
                "debug",
                "The worker hangs after ten minutes and the traceback shows it never becomes \
                 ready. Reproduce it and fix the bug.",
            ),
            (
                "refactor",
                "Refactor OrderService: extract the pricing logic and simplify the nested \
                 conditionals without changing behaviour.",
            ),
            (
                "migrate",
                "Upgrade us off the deprecated v1 client. It is end of life and the breaking \
                 change list mentions the auth header.",
            ),
            (
                "implement",
                "Add support for partial refunds. Create a new endpoint and make it possible to \
                 refund a single line item.",
            ),
        ];
        for (want, text) in cases {
            assert_eq!(kind(text), *want, "misidentified kind of: {text:?}");
        }
    }

    #[test]
    fn implement_does_not_absorb_the_others() {
        // The ordering property. "Add", "create" and "support" appear in most requests because most
        // work eventually writes something; checked first, `implement` would swallow every kind and
        // the axis would carry no information at all.
        assert_eq!(
            kind(
                "Review this pull request. It adds a new endpoint and creates a migration; \
                 any issues before I merge?"
            ),
            "review"
        );
        assert_eq!(
            kind(
                "Write tests for the new feature we added. Use jest, add a mock for the client \
                 and assert the error path."
            ),
            "test"
        );
    }

    #[test]
    fn a_single_marker_is_not_enough() {
        // The kind vocabulary is ordinary English, so a lone hit is much weaker evidence here than
        // in the stack vocabulary. "Wrong" and "extract" occur constantly in unrelated prose.
        assert_eq!(kind("What is wrong with this picture?"), OTHER);
        assert_eq!(kind("Tell me a story about a lighthouse."), OTHER);
    }

    #[test]
    fn the_output_is_always_from_the_closed_vocabulary() {
        let vocabulary: Vec<&str> = KINDS
            .iter()
            .map(|(l, _)| *l)
            .chain(std::iter::once(OTHER))
            .collect();
        for text in [
            "internal-billing-svc.acme.corp is broken and fails",
            "sk-live-4f9a2b8c1d leaked, rotate it and document the incident",
            "review /home/alice/private/notes.md before I merge",
        ] {
            assert!(vocabulary.contains(&kind(text)), "{} escaped", kind(text));
        }
    }
}
