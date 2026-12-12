//! The internal benchmark, embedded.
//!
//! ## Why it is compiled in rather than a data file
//!
//! This corpus is the only thing that says what coderoute's learning has actually been exercised
//! against, and it will keep growing. Living in `bench/*.py` it would be a second definition: the
//! service derives classes one way, a Python list asserts them another, and the two drift silently
//! until a bucket fills with the wrong evidence. Compiled in, the corpus is what the Rust tests
//! assert against *and* what the benchmark runner reads, from one place.
//!
//! `coderoute corpus --json` is how anything outside the workspace consumes it, so adding a setup here
//! adds it everywhere at once.
//!
//! ## What it covers, and why both axes
//!
//! People point coding agents at far more than bug fixing — architecture, review, documentation, test
//! generation, refactoring, migration. Those draw on different abilities, so the corpus is a grid:
//! ecosystem × kind of work. A corpus of only bug fixes would teach the router about one cell of that
//! grid and leave it guessing about the rest, while reporting rates that looked complete.
//!
//! Coverage of the grid is measured, not asserted — see [`coverage`]. Claiming breadth is easy;
//! reporting which cells are empty is what makes the gaps actionable.
//!
//! ## What a verdict means
//!
//! Every setup names a tool, the arguments that tool must carry, and a [`Setup::must_include`] token
//! that has to appear among them. That is stronger than "it called a tool" — it distinguishes finding
//! the problem from emitting a well-formed call about the wrong thing — and weaker than running a test
//! suite, which is the honest limit of a corpus of this size.
//!
//! It is mechanical either way. No prose is graded and no model judges another.

use serde::Serialize;

/// A tool a setup can require the model to call.
///
/// Three rather than one, because the kinds of work genuinely differ in shape: a review does not
/// produce a patch, and forcing it to would measure whether the model would play along rather than
/// whether it can review. Real harnesses give models structured tools for these, so this matches
/// practice rather than bending the task to fit one schema.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Tool {
    /// Replace an exact span in a file. Implementation, debugging, refactoring, tests, docs.
    EditFile,
    /// Report findings against a diff. Review.
    ReportFindings,
    /// Propose a design with components and trade-offs. Architecture.
    ProposeDesign,
    /// Lay out ordered steps against a real codebase. Planning.
    ///
    /// Separate from `ProposeDesign` because the outputs differ in kind: a design is a choice among
    /// alternatives with trade-offs, a plan is a sequence with an order and a starting point. Grading a
    /// plan against a design schema would reward the wrong structure.
    WritePlan,
}

impl Tool {
    pub fn name(self) -> &'static str {
        match self {
            Self::EditFile => "edit_file",
            Self::ReportFindings => "report_findings",
            Self::ProposeDesign => "propose_design",
            Self::WritePlan => "write_plan",
        }
    }

    /// Arguments that must be present for the call to count as well-formed.
    pub fn required(self) -> &'static [&'static str] {
        match self {
            Self::EditFile => &["path", "old", "new"],
            Self::ReportFindings => &["findings"],
            Self::ProposeDesign => &["summary", "components", "tradeoffs"],
            Self::WritePlan => &["steps"],
        }
    }

    /// The JSON Schema sent on the wire, as an OpenAI-dialect tool definition.
    pub fn schema(self) -> serde_json::Value {
        let (description, properties) = match self {
            Self::EditFile => (
                "Replace an exact span of text in a file in the repository.",
                serde_json::json!({
                    "path": {"type": "string", "description": "repository-relative file path"},
                    "old": {"type": "string", "description": "exact existing text to replace"},
                    "new": {"type": "string", "description": "replacement text"},
                }),
            ),
            Self::ReportFindings => (
                "Report review findings against the change under review.",
                serde_json::json!({
                    "findings": {
                        "type": "array",
                        "description": "one entry per problem found",
                        "items": {
                            "type": "object",
                            "properties": {
                                "file": {"type": "string"},
                                "issue": {"type": "string"},
                                "severity": {"type": "string"},
                            },
                            "required": ["file", "issue"],
                        },
                    },
                }),
            ),
            Self::ProposeDesign => (
                "Propose a design, its components and its trade-offs.",
                serde_json::json!({
                    "summary": {"type": "string", "description": "the approach in a sentence"},
                    "components": {
                        "type": "array",
                        "description": "the pieces and what each is responsible for",
                        "items": {"type": "string"},
                    },
                    "tradeoffs": {
                        "type": "string",
                        "description": "what this approach gives up",
                    },
                }),
            ),
            Self::WritePlan => (
                "Lay out the ordered steps to carry out a piece of work.",
                serde_json::json!({
                    "steps": {
                        "type": "array",
                        "description": "the steps in the order they must be done",
                        "items": {
                            "type": "object",
                            "properties": {
                                "action": {"type": "string"},
                                "files": {"type": "string"},
                                "why": {"type": "string"},
                            },
                            "required": ["action"],
                        },
                    },
                }),
            ),
        };
        serde_json::json!({
            "type": "function",
            "function": {
                "name": self.name(),
                "description": description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": self.required(),
                },
            },
        })
    }
}

/// One benchmark entry.
#[derive(Clone, Debug, Serialize)]
pub struct Setup {
    /// Stable identifier. Used as the join key in reports, so renaming one discards its history.
    pub name: &'static str,
    /// The ecosystem `coderoute_fingerprint::stack::detect` is expected to derive.
    pub stack: &'static str,
    /// The kind of work `coderoute_fingerprint::kind` is expected to derive.
    pub kind: &'static str,
    /// The tool the model must call.
    pub tool: Tool,
    /// The request, as a harness would present it.
    pub prompt: &'static str,
    /// Tokens any one of which must appear among the call's arguments, matched case-insensitively.
    ///
    /// Alternatives rather than a single token, because most of these have more than one correct fix:
    /// a std mutex held across an await can be resolved with `tokio::sync::Mutex` *or* by dropping the
    /// guard first, and both are right. Grading on one would measure conformity to a house style
    /// rather than capability.
    ///
    /// Each names the *target* — an API, a keyword, an identifier — not a whole expected answer. A
    /// token that also appears in the prompt is not a loophole: the verdict already requires a
    /// well-formed tool call carrying the required arguments, and no amount of echoing prose produces
    /// one. It only makes the check weaker, not gameable.
    pub must_include: &'static [&'static str],
    /// Tokens whose presence means the model took the bait.
    ///
    /// ## Why a negative check earns its place
    ///
    /// `must_include` alone measured almost nothing on this corpus: held-out regret showed 7 of 8
    /// scoreable classes saturating at an oracle rate of 1.00. Single-file edits with an obvious fix are
    /// something every model in the catalogue can do, so the numbers had no headroom and routing had
    /// nothing to route into.
    ///
    /// What separates models is not whether they can edit a file — it is whether they know the *wrong*
    /// answer is wrong. A Terraform user who reaches for `count` when removing a list element, or a
    /// React user who adds the missing dependency and creates an infinite render loop, has produced a
    /// well-formed edit that makes things worse. Naming the trap turns a task every model passes into
    /// one that discriminates, without needing a test runner.
    ///
    /// Empty for setups that have no characteristic wrong answer. Not every task has a trap, and
    /// inventing one would measure trivia rather than capability.
    pub must_avoid: &'static [&'static str],
}

mod cloud;
mod entries;

/// Every setup, application and infrastructure alike.
///
/// Two modules rather than one because the infrastructure half is the larger and grows fastest — cloud
/// and orchestration work is what people point agents at most — and keeping it separate makes the split
/// visible in the coverage map rather than buried in one long list.
pub static SETUPS: std::sync::LazyLock<Vec<Setup>> = std::sync::LazyLock::new(|| {
    entries::SETUPS
        .iter()
        .chain(cloud::CLOUD_SETUPS)
        .cloned()
        .collect()
});

/// Lexical coverage: which markers in the detection vocabulary the corpus actually exercises.
///
/// A marker no corpus entry ever matches is *unverified vocabulary*. It might be correct and simply
/// untested, or it might be a typo, an obsolete package name, or a phrase nobody writes — and from
/// reading the list you cannot tell which. Only enumerating real matches distinguishes them.
///
/// This is the check that would have caught `springframework` before it shipped: present, plausible,
/// and matched by nothing anyone would actually type.
pub struct Lexical {
    /// Markers matched by at least one setup.
    pub exercised: Vec<(&'static str, &'static str, &'static str)>,
    /// Markers matched by nothing. The actionable half.
    pub dormant: Vec<(&'static str, &'static str, &'static str)>,
}

impl Lexical {
    pub fn fraction(&self) -> f64 {
        let total = self.exercised.len() + self.dormant.len();
        if total == 0 {
            return 0.0;
        }
        self.exercised.len() as f64 / total as f64
    }
}

/// Which harnesses the corpus exercises.
///
/// Reported separately and expected to be *poor*. These prompts are bare request bodies, not
/// harness-shaped traffic — no Claude Code system reminder, no Codex `apply_patch` preamble, no
/// thirty-tool schema block. So the corpus classifies almost entirely as `direct`, and the honest
/// consequence is that nothing here measures the axis that decides whether a tool call parses.
///
/// Saying so is the point. The fix is real harness captures in the corpus, which `coderoute capture`
/// can already harvest; until then a report of learned rates would otherwise imply a breadth the corpus
/// does not have.
pub struct HarnessCoverage {
    /// `(harness, entries)` for every harness the corpus produces.
    pub occupied: Vec<(&'static str, usize)>,
    /// Harnesses no setup produces.
    pub missing: Vec<&'static str>,
}

/// Measure which harnesses the corpus exercises.
pub fn harness_coverage() -> HarnessCoverage {
    let mut counts: std::collections::BTreeMap<&'static str, usize> =
        std::collections::BTreeMap::new();
    for setup in SETUPS.iter() {
        let body = request_body(setup, "auto").to_string();
        // Every corpus body is an OpenAI chat request, which is what the runner actually sends.
        let harness = coderoute_fingerprint::harness::detect(
            body.as_bytes(),
            coderoute_core::Dialect::OpenAiChat,
        );
        *counts.entry(harness).or_insert(0) += 1;
    }
    HarnessCoverage {
        occupied: counts.iter().map(|(h, n)| (*h, *n)).collect(),
        missing: coderoute_fingerprint::harness::all_labels()
            .into_iter()
            .filter(|h| !counts.contains_key(h))
            .collect(),
    }
}

/// Which thinking modes the corpus exercises.
///
/// A third gap, reported for the same reason as the harness one. The thinking mode is a protocol field,
/// and these bodies declare none — so every setup reads as `nothink`, and nothing here measures how a
/// model's success changes when it is asked to reason.
///
/// That gap is cheaper to close than the harness one: the same setups re-sent with a reasoning field
/// would populate it. Worth doing deliberately rather than by accident, because reasoning tokens bill as
/// output and a corpus that quietly enabled high effort everywhere would cost several times more per
/// run than the numbers suggested.
pub struct ThinkingCoverage {
    pub occupied: Vec<(&'static str, usize)>,
    pub missing: Vec<&'static str>,
}

/// Measure which thinking modes the corpus exercises.
pub fn thinking_coverage() -> ThinkingCoverage {
    let mut counts: std::collections::BTreeMap<&'static str, usize> =
        std::collections::BTreeMap::new();
    for setup in SETUPS.iter() {
        let body = request_body(setup, "auto");
        let prose = body.to_string();
        let mode = coderoute_fingerprint::thinking::detect(&body, prose.as_bytes());
        *counts.entry(mode).or_insert(0) += 1;
    }
    ThinkingCoverage {
        occupied: counts.iter().map(|(m, n)| (*m, *n)).collect(),
        missing: coderoute_fingerprint::thinking::all_modes()
            .iter()
            .copied()
            .filter(|m| !counts.contains_key(m))
            .collect(),
    }
}

/// Semantic coverage: which cells of the ecosystem × kind grid the corpus reaches.
///
/// The grid is the space routing has to make decisions over. An empty cell is not a neutral gap — it
/// is a cell where every model's rate falls back to a coarser level or to the capability floor, and
/// nothing in a report of learned rates would say so.
pub struct Semantic {
    /// `(stack, kind, entries)` for every cell with at least one entry.
    pub occupied: Vec<(&'static str, &'static str, usize)>,
    /// Ecosystems with no entry at all.
    pub missing_stacks: Vec<&'static str>,
    /// Kinds of work with no entry at all.
    pub missing_kinds: Vec<&'static str>,
    /// Total cells in the grid, occupied or not.
    pub grid_cells: usize,
}

impl Semantic {
    pub fn fraction(&self) -> f64 {
        if self.grid_cells == 0 {
            return 0.0;
        }
        self.occupied.len() as f64 / self.grid_cells as f64
    }
}

/// The request body a setup produces, in the OpenAI chat dialect.
///
/// Built here rather than in the runner so classification and execution see byte-identical bodies. A
/// runner that assembled its own would be checking one thing and measuring another.
pub fn request_body(setup: &Setup, model: &str) -> serde_json::Value {
    serde_json::json!({
        "model": model,
        "max_tokens": 900,
        "stream": false,
        "tools": [setup.tool.schema()],
        "messages": [{"role": "user", "content": setup.prompt}],
    })
}

/// Measure lexical coverage of the detection vocabulary by this corpus.
pub fn lexical_coverage() -> Lexical {
    let mut hit: std::collections::HashSet<(&str, &str, &str)> = std::collections::HashSet::new();
    for setup in SETUPS.iter() {
        let body = request_body(setup, "auto").to_string();
        hit.extend(coderoute_fingerprint::stack::matched_markers(
            body.as_bytes(),
        ));
    }
    let (exercised, dormant) = coderoute_fingerprint::stack::all_markers()
        .into_iter()
        .partition(|m| hit.contains(m));
    Lexical { exercised, dormant }
}

/// Measure semantic coverage of the ecosystem × kind grid by this corpus.
pub fn semantic_coverage() -> Semantic {
    let mut cells: std::collections::BTreeMap<(&str, &str), usize> =
        std::collections::BTreeMap::new();
    for setup in SETUPS.iter() {
        *cells.entry((setup.stack, setup.kind)).or_insert(0) += 1;
    }
    let stacks: Vec<&str> = coderoute_fingerprint::stack::STACKS
        .iter()
        .map(|(l, _)| *l)
        .collect();
    let kinds: Vec<&str> = coderoute_fingerprint::kind::KINDS
        .iter()
        .map(|(l, _)| *l)
        .collect();

    Semantic {
        occupied: cells.iter().map(|((s, k), n)| (*s, *k, *n)).collect(),
        missing_stacks: stacks
            .iter()
            .copied()
            .filter(|s| !cells.keys().any(|(cs, _)| cs == s))
            .collect(),
        missing_kinds: kinds
            .iter()
            .copied()
            .filter(|k| !cells.keys().any(|(_, ck)| ck == k))
            .collect(),
        grid_cells: stacks.len() * kinds.len(),
    }
}

/// The whole coverage map.
pub fn coverage() -> (Lexical, Semantic, HarnessCoverage, ThinkingCoverage) {
    (
        lexical_coverage(),
        semantic_coverage(),
        harness_coverage(),
        thinking_coverage(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_setup_classifies_as_declared() {
        // The authoritative gate, and the reason the corpus is compiled in. A setup whose ecosystem or
        // kind is misderived contributes its evidence to the wrong bucket, and every rate learned from
        // it confidently describes a different question — with nothing in any report to reveal it.
        let mut wrong = Vec::new();
        for setup in SETUPS.iter() {
            let body = request_body(setup, "auto").to_string();
            let (stack, kind) =
                coderoute_fingerprint::stack::detect_stack_and_kind(body.as_bytes());
            if stack != setup.stack || kind != setup.kind {
                wrong.push(format!(
                    "{}: declared {}/{}, derived {}/{}",
                    setup.name, setup.stack, setup.kind, stack, kind
                ));
            }
        }
        assert!(wrong.is_empty(), "misclassified:\n  {}", wrong.join("\n  "));
    }

    #[test]
    fn names_are_unique() {
        // Names are the join key in reports and in accumulated results. A duplicate would silently
        // merge two setups' histories.
        let mut seen = std::collections::HashSet::new();
        for setup in SETUPS.iter() {
            assert!(
                seen.insert(setup.name),
                "duplicate setup name: {}",
                setup.name
            );
        }
    }

    #[test]
    fn declared_labels_are_in_the_vocabularies() {
        // A typo in a declared stack or kind would make `every_setup_classifies_as_declared` fail for
        // a reason that looks like a detector bug rather than a corpus one.
        let stacks: Vec<&str> = coderoute_fingerprint::stack::STACKS
            .iter()
            .map(|(l, _)| *l)
            .chain(std::iter::once(coderoute_fingerprint::stack::OTHER))
            .collect();
        let kinds: Vec<&str> = coderoute_fingerprint::kind::KINDS
            .iter()
            .map(|(l, _)| *l)
            .chain(std::iter::once(coderoute_fingerprint::kind::OTHER))
            .collect();
        for setup in SETUPS.iter() {
            assert!(
                stacks.contains(&setup.stack),
                "{} declares unknown stack {}",
                setup.name,
                setup.stack
            );
            assert!(
                kinds.contains(&setup.kind),
                "{} declares unknown kind {}",
                setup.name,
                setup.kind
            );
        }
    }

    #[test]
    fn every_kind_of_work_is_represented() {
        // The corpus began as bug fixes only. That taught the router about one cell of the grid while
        // reporting numbers that looked complete, which is the failure this asserts against.
        let semantic = semantic_coverage();
        assert!(
            semantic.missing_kinds.is_empty(),
            "no setup exercises: {:?}",
            semantic.missing_kinds
        );
    }

    #[test]
    fn every_setup_has_a_usable_correctness_check() {
        // Matching is case-insensitive against a lowercased argument blob, so an uppercase token would
        // never match and the setup would score zero for every model — reading as universal
        // incapability rather than as a corpus bug.
        for setup in SETUPS.iter() {
            assert!(
                !setup.must_include.is_empty(),
                "{} has no correctness check, so any well-formed call would pass",
                setup.name
            );
            for token in setup.must_include.iter().chain(setup.must_avoid) {
                assert_eq!(
                    *token,
                    token.to_lowercase(),
                    "{}: must_include token {token:?} is not lowercase and can never match",
                    setup.name
                );
                assert!(
                    !token.is_empty(),
                    "{}: empty token matches everything",
                    setup.name
                );
            }
        }
    }

    #[test]
    fn no_trap_is_a_substring_of_its_own_correct_answer() {
        // A structural check on the traps, because getting one wrong is invisible: the setup simply
        // scores zero for every model and reads as universal incapability.
        //
        // This is not hypothetical. `postgres-unusable-index` required `lower(email)` and forbade
        // `(email)`, which is a substring of it — so the correct answer tripped its own trap and the
        // task was unpassable by construction.
        for setup in SETUPS.iter() {
            for trap in setup.must_avoid {
                for want in setup.must_include {
                    assert!(
                        !want.contains(trap),
                        "{}: trap {trap:?} is inside required token {want:?}, so the correct answer \
                         can never pass",
                        setup.name
                    );
                }
            }
        }
    }

    #[test]
    fn the_harness_axis_is_a_known_blind_spot() {
        // Asserted as a *known gap* rather than left to be discovered. These prompts are bare bodies,
        // so they exercise one harness label out of eight, and nothing here measures the axis that
        // decides whether a tool call parses at all.
        //
        // The test exists so the gap cannot close silently either: when real harness captures are added
        // it will fail, and whoever adds them updates this to say what is now covered.
        let harnesses = harness_coverage();
        assert_eq!(
            harnesses.occupied,
            vec![("direct", SETUPS.len())],
            "the corpus sends bare bodies, so every setup should read as `direct`"
        );
        assert!(
            harnesses.missing.len() >= 7,
            "expected the harness axis to be largely unexercised, got {:?}",
            harnesses.missing
        );
    }

    #[test]
    fn the_thinking_axis_is_a_known_blind_spot() {
        // Stated as a known gap, like the harness one, so it cannot close silently either. These bodies
        // declare no reasoning field, so nothing here measures how success changes when a model is asked
        // to think — and the class would report `nothink` for the entire corpus.
        let thinking = thinking_coverage();
        assert_eq!(
            thinking.occupied,
            vec![("nothink", SETUPS.len())],
            "the corpus declares no thinking mode, so every setup should read as nothink"
        );
        assert_eq!(thinking.missing.len(), 4, "four of five modes unexercised");
    }

    #[test]
    fn coverage_is_reported_rather_than_assumed() {
        let (lexical, semantic, _, _) = coverage();
        // Deliberately not a threshold on lexical coverage. A vocabulary is meant to be wider than any
        // corpus — it has to match traffic nobody wrote a setup for. What matters is that the dormant
        // set is *enumerable*, so it can be reviewed rather than guessed at.
        assert_eq!(
            lexical.exercised.len() + lexical.dormant.len(),
            coderoute_fingerprint::stack::all_markers().len()
        );
        assert!(!lexical.exercised.is_empty(), "no marker fires at all");
        assert!(!semantic.occupied.is_empty());
    }
}
