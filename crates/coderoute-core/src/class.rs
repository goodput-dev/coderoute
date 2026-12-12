//! The rollup hierarchy over learning classes.
//!
//! ## Why this lives in core
//!
//! A class is *derived* in `coderoute-fingerprint`, which needs a `Fingerprint` to do it. But the
//! rollups are pure string structure over an already-derived class, and three separate places need
//! them: the router when it backs off, the store when it aggregates, and the CLI when it explains.
//! `coderoute-core` is the one crate all three can see.
//!
//! Keeping it to a single definition is the point. Two implementations of a backoff order would
//! eventually disagree, and the symptom is the worst kind: a success rate that is perfectly real and
//! answers a different question than the caller thinks. Nothing downstream could detect it.
//!
//! ## The hierarchy
//!
//! A class is `harness/stack/kind/size/tools/turn[/img]`. Three axes, because they predict different
//! failures: the harness decides whether a tool call parses at all, the ecosystem decides what domain
//! knowledge is needed, and the kind decides what sort of thinking. A model can be reliable on one and
//! poor on another, and a single pooled rate describes none of them.
//!
//! Five levels sit above any class — see [`backoff_chain`] for the table. Each is strictly coarser than
//! the last, so walking the chain is monotone: evidence only ever gets broader, never sideways.

/// Marks a key as a rollup. Chosen because neither vocabulary contains it, so a rollup can never
/// collide with a specific class — which would let a lookup silently read one as the other.
const ROLLUP: &str = "*";

/// Which class scheme the current code produces.
///
/// ## Why a version rather than just a warning in a doc comment
///
/// Changing the axes silently invalidates every posterior learned under the old scheme. The counts
/// remain perfectly valid *as counts* — they are simply answers to a different question, and nothing
/// about a rate of 0.83 reveals which question it answered. Mixing schemes is therefore worse than
/// having no data: it is confident, plausible, and wrong.
///
/// Stamping each row means a scheme change makes prior evidence *invisible* rather than misleading.
/// The cost is starting over on the new axes, which is the honest price of changing them.
///
/// History, so a future bump can tell what it is superseding:
///
/// | scheme | class shape |
/// |---|---|
/// | 1 | `size/tools/turn` — no ecosystem, no kind |
/// | 2 | `stack/size/tools/turn` |
/// | 3 | `stack/kind/size/tools/turn` |
/// | 4 | `harness/stack/kind/size/tools/turn` |
/// | 5 | `harness/stack/kind/size/tools/turn/think` |
pub const CLASS_SCHEME: u32 = 5;

/// How many leading axis segments a class of the current scheme carries.
///
/// Declared next to [`CLASS_SCHEME`] and **must be changed with it**, because a version number that
/// does not match the shape it labels is worse than no version at all — it is a guard that lies.
///
/// This is not hypothetical. Scheme 4 was published in a build whose classes were still scheme-3
/// shaped, because the constant and the shape were changed in separate steps. Those rows claim to be
/// comparable with scheme-4 evidence and are not, which is precisely the silent mixing the stamp exists
/// to prevent. `coderoute_fingerprint::context_class` now asserts the two agree.
pub const CLASS_AXES: usize = 3;

/// Whether a class has the shape the current scheme declares.
///
/// Cheap enough to assert on a derived class in tests, and the only thing standing between
/// [`CLASS_SCHEME`] and being decorative.
pub fn matches_current_scheme(class: &str) -> bool {
    // axes + the shape, with an optional `/img` suffix.
    let segments = class.split('/').count();
    segments == CLASS_AXES + SHAPE_SEGMENTS || segments == CLASS_AXES + SHAPE_SEGMENTS + 1
}

/// How many shape segments follow the axes: size, tool count, turn, thinking mode.
///
/// Separate from [`CLASS_AXES`] because the two behave differently under backoff. Shape segments are all
/// dropped at the first rollup level, so adding one leaves the hierarchy untouched and only makes the
/// exact bucket finer. Adding an *axis* adds a rollup level and widens the grid.
pub const SHAPE_SEGMENTS: usize = 4;

/// The five rollup levels, finest first.
///
/// Every level keeps its axes in their original positions and writes `*` for the ones it drops, so a
/// key is unambiguous by position. That matters more than brevity: `*/rust/*` and `*/review/*` would be
/// indistinguishable in shape, and nothing prevents a future stack label from colliding with a kind
/// label. Positional keys make that impossible rather than merely unlikely.
///
/// | order | key | drops |
/// |---|---|---|
/// | 1 | `claude-code/rust/debug/*` | shape |
/// | 2 | `*/*/debug/*` | everything but the kind |
/// | 3 | `claude-code/rust/*/*` | shape, kind |
/// | 4 | `claude-code/*/*/*` | shape, kind, ecosystem |
/// | 5 | `*/rust/*/*` | everything but the ecosystem |
/// | 6 | `*/*/*/*` | everything — what this model has shown on any work at all |
///
/// The order was previously by axis count, with the note that it was **a judgement call rather than a
/// measured fact**, and that measurement should reorder it. Measurement did.
///
/// The kind rollup moved from fifth to second. Dropping the kind while keeping harness and ecosystem
/// retains more axes but answers a different question: `claude-code/rust/*/*` is dominated by whichever
/// kind of work is most common in that ecosystem, so consulting it for an architecture request returns a
/// confident number about debugging. On a planted structure where one model was strong at architecture
/// and another at debugging, every architecture request fell through to the ecosystem rollup and routed
/// to the debugger, while the kind rollup three levels below held the right answer and was never read.
///
/// The chain is therefore no longer monotone in axis count, and that is the point: it is ordered by how
/// informative a level is for choosing a model, and the kind of work is what a model is chosen for.
fn axes(class: &str) -> Option<(&str, &str, &str)> {
    let mut parts = class.split('/');
    Some((parts.next()?, parts.next()?, parts.next()?))
}

/// Level 1: every shape within one harness, ecosystem and kind.
pub fn triple_rollup(class: &str) -> Option<String> {
    let (h, s, k) = axes(class)?;
    (h != ROLLUP && k != ROLLUP).then(|| format!("{h}/{s}/{k}/{ROLLUP}"))
}

/// Level 2: every shape and kind within one harness and ecosystem.
pub fn pair_rollup(class: &str) -> Option<String> {
    let (h, s, _) = axes(class)?;
    (h != ROLLUP && s != ROLLUP).then(|| format!("{h}/{s}/{ROLLUP}/{ROLLUP}"))
}

/// Level 3: everything within one harness.
///
/// The broadest harness-scoped view: how well this model works with this tool, across every ecosystem
/// and kind. Informative precisely because tool-call reliability is harness-shaped.
pub fn harness_rollup(class: &str) -> Option<String> {
    let (h, _, _) = axes(class)?;
    (h != ROLLUP).then(|| format!("{h}/{ROLLUP}/{ROLLUP}/{ROLLUP}"))
}

/// Level 4: one ecosystem, any harness and kind.
pub fn stack_rollup(class: &str) -> Option<String> {
    let (_, s, _) = axes(class)?;
    (s != ROLLUP).then(|| format!("{ROLLUP}/{s}/{ROLLUP}/{ROLLUP}"))
}

/// Level 5: one kind of work, any harness and ecosystem.
///
/// Coarse, but the ability to review a diff or write a useful test does carry across ecosystems.
pub fn kind_rollup(class: &str) -> Option<String> {
    let (_, _, k) = axes(class)?;
    (k != ROLLUP).then(|| format!("{ROLLUP}/{ROLLUP}/{k}/{ROLLUP}"))
}

/// Level 6: everything this model has ever done, on any work at all.
///
/// The last level before the capability floor, and the one that keeps a *pessimistic* unproven default
/// from freezing the catalogue. `UNPROVEN_SUCCESS` is now 0.2, which is right for a model nobody has ever
/// tried — but wrong for one that is excellent across ten classes and simply has not been asked to do an
/// eleventh. Without this level those two cases were indistinguishable.
///
/// Measured, the difference is large: `gemma4:31b` sits at 0.94 pooled and 0.47 on `rust`, so a class it
/// has never served should start from what it has actually shown, not from what a stranger would score.
pub fn global_rollup(class: &str) -> Option<String> {
    // Every axis dropped. Only meaningful for a class that had axes to drop.
    axes(class).map(|_| format!("{ROLLUP}/{ROLLUP}/{ROLLUP}/{ROLLUP}"))
}

/// Whether a key is a rollup rather than a specific class.
pub fn is_rollup(class: &str) -> bool {
    class.ends_with("/*")
}

/// The backoff chain for a class: every level above it, finest first.
///
/// Empty for a key that is already a rollup, and for one with too little structure to generalise — a
/// legacy `unclassified` row has no axes, and rolling it up would pool every structureless row under
/// one meaningless key and report the average as though it meant something.
pub fn backoff_chain(class: &str) -> Vec<String> {
    if is_rollup(class) {
        return Vec::new();
    }
    let mut chain = Vec::with_capacity(5);
    // The kind rollup comes second, immediately after the exact triple, and ahead of every level that
    // drops the kind while keeping harness or ecosystem.
    //
    // It used to sit fifth, which reads naturally as "most specific first" — `harness/stack/*` retains
    // two axes and `*/*/kind/*` retains one, so the more specific key looked like the better answer.
    // That is the wrong notion of specific. Dropping the kind does not generalise the question, it
    // *changes* it: `direct/web/*/*` asks how a model does on web work in general, and since debug is 38
    // of the corpus's 68 setups, the answer is mostly a statement about debugging. Consulting it for an
    // `architect` request returns a confident number about the wrong thing.
    //
    // Measured on a planted structure where alpha is strong at architecture and beta at debugging: an
    // architect request on an ecosystem with no architect evidence fell through to `direct/web/*/*`,
    // read beta as the stronger model, and routed there — while `*/*/architect/*`, three levels further
    // down, held 0.88 for alpha against 0.22 for beta and was never reached. Every one of alpha's kinds
    // was misrouted this way, and only the kinds beta owned looked correct.
    //
    // A router whose premise is that the *kind of work* selects the model has to prefer evidence about
    // the kind of work over evidence about everything else in the neighbourhood.
    for level in [
        triple_rollup(class),
        kind_rollup(class),
        pair_rollup(class),
        harness_rollup(class),
        stack_rollup(class),
        global_rollup(class),
    ]
    .into_iter()
    .flatten()
    {
        // Deduplicated because a degenerate class can produce the same key at two levels, and looking
        // up a key that just missed is pure waste.
        if level != class && !chain.contains(&level) {
            chain.push(level);
        }
    }
    chain
}

#[cfg(test)]
mod tests {
    use super::*;

    const CLASS: &str = "claude-code/rust/debug/sm/fewtools/first";

    #[test]
    fn the_chain_is_monotonically_coarser() {
        // Not monotonic in *axis count* any more, and deliberately so. The kind rollup retains one axis
        // while `claude-code/rust/*/*` retains two, but dropping the kind changes the question rather
        // than widening it — see `backoff_chain` for the misrouting that ordering produced.
        assert_eq!(
            backoff_chain(CLASS),
            vec![
                "claude-code/rust/debug/*",
                "*/*/debug/*",
                "claude-code/rust/*/*",
                "claude-code/*/*/*",
                "*/rust/*/*",
                // Everything this model has shown, on any work at all.
                "*/*/*/*",
            ]
        );
    }

    #[test]
    fn images_do_not_disturb_the_chain() {
        // `/img` is a suffix on the shape, not an axis, so it must not shift the rollups.
        assert_eq!(
            backoff_chain("codex/web/review/lg/manytools/cont/img"),
            vec![
                "codex/web/review/*",
                "*/*/review/*",
                "codex/web/*/*",
                "codex/*/*/*",
                "*/web/*/*",
                "*/*/*/*",
            ]
        );
    }

    #[test]
    fn a_rollup_has_no_chain_of_its_own() {
        // Otherwise a level would derive itself — a redundant lookup of the key that just missed, and
        // an invitation to an infinite regress in any future refactor.
        for rollup in backoff_chain(CLASS) {
            assert!(
                backoff_chain(&rollup).is_empty(),
                "{rollup} produced a chain"
            );
            assert!(is_rollup(&rollup));
        }
    }

    #[test]
    fn a_structureless_class_rolls_up_to_nothing() {
        // A legacy 'unclassified' row has no axes. Rolling it up would pool every such row under one
        // meaningless key and report the average as though it meant something.
        assert!(backoff_chain("unclassified").is_empty());
        for level in [
            triple_rollup("unclassified"),
            pair_rollup("unclassified"),
            harness_rollup("unclassified"),
            stack_rollup("unclassified"),
            kind_rollup("unclassified"),
        ] {
            assert_eq!(level, None);
        }
    }

    #[test]
    fn a_rollup_can_never_be_mistaken_for_a_specific_class() {
        // The namespaces must not overlap. If they did, a fallback lookup could read a specific
        // bucket's evidence as an ecosystem-wide rate, or the reverse, with nothing to reveal it.
        assert!(!is_rollup(CLASS));
        for level in backoff_chain(CLASS) {
            assert!(is_rollup(&level), "{level} does not read as a rollup");
            assert_ne!(level, CLASS);
        }
    }

    #[test]
    fn single_axis_levels_are_distinguishable_by_position() {
        // The reason every level writes `*` for the axes it drops instead of collapsing them. Were the
        // keys `*/rust/*` and `*/review/*`, a stack label colliding with a kind label — which nothing
        // prevents a future vocabulary from doing — would silently merge two unrelated aggregates.
        let stack_only = stack_rollup(CLASS).unwrap();
        let kind_only = kind_rollup(CLASS).unwrap();
        assert_eq!(stack_only, "*/rust/*/*");
        assert_eq!(kind_only, "*/*/debug/*");
        assert_ne!(stack_only, kind_only);

        // The adversarial case, stated outright: identical labels on the two axes still yield distinct
        // keys, because position carries the meaning rather than content.
        let same = "h/collision/collision/sm/fewtools/first";
        assert_ne!(stack_rollup(same).unwrap(), kind_rollup(same).unwrap());
    }

    #[test]
    fn the_harness_axis_is_isolable() {
        // Tool-call reliability is harness-shaped, so "how does this model do with Codex" has to be
        // askable independently of ecosystem and kind.
        assert_eq!(harness_rollup(CLASS).as_deref(), Some("claude-code/*/*/*"));
        assert_ne!(harness_rollup(CLASS), pair_rollup(CLASS));
    }
}
