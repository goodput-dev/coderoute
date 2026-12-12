//! A content-free description of what kind of request this is.
//!
//! ## Why derived rather than declared
//!
//! Success has to be learned *per kind of work* — a model good at a one-line fix may be poor at a
//! multi-file refactor, and one pooled rate describes neither. But a client-declared label needs the
//! client to cooperate, to agree on a vocabulary, and to be honest. Most callers will send nothing.
//!
//! So the class is derived from structural facts coderoute already computes: how big the prompt is,
//! how many tools are offered, whether this is a continuation, whether images are present. Those
//! correlate with difficulty — a 100KB prompt with 29 tools mid-conversation is a different problem
//! from a 2KB single-turn question — without anyone having to say so.
//!
//! ## Why the stack leads
//!
//! Those four describe how *large* a problem is. The first thing a developer would say about their
//! work is none of them — it is the stack. Capability varies far more across ecosystems than across
//! sizes: a model fluent in React and Python can be materially worse at Terraform or at Rust, and one
//! pooled rate describes neither. So [`crate::stack::detect`] contributes the leading segment, from a
//! closed vocabulary that keeps the class content-free.
//!
//! ## Why the harness leads
//!
//! Ecosystem and kind both describe the *work*. Neither describes the thing that most often decides
//! whether a turn succeeds at all: whether the model's tool call comes back parseable. That is
//! harness-determined — tool-schema style, naming conventions, how results are fed back — and a model
//! can handle one convention reliably while malforming another. See [`crate::harness`], where detection
//! is also sturdier than for the other axes, because the dialect is a structural fact rather than an
//! inference from wording.
//!
//! ## Why the thinking mode is in the shape and not a fourth axis
//!
//! Because the first rollup level already drops the entire shape, adding a shape dimension costs
//! nothing in the hierarchy: no new levels, no wider grid, no bucket made harder to reach. Only the
//! exact class gets finer. As an axis it would have multiplied every rollup level by five to answer a
//! question — "how does this model do with high reasoning effort" — that belongs to the model rather
//! than to the class. See [`crate::thinking`].
//!
//! ## Why the kind is a second axis
//!
//! The stack answers "which ecosystem"; it does not answer "doing what". People point coding agents
//! at architecture, review, documentation, debugging, test generation and migration, and those draw on
//! different abilities — a model that writes clean code can be poor at critiquing someone else's. The
//! two axes are close to independent, which is why both are carried. See [`crate::kind`].
//!
//! ## Why that needs backoff rather than just more buckets
//!
//! Seventeen stacks times nine kinds times the 48 structural buckets is over seven thousand
//! combinations. Left alone that would defeat both purposes of coarseness at once: virtually no bucket
//! would reach the k-anonymity floor, and those that did would hold too little evidence to trust.
//!
//! The class is therefore *hierarchical*, with four levels of increasing coarseness:
//!
//! | level | key | pools |
//! |---|---|---|
//! | exact | `iac/debug/sm/fewtools/first` | nothing |
//! | [`pair_rollup`] | `iac/debug/*` | every shape, one ecosystem and kind |
//! | [`stack_rollup`] | `iac/*` | every shape and kind, one ecosystem |
//! | [`kind_rollup`] | `*/debug/*` | every shape and ecosystem, one kind |
//!
//! Routing walks that chain and takes the first level with evidence, then falls back to the capability
//! floor. Each level is strictly coarser than the last, so the walk is monotone.
//!
//! Preferring the ecosystem rollup over the kind rollup at level three is a judgement call, and worth
//! naming as one: the stack is the axis measurement so far suggests varies most. If that turns out
//! backwards the fix is to swap two lines, and the levels either side are unaffected.
//!
//! Buckets too small to publish safely are exactly the buckets too small to trust, so one threshold
//! serves both purposes: a fine class sharpens routing once it has earned the right to, and the
//! coarser levels carry it until then.
//!
//! ## Why it contains no content
//!
//! This is the load-bearing property, and it is what makes learning across *all* tenants' traffic
//! acceptable. The class is five coarse buckets, one of them drawn from a closed vocabulary. It
//! carries no prompt text, no file names, no tenant,
//! no session — nothing that could identify who sent what. Two tenants working on entirely unrelated
//! codebases land in the same bucket whenever their requests are structurally alike, which is exactly
//! the point: the aggregate is about *the shape of the work*, not about anyone's work.
//!
//! That is what lets the posterior be the only durable artifact. Request bodies, sessions and traces
//! can all be discarded — and in a deployment that retains none of them, the counters still learn.
//!
//! Coarseness is deliberate. A fine-grained class would make buckets small enough that an aggregate
//! could be attributed to one tenant's traffic, which is the k-anonymity failure that turns a
//! harmless statistic into a disclosure.

use crate::Fingerprint;

/// How large the prompt is. Boundaries at powers of eight, roughly matching where model behaviour
/// changes: a few thousand tokens is a question, a hundred thousand is a repository.
fn size_bucket(tokens: u32) -> &'static str {
    match tokens {
        0..=4_095 => "xs",
        4_096..=32_767 => "sm",
        32_768..=131_071 => "md",
        _ => "lg",
    }
}

/// How many tools are on offer. The strongest single predictor of whether a weak model copes: tool
/// selection gets harder faster than tool *use* does.
fn tool_bucket(tools: usize) -> &'static str {
    match tools {
        0 => "notools",
        1..=8 => "fewtools",
        _ => "manytools",
    }
}

/// Derive the class for a request, given the ecosystem from [`crate::stack::detect`].
///
/// Stable across releases matters more than being optimal: changing the buckets silently invalidates
/// every posterior learned under the old scheme, and nothing would report that the numbers now
/// describe a different question.
pub fn context_class(
    fp: &Fingerprint,
    is_continuation: bool,
    harness: &str,
    stack: &str,
    kind: &str,
    thinking: &str,
) -> String {
    let mut class = String::with_capacity(56);
    class.push_str(harness);
    class.push('/');
    class.push_str(stack);
    class.push('/');
    class.push_str(kind);
    class.push('/');
    class.push_str(size_bucket(fp.estimated_tokens));
    class.push('/');
    class.push_str(tool_bucket(fp.tool_count));
    class.push('/');
    class.push_str(if is_continuation { "cont" } else { "first" });
    class.push('/');
    // Part of the shape, not a fourth axis. The first rollup level drops the whole shape, so this
    // leaves the backoff hierarchy untouched — see `crate::thinking` for why that distinction matters.
    class.push_str(thinking);
    if fp.has_images {
        class.push_str("/img");
    }
    class
}

// The rollup hierarchy lives in `coderoute-core::class` and is re-exported by the crate root, so the
// router, the store and the CLI all derive the backoff order from one definition. See that module for
// why a second implementation would be a silent hazard rather than mere duplication.

#[cfg(test)]
mod tests {
    use super::*;
    use coderoute_core::PrefixHash;

    fn fp(tokens: u32, tools: usize, images: bool) -> Fingerprint {
        Fingerprint {
            preamble: PrefixHash::of(b"p"),
            anchor: PrefixHash::of(b"a"),
            chain: Vec::new(),
            message_count: 0,
            block_count: 0,
            breakpoints: 0,
            tool_count: tools,
            preamble_bytes: 0,
            total_bytes: 0,
            has_images: images,
            estimated_tokens: tokens,
            schema_bytes: 0,
            prose_bytes: 0,
            preamble_prose_bytes: 0,
            message_breakpoints: 0,
        }
    }

    #[test]
    fn the_class_carries_no_content() {
        // The property that makes cross-tenant learning acceptable. Two tenants working on entirely
        // unrelated codebases must land in the same bucket when their requests are structurally
        // alike — the aggregate is about the shape of the work, not about anyone's work.
        let acme = fp(50_000, 29, false);
        let globex = fp(51_200, 27, false);
        assert_eq!(
            context_class(&acme, true, "claude-code", "web", "debug", "nothink"),
            context_class(&globex, true, "claude-code", "web", "debug", "nothink"),
            "structurally similar requests must share a bucket regardless of their content"
        );
        let class = context_class(&acme, true, "claude-code", "web", "debug", "nothink");
        assert_eq!(class, "claude-code/web/debug/md/manytools/cont/nothink");
        // Nothing identifying can appear, because nothing identifying is an input.
        for forbidden in ["acme", "globex", "/home", "http", "="] {
            assert!(
                !class.contains(forbidden),
                "{class} must not contain {forbidden}"
            );
        }
    }

    #[test]
    fn size_and_tool_count_separate_the_hard_cases() {
        // A 100KB prompt with 29 tools mid-conversation is a different problem from a 2KB single-turn
        // question, and a model may cope with one and not the other.
        assert_eq!(
            context_class(
                &fp(1_000, 0, false),
                false,
                "direct",
                "other",
                "any",
                "nothink"
            ),
            "direct/other/any/xs/notools/first/nothink"
        );
        assert_eq!(
            context_class(
                &fp(200_000, 29, false),
                true,
                "codex",
                "rust",
                "review",
                "high"
            ),
            "codex/rust/review/lg/manytools/cont/high"
        );
    }

    #[test]
    fn images_are_a_separate_bucket() {
        // Vision is a capability a model either has or does not, so pooling image requests with text
        // ones would average two unrelated success rates.
        assert_eq!(
            context_class(
                &fp(1_000, 0, true),
                false,
                "direct",
                "web",
                "any",
                "adaptive"
            ),
            "direct/web/any/xs/notools/first/adaptive/img"
        );
    }

    #[test]
    fn a_continuation_is_distinguished_from_a_first_turn() {
        // A continuation carries accumulated state a model must keep track of; a first turn does not.
        assert_ne!(
            context_class(&fp(10_000, 4, false), true, "codex", "go", "test", "mid"),
            context_class(&fp(10_000, 4, false), false, "codex", "go", "test", "mid")
        );
    }

    #[test]
    fn the_bucket_count_stays_small() {
        // Coarseness is the k-anonymity guard: fine-grained classes make buckets small enough that
        // an aggregate could be attributed to one tenant's traffic.
        let mut seen = std::collections::HashSet::new();
        for tokens in [0u32, 5_000, 50_000, 500_000] {
            for tools in [0usize, 4, 40] {
                for cont in [false, true] {
                    for img in [false, true] {
                        seen.insert(context_class(
                            &fp(tokens, tools, img),
                            cont,
                            "codex",
                            "web",
                            "debug",
                            "mid",
                        ));
                    }
                }
            }
        }
        assert_eq!(
            seen.len(),
            48,
            "within one harness, stack and kind: 4 sizes x 3 tool buckets x 2 turns x 2 image states"
        );
        assert!(
            seen.len() < 100,
            "few enough that every bucket accumulates real evidence"
        );
    }

    #[test]
    fn the_derived_class_matches_the_declared_scheme() {
        // The guard on the guard. CLASS_SCHEME stamps every outcome row so that a change of axes makes
        // old evidence invisible rather than misleading — but only if the number actually describes the
        // shape. Scheme 4 was once published by a build still emitting scheme-3 classes, because the
        // constant and the shape were changed in separate steps, and the result was rows claiming
        // comparability they did not have.
        //
        // Asserting against a real derived class means the two can no longer drift apart silently.
        for (harness, stack, kind, images) in [
            ("claude-code", "rust", "debug", false),
            ("direct", "other", "any", false),
            ("codex", "iac", "review", true),
        ] {
            let mut f = fp(5_000, 4, images);
            f.has_images = images;
            let class = context_class(&f, false, harness, stack, kind, "adaptive");
            assert!(
                coderoute_core::class::matches_current_scheme(&class),
                "{class} does not match declared scheme {} with {} axes",
                coderoute_core::class::CLASS_SCHEME,
                coderoute_core::class::CLASS_AXES
            );
        }

        // And the axis count is what the backoff chain assumes, so a fourth axis added without
        // extending the chain would leave one axis permanently un-generalisable.
        let class = context_class(&fp(1_000, 1, false), false, "codex", "go", "test", "high");
        let chain = coderoute_core::class::backoff_chain(&class);
        assert_eq!(
            chain.len(),
            coderoute_core::class::CLASS_AXES + 3,
            "the chain should be two nested generalisations, one level per axis, and one global: \
             {chain:?}"
        );
    }

    #[test]
    fn boundaries_are_where_they_are_documented() {
        assert_eq!(size_bucket(4_095), "xs");
        assert_eq!(size_bucket(4_096), "sm");
        assert_eq!(size_bucket(32_767), "sm");
        assert_eq!(size_bucket(32_768), "md");
        assert_eq!(size_bucket(131_071), "md");
        assert_eq!(size_bucket(131_072), "lg");
        assert_eq!(tool_bucket(8), "fewtools");
        assert_eq!(tool_bucket(9), "manytools");
    }
}
