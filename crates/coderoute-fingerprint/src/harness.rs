//! Which harness sent the request.
//!
//! ## Why this is worth its own axis
//!
//! The ecosystem says what domain knowledge is needed; the kind says what sort of thinking. Neither
//! says anything about the thing that most often decides whether a turn succeeds at all: whether the
//! model's tool call comes back in a shape the caller can parse.
//!
//! That is harness-determined. Claude Code, Codex and a bare API client differ in tool-schema style,
//! naming conventions, system-prompt shape, how tool results are fed back, and whether cache
//! breakpoints are placed. A model can handle Anthropic-style `tool_use` blocks reliably and malform
//! OpenAI-style `tool_calls`, or cope with three tools and fall apart at thirty. Pooling those into one
//! rate averages abilities that fail independently.
//!
//! ## Why detection here is stronger than for the other axes
//!
//! The stack and the kind are inferred from wording. The harness is largely *known*: the dialect it
//! spoke is a structural fact — which endpoint it hit — not a guess. Markers only need to separate the
//! harnesses that share a dialect.
//!
//! So detection takes the dialect as evidence and narrows with markers, rather than starting from
//! nothing. A request on `/v1/messages` is Anthropic-shaped whatever else is true of it.
//!
//! ## Why this stays content-free
//!
//! Output is one of [`HARNESSES`] or [`OTHER`], always `&'static str`. A harness name is not a
//! customer: many thousands of people use Claude Code, so `claude-code` is as k-anonymous as `iac` and
//! for the same reason. What it must never become is a version string or an installation id, which is
//! why the vocabulary is closed and the return type makes widening it a deliberate act.

use coderoute_core::Dialect;

/// Harness markers, checked in priority order.
///
/// Deliberately short. These identify *which tool is driving*, and each entry is a phrase that appears
/// because the harness put it there — a built-in tool name, a protocol field only it sets — not
/// something a user might coincidentally type.
pub const HARNESSES: &[(&str, &[&str])] = &[
    (
        // Anthropic's CLI. Its built-in tool set is distinctive and stable enough to name.
        "claude-code",
        &[
            "str_replace_editor",
            "str_replace_based_edit_tool",
            "claude code",
            "dangerously-skip-permissions",
            "todowrite",
            "notebookedit",
            "<system-reminder>",
        ],
    ),
    (
        // OpenAI's CLI. `apply_patch` and the shell tool are its signature, and the Responses
        // protocol fields below are set by nothing else.
        "codex",
        &[
            "apply_patch",
            "codex",
            "previous_response_id",
            "*** begin patch",
            "container.exec",
        ],
    ),
    (
        // Our own evaluation harness, so its traffic can be told apart from real users' — otherwise
        // benchmark runs would silently dominate the pooled rates they are meant to measure.
        "tokenworm",
        &["tokenworm", "agent_complete", "run_verifier"],
    ),
    ("cursor", &["cursor", "composer", "codebase_search"]),
    ("aider", &["aider", "<<<<<<< search", "conventions.md"]),
];

/// A request with no harness marker: a direct API client, or a harness we do not know yet.
///
/// Not a failure. Plenty of traffic is exactly this, and it should accumulate its own rate rather than
/// be misfiled into a harness it is not.
pub const OTHER: &str = "direct";

/// How many markers a harness needs. One, unlike the other two axes.
///
/// The threshold is lower because these markers are far more specific: `str_replace_editor` and
/// `previous_response_id` are not phrases anyone writes by accident, whereas `wrong` and `select ` are.
/// Demanding two would misfile a harness that happens to use only one of its distinctive tools in a
/// given turn, which is common.
pub const MIN_MARKERS: usize = 1;

/// The dialect a harness is speaking, when nothing more specific is known.
///
/// This is the part that makes the harness axis sturdier than the other two: it is derived from which
/// endpoint was called, which is a fact about the request rather than an inference from its wording. A
/// request whose markers are all unrecognised still yields something real.
fn from_dialect(dialect: Dialect) -> &'static str {
    match dialect {
        // Only Anthropic-dialect clients reach `/v1/messages`, and in practice that means an
        // Anthropic-style agent even when we cannot name which.
        Dialect::AnthropicMessages => "anthropic-dialect",
        Dialect::OpenAiResponses => "responses-dialect",
        Dialect::OpenAiChat => OTHER,
    }
}

/// Identify the harness from the request body and the dialect it arrived on.
pub fn detect(body: &[u8], dialect: Dialect) -> &'static str {
    let window = &body[..body.len().min(crate::stack::SCAN_WINDOW)];
    let text = String::from_utf8_lossy(window).to_lowercase();

    // A small, separate scan rather than a share of the main automaton. Deliberate: this vocabulary is
    // ~25 markers against ~290, and it needs the dialect as an input that the other axes do not have.
    // Folding it in would couple two things that are checked for different reasons, to save a pass over
    // a window that a 25-pattern scan crosses in well under a microsecond of the total.
    for (label, markers) in HARNESSES {
        if markers.iter().filter(|m| text.contains(**m)).count() >= MIN_MARKERS {
            return label;
        }
    }
    from_dialect(dialect)
}

/// Every harness label, including the dialect fallbacks. The denominator for coverage.
pub fn all_labels() -> Vec<&'static str> {
    let mut out: Vec<&'static str> = HARNESSES.iter().map(|(l, _)| *l).collect();
    out.extend(["anthropic-dialect", "responses-dialect", OTHER]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_harnesses_are_recognised_by_what_they_put_on_the_wire() {
        assert_eq!(
            detect(
                br#"{"tools":[{"name":"str_replace_editor"},{"name":"TodoWrite"}]}"#,
                Dialect::AnthropicMessages
            ),
            "claude-code"
        );
        assert_eq!(
            detect(
                br#"{"tools":[{"name":"apply_patch"}],"previous_response_id":"resp_1"}"#,
                Dialect::OpenAiResponses
            ),
            "codex"
        );
        assert_eq!(
            detect(
                br#"{"messages":[{"content":"tokenworm run_verifier"}]}"#,
                Dialect::OpenAiChat
            ),
            "tokenworm"
        );
    }

    #[test]
    fn the_dialect_carries_the_answer_when_no_marker_does() {
        // The property that makes this axis sturdier than the other two: the endpoint is a fact, so an
        // unrecognised harness still yields something real rather than nothing.
        assert_eq!(
            detect(
                br#"{"messages":[{"role":"user","content":"hello"}]}"#,
                Dialect::AnthropicMessages
            ),
            "anthropic-dialect"
        );
        assert_eq!(
            detect(br#"{"input":"hello"}"#, Dialect::OpenAiResponses),
            "responses-dialect"
        );
        // A bare chat request genuinely is a direct client as far as anything can tell.
        assert_eq!(
            detect(
                br#"{"messages":[{"role":"user","content":"hello"}]}"#,
                Dialect::OpenAiChat
            ),
            OTHER
        );
    }

    #[test]
    fn a_marker_beats_the_dialect() {
        // Claude Code speaks the Anthropic dialect, so the dialect fallback would also be plausible.
        // The specific answer has to win, or the `claude-code` bucket would never fill.
        assert_eq!(
            detect(
                br#"{"tools":[{"name":"str_replace_editor"}]}"#,
                Dialect::AnthropicMessages
            ),
            "claude-code"
        );
        // And a harness reaching an unexpected dialect is still itself. Codex with wire_api=chat is
        // exactly this case, and it is the configuration we actually run.
        assert_eq!(
            detect(
                br#"{"tools":[{"name":"apply_patch"}]}"#,
                Dialect::OpenAiChat
            ),
            "codex"
        );
    }

    #[test]
    fn the_output_is_always_from_the_closed_vocabulary() {
        let vocabulary = all_labels();
        for body in [
            br#"{"user":"jdoe@example.org","org":"acme-corp"}"#.as_slice(),
            br#"{"messages":[{"content":"/home/alice/private/x.rs"}]}"#.as_slice(),
            &[0xff, 0xfe, 0x80],
        ] {
            for dialect in [
                Dialect::OpenAiChat,
                Dialect::AnthropicMessages,
                Dialect::OpenAiResponses,
            ] {
                let label = detect(body, dialect);
                assert!(
                    vocabulary.contains(&label),
                    "{label} is not in the vocabulary"
                );
            }
        }
    }

    #[test]
    fn detection_does_not_scale_with_context() {
        // Same bound as the other axes, for the same reason: preflight overhead must stay flat.
        let mut huge = String::from(r#"{"tools":[{"name":"str_replace_editor"}],"m":""#);
        huge.push_str(&"x".repeat(1_000_000));
        huge.push_str(r#""}"#);
        assert_eq!(
            detect(huge.as_bytes(), Dialect::AnthropicMessages),
            "claude-code"
        );
        // A marker past the window is invisible, which is the deliberate cost.
        let mut late = "y".repeat(crate::stack::SCAN_WINDOW);
        late.push_str("str_replace_editor");
        assert_eq!(detect(late.as_bytes(), Dialect::OpenAiChat), OTHER);
    }
}
