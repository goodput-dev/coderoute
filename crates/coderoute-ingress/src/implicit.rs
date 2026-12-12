//! Verdicts read off the wire, with nobody reporting anything.
//!
//! ## The gap this closes
//!
//! Every outcome the learning path has ever seen came from a benchmark that POSTs to `/v1/outcomes`.
//! No real harness does that. So a deployed coderoute has a complete, correct, tested learning
//! mechanism and **no source of evidence** — it would run for a year and learn nothing.
//!
//! ## What is on the wire already
//!
//! In an agentic session the harness sends turn N+1 containing the *tool results* for turn N. That is a
//! verdict on the previous turn, delivered by the harness as a matter of course:
//!
//! - a `tool_result` with `is_error: true`, or an OpenAI `role: "tool"` message whose content is an
//!   error, means the call the previous model made did not work;
//! - the same results arriving clean means the call was at least executable.
//!
//! coderoute knows which model served the previous turn — it is the session's incumbent, and the class
//! it was serving was recorded. So the join is exact, with no cooperation and no time-window
//! correlation.
//!
//! ## Why these are kept apart from verifier verdicts
//!
//! An executable tool call is not a solved task. A model can call `edit_file` with perfectly valid
//! arguments and make the code worse, and nothing in the tool result will say so. Mixing that with a
//! test-suite verdict would let a large volume of weak evidence swamp a small volume of strong evidence
//! and quietly redefine what the success rate means.
//!
//! So implicit outcomes carry [`Source::Implicit`] and are never merged with reported ones. They are
//! collected in every mode but default to shadow-only: the measured channel is missing-not-at-random and
//! has ranked a high-decline model far above its verifier result. `router.implicit_outcomes = "route"` is
//! an explicit opt-in, and verifier evidence still supersedes it for the same model and class.
//!
//! ## What is deliberately not inferred
//!
//! A *successful* task. Nothing here emits `Accepted` from a clean tool result, because a clean result
//! is evidence about the call and not about the work. Positive implicit evidence is recorded as its own
//! weaker thing — the call was executable — and it takes a verifier to say more than that.

use serde_json::Value;

/// What the next turn says about the previous one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Implicit {
    /// A tool result came back marked as an error, or reads unmistakably as one.
    ///
    /// The strongest signal available without a verifier: the harness tried to execute what the model
    /// produced and could not.
    ToolCallFailed,
    /// Tool results arrived and none was an error.
    ///
    /// Weak, and deliberately not `Accepted`: it says the call was executable, not that the task was
    /// solved.
    ToolCallWorked,
    /// Nothing to read. No tool results in this turn, so the previous turn is unjudged.
    Nothing,
}

/// Error signatures in tool-result content, for harnesses that do not set a flag.
///
/// Anthropic marks failures with `is_error: true`. OpenAI's `role: "tool"` message carries no such
/// field, so the content is all there is. These are matched case-insensitively at the start of the
/// content or after a newline, because a *successful* result that happens to quote an error — a grep
/// hit for "Error:" in a log file, a test listing that mentions a traceback — must not be read as a
/// failure. That distinction matters: false negatives here would penalise models for finding errors.
const ERROR_PREFIXES: &[&str] = &[
    "error:",
    "error ",
    "traceback (most recent call last)",
    "exception:",
    "fatal:",
    "command failed",
    "no such file or directory",
    "permission denied",
    "syntaxerror",
    "typeerror",
    "modulenotfounderror",
    "cannot find",
    "is not a function",
    "unexpected token",
    "failed to apply",
    "patch does not apply",
    "string not found",
    "no matches found",
    "compilation failed",
    "panicked at",
];

/// Whether tool-result content reads as a failure.
fn content_is_error(content: &str) -> bool {
    let lower = content.trim_start().to_ascii_lowercase();
    // Only the first line. An error announces itself at the top; a successful result that mentions an
    // error mentions it in passing, and reading the whole body would turn "found 3 matches for
    // 'Error:'" into a failed tool call.
    let first = lower.lines().next().unwrap_or("");
    ERROR_PREFIXES.iter().any(|p| first.starts_with(p))
}

/// Read every tool result in a request body and judge the previous turn.
///
/// Handles both dialects, because the whole point is to work with harnesses as they are:
/// Anthropic's `tool_result` content blocks with `is_error`, and OpenAI's `role: "tool"` messages.
///
/// `since` bounds how far back to look — normally the messages added since the last turn coderoute
/// served. Passing the whole history would re-judge results that were already counted, turning one
/// failure into one per subsequent turn.
pub fn judge_previous_turn(body: &Value, since: usize) -> Implicit {
    let Some(messages) = body.get("messages").and_then(Value::as_array) else {
        return Implicit::Nothing;
    };
    let fresh = messages.get(since.min(messages.len())..).unwrap_or(&[]);

    let mut saw_result = false;
    for message in fresh {
        // OpenAI: a whole message with role "tool".
        if message.get("role").and_then(Value::as_str) == Some("tool") {
            saw_result = true;
            if let Some(text) = message.get("content").and_then(Value::as_str)
                && content_is_error(text)
            {
                return Implicit::ToolCallFailed;
            }
            continue;
        }

        // Anthropic: `tool_result` blocks inside a user message's content array.
        let Some(blocks) = message.get("content").and_then(Value::as_array) else {
            continue;
        };
        for block in blocks {
            if block.get("type").and_then(Value::as_str) != Some("tool_result") {
                continue;
            }
            saw_result = true;
            if block.get("is_error").and_then(Value::as_bool) == Some(true) {
                return Implicit::ToolCallFailed;
            }
            // The flag is authoritative when present; the content is a fallback for harnesses that
            // report failure in the body without setting it.
            let text = match block.get("content") {
                Some(Value::String(s)) => s.clone(),
                Some(Value::Array(parts)) => parts
                    .iter()
                    .filter_map(|p| p.get("text").and_then(Value::as_str))
                    .collect::<Vec<_>>()
                    .join("\n"),
                _ => String::new(),
            };
            if content_is_error(&text) {
                return Implicit::ToolCallFailed;
            }
        }
    }

    if saw_result {
        Implicit::ToolCallWorked
    } else {
        Implicit::Nothing
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn an_anthropic_error_result_condemns_the_previous_turn() {
        let body = json!({"messages": [
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "is_error": true,
                 "content": "String not found in file"}
            ]}
        ]});
        assert_eq!(judge_previous_turn(&body, 0), Implicit::ToolCallFailed);
    }

    #[test]
    fn an_openai_tool_message_is_read_too() {
        // Both dialects, because the point is to work with harnesses as they are rather than as a
        // reporter would need them to be.
        let body = json!({"messages": [
            {"role": "tool", "tool_call_id": "t1",
             "content": "Error: patch does not apply to src/main.rs"}
        ]});
        assert_eq!(judge_previous_turn(&body, 0), Implicit::ToolCallFailed);
    }

    #[test]
    fn a_clean_result_is_not_a_solved_task() {
        // The restraint that keeps this honest. A model can call edit_file with valid arguments and make
        // the code worse, and the tool result will not say so — so a clean result is evidence about the
        // call, never about the work.
        let body = json!({"messages": [
            {"role": "tool", "tool_call_id": "t1", "content": "Applied 1 edit to src/main.rs"}
        ]});
        assert_eq!(judge_previous_turn(&body, 0), Implicit::ToolCallWorked);
    }

    #[test]
    fn a_result_that_merely_mentions_an_error_is_not_a_failure() {
        // The false positive that would matter most: penalising a model for successfully finding errors.
        // A grep hit, a log tail or a test listing all quote error text in a result that worked.
        for content in [
            "Found 3 matches:\nsrc/a.rs:12: Error: connection refused\nsrc/b.rs:40: error handling",
            "test result: FAILED. 2 passed; 1 failed\nError: assertion failed at line 9",
            "Read 200 lines from server.log\nException: timeout after 30s",
        ] {
            let body = json!({"messages": [
                {"role": "tool", "tool_call_id": "t1", "content": content}
            ]});
            assert_eq!(
                judge_previous_turn(&body, 0),
                Implicit::ToolCallWorked,
                "misjudged a working result that quotes an error: {content:?}"
            );
        }
    }

    #[test]
    fn one_failure_among_several_results_condemns_the_turn() {
        // A turn that emitted three calls and had one fail did not work. Requiring all to fail would
        // make a model that mostly works look indistinguishable from one that always does.
        let body = json!({"messages": [
            {"role": "tool", "tool_call_id": "t1", "content": "ok"},
            {"role": "tool", "tool_call_id": "t2", "content": "Error: no such file or directory"},
            {"role": "tool", "tool_call_id": "t3", "content": "ok"}
        ]});
        assert_eq!(judge_previous_turn(&body, 0), Implicit::ToolCallFailed);
    }

    #[test]
    fn a_turn_with_no_tool_results_is_unjudged() {
        // Silence is not evidence. A conversational turn says nothing about the previous model, and
        // recording it as either outcome would manufacture data.
        let body = json!({"messages": [
            {"role": "user", "content": "thanks, now do the other file"}
        ]});
        assert_eq!(judge_previous_turn(&body, 0), Implicit::Nothing);
        assert_eq!(judge_previous_turn(&json!({}), 0), Implicit::Nothing);
    }

    #[test]
    fn only_messages_since_the_last_turn_are_read() {
        // Without the bound, one failure early in a session is re-judged on every subsequent turn, so a
        // single bad tool call becomes one negative per remaining turn and dominates the posterior.
        let body = json!({"messages": [
            {"role": "user", "content": "start"},
            {"role": "tool", "tool_call_id": "t1", "content": "Error: failed to apply"},
            {"role": "assistant", "content": "let me try again"},
            {"role": "tool", "tool_call_id": "t2", "content": "Applied 1 edit"}
        ]});
        // The whole history still contains the old failure.
        assert_eq!(judge_previous_turn(&body, 0), Implicit::ToolCallFailed);
        // Bounded to what arrived since, it correctly reads the recovery.
        assert_eq!(judge_previous_turn(&body, 3), Implicit::ToolCallWorked);
        // And past the end is simply nothing, not a panic.
        assert_eq!(judge_previous_turn(&body, 99), Implicit::Nothing);
    }
}
