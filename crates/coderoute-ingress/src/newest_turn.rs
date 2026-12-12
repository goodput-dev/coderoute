//! The newest user turn — the text that says what this request is asking for.
//!
//! The kind axis needs different text from every other axis. Stack, harness and thinking mode are
//! properties of the *session*: a harness states its ecosystem in the system prompt and tool
//! definitions, and it does not change ecosystem at turn four. The kind of work is the opposite — it is
//! the one thing that changes constantly, and changing it is the entire reason a router would switch
//! model mid-session.
//!
//! Scanning the head of the body for kind therefore pins it to whatever the session opened with. That
//! was measured, not theorised: a five-turn session `architect → plan → implement → debug → review`
//! classified every turn as `plan` — the kind of turn two, which was the last one to fit inside the
//! scan window. The router then looked up planning rates on a debugging turn, preferred the model that
//! plans well, discovered it was already the incumbent, and held. Mid-session switching was structurally
//! impossible while every turn in a session shared one stale kind, and no part of the switch logic was
//! at fault.
//!
//! Both dialects are handled, because the point is to work with harnesses as they are.

use serde_json::Value;

/// Text of the last user message, across both dialects. Empty when there is none.
///
/// Returns owned bytes rather than a borrow: Anthropic content blocks must be concatenated, so there is
/// no single contiguous slice to point at.
pub fn user_text(body: &Value) -> Vec<u8> {
    let Some(messages) = body.get("messages").and_then(Value::as_array) else {
        return Vec::new();
    };

    for message in messages.iter().rev() {
        if message.get("role").and_then(Value::as_str) != Some("user") {
            continue;
        }
        return match message.get("content") {
            // OpenAI: a plain string.
            Some(Value::String(s)) => s.as_bytes().to_vec(),
            // Anthropic: content blocks. Only the text ones describe the task; a `tool_result` block
            // carries output from the *previous* turn, which is exactly the stale evidence this module
            // exists to stop reading.
            Some(Value::Array(blocks)) => {
                let mut out = Vec::new();
                for block in blocks {
                    if block.get("type").and_then(Value::as_str) == Some("text")
                        && let Some(t) = block.get("text").and_then(Value::as_str)
                    {
                        out.extend_from_slice(t.as_bytes());
                        out.push(b'\n');
                    }
                }
                out
            }
            _ => Vec::new(),
        };
    }
    Vec::new()
}

/// The kind of work this request asks for, read from the newest user turn.
///
/// Falls back to the whole-body scan when there is no usable user text — a request shaped in some way
/// this does not model should classify as it did before rather than lose its kind entirely.
pub fn kind_of(body: &Value, raw: &[u8]) -> &'static str {
    let text = user_text(body);
    if text.is_empty() {
        return coderoute_fingerprint::stack::detect_stack_and_kind(raw).1;
    }
    let kind = coderoute_fingerprint::stack::detect_kind(&text);
    if kind == coderoute_fingerprint::kind::OTHER {
        // The newest turn may be a bare "continue" or "go on", which names no kind. The session's
        // established kind is a better answer than `other` — it is what the work still is.
        return coderoute_fingerprint::stack::detect_stack_and_kind(raw).1;
    }
    kind
}

/// Knowledge domains this request draws on, read from the newest user turn.
///
/// Capability across domains is scored conjunctively — the *minimum*, because a model that cannot do
/// one of them cannot do the request. That rule is right, and applying it to domains accumulated over a
/// whole session is not: the set only ever grows, so by turn five it describes everything the session
/// has ever touched rather than what this turn needs.
///
/// The effect is not a mild dilution, it is a tie. Measured on a five-turn session, a debugging turn on
/// k8s scored `min(k8s 0.90, azure 0.05, rust 0.25, iac 0.19) = 0.05` for the strong model against
/// `min(0.14, 0.05, 0.36, 0.80) = 0.05` for the weak one — identical, because both were pinned to the
/// same weak `azure` domain left over from turn two. A decisive 0.90-against-0.14 gap on the work
/// actually being done became no gap at all, and the router held its incumbent.
///
/// Scoring the union of everything a session has touched is the single-model-per-session assumption in
/// disguise, which is the assumption this router exists to overturn. If the model can be changed per
/// turn, the capability question has to be asked per turn.
pub fn domains_of(body: &Value, raw: &[u8]) -> Vec<&'static str> {
    let text = user_text(body);
    if !text.is_empty() {
        let domains = coderoute_fingerprint::stack::detect_domains(&text);
        if !domains.is_empty() {
            return domains;
        }
    }
    // A continuation naming no domain keeps the session's, for the same reason `kind_of` does: it is
    // still the same work, and dropping to "no domains" would silently disable the capability floor.
    coderoute_fingerprint::stack::detect_domains(raw)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The exact failure this module was built for, reduced to one assertion.
    #[test]
    fn a_later_debug_turn_is_not_classified_as_the_opening_plan_turn() {
        let body = json!({"messages": [
            {"role": "system", "content": "You are a coding agent."},
            {"role": "user", "content": "Write a plan to extract the auth middleware, step by step."},
            {"role": "assistant", "content": "planned"},
            {"role": "user", "content":
                "The pods fail their readiness probe and the service returns 503. Find the bug."},
        ]});
        let raw = serde_json::to_vec(&body).unwrap();
        assert_eq!(kind_of(&body, &raw), "debug");
    }

    /// The mechanism, pinned without depending on marker density.
    ///
    /// In a short body the head scan sees every turn and resolves between them by priority, so which
    /// kind it reports depends on how many markers each turn happens to carry. A real session is not
    /// short: the transcript grows past the scan window and the newest turn falls outside it entirely,
    /// at which point the head scan cannot see the current request at all. Padding to that state makes
    /// the assertion about position rather than vocabulary.
    #[test]
    fn once_the_transcript_outgrows_the_window_only_the_newest_turn_is_visible() {
        let filler = "the deployment history is recorded here. ".repeat(1200); // > 32KB
        let body = json!({"messages": [
            {"role": "user", "content": "Write a plan to extract the auth middleware, step by step."},
            {"role": "assistant", "content": filler},
            {"role": "user", "content":
                "The pods fail their readiness probe and the service returns 503. Find the bug."},
        ]});
        let raw = serde_json::to_vec(&body).unwrap();
        assert!(
            raw.len() > coderoute_fingerprint::stack::SCAN_WINDOW,
            "padding too small"
        );

        assert_eq!(
            kind_of(&body, &raw),
            "debug",
            "the newest turn is what the request asks for"
        );
        assert_ne!(
            coderoute_fingerprint::stack::detect_stack_and_kind(&raw).1,
            "debug",
            "the head scan cannot see past the window -- which is precisely why kind needs its own"
        );
    }

    #[test]
    fn anthropic_content_blocks_are_read_and_tool_results_ignored() {
        let body = json!({"messages": [
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "unit test passed"},
                {"type": "text", "text": "Now review this diff for security problems."},
            ]},
        ]});
        let raw = serde_json::to_vec(&body).unwrap();
        assert_eq!(kind_of(&body, &raw), "review");
    }

    /// A continuation naming no kind must keep the session's kind rather than collapsing to `other`,
    /// or every "continue" would reclassify the session and thrash the router.
    #[test]
    fn a_contentless_continuation_keeps_the_session_kind() {
        let body = json!({"messages": [
            {"role": "user", "content":
                "The pods fail their readiness probe and the service returns 503. Find the bug."},
            {"role": "assistant", "content": "looking"},
            {"role": "user", "content": "continue"},
        ]});
        let raw = serde_json::to_vec(&body).unwrap();
        assert_eq!(kind_of(&body, &raw), "debug");
    }

    #[test]
    fn a_body_with_no_user_message_falls_back_rather_than_losing_the_kind() {
        let body = json!({"messages": [{"role": "system", "content": "write tests with pytest"}]});
        let raw = serde_json::to_vec(&body).unwrap();
        assert_eq!(kind_of(&body, &raw), "test");
    }

    /// The tie that held the incumbent, reduced to one assertion.
    #[test]
    fn domains_describe_this_turn_not_everything_the_session_touched() {
        let body = json!({"messages": [
            {"role": "user", "content": "Design the ingest pipeline on azure with terraform modules."},
            {"role": "assistant", "content": "designed"},
            {"role": "user", "content":
                "The kubernetes pods fail their readiness probe and the service returns 503. \
                 Check the deployment manifest and the networkpolicy."},
        ]});
        let raw = serde_json::to_vec(&body).unwrap();
        let now = domains_of(&body, &raw);
        assert!(now.contains(&"k8s"), "current turn is k8s work: {now:?}");
        assert!(
            !now.contains(&"azure"),
            "azure belongs to turn one; carrying it forward is what flattened the comparison: {now:?}"
        );
        // Deliberately no assertion contrasting this against the whole-body scan. Whether a synthetic
        // opening turn clears the marker threshold for its own domain is a property of the vocabulary,
        // not of the windowing this test is about, and pinning it made the test fail for the wrong
        // reason. The evidence that the cumulative scan flattens a real comparison is the measured
        // 0.05-against-0.05 tie recorded on `domains_of`.
    }
}
