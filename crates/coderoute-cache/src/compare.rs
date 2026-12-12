//! Comparing two responses for cache-safety purposes.
//!
//! ## Why a byte comparison is the wrong test
//!
//! Measured against live Ollama Cloud traffic, two byte-identical requests at
//! `temperature: 0` with no tools produced responses that differed — and the shadow scorer
//! reported a **100% unsafe-hit rate**. Inspecting them showed why:
//!
//! | field | first | second |
//! |---|---|---|
//! | `choices[0].message.content` | identical | identical |
//! | `usage` | identical | identical |
//! | `id` | `chatcmpl-264` | `chatcmpl-789` |
//! | `created` | 1785813306 | 1785813365 |
//!
//! The answer was the same. Only per-request metadata differed. So a whole-body comparison
//! reports 100% unsafe **by construction** — it can never report anything else, on any
//! provider, no matter how deterministic the model is. A metric that cannot vary is not a
//! measurement, and acting on that 100% would have meant permanently disabling a feature
//! for a reason that was an artifact of its own instrumentation.
//!
//! So the comparison is over the part a client's correctness depends on. Two consequences
//! follow, and the second is a precondition, not a detail:
//!
//! 1. `id` and `created` are excluded from the comparison.
//! 2. **Serving a stored hit must re-stamp them.** Replaying a stale `id` would break any
//!    client correlating requests to responses by it, and replaying a stale `created` would
//!    misreport when the answer was produced. `cache.serve` must not be enabled until
//!    [`restamp`] is applied on the serve path.

use serde_json::Value;

/// Response fields that legitimately differ between two identical requests.
///
/// Per-request metadata, not content. Kept as an explicit list rather than a heuristic so
/// adding one is a deliberate act — every entry here is a field the cache stops checking,
/// and a wrongly-added entry hides a real difference.
pub const VOLATILE_FIELDS: &[&str] = &[
    // Unique per request on every provider.
    "id",
    // Wall-clock second the response was produced.
    "created",
    "created_at",
    // Anthropic's per-message identifier.
    "message_id",
];

/// Whether two responses are equivalent for cache purposes.
///
/// Compares parsed JSON with [`VOLATILE_FIELDS`] removed. Falls back to a byte comparison
/// when either body is not JSON — for an opaque body there is no basis for deciding which
/// differences are meaningless, and guessing in the permissive direction is how a cache
/// starts serving wrong answers.
pub fn equivalent(cached: &[u8], fresh: &[u8]) -> bool {
    match (
        serde_json::from_slice::<Value>(cached),
        serde_json::from_slice::<Value>(fresh),
    ) {
        (Ok(mut a), Ok(mut b)) => {
            strip_volatile(&mut a);
            strip_volatile(&mut b);
            a == b
        }
        _ => cached == fresh,
    }
}

/// Remove volatile fields, at the top level and one level into `message`.
///
/// Not recursive: a `content` block whose *text* happens to be keyed `id` is content, and
/// stripping it would make the comparison blind to a real difference. Volatile metadata
/// lives at known positions, so those are the positions checked.
fn strip_volatile(v: &mut Value) {
    if let Value::Object(map) = v {
        for f in VOLATILE_FIELDS {
            map.remove(*f);
        }
        if let Some(Value::Object(message)) = map.get_mut("message") {
            for f in VOLATILE_FIELDS {
                message.remove(*f);
            }
        }
    }
}

/// Copy volatile fields from `fresh` onto a cached body before serving it.
///
/// The other half of excluding them from the comparison. A hit that replayed a stale `id`
/// would break clients correlating by it, and a stale `created` would misreport when the
/// answer was produced — so a cache that ignores these fields when matching **must** rewrite
/// them when serving. Returns the body to send, or `None` if either side is not JSON, in
/// which case the hit must not be served.
pub fn restamp(cached: &[u8], fresh_template: &[u8]) -> Option<Vec<u8>> {
    let mut cached: Value = serde_json::from_slice(cached).ok()?;
    let fresh: Value = serde_json::from_slice(fresh_template).ok()?;

    let (Value::Object(out), Value::Object(src)) = (&mut cached, &fresh) else {
        return None;
    };
    for f in VOLATILE_FIELDS {
        match src.get(*f) {
            Some(v) => out.insert((*f).to_string(), v.clone()),
            // Absent upstream means it must be absent here too; leaving the stored value
            // would emit a field the provider did not send.
            None => out.remove(*f),
        };
    }
    serde_json::to_vec(&cached).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The shape actually observed from Ollama Cloud, reduced to the fields that mattered.
    fn response(id: &str, created: u64, content: &str) -> Vec<u8> {
        serde_json::to_vec(&json!({
            "id": id,
            "object": "chat.completion",
            "created": created,
            "model": "deepseek-v4-flash",
            "system_fingerprint": "fp_ollama",
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": content },
                "finish_reason": "stop"
            }],
            "usage": { "prompt_tokens": 9, "completion_tokens": 8, "total_tokens": 17 }
        }))
        .unwrap()
    }

    #[test]
    fn responses_differing_only_in_metadata_are_equivalent() {
        // The exact case measured live: same answer, different `id` and `created`. Scoring
        // this as unsafe made the metric read 100% and told us nothing.
        let a = response("chatcmpl-264", 1_785_813_306, "ok");
        let b = response("chatcmpl-789", 1_785_813_365, "ok");
        assert_ne!(a, b, "the bodies genuinely differ byte for byte");
        assert!(
            equivalent(&a, &b),
            "but the answer is the same, so this is not an unsafe hit"
        );
    }

    #[test]
    fn a_different_answer_is_not_equivalent() {
        // The property that must survive relaxing the comparison. If this ever passes, the
        // unsafe-hit metric has been rendered blind.
        let a = response("id-1", 1, "the answer is 4");
        let b = response("id-1", 1, "the answer is 5");
        assert!(!equivalent(&a, &b));
    }

    #[test]
    fn a_different_token_count_is_not_equivalent() {
        // Usage is billing data, not metadata. Replaying someone else's token count would
        // misattribute spend.
        let mut a: serde_json::Value = serde_json::from_slice(&response("i", 1, "ok")).unwrap();
        let b = response("i", 1, "ok");
        a["usage"]["completion_tokens"] = json!(99);
        assert!(!equivalent(&serde_json::to_vec(&a).unwrap(), &b));
    }

    #[test]
    fn only_known_positions_are_stripped() {
        // Not recursive. A content block whose text is keyed `id` is content, and stripping
        // it would blind the comparison to a real difference.
        let a = json!({ "choices": [{ "message": { "content": [{ "id": "alpha" }] } }] });
        let b = json!({ "choices": [{ "message": { "content": [{ "id": "beta" }] } }] });
        assert!(!equivalent(
            &serde_json::to_vec(&a).unwrap(),
            &serde_json::to_vec(&b).unwrap()
        ));
    }

    #[test]
    fn non_json_bodies_fall_back_to_bytes() {
        // With an opaque body there is no basis for deciding which differences are
        // meaningless, so the strict test is the safe one.
        assert!(equivalent(b"opaque bytes", b"opaque bytes"));
        assert!(!equivalent(b"opaque bytes", b"other bytes"));
    }

    #[test]
    fn restamping_replaces_metadata_and_leaves_the_answer() {
        // The precondition for serving. A replayed stale `id` breaks clients correlating by
        // it; a stale `created` misreports when the answer was produced.
        let stored = response("old-id", 100, "the answer");
        let fresh = response("new-id", 999, "irrelevant, only metadata is taken");

        let served = restamp(&stored, &fresh).expect("both are JSON");
        let v: serde_json::Value = serde_json::from_slice(&served).unwrap();

        assert_eq!(v["id"], json!("new-id"));
        assert_eq!(v["created"], json!(999));
        assert_eq!(
            v["choices"][0]["message"]["content"],
            json!("the answer"),
            "the cached answer is what gets served"
        );
    }

    #[test]
    fn restamping_removes_a_field_the_upstream_did_not_send() {
        // Leaving the stored value would emit a field the provider omitted, which is a
        // response shape the client never sees from the real API.
        let stored = response("old-id", 100, "a");
        let fresh = serde_json::to_vec(&json!({ "object": "chat.completion" })).unwrap();

        let served = restamp(&stored, &fresh).unwrap();
        let v: serde_json::Value = serde_json::from_slice(&served).unwrap();
        assert!(v.get("id").is_none(), "absent upstream means absent here");
        assert!(v.get("created").is_none());
    }

    #[test]
    fn restamping_refuses_a_non_json_body() {
        // And a hit that cannot be restamped must not be served at all.
        assert!(restamp(b"not json", &response("i", 1, "a")).is_none());
        assert!(restamp(&response("i", 1, "a"), b"not json").is_none());
    }
}
