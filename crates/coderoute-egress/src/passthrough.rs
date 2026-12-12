//! Byte-preserving passthrough.
//!
//! When the inbound dialect matches the outbound one, the only field that *must*
//! change is `model`. Everything else is forwarded untouched.
//!
//! This is not an optimisation — it is the correctness requirement that makes the
//! whole design pay. Upstream prompt caches are keyed on an exact prefix-byte match,
//! and a 37,805-token prefix costs real money to re-write (measured: $0.38 on a
//! one-word reply, see `docs/cache-economics.md`). Any incidental change to key
//! order, whitespace, or number formatting invalidates that cache silently — no
//! error, no warning, just a bill that goes up.
//!
//! So the rewrite is a *surgical string edit*, not a deserialise-and-reserialise
//! round trip. `serde_json` with `preserve_order` would keep key order, but it would
//! still normalise whitespace, re-format numbers (`1.0` → `1.0`, but `1e3` → `1000`),
//! and re-escape strings. Editing the bytes in place avoids all of that by
//! construction rather than by hoping the serialiser is faithful.

use coderoute_core::{Error, Result};

/// Result of rewriting the model field.
#[derive(Clone, Debug, PartialEq)]
pub struct RewriteOutcome {
    /// The body to send upstream.
    pub body: Vec<u8>,
    /// The model value that was replaced.
    pub previous_model: String,
    /// True when only the model field changed and every other byte is identical.
    ///
    /// False means a fallback path re-serialised the body, and the upstream prefix
    /// cache may miss. Recorded on the decision so a cache-rate collapse can be
    /// attributed rather than guessed at.
    pub byte_preserving: bool,
}

/// Replace the top-level `"model"` value, leaving all other bytes untouched.
///
/// Scans for the first top-level `"model"` key rather than parsing the document.
/// Nested `"model"` keys — inside a message, a tool result, or a metadata blob — must
/// not be touched, so the scan tracks brace/bracket depth and string state.
pub fn rewrite_model(body: &[u8], new_model: &str) -> Result<RewriteOutcome> {
    let Some(span) = find_top_level_model_value(body) else {
        return Err(Error::MalformedRequest {
            dialect: "openai_chat",
            detail: "no top-level \"model\" field to rewrite".into(),
        });
    };

    let previous_raw = &body[span.value_start..span.value_end];
    let previous_model =
        serde_json::from_slice::<String>(previous_raw).map_err(|e| Error::MalformedRequest {
            dialect: "openai_chat",
            detail: format!("model field is not a JSON string: {e}"),
        })?;

    // Encode through serde_json so that a model name containing a quote or a
    // backslash cannot break out of the string and corrupt the document.
    let encoded = serde_json::to_string(new_model)?;

    let mut out = Vec::with_capacity(body.len() + encoded.len());
    out.extend_from_slice(&body[..span.value_start]);
    out.extend_from_slice(encoded.as_bytes());
    out.extend_from_slice(&body[span.value_end..]);

    Ok(RewriteOutcome {
        body: out,
        previous_model,
        byte_preserving: true,
    })
}

struct ValueSpan {
    value_start: usize,
    value_end: usize,
}

/// Locate the value of the first top-level `"model"` key.
///
/// Hand-written rather than delegated to a parser because the whole point is to
/// avoid touching bytes we are not required to change.
fn find_top_level_model_value(body: &[u8]) -> Option<ValueSpan> {
    let mut depth: i32 = 0;
    let mut i = 0;

    while i < body.len() {
        match body[i] {
            b'"' => {
                let (start, end) = scan_string(body, i)?;
                // A key at depth 1 is a top-level field of the request object.
                if depth == 1 && &body[start + 1..end - 1] == b"model" {
                    let mut j = end;
                    // Skip whitespace and the colon.
                    while j < body.len() && (body[j].is_ascii_whitespace() || body[j] == b':') {
                        j += 1;
                    }
                    if j < body.len() && body[j] == b'"' {
                        let (vs, ve) = scan_string(body, j)?;
                        return Some(ValueSpan {
                            value_start: vs,
                            value_end: ve,
                        });
                    }
                    // `"model": null` or a non-string: not rewritable here.
                    return None;
                }
                i = end;
            }
            b'{' | b'[' => {
                depth += 1;
                i += 1;
            }
            b'}' | b']' => {
                depth -= 1;
                i += 1;
            }
            _ => i += 1,
        }
    }
    None
}

/// Scan a JSON string starting at `start` (which must be the opening quote).
/// Returns `(start, end)` where `end` is one past the closing quote.
fn scan_string(body: &[u8], start: usize) -> Option<(usize, usize)> {
    debug_assert_eq!(body[start], b'"');
    let mut i = start + 1;
    while i < body.len() {
        match body[i] {
            b'\\' => i += 2, // skip the escaped byte, including \" and \\
            b'"' => return Some((start, i + 1)),
            _ => i += 1,
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_model_value_changes() {
        let body = br#"{"model":"old","messages":[{"role":"user","content":"hi"}]}"#;
        let out = rewrite_model(body, "new").unwrap();

        assert_eq!(out.previous_model, "old");
        assert!(out.byte_preserving);
        assert_eq!(
            String::from_utf8(out.body).unwrap(),
            r#"{"model":"new","messages":[{"role":"user","content":"hi"}]}"#
        );
    }

    #[test]
    fn every_other_byte_survives_verbatim() {
        // The load-bearing property. Odd spacing, key order, and number formatting
        // must all be preserved or the upstream prefix cache misses.
        let body = br#"{  "messages" : [ {"role":"user","content":"x"} ] ,
  "model"  :  "old" ,
  "temperature": 0.70,
  "max_tokens": 1e3,
  "stream":true }"#;
        let out = rewrite_model(body, "new").unwrap();
        let text = String::from_utf8(out.body).unwrap();

        assert!(
            text.contains(r#""temperature": 0.70"#),
            "number reformatted"
        );
        assert!(text.contains(r#""max_tokens": 1e3"#), "exponent normalised");
        assert!(text.contains("  \"messages\" : ["), "whitespace changed");
        assert!(text.contains(r#""model"  :  "new""#));

        // Length changes by exactly the difference in the model literal.
        let expected_delta = "new".len() as isize - "old".len() as isize;
        assert_eq!(
            text.len() as isize - body.len() as isize,
            expected_delta,
            "no bytes changed beyond the model value"
        );
    }

    #[test]
    fn a_nested_model_key_is_not_touched() {
        // A message, tool result, or metadata blob may legitimately contain the word
        // "model" as a key. Rewriting it would corrupt the conversation.
        let body = br#"{"messages":[{"role":"user","content":"{\"model\":\"inner\"}"},{"role":"tool","model":"nested"}],"model":"top"}"#;
        let out = rewrite_model(body, "chosen").unwrap();
        let text = String::from_utf8(out.body).unwrap();

        assert_eq!(out.previous_model, "top");
        assert!(
            text.contains(r#""model":"nested""#),
            "nested key was rewritten"
        );
        assert!(
            text.contains(r#"\"model\":\"inner\""#),
            "escaped content changed"
        );
        assert!(text.ends_with(r#""model":"chosen"}"#));
    }

    #[test]
    fn model_first_or_last_both_work() {
        for body in [
            br#"{"model":"old","stream":false}"#.as_slice(),
            br#"{"stream":false,"model":"old"}"#.as_slice(),
        ] {
            let out = rewrite_model(body, "new").unwrap();
            assert_eq!(out.previous_model, "old");
            assert!(String::from_utf8(out.body).unwrap().contains(r#""new""#));
        }
    }

    #[test]
    fn escapes_in_the_old_value_are_handled() {
        let body = br#"{"model":"we\"ird\\name","stream":false}"#;
        let out = rewrite_model(body, "clean").unwrap();
        assert_eq!(out.previous_model, r#"we"ird\name"#);
        assert_eq!(
            String::from_utf8(out.body).unwrap(),
            r#"{"model":"clean","stream":false}"#
        );
    }

    #[test]
    fn a_model_name_needing_escapes_is_encoded_safely() {
        // A name with a quote must not break out of the string and corrupt the doc.
        let body = br#"{"model":"old"}"#;
        let out = rewrite_model(body, r#"we"ird"#).unwrap();
        let text = String::from_utf8(out.body).unwrap();

        assert_eq!(text, r#"{"model":"we\"ird"}"#);
        let parsed: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(parsed["model"], r#"we"ird"#);
    }

    #[test]
    fn unicode_in_the_body_is_preserved_byte_for_byte() {
        let body =
            r#"{"model":"old","messages":[{"role":"user","content":"héllo 世界 🎉"}]}"#.as_bytes();
        let out = rewrite_model(body, "new").unwrap();
        let text = String::from_utf8(out.body).unwrap();
        assert!(text.contains("héllo 世界 🎉"));
    }

    #[test]
    fn a_missing_model_field_is_an_error_not_a_silent_pass() {
        // Forwarding a body with no model would let the upstream pick one, which is
        // the opposite of a routing decision.
        let err = rewrite_model(br#"{"messages":[]}"#, "new").unwrap_err();
        assert!(err.to_string().contains("model"), "got: {err}");
    }

    #[test]
    fn a_non_string_model_is_refused() {
        assert!(rewrite_model(br#"{"model":null}"#, "new").is_err());
        assert!(rewrite_model(br#"{"model":42}"#, "new").is_err());
    }

    #[test]
    fn a_model_key_only_inside_an_array_is_not_top_level() {
        // Depth tracking must not be fooled by an array of objects appearing before
        // the real top-level field.
        let body = br#"{"tools":[{"model":"decoy"}],"model":"real"}"#;
        let out = rewrite_model(body, "new").unwrap();
        assert_eq!(out.previous_model, "real");
        assert!(String::from_utf8(out.body).unwrap().contains(r#""decoy""#));
    }

    #[test]
    fn rewriting_is_idempotent_and_stable() {
        // Determinism matters as much as correctness: two turns of one session must
        // produce byte-identical prefixes or the cache misses.
        let body = br#"{"model":"a","messages":[{"role":"user","content":"x"}]}"#;
        let once = rewrite_model(body, "target").unwrap().body;
        let twice = rewrite_model(&once, "target").unwrap().body;
        assert_eq!(once, twice);
    }

    #[test]
    fn a_large_body_is_rewritten_without_reformatting() {
        // Approximates the measured 103KB Claude Code request: the prefix must
        // survive intact or the whole cache argument collapses.
        let filler = "x".repeat(100_000);
        let body = format!(
            r#"{{"model":"old","system":"{filler}","messages":[{{"role":"user","content":"go"}}]}}"#
        );
        let out = rewrite_model(body.as_bytes(), "new").unwrap();
        let text = String::from_utf8(out.body).unwrap();

        assert!(text.contains(&filler));
        assert_eq!(
            text.len(),
            body.len(),
            "only the 3-char model value changed"
        );
    }
}
