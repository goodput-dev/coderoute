//! Extracting an agent's trajectory from a request body.
//!
//! Harnesses send the full conversation on every turn, so the trajectory is read out of the
//! request rather than tracked across requests. That is both simpler and more robust: there
//! is no cross-request state to desynchronise, and a restarted proxy loses nothing.
//!
//! ## Normalisation is the load-bearing part
//!
//! A step is identified by hashing its tool name, arguments and result. Done naively that
//! detector never fires, because real tool results carry per-run noise — a timestamp, a
//! duration, a temp path, a process id — so two byte-different results describing the
//! *same* failure hash differently and the loop stays invisible.
//!
//! So results are normalised before hashing: numbers, hex blobs and absolute paths collapse
//! to placeholders. This is the tier-2 structural work `docs/fingerprinting.md` describes,
//! applied to the smallest surface that needs it.
//!
//! Normalising too aggressively is the opposite failure: collapse enough and two genuinely
//! different errors look identical, which invents loops that are not there. Every rule here
//! is therefore narrow and individually justified.

use coderoute_core::{Dialect, PrefixHash};
use serde_json::Value;

/// One tool invocation and its outcome.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Step {
    pub tool: String,
    /// Hash of the arguments, verbatim. Arguments are the agent's own output and carry no
    /// per-run noise, so they are not normalised — and normalising them would merge
    /// genuinely different calls.
    pub args: PrefixHash,
    /// Hash of the result after normalisation. `None` when the call has no result yet, which
    /// is the final assistant turn of a request in flight.
    pub result: Option<PrefixHash>,
    /// Whether the result looks like a failure. Drives the patch/error-cycle detector.
    pub failed: bool,
}

impl Step {
    /// Identity for repetition purposes: the same tool called the same way.
    pub fn action(&self) -> (&str, PrefixHash) {
        (self.tool.as_str(), self.args)
    }
}

/// The trajectory read from one request.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Trajectory {
    pub steps: Vec<Step>,
}

impl Trajectory {
    /// The last `n` steps, which is the window a detector examines.
    pub fn tail(&self, n: usize) -> &[Step] {
        let start = self.steps.len().saturating_sub(n);
        &self.steps[start..]
    }
}

/// Read the trajectory from a parsed request.
///
/// Handles both dialects because the two spell a tool exchange differently: OpenAI uses an
/// assistant `tool_calls` array answered by `role: "tool"` messages, Anthropic uses
/// `tool_use` content blocks answered by `tool_result` blocks.
pub fn extract(request: &Value, dialect: Dialect) -> Trajectory {
    let Some(messages) = request.get("messages").and_then(Value::as_array) else {
        return Trajectory::default();
    };

    // Calls indexed by their id, so a result arriving in a later message can be attached to
    // the call it answers. Order is preserved separately: a map alone would lose it, and
    // order is what an oscillation detector needs.
    let mut steps: Vec<Step> = Vec::new();
    let mut by_id: std::collections::HashMap<String, usize> = std::collections::HashMap::new();

    for message in messages {
        match dialect {
            Dialect::AnthropicMessages => {
                collect_anthropic(message, &mut steps, &mut by_id);
            }
            _ => collect_openai(message, &mut steps, &mut by_id),
        }
    }

    Trajectory { steps }
}

fn collect_openai(
    message: &Value,
    steps: &mut Vec<Step>,
    by_id: &mut std::collections::HashMap<String, usize>,
) {
    if let Some(calls) = message.get("tool_calls").and_then(Value::as_array) {
        for call in calls {
            let function = call.get("function");
            let tool = function
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let args = function
                .and_then(|f| f.get("arguments"))
                .map(canonical)
                .unwrap_or_default();
            if let Some(id) = call.get("id").and_then(Value::as_str) {
                by_id.insert(id.to_owned(), steps.len());
            }
            steps.push(Step {
                tool,
                args: PrefixHash::of(args.as_bytes()),
                result: None,
                failed: false,
            });
        }
    }

    if message.get("role").and_then(Value::as_str) == Some("tool") {
        let body = message.get("content").map(canonical).unwrap_or_default();
        let id = message.get("tool_call_id").and_then(Value::as_str);
        attach(steps, by_id, id, &body);
    }
}

fn collect_anthropic(
    message: &Value,
    steps: &mut Vec<Step>,
    by_id: &mut std::collections::HashMap<String, usize>,
) {
    let Some(blocks) = message.get("content").and_then(Value::as_array) else {
        return;
    };
    for block in blocks {
        match block.get("type").and_then(Value::as_str) {
            Some("tool_use") => {
                let tool = block
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let args = block.get("input").map(canonical).unwrap_or_default();
                if let Some(id) = block.get("id").and_then(Value::as_str) {
                    by_id.insert(id.to_owned(), steps.len());
                }
                steps.push(Step {
                    tool,
                    args: PrefixHash::of(args.as_bytes()),
                    result: None,
                    failed: false,
                });
            }
            Some("tool_result") => {
                let body = block.get("content").map(canonical).unwrap_or_default();
                let id = block.get("tool_use_id").and_then(Value::as_str);
                // Anthropic marks failure explicitly, which is more reliable than reading
                // the text — so it is preferred where present.
                let explicit = block.get("is_error").and_then(Value::as_bool);
                let index = attach(steps, by_id, id, &body);
                if let (Some(i), Some(true)) = (index, explicit) {
                    steps[i].failed = true;
                }
            }
            _ => {}
        }
    }
}

/// Attach a result to the call it answers, returning that call's index.
///
/// Falls back to the most recent call still awaiting a result when the id is missing or
/// unknown. Dropping the result instead would make a genuine repeat-with-same-failure look
/// like a repeat-with-no-result, which reads as progress and hides the loop.
fn attach(
    steps: &mut [Step],
    by_id: &std::collections::HashMap<String, usize>,
    id: Option<&str>,
    body: &str,
) -> Option<usize> {
    let index = id
        .and_then(|i| by_id.get(i).copied())
        .or_else(|| steps.iter().rposition(|s| s.result.is_none()))?;
    let step = steps.get_mut(index)?;
    step.result = Some(PrefixHash::of(normalise(body).as_bytes()));
    step.failed = step.failed || looks_like_failure(body);
    Some(index)
}

/// Canonical form with object keys sorted, recursively.
///
/// The sort is the point. `serde_json` is built with `preserve_order` across this workspace —
/// load-bearing for cache determinism, so it cannot simply be turned off — which means a
/// parse-and-reserialise round trip preserves whatever order the input had. Two calls
/// differing only in key order would then hash differently and a repeat would go unnoticed.
fn canonical(v: &Value) -> String {
    // Tool arguments usually arrive as a JSON *string* on the OpenAI path and as an object on
    // the Anthropic one, so both are handled.
    let parsed: Value = match v {
        Value::String(s) => match serde_json::from_str(s) {
            Ok(inner) => inner,
            // Not JSON: an opaque argument string, compared verbatim.
            Err(_) => return s.clone(),
        },
        other => other.clone(),
    };
    let mut out = String::new();
    write_sorted(&parsed, &mut out);
    out
}

fn write_sorted(v: &Value, out: &mut String) {
    match v {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            out.push('{');
            for (i, k) in keys.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&serde_json::to_string(k).unwrap_or_default());
                out.push(':');
                write_sorted(&map[*k], out);
            }
            out.push('}');
        }
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                // Array order is *not* normalised: for a tool argument, order is meaning —
                // `["a.rs","b.rs"]` is a different call from `["b.rs","a.rs"]`.
                write_sorted(item, out);
            }
            out.push(']');
        }
        other => out.push_str(&other.to_string()),
    }
}

/// Collapse per-run noise so two results describing the same outcome hash the same.
///
/// Deliberately narrow. Each rule targets a specific kind of noise that would otherwise
/// make every result unique; anything broader risks merging genuinely different errors and
/// inventing loops.
pub fn normalise(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        let c = bytes[i] as char;

        // Absolute paths under a temp directory vary per run.
        if c == '/' && s[i..].starts_with("/tmp/") {
            while i < bytes.len() && !(bytes[i] as char).is_whitespace() {
                i += 1;
            }
            out.push_str("<TMPPATH>");
            continue;
        }

        if c.is_ascii_hexdigit() {
            let start = i;
            while i < bytes.len() && (bytes[i] as char).is_ascii_hexdigit() {
                i += 1;
            }
            let run = &s[start..i];
            let all_digits = run.bytes().all(|b| b.is_ascii_digit());

            // A long hex run is an identifier: commit sha, uuid, request id, temp suffix.
            if run.len() >= 8 && !all_digits {
                out.push_str("<HEX>");
                continue;
            }
            // A decimal fraction is a duration or a rate — `1.23s`, `0.47 MB/s`.
            if all_digits && i < bytes.len() && bytes[i] == b'.' {
                let mut j = i + 1;
                while j < bytes.len() && bytes[j].is_ascii_digit() {
                    j += 1;
                }
                if j > i + 1 {
                    out.push_str("<DUR>");
                    i = j;
                    continue;
                }
            }
            // A very long digit run is a timestamp or pid.
            if all_digits && run.len() >= 10 {
                out.push_str("<TS>");
                continue;
            }
            // Everything else is left ALONE, and this is the important case.
            //
            // Bare integers carry meaning: failure counts, exit codes, line numbers. An
            // earlier version collapsed them all to a placeholder, which made
            // `5 failed` / `3 failed` / `1 failed` normalise identically — erasing the
            // clearest possible signal of progress and flagging a run that was succeeding.
            // The recall corpus caught it. Erring here costs a little sensitivity when an
            // error drifts by a line number, which is the safe direction: a missed loop wastes
            // spend, a false positive kills a working run.
            out.push_str(run);
            continue;
        }

        out.push(c);
        i += 1;
    }
    out
}

/// Whether a tool result reads as a failure.
///
/// A heuristic over the result text, and only used by the error-cycle detector — never on
/// its own to call a loop. Being wrong here changes which detector fires, not whether the
/// run is interrupted.
pub fn looks_like_failure(s: &str) -> bool {
    const MARKERS: &[&str] = &[
        "error",
        "Error",
        "ERROR",
        "failed",
        "Failed",
        "FAILED",
        "panicked",
        "exception",
        "Traceback",
        "does not apply",
        "cannot",
        "No such file",
    ];
    MARKERS.iter().any(|m| s.contains(m))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn an_openai_tool_exchange_becomes_one_step() {
        let req = json!({ "messages": [
            { "role": "user", "content": "fix it" },
            { "role": "assistant", "tool_calls": [
                { "id": "c1", "function": { "name": "edit", "arguments": "{\"path\":\"a.rs\"}" } }
            ]},
            { "role": "tool", "tool_call_id": "c1", "content": "patch does not apply" }
        ]});
        let t = extract(&req, Dialect::OpenAiChat);
        assert_eq!(t.steps.len(), 1);
        assert_eq!(t.steps[0].tool, "edit");
        assert!(t.steps[0].result.is_some());
        assert!(t.steps[0].failed, "\"does not apply\" reads as a failure");
    }

    #[test]
    fn an_anthropic_tool_exchange_becomes_one_step() {
        let req = json!({ "messages": [
            { "role": "assistant", "content": [
                { "type": "tool_use", "id": "u1", "name": "edit", "input": { "path": "a.rs" } }
            ]},
            { "role": "user", "content": [
                { "type": "tool_result", "tool_use_id": "u1", "content": "ok", "is_error": false }
            ]}
        ]});
        let t = extract(&req, Dialect::AnthropicMessages);
        assert_eq!(t.steps.len(), 1);
        assert_eq!(t.steps[0].tool, "edit");
        assert!(!t.steps[0].failed);
    }

    #[test]
    fn anthropics_explicit_error_flag_is_honoured() {
        // More reliable than reading the text, so it must win where present.
        let req = json!({ "messages": [
            { "role": "assistant", "content": [
                { "type": "tool_use", "id": "u1", "name": "run", "input": {} }
            ]},
            { "role": "user", "content": [
                { "type": "tool_result", "tool_use_id": "u1", "content": "all good", "is_error": true }
            ]}
        ]});
        let t = extract(&req, Dialect::AnthropicMessages);
        assert!(
            t.steps[0].failed,
            "the flag says error even though the text does not"
        );
    }

    #[test]
    fn argument_key_order_does_not_change_the_action() {
        // Two calls that differ only in JSON key order are the same call. Treating them as
        // different would hide a repeat.
        let mk = |args: &str| {
            json!({ "messages": [{ "role": "assistant", "tool_calls": [
                { "id": "c", "function": { "name": "edit", "arguments": args } }
            ]}]})
        };
        let a = extract(&mk(r#"{"path":"a.rs","line":3}"#), Dialect::OpenAiChat);
        let b = extract(&mk(r#"{"line":3,"path":"a.rs"}"#), Dialect::OpenAiChat);
        assert_eq!(
            a.steps[0].args, b.steps[0].args,
            "preserve_order is on workspace-wide, so a parse round trip is not enough — the \
             keys must be sorted or a repeat goes unnoticed"
        );
    }

    #[test]
    fn argument_array_order_is_meaningful_and_preserved() {
        // The converse of sorting keys. For a tool argument, list order is meaning: editing
        // a.rs then b.rs is a different call from the reverse, and merging them would hide a
        // real difference.
        let mk = |args: &str| {
            json!({ "messages": [{ "role": "assistant", "tool_calls": [
                { "id": "c", "function": { "name": "edit", "arguments": args } }
            ]}]})
        };
        let a = extract(&mk(r#"{"files":["a.rs","b.rs"]}"#), Dialect::OpenAiChat);
        let b = extract(&mk(r#"{"files":["b.rs","a.rs"]}"#), Dialect::OpenAiChat);
        assert_ne!(a.steps[0].args, b.steps[0].args);
    }

    #[test]
    fn a_non_json_argument_string_is_compared_verbatim() {
        let mk = |args: &str| {
            json!({ "messages": [{ "role": "assistant", "tool_calls": [
                { "id": "c", "function": { "name": "sh", "arguments": args } }
            ]}]})
        };
        let a = extract(&mk("ls -la"), Dialect::OpenAiChat);
        let b = extract(&mk("ls -la"), Dialect::OpenAiChat);
        let c = extract(&mk("rm -rf"), Dialect::OpenAiChat);
        assert_eq!(a.steps[0].args, b.steps[0].args);
        assert_ne!(a.steps[0].args, c.steps[0].args);
    }

    #[test]
    fn per_run_noise_is_normalised_away() {
        // The load-bearing property. Without it every result is unique and the detector
        // never fires, however obvious the loop.
        let a = "test failed in 1.23s at /tmp/build-a1b2c3d4e5f6/main.rs:41";
        let b = "test failed in 4.56s at /tmp/build-99887766aabb/main.rs:41";
        assert_eq!(
            normalise(a),
            normalise(b),
            "the same failure reported with different timings and temp paths must hash the \
             same"
        );
    }

    #[test]
    fn a_changing_failure_count_survives_normalisation() {
        // The regression this guards. Collapsing bare integers made these three identical,
        // so a run whose failures were falling — success in progress — was flagged as a loop.
        let counts = ["5 failed", "3 failed", "1 failed"];
        let normalised: std::collections::HashSet<_> =
            counts.iter().map(|s| normalise(s)).collect();
        assert_eq!(
            normalised.len(),
            3,
            "a falling failure count is the clearest signal of progress and must not be \
             normalised away"
        );
    }

    #[test]
    fn timestamps_and_ids_are_still_collapsed() {
        // The noise that genuinely must go, or no result ever repeats.
        assert_eq!(normalise("at 1785813306"), normalise("at 1785813365"));
        assert_eq!(normalise("took 1.23s"), normalise("took 45.6s"));
        // Two different hex ids collapse together. They are not required to collapse to the
        // same placeholder as a long *digit* run, which classifies as a timestamp — nothing
        // needs a numeric id and a hex id to compare equal, only each to be stable.
        assert_eq!(normalise("sha a1b2c3d4e5f6"), normalise("sha ffeeddccbbaa"));
    }

    #[test]
    fn exit_codes_and_line_numbers_are_preserved() {
        // Short integers are meaning, not noise.
        assert_ne!(normalise("exit code 1"), normalise("exit code 2"));
        assert_ne!(normalise("main.rs:41"), normalise("main.rs:99"));
    }

    #[test]
    fn normalisation_still_distinguishes_different_errors() {
        // The opposite failure mode. Collapse too much and two genuinely different errors
        // look identical, which invents loops that are not there.
        assert_ne!(
            normalise("error: cannot find value `foo`"),
            normalise("error: mismatched types"),
        );
    }

    #[test]
    fn a_result_with_an_unknown_id_still_attaches() {
        // Dropping it would make a repeat-with-the-same-failure look like a repeat with no
        // result, which reads as progress and hides the loop.
        let req = json!({ "messages": [
            { "role": "assistant", "tool_calls": [
                { "id": "c1", "function": { "name": "run", "arguments": "{}" } }
            ]},
            { "role": "tool", "content": "boom: error" }
        ]});
        let t = extract(&req, Dialect::OpenAiChat);
        assert!(t.steps[0].result.is_some());
        assert!(t.steps[0].failed);
    }

    #[test]
    fn a_call_still_in_flight_has_no_result() {
        // The final assistant turn of a live request. `None` rather than an empty hash, so
        // "not answered yet" is distinguishable from "answered with nothing".
        let req = json!({ "messages": [
            { "role": "assistant", "tool_calls": [
                { "id": "c1", "function": { "name": "run", "arguments": "{}" } }
            ]}
        ]});
        let t = extract(&req, Dialect::OpenAiChat);
        assert_eq!(t.steps[0].result, None);
    }

    #[test]
    fn a_conversation_with_no_tools_yields_no_trajectory() {
        let req = json!({ "messages": [{ "role": "user", "content": "hello" }] });
        assert!(extract(&req, Dialect::OpenAiChat).steps.is_empty());
    }

    #[test]
    fn the_tail_is_bounded_by_the_window() {
        let mut t = Trajectory::default();
        for i in 0..20 {
            t.steps.push(Step {
                tool: format!("t{i}"),
                args: PrefixHash::of(b""),
                result: None,
                failed: false,
            });
        }
        assert_eq!(t.tail(5).len(), 5);
        assert_eq!(
            t.tail(100).len(),
            20,
            "a window larger than history is not an error"
        );
    }
}
