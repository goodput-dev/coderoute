//! Response-quality signals coderoute can observe for itself.
//!
//! ## Why this exists
//!
//! The routing objective is `E[cost | m] / P̂(success | features, m)`. With the OpenRouter
//! catalogue priced, the numerator is real. The denominator was `1.0` for every model — so
//! `cheapest-known` would select a model **200× cheaper regardless of whether it can do the job**,
//! and a model that fails is infinitely more expensive per accepted patch than one that succeeds.
//! That is not merely suboptimal; it is actively worse than not routing.
//!
//! ## What this is, and what it is not
//!
//! Task success lives in the *harness* — tokenworm's verifier decides whether a patch is accepted,
//! and coderoute never sees that. So this does not measure task success and must not be described as
//! if it does.
//!
//! What coderoute can see is whether a response was **structurally usable**: did the model emit a
//! tool call the harness can actually execute, or did it emit something the harness will reject
//! before any work happens? A model that malforms its tool-call arguments cannot complete an agentic
//! task at all, whatever its price.
//!
//! So this is a **capability floor, not a success predictor**. It answers "can this model
//! participate?" rather than "will this model succeed?". Folding it into the score fixes the
//! actively-harmful case — a cheap model that cannot form a tool call being preferred on price —
//! without pretending to solve the harder problem, which needs the labelled corpus.

use serde_json::Value;

/// Structural defects in one response.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Quality {
    /// A valid model response was observed on a request that offered tools.
    ///
    /// Kept explicit so a tool-free chat turn, an error body, or an unassessable stream does not
    /// enter the denominator of the decline rate.
    pub tools_offered: bool,
    /// Tool calls the model emitted.
    pub tool_calls: u32,
    /// Of those, how many a harness could not execute.
    pub malformed_tool_calls: u32,
    /// The response was cut off by the output limit rather than finishing.
    ///
    /// Not a model defect on its own — the caller may simply have reserved too little — but a model
    /// that habitually truncates is one whose answers arrive unusable.
    pub truncated: bool,
    /// Tools were offered and the model called none.
    ///
    /// Observed live and initially invisible: `deepseek-v4-flash`, asked outright to call
    /// `apply_patch`, answered in prose. The signal recorded `tool_calls: 0, malformed: 0` — which
    /// reads as **clean**, because declining to act is not malformation.
    ///
    /// Deliberately a separate field rather than folded into `malformed_tool_calls`. A single decline
    /// is legitimate: a model may reasonably answer in text, ask for clarification, or judge that no
    /// tool is needed. Counting one as a defect would invent a failure. But a model that *never*
    /// calls a tool when tools are offered cannot do agentic work at all, so the **rate** is
    /// informative where any single instance is not.
    pub declined_tools: bool,
}

impl Quality {
    /// Whether anything was unambiguously wrong.
    ///
    /// `declined_tools` is excluded: it is ambiguous in isolation and only means something in
    /// aggregate, so treating one decline as a defect here would misreport a legitimate answer.
    pub fn is_clean(&self) -> bool {
        self.malformed_tool_calls == 0 && !self.truncated
    }
}

/// Inspect a non-streaming OpenAI-shaped response.
///
/// Deliberately conservative: only defects that are unambiguous from the response alone are
/// counted. A signal that fires on healthy output would penalise a working model, and since this
/// feeds model selection that is worse than measuring nothing.
pub fn inspect(body: &[u8], tools_offered: bool) -> Quality {
    let Ok(v) = serde_json::from_slice::<Value>(body) else {
        // An unparseable body is not attributed to the model. It could be a truncated transfer, a
        // gateway error page, or our own bug, and guessing would put a defect on a model that may
        // have answered perfectly.
        return Quality::default();
    };
    let Some(choices) = v.get("choices").and_then(Value::as_array) else {
        return Quality::default();
    };

    let mut q = Quality {
        tools_offered: tools_offered && !choices.is_empty(),
        ..Quality::default()
    };
    for choice in choices {
        if choice.get("finish_reason").and_then(Value::as_str) == Some("length") {
            q.truncated = true;
        }
        let Some(calls) = choice
            .get("message")
            .and_then(|m| m.get("tool_calls"))
            .and_then(Value::as_array)
        else {
            continue;
        };
        for call in calls {
            q.tool_calls += 1;
            if !tool_call_is_executable(call) {
                q.malformed_tool_calls += 1;
            }
        }
    }
    q.declined_tools = q.tools_offered && q.tool_calls == 0;
    q
}

/// Whether a harness could actually execute this tool call.
///
/// Three ways it cannot, each observed in practice from weaker models:
///
/// * no function name — there is nothing to dispatch to;
/// * `arguments` that is not valid JSON — the single most common failure, because the field is a
///   JSON string *containing* JSON and models routinely emit a truncated or unescaped object;
/// * `arguments` that parses but is not an object — a bare string or array cannot be bound to named
///   parameters.
fn tool_call_is_executable(call: &Value) -> bool {
    let Some(function) = call.get("function") else {
        return false;
    };
    let has_name = function
        .get("name")
        .and_then(Value::as_str)
        .is_some_and(|n| !n.trim().is_empty());
    if !has_name {
        return false;
    }

    match function.get("arguments") {
        // Absent or empty is legitimate: a zero-argument tool.
        None => true,
        Some(Value::String(s)) if s.trim().is_empty() => true,
        Some(Value::String(s)) => {
            matches!(serde_json::from_str::<Value>(s), Ok(Value::Object(_)))
        }
        // Already an object — some providers send it unstringified.
        Some(Value::Object(_)) => true,
        // Anything else cannot be bound to named parameters.
        Some(_) => false,
    }
}

/// Most bytes of tool-call arguments retained while assessing a stream.
///
/// Generous — a large edit payload is legitimately tens of kilobytes — and bounded, because the
/// point of the streaming path is that memory does not grow with what the upstream chooses to send.
const ARGUMENT_BUDGET: usize = 256 * 1024;

/// Most tool calls tracked in one response.
const MAX_TRACKED_CALLS: usize = 64;

/// Accumulates tool-call arguments across SSE chunks to assess a streamed response.
///
/// Buffering raw stream bytes is the wrong shape for this. Tool-call `arguments` arrive as *deltas*
/// — `"{\"city\""` in one chunk, `":\"Paris\"}"` in the next — so a bounded tail of the raw
/// stream may hold the second half of an argument and none of the first, and would then report a
/// perfectly good call as malformed. What has to be accumulated is the arguments themselves, which
/// is bounded by tool-call payload rather than by stream length.
#[derive(Default)]
pub struct StreamQuality {
    /// A chunk may end mid-line; the remainder waits here for the next one.
    partial: String,
    calls: std::collections::BTreeMap<u64, Accumulating>,
    truncated: bool,
    /// At least one SSE event carried a model choice. Usage-only events and framing noise do not
    /// establish that the model had an opportunity to call an offered tool.
    saw_model_output: bool,
    /// Our own limits were hit, so the response is **not assessable**.
    ///
    /// Kept distinct from "malformed" because truncating the arguments ourselves and then failing to
    /// parse them would blame the model for our bound — inventing a defect and, since this feeds
    /// model selection, penalising a model that did nothing wrong.
    over_budget: bool,
    /// The upstream stream ended with a transport error. Partial model output cannot establish a
    /// decline: the tool call may simply have been in the part that never arrived.
    interrupted: bool,
    spent: usize,
}

#[derive(Default)]
struct Accumulating {
    name: String,
    arguments: String,
}

impl StreamQuality {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed one relayed chunk.
    pub fn push(&mut self, chunk: &[u8]) {
        // Lossy is right here: this is an observation path, and a malformed byte sequence must not
        // stop the relay or panic. A mangled character can at worst make one argument unparseable,
        // which the budget guard already covers.
        self.partial.push_str(&String::from_utf8_lossy(chunk));

        // Process only complete lines; keep any trailing fragment for the next chunk.
        while let Some(newline) = self.partial.find('\n') {
            let line: String = self.partial.drain(..=newline).collect();
            self.consume_line(line.trim_end());
        }
        // A pathological stream with no newlines at all must not grow this unboundedly.
        if self.partial.len() > ARGUMENT_BUDGET {
            self.over_budget = true;
            self.partial.clear();
        }
    }

    /// Mark a stream whose transport failed before a clean end.
    pub fn interrupt(&mut self) {
        self.interrupted = true;
    }

    fn consume_line(&mut self, line: &str) {
        let Some(data) = line.strip_prefix("data:") else {
            return;
        };
        let data = data.trim();
        if data.is_empty() || data == "[DONE]" {
            return;
        }
        let Ok(v) = serde_json::from_str::<Value>(data) else {
            return;
        };
        let Some(choices) = v.get("choices").and_then(Value::as_array) else {
            return;
        };
        self.saw_model_output |= !choices.is_empty();

        for choice in choices {
            if choice.get("finish_reason").and_then(Value::as_str) == Some("length") {
                self.truncated = true;
            }
            let deltas = choice
                .get("delta")
                .and_then(|d| d.get("tool_calls"))
                .and_then(Value::as_array);
            let Some(deltas) = deltas else { continue };

            for delta in deltas {
                // Index rather than id: the id appears only on the opening delta, while the index is
                // on every one, and it is what associates a fragment with the call it extends.
                let index = delta.get("index").and_then(Value::as_u64).unwrap_or(0);
                if self.calls.len() >= MAX_TRACKED_CALLS && !self.calls.contains_key(&index) {
                    self.over_budget = true;
                    continue;
                }
                let entry = self.calls.entry(index).or_default();

                if let Some(name) = delta
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
                {
                    entry.name.push_str(name);
                }
                if let Some(fragment) = delta
                    .get("function")
                    .and_then(|f| f.get("arguments"))
                    .and_then(Value::as_str)
                {
                    if self.spent + fragment.len() > ARGUMENT_BUDGET {
                        self.over_budget = true;
                        continue;
                    }
                    self.spent += fragment.len();
                    entry.arguments.push_str(fragment);
                }
            }
        }
    }

    /// Assess what was accumulated.
    ///
    /// Returns `None` when the response is not assessable — our own limits were hit, so any verdict
    /// would be about our bounds rather than the model's output.
    pub fn finish(mut self, tools_offered: bool) -> Option<Quality> {
        if self.over_budget || self.interrupted {
            return None;
        }
        // SSE normally ends lines with `\n`, but TCP closure after a complete final event need not.
        // The translation path already consumes this tail, so the observer must not silently see less
        // than the client. An incomplete JSON tail remains ignored by `consume_line`.
        if !self.partial.is_empty() {
            let tail = std::mem::take(&mut self.partial);
            self.consume_line(tail.trim_end());
        }
        if self.over_budget {
            return None;
        }
        let mut q = Quality {
            truncated: self.truncated,
            tools_offered: tools_offered && self.saw_model_output,
            ..Quality::default()
        };
        for (_, call) in self.calls {
            q.tool_calls += 1;
            let executable = !call.name.trim().is_empty()
                && (call.arguments.trim().is_empty()
                    || matches!(
                        serde_json::from_str::<Value>(&call.arguments),
                        Ok(Value::Object(_))
                    ));
            if !executable {
                q.malformed_tool_calls += 1;
            }
        }
        q.declined_tools = q.tools_offered && q.tool_calls == 0;
        Some(q)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn body(v: Value) -> Vec<u8> {
        serde_json::to_vec(&v).unwrap()
    }

    #[test]
    fn a_well_formed_tool_call_is_clean() {
        let q = inspect(
            &body(json!({"choices":[{"finish_reason":"tool_calls","message":{
                "tool_calls":[{"id":"c1","function":{"name":"read","arguments":"{\"path\":\"a.rs\"}"}}]
            }}]})),
            true,
        );
        assert_eq!(q.tool_calls, 1);
        assert_eq!(q.malformed_tool_calls, 0);
        assert!(q.is_clean());
    }

    #[test]
    fn arguments_that_are_not_valid_json_are_malformed() {
        // The most common failure from weaker models: `arguments` is a JSON string *containing*
        // JSON, and a truncated or unescaped object leaves the harness nothing to execute.
        let q = inspect(
            &body(json!({"choices":[{"message":{
                "tool_calls":[{"function":{"name":"read","arguments":"{\"path\": \"a.rs"}}]
            }}]})),
            true,
        );
        assert_eq!(q.malformed_tool_calls, 1);
        assert!(!q.is_clean());
    }

    #[test]
    fn a_tool_call_with_no_name_is_malformed() {
        let q = inspect(
            &body(json!({"choices":[{"message":{
                "tool_calls":[{"function":{"arguments":"{}"}}]
            }}]})),
            true,
        );
        assert_eq!(q.malformed_tool_calls, 1);
    }

    #[test]
    fn arguments_that_parse_to_a_non_object_are_malformed() {
        // A bare string or array cannot be bound to named parameters.
        for args in ["\"just a string\"", "[1,2,3]", "42"] {
            let q = inspect(
                &body(json!({"choices":[{"message":{
                    "tool_calls":[{"function":{"name":"read","arguments":args}}]
                }}]})),
                true,
            );
            assert_eq!(
                q.malformed_tool_calls, 1,
                "args {args} should not be executable"
            );
        }
    }

    #[test]
    fn a_zero_argument_tool_is_not_malformed() {
        // Absent or empty arguments are legitimate, and counting them would penalise every model
        // that calls a no-parameter tool.
        for args in [None, Some(""), Some("  ")] {
            let call = match args {
                None => json!({"function":{"name":"list"}}),
                Some(a) => json!({"function":{"name":"list","arguments":a}}),
            };
            let q = inspect(
                &body(json!({"choices":[{"message":{"tool_calls":[call]}}]})),
                true,
            );
            assert_eq!(q.malformed_tool_calls, 0, "args {args:?} is legitimate");
        }
    }

    #[test]
    fn an_unstringified_arguments_object_is_accepted() {
        // Some providers send it as an object rather than a JSON string. Rejecting that would
        // report a defect against a model whose output is perfectly usable.
        let q = inspect(
            &body(json!({"choices":[{"message":{
                "tool_calls":[{"function":{"name":"read","arguments":{"path":"a.rs"}}}]
            }}]})),
            true,
        );
        assert_eq!(q.malformed_tool_calls, 0);
    }

    #[test]
    fn truncation_is_recorded_separately_from_malformation() {
        // Different causes: truncation may be the caller reserving too little output, whereas a
        // malformed call is the model's own doing. Merging them would misattribute one to the other.
        let q = inspect(
            &body(json!({"choices":[{"finish_reason":"length","message":{
                "content":"partial answer"
            }}]})),
            true,
        );
        assert!(q.truncated);
        assert_eq!(q.malformed_tool_calls, 0);
        assert!(!q.is_clean());
    }

    #[test]
    fn an_unparseable_body_blames_nobody() {
        // It could be a truncated transfer, a gateway error page, or our own bug. Attributing a
        // defect would penalise a model that may have answered perfectly — and this feeds model
        // selection, so a false signal is worse than no signal.
        assert_eq!(
            inspect(b"<html>502 Bad Gateway</html>", false),
            Quality::default()
        );
        assert_eq!(inspect(b"", false), Quality::default());
    }

    #[test]
    fn a_plain_text_response_is_clean() {
        let q = inspect(
            &body(json!({"choices":[{"finish_reason":"stop","message":{
                "content":"here is the answer"
            }}]})),
            true,
        );
        assert!(q.is_clean());
        assert_eq!(q.tool_calls, 0);
    }

    #[test]
    fn several_calls_are_counted_individually() {
        let q = inspect(
            &body(json!({"choices":[{"message":{"tool_calls":[
                {"function":{"name":"a","arguments":"{}"}},
                {"function":{"name":"b","arguments":"{broken"}},
                {"function":{"name":"c","arguments":"{\"x\":1}"}}
            ]}}]})),
            true,
        );
        assert_eq!(q.tool_calls, 3);
        assert_eq!(q.malformed_tool_calls, 1);
    }
    // --- streamed responses ---------------------------------------------------

    fn feed(chunks: &[&str]) -> Option<Quality> {
        let mut q = StreamQuality::new();
        for c in chunks {
            q.push(c.as_bytes());
        }
        q.finish(false)
    }

    #[test]
    fn arguments_split_across_chunks_reassemble() {
        // The case that made a tail buffer the wrong tool. Each fragment alone is invalid JSON;
        // only the concatenation parses, so assessing a bounded tail of the raw stream would report
        // a perfectly good call as malformed.
        let q = feed(&[
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"get_weather","arguments":""}}]}}]}"#,
            "\n",
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"city\""}}]}}]}"#,
            "\n",
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":":\"Paris\"}"}}]}}]}"#,
            "\n",
            "data: [DONE]\n",
        ])
        .expect("assessable");
        assert_eq!(q.tool_calls, 1);
        assert_eq!(
            q.malformed_tool_calls, 0,
            "the fragments concatenate to valid JSON"
        );
    }

    #[test]
    fn a_chunk_boundary_mid_line_does_not_lose_the_line() {
        // TCP does not respect line boundaries. Dropping a split line would silently lose whichever
        // tool call it carried.
        let whole = r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"f","arguments":"{\"a\":1}"}}]}}]}"# .to_owned() + "\n";
        let split = whole.len() / 2;
        let q = feed(&[&whole[..split], &whole[split..]]).expect("assessable");
        assert_eq!(q.tool_calls, 1);
        assert_eq!(q.malformed_tool_calls, 0);
    }

    #[test]
    fn a_genuinely_broken_streamed_argument_is_caught() {
        let q = feed(&[
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"f","arguments":"{\"a\":"}}]}}]}"#,
            "\ndata: [DONE]\n",
        ])
        .expect("assessable");
        assert_eq!(q.malformed_tool_calls, 1, "the stream ended mid-object");
    }

    #[test]
    fn parallel_tool_calls_are_tracked_by_index() {
        // Index rather than id: the id appears only on the opening delta, while the index is on
        // every one. Keying on anything else would merge two calls into one.
        let q = feed(&[
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"a","arguments":"{\"x\""}}]}}]}"#,
            "\n",
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":1,"function":{"name":"b","arguments":"{\"y\""}}]}}]}"#,
            "\n",
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":":1}"}}]}}]}"#,
            "\n",
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":1,"function":{"arguments":":2}"}}]}}]}"#,
            "\ndata: [DONE]\n",
        ])
        .expect("assessable");
        assert_eq!(q.tool_calls, 2, "interleaved deltas must not merge");
        assert_eq!(q.malformed_tool_calls, 0);
    }

    #[test]
    fn exceeding_our_own_budget_reports_not_assessable() {
        // The distinction that matters most here. Truncating the arguments ourselves and then
        // failing to parse them would invent a defect and penalise a model that did nothing wrong —
        // and this feeds model selection.
        let mut q = StreamQuality::new();
        let huge = "x".repeat(ARGUMENT_BUDGET / 4);
        for _ in 0..8 {
            let line = format!(
                r#"data: {{"choices":[{{"delta":{{"tool_calls":[{{"index":0,"function":{{"name":"f","arguments":"{huge}"}}}}]}}}}]}}"#
            );
            q.push(line.as_bytes());
            q.push(b"\n");
        }
        assert!(
            q.finish(false).is_none(),
            "over our budget must be `None`, not a fabricated malformation"
        );
    }

    #[test]
    fn too_many_calls_reports_not_assessable() {
        let mut q = StreamQuality::new();
        for i in 0..(MAX_TRACKED_CALLS + 5) {
            let line = format!(
                r#"data: {{"choices":[{{"delta":{{"tool_calls":[{{"index":{i},"function":{{"name":"f","arguments":"{{}}"}}}}]}}}}]}}"#
            );
            q.push(line.as_bytes());
            q.push(b"\n");
        }
        assert!(q.finish(false).is_none());
    }

    #[test]
    fn a_stream_with_no_newlines_cannot_grow_unboundedly() {
        // A pathological upstream sending one enormous unterminated line must not exhaust memory.
        let mut q = StreamQuality::new();
        for _ in 0..40 {
            q.push(&vec![b'x'; ARGUMENT_BUDGET / 8]);
        }
        assert!(
            q.finish(false).is_none(),
            "and it degrades to not-assessable"
        );
    }

    #[test]
    fn streamed_truncation_is_detected() {
        let q = feed(&[
            r#"data: {"choices":[{"delta":{"content":"partial"},"finish_reason":"length"}]}"#,
            "\ndata: [DONE]\n",
        ])
        .expect("assessable");
        assert!(q.truncated);
    }

    #[test]
    fn a_plain_text_stream_is_clean() {
        let q = feed(&[
            r#"data: {"choices":[{"delta":{"content":"hello"}}]}"#,
            "\n",
            r#"data: {"choices":[{"delta":{},"finish_reason":"stop"}]}"#,
            "\ndata: [DONE]\n",
        ])
        .expect("assessable");
        assert!(q.is_clean());
        assert_eq!(q.tool_calls, 0);
    }

    #[test]
    fn non_sse_noise_is_ignored() {
        // Comments, blank lines and event: lines are all legitimate SSE framing.
        let q = feed(&[": keep-alive\n\n", "event: ping\n", "data: [DONE]\n"]).expect("assessable");
        assert_eq!(q.tool_calls, 0);
        assert!(q.is_clean());
    }

    #[test]
    fn declining_to_call_an_offered_tool_is_recorded_separately() {
        // Observed live and initially invisible: deepseek-v4-flash, asked outright to call
        // `apply_patch`, answered in prose. The signal read `tool_calls: 0, malformed: 0` — which
        // presents as CLEAN, because declining to act is not malformation.
        let prose = body(json!({"choices":[{"finish_reason":"stop","message":{
            "content":"You should change range(a,b) to range(a,b+1)."
        }}]}));

        let with_tools = inspect(&prose, true);
        assert!(
            with_tools.declined_tools,
            "tools were offered and none was called"
        );
        assert_eq!(
            with_tools.malformed_tool_calls, 0,
            "declining is not malforming"
        );
        assert!(
            with_tools.is_clean(),
            "and one decline must not read as a defect — a model may legitimately answer in text, \
             ask for clarification, or judge no tool is needed. Only the RATE is informative."
        );

        let without_tools = inspect(&prose, false);
        assert!(
            !without_tools.declined_tools,
            "no tools offered means there was nothing to decline"
        );
    }

    #[test]
    fn calling_a_tool_is_not_a_decline() {
        let called = body(json!({"choices":[{"message":{
            "tool_calls":[{"function":{"name":"f","arguments":"{}"}}]
        }}]}));
        assert!(!inspect(&called, true).declined_tools);
    }

    #[test]
    fn streamed_declines_require_both_tools_and_model_output() {
        let prose = [
            r#"data: {"choices":[{"delta":{"content":"I would answer in prose"}}]}"#,
            "\ndata: [DONE]\n",
        ];
        let mut offered = StreamQuality::new();
        for chunk in prose {
            offered.push(chunk.as_bytes());
        }
        let q = offered.finish(true).expect("assessable model output");
        assert!(q.tools_offered);
        assert!(q.declined_tools);

        let mut framing_only = StreamQuality::new();
        framing_only.push(b": keep-alive\n\ndata: [DONE]\n");
        let q = framing_only.finish(true).expect("bounded framing");
        assert!(!q.tools_offered, "framing is not a model opportunity");
        assert!(!q.declined_tools);
    }

    #[test]
    fn an_interrupted_stream_cannot_be_called_a_decline() {
        let mut q = StreamQuality::new();
        q.push(br#"data: {"choices":[{"delta":{"content":"partial"}}]}"#);
        q.push(b"\n");
        q.interrupt();
        assert!(
            q.finish(true).is_none(),
            "the missing tail may have contained the tool call"
        );
    }

    #[test]
    fn a_complete_final_event_does_not_require_a_trailing_newline() {
        let mut q = StreamQuality::new();
        q.push(br#"data: {"choices":[{"delta":{"content":"prose"}}]}"#);
        let q = q.finish(true).expect("complete event is assessable");
        assert!(q.declined_tools);
    }
}
