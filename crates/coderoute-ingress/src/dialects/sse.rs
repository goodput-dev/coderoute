//! Synthesise an Anthropic SSE event sequence from OpenAI streaming chunks.
//!
//! The hardest single piece of M3, because the two streams are shaped differently
//! rather than merely named differently:
//!
//! | | OpenAI chat | Anthropic Messages |
//! |---|---|---|
//! | event names | none | `message_start`, `content_block_*`, `message_delta`, `message_stop`, `ping` |
//! | structure | flat `delta` objects | explicitly opened and closed indexed blocks |
//! | terminator | `data: [DONE]` (not JSON) | `message_stop` |
//! | usage | final chunk, if at all | `message_start` **and** `message_delta` |
//!
//! The event names and the `ping` heartbeat were taken from a real captured Claude
//! Code response, not from the specification — `ping` in particular was not
//! anticipated, and a client that expects heartbeats on a long turn would otherwise
//! see an idle connection.
//!
//! ## The one unavoidable fidelity gap
//!
//! Anthropic reports `input_tokens` in `message_start`, which is the *first* event.
//! OpenAI reports `prompt_tokens` in the *last* chunk, if at all. There is no way to
//! have both: emitting `message_start` late would stall the stream until the turn
//! finished, defeating streaming entirely.
//!
//! So `message_start` carries the router's own estimate, and [`Synth::input_token_gap`]
//! records the difference once the real figure arrives. The estimate is labelled as
//! such rather than presented as authoritative, and the gap is a measurable quantity
//! rather than a silent inaccuracy.

use serde_json::{Value, json};

/// Incrementally converts OpenAI chunks into Anthropic events.
pub struct Synth {
    message_id: String,
    model: String,
    /// Estimated input tokens, used in `message_start` because the real figure has
    /// not arrived yet.
    estimated_input_tokens: u32,

    started: bool,
    /// Index of the currently open content block, if any.
    open_block: Option<usize>,
    /// Index of the `thinking` block, once opened.
    ///
    /// Separate from `open_block` because reasoning arrives on its own delta field and
    /// must land in its own Anthropic block — the two interleave in practice.
    thinking_block: Option<usize>,
    /// Index of the `text` block, once opened.
    ///
    /// Tracked separately for the same reason. Reusing whatever block happened to be
    /// open put text deltas inside the thinking block, so a client rendered the answer
    /// as reasoning — caught live, not by a unit test.
    text_block: Option<usize>,
    next_index: usize,
    /// OpenAI `tool_calls` index → the Anthropic block index it was opened as.
    tool_block: Vec<(u32, usize)>,

    output_tokens: u32,
    /// The upstream's reported prompt tokens, once it sends them.
    reported_input_tokens: Option<u32>,
    stop_reason: Value,
    finished: bool,
}

impl Synth {
    pub fn new(
        message_id: impl Into<String>,
        model: impl Into<String>,
        estimated_input_tokens: u32,
    ) -> Self {
        Self {
            message_id: message_id.into(),
            model: model.into(),
            estimated_input_tokens,
            started: false,
            open_block: None,
            thinking_block: None,
            text_block: None,
            next_index: 0,
            tool_block: Vec::new(),
            output_tokens: 0,
            reported_input_tokens: None,
            stop_reason: Value::Null,
            finished: false,
        }
    }

    /// Difference between the estimate sent in `message_start` and what the upstream
    /// actually reported. `None` until the upstream reports.
    ///
    /// Exists so the estimate's accuracy is measurable rather than assumed — it feeds
    /// `ModelCard::measured.tokenizer_expansion`, which is how preflight estimation
    /// self-corrects instead of drifting.
    pub fn input_token_gap(&self) -> Option<i64> {
        self.reported_input_tokens
            .map(|real| i64::from(real) - i64::from(self.estimated_input_tokens))
    }

    pub fn reported_input_tokens(&self) -> Option<u32> {
        self.reported_input_tokens
    }

    pub fn output_tokens(&self) -> u32 {
        self.output_tokens
    }

    /// Feed one raw SSE line, returning the Anthropic events it produces.
    ///
    /// Tolerant by design: an unparsable line is ignored rather than aborting the
    /// stream, because a client mid-turn is better served by a slightly lossy stream
    /// than by a truncated one.
    pub fn push_line(&mut self, line: &str) -> Vec<Event> {
        let line = line.strip_suffix('\r').unwrap_or(line);
        let Some(data) = line.strip_prefix("data:") else {
            return Vec::new();
        };
        let data = data.trim();

        if data.is_empty() {
            return Vec::new();
        }
        if data == "[DONE]" {
            return self.finish();
        }
        match serde_json::from_str::<Value>(data) {
            Ok(chunk) => self.push_chunk(&chunk),
            Err(_) => Vec::new(),
        }
    }

    /// Feed one parsed OpenAI chunk.
    pub fn push_chunk(&mut self, chunk: &Value) -> Vec<Event> {
        let mut out = Vec::new();

        if let Some(u) = chunk.get("usage").filter(|u| !u.is_null()) {
            if let Some(p) = u.get("prompt_tokens").and_then(Value::as_u64) {
                self.reported_input_tokens = Some(p as u32);
            }
            if let Some(c) = u.get("completion_tokens").and_then(Value::as_u64) {
                self.output_tokens = c as u32;
            }
        }

        if !self.started {
            self.started = true;
            out.push(self.message_start());
        }

        let Some(choice) = chunk
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|c| c.first())
        else {
            return out;
        };

        if let Some(delta) = choice.get("delta") {
            // Reasoning first. Ollama-served reasoning models put their chain of
            // thought in `delta.reasoning`, not `delta.content` — discovered live,
            // where a 64-token budget went entirely to reasoning and the stream
            // produced no content blocks at all. Dropping it would discard most of a
            // reasoning model's output.
            for key in ["reasoning", "reasoning_content"] {
                if let Some(r) = delta.get(key).and_then(Value::as_str) {
                    if !r.is_empty() {
                        out.extend(self.thinking_delta(r));
                    }
                }
            }
            // Text next: a chunk may carry both text and a tool call, and text
            // belongs to the earlier block.
            if let Some(text) = delta.get("content").and_then(Value::as_str) {
                if !text.is_empty() {
                    out.extend(self.text_delta(text));
                }
            }
            if let Some(calls) = delta.get("tool_calls").and_then(Value::as_array) {
                for call in calls {
                    out.extend(self.tool_delta(call));
                }
            }
        }

        if let Some(finish) = choice.get("finish_reason").and_then(Value::as_str) {
            self.stop_reason = super::anthropic::stop_reason(Some(finish));
        }

        out
    }

    /// Close the stream. Idempotent — a stream that both reports `finish_reason` and
    /// sends `[DONE]` must not emit `message_stop` twice.
    pub fn finish(&mut self) -> Vec<Event> {
        if self.finished {
            return Vec::new();
        }
        self.finished = true;

        let mut out = Vec::new();
        if !self.started {
            // A stream that produced nothing still needs a well-formed envelope, or a
            // client waits forever for events that will never arrive.
            self.started = true;
            out.push(self.message_start());
        }
        if let Some(index) = self.open_block.take() {
            out.push(Event::new(
                "content_block_stop",
                json!({
                    "type": "content_block_stop", "index": index
                }),
            ));
        }
        out.push(Event::new(
            "message_delta",
            json!({
                "type": "message_delta",
                "delta": { "stop_reason": self.stop_reason, "stop_sequence": Value::Null },
                "usage": { "output_tokens": self.output_tokens },
            }),
        ));
        out.push(Event::new(
            "message_stop",
            json!({ "type": "message_stop" }),
        ));
        out
    }

    /// A heartbeat. Anthropic sends these on long turns and the captured fixture
    /// confirmed it, so a client watching for liveness gets what it expects.
    pub fn ping() -> Event {
        Event::new("ping", json!({ "type": "ping" }))
    }

    fn message_start(&self) -> Event {
        Event::new(
            "message_start",
            json!({
                "type": "message_start",
                "message": {
                    "id": self.message_id,
                    "type": "message",
                    "role": "assistant",
                    "model": self.model,
                    "content": [],
                    "stop_reason": Value::Null,
                    "stop_sequence": Value::Null,
                    // An estimate: the upstream reports prompt tokens only at the end
                    // of the stream. See the module docs.
                    "usage": { "input_tokens": self.estimated_input_tokens, "output_tokens": 0 },
                },
            }),
        )
    }

    /// Emit a `thinking` block delta, opening the block on first use.
    ///
    /// Anthropic models reasoning as a first-class content block, so this is a real
    /// mapping rather than a workaround — a client that renders thinking gets it.
    fn thinking_delta(&mut self, text: &str) -> Vec<Event> {
        let mut out = Vec::new();
        let index = match self.thinking_block {
            Some(i) => {
                // Reasoning resumed after something else opened a block. Anthropic
                // blocks do not nest, so reopening is not possible — the delta is
                // dropped rather than corrupting the block indices.
                if self.open_block != Some(i) {
                    return out;
                }
                i
            }
            None => {
                if let Some(prev) = self.open_block.take() {
                    out.push(Event::new(
                        "content_block_stop",
                        json!({
                            "type": "content_block_stop", "index": prev
                        }),
                    ));
                }
                let i = self.next_index;
                self.next_index += 1;
                self.thinking_block = Some(i);
                self.open_block = Some(i);
                out.push(Event::new(
                    "content_block_start",
                    json!({
                        "type": "content_block_start",
                        "index": i,
                        "content_block": { "type": "thinking", "thinking": "" },
                    }),
                ));
                i
            }
        };
        out.push(Event::new(
            "content_block_delta",
            json!({
                "type": "content_block_delta",
                "index": index,
                "delta": { "type": "thinking_delta", "thinking": text },
            }),
        ));
        out
    }

    fn text_delta(&mut self, text: &str) -> Vec<Event> {
        let mut out = Vec::new();
        let index = match self.text_block {
            // Text resumed after another block took over. Anthropic blocks cannot
            // reopen, so the delta is dropped rather than landing in the wrong block.
            Some(i) if self.open_block == Some(i) => i,
            Some(_) => return out,
            None => {
                // Close whatever is open first — a thinking block, typically, since
                // reasoning models emit their chain of thought before the answer.
                // Without this the text lands inside the thinking block and a client
                // renders the answer as reasoning.
                if let Some(prev) = self.open_block.take() {
                    out.push(Event::new(
                        "content_block_stop",
                        json!({
                            "type": "content_block_stop", "index": prev
                        }),
                    ));
                }
                let i = self.next_index;
                self.next_index += 1;
                self.text_block = Some(i);
                self.open_block = Some(i);
                out.push(Event::new(
                    "content_block_start",
                    json!({
                        "type": "content_block_start",
                        "index": i,
                        "content_block": { "type": "text", "text": "" },
                    }),
                ));
                i
            }
        };
        out.push(Event::new(
            "content_block_delta",
            json!({
                "type": "content_block_delta",
                "index": index,
                "delta": { "type": "text_delta", "text": text },
            }),
        ));
        out
    }

    fn tool_delta(&mut self, call: &Value) -> Vec<Event> {
        let mut out = Vec::new();
        let oa_index = call.get("index").and_then(Value::as_u64).unwrap_or(0) as u32;

        let block_index = match self.tool_block.iter().find(|(oa, _)| *oa == oa_index) {
            Some((_, bi)) => *bi,
            None => {
                // A new tool call closes whatever block was open: Anthropic blocks do
                // not nest, and leaving one open would desynchronise every later index.
                if let Some(prev) = self.open_block.take() {
                    out.push(Event::new(
                        "content_block_stop",
                        json!({
                            "type": "content_block_stop", "index": prev
                        }),
                    ));
                }
                let bi = self.next_index;
                self.next_index += 1;
                self.tool_block.push((oa_index, bi));
                self.open_block = Some(bi);

                let f = call.get("function");
                out.push(Event::new(
                    "content_block_start",
                    json!({
                        "type": "content_block_start",
                        "index": bi,
                        "content_block": {
                            "type": "tool_use",
                            "id": call.get("id").cloned().unwrap_or(json!("")),
                            "name": f.and_then(|f| f.get("name")).cloned().unwrap_or(json!("")),
                            "input": {},
                        },
                    }),
                ));
                bi
            }
        };

        if let Some(args) = call
            .get("function")
            .and_then(|f| f.get("arguments"))
            .and_then(Value::as_str)
        {
            if !args.is_empty() {
                out.push(Event::new(
                    "content_block_delta",
                    json!({
                        "type": "content_block_delta",
                        "index": block_index,
                        // Anthropic streams tool input as JSON *fragments*, which is what
                        // OpenAI's argument deltas already are — so they pass through
                        // without needing to be reassembled and re-split.
                        "delta": { "type": "input_json_delta", "partial_json": args },
                    }),
                ));
            }
        }
        out
    }
}

/// One Anthropic SSE event.
#[derive(Debug, Clone, PartialEq)]
pub struct Event {
    pub name: &'static str,
    pub data: Value,
}

impl Event {
    fn new(name: &'static str, data: Value) -> Self {
        Self { name, data }
    }

    /// Render as SSE wire bytes.
    ///
    /// Anthropic names its events, unlike OpenAI, and clients dispatch on the `event:`
    /// line — so omitting it would leave a client unable to tell a text delta from a
    /// message stop.
    pub fn to_wire(&self) -> String {
        format!("event: {}\ndata: {}\n\n", self.name, self.data)
    }
}

/// Render a batch of events as wire bytes.
pub fn to_wire(events: &[Event]) -> String {
    events.iter().map(Event::to_wire).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(events: &[Event]) -> Vec<&str> {
        events.iter().map(|e| e.name).collect()
    }

    fn drive(lines: &[&str]) -> (Vec<Event>, Synth) {
        let mut s = Synth::new("msg_test", "claude-opus-4-8", 100);
        let mut all = Vec::new();
        for l in lines {
            all.extend(s.push_line(l));
        }
        (all, s)
    }

    #[test]
    fn a_text_stream_produces_the_full_anthropic_sequence() {
        let (events, _) = drive(&[
            r#"data: {"choices":[{"delta":{"role":"assistant","content":""}}]}"#,
            r#"data: {"choices":[{"delta":{"content":"Hel"}}]}"#,
            r#"data: {"choices":[{"delta":{"content":"lo"}}]}"#,
            r#"data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":11,"completion_tokens":2}}"#,
            "data: [DONE]",
        ]);

        assert_eq!(
            names(&events),
            vec![
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop",
            ]
        );
    }

    #[test]
    fn message_start_comes_first_and_carries_the_model() {
        let (events, _) = drive(&[r#"data: {"choices":[{"delta":{"content":"x"}}]}"#]);
        assert_eq!(events[0].name, "message_start");
        assert_eq!(events[0].data["message"]["model"], "claude-opus-4-8");
        assert_eq!(events[0].data["message"]["id"], "msg_test");
        assert_eq!(events[0].data["message"]["role"], "assistant");
    }

    #[test]
    fn text_deltas_carry_the_fragments_verbatim() {
        let (events, _) = drive(&[
            r#"data: {"choices":[{"delta":{"content":"Hel"}}]}"#,
            r#"data: {"choices":[{"delta":{"content":"lo"}}]}"#,
        ]);
        let deltas: Vec<&str> = events
            .iter()
            .filter(|e| e.name == "content_block_delta")
            .map(|e| e.data["delta"]["text"].as_str().unwrap())
            .collect();
        assert_eq!(deltas, vec!["Hel", "lo"]);
    }

    #[test]
    fn empty_content_deltas_do_not_open_a_block() {
        // OpenAI's first chunk is usually `{"role":"assistant","content":""}`. Opening
        // a text block for it would emit a stray empty block before any real text.
        let (events, _) =
            drive(&[r#"data: {"choices":[{"delta":{"role":"assistant","content":""}}]}"#]);
        assert_eq!(names(&events), vec!["message_start"]);
    }

    #[test]
    fn a_tool_call_stream_opens_a_tool_use_block() {
        let (events, _) = drive(&[
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"get_weather","arguments":""}}]}}]}"#,
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"city\""}}]}}]}"#,
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":":\"Paris\"}"}}]}}]}"#,
            r#"data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}"#,
            "data: [DONE]",
        ]);

        let start = events
            .iter()
            .find(|e| e.name == "content_block_start")
            .unwrap();
        assert_eq!(start.data["content_block"]["type"], "tool_use");
        assert_eq!(start.data["content_block"]["id"], "call_1");
        assert_eq!(start.data["content_block"]["name"], "get_weather");

        // Argument fragments pass through as input_json_delta, reassembling into the
        // original JSON.
        let fragments: String = events
            .iter()
            .filter(|e| e.name == "content_block_delta")
            .map(|e| e.data["delta"]["partial_json"].as_str().unwrap())
            .collect();
        assert_eq!(fragments, r#"{"city":"Paris"}"#);
        assert!(serde_json::from_str::<Value>(&fragments).is_ok());

        let delta = events.iter().find(|e| e.name == "message_delta").unwrap();
        assert_eq!(delta.data["delta"]["stop_reason"], "tool_use");
    }

    #[test]
    fn reasoning_then_text_uses_two_separate_blocks() {
        // The live bug: reasoning opened block 0, then text reused it, so text_delta
        // events carried index 0 and a client rendered the answer as reasoning.
        let (events, _) = drive(&[
            r#"data: {"choices":[{"delta":{"reasoning":"let me think"}}]}"#,
            r#"data: {"choices":[{"delta":{"content":"the answer"}}]}"#,
            "data: [DONE]",
        ]);

        assert_eq!(
            names(&events),
            vec![
                "message_start",
                "content_block_start", // thinking, index 0
                "content_block_delta",
                "content_block_stop",  // thinking closed BEFORE text opens
                "content_block_start", // text, index 1
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop",
            ]
        );

        let opened: Vec<(u64, &str)> = events
            .iter()
            .filter(|e| e.name == "content_block_start")
            .map(|e| {
                (
                    e.data["index"].as_u64().unwrap(),
                    e.data["content_block"]["type"].as_str().unwrap(),
                )
            })
            .collect();
        assert_eq!(opened, vec![(0, "thinking"), (1, "text")]);

        // And each delta must carry the index of its own block.
        let routed: Vec<(u64, &str)> = events
            .iter()
            .filter(|e| e.name == "content_block_delta")
            .map(|e| {
                (
                    e.data["index"].as_u64().unwrap(),
                    e.data["delta"]["type"].as_str().unwrap(),
                )
            })
            .collect();
        assert_eq!(
            routed,
            vec![(0, "thinking_delta"), (1, "text_delta")],
            "a text delta carrying the thinking block's index makes a client render              the answer as reasoning"
        );
    }

    #[test]
    fn reasoning_only_streams_produce_a_thinking_block() {
        let (events, _) = drive(&[
            r#"data: {"choices":[{"delta":{"reasoning":"a"}}]}"#,
            r#"data: {"choices":[{"delta":{"reasoning":"b"}}]}"#,
            r#"data: {"choices":[{"delta":{},"finish_reason":"length"}]}"#,
            "data: [DONE]",
        ]);
        let start = events
            .iter()
            .find(|e| e.name == "content_block_start")
            .unwrap();
        assert_eq!(start.data["content_block"]["type"], "thinking");
        assert_eq!(
            events
                .iter()
                .filter(|e| e.name == "content_block_delta")
                .count(),
            2
        );
        let delta = events.iter().find(|e| e.name == "message_delta").unwrap();
        assert_eq!(delta.data["delta"]["stop_reason"], "max_tokens");
    }

    #[test]
    fn text_then_a_tool_call_closes_the_text_block_first() {
        // Anthropic blocks do not nest. Leaving the text block open would put every
        // later index out of step with the client's own bookkeeping.
        let (events, _) = drive(&[
            r#"data: {"choices":[{"delta":{"content":"thinking"}}]}"#,
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"f","arguments":"{}"}}]}}]}"#,
            "data: [DONE]",
        ]);

        assert_eq!(
            names(&events),
            vec![
                "message_start",
                "content_block_start", // text, index 0
                "content_block_delta",
                "content_block_stop",  // text closed before the tool block opens
                "content_block_start", // tool_use, index 1
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop",
            ]
        );

        let starts: Vec<u64> = events
            .iter()
            .filter(|e| e.name == "content_block_start")
            .map(|e| e.data["index"].as_u64().unwrap())
            .collect();
        assert_eq!(starts, vec![0, 1], "indices must advance monotonically");
    }

    #[test]
    fn two_tool_calls_get_separate_blocks() {
        let (events, _) = drive(&[
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"a","arguments":"{}"}}]}}]}"#,
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":1,"id":"c2","function":{"name":"b","arguments":"{}"}}]}}]}"#,
            "data: [DONE]",
        ]);
        let ids: Vec<&str> = events
            .iter()
            .filter(|e| e.name == "content_block_start")
            .map(|e| e.data["content_block"]["id"].as_str().unwrap())
            .collect();
        assert_eq!(ids, vec!["c1", "c2"]);
    }

    #[test]
    fn later_fragments_route_to_the_right_tool_block() {
        // Interleaved argument deltas for two calls must not cross-contaminate.
        let (events, _) = drive(&[
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"a","arguments":""}}]}}]}"#,
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":1,"id":"c2","function":{"name":"b","arguments":""}}]}}]}"#,
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"AAA"}}]}}]}"#,
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":1,"function":{"arguments":"BBB"}}]}}]}"#,
        ]);

        let routed: Vec<(u64, &str)> = events
            .iter()
            .filter(|e| e.name == "content_block_delta")
            .map(|e| {
                (
                    e.data["index"].as_u64().unwrap(),
                    e.data["delta"]["partial_json"].as_str().unwrap(),
                )
            })
            .collect();
        assert_eq!(routed, vec![(0, "AAA"), (1, "BBB")]);
    }

    #[test]
    fn the_done_terminator_is_not_forwarded_as_an_event() {
        let (events, _) = drive(&["data: [DONE]"]);
        assert!(
            !events.iter().any(|e| e.data.to_string().contains("DONE")),
            "[DONE] is OpenAI's terminator; Anthropic's is message_stop"
        );
        assert_eq!(
            names(&events),
            vec!["message_start", "message_delta", "message_stop"]
        );
    }

    #[test]
    fn finish_is_idempotent() {
        // A stream can carry both finish_reason and [DONE]; message_stop must appear
        // exactly once or a client sees the turn end twice.
        let (events, mut s) = drive(&[
            r#"data: {"choices":[{"delta":{"content":"x"},"finish_reason":"stop"}]}"#,
            "data: [DONE]",
        ]);
        assert_eq!(
            events.iter().filter(|e| e.name == "message_stop").count(),
            1
        );
        assert!(
            s.finish().is_empty(),
            "a second finish must produce nothing"
        );
    }

    #[test]
    fn an_empty_stream_still_yields_a_well_formed_envelope() {
        // Otherwise a client waits forever for events that never arrive.
        let mut s = Synth::new("msg_x", "m", 50);
        let events = s.finish();
        assert_eq!(
            names(&events),
            vec!["message_start", "message_delta", "message_stop"]
        );
        assert_eq!(events[1].data["delta"]["stop_reason"], Value::Null);
    }

    #[test]
    fn usage_lands_in_message_delta_and_the_estimate_gap_is_measurable() {
        // The unavoidable fidelity gap: message_start must carry an estimate because
        // the real figure arrives last. Recording the difference makes the estimate's
        // accuracy measurable rather than assumed.
        let (events, s) = drive(&[
            r#"data: {"choices":[{"delta":{"content":"x"}}]}"#,
            r#"data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":137,"completion_tokens":9}}"#,
            "data: [DONE]",
        ]);

        assert_eq!(
            events[0].data["message"]["usage"]["input_tokens"], 100,
            "the estimate"
        );
        let delta = events.iter().find(|e| e.name == "message_delta").unwrap();
        assert_eq!(delta.data["usage"]["output_tokens"], 9, "the real figure");

        assert_eq!(s.reported_input_tokens(), Some(137));
        assert_eq!(s.input_token_gap(), Some(37), "estimate was 37 tokens low");
    }

    #[test]
    fn the_gap_is_none_until_the_upstream_reports() {
        let (_, s) = drive(&[r#"data: {"choices":[{"delta":{"content":"x"}}]}"#]);
        assert!(
            s.input_token_gap().is_none(),
            "unmeasured must not read as a zero gap"
        );
    }

    #[test]
    fn malformed_and_irrelevant_lines_are_ignored() {
        // A slightly lossy stream serves a mid-turn client better than a truncated one.
        let (events, _) = drive(&[
            ": heartbeat comment",
            "event: something",
            "data: {not json",
            "",
            r#"data: {"choices":[{"delta":{"content":"ok"}}]}"#,
        ]);
        assert_eq!(
            names(&events),
            vec![
                "message_start",
                "content_block_start",
                "content_block_delta"
            ]
        );
    }

    #[test]
    fn crlf_line_endings_are_handled() {
        let mut s = Synth::new("m", "m", 0);
        let events = s.push_line("data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\r");
        assert_eq!(events.len(), 3);
    }

    #[test]
    fn wire_format_names_every_event() {
        // Anthropic clients dispatch on the `event:` line; omitting it leaves them
        // unable to tell a text delta from a message stop.
        let wire = Synth::ping().to_wire();
        assert_eq!(wire, "event: ping\ndata: {\"type\":\"ping\"}\n\n");

        let (events, _) = drive(&[r#"data: {"choices":[{"delta":{"content":"x"}}]}"#]);
        let rendered = to_wire(&events);
        for name in [
            "message_start",
            "content_block_start",
            "content_block_delta",
        ] {
            assert!(
                rendered.contains(&format!("event: {name}\n")),
                "missing {name}"
            );
        }
        assert!(
            rendered.ends_with("\n\n"),
            "events must be blank-line separated"
        );
    }

    #[test]
    fn synthesis_is_deterministic() {
        let lines = [
            r#"data: {"choices":[{"delta":{"content":"a"}}]}"#,
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c","function":{"name":"f","arguments":"{}"}}]}}]}"#,
            "data: [DONE]",
        ];
        let first = to_wire(&drive(&lines).0);
        for _ in 0..20 {
            assert_eq!(to_wire(&drive(&lines).0), first);
        }
    }
}
