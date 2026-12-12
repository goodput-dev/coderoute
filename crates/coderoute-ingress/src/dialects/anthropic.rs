//! Anthropic Messages ⇄ OpenAI chat-completions translation.
//!
//! This is the **translated** fidelity mode, not the byte-preserving one: Claude Code
//! speaks Anthropic and both upstreams speak OpenAI, so a real conversion is
//! unavoidable. Two consequences shape everything here.
//!
//! **Determinism is a correctness requirement, not a style preference.** The upstream
//! prompt cache keys on an exact prefix-byte match, and a 37,805-token prefix costs
//! $0.38 to rebuild (measured — see `docs/cache-economics.md`). If this module emits
//! even slightly different bytes for two turns that share a prefix, the cache misses
//! silently. So: `serde_json` is built with `preserve_order`, every map is constructed
//! in a fixed field order, and nothing iterates a `HashMap`.
//!
//! **Nothing is dropped silently.** A field we cannot express is recorded in
//! [`Translation::dropped`] so the gap appears in a log and a trace rather than
//! vanishing. `thinking` blocks are the main case: they are model-specific and cannot
//! cross to a different model.
//!
//! Field mappings were derived from a real captured Claude Code request
//! (`fixtures/golden/claude-code-anthropic_messages.shape.json`), not from a reading
//! of the specification.

use serde_json::{Map, Value, json};

/// A translated request plus what could not be carried across.
#[derive(Debug, Clone)]
pub struct Translation {
    pub body: Value,
    /// Fields present on the wire that this translation could not express. Logged and
    /// recorded; never silently discarded.
    pub dropped: Vec<String>,
}

/// Convert an Anthropic Messages request into an OpenAI chat-completions request.
///
/// The `model` field is left as the caller supplied it — the router rewrites it
/// afterwards, exactly as on the byte-preserving path.
pub fn request_to_openai(anthropic: &Value) -> Result<Translation, String> {
    let obj = anthropic
        .as_object()
        .ok_or_else(|| "request body is not a JSON object".to_owned())?;

    let mut dropped = Vec::new();
    let mut messages: Vec<Value> = Vec::new();

    // Count the client's cache breakpoints before translating, so the loss can be reported
    // rather than inferred from a cache that mysteriously never warms.
    let inbound_breakpoints = count_breakpoints(anthropic);

    // Anthropic's top-level `system` becomes a leading system message. It renders
    // first in the cached prefix on both sides, so its position is load-bearing.
    if let Some(system) = obj.get("system") {
        if let Some(text) = flatten_system(system) {
            if !text.is_empty() {
                messages.push(json!({ "role": "system", "content": text }));
            }
        }
    }

    let source = obj
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| "request has no `messages` array".to_owned())?;

    for message in source {
        translate_message(message, &mut messages, &mut dropped)?;
    }

    // Report dropped cache breakpoints explicitly.
    //
    // Whether to forward them is upstream-dependent — Ollama Cloud has no prompt cache,
    // and OpenRouter honours `cache_control` only for models that support caching — so
    // dropping them can be the correct behaviour. Dropping them *silently* cannot be: the
    // symptom is a cache that never warms, which is indistinguishable from the proxy
    // working correctly, and `docs/cache-economics.md` prices one such miss at 4.0x the
    // turn. This was found by a gate test, having already shipped: the translation
    // reported four other lossy fields and not the one that costs money.
    if inbound_breakpoints > 0 {
        dropped.push(format!(
            "{inbound_breakpoints} cache_control breakpoint(s) \
             (OpenAI chat schema has no equivalent; see docs/cache.md)"
        ));
    }

    // Built in a fixed order so two equivalent requests serialise identically.
    let mut out = Map::new();
    out.insert(
        "model".into(),
        obj.get("model").cloned().unwrap_or(Value::Null),
    );
    out.insert("messages".into(), Value::Array(messages));

    if let Some(v) = obj.get("max_tokens") {
        out.insert("max_tokens".into(), v.clone());
    }
    if let Some(v) = obj.get("temperature") {
        out.insert("temperature".into(), v.clone());
    }
    if let Some(v) = obj.get("top_p") {
        out.insert("top_p".into(), v.clone());
    }
    if obj.contains_key("top_k") {
        // OpenAI's chat surface has no top_k. Silently keeping it would make some
        // providers 400 and others ignore it; dropping it loudly is the honest option.
        dropped.push("top_k (no OpenAI chat equivalent)".into());
    }
    if let Some(v) = obj.get("stop_sequences") {
        out.insert("stop".into(), v.clone());
    }
    if let Some(v) = obj.get("stream") {
        out.insert("stream".into(), v.clone());
    }

    if let Some(tools) = obj.get("tools").and_then(Value::as_array) {
        // Tool order is preserved: tools render first in the cached prefix, so
        // reordering them invalidates every downstream cache entry.
        let converted: Vec<Value> = tools.iter().filter_map(tool_to_openai).collect();
        if converted.len() != tools.len() {
            dropped.push(format!(
                "{} provider-defined tool(s) with no OpenAI equivalent",
                tools.len() - converted.len()
            ));
        }
        if !converted.is_empty() {
            out.insert("tools".into(), Value::Array(converted));
        }
    }

    if let Some(choice) = obj.get("tool_choice") {
        match tool_choice_to_openai(choice) {
            Some(v) => {
                out.insert("tool_choice".into(), v);
            }
            None => dropped.push("tool_choice (unrecognised shape)".into()),
        }
    }

    // `thinking` is model-specific and cannot cross to a different model.
    if obj.contains_key("thinking") {
        dropped.push("thinking config (model-specific; not portable)".into());
    }
    if obj.contains_key("metadata") {
        dropped.push("metadata".into());
    }
    if obj.contains_key("output_config") {
        dropped.push("output_config (effort/format; no OpenAI chat equivalent)".into());
    }
    if obj.contains_key("context_management") {
        dropped.push("context_management".into());
    }

    Ok(Translation {
        body: Value::Object(out),
        dropped,
    })
}

/// Flatten Anthropic's `system` — a string or an array of text blocks — into one string.
///
/// Blocks are joined with a blank line, matching how they read as one prompt. The
/// join must stay stable: changing it would shift every byte after the system block
/// and invalidate the cache for every existing session.
/// Count `cache_control` markers anywhere in a request.
///
/// Recursive rather than checked at the three places breakpoints are *expected*, because
/// the point is to notice markers wherever a client actually put them — including places
/// this translator does not yet look.
fn count_breakpoints(v: &Value) -> usize {
    match v {
        Value::Object(m) => {
            usize::from(m.contains_key("cache_control"))
                + m.values().map(count_breakpoints).sum::<usize>()
        }
        Value::Array(a) => a.iter().map(count_breakpoints).sum(),
        _ => 0,
    }
}

fn flatten_system(system: &Value) -> Option<String> {
    match system {
        Value::String(s) => Some(s.clone()),
        Value::Array(blocks) => {
            let parts: Vec<&str> = blocks
                .iter()
                .filter(|b| b.get("type").and_then(Value::as_str) == Some("text"))
                .filter_map(|b| b.get("text").and_then(Value::as_str))
                .collect();
            Some(parts.join("\n\n"))
        }
        _ => None,
    }
}

/// Translate one Anthropic message, appending one or more OpenAI messages.
///
/// One-to-many because Anthropic packs tool results into a user turn's content, while
/// OpenAI models each as its own `role: "tool"` message.
fn translate_message(
    message: &Value,
    out: &mut Vec<Value>,
    dropped: &mut Vec<String>,
) -> Result<(), String> {
    let role = message
        .get("role")
        .and_then(Value::as_str)
        .ok_or_else(|| "message has no role".to_owned())?;

    let content = message.get("content");

    // Plain string content is the common case and stays a plain string, so the
    // translated body is as close to the original as possible.
    if let Some(text) = content.and_then(Value::as_str) {
        out.push(json!({ "role": role, "content": text }));
        return Ok(());
    }

    let Some(blocks) = content.and_then(Value::as_array) else {
        out.push(json!({ "role": role, "content": "" }));
        return Ok(());
    };

    let mut text_parts: Vec<Value> = Vec::new();
    let mut tool_calls: Vec<Value> = Vec::new();
    let mut tool_results: Vec<Value> = Vec::new();

    for block in blocks {
        match block.get("type").and_then(Value::as_str) {
            Some("text") => {
                if let Some(t) = block.get("text").and_then(Value::as_str) {
                    text_parts.push(json!({ "type": "text", "text": t }));
                }
            }
            Some("image") => match image_to_openai(block) {
                Some(v) => text_parts.push(v),
                None => dropped.push("image block with unsupported source".into()),
            },
            Some("tool_use") => {
                let mut f = Map::new();
                f.insert(
                    "name".into(),
                    block.get("name").cloned().unwrap_or(Value::Null),
                );
                // OpenAI wants arguments as a *string*; Anthropic sends an object.
                f.insert(
                    "arguments".into(),
                    Value::String(
                        block
                            .get("input")
                            .map(|i| i.to_string())
                            .unwrap_or_else(|| "{}".into()),
                    ),
                );
                let mut call = Map::new();
                call.insert("id".into(), block.get("id").cloned().unwrap_or(Value::Null));
                call.insert("type".into(), json!("function"));
                call.insert("function".into(), Value::Object(f));
                tool_calls.push(Value::Object(call));
            }
            Some("tool_result") => {
                let mut m = Map::new();
                m.insert("role".into(), json!("tool"));
                m.insert(
                    "tool_call_id".into(),
                    block.get("tool_use_id").cloned().unwrap_or(Value::Null),
                );
                m.insert(
                    "content".into(),
                    Value::String(tool_result_text(block.get("content"))),
                );
                tool_results.push(Value::Object(m));
            }
            Some("thinking") | Some("redacted_thinking") => {
                // Reasoning cannot cross to a different model, and echoing it to one
                // that does not understand it is worse than omitting it.
                dropped.push("thinking block (not portable across models)".into());
            }
            other => dropped.push(format!("content block type {other:?}")),
        }
    }

    // Anthropic puts tool results in a user turn; OpenAI needs them as their own
    // messages, emitted *before* any accompanying text so the assistant's tool_calls
    // are answered in order.
    out.extend(tool_results);

    if !text_parts.is_empty() || !tool_calls.is_empty() {
        let mut m = Map::new();
        m.insert("role".into(), json!(role));

        // Collapse a lone text part back to a bare string: it is what the upstream
        // most likely saw before coderoute was in the path.
        if text_parts.len() == 1
            && text_parts[0].get("type").and_then(Value::as_str) == Some("text")
        {
            m.insert(
                "content".into(),
                text_parts[0].get("text").cloned().unwrap_or(json!("")),
            );
        } else if text_parts.is_empty() {
            m.insert("content".into(), Value::Null);
        } else {
            m.insert("content".into(), Value::Array(text_parts));
        }

        if !tool_calls.is_empty() {
            m.insert("tool_calls".into(), Value::Array(tool_calls));
        }
        out.push(Value::Object(m));
    }

    Ok(())
}

/// Anthropic image block → OpenAI `image_url` part.
fn image_to_openai(block: &Value) -> Option<Value> {
    let source = block.get("source")?;
    match source.get("type").and_then(Value::as_str)? {
        "base64" => {
            let media = source.get("media_type").and_then(Value::as_str)?;
            let data = source.get("data").and_then(Value::as_str)?;
            Some(json!({
                "type": "image_url",
                "image_url": { "url": format!("data:{media};base64,{data}") }
            }))
        }
        "url" => {
            let url = source.get("url").and_then(Value::as_str)?;
            Some(json!({ "type": "image_url", "image_url": { "url": url } }))
        }
        _ => None,
    }
}

/// A tool result's content may be a string or an array of blocks.
fn tool_result_text(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(blocks)) => blocks
            .iter()
            .filter_map(|b| b.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n"),
        Some(other) => other.to_string(),
        None => String::new(),
    }
}

fn tool_to_openai(tool: &Value) -> Option<Value> {
    // Provider-defined tools (bash, text_editor, web_search) carry a `type` and no
    // schema — their definition lives in the model, so they cannot be forwarded to a
    // different vendor.
    let name = tool.get("name").and_then(Value::as_str)?;
    let schema = tool.get("input_schema")?;

    let mut f = Map::new();
    f.insert("name".into(), json!(name));
    f.insert(
        "description".into(),
        tool.get("description").cloned().unwrap_or(json!("")),
    );
    f.insert("parameters".into(), schema.clone());

    let mut out = Map::new();
    out.insert("type".into(), json!("function"));
    out.insert("function".into(), Value::Object(f));
    Some(Value::Object(out))
}

fn tool_choice_to_openai(choice: &Value) -> Option<Value> {
    match choice.get("type").and_then(Value::as_str)? {
        "auto" => Some(json!("auto")),
        "any" => Some(json!("required")),
        "none" => Some(json!("none")),
        "tool" => {
            let name = choice.get("name").and_then(Value::as_str)?;
            Some(json!({ "type": "function", "function": { "name": name } }))
        }
        _ => None,
    }
}

// --------------------------------------------------------------------------- //
// Response direction
// --------------------------------------------------------------------------- //

/// Convert an OpenAI chat-completions response into an Anthropic Messages response.
pub fn response_to_anthropic(openai: &Value, requested_model: &str) -> Value {
    let choice = openai
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|c| c.first());
    let message = choice.and_then(|c| c.get("message"));

    let mut content: Vec<Value> = Vec::new();

    // Reasoning first, matching the order a model produces it. Ollama-served
    // reasoning models return this alongside `content`; omitting it would discard the
    // bulk of the response for those models.
    for key in ["reasoning", "reasoning_content"] {
        if let Some(r) = message.and_then(|m| m.get(key)).and_then(Value::as_str) {
            if !r.is_empty() {
                content.push(json!({ "type": "thinking", "thinking": r }));
                break;
            }
        }
    }

    if let Some(text) = message
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str)
    {
        // An empty text block is not the same as no block: Anthropic clients handle
        // an empty `content` array, but a `{"type":"text","text":""}` block alongside
        // a tool call reads as a model that said nothing, which it did not.
        if !text.is_empty() {
            content.push(json!({ "type": "text", "text": text }));
        }
    }

    if let Some(calls) = message
        .and_then(|m| m.get("tool_calls"))
        .and_then(Value::as_array)
    {
        for call in calls {
            let f = call.get("function");
            let args = f.and_then(|f| f.get("arguments")).and_then(Value::as_str);
            content.push(json!({
                "type": "tool_use",
                "id": call.get("id").cloned().unwrap_or(json!("")),
                "name": f.and_then(|f| f.get("name")).cloned().unwrap_or(json!("")),
                // Arguments arrive as a JSON *string*; Anthropic wants an object. A
                // model can emit malformed JSON here, so a parse failure is preserved
                // as a raw field rather than dropping the call entirely.
                "input": args
                    .and_then(|a| serde_json::from_str::<Value>(a).ok())
                    .unwrap_or_else(|| json!({ "_raw": args.unwrap_or("") })),
            }));
        }
    }

    let finish = choice
        .and_then(|c| c.get("finish_reason"))
        .and_then(Value::as_str);

    let usage = openai.get("usage");
    let n = |k: &str| {
        usage
            .and_then(|u| u.get(k))
            .and_then(Value::as_u64)
            .unwrap_or(0)
    };

    json!({
        "id": anthropic_message_id(openai),
        "type": "message",
        "role": "assistant",
        "model": requested_model,
        "content": content,
        "stop_reason": stop_reason(finish),
        "stop_sequence": Value::Null,
        "usage": {
            "input_tokens": n("prompt_tokens"),
            "output_tokens": n("completion_tokens"),
        },
    })
}

/// Map an OpenAI `finish_reason` to an Anthropic `stop_reason`.
pub fn stop_reason(finish: Option<&str>) -> Value {
    match finish {
        Some("stop") => json!("end_turn"),
        Some("length") => json!("max_tokens"),
        Some("tool_calls") | Some("function_call") => json!("tool_use"),
        Some("content_filter") => json!("refusal"),
        // Absent means still streaming. Inventing `end_turn` would tell a client the
        // turn finished normally when it may have been cut off.
        None => Value::Null,
        Some(_) => json!("end_turn"),
    }
}

/// Derive an Anthropic-shaped message id.
///
/// Clients treat this as opaque, but the `msg_` prefix is load bearing: some parsers
/// key on it, and echoing `chatcmpl-…` through would be a needless incompatibility.
fn anthropic_message_id(openai: &Value) -> String {
    let raw = openai
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or("unknown");
    let suffix = raw.strip_prefix("chatcmpl-").unwrap_or(raw);
    format!("msg_{suffix}")
}

/// Response for `POST /v1/messages/count_tokens`.
///
/// A probe endpoint: Claude Code calls it before doing real work, so an absent
/// implementation makes the harness fail before producing any traffic. The count is
/// an estimate and is labelled as such rather than presented as authoritative.
pub fn count_tokens_response(estimated: u32) -> Value {
    json!({ "input_tokens": estimated })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_minimal_request_translates() {
        let req = json!({
            "model": "claude-opus-4-8",
            "max_tokens": 1024,
            "system": "be brief",
            "messages": [{ "role": "user", "content": "hi" }]
        });
        let t = request_to_openai(&req).unwrap();
        let m = t.body["messages"].as_array().unwrap();

        assert_eq!(m.len(), 2);
        assert_eq!(m[0]["role"], "system");
        assert_eq!(m[0]["content"], "be brief");
        assert_eq!(m[1]["role"], "user");
        assert_eq!(m[1]["content"], "hi");
        assert_eq!(t.body["max_tokens"], 1024);
        assert!(t.dropped.is_empty());
    }

    #[test]
    fn system_blocks_are_flattened_in_order() {
        // Claude Code sends three system blocks; their order and join must stay
        // stable or every existing session's cached prefix shifts.
        let req = json!({
            "model": "m",
            "system": [
                { "type": "text", "text": "first" },
                { "type": "text", "text": "second", "cache_control": { "type": "ephemeral" } }
            ],
            "messages": [{ "role": "user", "content": "x" }]
        });
        let t = request_to_openai(&req).unwrap();
        assert_eq!(t.body["messages"][0]["content"], "first\n\nsecond");
    }

    #[test]
    fn translation_is_byte_deterministic() {
        // The load-bearing property for the prompt cache: the same input must
        // serialise identically every time, including field order.
        let req = json!({
            "model": "m",
            "system": "s",
            "max_tokens": 100,
            "temperature": 0.5,
            "messages": [{ "role": "user", "content": "x" }],
            "tools": [{ "name": "a", "description": "d", "input_schema": { "type": "object" } }]
        });
        let first = serde_json::to_string(&request_to_openai(&req).unwrap().body).unwrap();
        for _ in 0..50 {
            assert_eq!(
                serde_json::to_string(&request_to_openai(&req).unwrap().body).unwrap(),
                first
            );
        }
    }

    #[test]
    fn tool_order_is_preserved() {
        let req = json!({
            "model": "m",
            "messages": [{ "role": "user", "content": "x" }],
            "tools": [
                { "name": "zebra", "input_schema": { "type": "object" } },
                { "name": "apple", "input_schema": { "type": "object" } }
            ]
        });
        let t = request_to_openai(&req).unwrap();
        let names: Vec<&str> = t.body["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x["function"]["name"].as_str().unwrap())
            .collect();
        assert_eq!(
            names,
            vec!["zebra", "apple"],
            "tools render first in the cached prefix; sorting them would invalidate \
             every existing cache entry"
        );
    }

    #[test]
    fn a_tool_use_turn_becomes_openai_tool_calls() {
        let req = json!({
            "model": "m",
            "messages": [
                { "role": "user", "content": "weather?" },
                { "role": "assistant", "content": [
                    { "type": "text", "text": "checking" },
                    { "type": "tool_use", "id": "toolu_1", "name": "get_weather",
                      "input": { "city": "Paris" } }
                ]}
            ]
        });
        let t = request_to_openai(&req).unwrap();
        let assistant = &t.body["messages"][1];

        assert_eq!(assistant["content"], "checking");
        let call = &assistant["tool_calls"][0];
        assert_eq!(call["id"], "toolu_1");
        assert_eq!(call["type"], "function");
        assert_eq!(call["function"]["name"], "get_weather");
        // OpenAI wants a JSON *string* here, not an object.
        assert!(call["function"]["arguments"].is_string());
        let args: Value =
            serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args["city"], "Paris");
    }

    #[test]
    fn a_tool_result_becomes_its_own_tool_message() {
        // Anthropic packs results into a user turn; OpenAI needs separate messages.
        let req = json!({
            "model": "m",
            "messages": [
                { "role": "user", "content": [
                    { "type": "tool_result", "tool_use_id": "toolu_1", "content": "72F" }
                ]}
            ]
        });
        let t = request_to_openai(&req).unwrap();
        let m = t.body["messages"].as_array().unwrap();

        assert_eq!(m.len(), 1);
        assert_eq!(m[0]["role"], "tool");
        assert_eq!(m[0]["tool_call_id"], "toolu_1");
        assert_eq!(m[0]["content"], "72F");
    }

    #[test]
    fn tool_results_precede_accompanying_text() {
        // A user turn can carry both a result and a follow-up. The result has to come
        // first so the assistant's tool_calls are answered before new input arrives.
        let req = json!({
            "model": "m",
            "messages": [{ "role": "user", "content": [
                { "type": "tool_result", "tool_use_id": "t1", "content": "done" },
                { "type": "text", "text": "now what?" }
            ]}]
        });
        let t = request_to_openai(&req).unwrap();
        let m = t.body["messages"].as_array().unwrap();
        assert_eq!(m[0]["role"], "tool");
        assert_eq!(m[1]["role"], "user");
        assert_eq!(m[1]["content"], "now what?");
    }

    #[test]
    fn a_block_tool_result_is_flattened() {
        let req = json!({
            "model": "m",
            "messages": [{ "role": "user", "content": [
                { "type": "tool_result", "tool_use_id": "t1",
                  "content": [{ "type": "text", "text": "a" }, { "type": "text", "text": "b" }] }
            ]}]
        });
        let t = request_to_openai(&req).unwrap();
        assert_eq!(t.body["messages"][0]["content"], "a\nb");
    }

    #[test]
    fn images_convert_to_data_urls() {
        let req = json!({
            "model": "m",
            "messages": [{ "role": "user", "content": [
                { "type": "image", "source": { "type": "base64",
                  "media_type": "image/png", "data": "QUJD" } },
                { "type": "text", "text": "what is this" }
            ]}]
        });
        let t = request_to_openai(&req).unwrap();
        let parts = t.body["messages"][0]["content"].as_array().unwrap();
        assert_eq!(parts[0]["type"], "image_url");
        assert_eq!(parts[0]["image_url"]["url"], "data:image/png;base64,QUJD");
        assert_eq!(parts[1]["text"], "what is this");
    }

    #[test]
    fn unportable_fields_are_recorded_not_silently_dropped() {
        let req = json!({
            "model": "m",
            "messages": [{ "role": "user", "content": "x" }],
            "thinking": { "type": "adaptive" },
            "top_k": 40,
            "metadata": { "user_id": "u" },
            "output_config": { "effort": "high" }
        });
        let t = request_to_openai(&req).unwrap();

        assert_eq!(t.dropped.len(), 4, "got: {:?}", t.dropped);
        for needle in ["thinking", "top_k", "metadata", "output_config"] {
            assert!(
                t.dropped.iter().any(|d| d.contains(needle)),
                "{needle} not reported in {:?}",
                t.dropped
            );
        }
    }

    #[test]
    fn thinking_blocks_are_dropped_with_a_reason() {
        let req = json!({
            "model": "m",
            "messages": [{ "role": "assistant", "content": [
                { "type": "thinking", "thinking": "...", "signature": "sig" },
                { "type": "text", "text": "answer" }
            ]}]
        });
        let t = request_to_openai(&req).unwrap();
        assert_eq!(t.body["messages"][0]["content"], "answer");
        assert!(t.dropped.iter().any(|d| d.contains("thinking block")));
    }

    #[test]
    fn tool_choice_maps_across_all_shapes() {
        for (anthropic, expected) in [
            (json!({ "type": "auto" }), json!("auto")),
            (json!({ "type": "any" }), json!("required")),
            (json!({ "type": "none" }), json!("none")),
        ] {
            let req = json!({
                "model": "m",
                "messages": [{ "role": "user", "content": "x" }],
                "tool_choice": anthropic
            });
            assert_eq!(
                request_to_openai(&req).unwrap().body["tool_choice"],
                expected
            );
        }

        let req = json!({
            "model": "m",
            "messages": [{ "role": "user", "content": "x" }],
            "tool_choice": { "type": "tool", "name": "f" }
        });
        let t = request_to_openai(&req).unwrap();
        assert_eq!(t.body["tool_choice"]["function"]["name"], "f");
    }

    #[test]
    fn a_provider_defined_tool_is_reported_as_undroppable() {
        // bash/text_editor/web_search have no schema — their definition lives in the
        // model, so they cannot be forwarded to another vendor.
        let req = json!({
            "model": "m",
            "messages": [{ "role": "user", "content": "x" }],
            "tools": [
                { "type": "bash_20250124", "name": "bash" },
                { "name": "mine", "input_schema": { "type": "object" } }
            ]
        });
        let t = request_to_openai(&req).unwrap();
        assert_eq!(t.body["tools"].as_array().unwrap().len(), 1);
        assert!(t.dropped.iter().any(|d| d.contains("provider-defined")));
    }

    #[test]
    fn a_malformed_request_is_refused_with_a_reason() {
        assert!(request_to_openai(&json!("not an object")).is_err());
        assert!(request_to_openai(&json!({ "model": "m" })).is_err());
    }

    #[test]
    fn a_response_translates_back() {
        let openai = json!({
            "id": "chatcmpl-abc",
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": "PONG" },
                "finish_reason": "stop"
            }],
            "usage": { "prompt_tokens": 11, "completion_tokens": 2 }
        });
        let a = response_to_anthropic(&openai, "claude-opus-4-8");

        assert_eq!(a["id"], "msg_abc");
        assert_eq!(a["type"], "message");
        assert_eq!(a["role"], "assistant");
        assert_eq!(
            a["model"], "claude-opus-4-8",
            "the client's model name, not the upstream's"
        );
        assert_eq!(a["content"][0]["type"], "text");
        assert_eq!(a["content"][0]["text"], "PONG");
        assert_eq!(a["stop_reason"], "end_turn");
        assert_eq!(a["usage"]["input_tokens"], 11);
        assert_eq!(a["usage"]["output_tokens"], 2);
    }

    #[test]
    fn reasoning_becomes_a_thinking_block() {
        // Found live: Ollama-served reasoning models put their chain of thought in
        // `reasoning`, and a 64-token budget went entirely there — the stream produced
        // no content at all. Dropping it discards most of the response.
        let openai = json!({
            "id": "chatcmpl-1",
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "42",
                    "reasoning": "The user wants the answer."
                },
                "finish_reason": "stop"
            }]
        });
        let a = response_to_anthropic(&openai, "m");
        let content = a["content"].as_array().unwrap();

        assert_eq!(content.len(), 2);
        assert_eq!(content[0]["type"], "thinking", "reasoning precedes text");
        assert_eq!(content[0]["thinking"], "The user wants the answer.");
        assert_eq!(content[1]["type"], "text");
        assert_eq!(content[1]["text"], "42");
    }

    #[test]
    fn a_reasoning_only_response_still_yields_content() {
        // The exact live failure: all budget spent on reasoning, no text emitted.
        // Before the mapping existed this produced an empty content array.
        let openai = json!({
            "id": "x",
            "choices": [{
                "message": { "content": "", "reasoning": "thinking hard" },
                "finish_reason": "length"
            }]
        });
        let a = response_to_anthropic(&openai, "m");
        assert_eq!(a["content"].as_array().unwrap().len(), 1);
        assert_eq!(a["content"][0]["type"], "thinking");
        assert_eq!(a["stop_reason"], "max_tokens");
    }

    #[test]
    fn a_tool_call_response_translates_back() {
        let openai = json!({
            "id": "chatcmpl-1",
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_1", "type": "function",
                        "function": { "name": "f", "arguments": "{\"a\":1}" }
                    }]
                },
                "finish_reason": "tool_calls"
            }]
        });
        let a = response_to_anthropic(&openai, "m");

        assert_eq!(a["stop_reason"], "tool_use");
        assert_eq!(a["content"][0]["type"], "tool_use");
        assert_eq!(a["content"][0]["id"], "call_1");
        // Back to an object, as Anthropic clients expect.
        assert_eq!(a["content"][0]["input"]["a"], 1);
    }

    #[test]
    fn malformed_tool_arguments_are_preserved_not_discarded() {
        // A model can emit invalid JSON. Dropping the call would hide the failure;
        // keeping the raw text lets a client see what actually happened.
        let openai = json!({
            "id": "x",
            "choices": [{
                "message": { "tool_calls": [{
                    "id": "c1", "function": { "name": "f", "arguments": "{not json" }
                }]},
                "finish_reason": "tool_calls"
            }]
        });
        let a = response_to_anthropic(&openai, "m");
        assert_eq!(a["content"][0]["input"]["_raw"], "{not json");
    }

    #[test]
    fn an_empty_text_block_is_omitted_alongside_a_tool_call() {
        let openai = json!({
            "id": "x",
            "choices": [{
                "message": { "content": "", "tool_calls": [{
                    "id": "c1", "function": { "name": "f", "arguments": "{}" }
                }]},
                "finish_reason": "tool_calls"
            }]
        });
        let a = response_to_anthropic(&openai, "m");
        let content = a["content"].as_array().unwrap();
        assert_eq!(
            content.len(),
            1,
            "an empty text block reads as 'said nothing'"
        );
        assert_eq!(content[0]["type"], "tool_use");
    }

    #[test]
    fn stop_reasons_map_and_absent_stays_null() {
        assert_eq!(stop_reason(Some("stop")), json!("end_turn"));
        assert_eq!(stop_reason(Some("length")), json!("max_tokens"));
        assert_eq!(stop_reason(Some("tool_calls")), json!("tool_use"));
        assert_eq!(stop_reason(Some("content_filter")), json!("refusal"));
        assert_eq!(
            stop_reason(None),
            Value::Null,
            "absent means still streaming; inventing end_turn would claim the turn \
             finished normally when it may have been cut off"
        );
    }

    #[test]
    fn missing_usage_reports_zero_rather_than_omitting_the_field() {
        // Anthropic clients read usage unconditionally; an absent object would panic
        // some parsers.
        let a = response_to_anthropic(&json!({ "id": "x", "choices": [] }), "m");
        assert_eq!(a["usage"]["input_tokens"], 0);
        assert_eq!(a["usage"]["output_tokens"], 0);
        assert_eq!(a["content"].as_array().unwrap().len(), 0);
    }

    #[test]
    fn count_tokens_has_the_expected_shape() {
        assert_eq!(count_tokens_response(1234)["input_tokens"], 1234);
    }
}
