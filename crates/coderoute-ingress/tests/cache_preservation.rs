//! The cache-preservation gate.
//!
//! This is a **CI gate, not a dashboard**. It exists because non-deterministic or
//! prefix-unstable translation is the one failure mode that is both expensive and
//! completely silent: nothing errors, nothing looks wrong, the upstream simply stops
//! reusing a prefix that was already paid for and every turn is billed at full price.
//! `docs/cache-economics.md` puts the measured cost of one such miss at 4.0x the turn.
//!
//! Two properties are asserted here, and the second matters more than the first.
//!
//! 1. **Determinism** — the same request translates to the same bytes, every time.
//! 2. **Prefix stability** — translating turn N+1 must not change the bytes of turns
//!    0..N. This is the property that actually preserves an upstream cache. A translator
//!    can be perfectly deterministic and still destroy caching, by re-rendering earlier
//!    messages differently once a later one arrives.
//!
//! What is *not* asserted here, and why: the live
//! `usage.cache_read_input_tokens`-through-the-proxy-versus-direct comparison. It needs an
//! upstream that both reports that field and honours `cache_control`. Ollama Cloud has no
//! prompt-cache concept, and OpenRouter needs `OPENROUTER_API_KEY`, which is not set. The
//! properties below are the parts that can be established without it — and they are the
//! parts that catch a coderoute bug, as opposed to measuring an upstream.

use coderoute_ingress::dialects::anthropic::request_to_openai;
use serde_json::{Value, json};

/// A realistic agent request: a large tool set, a multi-block system prompt with
/// breakpoints, and a conversation of `turns` message pairs.
///
/// Shaped after the captured Claude Code request rather than invented — 29 tools, a system
/// prompt split into cached blocks, and `cache_control` on the last content block, which is
/// what a real harness sends.
fn session(turns: usize) -> Value {
    let tools: Vec<Value> = (0..29)
        .map(|i| {
            json!({
                "name": format!("tool_{i}"),
                "description": format!("Tool number {i} that does something useful"),
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "a filesystem path" },
                        "count": { "type": "integer" }
                    },
                    "required": ["path"]
                }
            })
        })
        .collect();

    let mut messages = Vec::new();
    for i in 0..turns {
        messages.push(json!({
            "role": "user",
            "content": [{ "type": "text", "text": format!("User turn {i}: please read a file") }]
        }));
        messages.push(json!({
            "role": "assistant",
            "content": [
                { "type": "text", "text": format!("Assistant turn {i}: reading it now") },
                { "type": "tool_use", "id": format!("toolu_{i}"), "name": "tool_0",
                  "input": { "path": format!("/src/file_{i}.rs") } }
            ]
        }));
        messages.push(json!({
            "role": "user",
            "content": [{ "type": "tool_result", "tool_use_id": format!("toolu_{i}"),
                          "content": format!("contents of file {i}") }]
        }));
    }

    json!({
        "model": "claude-opus-5",
        "max_tokens": 32000,
        "stream": true,
        "system": [
            { "type": "text", "text": "You are Claude Code, Anthropic's CLI for coding." },
            { "type": "text", "text": "Follow the repository conventions.",
              "cache_control": { "type": "ephemeral" } }
        ],
        "tools": tools,
        "messages": messages
    })
}

/// Count `cache_control` markers anywhere in a value.
fn breakpoints(v: &Value) -> usize {
    fn walk(v: &Value, n: &mut usize) {
        match v {
            Value::Object(m) => {
                if m.contains_key("cache_control") {
                    *n += 1;
                }
                for (_, x) in m {
                    walk(x, n);
                }
            }
            Value::Array(a) => a.iter().for_each(|x| walk(x, n)),
            _ => {}
        }
    }
    let mut n = 0;
    walk(v, &mut n);
    n
}

fn canonical(v: &Value) -> String {
    serde_json::to_string(v).expect("serialising a Value cannot fail")
}

#[test]
fn translation_is_byte_deterministic_on_a_realistic_request() {
    // The existing unit test covers a five-field toy request. This one has 29 tool schemas
    // with nested objects and a 30-turn conversation, which is where map iteration order
    // would actually show up if `preserve_order` were ever dropped from the serde_json
    // feature set.
    let req = session(30);
    let first = canonical(&request_to_openai(&req).unwrap().body);

    for i in 0..200 {
        let again = canonical(&request_to_openai(&req).unwrap().body);
        assert_eq!(
            again, first,
            "translation diverged on iteration {i}; any drift silently zeroes the \
             upstream prefix cache with no error anywhere"
        );
    }
}

#[test]
fn appending_a_turn_does_not_rewrite_the_prefix() {
    // The gate. The upstream renders tools, then system, then messages in order, and
    // matches its cache on an exact byte prefix. So every element of that render which
    // existed before this turn must serialise identically now.
    //
    // A translator can be flawlessly deterministic and still fail this — by numbering
    // tool calls globally, or by folding a later message's content into an earlier one.
    // Determinism alone would not catch it, and neither would any response assertion.
    for turns in [1usize, 5, 20] {
        let before = request_to_openai(&session(turns)).unwrap().body;
        let after = request_to_openai(&session(turns + 1)).unwrap().body;

        assert_eq!(
            canonical(&before["tools"]),
            canonical(&after["tools"]),
            "tool schemas render first and are invariant; a change here invalidates the \
             entire cached prefix"
        );

        let before_msgs = before["messages"].as_array().expect("messages array");
        let after_msgs = after["messages"].as_array().expect("messages array");
        assert!(
            after_msgs.len() > before_msgs.len(),
            "the {turns}-turn and {}-turn sessions must actually differ in length",
            turns + 1
        );

        for (i, msg) in before_msgs.iter().enumerate() {
            assert_eq!(
                canonical(msg),
                canonical(&after_msgs[i]),
                "message {i} of {} re-rendered differently once turn {} was appended — \
                 the upstream would treat the whole prefix as new and rebill it",
                before_msgs.len(),
                turns + 1
            );
        }
    }
}

#[test]
fn a_changed_system_prompt_is_the_only_thing_that_moves_the_prefix() {
    // The converse check, so the test above cannot pass by the translator simply ignoring
    // its input. Editing the system prompt *must* change the rendered prefix, because that
    // is a genuine cache invalidation the router needs to see.
    let base = session(3);
    let mut edited = base.clone();
    edited["system"][0]["text"] = json!("You are a different assistant entirely.");

    let a = request_to_openai(&base).unwrap().body;
    let b = request_to_openai(&edited).unwrap().body;
    assert_ne!(
        canonical(&a["messages"][0]),
        canonical(&b["messages"][0]),
        "the flattened system message must reflect a changed system prompt"
    );
}

#[test]
fn dropped_cache_breakpoints_are_reported_rather_than_silently_discarded() {
    // Measured against the real capture, this translation took 3 `cache_control` markers
    // in and emitted 0 — while reporting four *other* dropped fields and not this one. The
    // one lossy field that costs money was the one field not mentioned.
    //
    // Whether to forward breakpoints at all is upstream-dependent: Ollama Cloud has no
    // prompt cache, and OpenRouter honours them only for models that support caching. So
    // dropping them can be correct. Dropping them *silently* cannot be, because the
    // symptom — a cache that never warms — is indistinguishable from the proxy working.
    let req = session(2);
    let inbound = breakpoints(&req);
    assert!(inbound > 0, "the fixture must actually carry breakpoints");

    let t = request_to_openai(&req).unwrap();
    let outbound = breakpoints(&t.body);

    if outbound < inbound {
        assert!(
            t.dropped.iter().any(|d| d.contains("cache_control")),
            "{} of {inbound} breakpoints were dropped but `dropped` does not mention \
             cache_control — it reported {:?}",
            inbound - outbound,
            t.dropped
        );
    }
}

#[test]
fn the_real_captured_request_translates_stably() {
    // Runs only when a capture is present. `fixtures/raw` is gitignored — it holds a real
    // system prompt and tool schemas — so CI exercises the synthetic fixtures above and
    // this adds the real wire body when someone has one locally.
    let dir = std::path::Path::new("../../fixtures/raw/anthropic_messages");
    let Ok(entries) = std::fs::read_dir(dir) else {
        eprintln!("skipping: no captures at {}", dir.display());
        return;
    };

    let mut checked = 0;
    for entry in entries.flatten() {
        let Ok(raw) = std::fs::read(entry.path()) else {
            continue;
        };
        let Ok(record) = serde_json::from_slice::<Value>(&raw) else {
            continue;
        };
        let Some(body) = record.get("request").and_then(|r| r.get("body")) else {
            continue;
        };
        let inbound: Value = match body {
            Value::String(s) => match serde_json::from_str(s) {
                Ok(v) => v,
                Err(_) => continue,
            },
            other => other.clone(),
        };

        let Ok(first) = request_to_openai(&inbound) else {
            continue;
        };
        let first = canonical(&first.body);
        for _ in 0..20 {
            assert_eq!(
                canonical(&request_to_openai(&inbound).unwrap().body),
                first,
                "real captured request {} translated non-deterministically",
                entry.file_name().to_string_lossy()
            );
        }
        checked += 1;
    }
    eprintln!("checked {checked} real captured request(s)");
}
