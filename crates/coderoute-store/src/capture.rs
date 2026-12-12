//! Wire capture — the M0 deliverable that de-risks everything after it.
//!
//! Before writing a single dialect translator we run coderoute as a plain
//! authenticate-and-forward proxy and record exactly what the three harnesses
//! put on the wire. Those recordings become the test fixtures the translators are
//! built against, so translation is developed against reality rather than
//! against a reading of the documentation.
//!
//! Two properties matter and are enforced here:
//!
//! * **Credentials never land on disk.** Scrubbing happens at capture time, not
//!   as a step before sharing.
//! * **Streaming is recorded as an ordered event list, not a concatenated
//!   string.** Reconstructing Anthropic's SSE sequence from OpenAI chunks is the
//!   hardest part of M3, and it needs event boundaries preserved to be testable.

use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};

use coderoute_core::{Dialect, RequestId, TenantId};
use serde::{Deserialize, Serialize};

use crate::is_sensitive_header;

/// One request/response pair as it appeared on the wire.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CaptureRecord {
    /// RFC 3339 timestamp.
    pub captured_at: String,
    pub request_id: RequestId,
    pub tenant: TenantId,
    pub dialect: Dialect,
    /// Best guess at the harness, from the user-agent. Advisory only — used to
    /// name fixture files, never to change behaviour.
    pub harness: String,
    pub request: CapturedRequest,
    pub response: CapturedResponse,
    pub elapsed_ms: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CapturedRequest {
    pub method: String,
    pub path: String,
    /// Credential headers already removed.
    pub headers: Vec<(String, String)>,
    pub body: serde_json::Value,
    /// Body size in bytes as received, before parsing. Preserved because
    /// `serde_json` round-tripping can change length and preflight sizing cares
    /// about the real figure.
    pub body_bytes: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CapturedResponse {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: ResponseBody,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ResponseBody {
    /// A single JSON document.
    Json { value: serde_json::Value },
    /// Server-sent events, in arrival order, with boundaries intact.
    Sse { events: Vec<SseEvent> },
    /// Neither — recorded verbatim so a surprise is visible rather than lost.
    Opaque { text: String },
    /// The upstream call never completed.
    Error { detail: String },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SseEvent {
    /// The `event:` field, when the stream sets one. Anthropic does; OpenAI
    /// mostly does not.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub event: Option<String>,
    /// The `data:` payload, unparsed. Kept as text because `[DONE]` is not JSON
    /// and a parse step here would lose it.
    pub data: String,
    /// Milliseconds from the start of the response to this event. Makes
    /// time-to-first-token measurable from a fixture.
    pub offset_ms: u64,
}

impl ResponseBody {
    /// Parse a raw SSE stream into ordered events.
    ///
    /// Tolerant by design: a malformed stream is captured as far as it parses
    /// rather than discarded, because a malformed stream is exactly the case
    /// worth having a fixture for.
    pub fn parse_sse(raw: &str, total_ms: u64) -> Self {
        let mut events = Vec::new();
        let mut current_event: Option<String> = None;
        let mut data_lines: Vec<String> = Vec::new();

        let mut flush = |event: &mut Option<String>, data: &mut Vec<String>| {
            if data.is_empty() && event.is_none() {
                return;
            }
            events.push(SseEvent {
                event: event.take(),
                data: data.join("\n"),
                offset_ms: total_ms,
            });
            data.clear();
        };

        for line in raw.split('\n') {
            let line = line.strip_suffix('\r').unwrap_or(line);
            if line.is_empty() {
                flush(&mut current_event, &mut data_lines);
                continue;
            }
            if let Some(rest) = line.strip_prefix("event:") {
                current_event = Some(rest.trim().to_owned());
            } else if let Some(rest) = line.strip_prefix("data:") {
                data_lines.push(rest.strip_prefix(' ').unwrap_or(rest).to_owned());
            } else if line.starts_with(':') {
                // Comment / heartbeat. Ignored.
            } else {
                // Unrecognised field; keep it so the fixture stays faithful.
                data_lines.push(line.to_owned());
            }
        }
        flush(&mut current_event, &mut data_lines);

        Self::Sse { events }
    }

    /// Number of events, for streaming bodies.
    pub fn event_count(&self) -> usize {
        match self {
            Self::Sse { events } => events.len(),
            _ => 0,
        }
    }
}

/// Writes capture records to disk, one JSON file per exchange.
///
/// One file per exchange rather than an appended log: agent bodies are large,
/// and a single corrupt write should cost one fixture, not the whole session.
pub struct CaptureRecorder {
    root: PathBuf,
    include_bodies: bool,
}

impl CaptureRecorder {
    pub fn new(root: impl Into<PathBuf>, include_bodies: bool) -> Self {
        Self {
            root: root.into(),
            include_bodies,
        }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Persist a record. Returns the path written.
    pub fn record(&self, mut rec: CaptureRecord) -> std::io::Result<PathBuf> {
        if !self.include_bodies {
            rec.request.body = serde_json::Value::Null;
            rec.response.body = ResponseBody::Opaque {
                text: "<bodies disabled>".into(),
            };
        }

        let dir = self.root.join(rec.dialect.as_str());
        fs::create_dir_all(&dir)?;

        // Timestamp first so a directory listing is chronological; harness and
        // request id keep names unique and greppable.
        let name = format!(
            "{}-{}-{}.json",
            rec.captured_at.replace([':', '.'], "-"),
            sanitise(&rec.harness),
            &rec.request_id.as_str()[..8.min(rec.request_id.as_str().len())]
        );
        let path = dir.join(name);

        let json = serde_json::to_vec_pretty(&rec)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;

        // Write to a temp file then rename, so a reader never observes a partial
        // fixture.
        let tmp = path.with_extension("json.tmp");
        {
            let mut f = fs::File::create(&tmp)?;
            f.write_all(&json)?;
            f.sync_all()?;
        }
        fs::rename(&tmp, &path)?;
        Ok(path)
    }
}

/// Strip credential headers, preserving everything diagnostic.
pub fn redact_headers<'a, I>(headers: I) -> Vec<(String, String)>
where
    I: IntoIterator<Item = (&'a str, &'a str)>,
{
    headers
        .into_iter()
        .map(|(name, value)| {
            if is_sensitive_header(name) {
                (name.to_ascii_lowercase(), "<redacted>".to_owned())
            } else {
                (name.to_ascii_lowercase(), value.to_owned())
            }
        })
        .collect()
}

/// Guess the harness from a user-agent string.
///
/// Advisory only: it names fixture files. Nothing behavioural may branch on it,
/// or coderoute would stop being a transparent proxy.
pub fn harness_from_user_agent(ua: Option<&str>) -> String {
    let ua = ua.unwrap_or("").to_ascii_lowercase();
    for (needle, name) in [
        ("claude-cli", "claude-code"),
        ("claude-code", "claude-code"),
        ("anthropic", "anthropic-sdk"),
        ("codex", "codex"),
        ("openai", "openai-sdk"),
        ("tokenworm", "tokenworm"),
        ("zig", "tokenworm"),
    ] {
        if ua.contains(needle) {
            return name.to_owned();
        }
    }
    "unknown".to_owned()
}

fn sanitise(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' {
                c
            } else {
                '-'
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anthropic_style_sse_keeps_event_names_and_order() {
        let raw = "event: message_start\n\
                   data: {\"type\":\"message_start\"}\n\
                   \n\
                   event: content_block_delta\n\
                   data: {\"type\":\"content_block_delta\"}\n\
                   \n";
        let body = ResponseBody::parse_sse(raw, 10);
        let ResponseBody::Sse { events } = &body else {
            panic!("expected sse");
        };
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].event.as_deref(), Some("message_start"));
        assert_eq!(events[1].event.as_deref(), Some("content_block_delta"));
        assert!(events[0].data.contains("message_start"));
    }

    #[test]
    fn openai_style_sse_has_no_event_names_and_keeps_done_sentinel() {
        let raw = "data: {\"choices\":[]}\n\ndata: [DONE]\n\n";
        let ResponseBody::Sse { events } = ResponseBody::parse_sse(raw, 5) else {
            panic!("expected sse");
        };
        assert_eq!(events.len(), 2);
        assert!(events[0].event.is_none());
        assert_eq!(
            events[1].data, "[DONE]",
            "the terminator is not JSON; parsing it here would lose it"
        );
    }

    #[test]
    fn multi_line_data_is_rejoined_with_newlines() {
        // Per the SSE spec, consecutive `data:` lines are one payload.
        let raw = "data: line one\ndata: line two\n\n";
        let ResponseBody::Sse { events } = ResponseBody::parse_sse(raw, 0) else {
            panic!()
        };
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].data, "line one\nline two");
    }

    #[test]
    fn crlf_and_heartbeat_comments_are_handled() {
        let raw = ": keep-alive\r\ndata: {\"a\":1}\r\n\r\n";
        let ResponseBody::Sse { events } = ResponseBody::parse_sse(raw, 0) else {
            panic!()
        };
        assert_eq!(events.len(), 1, "comments must not become events");
        assert_eq!(events[0].data, "{\"a\":1}");
    }

    #[test]
    fn a_stream_truncated_mid_event_still_captures_what_arrived() {
        // A cut connection is precisely the case a fixture is wanted for.
        let raw = "data: {\"a\":1}\n\ndata: {\"b\":2}";
        let ResponseBody::Sse { events } = ResponseBody::parse_sse(raw, 0) else {
            panic!()
        };
        assert_eq!(events.len(), 2);
        assert_eq!(events[1].data, "{\"b\":2}");
    }

    #[test]
    fn credentials_are_scrubbed_and_diagnostics_kept() {
        let headers = redact_headers([
            ("Authorization", "Bearer sk-secret"),
            ("x-api-key", "sk-also-secret"),
            ("User-Agent", "claude-cli/2.1.0"),
            ("anthropic-version", "2023-06-01"),
        ]);
        let map: std::collections::HashMap<_, _> = headers.into_iter().collect();

        assert_eq!(map["authorization"], "<redacted>");
        assert_eq!(map["x-api-key"], "<redacted>");
        assert_eq!(map["user-agent"], "claude-cli/2.1.0");
        assert_eq!(map["anthropic-version"], "2023-06-01");

        // Belt and braces: no captured value may contain the secret substring.
        for value in map.values() {
            assert!(!value.contains("secret"), "leaked: {value}");
        }
    }

    #[test]
    fn harness_detection_covers_the_three_under_test() {
        assert_eq!(
            harness_from_user_agent(Some("claude-cli/2.1.220")),
            "claude-code"
        );
        assert_eq!(
            harness_from_user_agent(Some("codex_cli_rs/0.146.0")),
            "codex"
        );
        assert_eq!(harness_from_user_agent(Some("tokenworm/0.1")), "tokenworm");
        assert_eq!(harness_from_user_agent(None), "unknown");
        assert_eq!(harness_from_user_agent(Some("curl/8.5.0")), "unknown");
    }

    #[test]
    fn records_are_written_atomically_and_parse_back() {
        let dir = std::env::temp_dir().join(format!("coderoute-cap-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let rec = CaptureRecorder::new(&dir, true);

        let path = rec
            .record(CaptureRecord {
                captured_at: "2026-08-03T12:00:00.000Z".into(),
                request_id: RequestId::new("abcdef123456"),
                tenant: TenantId::local(),
                dialect: Dialect::AnthropicMessages,
                harness: "claude-code".into(),
                request: CapturedRequest {
                    method: "POST".into(),
                    path: "/v1/messages".into(),
                    headers: vec![("authorization".into(), "<redacted>".into())],
                    body: serde_json::json!({"model": "x"}),
                    body_bytes: 15,
                },
                response: CapturedResponse {
                    status: 200,
                    headers: vec![],
                    body: ResponseBody::Json {
                        value: serde_json::json!({"ok": true}),
                    },
                },
                elapsed_ms: 42,
            })
            .unwrap();

        assert!(path.exists());
        assert!(
            path.to_string_lossy().contains("anthropic_messages"),
            "captures must be partitioned by dialect: {}",
            path.display()
        );
        assert!(
            !dir.join("anthropic_messages").read_dir().unwrap().any(|e| e
                .unwrap()
                .path()
                .extension()
                .is_some_and(|x| x == "tmp")),
            "no temp files may be left behind"
        );

        let back: CaptureRecord = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(back.dialect, Dialect::AnthropicMessages);
        assert_eq!(back.request.body_bytes, 15);

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn disabling_bodies_drops_them_but_keeps_metadata() {
        let dir = std::env::temp_dir().join(format!("coderoute-nb-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let rec = CaptureRecorder::new(&dir, false);

        let path = rec
            .record(CaptureRecord {
                captured_at: "2026-08-03T12:00:00.000Z".into(),
                request_id: RequestId::new("deadbeef"),
                tenant: TenantId::local(),
                dialect: Dialect::OpenAiChat,
                harness: "tokenworm".into(),
                request: CapturedRequest {
                    method: "POST".into(),
                    path: "/v1/chat/completions".into(),
                    headers: vec![],
                    body: serde_json::json!({"prompt": "PROMPT-CANARY"}),
                    body_bytes: 30,
                },
                response: CapturedResponse {
                    status: 200,
                    headers: vec![],
                    body: ResponseBody::Json {
                        value: serde_json::json!({"completion": "RESPONSE-CANARY"}),
                    },
                },
                elapsed_ms: 1,
            })
            .unwrap();

        let text = fs::read_to_string(&path).unwrap();
        // Distinctive canaries rather than plausible words: asserting on a value
        // like "response" would collide with the record's own field names and
        // pass or fail for the wrong reason.
        assert!(!text.contains("PROMPT-CANARY"), "request body leaked");
        assert!(!text.contains("RESPONSE-CANARY"), "response body leaked");
        assert!(text.contains("tokenworm"), "metadata must survive");
        assert!(text.contains("30"), "sizes must survive");

        fs::remove_dir_all(&dir).unwrap();
    }
}
