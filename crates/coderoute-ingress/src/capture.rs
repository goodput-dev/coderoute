//! Capture mode — a transparent recording proxy.
//!
//! This is milestone M0, and it exists to remove guesswork from every milestone
//! after it. Rather than writing dialect translators from a reading of three
//! specifications, we sit in the path, forward each harness's traffic to the
//! vendor it already talks to, and record exactly what crossed the wire. Those
//! recordings become the fixtures the translators are developed against.
//!
//! The design decision that makes this work: **the client's own credential is
//! forwarded verbatim to the real vendor endpoint.** Claude Code's token reaches
//! Anthropic, Codex's reaches OpenAI, tokenworm's reaches Ollama Cloud. So no
//! coderoute credential is needed, no routing decision is taken, and each harness
//! completes real work at full fidelity — including the multi-turn tool loops that
//! are the interesting part and the hardest to synthesise by hand.
//!
//! Because it is a pure relay, the proxy must be scrupulous about two things:
//! the request path is preserved exactly (so forward targets are *origins*, never
//! base paths with their own `/v1`), and streaming responses are relayed chunk by
//! chunk while being recorded, so a harness's time-to-first-token is unaffected
//! by the fact that it is being observed.

use std::{collections::BTreeMap, sync::Arc, time::Instant};

use axum::{
    Router,
    body::Body,
    extract::{Request, State},
    http::{StatusCode, Uri},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use bytes::Bytes;
use coderoute_core::{Dialect, RequestId, TenantId};
use coderoute_store::{
    CaptureRecord, CaptureRecorder, CapturedRequest, CapturedResponse, ResponseBody,
    capture::{harness_from_user_agent, redact_headers},
};
use futures::StreamExt;
use tracing::{info, warn};

use crate::headers;

/// Where each dialect's traffic is forwarded.
///
/// Values are **origins** (`https://api.anthropic.com`), not base paths. The
/// inbound path is appended verbatim, which is what keeps the capture faithful —
/// a rewritten path would produce a fixture of a request nobody actually sent.
#[derive(Clone, Debug)]
pub struct ForwardTargets {
    map: BTreeMap<&'static str, String>,
}

impl Default for ForwardTargets {
    fn default() -> Self {
        let mut map = BTreeMap::new();
        map.insert(
            Dialect::AnthropicMessages.as_str(),
            "https://api.anthropic.com".to_owned(),
        );
        map.insert(
            Dialect::OpenAiResponses.as_str(),
            "https://api.openai.com".to_owned(),
        );
        // Defaults to Ollama Cloud rather than OpenAI: the OpenAI-chat surface is
        // what tokenworm uses, and tokenworm is configured against Ollama Cloud.
        map.insert(
            Dialect::OpenAiChat.as_str(),
            "https://ollama.com".to_owned(),
        );
        Self { map }
    }
}

impl ForwardTargets {
    pub fn origin(&self, dialect: Dialect) -> Option<&str> {
        self.map.get(dialect.as_str()).map(String::as_str)
    }

    pub fn set(&mut self, dialect: Dialect, origin: impl Into<String>) {
        let origin = origin.into();
        // A trailing slash here doubles up against the inbound path and yields a
        // 404 that looks like an upstream problem.
        self.map
            .insert(dialect.as_str(), origin.trim_end_matches('/').to_owned());
    }
}

#[derive(Clone)]
pub struct CaptureConfig {
    pub targets: ForwardTargets,
    pub recorder: Arc<CaptureRecorder>,
    pub client: reqwest::Client,
}

struct AppState {
    cfg: CaptureConfig,
}

/// Build the capture-mode router.
///
/// Every dialect surface a harness might touch is present, including the probe
/// endpoints (`GET /v1/models`, `count_tokens`). A missing probe endpoint makes a
/// harness fail at startup, before it produces the traffic worth capturing.
pub fn build_router(cfg: CaptureConfig) -> Router {
    let state = Arc::new(AppState { cfg });

    Router::new()
        .route("/healthz", get(healthz))
        // OpenAI chat — tokenworm, and Codex with wire_api = "chat".
        .route("/v1/chat/completions", post(relay))
        .route("/v1/completions", post(relay))
        // Anthropic Messages — headless Claude Code.
        .route("/v1/messages", post(relay))
        .route("/v1/messages/count_tokens", post(relay))
        // OpenAI Responses — Codex's native wire API.
        .route("/v1/responses", post(relay))
        // Probes. Harnesses call these before doing any real work.
        .route("/v1/models", get(relay))
        .route("/v1/models/{*rest}", get(relay))
        .route("/api/tags", get(relay))
        .route("/api/show", post(relay))
        .with_state(state)
}

async fn healthz() -> &'static str {
    "ok\n"
}

/// Bind and serve until Ctrl-C or SIGTERM.
///
/// Lives here rather than in the CLI so the binary needs no HTTP-server
/// dependency, and so graceful shutdown is not something each entry point has to
/// remember. Draining matters more than usual in capture mode: an abrupt exit
/// loses the record for whatever stream is still in flight, which is reliably the
/// longest and most interesting one.
pub async fn serve(bind: &str, cfg: CaptureConfig) -> std::io::Result<()> {
    let router = build_router(cfg);
    let listener = tokio::net::TcpListener::bind(bind).await?;
    axum::serve(listener, router)
        .with_graceful_shutdown(shutdown_signal())
        .await
}

pub(crate) async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
    info!("shutdown signal received; draining in-flight captures");
}

/// Classify an inbound path into a dialect.
///
/// Path-based rather than body-based: it must work before the body is read, and
/// it must not depend on fields whose presence varies between harnesses.
fn dialect_for_path(path: &str) -> Dialect {
    if path.starts_with("/v1/messages") {
        Dialect::AnthropicMessages
    } else if path.starts_with("/v1/responses") {
        Dialect::OpenAiResponses
    } else {
        Dialect::OpenAiChat
    }
}

async fn relay(State(state): State<Arc<AppState>>, req: Request) -> Response {
    let started = Instant::now();
    let request_id = RequestId::generate();

    let method = req.method().clone();
    let uri: Uri = req.uri().clone();
    let path_and_query = uri
        .path_and_query()
        .map(|pq| pq.as_str().to_owned())
        .unwrap_or_else(|| uri.path().to_owned());
    let dialect = dialect_for_path(uri.path());
    let req_headers = req.headers().clone();

    let Some(origin) = state.cfg.targets.origin(dialect) else {
        return error_response(
            StatusCode::BAD_GATEWAY,
            &format!("no forward target configured for dialect {dialect}"),
        );
    };
    let url = format!("{origin}{path_and_query}");

    let body_bytes = match axum::body::to_bytes(req.into_body(), usize::MAX).await {
        Ok(b) => b,
        Err(e) => {
            return error_response(StatusCode::BAD_REQUEST, &format!("reading body: {e}"));
        }
    };

    let harness = harness_from_user_agent(
        req_headers
            .get(axum::http::header::USER_AGENT)
            .and_then(|v| v.to_str().ok()),
    );

    info!(
        %request_id, %dialect, %harness, %method,
        path = %uri.path(), bytes = body_bytes.len(),
        "capture: relaying"
    );

    // Build the outbound request. Credentials ride along untouched — that is the
    // whole point of this mode.
    let mut outbound = state.cfg.client.request(method.clone(), &url);
    for (name, value) in headers::forwardable(&req_headers) {
        outbound = outbound.header(name, value);
    }
    if !body_bytes.is_empty() {
        outbound = outbound.body(body_bytes.clone());
    }

    let captured_request = CapturedRequest {
        method: method.to_string(),
        path: path_and_query.clone(),
        headers: redact_headers(
            headers::as_str_pairs(&req_headers)
                .iter()
                .map(|(k, v)| (k.as_str(), v.as_str()))
                .collect::<Vec<_>>(),
        ),
        // Bodies are JSON in practice; a non-JSON body is preserved as a string
        // rather than dropped, so the surprise stays visible.
        body: serde_json::from_slice(&body_bytes).unwrap_or_else(|_| {
            serde_json::Value::String(String::from_utf8_lossy(&body_bytes).into_owned())
        }),
        body_bytes: body_bytes.len(),
    };

    let upstream = match outbound.send().await {
        Ok(r) => r,
        Err(e) => {
            // A failed upstream call is still worth a fixture: it is how timeout
            // and connection-reset handling gets tested later.
            record(
                &state,
                CaptureRecord {
                    captured_at: now_rfc3339(),
                    request_id: request_id.clone(),
                    tenant: TenantId::local(),
                    dialect,
                    harness,
                    request: captured_request,
                    response: CapturedResponse {
                        status: 0,
                        headers: vec![],
                        body: ResponseBody::Error {
                            detail: e.to_string(),
                        },
                    },
                    elapsed_ms: started.elapsed().as_millis() as u64,
                },
            );
            return error_response(StatusCode::BAD_GATEWAY, &format!("upstream: {e}"));
        }
    };

    let status = upstream.status();
    let up_headers = upstream.headers().clone();
    let streaming = headers::is_sse(&up_headers);

    let mut response = Response::builder().status(status);
    for (name, value) in headers::response_forwardable(&up_headers) {
        response = response.header(name, value);
    }

    if !streaming {
        let bytes = upstream.bytes().await.unwrap_or_default();
        record(
            &state,
            CaptureRecord {
                captured_at: now_rfc3339(),
                request_id: request_id.clone(),
                tenant: TenantId::local(),
                dialect,
                harness,
                request: captured_request,
                response: CapturedResponse {
                    status: status.as_u16(),
                    headers: redact_headers(
                        headers::as_str_pairs(&up_headers)
                            .iter()
                            .map(|(k, v)| (k.as_str(), v.as_str()))
                            .collect::<Vec<_>>(),
                    ),
                    body: body_of(&bytes),
                },
                elapsed_ms: started.elapsed().as_millis() as u64,
            },
        );
        return response
            .body(Body::from(bytes))
            .unwrap_or_else(|e| error_response(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()));
    }

    // Streaming: relay each chunk as it arrives while accumulating a copy for the
    // record. Buffering the whole stream before replying would hide latency
    // regressions and change the harness's own timing behaviour.
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(64);
    let state_for_task = state.clone();
    let rid = request_id.clone();
    let up_headers_for_task = up_headers.clone();

    tokio::spawn(async move {
        let mut accumulated = Vec::new();
        let mut stream = upstream.bytes_stream();
        let mut send_failed = false;

        while let Some(chunk) = stream.next().await {
            match chunk {
                Ok(bytes) => {
                    accumulated.extend_from_slice(&bytes);
                    // A disconnected client stops the relay but must not stop the
                    // capture: a half-finished stream is a fixture worth keeping.
                    if !send_failed && tx.send(Ok(bytes)).await.is_err() {
                        send_failed = true;
                    }
                }
                Err(e) => {
                    warn!(%rid, error = %e, "capture: upstream stream error");
                    let _ = tx.send(Err(std::io::Error::other(e.to_string()))).await;
                    break;
                }
            }
        }
        drop(tx);

        let elapsed = started.elapsed().as_millis() as u64;
        let text = String::from_utf8_lossy(&accumulated).into_owned();
        record(
            &state_for_task,
            CaptureRecord {
                captured_at: now_rfc3339(),
                request_id: rid,
                tenant: TenantId::local(),
                dialect,
                harness,
                request: captured_request,
                response: CapturedResponse {
                    status: status.as_u16(),
                    headers: redact_headers(
                        headers::as_str_pairs(&up_headers_for_task)
                            .iter()
                            .map(|(k, v)| (k.as_str(), v.as_str()))
                            .collect::<Vec<_>>(),
                    ),
                    body: ResponseBody::parse_sse(&text, elapsed),
                },
                elapsed_ms: elapsed,
            },
        );
    });

    response
        .body(Body::from_stream(
            tokio_stream::wrappers::ReceiverStream::new(rx),
        ))
        .unwrap_or_else(|e| error_response(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()))
}

/// Classify a non-streaming body.
fn body_of(bytes: &[u8]) -> ResponseBody {
    match serde_json::from_slice(bytes) {
        Ok(value) => ResponseBody::Json { value },
        Err(_) => ResponseBody::Opaque {
            text: String::from_utf8_lossy(bytes).into_owned(),
        },
    }
}

/// Persist a record. A capture failure is logged, never propagated — losing a
/// fixture must not fail the harness's request.
fn record(state: &AppState, rec: CaptureRecord) {
    let events = rec.response.body.event_count();
    let request_id = rec.request_id.clone();
    let status = rec.response.status;
    match state.cfg.recorder.record(rec) {
        Ok(path) => info!(%request_id, status, events, path = %path.display(), "capture: recorded"),
        Err(e) => warn!(%request_id, error = %e, "capture: failed to record"),
    }
}

fn error_response(status: StatusCode, detail: &str) -> Response {
    (
        status,
        axum::Json(serde_json::json!({
            "error": { "type": "coderoute_proxy_error", "message": detail }
        })),
    )
        .into_response()
}

fn now_rfc3339() -> String {
    time::OffsetDateTime::now_utc()
        .format(&time::format_description::well_known::Rfc3339)
        .unwrap_or_else(|_| "unknown".to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_classify_to_the_right_dialect() {
        assert_eq!(
            dialect_for_path("/v1/chat/completions"),
            Dialect::OpenAiChat
        );
        assert_eq!(dialect_for_path("/v1/messages"), Dialect::AnthropicMessages);
        assert_eq!(
            dialect_for_path("/v1/messages/count_tokens"),
            Dialect::AnthropicMessages,
            "count_tokens is part of the Anthropic surface and must forward to \
             the same origin as /v1/messages"
        );
        assert_eq!(dialect_for_path("/v1/responses"), Dialect::OpenAiResponses);
    }

    #[test]
    fn default_targets_cover_all_three_dialects() {
        let t = ForwardTargets::default();
        for d in Dialect::ALL {
            let origin = t.origin(d).unwrap_or_else(|| panic!("missing {d}"));
            assert!(origin.starts_with("https://"), "{d}: {origin}");
            assert!(
                !origin.ends_with('/'),
                "{d}: a trailing slash doubles against the inbound path"
            );
            assert!(
                !origin.contains("/v1"),
                "{d}: targets are origins, not base paths — the inbound path \
                 already carries /v1 and appending would produce /v1/v1"
            );
        }
    }

    #[test]
    fn setting_a_target_normalises_a_trailing_slash() {
        let mut t = ForwardTargets::default();
        t.set(Dialect::OpenAiChat, "https://openrouter.ai/");
        assert_eq!(t.origin(Dialect::OpenAiChat), Some("https://openrouter.ai"));
    }

    #[test]
    fn url_composition_preserves_path_and_query() {
        let mut t = ForwardTargets::default();
        t.set(Dialect::AnthropicMessages, "https://api.anthropic.com");
        let origin = t.origin(Dialect::AnthropicMessages).unwrap();
        assert_eq!(
            format!("{origin}{}", "/v1/messages?beta=true"),
            "https://api.anthropic.com/v1/messages?beta=true"
        );
    }

    #[test]
    fn json_and_non_json_bodies_are_both_classified() {
        assert!(matches!(
            body_of(br#"{"ok":true}"#),
            ResponseBody::Json { .. }
        ));
        assert!(matches!(
            body_of(b"upstream is down"),
            ResponseBody::Opaque { .. }
        ));
    }
}
