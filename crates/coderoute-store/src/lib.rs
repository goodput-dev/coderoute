//! Storage: wire captures, decision traces, session state.
//!
//! Backed by SQLite in single-node mode. The trace table is not analytics — with
//! pooled upstream credentials the provider invoice is a single number, so these
//! rows are the only per-tenant cost record that exists. They are written
//! synchronously and never sampled.

pub mod audit;
pub mod capture;
pub mod metrics;
pub mod outcomes;
pub mod redis_session;
pub mod regret;
pub mod rollup;
pub mod session;
pub mod shared_session;
pub mod trace;

pub use audit::{AuditLog, Entry as AuditEntry};
pub use capture::{
    CaptureRecord, CaptureRecorder, CapturedRequest, CapturedResponse, ResponseBody,
};
pub use metrics::{Metrics, render as render_metrics};
pub use outcomes::{Posterior, Report, Verdict, session_id};
pub use redis_session::RedisSessions;
pub use rollup::{Instance, Rollup};
pub use session::{InProcessSessions, SessionState, SessionStore};
pub use shared_session::SharedSessions;
pub use trace::{CacheAlarm, Outcome, TraceStore};

/// Header names never written to a capture or trace.
///
/// Captures are shared as test fixtures, so credentials must be scrubbed at the
/// point of capture rather than before sharing — a redaction step you have to
/// remember is one you will forget.
pub const REDACTED_HEADERS: &[&str] = &[
    "authorization",
    "x-api-key",
    "api-key",
    "cookie",
    "set-cookie",
    "proxy-authorization",
    "x-goog-api-key",
];

/// Whether a header must be scrubbed.
pub fn is_sensitive_header(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    REDACTED_HEADERS.contains(&lower.as_str())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn credential_headers_are_recognised_case_insensitively() {
        assert!(is_sensitive_header("Authorization"));
        assert!(is_sensitive_header("AUTHORIZATION"));
        assert!(is_sensitive_header("x-api-key"));
        assert!(is_sensitive_header("X-Api-Key"));
    }

    #[test]
    fn diagnostic_headers_are_kept() {
        // These are exactly what makes a fixture useful: they identify the
        // harness and the API version it expects.
        for keep in [
            "user-agent",
            "content-type",
            "anthropic-version",
            "anthropic-beta",
            "accept",
        ] {
            assert!(!is_sensitive_header(keep), "{keep} should be retained");
        }
    }
}
