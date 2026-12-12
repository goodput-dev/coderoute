//! Header handling for proxying.
//!
//! Getting this wrong is subtle rather than loud. Forward a stale
//! `content-length` and the upstream rejects a body it could have read; forward
//! `accept-encoding` and you hand back bytes the client cannot decode; drop
//! `anthropic-beta` and a feature silently disappears. So the rule is: strip only
//! what is genuinely connection-scoped, and pass everything else through
//! untouched — including credentials, which in capture mode belong to the client
//! and are meant to reach the vendor.

use http::{HeaderMap, HeaderName, HeaderValue};

/// Headers that describe *this* hop and must not be relayed to the next one.
const HOP_BY_HOP: &[&str] = &[
    "host",
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    // Recomputed by the outbound client from the body we hand it.
    "content-length",
    // We buffer or re-stream the body ourselves, so we must not advertise an
    // encoding we are not going to apply.
    "accept-encoding",
];

/// Response headers that belong to the upstream connection, not the payload.
const RESPONSE_STRIP: &[&str] = &[
    "connection",
    "keep-alive",
    "transfer-encoding",
    "content-length",
    "content-encoding",
];

pub fn is_hop_by_hop(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    HOP_BY_HOP.contains(&lower.as_str())
}

pub fn strip_from_response(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    RESPONSE_STRIP.contains(&lower.as_str())
}

/// Copy request headers for the outbound call, dropping hop-by-hop entries.
///
/// A faithful relay: this is what capture mode wants, because capture exists to record what the
/// harness really sent and what the vendor really answered. Routed traffic wants
/// [`forwardable_routed`] instead.
pub fn forwardable(headers: &HeaderMap) -> Vec<(HeaderName, HeaderValue)> {
    headers
        .iter()
        .filter(|(name, _)| !is_hop_by_hop(name.as_str()))
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect()
}

/// As [`forwardable`], and also drops `user-agent`.
///
/// On the routed path coderoute is the client, not a wire tap: it chose the model, holds the
/// credential, and owns the connection. Relaying the harness's `user-agent` overrides the one the
/// egress client sets and presents someone else's identity to the upstream.
///
/// That is not cosmetic. OpenCode sits behind Cloudflare, which answers an unrecognised client
/// signature with `403` and an HTML challenge page — no JSON, no mention of the model or the key.
/// Routed through coderoute, an identical request succeeded from `curl` and failed from
/// `Python-urllib/3.12`, because the harness's user-agent was the one reaching Cloudflare. Every
/// model on that upstream was unusable from one client and fine from another, which reads as an
/// upstream outage rather than a header.
///
/// Capture mode deliberately keeps [`forwardable`]: there, relaying the harness's identity is the
/// entire point.
pub fn forwardable_routed(headers: &HeaderMap) -> Vec<(HeaderName, HeaderValue)> {
    forwardable(headers)
        .into_iter()
        .filter(|(name, _)| name.as_str() != "user-agent")
        .collect()
}

/// Copy upstream response headers for the downstream reply.
pub fn response_forwardable(headers: &HeaderMap) -> Vec<(HeaderName, HeaderValue)> {
    headers
        .iter()
        .filter(|(name, _)| !strip_from_response(name.as_str()))
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect()
}

/// Header name/value pairs as UTF-8 strings, for capture records.
///
/// Non-UTF-8 values are rendered rather than dropped, so a surprising header is
/// visible in the fixture instead of silently absent.
pub fn as_str_pairs(headers: &HeaderMap) -> Vec<(String, String)> {
    headers
        .iter()
        .map(|(name, value)| {
            (
                name.as_str().to_owned(),
                value
                    .to_str()
                    .map(str::to_owned)
                    .unwrap_or_else(|_| format!("<{} non-utf8 bytes>", value.len())),
            )
        })
        .collect()
}

/// Whether a response is a server-sent event stream.
pub fn is_sse(headers: &HeaderMap) -> bool {
    headers
        .get(http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.starts_with("text/event-stream"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The routed path must present coderoute's identity, not the harness's. Relaying it produced a
    /// Cloudflare 403 on a whole upstream for one client and not another — a failure that looks
    /// nothing like a header problem from either end.
    #[test]
    fn the_routed_path_does_not_relay_the_client_user_agent() {
        let h = map(&[
            ("user-agent", "Python-urllib/3.12"),
            ("authorization", "Bearer k"),
            ("anthropic-beta", "prompt-caching-2024-07-31"),
        ]);
        let names: Vec<String> = forwardable_routed(&h)
            .iter()
            .map(|(n, _)| n.as_str().to_owned())
            .collect();
        assert!(!names.contains(&"user-agent".to_owned()), "{names:?}");
        // Everything else still goes through: the point is one header, not a new allowlist.
        assert!(names.contains(&"authorization".to_owned()), "{names:?}");
        assert!(names.contains(&"anthropic-beta".to_owned()), "{names:?}");
    }

    /// Capture mode is a wire tap and must stay faithful, including the harness's identity — the
    /// fixtures it records are only worth having if they are what the harness actually sent.
    #[test]
    fn capture_still_relays_the_client_user_agent() {
        let h = map(&[("user-agent", "claude-code/1.2.3")]);
        let names: Vec<String> = forwardable(&h)
            .iter()
            .map(|(n, _)| n.as_str().to_owned())
            .collect();
        assert!(names.contains(&"user-agent".to_owned()), "{names:?}");
    }

    fn map(pairs: &[(&str, &str)]) -> HeaderMap {
        let mut h = HeaderMap::new();
        for (k, v) in pairs {
            h.insert(
                HeaderName::from_bytes(k.as_bytes()).unwrap(),
                HeaderValue::from_str(v).unwrap(),
            );
        }
        h
    }

    #[test]
    fn credentials_are_forwarded_upstream() {
        // In capture mode the client's own credential is what authenticates the
        // upstream call. Stripping it would break every capture.
        let h = map(&[("authorization", "Bearer sk-x"), ("x-api-key", "sk-y")]);
        let fwd = forwardable(&h);
        assert_eq!(fwd.len(), 2);
    }

    #[test]
    fn api_version_and_beta_headers_survive() {
        let h = map(&[
            ("anthropic-version", "2023-06-01"),
            ("anthropic-beta", "prompt-caching-2024-07-31"),
            ("openai-beta", "responses=v1"),
            ("user-agent", "claude-cli/2.1.220"),
        ]);
        assert_eq!(
            forwardable(&h).len(),
            4,
            "dropping a beta header silently disables the feature it gates"
        );
    }

    #[test]
    fn stale_length_and_host_are_not_relayed() {
        let h = map(&[
            ("host", "127.0.0.1:8787"),
            ("content-length", "42"),
            ("connection", "keep-alive"),
            ("content-type", "application/json"),
        ]);
        let names: Vec<_> = forwardable(&h)
            .into_iter()
            .map(|(n, _)| n.as_str().to_owned())
            .collect();
        assert_eq!(names, vec!["content-type"]);
    }

    #[test]
    fn accept_encoding_is_dropped_so_we_never_relay_bytes_we_cannot_decode() {
        let h = map(&[("accept-encoding", "gzip, br")]);
        assert!(forwardable(&h).is_empty());
    }

    #[test]
    fn response_content_encoding_is_stripped_after_decompression() {
        // The HTTP client decompresses for us; claiming the payload is still
        // gzipped would make the client fail to parse a correct body.
        let h = map(&[
            ("content-encoding", "gzip"),
            ("content-length", "100"),
            ("content-type", "application/json"),
            ("anthropic-ratelimit-requests-remaining", "42"),
        ]);
        let names: Vec<_> = response_forwardable(&h)
            .into_iter()
            .map(|(n, _)| n.as_str().to_owned())
            .collect();
        assert!(names.contains(&"content-type".to_owned()));
        assert!(
            names.contains(&"anthropic-ratelimit-requests-remaining".to_owned()),
            "rate-limit headers are exactly what a harness needs to back off"
        );
        assert!(!names.contains(&"content-encoding".to_owned()));
        assert!(!names.contains(&"content-length".to_owned()));
    }

    #[test]
    fn sse_detection_tolerates_charset_parameters() {
        assert!(is_sse(&map(&[("content-type", "text/event-stream")])));
        assert!(is_sse(&map(&[(
            "content-type",
            "text/event-stream; charset=utf-8"
        )])));
        assert!(!is_sse(&map(&[("content-type", "application/json")])));
        assert!(!is_sse(&HeaderMap::new()));
    }

    #[test]
    fn non_utf8_header_values_are_rendered_not_dropped() {
        let mut h = HeaderMap::new();
        h.insert(
            HeaderName::from_static("x-weird"),
            HeaderValue::from_bytes(&[0xff, 0xfe]).unwrap(),
        );
        let pairs = as_str_pairs(&h);
        assert_eq!(pairs.len(), 1);
        assert!(pairs[0].1.contains("non-utf8"));
    }
}
