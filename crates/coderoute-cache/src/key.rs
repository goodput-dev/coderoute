//! Cache keys, and the question of what may be cached at all.
//!
//! Two independent safety properties live here, and conflating them is how caches leak.
//!
//! * **Isolation** — a hit must never cross a tenant boundary. Enforced by the key *type*:
//!   [`CacheKey`] cannot be constructed without a [`TenantId`], and its fields are private,
//!   so there is no code path that looks up an entry without having named a tenant. A
//!   tenant filter applied after the lookup would be equally correct and far easier to
//!   forget; a leak here is a data breach, not a wrong answer.
//! * **Freshness** — a hit must not answer a question whose answer has changed. This is the
//!   harder property, and for an agentic coding session it usually *fails*: the repository
//!   moved between turns, so yesterday's answer to "what does this file contain" is wrong
//!   today. [`cacheability`] refuses those cases explicitly rather than relying on a TTL to
//!   make them unlikely.

use coderoute_core::{Dialect, ModelId, PrefixHash, TenantId};

/// A cache key. Tenant-scoped by construction.
///
/// Fields are private and there is no `Default`: the only way to obtain one is
/// [`CacheKey::new`], which requires a tenant. That is deliberate — the isolation property
/// should be impossible to violate by omission rather than merely tested for.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CacheKey {
    tenant: TenantId,
    /// The model that produced the entry. Part of the key because two models answer the
    /// same prompt differently, so a hit across models is a wrong answer.
    model: ModelId,
    /// The ingress dialect. Part of the key because the *rendered* response differs by
    /// dialect even when the upstream answer does not.
    dialect: Dialect,
    /// Hash over the request's canonical form.
    request: PrefixHash,
}

impl CacheKey {
    pub fn new(tenant: TenantId, model: ModelId, dialect: Dialect, request: PrefixHash) -> Self {
        Self {
            tenant,
            model,
            dialect,
            request,
        }
    }

    pub fn tenant(&self) -> &TenantId {
        &self.tenant
    }

    pub fn model(&self) -> &ModelId {
        &self.model
    }

    /// Whether two keys name the same tenant.
    ///
    /// Exposed so an isolation test can assert on it without reaching inside the type.
    pub fn same_tenant(&self, other: &Self) -> bool {
        self.tenant == other.tenant
    }
}

/// Why a request must not be cached.
///
/// Enumerated rather than collapsed into a boolean so a trace can say *which* rule fired.
/// A cache that reports "12% of requests were cacheable" is not actionable; one that
/// reports "88% had tools" points at the actual ceiling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NotCacheable {
    /// Sampling is on, so the upstream is licensed to give a different answer. Caching one
    /// sample and replaying it turns a deliberately stochastic endpoint into a
    /// deterministic one, which changes behaviour the caller asked for.
    Sampled,
    /// The request offers tools. A tool call's correctness depends on the environment it
    /// runs against — the repository, the filesystem, the clock — none of which the key
    /// covers. This is the rule that excludes essentially all agentic coding traffic, and
    /// it is the reason `cache.serve` defaults off.
    HasTools,
    /// The response was streamed. Replaying a stream is possible but the reassembled body
    /// is not byte-identical to what the upstream sent, and a cache that quietly returns
    /// something different from what it stored is not a cache.
    Streamed,
    /// The upstream did not answer successfully. Caching an error would serve it again
    /// after the cause was fixed.
    NotSuccessful,
    /// The response carries chain-of-thought, which this provider samples independently of
    /// `temperature`.
    ///
    /// Measured, not assumed. Two byte-identical requests to
    /// `ollama_cloud:deepseek-v4-flash` at `temperature: 0` returned the same `content` and
    /// *different* `reasoning`:
    ///
    /// ```text
    /// A: We are asked to reply with exactly "
    /// B: We need to respond with exactly "ok
    /// ```
    ///
    /// So `temperature: 0` does not imply a reproducible response. Storing one and replaying
    /// it would serve reasoning the model never produced for that request — fabricated, not
    /// merely stale. Refused until there is a way to ask for deterministic reasoning.
    SampledReasoning,
    /// Beyond the configured entry size. Bounded to stop one enormous response evicting
    /// thousands of useful small ones.
    TooLarge { bytes: usize, limit: usize },
}

impl NotCacheable {
    /// Short stable label for traces and metrics.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Sampled => "sampled",
            Self::HasTools => "has_tools",
            Self::Streamed => "streamed",
            Self::NotSuccessful => "not_successful",
            Self::SampledReasoning => "sampled_reasoning",
            Self::TooLarge { .. } => "too_large",
        }
    }
}

/// Facts about a request/response pair that decide cacheability.
#[derive(Clone, Copy, Debug, Default)]
pub struct Candidate {
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub has_tools: bool,
    pub streamed: bool,
    pub status: u16,
    pub response_bytes: usize,
    /// The response carried a `reasoning` / `thinking` field.
    ///
    /// A property of the *response*, not the request: a model may or may not reason on any
    /// given turn, and the request gives no reliable advance warning.
    pub has_reasoning: bool,
}

/// Whether this request/response pair may be stored.
///
/// Fails closed on every axis. In particular an **absent** temperature is treated as
/// sampled, because the default is provider- and model-specific and assuming determinism
/// from silence is how a cache starts returning stale answers to questions whose answers
/// changed.
pub fn cacheability(c: &Candidate, max_entry_bytes: usize) -> Result<(), NotCacheable> {
    if c.status != 200 {
        return Err(NotCacheable::NotSuccessful);
    }
    if c.has_tools {
        return Err(NotCacheable::HasTools);
    }
    if c.streamed {
        return Err(NotCacheable::Streamed);
    }
    // Deterministic only when the caller explicitly asked for it. `top_p` is checked too:
    // temperature 0 with top_p < 1 is still nucleus sampling on some providers.
    let deterministic = c.temperature == Some(0.0) && c.top_p.is_none_or(|p| p >= 1.0);
    if !deterministic {
        return Err(NotCacheable::Sampled);
    }
    // Checked *after* the temperature rule so the reason reported is the more specific one:
    // "you asked for determinism and the provider did not deliver it" is a different problem
    // from "you did not ask for determinism".
    if c.has_reasoning {
        return Err(NotCacheable::SampledReasoning);
    }
    if c.response_bytes > max_entry_bytes {
        return Err(NotCacheable::TooLarge {
            bytes: c.response_bytes,
            limit: max_entry_bytes,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ok() -> Candidate {
        Candidate {
            temperature: Some(0.0),
            top_p: None,
            has_tools: false,
            streamed: false,
            status: 200,
            response_bytes: 1_000,
            has_reasoning: false,
        }
    }

    fn key(tenant: &str, model: &str, req: &[u8]) -> CacheKey {
        CacheKey::new(
            TenantId::new(tenant),
            ModelId::new(model),
            Dialect::OpenAiChat,
            PrefixHash::of(req),
        )
    }

    #[test]
    fn identical_requests_from_different_tenants_are_different_keys() {
        // The isolation property. Two tenants sending byte-identical requests must not
        // share an entry — a cross-tenant hit is a data breach, not a wrong answer.
        let a = key("tenant-a", "m", b"same request");
        let b = key("tenant-b", "m", b"same request");
        assert_ne!(a, b);
        assert!(!a.same_tenant(&b));

        use std::collections::HashMap;
        let mut map = HashMap::new();
        map.insert(a.clone(), "tenant a's private answer");
        assert!(
            !map.contains_key(&b),
            "tenant b must not reach tenant a's entry"
        );
        assert_eq!(map.get(&a), Some(&"tenant a's private answer"));
    }

    #[test]
    fn the_same_request_on_a_different_model_is_a_different_key() {
        // Two models answer the same prompt differently, so a hit across them would be a
        // wrong answer even within one tenant.
        assert_ne!(key("t", "model-a", b"q"), key("t", "model-b", b"q"));
    }

    #[test]
    fn the_same_request_in_a_different_dialect_is_a_different_key() {
        // The stored body is the *rendered* response, which differs by dialect even when
        // the upstream answer is identical.
        let anthropic = CacheKey::new(
            TenantId::new("t"),
            ModelId::new("m"),
            Dialect::AnthropicMessages,
            PrefixHash::of(b"q"),
        );
        assert_ne!(key("t", "m", b"q"), anthropic);
    }

    #[test]
    fn a_deterministic_toolless_response_is_cacheable() {
        assert_eq!(cacheability(&ok(), 1_000_000), Ok(()));
    }

    #[test]
    fn an_absent_temperature_counts_as_sampled() {
        // Fails closed. The default is provider- and model-specific, so inferring
        // determinism from silence is how a cache starts serving stale answers.
        let mut c = ok();
        c.temperature = None;
        assert_eq!(cacheability(&c, 1_000_000), Err(NotCacheable::Sampled));
    }

    #[test]
    fn nucleus_sampling_at_temperature_zero_is_still_sampling() {
        let mut c = ok();
        c.top_p = Some(0.9);
        assert_eq!(cacheability(&c, 1_000_000), Err(NotCacheable::Sampled));

        c.top_p = Some(1.0);
        assert_eq!(cacheability(&c, 1_000_000), Ok(()));
    }

    #[test]
    fn tool_bearing_requests_are_never_cacheable() {
        // The rule that excludes essentially all agentic coding traffic: a tool call's
        // correctness depends on a repository the key does not cover. This is why
        // `cache.serve` defaults off, and the rule must not be relaxed without a way to
        // key on environment state.
        let mut c = ok();
        c.has_tools = true;
        assert_eq!(cacheability(&c, 1_000_000), Err(NotCacheable::HasTools));
    }

    #[test]
    fn a_reasoning_response_is_not_cacheable_even_at_temperature_zero() {
        // The measured finding. Two identical requests at temperature 0 returned identical
        // `content` and different `reasoning`, so the response is not reproducible and
        // replaying it would fabricate a chain of thought the model never produced for that
        // request. If this test ever fails, re-measure before relaxing the rule.
        let mut c = ok();
        c.has_reasoning = true;
        assert_eq!(
            cacheability(&c, 1_000_000),
            Err(NotCacheable::SampledReasoning)
        );
    }

    #[test]
    fn the_reported_reason_is_the_specific_one() {
        // A sampled request that also reasons must report `Sampled`: not asking for
        // determinism is a different problem from asking and not getting it, and a metric
        // that merged them would hide which one is the ceiling.
        let mut c = ok();
        c.temperature = Some(0.7);
        c.has_reasoning = true;
        assert_eq!(cacheability(&c, 1_000_000), Err(NotCacheable::Sampled));
    }

    #[test]
    fn errors_and_throttles_are_not_cached() {
        for status in [400u16, 429, 500, 503] {
            let mut c = ok();
            c.status = status;
            assert_eq!(
                cacheability(&c, 1_000_000),
                Err(NotCacheable::NotSuccessful),
                "status {status} must not be stored"
            );
        }
    }

    #[test]
    fn oversized_responses_are_rejected_with_their_size() {
        let mut c = ok();
        c.response_bytes = 5_000;
        assert_eq!(
            cacheability(&c, 4_096),
            Err(NotCacheable::TooLarge {
                bytes: 5_000,
                limit: 4_096
            }),
            "the reason carries the numbers, so a trace shows how close the limit is"
        );
    }

    #[test]
    fn every_rejection_reason_has_a_distinct_label() {
        // Labels end up in metrics, where two reasons sharing a name would silently merge
        // two different ceilings into one number.
        let all = [
            NotCacheable::Sampled,
            NotCacheable::HasTools,
            NotCacheable::Streamed,
            NotCacheable::NotSuccessful,
            NotCacheable::SampledReasoning,
            NotCacheable::TooLarge { bytes: 1, limit: 0 },
        ];
        let labels: std::collections::HashSet<_> = all.iter().map(|r| r.as_str()).collect();
        assert_eq!(labels.len(), all.len());
    }
}
