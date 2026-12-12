//! Response caching.
//!
//! Two safety properties, kept separate because conflating them is how caches leak:
//!
//! * **Isolation** — a hit must never cross a tenant boundary. Enforced by [`CacheKey`]'s
//!   type: it cannot be built without a [`coderoute_core::TenantId`] and its fields are
//!   private, so no code path can look one up without naming a tenant. A post-lookup
//!   tenant filter would be equally correct and much easier to forget; a leak here is a
//!   data breach, not a wrong answer.
//! * **Freshness** — a hit must not answer a question whose answer has changed.
//!   [`cacheability`] refuses those cases outright rather than making them unlikely with a
//!   TTL.
//!
//! ## The honest ceiling on this feature
//!
//! [`NotCacheable::HasTools`] excludes essentially all of coderoute's real traffic. A tool
//! call's correctness depends on the environment it runs against — the repository, the
//! filesystem, the clock — none of which the key covers, so a hit would replay an answer
//! computed against a world that has since moved. Every request from Claude Code, Codex and
//! tokenworm carries tools.
//!
//! That is not a reason to relax the rule. It is the reason `cache.serve` defaults to
//! `false` and `cache.shadow` to `true`: the machinery is built, its risk is measurable via
//! [`ResponseCache::evaluate_shadow`], and it stays off until there is either evidence the
//! hit criteria are sound or a way to key on environment state. Reporting a hit rate for
//! this cache today would be reporting on the toolless minority.
//!
//! Structural and semantic candidate tiers are not built. Both widen what counts as a
//! match, which raises unsafe-hit risk — and there is no point widening a gate whose
//! narrowest setting has not yet been shown safe on real traffic.

mod compare;
mod key;
mod store;

pub use compare::{VOLATILE_FIELDS, equivalent, restamp};
pub use key::{CacheKey, Candidate, NotCacheable, cacheability};
pub use store::{Entry, Lookup, ResponseCache, ShadowStats};

use std::time::Duration;

use coderoute_core::config::CacheConfig;

/// Build a cache from configuration, or `None` when it is fully disabled.
///
/// `None` when neither serving nor shadow scoring is on, so a disabled cache costs no
/// memory rather than sitting there as an empty map that still allocates and locks.
pub fn from_config(config: &CacheConfig, max_entry_bytes: usize) -> Option<ResponseCache> {
    if !config.serve && !config.shadow {
        return None;
    }
    Some(ResponseCache::new(
        config.max_entries,
        Duration::from_secs(config.ttl_secs),
        max_entry_bytes,
    ))
}

/// Whether a hit may actually be returned to the client.
///
/// Separate from "was there a hit" on purpose. In shadow mode the cache is fully
/// exercised — lookups, admission, scoring — and simply never answers, which is what makes
/// the unsafe-hit rate measurable at zero risk. Collapsing the two would mean the only way
/// to measure the risk was to take it.
pub fn may_serve(config: &CacheConfig) -> bool {
    config.serve
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(serve: bool, shadow: bool) -> CacheConfig {
        CacheConfig {
            serve,
            shadow,
            max_entries: 128,
            ttl_secs: 60,
            semantic: false,
            semantic_threshold: 0.97,
        }
    }

    #[test]
    fn a_fully_disabled_cache_is_not_allocated() {
        assert!(from_config(&config(false, false), 1 << 20).is_none());
    }

    #[test]
    fn shadow_only_still_builds_a_cache() {
        // Shadow mode needs the real store: lookups, admission and scoring all run, and
        // only the answering is suppressed.
        let c = from_config(&config(false, true), 1 << 20).expect("shadow needs a store");
        assert!(c.is_empty());
        assert!(!may_serve(&config(false, true)));
    }

    #[test]
    fn serving_is_gated_independently_of_lookups() {
        // The kill switch. Turning serving off must not turn measurement off, or the only
        // way to learn whether serving is safe would be to serve.
        assert!(!may_serve(&config(false, true)));
        assert!(may_serve(&config(true, false)));
    }

    #[test]
    fn the_defaults_do_not_serve() {
        // Guards the shipped posture. An unsafe hit returns a wrong answer, which outweighs
        // any hit rate until the shadow data says the criteria are sound.
        let d = CacheConfig::default();
        assert!(!d.serve, "serving must be opt-in");
        assert!(d.shadow, "but the risk must be measured from the start");
    }

    #[test]
    fn real_agent_traffic_is_refused_by_the_tool_rule() {
        // The stated ceiling, pinned as a test. Every request from the three harnesses
        // carries tools, so this rule refuses all of it — and that fact should break a test
        // if anyone ever relaxes the rule without also solving environment keying.
        let agent_request = Candidate {
            temperature: Some(0.0),
            top_p: None,
            has_tools: true,
            streamed: false,
            status: 200,
            response_bytes: 2_048,
            has_reasoning: false,
        };
        assert_eq!(
            cacheability(&agent_request, 1 << 20),
            Err(NotCacheable::HasTools),
            "if this ever passes, the cache is about to replay answers computed against a \
             repository that has since changed"
        );
    }
}
