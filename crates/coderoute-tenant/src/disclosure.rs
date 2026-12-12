//! The cross-tenant prefix-cache oracle, and what can be done about it.
//!
//! ## The leak
//!
//! Upstream prompt caches are keyed on `(credential, prefix bytes)`. With **pooled** upstream
//! credentials, tenants in one pool therefore share an upstream cache namespace — the cache
//! lives with the credential, not with us. That produces a confirmation oracle:
//!
//! 1. Tenant A sends prefix `P`. The upstream caches it under the pooled key.
//! 2. Tenant B sends the same `P`.
//! 3. The upstream reports `cache_read_input_tokens > 0`, and coderoute forwards that in
//!    `usage`.
//! 4. B now knows `P` was recently sent by *someone else* on that key.
//!
//! B cannot read A's data, but B can **confirm a guess** about it. Guessing a 40KB system
//! prompt byte-for-byte is infeasible; confirming that a specific short file, a customer
//! name, or a particular tool schema is in play is not. Confirmation is frequently the step
//! an attacker actually needs.
//!
//! Worth being precise about what makes this worse than a timing side channel: the upstream
//! *states the answer numerically* in a field forwarded straight to the client. No statistics,
//! no repeated trials, no noise to average out. One request, one exact answer.
//!
//! ## The mitigation, and what it costs
//!
//! Report a cache read only when the tenant demonstrably warmed that prefix itself. Session
//! state is keyed `(tenant, preamble, anchor)`, so "has this tenant sent this prefix before"
//! is a lookup we already do on every request.
//!
//! **But suppressing the number is not sufficient on its own.** If the cost saving is passed
//! through, the saving *is* the oracle — a cheaper-than-expected turn for a prefix you never
//! warmed says exactly as much as the field did. Closing the oracle therefore means also
//! billing that turn as though it were a cache write.
//!
//! So there is a genuine trade, and it cannot be engineered away:
//!
//! | | oracle closed | savings passed through |
//! |---|---|---|
//! | pooled key, suppress + bill as write | yes | no |
//! | pooled key, report honestly | no | yes |
//! | `dedicated_key` | yes | yes |
//!
//! `dedicated_key` is the only option that gets both, which is why it exists. Within a pool,
//! [`Disclosure`] picks the first row — tenants sharing a pool are in one trust domain by
//! configuration, but a trust domain is not a promise that they may probe each other.

use crate::Tenant;

/// Whether an upstream cache-read figure may be shown to a tenant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Disclosure {
    /// Report the upstream figure as-is.
    Report,
    /// Zero it, and bill the turn as a cache write.
    ///
    /// Both halves are required. Reporting zero while charging the discounted price leaves the
    /// oracle open through the invoice.
    Suppress,
}

impl Disclosure {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Report => "report",
            Self::Suppress => "suppress",
        }
    }

    pub fn is_suppressed(self) -> bool {
        matches!(self, Self::Suppress)
    }
}

/// Decide whether this tenant may see an upstream cache-read figure.
///
/// `tenant_warmed_prefix` must mean *this tenant* previously sent this exact prefix — a
/// session-store hit on `(tenant, preamble, anchor)`. Passing `true` on any weaker basis
/// reopens the oracle.
pub fn disclose_cache_read(tenant: &Tenant, tenant_warmed_prefix: bool) -> Disclosure {
    // A dedicated credential has a cache namespace of one, so there is no other tenant whose
    // activity the figure could reveal. This is the case where honesty is free.
    if tenant.dedicated_key {
        return Disclosure::Report;
    }
    // The tenant warmed it themselves, so the figure reveals only their own history.
    if tenant_warmed_prefix {
        return Disclosure::Report;
    }
    // A pooled key, a prefix this tenant never sent, and a cache hit. That hit is another
    // tenant's activity, and reporting it answers a question this tenant should not be able to
    // ask.
    Disclosure::Suppress
}

#[cfg(test)]
mod tests {
    use super::*;
    use coderoute_core::TenantId;

    fn tenant(pool: &str, dedicated: bool) -> Tenant {
        let mut t = Tenant::local();
        t.id = TenantId::new("probe");
        t.key_pool = pool.to_owned();
        t.dedicated_key = dedicated;
        t
    }

    #[test]
    fn a_pooled_tenant_is_not_told_about_a_prefix_it_never_sent() {
        // The oracle, closed. This is the whole point: a cache hit on a prefix this tenant
        // never warmed is another tenant's activity.
        assert_eq!(
            disclose_cache_read(&tenant("shared", false), false),
            Disclosure::Suppress
        );
    }

    #[test]
    fn a_pooled_tenant_sees_its_own_cache_reads() {
        // The common case, and it must stay honest — otherwise the mitigation would hide the
        // cache economics the whole router is built around, on every continuation.
        assert_eq!(
            disclose_cache_read(&tenant("shared", false), true),
            Disclosure::Report
        );
    }

    #[test]
    fn a_dedicated_key_needs_no_suppression() {
        // A cache namespace of one: there is no other tenant whose activity the figure could
        // reveal, so honesty costs nothing.
        assert_eq!(
            disclose_cache_read(&tenant("solo", true), false),
            Disclosure::Report
        );
        assert_eq!(
            disclose_cache_read(&tenant("solo", true), true),
            Disclosure::Report
        );
    }

    #[test]
    fn suppression_is_the_default_for_the_default_tenant_shape() {
        // A tenant created without explicit configuration lands in the shared pool without a
        // dedicated key, so it must fail closed. The permissive reading would leave the oracle
        // open for exactly the tenants nobody thought about.
        let default = Tenant::local();
        assert!(
            !default.dedicated_key,
            "the default must not be a dedicated key"
        );
        assert_eq!(
            disclose_cache_read(&default, false),
            Disclosure::Suppress,
            "an unconfigured tenant must not be able to probe the pool"
        );
    }

    #[test]
    fn suppression_carries_the_billing_obligation_in_its_name() {
        // Documentation-as-test. Suppressing the field while passing on the discount leaves
        // the oracle open through the invoice, so the two must never be separated. This
        // asserts the API makes that hard to get wrong by keeping one decision, not two.
        let d = disclose_cache_read(&tenant("shared", false), false);
        assert!(d.is_suppressed());
        assert_eq!(
            d.as_str(),
            "suppress",
            "one verdict covers both the reported figure and the price charged"
        );
    }

    #[test]
    fn the_decision_does_not_depend_on_the_pool_name() {
        // Two tenants in *differently named* pools are still isolated by the pool itself, so
        // there is nothing here that varies with the name — and a rule that did would be a
        // configuration footgun.
        for pool in ["default", "enterprise", "shared-eu"] {
            assert_eq!(
                disclose_cache_read(&tenant(pool, false), false),
                Disclosure::Suppress
            );
        }
    }
}
