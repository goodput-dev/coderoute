//! Tenant identity, authentication, and per-tenant policy.
//!
//! Running single-tenant today, but the *shape* is multi-tenant from the start:
//! every request resolves to a [`Tenant`] before anything else touches it, so
//! tenant-scoped cache and session keys are the only ones the rest of the system
//! can construct. Retrofitting that later would mean editing every key site,
//! which is precisely where an isolation bug hides.

pub mod admission;
pub mod disclosure;
pub mod keys;
pub mod reload;

pub use admission::{Admission, Admitted, Quota, Rejection};
pub use disclosure::{Disclosure, disclose_cache_read};
pub use keys::{IssuedKey, KeyRecord, Registry, issue};
pub use reload::{RELOAD_INTERVAL, ReloadingRegistry};

use coderoute_core::{Error, ModelId, Result, TenantId};
use serde::{Deserialize, Serialize};

/// A tenant and the policy attached to it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Tenant {
    pub id: TenantId,
    /// Routing profile: `coding` or `hermes`.
    pub profile: String,
    /// Only providers that do not retain data may serve this tenant.
    #[serde(default)]
    pub zdr_required: bool,
    /// When non-empty, the only models this tenant may be routed to.
    #[serde(default)]
    pub model_allowlist: Vec<ModelId>,
    /// Latency ceiling in milliseconds, if any.
    #[serde(default)]
    pub latency_budget_ms: Option<u32>,
    /// Which pooled-credential trust domain serves this tenant.
    ///
    /// Tenants sharing a pool also share the *upstream* prefix-cache namespace,
    /// since that cache lives with the credential rather than with us. Pools are
    /// therefore a trust boundary, not just a rate-limit bucket.
    #[serde(default = "default_pool")]
    pub key_pool: String,
    /// Give this tenant its own upstream credential instead of a shared pool.
    /// The escape hatch for tenants that cannot share a cache namespace.
    #[serde(default)]
    pub dedicated_key: bool,
    /// Per-tenant rate allowance. `None` uses the configured default.
    ///
    /// Per-tenant rather than global because quotas are a commercial term: a tenant on a larger
    /// plan is entitled to more, and expressing that only in the shared config would mean every
    /// plan change is a redeploy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quota: Option<crate::admission::Quota>,
}

fn default_pool() -> String {
    "default".to_owned()
}

impl Tenant {
    /// The single tenant used when running locally and for the eval rig.
    pub fn local() -> Self {
        Self {
            id: TenantId::local(),
            profile: "coding".to_owned(),
            zdr_required: false,
            model_allowlist: Vec::new(),
            latency_budget_ms: None,
            key_pool: default_pool(),
            dedicated_key: false,
            quota: None,
        }
    }

    /// Whether this tenant may be routed to `model`.
    ///
    /// An empty allowlist means "no restriction", not "nothing allowed" — the
    /// opposite reading would make every default-configured tenant unroutable.
    pub fn allows(&self, model: &ModelId) -> bool {
        self.model_allowlist.is_empty() || self.model_allowlist.contains(model)
    }
}

/// Resolves an inbound credential to a tenant.
pub trait Authenticator: Send + Sync {
    /// Resolve a bearer token. `None` for a missing or unparsable header.
    fn authenticate(&self, bearer: Option<&str>) -> Result<Tenant>;
}

/// Single-tenant authenticator: one shared token, everything maps to `local`.
///
/// Constant-time comparison even here — a timing oracle on the eval rig's token
/// is still a timing oracle, and the same code path graduates to production.
pub struct StaticAuthenticator {
    token_hash: [u8; 32],
    tenant: Tenant,
}

impl StaticAuthenticator {
    pub fn new(token: &str, tenant: Tenant) -> Self {
        Self {
            token_hash: *blake3::hash(token.as_bytes()).as_bytes(),
            tenant,
        }
    }

    pub fn local(token: &str) -> Self {
        Self::new(token, Tenant::local())
    }
}

impl Authenticator for StaticAuthenticator {
    fn authenticate(&self, bearer: Option<&str>) -> Result<Tenant> {
        let token = bearer.ok_or(Error::Unauthenticated)?;
        let presented = blake3::hash(token.as_bytes());
        // `blake3::Hash` compares in constant time.
        if presented == blake3::Hash::from(self.token_hash) {
            Ok(self.tenant.clone())
        } else {
            Err(Error::Unauthenticated)
        }
    }
}

/// Extract a bearer token from the values harnesses actually send.
///
/// Claude Code sends `Authorization: Bearer …` (from `ANTHROPIC_AUTH_TOKEN`) or
/// `x-api-key`; Codex and tokenworm send `Authorization: Bearer …`. Accepting
/// both means one uniform ingress auth path.
pub fn extract_bearer<'a>(
    authorization: Option<&'a str>,
    x_api_key: Option<&'a str>,
) -> Option<&'a str> {
    if let Some(auth) = authorization {
        let trimmed = auth.trim();
        if let Some(rest) = trimmed
            .strip_prefix("Bearer ")
            .or_else(|| trimmed.strip_prefix("bearer "))
        {
            let rest = rest.trim();
            if !rest.is_empty() {
                return Some(rest);
            }
        }
    }
    x_api_key.map(str::trim).filter(|s| !s.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_allowlist_permits_everything() {
        let t = Tenant::local();
        assert!(
            t.allows(&ModelId::new("anything")),
            "an empty allowlist must mean unrestricted, not unroutable"
        );
    }

    #[test]
    fn populated_allowlist_restricts() {
        let mut t = Tenant::local();
        t.model_allowlist = vec![ModelId::new("a")];
        assert!(t.allows(&ModelId::new("a")));
        assert!(!t.allows(&ModelId::new("b")));
    }

    #[test]
    fn correct_token_authenticates_and_wrong_one_does_not() {
        let auth = StaticAuthenticator::local("secret");
        assert_eq!(
            auth.authenticate(Some("secret")).unwrap().id,
            TenantId::local()
        );
        assert!(auth.authenticate(Some("wrong")).is_err());
        assert!(auth.authenticate(None).is_err());
        assert!(auth.authenticate(Some("")).is_err());
    }

    #[test]
    fn bearer_extraction_covers_both_harness_conventions() {
        assert_eq!(extract_bearer(Some("Bearer abc"), None), Some("abc"));
        assert_eq!(extract_bearer(Some("bearer abc"), None), Some("abc"));
        assert_eq!(extract_bearer(None, Some("abc")), Some("abc"));
        // Authorization wins when both are present.
        assert_eq!(extract_bearer(Some("Bearer a"), Some("b")), Some("a"));
    }

    #[test]
    fn malformed_authorization_falls_back_rather_than_accepting_garbage() {
        // "Basic" is not a bearer token; it must not be treated as one.
        assert_eq!(extract_bearer(Some("Basic abc"), None), None);
        assert_eq!(extract_bearer(Some("Basic abc"), Some("k")), Some("k"));
        assert_eq!(extract_bearer(Some("Bearer "), None), None);
        assert_eq!(extract_bearer(Some(""), None), None);
        assert_eq!(extract_bearer(None, Some("  ")), None);
    }
}
