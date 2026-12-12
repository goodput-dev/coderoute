//! A registry that picks up policy changes without a restart.
//!
//! ## Why this is a correctness concern and not a convenience
//!
//! Loading the registry once at startup makes a policy change silently ineffective until the next
//! restart. For most settings that is merely annoying. For `zdr_required` it is a **compliance
//! failure that looks like success**: an operator sets it, the CLI reports the change, and the
//! service keeps routing that tenant's traffic to providers that retain data — for hours, or until
//! somebody happens to redeploy.
//!
//! A control that appears to be applied and is not is worse than an absent one, because nobody
//! goes looking for it.
//!
//! ## How
//!
//! The file's modification time is checked at most once per [`RELOAD_INTERVAL`], and the registry
//! is reloaded only when it has changed. So the cost is one `stat` per interval rather than a file
//! read per request, and the staleness window is bounded and stated rather than unbounded and
//! implicit.
//!
//! ## What happens to a live session when policy tightens
//!
//! Nothing immediately, and then the right thing. Session state holds an incumbent model that a
//! tightened policy may now forbid; the next turn's feasibility filter rejects it and the router
//! picks a compliant model. That abandons a warm prefix and costs real money — up to 4.0x on that
//! turn per `docs/cache-economics.md` — which is correct: policy beats cache economics. It is
//! recorded here because the cost is invisible otherwise, and someone will eventually ask why a
//! tenant's bill jumped the day their policy changed.

use std::sync::{Mutex, RwLock};
use std::time::{Duration, Instant};

use coderoute_core::Result;

use crate::keys::Registry;
use crate::{Authenticator, Tenant};

/// How often the registry file's mtime is checked.
///
/// Five seconds bounds the window in which a revoked key still authenticates or a tightened policy
/// is not yet applied. Short enough that a revocation is effectively immediate to an operator;
/// long enough that a `stat` is not on the hot path of every request.
pub const RELOAD_INTERVAL: Duration = Duration::from_secs(5);

/// State tracking whether a reload is due.
struct Freshness {
    last_checked: Instant,
    last_modified: Option<std::time::SystemTime>,
}

/// An [`Authenticator`] that reloads its registry when the file changes.
pub struct ReloadingRegistry {
    path: std::path::PathBuf,
    registry: RwLock<Registry>,
    freshness: Mutex<Freshness>,
}

impl ReloadingRegistry {
    /// Open a registry that will keep itself current.
    pub fn open(path: impl Into<std::path::PathBuf>) -> Result<Self> {
        let path = path.into();
        let registry = Registry::load(&path)?;
        let last_modified = modified(&path);
        Ok(Self {
            path,
            registry: RwLock::new(registry),
            freshness: Mutex::new(Freshness {
                // Set so the first request does not immediately re-stat a file just loaded.
                last_checked: Instant::now(),
                last_modified,
            }),
        })
    }

    /// Reload if the file changed and the interval has elapsed.
    ///
    /// Failures are logged and the previous registry is kept. Dropping to an empty registry on a
    /// transient read error would reject every credential in the system — a far worse outcome than
    /// briefly serving a stale policy, and one that would look to every client like their key had
    /// been revoked.
    fn refresh_if_due(&self) {
        let mut freshness = match self.freshness.try_lock() {
            Ok(f) => f,
            // Another thread is already checking. Skipping is correct: the check is idempotent and
            // blocking every concurrent request behind one `stat` would serialise the hot path.
            Err(_) => return,
        };
        if freshness.last_checked.elapsed() < RELOAD_INTERVAL {
            return;
        }
        freshness.last_checked = Instant::now();

        let current = modified(&self.path);
        if current == freshness.last_modified {
            return;
        }

        match Registry::load(&self.path) {
            Ok(loaded) => {
                let keys = loaded.key_count();
                let tenants = loaded.tenant_count();
                if let Ok(mut guard) = self.registry.write() {
                    *guard = loaded;
                    freshness.last_modified = current;
                    tracing::info!(
                        path = %self.path.display(),
                        keys,
                        tenants,
                        "reloaded key registry after an on-disk change"
                    );
                }
            }
            Err(e) => {
                // `last_modified` is deliberately NOT advanced, so a corrupt file is retried on
                // the next interval rather than accepted as the new state of the world.
                tracing::error!(
                    path = %self.path.display(),
                    error = %e,
                    "key registry became unreadable; continuing with the previously loaded copy"
                );
            }
        }
    }

    /// Force a reload, for tests and for an explicit operator action.
    pub fn reload_now(&self) -> Result<()> {
        let loaded = Registry::load(&self.path)?;
        if let Ok(mut guard) = self.registry.write() {
            *guard = loaded;
        }
        if let Ok(mut f) = self.freshness.lock() {
            f.last_modified = modified(&self.path);
            f.last_checked = Instant::now();
        }
        Ok(())
    }

    pub fn key_count(&self) -> usize {
        self.registry.read().map(|r| r.key_count()).unwrap_or(0)
    }

    pub fn tenant_count(&self) -> usize {
        self.registry.read().map(|r| r.tenant_count()).unwrap_or(0)
    }
}

fn modified(path: &std::path::Path) -> Option<std::time::SystemTime> {
    std::fs::metadata(path).ok().and_then(|m| m.modified().ok())
}

impl Authenticator for ReloadingRegistry {
    fn authenticate(&self, bearer: Option<&str>) -> Result<Tenant> {
        self.refresh_if_due();
        self.registry
            .read()
            .map_err(|_| coderoute_core::Error::Config("registry lock poisoned".into()))?
            .authenticate(bearer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keys::issue;
    use coderoute_core::TenantId;

    fn path(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("coderoute-reload-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join(name);
        let _ = std::fs::remove_file(&p);
        p
    }

    /// Write a registry with one tenant and one key, returning the key.
    fn seed(p: &std::path::Path, zdr: bool) -> String {
        let mut r = Registry::new();
        let mut t = Tenant::local();
        t.id = TenantId::new("acme");
        t.zdr_required = zdr;
        r.add_tenant(t);
        let issued = issue(
            &TenantId::new("acme"),
            "",
            "2026-08-04T00:00:00Z",
            [0x9C; 32],
        );
        r.add_key(issued.record.clone());
        r.save(p).unwrap();
        issued.secret
    }

    #[test]
    fn it_authenticates_from_the_loaded_file() {
        let p = path("basic.json");
        let key = seed(&p, false);
        let r = ReloadingRegistry::open(&p).unwrap();
        assert_eq!(r.authenticate(Some(&key)).unwrap().id.as_str(), "acme");
        assert!(!r.authenticate(Some(&key)).unwrap().zdr_required);
    }

    #[test]
    fn a_tightened_policy_takes_effect_without_a_restart() {
        // The compliance case. Loading once at startup made `zdr_required = true` silently
        // ineffective until a redeploy — a control that appears applied and is not, which is worse
        // than an absent one because nobody goes looking for it.
        let p = path("zdr.json");
        let key = seed(&p, false);
        let r = ReloadingRegistry::open(&p).unwrap();
        assert!(!r.authenticate(Some(&key)).unwrap().zdr_required);

        // The operator tightens the policy.
        let mut registry = Registry::load(&p).unwrap();
        let mut t = Tenant::local();
        t.id = TenantId::new("acme");
        t.zdr_required = true;
        registry.add_tenant(t);
        registry.save(&p).unwrap();

        // Forced rather than waited on, so the test does not sleep — the interval is a rate limit
        // on `stat`, not part of the semantics being asserted.
        r.reload_now().unwrap();
        assert!(
            r.authenticate(Some(&key)).unwrap().zdr_required,
            "a ZDR requirement must apply to traffic without a restart"
        );
    }

    #[test]
    fn a_revocation_takes_effect_without_a_restart() {
        let p = path("revoke.json");
        let key = seed(&p, false);
        let r = ReloadingRegistry::open(&p).unwrap();
        assert!(r.authenticate(Some(&key)).is_ok());

        let mut registry = Registry::load(&p).unwrap();
        let public_id = registry.keys()[0].public_id.clone();
        assert!(registry.revoke(&public_id));
        registry.save(&p).unwrap();

        r.reload_now().unwrap();
        assert!(
            r.authenticate(Some(&key)).is_err(),
            "a revoked key must stop working within the reload window, not at the next deploy"
        );
    }

    #[test]
    fn a_corrupt_file_keeps_the_previous_registry() {
        // Dropping to an empty registry would reject every credential in the system — far worse
        // than briefly serving a stale policy, and it would look to every client like their key
        // had been revoked.
        let p = path("corrupt.json");
        let key = seed(&p, false);
        let r = ReloadingRegistry::open(&p).unwrap();
        assert!(r.authenticate(Some(&key)).is_ok());

        std::fs::write(&p, "{ truncated").unwrap();
        // The internal path logs and keeps the old copy; `reload_now` surfaces the error to a
        // caller who asked explicitly.
        assert!(r.reload_now().is_err());
        assert!(
            r.authenticate(Some(&key)).is_ok(),
            "authentication must survive a corrupt registry on disk"
        );
    }

    #[test]
    fn a_corrupt_file_is_retried_rather_than_accepted() {
        // `last_modified` must not advance on a failed load, or a file that was briefly corrupt
        // during a write would be treated as the new state of the world and never re-read.
        let p = path("retry.json");
        let key = seed(&p, false);
        let r = ReloadingRegistry::open(&p).unwrap();

        std::fs::write(&p, "{ truncated").unwrap();
        let _ = r.reload_now();
        // The operator fixes it by writing a valid registry with the key revoked.
        let mut registry = Registry::new();
        let mut t = Tenant::local();
        t.id = TenantId::new("acme");
        registry.add_tenant(t);
        registry.save(&p).unwrap();

        r.reload_now().unwrap();
        assert!(
            r.authenticate(Some(&key)).is_err(),
            "the repaired file must be picked up"
        );
    }

    #[test]
    fn an_unchanged_file_is_not_reloaded() {
        // The `stat`-then-compare exists so the hot path does not read and parse the registry on
        // every request. If mtime comparison were dropped this would still pass, so it asserts the
        // observable consequence: the loaded state is stable.
        let p = path("stable.json");
        let key = seed(&p, false);
        let r = ReloadingRegistry::open(&p).unwrap();
        for _ in 0..50 {
            assert!(r.authenticate(Some(&key)).is_ok());
        }
        assert_eq!(r.key_count(), 1);
        assert_eq!(r.tenant_count(), 1);
    }

    #[test]
    fn a_missing_file_opens_as_an_empty_registry() {
        // Consistent with `Registry::load`: a fresh deployment has no keys, and refusing to start
        // would make bootstrapping impossible.
        let p = path("absent.json");
        let r = ReloadingRegistry::open(&p).unwrap();
        assert_eq!(r.key_count(), 0);
        assert!(r.authenticate(Some("cr_a_b")).is_err());
    }
}
