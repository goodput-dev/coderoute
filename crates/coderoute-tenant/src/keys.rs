//! API-key issuance and verification.
//!
//! ## Why keys have a prefix
//!
//! A key is `cr_<pubid>_<secret>`. The public id is stored in the clear and indexed; the
//! secret is stored only as a hash. That split is what makes verification both safe and
//! O(1): look the record up by public id, then compare one hash in constant time.
//!
//! Without a prefix there are only bad options. Either store keys reversibly — so a database
//! read is a full compromise — or hash-compare the presented key against every record, which
//! is O(tenants) on the hot path and leaks the tenant count through timing.
//!
//! ## What is never stored
//!
//! The secret. [`issue`] returns it exactly once; after that only its hash exists. A key that
//! can be recovered from storage is a key that leaks when storage does, and "show me my API
//! key again" is a feature that cannot be offered safely.

use coderoute_core::{Error, Result, TenantId};
use serde::{Deserialize, Serialize};

use crate::Tenant;

/// Prefix on every issued key, so a leaked credential is recognisable in a log or a commit.
///
/// Secret scanners match on patterns like this; an unprefixed random string is
/// indistinguishable from any other token and will sit in a repository unnoticed.
pub const KEY_PREFIX: &str = "cr";

/// A freshly issued key. The secret exists only in this value.
#[derive(Clone, Debug)]
pub struct IssuedKey {
    /// The full key, to hand to the tenant. Never persisted.
    pub secret: String,
    /// The record to store.
    pub record: KeyRecord,
}

/// The stored half of a key.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct KeyRecord {
    /// Public identifier, indexed. Safe to log — it names a key without authenticating as it.
    pub public_id: String,
    /// BLAKE3 of the secret half.
    ///
    /// Not reversible, and not a password hash either: the secret is 256 bits of CSPRNG
    /// output, so there is no dictionary to slow down and a memory-hard KDF would only add
    /// latency to every request. The threat a KDF defends against — a guessable secret — does
    /// not exist here.
    pub secret_hash: [u8; 32],
    pub tenant: TenantId,
    /// RFC 3339.
    pub issued_at: String,
    /// RFC 3339 after which this key stops working, if any.
    ///
    /// `None` means no expiry, which is the right default for an issued key: a credential that
    /// silently stops working on a date nobody remembers is an outage waiting for a quiet
    /// weekend. Expiry is set deliberately, by [`Registry::rotate`].
    ///
    /// Expiry is **not** revocation. A rotated key keeps working through its grace period so the
    /// tenant can deploy the replacement; a *compromised* key must be removed outright, which is
    /// what [`Registry::revoke`] does.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<String>,
    /// Human label, for the operator to tell two keys apart.
    #[serde(default)]
    pub label: String,
}

/// Issue a key for a tenant.
///
/// `random_bytes` is supplied by the caller so this stays deterministic under test. It must
/// come from a CSPRNG in production — the whole security of the scheme is that the secret is
/// unguessable.
pub fn issue(tenant: &TenantId, label: &str, issued_at: &str, random_bytes: [u8; 32]) -> IssuedKey {
    let public_id = hex(&random_bytes[..8]);
    let secret_part = hex(&random_bytes[8..]);
    let secret = format!("{KEY_PREFIX}_{public_id}_{secret_part}");

    IssuedKey {
        record: KeyRecord {
            public_id,
            secret_hash: *blake3::hash(secret_part.as_bytes()).as_bytes(),
            tenant: tenant.clone(),
            issued_at: issued_at.to_owned(),
            expires_at: None,
            label: label.to_owned(),
        },
        secret,
    }
}

/// Split a presented key into its public id and secret half.
///
/// Returns `None` on anything malformed. Deliberately says nothing about *why* — a caller that
/// distinguished "wrong prefix" from "unknown id" from "bad secret" would be an oracle for
/// probing the key space.
pub fn split(presented: &str) -> Option<(&str, &str)> {
    let mut parts = presented.split('_');
    if parts.next()? != KEY_PREFIX {
        return None;
    }
    let public_id = parts.next()?;
    let secret = parts.next()?;
    if parts.next().is_some() || public_id.is_empty() || secret.is_empty() {
        return None;
    }
    Some((public_id, secret))
}

impl KeyRecord {
    /// Whether this key has passed its expiry as of `now`.
    ///
    /// String comparison, which is correct for RFC 3339 in UTC with a fixed offset — the format
    /// is designed to sort lexicographically. Every timestamp this service writes comes from one
    /// helper, so mixed offsets do not arise; a key whose `expires_at` came from elsewhere with a
    /// different offset would compare wrongly, which is why the field is only ever set by
    /// [`Registry::rotate`].
    pub fn expired_at(&self, now: &str) -> bool {
        self.expires_at.as_deref().is_some_and(|e| now >= e)
    }

    /// Whether `secret_part` is this key's secret. Constant-time.
    pub fn verifies(&self, secret_part: &str) -> bool {
        let presented = blake3::hash(secret_part.as_bytes());
        // Fixed-width XOR accumulation: no early exit, so the comparison takes the same time
        // whether the first byte differs or only the last. `==` on arrays may short-circuit.
        let mut diff = 0u8;
        for (a, b) in self.secret_hash.iter().zip(presented.as_bytes().iter()) {
            diff |= a ^ b;
        }
        diff == 0
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// An in-memory tenant registry.
///
/// Behind the same [`crate::Authenticator`] trait as the single-tenant case, so M7's shared
/// backend is a new impl rather than an edit to every call site.
pub struct Registry {
    keys: std::collections::HashMap<String, KeyRecord>,
    tenants: std::collections::HashMap<String, Tenant>,
}

impl Registry {
    pub fn new() -> Self {
        Self {
            keys: std::collections::HashMap::new(),
            tenants: std::collections::HashMap::new(),
        }
    }

    pub fn add_tenant(&mut self, tenant: Tenant) {
        self.tenants.insert(tenant.id.as_str().to_owned(), tenant);
    }

    pub fn add_key(&mut self, record: KeyRecord) {
        self.keys.insert(record.public_id.clone(), record);
    }

    /// Issue a replacement key and put the old one on a grace period.
    ///
    /// Returns the new key. The old one keeps working until `old_expires_at`, which is the whole
    /// point: without overlapping validity every rotation is an outage, so rotation gets deferred,
    /// so keys live for years. A rotation mechanism nobody uses is worse than none, because it
    /// looks like the problem is solved.
    ///
    /// **Not for a compromised key.** A leaked credential must stop working now, which is
    /// [`Registry::revoke`]. Grace on a compromised key extends the breach.
    ///
    /// `Err` when the named key is unknown — rotating a key that does not exist would otherwise
    /// silently issue a second credential while the operator believed they had replaced one.
    pub fn rotate(
        &mut self,
        public_id: &str,
        old_expires_at: &str,
        issued_at: &str,
        random_bytes: [u8; 32],
    ) -> Result<IssuedKey> {
        let old = self
            .keys
            .get_mut(public_id)
            .ok_or_else(|| Error::Config(format!("no key with public id `{public_id}`")))?;
        let tenant = old.tenant.clone();
        let label = old.label.clone();
        old.expires_at = Some(old_expires_at.to_owned());

        let issued = issue(&tenant, &label, issued_at, random_bytes);
        self.add_key(issued.record.clone());
        Ok(issued)
    }

    /// Remove keys that expired before `now`. Returns how many went.
    ///
    /// Housekeeping only. An expired key already fails authentication, so this is about not
    /// carrying dead rows forever rather than about security.
    pub fn purge_expired(&mut self, now: &str) -> usize {
        let before = self.keys.len();
        self.keys.retain(|_, k| !k.expired_at(now));
        before - self.keys.len()
    }

    /// Revoke by public id. Returns whether anything was removed.
    ///
    /// By removal rather than a flag, so a revoked key cannot be reactivated by flipping a
    /// boolean, and a stale replica cannot resurrect one.
    pub fn revoke(&mut self, public_id: &str) -> bool {
        self.keys.remove(public_id).is_some()
    }

    /// One tenant's policy.
    pub fn tenant(&self, id: &TenantId) -> Option<&Tenant> {
        self.tenants.get(id.as_str())
    }

    /// Every tenant, ordered by id.
    pub fn tenants(&self) -> Vec<&Tenant> {
        let mut all: Vec<&Tenant> = self.tenants.values().collect();
        all.sort_by(|a, b| a.id.as_str().cmp(b.id.as_str()));
        all
    }

    /// Whether a tenant is registered.
    pub fn has_tenant(&self, id: &TenantId) -> bool {
        self.tenants.contains_key(id.as_str())
    }

    /// Every stored key record, ordered by public id.
    ///
    /// Records only — the secret is not in them, so this is safe to print.
    pub fn keys(&self) -> Vec<&KeyRecord> {
        let mut all: Vec<&KeyRecord> = self.keys.values().collect();
        all.sort_by(|a, b| a.public_id.cmp(&b.public_id));
        all
    }

    pub fn key_count(&self) -> usize {
        self.keys.len()
    }

    pub fn tenant_count(&self) -> usize {
        self.tenants.len()
    }
}

impl Default for Registry {
    fn default() -> Self {
        Self::new()
    }
}

impl Registry {
    /// Resolve a credential as of a given time, so expiry is testable without sleeping.
    pub fn authenticate_at(&self, bearer: Option<&str>, now: &str) -> Result<Tenant> {
        // One error for every failure mode, expiry included. If "expired" read differently from
        // "unknown", an attacker holding a leaked-but-expired key would learn it was once valid —
        // and that it belongs to a real tenant worth attacking.
        let deny = || Error::Config("invalid credential".into());

        let presented = bearer.ok_or_else(deny)?;
        let (public_id, secret) = split(presented).ok_or_else(deny)?;
        let record = self.keys.get(public_id).ok_or_else(deny)?;
        if record.expired_at(now) {
            return Err(deny());
        }
        if !record.verifies(secret) {
            return Err(deny());
        }
        self.tenants
            .get(record.tenant.as_str())
            .cloned()
            .ok_or_else(deny)
    }
}

impl crate::Authenticator for Registry {
    fn authenticate(&self, bearer: Option<&str>) -> Result<Tenant> {
        self.authenticate_at(bearer, &now_rfc3339())
    }
}

/// Current time as RFC 3339 in UTC.
///
/// One helper for every timestamp this crate writes, so `expires_at` comparisons are always
/// between strings in the same format — which is what makes lexicographic comparison sound.
fn now_rfc3339() -> String {
    time::OffsetDateTime::now_utc()
        .format(&time::format_description::well_known::Rfc3339)
        .unwrap_or_else(|_| "1970-01-01T00:00:00Z".to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Authenticator;

    fn seed(n: u8) -> [u8; 32] {
        [n; 32]
    }

    fn registry() -> (Registry, String) {
        let mut r = Registry::new();
        let mut alice = Tenant::local();
        alice.id = TenantId::new("alice");
        r.add_tenant(alice);
        let issued = issue(
            &TenantId::new("alice"),
            "laptop",
            "2026-08-04T00:00:00Z",
            seed(7),
        );
        let key = issued.secret.clone();
        r.add_key(issued.record);
        (r, key)
    }

    #[test]
    fn an_issued_key_authenticates_its_tenant() {
        let (r, key) = registry();
        let t = r.authenticate(Some(&key)).expect("valid key");
        assert_eq!(t.id.as_str(), "alice");
    }

    #[test]
    fn the_secret_is_never_in_the_stored_record() {
        // The property that makes a storage compromise survivable. If the secret were
        // recoverable, reading the database would be equivalent to holding every key.
        let issued = issue(&TenantId::new("t"), "l", "2026-08-04T00:00:00Z", seed(3));
        let stored = serde_json::to_string(&issued.record).unwrap();

        let (_, secret_part) = split(&issued.secret).unwrap();
        assert!(
            !stored.contains(secret_part),
            "the secret half must not appear in the serialised record"
        );
        assert!(!stored.contains(&issued.secret), "nor must the full key");
        // The public id may and must appear — that is what the lookup is keyed on.
        assert!(stored.contains(&issued.record.public_id));
    }

    #[test]
    fn a_wrong_secret_with_a_valid_public_id_is_rejected() {
        // The attack this guards: an attacker who learns a public id from a log must gain
        // nothing. Public ids are deliberately loggable, which only holds if this is true.
        let (r, key) = registry();
        let (public_id, _) = split(&key).unwrap();
        let forged = format!("{KEY_PREFIX}_{public_id}_deadbeefdeadbeef");
        assert!(r.authenticate(Some(&forged)).is_err());
    }

    #[test]
    fn every_failure_mode_gives_the_same_message() {
        // No enumeration oracle. If "unknown key" read differently from "bad secret", an
        // attacker could confirm which public ids exist and target them.
        let (r, key) = registry();
        let (public_id, _) = split(&key).unwrap();

        let messages: std::collections::HashSet<String> = [
            None,
            Some("garbage"),
            Some("cr_short"),
            Some("wrongprefix_aa_bb"),
            Some("cr_unknownid_aaaa"),
            Some(&format!("{KEY_PREFIX}_{public_id}_wrongsecret")),
            Some("cr_a_b_c_extra"),
        ]
        .iter()
        .map(|b| {
            r.authenticate(b.map(|s| s as &str))
                .unwrap_err()
                .to_string()
        })
        .collect();

        assert_eq!(
            messages.len(),
            1,
            "distinguishable errors let an attacker enumerate valid keys: {messages:?}"
        );
    }

    #[test]
    fn two_issuances_never_collide() {
        let a = issue(&TenantId::new("t"), "a", "2026-08-04T00:00:00Z", seed(1));
        let b = issue(&TenantId::new("t"), "b", "2026-08-04T00:00:00Z", seed(2));
        assert_ne!(a.record.public_id, b.record.public_id);
        assert_ne!(a.secret, b.secret);
    }

    #[test]
    fn revocation_removes_the_key_rather_than_flagging_it() {
        // Removal, not a boolean. A flag can be flipped back by a bug or resurrected by a
        // stale replica; an absent row cannot authenticate.
        let (mut r, key) = registry();
        let (public_id, _) = split(&key).unwrap();
        let public_id = public_id.to_owned();

        assert!(r.authenticate(Some(&key)).is_ok());
        assert!(r.revoke(&public_id));
        assert!(
            r.authenticate(Some(&key)).is_err(),
            "a revoked key must not work"
        );
        assert!(
            !r.revoke(&public_id),
            "revoking twice reports nothing removed"
        );
    }

    #[test]
    fn one_tenants_key_never_authenticates_as_another() {
        let mut r = Registry::new();
        for name in ["alice", "bob"] {
            let mut t = Tenant::local();
            t.id = TenantId::new(name);
            r.add_tenant(t);
        }
        let alice = issue(
            &TenantId::new("alice"),
            "",
            "2026-08-04T00:00:00Z",
            seed(11),
        );
        let bob = issue(&TenantId::new("bob"), "", "2026-08-04T00:00:00Z", seed(22));
        let (alice_key, bob_key) = (alice.secret.clone(), bob.secret.clone());
        r.add_key(alice.record);
        r.add_key(bob.record);

        assert_eq!(
            r.authenticate(Some(&alice_key)).unwrap().id.as_str(),
            "alice"
        );
        assert_eq!(r.authenticate(Some(&bob_key)).unwrap().id.as_str(), "bob");
    }

    #[test]
    fn an_issued_key_is_useless_until_its_tenant_is_registered() {
        // The bug that shipped and was only found by running the CLI end to end: `keys issue`
        // added the key and not the tenant, so every issued credential returned 401 with nothing
        // in either log to explain it. Every other test here registered the tenant by hand, which
        // is exactly why none of them caught it.
        let mut r = Registry::new();
        let issued = issue(&TenantId::new("acme"), "", "2026-08-04T00:00:00Z", seed(4));
        r.add_key(issued.record);
        assert!(
            r.authenticate(Some(&issued.secret)).is_err(),
            "a key without a tenant record must fail closed"
        );
        assert!(!r.has_tenant(&TenantId::new("acme")));

        let mut t = Tenant::local();
        t.id = TenantId::new("acme");
        r.add_tenant(t);
        assert!(
            r.authenticate(Some(&issued.secret)).is_ok(),
            "and work once the tenant exists"
        );
    }

    #[test]
    fn a_key_whose_tenant_was_deleted_stops_working() {
        // Fails closed. A key outliving its tenant would authenticate to nothing, and the
        // permissive reading — fall back to a default tenant — would silently grant access.
        let mut r = Registry::new();
        let issued = issue(&TenantId::new("ghost"), "", "2026-08-04T00:00:00Z", seed(9));
        let key = issued.secret.clone();
        r.add_key(issued.record);
        // No `add_tenant`.
        assert!(r.authenticate(Some(&key)).is_err());
    }

    #[test]
    fn malformed_keys_are_rejected_without_panicking() {
        for bad in [
            "",
            "cr",
            "cr_",
            "cr__",
            "_a_b",
            "cr_a",
            "cr_a_b_c",
            "CR_a_b",
            "  cr_a_b  ",
        ] {
            assert!(split(bad).is_none(), "{bad:?} should not parse");
        }
        assert!(split("cr_abc_def").is_some());
    }

    #[test]
    fn the_key_carries_a_recognisable_prefix() {
        // So a leaked credential is findable by a secret scanner, in a log or a commit.
        let issued = issue(&TenantId::new("t"), "", "2026-08-04T00:00:00Z", seed(5));
        assert!(issued.secret.starts_with("cr_"));
    }
}

/// Load a registry from a JSON file, and save one back.
///
/// Persistence for issued keys and tenants. Without it, restarting the service invalidates
/// every customer's credential — which for a hosted product is not a degradation, it is an
/// outage that only ends when every tenant is re-onboarded.
///
/// JSON rather than SQLite: the key set is small, read once at startup, and edited by an
/// operator. A file they can inspect and diff is worth more here than query capability, and the
/// records contain only hashes, so it is not a secret store.
impl Registry {
    /// Read a registry from disk. A missing file yields an empty registry.
    ///
    /// Missing is not an error: a fresh deployment has no keys yet, and refusing to start would
    /// make bootstrapping impossible. A *malformed* file **is** an error — starting with
    /// silently-empty auth would reject every real credential while looking healthy.
    pub fn load(path: &std::path::Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::new());
        }
        let raw = std::fs::read_to_string(path)
            .map_err(|e| Error::Config(format!("reading {}: {e}", path.display())))?;
        let stored: Stored = serde_json::from_str(&raw)
            .map_err(|e| Error::Config(format!("parsing {}: {e}", path.display())))?;

        let mut registry = Self::new();
        for tenant in stored.tenants {
            registry.add_tenant(tenant);
        }
        for key in stored.keys {
            registry.add_key(key);
        }
        Ok(registry)
    }

    /// Write the registry to disk atomically.
    ///
    /// Temp-file-and-rename, because a partial write here is worse than no write: a truncated
    /// registry parses as malformed and refuses to start, taking the service down on the next
    /// restart rather than at the moment of the fault.
    pub fn save(&self, path: &std::path::Path) -> Result<()> {
        let stored = Stored {
            tenants: self.tenants.values().cloned().collect(),
            keys: self.keys.values().cloned().collect(),
        };
        let json = serde_json::to_string_pretty(&stored)
            .map_err(|e| Error::Config(format!("serialising registry: {e}")))?;

        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| Error::Config(format!("creating {}: {e}", parent.display())))?;
            }
        }
        let temp = path.with_extension("tmp");
        std::fs::write(&temp, json)
            .map_err(|e| Error::Config(format!("writing {}: {e}", temp.display())))?;
        std::fs::rename(&temp, path)
            .map_err(|e| Error::Config(format!("renaming into {}: {e}", path.display())))?;
        Ok(())
    }
}

/// On-disk shape. Vectors rather than maps, so the file reads in a stable order.
#[derive(Serialize, Deserialize)]
struct Stored {
    #[serde(default)]
    tenants: Vec<Tenant>,
    #[serde(default)]
    keys: Vec<KeyRecord>,
}

#[cfg(test)]
mod rotation_tests {
    use super::*;

    const T0: &str = "2026-08-04T00:00:00Z";
    const GRACE_END: &str = "2026-08-11T00:00:00Z";

    fn registry() -> (Registry, IssuedKey) {
        let mut r = Registry::new();
        let mut t = Tenant::local();
        t.id = TenantId::new("acme");
        r.add_tenant(t);
        let issued = issue(&TenantId::new("acme"), "prod", T0, [0x11; 32]);
        r.add_key(issued.record.clone());
        (r, issued)
    }

    #[test]
    fn both_keys_work_during_the_grace_period() {
        // The whole reason rotation exists. Without overlapping validity every rotation is an
        // outage, so rotation gets deferred, so keys live for years — a mechanism nobody uses is
        // worse than none, because it looks like the problem is solved.
        let (mut r, old) = registry();
        let new = r
            .rotate(&old.record.public_id, GRACE_END, T0, [0x22; 32])
            .expect("the key exists");

        let during = "2026-08-05T00:00:00Z";
        assert_eq!(
            r.authenticate_at(Some(&old.secret), during)
                .unwrap()
                .id
                .as_str(),
            "acme",
            "the old key must keep working so the tenant can deploy the replacement"
        );
        assert_eq!(
            r.authenticate_at(Some(&new.secret), during)
                .unwrap()
                .id
                .as_str(),
            "acme"
        );
    }

    #[test]
    fn the_old_key_stops_at_the_grace_boundary() {
        let (mut r, old) = registry();
        let new = r
            .rotate(&old.record.public_id, GRACE_END, T0, [0x22; 32])
            .unwrap();

        assert!(
            r.authenticate_at(Some(&old.secret), GRACE_END).is_err(),
            "expiry must be inclusive — at the boundary the key is done"
        );
        assert!(
            r.authenticate_at(Some(&old.secret), "2026-09-01T00:00:00Z")
                .is_err()
        );
        assert!(
            r.authenticate_at(Some(&new.secret), "2026-09-01T00:00:00Z")
                .is_ok(),
            "the replacement has no expiry"
        );
    }

    #[test]
    fn the_rotated_key_keeps_the_tenant_and_label() {
        // A replacement that landed on a different tenant would be a privilege change disguised
        // as housekeeping.
        let (mut r, old) = registry();
        let new = r
            .rotate(&old.record.public_id, GRACE_END, T0, [0x22; 32])
            .unwrap();
        assert_eq!(new.record.tenant.as_str(), "acme");
        assert_eq!(new.record.label, "prod");
        assert_ne!(new.record.public_id, old.record.public_id);
        assert_ne!(new.secret, old.secret);
    }

    #[test]
    fn a_new_key_has_no_expiry_by_default() {
        // A credential that silently stops working on a date nobody remembers is an outage
        // waiting for a quiet weekend. Expiry is set deliberately, by rotation.
        let issued = issue(&TenantId::new("t"), "", T0, [0x33; 32]);
        assert_eq!(issued.record.expires_at, None);
    }

    #[test]
    fn rotating_an_unknown_key_is_an_error() {
        // Otherwise a typo silently issues a *second* live credential while the operator believes
        // they replaced one — the opposite of what rotation is for.
        let (mut r, _) = registry();
        assert!(r.rotate("nosuchkey", GRACE_END, T0, [0x44; 32]).is_err());
        assert_eq!(r.key_count(), 1, "no key may be added on the error path");
    }

    #[test]
    fn expiry_is_indistinguishable_from_any_other_failure() {
        // An attacker holding a leaked-but-expired key must not learn it was once valid, or that
        // it belongs to a real tenant worth attacking.
        let (mut r, old) = registry();
        r.rotate(&old.record.public_id, GRACE_END, T0, [0x22; 32])
            .unwrap();

        let after = "2026-09-01T00:00:00Z";
        let messages: std::collections::HashSet<String> =
            [Some(old.secret.as_str()), Some("cr_unknownid_aaaa"), None]
                .iter()
                .map(|b| r.authenticate_at(*b, after).unwrap_err().to_string())
                .collect();
        assert_eq!(
            messages.len(),
            1,
            "expiry must not be a distinguishable outcome"
        );
    }

    #[test]
    fn revocation_beats_grace_for_a_compromised_key() {
        // Grace on a compromised key extends the breach. Revocation is removal, and it must take
        // effect immediately regardless of any expiry that was set.
        let (mut r, old) = registry();
        r.rotate(&old.record.public_id, GRACE_END, T0, [0x22; 32])
            .unwrap();
        let during = "2026-08-05T00:00:00Z";
        assert!(r.authenticate_at(Some(&old.secret), during).is_ok());

        assert!(r.revoke(&old.record.public_id));
        assert!(
            r.authenticate_at(Some(&old.secret), during).is_err(),
            "a revoked key must not survive its own grace period"
        );
    }

    #[test]
    fn purging_removes_only_expired_keys() {
        let (mut r, old) = registry();
        r.rotate(&old.record.public_id, GRACE_END, T0, [0x22; 32])
            .unwrap();
        assert_eq!(r.key_count(), 2);

        assert_eq!(r.purge_expired("2026-08-05T00:00:00Z"), 0, "still in grace");
        assert_eq!(r.purge_expired("2026-09-01T00:00:00Z"), 1);
        assert_eq!(r.key_count(), 1, "the live replacement must survive");
    }

    #[test]
    fn an_expiry_survives_a_save_and_load() {
        // Otherwise a restart during a grace period silently un-expires the old key.
        let path = std::env::temp_dir().join(format!("coderoute-rot-{}.json", std::process::id()));
        let _ = std::fs::remove_file(&path);

        let (mut r, old) = registry();
        r.rotate(&old.record.public_id, GRACE_END, T0, [0x22; 32])
            .unwrap();
        r.save(&path).unwrap();

        let reloaded = Registry::load(&path).unwrap();
        assert!(
            reloaded
                .authenticate_at(Some(&old.secret), "2026-09-01T00:00:00Z")
                .is_err(),
            "the expiry must persist, or a restart resurrects a retired key"
        );
        assert!(
            reloaded
                .authenticate_at(Some(&old.secret), "2026-08-05T00:00:00Z")
                .is_ok(),
            "and it must still be honoured during grace"
        );
        let _ = std::fs::remove_file(&path);
    }
}

#[cfg(test)]
mod persistence_tests {
    use super::*;
    use crate::Authenticator;

    fn temp_path(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("coderoute-keys-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d.join(name)
    }

    #[test]
    fn a_registry_survives_a_restart() {
        // The point. Without this, restarting the service invalidates every customer's
        // credential — an outage that only ends when every tenant is re-onboarded.
        let path = temp_path("survives.json");
        let _ = std::fs::remove_file(&path);

        let issued = {
            let mut r = Registry::new();
            let mut t = Tenant::local();
            t.id = TenantId::new("acme");
            r.add_tenant(t);
            let issued = issue(
                &TenantId::new("acme"),
                "ci",
                "2026-08-04T00:00:00Z",
                [0x5A; 32],
            );
            r.add_key(issued.record.clone());
            r.save(&path).unwrap();
            issued
        };

        let reloaded = Registry::load(&path).unwrap();
        let tenant = reloaded
            .authenticate(Some(&issued.secret))
            .expect("the key must still authenticate after a restart");
        assert_eq!(tenant.id.as_str(), "acme");

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn the_saved_file_contains_no_secret() {
        // It is written to disk and read by operators, so it must hold only hashes.
        let path = temp_path("nosecret.json");
        let _ = std::fs::remove_file(&path);

        let mut r = Registry::new();
        let mut t = Tenant::local();
        t.id = TenantId::new("acme");
        r.add_tenant(t);
        let issued = issue(
            &TenantId::new("acme"),
            "ci",
            "2026-08-04T00:00:00Z",
            [0x77; 32],
        );
        r.add_key(issued.record);
        r.save(&path).unwrap();

        let on_disk = std::fs::read_to_string(&path).unwrap();
        let (_, secret_part) = split(&issued.secret).unwrap();
        assert!(
            !on_disk.contains(secret_part),
            "the secret half must not be persisted"
        );
        assert!(!on_disk.contains(&issued.secret));

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_missing_file_yields_an_empty_registry_rather_than_an_error() {
        // A fresh deployment has no keys yet, and refusing to start would make bootstrapping
        // impossible.
        let path = temp_path("absent.json");
        let _ = std::fs::remove_file(&path);
        let r = Registry::load(&path).expect("a missing registry is not an error");
        assert_eq!(r.key_count(), 0);
        assert_eq!(r.tenant_count(), 0);
    }

    #[test]
    fn a_malformed_file_is_an_error_rather_than_an_empty_registry() {
        // The dangerous case. Starting with silently-empty auth would reject every real
        // credential while the service looked healthy — an outage misattributed to the clients.
        let path = temp_path("malformed.json");
        std::fs::write(&path, "{ this is not json").unwrap();
        assert!(
            Registry::load(&path).is_err(),
            "a corrupt registry must refuse to start, not start with no keys"
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_revocation_persists() {
        let path = temp_path("revoked.json");
        let _ = std::fs::remove_file(&path);

        let mut r = Registry::new();
        let mut t = Tenant::local();
        t.id = TenantId::new("acme");
        r.add_tenant(t);
        let issued = issue(
            &TenantId::new("acme"),
            "",
            "2026-08-04T00:00:00Z",
            [0x33; 32],
        );
        let public_id = issued.record.public_id.clone();
        r.add_key(issued.record);
        r.save(&path).unwrap();

        let mut r = Registry::load(&path).unwrap();
        assert!(r.revoke(&public_id));
        r.save(&path).unwrap();

        let reloaded = Registry::load(&path).unwrap();
        assert!(
            reloaded.authenticate(Some(&issued.secret)).is_err(),
            "a revoked key must stay revoked across a restart"
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn saving_leaves_no_temp_file_behind() {
        // The atomic write must clean up after itself, or a stale `.tmp` accumulates and an
        // operator inspecting the directory cannot tell which file is live.
        let path = temp_path("atomic.json");
        let _ = std::fs::remove_file(&path);
        Registry::new().save(&path).unwrap();
        assert!(path.exists());
        assert!(
            !path.with_extension("tmp").exists(),
            "the temp file must be renamed, not copied"
        );
        let _ = std::fs::remove_file(&path);
    }
}
