//! The M6 exit condition, as one test.
//!
//! > **Done when** two tenants share a pool with isolated caches, independent budgets, and
//! > neither can starve the other under load.
//!
//! Each clause is asserted separately below, because they fail independently and for different
//! reasons — a single "multi-tenancy works" test would tell you nothing about which broke.

use coderoute_cache::{CacheKey, Lookup, ResponseCache};
use coderoute_core::{Dialect, ModelId, PrefixHash, TenantId};
use coderoute_tenant::{
    Admission, Authenticator, Disclosure, Quota, Registry, Tenant, disclose_cache_read, issue,
};

const POOL: &str = "shared-pool";

fn tenant(name: &str, dedicated: bool) -> Tenant {
    let mut t = Tenant::local();
    t.id = TenantId::new(name);
    t.key_pool = POOL.to_owned();
    t.dedicated_key = dedicated;
    t
}

fn key(tenant: &str, request: &[u8]) -> CacheKey {
    CacheKey::new(
        TenantId::new(tenant),
        ModelId::new("ollama_cloud:glm-5.2"),
        Dialect::OpenAiChat,
        PrefixHash::of(request),
    )
}

#[test]
fn two_tenants_share_a_pool_with_isolated_caches() {
    // Byte-identical requests, one pool, and no cross-visibility. A cross-tenant hit here is a
    // data breach rather than a wrong answer, which is why the key type makes it impossible to
    // look up an entry without naming a tenant.
    let cache = ResponseCache::new(1_024, std::time::Duration::from_secs(3_600), 1 << 20);
    let request = br#"{"messages":[{"role":"user","content":"summarise our contract"}]}"#;

    cache.put(
        key("acme", request),
        b"acme's confidential summary".to_vec(),
    );
    cache.put(
        key("globex", request),
        b"globex's confidential summary".to_vec(),
    );

    assert_eq!(
        cache.get(&key("acme", request)),
        Lookup::Hit(b"acme's confidential summary".to_vec())
    );
    assert_eq!(
        cache.get(&key("globex", request)),
        Lookup::Hit(b"globex's confidential summary".to_vec())
    );
    assert_eq!(
        cache.get(&key("initech", request)),
        Lookup::Miss,
        "a third tenant in the same pool sending the same bytes must get nothing"
    );
}

#[test]
fn a_tenants_data_is_removable_on_offboarding() {
    // With pooled upstream credentials the cache is the only place a tenant's response bodies
    // persist, so "delete my data" has to reach it — and must not take anyone else's with it.
    let cache = ResponseCache::new(1_024, std::time::Duration::from_secs(3_600), 1 << 20);
    cache.put(key("leaving", b"q1"), b"a".to_vec());
    cache.put(key("leaving", b"q2"), b"b".to_vec());
    cache.put(key("staying", b"q1"), b"c".to_vec());

    assert_eq!(cache.evict_tenant(&TenantId::new("leaving")), 2);
    assert_eq!(cache.get(&key("leaving", b"q1")), Lookup::Miss);
    assert_eq!(
        cache.get(&key("staying", b"q1")),
        Lookup::Hit(b"c".to_vec())
    );
}

#[test]
fn budgets_are_independent() {
    // One tenant exhausting its quota must not consume another's. Both are in the same pool, so
    // the isolation has to come from per-tenant accounting rather than from separation.
    let admission = std::sync::Arc::new(Admission::new(
        Quota {
            rate_per_sec: 1_000.0,
            burst: 1_000.0,
        },
        100,
    ));
    let small = Quota {
        rate_per_sec: 1.0,
        burst: 2.0,
    };

    let mut acme_held = Vec::new();
    for _ in 0..2 {
        acme_held.push(
            admission
                .try_admit(POOL, &TenantId::new("acme"), small, 0.0)
                .expect("within quota"),
        );
    }
    assert!(
        admission
            .try_admit(POOL, &TenantId::new("acme"), small, 0.0)
            .is_err(),
        "acme has spent its own burst"
    );
    // Globex is untouched by that.
    let globex = admission
        .try_admit(POOL, &TenantId::new("globex"), small, 0.0)
        .expect("globex has its own budget");

    admission.release(globex);
    for a in acme_held {
        admission.release(a);
    }
}

#[test]
fn neither_tenant_can_starve_the_other_under_load() {
    // The load clause. Acme floods the shared pool; globex must still be served throughout,
    // not merely eventually.
    let admission = std::sync::Arc::new(Admission::new(
        Quota {
            rate_per_sec: 1_000.0,
            burst: 1_000.0,
        },
        3,
    ));
    let generous = Quota {
        rate_per_sec: 10_000.0,
        burst: 10_000.0,
    };

    // Globex holds one slot, making the pool genuinely contended.
    let globex_first = admission
        .try_admit(POOL, &TenantId::new("globex"), generous, 0.0)
        .expect("globex's first request");

    let mut acme_held = Vec::new();
    let mut acme_refused = 0;
    for i in 0..200 {
        match admission.try_admit(POOL, &TenantId::new("acme"), generous, f64::from(i) * 1e-4) {
            Ok(a) => acme_held.push(a),
            Err(_) => acme_refused += 1,
        }
    }

    assert_eq!(
        acme_held.len(),
        3,
        "acme must be held to its reservation while globex is active"
    );
    assert!(acme_refused > 100, "the flood should mostly be refused");

    // The property: globex is still served while acme is at its cap and hammering.
    for i in 0..10 {
        let g = admission
            .try_admit(POOL, &TenantId::new("globex"), generous, 1.0 + f64::from(i))
            .expect("globex starved by acme's flood");
        admission.release(g);
    }

    admission.release(globex_first);
    for a in acme_held {
        admission.release(a);
    }
}

#[test]
fn neither_tenant_can_probe_the_pools_upstream_cache() {
    // The subtler isolation clause, and the one that does not follow from tenant-scoped keys.
    //
    // Our cache is isolated. The *upstream's* is not: with a pooled credential it is keyed on
    // (credential, prefix), so tenants in one pool share it. The upstream then reports
    // `cache_read_input_tokens`, which answers "did someone else on this key just send these
    // exact bytes?" — a confirmation oracle over another tenant's content.
    let pooled = tenant("acme", false);

    assert_eq!(
        disclose_cache_read(&pooled, false),
        Disclosure::Suppress,
        "a cache read on a prefix this tenant never warmed is another tenant's activity"
    );
    assert_eq!(
        disclose_cache_read(&pooled, true),
        Disclosure::Report,
        "its own continuations stay honest, or the cache economics become invisible"
    );
    assert_eq!(
        disclose_cache_read(&tenant("solo", true), false),
        Disclosure::Report,
        "a dedicated key has a cache namespace of one, so there is nothing to hide"
    );
}

#[test]
fn each_tenant_authenticates_only_as_itself() {
    let mut registry = Registry::new();
    registry.add_tenant(tenant("acme", false));
    registry.add_tenant(tenant("globex", false));

    let acme = issue(
        &TenantId::new("acme"),
        "ci",
        "2026-08-04T00:00:00Z",
        [0xA1; 32],
    );
    let globex = issue(
        &TenantId::new("globex"),
        "ci",
        "2026-08-04T00:00:00Z",
        [0xB2; 32],
    );
    let (acme_key, globex_key) = (acme.secret.clone(), globex.secret.clone());
    registry.add_key(acme.record);
    registry.add_key(globex.record);

    assert_eq!(
        registry.authenticate(Some(&acme_key)).unwrap().id.as_str(),
        "acme"
    );
    assert_eq!(
        registry
            .authenticate(Some(&globex_key))
            .unwrap()
            .id
            .as_str(),
        "globex"
    );

    // Splicing acme's public id onto globex's secret must not authenticate as either.
    let (acme_id, _) = coderoute_tenant::keys::split(&acme_key).unwrap();
    let (_, globex_secret) = coderoute_tenant::keys::split(&globex_key).unwrap();
    let spliced = format!("cr_{acme_id}_{globex_secret}");
    assert!(
        registry.authenticate(Some(&spliced)).is_err(),
        "a spliced credential must be rejected"
    );
}

#[test]
fn revoking_one_tenants_key_does_not_affect_the_other() {
    let mut registry = Registry::new();
    registry.add_tenant(tenant("acme", false));
    registry.add_tenant(tenant("globex", false));

    let acme = issue(
        &TenantId::new("acme"),
        "",
        "2026-08-04T00:00:00Z",
        [0x11; 32],
    );
    let globex = issue(
        &TenantId::new("globex"),
        "",
        "2026-08-04T00:00:00Z",
        [0x22; 32],
    );
    let (acme_key, globex_key) = (acme.secret.clone(), globex.secret.clone());
    let acme_id = acme.record.public_id.clone();
    registry.add_key(acme.record);
    registry.add_key(globex.record);

    assert!(registry.revoke(&acme_id));
    assert!(registry.authenticate(Some(&acme_key)).is_err());
    assert!(
        registry.authenticate(Some(&globex_key)).is_ok(),
        "revocation must be scoped to one key"
    );
}
