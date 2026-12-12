//! Fair-share admission before egress.
//!
//! ## The property that matters
//!
//! Tenants sharing a pooled upstream credential share that credential's rate limit. So one
//! tenant issuing a burst must not consume the whole pool and starve the rest — and a plain
//! global limiter does exactly that, admitting whoever arrives first until the pool is empty.
//!
//! Two gates, and both are needed:
//!
//! 1. **A per-tenant bucket**, which caps any one tenant's own rate.
//! 2. **A pool reservation**, which guarantees every *active* tenant a share of the pool even
//!    when another is saturating it.
//!
//! The second is the one that actually prevents starvation. A per-tenant bucket alone still
//! lets a tenant with a generous quota drain a small pool; the reservation is what makes the
//! guarantee hold regardless of how quotas are configured.
//!
//! ## Why time is passed in
//!
//! Every method takes `now`. The caller supplies the clock, so the starvation property can be
//! tested deterministically rather than by sleeping and hoping. A limiter tested with real
//! sleeps is a limiter whose edge cases are never tested.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use coderoute_core::TenantId;
use serde::{Deserialize, Serialize};

/// Per-tenant rate allowance.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Quota {
    /// Sustained requests per second.
    pub rate_per_sec: f64,
    /// Burst capacity, in requests.
    ///
    /// Above the sustained rate so a normal agent turn — several tool calls issued together —
    /// is not throttled. A burst of 1 would make the limiter fire on ordinary behaviour.
    pub burst: f64,
}

impl Default for Quota {
    fn default() -> Self {
        Self {
            rate_per_sec: 10.0,
            burst: 30.0,
        }
    }
}

/// Why a request was not admitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rejection {
    /// The whole process is at its in-flight ceiling.
    ///
    /// Distinct from the other two because it is not about *this* tenant or *this* pool: the
    /// service itself is saturated, and no amount of quota adjustment fixes it. Only more capacity
    /// does. Reported separately so an operator is not sent to tune a quota when they need another
    /// instance.
    ///
    /// This is the gate the per-tenant reservation cannot provide. With a reservation of 8 and N
    /// tenants the global ceiling is 8N — which grows without limit as tenants are added, so it is
    /// not a ceiling at all.
    Saturated,
    /// This tenant is over its own quota. Its own fault, and retryable.
    TenantQuota,
    /// The shared pool is saturated and this tenant already holds its fair share.
    ///
    /// Distinguished from `TenantQuota` because the two mean different things to whoever reads
    /// the metric: one says "raise this tenant's quota", the other says "the pool needs more
    /// capacity or another key". Collapsing them would hide which.
    PoolContention,
}

impl Rejection {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::TenantQuota => "tenant_quota",
            Self::PoolContention => "pool_contention",
            Self::Saturated => "saturated",
        }
    }
}

/// A token bucket.
#[derive(Clone, Copy, Debug)]
struct Bucket {
    tokens: f64,
    last_refill_secs: f64,
}

impl Bucket {
    fn new(burst: f64, now: f64) -> Self {
        Self {
            tokens: burst,
            last_refill_secs: now,
        }
    }

    fn refill(&mut self, quota: Quota, now: f64) {
        let elapsed = (now - self.last_refill_secs).max(0.0);
        self.tokens = (self.tokens + elapsed * quota.rate_per_sec).min(quota.burst);
        self.last_refill_secs = now;
    }

    fn try_take(&mut self, quota: Quota, now: f64) -> bool {
        self.refill(quota, now);
        if self.tokens >= 1.0 {
            self.tokens -= 1.0;
            true
        } else {
            false
        }
    }
}

/// One pooled credential's admission state.
struct PoolState {
    /// The pool's own bucket, standing in for the upstream rate limit.
    shared: Bucket,
    /// Per-tenant buckets.
    tenants: HashMap<String, Bucket>,
    /// In-flight requests per tenant, for the fair-share reservation.
    in_flight: HashMap<String, u32>,
}

/// Fair-share admission across pooled credentials.
pub struct Admission {
    pools: Mutex<HashMap<String, PoolState>>,
    /// Requests in flight across every pool and tenant.
    ///
    /// Tracked separately from the per-pool counts because it is the only figure that bounds the
    /// process's own resources — tasks, connections, and the streaming tail buffer each in-flight
    /// request holds.
    global_in_flight: Mutex<u32>,
    /// Hard ceiling on `global_in_flight`.
    max_in_flight: u32,
    /// The pool's aggregate allowance, standing in for the upstream limit.
    pool_quota: Quota,
    /// Concurrent requests one tenant may hold while others are waiting.
    ///
    /// The reservation. Without it, a tenant with a large quota drains a small pool and every
    /// other tenant sees `PoolContention` forever.
    per_tenant_concurrency: u32,
}

impl Admission {
    pub fn new(pool_quota: Quota, per_tenant_concurrency: u32) -> Self {
        Self::with_ceiling(pool_quota, per_tenant_concurrency, u32::MAX)
    }

    /// As [`Admission::new`], with a global in-flight ceiling.
    pub fn with_ceiling(
        pool_quota: Quota,
        per_tenant_concurrency: u32,
        max_in_flight: u32,
    ) -> Self {
        Self {
            pools: Mutex::new(HashMap::new()),
            global_in_flight: Mutex::new(0),
            // Floored at 1 so a misconfigured zero serialises the service rather than stopping it.
            max_in_flight: max_in_flight.max(1),
            pool_quota,
            // A cap of 0 would admit nothing. Floored at 1 so a misconfiguration degrades to
            // "strictly serialised" rather than "service down".
            per_tenant_concurrency: per_tenant_concurrency.max(1),
        }
    }

    /// Try to admit one request. `now` is seconds from any fixed epoch.
    ///
    /// Takes `&Arc<Self>` so the returned guard can release itself on drop. That is not an
    /// ergonomic preference — see [`Admitted`] for the bug that made it necessary.
    pub fn try_admit(
        self: &Arc<Self>,
        pool: &str,
        tenant: &TenantId,
        quota: Quota,
        now: f64,
    ) -> Result<Admitted, Rejection> {
        // Checked before anything else, and before any token is spent. When the process is
        // saturated the answer is the same for every tenant, so charging a quota for a refusal
        // nobody could have avoided would penalise them for our capacity.
        {
            let global = self
                .global_in_flight
                .lock()
                .expect("admission mutex poisoned");
            if *global >= self.max_in_flight {
                return Err(Rejection::Saturated);
            }
        }

        let mut pools = self.pools.lock().expect("admission mutex poisoned");
        let state = pools.entry(pool.to_owned()).or_insert_with(|| PoolState {
            shared: Bucket::new(self.pool_quota.burst, now),
            tenants: HashMap::new(),
            in_flight: HashMap::new(),
        });

        let key = tenant.as_str().to_owned();

        // 1. The tenant's own quota, checked first so a tenant over its limit is told that
        //    rather than being blamed on pool contention.
        let bucket = state
            .tenants
            .entry(key.clone())
            .or_insert_with(|| Bucket::new(quota.burst, now));
        if !bucket.try_take(quota, now) {
            return Err(Rejection::TenantQuota);
        }

        // 2. The fair-share reservation. Only binding while the pool is actually contended:
        //    with capacity to spare there is nobody to starve, and refusing then would waste
        //    the pool to enforce a fairness nobody needs.
        let mine = state.in_flight.get(&key).copied().unwrap_or(0);
        let others: u32 = state
            .in_flight
            .iter()
            .filter(|(k, _)| *k != &key)
            .map(|(_, v)| *v)
            .sum();
        let contended = others > 0;

        if contended && mine >= self.per_tenant_concurrency {
            // Refund the tenant token: the request was refused for a pool-wide reason, so
            // charging the tenant's own quota for it would penalise them twice — once now and
            // again on the retry.
            if let Some(b) = state.tenants.get_mut(&key) {
                b.tokens += 1.0;
            }
            return Err(Rejection::PoolContention);
        }

        // 3. The pool's aggregate rate.
        if !state.shared.try_take(self.pool_quota, now) {
            if let Some(b) = state.tenants.get_mut(&key) {
                b.tokens += 1.0;
            }
            return Err(Rejection::PoolContention);
        }

        *state.in_flight.entry(key.clone()).or_insert(0) += 1;
        // Incremented last, so nothing on a rejection path leaks a slot. A leaked global slot is
        // permanent — there is no release to pair with it — and would ratchet the ceiling down
        // until the process refused everything.
        if let Ok(mut global) = self.global_in_flight.lock() {
            *global += 1;
        }
        Ok(Admitted {
            admission: Arc::clone(self),
            pool: pool.to_owned(),
            tenant: key,
        })
    }

    /// Release a completed request.
    ///
    /// Consumes the guard, which drops it, which does the work. Kept as a named method because
    /// `drop(guard)` at a call site reads like a formality rather than the release it is.
    pub fn release(&self, admitted: Admitted) {
        drop(admitted);
    }

    fn release_inner(&self, pool: &str, tenant: &str) {
        if let Ok(mut global) = self.global_in_flight.lock() {
            *global = global.saturating_sub(1);
        }
        let mut pools = self.pools.lock().expect("admission mutex poisoned");
        if let Some(state) = pools.get_mut(pool) {
            if let Some(n) = state.in_flight.get_mut(tenant) {
                *n = n.saturating_sub(1);
                if *n == 0 {
                    // Removed rather than left at zero, so `others > 0` means genuinely
                    // active rather than merely seen once.
                    state.in_flight.remove(tenant);
                }
            }
        }
    }

    /// Requests in flight across the whole process.
    pub fn global_in_flight(&self) -> u32 {
        *self
            .global_in_flight
            .lock()
            .expect("admission mutex poisoned")
    }

    /// Fraction of the global ceiling in use, for a saturation metric.
    ///
    /// `None` when no ceiling is configured — an unbounded service has no saturation to report, and
    /// rendering that as 0% would look like abundant headroom.
    pub fn saturation(&self) -> Option<f64> {
        (self.max_in_flight < u32::MAX)
            .then(|| f64::from(self.global_in_flight()) / f64::from(self.max_in_flight))
    }

    /// In-flight requests for one tenant. For tests and metrics.
    pub fn in_flight(&self, pool: &str, tenant: &TenantId) -> u32 {
        self.pools
            .lock()
            .expect("admission mutex poisoned")
            .get(pool)
            .and_then(|s| s.in_flight.get(tenant.as_str()).copied())
            .unwrap_or(0)
    }
}

/// An admitted request. **Releases itself on drop.**
///
/// This was originally a plain handle that the caller had to release explicitly, carrying a
/// `#[must_use]` note saying exactly that. It shipped with the release never called: `let _guard =
/// admit(...)` satisfies `must_use` while doing precisely the wrong thing, so the in-flight count
/// only ever grew and the service would have refused every request permanently once it reached the
/// ceiling.
///
/// An attribute that describes an obligation does not create one. RAII does — the slot cannot be
/// leaked now because there is no way to hold the guard without also dropping it eventually. The
/// only remaining requirement is that the guard live as long as the work, which for a streamed
/// response means moving it into the task that drives the stream.
pub struct Admitted {
    admission: Arc<Admission>,
    pool: String,
    tenant: String,
}

impl std::fmt::Debug for Admitted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Hand-written because `Admission` holds mutexes and is not `Debug`; the pool and tenant
        // are what a log actually wants anyway.
        f.debug_struct("Admitted")
            .field("pool", &self.pool)
            .field("tenant", &self.tenant)
            .finish()
    }
}

impl Drop for Admitted {
    fn drop(&mut self) {
        self.admission.release_inner(&self.pool, &self.tenant);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tenant(name: &str) -> TenantId {
        TenantId::new(name)
    }

    /// Constructors return `Arc` because the guard holds one to release itself.
    fn admission(pool: Quota, per_tenant: u32) -> Arc<Admission> {
        Arc::new(Admission::new(pool, per_tenant))
    }

    fn bounded(pool: Quota, per_tenant: u32, ceiling: u32) -> Arc<Admission> {
        Arc::new(Admission::with_ceiling(pool, per_tenant, ceiling))
    }

    fn generous() -> Quota {
        Quota {
            rate_per_sec: 1_000.0,
            burst: 1_000.0,
        }
    }

    #[test]
    fn a_request_within_quota_is_admitted() {
        let a = admission(generous(), 4);
        let ok = a.try_admit("default", &tenant("alice"), generous(), 0.0);
        assert!(ok.is_ok());
        assert_eq!(a.in_flight("default", &tenant("alice")), 1);
    }

    #[test]
    fn releasing_frees_the_slot() {
        let a = admission(generous(), 4);
        let admitted = a
            .try_admit("default", &tenant("alice"), generous(), 0.0)
            .unwrap();
        a.release(admitted);
        assert_eq!(a.in_flight("default", &tenant("alice")), 0);
    }

    #[test]
    fn a_tenant_over_its_own_quota_is_told_so() {
        // Attributed to the tenant, not to pool contention — the two call for different
        // operator responses.
        let a = admission(generous(), 100);
        let tight = Quota {
            rate_per_sec: 1.0,
            burst: 2.0,
        };
        assert!(a.try_admit("p", &tenant("alice"), tight, 0.0).is_ok());
        assert!(a.try_admit("p", &tenant("alice"), tight, 0.0).is_ok());
        assert_eq!(
            a.try_admit("p", &tenant("alice"), tight, 0.0).err(),
            Some(Rejection::TenantQuota)
        );
    }

    #[test]
    fn a_bucket_refills_over_time() {
        let a = admission(generous(), 100);
        let tight = Quota {
            rate_per_sec: 1.0,
            burst: 1.0,
        };
        assert!(a.try_admit("p", &tenant("alice"), tight, 0.0).is_ok());
        assert!(a.try_admit("p", &tenant("alice"), tight, 0.0).is_err());
        // One second later, one token is back.
        assert!(a.try_admit("p", &tenant("alice"), tight, 1.0).is_ok());
    }

    #[test]
    fn one_tenant_cannot_starve_another() {
        // THE M6 property. Alice floods; Bob must still get through.
        let a = admission(generous(), 2);

        // Bob takes one slot, so the pool is genuinely contended.
        let bob_first = a
            .try_admit("shared", &tenant("bob"), generous(), 0.0)
            .expect("bob's first request");

        // Alice floods. She is capped at her reservation, not at the pool's capacity.
        let mut alice_admitted = Vec::new();
        for i in 0..50 {
            match a.try_admit("shared", &tenant("alice"), generous(), f64::from(i) * 0.001) {
                Ok(x) => alice_admitted.push(x),
                Err(Rejection::PoolContention) => break,
                Err(e) => panic!("unexpected rejection {e:?}"),
            }
        }
        assert_eq!(
            alice_admitted.len(),
            2,
            "alice must be held to her reservation of 2 while bob is active"
        );

        // And Bob is still served, which is the whole point.
        assert!(
            a.try_admit("shared", &tenant("bob"), generous(), 0.1)
                .is_ok(),
            "bob was starved by alice's burst"
        );
        a.release(bob_first);
    }

    #[test]
    fn the_reservation_does_not_bind_an_uncontended_pool() {
        // With nobody else active there is nobody to starve, and enforcing fairness then
        // would waste pool capacity to no benefit.
        let a = admission(generous(), 2);
        let mut held = Vec::new();
        for i in 0..10 {
            held.push(
                a.try_admit("solo", &tenant("alice"), generous(), f64::from(i) * 0.001)
                    .expect("an idle pool should admit freely"),
            );
        }
        assert_eq!(a.in_flight("solo", &tenant("alice")), 10);
    }

    #[test]
    fn a_pool_rejection_does_not_charge_the_tenants_quota() {
        // Otherwise a tenant is penalised twice for one pool-wide problem: refused now, and
        // refused again on the retry because their bucket was drained by the refusal.
        let a = admission(generous(), 1);
        let measured = Quota {
            rate_per_sec: 0.0001,
            burst: 3.0,
        };

        let bob = a.try_admit("p", &tenant("bob"), measured, 0.0).unwrap();
        let alice = a.try_admit("p", &tenant("alice"), measured, 0.0).unwrap();
        // Alice is now at her reservation of 1 while bob is active.
        assert_eq!(
            a.try_admit("p", &tenant("alice"), measured, 0.0).err(),
            Some(Rejection::PoolContention)
        );

        // Bob finishes, so the pool is no longer contended. Alice must still have tokens.
        a.release(bob);
        assert!(
            a.try_admit("p", &tenant("alice"), measured, 0.0).is_ok(),
            "the refused attempt consumed one of alice's tokens and should not have"
        );
        a.release(alice);
    }

    #[test]
    fn pools_are_independent() {
        // Trust-domain segmentation is the primary isolation mechanism, so saturating one
        // pool must not affect another.
        let a = admission(
            Quota {
                rate_per_sec: 0.0001,
                burst: 1.0,
            },
            10,
        );
        assert!(
            a.try_admit("pool-a", &tenant("alice"), generous(), 0.0)
                .is_ok()
        );
        assert!(
            a.try_admit("pool-a", &tenant("alice"), generous(), 0.0)
                .is_err(),
            "pool-a's aggregate burst of 1 is spent"
        );
        assert!(
            a.try_admit("pool-b", &tenant("alice"), generous(), 0.0)
                .is_ok(),
            "pool-b has its own capacity"
        );
    }

    #[test]
    fn a_zero_concurrency_cap_degrades_to_serialised_rather_than_dead() {
        // A misconfiguration should slow the service, not stop it.
        let a = admission(generous(), 0);
        let bob = a.try_admit("p", &tenant("bob"), generous(), 0.0).unwrap();
        assert!(
            a.try_admit("p", &tenant("alice"), generous(), 0.0).is_ok(),
            "a cap of 0 must be floored at 1, not admit nothing"
        );
        a.release(bob);
    }

    #[test]
    fn a_slot_is_released_exactly_once_by_construction() {
        // Stronger than the saturating subtraction this used to test. `Admitted` releases on drop
        // and is neither `Clone` nor `Copy`, so a double release is not something to guard
        // against — it cannot be written. That matters because the explicit-release version of
        // this API shipped with the release never called at all.
        let a = admission(generous(), 4);
        {
            let _guard = a.try_admit("p", &tenant("alice"), generous(), 0.0).unwrap();
            assert_eq!(a.in_flight("p", &tenant("alice")), 1);
        }
        assert_eq!(
            a.in_flight("p", &tenant("alice")),
            0,
            "leaving scope must release the slot with no explicit call"
        );
    }

    #[test]
    fn a_forgotten_guard_still_releases() {
        // The bug that shipped: `let _guard = admit(...)` satisfied `#[must_use]` while never
        // releasing, so the in-flight count only grew and the service would have refused every
        // request permanently once it reached the ceiling. An attribute describing an obligation
        // does not create one; RAII does.
        let a = bounded(generous(), 100, 3);
        for _ in 0..50 {
            let _forgotten = a.try_admit("p", &tenant("alice"), generous(), 0.0);
        }
        assert_eq!(
            a.global_in_flight(),
            0,
            "fifty admissions with no explicit release must leave no slots held"
        );
        assert!(
            a.try_admit("p", &tenant("alice"), generous(), 0.0).is_ok(),
            "and the service must still admit work"
        );
    }

    #[test]
    fn rejection_reasons_are_distinguishable() {
        assert_ne!(
            Rejection::TenantQuota.as_str(),
            Rejection::PoolContention.as_str(),
            "one says raise the tenant's quota, the other says the pool needs capacity"
        );
    }

    #[test]
    fn the_default_burst_tolerates_a_normal_agent_turn() {
        // Several tool calls issued together is ordinary behaviour, not abuse. A burst of 1
        // would throttle it.
        let q = Quota::default();
        assert!(
            q.burst >= 10.0,
            "burst {} is too tight for parallel tool calls",
            q.burst
        );
        assert!(q.burst > q.rate_per_sec);
    }
    // --- the global ceiling ---------------------------------------------------

    #[test]
    fn the_global_ceiling_bounds_the_whole_process() {
        // The gate the per-tenant reservation cannot provide. With a reservation of 8 and N tenants
        // the global ceiling is 8N, which grows without limit as tenants are added — so it is not a
        // ceiling at all, and the process's own resources are unbounded.
        let a = bounded(generous(), 100, 5);
        let mut held = Vec::new();
        for i in 0..5 {
            held.push(
                a.try_admit("p", &tenant(&format!("t{i}")), generous(), 0.0)
                    .expect("within the ceiling"),
            );
        }
        assert_eq!(a.global_in_flight(), 5);
        assert_eq!(
            a.try_admit("p", &tenant("t99"), generous(), 0.0).err(),
            Some(Rejection::Saturated),
            "a sixth distinct tenant must be refused despite having its own untouched quota"
        );

        a.release(held.pop().unwrap());
        assert!(
            a.try_admit("p", &tenant("t99"), generous(), 0.0).is_ok(),
            "and admitted once a slot frees"
        );
    }

    #[test]
    fn saturation_is_reported_separately_from_quota_and_contention() {
        // Three distinct reasons because they call for three different responses: raise this
        // tenant's quota, add pool capacity, or add an instance. An operator sent to tune a quota
        // when the service is saturated will not fix anything.
        let labels: std::collections::HashSet<_> = [
            Rejection::TenantQuota,
            Rejection::PoolContention,
            Rejection::Saturated,
        ]
        .iter()
        .map(|r| r.as_str())
        .collect();
        assert_eq!(labels.len(), 3);
    }

    #[test]
    fn a_saturation_refusal_does_not_charge_the_tenants_quota() {
        // When the process is saturated the answer is the same for every tenant, so charging a
        // quota for a refusal nobody could have avoided penalises them for our capacity.
        let a = bounded(generous(), 100, 1);
        let tight = Quota {
            rate_per_sec: 0.0001,
            burst: 2.0,
        };
        let holder = a
            .try_admit("p", &tenant("holder"), generous(), 0.0)
            .unwrap();

        // Saturated: refused twice without consuming alice's tokens.
        for _ in 0..2 {
            assert_eq!(
                a.try_admit("p", &tenant("alice"), tight, 0.0).err(),
                Some(Rejection::Saturated)
            );
        }
        a.release(holder);
        // Both of alice's burst tokens must still be there. Taken one at a time, because the
        // ceiling of 1 means only one can be in flight — the earlier version of this test
        // conflated "tokens were not charged" with "two admissions succeed at once", which the
        // ceiling makes impossible by design.
        let first = a
            .try_admit("p", &tenant("alice"), tight, 0.0)
            .expect("token 1 of 2 survived the refusals");
        a.release(first);
        let second = a
            .try_admit("p", &tenant("alice"), tight, 0.0)
            .expect("token 2 of 2 survived them too");
        a.release(second);
        // And a third must now fail on her own quota rather than on saturation, proving the
        // refusals really did leave the bucket alone.
        assert_eq!(
            a.try_admit("p", &tenant("alice"), tight, 0.0).err(),
            Some(Rejection::TenantQuota)
        );
    }

    #[test]
    fn a_rejected_request_never_leaks_a_global_slot() {
        // A leaked global slot is permanent — there is no release to pair with it — so it would
        // ratchet the ceiling down until the process refused everything. This is why the global
        // counter is incremented last, after every rejection path has been passed.
        let a = bounded(generous(), 1, 100);
        let tight = Quota {
            rate_per_sec: 0.0001,
            burst: 1.0,
        };

        let bob = a.try_admit("p", &tenant("bob"), tight, 0.0).unwrap();
        // Alice: admitted once, then refused on quota, then refused on contention.
        let alice = a.try_admit("p", &tenant("alice"), tight, 0.0).unwrap();
        assert!(a.try_admit("p", &tenant("alice"), tight, 0.0).is_err());
        // Carol's outcome does not matter here; only that no refusal moves the global count.
        let _ = a.try_admit("p", &tenant("carol"), tight, 0.0);

        let before = a.global_in_flight();
        for _ in 0..20 {
            let _ = a.try_admit("p", &tenant("alice"), tight, 0.0);
        }
        assert_eq!(
            a.global_in_flight(),
            before,
            "refusals must not move the global count"
        );
        a.release(bob);
        a.release(alice);
    }

    #[test]
    fn the_global_count_returns_to_zero_when_guards_drop() {
        let a = bounded(generous(), 4, 10);
        {
            let _g1 = a.try_admit("p", &tenant("alice"), generous(), 0.0).unwrap();
            let _g2 = a.try_admit("p", &tenant("bob"), generous(), 0.0).unwrap();
            assert_eq!(a.global_in_flight(), 2);
        }
        assert_eq!(a.global_in_flight(), 0);
    }

    #[test]
    fn an_unbounded_admission_reports_no_saturation() {
        // `None` rather than 0.0: an unbounded service has no saturation to report, and rendering
        // it as 0% would look like abundant headroom.
        let unbounded = admission(generous(), 4);
        assert_eq!(unbounded.saturation(), None);

        let bounded_a = bounded(generous(), 4, 4);
        let held = bounded_a
            .try_admit("p", &tenant("a"), generous(), 0.0)
            .unwrap();
        assert_eq!(bounded_a.saturation(), Some(0.25));
        bounded_a.release(held);
    }

    #[test]
    fn a_zero_ceiling_serialises_rather_than_stopping_the_service() {
        let a = bounded(generous(), 4, 0);
        let held = a
            .try_admit("p", &tenant("a"), generous(), 0.0)
            .expect("a ceiling of 0 must be floored at 1");
        assert_eq!(
            a.try_admit("p", &tenant("b"), generous(), 0.0).err(),
            Some(Rejection::Saturated)
        );
        a.release(held);
    }
}
