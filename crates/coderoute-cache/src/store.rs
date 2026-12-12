//! The response store: TinyLFU admission, TTL expiry, and shadow-mode scoring.
//!
//! ## Why admission control rather than plain LRU
//!
//! Agent traffic is a stream of mostly-unique requests. Under LRU each of those evicts
//! something useful on its way past, so a long tail of one-off prompts can flush a cache
//! of genuinely repeated ones — the cache gets *worse* the more traffic it sees. TinyLFU
//! answers "is this newcomer more valuable than the victim it would displace?" using a
//! frequency estimate, and refuses the newcomer when the answer is no.
//!
//! ## Why shadow mode exists
//!
//! An unsafe hit returns a **wrong answer**, which costs more than any hit rate saves. So
//! serving is off by default and the risk is quantified first: in shadow mode the request
//! goes upstream as normal, and the fresh response is compared against what the cache
//! *would* have served. That comparison is the unsafe-hit rate — obtained at zero risk,
//! before `cache.serve` is ever enabled. It is the M5 property, not a debugging aid.

use std::sync::Mutex;
use std::time::{Duration, Instant};

use dashmap::DashMap;

use crate::key::CacheKey;

/// A stored response.
#[derive(Clone, Debug)]
pub struct Entry {
    /// The rendered response body, exactly as it was returned to the client.
    pub body: Vec<u8>,
    stored_at: Instant,
}

impl Entry {
    pub fn new(body: Vec<u8>) -> Self {
        Self {
            body,
            stored_at: Instant::now(),
        }
    }

    fn expired(&self, ttl: Duration) -> bool {
        self.stored_at.elapsed() >= ttl
    }
}

/// What a lookup found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Lookup {
    /// Nothing stored under this key.
    Miss,
    /// Stored but past its TTL. Distinguished from `Miss` because the two say different
    /// things about whether the cache is sized right: expiries mean the TTL is short
    /// relative to the reuse interval, misses mean the traffic is not repeating.
    Expired,
    /// A live entry.
    Hit(Vec<u8>),
}

impl Lookup {
    pub fn is_hit(&self) -> bool {
        matches!(self, Self::Hit(_))
    }
}

/// Outcome of a shadow-mode evaluation.
///
/// The unsafe-hit rate is `unsafe_hits / hits`, and both numbers come from here.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShadowStats {
    /// Requests evaluated against the cache while still being served fresh.
    pub evaluated: u64,
    /// Of those, how many the cache would have answered.
    pub would_have_hit: u64,
    /// Of those hits, how many would have returned something **different** from the fresh
    /// response — i.e. a wrong answer, had serving been enabled.
    pub would_have_been_wrong: u64,
}

impl ShadowStats {
    /// Fraction of would-be hits that would have been wrong, or `None` with no hits.
    ///
    /// `None` rather than `0.0`: "no hits yet" and "every hit was correct" are opposite
    /// facts, and a gate that reads them the same would green-light serving on no evidence.
    pub fn unsafe_hit_rate(&self) -> Option<f64> {
        (self.would_have_hit > 0)
            .then(|| self.would_have_been_wrong as f64 / self.would_have_hit as f64)
    }

    /// Fraction of evaluated requests the cache could have answered.
    pub fn hit_rate(&self) -> Option<f64> {
        (self.evaluated > 0).then(|| self.would_have_hit as f64 / self.evaluated as f64)
    }
}

/// A small count-min sketch over key hashes.
///
/// Four rows, halved on a periodic reset so the estimate tracks recent frequency rather
/// than all-time totals — without ageing, an entry popular last week outranks one popular
/// now and the cache stops adapting.
struct Sketch {
    rows: [Vec<u8>; 4],
    width: usize,
    observations: u64,
    reset_after: u64,
}

impl Sketch {
    fn new(capacity: usize) -> Self {
        // Wider than the capacity to keep collisions rare; a collision inflates a rival's
        // estimated frequency and can wrongly deny admission.
        let width = (capacity * 4).next_power_of_two().max(1024);
        Self {
            rows: std::array::from_fn(|_| vec![0u8; width]),
            width,
            observations: 0,
            // Sampling window from the TinyLFU paper's shape: reset at ~10x capacity so
            // the sketch has seen enough to rank, but not so much that it ossifies.
            reset_after: (capacity as u64).saturating_mul(10).max(10_000),
        }
    }

    fn indices(&self, h: u64) -> [usize; 4] {
        // Four independent-enough positions from one 64-bit hash, mixed per row so the
        // rows do not collide together.
        std::array::from_fn(|i| {
            let mixed = h
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .rotate_left((i as u32 + 1) * 13)
                ^ (i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            (mixed as usize) & (self.width - 1)
        })
    }

    fn observe(&mut self, h: u64) {
        let indices = self.indices(h);
        for (row, idx) in self.rows.iter_mut().zip(indices) {
            // Saturating: a counter that wraps would rank a very hot key as cold.
            row[idx] = row[idx].saturating_add(1);
        }
        self.observations += 1;
        if self.observations >= self.reset_after {
            self.age();
        }
    }

    fn estimate(&self, h: u64) -> u8 {
        // The minimum across rows: count-min over-counts on collision and never
        // under-counts, so the smallest row is the tightest bound.
        self.indices(h)
            .iter()
            .zip(self.rows.iter())
            .map(|(idx, row)| row[*idx])
            .min()
            .unwrap_or(0)
    }

    fn age(&mut self) {
        for row in &mut self.rows {
            for c in row.iter_mut() {
                *c /= 2;
            }
        }
        self.observations = 0;
    }
}

fn hash_key(key: &CacheKey) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    key.hash(&mut h);
    h.finish()
}

/// Bounded response cache with TinyLFU admission.
pub struct ResponseCache {
    entries: DashMap<CacheKey, Entry>,
    /// Insertion order, for choosing an eviction victim.
    order: Mutex<std::collections::VecDeque<CacheKey>>,
    sketch: Mutex<Sketch>,
    shadow: Mutex<ShadowStats>,
    capacity: usize,
    ttl: Duration,
    max_entry_bytes: usize,
}

impl ResponseCache {
    pub fn new(capacity: usize, ttl: Duration, max_entry_bytes: usize) -> Self {
        Self {
            entries: DashMap::new(),
            order: Mutex::new(std::collections::VecDeque::new()),
            sketch: Mutex::new(Sketch::new(capacity)),
            shadow: Mutex::new(ShadowStats::default()),
            capacity: capacity.max(1),
            ttl,
            max_entry_bytes,
        }
    }

    pub fn max_entry_bytes(&self) -> usize {
        self.max_entry_bytes
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Look a key up, recording its access frequency.
    ///
    /// The frequency is recorded on *every* lookup including misses, because a request that
    /// keeps missing is exactly the one that should win admission next time it is stored.
    pub fn get(&self, key: &CacheKey) -> Lookup {
        self.sketch
            .lock()
            .expect("sketch mutex poisoned")
            .observe(hash_key(key));

        match self.entries.get(key) {
            None => Lookup::Miss,
            Some(e) if e.expired(self.ttl) => {
                // Dropped on read rather than by a sweeper: an expired entry is already
                // occupying capacity that a live one could use.
                drop(e);
                self.entries.remove(key);
                Lookup::Expired
            }
            Some(e) => Lookup::Hit(e.body.clone()),
        }
    }

    /// Offer an entry for storage. Returns whether it was admitted.
    ///
    /// At capacity, the newcomer is admitted only if the sketch rates it at least as
    /// frequent as the victim it would displace. Under a stream of unique requests — which
    /// is what agent traffic looks like — this is what stops the cache flushing itself.
    pub fn put(&self, key: CacheKey, body: Vec<u8>) -> bool {
        if body.len() > self.max_entry_bytes {
            return false;
        }
        if self.entries.contains_key(&key) {
            // Refresh in place; no admission decision and no reordering, since it already
            // earned its slot.
            self.entries.insert(key, Entry::new(body));
            return true;
        }

        let mut order = self.order.lock().expect("order mutex poisoned");
        if self.entries.len() >= self.capacity {
            // Find a victim, skipping keys already gone (expired on read).
            let victim = loop {
                match order.pop_front() {
                    None => break None,
                    Some(candidate) if self.entries.contains_key(&candidate) => {
                        break Some(candidate);
                    }
                    Some(_) => continue,
                }
            };
            let Some(victim) = victim else {
                // Nothing to evict: capacity is full of entries not in `order`, which
                // should not happen, but refusing is safer than growing unboundedly.
                return false;
            };

            let sketch = self.sketch.lock().expect("sketch mutex poisoned");
            let newcomer_freq = sketch.estimate(hash_key(&key));
            let victim_freq = sketch.estimate(hash_key(&victim));
            drop(sketch);

            if newcomer_freq < victim_freq {
                // Denied. Put the victim back at the front so it is reconsidered next time
                // rather than being pushed to the end of the queue for winning.
                order.push_front(victim);
                return false;
            }
            self.entries.remove(&victim);
        }

        order.push_back(key.clone());
        drop(order);
        self.entries.insert(key, Entry::new(body));
        true
    }

    /// Evaluate a key against the cache without serving from it, comparing what would have
    /// been served against the response actually produced.
    ///
    /// This is the whole point of shadow mode: it yields the unsafe-hit rate before serving
    /// is ever switched on. Returns whether the cache would have hit.
    pub fn evaluate_shadow(&self, key: &CacheKey, fresh_body: &[u8]) -> bool {
        let looked_up = self.get(key);
        let mut stats = self.shadow.lock().expect("shadow mutex poisoned");
        stats.evaluated += 1;

        match looked_up {
            Lookup::Hit(cached) => {
                stats.would_have_hit += 1;
                // Compared on meaning, not bytes. A byte comparison reports 100% unsafe by
                // construction, because `id` and `created` differ on every response — see
                // `crate::compare`.
                if !crate::compare::equivalent(&cached, fresh_body) {
                    stats.would_have_been_wrong += 1;
                }
                true
            }
            Lookup::Miss | Lookup::Expired => false,
        }
    }

    pub fn shadow_stats(&self) -> ShadowStats {
        *self.shadow.lock().expect("shadow mutex poisoned")
    }

    /// Drop every entry for one tenant.
    ///
    /// Needed for tenant offboarding: with pooled upstream credentials the cache is the
    /// only place a tenant's response bodies persist, so "delete my data" has to reach it.
    pub fn evict_tenant(&self, tenant: &coderoute_core::TenantId) -> usize {
        let before = self.entries.len();
        self.entries.retain(|k, _| k.tenant() != tenant);
        before - self.entries.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use coderoute_core::{Dialect, ModelId, PrefixHash, TenantId};

    fn key(tenant: &str, req: &[u8]) -> CacheKey {
        CacheKey::new(
            TenantId::new(tenant),
            ModelId::new("m"),
            Dialect::OpenAiChat,
            PrefixHash::of(req),
        )
    }

    fn cache(capacity: usize) -> ResponseCache {
        ResponseCache::new(capacity, Duration::from_secs(3600), 1 << 20)
    }

    #[test]
    fn a_stored_response_round_trips() {
        let c = cache(10);
        let k = key("t", b"q");
        assert_eq!(c.get(&k), Lookup::Miss);
        assert!(c.put(k.clone(), b"answer".to_vec()));
        assert_eq!(c.get(&k), Lookup::Hit(b"answer".to_vec()));
    }

    #[test]
    fn expiry_is_distinguishable_from_a_miss() {
        // The two say different things about sizing: expiries mean the TTL is short
        // relative to the reuse interval; misses mean the traffic is not repeating.
        let c = ResponseCache::new(10, Duration::from_millis(0), 1 << 20);
        let k = key("t", b"q");
        c.put(k.clone(), b"answer".to_vec());
        assert_eq!(c.get(&k), Lookup::Expired);
        // And it is reclaimed, not left occupying capacity.
        assert_eq!(c.len(), 0);
    }

    #[test]
    fn tenants_never_read_each_others_entries() {
        // The isolation proof. Two tenants issue byte-identical requests; neither may see
        // the other's answer. A cross-tenant hit is a data breach, not a wrong answer.
        let c = cache(100);
        c.put(key("tenant-a", b"what is my api key"), b"secret-a".to_vec());
        c.put(key("tenant-b", b"what is my api key"), b"secret-b".to_vec());

        assert_eq!(
            c.get(&key("tenant-a", b"what is my api key")),
            Lookup::Hit(b"secret-a".to_vec())
        );
        assert_eq!(
            c.get(&key("tenant-b", b"what is my api key")),
            Lookup::Hit(b"secret-b".to_vec())
        );
        assert_eq!(
            c.get(&key("tenant-c", b"what is my api key")),
            Lookup::Miss,
            "a third tenant sending the same request must get nothing"
        );
    }

    #[test]
    fn a_fuzz_over_two_tenants_produces_zero_cross_hits() {
        // The proof test the plan calls for, as a sweep rather than a single case: many
        // identical request bodies under two tenants, asserting every hit returns that
        // tenant's own body and never the other's.
        let c = cache(4_096);
        for i in 0..500u32 {
            let body = format!("request number {i}").into_bytes();
            c.put(
                key("alice", &body),
                format!("alice answer {i}").into_bytes(),
            );
            c.put(key("bob", &body), format!("bob answer {i}").into_bytes());
        }

        for i in 0..500u32 {
            let body = format!("request number {i}").into_bytes();
            for (tenant, expected) in [("alice", "alice answer"), ("bob", "bob answer")] {
                if let Lookup::Hit(got) = c.get(&key(tenant, &body)) {
                    let got = String::from_utf8(got).unwrap();
                    assert_eq!(
                        got,
                        format!("{expected} {i}"),
                        "tenant {tenant} received another tenant's body"
                    );
                }
            }
        }
    }

    #[test]
    fn evicting_a_tenant_leaves_the_others_intact() {
        // Offboarding. With pooled upstream credentials the cache is the only place a
        // tenant's response bodies persist, so deletion has to reach it.
        let c = cache(100);
        c.put(key("gone", b"q1"), b"a".to_vec());
        c.put(key("gone", b"q2"), b"b".to_vec());
        c.put(key("stays", b"q1"), b"c".to_vec());

        assert_eq!(c.evict_tenant(&TenantId::new("gone")), 2);
        assert_eq!(c.get(&key("gone", b"q1")), Lookup::Miss);
        assert_eq!(c.get(&key("stays", b"q1")), Lookup::Hit(b"c".to_vec()));
    }

    #[test]
    fn a_stream_of_unique_requests_cannot_flush_a_hot_entry() {
        // The reason for admission control. Agent traffic is mostly-unique prompts; under
        // plain LRU each one evicts something useful on its way past, so the cache gets
        // worse the more traffic it sees.
        let c = cache(8);
        let hot = key("t", b"the popular request");
        c.put(hot.clone(), b"hot answer".to_vec());
        // Make it genuinely popular in the sketch's eyes.
        for _ in 0..50 {
            c.get(&hot);
        }

        // Now flood with one-offs, each seen exactly once.
        let mut admitted = 0;
        for i in 0..500u32 {
            if c.put(
                key("t", format!("one off {i}").as_bytes()),
                b"cold".to_vec(),
            ) {
                admitted += 1;
            }
        }

        assert_eq!(
            c.get(&hot),
            Lookup::Hit(b"hot answer".to_vec()),
            "a frequently-requested entry survived {admitted} one-off insertions"
        );
        assert!(
            admitted < 500,
            "admission control must actually refuse some newcomers, admitted {admitted}"
        );
    }

    #[test]
    fn capacity_is_a_hard_bound() {
        let c = cache(16);
        for i in 0..1_000u32 {
            c.put(key("t", format!("q{i}").as_bytes()), b"v".to_vec());
        }
        assert!(
            c.len() <= 16,
            "cache grew past its capacity to {} entries",
            c.len()
        );
    }

    #[test]
    fn oversized_bodies_are_refused() {
        let c = ResponseCache::new(10, Duration::from_secs(60), 100);
        assert!(!c.put(key("t", b"q"), vec![0u8; 101]));
        assert!(c.put(key("t", b"q"), vec![0u8; 100]));
    }

    #[test]
    fn shadow_mode_scores_a_matching_response_as_safe() {
        let c = cache(10);
        let k = key("t", b"q");
        c.put(k.clone(), b"the answer".to_vec());

        assert!(c.evaluate_shadow(&k, b"the answer"));
        let s = c.shadow_stats();
        assert_eq!(
            (s.evaluated, s.would_have_hit, s.would_have_been_wrong),
            (1, 1, 0)
        );
        assert_eq!(s.unsafe_hit_rate(), Some(0.0));
    }

    #[test]
    fn shadow_mode_catches_an_unsafe_hit() {
        // The measurement the whole feature is gated on. A cached body that differs from
        // the fresh one is exactly what serving would have got wrong, silently.
        let c = cache(10);
        let k = key("t", b"what time is it");
        c.put(k.clone(), b"it is 09:00".to_vec());

        assert!(c.evaluate_shadow(&k, b"it is 17:00"));
        let s = c.shadow_stats();
        assert_eq!(s.would_have_been_wrong, 1);
        assert_eq!(s.unsafe_hit_rate(), Some(1.0));
    }

    #[test]
    fn shadow_mode_distinguishes_no_hits_from_no_errors() {
        // `None` rather than 0.0. "No hits yet" and "every hit was correct" are opposite
        // facts, and a gate that read them the same would enable serving on no evidence.
        let c = cache(10);
        c.evaluate_shadow(&key("t", b"never stored"), b"fresh");

        let s = c.shadow_stats();
        assert_eq!(s.evaluated, 1);
        assert_eq!(s.would_have_hit, 0);
        assert_eq!(
            s.unsafe_hit_rate(),
            None,
            "an unsafe-hit rate with no hits behind it must not read as safe"
        );
        assert_eq!(s.hit_rate(), Some(0.0));
    }

    #[test]
    fn shadow_evaluation_never_serves() {
        // Shadow mode must be observation only. If it mutated what the client received,
        // "measure at zero risk" would be false.
        let c = cache(10);
        let k = key("t", b"q");
        c.put(k.clone(), b"cached".to_vec());
        let hit = c.evaluate_shadow(&k, b"fresh");
        assert!(hit, "it reports that it would have hit");
        assert_eq!(
            c.get(&k),
            Lookup::Hit(b"cached".to_vec()),
            "and leaves the stored entry untouched"
        );
    }

    #[test]
    fn the_sketch_ages_so_yesterdays_hot_key_does_not_rule_forever() {
        // Without ageing, an entry popular long ago outranks one popular now and the cache
        // stops adapting to what traffic is actually doing.
        let mut s = Sketch::new(4);
        let h = 12_345u64;
        for _ in 0..200 {
            s.observe(h);
        }
        let before = s.estimate(h);
        s.age();
        assert!(
            s.estimate(h) < before,
            "ageing must decay estimates: {before} -> {}",
            s.estimate(h)
        );
    }
}
