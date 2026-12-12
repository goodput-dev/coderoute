//! Session state — what the router needs to remember between turns.
//!
//! Switch hysteresis needs an *incumbent*: the model this session's cached prefix is
//! already warm on. Without it there is nothing to compare a challenger against, and
//! the router degrades to per-request choice — which `docs/cache-economics.md` shows
//! can cost more than never routing at all.
//!
//! Behind a trait from the start. In `single_node` mode this is in-process and session
//! affinity is free; in `clustered` mode it moves to a shared backend so prefix-chain
//! identity survives across instances without the load balancer having to inspect
//! request bodies (M7). Adding that backend is then a new impl rather than a rewrite of
//! every call site.

use std::sync::Arc;

use coderoute_core::{Carried, ModelId, PrefixHash, SessionKey};
use dashmap::DashMap;
use serde::{Deserialize, Serialize};

/// What is remembered about one session.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SessionState {
    pub key: SessionKey,
    /// The model this session's cached prefix is warm on.
    pub incumbent: ModelId,
    /// Turns served. Feeds the expected-remaining-turns estimate that decides whether
    /// a switch can repay itself.
    pub turns: u32,
    /// Cacheable prefix size, in tokens. The quantity hysteresis prices.
    pub prefix_tokens: u32,
    /// Chain length at the last turn, so a continuation can be recognised.
    pub chain_len: usize,
    /// Last chain hash seen. A new request whose chain extends this one is the same
    /// session; one that diverges is not.
    pub chain_tip: PrefixHash,
    /// The full cumulative chain, so the next turn hashes only what was appended.
    ///
    /// This is what makes preflight incremental rather than merely fast: without it every
    /// turn re-canonicalises the whole conversation, and a session costs O(turns^2) — the
    /// cost landing hardest on the longest sessions, which are the ones worth routing well.
    /// Eight bytes per turn, so a 1,000-turn session holds 8KB.
    #[serde(default)]
    pub chain: Vec<PrefixHash>,
    /// Tier-0 totals as of `chain_len` messages, carried forward exactly rather than
    /// recomputed.
    #[serde(default)]
    pub carried: Carried,
    /// RFC 3339 timestamp of the last turn.
    pub last_seen: String,
    /// Models that have failed on this session, excluded from re-selection.
    #[serde(default)]
    pub failed: Vec<String>,
    /// Consecutive turns on which the incumbent's tool calls came back as errors.
    ///
    /// ## Why this belongs on the session and not only in the global posterior
    ///
    /// The posterior says *"this model succeeds 55% of the time at `rust/debug` across every tenant"*.
    /// That is an average over contexts. This says *"this model has failed the last three tool calls in
    /// **this** session, on **this** codebase"* — direct evidence about the context actually being served,
    /// and the kind only the router can see.
    ///
    /// It is the stronger signal for a mid-session switch, and it is the one a global rate cannot reach:
    /// a model with an excellent average can still be failing here, and waiting for the average to move
    /// means waiting for other tenants' sessions to fail too.
    ///
    /// Reset to zero on a clean turn, so this measures a *run* of failures rather than a lifetime count.
    /// One bad tool call is noise; three in a row on the same session is a pattern.
    #[serde(default)]
    pub consecutive_failures: u32,
    /// Turns the current incumbent has served, reset when the incumbent changes.
    ///
    /// Distinct from `turns`, which counts the session. Needed so `consecutive_failures` can be read
    /// against how long the incumbent has actually been given — two failures in two turns is a stronger
    /// signal than two in twenty.
    #[serde(default)]
    pub incumbent_turns: u32,
}

impl SessionState {
    /// Expected turns remaining.
    ///
    /// A deliberately crude heuristic, and the honest framing is that it is a *prior*:
    /// agent sessions are long-tailed, so a session that has already run many turns is
    /// likely to run more. Being wrong here makes hysteresis slightly too eager or too
    /// reluctant; being absent makes it impossible.
    pub fn expected_remaining_turns(&self, floor: f64) -> f64 {
        // Observed turns as a lower bound on what remains, never below the configured
        // floor. A first turn should not be treated as the last.
        (f64::from(self.turns)).max(floor)
    }

    /// Whether the incumbent is failing badly enough here that its global rate should not be trusted.
    ///
    /// Deliberately a run rather than a ratio: a model that fails, recovers and fails again is coping,
    /// while one that fails three times without recovering is not going to. `CONSECUTIVE_FAILURE_LIMIT`
    /// is where a run stops looking like noise.
    ///
    /// This is the one condition that overrides the cache economics entirely. Preserving a warm prefix on
    /// a model that cannot do the work is optimising the wrong quantity — the prefix is only worth
    /// anything if the turn using it succeeds.
    pub fn incumbent_is_failing(&self) -> bool {
        self.consecutive_failures >= CONSECUTIVE_FAILURE_LIMIT
    }
}

/// Consecutive failed turns before the incumbent's local record overrides its global rate.
///
/// Three. One failure is noise — a tool call can fail for reasons that are nothing to do with the model,
/// from a stale file to a race with the user's own editor. Two could be one cause seen twice. Three
/// without a recovery is a model that is not going to recover on this session, and by then the session has
/// paid for three failed turns, which is already more than a switch costs.
pub const CONSECUTIVE_FAILURE_LIMIT: u32 = 3;

/// Read-write session state.
pub trait SessionStore: Send + Sync {
    fn get(&self, key: &SessionKey) -> Option<SessionState>;
    fn put(&self, state: SessionState);
    /// Drop sessions untouched since `cutoff` (RFC 3339). Returns how many went.
    fn evict_before(&self, cutoff: &str) -> usize;
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// In-process store for single-node mode.
///
/// A `DashMap` rather than a `Mutex<HashMap>`: session lookup is on the hot path of
/// every request, and a single lock would serialise all of them.
#[derive(Default)]
pub struct InProcessSessions {
    map: DashMap<String, SessionState>,
}

impl InProcessSessions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn shared() -> Arc<Self> {
        Arc::new(Self::new())
    }

    /// The tenant is part of the string key, not just of the value, so a lookup cannot
    /// cross a tenant boundary even by mistake.
    fn key_of(key: &SessionKey) -> String {
        key.to_string()
    }
}

impl SessionStore for InProcessSessions {
    fn get(&self, key: &SessionKey) -> Option<SessionState> {
        self.map.get(&Self::key_of(key)).map(|e| e.clone())
    }

    fn put(&self, state: SessionState) {
        self.map.insert(Self::key_of(&state.key), state);
    }

    fn evict_before(&self, cutoff: &str) -> usize {
        let before = self.map.len();
        self.map.retain(|_, v| v.last_seen.as_str() >= cutoff);
        before - self.map.len()
    }

    fn len(&self) -> usize {
        self.map.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use coderoute_core::TenantId;

    fn key(tenant: &str, preamble: &[u8], anchor: &[u8]) -> SessionKey {
        SessionKey::new(
            TenantId::new(tenant),
            PrefixHash::of(preamble),
            PrefixHash::of(anchor),
        )
    }

    fn state(key: SessionKey, incumbent: &str, turns: u32) -> SessionState {
        SessionState {
            key,
            incumbent: ModelId::new(incumbent),
            turns,
            prefix_tokens: 37_805,
            chain_len: turns as usize,
            chain_tip: PrefixHash::of(b"tip"),
            chain: Vec::new(),
            carried: Carried::default(),
            // A healthy session: nothing has failed here.
            consecutive_failures: 0,
            incumbent_turns: turns.max(1),
            last_seen: "2026-08-04T00:00:00Z".into(),
            failed: Vec::new(),
        }
    }

    #[test]
    fn a_session_round_trips() {
        let store = InProcessSessions::new();
        let k = key("t1", b"p", b"a");
        assert!(store.get(&k).is_none());

        store.put(state(k.clone(), "ollama_cloud:glm-5.2", 3));
        let got = store.get(&k).unwrap();
        assert_eq!(got.incumbent.as_str(), "ollama_cloud:glm-5.2");
        assert_eq!(got.turns, 3);
        assert_eq!(got.prefix_tokens, 37_805);
    }

    #[test]
    fn tenants_cannot_read_each_others_sessions() {
        // Two tenants sending byte-identical prompts produce the same preamble and
        // anchor. Only the tenant in the key keeps them apart — and if it did not, one
        // tenant's incumbent would steer another's routing.
        let store = InProcessSessions::new();
        store.put(state(key("t1", b"same", b"same"), "model-a", 5));

        assert!(store.get(&key("t1", b"same", b"same")).is_some());
        assert!(
            store.get(&key("t2", b"same", b"same")).is_none(),
            "identical prompts from different tenants must not share session state"
        );
    }

    #[test]
    fn a_later_turn_replaces_the_earlier_state() {
        let store = InProcessSessions::new();
        let k = key("t1", b"p", b"a");
        store.put(state(k.clone(), "model-a", 1));
        store.put(state(k.clone(), "model-b", 2));

        assert_eq!(store.len(), 1, "the same session must not accumulate rows");
        assert_eq!(store.get(&k).unwrap().turns, 2);
        assert_eq!(store.get(&k).unwrap().incumbent.as_str(), "model-b");
    }

    #[test]
    fn eviction_drops_only_stale_sessions() {
        let store = InProcessSessions::new();
        let mut old = state(key("t1", b"old", b"old"), "m", 1);
        old.last_seen = "2026-08-01T00:00:00Z".into();
        let mut fresh = state(key("t1", b"new", b"new"), "m", 1);
        fresh.last_seen = "2026-08-04T00:00:00Z".into();

        store.put(old);
        store.put(fresh);
        assert_eq!(store.evict_before("2026-08-03T00:00:00Z"), 1);
        assert_eq!(store.len(), 1);
        assert!(store.get(&key("t1", b"new", b"new")).is_some());
    }

    #[test]
    fn expected_remaining_turns_never_treats_turn_one_as_the_last() {
        // If it did, no switch could ever repay itself and hysteresis would pin the
        // first model chosen forever.
        let s = state(key("t", b"p", b"a"), "m", 1);
        assert_eq!(s.expected_remaining_turns(8.0), 8.0);

        let long = state(key("t", b"p", b"a"), "m", 20);
        assert_eq!(
            long.expected_remaining_turns(8.0),
            20.0,
            "a session that has run 20 turns is likely to run more — agent sessions \
             are long-tailed"
        );
    }
}
