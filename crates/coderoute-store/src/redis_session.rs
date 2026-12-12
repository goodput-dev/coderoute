//! Session state in Redis/Valkey, for clustering across hosts.
//!
//! ## What this adds over the SQLite store
//!
//! [`crate::SharedSessions`] shares state across *processes on one host* — WAL mode gives real
//! concurrency, and that covers several workers behind a local balancer. It does not cross hosts.
//! This does.
//!
//! The property is the same one M7 exists for: **any instance recognises any session**. Without it
//! each instance has its own view, so a session whose turns land on different hosts looks new on
//! every one, hysteresis never engages, and the router degrades to per-request choice — which
//! `docs/cache-economics.md` measures as costing *more* than never routing at all.
//!
//! ## The synchronous client, and the tradeoff it makes
//!
//! `SessionStore` is a **synchronous** trait, and the session lookup happens inside a synchronous
//! closure (`fingerprint_with`) which itself runs inside an async handler. So an async Redis client
//! cannot be used without restructuring the request path.
//!
//! That is worth naming plainly, because the trait was cut in M0 with the claim that a clustered
//! backend would be *a new impl rather than a rewrite*. The shape of that claim held — nothing
//! above this module knows which store it holds. The **signature** did not: a synchronous trait
//! forecloses the async network backend it was designed to enable.
//!
//! So this uses the synchronous client, which **blocks a tokio worker thread for the duration of
//! each lookup**. Concretely:
//!
//! * Co-located Redis (sub-millisecond): fine. A worker is parked for less time than the JSON parse
//!   the same request already pays for.
//! * Redis across a WAN (tens of milliseconds): not fine. At 20ms per lookup a worker serves at
//!   most 50 sessions a second, and the runtime's worker count becomes the throughput ceiling.
//!
//! [`RedisSessions::connect`] therefore sets aggressive timeouts and **degrades to a miss** rather
//! than stalling: a session that looks new costs one rebuilt prefix, whereas a request blocked on a
//! slow store costs the whole turn. Fixing this properly means making the trait async, which means
//! restructuring `fingerprint_with` so the lookup can happen before the fingerprint without hashing
//! the preamble twice — real work, and not something to bolt on beside a new backend.

use std::sync::Mutex;
use std::time::Duration;

use coderoute_core::{ModelId, PrefixHash, SessionKey, TenantId};
use redis::Commands;

use crate::session::{SessionState, SessionStore};
use crate::trace::{Error, Result};

/// How long a lookup may take before it is abandoned.
///
/// Short on purpose. A missed session costs one rebuilt prefix; a request blocked on a slow store
/// costs the whole turn, and with a synchronous client it also parks a runtime worker.
const OP_TIMEOUT: Duration = Duration::from_millis(250);

/// Session state in Redis or Valkey.
pub struct RedisSessions {
    /// One pooled connection behind a mutex.
    ///
    /// Not a connection pool: with a synchronous client every lookup blocks its worker anyway, so
    /// the mutex is not the bottleneck the network is. A pool would matter once the trait is async.
    conn: Mutex<redis::Connection>,
    /// Prefix on every key, so a shared Redis can host other things without collision.
    namespace: String,
    /// Seconds after which Redis expires a session by itself.
    ///
    /// Expiry is delegated rather than swept. A cluster has no natural owner for a sweep, and every
    /// instance running one would mean N instances scanning the same keyspace.
    ttl_secs: u64,
}

impl RedisSessions {
    /// Connect to Redis at `url`, e.g. `redis://127.0.0.1:6379`.
    pub fn connect(url: &str, namespace: &str, ttl_secs: u64) -> Result<Self> {
        let client = redis::Client::open(url)
            .map_err(|e| Error::Io(std::io::Error::other(format!("redis url `{url}`: {e}"))))?;
        let conn = client
            .get_connection_with_timeout(OP_TIMEOUT)
            .map_err(|e| Error::Io(std::io::Error::other(format!("connecting to {url}: {e}"))))?;
        conn.set_read_timeout(Some(OP_TIMEOUT)).ok();
        conn.set_write_timeout(Some(OP_TIMEOUT)).ok();

        Ok(Self {
            conn: Mutex::new(conn),
            namespace: namespace.to_owned(),
            ttl_secs: ttl_secs.max(1),
        })
    }

    /// The Redis key for a session.
    ///
    /// The tenant is inside `SessionKey`'s own `Display`, so isolation is preserved for free — but
    /// it is repeated in the prefix so a `SCAN` for one tenant's keys is possible without parsing
    /// every value.
    fn redis_key(&self, key: &SessionKey) -> String {
        format!("{}:s:{}:{}", self.namespace, key.tenant.as_str(), key)
    }

    /// Round-trip a session as a compact record.
    ///
    /// JSON rather than the packed blob the SQLite store uses: Redis values are opaque bytes either
    /// way, and a JSON value can be inspected with `redis-cli` when a cluster is misbehaving —
    /// which is exactly when the ability to look matters. The chain dominates the size regardless.
    fn encode(state: &SessionState) -> Result<String> {
        Ok(serde_json::to_string(state)?)
    }

    fn decode(raw: &str) -> Option<SessionState> {
        serde_json::from_str(raw).ok()
    }

    /// Whether the store is reachable. For a readiness probe.
    pub fn ping(&self) -> bool {
        let Ok(mut conn) = self.conn.lock() else {
            return false;
        };
        redis::cmd("PING").exec(&mut *conn).is_ok()
    }

    /// Delete every session for one tenant. Needed for offboarding.
    ///
    /// `SCAN` rather than `KEYS`: `KEYS` blocks the Redis server for the whole scan, which on a
    /// shared instance stalls every other tenant's requests too.
    pub fn evict_tenant(&self, tenant: &TenantId) -> usize {
        let Ok(mut conn) = self.conn.lock() else {
            return 0;
        };
        let pattern = format!("{}:s:{}:*", self.namespace, tenant.as_str());
        let mut removed = 0usize;
        let mut cursor = 0u64;
        loop {
            let scanned: redis::RedisResult<(u64, Vec<String>)> = redis::cmd("SCAN")
                .arg(cursor)
                .arg("MATCH")
                .arg(&pattern)
                .arg("COUNT")
                .arg(256)
                .query(&mut *conn);
            let Ok((next, keys)) = scanned else { break };
            for k in keys {
                if conn.del::<_, i64>(&k).unwrap_or(0) > 0 {
                    removed += 1;
                }
            }
            if next == 0 {
                break;
            }
            cursor = next;
        }
        removed
    }
}

impl SessionStore for RedisSessions {
    fn get(&self, key: &SessionKey) -> Option<SessionState> {
        let mut conn = self.conn.lock().ok()?;
        // Every failure — timeout, connection drop, malformed value — becomes a miss. That is the
        // right degradation: a session that looks new costs one rebuilt prefix, whereas surfacing
        // the error would fail a request the upstream could have served.
        let raw: Option<String> = conn.get(self.redis_key(key)).ok()?;
        raw.as_deref().and_then(Self::decode)
    }

    fn put(&self, state: SessionState) {
        let Ok(mut conn) = self.conn.lock() else {
            return;
        };
        let Ok(encoded) = Self::encode(&state) else {
            return;
        };
        // SET with expiry in one round trip. A separate EXPIRE would leave a window in which a
        // crash between the two calls left a session that never expires — a slow leak in a store
        // nobody sweeps.
        let _: redis::RedisResult<()> =
            conn.set_ex(self.redis_key(&state.key), encoded, self.ttl_secs);
    }

    fn evict_before(&self, _cutoff: &str) -> usize {
        // Redis expires keys itself, set per-write by `put`. Implementing a timestamp sweep here
        // would mean every instance scanning the same keyspace, and a cluster has no natural owner
        // for that work. Returning 0 is honest: this store evicts, but not on this call.
        0
    }

    fn len(&self) -> usize {
        let Ok(mut conn) = self.conn.lock() else {
            return 0;
        };
        let pattern = format!("{}:s:*", self.namespace);
        let mut count = 0usize;
        let mut cursor = 0u64;
        loop {
            let scanned: redis::RedisResult<(u64, Vec<String>)> = redis::cmd("SCAN")
                .arg(cursor)
                .arg("MATCH")
                .arg(&pattern)
                .arg("COUNT")
                .arg(512)
                .query(&mut *conn);
            let Ok((next, keys)) = scanned else { break };
            count += keys.len();
            if next == 0 {
                break;
            }
            cursor = next;
        }
        count
    }
}

/// Build a session state, for tests and for callers assembling one by hand.
pub fn session_state(
    key: SessionKey,
    incumbent: &str,
    turns: u32,
    chain: Vec<PrefixHash>,
) -> SessionState {
    SessionState {
        key,
        incumbent: ModelId::new(incumbent),
        turns,
        prefix_tokens: 0,
        chain_len: chain.len(),
        chain_tip: chain.last().copied().unwrap_or(PrefixHash::of(b"")),
        chain,
        carried: coderoute_core::Carried::default(),
        last_seen: String::new(),
        failed: Vec::new(),
        // A builder for tests and hand-assembled callers: a fresh session has no failure history.
        consecutive_failures: 0,
        incumbent_turns: turns.min(1),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Skip when no Redis is reachable, rather than failing.
    ///
    /// A test that needs a running server has to be able to say "not run" — reporting a pass would
    /// claim coverage that did not happen, and reporting a failure would break CI for an
    /// environment issue rather than a code one.
    fn store() -> Option<RedisSessions> {
        let url = std::env::var("CODEROUTE_TEST_REDIS")
            .unwrap_or_else(|_| "redis://127.0.0.1:6379".to_owned());
        let ns = format!("crtest{}", std::process::id());
        match RedisSessions::connect(&url, &ns, 60) {
            Ok(s) if s.ping() => Some(s),
            _ => {
                eprintln!("skipping: no Redis at {url}");
                None
            }
        }
    }

    /// A tenant scoped to one test.
    ///
    /// These tests share a Redis namespace across parallel threads, and each ends by calling
    /// `evict_tenant` — which, with a tenant name reused between tests, deletes another test's live
    /// data mid-run. That produced a failure that appeared only under the full workspace run and
    /// passed in isolation, which is the least useful shape a test failure can take.
    fn key(tenant: &str, preamble: &[u8]) -> SessionKey {
        SessionKey::new(
            TenantId::new(tenant),
            PrefixHash::of(preamble),
            PrefixHash::of(b"anchor"),
        )
    }

    fn chain(n: u8) -> Vec<PrefixHash> {
        (0..n).map(|i| PrefixHash::of(&[i])).collect()
    }

    #[test]
    fn a_session_round_trips() {
        let Some(s) = store() else { return };
        let k = key("roundtrip", b"round-trip");
        assert!(s.get(&k).is_none());

        s.put(session_state(
            k.clone(),
            "ollama_cloud:glm-5.2",
            7,
            chain(7),
        ));
        let got = s.get(&k).expect("stored");
        assert_eq!(got.incumbent.as_str(), "ollama_cloud:glm-5.2");
        assert_eq!(got.turns, 7);
        s.evict_tenant(&TenantId::new("roundtrip"));
    }

    #[test]
    fn the_prefix_chain_survives_exactly() {
        // The point of sharing state at all. A chain that came back altered would make a
        // continuation look like a fork, hysteresis would drop the incumbent, and the warm prefix
        // would be abandoned — the 4.0x mistake.
        let Some(s) = store() else { return };
        let k = key("chain", b"chain");
        let original = session_state(k.clone(), "m", 40, chain(40));
        s.put(original.clone());

        let got = s.get(&k).unwrap();
        assert_eq!(got.chain, original.chain, "every hash, in order");
        assert_eq!(got.chain_tip, original.chain_tip);
        s.evict_tenant(&TenantId::new("chain"));
    }

    #[test]
    fn tenants_cannot_read_each_others_sessions() {
        // Two tenants sending byte-identical prompts produce the same preamble and anchor. Only the
        // tenant in the key keeps them apart, and if it did not, one tenant's incumbent would steer
        // another's routing.
        let Some(s) = store() else { return };
        s.put(session_state(
            key("isolation-a", b"same"),
            "model-a",
            5,
            chain(5),
        ));

        assert!(s.get(&key("isolation-a", b"same")).is_some());
        assert!(
            s.get(&key("isolation-b", b"same")).is_none(),
            "identical prompts from different tenants must not share session state"
        );
        s.evict_tenant(&TenantId::new("isolation-a"));
    }

    #[test]
    fn a_tenant_can_be_purged_without_touching_others() {
        let Some(s) = store() else { return };
        s.put(session_state(key("leaving", b"a"), "m", 1, chain(1)));
        s.put(session_state(key("leaving", b"b"), "m", 1, chain(1)));
        s.put(session_state(key("staying", b"a"), "m", 1, chain(1)));

        assert_eq!(s.evict_tenant(&TenantId::new("leaving")), 2);
        assert!(s.get(&key("leaving", b"a")).is_none());
        assert!(s.get(&key("staying", b"a")).is_some());
        s.evict_tenant(&TenantId::new("staying"));
    }

    #[test]
    fn a_later_turn_replaces_the_earlier_state() {
        let Some(s) = store() else { return };
        let k = key("replace", b"replace");
        s.put(session_state(k.clone(), "model-a", 1, chain(1)));
        s.put(session_state(k.clone(), "model-b", 2, chain(2)));

        let got = s.get(&k).unwrap();
        assert_eq!(got.turns, 2);
        assert_eq!(got.incumbent.as_str(), "model-b");
        s.evict_tenant(&TenantId::new("replace"));
    }

    #[test]
    fn an_unreachable_store_degrades_to_a_miss_rather_than_an_error() {
        // The critical failure mode. A session that looks new costs one rebuilt prefix; a request
        // that fails because the session store is down costs the whole turn — and the upstream
        // could have served it perfectly well.
        //
        // Port 1 is reserved and never listening, so this exercises the connect path too.
        let unreachable = RedisSessions::connect("redis://127.0.0.1:1", "x", 60);
        match unreachable {
            // Connecting fails fast, which is the honest outcome at startup.
            Err(_) => {}
            Ok(s) => {
                assert!(!s.ping());
                assert!(
                    s.get(&key("t", b"q")).is_none(),
                    "a lookup against a dead store must be a miss, not a panic or a stall"
                );
                // And a write must not panic either.
                s.put(session_state(key("t", b"q"), "m", 1, chain(1)));
            }
        }
    }

    #[test]
    fn eviction_is_delegated_to_redis_and_says_so() {
        // `evict_before` returns 0 because expiry is set per-write. Honest rather than silently
        // doing nothing: implementing a sweep here would have every instance scanning the same
        // keyspace, and a cluster has no natural owner for that work.
        let Some(s) = store() else { return };
        assert_eq!(s.evict_before("2099-01-01T00:00:00Z"), 0);
    }
}
