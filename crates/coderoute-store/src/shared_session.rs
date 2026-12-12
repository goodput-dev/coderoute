//! Session state shared across instances.
//!
//! ## What clustering actually has to preserve
//!
//! Switch hysteresis needs an *incumbent* — the model this session's prefix is already warm on.
//! In-process state gives every instance its own view, so a session whose turns land on
//! different instances looks new on each one, hysteresis never engages, and the router degrades
//! to per-request choice. `docs/cache-economics.md` measures that as costing **more** than never
//! routing at all: 4.0x on the turn a prefix is abandoned.
//!
//! So the clustered property is not "state is durable", it is *any instance recognises any
//! session*. That is what makes this worth testing with real processes rather than threads.
//!
//! ## Why SQLite rather than a network store
//!
//! WAL mode gives genuine multi-process concurrency on one host with no new dependency, and it
//! is the deployment shape that exists today — several workers behind a local balancer. It does
//! not span hosts, and that limit is real: a multi-host cluster needs a network backend.
//!
//! The point of the [`SessionStore`] trait is that this is a *choice*, not a rewrite. Nothing
//! above this module knows which impl it holds, so Valkey or Postgres is a new file rather than
//! an edit to every call site — which is exactly why the trait was cut in M0 before there was
//! anything to put behind it.
//!
//! ## The cost this makes visible
//!
//! Session state now carries the full prefix chain — a 32-byte hash per turn, so a 1,000-turn
//! session is 32KB. In process that was free. Shared, it is written and read on every turn, and
//! a long session's row keeps growing. Hence [`SharedSessions::prune`], and hence the chain
//! being stored as a packed blob rather than as JSON hex, which would double it.

use coderoute_core::{ModelId, PrefixHash, SessionKey};
use rusqlite::{Connection, OptionalExtension, params};

use crate::session::{SessionState, SessionStore};
use crate::trace::Result;

/// Session state in a SQLite database, shared by every process that opens it.
pub struct SharedSessions {
    conn: std::sync::Mutex<Connection>,
}

impl SharedSessions {
    pub fn open(path: &std::path::Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        Self::init(Connection::open(path)?)
    }

    pub fn in_memory() -> Result<Self> {
        Self::init(Connection::open_in_memory()?)
    }

    fn init(conn: Connection) -> Result<Self> {
        // WAL is what makes this multi-process: readers do not block the writer and the writer
        // does not block readers. Without it, concurrent instances serialise on every turn.
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        // A concurrent writer holds the lock briefly. Retrying inside SQLite for a few seconds
        // is better than surfacing SQLITE_BUSY as a failed request — the alternative is a
        // request that fails because another instance was mid-write.
        conn.busy_timeout(std::time::Duration::from_secs(5))?;

        conn.execute_batch(
            r#"
            CREATE TABLE IF NOT EXISTS sessions (
                session_key     TEXT PRIMARY KEY,
                tenant          TEXT NOT NULL,
                incumbent       TEXT NOT NULL,
                turns           INTEGER NOT NULL,
                prefix_tokens   INTEGER NOT NULL,
                chain_len       INTEGER NOT NULL,
                chain_tip       BLOB NOT NULL,
                -- The cumulative chain, packed. As JSON hex this would be roughly double the
                -- size, written and read on every turn of every session.
                chain           BLOB NOT NULL,
                carried_json    TEXT NOT NULL,
                last_seen       TEXT NOT NULL,
                failed_json     TEXT NOT NULL,
                -- How the incumbent is doing on THIS session. Carried through the clustered backend
                -- deliberately: a signal that works on one node and silently vanishes when clustered is
                -- worse than one that does not exist, because nothing would report the difference.
                consecutive_failures INTEGER NOT NULL DEFAULT 0,
                incumbent_turns      INTEGER NOT NULL DEFAULT 0
            );
            -- Eviction scans by recency, and the tenant column keeps a per-tenant purge cheap.
            CREATE INDEX IF NOT EXISTS idx_sessions_last_seen ON sessions(last_seen);
            CREATE INDEX IF NOT EXISTS idx_sessions_tenant    ON sessions(tenant, last_seen);
            "#,
        )?;

        // Bring an installed database up to the current shape. `CREATE TABLE IF NOT EXISTS` does
        // nothing to a table that already exists, so without this an existing clustered deployment
        // would fail every `get` against the new columns — and the failure mode is a silently dropped
        // session rather than a loud error, because `get` returns `Option`.
        let columns: std::collections::HashSet<String> = conn
            .prepare("PRAGMA table_info(sessions)")?
            .query_map([], |r| r.get::<_, String>(1))?
            .collect::<std::result::Result<_, _>>()?;
        for (name, ddl) in [
            ("consecutive_failures", "INTEGER NOT NULL DEFAULT 0"),
            ("incumbent_turns", "INTEGER NOT NULL DEFAULT 0"),
        ] {
            if !columns.contains(name) {
                conn.execute_batch(&format!("ALTER TABLE sessions ADD COLUMN {name} {ddl}"))?;
                tracing::info!(column = name, "migrated session schema");
            }
        }

        Ok(Self {
            conn: std::sync::Mutex::new(conn),
        })
    }

    /// Drop every session for one tenant. Needed for offboarding.
    pub fn evict_tenant(&self, tenant: &coderoute_core::TenantId) -> usize {
        let Ok(conn) = self.conn.lock() else { return 0 };
        conn.execute(
            "DELETE FROM sessions WHERE tenant = ?1",
            params![tenant.as_str()],
        )
        .unwrap_or(0)
    }

    /// Delete sessions untouched since `cutoff`, and reclaim the space.
    ///
    /// Separate from `evict_before` because a clustered deployment wants this on a schedule
    /// rather than on the request path: a chain grows by 32 bytes a turn, so unbounded retention
    /// is a slow leak rather than an immediate problem — the kind that surfaces months later.
    pub fn prune(&self, cutoff: &str) -> Result<usize> {
        // A poisoned mutex means another thread panicked mid-write. Recovering the guard is
        // right here: the SQLite connection itself is intact, and refusing to prune forever
        // because of one past panic would turn a transient fault into an unbounded leak.
        let conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let n = conn.execute("DELETE FROM sessions WHERE last_seen < ?1", params![cutoff])?;
        Ok(n)
    }

    pub fn count(&self) -> usize {
        let Ok(conn) = self.conn.lock() else { return 0 };
        conn.query_row("SELECT COUNT(*) FROM sessions", [], |r| r.get::<_, i64>(0))
            .map(|n| n as usize)
            .unwrap_or(0)
    }
}

/// Bytes per hash in a packed chain.
const HASH_BYTES: usize = 32;

/// Pack hashes into a blob.
///
/// Fixed-width and unframed: the length is implied by the blob, so there is no per-entry
/// overhead. As JSON hex this would be ~65 bytes an entry instead of 32, written and read on
/// every turn of every session.
fn pack(chain: &[PrefixHash]) -> Vec<u8> {
    let mut out = Vec::with_capacity(chain.len() * HASH_BYTES);
    for h in chain {
        out.extend_from_slice(h.as_bytes());
    }
    out
}

/// Unpack a blob back into hashes.
///
/// A trailing partial hash is dropped rather than erroring. A truncated row means a session
/// whose incumbent is not worth trusting, and refusing to read it would turn a cosmetic
/// corruption into a failed request — the right degradation is "this session looks new", which
/// costs one rebuilt prefix.
fn unpack(blob: &[u8]) -> Vec<PrefixHash> {
    blob.chunks_exact(HASH_BYTES)
        .map(|c| {
            PrefixHash::from_bytes(c.try_into().expect("chunks_exact yields exact-size chunks"))
        })
        .collect()
}

impl SessionStore for SharedSessions {
    fn get(&self, key: &SessionKey) -> Option<SessionState> {
        let conn = self.conn.lock().ok()?;
        conn.query_row(
            r#"
            SELECT incumbent, turns, prefix_tokens, chain_len, chain_tip, chain,
                   carried_json, last_seen, failed_json
                   , consecutive_failures, incumbent_turns
              FROM sessions WHERE session_key = ?1
            "#,
            params![key.to_string()],
            |r| {
                let tip: Vec<u8> = r.get(4)?;
                let chain: Vec<u8> = r.get(5)?;
                let carried: String = r.get(6)?;
                let failed: String = r.get(8)?;
                Ok(SessionState {
                    key: key.clone(),
                    incumbent: ModelId::new(r.get::<_, String>(0)?),
                    turns: r.get::<_, i64>(1)? as u32,
                    prefix_tokens: r.get::<_, i64>(2)? as u32,
                    chain_len: r.get::<_, i64>(3)? as usize,
                    chain_tip: unpack(&tip).first().copied().unwrap_or(PrefixHash::of(b"")),
                    chain: unpack(&chain),
                    // A row written by a newer version with unknown fields degrades to the
                    // default rather than failing the request: the consequence is one
                    // recomputed fingerprint, not a dropped turn.
                    carried: serde_json::from_str(&carried).unwrap_or_default(),
                    last_seen: r.get(7)?,
                    failed: serde_json::from_str(&failed).unwrap_or_default(),
                    consecutive_failures: r.get::<_, i64>(9)? as u32,
                    incumbent_turns: r.get::<_, i64>(10)? as u32,
                })
            },
        )
        .optional()
        .ok()
        .flatten()
    }

    fn put(&self, state: SessionState) {
        let Ok(conn) = self.conn.lock() else { return };
        // INSERT OR REPLACE: a session is identified by its key, and two instances writing the
        // same turn concurrently must converge on one row rather than accumulate duplicates.
        let _ = conn.execute(
            r#"
            INSERT OR REPLACE INTO sessions (
                session_key, tenant, incumbent, turns, prefix_tokens, chain_len,
                chain_tip, chain, carried_json, last_seen, failed_json,
                consecutive_failures, incumbent_turns
            ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13)
            "#,
            params![
                state.key.to_string(),
                state.key.tenant.as_str(),
                state.incumbent.as_str(),
                state.turns,
                state.prefix_tokens,
                state.chain_len as i64,
                pack(std::slice::from_ref(&state.chain_tip)),
                pack(&state.chain),
                serde_json::to_string(&state.carried).unwrap_or_else(|_| "{}".into()),
                state.last_seen,
                serde_json::to_string(&state.failed).unwrap_or_else(|_| "[]".into()),
                state.consecutive_failures,
                state.incumbent_turns,
            ],
        );
    }

    fn evict_before(&self, cutoff: &str) -> usize {
        self.prune(cutoff).unwrap_or(0)
    }

    fn len(&self) -> usize {
        self.count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use coderoute_core::{Carried, TenantId};

    fn key(tenant: &str, preamble: &[u8]) -> SessionKey {
        SessionKey::new(
            TenantId::new(tenant),
            PrefixHash::of(preamble),
            PrefixHash::of(b"anchor"),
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
            chain: (0..turns).map(|i| PrefixHash::of(&[i as u8])).collect(),
            // A healthy session: nothing has failed here.
            consecutive_failures: 0,
            incumbent_turns: turns.max(1),
            carried: Carried {
                message_bytes: 1_024,
                prose_bytes: 900,
                block_count: 12,
                breakpoints: 2,
                has_images: false,
            },
            last_seen: "2026-08-04T00:00:00Z".into(),
            failed: vec!["broken:model".into()],
        }
    }

    #[test]
    fn a_session_round_trips_through_the_database() {
        let s = SharedSessions::in_memory().unwrap();
        let k = key("t1", b"preamble");
        assert!(s.get(&k).is_none());

        s.put(state(k.clone(), "ollama_cloud:glm-5.2", 5));
        let got = s.get(&k).expect("stored");
        assert_eq!(got.incumbent.as_str(), "ollama_cloud:glm-5.2");
        assert_eq!(got.turns, 5);
        assert_eq!(got.prefix_tokens, 37_805);
        assert_eq!(got.failed, vec!["broken:model".to_owned()]);
    }

    #[test]
    fn the_prefix_chain_survives_the_round_trip_exactly() {
        // The whole point of sharing state. A chain that came back altered would make a
        // continuation look like a fork, hysteresis would drop the incumbent, and the cached
        // prefix would be abandoned — the 4.0x mistake.
        let s = SharedSessions::in_memory().unwrap();
        let k = key("t1", b"p");
        let original = state(k.clone(), "m", 40);
        s.put(original.clone());

        let got = s.get(&k).unwrap();
        assert_eq!(got.chain, original.chain, "every hash, in order");
        assert_eq!(got.chain.len(), 40);
        assert_eq!(got.chain_tip, original.chain_tip);
    }

    #[test]
    fn the_carried_totals_survive_exactly() {
        // Incremental fingerprinting depends on these being exact, not approximate — an
        // approximated byte count already caused a path-dependent `total_bytes` once.
        let s = SharedSessions::in_memory().unwrap();
        let k = key("t1", b"p");
        let original = state(k.clone(), "m", 3);
        s.put(original.clone());
        assert_eq!(s.get(&k).unwrap().carried, original.carried);
    }

    #[test]
    fn tenants_cannot_read_each_others_sessions() {
        // Two tenants sending byte-identical prompts produce the same preamble and anchor. Only
        // the tenant in the key keeps them apart — and if it did not, one tenant's incumbent
        // would steer another's routing.
        let s = SharedSessions::in_memory().unwrap();
        s.put(state(key("t1", b"same"), "model-a", 5));

        assert!(s.get(&key("t1", b"same")).is_some());
        assert!(
            s.get(&key("t2", b"same")).is_none(),
            "identical prompts from different tenants must not share session state"
        );
    }

    #[test]
    fn a_later_turn_replaces_rather_than_accumulates() {
        // Two instances writing the same session must converge on one row.
        let s = SharedSessions::in_memory().unwrap();
        let k = key("t1", b"p");
        s.put(state(k.clone(), "model-a", 1));
        s.put(state(k.clone(), "model-b", 2));

        assert_eq!(s.len(), 1);
        assert_eq!(s.get(&k).unwrap().turns, 2);
        assert_eq!(s.get(&k).unwrap().incumbent.as_str(), "model-b");
    }

    #[test]
    fn pruning_drops_only_stale_sessions() {
        let s = SharedSessions::in_memory().unwrap();
        let mut old = state(key("t1", b"old"), "m", 1);
        old.last_seen = "2026-08-01T00:00:00Z".into();
        let mut fresh = state(key("t1", b"new"), "m", 1);
        fresh.last_seen = "2026-08-04T00:00:00Z".into();
        s.put(old);
        s.put(fresh);

        assert_eq!(s.prune("2026-08-03T00:00:00Z").unwrap(), 1);
        assert_eq!(s.len(), 1);
        assert!(s.get(&key("t1", b"new")).is_some());
    }

    #[test]
    fn a_tenant_can_be_purged_without_touching_others() {
        let s = SharedSessions::in_memory().unwrap();
        s.put(state(key("leaving", b"a"), "m", 1));
        s.put(state(key("leaving", b"b"), "m", 1));
        s.put(state(key("staying", b"a"), "m", 1));

        assert_eq!(s.evict_tenant(&TenantId::new("leaving")), 2);
        assert_eq!(s.len(), 1);
        assert!(s.get(&key("staying", b"a")).is_some());
    }

    #[test]
    fn a_truncated_chain_degrades_to_a_new_session_rather_than_an_error() {
        // A partial hash at the end of the blob means a corrupt row. Refusing to read it would
        // turn cosmetic corruption into a failed request; the right degradation is "this
        // session looks new", which costs one rebuilt prefix.
        assert_eq!(unpack(&[1, 2, 3]).len(), 0);
        assert_eq!(unpack(&[0u8; HASH_BYTES]).len(), 1);
        assert_eq!(
            unpack(&[0u8; HASH_BYTES * 2 + 5]).len(),
            2,
            "the trailing 5 bytes are dropped"
        );
    }

    #[test]
    fn packing_is_round_trip_exact() {
        let chain: Vec<PrefixHash> = (0..100u8).map(|i| PrefixHash::of(&[i])).collect();
        assert_eq!(unpack(&pack(&chain)), chain);
        assert_eq!(
            pack(&chain).len(),
            100 * HASH_BYTES,
            "fixed width, no framing overhead"
        );
    }

    #[test]
    fn an_empty_chain_round_trips() {
        let s = SharedSessions::in_memory().unwrap();
        let k = key("t", b"p");
        let mut st = state(k.clone(), "m", 0);
        st.chain = Vec::new();
        s.put(st);
        assert!(s.get(&k).unwrap().chain.is_empty());
    }
}
