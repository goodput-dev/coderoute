//! Decision traces.
//!
//! Every routing decision is persisted with its full candidate set, its
//! predictions, and — once the response lands — its actuals. Three consumers
//! depend on that being complete rather than sampled:
//!
//! * the learned router trains on `(features, prediction, outcome)` rows;
//! * `coderoute explain` replays a decision to justify it;
//! * per-tenant billing, since a pooled upstream credential yields one invoice
//!   and these rows are the only attribution that exists.

use coderoute_core::{Decision, Measured, ModelId, Reliability, RequestId, TenantId};
use rusqlite::{Connection, OptionalExtension, params};

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Sqlite(#[from] rusqlite::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

/// What was observed after a request completed.
///
/// A struct rather than seven positional arguments: the call sites are in streaming
/// tasks where a transposed `Option<u32>` would compile fine and silently record the
/// wrong quantity.
#[derive(Clone, Copy, Debug, Default)]
pub struct Outcome {
    pub cost_usd: Option<f64>,
    pub latency_ms: Option<u32>,
    pub cache_read_tokens: Option<u32>,
    pub cache_write_tokens: Option<u32>,
    /// What the upstream said the prompt actually cost, in its own tokenizer.
    pub reported_input_tokens: Option<u32>,
    pub reported_output_tokens: Option<u32>,
    /// HTTP status. Recorded so an error's row is closed rather than left looking
    /// unreconciled forever.
    pub upstream_status: Option<u16>,
    /// Tool calls the model emitted, and how many a harness could not execute.
    ///
    /// A capability floor rather than a success signal: task success lives in the harness's
    /// verifier, which coderoute never sees. What it can see is whether a model produced a tool
    /// call that could be run at all — and a model that cannot do that cannot complete an agentic
    /// task at any price.
    pub tool_calls: Option<u32>,
    pub malformed_tool_calls: Option<u32>,
    /// Whether a valid, assessable response declined tools that were actually offered.
    ///
    /// `None` means no tool opportunity was observed. This is context for interpreting implicit
    /// evidence, not a task verdict: a prose response can be entirely correct.
    pub declined_tools: Option<bool>,
}

/// Result of the cache-preservation alarm.
///
/// `eligible == 0` means **not applicable**, not healthy. Every model in the current
/// catalogue is a subscription route with no declared prompt cache, so the alarm is inert
/// by construction — and reporting that as a "0% miss rate" would be a green light with
/// nothing behind it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheAlarm {
    /// Requests that should have read a cached prefix.
    pub eligible: u64,
    /// Of those, how many reported no cache read.
    pub missed: u64,
    /// Total prefix tokens actually served from cache.
    pub tokens_read: u64,
}

impl CacheAlarm {
    /// Fraction of eligible requests that missed, or `None` when nothing was eligible.
    ///
    /// `None` rather than `0.0`, because "no cache-capable traffic yet" and "caching works
    /// perfectly" are opposite facts and must not render identically.
    pub fn miss_rate(&self) -> Option<f64> {
        (self.eligible > 0).then(|| self.missed as f64 / self.eligible as f64)
    }

    /// Whether the alarm should fire.
    ///
    /// Requires a minimum sample: one eligible request that missed is a coincidence, and a
    /// gate that fires on coincidences gets switched off within a day.
    pub fn fires(&self, threshold: f64, min_samples: u64) -> bool {
        self.eligible >= min_samples && self.miss_rate().is_some_and(|r| r > threshold)
    }
}

pub struct TraceStore {
    conn: Connection,
}

impl TraceStore {
    /// Open (creating if needed) the trace database at `path`.
    pub fn open(path: &std::path::Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let conn = Connection::open(path)?;
        Self::init(conn)
    }

    pub fn in_memory() -> Result<Self> {
        Self::init(Connection::open_in_memory()?)
    }

    /// Columns added to `decisions` after the table first shipped.
    ///
    /// `CREATE TABLE IF NOT EXISTS` is a no-op on an existing database, so a new column in
    /// the schema above reaches a fresh install and *silently misses every existing one* —
    /// which then fails at query time with "no such column", far from the cause. Every
    /// column here was added that way, and the whole set is retro-applied because there was
    /// no migration step until this list existed.
    ///
    /// Append-only, and additive only. A column that must be dropped or retyped needs a
    /// real migration with a version counter; this list deliberately cannot express that,
    /// so reaching for it is a signal to stop and write one.
    const ADDED_COLUMNS: &'static [(&'static str, &'static str)] = &[
        ("cost_basis", "TEXT NOT NULL DEFAULT 'unknown'"),
        ("estimated_input_tokens", "INTEGER"),
        ("reported_input_tokens", "INTEGER"),
        ("reported_output_tokens", "INTEGER"),
        ("upstream_status", "INTEGER"),
        ("expected_cache_read", "INTEGER NOT NULL DEFAULT 0"),
        ("tool_calls", "INTEGER"),
        ("malformed_tool_calls", "INTEGER"),
        ("declined_tools", "INTEGER"),
        ("run_tag", "TEXT"),
        ("context_class", "TEXT"),
    ];

    /// Bring an existing database up to the current schema.
    ///
    /// Idempotent, and safe on a database that does not have the table yet — the columns
    /// are added after `CREATE TABLE IF NOT EXISTS` runs, so a fresh install simply finds
    /// them all present and does nothing.
    fn migrate(conn: &Connection) -> Result<()> {
        let existing: std::collections::HashSet<String> = {
            let mut stmt = match conn.prepare("SELECT name FROM pragma_table_info('decisions')") {
                Ok(s) => s,
                // No table yet: nothing to migrate, and `init` is about to create it with
                // every column already in place.
                Err(_) => return Ok(()),
            };
            let names = stmt.query_map([], |r| r.get::<_, String>(0))?;
            names.collect::<std::result::Result<_, _>>()?
        };
        if existing.is_empty() {
            return Ok(());
        }

        for (name, ddl) in Self::ADDED_COLUMNS {
            if !existing.contains(*name) {
                conn.execute_batch(&format!("ALTER TABLE decisions ADD COLUMN {name} {ddl}"))?;
                tracing::info!(column = name, "migrated trace schema");
            }
        }
        Ok(())
    }

    fn init(conn: Connection) -> Result<Self> {
        // WAL so a long-running capture or bench does not block readers, and
        // NORMAL sync because a trace row is worth a millisecond, not a
        // millisecond-and-an-fsync per request.
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        conn.pragma_update(None, "foreign_keys", "ON")?;

        conn.execute_batch(
            r#"
            CREATE TABLE IF NOT EXISTS decisions (
                request_id           TEXT PRIMARY KEY,
                tenant               TEXT NOT NULL,
                session_key          TEXT NOT NULL,
                chosen_model         TEXT NOT NULL,
                policy               TEXT NOT NULL,
                byte_preserving      INTEGER NOT NULL,
                predicted_cost_usd   REAL NOT NULL,
                predicted_latency_ms INTEGER NOT NULL,
                predicted_success    REAL NOT NULL,
                actual_cost_usd      REAL,
                actual_latency_ms    INTEGER,
                -- Set when the request arrived on a `/r/<tag>/v1/...` path, so a bench trial can
                -- report its verifier outcome against an exact set of decisions.
                run_tag              TEXT,
                -- Derived, content-free description of the request's shape. See
                -- `coderoute_fingerprint::context_class`.
                context_class        TEXT,
                tool_calls           INTEGER,
                malformed_tool_calls INTEGER,
                -- NULL: no assessable tools-offered response; 0: called; 1: declined.
                declined_tools       INTEGER,
                cache_read_tokens    INTEGER,
                cache_write_tokens   INTEGER,
                expected_cache_read  INTEGER NOT NULL DEFAULT 0,
                switched             INTEGER,
                -- 'metered' | 'subscription' | 'unknown'. The unreconciled alarm
                -- filters on this: a subscription route has no USD figure to
                -- reconcile, so counting it as missing would make the alarm fire
                -- at 100% forever.
                cost_basis           TEXT NOT NULL DEFAULT 'unknown',
                -- The feedback loop. `estimated` is what preflight predicted before
                -- the request went out; `reported` is what the upstream said
                -- afterwards. Their ratio is the tokenizer-expansion correction that
                -- stops preflight estimation drifting — see docs/model-awareness.md.
                estimated_input_tokens  INTEGER,
                reported_input_tokens   INTEGER,
                reported_output_tokens  INTEGER,
                upstream_status         INTEGER,
                created_at           TEXT NOT NULL,
                -- Full decision, including every rejected candidate and its
                -- reason. The training row and the audit record are the same
                -- object; splitting them would let them drift.
                detail               TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_decisions_tenant   ON decisions(tenant, created_at);
            CREATE INDEX IF NOT EXISTS idx_decisions_session  ON decisions(session_key, created_at);
            CREATE INDEX IF NOT EXISTS idx_decisions_model    ON decisions(chosen_model, created_at);

            -- Verifier-decided outcomes, reported by the harness. Append-only: a task judged twice
            -- is two attempts, not a correction, and collapsing them would hide a flaky task.
            -- Self-contained by design: each row carries the model and class it concerns, resolved
            -- at report time. Joining to `decisions` at read time would make every posterior
            -- evaporate the moment traces were pruned — silently, reporting zero observations as
            -- though nothing had been learned. These few columns are the entire durable artifact and
            -- hold no request content, no tenant and no prompt.
            CREATE TABLE IF NOT EXISTS outcomes (
                -- A HASH of the session, never the session itself. The key contains the tenant, and
                -- this table is the one artifact that outlives the trace — so retaining the key here
                -- would make the durable record identifying, which is precisely what it must not be.
                -- The hash exists only to count distinct sessions for the k-anonymity floor.
                session_hash  TEXT NOT NULL,
                chosen_model  TEXT NOT NULL DEFAULT '',
                context_class TEXT NOT NULL DEFAULT 'unclassified',
                verdict       TEXT NOT NULL,
                reported_at   TEXT NOT NULL,
                -- Which class scheme `context_class` was derived under. Changing the axes does not
                -- invalidate these counts as counts — it makes them answers to a different question,
                -- and a rate of 0.83 does not say which question it answered. Stamping the row lets a
                -- scheme change render old evidence invisible instead of misleading.
                class_scheme  INTEGER NOT NULL DEFAULT 0,
                -- Verifier or implicit. Never merged: implicit evidence arrives in far greater volume
                -- and says something much weaker, so pooling them would let the weak swamp the strong.
                source        TEXT NOT NULL DEFAULT 'verifier'
            );
            CREATE INDEX IF NOT EXISTS idx_outcomes_learning
                ON outcomes(chosen_model, context_class);
            "#,
        )?;

        // `class_scheme` was added after the table existed, so an installed database needs it back-
        // filled. Defaulting to 0 rather than to the current scheme is deliberate: rows written before
        // the stamp existed have an *unknown* scheme, and claiming they match the current one would be
        // exactly the silent mixing the column exists to prevent.
        let outcome_columns: std::collections::HashSet<String> = conn
            .prepare("PRAGMA table_info(outcomes)")?
            .query_map([], |r| r.get::<_, String>(1))?
            .collect::<std::result::Result<_, _>>()?;
        if !outcome_columns.contains("class_scheme") {
            conn.execute_batch(
                "ALTER TABLE outcomes ADD COLUMN class_scheme INTEGER NOT NULL DEFAULT 0",
            )?;
            tracing::info!("migrated outcomes schema: class_scheme");
        }
        // Existing rows predate the distinction and every one of them came from a reporter, so
        // defaulting them to 'verifier' is accurate rather than merely convenient.
        if !outcome_columns.contains("source") {
            conn.execute_batch(
                "ALTER TABLE outcomes ADD COLUMN source TEXT NOT NULL DEFAULT 'verifier'",
            )?;
            tracing::info!("migrated outcomes schema: source");
        }

        // After the table exists, so an older database gains the columns it is missing.
        Self::migrate(&conn)?;
        Ok(Self { conn })
    }

    /// Insert a decision at the point it is made, before the upstream call.
    ///
    /// Written up front so a request that dies mid-flight still leaves evidence
    /// that it was routed and to where.
    /// The underlying connection, for queries defined in sibling modules.
    pub(crate) fn conn(&self) -> &Connection {
        &self.conn
    }

    /// Tag a decision with the run it belongs to.
    ///
    /// Separate from `insert_decision` because the tag is a property of *how the request arrived*
    /// rather than of the routing choice, and threading it through `Decision` would put a
    /// bench-harness concern into the type the router reasons about.
    pub fn tag_run(&self, request_id: &RequestId, run_tag: &str) -> Result<()> {
        self.conn.execute(
            "UPDATE decisions SET run_tag = ?2 WHERE request_id = ?1",
            params![request_id.as_str(), run_tag],
        )?;
        Ok(())
    }

    /// Record the derived, content-free class of a request.
    pub fn tag_context_class(&self, request_id: &RequestId, class: &str) -> Result<()> {
        self.conn.execute(
            "UPDATE decisions SET context_class = ?2 WHERE request_id = ?1",
            params![request_id.as_str(), class],
        )?;
        Ok(())
    }

    /// Discard decision rows older than `cutoff`, keeping every learned outcome.
    ///
    /// The operation the retention constraint demands. Traces hold prompts, model choices and per
    /// tenant spend; the posterior holds four coarse columns with none of that. So the two have
    /// entirely different retention needs, and this lets a deployment keep learning while retaining
    /// nothing about individual requests.
    pub fn prune_decisions(&self, cutoff: &str) -> Result<usize> {
        let n = self.conn.execute(
            "DELETE FROM decisions WHERE created_at < ?1",
            params![cutoff],
        )?;
        Ok(n)
    }

    pub fn insert_decision(&self, d: &Decision, created_at: &str) -> Result<()> {
        self.conn.execute(
            r#"
            INSERT OR REPLACE INTO decisions (
                request_id, tenant, session_key, chosen_model, policy,
                byte_preserving, predicted_cost_usd, predicted_latency_ms,
                predicted_success, actual_cost_usd, actual_latency_ms,
                cache_read_tokens, cache_write_tokens, expected_cache_read,
                switched, cost_basis,
                estimated_input_tokens, created_at, detail
            ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19)
            "#,
            params![
                d.request_id.as_str(),
                d.session.tenant.as_str(),
                d.session.to_string(),
                d.chosen.as_str(),
                format!("{:?}", d.policy),
                d.byte_preserving as i64,
                d.predicted_cost_usd,
                d.predicted_latency_ms,
                d.predicted_success,
                d.actual_cost_usd,
                d.actual_latency_ms,
                d.cache_read_tokens,
                d.cache_write_tokens,
                i64::from(d.expected_cache_read),
                d.switch.as_ref().map(|s| s.switched as i64),
                d.cost_basis.as_str(),
                // Captured at decision time: the prediction has to be stored before
                // the answer arrives, or there is nothing to compare against.
                d.estimated_input_tokens,
                created_at,
                serde_json::to_string(d)?,
            ],
        )?;
        Ok(())
    }

    /// Attach observed outcomes once the response is complete.
    pub fn record_outcome(&self, request_id: &RequestId, outcome: &Outcome) -> Result<()> {
        self.conn.execute(
            r#"
            UPDATE decisions
               SET actual_cost_usd        = ?2,
                   actual_latency_ms      = ?3,
                   cache_read_tokens      = ?4,
                   cache_write_tokens     = ?5,
                   reported_input_tokens  = ?6,
                   reported_output_tokens = ?7,
                   upstream_status        = ?8,
                   tool_calls             = ?9,
                   malformed_tool_calls   = ?10,
                   declined_tools         = ?11
             WHERE request_id = ?1
            "#,
            params![
                request_id.as_str(),
                outcome.cost_usd,
                outcome.latency_ms,
                outcome.cache_read_tokens,
                outcome.cache_write_tokens,
                outcome.reported_input_tokens,
                outcome.reported_output_tokens,
                outcome.upstream_status,
                outcome.tool_calls,
                outcome.malformed_tool_calls,
                outcome.declined_tools,
            ],
        )?;
        Ok(())
    }

    pub fn get_decision(&self, request_id: &RequestId) -> Result<Option<Decision>> {
        let detail: Option<String> = self
            .conn
            .query_row(
                "SELECT detail FROM decisions WHERE request_id = ?1",
                params![request_id.as_str()],
                |r| r.get(0),
            )
            .optional()?;
        match detail {
            Some(json) => Ok(Some(serde_json::from_str(&json)?)),
            None => Ok(None),
        }
    }

    /// Total attributable spend for a tenant over a time range.
    ///
    /// This is the billing query. It deliberately reports *observed* cost only —
    /// predictions are never summed into an invoice.
    pub fn tenant_cost_usd(&self, tenant: &TenantId, from: &str, to: &str) -> Result<f64> {
        let sum: Option<f64> = self.conn.query_row(
            r#"
            SELECT SUM(actual_cost_usd) FROM decisions
             WHERE tenant = ?1 AND created_at >= ?2 AND created_at < ?3
            "#,
            params![tenant.as_str(), from, to],
            |r| r.get(0),
        )?;
        Ok(sum.unwrap_or(0.0))
    }

    /// Requests whose observed cost never arrived *and should have*.
    ///
    /// Under pooled keys these are unattributable spend, so the count is a
    /// billing-integrity alarm rather than a curiosity — which means it has to
    /// exclude routes that never had a USD cost in the first place. A subscription
    /// upstream publishes no per-token rate, so counting those as "cost missing"
    /// would peg the alarm at 100% and make it useless.
    pub fn unreconciled_count(&self, tenant: &TenantId) -> Result<u64> {
        let n: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM decisions
              WHERE tenant = ?1 AND actual_cost_usd IS NULL AND cost_basis = 'metered'",
            params![tenant.as_str()],
            |r| r.get(0),
        )?;
        Ok(n as u64)
    }

    /// Decision counts by chosen model and deciding policy.
    ///
    /// Policy is a label rather than an aggregate because that is what makes a regression after
    /// enabling a new layer separable from hysteresis simply pinning an incumbent.
    pub fn decisions_by_model_policy(&self) -> Result<Vec<(String, String, u64)>> {
        let mut stmt = self.conn.prepare(
            "SELECT chosen_model, policy, COUNT(*) FROM decisions
              GROUP BY chosen_model, policy ORDER BY chosen_model, policy",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, i64>(2)? as u64,
            ))
        })?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Error::from)
    }

    /// Response counts by upstream HTTP status.
    ///
    /// Kept separate per status rather than folded into an error rate: a 429 is a pool
    /// condition, not a model fault, and merging the two would route traffic away from a model
    /// that is working fine.
    pub fn responses_by_status(&self) -> Result<Vec<(u16, u64)>> {
        let mut stmt = self.conn.prepare(
            "SELECT upstream_status, COUNT(*) FROM decisions
              WHERE upstream_status IS NOT NULL
              GROUP BY upstream_status ORDER BY upstream_status",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((r.get::<_, i64>(0)? as u16, r.get::<_, i64>(1)? as u64))
        })?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Error::from)
    }

    /// Attributed metered spend per tenant.
    ///
    /// Metered only. A subscription route has no per-token cost to attribute, so including it
    /// would inflate the figure that gets compared against a metered invoice — the same
    /// subscription/metered confusion that pegged the billing alarm at 100% in M2.
    pub fn spend_by_tenant(&self) -> Result<Vec<(String, f64)>> {
        let mut stmt = self.conn.prepare(
            "SELECT tenant, COALESCE(SUM(actual_cost_usd), 0.0) FROM decisions
              WHERE cost_basis = 'metered' AND actual_cost_usd IS NOT NULL
              GROUP BY tenant ORDER BY tenant",
        )?;
        let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, f64>(1)?)))?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Error::from)
    }

    /// Decisions on subscription routes, per tenant.
    ///
    /// So an empty spend table can be read correctly: a subscription upstream publishes no
    /// per-token rate, so there is nothing to attribute — which is a different fact from
    /// nobody having used the service.
    pub fn subscription_by_tenant(&self) -> Result<Vec<(String, u64)>> {
        let mut stmt = self.conn.prepare(
            "SELECT tenant, COUNT(*) FROM decisions
              WHERE cost_basis = 'subscription'
              GROUP BY tenant ORDER BY tenant",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)? as u64))
        })?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Error::from)
    }

    /// Metered decisions with no cost attached, per tenant. The billing gap.
    pub fn unreconciled_by_tenant(&self) -> Result<Vec<(String, u64)>> {
        let mut stmt = self.conn.prepare(
            "SELECT tenant, COUNT(*) FROM decisions
              WHERE cost_basis = 'metered' AND actual_cost_usd IS NULL
              GROUP BY tenant ORDER BY tenant",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)? as u64))
        })?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Error::from)
    }

    /// Decisions grouped by cost basis, so a report can say how much of the traffic
    /// is even cost-comparable.
    pub fn cost_basis_breakdown(&self, tenant: &TenantId) -> Result<Vec<(String, u64)>> {
        let mut stmt = self.conn.prepare(
            "SELECT cost_basis, COUNT(*) FROM decisions WHERE tenant = ?1
              GROUP BY cost_basis ORDER BY cost_basis",
        )?;
        let rows = stmt
            .query_map(params![tenant.as_str()], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)? as u64))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Fraction of requests that read from cache when the decision expected to.
    ///
    /// The regression signal for prefix stability: if translation stops being
    /// byte-deterministic, this collapses and nothing else visibly breaks.
    pub fn cache_read_rate(&self, model: &str) -> Result<Option<f32>> {
        // COALESCE is load bearing: `SUM` over an empty result set is NULL, not
        // 0, and an aggregate query always returns exactly one row — so without
        // it the zero-sample case is a type error rather than "unmeasured".
        let row: Option<(i64, i64)> = self
            .conn
            .query_row(
                r#"
                SELECT
                    COUNT(*),
                    COALESCE(SUM(CASE WHEN cache_read_tokens > 0 THEN 1 ELSE 0 END), 0)
                  FROM decisions
                 WHERE chosen_model = ?1 AND cache_read_tokens IS NOT NULL
                "#,
                params![model],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        Ok(match row {
            Some((total, hits)) if total > 0 => Some(hits as f32 / total as f32),
            _ => None,
        })
    }

    /// Aggregate observed statistics per model.
    ///
    /// This is the second half of the declared/measured split actually functioning.
    /// Without it `Measured` is permanently default and every model looks equally
    /// fast, equally reliable, and perfectly estimated — so the router's scoring has
    /// nothing but declared facts to work from.
    ///
    /// Every field stays `Option`: absent means unmeasured, which is never the same as
    /// zero. A model with no latency samples must not look instant, and one with no
    /// error samples must not look flawless.
    pub fn measured_stats(&self, min_samples: u64) -> Result<Vec<(ModelId, Measured)>> {
        let mut stmt = self.conn.prepare(
            r#"
            SELECT chosen_model,
                   COUNT(*)                                                   AS samples,
                   -- Only successful requests inform latency: a 429 rejected in 200ms
                   -- would otherwise make a model look fast.
                   AVG(CASE WHEN upstream_status = 200 THEN actual_latency_ms END) AS mean_latency,
                   MAX(CASE WHEN upstream_status = 200 THEN actual_latency_ms END) AS max_latency,
                   SUM(CASE WHEN reported_input_tokens > 0
                             AND estimated_input_tokens > 0
                            THEN reported_input_tokens ELSE 0 END)            AS rep_in,
                   SUM(CASE WHEN reported_input_tokens > 0
                             AND estimated_input_tokens > 0
                            THEN estimated_input_tokens ELSE 0 END)           AS est_in,
                   -- Sums for a least-squares fit of reported = overhead + k*estimated.
                   -- A ratio of totals cannot separate the two terms; a line can.
                   COUNT(CASE WHEN reported_input_tokens > 0
                               AND estimated_input_tokens > 0
                              THEN 1 END)                                     AS fit_n,
                   SUM(CASE WHEN reported_input_tokens > 0
                             AND estimated_input_tokens > 0
                            THEN CAST(estimated_input_tokens AS REAL)
                                 * reported_input_tokens ELSE 0 END)          AS fit_sxy,
                   SUM(CASE WHEN reported_input_tokens > 0
                             AND estimated_input_tokens > 0
                            THEN CAST(estimated_input_tokens AS REAL)
                                 * estimated_input_tokens ELSE 0 END)         AS fit_sxx,
                   MIN(CASE WHEN reported_input_tokens > 0
                             AND estimated_input_tokens > 0
                            THEN estimated_input_tokens END)                  AS fit_minx,
                   MAX(CASE WHEN reported_input_tokens > 0
                             AND estimated_input_tokens > 0
                            THEN estimated_input_tokens END)                  AS fit_maxx,
                   SUM(COALESCE(tool_calls, 0))                              AS tool_calls,
                   SUM(COALESCE(malformed_tool_calls, 0))                    AS malformed,
                   SUM(CASE WHEN declined_tools = 1 THEN 1 ELSE 0 END)       AS tool_declines,
                   COUNT(declined_tools)                                     AS tool_opportunities,
                   SUM(CASE WHEN upstream_status = 429 THEN 1 ELSE 0 END)     AS throttles,
                   SUM(CASE WHEN upstream_status >= 500 THEN 1 ELSE 0 END)    AS errors,
                   COUNT(upstream_status)                                     AS answered,
                   COUNT(cache_read_tokens)                                   AS cache_samples,
                   SUM(CASE WHEN cache_read_tokens > 0 THEN 1 ELSE 0 END)     AS cache_hits,
                   SUM(reported_output_tokens)                                AS out_tokens
              FROM decisions
             GROUP BY chosen_model
            HAVING COUNT(*) >= ?1
            "#,
        )?;

        let rows = stmt.query_map(params![min_samples as i64], |r| {
            let model: String = r.get(0)?;
            let samples: i64 = r.get(1)?;
            let mean_latency: Option<f64> = r.get(2)?;
            let max_latency: Option<i64> = r.get(3)?;
            let rep_in: i64 = r.get(4)?;
            let est_in: i64 = r.get(5)?;
            let fit_n: i64 = r.get(6)?;
            let fit_sxy: f64 = r.get(7)?;
            let fit_sxx: f64 = r.get(8)?;
            let fit_minx: Option<i64> = r.get(9)?;
            let fit_maxx: Option<i64> = r.get(10)?;
            let tool_calls: i64 = r.get(11)?;
            let malformed: i64 = r.get(12)?;
            let tool_declines: i64 = r.get(13)?;
            let tool_opportunities: i64 = r.get(14)?;
            let throttles: i64 = r.get(15)?;
            let errors: i64 = r.get(16)?;
            let answered: i64 = r.get(17)?;
            let cache_samples: i64 = r.get(18)?;
            let cache_hits: i64 = r.get(19)?;
            let out_tokens: Option<i64> = r.get(20)?;

            let ratio = |num: i64, den: i64| -> Option<f32> {
                if den > 0 {
                    Some(num as f32 / den as f32)
                } else {
                    None
                }
            };

            // Fit reported = overhead + expansion * estimated by least squares.
            //
            // Two terms rather than one because the estimator's residual is dominated by
            // a fixed per-request cost, so a single ratio fitted on small requests is
            // badly wrong on large ones and vice versa (see `Measured`).
            //
            // Refuses to fit unless the observed request sizes actually *span* a range:
            // a line through tightly clustered points has an arbitrary slope, and a
            // confident-looking wrong slope is worse than admitting there is no fit yet.
            // In that case it reports the ratio of totals and no overhead term, which is
            // the honest degenerate answer.
            let (expansion, overhead) = {
                let n = fit_n as f64;
                let sx = est_in as f64;
                let sy = rep_in as f64;
                let spans = matches!(
                    (fit_minx, fit_maxx),
                    (Some(lo), Some(hi)) if lo > 0 && hi >= lo * 4
                );
                let denom = n * fit_sxx - sx * sx;

                if fit_n < 3 || !spans || denom.abs() < f64::EPSILON {
                    (ratio(rep_in, est_in), None)
                } else {
                    let slope = (n * fit_sxy - sx * sy) / denom;
                    let intercept = (sy - slope * sx) / n;
                    if slope <= 0.0 {
                        // A model cannot charge fewer tokens for more content. Reject the
                        // fit rather than propagate a nonsensical slope into preflight.
                        (ratio(rep_in, est_in), None)
                    } else {
                        // Overhead is clamped at zero: a negative fixed cost is not a
                        // thing, and letting it through would understate small requests.
                        (Some(slope as f32), Some(intercept.max(0.0) as f32))
                    }
                }
            };

            Ok((
                ModelId::new(model),
                Measured {
                    samples: samples as u64,
                    latency_p50_ms: mean_latency.map(|v| v as u32),
                    // A true p95 needs a window function; the max over successful
                    // requests is a deliberately conservative stand-in, and calling it
                    // p95 would overstate what was computed.
                    latency_p95_ms: max_latency.map(|v| v as u32),
                    throughput_tok_s: match (out_tokens, mean_latency) {
                        (Some(tok), Some(ms)) if ms > 0.0 && samples > 0 => {
                            Some((tok as f32 / samples as f32) / (ms as f32 / 1000.0))
                        }
                        _ => None,
                    },
                    tokenizer_expansion: expansion,
                    overhead_tokens: overhead,
                    cache_read_rate: ratio(cache_hits, cache_samples),
                    reliability: Reliability {
                        // Of the tool calls this model emitted, the fraction a harness could
                        // not execute. `None` with no tool calls observed — a model that has never
                        // been asked to call a tool has not demonstrated it cannot.
                        tool_call_malform_rate: ratio(malformed, tool_calls),
                        // Unlike malformation, the denominator is responses with an observed tool
                        // opportunity, not emitted calls. This remains descriptive and does not
                        // enter `predicted_capability` or otherwise label prose as failure.
                        tool_decline_rate: ratio(tool_declines, tool_opportunities),
                        json_schema_violation_rate: None,
                        error_rate: ratio(errors, answered),
                        throttle_rate: ratio(throttles, answered),
                    },
                    success_by_class: Vec::new(),
                    // Not derivable from traces: a request that carried no tools says nothing about
                    // whether tools would have been accepted. The value comes from `catalog::probe`,
                    // and the merge must preserve it rather than let this `None` overwrite it.
                    supports_tools: None,
                },
            ))
        })?;

        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Error::from)
    }

    /// The cache-preservation alarm.
    ///
    /// Counts requests that *should* have read their prefix from the upstream cache
    /// against those that actually did. A collapse here is the signal that coderoute broke
    /// prefix stability — most likely through non-deterministic translation, which produces
    /// no error anywhere and costs 4.0x on the turn it happens
    /// (`docs/cache-economics.md`).
    ///
    /// `eligible` is deliberately narrow. It counts only requests whose `expected_cache_read`
    /// was recorded true at decision time: a recognised continuation, on a model declaring
    /// cache support, with a prefix above that model's minimum. Widening it would peg the
    /// alarm at 100% on subscription upstreams with no prompt cache at all, which is exactly
    /// how the billing alarm became noise in M2 before `CostBasis` existed.
    pub fn cache_alarm(&self) -> Result<CacheAlarm> {
        let mut stmt = self.conn.prepare(
            r#"
            SELECT COUNT(*) AS eligible,
                   -- NULL counts as a miss: the upstream answered without reporting any
                   -- cache read, which for an eligible request is the failure being
                   -- looked for, not an absence of data.
                   SUM(CASE WHEN COALESCE(cache_read_tokens, 0) = 0 THEN 1 ELSE 0 END)
                       AS missed,
                   SUM(COALESCE(cache_read_tokens, 0)) AS tokens_read
              FROM decisions
             WHERE expected_cache_read = 1
               AND upstream_status = 200
            "#,
        )?;
        let row = stmt.query_row([], |r| {
            Ok(CacheAlarm {
                eligible: r.get::<_, i64>(0)? as u64,
                missed: r.get::<_, Option<i64>>(1)?.unwrap_or(0) as u64,
                tokens_read: r.get::<_, Option<i64>>(2)?.unwrap_or(0) as u64,
            })
        })?;
        Ok(row)
    }

    pub fn decision_count(&self) -> Result<u64> {
        let n: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM decisions", [], |r| r.get(0))?;
        Ok(n as u64)
    }

    /// How many outcomes have been recorded.
    ///
    /// The change probe for periodic re-learning: recomputing every posterior on a timer would cost a
    /// full scan whether or not anything happened, and most intervals on most deployments nothing has.
    /// A `COUNT(*)` on an indexed table is cheap enough to run every interval forever.
    ///
    /// A count rather than `MAX(reported_at)` because outcomes can arrive with an earlier timestamp than
    /// one already stored — a bench rig backfilling, or two instances with unsynchronised clocks — and a
    /// high-water mark would miss those silently. A count cannot go backwards.
    pub fn outcome_count(&self) -> Result<u64> {
        let n: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM outcomes", [], |r| r.get(0))?;
        Ok(n as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use coderoute_core::{
        Candidate, CostBasis, Decision, ModelId, PrefixHash, RejectReason, SessionKey,
        decision::PolicySource,
    };

    fn decision(id: &str, tenant: &str, cost: Option<f64>, cache_read: Option<u32>) -> Decision {
        Decision {
            request_id: RequestId::new(id),
            session: SessionKey::new(
                TenantId::new(tenant),
                PrefixHash::of(b"preamble"),
                PrefixHash::of(b"anchor"),
            ),
            chosen: ModelId::new("openrouter:vendor/model"),
            candidates: vec![
                Candidate::feasible(ModelId::new("openrouter:vendor/model"), 0.01, 0.9),
                Candidate::rejected(ModelId::new("small"), RejectReason::NotInTenantAllowlist),
            ],
            rationale: "cheapest feasible".into(),
            estimated_input_tokens: 1_000,
            switch: None,
            predicted_cost_usd: 0.01,
            predicted_latency_ms: 1_000,
            predicted_success: 0.9,
            actual_cost_usd: cost,
            actual_latency_ms: None,
            cache_read_tokens: cache_read,
            cache_write_tokens: None,
            expected_cache_read: false,
            policy: PolicySource::Rules,
            cost_basis: CostBasis::Metered,
            byte_preserving: true,
        }
    }

    #[test]
    fn decisions_round_trip_with_their_full_candidate_set() {
        let s = TraceStore::in_memory().unwrap();
        let d = decision("r1", "t1", None, None);
        s.insert_decision(&d, "2026-08-03T00:00:00Z").unwrap();

        let back = s.get_decision(&RequestId::new("r1")).unwrap().unwrap();
        assert_eq!(back.chosen, d.chosen);
        assert_eq!(
            back.candidates.len(),
            2,
            "rejected candidates must survive the round trip — they are the \
             explanation and the training signal"
        );
        assert_eq!(
            back.candidates[1].rejected,
            Some(RejectReason::NotInTenantAllowlist)
        );
    }

    #[test]
    fn outcomes_attach_to_an_existing_decision() {
        let s = TraceStore::in_memory().unwrap();
        s.insert_decision(&decision("r1", "t1", None, None), "2026-08-03T00:00:00Z")
            .unwrap();
        s.record_outcome(
            &RequestId::new("r1"),
            &Outcome {
                cost_usd: Some(0.02),
                latency_ms: Some(1_500),
                cache_read_tokens: Some(14_000),
                cache_write_tokens: Some(0),
                ..Default::default()
            },
        )
        .unwrap();

        let back = s.get_decision(&RequestId::new("r1")).unwrap().unwrap();
        // `detail` is the insert-time snapshot; the columns carry the outcome.
        assert!(back.actual_cost_usd.is_none());
        assert_eq!(
            s.tenant_cost_usd(&TenantId::new("t1"), "2026-08-01", "2026-09-01")
                .unwrap(),
            0.02
        );
    }

    #[test]
    fn billing_is_scoped_to_one_tenant() {
        let s = TraceStore::in_memory().unwrap();
        for (id, tenant, cost) in [("a", "t1", 0.10), ("b", "t2", 0.99), ("c", "t1", 0.05)] {
            s.insert_decision(
                &decision(id, tenant, Some(cost), None),
                "2026-08-03T00:00:00Z",
            )
            .unwrap();
        }
        let t1 = s
            .tenant_cost_usd(&TenantId::new("t1"), "2026-08-01", "2026-09-01")
            .unwrap();
        assert!(
            (t1 - 0.15).abs() < 1e-9,
            "one tenant must never be billed for another's spend, got {t1}"
        );
    }

    #[test]
    fn spend_outside_the_window_is_excluded() {
        let s = TraceStore::in_memory().unwrap();
        s.insert_decision(
            &decision("old", "t1", Some(5.0), None),
            "2026-07-01T00:00:00Z",
        )
        .unwrap();
        s.insert_decision(
            &decision("new", "t1", Some(1.0), None),
            "2026-08-03T00:00:00Z",
        )
        .unwrap();
        let billed = s
            .tenant_cost_usd(&TenantId::new("t1"), "2026-08-01", "2026-09-01")
            .unwrap();
        assert_eq!(billed, 1.0);
    }

    #[test]
    fn unreconciled_requests_are_countable() {
        let s = TraceStore::in_memory().unwrap();
        s.insert_decision(
            &decision("a", "t1", Some(0.1), None),
            "2026-08-03T00:00:00Z",
        )
        .unwrap();
        s.insert_decision(&decision("b", "t1", None, None), "2026-08-03T00:00:00Z")
            .unwrap();
        assert_eq!(
            s.unreconciled_count(&TenantId::new("t1")).unwrap(),
            1,
            "unattributable spend must be visible, not silently absorbed"
        );
    }

    #[test]
    fn subscription_routes_do_not_trip_the_billing_alarm() {
        // A subscription upstream publishes no per-token rate, so a missing USD
        // figure is correct rather than a gap. Counting those would peg the alarm at
        // 100% and make it meaningless — which is exactly what happened on the first
        // real run before this filter existed.
        let s = TraceStore::in_memory().unwrap();

        let mut sub = decision("sub", "t1", None, None);
        sub.cost_basis = CostBasis::Subscription;
        s.insert_decision(&sub, "2026-08-03T00:00:00Z").unwrap();

        let mut metered = decision("met", "t1", None, None);
        metered.cost_basis = CostBasis::Metered;
        s.insert_decision(&metered, "2026-08-03T00:00:00Z").unwrap();

        assert_eq!(
            s.unreconciled_count(&TenantId::new("t1")).unwrap(),
            1,
            "only the metered route is genuinely unattributed"
        );

        let breakdown = s.cost_basis_breakdown(&TenantId::new("t1")).unwrap();
        assert_eq!(
            breakdown,
            vec![("metered".to_owned(), 1), ("subscription".to_owned(), 1)]
        );
    }

    #[test]
    fn cache_read_rate_distinguishes_unmeasured_from_zero() {
        let s = TraceStore::in_memory().unwrap();
        assert_eq!(
            s.cache_read_rate("openrouter:vendor/model").unwrap(),
            None,
            "no samples must report unmeasured, not a 0% hit rate"
        );

        s.insert_decision(
            &decision("a", "t1", None, Some(14_000)),
            "2026-08-03T00:00:00Z",
        )
        .unwrap();
        s.insert_decision(&decision("b", "t1", None, Some(0)), "2026-08-03T00:00:00Z")
            .unwrap();

        let rate = s
            .cache_read_rate("openrouter:vendor/model")
            .unwrap()
            .unwrap();
        assert!((rate - 0.5).abs() < 1e-6, "got {rate}");
    }

    #[test]
    fn clustered_request_sizes_yield_a_ratio_and_no_overhead_term() {
        // Every estimate here is 1,000 tokens, so the samples carry no information about
        // how cost scales with size. A least-squares line through them would have an
        // arbitrary slope that merely *looks* authoritative, so the fit is refused and
        // the ratio of totals reported instead — with `overhead_tokens: None` saying
        // plainly that the additive term is unknown.
        let s = TraceStore::in_memory().unwrap();
        for (id, reported) in [("a", 1_400u32), ("b", 1_600), ("c", 1_500)] {
            let mut d = decision(id, "t1", None, None);
            d.estimated_input_tokens = 1_000;
            s.insert_decision(&d, "2026-08-04T00:00:00Z").unwrap();
            s.record_outcome(
                &RequestId::new(id),
                &Outcome {
                    latency_ms: Some(1_000),
                    reported_input_tokens: Some(reported),
                    reported_output_tokens: Some(50),
                    upstream_status: Some(200),
                    ..Default::default()
                },
            )
            .unwrap();
        }

        let stats = s.measured_stats(1).unwrap();
        assert_eq!(stats.len(), 1);
        let (_, m) = &stats[0];
        assert_eq!(m.samples, 3);
        let expansion = m.tokenizer_expansion.unwrap();
        assert!((expansion - 1.5).abs() < 0.01, "got {expansion}");
        assert_eq!(
            m.overhead_tokens, None,
            "no spread in request size means the additive term is not identifiable"
        );
        assert_eq!(m.latency_p50_ms, Some(1_000));
    }

    #[test]
    fn a_model_below_the_sample_floor_is_not_reported() {
        // One throttled request would otherwise peg a model's error rate at 100% and
        // route every subsequent request away from it.
        let s = TraceStore::in_memory().unwrap();
        s.insert_decision(&decision("a", "t1", None, None), "2026-08-04T00:00:00Z")
            .unwrap();
        assert!(s.measured_stats(3).unwrap().is_empty());
        assert_eq!(s.measured_stats(1).unwrap().len(), 1);
    }

    #[test]
    fn throttles_and_errors_are_counted_separately() {
        // A 429 is a pool condition; a 500 is a fault. Conflating them routes traffic
        // away from a working model because the shared credential was busy.
        let s = TraceStore::in_memory().unwrap();
        for (id, status) in [("a", 200u16), ("b", 429), ("c", 500), ("d", 200)] {
            s.insert_decision(&decision(id, "t1", None, None), "2026-08-04T00:00:00Z")
                .unwrap();
            s.record_outcome(
                &RequestId::new(id),
                &Outcome {
                    latency_ms: Some(100),
                    upstream_status: Some(status),
                    ..Default::default()
                },
            )
            .unwrap();
        }
        let (_, m) = &s.measured_stats(1).unwrap()[0];
        assert_eq!(m.reliability.throttle_rate, Some(0.25));
        assert_eq!(m.reliability.error_rate, Some(0.25));
    }

    #[test]
    fn tool_decline_rate_uses_only_observed_tool_opportunities() {
        let s = TraceStore::in_memory().unwrap();
        // One decline, one accepted tool opportunity, and one ordinary tool-free turn. The third
        // row must remain NULL and stay out of the denominator; counting it would turn 1/2 into 1/3
        // and make the rate depend on how much unrelated chat a model happened to serve.
        for (id, declined, calls) in [
            ("declined", Some(true), Some(0)),
            ("called", Some(false), Some(1)),
            ("no-tools", None, None),
        ] {
            s.insert_decision(&decision(id, "t1", None, None), "2026-08-04T00:00:00Z")
                .unwrap();
            s.record_outcome(
                &RequestId::new(id),
                &Outcome {
                    upstream_status: Some(200),
                    tool_calls: calls,
                    malformed_tool_calls: calls.map(|_| 0),
                    declined_tools: declined,
                    ..Default::default()
                },
            )
            .unwrap();
        }

        let (_, measured) = &s.measured_stats(1).unwrap()[0];
        assert_eq!(measured.reliability.tool_decline_rate, Some(0.5));
        assert_eq!(measured.reliability.tool_call_malform_rate, Some(0.0));
    }

    #[test]
    fn latency_ignores_rejected_requests() {
        // A 429 refused in 5ms would otherwise make a model look instant.
        let s = TraceStore::in_memory().unwrap();
        for (id, status, ms) in [("fast429", 429u16, 5u32), ("real", 200, 20_000)] {
            s.insert_decision(&decision(id, "t1", None, None), "2026-08-04T00:00:00Z")
                .unwrap();
            s.record_outcome(
                &RequestId::new(id),
                &Outcome {
                    latency_ms: Some(ms),
                    upstream_status: Some(status),
                    ..Default::default()
                },
            )
            .unwrap();
        }
        let (_, m) = &s.measured_stats(1).unwrap()[0];
        assert_eq!(
            m.latency_p50_ms,
            Some(20_000),
            "only the request that actually ran informs latency"
        );
    }

    #[test]
    fn unmeasured_fields_stay_none_rather_than_zero() {
        // Absent and zero lead to opposite conclusions, so they must not collapse.
        let s = TraceStore::in_memory().unwrap();
        for id in ["a", "b", "c"] {
            s.insert_decision(&decision(id, "t1", None, None), "2026-08-04T00:00:00Z")
                .unwrap();
        }
        let (_, m) = &s.measured_stats(1).unwrap()[0];
        assert!(m.latency_p50_ms.is_none(), "no answered request");
        assert!(m.tokenizer_expansion.is_none(), "no reported tokens");
        assert!(m.cache_read_rate.is_none(), "no cache samples");
        assert!(m.reliability.error_rate.is_none(), "no statuses");
        assert!(
            m.reliability.tool_decline_rate.is_none(),
            "no tools-offered responses"
        );
    }

    #[test]
    fn reinserting_a_request_id_replaces_rather_than_duplicating() {
        let s = TraceStore::in_memory().unwrap();
        s.insert_decision(&decision("r1", "t1", None, None), "2026-08-03T00:00:00Z")
            .unwrap();
        s.insert_decision(&decision("r1", "t1", None, None), "2026-08-03T00:00:01Z")
            .unwrap();
        assert_eq!(
            s.decision_count().unwrap(),
            1,
            "a retry must not double-bill"
        );
    }

    /// Record one request whose preflight estimate and upstream-reported figure are both
    /// known, so a fit can be exercised end to end.
    fn observe(s: &TraceStore, id: &str, estimated: u32, reported: u32) {
        let mut d = decision(id, "t1", None, None);
        d.estimated_input_tokens = estimated;
        s.insert_decision(&d, "2026-08-04T00:00:00Z").unwrap();
        s.record_outcome(
            &RequestId::new(id),
            &Outcome {
                latency_ms: Some(1_000),
                reported_input_tokens: Some(reported),
                reported_output_tokens: Some(50),
                upstream_status: Some(200),
                ..Default::default()
            },
        )
        .unwrap();
    }

    #[test]
    fn a_fixed_per_request_overhead_is_recovered_separately_from_expansion() {
        // The finding this two-term fit exists for. Requests spanning three orders of
        // magnitude, each charged `250 + 1.0 x`. A single ratio would report 13.5x here
        // — dominated by the smallest request, and wrong by an order of magnitude on the
        // largest. The line recovers both terms.
        let s = TraceStore::in_memory().unwrap();
        for (i, est) in [20u32, 200, 2_000, 20_000].iter().enumerate() {
            observe(&s, &format!("r{i}"), *est, 250 + *est);
        }

        let (_, m) = &s.measured_stats(1).unwrap()[0];
        let k = m.tokenizer_expansion.unwrap();
        let overhead = m.overhead_tokens.unwrap();
        assert!((k - 1.0).abs() < 0.05, "expansion should be ~1.0, got {k}");
        assert!(
            (overhead - 250.0).abs() < 15.0,
            "overhead should be ~250, got {overhead}"
        );
    }

    #[test]
    fn the_two_term_fit_beats_a_ratio_at_both_ends() {
        // The concrete claim: correcting with the fitted pair is accurate across the
        // whole size range, where any single scalar is accurate at one end only.
        let s = TraceStore::in_memory().unwrap();
        let truth = |est: u32| 250 + est;
        for (i, est) in [20u32, 200, 2_000, 20_000].iter().enumerate() {
            observe(&s, &format!("r{i}"), *est, truth(*est));
        }
        let (_, m) = &s.measured_stats(1).unwrap()[0];

        // The ratio-of-totals a single-scalar correction would have used.
        let ratio = f64::from(
            [20u32, 200, 2_000, 20_000]
                .iter()
                .map(|e| truth(*e))
                .sum::<u32>(),
        ) / f64::from([20u32, 200, 2_000, 20_000].iter().sum::<u32>());

        for est in [20u32, 20_000] {
            let fitted = f64::from(est) * f64::from(m.tokenizer_expansion.unwrap())
                + f64::from(m.overhead_tokens.unwrap());
            let scalar = f64::from(est) * ratio;
            let actual = f64::from(truth(est));
            assert!(
                (fitted - actual).abs() < (scalar - actual).abs(),
                "at est={est}: fitted {fitted:.0} should beat scalar {scalar:.0} \
                 against actual {actual:.0}"
            );
        }
    }

    #[test]
    fn a_nonsensical_downward_slope_is_rejected() {
        // Larger requests charged *fewer* tokens cannot be real — it is noise, or a
        // mislabelled trace. Propagating a negative slope into preflight would make big
        // requests look small and route them to models that cannot hold them.
        let s = TraceStore::in_memory().unwrap();
        observe(&s, "a", 100, 900);
        observe(&s, "b", 1_000, 600);
        observe(&s, "c", 10_000, 300);

        let (_, m) = &s.measured_stats(1).unwrap()[0];
        assert_eq!(
            m.overhead_tokens, None,
            "a downward fit must be refused, not published"
        );
        assert!(
            m.tokenizer_expansion.unwrap() > 0.0,
            "the fallback ratio is still positive"
        );
    }

    #[test]
    fn two_samples_are_not_enough_to_fit_a_line() {
        // Two points define a line exactly, with zero residual and no evidence it
        // generalises. Requiring a third is what makes the fit a measurement rather
        // than an interpolation.
        let s = TraceStore::in_memory().unwrap();
        observe(&s, "a", 100, 350);
        observe(&s, "b", 10_000, 10_250);

        let (_, m) = &s.measured_stats(1).unwrap()[0];
        assert_eq!(m.overhead_tokens, None);
    }

    /// Record one decision with an outcome, for alarm tests.
    fn observed(s: &TraceStore, id: &str, expected: bool, cache_read: Option<u32>, status: u16) {
        let mut d = decision(id, "t1", None, None);
        d.expected_cache_read = expected;
        s.insert_decision(&d, "2026-08-04T00:00:00Z").unwrap();
        s.record_outcome(
            &RequestId::new(id),
            &Outcome {
                latency_ms: Some(500),
                cache_read_tokens: cache_read,
                upstream_status: Some(status),
                ..Default::default()
            },
        )
        .unwrap();
    }

    #[test]
    fn the_cache_alarm_is_inert_when_nothing_was_cacheable() {
        // The state the service is actually in today: every catalogue model is a
        // subscription route with no declared prompt cache. The alarm must report "not
        // applicable", never a reassuring 0%.
        let s = TraceStore::in_memory().unwrap();
        for i in 0..5 {
            observed(&s, &format!("r{i}"), false, None, 200);
        }

        let alarm = s.cache_alarm().unwrap();
        assert_eq!(alarm.eligible, 0);
        assert_eq!(
            alarm.miss_rate(),
            None,
            "no cache-capable traffic must not render as a healthy hit rate"
        );
        assert!(
            !alarm.fires(0.5, 1),
            "an alarm with nothing to measure must not fire"
        );
    }

    #[test]
    fn the_cache_alarm_catches_a_broken_prefix() {
        // The failure it exists for: requests that should have read a cached prefix and
        // read nothing. That is what non-deterministic translation looks like from the
        // outside — no error, just a cache that never warms.
        let s = TraceStore::in_memory().unwrap();
        observed(&s, "hit", true, Some(37_805), 200);
        for i in 0..4 {
            observed(&s, &format!("miss{i}"), true, Some(0), 200);
        }

        let alarm = s.cache_alarm().unwrap();
        assert_eq!(alarm.eligible, 5);
        assert_eq!(alarm.missed, 4);
        assert_eq!(alarm.tokens_read, 37_805);
        assert!((alarm.miss_rate().unwrap() - 0.8).abs() < 1e-9);
        assert!(alarm.fires(0.5, 3), "80% miss rate must fire");
    }

    #[test]
    fn an_absent_cache_figure_counts_as_a_miss() {
        // NULL is not "no data" here. The upstream answered 200 and reported no cache
        // read, which for an eligible request is precisely the failure being looked for.
        // Treating it as unmeasured would let the alarm be silenced by a provider that
        // simply stops reporting the field.
        let s = TraceStore::in_memory().unwrap();
        observed(&s, "null", true, None, 200);
        let alarm = s.cache_alarm().unwrap();
        assert_eq!((alarm.eligible, alarm.missed), (1, 1));
    }

    #[test]
    fn throttled_requests_are_excluded_from_the_cache_alarm() {
        // A 429 never reached the model, so it could not have read a cache. Counting it
        // would make upstream rate limiting look like a coderoute regression — and on
        // Ollama Cloud, which throttles routinely, that would dominate the metric.
        let s = TraceStore::in_memory().unwrap();
        observed(&s, "ok", true, Some(1_000), 200);
        observed(&s, "throttled", true, None, 429);
        observed(&s, "erred", true, None, 500);

        let alarm = s.cache_alarm().unwrap();
        assert_eq!(alarm.eligible, 1, "only the answered request is eligible");
        assert_eq!(alarm.missed, 0);
    }

    #[test]
    fn the_alarm_needs_a_minimum_sample_before_firing() {
        // One miss is a coincidence. A gate that fires on coincidences gets switched off.
        let s = TraceStore::in_memory().unwrap();
        observed(&s, "one", true, Some(0), 200);
        let alarm = s.cache_alarm().unwrap();
        assert_eq!(alarm.miss_rate(), Some(1.0));
        assert!(
            !alarm.fires(0.5, 10),
            "below the sample floor it must stay quiet"
        );
        assert!(alarm.fires(0.5, 1), "at the floor it must fire");
    }

    #[test]
    fn an_older_database_gains_the_columns_it_is_missing() {
        // The bug this guards: `CREATE TABLE IF NOT EXISTS` is a no-op on an existing
        // database, so every column added after the table shipped reached fresh installs
        // only. Existing databases then failed at query time with "no such column", far
        // from the cause — which is exactly how this was found, running the new cache alarm
        // against a trace file written an hour earlier.
        let dir = std::env::temp_dir().join(format!("coderoute-migrate-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("old.sqlite");
        let _ = std::fs::remove_file(&path);

        // A database as it looked before any of the later columns existed.
        {
            let conn = Connection::open(&path).unwrap();
            conn.execute_batch(
                r#"
                CREATE TABLE decisions (
                    request_id           TEXT PRIMARY KEY,
                    tenant               TEXT NOT NULL,
                    session_key          TEXT NOT NULL,
                    chosen_model         TEXT NOT NULL,
                    policy               TEXT NOT NULL,
                    byte_preserving      INTEGER NOT NULL,
                    predicted_cost_usd   REAL NOT NULL,
                    predicted_latency_ms INTEGER NOT NULL,
                    predicted_success    REAL NOT NULL,
                    actual_cost_usd      REAL,
                    actual_latency_ms    INTEGER,
                    cache_read_tokens    INTEGER,
                    cache_write_tokens   INTEGER,
                    switched             INTEGER,
                    created_at           TEXT NOT NULL,
                    detail               TEXT NOT NULL
                );
                INSERT INTO decisions VALUES
                    ('old1','t1','t1/a/b','m','Rules',1,0.0,0,1.0,
                     NULL,NULL,NULL,NULL,NULL,'2026-08-01T00:00:00Z','{}');
                "#,
            )
            .unwrap();
        }

        // Opening it must migrate rather than fail, and must not lose the existing row.
        let store = TraceStore::open(&path).unwrap();
        assert_eq!(
            store.decision_count().unwrap(),
            1,
            "the old row must survive"
        );

        // Every query added since must now work against it.
        let alarm = store.cache_alarm().unwrap();
        assert_eq!(alarm.eligible, 0);
        assert!(store.measured_stats(1).is_ok());
        assert!(store.agreement(1).is_ok());

        // And migrating twice must be a no-op rather than an error.
        drop(store);
        let again = TraceStore::open(&path).unwrap();
        assert_eq!(again.decision_count().unwrap(), 1);

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
    }
}
