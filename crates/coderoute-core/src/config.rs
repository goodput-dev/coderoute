//! Configuration, loaded from `coderoute.toml` with environment overrides.
//!
//! Two conventions throughout:
//!
//! * **API keys are never values in this file** — only the *name* of the
//!   environment variable holding them. A config file is something people paste
//!   into issues.
//! * **Behaviour-changing features default to off or to shadow mode.** Cache
//!   serving and loop interruption can each corrupt a run, so they must be
//!   switched on deliberately rather than inherited from a default.

use std::{collections::BTreeMap, path::PathBuf};

use serde::{Deserialize, Serialize};

use crate::{error::Error, model::Upstream};

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    #[serde(default)]
    pub server: ServerConfig,
    #[serde(default)]
    pub deployment: DeploymentConfig,
    /// Defaults to both vendors, so an omitted section is a working config
    /// rather than one that fails validation with "no upstreams".
    #[serde(default = "default_upstreams")]
    pub upstreams: BTreeMap<String, UpstreamConfig>,
    #[serde(default)]
    pub catalog: CatalogConfig,
    #[serde(default)]
    pub router: RouterConfig,
    #[serde(default)]
    pub cache: CacheConfig,
    #[serde(default)]
    pub loop_detector: LoopConfig,
    #[serde(default)]
    pub admission: AdmissionConfig,
    #[serde(default)]
    pub metrics: MetricsConfig,
    #[serde(default)]
    pub capture: CaptureConfig,
    #[serde(default)]
    pub store: StoreConfig,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            server: ServerConfig::default(),
            deployment: DeploymentConfig::default(),
            upstreams: default_upstreams(),
            catalog: CatalogConfig::default(),
            router: RouterConfig::default(),
            cache: CacheConfig::default(),
            loop_detector: LoopConfig::default(),
            admission: AdmissionConfig::default(),
            metrics: MetricsConfig::default(),
            capture: CaptureConfig::default(),
            store: StoreConfig::default(),
        }
    }
}

impl Config {
    pub fn from_toml(s: &str) -> Result<Self, Error> {
        toml::from_str(s).map_err(|e| Error::Config(e.to_string()))
    }

    pub fn load(path: &std::path::Path) -> Result<Self, Error> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| Error::Config(format!("{}: {e}", path.display())))?;
        let cfg = Self::from_toml(&text)?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Reject configurations that are internally inconsistent.
    ///
    /// Cheap to run at startup and far better than discovering the problem on
    /// the first request — or, worse, in a metric weeks later.
    pub fn validate(&self) -> Result<(), Error> {
        if self.upstreams.is_empty() {
            return Err(Error::Config("no upstreams configured".into()));
        }
        for (name, up) in &self.upstreams {
            if up.base_url.is_empty() {
                return Err(Error::Config(format!("upstream `{name}` has no base_url")));
            }
            if up.api_key_env.is_empty() {
                return Err(Error::Config(format!(
                    "upstream `{name}` has no api_key_env (keys are referenced by \
                     env var name, never inlined)"
                )));
            }
        }
        if !(0.0..=1.0).contains(&self.router.health_floor) {
            return Err(Error::Config(format!(
                "router.health_floor must be in [0,1], got {}",
                self.router.health_floor
            )));
        }
        if self.router.policy == RouterPolicy::Gbdt {
            return Err(Error::Config(
                "router.policy = \"gbdt\" requires a trained artifact, but artifact loading is not implemented; use \"rules\" or \"ucb\""
                    .into(),
            ));
        }
        if self.cache.serve && self.cache.shadow {
            return Err(Error::Config(
                "cache.serve and cache.shadow are mutually exclusive: shadow mode \
                 scores hits without serving them"
                    .into(),
            ));
        }
        if self.admission.enforce && self.admission.shadow {
            return Err(Error::Config(
                "admission.enforce and admission.shadow are mutually exclusive: shadow \
                 exists to measure what enforcement would refuse, so doing both makes the \
                 measurement meaningless"
                    .into(),
            ));
        }
        if self.loop_detector.interrupt && self.loop_detector.shadow {
            return Err(Error::Config(
                "loop_detector.interrupt and loop_detector.shadow are mutually \
                 exclusive"
                    .into(),
            ));
        }
        Ok(())
    }

    pub fn upstream(&self, up: Upstream) -> Option<&UpstreamConfig> {
        self.upstreams.get(up.as_str())
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ServerConfig {
    pub bind: String,
    /// Name of the env var holding the bearer token accepted on ingress while
    /// running single-tenant. Replaced by per-tenant issued keys in the
    /// multi-tenant build.
    pub auth_token_env: String,
    /// Largest request body accepted, in bytes. Agent requests are genuinely
    /// large — a 1M-token context is tens of megabytes.
    pub max_body_bytes: usize,
    pub request_timeout_secs: u64,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            bind: "127.0.0.1:8787".into(),
            auth_token_env: "CODEROUTE_API_KEY".into(),
            max_body_bytes: 64 * 1024 * 1024,
            request_timeout_secs: 1_800,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DeploymentMode {
    /// One process: in-process session state, SQLite traces. What the eval rig
    /// runs against.
    #[default]
    SingleNode,
    /// Many processes: shared session state and durable traces, so prefix-chain
    /// session identity survives without the load balancer inspecting bodies.
    Clustered,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DeploymentConfig {
    #[serde(default)]
    pub mode: DeploymentMode,
    /// Shared session-state URL. Required in `clustered` mode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_store_url: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct UpstreamConfig {
    /// Whether this upstream's **catalogue** can be read without a credential.
    ///
    /// Distinct from inference, which always needs one. OpenRouter publishes
    /// `GET /api/v1/models` — 338 models with per-token prices *and* per-model
    /// `input_cache_read` / `input_cache_write` rates — to anyone. Ollama Cloud's model list is
    /// account-scoped and does not.
    ///
    /// Defaults to `false` so a new upstream fails safe: skipping a catalogue is a degraded
    /// table, whereas sending an unauthenticated request to an upstream that wanted a key is a
    /// confusing 401 in a log nobody is reading.
    ///
    /// This mattered more than it looks. Treating the whole upstream as credential-blocked meant
    /// the catalogue carried **no priced models at all**, so `E[cost | m]` was undefined for every
    /// routing decision, the switch arithmetic returned "no priced comparison was possible" on
    /// every session, and the cost-optimisation the router exists for could not run.
    #[serde(default)]
    pub catalogue_public: bool,
    pub base_url: String,
    /// Env var holding the credential. Never the credential itself.
    pub api_key_env: String,
    /// Secondary base URL for a different wire shape on the same vendor.
    ///
    /// Exists for Ollama Cloud: keys authenticate against
    /// `ollama.com/v1/chat/completions`, while the `api.ollama.com` host accepts
    /// only the native `/api/chat` endpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native_fallback_url: Option<String>,
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Requests per minute this pooled credential may issue. Fair-share
    /// admission divides this across tenants.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rpm_limit: Option<u32>,
}

fn default_upstreams() -> BTreeMap<String, UpstreamConfig> {
    let mut m = BTreeMap::new();
    m.insert(
        "openrouter".to_owned(),
        UpstreamConfig {
            base_url: "https://openrouter.ai/api/v1".into(),
            api_key_env: "OPENROUTER_API_KEY".into(),
            native_fallback_url: None,
            enabled: true,
            // `GET /api/v1/models` is public: prices and per-model cache rates, no credential.
            catalogue_public: true,
            rpm_limit: None,
        },
    );
    m.insert(
        "ollama_cloud".to_owned(),
        UpstreamConfig {
            base_url: "https://ollama.com/v1".into(),
            api_key_env: "OLLAMA_API_KEY".into(),
            native_fallback_url: Some("https://api.ollama.com".into()),
            enabled: true,
            // Ollama Cloud's model list is account-scoped.
            catalogue_public: false,
            rpm_limit: None,
        },
    );
    m.insert(
        "hetzner".to_owned(),
        UpstreamConfig {
            base_url: "https://inference.hetzner.com/api/v1".into(),
            api_key_env: "HETZNER_API_KEY".into(),
            native_fallback_url: None,
            enabled: true,
            catalogue_public: false,
            rpm_limit: None,
        },
    );
    m
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CatalogConfig {
    /// How long a fetched catalogue stays fresh.
    pub refresh_secs: u64,
    /// Curated facts no upstream API exposes: data policy, cache parameters,
    /// reliability grades.
    pub overlay_path: PathBuf,
    /// Serve a stale cached catalogue when a refresh fails, rather than failing
    /// requests. A stale price is far better than an outage.
    pub serve_stale_on_error: bool,
}

impl Default for CatalogConfig {
    fn default() -> Self {
        Self {
            refresh_secs: 3_600,
            overlay_path: PathBuf::from("models.overlay.toml"),
            serve_stale_on_error: true,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RouterPolicy {
    /// Hand-written rules, plus whatever has been learned. Greedy: always the best-known model.
    ///
    /// The default, and honestly so. It used to be `Bandit`, whose doc claimed a bandit "is never worse
    /// than the prior it starts from" — which is false (exploration is worse in the short run by
    /// construction, that is the trade) and, more to the point, **nothing implemented it**. The router
    /// never read this field at all, so the default advertised behaviour that did not exist.
    #[default]
    Rules,
    /// Upper Confidence Bound over feasible models: `argmax(rate + c·√(ln N / n))`.
    ///
    /// Explores in proportion to how *uncertain* an arm is, not how bad it looks — a model at 0/50 has a
    /// tight interval and is essentially never chosen, while one with three observations is. Exploration
    /// narrows on its own as evidence accumulates.
    ///
    /// Chosen over Thompson sampling for one decisive reason: it is deterministic. The standing rule in
    /// this codebase, written into every tie-break, is that a router picking differently on identical
    /// input cannot be debugged. Thompson sampling needs a seeded RNG and the draw recorded on every
    /// decision to be auditable at all; UCB needs neither.
    Ucb,
    /// Offline-trained model. Requires a trained artefact, and there is none yet.
    Gbdt,
    /// Deprecated. Accepted so existing configuration keeps parsing, and behaves as [`Self::Rules`].
    ///
    /// This was the default and nothing implemented it — the router never read the field — so a
    /// deployment setting it got greedy routing. Mapping it to `Rules` therefore preserves behaviour
    /// exactly.
    ///
    /// Mapping it to `Ucb` instead would have been worse than breaking: it would silently switch on
    /// exploration for every deployment that had asked for a bandit and never had one, changing what the
    /// router does on real traffic at the moment of an upgrade. An operator who wants exploration should
    /// have to say so.
    Bandit,
}

impl RouterPolicy {
    /// Whether this policy explores.
    ///
    /// A method rather than a `matches!` at the call site, so the deprecated alias cannot be forgotten in
    /// one branch and honoured in another.
    pub fn explores(self) -> bool {
        matches!(self, Self::Ucb)
    }

    /// Whether the configuration used a deprecated name, so startup can say so once.
    pub fn is_deprecated_alias(self) -> bool {
        matches!(self, Self::Bandit)
    }
}

/// Whether observational tool-result outcomes may influence routing.
///
/// They are collected in either mode. `Shadow` keeps them available for agreement and bias
/// measurements without changing a decision. This is the safe default because the measured channel is
/// missing-not-at-random: a model that declines to call a tool produces no tool result, so the channel
/// can make a high-decline model look much better than verifier outcomes say it is.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ImplicitOutcomePolicy {
    #[default]
    Shadow,
    /// Use implicit rates only where no verifier rate exists for the same model and class.
    Route,
}

impl ImplicitOutcomePolicy {
    pub fn routes(self) -> bool {
        matches!(self, Self::Route)
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RouterConfig {
    #[serde(default)]
    pub policy: RouterPolicy,
    /// Profile selecting feature set, loop detector, and success signal.
    #[serde(default = "default_profile")]
    pub profile: String,
    /// Observational outcomes are always recorded; this controls whether they are allowed to route.
    #[serde(default)]
    pub implicit_outcomes: ImplicitOutcomePolicy,
    /// Minimum health for a model to stay feasible.
    pub health_floor: f32,
    /// Output tokens to reserve when the client does not say.
    pub default_output_reservation: u32,
    /// Tokens assumed for provider envelope and injected markers, which never
    /// appear in the request body.
    pub provider_overhead_tokens: u32,
    /// Honour cache-driven switch hysteresis.
    ///
    /// Off means routing every step independently, which thrashes the upstream
    /// prefix cache and can cost more than a fixed model. Kept as a switch so
    /// the measurement rig can quantify exactly that.
    pub switch_hysteresis: bool,
    /// Turns a session is assumed to have left when nothing better is known.
    /// Drives whether a switch can repay itself.
    pub assumed_remaining_turns: f64,
    /// Escalations allowed per session before giving up.
    pub max_escalations_per_session: u32,
}

fn default_profile() -> String {
    "coding".to_owned()
}

impl Default for RouterConfig {
    fn default() -> Self {
        Self {
            policy: RouterPolicy::default(),
            profile: default_profile(),
            implicit_outcomes: ImplicitOutcomePolicy::default(),
            health_floor: 0.5,
            default_output_reservation: 8_192,
            provider_overhead_tokens: 512,
            switch_hysteresis: true,
            assumed_remaining_turns: 8.0,
            max_escalations_per_session: 2,
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CacheConfig {
    /// Serve responses from cache. **Off by default**: an unsafe hit returns a
    /// wrong answer, which is worse than any cost saving is worth until the
    /// trace data shows the hit criteria are sound.
    pub serve: bool,
    /// Evaluate hits and record what *would* have been served, without serving
    /// it. How the unsafe-hit rate gets measured at zero risk.
    pub shadow: bool,
    pub max_entries: usize,
    pub ttl_secs: u64,
    /// Allow semantic (embedding-similarity) candidates, not just exact and
    /// structural matches. The riskiest tier; separately switchable.
    pub semantic: bool,
    /// Cosine similarity floor for a semantic candidate to be considered.
    pub semantic_threshold: f32,
}

impl Default for CacheConfig {
    fn default() -> Self {
        Self {
            serve: false,
            shadow: true,
            max_entries: 100_000,
            ttl_secs: 3_600,
            semantic: false,
            semantic_threshold: 0.97,
        }
    }
}

/// Metrics exposition.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct MetricsConfig {
    /// Serve `GET /metrics`.
    pub enabled: bool,
    /// Label metrics with tenant identities.
    ///
    /// **Off by default.** Tenant names, request volumes and spend are customer data, and
    /// Prometheus convention is an unauthenticated scrape endpoint — a combination that would
    /// publish competitive intelligence about your customers to anyone who can reach the port.
    /// Aggregates are always served, because an operator watching for a billing gap does not
    /// need to know whose it is to know there is one.
    pub per_tenant: bool,
}

impl Default for MetricsConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            per_tenant: false,
        }
    }
}

/// Fair-share admission before egress.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AdmissionConfig {
    /// Enforce admission. **Off by default**: enabling it changes the failure mode of every
    /// request under load, so it ships measurable-first like the cache and loop detector.
    pub enforce: bool,
    /// Count what *would* have been refused, without refusing it.
    pub shadow: bool,
    /// Sustained requests per second, per tenant.
    pub tenant_rate_per_sec: f64,
    /// Burst capacity per tenant.
    ///
    /// Well above the sustained rate: an agent turn legitimately issues several tool calls
    /// together, and a tight burst would throttle ordinary behaviour.
    pub tenant_burst: f64,
    /// The pooled credential's aggregate allowance, standing in for the upstream limit.
    pub pool_rate_per_sec: f64,
    pub pool_burst: f64,
    /// Concurrent requests one tenant may hold **while others are waiting**.
    ///
    /// The reservation, and the part that actually prevents starvation — a per-tenant rate
    /// alone still lets a generous quota drain a small pool.
    pub per_tenant_concurrency: u32,
    /// Hard ceiling on requests in flight across the whole process.
    ///
    /// Backpressure, and the only figure that bounds *our* resources rather than a tenant's or a
    /// pool's. The per-tenant reservation cannot provide it: with a reservation of 8 and N tenants
    /// the global ceiling is 8N, which grows without limit as tenants are added.
    ///
    /// Each in-flight request holds a task, an upstream connection, and a 64KB streaming tail
    /// buffer. An agentic turn can legitimately run for many minutes, so without a ceiling a slow
    /// upstream accumulates in-flight work until the process runs out of something.
    pub max_in_flight: u32,
}

impl Default for AdmissionConfig {
    fn default() -> Self {
        Self {
            enforce: false,
            shadow: true,
            tenant_rate_per_sec: 10.0,
            tenant_burst: 30.0,
            pool_rate_per_sec: 30.0,
            pool_burst: 60.0,
            per_tenant_concurrency: 8,
            // Sized against the streaming tail buffer: 512 x 64KB is ~32MB of accumulation, which
            // leaves room for request bodies and the runtime on a modest instance.
            max_in_flight: 512,
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LoopConfig {
    /// Actually interrupt a detected loop. **Off by default**: a false positive
    /// kills a working run, which corrupts an eval more thoroughly than the
    /// wasted spend it prevents.
    pub interrupt: bool,
    /// Detect and record without interrupting.
    pub shadow: bool,
    /// Identical actions before a loop is called.
    pub repeat_threshold: u32,
    /// Turns of history examined.
    pub window: u32,
}

impl Default for LoopConfig {
    fn default() -> Self {
        Self {
            interrupt: false,
            shadow: true,
            repeat_threshold: 3,
            window: 12,
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CaptureConfig {
    /// Where captured request/response pairs are written.
    pub dir: PathBuf,
    /// Capture request and response bodies verbatim.
    ///
    /// Captures contain real prompts and repository contents, so the directory
    /// is git-ignored and only a curated set is promoted to fixtures.
    pub bodies: bool,
}

impl Default for CaptureConfig {
    fn default() -> Self {
        Self {
            dir: PathBuf::from("captures"),
            bodies: true,
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StoreConfig {
    /// SQLite path in single-node mode; connection URL in clustered mode.
    pub url: String,
    /// Keep every decision, not a sample.
    ///
    /// Under pooled upstream keys the invoice is a single number, so this trace
    /// is the only per-tenant cost record that exists. Sampling it means being
    /// unable to bill or to attribute a regression.
    pub retain_all_decisions: bool,
}

impl Default for StoreConfig {
    fn default() -> Self {
        Self {
            url: "data/coderoute.sqlite".into(),
            retain_all_decisions: true,
        }
    }
}

fn default_true() -> bool {
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_valid_and_ship_core_upstreams() {
        let c = Config::default();
        c.validate().unwrap();
        assert!(c.upstream(Upstream::OpenRouter).is_some());

        let ollama = c.upstream(Upstream::OllamaCloud).unwrap();
        assert_eq!(
            ollama.native_fallback_url.as_deref(),
            Some("https://api.ollama.com"),
            "Ollama Cloud needs the native /api/chat host as a fallback: keys \
             that work on ollama.com/v1 are rejected there and vice versa"
        );
        let hetzner = c.upstream(Upstream::Hetzner).unwrap();
        assert_eq!(hetzner.base_url, "https://inference.hetzner.com/api/v1");
        assert_eq!(hetzner.api_key_env, "HETZNER_API_KEY");
    }

    #[test]
    fn behaviour_changing_features_default_to_shadow() {
        let c = Config::default();
        assert!(!c.cache.serve, "cache serving must be opt-in");
        assert!(c.cache.shadow, "but it should be measured from day one");
        assert!(!c.loop_detector.interrupt, "loop killing must be opt-in");
        assert!(c.loop_detector.shadow);
        assert_eq!(
            c.router.implicit_outcomes,
            ImplicitOutcomePolicy::Shadow,
            "biased observational outcomes must be measured before they are allowed to route"
        );
        assert!(
            !c.cache.semantic,
            "the riskiest cache tier must be separately opt-in"
        );
    }

    #[test]
    fn serve_and_shadow_together_is_rejected() {
        let mut c = Config::default();
        c.cache.serve = true;
        c.cache.shadow = true;
        assert!(c.validate().is_err());

        c.cache.shadow = false;
        c.validate().unwrap();
    }

    #[test]
    fn upstream_without_a_key_env_is_rejected() {
        let mut c = Config::default();
        c.upstreams
            .get_mut("openrouter")
            .unwrap()
            .api_key_env
            .clear();
        let err = c.validate().unwrap_err().to_string();
        assert!(err.contains("api_key_env"), "got: {err}");
    }

    #[test]
    fn unknown_config_keys_are_rejected_rather_than_ignored() {
        // A silently-ignored typo in a safety switch is how `cache.serve` ends
        // up on in production.
        let err = Config::from_toml("[cache]\nsrve = true\n").unwrap_err();
        assert!(err.to_string().contains("srve"), "got: {err}");
    }

    #[test]
    fn health_floor_is_range_checked() {
        let mut c = Config::default();
        c.router.health_floor = 1.5;
        assert!(c.validate().is_err());
    }

    #[test]
    fn an_unimplemented_gbdt_policy_is_rejected() {
        let mut c = Config::default();
        c.router.policy = RouterPolicy::Gbdt;
        let err = c.validate().unwrap_err().to_string();
        assert!(err.contains("trained artifact"), "got: {err}");
    }

    #[test]
    fn partial_toml_fills_in_defaults() {
        let c = Config::from_toml(
            r#"
            [server]
            bind = "0.0.0.0:9000"
            auth_token_env = "TOKEN"
            max_body_bytes = 1024
            request_timeout_secs = 60

            [router]
            health_floor = 0.9
            default_output_reservation = 4096
            provider_overhead_tokens = 256
            switch_hysteresis = false
            assumed_remaining_turns = 3.0
            max_escalations_per_session = 1
            "#,
        )
        .unwrap();
        assert_eq!(c.server.bind, "0.0.0.0:9000");
        assert!(!c.router.switch_hysteresis);
        assert_eq!(c.router.profile, "coding", "omitted fields take defaults");
        assert!(!c.upstreams.is_empty(), "upstreams default to both vendors");
    }
}
