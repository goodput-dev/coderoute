//! `coderoute` — command-line entry point.

use std::{path::PathBuf, sync::Arc, time::Duration};

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use coderoute_core::{Config, Dialect};
use coderoute_ingress::{CaptureConfig, ForwardTargets};
use coderoute_store::{CaptureRecorder, TraceStore};

#[derive(Parser)]
#[command(
    name = "coderoute",
    about = "Model-aware routing engine for OpenAI-compatible inference fleets",
    version
)]
struct Cli {
    /// Path to coderoute.toml.
    #[arg(long, default_value = "coderoute.toml", global = true)]
    config: PathBuf,

    /// Log filter, e.g. `info`, `coderoute_ingress=debug`.
    #[arg(long, env = "CODEROUTE_LOG", default_value = "info", global = true)]
    log: String,

    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Run as a transparent recording proxy (milestone M0).
    ///
    /// Forwards each harness's traffic — credential included — to the vendor it
    /// already talks to, and records every exchange as a test fixture. No routing
    /// decisions are taken, so the recordings are exactly what the harness sent.
    Capture {
        /// Address to bind. Defaults to the config's `server.bind`.
        #[arg(long)]
        bind: Option<String>,

        /// Where to write captures. Defaults to the config's `capture.dir`.
        #[arg(long)]
        dir: Option<PathBuf>,

        /// Override a dialect's forward origin, e.g.
        /// `--forward openai_chat=https://openrouter.ai`.
        ///
        /// Values are origins, not base paths: the inbound path is appended
        /// verbatim so the captured request matches what the harness sent.
        #[arg(long = "forward", value_name = "DIALECT=ORIGIN")]
        forwards: Vec<String>,
    },

    /// Show the merged model catalog.
    Models {
        /// Show what changed since the last snapshot instead of the table.
        #[arg(long)]
        diff: bool,

        /// Use the cached snapshot; do not contact the upstreams.
        #[arg(long)]
        offline: bool,

        /// Only models from this upstream.
        #[arg(long)]
        upstream: Option<String>,

        /// Emit JSON rather than a table.
        #[arg(long)]
        json: bool,

        /// Probe tool support on upstreams that publish no capability metadata.
        ///
        /// Costs one minimal request per unprobed model, and only for upstreams whose listing is
        /// silent. The result is kept in the snapshot, so this is a once-per-fleet cost rather than
        /// a per-refresh one.
        #[arg(long)]
        probe_tools: bool,
    },

    /// Serve the routing proxy.
    ///
    /// Routes `/v1/chat/completions` today. The Anthropic and Responses dialects
    /// return 501 naming the milestone that delivers them; `coderoute capture`
    /// relays every dialect transparently in the meantime.
    Serve {
        #[arg(long)]
        bind: Option<String>,

        /// Use the cached catalogue instead of refreshing on startup.
        #[arg(long)]
        offline: bool,

        /// Ordering among feasible models.
        ///
        /// `subscription-first` prefers unpriced (subscription) upstreams while they
        /// are feasible — see docs/routing.md for why cost minimisation is not
        /// well defined across a subscription and a metered upstream.
        #[arg(long, default_value = "subscription-first")]
        preference: String,
    },

    /// Explain how a request would be routed, without sending it anywhere.
    ///
    /// Accepts a raw request body or a `coderoute capture` record. Prints the
    /// fingerprint, the feasible set, every rejection with its reason, the pick, and —
    /// when a session incumbent is supplied — the stay-or-switch arithmetic.
    Explain {
        /// Path to a request body or a capture record.
        request: PathBuf,

        /// Treat the request as a continuation whose prefix is already warm on this
        /// model, so the switch arithmetic can be shown.
        #[arg(long)]
        incumbent: Option<String>,

        /// Turns the session is assumed to have left. Drives whether a switch repays.
        #[arg(long)]
        remaining_turns: Option<f64>,

        /// Ordering among feasible models.
        #[arg(long, default_value = "subscription-first")]
        preference: String,
    },

    /// Show the content-free learning class coderoute derives for a request.
    ///
    /// The class is what learning is keyed on, so a request filed under the wrong ecosystem
    /// contributes its evidence to the wrong bucket — and nothing downstream would reveal it. This
    /// makes the derivation inspectable without running inference or spending a token.
    Classify {
        /// Request bodies or capture records.
        requests: Vec<PathBuf>,

        /// Treat each request as a continuation rather than a first turn.
        #[arg(long)]
        continuation: bool,

        /// Emit JSON rather than a table.
        #[arg(long)]
        json: bool,
    },

    /// Print the embedded benchmark corpus, or its coverage map.
    ///
    /// The corpus is compiled in so that the Rust tests and the benchmark runner read one definition.
    /// `--json` is how anything outside the workspace consumes it.
    Corpus {
        /// Show which vocabulary and which cells of the ecosystem x kind grid the corpus reaches.
        #[arg(long)]
        coverage: bool,

        /// List the markers no setup exercises. Unverified vocabulary, and the actionable half.
        #[arg(long)]
        dormant: bool,

        /// Emit JSON rather than a table.
        #[arg(long)]
        json: bool,
    },

    /// Measure routing regret on held-out outcomes.
    ///
    /// Splits reported outcomes in time, learns rates on the earlier half, and scores every rate on the
    /// later half — which the choice never saw. Grading a decision rule on the data that produced it
    /// always looks excellent, because the hindsight optimum is the maximum of noisy estimates.
    Regret {
        /// Held-out observations a class needs to be scored.
        #[arg(long, default_value_t = 4)]
        min_eval: u32,

        /// Emit JSON rather than a table.
        #[arg(long)]
        json: bool,

        /// Check the compiled-in prior against the observed base rate.
        ///
        /// Reported, never applied. A prior that tracked the pooled rate would be a feedback loop:
        /// better routing raises the rate, which raises the prior, which makes unproven models more
        /// attractive, which changes the rate again.
        #[arg(long)]
        calibration: bool,

        /// Compare the two evidence channels instead of the regret table.
        ///
        /// A verifier verdict says tests passed; an implicit one says a tool call was executable. In
        /// production the second will be nearly all the evidence, so whether it tracks the first decides
        /// whether it may drive routing at all.
        #[arg(long)]
        agreement: bool,

        /// Observations each channel needs before its rate is compared.
        #[arg(long, default_value_t = 5)]
        min_each: u32,

        /// Report which classes separate the models instead of the regret table.
        ///
        /// A class every model passes reports zero regret and zero gain, which reads like a
        /// well-routed class rather than an uninformative one. This says which benchmark entries are
        /// earning their place.
        #[arg(long)]
        discrimination: bool,

        /// Distinct models a class needs before its spread means anything.
        #[arg(long, default_value_t = 3)]
        min_models: u32,
    },

    /// Report on the local trace store.
    Traces {
        /// Only this tenant.
        #[arg(long)]
        tenant: Option<String>,
    },

    /// Issue, rotate, revoke and audit tenant API keys.
    Keys {
        #[command(subcommand)]
        action: KeyAction,
        /// Registry file. Created on first issue, and the same path `serve` reads.
        #[arg(long, default_value = KEY_REGISTRY_PATH)]
        registry: PathBuf,
        /// Audit log. Every mutation is recorded here.
        #[arg(long, default_value = "data/audit.jsonl")]
        audit: PathBuf,
    },

    /// Inspect and edit per-tenant policy.
    Tenant {
        #[command(subcommand)]
        action: TenantAction,
        #[arg(long, default_value = KEY_REGISTRY_PATH)]
        registry: PathBuf,
        #[arg(long, default_value = "data/audit.jsonl")]
        audit: PathBuf,
    },

    /// Roll up per-tenant spend across a cluster's instances.
    ///
    /// Instances are named explicitly rather than discovered, because discovery cannot tell
    /// "this instance has served nothing" from "this instance's records are gone", and those
    /// have opposite billing meanings.
    Rollup {
        /// `name=path/to/traces.sqlite`, repeated once per expected instance.
        #[arg(long = "instance", value_name = "NAME=PATH", required = true)]
        instances: Vec<String>,
        /// The pooled credential's invoice for the period, to compute drift against.
        #[arg(long)]
        invoice_usd: Option<f64>,
    },

    /// Print the effective configuration after defaults and validation.
    Config,
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_new(&cli.log)
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .with_target(false)
        // Diagnostics to stderr, results to stdout. Not cosmetic: several subcommands emit JSON on
        // stdout for a caller to parse, and an interleaved "no config file; using defaults" line —
        // which every invocation outside the project root produces — makes that output invalid.
        .with_writer(std::io::stderr)
        .init();

    // Missing config is not an error: the defaults are a working single-node
    // setup, which keeps `coderoute capture` usable in a fresh checkout.
    let config = if cli.config.exists() {
        Config::load(&cli.config).with_context(|| format!("loading {}", cli.config.display()))?
    } else {
        tracing::info!(path = %cli.config.display(), "no config file; using defaults");
        Config::default()
    };

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("building async runtime")?;

    match cli.command {
        Command::Capture {
            bind,
            dir,
            forwards,
        } => runtime.block_on(run_capture(config, bind, dir, forwards)),
        Command::Traces { tenant } => report_traces(&config, tenant.as_deref()),
        Command::Keys {
            action,
            registry,
            audit,
        } => run_keys(action, &registry, &audit),
        Command::Tenant {
            action,
            registry,
            audit,
        } => run_tenant(action, &registry, &audit),
        Command::Rollup {
            instances,
            invoice_usd,
        } => report_rollup(&instances, invoice_usd),
        Command::Config => {
            println!("{}", toml::to_string_pretty(&config)?);
            Ok(())
        }
        Command::Models {
            diff,
            offline,
            upstream,
            json,
            probe_tools,
        } => runtime.block_on(run_models(
            config,
            diff,
            offline,
            upstream,
            json,
            probe_tools,
        )),
        Command::Serve {
            bind,
            offline,
            preference,
        } => runtime.block_on(run_serve(config, bind, offline, &preference)),
        Command::Explain {
            request,
            incumbent,
            remaining_turns,
            preference,
        } => explain(
            &config,
            &request,
            incumbent.as_deref(),
            remaining_turns,
            &preference,
        ),
        Command::Classify {
            requests,
            continuation,
            json,
        } => classify(&requests, continuation, json),
        Command::Regret {
            min_eval,
            json,
            discrimination,
            min_models,
            agreement,
            min_each,
            calibration,
        } => regret(
            &config,
            min_eval,
            json,
            discrimination,
            min_models,
            agreement,
            min_each,
            calibration,
        ),
        Command::Corpus {
            coverage,
            dormant,
            json,
        } => corpus(coverage, dormant, json),
    }
}

async fn run_capture(
    config: Config,
    bind: Option<String>,
    dir: Option<PathBuf>,
    forwards: Vec<String>,
) -> Result<()> {
    let bind = bind.unwrap_or_else(|| config.server.bind.clone());
    let dir = dir.unwrap_or_else(|| config.capture.dir.clone());

    let mut targets = ForwardTargets::default();
    for spec in &forwards {
        let (dialect, origin) = spec
            .split_once('=')
            .with_context(|| format!("--forward expects DIALECT=ORIGIN, got `{spec}`"))?;
        let dialect: Dialect = dialect
            .parse()
            .with_context(|| format!("unknown dialect `{dialect}` in --forward"))?;
        targets.set(dialect, origin);
    }

    // No total timeout: an agent turn at high effort legitimately runs for many
    // minutes, and cutting it off would corrupt the capture we came for. A
    // connect timeout still catches a genuinely unreachable upstream.
    let client = reqwest::Client::builder()
        .user_agent(coderoute_egress::USER_AGENT)
        .connect_timeout(Duration::from_secs(30))
        .pool_idle_timeout(Duration::from_secs(90))
        .build()
        .context("building HTTP client")?;

    let recorder = Arc::new(CaptureRecorder::new(&dir, config.capture.bodies));
    std::fs::create_dir_all(&dir)
        .with_context(|| format!("creating capture dir {}", dir.display()))?;

    tracing::info!(%bind, dir = %dir.display(), "capture mode listening");
    for dialect in Dialect::ALL {
        tracing::info!(
            "  {:<20} {}  ->  {}",
            dialect.as_str(),
            dialect.path(),
            targets.origin(dialect).unwrap_or("<unset>")
        );
    }
    eprintln!();
    eprintln!("Point the harnesses at this proxy (each keeps using its own credential):");
    eprintln!(
        "  claude    ANTHROPIC_BASE_URL=http://{bind} claude -p '...' --dangerously-skip-permissions"
    );
    eprintln!(
        "  codex     CODEX_HOME=<dir with model_providers.coderoute base_url=http://{bind}/v1>"
    );
    eprintln!("  tokenworm --provider ollama_native with base_url http://{bind}/v1");
    eprintln!();

    coderoute_ingress::serve(
        &bind,
        CaptureConfig {
            targets,
            recorder,
            client,
        },
    )
    .await
    .with_context(|| format!("serving on {bind}"))?;

    tracing::info!("capture mode stopped");
    Ok(())
}

async fn run_serve(
    config: Config,
    bind: Option<String>,
    offline: bool,
    preference: &str,
) -> Result<()> {
    use coderoute_catalog::{MergedCatalog, Snapshot};
    use coderoute_ingress::RouteState;
    use coderoute_router::Preference;

    let bind = bind.unwrap_or_else(|| config.server.bind.clone());

    let preference = match preference {
        "subscription-first" => Preference::SubscriptionFirst,
        "cheapest-known" => Preference::CheapestKnown,
        "widest-context" => Preference::WidestContext,
        other => anyhow::bail!(
            "unknown --preference `{other}`; expected subscription-first, \
             cheapest-known, or widest-context"
        ),
    };

    let client = coderoute_egress::build_client().context("building HTTP client")?;
    let overlay = coderoute_catalog::load_overlay(&config).context("loading model overlay")?;
    let snap_path = snapshot_path(&config);

    // Refuse to start with an empty catalogue rather than accepting traffic and
    // failing every request with a 422 — the second is much harder to diagnose.
    let catalog = if offline {
        let snap = Snapshot::load(&snap_path).with_context(|| {
            format!(
                "--offline needs a snapshot at {}; run `coderoute models` first",
                snap_path.display()
            )
        })?;
        tracing::info!(models = snap.models.len(), from = %snap.fetched_at, "catalogue from cache");
        MergedCatalog::build_from_cards(snap.models)
    } else {
        let (cat, errors) = coderoute_catalog::refresh(&client, &config, &overlay).await;
        for e in &errors {
            tracing::warn!("catalogue: {e}");
        }
        if cat.is_empty() {
            match Snapshot::load(&snap_path) {
                Ok(snap) if config.catalog.serve_stale_on_error && !snap.models.is_empty() => {
                    tracing::warn!(
                        from = %snap.fetched_at,
                        "every upstream failed; serving the cached catalogue"
                    );
                    MergedCatalog::build_from_cards(snap.models)
                }
                _ => anyhow::bail!(
                    "no models available and no usable cached snapshot — refusing to \
                     start, since every request would 422.\n{}",
                    errors.join("\n")
                ),
            }
        } else {
            // Same carry-forward as `coderoute models`: a probed capability is an observation about
            // an API surface, and a fetch that silently dropped it would make every model on a
            // metadata-silent upstream infeasible — the whole fleet 422ing on a fact we already had.
            let mut cat = cat;
            if let Ok(prev) = Snapshot::load(&snap_path) {
                carry_forward_probes(&prev, &mut cat);
            }
            let snapshot = Snapshot::new(&cat, errors, now_rfc3339());
            if let Err(e) = snapshot.save(&snap_path) {
                tracing::warn!("could not write catalogue snapshot: {e}");
            }
            cat
        }
    };

    // Close the declared/measured loop before serving. Without this, `Measured` is
    // permanently default: every model looks equally fast and perfectly estimated, and
    // the router has only declared facts to work from.
    // The catalogue as fetched, before anything learned is applied. Kept so each re-learning pass can
    // re-derive from a pristine base: applying onto an already-applied catalogue would layer this hour's
    // rates over last hour's, and a class that stopped appearing in the evidence would keep its old rate
    // forever rather than reverting to the capability floor.
    let base_catalog = std::sync::Arc::new(catalog);
    let mut catalog = (*base_catalog).clone();
    apply_measured_from_traces(&config, &mut catalog);

    let token = std::env::var(&config.server.auth_token_env).with_context(|| {
        format!(
            "{} is not set — routing mode requires an ingress bearer token.\n  \
             export {}=$(openssl rand -hex 16)",
            config.server.auth_token_env, config.server.auth_token_env
        )
    })?;

    let traces = match TraceStore::open(&PathBuf::from(&config.store.url)) {
        Ok(s) => Some(std::sync::Arc::new(std::sync::Mutex::new(s))),
        Err(e) => {
            // Under pooled credentials these rows are the only per-tenant cost
            // record, so losing them is a billing gap rather than a missing metric.
            tracing::error!("trace store unavailable ({e}); requests will not be attributable");
            None
        }
    };

    let state = std::sync::Arc::new(RouteState {
        config: config.clone(),
        catalog: std::sync::RwLock::new(std::sync::Arc::new(catalog)),
        client,
        auth: build_authenticator(&token),
        traces,
        preference,
        sessions: build_session_store(&config)?,
        usable_upstreams: usable_upstreams(&config),
        // Shadow-only in the shipped configuration: the cache is exercised and scored but
        // never answers, which is how the unsafe-hit rate gets measured before serving is
        // ever enabled.
        cache: coderoute_cache::from_config(&config.cache, MAX_CACHE_ENTRY_BYTES).map(Arc::new),
        // Shadow-only in the shipped configuration: refusals are counted and logged, and
        // nothing is actually blocked until the numbers say what enforcement would cost.
        admission: (config.admission.enforce || config.admission.shadow).then(|| {
            Arc::new(coderoute_tenant::Admission::with_ceiling(
                coderoute_tenant::Quota {
                    rate_per_sec: config.admission.pool_rate_per_sec,
                    burst: config.admission.pool_burst,
                },
                config.admission.per_tenant_concurrency,
                config.admission.max_in_flight,
            ))
        }),
    });

    if config.router.policy.is_deprecated_alias() {
        tracing::warn!(
            "router.policy = \"bandit\" is deprecated and behaves as \"rules\" — which is what it \
             always did, since nothing implemented it. Set policy = \"ucb\" to actually explore."
        );
    }

    // Re-learn while serving. Without this the loop closes only on restart: every outcome recorded
    // during a run — verifier verdicts and implicit signals alike — sits in the database changing
    // nothing. `coderoute-tenant`'s registry makes the same argument about policy reloads, and it holds
    // word for word here: a control that appears to be applied and is not is worse than an absent one.
    spawn_relearning(
        std::sync::Arc::clone(&state),
        std::sync::Arc::clone(&base_catalog),
        config.clone(),
    );

    tracing::info!(
        %bind,
        models = state.catalog().len(),
        preference = ?preference,
        profile = %config.router.profile,
        "routing mode listening"
    );
    eprintln!();
    eprintln!("  routed      POST /v1/chat/completions");
    eprintln!("  probe       GET  /v1/models   (advertises `auto`)");
    eprintln!("  not yet     POST /v1/messages, /v1/responses  -> 501 (M3)");
    eprintln!();
    eprintln!("Point a harness at it:");
    eprintln!("  tokenworm   base_url http://{bind}/v1, model `auto`");
    eprintln!("  codex       CODEX_HOME with base_url http://{bind}/v1, wire_api=\"chat\"");
    eprintln!();

    coderoute_ingress::serve_routed(&bind, state)
        .await
        .with_context(|| format!("serving on {bind}"))?;

    tracing::info!("routing mode stopped");
    Ok(())
}

/// Upstreams whose credential is actually present.
///
/// A model whose upstream has no key must be infeasible even though it appears in the catalogue.
/// OpenRouter's model list is public, so without this the router would select the cheapest of 200
/// feasible models and then fail at egress with a 401 — worse than not knowing the prices at all,
/// because the failure arrives after the routing decision looks correct.
fn usable_upstreams(config: &Config) -> Vec<coderoute_core::Upstream> {
    let mut usable = Vec::new();
    for (name, up) in &config.upstreams {
        if !up.enabled || std::env::var(&up.api_key_env).is_err() {
            continue;
        }
        match name.as_str() {
            "openrouter" => usable.push(coderoute_core::Upstream::OpenRouter),
            "ollama_cloud" => usable.push(coderoute_core::Upstream::OllamaCloud),
            "opencode_go" => usable.push(coderoute_core::Upstream::OpenCodeGo),
            "hetzner" => usable.push(coderoute_core::Upstream::Hetzner),
            _ => {}
        }
    }
    if usable.is_empty() {
        tracing::warn!(
            "no upstream has a usable credential; every model will be rejected as unreachable"
        );
    } else {
        tracing::info!(?usable, "upstreams with a usable credential");
    }
    usable
}

/// Choose the authenticator: the issued-key registry when one exists, else the shared token.
///
/// Without this, `coderoute keys issue` and `rotate` would write records the server never reads —
/// a rotation mechanism that appears to work and changes nothing. The registry path is fixed
/// rather than configurable because it has to match what the `keys` subcommand writes; a mismatch
/// would present as "my new key does not work".
fn build_authenticator(fallback_token: &str) -> Box<dyn coderoute_tenant::Authenticator> {
    let path = PathBuf::from(KEY_REGISTRY_PATH);
    if !path.exists() {
        // No registry: single-tenant with a shared token, which is what the eval rig runs against.
        return Box::new(coderoute_tenant::StaticAuthenticator::local(fallback_token));
    }
    match coderoute_tenant::ReloadingRegistry::open(&path) {
        Ok(registry) => {
            tracing::info!(
                path = %path.display(),
                keys = registry.key_count(),
                tenants = registry.tenant_count(),
                reload_secs = coderoute_tenant::RELOAD_INTERVAL.as_secs(),
                "multi-tenant authentication from the key registry"
            );
            Box::new(registry)
        }
        Err(e) => {
            // Loud, and it keeps the fallback rather than starting with no auth at all. A corrupt
            // registry that silently degraded to accepting nothing would look like every client
            // suddenly holding a bad credential.
            tracing::error!(
                path = %path.display(),
                error = %e,
                "key registry unreadable; falling back to the shared token. Issued keys will \
                 NOT authenticate until this is fixed."
            );
            Box::new(coderoute_tenant::StaticAuthenticator::local(fallback_token))
        }
    }
}

/// Choose the session store the deployment mode calls for.
///
/// `single_node` keeps state in process, which is free and correct for one instance.
/// `clustered` puts it behind a shared backend, because otherwise each instance has its own
/// view: a session whose turns land on different instances looks new on every one, hysteresis
/// never engages, and the router degrades to per-request choice — which
/// `docs/cache-economics.md` measures as costing *more* than never routing at all.
fn build_session_store(
    config: &Config,
) -> Result<std::sync::Arc<dyn coderoute_store::SessionStore>> {
    use coderoute_core::config::DeploymentMode;

    match config.deployment.mode {
        DeploymentMode::SingleNode => Ok(coderoute_store::InProcessSessions::shared()),
        DeploymentMode::Clustered => {
            // A `redis://` URL selects the network backend, anything else a local SQLite file.
            // Distinguished by scheme rather than by a separate config flag, so the two cannot
            // disagree — a mode that said "clustered" while pointing at a local file would look
            // like a cluster and silently give every host its own view.
            if let Some(url) = config
                .deployment
                .session_store_url
                .as_deref()
                .filter(|u| u.starts_with("redis://") || u.starts_with("rediss://"))
            {
                let store = coderoute_store::RedisSessions::connect(
                    url,
                    SESSION_NAMESPACE,
                    SESSION_TTL_SECS,
                )
                .with_context(|| format!("connecting to session store {url}"))?;
                if !store.ping() {
                    // Refused rather than started. A cluster whose shared store is unreachable
                    // silently loses every session's incumbent, which surfaces as an unexplained
                    // cost increase rather than as an error.
                    anyhow::bail!(
                        "session store at {url} did not respond to PING; refusing to start a \
                         clustered instance that cannot see shared session state"
                    );
                }
                let existing = coderoute_store::SessionStore::len(&store);
                tracing::info!(url, sessions = existing, "clustered session state (redis)");
                return Ok(std::sync::Arc::new(store));
            }
            // Refused rather than defaulted. Silently falling back to in-process state in
            // clustered mode would produce a cluster that looks healthy and quietly loses every
            // session's incumbent at the load balancer — the failure would show up as an
            // unexplained cost increase, not as an error.
            let url = config
                .deployment
                .session_store_url
                .as_deref()
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "deployment.mode = \"clustered\" requires deployment.session_store_url; \
                     without shared session state every instance has its own view and switch \
                     hysteresis cannot engage"
                    )
                })?;
            let store = coderoute_store::SharedSessions::open(std::path::Path::new(url))
                .with_context(|| format!("opening shared session store at {url}"))?;
            tracing::info!(url, sessions = store.count(), "clustered session state");
            Ok(std::sync::Arc::new(store))
        }
    }
}

/// Overlay measured facts from the trace store onto a catalogue.
///
/// Shared by `serve`, `models` and `explain` deliberately. `explain` exists to predict
/// what the router will do, so it has to see the *same* card the router will see —
/// running it against declared facts alone made it confidently describe a decision the
/// service would not have made.
fn apply_measured_from_traces(config: &Config, catalog: &mut coderoute_catalog::MergedCatalog) {
    let traces_path = PathBuf::from(&config.store.url);
    if !traces_path.exists() {
        return;
    }
    let Ok(store) = TraceStore::open(&traces_path) else {
        return;
    };
    let mut decline_by_model = std::collections::BTreeMap::<String, f32>::new();
    match store.measured_stats(MIN_SAMPLES_FOR_MEASURED) {
        Ok(stats) if !stats.is_empty() => {
            let n = stats.len();
            let corrections: Vec<String> = stats
                .iter()
                .filter_map(|(id, m)| {
                    m.tokenizer_expansion.map(|e| match m.overhead_tokens {
                        // "+N" present means the additive term was identifiable; its
                        // absence means the fit was refused for want of spread in
                        // request size, not that overhead is zero.
                        Some(o) => format!("{}={e:.2}x+{o:.0}", id.as_str()),
                        None => format!("{}={e:.2}x (ratio only)", id.as_str()),
                    })
                })
                .collect();
            let declines: Vec<String> = stats
                .iter()
                .filter_map(|(id, m)| {
                    m.reliability.tool_decline_rate.map(|rate| {
                        decline_by_model.insert(id.as_str().to_owned(), rate);
                        format!("{}={rate:.2}", id.as_str())
                    })
                })
                .collect();
            catalog.apply_measured(stats);
            tracing::info!(models = n, "applied measured statistics from traces");

            if !corrections.is_empty() {
                tracing::info!("token-estimate correction: {}", corrections.join(" "));
            }
            if !declines.is_empty() {
                tracing::info!(
                    "tool-decline context (observational only): {}",
                    declines.join(" ")
                );
            }
        }
        Ok(_) => tracing::info!(
            min_samples = MIN_SAMPLES_FOR_MEASURED,
            "no model has enough samples yet; running on declared facts alone"
        ),
        Err(e) => tracing::warn!("could not read measured statistics: {e}"),
    }

    // The learned half. Reported verifier outcomes become a per-class success rate that
    // supersedes the observable capability floor — the real signal beating the proxy.
    match store.success_posteriors(MIN_SESSIONS_FOR_LEARNING, MIN_OBSERVATIONS_FOR_LEARNING) {
        Ok(posteriors) if !posteriors.is_empty() => {
            let selected =
                coderoute_learn::select_routing_rates(posteriors, config.router.implicit_outcomes);
            let summary: Vec<String> = selected
                .rates
                .iter()
                .map(|r| {
                    // The shrunk estimate the router uses, with the raw counts beside it. Reporting only
                    // the estimate would hide how thin it is; reporting only the counts would not say
                    // what was acted on.
                    // The source is shown, because a rate learned from tool results and one learned
                    // from a test suite are different claims and a reader must be able to tell.
                    let source = match r.source {
                        coderoute_store::outcomes::Source::Implicit => {
                            decline_by_model.get(r.model.as_str()).map_or_else(
                                || " implicit model-decline=unmeasured".to_owned(),
                                |rate| format!(" implicit model-decline={rate:.2}"),
                            )
                        }
                        coderoute_store::outcomes::Source::Verifier => String::new(),
                    };
                    format!(
                        "{}[{}]={:.2}({}/{}{})",
                        r.model.as_str(),
                        r.class,
                        r.effective,
                        r.posterior.accepted,
                        r.posterior.observations(),
                        source
                    )
                })
                .collect();
            catalog.apply_success(selected.rates);
            if summary.is_empty() {
                tracing::info!(
                    "no trusted verifier success rates yet; routing falls back to the observable capability floor"
                );
            } else {
                tracing::info!("learned success rates applied: {}", summary.join(" "));
            }
            if selected.shadowed_implicit > 0 {
                tracing::info!(
                    rates = selected.shadowed_implicit,
                    "implicit success rates kept in shadow; set router.implicit_outcomes = \"route\" to opt in"
                );
            }
        }
        Ok(_) => tracing::info!(
            "no verifier outcomes reported yet; success prediction falls back to the \
             observable capability floor"
        ),
        Err(e) => tracing::warn!("could not read success posteriors: {e}"),
    }
}

/// Explain a routing decision offline.
/// Measure routing regret on held-out outcomes.
#[allow(clippy::too_many_arguments)]
fn regret(
    config: &Config,
    min_eval: u32,
    json: bool,
    discrimination: bool,
    min_models: u32,
    agreement: bool,
    min_each: u32,
    calibration: bool,
) -> Result<()> {
    let store = TraceStore::open(&PathBuf::from(&config.store.url))
        .with_context(|| format!("opening {}", config.store.url))?;

    use coderoute_store::regret::Agreement;

    if calibration {
        let Some(c) = store.calibration()? else {
            println!("nothing judged yet, so there is nothing to calibrate against.");
            return Ok(());
        };
        if json {
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "prior_mean": c.prior_mean,
                    "observed_rate": c.observed_rate,
                    "observations": c.observations,
                    "drift": c.drift(),
                    "worth_recalibrating": c.is_worth_recalibrating(),
                }))?
            );
            return Ok(());
        }
        println!("is the prior still calibrated?");
        println!();
        println!(
            "  prior mean       {:.3}   (Beta(3, 2), compiled in)",
            c.prior_mean
        );
        println!(
            "  observed rate    {:.3}   over {} judged verifier outcomes",
            c.observed_rate, c.observations
        );
        println!(
            "  drift            {:+.3}   positive means the prior is optimistic",
            c.drift()
        );
        println!();
        if c.is_worth_recalibrating() {
            println!(
                "  WORTH RE-DERIVING. Set PRIOR_ALPHA/PRIOR_BETA so the mean is {:.2} at the",
                c.observed_rate
            );
            println!(
                "  same strength of five pseudo-observations, and re-run the tests — three of them"
            );
            println!(
                "  assert numbers that follow from the prior and will need their arithmetic updated."
            );
        } else if c.observations < coderoute_store::outcomes::Calibration::MIN_OBSERVATIONS {
            println!(
                "  Too thin to act on: {} observations against a floor of {}. A prior fitted to noise",
                c.observations,
                coderoute_store::outcomes::Calibration::MIN_OBSERVATIONS
            );
            println!(
                "  is worse than a guess, because it carries the authority of having been measured."
            );
        } else {
            println!("  Within tolerance. Nothing to do.");
        }
        println!();
        println!(
            "Reported, never applied. A prior that tracked the pooled rate would be a feedback loop:"
        );
        println!(
            "better routing raises the rate, which raises the prior, which makes unproven models more"
        );
        println!(
            "attractive, which changes the rate again — an equilibrium set by how much the router"
        );
        println!("explores rather than by how good the models are.");
        return Ok(());
    }

    if agreement {
        let rows = store.agreement(min_each)?;
        if json {
            let out: Vec<serde_json::Value> = rows
                .iter()
                .map(|a| {
                    serde_json::json!({
                        "model": a.model,
                        "class": a.class,
                        "verifier": {"rate": a.verifier_rate, "observations": a.verifier_observations},
                        "implicit": {"rate": a.implicit_rate, "observations": a.implicit_observations},
                        "tool_decline": a.tool_decline_rate.map(|rate| serde_json::json!({
                            "rate": rate,
                            "observations": a.tool_decline_observations,
                        })),
                        "divergence": a.divergence(),
                    })
                })
                .collect();
            println!("{}", serde_json::to_string_pretty(&out)?);
            return Ok(());
        }
        println!("do the two evidence channels agree?");
        println!();
        if rows.is_empty() {
            println!(
                "  nothing comparable yet: no (model, class) holds {min_each}+ observations from"
            );
            println!("  BOTH a verifier and the implicit channel.");
            println!();
            println!(
                "A pair with one channel is not a comparison, so it is excluded rather than shown —"
            );
            println!("including it would make this look fuller than the evidence is.");
            return Ok(());
        }
        println!(
            "  {:<24} {:<38} {:>9} {:>9} {:>10} {:>10}",
            "model", "class", "verifier", "implicit", "decline", "divergence"
        );
        for a in &rows {
            let decline = a.tool_decline_rate.map_or_else(
                || "-".to_owned(),
                |rate| format!("{rate:.2} ({})", a.tool_decline_observations),
            );
            println!(
                "  {:<24} {:<38} {:>4.2} ({:>2}) {:>4.2} ({:>2}) {:>10} {:>+10.2}",
                short(&a.model),
                a.class,
                a.verifier_rate,
                a.verifier_observations,
                a.implicit_rate,
                a.implicit_observations,
                decline,
                a.divergence()
            );
        }
        let mean: f64 = rows.iter().map(Agreement::divergence).sum::<f64>() / rows.len() as f64;
        println!();
        println!(
            "  mean divergence  {mean:+.3}  over {} comparable pairs",
            rows.len()
        );
        println!();
        println!(
            "Positive means the implicit channel is the more optimistic — tool calls executing while"
        );
        println!(
            "tasks still fail, which is the failure mode worth worrying about, because in production"
        );
        println!(
            "implicit evidence will be nearly all of it. A divergence near zero licenses letting it"
        );
        println!("drive routing; a large positive one means demoting it to the capability floor.");
        println!(
            "Decline is shown separately because the implicit rate is conditional on a call existing;"
        );
        println!(
            "it is context, not a claim that every prose response failed. '-' means the relevant"
        );
        println!("decision traces were never measured or have been pruned.");
        return Ok(());
    }

    if discrimination {
        let rows = store.discrimination(min_models)?;
        if json {
            let out: Vec<serde_json::Value> = rows
                .iter()
                .map(|d| {
                    serde_json::json!({
                        "class": d.class,
                        "observations": d.observations,
                        "models": d.models,
                        "spread": d.spread(),
                        "best": {"model": d.best_model, "rate": d.best_rate},
                        "worst": {"model": d.worst_model, "rate": d.worst_rate},
                    })
                })
                .collect();
            println!("{}", serde_json::to_string_pretty(&out)?);
            return Ok(());
        }
        if rows.is_empty() {
            println!("no class has {min_models} or more models tried on it yet");
            return Ok(());
        }
        println!("which classes separate the models — least discriminating first");
        println!();
        println!(
            "  {:>6} {:>5} {:>6}  {:<46} best / worst",
            "spread", "n", "models", "class"
        );
        for d in &rows {
            println!(
                "  {:>6.2} {:>5} {:>6}  {:<46} {} {:.2} / {} {:.2}",
                d.spread(),
                d.observations,
                d.models,
                d.class,
                short(&d.best_model),
                d.best_rate,
                short(&d.worst_model),
                d.worst_rate
            );
        }
        println!();
        let dead = rows.iter().filter(|d| d.spread() == 0.0).count();
        println!(
            "  {dead} of {} classes separate nothing at all.",
            rows.len()
        );
        println!();
        println!(
            "A class every model passes teaches the router nothing, however often it runs, and"
        );
        println!("reports zero regret while doing so. These are the entries to make harder.");
        return Ok(());
    }
    let r = store.regret(min_eval)?;

    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "observations": r.eval_observations,
                "scored_observations": r.scored_observations,
                "scored_cells": r.scored_cells,
                "observations_per_cell": r.observations_per_cell(),
                "is_powered": r.is_powered(),
                "folds": coderoute_store::regret::FOLDS,
                "fixed_model": r.fixed_model,
                "mean_oracle": r.mean_oracle(),
                "mean_routed": r.mean_routed(),
                "mean_fixed": r.mean_fixed(),
                "mean_regret": r.mean_regret(),
                "mean_gain_over_fixed": r.mean_gain_over_fixed(),
                "classes": r.classes.iter().map(|c| serde_json::json!({
                    "class": c.class,
                    "eval_observations": c.eval_observations,
                    "oracle": {"model": c.oracle_model, "rate": c.oracle_rate},
                    "routed": {"model": c.routed_model, "rate": c.routed_rate},
                    "fixed_rate": c.fixed_rate,
                    "regret": c.regret(),
                    "gain_over_fixed": c.gain_over_fixed(),
                })).collect::<Vec<_>>(),
                "skipped": r.skipped.iter().map(|(c, why)| serde_json::json!({"class": c, "why": why})).collect::<Vec<_>>(),
            }))?
        );
        return Ok(());
    }

    println!("routing regret, measured on held-out outcomes");
    println!(
        "  {} judged outcomes, {}-fold cross-validated — every one scored by a rule that never saw it",
        r.eval_observations,
        coderoute_store::regret::FOLDS
    );
    if r.classes.is_empty() {
        println!();
        println!("  nothing scoreable yet — no class has enough held-out observations.");
        for (class, why) in &r.skipped {
            println!("    {class:<48} {why}");
        }
        return Ok(());
    }
    println!("  fixed-model baseline: {}", r.fixed_model);
    if let Some(per_cell) = r.observations_per_cell() {
        println!(
            "  {per_cell:.2} held-out observations per (model, class) cell across {} scored cells \
             ({} eval cells in total)",
            r.scored_cells, r.eval_cells
        );
    }
    println!();
    if !r.is_powered() {
        // Printed before the numbers, not after. A caveat under a table gets read second.
        println!("  UNDERPOWERED — the numbers below cannot support a conclusion.");
        println!();
        println!(
            "  At under {:.0} observations per cell a rate can only be 0, a half or 1, so the",
            coderoute_store::regret::MIN_OBS_PER_CELL
        );
        println!(
            "  per-class oracle saturates and the difference between routing and one fixed model"
        );
        println!(
            "  is invisible whatever it really is. `--discrimination` measures the corpus over the"
        );
        println!("  full data and does not have this problem.");
        println!();
    }

    println!(
        "  {:<46} {:>5}  {:>7} {:>7} {:>7}  {:>7}",
        "class", "n", "oracle", "routed", "fixed", "regret"
    );
    for c in &r.classes {
        println!(
            "  {:<46} {:>5}  {:>7.2} {:>7.2} {:>7.2}  {:>7.2}",
            c.class,
            c.eval_observations,
            c.oracle_rate,
            c.routed_rate,
            c.fixed_rate,
            c.regret()
        );
        let (oracle, routed) = (short(&c.oracle_model), short(&c.routed_model));
        println!("  {:<46}        oracle: {oracle:<16} routed: {routed}", "");
    }
    println!();

    // One println per line: a `\`-continued literal keeps its source indentation and renders wrong.
    let fmt = |v: Option<f64>| v.map_or_else(|| "n/a".to_owned(), |x| format!("{x:.3}"));
    println!("  weighted means");
    println!(
        "    oracle (best per class, in hindsight)   {}",
        fmt(r.mean_oracle())
    );
    println!(
        "    routed (best per class, train half only) {}",
        fmt(r.mean_routed())
    );
    println!(
        "    fixed  (one model everywhere)            {}",
        fmt(r.mean_fixed())
    );
    println!();
    println!(
        "    regret         oracle - routed          {}",
        fmt(r.mean_regret())
    );
    println!(
        "    gain over fixed  routed - fixed         {}",
        fmt(r.mean_gain_over_fixed())
    );
    if !r.skipped.is_empty() {
        println!();
        println!("  {} class(es) not scored:", r.skipped.len());
        for (class, why) in &r.skipped {
            println!("    {class:<48} {why}");
        }
    }
    println!();
    println!("Success only. Every model reachable here is on one subscription with no published");
    println!("per-token rate, so cost per accepted patch still needs a metered upstream.");
    Ok(())
}

fn short(model: &str) -> &str {
    model.strip_prefix("ollama_cloud:").unwrap_or(model)
}

/// How often to look for new evidence while serving.
///
/// Sixty seconds. Short enough that a session starting a minute after a batch of outcomes lands is routed
/// on them, long enough that the probe is invisible: it is one `COUNT(*)` per interval on an idle
/// deployment, and a full posterior recomputation only when that count has moved.
const RELEARN_INTERVAL: std::time::Duration = std::time::Duration::from_secs(60);

/// Re-apply learned rates to the serving catalogue whenever new outcomes arrive.
///
/// Re-derives from `base` rather than mutating what is already installed, so a class that stops appearing
/// in the evidence reverts to the capability floor instead of keeping a stale rate indefinitely.
///
/// Failures are logged and the previous catalogue is kept. That is the same discipline
/// `coderoute-tenant::reload` applies to the registry: a transient read error must leave the last good
/// state in place rather than installing an empty one.
fn spawn_relearning(
    state: std::sync::Arc<coderoute_ingress::route::RouteState>,
    base: std::sync::Arc<coderoute_catalog::MergedCatalog>,
    config: Config,
) {
    tokio::spawn(async move {
        // Seeded with what startup already applied, so the first interval does not redo that work.
        let mut last_seen = current_outcome_count(&config);
        loop {
            tokio::time::sleep(RELEARN_INTERVAL).await;

            let count = current_outcome_count(&config);
            // `None` means the store could not be read. Holding `last_seen` rather than treating it as
            // zero matters: zeroing it would make the next successful read look like a change and
            // trigger a pointless recomputation on every transient failure.
            let Some(count) = count else { continue };
            if Some(count) == last_seen {
                continue;
            }
            last_seen = Some(count);

            let mut next = (*base).clone();
            apply_measured_from_traces(&config, &mut next);
            state.set_catalog(next);
            tracing::info!(
                outcomes = count,
                "re-applied learned rates to the serving catalogue"
            );
        }
    });
}

/// Outcomes recorded so far, or `None` if the store could not be read.
fn current_outcome_count(config: &Config) -> Option<u64> {
    TraceStore::open(&PathBuf::from(&config.store.url))
        .ok()?
        .outcome_count()
        .ok()
}

/// Print the embedded corpus, or measure its coverage.
///
/// Coverage is *reported*, never asserted against a threshold. A detection vocabulary is meant to be
/// wider than any corpus — it has to match traffic nobody wrote a setup for — so a percentage is not a
/// grade. What makes it useful is that the uncovered half is enumerable, so it can be reviewed rather
/// than guessed at. That is the check that would have caught `springframework`: present, plausible, and
/// matched by nothing anyone would actually type.
fn corpus(coverage: bool, dormant: bool, json: bool) -> Result<()> {
    use coderoute_corpus::SETUPS;

    if !coverage && !dormant {
        if json {
            // The wire body is included, not just the tool's name, so a runner never assembles its
            // own. If it did, classification would be checked against one set of bytes and capability
            // measured against another — and the two could disagree indefinitely without a symptom.
            let rows: Vec<serde_json::Value> = SETUPS
                .iter()
                .map(|s| {
                    serde_json::json!({
                        "name": s.name,
                        "stack": s.stack,
                        "kind": s.kind,
                        "tool": s.tool.name(),
                        "required": s.tool.required(),
                        "must_include": s.must_include,
                        "must_avoid": s.must_avoid,
                        "body": coderoute_corpus::request_body(s, "auto"),
                    })
                })
                .collect();
            println!("{}", serde_json::to_string_pretty(&rows)?);
            return Ok(());
        }
        println!(
            "{:<40} {:<8} {:<10} {:<16} check",
            "setup", "stack", "kind", "tool"
        );
        for s in SETUPS.iter() {
            println!(
                "{:<40} {:<8} {:<10} {:<16} {}",
                s.name,
                s.stack,
                s.kind,
                s.tool.name(),
                if s.must_avoid.is_empty() {
                    s.must_include.join(" | ")
                } else {
                    format!(
                        "{}  NOT {}",
                        s.must_include.join(" | "),
                        s.must_avoid.join(" | ")
                    )
                }
            );
        }
        println!("\n{} setups", SETUPS.len());
        return Ok(());
    }

    let (lexical, semantic, harnesses, thinking) = coderoute_corpus::coverage();

    if dormant {
        if json {
            let rows: Vec<serde_json::Value> = lexical
                .dormant
                .iter()
                .map(|(axis, bucket, marker)| {
                    serde_json::json!({"axis": axis, "bucket": bucket, "marker": marker})
                })
                .collect();
            println!("{}", serde_json::to_string_pretty(&rows)?);
            return Ok(());
        }
        println!("markers no setup exercises — unverified vocabulary\n");
        println!("{:<7} {:<10} marker", "axis", "bucket");
        for (axis, bucket, marker) in &lexical.dormant {
            println!("{axis:<7} {bucket:<10} {marker:?}");
        }
        println!(
            "\n{} dormant of {} total",
            lexical.dormant.len(),
            lexical.exercised.len() + lexical.dormant.len()
        );
        return Ok(());
    }

    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "setups": SETUPS.len(),
                "lexical": {
                    "exercised": lexical.exercised.len(),
                    "dormant": lexical.dormant.len(),
                    "fraction": lexical.fraction(),
                },
                "harness": {
                    "occupied": harnesses.occupied.iter().map(|(h, n)| serde_json::json!({"harness": h, "setups": n})).collect::<Vec<_>>(),
                    "missing": harnesses.missing,
                },
                "thinking": {
                    "occupied": thinking.occupied.iter().map(|(m, n)| serde_json::json!({"mode": m, "setups": n})).collect::<Vec<_>>(),
                    "missing": thinking.missing,
                },
                "semantic": {
                    "occupied_cells": semantic.occupied.len(),
                    "grid_cells": semantic.grid_cells,
                    "fraction": semantic.fraction(),
                    "missing_stacks": semantic.missing_stacks,
                    "missing_kinds": semantic.missing_kinds,
                },
            }))?
        );
        return Ok(());
    }

    println!("corpus coverage map  ({} setups)", SETUPS.len());
    println!();
    println!("lexical — detection vocabulary exercised by the corpus");
    println!(
        "  {} of {} markers  ({:.0}%)",
        lexical.exercised.len(),
        lexical.exercised.len() + lexical.dormant.len(),
        lexical.fraction() * 100.0
    );
    println!(
        "  {} dormant — see `coderoute corpus --dormant`",
        lexical.dormant.len()
    );
    println!();
    println!("semantic — cells of the ecosystem x kind grid the corpus reaches");
    println!(
        "  {} of {} cells  ({:.0}%)",
        semantic.occupied.len(),
        semantic.grid_cells,
        semantic.fraction() * 100.0
    );
    println!();

    // The grid itself. A table is the only presentation where the shape of the gap is visible: a
    // corpus concentrated in one column reads very differently from one spread thin, and both can
    // report the same percentage.
    let kinds: Vec<&str> = coderoute_fingerprint::kind::KINDS
        .iter()
        .map(|(l, _)| *l)
        .collect();
    print!("  {:<8}", "");
    for k in &kinds {
        print!(" {:>9}", &k[..k.len().min(9)]);
    }
    println!();
    for (stack, _) in coderoute_fingerprint::stack::STACKS {
        print!("  {stack:<8}");
        for k in &kinds {
            let n = semantic
                .occupied
                .iter()
                .find(|(s, ck, _)| s == stack && ck == k)
                .map_or(0, |(_, _, n)| *n);
            if n == 0 {
                print!(" {:>9}", ".");
            } else {
                print!(" {n:>9}");
            }
        }
        println!();
    }
    println!();
    if !semantic.missing_stacks.is_empty() {
        println!(
            "  ecosystems with no setup: {}",
            semantic.missing_stacks.join(", ")
        );
    }
    if !semantic.missing_kinds.is_empty() {
        println!(
            "  kinds with no setup: {}",
            semantic.missing_kinds.join(", ")
        );
    }
    println!();
    println!("harness — which harnesses the corpus exercises");
    for (harness, n) in &harnesses.occupied {
        println!("  {harness:<18} {n}");
    }
    if !harnesses.missing.is_empty() {
        println!("  unexercised: {}", harnesses.missing.join(", "));
    }
    println!();
    println!(
        "An empty cell is not a neutral gap: it is a cell where every model's rate falls back to"
    );
    println!(
        "a coarser level or to the capability floor, and no report of learned rates would say so."
    );
    println!();
    println!("thinking — which reasoning modes the corpus exercises");
    for (mode, n) in &thinking.occupied {
        println!("  {mode:<18} {n}");
    }
    if !thinking.missing.is_empty() {
        println!("  unexercised: {}", thinking.missing.join(", "));
    }
    println!();
    println!("The harness row is the largest known gap. These prompts are bare request bodies, so");
    println!(
        "nothing here measures the axis that decides whether a tool call parses at all. Closing it"
    );
    println!("needs real harness captures, which `coderoute capture` can already harvest.");
    println!();
    println!(
        "The thinking row is cheaper to close: the same setups re-sent with a reasoning field"
    );
    println!("would populate it. Worth doing deliberately — reasoning tokens bill as output, so a");
    println!("corpus that quietly enabled high effort everywhere would cost several times more.");
    Ok(())
}

/// Show the derived learning class for each request, without contacting an upstream.
///
/// Deliberately offline and catalogue-free: the class is a property of the request alone, and needing
/// a snapshot or a credential to see it would make it awkward to check exactly when checking matters
/// — while assembling a benchmark, or while working out why a bucket is not filling.
fn classify(paths: &[std::path::PathBuf], continuation: bool, json: bool) -> Result<()> {
    if paths.is_empty() {
        anyhow::bail!("give at least one request body or capture record");
    }

    let mut rows = Vec::new();
    for path in paths {
        let raw = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let (body, dialect, _source) = extract_request(&raw).with_context(|| {
            format!(
                "{} is not a request body or a capture record",
                path.display()
            )
        })?;
        let fp = coderoute_fingerprint::fingerprint(&body, dialect)
            .with_context(|| format!("{} could not be fingerprinted", path.display()))?;
        // The same two calls the request path makes, in the same order, so what this prints is what
        // the service would record rather than a reimplementation that could drift from it. Kind comes
        // from the newest user turn for the same reason it does there — see `ingress::newest_turn`.
        let (stack, _head_kind) = coderoute_fingerprint::stack::detect_stack_and_kind(&body);
        let parsed: serde_json::Value =
            serde_json::from_slice(&body).unwrap_or(serde_json::Value::Null);
        let kind = coderoute_ingress::newest_turn::kind_of(&parsed, &body);
        // Every domain, not only the primary. A request drawing on three is scored on the weakest of
        // them, so a report showing one would not explain the number.
        let domains = coderoute_ingress::newest_turn::domains_of(&parsed, &body).join(",");
        // The dialect comes from the capture record, so a harvested Claude Code request classifies as
        // Claude Code here exactly as it would in the running service.
        let harness = coderoute_fingerprint::harness::detect(&body, dialect);
        // The thinking mode reads the parsed request, so this reports what the client actually declared
        // rather than what the prose suggests.
        let parsed: serde_json::Value =
            serde_json::from_slice(&body).unwrap_or(serde_json::Value::Null);
        let thinking = coderoute_fingerprint::thinking::detect(&parsed, &body);
        let class =
            coderoute_fingerprint::context_class(&fp, continuation, harness, stack, kind, thinking);
        // The whole chain, because the level a decision actually reads from is the first one with
        // evidence — showing only the finest rollup would misrepresent where a rate came from.
        let chain = coderoute_core::class::backoff_chain(&class).join(" -> ");
        rows.push((
            path.file_name().map_or_else(
                || path.display().to_string(),
                |n| n.to_string_lossy().into(),
            ),
            harness,
            stack,
            domains,
            kind,
            thinking,
            class,
            chain,
            fp.estimated_tokens,
            fp.tool_count,
        ));
    }

    if json {
        let out: Vec<serde_json::Value> = rows
            .iter()
            .map(
                |(name, harness, stack, domains, kind, thinking, class, chain, tokens, tools)| {
                    serde_json::json!({
                        "request": name,
                        "harness": harness,
                        "stack": stack,
                        "domains": domains.split(',').filter(|d| !d.is_empty()).collect::<Vec<_>>(),
                        "thinking": thinking,
                        "kind": kind,
                        "class": class,
                        "backoff": chain,
                        "estimated_tokens": tokens,
                        "tools": tools,
                    })
                },
            )
            .collect();
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(());
    }

    let width = rows.iter().map(|r| r.0.len()).max().unwrap_or(7).max(7);
    println!(
        "{:<width$}  {:<12} {:<8} {:<9} {:<9} {:>7} {:>5}  class",
        "request", "harness", "stack", "kind", "think", "tokens", "tools"
    );
    for (name, harness, stack, domains, kind, thinking, class, chain, tokens, tools) in &rows {
        println!(
            "{name:<width$}  {harness:<12} {stack:<8} {kind:<9} {thinking:<9} {tokens:>7} \
             {tools:>5}  {class}"
        );
        // The chain on its own line: it is the sequence a routing decision actually walks, and
        // squeezing it into a column would truncate the level the rate came from.
        println!("{:<width$}    backoff: {chain}", "");
        if domains.contains(',') {
            println!("{:<width$}    domains: {domains}", "");
        }
    }
    Ok(())
}

fn explain(
    config: &Config,
    path: &std::path::Path,
    incumbent: Option<&str>,
    remaining_turns: Option<f64>,
    preference: &str,
) -> Result<()> {
    use coderoute_catalog::{Catalog, MergedCatalog, Snapshot};
    use coderoute_core::{Constraints, RequestId, SessionKey, TenantId};
    use coderoute_router::{Incumbent, Preference, RouteRequest};

    let preference = match preference {
        "subscription-first" => Preference::SubscriptionFirst,
        "cheapest-known" => Preference::CheapestKnown,
        "widest-context" => Preference::WidestContext,
        other => anyhow::bail!("unknown --preference `{other}`"),
    };

    let raw = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let (body, dialect, source) = extract_request(&raw).with_context(|| {
        format!(
            "{} is not a request body or a capture record",
            path.display()
        )
    })?;

    let snap_path = snapshot_path(config);
    let snapshot = Snapshot::load(&snap_path).with_context(|| {
        format!(
            "no catalogue snapshot at {} — run `coderoute models` first",
            snap_path.display()
        )
    })?;
    let mut catalog = MergedCatalog::build_from_cards(snapshot.models);
    // Same measured facts the running service uses, or this command describes a
    // decision that would not actually be taken.
    apply_measured_from_traces(config, &mut catalog);
    let catalog = catalog;

    // --- fingerprint ---------------------------------------------------------
    let fp = coderoute_fingerprint::fingerprint(&body, dialect);

    println!("request");
    println!("  source              {source}");
    println!("  dialect             {dialect}");
    println!("  bytes               {}", body.len());
    if let Some(fp) = &fp {
        println!("  messages            {}", fp.message_count);
        println!("  content blocks      {}", fp.block_count);
        println!("  tools               {}", fp.tool_count);
        println!(
            "  cache breakpoints   {} of 4 used{}",
            fp.breakpoints,
            if fp.breakpoints >= 4 {
                "  (no slot left for translation)"
            } else {
                ""
            }
        );
        println!("  images              {}", fp.has_images);
        println!();
        println!("fingerprint");
        println!("  preamble            {}", &fp.preamble.to_hex()[..16]);
        println!("  anchor              {}", &fp.anchor.to_hex()[..16]);
        println!("  chain length        {}", fp.chain.len());
        println!(
            "  cacheable prefix    ~{} tokens ({} bytes)",
            fp.preamble_tokens(),
            fp.preamble_bytes
        );
        if fp.block_count > 20 {
            println!(
                "  NOTE                {} blocks exceeds the ~20-block breakpoint lookback;",
                fp.block_count
            );
            println!(
                "                      an intermediate breakpoint is needed or the cache misses"
            );
        }
    } else {
        println!("  fingerprint         unavailable (body did not parse)");
    }
    println!();

    // --- constraints ---------------------------------------------------------
    let value: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
    let requested_model = value
        .get("model")
        .and_then(|m| m.as_str())
        .unwrap_or("auto")
        .to_owned();

    let mut constraints = Constraints {
        estimated_input_tokens: coderoute_fingerprint::estimate_input_tokens(&body, dialect),
        reserved_output_tokens: value
            .get("max_tokens")
            .and_then(|m| m.as_u64())
            .map(|m| m as u32)
            .unwrap_or(config.router.default_output_reservation),
        ..Default::default()
    };
    // The same derivation the service uses. This command's whole purpose is to say what the service
    // would do, so a second copy here is not a duplication risk — it is a correctness bug waiting, and
    // it has already been one three times over.
    let requirements = coderoute_fingerprint::requirements::derive(&value, fp.as_ref(), &body);
    requirements.apply_to(&mut constraints);

    let (stack, _head_kind) = coderoute_fingerprint::stack::detect_stack_and_kind(&body);
    // Kind from the newest user turn, as the service does. `explain` disagreeing with the router about
    // what a request *is* would make it useless exactly when it is needed.
    let kind = coderoute_ingress::newest_turn::kind_of(&value, &body);
    let harness = coderoute_fingerprint::harness::detect(&body, dialect);
    let domains = coderoute_ingress::newest_turn::domains_of(&value, &body);
    // One class per knowledge domain, each keyed as if it were the primary. `explain` must score the way
    // the service scores, and the service takes the minimum across these.
    let domain_classes: Vec<String> = fp.as_ref().map_or_else(Vec::new, |f| {
        domains
            .iter()
            .map(|d| {
                coderoute_fingerprint::context_class(
                    f,
                    incumbent.is_some(),
                    harness,
                    d,
                    kind,
                    requirements.thinking,
                )
            })
            .collect()
    });

    let routing_class = fp.as_ref().map_or_else(
        || "unclassified".to_owned(),
        |f| {
            coderoute_fingerprint::context_class(
                f,
                incumbent.is_some(),
                harness,
                stack,
                kind,
                requirements.thinking,
            )
        },
    );

    println!("constraints");
    println!("  requested model     {requested_model}");
    let structural_input = constraints.estimated_input_tokens;
    println!(
        "  estimated input     {structural_input} tokens (structural, before per-model \
         correction)"
    );
    println!(
        "  reserved output     {} tokens",
        constraints.reserved_output_tokens
    );
    println!("  thinking mode       {}", requirements.thinking);
    // The key routing is actually keyed on. Printed because it was silently `unclassified` for the
    // project's whole history while outcomes accumulated under the derived class — two different keys,
    // so no learned rate could ever influence a decision, and nothing in this output said so.
    println!("  learning class      {routing_class}");
    // The full set, because a request drawing on several domains is scored on the weakest of them and a
    // report showing only the primary would not explain the number.
    println!(
        "  knowledge domains   {}",
        if domains.is_empty() {
            "none recognised".to_owned()
        } else {
            domains.join(", ")
        }
    );
    println!(
        "  requires            {}",
        if constraints.required.is_empty() {
            "nothing".to_owned()
        } else {
            constraints
                .required
                .iter()
                .map(|c| c.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        }
    );
    println!(
        "  total context need  {} tokens (incl. {} provider overhead)",
        constraints.total_context_needed(config.router.provider_overhead_tokens),
        config.router.provider_overhead_tokens
    );
    println!(
        "  required            {}",
        if constraints.required.is_empty() {
            "none".to_owned()
        } else {
            constraints
                .required
                .iter()
                .map(|c| c.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        }
    );
    println!();

    // --- selection -----------------------------------------------------------
    let incumbent_ctx = incumbent.map(|model| Incumbent {
        // `explain` has no session store to consult, so it describes a healthy incumbent. Stated rather
        // than defaulted: a `--failing-here` flag would let the session-evidence path be inspected too,
        // and its absence is why this reads `false`.
        failing_here: false,
        model: coderoute_core::ModelId::new(model),
        prefix_tokens: fp.as_ref().map_or(0, |f| f.preamble_tokens()),
        expected_remaining_turns: remaining_turns.unwrap_or(config.router.assumed_remaining_turns),
    });

    let session = SessionKey::new(
        TenantId::local(),
        fp.as_ref()
            .map_or(coderoute_core::PrefixHash::of(&body), |f| f.preamble),
        fp.as_ref()
            .map_or(coderoute_core::PrefixHash::of(&body), |f| f.anchor),
    );

    // `explain` shows what the running service would decide, so it applies the same
    // reachability filter — otherwise it would confidently recommend a model that 401s.
    let reachable = usable_upstreams(config);
    let req = RouteRequest {
        // The configured policy, so `explain` describes the decision the service would actually make
        // rather than the greedy one — the divergence between the two is exactly the kind of thing this
        // command exists to surface.
        policy: config.router.policy,
        domain_classes: &domain_classes,
        usable_upstreams: &reachable,
        // The derived class, not a placeholder. `explain` exists to say what the service would do, and
        // with "unclassified" here it described a decision made without any learned evidence — which
        // was true of the service too, and was the bug rather than a faithful report of it.
        task_class: &routing_class,
        request_id: RequestId::new("explain"),
        session,
        requested_model: &requested_model,
        constraints,
        failed: &[],
        preference,
        health_floor: config.router.health_floor,
        provider_overhead_tokens: config.router.provider_overhead_tokens,
        incumbent: incumbent_ctx,
        switch_hysteresis: config.router.switch_hysteresis,
    };

    let resolved = catalog.resolve(&requested_model);
    let pool: Vec<_> = catalog.all().to_vec();

    match coderoute_router::select(&pool, resolved, &req) {
        Ok(decision) => {
            let feasible: Vec<_> = decision
                .candidates
                .iter()
                .filter(|c| c.is_feasible())
                .collect();
            let rejected: Vec<_> = decision
                .candidates
                .iter()
                .filter(|c| !c.is_feasible())
                .collect();

            println!(
                "feasible ({} of {})",
                feasible.len(),
                decision.candidates.len()
            );
            for c in &feasible {
                let card = catalog.get(&c.model);
                let marker = if c.model == decision.chosen {
                    "->"
                } else {
                    "  "
                };
                let price = card
                    .filter(|k| k.pricing_is_known())
                    .map(|k| format!("${:.3}/Mtok in", k.declared.pricing.input_per_mtok))
                    .unwrap_or_else(|| "unpriced (subscription)".to_owned());
                println!("  {marker} {:<40} {price}", c.model.as_str());
            }
            println!();

            if !rejected.is_empty() {
                println!("rejected ({})", rejected.len());
                for c in &rejected {
                    println!(
                        "     {:<40} {}",
                        c.model.as_str(),
                        c.rejected.as_ref().map(|r| r.explain()).unwrap_or_default()
                    );
                }
                println!();
            }

            println!("decision");
            println!("  chosen              {}", decision.chosen);
            // The structural estimate is model-agnostic; what the chosen model will
            // actually be charged is not. Printing only the former made the measured
            // correction invisible in the one command whose job is to predict routing.
            if let Some(card) = catalog.get(&decision.chosen) {
                let corrected = card.correct_estimate(structural_input);
                let m = &card.measured;
                match (m.tokenizer_expansion, m.overhead_tokens) {
                    (Some(k), Some(o)) => println!(
                        "  corrected input     {corrected} tokens ({k:.2}x + {o:.0}, \
                         from {} samples)",
                        m.samples
                    ),
                    (Some(k), None) => println!(
                        "  corrected input     {corrected} tokens ({k:.2}x, ratio only — \
                         request sizes too clustered to separate a fixed overhead)"
                    ),
                    _ => println!(
                        "  corrected input     uncorrected — nothing measured for this \
                         model yet"
                    ),
                }
            }
            println!("  policy              {:?}", decision.policy);
            println!("  cost basis          {}", decision.cost_basis.as_str());
            println!("  rationale           {}", decision.rationale);
            if decision.cost_basis.expects_actual_cost() {
                println!("  predicted cost      ${:.6}", decision.predicted_cost_usd);
            } else {
                println!("  predicted cost      n/a — no per-token rate on this upstream");
            }

            if let Some(a) = &decision.switch {
                println!();
                println!("switch arithmetic");
                println!("  incumbent           {}", a.incumbent);
                println!("  cacheable prefix    {} tokens", a.prefix_tokens);
                println!("  stay (cache read)   ${:.6}", a.stay_cost_usd);
                println!("  switch (cache write)${:.6}", a.switch_cost_usd);
                if a.stay_cost_usd > 0.0 {
                    println!(
                        "  switch penalty      {:.2}x the cost of staying, this turn",
                        a.switch_cost_usd / a.stay_cost_usd
                    );
                }
                println!("  saving per turn     ${:.6}", a.saving_per_turn_usd);
                println!("  payback             {:.2} turns", a.payback_turns);
                println!(
                    "  expected remaining  {:.0} turns",
                    a.expected_remaining_turns
                );
                // The capability terms, which on an unpriced upstream are the only ones that decide
                // anything — every figure above is zero there. Printing them is what lets a switch on a
                // subscription route be understood at all.
                println!(
                    "  success on class    incumbent {:.2} -> challenger {:.2} ({:+.2})",
                    a.incumbent_success,
                    a.challenger_success,
                    a.challenger_success - a.incumbent_success
                );
                println!(
                    "  gain required       {:.2}  ({} prefix, ~{:.0} turns to amortise)",
                    a.required_gain, a.prefix_tokens, a.expected_remaining_turns
                );
                if a.incumbent_failing_here {
                    println!(
                        "  session evidence    the incumbent has been failing on this session"
                    );
                }
                println!(
                    "  verdict             {}",
                    // The reason, not a price verdict: a capability-driven switch reported
                    // "switch repays" while its payback was infinite.
                    a.reason().as_str()
                );
            } else if incumbent.is_some() {
                println!();
                println!("switch arithmetic     not applicable — see the rationale above");
            }
            Ok(())
        }
        Err(candidates) => {
            println!("NO FEASIBLE MODEL ({} considered)", candidates.len());
            for c in &candidates {
                println!(
                    "     {:<40} {}",
                    c.model.as_str(),
                    c.rejected.as_ref().map(|r| r.explain()).unwrap_or_default()
                );
            }
            anyhow::bail!("no model satisfies this request")
        }
    }
}

/// Pull a request body out of either a raw body or a capture record.
///
/// Accepting both means a captured fixture can be explained directly, which is the
/// common case — the request you want to understand is usually one you recorded.
fn extract_request(raw: &[u8]) -> Option<(Vec<u8>, coderoute_core::Dialect, String)> {
    use coderoute_core::Dialect;

    let value: serde_json::Value = serde_json::from_slice(raw).ok()?;

    // A capture record has `dialect` and a nested `request.body`.
    if let (Some(dialect), Some(body)) = (
        value.get("dialect").and_then(|d| d.as_str()),
        value.get("request").and_then(|r| r.get("body")),
    ) {
        let dialect: Dialect = dialect.parse().ok()?;
        let harness = value.get("harness").and_then(|h| h.as_str()).unwrap_or("?");
        return Some((
            serde_json::to_vec(body).ok()?,
            dialect,
            format!("capture record ({harness})"),
        ));
    }

    // Otherwise a raw body. `system` at the top level is the Anthropic tell; OpenAI
    // carries system messages inside `messages` instead.
    let dialect = if value.get("system").is_some() {
        Dialect::AnthropicMessages
    } else {
        Dialect::OpenAiChat
    };
    Some((raw.to_vec(), dialect, "raw request body".to_owned()))
}

/// Samples a model needs before its measured statistics are trusted.
///
/// Low, because the alternative is running on declared facts indefinitely — but not
/// one, because a single throttled request would otherwise peg a model's error rate at
/// 100% and route all traffic away from it.
const MIN_SAMPLES_FOR_MEASURED: u64 = 3;

/// Distinct sessions a (model, context class) bucket needs before it is used for routing.
///
/// Two purposes at once. It is the evidence floor — a bucket built from one session is noise. And it
/// is the k-anonymity guard: learning pools across every tenant's traffic, so a bucket small enough
/// to be attributable to a single tenant's sessions would turn a harmless aggregate into a
/// disclosure. Three is low for a privacy floor and is chosen for a deployment that is only starting
/// to accumulate data; it should rise as traffic does.
/// Disclosure floor: distinct sessions a bucket needs before it may be used.
///
/// Guards k-anonymity over a cross-tenant pool. See `coderoute_store::outcomes::success_posteriors`
/// for why this is separate from the evidence floor below.
const MIN_SESSIONS_FOR_LEARNING: u32 = 3;

/// Evidence floor: judged trials a bucket needs before its rate is worth routing on.
///
/// Three, matching the disclosure floor's original intent, and now stated independently: with a
/// `Beta(4, 1)` prior, three observations move the conservative estimate enough to separate a working
/// model from a broken one without a single bad trial dominating.
const MIN_OBSERVATIONS_FOR_LEARNING: u32 = 3;

/// Miss rate above which the cache alarm fires.
///
/// Not zero. A legitimate miss happens whenever a session's prefix crosses a TTL boundary
/// or the upstream evicts, so a zero-tolerance gate would fire on normal operation and be
/// switched off. 20% is loose enough to tolerate that and tight enough that a translation
/// bug — which misses *every* time — is unmissable.
const CACHE_MISS_THRESHOLD: f64 = 0.20;

/// Key prefix for session entries in a shared Redis.
///
/// Namespaced so a Redis shared with other services cannot collide, and so one deployment's
/// sessions are separable from another's on the same instance.
const SESSION_NAMESPACE: &str = "coderoute";

/// Seconds after which Redis expires a session by itself.
///
/// Expiry is delegated to Redis rather than swept: a cluster has no natural owner for a sweep, and
/// every instance running one would mean N instances scanning the same keyspace. Twelve hours is
/// well beyond any agent session's life while still bounding a slow leak.
const SESSION_TTL_SECS: u64 = 12 * 60 * 60;

/// Where issued keys live.
///
/// Fixed rather than configurable so `coderoute keys` and `coderoute serve` cannot disagree — a
/// mismatch would present to the operator as "my newly issued key does not work", with nothing in
/// either log to explain it.
const KEY_REGISTRY_PATH: &str = "data/keys.json";

/// Largest response body the cache will store.
///
/// Bounded so one enormous response cannot evict thousands of useful small ones. Well under
/// `server.max_body_bytes`, because a response near that size has no realistic chance of
/// being requested again identically.
const MAX_CACHE_ENTRY_BYTES: usize = 256 * 1024;

/// Eligible requests needed before the cache alarm means anything.
const MIN_SAMPLES_FOR_CACHE_ALARM: u64 = 10;

/// Path of the catalogue snapshot, alongside the trace store.
fn snapshot_path(config: &Config) -> PathBuf {
    PathBuf::from(&config.store.url)
        .parent()
        .unwrap_or_else(|| std::path::Path::new("data"))
        .join("catalog.json")
}

/// Carry probed tool support from the previous snapshot onto a freshly fetched catalogue.
///
/// A probe is an observation about an API surface, not a per-fetch fact. Without this, every
/// `coderoute models` run would reset probed upstreams to "no tool support" and make the whole fleet
/// infeasible until someone happened to pass `--probe-tools` again.
fn carry_forward_probes(
    previous: &coderoute_catalog::Snapshot,
    catalog: &mut coderoute_catalog::MergedCatalog,
) {
    use coderoute_catalog::Catalog;

    let known: std::collections::HashMap<&str, bool> = previous
        .models
        .iter()
        .filter_map(|c| c.measured.supports_tools.map(|v| (c.id.as_str(), v)))
        .collect();
    if known.is_empty() {
        return;
    }
    let ids: Vec<(coderoute_core::ModelId, bool)> = catalog
        .all()
        .iter()
        .filter_map(|c| {
            known
                .get(c.id.as_str())
                .map(|&v| (c.id.clone(), v))
                .filter(|_| c.measured.supports_tools.is_none())
        })
        .collect();
    for (id, verdict) in ids {
        catalog.set_probed_tools(&id, verdict);
    }
}

/// Probe tool support for every unprobed model on an upstream that publishes no capability metadata.
async fn probe_tool_support(
    client: &reqwest::Client,
    config: &Config,
    catalog: &mut coderoute_catalog::MergedCatalog,
) {
    use coderoute_catalog::{Catalog, probe};

    let pending: Vec<(coderoute_core::ModelId, coderoute_core::Upstream, String)> = catalog
        .all()
        .iter()
        .filter(|c| probe::needs_probing(c.upstream) && c.measured.supports_tools.is_none())
        .map(|c| (c.id.clone(), c.upstream, c.upstream_model.clone()))
        .collect();

    if pending.is_empty() {
        return;
    }
    eprintln!("probing tool support on {} model(s)", pending.len());

    for (id, upstream, upstream_model) in pending {
        let Some(up) = config.upstreams.get(upstream.as_str()) else {
            continue;
        };
        let Ok(key) = std::env::var(&up.api_key_env) else {
            eprintln!("  {id}: {} is not set, skipped", up.api_key_env);
            continue;
        };
        let outcome = probe::probe_tools(client, &up.base_url, &key, &upstream_model).await;
        match outcome.verdict() {
            Some(v) => {
                catalog.set_probed_tools(&id, v);
                eprintln!("  {id}: tools {}", if v { "accepted" } else { "refused" });
            }
            None => eprintln!("  {id}: inconclusive ({outcome:?})"),
        }
    }
}

async fn run_models(
    config: Config,
    diff: bool,
    offline: bool,
    upstream: Option<String>,
    json: bool,
    probe_tools: bool,
) -> Result<()> {
    use coderoute_catalog::{MergedCatalog, Snapshot};

    let overlay = coderoute_catalog::load_overlay(&config).context("loading model overlay")?;
    let snap_path = snapshot_path(&config);
    // A parse failure is not the same as an absent file, and `.ok()` conflated them: an unreadable
    // snapshot reported "no snapshot exists at data/catalog.json" while the file sat there at 395KB,
    // sending anyone who hit it to look for a missing file. Say which it is.
    let previous = match Snapshot::load(&snap_path) {
        Ok(s) => Some(s),
        Err(e) if !snap_path.exists() => {
            tracing::debug!("no catalogue snapshot at {}: {e}", snap_path.display());
            None
        }
        Err(e) => {
            tracing::warn!(
                "catalogue snapshot at {} exists but could not be read: {e}",
                snap_path.display()
            );
            None
        }
    };

    let (catalog, errors, fetched_at, from_cache) = if offline {
        let Some(prev) = previous.clone() else {
            anyhow::bail!(
                "--offline requested but no usable snapshot at {}.\n\
                 Run `coderoute models` once with network access first.",
                snap_path.display()
            );
        };
        let cat = MergedCatalog::build_from_cards(prev.models.clone());
        (cat, prev.errors.clone(), prev.fetched_at.clone(), true)
    } else {
        let client = reqwest::Client::builder()
            .user_agent(coderoute_egress::USER_AGENT)
            .connect_timeout(Duration::from_secs(15))
            .timeout(Duration::from_secs(60))
            .build()
            .context("building HTTP client")?;

        let (cat, errors) = coderoute_catalog::refresh(&client, &config, &overlay).await;

        if cat.is_empty() {
            // Serving a stale catalogue beats failing: a stale price is far better
            // than an outage. But say so, rather than presenting it as fresh.
            if config.catalog.serve_stale_on_error {
                if let Some(prev) = previous.clone() {
                    eprintln!(
                        "warning: every upstream failed; serving the cached snapshot \
                         from {}",
                        prev.fetched_at
                    );
                    for e in &errors {
                        eprintln!("  {e}");
                    }
                    let cat = MergedCatalog::build_from_cards(prev.models.clone());
                    render_models_labelled(
                        &cat,
                        &prev.errors,
                        &prev.fetched_at,
                        upstream.as_deref(),
                        json,
                        "cached from",
                    );
                    return Ok(());
                }
            }
            anyhow::bail!(
                "no models available and no cached snapshot.\n{}",
                errors.join("\n")
            );
        }

        // Tool support is established by probe, not by refetching, so it has to survive a refresh —
        // otherwise every fetch drops the whole fleet back to "no tools" until someone reprobes.
        let mut cat = cat;
        if let Some(prev) = previous.as_ref() {
            carry_forward_probes(prev, &mut cat);
        }
        if probe_tools {
            probe_tool_support(&client, &config, &mut cat).await;
        }

        let now = now_rfc3339();
        let snapshot = Snapshot::new(&cat, errors.clone(), now.clone());
        snapshot
            .save(&snap_path)
            .with_context(|| format!("writing {}", snap_path.display()))?;
        (cat, errors, now, false)
    };

    // Measured facts are shown alongside declared ones, never merged into them.
    // The catalogue as fetched, before anything learned is applied. Kept so each re-learning pass can
    // re-derive from a pristine base: applying onto an already-applied catalogue would layer this hour's
    // rates over last hour's, and a class that stopped appearing in the evidence would keep its old rate
    // forever rather than reverting to the capability floor.
    let base_catalog = std::sync::Arc::new(catalog);
    let mut catalog = (*base_catalog).clone();
    apply_measured_from_traces(&config, &mut catalog);

    if diff {
        let Some(prev) = previous else {
            println!(
                "no previous snapshot to diff against; one has been written to {}",
                snap_path.display()
            );
            return Ok(());
        };
        let current = Snapshot::new(&catalog, errors, fetched_at);
        print!("{}", prev.diff(&current).render());
        return Ok(());
    }

    render_models_labelled(
        &catalog,
        &errors,
        &fetched_at,
        upstream.as_deref(),
        json,
        if from_cache { "cached from" } else { "fetched" },
    );
    Ok(())
}

fn render_models_labelled(
    catalog: &impl coderoute_catalog::Catalog,
    errors: &[String],
    fetched_at: &str,
    upstream_filter: Option<&str>,
    json: bool,
    // "fetched" or "cached from" — a cached catalogue must not be presented as a
    // fresh one, or a stale price reads as a current one.
    verb: &str,
) {
    let cards: Vec<_> = catalog
        .all()
        .iter()
        .filter(|c| upstream_filter.is_none_or(|u| c.upstream.as_str() == u))
        .collect();

    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&cards)
                .unwrap_or_else(|e| format!("{{\"error\":\"{e}\"}}"))
        );
        return;
    }

    println!("catalogue {verb} {fetched_at}  ({} models)", cards.len());
    if !errors.is_empty() {
        println!("\nincomplete — these upstreams did not contribute:");
        for e in errors {
            println!("  {e}");
        }
    }
    println!();
    println!("declared{:>96}measured", "");
    println!(
        "{:<40} {:>9} {:>9} {:>9} {:>5} {:>6} {:>4} | {:>4} {:>7} {:>11} {:>8} {:>6}",
        "model",
        "ctx",
        "$in/Mtok",
        "$out/Mtok",
        "cache",
        "policy",
        "tool",
        "n",
        "lat p50",
        "tok correct",
        "decline",
        "health"
    );
    println!("{}", "-".repeat(138));

    for c in &cards {
        let d = &c.declared;
        // "?" rather than "0.00": an unpriced model is not a free one, and the
        // table must not let a reader conclude otherwise.
        let (price_in, price_out) = if c.pricing_is_known() {
            (
                format!("{:.3}", d.pricing.input_per_mtok),
                format!("{:.3}", d.pricing.output_per_mtok),
            )
        } else {
            ("?".to_owned(), "?".to_owned())
        };
        let ctx = if d.context_window == 0 {
            "?".to_owned()
        } else {
            format!("{}", d.context_window)
        };
        let out = if d.max_output_tokens == 0 {
            "?".to_owned()
        } else {
            format!("{}", d.max_output_tokens)
        };
        let cache = if d.cache.supported {
            format!("{}", d.cache.min_prefix_tokens)
        } else {
            "no".to_owned()
        };
        let policy = match d.data_policy {
            coderoute_core::DataPolicy::Deny => "zdr",
            coderoute_core::DataPolicy::Allow => "allow",
            coderoute_core::DataPolicy::Unknown => "?",
        };
        // Absent measurements print as "-", never as 0. Unmeasured and zero lead to
        // opposite conclusions about a model.
        let m = &c.measured;
        let samples = if m.samples == 0 {
            "-".to_owned()
        } else {
            m.samples.to_string()
        };
        let latency = m
            .latency_p50_ms
            .map(|v| format!("{v}ms"))
            .unwrap_or_else(|| "-".to_owned());
        let expand = match (m.tokenizer_expansion, m.overhead_tokens) {
            (Some(k), Some(o)) => format!("{k:.2}x+{o:.0}"),
            (Some(k), None) => format!("{k:.2}x?"),
            _ => "-".to_owned(),
        };
        let health = if m.samples == 0 {
            "-".to_owned()
        } else {
            format!("{:.2}", c.health)
        };
        let decline = m
            .reliability
            .tool_decline_rate
            .map(|rate| format!("{:.0}%", rate * 100.0))
            .unwrap_or_else(|| "-".to_owned());

        println!(
            "{:<40} {:>9} {:>9} {:>9} {:>5} {:>6} {:>4} | {:>4} {:>7} {:>11} {:>8} {:>6}",
            truncate(c.id.as_str(), 40),
            ctx,
            price_in,
            price_out,
            cache,
            policy,
            if d.supports_tools { "yes" } else { "no" },
            samples,
            latency,
            expand,
            decline,
            health,
        );
        let _ = out;
    }

    // Gaps are reported, not left for the reader to notice. An unpriced or unsized
    // model cannot be routed on cost or context, so a long list here means the
    // router is largely flying blind.
    let unpriced = cards.iter().filter(|c| !c.pricing_is_known()).count();
    let no_ctx = cards
        .iter()
        .filter(|c| c.declared.context_window == 0)
        .count();
    let uncached = cards.iter().filter(|c| !c.declared.cache.supported).count();
    let unknown_policy = cards
        .iter()
        .filter(|c| c.declared.data_policy == coderoute_core::DataPolicy::Unknown)
        .count();

    println!();
    println!("gaps ('?' above — supply these in models.overlay.toml):");
    println!("  no pricing          {unpriced:>4}  cannot be compared on cost");
    println!("  no context window   {no_ctx:>4}  cannot be checked for feasibility");
    println!("  no prompt cache     {uncached:>4}  assumed absent until proven");
    println!("  unknown data policy {unknown_policy:>4}  fails closed: cannot serve a ZDR tenant");
}

fn truncate(s: &str, max: usize) -> String {
    if s.len() <= max {
        s.to_owned()
    } else {
        format!("{}…", &s[..max.saturating_sub(1)])
    }
}

/// Current time as RFC 3339 in UTC.
///
/// Uses the `time` crate, which the key-expiry arithmetic requires anyway. It previously hand-rolled
/// the calendar conversion to avoid that dependency, and fell back to the literal string "unknown"
/// on failure — which would have written an audit entry stamped `at: "unknown"` and computed a key
/// expiry from it.
fn now_rfc3339() -> String {
    time::OffsetDateTime::now_utc()
        .format(&time::format_description::well_known::Rfc3339)
        .unwrap_or_else(|_| "1970-01-01T00:00:00Z".to_owned())
}

#[derive(Subcommand)]
enum TenantAction {
    /// Show every tenant's policy.
    List,
    /// Change a tenant's policy. Only the flags given are altered.
    Set {
        tenant: String,
        /// Require providers that do not retain data.
        #[arg(long)]
        zdr: bool,
        /// Allow providers that retain data.
        #[arg(long, conflicts_with = "zdr")]
        no_zdr: bool,
        /// Restrict routing to these models. Repeatable. Empty means no restriction.
        #[arg(long = "allow-model", value_name = "MODEL")]
        allow_models: Vec<String>,
        /// Clear the model allowlist.
        #[arg(long, conflicts_with = "allow_models")]
        allow_any_model: bool,
        /// Routing profile: `coding` or `hermes`.
        #[arg(long)]
        profile: Option<String>,
        /// Trust-domain key pool.
        #[arg(long)]
        pool: Option<String>,
        /// Give this tenant its own upstream credential.
        #[arg(long)]
        dedicated_key: bool,
        /// Put this tenant back on a shared pool.
        #[arg(long, conflicts_with = "dedicated_key")]
        shared_key: bool,
        /// Latency ceiling in milliseconds.
        #[arg(long)]
        latency_budget_ms: Option<u32>,
        /// Sustained requests per second.
        #[arg(long)]
        quota_rate: Option<f64>,
        /// Burst capacity in requests.
        #[arg(long)]
        quota_burst: Option<f64>,
    },
}

/// Inspect and edit per-tenant policy, recording every change in the audit log.
fn run_tenant(
    action: TenantAction,
    registry_path: &std::path::Path,
    audit_path: &std::path::Path,
) -> Result<()> {
    use coderoute_tenant::Registry;

    let mut registry = Registry::load(registry_path)
        .with_context(|| format!("loading {}", registry_path.display()))?;

    match action {
        TenantAction::List => {
            println!(
                "{:<20} {:<8} {:<5} {:<14} {:<5} allowlist",
                "tenant", "profile", "zdr", "pool", "dedi"
            );
            println!("{}", "-".repeat(76));
            for t in registry.tenants() {
                println!(
                    "{:<20} {:<8} {:<5} {:<14} {:<5} {}",
                    truncate(t.id.as_str(), 20),
                    truncate(&t.profile, 8),
                    if t.zdr_required { "yes" } else { "no" },
                    truncate(&t.key_pool, 14),
                    if t.dedicated_key { "yes" } else { "no" },
                    if t.model_allowlist.is_empty() {
                        "(any)".to_owned()
                    } else {
                        t.model_allowlist
                            .iter()
                            .map(|m| m.as_str().to_owned())
                            .collect::<Vec<_>>()
                            .join(",")
                    }
                );
            }
        }
        TenantAction::Set {
            tenant,
            zdr,
            no_zdr,
            allow_models,
            allow_any_model,
            profile,
            pool,
            dedicated_key,
            shared_key,
            latency_budget_ms,
            quota_rate,
            quota_burst,
        } => {
            let id = coderoute_core::TenantId::new(&tenant);
            // Refused rather than created. A typo here would silently make a *new* tenant with
            // default policy while the operator believed they had tightened an existing one —
            // and for `--zdr` that is a compliance failure that reads as success.
            let mut current = registry.tenant(&id).cloned().ok_or_else(|| {
                anyhow::anyhow!(
                    "no tenant `{tenant}`. Create one with `coderoute keys issue {tenant}` — \
                     this command will not create it, because a typo would otherwise look like \
                     a successful policy change"
                )
            })?;

            let mut changes: Vec<String> = Vec::new();
            if zdr && !current.zdr_required {
                current.zdr_required = true;
                changes.push("zdr_required=true".into());
            }
            if no_zdr && current.zdr_required {
                current.zdr_required = false;
                changes.push("zdr_required=false".into());
            }
            if allow_any_model && !current.model_allowlist.is_empty() {
                current.model_allowlist.clear();
                changes.push("model_allowlist=(any)".into());
            }
            if !allow_models.is_empty() {
                current.model_allowlist = allow_models
                    .iter()
                    .map(coderoute_core::ModelId::new)
                    .collect();
                changes.push(format!("model_allowlist={}", allow_models.join(",")));
            }
            if let Some(p) = profile {
                changes.push(format!("profile={p}"));
                current.profile = p;
            }
            if let Some(p) = pool {
                changes.push(format!("key_pool={p}"));
                current.key_pool = p;
            }
            if dedicated_key && !current.dedicated_key {
                current.dedicated_key = true;
                changes.push("dedicated_key=true".into());
            }
            if shared_key && current.dedicated_key {
                current.dedicated_key = false;
                changes.push("dedicated_key=false".into());
            }
            if let Some(ms) = latency_budget_ms {
                changes.push(format!("latency_budget_ms={ms}"));
                current.latency_budget_ms = Some(ms);
            }
            if quota_rate.is_some() || quota_burst.is_some() {
                let existing = current.quota.unwrap_or_default();
                let quota = coderoute_tenant::Quota {
                    rate_per_sec: quota_rate.unwrap_or(existing.rate_per_sec),
                    burst: quota_burst.unwrap_or(existing.burst),
                };
                changes.push(format!(
                    "quota={}/s burst={}",
                    quota.rate_per_sec, quota.burst
                ));
                current.quota = Some(quota);
            }

            if changes.is_empty() {
                println!("no change — every flag given already matches the current policy");
                return Ok(());
            }

            let zdr_tightened = changes.iter().any(|c| c == "zdr_required=true");
            registry.add_tenant(current);
            registry.save(registry_path)?;

            let now = now_rfc3339();
            let actor = std::env::var("USER").unwrap_or_else(|_| "unknown".into());
            coderoute_store::AuditLog::at(audit_path).append(
                &now,
                "tenant.policy_changed",
                &actor,
                &tenant,
                &changes.join(" "),
            )?;

            println!("tenant {tenant}: {}", changes.join(" "));
            println!();
            println!(
                "Running instances apply this within {}s — they re-read the registry",
                coderoute_tenant::RELOAD_INTERVAL.as_secs()
            );
            println!("when it changes, so no restart is needed.");
            if zdr_tightened {
                // Said explicitly because the cost is otherwise invisible and someone will ask
                // why this tenant's bill jumped on the day their policy changed.
                println!();
                println!("A ZDR requirement can make a live session's warm model infeasible. The");
                println!("next turn will move to a compliant model and rebuild its prefix cache,");
                println!("which costs up to 4x on that turn. Policy beats cache economics.");
            }
        }
    }
    Ok(())
}

#[derive(Subcommand)]
enum KeyAction {
    /// Issue a new key for a tenant. The secret is printed once and never stored.
    Issue {
        tenant: String,
        #[arg(long, default_value = "")]
        label: String,
    },
    /// Issue a replacement and put the old key on a grace period.
    Rotate {
        /// Public id of the key being replaced.
        public_id: String,
        /// Days the old key keeps working, so the tenant can deploy the replacement.
        ///
        /// Not zero-able here: an immediate cutover is a revocation, and conflating the two is
        /// how a routine rotation becomes an outage.
        #[arg(long, default_value_t = 7)]
        grace_days: u32,
    },
    /// Revoke immediately. For a compromised key — grace would extend the breach.
    Revoke { public_id: String },
    /// List keys without revealing anything that authenticates.
    List,
    /// Verify the audit chain and print its tip.
    Audit,
}

/// Manage tenant keys, recording every mutation in the audit log.
fn run_keys(
    action: KeyAction,
    registry_path: &std::path::Path,
    audit_path: &std::path::Path,
) -> Result<()> {
    use coderoute_tenant::Registry;

    let audit = coderoute_store::AuditLog::at(audit_path);
    let now = now_rfc3339();
    // The operator, as far as this process can tell. Not authentication — it is a hint for whoever
    // reads the log later, and labelling it honestly is better than implying it was verified.
    let actor = std::env::var("USER").unwrap_or_else(|_| "unknown".into());

    let mut registry = Registry::load(registry_path)
        .with_context(|| format!("loading {}", registry_path.display()))?;

    match action {
        KeyAction::Issue { tenant, label } => {
            // The tenant must exist, or the key is dead on arrival: authentication resolves the
            // key to a tenant record and fails closed when there is none. Issuing a key without
            // registering its tenant produced a credential that returned 401 with nothing in
            // either log to explain it — found by running the flow end to end, not by a unit test,
            // because every unit test registered the tenant by hand.
            let id = coderoute_core::TenantId::new(&tenant);
            let created = !registry.has_tenant(&id);
            if created {
                let mut new_tenant = coderoute_tenant::Tenant::local();
                new_tenant.id = id.clone();
                registry.add_tenant(new_tenant);
                audit.append(&now, "tenant.created", &actor, &tenant, "default policy")?;
            }

            let issued = coderoute_tenant::issue(&id, &label, &now, random_32()?);
            registry.add_key(issued.record.clone());
            registry.save(registry_path)?;
            audit.append(
                &now,
                "key.issued",
                &actor,
                &issued.record.public_id,
                &format!("tenant={tenant} label={label}"),
            )?;

            println!("public id   {}", issued.record.public_id);
            println!("tenant      {tenant}");
            if created {
                // Said out loud: a typo in the tenant name silently creates a NEW tenant rather
                // than erroring, and it gets the default policy — which does not require ZDR.
                println!();
                println!("Created tenant `{tenant}` with the default policy (no ZDR requirement,");
                println!("no model allowlist, shared key pool). Check `coderoute keys list` if");
                println!("you expected an existing tenant — a typo makes a new one.");
            }
            println!();
            println!("{}", issued.secret);
            println!();
            // Said plainly because it is not recoverable. Only the hash is stored.
            println!("This secret is shown ONCE and is not stored anywhere. Capture it now.");
        }
        KeyAction::Rotate {
            public_id,
            grace_days,
        } => {
            let expires = plus_days(&now, grace_days.max(1));
            let issued = registry
                .rotate(&public_id, &expires, &now, random_32()?)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            registry.save(registry_path)?;
            audit.append(
                &now,
                "key.rotated",
                &actor,
                &public_id,
                &format!(
                    "replacement={} old_expires_at={expires}",
                    issued.record.public_id
                ),
            )?;

            println!("replaced    {public_id}  (works until {expires})");
            println!("new id      {}", issued.record.public_id);
            println!();
            println!("{}", issued.secret);
            println!();
            println!("Both keys work until the expiry above. Deploy this one, then");
            println!("`coderoute keys revoke {public_id}` once nothing is using it.");
        }
        KeyAction::Revoke { public_id } => {
            if !registry.revoke(&public_id) {
                anyhow::bail!("no key with public id `{public_id}`");
            }
            registry.save(registry_path)?;
            audit.append(&now, "key.revoked", &actor, &public_id, "")?;
            println!("revoked {public_id} — it stops working immediately");
        }
        KeyAction::List => {
            // Public ids and metadata only. Nothing here authenticates as anything.
            println!(
                "{:<20} {:<20} {:<22} expires",
                "public id", "tenant", "issued"
            );
            println!("{}", "-".repeat(78));
            for record in registry.keys() {
                println!(
                    "{:<20} {:<20} {:<22} {}",
                    record.public_id,
                    truncate(record.tenant.as_str(), 20),
                    record.issued_at,
                    record.expires_at.as_deref().unwrap_or("-"),
                );
            }
        }
        KeyAction::Audit => {
            let entries = audit.entries()?;
            println!(
                "{:<5} {:<22} {:<16} {:<20} actor",
                "seq", "at", "action", "subject"
            );
            println!("{}", "-".repeat(86));
            for e in &entries {
                println!(
                    "{:<5} {:<22} {:<16} {:<20} {}",
                    e.seq,
                    e.at,
                    e.action,
                    truncate(&e.subject, 20),
                    e.actor
                );
            }
            println!();
            match audit.verify()? {
                None => println!("chain           intact across {} entries", entries.len()),
                Some(seq) => println!("chain           BROKEN at entry {seq}"),
            }
            println!("tip             {}", audit.tip()?);
            println!();
            println!("  The chain makes tampering DETECTABLE, not impossible: this service can");
            println!("  write the log, so it can rewrite an entry and recompute every hash after");
            println!("  it. Copy the tip somewhere this service cannot reach — then a rewritten");
            println!("  history contradicts an anchor it cannot alter.");
        }
    }
    Ok(())
}

/// 32 bytes from the OS CSPRNG.
///
/// Read from `/dev/urandom` rather than a userspace PRNG: the entire security of a key is that the
/// secret is unguessable, so the source has to be the one the kernel maintains.
fn random_32() -> Result<[u8; 32]> {
    use std::io::Read;
    let mut buf = [0u8; 32];
    std::fs::File::open("/dev/urandom")
        .context("opening /dev/urandom for key material")?
        .read_exact(&mut buf)
        .context("reading key material")?;
    Ok(buf)
}

/// RFC 3339 `days` after `from`.
fn plus_days(from: &str, days: u32) -> String {
    let parsed = time::OffsetDateTime::parse(from, &time::format_description::well_known::Rfc3339)
        .unwrap_or_else(|_| time::OffsetDateTime::now_utc());
    (parsed + time::Duration::days(i64::from(days)))
        .format(&time::format_description::well_known::Rfc3339)
        .unwrap_or_else(|_| from.to_owned())
}

/// Aggregate per-tenant spend across a cluster and report drift against an invoice.
fn report_rollup(instances: &[String], invoice_usd: Option<f64>) -> Result<()> {
    let parsed: Vec<coderoute_store::Instance> = instances
        .iter()
        .map(|spec| {
            let (name, path) = spec
                .split_once('=')
                .ok_or_else(|| anyhow::anyhow!("--instance expects NAME=PATH, got `{spec}`"))?;
            Ok(coderoute_store::Instance {
                name: name.to_owned(),
                path: PathBuf::from(path),
            })
        })
        .collect::<Result<_>>()?;

    let rollup = coderoute_store::Rollup::across(&parsed);

    println!(
        "instances       {} of {} read",
        rollup.instances_read,
        parsed.len()
    );
    if !rollup.is_complete() {
        // Loud, and first. An incomplete rollup under-reports attributed spend, which against
        // an invoice looks exactly like a billing gap — so the reader has to know before they
        // see any total.
        println!("\nINCOMPLETE — these instances could not be read:");
        for (name, why) in &rollup.missing {
            println!("  {name:<16} {why}");
        }
        // One `println!` per line. A `\`-continued literal keeps its source indentation, which
        // has silently mangled four user-facing messages in this project so far — including
        // this one, until the rendered output was actually read.
        println!("  Totals below are a FLOOR, not a total. An unread instance lowers");
        println!("  attributed spend, which reads as under-attribution against the invoice");
        println!("  — the same signature as a billing gap. Do not reconcile from this.");
    }

    println!(
        "\n{:<24} {:>14} {:>13} {:>13}",
        "tenant", "attributed USD", "unreconciled", "subscription"
    );
    println!("{}", "-".repeat(68));
    let mut tenants: Vec<&String> = rollup
        .per_tenant_usd
        .keys()
        .chain(rollup.unreconciled.keys())
        .chain(rollup.subscription.keys())
        .collect();
    tenants.sort();
    tenants.dedup();
    for tenant in tenants {
        println!(
            "{:<24} {:>14.6} {:>13} {:>13}",
            truncate(tenant, 24),
            rollup.per_tenant_usd.get(tenant).copied().unwrap_or(0.0),
            rollup.unreconciled.get(tenant).copied().unwrap_or(0),
            rollup.subscription.get(tenant).copied().unwrap_or(0),
        );
    }
    println!("{}", "-".repeat(68));
    println!(
        "{:<24} {:>14.6} {:>13} {:>13}",
        "total",
        rollup.total_usd(),
        rollup.total_unreconciled(),
        rollup.total_subscription(),
    );

    // A zero total means two opposite things, and the reader cannot tell them apart from the
    // number alone.
    if !rollup.saw_traffic() {
        println!("\n  No traffic in any instance's traces.");
    } else if rollup.per_tenant_usd.is_empty() {
        println!();
        println!("  Nothing to attribute: every request went to a subscription upstream,");
        println!("  which publishes no per-token rate. A zero total here means \"no metered");
        println!(
            "  spend\", NOT \"no usage\" — {} request(s) were served.",
            rollup.total_subscription()
        );
    }

    if let Some(invoice) = invoice_usd {
        println!();
        match rollup.drift_against(invoice) {
            Some(drift) => {
                println!("invoice         ${invoice:.6}");
                println!(
                    "drift           {:+.2}%  ({})",
                    drift * 100.0,
                    if drift > 0.0 {
                        "attributed MORE than invoiced — suspect double counting"
                    } else if drift < 0.0 {
                        "attributed LESS than invoiced — suspect lost records"
                    } else {
                        "exact"
                    }
                );
            }
            None if !rollup.is_complete() => println!(
                "drift           refused — the rollup is incomplete, so a drift figure \
would point at the wrong cause"
            ),
            None => println!("drift           n/a — the invoice must be positive"),
        }
    }
    Ok(())
}

fn report_traces(config: &Config, tenant: Option<&str>) -> Result<()> {
    let path = PathBuf::from(&config.store.url);
    if !path.exists() {
        println!("no trace store at {} yet", path.display());
        return Ok(());
    }
    let store = TraceStore::open(&path).context("opening trace store")?;
    println!("decisions: {}", store.decision_count()?);

    // The cache-preservation alarm. Printed unconditionally, including when it has nothing
    // to say — an alarm you have to remember to check is not an alarm, and this one is
    // inert on the current catalogue for a reason worth stating out loud.
    let alarm = store.cache_alarm()?;
    match alarm.miss_rate() {
        None => println!(
            "cache alarm:  n/a — no request was eligible for a cache read. Every catalogue \n\
             \u{20}             model is a subscription route with no declared prompt cache, so \n\
             \u{20}             this is inert by construction, not a clean bill of health."
        ),
        Some(rate) => {
            println!(
                "cache alarm:  {:.1}% miss over {} eligible request(s), {} prefix tokens read",
                rate * 100.0,
                alarm.eligible,
                alarm.tokens_read
            );
            if alarm.fires(CACHE_MISS_THRESHOLD, MIN_SAMPLES_FOR_CACHE_ALARM) {
                println!(
                    "              ALARM: above the {:.0}% threshold. A cached prefix that \n\
                     \u{20}             stops being read is usually non-deterministic translation \n\
                     \u{20}             — see docs/cache-economics.md.",
                    CACHE_MISS_THRESHOLD * 100.0
                );
            }
        }
    }

    if let Some(t) = tenant {
        let tenant = coderoute_core::TenantId::new(t);
        println!(
            "unreconciled requests for {tenant}: {}",
            store.unreconciled_count(&tenant)?
        );
    }
    Ok(())
}
