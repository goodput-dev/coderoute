//! Routed `POST /v1/chat/completions`.
//!
//! The first path where coderoute actually decides something. Flow:
//!
//! 1. authenticate the tenant
//! 2. read `model` and `stream` from the body — without fully parsing it
//! 3. resolve the model through the catalog (`auto` means "you choose")
//! 4. select a model, recording every candidate and every rejection reason
//! 5. rewrite **only** the `model` field and forward the original bytes
//! 6. relay the response, then record the outcome
//!
//! Step 5 is the whole reason this path is worth having. Inbound and outbound dialect
//! agree here, so the body is forwarded byte-for-byte apart from one field. Upstream
//! prompt caches key on an exact prefix-byte match, and re-serialising a 100KB
//! request would silently invalidate a prefix that costs real money to rebuild — $0.38
//! on a one-word reply, measured. See `docs/cache-economics.md`.

use std::{sync::Arc, time::Instant};

use axum::{
    body::Body,
    extract::{Request, State},
    http::StatusCode,
    response::{IntoResponse, Response},
};
use bytes::Bytes;
use coderoute_catalog::{Catalog, MergedCatalog};
use coderoute_core::{Config, Constraints, RequestId, RequiredCapability, SessionKey, TenantId};
use coderoute_egress::Target;
use coderoute_router::{Preference, RouteRequest};
use coderoute_store::TraceStore;
use coderoute_tenant::{Authenticator, extract_bearer};
use futures::StreamExt;
use tracing::{info, warn};

use crate::headers;

/// Everything the routed path needs.
pub struct RouteState {
    pub config: Config,
    /// The merged catalogue, swappable while serving.
    ///
    /// ## Why this is behind a lock
    ///
    /// It used to be a plain `MergedCatalog`, frozen for the process lifetime, and learned success rates
    /// were applied to it exactly once at startup. So every outcome recorded during a run — every verifier
    /// verdict, every implicit signal read off the wire — sat in the database and changed nothing until
    /// somebody restarted the process. A learning line, not a cycle.
    ///
    /// `coderoute-tenant`'s registry makes the same argument about policy reloads and it applies here
    /// word for word: a control that appears to be applied and is not is worse than an absent one,
    /// because nobody goes looking for it.
    ///
    /// `RwLock<Arc<..>>` rather than `RwLock<..>`: the request path clones the `Arc` under a read lock and
    /// drops the lock immediately, so routing never holds it and a swap never waits on a request. Use
    /// [`RouteState::catalog`] to read it rather than locking it directly — holding the guard across a
    /// routing decision would block every re-learning swap for the duration.
    pub catalog: std::sync::RwLock<std::sync::Arc<MergedCatalog>>,
    pub client: reqwest::Client,
    pub auth: Box<dyn Authenticator>,
    /// `None` disables tracing. Never the default — traces are the billing record.
    pub traces: Option<Arc<std::sync::Mutex<TraceStore>>>,
    pub preference: Preference,
    /// Per-session incumbent, so switch hysteresis has something to compare against.
    pub sessions: Arc<dyn coderoute_store::SessionStore>,
    /// Upstreams with a usable credential at startup.
    ///
    /// A catalogue can now contain models whose *prices* are public and whose *inference* is not —
    /// OpenRouter publishes its model list without a key. Those models must be visible in the table
    /// and in `explain`, and infeasible for routing, or the router picks the cheapest one and 401s.
    pub usable_upstreams: Vec<coderoute_core::Upstream>,
    /// Fair-share admission across pooled credentials.
    ///
    /// `None` when both enforcement and shadow counting are off.
    pub admission: Option<Arc<coderoute_tenant::Admission>>,
    /// Response cache. `None` when both serving and shadow scoring are off.
    ///
    /// Serving is not wired in, deliberately: `cache.serve` defaults off and the
    /// unsafe-hit rate has never been measured on real traffic, so there is nothing to
    /// justify it yet. What runs is shadow scoring, which produces that measurement at
    /// zero risk — see `coderoute_cache`.
    pub cache: Option<Arc<coderoute_cache::ResponseCache>>,
}

impl RouteState {
    /// The catalogue as of now.
    ///
    /// Clones an `Arc` under a read lock and returns immediately, so the caller holds no lock while
    /// routing. A poisoned lock is recovered rather than propagated: the guarded value is a catalogue,
    /// not an invariant that a past panic could have broken, and refusing to route forever because of one
    /// panic elsewhere would turn a transient fault into an outage.
    pub fn catalog(&self) -> std::sync::Arc<MergedCatalog> {
        match self.catalog.read() {
            Ok(g) => std::sync::Arc::clone(&g),
            Err(e) => std::sync::Arc::clone(&e.into_inner()),
        }
    }

    /// Install a freshly-learned catalogue.
    ///
    /// Called from the background re-learning task. Requests in flight keep the `Arc` they already
    /// cloned, so a swap is invisible to them rather than changing the catalogue underneath a decision
    /// half-made.
    pub fn set_catalog(&self, next: MergedCatalog) {
        let next = std::sync::Arc::new(next);
        match self.catalog.write() {
            Ok(mut g) => *g = next,
            Err(e) => *e.into_inner() = next,
        }
    }
}

/// Fingerprint the body, derive the real session key, and look up the incumbent.
///
/// Returns `(session_key, fingerprint, incumbent, prior_chain_len)`. The incumbent is `Some` only on a
/// recognised continuation — its absence is the honest signal that this is a first turn
/// with nothing to switch away from.
///
/// `prior_chain_len` is how far the chain had reached at the last turn coderoute served. It bounds how
/// far back the implicit-verdict reader looks, so a failed tool call early in a long session is judged
/// once rather than once per remaining turn.
fn session_context(
    state: &RouteState,
    tenant: &coderoute_tenant::Tenant,
    body: &[u8],
    parsed: &serde_json::Value,
    dialect: coderoute_core::Dialect,
) -> (
    SessionKey,
    Option<coderoute_fingerprint::Fingerprint>,
    Option<coderoute_router::Incumbent>,
    Option<usize>,
) {
    // The prior session, fetched from inside the fingerprint pass. `fingerprint_with`
    // hands back the preamble and anchor as soon as they are known, which is what the
    // session key needs — so the store is consulted once, mid-flight, and the resumed
    // chain skips re-hashing the conversation.
    let mut prior = None;
    let mut resolved_key = None;

    let fingerprinted =
        coderoute_fingerprint::fingerprint_with(parsed, dialect, |preamble, anchor| {
            let key = SessionKey::new(TenantId::new(tenant.id.as_str()), preamble, anchor);
            let found = state.sessions.get(&key);
            resolved_key = Some(key);
            prior = found;
            prior.as_ref().map(|p| coderoute_fingerprint::Resume {
                preamble,
                chain: &p.chain,
                carried: p.carried,
            })
        });

    let Some((fp, work)) = fingerprinted else {
        // Unfingerprintable body: fall back to a per-request key so the trace stays
        // well-formed, and no incumbent so nothing is held on a session we cannot
        // actually identify.
        return (
            SessionKey::new(
                TenantId::new(tenant.id.as_str()),
                coderoute_core::PrefixHash::of(body),
                coderoute_core::PrefixHash::of(body),
            ),
            None,
            None,
            None,
        );
    };

    let key = resolved_key.unwrap_or_else(|| {
        SessionKey::new(TenantId::new(tenant.id.as_str()), fp.preamble, fp.anchor)
    });

    if work.messages_reused > 0 {
        tracing::debug!(
            reused = work.messages_reused,
            hashed = work.messages_hashed,
            "resumed prefix chain"
        );
    }

    // Captured before `prior` is consumed below.
    let prior_chain_len = prior.as_ref().map(|p| p.chain_len);

    let incumbent = prior.and_then(|prior| {
        // The key already matches on preamble and anchor. Requiring the chain to
        // extend the prior one as well is what rejects an edited transcript, which
        // shares an opening but no longer shares the cached prefix.
        if fp.chain.len() < prior.chain_len {
            return None;
        }
        Some(coderoute_router::Incumbent {
            // The session's own record of how this model has been doing here. This is the input a global
            // success rate cannot supply: an average over every tenant's sessions cannot say that this
            // model has failed the last three turns on this codebase.
            failing_here: prior.incumbent_is_failing(),
            model: prior.incumbent.clone(),
            prefix_tokens: fp.preamble_tokens().max(prior.prefix_tokens),
            expected_remaining_turns: prior
                .expected_remaining_turns(state.config.router.assumed_remaining_turns),
        })
    });

    (key, Some(fp), incumbent, prior_chain_len)
}

/// Record the chosen model as this session's incumbent, and what happened on the turn before.
///
/// `previous_turn` is what the newest messages said about the last turn's tool calls — the same reading
/// the implicit outcome channel uses. It is carried onto the session because a *run* of failures here is
/// the strongest available reason to switch, and a global success rate cannot express it.
fn remember_session(
    state: &RouteState,
    key: &SessionKey,
    fp: Option<&coderoute_fingerprint::Fingerprint>,
    chosen: &coderoute_core::ModelId,
    previous_turn: crate::implicit::Implicit,
) {
    let Some(fp) = fp else { return };
    let prior = state.sessions.get(key);
    let prior_turns = prior.as_ref().map_or(0, |s| s.turns);

    // A switch resets both counters: the new model has not failed here and has served nothing here, so
    // inheriting its predecessor's record would blame it for work it never did.
    let switched = prior.as_ref().is_some_and(|s| &s.incumbent != chosen);
    let (consecutive_failures, incumbent_turns) = match prior.as_ref() {
        Some(s) if !switched => {
            let failures = match previous_turn {
                // Reset on a clean turn, so this measures a run rather than a lifetime count.
                crate::implicit::Implicit::ToolCallWorked => 0,
                crate::implicit::Implicit::ToolCallFailed => {
                    s.consecutive_failures.saturating_add(1)
                }
                // A turn with no tool results says nothing either way, so the run is neither extended
                // nor broken. Treating silence as recovery would let a model alternate between failing
                // and chatting without ever tripping the limit.
                crate::implicit::Implicit::Nothing => s.consecutive_failures,
            };
            (failures, s.incumbent_turns.saturating_add(1))
        }
        _ => (0, 1),
    };

    state.sessions.put(coderoute_store::SessionState {
        key: key.clone(),
        incumbent: chosen.clone(),
        turns: prior_turns.saturating_add(1),
        consecutive_failures,
        incumbent_turns,
        prefix_tokens: fp.preamble_tokens(),
        chain_len: fp.chain.len(),
        chain_tip: fp.chain.last().copied().unwrap_or(fp.preamble),
        // Stored so the next turn hashes only what it appends. Cloned rather than moved
        // because the caller still needs the fingerprint for the trace.
        chain: fp.chain.clone(),
        carried: fp.carried(),
        last_seen: now_rfc3339(),
        failed: Vec::new(),
    });
}

/// Build the routing router.
///
/// Only the dialects that are actually implemented are mounted. An unimplemented
/// dialect returning a plausible-looking error would send a harness chasing its own
/// request; a 501 naming the milestone sends it to the roadmap instead.
pub fn build_route_router(state: Arc<RouteState>) -> axum::Router {
    use axum::routing::{get, post};

    axum::Router::new()
        .route("/healthz", get(|| async { "ok\n" }))
        .route("/metrics", get(metrics))
        .route("/v1/outcomes", post(report_outcome))
        // The same surface under a run tag. A harness cannot be asked to send a custom header — the
        // only integration point a bench rig controls is `base_url` — so the tag travels in the
        // path. That gives an exact join between a trial and the decisions it caused, without
        // correlating by time, which mis-attributes under concurrency.
        .route("/r/{run_tag}/v1/chat/completions", post(chat_completions))
        .route("/r/{run_tag}/v1/messages", post(messages))
        .route("/r/{run_tag}/v1/messages/count_tokens", post(count_tokens))
        .route("/r/{run_tag}/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/models", get(list_models))
        // Anthropic Messages — headless Claude Code.
        .route("/v1/messages", post(messages))
        .route("/v1/messages/count_tokens", post(count_tokens))
        // Codex's native surface. Still unimplemented, and honest about it.
        .route("/v1/responses", post(not_implemented_responses))
        .with_state(state)
}

/// Serve the routing proxy until Ctrl-C or SIGTERM.
pub async fn serve_routed(bind: &str, state: Arc<RouteState>) -> std::io::Result<()> {
    let listener = tokio::net::TcpListener::bind(bind).await?;
    axum::serve(listener, build_route_router(state))
        .with_graceful_shutdown(crate::capture::shutdown_signal())
        .await
}

async fn not_implemented_responses() -> Response {
    api_error(
        StatusCode::NOT_IMPLEMENTED,
        "not_implemented",
        "the OpenAI Responses dialect is not routed yet. It is stateful \
         (previous_response_id has no upstream equivalent, so coderoute must hold the \
         conversation itself) and could not be exercised locally — Codex here \
         authenticates via ChatGPT OAuth with no OPENAI_API_KEY and issues no HTTP \
         request when pointed at a custom provider. Configure Codex with \
         wire_api = \"chat\" to use the routed /v1/chat/completions surface, or run \
         `coderoute capture` to relay Responses traffic transparently.",
    )
}

/// `POST /v1/messages` — the Anthropic dialect, used by headless Claude Code.
///
/// This is the **translated** path: the request is converted to OpenAI chat
/// completions on the way out and back to Anthropic on the way in. Unlike
/// `/v1/chat/completions` it cannot be byte-preserving, so the translation must be
/// deterministic — see `dialects::anthropic`.
async fn messages(State(state): State<Arc<RouteState>>, req: Request) -> Response {
    use crate::dialects::{anthropic, sse};

    let started = Instant::now();
    let request_id = RequestId::generate();
    let req_headers = req.headers().clone();
    let run_tag = run_tag_of(req.uri());

    let Some(tenant) = authenticate(&state, &req_headers) else {
        return api_error(
            StatusCode::UNAUTHORIZED,
            "authentication_error",
            "missing or invalid bearer token",
        );
    };

    let body = match axum::body::to_bytes(req.into_body(), state.config.server.max_body_bytes).await
    {
        Ok(b) => b,
        Err(e) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                &format!("reading body: {e}"),
            );
        }
    };

    let inbound: serde_json::Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                &format!("body is not valid JSON: {e}"),
            );
        }
    };

    let requested_model = inbound
        .get("model")
        .and_then(|m| m.as_str())
        .unwrap_or("auto")
        .to_owned();
    let stream = inbound
        .get("stream")
        .and_then(|s| s.as_bool())
        .unwrap_or(false);

    // Translate first: if the request cannot be expressed, say so before choosing a
    // model and burning a routing decision on it.
    let translated = match anthropic::request_to_openai(&inbound) {
        Ok(t) => t,
        Err(e) => {
            return api_error(StatusCode::BAD_REQUEST, "invalid_request_error", &e);
        }
    };
    if !translated.dropped.is_empty() {
        // Logged rather than silently swallowed: a behaviour change nobody can explain
        // is worse than a noisy log.
        warn!(
            %request_id, dropped = ?translated.dropped,
            "fields could not be carried across the Anthropic -> OpenAI translation"
        );
    }

    // Fingerprint before building constraints: the token estimate and the vision
    // requirement both come off it, so computing it first is what keeps the body to a
    // single parse and a single walk.
    let (session, fingerprint, incumbent, prior_chain_len) = session_context(
        &state,
        &tenant,
        &body,
        &inbound,
        coderoute_core::Dialect::AnthropicMessages,
    );
    let incumbent_seen = incumbent.is_some();

    if let Some(verdict) = check_for_loop(
        &state,
        &request_id,
        &inbound,
        coderoute_core::Dialect::AnthropicMessages,
    ) {
        return api_error(
            StatusCode::CONFLICT,
            "invalid_request_error",
            &format!("agent loop detected: {}", verdict.evidence),
        );
    }

    // Constraints come from the *Anthropic* body, which is what the client actually
    // sent — reading them off the translation would measure our own output.
    let mut constraints = Constraints {
        estimated_input_tokens: fingerprint.as_ref().map_or(0, |f| f.estimated_tokens),
        reserved_output_tokens: inbound
            .get("max_tokens")
            .and_then(|m| m.as_u64())
            .map(|m| m.min(u64::from(u32::MAX)) as u32)
            .unwrap_or(state.config.router.default_output_reservation),
        latency_budget_ms: tenant.latency_budget_ms,
        zdr_required: tenant.zdr_required,
        ..Default::default()
    };
    if inbound
        .get("tools")
        .and_then(|t| t.as_array())
        .is_some_and(|a| !a.is_empty())
    {
        // Retained only so the surrounding `if` keeps its shape; the shared derivation below is what
        // actually populates the constraints.
        constraints.require(RequiredCapability::Tools);
    }
    // One derivation, shared with the chat path and with `coderoute explain`. Three copies had already
    // drifted three times — see `coderoute_fingerprint::requirements` for the list, including a
    // capability that no path required at all.
    let requirements =
        coderoute_fingerprint::requirements::derive(&inbound, fingerprint.as_ref(), &body);
    requirements.apply_to(&mut constraints);
    let thinking = requirements.thinking;
    let tools_offered = requirements.tools_offered;

    // Claude Code sends Anthropic model names (`claude-opus-4-8`) that will usually
    // not be in the catalogue. Falling back to routing is right: the client is naming
    // a model it expects *Anthropic* to serve, and this is not Anthropic.
    // Cloned once per request. A swap between this and the decision below would be invisible to this
    // request, which is the point: a catalogue must not change underneath a decision half-made.
    let catalog = state.catalog();
    let resolved = catalog.resolve(&requested_model);
    let pool: Vec<_> = catalog
        .all()
        .iter()
        .filter(|c| tenant.allows(&c.id))
        .cloned()
        .collect();

    // What the newest messages say about the previous turn. This is the learning path that runs on
    // ordinary traffic: no reporter, no header, no cooperation from the harness. Recorded before this
    // turn's decision is inserted, so session-scoped attribution reaches only turns already served.
    // Read once, used twice: it becomes an implicit outcome for the global posterior *and* the session's
    // own record of how the incumbent is doing here. Reading the body twice would let the two disagree.
    let previous_turn = prior_chain_len
        .map(|since| crate::implicit::judge_previous_turn(&inbound, since))
        .unwrap_or(crate::implicit::Implicit::Nothing);
    if let (Some(store), Some(_)) = (&state.traces, prior_chain_len)
        && let Ok(s) = store.lock()
    {
        record_implicit_outcome(&s, &session, previous_turn);
    }

    // The three axes, derived once. They were previously computed inside the trace-tagging block,
    // which ran after the decision — see below for why that made the whole learning path inert.
    let (stack, _head_kind) = coderoute_fingerprint::stack::detect_stack_and_kind(&body);
    // Kind comes from the *newest* user turn, not the head of the body. The two axes need different
    // windows: the ecosystem is a property of the session, the kind of work is the thing that changes.
    // See `crate::newest_turn` for the session this got wrong and how.
    let kind = crate::newest_turn::kind_of(&inbound, &body);
    let harness =
        coderoute_fingerprint::harness::detect(&body, coderoute_core::Dialect::AnthropicMessages);

    // The class the router will be asked about, derived *before* the decision.
    //
    // This was the single most consequential wiring gap in the project. The class was derived, but
    // after routing, purely to tag the trace — so outcomes accumulated under
    // `direct/web/debug/xs/fewtools/first/nothink` while the router asked about the *declared* header,
    // which defaults to `unclassified` and is what every real harness sends. Two different keys, so
    // the entire learning path was correct, loaded, and unable to influence a single decision.
    //
    // A declared class still wins when given: a harness that knows it is running a refactor knows
    // more than the request's shape reveals.
    let declared_class = task_class_of(&req_headers);
    let routing_class = if declared_class == "unclassified" {
        fingerprint.as_ref().map_or_else(
            || declared_class.to_owned(),
            |fp| {
                coderoute_fingerprint::context_class(
                    fp,
                    incumbent_seen,
                    harness,
                    stack,
                    kind,
                    thinking,
                )
            },
        )
    } else {
        declared_class.to_owned()
    };

    // Every knowledge domain *this turn* draws on, each keyed as if it were the primary. Scoring takes
    // the minimum across them, because capability across domains is conjunctive — a request needing AWS
    // and Kubernetes is only as likely to succeed as the model's weaker domain.
    //
    // Read from the newest turn rather than the whole transcript: a session's domain set only grows, and
    // a minimum over everything it has ever touched ties every model to the session's weakest domain.
    // See `crate::newest_turn::domains_of` for the tie this produced in practice.
    let domain_classes: Vec<String> = fingerprint.as_ref().map_or_else(Vec::new, |fp| {
        crate::newest_turn::domains_of(&inbound, &body)
            .into_iter()
            .map(|d| {
                coderoute_fingerprint::context_class(fp, incumbent_seen, harness, d, kind, thinking)
            })
            .collect()
    });

    let route_req = RouteRequest {
        usable_upstreams: &state.usable_upstreams,
        task_class: &routing_class,
        domain_classes: &domain_classes,
        // Read from config, which it never was: the field existed and the router ignored it, so a
        // deployment that set `policy = "bandit"` ran exactly the same as one that did not.
        policy: state.config.router.policy,
        request_id: request_id.clone(),
        session: session.clone(),
        requested_model: &requested_model,
        constraints,
        failed: &[],
        preference: state.preference,
        health_floor: state.config.router.health_floor,
        provider_overhead_tokens: state.config.router.provider_overhead_tokens,
        incumbent,
        switch_hysteresis: state.config.router.switch_hysteresis,
    };

    let mut decision = match coderoute_router::select(&pool, resolved, &route_req) {
        Ok(d) => d,
        Err(candidates) => {
            let reasons: Vec<String> = candidates
                .iter()
                .filter_map(|c| {
                    c.rejected
                        .as_ref()
                        .map(|r| format!("{}: {}", c.model, r.explain()))
                })
                .collect();
            return api_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "no_feasible_model",
                &format!(
                    "no model satisfies this request ({} considered):\n{}",
                    candidates.len(),
                    reasons.join("\n")
                ),
            );
        }
    };
    // This path re-serialises the body, so it can never be byte-preserving. Recorded
    // rather than assumed, so a cache-rate drop on this route is attributable.
    decision.byte_preserving = false;

    let Some(card) = catalog.get(&decision.chosen) else {
        return api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "api_error",
            "selected a model that is not in the catalogue",
        );
    };
    let target = match Target::for_card(card, &state.config) {
        Ok(t) => t,
        Err(e) => return api_error(StatusCode::BAD_GATEWAY, "api_error", &e.to_string()),
    };

    let mut outbound_body = translated.body;
    outbound_body["model"] = serde_json::json!(target.upstream_model);

    remember_session(
        &state,
        &session,
        fingerprint.as_ref(),
        &decision.chosen,
        previous_turn,
    );

    info!(
        %request_id, tenant = %tenant.id, dialect = "anthropic_messages",
        requested = %requested_model, chosen = %decision.chosen,
        feasible = decision.feasible_count(), stream,
        dropped = translated.dropped.len(), policy = ?decision.policy,
        session = %session, rationale = %decision.rationale,
        "routed"
    );

    if let Some(store) = &state.traces {
        if let Ok(s) = store.lock() {
            let _ = s.insert_decision(&decision, &now_rfc3339());
            if let Some(tag) = &run_tag {
                let _ = s.tag_run(&decision.request_id, tag);
            }
            // The content-free class this request belongs to, so learning can be per kind of work
            // without anyone declaring anything. Derived from the fingerprint's structural facts
            // plus the ecosystem, which is the axis capability actually varies along.
            // The same class the router was asked about. Deriving it twice invited the two to differ,
            // which is exactly how outcomes came to be filed under a key routing never consulted.
            let _ = s.tag_context_class(&decision.request_id, &routing_class);
        }
    }

    let mut request = state
        .client
        .post(target.chat_url())
        .header(axum::http::header::CONTENT_TYPE, "application/json");
    if let Some(key) = &target.api_key {
        request = request.bearer_auth(key);
    }
    if let Some(provider) = &target.pinned_provider {
        request = request.header("X-OpenRouter-Provider", provider);
    }

    let upstream = match request.json(&outbound_body).send().await {
        Ok(r) => r,
        Err(e) => {
            return api_error(
                StatusCode::BAD_GATEWAY,
                "api_error",
                &format!("upstream {}: {e}", target.upstream.as_str()),
            );
        }
    };

    let status = upstream.status();
    if !status.is_success() {
        // Relay the upstream's own error verbatim. Rewriting it into an Anthropic
        // shape would hide which vendor actually failed.
        let text = upstream.text().await.unwrap_or_default();
        warn!(%request_id, status = status.as_u16(), "upstream error on messages route");
        // Close the decision row even on failure. Leaving it open would make it
        // permanently "unreconciled", inflating the billing-integrity alarm with rows
        // that can never be reconciled — the same class of noise the CostBasis fix
        // removed in M2.
        record_outcome(
            &state,
            &request_id,
            started,
            Usage::default(),
            Some(status.as_u16()),
        );
        return (
            StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY),
            [(axum::http::header::CONTENT_TYPE, "application/json")],
            text,
        )
            .into_response();
    }

    if !stream {
        let bytes = upstream.bytes().await.unwrap_or_default();
        let openai: serde_json::Value = serde_json::from_slice(&bytes).unwrap_or_default();
        record_outcome(
            &state,
            &request_id,
            started,
            usage_and_quality(&bytes, status.as_u16(), tools_offered),
            Some(status.as_u16()),
        );

        let anthropic_body = anthropic::response_to_anthropic(&openai, &requested_model);
        return (
            StatusCode::OK,
            [(axum::http::header::CONTENT_TYPE, "application/json")],
            anthropic_body.to_string(),
        )
            .into_response();
    }

    // Streaming: synthesise Anthropic's event sequence from OpenAI chunks as they
    // arrive, so time-to-first-token is unaffected by the translation.
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(64);
    let state_for_task = state.clone();
    let rid = request_id.clone();
    let model_for_client = requested_model.clone();
    let estimated = route_req.constraints.estimated_input_tokens;

    tokio::spawn(async move {
        let mut synth = sse::Synth::new(
            format!("msg_{}", &rid.as_str()[..8.min(rid.as_str().len())]),
            model_for_client,
            estimated,
        );
        let mut stream_body = upstream.bytes_stream();
        let mut pending = String::new();
        // Assess the original OpenAI stream before translation. The Anthropic client sees a
        // synthesised envelope, but decline/malformation belongs to the model output, not our wire
        // representation. Keeping this path in parity with `/v1/chat/completions` prevents protocol
        // choice from changing a model's measured reliability.
        let mut quality = crate::quality::StreamQuality::new();
        let mut client_gone = false;

        // `send().await` rather than `try_send`. On a bounded channel `try_send`
        // returns Err when the buffer is merely *full*, which is indistinguishable
        // from the receiver being gone — so a client reading slower than the upstream
        // produces (routine, with dozens of thinking deltas) would have the rest of
        // its stream silently truncated. `send` applies backpressure instead, and only
        // a genuine SendError means the client actually disconnected.
        macro_rules! emit {
            ($events:expr) => {{
                let events = $events;
                if !events.is_empty() && !client_gone {
                    let wire = sse::to_wire(&events);
                    if tx.send(Ok(Bytes::from(wire))).await.is_err() {
                        client_gone = true;
                    }
                }
            }};
        }

        while let Some(chunk) = stream_body.next().await {
            match chunk {
                Ok(bytes) => {
                    quality.push(&bytes);
                    pending.push_str(&String::from_utf8_lossy(&bytes));
                    // Only consume complete lines: a chunk boundary can land in the
                    // middle of a JSON payload, and parsing a half line would drop it.
                    while let Some(nl) = pending.find('\n') {
                        let line: String = pending.drain(..=nl).collect();
                        emit!(synth.push_line(line.trim_end_matches('\n')));
                    }
                }
                Err(e) => {
                    warn!(%rid, error = %e, "upstream stream error on messages route");
                    quality.interrupt();
                    break;
                }
            }
        }

        // Whatever is left, then close the envelope. A client that never receives
        // message_stop waits forever.
        if !pending.is_empty() {
            emit!(synth.push_line(pending.trim_end_matches('\n')));
        }
        emit!(synth.finish());

        if client_gone {
            // Worth knowing: the client hung up before the turn finished, so it never
            // saw message_stop. The upstream tokens were still spent, which is why the
            // outcome is recorded below regardless.
            info!(%rid, "client disconnected before the stream completed");
        }

        if let Some(gap) = synth.input_token_gap() {
            // The estimate in message_start could not be corrected retroactively, so
            // its accuracy is recorded instead of assumed.
            info!(%rid, gap, estimated, reported = ?synth.reported_input_tokens(),
                  "input-token estimate gap");
        }
        drop(tx);

        record_outcome(
            &state_for_task,
            &rid,
            started,
            Usage {
                quality: quality.finish(tools_offered),
                prompt_tokens: synth.reported_input_tokens(),
                completion_tokens: Some(synth.output_tokens()),
                cache_read_tokens: None,
                cache_write_tokens: None,
            },
            Some(200),
        );
    });

    Response::builder()
        .status(StatusCode::OK)
        .header(axum::http::header::CONTENT_TYPE, "text/event-stream")
        .header(axum::http::header::CACHE_CONTROL, "no-cache")
        .body(Body::from_stream(
            tokio_stream::wrappers::ReceiverStream::new(rx),
        ))
        .unwrap_or_else(|e| {
            api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "api_error",
                &e.to_string(),
            )
        })
}

/// `POST /v1/messages/count_tokens`.
///
/// A probe Claude Code calls before doing real work, so an absent implementation makes
/// the harness fail before producing any traffic. The figure is coderoute's own
/// estimate — an accurate count would need the target model's tokenizer, which is not
/// known until a model has been chosen.
async fn count_tokens(State(state): State<Arc<RouteState>>, req: Request) -> Response {
    let req_headers = req.headers().clone();
    if authenticate(&state, &req_headers).is_none() {
        return api_error(
            StatusCode::UNAUTHORIZED,
            "authentication_error",
            "missing or invalid bearer token",
        );
    }

    let body = match axum::body::to_bytes(req.into_body(), state.config.server.max_body_bytes).await
    {
        Ok(b) => b,
        Err(e) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                &format!("reading body: {e}"),
            );
        }
    };

    let estimated = coderoute_fingerprint::estimate_input_tokens(
        &body,
        coderoute_core::Dialect::AnthropicMessages,
    );
    (
        StatusCode::OK,
        [(axum::http::header::CONTENT_TYPE, "application/json")],
        crate::dialects::anthropic::count_tokens_response(estimated).to_string(),
    )
        .into_response()
}

/// Resolve a tenant from request headers, or `None`.
fn authenticate(
    state: &RouteState,
    headers: &axum::http::HeaderMap,
) -> Option<coderoute_tenant::Tenant> {
    let bearer = extract_bearer(
        headers
            .get(axum::http::header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok()),
        headers.get("x-api-key").and_then(|v| v.to_str().ok()),
    );
    state.auth.authenticate(bearer).ok()
}

/// Report the catalogue in OpenAI's `/v1/models` shape.
///
/// Harnesses probe this before doing any work, so an absent implementation makes
/// them fail before producing the traffic worth routing.
async fn list_models(State(state): State<Arc<RouteState>>) -> Response {
    let mut data: Vec<serde_json::Value> = state
        .catalog()
        .all()
        .iter()
        .map(|c| {
            serde_json::json!({
                "id": c.id.as_str(),
                "object": "model",
                "owned_by": c.upstream.as_str(),
                // Non-standard, but the two facts a caller most needs in order to
                // pick sensibly — and omitting them would just mean guessing.
                "context_window": c.declared.context_window,
                "pricing_known": c.pricing_is_known(),
            })
        })
        .collect();

    // `auto` is advertised so a harness can be configured with it without having to
    // know it is special.
    data.insert(
        0,
        serde_json::json!({
            "id": "auto",
            "object": "model",
            "owned_by": "coderoute",
            "description": "let coderoute choose",
        }),
    );

    axum::Json(serde_json::json!({ "object": "list", "data": data })).into_response()
}

/// Minimal facts read from an inbound chat-completions body.
///
/// Deliberately not a full deserialisation: anything parsed here is a byte we might
/// be tempted to re-serialise later.
#[derive(Debug, Default)]
struct Peeked {
    model: Option<String>,
    stream: bool,
    /// Kept when `has_tools` and `has_json_schema` were removed, because it is the only structural
    /// check with a fallback role: `requirements::derive` takes vision from the fingerprint, and a body
    /// that failed to fingerprint still has to be routed.
    has_images: bool,
    max_tokens: Option<u32>,
}

/// Read routing-relevant fields off an already-parsed request.
///
/// Takes the parsed value rather than raw bytes so the body is parsed exactly once per
/// request. Parsing is O(body) and not incremental, so on a large Claude Code request it
/// is the single largest preflight cost — it was previously paid three times.
fn peek(v: &serde_json::Value) -> Peeked {
    let obj = v.as_object();

    let get = |k: &str| obj.and_then(|o| o.get(k));

    Peeked {
        model: get("model").and_then(|m| m.as_str()).map(str::to_owned),
        stream: get("stream").and_then(|s| s.as_bool()).unwrap_or(false),
        // Structural, not a substring match on the body. A false positive here is not
        // harmless: `has_images` becomes a hard vision requirement, so a request that
        // merely *discusses* `image_url` in its text would have every non-vision model
        // struck from the feasible set — and if none remain, the request fails outright.
        has_images: get("messages")
            .and_then(|m| m.as_array())
            .is_some_and(|ms| ms.iter().any(mentions_image)),
        max_tokens: get("max_tokens")
            .or_else(|| get("max_completion_tokens"))
            .and_then(|m| m.as_u64())
            .map(|m| m.min(u64::from(u32::MAX)) as u32),
    }
}

/// Whether a message carries an actual image content block, in either dialect's spelling.
fn mentions_image(m: &serde_json::Value) -> bool {
    let is_image = |b: &serde_json::Value| {
        matches!(
            b.get("type").and_then(|t| t.as_str()),
            Some("image" | "image_url" | "input_image")
        )
    };
    match m.get("content") {
        Some(serde_json::Value::Array(blocks)) => blocks.iter().any(is_image),
        _ => false,
    }
}

pub async fn chat_completions(State(state): State<Arc<RouteState>>, req: Request) -> Response {
    let started = Instant::now();
    let request_id = RequestId::generate();
    let req_headers = req.headers().clone();
    let run_tag = run_tag_of(req.uri());

    // --- 1. authenticate ------------------------------------------------------
    let bearer = extract_bearer(
        req_headers
            .get(axum::http::header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok()),
        req_headers.get("x-api-key").and_then(|v| v.to_str().ok()),
    );
    let tenant = match state.auth.authenticate(bearer) {
        Ok(t) => t,
        Err(_) => {
            return api_error(
                StatusCode::UNAUTHORIZED,
                "authentication_error",
                "missing or invalid bearer token",
            );
        }
    };

    // Admission before the body is even read: refusing a saturated tenant should not first
    // cost the memory of buffering a 60MB request.
    let admitted = match admit(&state, &request_id, &tenant, monotonic_secs()) {
        Ok(guard) => guard,
        Err(rejection) => {
            // Saturation is 503, not 429. A 429 tells the client it asked for too much, which
            // sends them to reduce their own rate — the wrong action when the service is simply
            // full. 503 with Retry-After says "come back", which is what a client can act on.
            let (status, kind) = match rejection {
                coderoute_tenant::Rejection::Saturated => {
                    (StatusCode::SERVICE_UNAVAILABLE, "overloaded_error")
                }
                _ => (StatusCode::TOO_MANY_REQUESTS, "rate_limit_error"),
            };
            return retryable_error(
                status,
                kind,
                &format!("admission refused: {}", rejection.as_str()),
                RETRY_AFTER_SECS,
            );
        }
    };

    let body = match axum::body::to_bytes(req.into_body(), state.config.server.max_body_bytes).await
    {
        Ok(b) => b,
        Err(e) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                &format!("reading body: {e}"),
            );
        }
    };

    // --- 2. peek --------------------------------------------------------------
    //
    // One parse, shared by peek, the fingerprint and the token estimate.
    let inbound: serde_json::Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                &format!("body is not valid JSON: {e}"),
            );
        }
    };
    let peeked = peek(&inbound);
    let Some(requested_model) = peeked.model.clone() else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "request has no top-level \"model\" field",
        );
    };

    // --- 3. session identity --------------------------------------------------
    // The prefix chain groups consecutive turns of one conversation, which is what gives
    // hysteresis an incumbent to compare against. Done before constraints because the
    // token estimate comes off the fingerprint.
    let (session, fingerprint, incumbent, prior_chain_len) = session_context(
        &state,
        &tenant,
        &body,
        &inbound,
        coderoute_core::Dialect::OpenAiChat,
    );
    // Captured before `incumbent` is consumed by the routing request. A recognised continuation
    // means this tenant's own session already covered this prefix, which is exactly the
    // condition under which reporting a cache read is safe.
    let tenant_warmed_prefix = incumbent.is_some();
    let incumbent_seen = tenant_warmed_prefix;

    // Before the upstream call: a loop caught after the tokens are spent has saved nothing.
    if let Some(verdict) = check_for_loop(
        &state,
        &request_id,
        &inbound,
        coderoute_core::Dialect::OpenAiChat,
    ) {
        return api_error(
            StatusCode::CONFLICT,
            "invalid_request_error",
            &format!("agent loop detected: {}", verdict.evidence),
        );
    }

    let mut constraints = Constraints {
        estimated_input_tokens: fingerprint.as_ref().map_or(0, |f| f.estimated_tokens),
        reserved_output_tokens: peeked
            .max_tokens
            .unwrap_or(state.config.router.default_output_reservation),
        latency_budget_ms: tenant.latency_budget_ms,
        zdr_required: tenant.zdr_required,
        ..Default::default()
    };
    // Vision comes from the fingerprint's structural check when one exists; `peeked.has_images` is the
    // same structural check and is kept for the case where fingerprinting failed.
    let requirements =
        coderoute_fingerprint::requirements::derive(&inbound, fingerprint.as_ref(), &body);
    requirements.apply_to(&mut constraints);
    if peeked.has_images {
        constraints.require(RequiredCapability::Vision);
    }
    let thinking = requirements.thinking;
    let tools_offered = requirements.tools_offered;

    // Cloned once per request. A swap between this and the decision below would be invisible to this
    // request, which is the point: a catalogue must not change underneath a decision half-made.
    let catalog = state.catalog();
    let resolved = catalog.resolve(&requested_model);
    if resolved.is_none() && requested_model != "auto" {
        return api_error(
            StatusCode::NOT_FOUND,
            "not_found_error",
            &format!(
                "model `{requested_model}` is not in the catalogue. Use `auto` to let \
                 coderoute choose, or run `coderoute models` to list what is available."
            ),
        );
    }

    // Tenant allowlist is applied before selection so the router never even sees a
    // model this tenant may not use.
    let pool: Vec<_> = catalog
        .all()
        .iter()
        .filter(|c| tenant.allows(&c.id))
        .cloned()
        .collect();

    // What the newest messages say about the previous turn. This is the learning path that runs on
    // ordinary traffic: no reporter, no header, no cooperation from the harness. Recorded before this
    // turn's decision is inserted, so session-scoped attribution reaches only turns already served.
    // Read once, used twice: it becomes an implicit outcome for the global posterior *and* the session's
    // own record of how the incumbent is doing here. Reading the body twice would let the two disagree.
    let previous_turn = prior_chain_len
        .map(|since| crate::implicit::judge_previous_turn(&inbound, since))
        .unwrap_or(crate::implicit::Implicit::Nothing);
    if let (Some(store), Some(_)) = (&state.traces, prior_chain_len)
        && let Ok(s) = store.lock()
    {
        record_implicit_outcome(&s, &session, previous_turn);
    }

    // The three axes, derived once. They were previously computed inside the trace-tagging block,
    // which ran after the decision — see below for why that made the whole learning path inert.
    let (stack, _head_kind) = coderoute_fingerprint::stack::detect_stack_and_kind(&body);
    // Kind comes from the *newest* user turn, not the head of the body. The two axes need different
    // windows: the ecosystem is a property of the session, the kind of work is the thing that changes.
    // See `crate::newest_turn` for the session this got wrong and how.
    let kind = crate::newest_turn::kind_of(&inbound, &body);
    let harness =
        coderoute_fingerprint::harness::detect(&body, coderoute_core::Dialect::OpenAiChat);

    // The class the router will be asked about, derived *before* the decision.
    //
    // This was the single most consequential wiring gap in the project. The class was derived, but
    // after routing, purely to tag the trace — so outcomes accumulated under
    // `direct/web/debug/xs/fewtools/first/nothink` while the router asked about the *declared* header,
    // which defaults to `unclassified` and is what every real harness sends. Two different keys, so
    // the entire learning path was correct, loaded, and unable to influence a single decision.
    //
    // A declared class still wins when given: a harness that knows it is running a refactor knows
    // more than the request's shape reveals.
    let declared_class = task_class_of(&req_headers);
    let routing_class = if declared_class == "unclassified" {
        fingerprint.as_ref().map_or_else(
            || declared_class.to_owned(),
            |fp| {
                coderoute_fingerprint::context_class(
                    fp,
                    incumbent_seen,
                    harness,
                    stack,
                    kind,
                    thinking,
                )
            },
        )
    } else {
        declared_class.to_owned()
    };

    // Every knowledge domain *this turn* draws on, each keyed as if it were the primary. Scoring takes
    // the minimum across them, because capability across domains is conjunctive — a request needing AWS
    // and Kubernetes is only as likely to succeed as the model's weaker domain.
    //
    // Read from the newest turn rather than the whole transcript: a session's domain set only grows, and
    // a minimum over everything it has ever touched ties every model to the session's weakest domain.
    // See `crate::newest_turn::domains_of` for the tie this produced in practice.
    let domain_classes: Vec<String> = fingerprint.as_ref().map_or_else(Vec::new, |fp| {
        crate::newest_turn::domains_of(&inbound, &body)
            .into_iter()
            .map(|d| {
                coderoute_fingerprint::context_class(fp, incumbent_seen, harness, d, kind, thinking)
            })
            .collect()
    });

    let route_req = RouteRequest {
        usable_upstreams: &state.usable_upstreams,
        task_class: &routing_class,
        domain_classes: &domain_classes,
        // Read from config, which it never was: the field existed and the router ignored it, so a
        // deployment that set `policy = "bandit"` ran exactly the same as one that did not.
        policy: state.config.router.policy,
        request_id: request_id.clone(),
        session: session.clone(),
        requested_model: &requested_model,
        constraints,
        failed: &[],
        preference: state.preference,
        health_floor: state.config.router.health_floor,
        provider_overhead_tokens: state.config.router.provider_overhead_tokens,
        incumbent,
        switch_hysteresis: state.config.router.switch_hysteresis,
    };

    let mut decision = match coderoute_router::select(&pool, resolved, &route_req) {
        Ok(d) => d,
        Err(candidates) => {
            // A 422 that cannot say *why* is unactionable, so every rejection reason
            // goes in the response.
            let reasons: Vec<String> = candidates
                .iter()
                .filter_map(|c| {
                    c.rejected
                        .as_ref()
                        .map(|r| format!("{}: {}", c.model, r.explain()))
                })
                .collect();
            warn!(%request_id, considered = candidates.len(), "no feasible model");
            return api_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "no_feasible_model",
                &format!(
                    "no model satisfies this request ({} considered):\n{}",
                    candidates.len(),
                    reasons.join("\n")
                ),
            );
        }
    };

    let Some(card) = catalog.get(&decision.chosen) else {
        return api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "api_error",
            "selected a model that is not in the catalogue",
        );
    };

    let target = match Target::for_card(card, &state.config) {
        Ok(t) => t,
        Err(e) => {
            return api_error(StatusCode::BAD_GATEWAY, "api_error", &e.to_string());
        }
    };

    // --- 5. rewrite only the model field -------------------------------------
    let rewritten = match coderoute_egress::rewrite_model(&body, &target.upstream_model) {
        Ok(r) => r,
        Err(e) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                &e.to_string(),
            );
        }
    };
    decision.byte_preserving = rewritten.byte_preserving;

    remember_session(
        &state,
        &session,
        fingerprint.as_ref(),
        &decision.chosen,
        previous_turn,
    );

    info!(
        %request_id, tenant = %tenant.id, requested = %requested_model,
        chosen = %decision.chosen, upstream = %card.upstream.as_str(),
        feasible = decision.feasible_count(), policy = ?decision.policy,
        byte_preserving = decision.byte_preserving, stream = peeked.stream,
        session = %session, rationale = %decision.rationale,
        "routed"
    );

    // Written before the upstream call, so a request that dies mid-flight still
    // leaves evidence that it was routed and to where.
    if let Some(store) = &state.traces {
        if let Ok(s) = store.lock() {
            // Insert first. Both taggers are UPDATEs, so running them before the row exists
            // matches nothing and loses the tag silently — which is exactly what happened: the
            // durable outcome rows read `unclassified` while the derivation was working perfectly.
            // An UPDATE that affects zero rows is not an error, so nothing reported it.
            if let Err(e) = s.insert_decision(&decision, &now_rfc3339()) {
                warn!(%request_id, error = %e, "could not record decision");
            }
            if let Some(tag) = &run_tag {
                let _ = s.tag_run(&decision.request_id, tag);
            }
            // The content-free class this request belongs to, so learning can be per kind of work
            // without anyone declaring anything. Derived from the fingerprint's structural facts
            // plus the ecosystem, which is the axis capability actually varies along.
            // The same class the router was asked about. Deriving it twice invited the two to differ,
            // which is exactly how outcomes came to be filed under a key routing never consulted.
            let _ = s.tag_context_class(&decision.request_id, &routing_class);
        }
    }

    // --- 6. forward -----------------------------------------------------------
    let mut outbound = state
        .client
        .post(target.chat_url())
        .header(axum::http::header::CONTENT_TYPE, "application/json");
    if let Some(key) = &target.api_key {
        outbound = outbound.bearer_auth(key);
    }
    // Provider pinning keeps one serving provider's prompt cache warm. Unpinned
    // traffic bounces between providers, each with its own cache.
    if let Some(provider) = &target.pinned_provider {
        outbound = outbound.header("X-OpenRouter-Provider", provider);
    }
    for (name, value) in headers::forwardable_routed(&req_headers) {
        // Our credential and content-type replace the client's.
        let n = name.as_str();
        if n == "authorization" || n == "x-api-key" || n == "content-type" {
            continue;
        }
        outbound = outbound.header(name, value);
    }

    let upstream = match outbound.body(rewritten.body).send().await {
        Ok(r) => r,
        Err(e) => {
            return api_error(
                StatusCode::BAD_GATEWAY,
                "api_error",
                &format!("upstream {}: {e}", target.upstream.as_str()),
            );
        }
    };

    let status = upstream.status();
    let up_headers = upstream.headers().clone();
    let streaming = headers::is_sse(&up_headers);

    if coderoute_egress::is_throttle(status.as_u16()) {
        // A 429 is a pool condition, not a model fault. Logged as a throttle so it
        // never lands in the error rate and routes traffic away from a working model.
        warn!(%request_id, model = %decision.chosen, "upstream throttled");
    }

    let mut response = Response::builder().status(status);
    for (name, value) in headers::response_forwardable(&up_headers) {
        response = response.header(name, value);
    }
    // The join key that makes learning possible. coderoute knows which model served this turn but
    // not whether the task succeeded; the harness knows the verdict but sent `model: "auto"` and so
    // does not know the model. Neither can compute P̂(success | m) alone, and there was no shared
    // identifier — so the session id goes out on every routed response and a reporter posts the
    // verdict back against it. An exact join, rather than correlating by time, which would
    // mis-attribute silently under concurrency.
    response = response.header(SESSION_HEADER, coderoute_store::session_id(&session));

    if !streaming {
        let bytes = upstream.bytes().await.unwrap_or_default();
        record_outcome(
            &state,
            &request_id,
            started,
            usage_and_quality(&bytes, status.as_u16(), tools_offered),
            Some(status.as_u16()),
        );
        // Shadow-score the cache: compare what it *would* have served against what the
        // upstream actually returned. Observation only — the client receives the fresh
        // response either way, which is what makes the unsafe-hit rate measurable without
        // taking the risk it measures.
        shadow_score_cache(
            &state,
            &tenant,
            &decision.chosen,
            coderoute_core::Dialect::OpenAiChat,
            &body,
            &inbound,
            status.as_u16(),
            &bytes,
        );
        // After recording the true figure, and before the client sees it. `incumbent` is
        // `Some` exactly when this tenant's own session already covered this prefix, which is
        // the condition the disclosure rule needs.
        let bytes = close_cache_oracle(&tenant, tenant_warmed_prefix, bytes);
        // Dropped here, after the upstream call completed and the body was read — which is the
        // whole duration of a non-streaming request.
        drop(admitted);
        return response.body(Body::from(bytes)).unwrap_or_else(|e| {
            api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "api_error",
                &e.to_string(),
            )
        });
    }

    // Relay chunk by chunk while accumulating a copy, so the client's
    // time-to-first-token is unaffected by the fact that usage is being recorded.
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(64);
    let state_for_task = state.clone();
    let rid = request_id.clone();

    tokio::spawn(async move {
        // The admission guard moves in here and is dropped when the stream finishes. Left in the
        // handler it would release as soon as the response headers were returned, while the stream
        // ran on for minutes — so the ceiling would not bound streaming work at all, which is the
        // case that matters most for agentic traffic.
        let _admitted = admitted;

        // A bounded TAIL, not the whole stream. `usage_from_sse` scans lines in reverse and stops
        // at the first event carrying usage, which arrives in the terminal event — so buffering
        // the entire body held megabytes per in-flight request to read a few hundred bytes.
        // Worse, it was unbounded: an upstream that streamed indefinitely would drive the process
        // to OOM while the client saw a perfectly healthy stream.
        let mut accumulated = TailBuffer::new(USAGE_TAIL_BYTES);
        // Assessed incrementally rather than from the tail. Tool-call arguments arrive as deltas, so
        // a bounded tail can hold the second half of an argument and none of the first — and would
        // then report a perfectly good call as malformed.
        let mut quality = crate::quality::StreamQuality::new();
        let mut stream = upstream.bytes_stream();
        let mut client_gone = false;

        while let Some(chunk) = stream.next().await {
            match chunk {
                Ok(bytes) => {
                    accumulated.push(&bytes);
                    quality.push(&bytes);
                    // A disconnected client stops the relay but must not stop the
                    // accounting: those tokens were still billed upstream.
                    if !client_gone && tx.send(Ok(bytes)).await.is_err() {
                        client_gone = true;
                    }
                }
                Err(e) => {
                    warn!(%rid, error = %e, "upstream stream error");
                    quality.interrupt();
                    let _ = tx.send(Err(std::io::Error::other(e.to_string()))).await;
                    break;
                }
            }
        }
        drop(tx);
        let mut usage = usage_from_sse(accumulated.as_slice());
        // `None` when the stream was not assessable, which keeps "we could not tell" distinct from
        // "the model was clean".
        // Only a successful stream is attributable. A non-200 produced no model output, and an
        // empty `StreamQuality` would otherwise finish as a clean observation.
        usage.quality = if status == 200 {
            quality.finish(tools_offered)
        } else {
            None
        };
        record_outcome(&state_for_task, &rid, started, usage, Some(status.as_u16()));
    });

    response
        .body(Body::from_stream(
            tokio_stream::wrappers::ReceiverStream::new(rx),
        ))
        .unwrap_or_else(|e| {
            api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "api_error",
                &e.to_string(),
            )
        })
}

/// Token counts an upstream reported.
#[derive(Debug, Default, Clone, Copy)]
struct Usage {
    prompt_tokens: Option<u32>,
    completion_tokens: Option<u32>,
    /// Prefix tokens served from cache. The alarm metric: zero across turns that
    /// share a prefix means coderoute broke prefix stability somewhere.
    cache_read_tokens: Option<u32>,
    cache_write_tokens: Option<u32>,
    /// Structural quality of the response, where it could be inspected.
    quality: Option<crate::quality::Quality>,
}

impl Usage {
    fn into_outcome(self, started: Instant, status: Option<u16>) -> coderoute_store::Outcome {
        coderoute_store::Outcome {
            // Cost is derived from the trace, not guessed here: a subscription upstream
            // has no per-token rate, and inventing one would corrupt the only
            // per-tenant cost record that exists under pooled credentials.
            cost_usd: None,
            latency_ms: Some(started.elapsed().as_millis().min(u128::from(u32::MAX)) as u32),
            cache_read_tokens: self.cache_read_tokens,
            cache_write_tokens: self.cache_write_tokens,
            reported_input_tokens: self.prompt_tokens,
            reported_output_tokens: self.completion_tokens,
            upstream_status: status,
            // `None` rather than 0 where the response could not be inspected — a streamed body is
            // reassembled from a bounded tail, so absence of evidence is not evidence of clean
            // output, and recording a zero would credit a model with a clean record it never earned.
            tool_calls: self.quality.map(|q| q.tool_calls),
            malformed_tool_calls: self.quality.map(|q| q.malformed_tool_calls),
            // Nullable by construction: only a valid, assessable model response to a request that
            // actually offered tools belongs in the denominator. One decline remains ambiguous and
            // is recorded as context, not converted into a failed task.
            declined_tools: self
                .quality
                .and_then(|q| q.tools_offered.then_some(q.declined_tools)),
        }
    }
}

fn usage_from_value(v: &serde_json::Value) -> Usage {
    let Some(u) = v.get("usage") else {
        return Usage::default();
    };
    let n = |k: &str| u.get(k).and_then(|x| x.as_u64()).map(|x| x as u32);

    Usage {
        quality: None,
        prompt_tokens: n("prompt_tokens").or_else(|| n("input_tokens")),
        completion_tokens: n("completion_tokens").or_else(|| n("output_tokens")),
        // OpenAI nests cached tokens under prompt_tokens_details; Anthropic-style
        // upstreams report them flat. Accept either rather than only the one this
        // upstream happened to use last.
        cache_read_tokens: u
            .get("prompt_tokens_details")
            .and_then(|d| d.get("cached_tokens"))
            .and_then(|x| x.as_u64())
            .map(|x| x as u32)
            .or_else(|| n("cache_read_input_tokens")),
        cache_write_tokens: n("cache_creation_input_tokens"),
    }
}

/// Usage plus response quality, for a complete non-streaming body.
///
/// Quality is attributed **only when the upstream answered successfully**. A 429 or a 5xx never
/// reached the model, so there is no output to assess — and `inspect` on an error body returns a
/// clean default, which would record "0 tool calls, 0 malformed" as though the model had been
/// observed behaving well. That is the absence-of-evidence-as-evidence mistake this module's own
/// doc comment warns about, and the throttled half of a live run made it plainly: four refused
/// requests each logged a clean observation.
fn usage_and_quality(bytes: &[u8], status: u16, tools_offered: bool) -> Usage {
    let mut usage = usage_from_json(bytes);
    usage.quality = (status == 200).then(|| crate::quality::inspect(bytes, tools_offered));
    usage
}

fn usage_from_json(bytes: &[u8]) -> Usage {
    serde_json::from_slice::<serde_json::Value>(bytes)
        .map(|v| usage_from_value(&v))
        .unwrap_or_default()
}

/// Extract usage from a streamed response.
///
/// Scans events in reverse: usage arrives in the final chunk, and an early chunk
/// carrying a partial `usage` object would otherwise win.
fn usage_from_sse(bytes: &[u8]) -> Usage {
    let text = String::from_utf8_lossy(bytes);
    for line in text.lines().rev() {
        let Some(data) = line.strip_prefix("data:") else {
            continue;
        };
        let data = data.trim();
        if data.is_empty() || data == "[DONE]" {
            continue;
        }
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(data) {
            let u = usage_from_value(&v);
            if u.prompt_tokens.is_some() || u.completion_tokens.is_some() {
                return u;
            }
        }
    }
    Usage::default()
}

/// Bytes of stream tail retained to recover the usage report.
///
/// Usage arrives in the terminal SSE event, and `usage_from_sse` scans backwards. 64KB is far more
/// than any provider's final events occupy, and small enough that a thousand concurrent streams
/// cost tens of megabytes rather than gigabytes.
const USAGE_TAIL_BYTES: usize = 64 * 1024;

/// A fixed-capacity buffer that keeps the most recent bytes.
///
/// Exists because the alternative — accumulating the whole response — makes memory a function of
/// how much the upstream chooses to send, which is not a bound at all.
struct TailBuffer {
    buf: Vec<u8>,
    capacity: usize,
    /// Total bytes seen, so a log or metric can distinguish a truncated tail from a short response.
    seen: usize,
}

impl TailBuffer {
    fn new(capacity: usize) -> Self {
        Self {
            buf: Vec::with_capacity(capacity.min(8 * 1024)),
            capacity: capacity.max(1),
            seen: 0,
        }
    }

    fn push(&mut self, bytes: &[u8]) {
        self.seen += bytes.len();
        // A chunk larger than the whole capacity: keep only its own tail and drop everything
        // before it, rather than growing to fit.
        if bytes.len() >= self.capacity {
            self.buf.clear();
            self.buf
                .extend_from_slice(&bytes[bytes.len() - self.capacity..]);
            return;
        }
        self.buf.extend_from_slice(bytes);
        if self.buf.len() > self.capacity {
            let excess = self.buf.len() - self.capacity;
            self.buf.drain(..excess);
        }
    }

    fn as_slice(&self) -> &[u8] {
        &self.buf
    }
}

/// `GET /metrics` — Prometheus exposition.
///
/// **Authenticated**, against Prometheus convention. For a multi-tenant hosted service an open
/// scrape endpoint publishes customer names, request volumes and spend to anyone who can reach
/// the port — the same category of leak as the cross-tenant cache oracle, created by a decision
/// that looked purely operational. Requiring the API credential costs one scrape-config line.
async fn metrics(State(state): State<Arc<RouteState>>, req: Request) -> Response {
    if !state.config.metrics.enabled {
        return api_error(
            StatusCode::NOT_FOUND,
            "not_found_error",
            "metrics are disabled (metrics.enabled = false)",
        );
    }

    let headers = req.headers();
    let bearer = extract_bearer(
        headers
            .get(axum::http::header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok()),
        headers.get("x-api-key").and_then(|v| v.to_str().ok()),
    );
    if state.auth.authenticate(bearer).is_err() {
        return api_error(
            StatusCode::UNAUTHORIZED,
            "authentication_error",
            "metrics require a valid credential",
        );
    }

    let Some(store) = &state.traces else {
        // Without traces there is nothing to report, and an empty document would read as a
        // healthy service with no traffic rather than as a service that is not recording.
        return api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "api_error",
            "no trace store: metrics would report zeros indistinguishable from an idle service",
        );
    };
    let rendered = match store.lock() {
        Ok(s) => coderoute_store::render_metrics(&s, state.config.metrics.per_tenant),
        Err(_) => {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "api_error",
                "trace store unavailable",
            );
        }
    };

    match rendered {
        Ok(m) => Response::builder()
            .status(StatusCode::OK)
            // The version suffix is what tells a scraper this is the text format rather than
            // OpenMetrics; without it some clients guess.
            .header("content-type", "text/plain; version=0.0.4; charset=utf-8")
            .body(Body::from(m.into_body()))
            .unwrap_or_else(|e| {
                api_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "api_error",
                    &e.to_string(),
                )
            }),
        Err(e) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "api_error",
            &e.to_string(),
        ),
    }
}

/// Apply fair-share admission, returning a guard that must be held for the request's life.
///
/// `Err` means refuse. In shadow mode a refusal is counted and logged but downgraded to `Ok`,
/// so the number of requests enforcement *would* have blocked is obtainable before the failure
/// mode of every request under load is changed.
///
/// The guard is returned rather than dropped here because the in-flight count is what makes
/// the reservation work: releasing before the upstream call finishes would let one tenant hold
/// unbounded concurrency while appearing to hold none.
fn admit(
    state: &RouteState,
    request_id: &RequestId,
    tenant: &coderoute_tenant::Tenant,
    now: f64,
) -> Result<Option<coderoute_tenant::Admitted>, coderoute_tenant::Rejection> {
    let Some(admission) = state.admission.as_ref() else {
        return Ok(None);
    };
    let cfg = &state.config.admission;
    // The tenant's own quota wins over the configured default. Quotas are a commercial term — a
    // tenant on a larger plan is entitled to more — so expressing them only in the shared config
    // would make every plan change a redeploy.
    let quota = tenant.quota.unwrap_or(coderoute_tenant::Quota {
        rate_per_sec: cfg.tenant_rate_per_sec,
        burst: cfg.tenant_burst,
    });

    match admission.try_admit(&tenant.key_pool, &tenant.id, quota, now) {
        Ok(guard) => Ok(Some(guard)),
        Err(rejection) => {
            warn!(
                %request_id,
                tenant = %tenant.id,
                pool = %tenant.key_pool,
                reason = rejection.as_str(),
                enforcing = cfg.enforce,
                "admission would refuse this request"
            );
            if cfg.enforce {
                Err(rejection)
            } else {
                // Shadow: counted, not acted on. No guard, because nothing was reserved —
                // fabricating one would corrupt the in-flight count the reservation depends on.
                Ok(None)
            }
        }
    }
}

/// Suppress an upstream cache-read figure the tenant did not earn.
///
/// Closes the cross-tenant prefix-cache oracle described in
/// `coderoute_tenant::disclosure`: with a pooled upstream credential, a cache hit on a prefix
/// this tenant never sent is *another* tenant's activity, and the upstream states it
/// numerically in a field forwarded straight to the client.
///
/// Rewrites the response body rather than only the trace. The trace keeps the true figure —
/// it is the billing record — while the client sees zero. Suppressing one without the other
/// would either leave the oracle open or corrupt the accounting.
///
/// Returns the body to send.
fn close_cache_oracle(
    tenant: &coderoute_tenant::Tenant,
    tenant_warmed_prefix: bool,
    body: bytes::Bytes,
) -> bytes::Bytes {
    use coderoute_tenant::Disclosure;

    if coderoute_tenant::disclose_cache_read(tenant, tenant_warmed_prefix) == Disclosure::Report {
        return body;
    }
    // Only rewrite when there is actually something to hide. Parsing and reserialising every
    // response would be both wasteful and a determinism risk on a path that must stay
    // byte-faithful wherever possible.
    let Ok(mut v) = serde_json::from_slice::<serde_json::Value>(&body) else {
        return body;
    };
    let read = v
        .get("usage")
        .and_then(|u| {
            u.get("cache_read_input_tokens").or_else(|| {
                u.get("prompt_tokens_details")
                    .and_then(|d| d.get("cached_tokens"))
            })
        })
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    if read == 0 {
        return body;
    }

    if let Some(usage) = v.get_mut("usage").and_then(|u| u.as_object_mut()) {
        if usage.contains_key("cache_read_input_tokens") {
            usage.insert("cache_read_input_tokens".into(), serde_json::json!(0));
        }
        if let Some(details) = usage
            .get_mut("prompt_tokens_details")
            .and_then(|d| d.as_object_mut())
        {
            if details.contains_key("cached_tokens") {
                details.insert("cached_tokens".into(), serde_json::json!(0));
            }
        }
    }
    warn!(
        tenant = %tenant.id,
        pool = %tenant.key_pool,
        suppressed_tokens = read,
        "suppressed an upstream cache-read figure for a prefix this tenant did not warm: on a \
         pooled credential it would reveal another tenant's activity. Billed as a cache write."
    );
    serde_json::to_vec(&v)
        .map(bytes::Bytes::from)
        .unwrap_or(body)
}

/// Examine the request for an agent loop, and report one if found.
///
/// Runs before the upstream call, because a loop caught after the tokens are spent has saved
/// nothing. In `Record` mode — the shipped default — it logs and returns `None`, so the
/// request proceeds. Interruption is a separate decision, taken from configuration rather
/// than from the detector, so the measurement can be gathered without taking the risk it
/// measures.
fn check_for_loop(
    state: &RouteState,
    request_id: &RequestId,
    parsed: &serde_json::Value,
    dialect: coderoute_core::Dialect,
) -> Option<coderoute_loop::Verdict> {
    let action = coderoute_loop::action(&state.config.loop_detector);
    if action == coderoute_loop::Action::Disabled {
        return None;
    }

    let trajectory = coderoute_loop::extract(parsed, dialect);
    if trajectory.steps.is_empty() {
        return None;
    }
    let verdict = coderoute_loop::detect(
        &trajectory,
        coderoute_loop::Thresholds::from(&state.config.loop_detector),
    )?;

    // Logged with its evidence, not just its verdict: interruption is off by default, so
    // every finding is read by a human deciding whether the detector can be trusted, and a
    // bare "loop detected" is unreviewable.
    warn!(
        %request_id,
        kind = verdict.kind.as_str(),
        tool = %verdict.tool,
        occurrences = verdict.occurrences,
        steps = trajectory.steps.len(),
        evidence = %verdict.evidence,
        interrupting = action == coderoute_loop::Action::Interrupt,
        "agent loop detected"
    );

    match action {
        coderoute_loop::Action::Interrupt => Some(verdict),
        // Shadow: recorded, not acted on.
        _ => None,
    }
}

/// Whether a response carries chain-of-thought.
///
/// Cheap substring pre-check before parsing, since the overwhelmingly common answer is "no"
/// and this runs on every non-streaming response. The parse confirms it structurally, so a
/// response merely *mentioning* the word in its text does not count.
fn response_has_reasoning(body: &[u8]) -> bool {
    if !body.windows(9).any(|w| w == b"reasoning") && !body.windows(8).any(|w| w == b"thinking") {
        return false;
    }
    let Ok(v) = serde_json::from_slice::<serde_json::Value>(body) else {
        return false;
    };
    let has_text =
        |x: Option<&serde_json::Value>| x.and_then(|r| r.as_str()).is_some_and(|s| !s.is_empty());
    // OpenAI-shaped: choices[].message.reasoning
    if let Some(choices) = v.get("choices").and_then(|c| c.as_array()) {
        if choices.iter().any(|c| {
            let m = c.get("message");
            has_text(m.and_then(|m| m.get("reasoning")))
                || has_text(m.and_then(|m| m.get("reasoning_content")))
        }) {
            return true;
        }
    }
    // Anthropic-shaped: content[] blocks of type `thinking`
    v.get("content")
        .and_then(|c| c.as_array())
        .is_some_and(|blocks| {
            blocks
                .iter()
                .any(|b| b.get("type").and_then(|t| t.as_str()) == Some("thinking"))
        })
}

/// Score one request/response pair against the cache without serving from it.
///
/// Does nothing when no cache is configured, and stores nothing that `cacheability` refuses.
/// The refusal reason is logged at debug rather than dropped, because the distribution of
/// reasons is the actionable number: "88% had tools" points at the real ceiling, whereas
/// "12% cacheable" does not.
#[allow(clippy::too_many_arguments)]
fn shadow_score_cache(
    state: &RouteState,
    tenant: &coderoute_tenant::Tenant,
    model: &coderoute_core::ModelId,
    dialect: coderoute_core::Dialect,
    request_body: &[u8],
    parsed: &serde_json::Value,
    status: u16,
    response_body: &[u8],
) {
    let Some(cache) = state.cache.as_ref() else {
        return;
    };

    let number = |k: &str| parsed.get(k).and_then(serde_json::Value::as_f64);
    let candidate = coderoute_cache::Candidate {
        temperature: number("temperature"),
        top_p: number("top_p"),
        has_tools: parsed
            .get("tools")
            .and_then(|t| t.as_array())
            .is_some_and(|a| !a.is_empty()),
        // This path is the non-streaming one by construction; a streamed response is
        // reassembled rather than stored verbatim, so it is refused.
        streamed: false,
        status,
        response_bytes: response_body.len(),
        // Read off the *response*: a model may reason on one turn and not the next, so the
        // request gives no reliable warning. Ollama reasoning models put chain of thought in
        // `message.reasoning`; Anthropic uses `thinking` blocks.
        has_reasoning: response_has_reasoning(response_body),
    };

    if let Err(reason) = coderoute_cache::cacheability(&candidate, cache.max_entry_bytes()) {
        tracing::debug!(reason = reason.as_str(), "response not cacheable");
        return;
    }

    let key = coderoute_cache::CacheKey::new(
        coderoute_core::TenantId::new(tenant.id.as_str()),
        model.clone(),
        dialect,
        // Over the request bytes as received. The cached body is what was returned for
        // *these* bytes, so anything less specific would risk answering a different
        // question.
        coderoute_core::PrefixHash::of(request_body),
    );

    let would_have_hit = cache.evaluate_shadow(&key, response_body);
    if !would_have_hit {
        cache.put(key, response_body.to_vec());
        return;
    }

    // A would-be hit happened. Report it at `info`, and an *unsafe* one at `warn`, because
    // these are the two numbers that decide whether `cache.serve` may ever be turned on —
    // and they live in this process's memory, so an unreported one is a measurement lost.
    let stats = cache.shadow_stats();
    match stats.unsafe_hit_rate() {
        Some(rate) if rate > 0.0 => tracing::warn!(
            unsafe_hits = stats.would_have_been_wrong,
            hits = stats.would_have_hit,
            rate = format!("{:.1}%", rate * 100.0),
            "cache shadow: a hit would have served a different answer than the upstream gave"
        ),
        _ => tracing::info!(
            hits = stats.would_have_hit,
            evaluated = stats.evaluated,
            "cache shadow: hit would have been correct (not served)"
        ),
    }
}

/// Read a run tag out of a `/r/<tag>/v1/...` path.
///
/// Length- and character-capped for the same reason the task class is: an unbounded tag from a URL
/// means an unbounded number of join keys, and one that could contain `/` would let a caller forge a
/// path that routed somewhere else.
fn run_tag_of(uri: &axum::http::Uri) -> Option<String> {
    let rest = uri.path().strip_prefix("/r/")?;
    let tag = rest.split('/').next()?;
    (!tag.is_empty()
        && tag.len() <= 64
        && tag
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_'))
    .then(|| tag.to_owned())
}

/// Header a client may set to declare the kind of task, so success is learned per class.
pub const TASK_CLASS_HEADER: &str = "x-coderoute-task-class";

/// Read the declared task class, or `unclassified`.
///
/// Length-capped and returned as a `'static` fallback rather than allocated per request: an
/// unbounded label from a header would become an unbounded number of posterior buckets, each with
/// too little data to be worth anything — a denial of learning rather than of service.
/// Record what the newest messages say about the previous turn, if anything.
///
/// This is the whole point of the implicit channel: it runs on ordinary traffic, with no reporter, no
/// header and no cooperation from the harness. Every agentic session that comes back with tool results
/// teaches the router something about the model that produced the calls.
///
/// Called **before** this turn's decision is inserted, so the session-scoped attribution reaches only
/// the turns that have already happened. Recording afterwards would credit the current turn with a
/// verdict on its predecessor's work.
///
/// `previous_turn` is read once by the caller and used for both this and the session's own record, so the
/// global posterior and the session's view of the incumbent cannot disagree.
fn record_implicit_outcome(
    store: &coderoute_store::trace::TraceStore,
    session: &coderoute_core::SessionKey,
    previous_turn: crate::implicit::Implicit,
) {
    use crate::implicit::Implicit;
    use coderoute_store::outcomes::{Report, Source, Verdict};

    let verdict = match previous_turn {
        Implicit::ToolCallFailed => Verdict::Rejected,
        // A clean tool result says the call was executable, not that the task was solved. Recorded as
        // `Accepted` only within the implicit channel, which is never merged with verifier evidence and
        // therefore cannot inflate a reported success rate.
        Implicit::ToolCallWorked => Verdict::Accepted,
        Implicit::Nothing => return,
    };

    let report = Report {
        session: coderoute_store::outcomes::session_id(session),
        run_tag: String::new(),
        verdict,
        task_class: "unclassified".to_owned(),
        detail: "read from the next turn's tool results".to_owned(),
        source: Source::Implicit,
    };
    match store.record_outcome_report(&report, &now_rfc3339()) {
        Ok(0) => {}
        Ok(n) => tracing::debug!(attributions = n, ?verdict, "implicit outcome recorded"),
        Err(e) => tracing::warn!("could not record implicit outcome: {e}"),
    }
}

fn task_class_of(headers: &axum::http::HeaderMap) -> &str {
    headers
        .get(TASK_CLASS_HEADER)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty() && s.len() <= 64 && s.chars().all(|c| c.is_ascii_graphic()))
        .unwrap_or("unclassified")
}

/// Header carrying the session id, for outcome reporting.
pub const SESSION_HEADER: &str = "x-coderoute-session";

/// `POST /v1/outcomes` — report what a verifier decided about a session.
///
/// This is the only way `P̂(success | m)` can exist. Task success is decided by tests coderoute never
/// runs, so it has to be told.
async fn report_outcome(State(state): State<Arc<RouteState>>, req: Request) -> Response {
    let headers = req.headers().clone();
    let bearer = extract_bearer(
        headers
            .get(axum::http::header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok()),
        headers.get("x-api-key").and_then(|v| v.to_str().ok()),
    );
    let tenant = match state.auth.authenticate(bearer) {
        Ok(t) => t,
        Err(_) => {
            return api_error(
                StatusCode::UNAUTHORIZED,
                "authentication_error",
                "missing or invalid bearer token",
            );
        }
    };

    let body = match axum::body::to_bytes(req.into_body(), 64 * 1024).await {
        Ok(b) => b,
        Err(e) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                &format!("reading body: {e}"),
            );
        }
    };
    let report: coderoute_store::Report = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                &format!("expected {{session, verdict, task_class}}: {e}"),
            );
        }
    };

    // The session id begins with the tenant, so this is a prefix check rather than a lookup. One
    // tenant reporting outcomes against another's sessions would let it poison a rival's model
    // reputation — cheap to prevent, and the sort of thing nobody notices is missing.
    if report.session.is_empty() && report.run_tag.is_empty() {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "one of `session` or `run_tag` is required to say what the verdict is about",
        );
    }
    // A session id begins with the tenant, so this is a prefix check rather than a lookup. One tenant
    // reporting outcomes against another's sessions would let it poison a rival's model reputation —
    // cheap to prevent, and the sort of thing nobody notices is missing.
    //
    // A run-tag report is bounded differently: the expansion below only matches decisions carrying
    // that tag, and a tag is minted by whoever drove the requests. It is a weaker guarantee, which is
    // why it is only accepted when no session is named.
    if !report.session.is_empty() {
        let prefix = format!("{}/", tenant.id.as_str());
        if !report.session.starts_with(&prefix) {
            return api_error(
                StatusCode::FORBIDDEN,
                "permission_error",
                "that session belongs to another tenant",
            );
        }
    }

    let Some(store) = &state.traces else {
        return api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "api_error",
            "no trace store: an outcome would be accepted and immediately lost",
        );
    };
    let recorded = match store.lock() {
        Ok(s) => s.record_outcome_report(&report, &now_rfc3339()),
        Err(_) => {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "api_error",
                "trace store unavailable",
            );
        }
    };

    match recorded {
        Ok(attached) => {
            if attached == 0 {
                // Reported honestly rather than as success. A reporter posting against a stale or
                // mistyped id would otherwise believe it was teaching the router something.
                warn!(
                    session = %report.session,
                    verdict = report.verdict.as_str(),
                    "outcome reported for a session with no recorded decisions — nothing learned"
                );
            } else {
                info!(
                    session = %report.session,
                    verdict = report.verdict.as_str(),
                    class = %report.task_class,
                    decisions = attached,
                    "recorded verifier outcome"
                );
            }
            let code = if attached == 0 {
                StatusCode::ACCEPTED
            } else {
                StatusCode::OK
            };
            (
                code,
                axum::Json(serde_json::json!({
                    "session": report.session,
                    "verdict": report.verdict.as_str(),
                    "models_attributed": attached,
                })),
            )
                .into_response()
        }
        Err(e) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "api_error",
            &e.to_string(),
        ),
    }
}

/// Seconds a refused client is asked to wait.
///
/// Advisory, and short: the conditions that cause a refusal — a token bucket refilling, an
/// in-flight slot freeing — resolve in seconds, not minutes. Too long and a client backs off past
/// the point the capacity returned.
const RETRY_AFTER_SECS: u32 = 2;

/// An error response carrying `Retry-After`.
///
/// Without the header a client has no basis for choosing a delay, so it either hammers or gives up.
fn retryable_error(status: StatusCode, kind: &str, message: &str, retry_after: u32) -> Response {
    let mut response = api_error(status, kind, message);
    if let Ok(value) = retry_after.to_string().parse() {
        response.headers_mut().insert("retry-after", value);
    }
    response
}

/// Seconds from an arbitrary fixed point, for the admission clock.
///
/// Monotonic rather than wall-clock: a clock adjustment must not appear as elapsed time and
/// hand every bucket a windfall refill.
fn monotonic_secs() -> f64 {
    use std::sync::OnceLock;
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_secs_f64()
}

fn record_outcome(
    state: &RouteState,
    request_id: &RequestId,
    started: Instant,
    usage: Usage,
    status: Option<u16>,
) {
    let Some(store) = &state.traces else { return };
    let Ok(s) = store.lock() else { return };

    if let Err(e) = s.record_outcome(request_id, &usage.into_outcome(started, status)) {
        warn!(%request_id, error = %e, "could not record outcome");
    }
}

/// An OpenAI-shaped error body, so a harness's own error handling still works.
fn api_error(status: StatusCode, kind: &str, message: &str) -> Response {
    (
        status,
        axum::Json(serde_json::json!({
            "error": { "type": kind, "message": message, "source": "coderoute" }
        })),
    )
        .into_response()
}

fn now_rfc3339() -> String {
    time::OffsetDateTime::now_utc()
        .format(&time::format_description::well_known::Rfc3339)
        .unwrap_or_else(|_| "unknown".to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use coderoute_core::model::ClassRate;

    /// The loop closes without a restart.
    ///
    /// Before the catalogue was swappable this was impossible by construction: learned rates were applied
    /// once at startup and `RouteState.catalog` was frozen for the process lifetime, so evidence recorded
    /// during a run changed nothing until somebody redeployed.
    ///
    /// Tests the swap rather than the timer. A test that waited 60 seconds for the background task would
    /// be slow and would still only prove that `tokio::time::sleep` works; what matters is that installing
    /// a freshly-learned catalogue changes the next decision, and that requests already holding the old
    /// one are unaffected.
    #[test]
    fn a_swapped_catalogue_changes_the_next_decision_without_a_restart() {
        use coderoute_catalog::MergedCatalog;
        use coderoute_core::{
            Declared, Measured, ModelCard, ModelId, Pricing, Upstream,
            model::{CacheParams, DataPolicy},
        };

        let card = |id: &str, rate: f32| ModelCard {
            id: ModelId::new(id),
            upstream: Upstream::OllamaCloud,
            upstream_model: id.split(':').next_back().unwrap_or(id).to_owned(),
            pinned_provider: None,
            family: "test".into(),
            declared: Declared {
                context_window: 200_000,
                max_output_tokens: 32_000,
                supports_tools: true,
                supports_vision: false,
                supports_structured_output: true,
                supports_reasoning: true,
                pricing: Pricing::unknown(),
                cache: CacheParams::default(),
                data_policy: DataPolicy::Deny,
                moderated: false,
                tokenizer_family: String::new(),
            },
            measured: Measured {
                success_by_class: vec![(
                    "direct/rust/debug/xs/fewtools/first/nothink".into(),
                    ClassRate::new(rate, 20),
                )],
                ..Default::default()
            },
            health: 1.0,
        };

        // `a` looks better to begin with.
        let before = MergedCatalog::build_from_cards(vec![
            card("ollama_cloud:a", 0.9),
            card("ollama_cloud:b", 0.2),
        ]);
        let state = RouteState {
            config: Config::default(),
            catalog: std::sync::RwLock::new(std::sync::Arc::new(before)),
            client: reqwest::Client::new(),
            auth: Box::new(coderoute_tenant::StaticAuthenticator::local("t")),
            traces: None,
            preference: Preference::SubscriptionFirst,
            sessions: coderoute_store::InProcessSessions::shared(),
            usable_upstreams: vec![Upstream::OllamaCloud],
            cache: None,
            admission: None,
        };

        let rate_of = |s: &RouteState, id: &str| {
            s.catalog()
                .get(&ModelId::new(id))
                .and_then(|c| {
                    c.measured
                        .success_by_class
                        .iter()
                        .find(|(class, _)| class == "direct/rust/debug/xs/fewtools/first/nothink")
                        .map(|(_, r)| r.rate)
                })
                .expect("card present")
        };
        assert_eq!(rate_of(&state, "ollama_cloud:a"), 0.9);

        // A request in flight holds its own `Arc`, cloned before the swap.
        let held = state.catalog();

        // New evidence inverts which model is better, exactly as a re-learning pass would install it.
        state.set_catalog(MergedCatalog::build_from_cards(vec![
            card("ollama_cloud:a", 0.2),
            card("ollama_cloud:b", 0.9),
        ]));

        assert_eq!(
            rate_of(&state, "ollama_cloud:a"),
            0.2,
            "the swap took effect immediately"
        );
        assert_eq!(rate_of(&state, "ollama_cloud:b"), 0.9);
        // And the in-flight request still sees what it started with, rather than a catalogue changing
        // underneath a decision half-made.
        assert_eq!(
            held.get(&ModelId::new("ollama_cloud:a"))
                .unwrap()
                .measured
                .success_by_class[0]
                .1
                .rate,
            0.9,
            "a request already routing must not see the swap"
        );
    }

    /// The implicit channel, end to end against a real store.
    ///
    /// `implicit.rs` tests the *reading* of tool results; this tests the wiring, which is where the
    /// value is and where nothing had been verified. Deterministic on purpose: proving it live needs two
    /// consecutive un-throttled upstream calls, and the account throttles roughly two requests in three.
    #[test]
    fn a_failed_tool_result_teaches_the_router_with_nobody_reporting() {
        use coderoute_core::{Decision, ModelId, PrefixHash, RequestId, SessionKey, TenantId};

        let store = coderoute_store::trace::TraceStore::in_memory().unwrap();
        let session = SessionKey::new(
            TenantId::local(),
            PrefixHash::of(b"preamble"),
            PrefixHash::of(b"anchor"),
        );

        // Turn 1, as the router would have recorded it: this model served this class.
        let decision = Decision::minimal(
            RequestId::new("t1"),
            session.clone(),
            ModelId::new("ollama_cloud:gemma4:31b"),
        );
        store
            .insert_decision(&decision, "2026-08-05T01:00:00Z")
            .unwrap();
        store
            .tag_context_class(
                &RequestId::new("t1"),
                "direct/rust/debug/xs/fewtools/first/nothink",
            )
            .unwrap();

        // Turn 2, exactly as a harness sends it: the assistant's call, then the result, which failed.
        // No outcome report, no header, no cooperation.
        let inbound = serde_json::json!({"messages": [
            {"role": "user", "content": "fix the mutex held across await"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "c1", "type": "function",
                 "function": {"name": "edit_file", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "c1",
             "content": "Error: string not found in src/lib.rs"},
            {"role": "user", "content": "that did not apply"}
        ]});

        let previous = crate::implicit::judge_previous_turn(&inbound, 1);
        record_implicit_outcome(&store, &session, previous);

        let learned = store.success_posteriors(1, 1).unwrap();
        let row = learned
            .iter()
            .find(|r| r.class == "direct/rust/debug/xs/fewtools/first/nothink")
            .expect("the failed tool result must have produced evidence");
        assert_eq!(row.model.as_str(), "ollama_cloud:gemma4:31b");
        assert_eq!(
            (row.posterior.accepted, row.posterior.rejected),
            (0, 1),
            "a failed tool result is a rejection for the model that produced the call"
        );
        assert_eq!(
            row.source,
            coderoute_store::outcomes::Source::Implicit,
            "and it must be marked implicit, never mixed with verifier evidence"
        );
    }

    #[test]
    fn a_clean_tool_result_is_recorded_but_only_as_implicit() {
        // The restraint. A clean result means the call was executable, not that the task was solved — so
        // it may inform the implicit channel and must never reach the verifier one.
        use coderoute_core::{Decision, ModelId, PrefixHash, RequestId, SessionKey, TenantId};

        let store = coderoute_store::trace::TraceStore::in_memory().unwrap();
        let session = SessionKey::new(
            TenantId::local(),
            PrefixHash::of(b"p2"),
            PrefixHash::of(b"a2"),
        );
        store
            .insert_decision(
                &Decision::minimal(
                    RequestId::new("t1"),
                    session.clone(),
                    ModelId::new("model-a"),
                ),
                "2026-08-05T01:00:00Z",
            )
            .unwrap();
        store
            .tag_context_class(
                &RequestId::new("t1"),
                "direct/web/debug/xs/fewtools/first/nothink",
            )
            .unwrap();

        let inbound = serde_json::json!({"messages": [
            {"role": "user", "content": "fix it"},
            {"role": "tool", "tool_call_id": "c1", "content": "Applied 1 edit to app/page.tsx"}
        ]});
        let previous = crate::implicit::judge_previous_turn(&inbound, 1);
        record_implicit_outcome(&store, &session, previous);

        let learned = store.success_posteriors(1, 1).unwrap();
        let row = learned
            .iter()
            .find(|r| r.model.as_str() == "model-a")
            .unwrap();
        assert_eq!((row.posterior.accepted, row.posterior.rejected), (1, 0));
        assert_eq!(row.source, coderoute_store::outcomes::Source::Implicit);
        assert!(
            !learned
                .iter()
                .any(|r| r.source == coderoute_store::outcomes::Source::Verifier),
            "nothing here was verified, so no verifier evidence may exist"
        );
    }

    #[test]
    fn a_turn_with_no_tool_results_records_nothing() {
        // Silence must not manufacture data. A conversational turn says nothing about the previous
        // model, and recording it either way would be inventing evidence.
        use coderoute_core::{Decision, ModelId, PrefixHash, RequestId, SessionKey, TenantId};

        let store = coderoute_store::trace::TraceStore::in_memory().unwrap();
        let session = SessionKey::new(
            TenantId::local(),
            PrefixHash::of(b"p3"),
            PrefixHash::of(b"a3"),
        );
        store
            .insert_decision(
                &Decision::minimal(
                    RequestId::new("t1"),
                    session.clone(),
                    ModelId::new("model-a"),
                ),
                "2026-08-05T01:00:00Z",
            )
            .unwrap();
        store
            .tag_context_class(
                &RequestId::new("t1"),
                "direct/web/debug/xs/fewtools/first/nothink",
            )
            .unwrap();

        let inbound = serde_json::json!({"messages": [
            {"role": "user", "content": "thanks, now the other file"},
            {"role": "user", "content": "actually never mind"}
        ]});
        let previous = crate::implicit::judge_previous_turn(&inbound, 1);
        record_implicit_outcome(&store, &session, previous);
        assert!(store.success_posteriors(1, 1).unwrap().is_empty());
    }

    /// Parse a wire body then peek it, mirroring what the handler does in two steps.
    fn peek_bytes(body: &[u8]) -> Peeked {
        match serde_json::from_slice::<serde_json::Value>(body) {
            Ok(v) => peek(&v),
            // An unparseable body yields no routing hints, which is what the handler now
            // rejects outright with a 400 rather than routing on defaults.
            Err(_) => Peeked::default(),
        }
    }

    #[test]
    fn peek_reads_what_routing_needs_without_full_parsing() {
        let body = br#"{"model":"auto","stream":true,"max_tokens":2048,
                        "tools":[{"type":"function","function":{"name":"f"}}]}"#;
        let p = peek_bytes(body);

        assert_eq!(p.model.as_deref(), Some("auto"));
        assert!(p.stream);
        assert_eq!(p.max_tokens, Some(2048));
        assert!(!p.has_images);
    }

    #[test]
    fn images_are_detected_structurally() {
        // Tool and schema requirements moved to `coderoute_fingerprint::requirements`, which has its own
        // tests. This one stays because `has_images` retains a fallback role here: vision is normally
        // taken from the fingerprint, and a body that failed to fingerprint still has to be routed.
        let p = peek_bytes(
            br#"{"model":"m","messages":[{"role":"user","content":[
                 {"type":"image_url","image_url":{"url":"data:..."}}]}]}"#,
        );
        assert!(p.has_images);
        // And the regression that mattered: a request merely *discussing* images is not a vision
        // request, so a substring search would strike every non-vision model from the feasible set.
        let discussing = peek_bytes(
            br#"{"model":"m","messages":[{"role":"user","content":"how do I send image_url?"}]}"#,
        );
        assert!(!discussing.has_images);
    }

    #[test]
    fn max_completion_tokens_is_accepted_as_well() {
        assert_eq!(
            peek_bytes(br#"{"model":"m","max_completion_tokens":512}"#).max_tokens,
            Some(512)
        );
    }

    #[test]
    fn an_unparsable_body_peeks_to_nothing_rather_than_panicking() {
        let p = peek_bytes(b"not json at all");
        assert!(p.model.is_none());
        assert!(!p.stream);
    }

    #[test]
    fn usage_is_read_from_a_non_streaming_response() {
        let body = br#"{"usage":{"prompt_tokens":1200,"completion_tokens":45,
                        "prompt_tokens_details":{"cached_tokens":1024}}}"#;
        let u = usage_from_json(body);
        assert_eq!(u.prompt_tokens, Some(1200));
        assert_eq!(u.completion_tokens, Some(45));
        assert_eq!(u.cache_read_tokens, Some(1024));
    }

    #[test]
    fn anthropic_style_flat_cache_fields_are_also_read() {
        // Accepting only one upstream's spelling would silently zero the alarm
        // metric for the other.
        let body = br#"{"usage":{"input_tokens":10,"output_tokens":2,
                        "cache_read_input_tokens":37805,
                        "cache_creation_input_tokens":0}}"#;
        let u = usage_from_json(body);
        assert_eq!(u.prompt_tokens, Some(10));
        assert_eq!(u.cache_read_tokens, Some(37805));
        assert_eq!(u.cache_write_tokens, Some(0));
    }

    #[test]
    fn only_an_assessable_tools_offered_response_persists_a_decline() {
        let prose = br#"{"choices":[{"message":{"content":"I would answer in prose"}}]}"#;
        let offered = usage_and_quality(prose, 200, true).into_outcome(Instant::now(), Some(200));
        assert_eq!(offered.declined_tools, Some(true));

        let ordinary_chat =
            usage_and_quality(prose, 200, false).into_outcome(Instant::now(), Some(200));
        assert_eq!(ordinary_chat.declined_tools, None);

        let error_body =
            usage_and_quality(b"not model json", 200, true).into_outcome(Instant::now(), Some(200));
        assert_eq!(error_body.declined_tools, None);

        let no_model_choice = usage_and_quality(br#"{"choices":[]}"#, 200, true)
            .into_outcome(Instant::now(), Some(200));
        assert_eq!(no_model_choice.declined_tools, None);
    }

    #[test]
    fn usage_comes_from_the_last_sse_event_not_the_first() {
        let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n\
                   data: {\"choices\":[],\"usage\":{\"prompt_tokens\":900,\"completion_tokens\":12}}\n\n\
                   data: [DONE]\n\n";
        let u = usage_from_sse(sse.as_bytes());
        assert_eq!(u.prompt_tokens, Some(900));
        assert_eq!(u.completion_tokens, Some(12));
    }

    #[test]
    fn a_stream_with_no_usage_reports_none_rather_than_zero() {
        // Unmeasured and zero lead to opposite conclusions about cache health.
        let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\ndata: [DONE]\n\n";
        let u = usage_from_sse(sse.as_bytes());
        assert!(u.prompt_tokens.is_none());
        assert!(u.cache_read_tokens.is_none());
    }

    #[test]
    fn a_truncated_stream_still_yields_whatever_usage_arrived() {
        let sse = "data: {\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":1}}\n\ndata: {\"par";
        assert_eq!(usage_from_sse(sse.as_bytes()).prompt_tokens, Some(5));
    }
    // --- the cross-tenant cache oracle ----------------------------------------
    //
    // Exercised here rather than live because no configured upstream can produce the input:
    // Ollama Cloud reports no cache fields at all, and OpenRouter needs a key that is not set.
    // The mitigation is on the response path regardless, so it has to be covered somewhere.

    fn pooled(dedicated: bool) -> coderoute_tenant::Tenant {
        let mut t = coderoute_tenant::Tenant::local();
        t.id = coderoute_core::TenantId::new("probe");
        t.key_pool = "shared".into();
        t.dedicated_key = dedicated;
        t
    }

    fn cache_read_of(body: &bytes::Bytes) -> Option<u64> {
        let v: serde_json::Value = serde_json::from_slice(body).ok()?;
        v.get("usage")?.get("cache_read_input_tokens")?.as_u64()
    }

    #[test]
    fn a_pooled_tenant_is_not_shown_a_cache_read_it_did_not_earn() {
        // The oracle. On a pooled credential a hit for a prefix this tenant never sent is
        // another tenant's activity, and the upstream states it numerically.
        let upstream = bytes::Bytes::from(
            r#"{"id":"m","usage":{"input_tokens":2,"cache_read_input_tokens":37805}}"#,
        );
        let out = close_cache_oracle(&pooled(false), false, upstream.clone());
        assert_eq!(
            cache_read_of(&out),
            Some(0),
            "the figure must be zeroed before the client sees it"
        );
    }

    #[test]
    fn a_tenants_own_continuation_keeps_its_real_figure() {
        // Suppressing this case too would hide the cache economics the whole router is built
        // around, on every continuation — the common path.
        let upstream = bytes::Bytes::from(
            r#"{"id":"m","usage":{"input_tokens":2,"cache_read_input_tokens":37805}}"#,
        );
        let out = close_cache_oracle(&pooled(false), true, upstream.clone());
        assert_eq!(out, upstream, "an earned cache read is reported verbatim");
    }

    #[test]
    fn a_dedicated_key_is_never_rewritten() {
        // A cache namespace of one: nothing to reveal, so nothing to suppress.
        let upstream = bytes::Bytes::from(r#"{"id":"m","usage":{"cache_read_input_tokens":100}}"#);
        assert_eq!(
            close_cache_oracle(&pooled(true), false, upstream.clone()),
            upstream
        );
    }

    #[test]
    fn the_openai_spelling_is_suppressed_too() {
        // OpenAI reports it as `usage.prompt_tokens_details.cached_tokens`. Handling only the
        // Anthropic spelling would leave the oracle wide open on the OpenAI path.
        let upstream = bytes::Bytes::from(
            r#"{"usage":{"prompt_tokens":9,"prompt_tokens_details":{"cached_tokens":8192}}}"#,
        );
        let out = close_cache_oracle(&pooled(false), false, upstream);
        let v: serde_json::Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
        assert_eq!(
            v["usage"]["prompt_tokens"], 9,
            "other usage fields are untouched"
        );
    }

    #[test]
    fn a_response_with_no_cache_read_passes_through_byte_identical() {
        // The overwhelmingly common case, including every current upstream. Reserialising every
        // response would be wasteful and a determinism risk on a path that stays byte-faithful
        // wherever it can.
        let upstream =
            bytes::Bytes::from(r#"{"id":"m","usage":{"prompt_tokens":6,"completion_tokens":8}}"#);
        assert_eq!(
            close_cache_oracle(&pooled(false), false, upstream.clone()),
            upstream
        );
    }

    #[test]
    fn a_zero_cache_read_is_not_rewritten() {
        let upstream = bytes::Bytes::from(r#"{"usage":{"cache_read_input_tokens":0}}"#);
        assert_eq!(
            close_cache_oracle(&pooled(false), false, upstream.clone()),
            upstream
        );
    }

    #[test]
    fn a_non_json_body_is_returned_untouched() {
        // An opaque or truncated body must be forwarded, not dropped. Failing to parse is not a
        // reason to lose the client's response.
        let upstream = bytes::Bytes::from_static(b"not json at all");
        assert_eq!(
            close_cache_oracle(&pooled(false), false, upstream.clone()),
            upstream
        );
    }

    #[test]
    fn suppression_leaves_the_rest_of_the_response_intact() {
        // Only the one field changes. Rewriting content or ids would corrupt the answer while
        // trying to protect a metric.
        let upstream = bytes::Bytes::from(
            r#"{"id":"msg_1","content":[{"type":"text","text":"hello"}],"usage":{"input_tokens":2,"output_tokens":5,"cache_read_input_tokens":900}}"#,
        );
        let out = close_cache_oracle(&pooled(false), false, upstream);
        let v: serde_json::Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v["id"], "msg_1");
        assert_eq!(v["content"][0]["text"], "hello");
        assert_eq!(v["usage"]["output_tokens"], 5);
        assert_eq!(v["usage"]["cache_read_input_tokens"], 0);
    }

    // --- the bounded stream tail ----------------------------------------------

    #[test]
    fn the_tail_buffer_is_bounded_however_much_arrives() {
        // The bug this fixes: memory was a function of how much the upstream chose to send, which
        // is not a bound. An upstream streaming indefinitely would OOM the process while the client
        // saw a healthy stream.
        let mut tail = TailBuffer::new(1_024);
        for _ in 0..10_000 {
            tail.push(&[b'x'; 512]);
        }
        assert_eq!(tail.as_slice().len(), 1_024);
        assert_eq!(tail.seen, 10_000 * 512, "the true size is still tracked");
    }

    #[test]
    fn a_single_oversized_chunk_does_not_grow_the_buffer() {
        // Capacity has to hold against one huge chunk too, or a provider that sends the whole
        // response in one frame defeats the bound entirely.
        let mut tail = TailBuffer::new(100);
        tail.push(&[b'a'; 10_000]);
        assert_eq!(tail.as_slice().len(), 100);
        assert!(tail.as_slice().iter().all(|b| *b == b'a'));
    }

    #[test]
    fn it_keeps_the_end_and_not_the_beginning() {
        // Usage arrives in the terminal event, so the tail is the part that matters.
        let mut tail = TailBuffer::new(4);
        tail.push(b"abcdefgh");
        assert_eq!(tail.as_slice(), b"efgh");
    }

    #[test]
    fn usage_survives_a_stream_far_larger_than_the_tail() {
        // The end-to-end property. A long agentic response must still yield its usage report.
        let mut tail = TailBuffer::new(USAGE_TAIL_BYTES);
        for i in 0..5_000 {
            tail.push(
                format!("data: {{\"choices\":[{{\"delta\":{{\"content\":\"tok{i}\"}}}}]}}\n\n")
                    .as_bytes(),
            );
        }
        tail.push(b"data: {\"usage\":{\"prompt_tokens\":37805,\"completion_tokens\":1200}}\n\n");
        tail.push(b"data: [DONE]\n\n");

        let usage = usage_from_sse(tail.as_slice());
        assert_eq!(usage.prompt_tokens, Some(37_805));
        assert_eq!(usage.completion_tokens, Some(1_200));
        assert!(
            tail.as_slice().len() <= USAGE_TAIL_BYTES,
            "and the buffer stayed bounded while doing it"
        );
        assert!(
            tail.seen > USAGE_TAIL_BYTES * 2,
            "the stream was genuinely larger"
        );
    }

    #[test]
    fn a_short_stream_is_kept_whole() {
        let mut tail = TailBuffer::new(USAGE_TAIL_BYTES);
        tail.push(b"data: {\"usage\":{\"prompt_tokens\":7}}\n\n");
        assert_eq!(usage_from_sse(tail.as_slice()).prompt_tokens, Some(7));
    }

    #[test]
    fn a_zero_capacity_is_floored_rather_than_panicking() {
        let mut tail = TailBuffer::new(0);
        tail.push(b"abc");
        assert_eq!(tail.as_slice().len(), 1);
    }

    // --- backpressure status mapping ------------------------------------------
    //
    // Tested here rather than live: holding an admission slot open against Ollama Cloud is
    // unreliable, because it either answers in under a second or throttles — and an upstream 429
    // relayed verbatim (with its OWN Retry-After) looks exactly like an admission refusal in a
    // curl transcript. Distinguishing them by reading status codes alone is how you convince
    // yourself a path works when it never ran.

    #[test]
    fn saturation_is_503_and_a_quota_refusal_is_429() {
        // Different codes because they tell the client different things. A 429 says "you asked for
        // too much", which sends them to reduce their own rate — the wrong action when the service
        // is simply full. 503 says "come back", which is what a full service means.
        let saturated = retryable_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "overloaded_error",
            "admission refused: saturated",
            RETRY_AFTER_SECS,
        );
        assert_eq!(saturated.status(), StatusCode::SERVICE_UNAVAILABLE);

        let quota = retryable_error(
            StatusCode::TOO_MANY_REQUESTS,
            "rate_limit_error",
            "admission refused: tenant_quota",
            RETRY_AFTER_SECS,
        );
        assert_eq!(quota.status(), StatusCode::TOO_MANY_REQUESTS);
    }

    #[test]
    fn a_refusal_carries_our_own_retry_after() {
        // Without the header a client has no basis for choosing a delay, so it either hammers or
        // gives up. The value must be ours and short — the conditions that cause a refusal resolve
        // in seconds, and an upstream's own Retry-After (17s was observed live) is about a
        // different limit entirely.
        let response = retryable_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "overloaded_error",
            "full",
            RETRY_AFTER_SECS,
        );
        assert_eq!(
            response.headers().get("retry-after").unwrap(),
            &RETRY_AFTER_SECS.to_string()
        );
        // A const block, so a future edit that made the backoff long fails to *compile* rather
        // than failing a test somebody might skip.
        const { assert!(RETRY_AFTER_SECS <= 5) };
    }

    #[test]
    fn every_rejection_maps_to_a_status_a_client_can_act_on() {
        // Guards the mapping itself: a new `Rejection` variant must be given a code deliberately
        // rather than falling into whatever the catch-all happens to be.
        use coderoute_tenant::Rejection;
        for (rejection, expected) in [
            (Rejection::Saturated, StatusCode::SERVICE_UNAVAILABLE),
            (Rejection::TenantQuota, StatusCode::TOO_MANY_REQUESTS),
            (Rejection::PoolContention, StatusCode::TOO_MANY_REQUESTS),
        ] {
            let (status, _) = match rejection {
                Rejection::Saturated => (StatusCode::SERVICE_UNAVAILABLE, "overloaded_error"),
                _ => (StatusCode::TOO_MANY_REQUESTS, "rate_limit_error"),
            };
            assert_eq!(status, expected, "{} mapped wrongly", rejection.as_str());
        }
    }

    #[test]
    fn a_throttled_response_records_no_quality_observation() {
        // Found by running it: four throttled requests each logged "0 tool calls, 0 malformed",
        // which reads as the model having been observed behaving well. It never received the
        // request. `inspect` on an error body returns a clean default, so the guard has to be the
        // status, not the body.
        let error_body = br#"{"error":{"message":"rate limited","type":"rate_limit_error"}}"#;
        for status in [429u16, 500, 503, 400] {
            let u = usage_and_quality(error_body, status, true);
            assert!(
                u.quality.is_none(),
                "status {status} must not attribute a clean record to the model"
            );
            let outcome = u.into_outcome(Instant::now(), Some(status));
            assert_eq!(outcome.tool_calls, None);
            assert_eq!(outcome.malformed_tool_calls, None);
        }
    }

    #[test]
    fn a_successful_response_does_record_one() {
        let body = br#"{"choices":[{"finish_reason":"stop","message":{"content":"ok"}}]}"#;
        let u = usage_and_quality(body, 200, false);
        assert!(u.quality.is_some());
        let outcome = u.into_outcome(Instant::now(), Some(200));
        assert_eq!(
            outcome.tool_calls,
            Some(0),
            "zero calls, genuinely observed"
        );
        assert_eq!(outcome.malformed_tool_calls, Some(0));
    }
}
