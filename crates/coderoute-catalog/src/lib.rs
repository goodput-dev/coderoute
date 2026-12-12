//! The merged model catalog — coderoute's model awareness.
//!
//! Merge precedence, later winning:
//!
//! 1. upstream listings (OpenRouter `/models`, Ollama Cloud `/models`)
//! 2. `models.overlay.toml` — curated facts the APIs do not publish
//! 3. measured statistics from our own traces
//!
//! The overlay beats the APIs because it carries facts they omit; measurement beats
//! the overlay because an observation beats a declaration.
//!
//! The invariant the merge must preserve: **declared and measured facts stay in
//! separate fields**. A declared context window is a contract; a measured latency is
//! a sample. Averaging them would produce a number that is neither, and would hide
//! the disagreements that matter most — a model that declares tool support and
//! malforms 8% of tool calls is feasible *and* bad, and the router needs both facts.

pub mod models_dev;
pub mod overlay;
pub mod probe;
pub mod snapshot;
pub mod sources;

use std::collections::BTreeMap;

use coderoute_core::{Declared, ModelCard, ModelId, Result};

pub use overlay::{Overlay, OverlayLayer};
pub use probe::{ProbedModel, ToolProbe, needs_probing, probe_tools};
pub use snapshot::{Snapshot, SnapshotDiff};
pub use sources::RawModel;

/// Read-only view of the catalog.
pub trait Catalog: Send + Sync {
    fn get(&self, id: &ModelId) -> Option<&ModelCard>;
    fn all(&self) -> &[ModelCard];

    /// Resolve a client-supplied model string to a concrete card.
    ///
    /// Harnesses send aliases (`auto`), bare vendor slugs
    /// (`anthropic/claude-opus-4-8`), and fully-qualified ids. All three have to
    /// land somewhere, or a request fails for a reason the user cannot act on.
    fn resolve(&self, requested: &str) -> Option<&ModelCard> {
        if requested == "auto" {
            return None; // caller routes; there is nothing to resolve to
        }
        let exact = ModelId::new(requested);
        if let Some(card) = self.get(&exact) {
            return Some(card);
        }
        // Unqualified: accept a unique suffix match so `glm-5.2` finds
        // `ollama_cloud:glm-5.2`. Ambiguity is refused rather than guessed —
        // silently preferring one upstream would be unexplainable in a trace.
        let mut hits = self
            .all()
            .iter()
            .filter(|c| c.upstream_model == requested || c.id.as_str().ends_with(requested));
        match (hits.next(), hits.next()) {
            (Some(one), None) => Some(one),
            _ => None,
        }
    }
}

/// A merged catalog held in memory.
#[derive(Clone, Debug, Default)]
pub struct MergedCatalog {
    cards: Vec<ModelCard>,
    index: BTreeMap<String, usize>,
}

impl MergedCatalog {
    /// Apply the overlay to raw upstream listings.
    pub fn build(raw: Vec<RawModel>, overlay: &Overlay) -> Self {
        let mut cards: Vec<ModelCard> = raw
            .into_iter()
            .map(|r| {
                let layer = overlay.resolve(&r.id, &r.family);
                let providers = r.providers.clone();
                let mut card = r.into_card();
                apply_overlay(&mut card.declared, &layer);

                // Pin only when there is a genuine choice. One provider is not a
                // decision, and pinning it would be noise in every trace.
                if providers.len() > 1 {
                    card.pinned_provider = providers.first().cloned();
                }
                card
            })
            .collect();

        cards.sort_by(|a, b| a.id.as_str().cmp(b.id.as_str()));
        let index = cards
            .iter()
            .enumerate()
            .map(|(i, c)| (c.id.as_str().to_owned(), i))
            .collect();
        Self { cards, index }
    }

    /// Rebuild from already-merged cards, e.g. a cached snapshot.
    ///
    /// The overlay is deliberately *not* re-applied: a snapshot records what was
    /// true when it was taken, and re-overlaying with a since-edited file would
    /// produce a hybrid that matches neither the snapshot nor a fresh fetch — and
    /// would make `--diff` report edits to the overlay as upstream drift.
    pub fn build_from_cards(cards: Vec<ModelCard>) -> Self {
        let mut cards = cards;
        cards.sort_by(|a, b| a.id.as_str().cmp(b.id.as_str()));
        let index = cards
            .iter()
            .enumerate()
            .map(|(i, c)| (c.id.as_str().to_owned(), i))
            .collect();
        Self { cards, index }
    }

    /// Attach measured statistics without touching declared fields.
    ///
    /// The incoming `Measured` replaces the card's wholesale, which is right for trace-derived
    /// statistics — they are recomputed from the full history every time — and wrong for anything
    /// established another way. Tool support comes from a probe, not from traces, so an incoming
    /// `None` there means "traces cannot know", not "no longer supported", and must not erase it.
    /// The same hazard is documented on `apply_success` for `success_by_class`.
    pub fn apply_measured(
        &mut self,
        stats: impl IntoIterator<Item = (ModelId, coderoute_core::Measured)>,
    ) {
        for (id, mut measured) in stats {
            if let Some(&i) = self.index.get(id.as_str()) {
                measured.supports_tools = measured
                    .supports_tools
                    .or(self.cards[i].measured.supports_tools);
                self.cards[i].measured = measured;
                self.cards[i].health = health_from(&self.cards[i].measured);
            }
        }
    }

    /// Record a tool-support probe result on one card.
    ///
    /// Writes to the measured side only: what the provider declared stays exactly what the provider
    /// declared, and the probe is a separate observation that outranks it for this one capability.
    /// See [`probe`] for why tool support is the exception.
    pub fn set_probed_tools(&mut self, id: &ModelId, supported: bool) {
        if let Some(&i) = self.index.get(id.as_str()) {
            self.cards[i].measured.supports_tools = Some(supported);
        }
    }

    /// Attach learned success rates from reported verifier outcomes.
    ///
    /// Uses the **conservative** end of each posterior, not the mean: over-estimating a model costs
    /// a failed task while under-estimating costs a slightly dearer one, so ranking should be
    /// pessimistic where evidence is thin. A model with a single success reads as uncertain rather
    /// than perfect.
    ///
    /// Applied after `apply_measured`, because it writes into the same `Measured` struct that call
    /// replaces wholesale — the reverse order would silently discard everything learned.
    pub fn apply_success(
        &mut self,
        posteriors: impl IntoIterator<Item = coderoute_store::outcomes::LearnedRate>,
    ) {
        // The learner has already admitted the channels allowed to route. Verifier evidence is applied
        // last as a second line of defence, so it wins for the same class independent of input order.
        let mut ordered: Vec<_> = posteriors.into_iter().collect();
        ordered.sort_by_key(|r| match r.source {
            coderoute_store::outcomes::Source::Implicit => 0,
            coderoute_store::outcomes::Source::Verifier => 1,
        });

        for r in ordered {
            let Some(&i) = self.index.get(r.model.as_str()) else {
                continue;
            };
            let (class, effective, observations) =
                (r.class, r.effective, r.posterior.observations());
            // The shrunk estimate, not the raw conservative rate. A class with three observations must
            // not outrank a rollup with a hundred — measured at -0.127 gain over a fixed model when it
            // could.
            // Carried with the evidence behind it, so an exploration policy can tell a rate drawn from
            // fifty observations from one drawn from three.
            let rate = coderoute_core::model::ClassRate::new(effective as f32, observations);
            let by_class = &mut self.cards[i].measured.success_by_class;
            match by_class.iter_mut().find(|(c, _)| *c == class) {
                Some(existing) => existing.1 = rate,
                None => by_class.push((class, rate)),
            }
        }
    }

    pub fn len(&self) -> usize {
        self.cards.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cards.is_empty()
    }

    /// Models whose pricing no source supplied.
    ///
    /// Surfaced rather than tolerated: an unpriced model cannot be compared on
    /// cost, so a long list here means the router is largely flying blind.
    pub fn unpriced(&self) -> Vec<&ModelCard> {
        self.cards
            .iter()
            .filter(|c| !c.pricing_is_known())
            .collect()
    }

    /// Models that declare no usable context window.
    pub fn unsized_models(&self) -> Vec<&ModelCard> {
        self.cards
            .iter()
            .filter(|c| c.declared.context_window == 0)
            .collect()
    }
}

impl Catalog for MergedCatalog {
    fn get(&self, id: &ModelId) -> Option<&ModelCard> {
        self.index.get(id.as_str()).map(|&i| &self.cards[i])
    }

    fn all(&self) -> &[ModelCard] {
        &self.cards
    }
}

/// The largest minimum cacheable prefix observed across current models.
///
/// Values in the wild are 512, 1024, 2048 and 4096, and the figure is per-model and
/// non-monotonic — a newer or larger model does not reliably have a smaller minimum. Assuming the
/// largest is the only choice that cannot over-claim.
const LARGEST_KNOWN_MIN_PREFIX_TOKENS: u32 = 4096;

/// Overlay curated facts onto declared ones. Absent overlay fields leave the
/// upstream value alone.
fn apply_overlay(d: &mut Declared, layer: &OverlayLayer) {
    if let Some(v) = layer.data_policy {
        d.data_policy = v;
    }
    if let Some(v) = layer.cache {
        // A provider-stated fact beats a curated default.
        //
        // `[defaults.cache]` sets `supported = false` for every model as a fail-safe floor, which
        // is right when the provider says nothing — but OpenRouter publishes per-model
        // `input_cache_read` / `input_cache_write`, so for 60 of 339 models it does say something.
        // Letting the blanket default overwrite that made every one of them report no prompt
        // cache, which left the switch arithmetic with no multipliers and produced "no priced
        // comparison was possible" on every routing decision.
        //
        // So a curated layer may only *widen* cache support, never revoke it. A deliberate
        // correction for a specific model or family still works, because those layers supply a
        // `supported = true` of their own; what cannot happen is a floor erasing real data.
        if v.supported || !d.cache.supported {
            d.cache = v;
        } else {
            // Keep the provider's capability and multipliers, but take a curated
            // `min_prefix_tokens` — the one cache fact no provider publishes, and one that cannot
            // be guessed precisely because it is per-model and non-monotonic
            // (512/1024/2048/4096).
            //
            // Except when the curated value is the *disabled sentinel*. `[defaults.cache]` pairs
            // `supported = false` with `u32::MAX`, which is coherent as "no cache at all" — but
            // applied to a model the provider says DOES cache, it means "no prefix is ever large
            // enough", silently defeating the capability that was just established. `u32::MAX` is
            // not a conservative minimum, it is an off switch.
            //
            // So fall back to the largest minimum any real model uses. That under-claims for a
            // model that would cache at 512, and never over-claims — which is the safe direction,
            // because a claimed cache that does not happen shows up as spend rather than as an
            // error.
            d.cache.min_prefix_tokens = if v.min_prefix_tokens == u32::MAX {
                LARGEST_KNOWN_MIN_PREFIX_TOKENS
            } else {
                v.min_prefix_tokens
            };
            d.cache.max_breakpoints = v.max_breakpoints.max(d.cache.max_breakpoints);
            d.cache.lookback_blocks = v.lookback_blocks.max(d.cache.lookback_blocks);
        }
    }
    if let Some(v) = layer.context_window {
        d.context_window = v;
    }
    if let Some(v) = layer.max_output_tokens {
        d.max_output_tokens = v;
    }
    if let Some(v) = layer.supports_tools {
        d.supports_tools = v;
    }
    if let Some(v) = layer.supports_vision {
        d.supports_vision = v;
    }
    if let Some(v) = layer.supports_structured_output {
        d.supports_structured_output = v;
    }
    if let Some(v) = layer.supports_reasoning {
        d.supports_reasoning = v;
    }
    if let Some(v) = &layer.tokenizer_family {
        d.tokenizer_family = v.clone();
    }
    // Pricing is all-or-nothing: a half-specified overlay price must not partially
    // overwrite a complete upstream one.
    let p = layer.pricing();
    if p.known {
        d.pricing = p;
    }
}

/// Health in `[0, 1]` from recent error and throttle rates.
///
/// Throttling weighs far less than errors: a 429 is a *pool* condition, not
/// evidence that a model is unreliable. Conflating them would route traffic away
/// from a perfectly good model because the shared credential was busy — and under
/// pooled keys that is a routine occurrence, not an exception.
fn health_from(m: &coderoute_core::Measured) -> f32 {
    if m.samples == 0 {
        return 1.0; // unmeasured is not unhealthy
    }
    let errors = m.reliability.error_rate.unwrap_or(0.0);
    let throttles = m.reliability.throttle_rate.unwrap_or(0.0);
    (1.0 - errors - 0.2 * throttles).clamp(0.0, 1.0)
}

/// Fetch from every enabled upstream and merge.
///
/// An upstream that fails is logged and skipped rather than failing the whole
/// catalogue: losing one vendor is a degradation, losing the catalogue is an
/// outage. Errors are returned so a caller can tell the difference instead of
/// seeing a short list and assuming it is complete.
pub async fn refresh(
    client: &reqwest::Client,
    config: &coderoute_core::Config,
    overlay: &Overlay,
) -> (MergedCatalog, Vec<String>) {
    let mut raw = Vec::new();
    let mut errors = Vec::new();

    for (name, up) in &config.upstreams {
        if !up.enabled {
            continue;
        }
        let key = std::env::var(&up.api_key_env).ok();
        if key.is_none() && !up.catalogue_public {
            errors.push(format!("{name}: {} is not set — skipped", up.api_key_env));
            continue;
        }
        if key.is_none() {
            // The catalogue is readable, inference is not. Worth recording rather than passing
            // over silently: these models will appear in the table with real prices and then be
            // rejected at feasibility, and an operator seeing that needs to know why.
            errors.push(format!(
                "{name}: {} is not set — catalogue fetched (public), but routing to it is \
                 unavailable",
                up.api_key_env
            ));
        }

        let result = match name.as_str() {
            "openrouter" => sources::fetch_openrouter(client, &up.base_url, key.as_deref()).await,
            "ollama_cloud" => sources::fetch_ollama(client, &up.base_url, key.as_deref()).await,
            "opencode_go" => {
                sources::fetch_openai_list(
                    client,
                    &up.base_url,
                    key.as_deref(),
                    coderoute_core::Upstream::OpenCodeGo,
                )
                .await
            }
            "hetzner" => {
                sources::fetch_openai_list(
                    client,
                    &up.base_url,
                    key.as_deref(),
                    coderoute_core::Upstream::Hetzner,
                )
                .await
            }
            other => {
                errors.push(format!("{other}: no catalogue source implemented"));
                continue;
            }
        };

        match result {
            Ok(mut models) => {
                // Ollama's `/v1/models` returns bare ids, which leaves every
                // routing-relevant field unknown. A second pass over `/api/show`
                // supplies context windows and capabilities — without which a model
                // cannot be checked for feasibility at all.
                if name == "ollama_cloud" && !models.is_empty() {
                    let enriched =
                        sources::enrich_ollama(client, &up.base_url, key.as_deref(), &mut models)
                            .await;
                    if enriched < models.len() {
                        errors.push(format!(
                            "{name}: {}/{} models could not be enriched via /api/show \
                             (they keep unknown context windows and capabilities)",
                            models.len() - enriched,
                            models.len()
                        ));
                    }
                    tracing::info!(
                        upstream = %name, enriched, total = models.len(),
                        "catalogue enriched"
                    );
                }

                // OpenCode's listing is barer still — an id and nothing else. Without a second
                // source every model carries a zero context window, and a zero window is read as
                // "never learned" rather than "no capacity", so an oversized request routes to the
                // model anyway and fails at the upstream. models.dev is the catalogue OpenCode
                // publishes for its own clients, and it needs no credential.
                if name == "opencode_go" && !models.is_empty() {
                    match models_dev::fetch(client, models_dev::OPENCODE_GO_PROVIDER).await {
                        Ok(catalogue) => {
                            let enriched = catalogue.enrich(&mut models);
                            if enriched < models.len() {
                                errors.push(format!(
                                    "{name}: {}/{} models are not in models.dev (they keep \
                                     unknown context windows and capabilities)",
                                    models.len() - enriched,
                                    models.len()
                                ));
                            }
                            tracing::info!(
                                upstream = %name, enriched, total = models.len(),
                                "catalogue enriched"
                            );
                        }
                        // Not fatal: the models are still routable, just with unknown limits. Said
                        // out loud rather than swallowed, because the consequence — oversized
                        // requests reaching a model that cannot hold them — shows up far away.
                        Err(e) => errors.push(format!(
                            "{name}: models.dev enrichment failed ({e}); context windows and \
                             capabilities stay unknown"
                        )),
                    }
                }
                tracing::info!(upstream = %name, count = models.len(), "catalogue fetched");
                raw.extend(models);
            }
            Err(e) => errors.push(format!("{name}: {e}")),
        }
    }

    (MergedCatalog::build(raw, overlay), errors)
}

/// Load the overlay from the configured path.
pub fn load_overlay(config: &coderoute_core::Config) -> Result<Overlay> {
    Overlay::load(&config.catalog.overlay_path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use coderoute_core::{Measured, Reliability, Upstream};

    fn raw(id: &str, family: &str, ctx: u32) -> RawModel {
        let mut declared = sources::parse_ollama(r#"{"data":[{"id":"x"}]}"#).unwrap()[0]
            .declared
            .clone();
        declared.context_window = ctx;
        RawModel {
            id: ModelId::new(id),
            upstream: Upstream::OllamaCloud,
            upstream_model: id.split(':').next_back().unwrap().to_owned(),
            family: family.to_owned(),
            declared,
            providers: Vec::new(),
        }
    }

    fn overlay() -> Overlay {
        Overlay::from_toml(
            r#"
            [defaults]
            data_policy = "unknown"

            [family.anthropic]
            data_policy = "deny"
            input_per_mtok = 5.0
            output_per_mtok = 25.0

            [family.anthropic.cache]
            supported = true
            min_prefix_tokens = 1024
            write_multiplier = 1.25
            read_multiplier = 0.1
            max_breakpoints = 4
            lookback_blocks = 20
            "#,
        )
        .unwrap()
    }

    #[test]
    fn overlay_supplies_what_the_upstream_omitted() {
        let cat = MergedCatalog::build(
            vec![raw(
                "openrouter:anthropic/claude-opus-4-8",
                "anthropic",
                1_000_000,
            )],
            &overlay(),
        );
        let c = &cat.all()[0];

        assert_eq!(c.declared.data_policy, coderoute_core::DataPolicy::Deny);
        assert!(c.declared.cache.supported);
        assert!(c.pricing_is_known());
        assert_eq!(
            c.declared.context_window, 1_000_000,
            "the upstream value must survive when the overlay is silent"
        );
    }

    #[test]
    fn models_with_no_overlay_entry_stay_unpriced_and_flagged() {
        let cat = MergedCatalog::build(vec![raw("ollama_cloud:glm-5.2", "ollama", 0)], &overlay());
        assert_eq!(cat.unpriced().len(), 1);
        assert_eq!(cat.unsized_models().len(), 1);
        assert!(
            !cat.all()[0].pricing_is_known(),
            "Ollama models must not appear free just because no rate was published"
        );
    }

    #[test]
    fn measured_stats_never_overwrite_declared_ones() {
        let mut cat = MergedCatalog::build(
            vec![raw(
                "openrouter:anthropic/claude-opus-4-8",
                "anthropic",
                1_000_000,
            )],
            &overlay(),
        );
        let declared_before = cat.all()[0].declared.context_window;
        let tools_before = cat.all()[0].declared.supports_tools;

        cat.apply_measured([(
            ModelId::new("openrouter:anthropic/claude-opus-4-8"),
            Measured {
                samples: 100,
                latency_p50_ms: Some(1_200),
                reliability: Reliability {
                    tool_call_malform_rate: Some(0.08),
                    ..Default::default()
                },
                ..Default::default()
            },
        )]);

        let c = &cat.all()[0];
        assert_eq!(c.declared.context_window, declared_before);
        assert_eq!(
            c.declared.supports_tools, tools_before,
            "an 8% malform rate must not silently strip the declared capability — \
             it should make the model expensive, not invisible"
        );
        assert_eq!(c.measured.latency_p50_ms, Some(1_200));
    }

    #[test]
    fn throttling_costs_far_less_health_than_errors() {
        // A 429 is a pool condition. Treating it like an error would route traffic
        // away from a working model because the shared credential was busy.
        let throttled = health_from(&Measured {
            samples: 50,
            reliability: Reliability {
                throttle_rate: Some(0.5),
                ..Default::default()
            },
            ..Default::default()
        });
        let erroring = health_from(&Measured {
            samples: 50,
            reliability: Reliability {
                error_rate: Some(0.5),
                ..Default::default()
            },
            ..Default::default()
        });
        assert!(throttled > erroring, "{throttled} should exceed {erroring}");
        assert!(throttled > 0.85);
    }

    #[test]
    fn unmeasured_models_are_not_treated_as_unhealthy() {
        assert_eq!(health_from(&Measured::default()), 1.0);
    }

    #[test]
    fn resolve_accepts_aliases_and_refuses_ambiguity() {
        let cat = MergedCatalog::build(
            vec![
                raw("ollama_cloud:glm-5.2", "ollama", 0),
                raw("openrouter:zhipu/glm-5.2", "zhipu", 0),
            ],
            &overlay(),
        );

        assert!(cat.resolve("ollama_cloud:glm-5.2").is_some(), "exact id");
        assert!(cat.resolve("auto").is_none(), "auto means 'you choose'");
        assert!(
            cat.resolve("glm-5.2").is_none(),
            "two upstreams serve this name; silently picking one would be \
             unexplainable in a trace"
        );
        assert!(cat.resolve("nonexistent").is_none());
    }

    #[test]
    fn a_unique_short_name_resolves() {
        let cat = MergedCatalog::build(vec![raw("ollama_cloud:kimi-k3", "ollama", 0)], &overlay());
        assert_eq!(
            cat.resolve("kimi-k3").unwrap().id.as_str(),
            "ollama_cloud:kimi-k3"
        );
    }

    #[test]
    fn a_single_provider_is_not_pinned() {
        let mut r = raw("openrouter:anthropic/claude-opus-4-8", "anthropic", 1000);
        r.providers = vec!["anthropic".into()];
        let cat = MergedCatalog::build(vec![r], &overlay());
        assert!(
            cat.all()[0].pinned_provider.is_none(),
            "one provider is not a choice; pinning it is noise"
        );

        let mut r2 = raw("openrouter:meta/llama", "meta", 1000);
        r2.providers = vec!["together".into(), "fireworks".into()];
        let cat2 = MergedCatalog::build(vec![r2], &overlay());
        assert!(
            cat2.all()[0].pinned_provider.is_some(),
            "several providers means several independent caches — pin one"
        );
    }

    #[test]
    fn cards_are_sorted_so_output_is_diffable() {
        let cat = MergedCatalog::build(
            vec![
                raw("z:last", "ollama", 0),
                raw("a:first", "ollama", 0),
                raw("m:middle", "ollama", 0),
            ],
            &overlay(),
        );
        let ids: Vec<_> = cat.all().iter().map(|c| c.id.as_str()).collect();
        assert_eq!(ids, vec!["a:first", "m:middle", "z:last"]);
    }
}
