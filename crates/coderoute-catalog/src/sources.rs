//! Upstream catalogue sources.
//!
//! Each source converts a vendor's own listing into partial [`Declared`] facts.
//! Deliberately partial: what a vendor does not publish is left absent for the
//! overlay to supply, never invented. Ollama Cloud in particular publishes no
//! per-token pricing, so its models arrive with [`Pricing::unknown`] — and a model
//! with unknown pricing is not cost-comparable, which is a fact the router has to
//! see rather than a zero it would silently treat as free.

use std::collections::BTreeMap;

use coderoute_core::{
    CacheParams, DataPolicy, Declared, Error, Measured, ModelCard, ModelId, Pricing, Result,
    Upstream,
};
use serde::Deserialize;

/// A raw model listing from one upstream, before overlay and measurement merge.
#[derive(Clone, Debug)]
pub struct RawModel {
    pub id: ModelId,
    pub upstream: Upstream,
    pub upstream_model: String,
    pub family: String,
    pub declared: Declared,
    /// Serving providers this upstream can route the model to.
    ///
    /// More than one means more than one independent prompt cache, so the router
    /// must pin — unpinned traffic thrashes. See docs/cache-economics.md.
    pub providers: Vec<String>,
}

impl RawModel {
    pub fn into_card(self) -> ModelCard {
        ModelCard {
            id: self.id,
            upstream: self.upstream,
            upstream_model: self.upstream_model,
            // Pinning is decided during merge, once provider variance is known.
            pinned_provider: None,
            family: self.family,
            declared: self.declared,
            measured: Measured::default(),
            health: 1.0,
        }
    }
}

/// Declared facts with nothing filled in.
///
/// The starting point for every source, so an unpublished field stays absent
/// rather than acquiring a plausible-looking default.
pub(crate) fn empty_declared() -> Declared {
    Declared {
        context_window: 0,
        max_output_tokens: 0,
        supports_tools: false,
        supports_vision: false,
        supports_structured_output: false,
        supports_reasoning: false,
        pricing: Pricing::unknown(),
        cache: CacheParams::default(),
        data_policy: DataPolicy::Unknown,
        moderated: false,
        tokenizer_family: String::new(),
    }
}

// --------------------------------------------------------------------------- //
// Ollama Cloud
// --------------------------------------------------------------------------- //

#[derive(Debug, Deserialize)]
struct OllamaModelList {
    #[serde(default)]
    data: Vec<OllamaModel>,
}

#[derive(Debug, Deserialize)]
struct OllamaModel {
    id: String,
    #[serde(default)]
    owned_by: String,
}

/// Fetch Ollama Cloud's OpenAI-compatible model list.
///
/// `GET {base_url}/models` returns ids and little else — no context window, no
/// capabilities, no pricing. Everything beyond the id therefore comes from the
/// overlay, which is why the overlay's `[family.ollama]` block matters so much for
/// this upstream.
pub async fn fetch_ollama(
    client: &reqwest::Client,
    base_url: &str,
    api_key: Option<&str>,
) -> Result<Vec<RawModel>> {
    fetch_openai_list(client, base_url, api_key, Upstream::OllamaCloud).await
}

/// Fetch any OpenAI-compatible `GET {base_url}/models`.
///
/// Ollama Cloud, OpenCode Go, and Hetzner serve byte-identical shapes here —
/// `{"data": [{"id", "owned_by"}]}` — and return ids and little else. Sharing the fetcher rather
/// than copying it means a fix to the error handling or id scheme lands on every compatible upstream.
pub async fn fetch_openai_list(
    client: &reqwest::Client,
    base_url: &str,
    api_key: Option<&str>,
    upstream: Upstream,
) -> Result<Vec<RawModel>> {
    let url = format!("{}/models", base_url.trim_end_matches('/'));
    let mut req = client.get(&url);
    if let Some(key) = api_key {
        req = req.bearer_auth(key);
    }

    let resp = req.send().await.map_err(|e| Error::Upstream {
        upstream: upstream.as_str().into(),
        status: 0,
        body: e.to_string(),
    })?;

    let status = resp.status();
    let body = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        return Err(Error::Upstream {
            upstream: upstream.as_str().into(),
            status: status.as_u16(),
            body: body.chars().take(400).collect(),
        });
    }

    parse_openai_list(&body, upstream)
}

pub fn parse_ollama(body: &str) -> Result<Vec<RawModel>> {
    parse_openai_list(body, Upstream::OllamaCloud)
}

pub fn parse_openai_list(body: &str, upstream: Upstream) -> Result<Vec<RawModel>> {
    let list: OllamaModelList = serde_json::from_str(body)?;
    Ok(list
        .data
        .into_iter()
        .map(|m| {
            let declared = empty_declared();
            RawModel {
                // Namespaced by upstream, because the same model id genuinely appears on more than
                // one: `deepseek-v4-flash`, `glm-5.2` and `kimi-k3` are all on both Ollama Cloud and
                // OpenCode Go. Unqualified they would collide in the catalogue and one upstream's
                // measurements would be attributed to the other's model.
                id: ModelId::new(format!("{}:{}", upstream.as_str(), m.id)),
                upstream,
                upstream_model: m.id.clone(),
                family: if m.owned_by.is_empty() {
                    upstream.as_str().to_owned()
                } else {
                    m.owned_by
                },
                declared,
                providers: Vec::new(),
            }
        })
        .collect())
}

/// `POST /api/show` — per-model detail.
///
/// `/v1/models` returns ids and nothing else, which leaves every routing-relevant
/// field unknown. This endpoint supplies the context window and the capability
/// list, without which a model cannot be checked for feasibility at all.
#[derive(Debug, Deserialize)]
struct OllamaShow {
    #[serde(default)]
    capabilities: Vec<String>,
    #[serde(default)]
    details: Option<OllamaDetails>,
    /// Architecture-prefixed metadata, e.g. `glm5.2.context_length`.
    #[serde(default)]
    model_info: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct OllamaDetails {
    #[serde(default)]
    family: String,
}

/// Apply `/api/show` detail to a model's declared facts.
///
/// Returns false when the payload carried nothing usable, so a caller can report
/// how many models are still unenriched rather than assuming success.
pub fn apply_ollama_show(model: &mut RawModel, body: &str) -> bool {
    let Ok(show) = serde_json::from_str::<OllamaShow>(body) else {
        return false;
    };
    let mut learned = false;

    // The context-length key is architecture-prefixed and the architecture is not
    // known ahead of time, so match on the suffix rather than guessing the prefix.
    if let Some(ctx) = show
        .model_info
        .iter()
        .find(|(k, _)| k.ends_with(".context_length"))
        .and_then(|(_, v)| v.as_u64())
    {
        if ctx > 0 {
            model.declared.context_window = ctx.min(u64::from(u32::MAX)) as u32;
            learned = true;
        }
    }

    if !show.capabilities.is_empty() {
        let has = |c: &str| show.capabilities.iter().any(|x| x == c);
        model.declared.supports_tools = has("tools");
        model.declared.supports_vision = has("vision");
        // Ollama reports reasoning capability as "thinking".
        model.declared.supports_reasoning = has("thinking");
        learned = true;
    }

    if let Some(d) = show.details {
        if !d.family.is_empty() {
            model.family = d.family;
            learned = true;
        }
    }

    learned
}

/// Enrich Ollama models in place via `/api/show`.
///
/// Sequential with a small delay rather than concurrent: Ollama Cloud rejects
/// bursts with "too many concurrent requests", and a catalogue refresh that trips
/// that limit produces a *partially* enriched catalogue — worse than a slow one,
/// because the gaps are then silent. Per-model failures are counted, not fatal.
pub async fn enrich_ollama(
    client: &reqwest::Client,
    base_url: &str,
    api_key: Option<&str>,
    models: &mut [RawModel],
) -> usize {
    // `/api/show` lives on the native surface, not under the OpenAI-compatible
    // `/v1` prefix.
    let origin = base_url
        .trim_end_matches('/')
        .trim_end_matches("/v1")
        .trim_end_matches('/');
    let url = format!("{origin}/api/show");
    let mut enriched = 0;

    for model in models.iter_mut() {
        let mut req = client
            .post(&url)
            .json(&serde_json::json!({ "model": model.upstream_model }));
        if let Some(key) = api_key {
            req = req.bearer_auth(key);
        }

        match req.send().await {
            Ok(resp) if resp.status().is_success() => {
                let body = resp.text().await.unwrap_or_default();
                if apply_ollama_show(model, &body) {
                    enriched += 1;
                }
            }
            Ok(resp) => tracing::debug!(
                model = %model.upstream_model,
                status = resp.status().as_u16(),
                "api/show declined"
            ),
            Err(e) => tracing::debug!(model = %model.upstream_model, error = %e, "api/show failed"),
        }

        tokio::time::sleep(std::time::Duration::from_millis(120)).await;
    }

    enriched
}

// --------------------------------------------------------------------------- //
// OpenRouter
// --------------------------------------------------------------------------- //

#[derive(Debug, Deserialize)]
struct OpenRouterList {
    #[serde(default)]
    data: Vec<OpenRouterModel>,
}

#[derive(Debug, Deserialize)]
struct OpenRouterModel {
    id: String,
    #[serde(default)]
    context_length: Option<u32>,
    #[serde(default)]
    architecture: Option<OrArchitecture>,
    #[serde(default)]
    pricing: Option<OrPricing>,
    #[serde(default)]
    top_provider: Option<OrTopProvider>,
    #[serde(default)]
    supported_parameters: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct OrArchitecture {
    #[serde(default)]
    input_modalities: Vec<String>,
    #[serde(default)]
    tokenizer: Option<String>,
}

/// OpenRouter quotes prices as **USD per token, as strings**.
///
/// Both parts matter: a numeric deserialiser fails outright, and forgetting the
/// per-token-vs-per-million conversion misprices by 10^6 — which would look like a
/// spectacular saving rather than an error.
#[derive(Debug, Deserialize)]
struct OrPricing {
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    completion: Option<String>,
    #[serde(default)]
    input_cache_read: Option<String>,
    #[serde(default)]
    input_cache_write: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OrTopProvider {
    #[serde(default)]
    context_length: Option<u32>,
    #[serde(default)]
    max_completion_tokens: Option<u32>,
    #[serde(default)]
    is_moderated: Option<bool>,
}

/// Derive cache parameters from published prices.
///
/// A provider that quotes a cache-read rate is stating that the model supports prompt caching —
/// there is nothing else such a price could mean. So the capability and its multipliers come from
/// the same data as the rest of the pricing, rather than from a hand-maintained overlay.
///
/// The comment this replaced claimed cache parameters "are never published here". That was simply
/// wrong: OpenRouter returns `input_cache_read` and `input_cache_write` per model, the parser was
/// already reading them into `Pricing`, and then discarded what they implied. The consequence was
/// that **279 of 339 models reported no prompt cache**, so the switch arithmetic the whole router is
/// built around had no cache multipliers to work with and returned "no priced comparison was
/// possible" on every decision.
///
/// `min_prefix_tokens` genuinely is not published. It stays at the pessimistic default
/// (`u32::MAX`, i.e. nothing is ever large enough to cache) until the overlay supplies a real
/// figure — because it is per-model and non-monotonic, so a guess would be wrong in both
/// directions.
fn cache_params_from(pricing: &Pricing) -> CacheParams {
    let mut params = CacheParams::default();
    if !pricing.known || pricing.input_per_mtok <= 0.0 {
        return params;
    }
    let Some(read) = pricing.cache_read_per_mtok else {
        return params;
    };

    params.supported = true;
    params.read_multiplier = read / pricing.input_per_mtok;
    // An absent write price means writes are billed at the normal input rate — which is what a
    // multiplier of 1.0 says. Defaulting to the 1.25x seen elsewhere would credit a model with a
    // discount its provider never offered.
    params.write_multiplier = pricing
        .cache_write_per_mtok
        .map_or(1.0, |w| w / pricing.input_per_mtok);
    params
}

fn per_mtok(s: Option<&String>) -> Option<f64> {
    // "-1" appears for variable/unpriced routes; treat it as unpriced rather than
    // as a negative cost that would make a model infinitely attractive.
    let v: f64 = s?.parse().ok()?;
    if v < 0.0 { None } else { Some(v * 1_000_000.0) }
}

pub async fn fetch_openrouter(
    client: &reqwest::Client,
    base_url: &str,
    api_key: Option<&str>,
) -> Result<Vec<RawModel>> {
    let url = format!("{}/models", base_url.trim_end_matches('/'));
    let mut req = client.get(&url);
    if let Some(key) = api_key {
        req = req.bearer_auth(key);
    }

    let resp = req.send().await.map_err(|e| Error::Upstream {
        upstream: "openrouter".into(),
        status: 0,
        body: e.to_string(),
    })?;

    let status = resp.status();
    let body = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        return Err(Error::Upstream {
            upstream: "openrouter".into(),
            status: status.as_u16(),
            body: body.chars().take(400).collect(),
        });
    }

    parse_openrouter(&body)
}

pub fn parse_openrouter(body: &str) -> Result<Vec<RawModel>> {
    let list: OpenRouterList = serde_json::from_str(body)?;
    Ok(list
        .data
        .into_iter()
        .map(|m| {
            let params = &m.supported_parameters;
            let arch = m.architecture.unwrap_or(OrArchitecture {
                input_modalities: Vec::new(),
                tokenizer: None,
            });
            let top = m.top_provider.unwrap_or(OrTopProvider {
                context_length: None,
                max_completion_tokens: None,
                is_moderated: None,
            });

            let pricing = match m.pricing {
                Some(p) => {
                    let inp = per_mtok(p.prompt.as_ref());
                    let out = per_mtok(p.completion.as_ref());
                    match (inp, out) {
                        (Some(i), Some(o)) => Pricing {
                            known: true,
                            free_tier: i <= 0.0 && o <= 0.0,
                            input_per_mtok: i,
                            output_per_mtok: o,
                            cache_read_per_mtok: per_mtok(p.input_cache_read.as_ref()),
                            cache_write_per_mtok: per_mtok(p.input_cache_write.as_ref()),
                        },
                        _ => Pricing::unknown(),
                    }
                }
                None => Pricing::unknown(),
            };

            // `family` is the vendor prefix of the slug (`anthropic/claude-...`),
            // which is what the overlay's family layer keys on.
            let family =
                m.id.split_once('/')
                    .map(|(v, _)| v.to_owned())
                    .unwrap_or_else(|| "openrouter".to_owned());

            let declared = Declared {
                context_window: top.context_length.or(m.context_length).unwrap_or(0),
                max_output_tokens: top.max_completion_tokens.unwrap_or(0),
                supports_tools: params.iter().any(|p| p == "tools" || p == "tool_choice"),
                supports_vision: arch.input_modalities.iter().any(|m| m == "image"),
                supports_structured_output: params
                    .iter()
                    .any(|p| p == "structured_outputs" || p == "response_format"),
                supports_reasoning: params.iter().any(|p| p == "reasoning"),
                cache: cache_params_from(&pricing),
                pricing,
                data_policy: DataPolicy::Unknown,
                moderated: top.is_moderated.unwrap_or(false),
                tokenizer_family: arch.tokenizer.unwrap_or_default(),
            };

            RawModel {
                id: ModelId::new(format!("openrouter:{}", m.id)),
                upstream: Upstream::OpenRouter,
                upstream_model: m.id,
                family,
                declared,
                providers: Vec::new(),
            }
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Real `POST https://ollama.com/api/show` body for `glm-5.2`, captured
    /// 2026-08-03. Retained verbatim because the context-length key is
    /// architecture-prefixed, which is the whole reason the parser matches on a
    /// suffix rather than a known key name.
    const SHOW_GLM: &str = r#"{"capabilities":["thinking","completion","tools"],
        "details":{"parent_model":"glm-5.2","format":"","family":"glm5.2",
                   "families":null,"parameter_size":"756162687872","quantization_level":""},
        "model_info":{"general.architecture":"glm5.2",
                      "general.parameter_count":756162687872,
                      "glm5.2.context_length":1000000,
                      "glm5.2.embedding_length":0},
        "modified_at":"2026-06-16T08:00:00-07:00"}"#;

    fn ollama_model(id: &str) -> RawModel {
        parse_ollama(&format!(
            r#"{{"data":[{{"id":"{id}","owned_by":"ollama"}}]}}"#
        ))
        .unwrap()
        .remove(0)
    }

    #[test]
    fn api_show_supplies_the_context_window_and_capabilities() {
        let mut m = ollama_model("glm-5.2");
        assert_eq!(m.declared.context_window, 0, "unknown before enrichment");

        assert!(apply_ollama_show(&mut m, SHOW_GLM));
        assert_eq!(m.declared.context_window, 1_000_000);
        assert!(m.declared.supports_tools);
        assert!(
            m.declared.supports_reasoning,
            "Ollama reports reasoning as the `thinking` capability"
        );
        assert!(!m.declared.supports_vision);
        assert_eq!(m.family, "glm5.2");
    }

    #[test]
    fn the_architecture_prefix_is_not_hardcoded() {
        // A different architecture means a different key name. Hardcoding one
        // vendor's prefix would silently leave every other model unsized.
        let mut m = ollama_model("mystery");
        let body = r#"{"capabilities":["completion"],
                       "model_info":{"some_other_arch.context_length":262144}}"#;
        assert!(apply_ollama_show(&mut m, body));
        assert_eq!(m.declared.context_window, 262_144);
    }

    #[test]
    fn enrichment_reports_failure_rather_than_faking_success() {
        let mut m = ollama_model("x");
        assert!(!apply_ollama_show(&mut m, "not json"));
        assert!(!apply_ollama_show(&mut m, "{}"));
        assert_eq!(
            m.declared.context_window, 0,
            "a useless payload must leave the field unknown, not set it to a guess"
        );
    }

    #[test]
    fn a_zero_context_length_is_ignored() {
        let mut m = ollama_model("x");
        let body = r#"{"model_info":{"a.context_length":0}}"#;
        assert!(!apply_ollama_show(&mut m, body));
        assert_eq!(m.declared.context_window, 0);
    }

    #[test]
    fn an_oversized_context_length_saturates_rather_than_wrapping() {
        // A u64 that does not fit u32 must not wrap to a small window — that would
        // make a huge-context model look tiny and get it rejected as infeasible.
        let mut m = ollama_model("x");
        let body = r#"{"model_info":{"a.context_length":99999999999}}"#;
        assert!(apply_ollama_show(&mut m, body));
        assert_eq!(m.declared.context_window, u32::MAX);
    }

    #[test]
    fn ollama_listing_yields_ids_and_nothing_invented() {
        // Shape taken from a real ollama.com/v1/models response.
        let body = r#"{"object":"list","data":[
            {"id":"glm-5.2","object":"model","created":1781622000,"owned_by":"ollama"},
            {"id":"gpt-oss:120b","object":"model","created":1754352000,"owned_by":"ollama"}
        ]}"#;
        let models = parse_ollama(body).unwrap();
        assert_eq!(models.len(), 2);
        assert_eq!(models[0].id.as_str(), "ollama_cloud:glm-5.2");
        assert_eq!(models[0].upstream_model, "glm-5.2");
        assert!(
            !models[0].declared.pricing.known,
            "Ollama publishes no rates; claiming otherwise would make every model \
             it serves look free"
        );
        assert_eq!(
            models[0].declared.context_window, 0,
            "an unpublished context window stays absent for the overlay to supply"
        );
    }

    #[test]
    fn hetzner_listing_preserves_exact_ids_and_its_evidence_namespace() {
        // Exact authenticated response shape and ids observed 2026-08-12. In particular, Qwen's `/`
        // is part of the upstream id: treating it as a namespace separator would send the wrong model.
        let body = r#"{"object":"list","data":[
            {"id":"GLM-5.2-NVFP4","object":"model","owned_by":"hetzner"},
            {"id":"DeepSeek-V4-Flash-0731","object":"model","owned_by":"hetzner"},
            {"id":"Qwen/Qwen3.6-35B-A3B-FP8","object":"model","owned_by":"hetzner"},
            {"id":"Kimi-K2.7-Code","object":"model","owned_by":"hetzner"}
        ]}"#;

        let models = parse_openai_list(body, Upstream::Hetzner).unwrap();
        assert_eq!(models.len(), 4);
        assert_eq!(models[2].id.as_str(), "hetzner:Qwen/Qwen3.6-35B-A3B-FP8");
        assert_eq!(models[2].upstream_model, "Qwen/Qwen3.6-35B-A3B-FP8");
        assert_eq!(models[2].family, "hetzner");
        assert!(models.iter().all(|m| m.upstream == Upstream::Hetzner));
        assert!(
            models.iter().all(|m| !m.declared.pricing.known),
            "experimental free access is not a durable per-token price"
        );
    }

    #[test]
    fn openrouter_prices_convert_from_per_token_to_per_mtok() {
        // The single easiest 10^6 error in the system.
        let body = r#"{"data":[{
            "id":"anthropic/claude-opus-4-8",
            "context_length":1000000,
            "architecture":{"input_modalities":["text","image"],"tokenizer":"Claude"},
            "pricing":{"prompt":"0.000005","completion":"0.000025",
                       "input_cache_read":"0.0000005","input_cache_write":"0.00000625"},
            "top_provider":{"context_length":1000000,"max_completion_tokens":128000,
                            "is_moderated":false},
            "supported_parameters":["tools","reasoning","structured_outputs"]
        }]}"#;
        let m = &parse_openrouter(body).unwrap()[0];

        assert!(m.declared.pricing.known);
        assert!((m.declared.pricing.input_per_mtok - 5.0).abs() < 1e-9);
        assert!((m.declared.pricing.output_per_mtok - 25.0).abs() < 1e-9);
        assert!((m.declared.pricing.cache_read_per_mtok.unwrap() - 0.5).abs() < 1e-9);
        assert!((m.declared.pricing.cache_write_per_mtok.unwrap() - 6.25).abs() < 1e-9);
    }

    #[test]
    fn openrouter_capabilities_come_from_supported_parameters() {
        let body = r#"{"data":[{
            "id":"vendor/model",
            "context_length":200000,
            "architecture":{"input_modalities":["text"],"tokenizer":"GPT"},
            "pricing":{"prompt":"0.000001","completion":"0.000002"},
            "top_provider":{"max_completion_tokens":16000},
            "supported_parameters":["tools"]
        }]}"#;
        let m = &parse_openrouter(body).unwrap()[0];

        assert!(m.declared.supports_tools);
        assert!(!m.declared.supports_vision, "text-only modality list");
        assert!(!m.declared.supports_structured_output);
        assert!(!m.declared.supports_reasoning);
        assert_eq!(m.declared.max_output_tokens, 16_000);
        assert_eq!(m.family, "vendor", "family keys the overlay's family layer");
    }

    #[test]
    fn negative_and_missing_prices_are_unknown_not_free() {
        // OpenRouter uses "-1" for variable routes. Read literally it is a negative
        // cost, which would make the model infinitely attractive to a minimiser.
        let body = r#"{"data":[
            {"id":"a/b","pricing":{"prompt":"-1","completion":"-1"},
             "supported_parameters":[]},
            {"id":"c/d","supported_parameters":[]}
        ]}"#;
        let models = parse_openrouter(body).unwrap();
        assert!(!models[0].declared.pricing.known);
        assert!(!models[1].declared.pricing.known);
        for m in &models {
            assert!(m.declared.pricing.input_per_mtok >= 0.0);
        }
    }

    #[test]
    fn a_price_with_only_one_side_is_unknown() {
        let body = r#"{"data":[{"id":"a/b","pricing":{"prompt":"0.000001"},
                                "supported_parameters":[]}]}"#;
        assert!(!parse_openrouter(body).unwrap()[0].declared.pricing.known);
    }

    #[test]
    fn unexpected_extra_fields_do_not_break_parsing() {
        // Upstreams add fields without notice; a strict parser would turn a
        // harmless addition into a total catalogue outage.
        let body = r#"{"object":"list","data":[{"id":"x","brand_new_field":123,
                                                "owned_by":"ollama"}],"extra":true}"#;
        assert_eq!(parse_ollama(body).unwrap().len(), 1);
    }

    #[test]
    fn an_empty_listing_is_not_an_error() {
        assert!(parse_ollama(r#"{"data":[]}"#).unwrap().is_empty());
        assert!(parse_openrouter(r#"{"data":[]}"#).unwrap().is_empty());
    }
    #[test]
    fn a_published_cache_price_establishes_cache_support() {
        // The bug this fixes: the parser read `input_cache_read` into `Pricing` and then discarded
        // what it implied, so 279 of 339 models reported no prompt cache. The switch arithmetic had
        // no multipliers to work with and returned "no priced comparison was possible" on every
        // routing decision — the router's central calculation, disabled by a dropped inference.
        let body = r#"{"data":[{"id":"anthropic/claude-opus-5","context_length":1000000,
            "pricing":{"prompt":"0.000005","completion":"0.000025",
                       "input_cache_read":"0.0000005","input_cache_write":"0.00000625"}}]}"#;
        let m = &parse_openrouter(body).unwrap()[0];
        let c = m.declared.cache;
        assert!(
            c.supported,
            "a quoted cache-read rate can only mean caching is supported"
        );
        assert!((c.read_multiplier - 0.1).abs() < 1e-9, "0.50/5.00");
        assert!((c.write_multiplier - 1.25).abs() < 1e-9, "6.25/5.00");
    }

    #[test]
    fn a_missing_cache_write_price_is_not_a_discount() {
        // Absent means "billed at the normal input rate", which is a multiplier of 1.0. Defaulting
        // to the 1.25x seen elsewhere would credit a model with a discount its provider never
        // offered — and hysteresis would then recommend switches that do not repay.
        let body = r#"{"data":[{"id":"v/m","context_length":100000,
            "pricing":{"prompt":"0.000002","completion":"0.000004",
                       "input_cache_read":"0.00000025"}}]}"#;
        let c = parse_openrouter(body).unwrap()[0].declared.cache;
        assert!(c.supported);
        assert!((c.read_multiplier - 0.125).abs() < 1e-9);
        assert!((c.write_multiplier - 1.0).abs() < 1e-9);
    }

    #[test]
    fn no_cache_price_means_no_claimed_cache() {
        let body = r#"{"data":[{"id":"v/m","context_length":100000,
            "pricing":{"prompt":"0.000002","completion":"0.000004"}}]}"#;
        assert!(!parse_openrouter(body).unwrap()[0].declared.cache.supported);
    }

    #[test]
    fn a_zero_rate_is_a_free_tier_not_a_bargain() {
        // Seventeen of 338 OpenRouter models quote $0. Ranked on price they win every request, and
        // a router that selects a free tier for everything gets throttled into uselessness — having
        // optimised exactly the number it was given.
        let body = r#"{"data":[{"id":"cohere/north-mini-code:free","context_length":256000,
            "pricing":{"prompt":"0","completion":"0"}}]}"#;
        let p = parse_openrouter(body).unwrap()[0].declared.pricing;
        assert!(p.known, "the price is known — it is zero");
        assert!(p.free_tier);
        assert!(
            !p.comparable_on_cost(),
            "a free tier must not be rankable against metered models on price"
        );
    }

    #[test]
    fn a_real_cheap_price_stays_comparable() {
        let body = r#"{"data":[{"id":"v/cheap","context_length":100000,
            "pricing":{"prompt":"0.000000025","completion":"0.00000005"}}]}"#;
        let p = parse_openrouter(body).unwrap()[0].declared.pricing;
        assert!(!p.free_tier);
        assert!(p.comparable_on_cost(), "cheap is not free");
    }
}
