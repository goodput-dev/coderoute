//! The models.dev catalogue, used to enrich upstreams whose own listing is bare.
//!
//! OpenCode's `/v1/models` returns ids and nothing else — no context window, no output limit, no
//! capabilities. That leaves every routing-relevant field unknown, and unknown is not harmless: a
//! zero context window is deliberately read as "never learned" rather than "no capacity", so a model
//! whose real window is 128k stays feasible for a 400k-token request and fails at the upstream. That
//! rule was written when unknown windows were the exception. With an entire upstream unknown — and,
//! while the Ollama credential is dead, the *only* reachable upstream — it silently stops protecting
//! anything.
//!
//! models.dev is the catalogue OpenCode itself publishes and the one its own clients read. It is
//! public, needs no key, and states the `opencode-go` API base as exactly the URL configured here.
//! It plays the same role for OpenCode that `/api/show` plays for Ollama Cloud.
//!
//! **Pricing is deliberately not imported.** models.dev lists per-token `cost` for these models, but
//! OpenCode Go is a subscription: those rates are what the underlying model costs someone, not what a
//! subscriber pays. Writing them into `Pricing` would make the router believe a subscription model
//! bills per token and would put a money term into a switch decision where no money changes hands —
//! see `CostBasis::Subscription`. Limits and capabilities are facts about the model; the prices are
//! facts about a different billing relationship.

use std::collections::HashMap;

use coderoute_core::{Error, Result};
use serde::Deserialize;

/// Where the catalogue lives. Public: no credential, and no per-tenant view.
pub const MODELS_DEV_URL: &str = "https://models.dev/api.json";

/// The provider key under which OpenCode Go publishes.
pub const OPENCODE_GO_PROVIDER: &str = "opencode-go";

#[derive(Debug, Deserialize)]
struct Provider {
    #[serde(default)]
    models: HashMap<String, Entry>,
}

#[derive(Debug, Deserialize)]
struct Entry {
    #[serde(default)]
    family: String,
    #[serde(default)]
    tool_call: bool,
    #[serde(default)]
    reasoning: bool,
    #[serde(default)]
    structured_output: bool,
    #[serde(default)]
    limit: Limit,
    #[serde(default)]
    modalities: Modalities,
}

#[derive(Debug, Default, Deserialize)]
struct Limit {
    #[serde(default)]
    context: u32,
    #[serde(default)]
    output: u32,
}

#[derive(Debug, Default, Deserialize)]
struct Modalities {
    #[serde(default)]
    input: Vec<String>,
}

/// One provider's models, keyed by upstream model id.
#[derive(Debug, Default)]
pub struct ModelsDev {
    entries: HashMap<String, Entry>,
}

impl ModelsDev {
    /// Parse the published catalogue, keeping only one provider.
    ///
    /// The document covers 180 providers and is several megabytes; carrying the rest would be dead
    /// weight in every card merge.
    pub fn parse(body: &str, provider: &str) -> Result<Self> {
        let all: HashMap<String, Provider> =
            serde_json::from_str(body).map_err(|e| Error::Config(format!("models.dev: {e}")))?;
        let Some(p) = all.into_iter().find(|(k, _)| k == provider).map(|(_, v)| v) else {
            return Err(Error::Config(format!(
                "models.dev: no provider `{provider}`"
            )));
        };
        Ok(Self { entries: p.models })
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Fill in declared facts for models this catalogue knows. Returns how many were enriched.
    ///
    /// Only writes fields the upstream left unset, so a vendor that *did* state something keeps its
    /// own word — this is a fallback source, not an override.
    pub fn enrich(&self, models: &mut [crate::sources::RawModel]) -> usize {
        let mut n = 0;
        for m in models.iter_mut() {
            let Some(e) = self.entries.get(&m.upstream_model) else {
                continue;
            };
            if m.declared.context_window == 0 {
                m.declared.context_window = e.limit.context;
            }
            if m.declared.max_output_tokens == 0 {
                m.declared.max_output_tokens = e.limit.output;
            }
            if !m.declared.supports_tools {
                m.declared.supports_tools = e.tool_call;
            }
            if !m.declared.supports_reasoning {
                m.declared.supports_reasoning = e.reasoning;
            }
            if !m.declared.supports_structured_output {
                m.declared.supports_structured_output = e.structured_output;
            }
            if !m.declared.supports_vision {
                m.declared.supports_vision = e.modalities.input.iter().any(|s| s == "image");
            }
            if m.family.is_empty() {
                m.family.clone_from(&e.family);
            }
            n += 1;
        }
        n
    }
}

/// Fetch and parse the published catalogue for one provider.
pub async fn fetch(client: &reqwest::Client, provider: &str) -> Result<ModelsDev> {
    let resp = client
        .get(MODELS_DEV_URL)
        .send()
        .await
        .map_err(|e| Error::Config(format!("models.dev: {e}")))?;
    if !resp.status().is_success() {
        return Err(Error::Config(format!(
            "models.dev: http {}",
            resp.status().as_u16()
        )));
    }
    let body = resp
        .text()
        .await
        .map_err(|e| Error::Config(format!("models.dev: {e}")))?;
    ModelsDev::parse(&body, provider)
}

#[cfg(test)]
mod tests {
    use super::*;
    use coderoute_core::{ModelId, Upstream};

    const DOC: &str = r#"{
      "other-provider": {"models": {"x": {"limit": {"context": 1}}}},
      "opencode-go": {"models": {
        "qwen3.8-max": {
          "family": "qwen", "tool_call": true, "reasoning": true, "structured_output": true,
          "limit": {"context": 1000000, "output": 131072},
          "modalities": {"input": ["text", "image", "video"]},
          "cost": {"input": 2, "output": 6}
        },
        "glm-5.2": {
          "family": "glm", "tool_call": true, "reasoning": true, "structured_output": true,
          "limit": {"context": 1000000, "output": 131072},
          "modalities": {"input": ["text"]}
        }
      }}
    }"#;

    fn raw(id: &str) -> crate::sources::RawModel {
        crate::sources::RawModel {
            id: ModelId::new(format!("opencode_go:{id}")),
            upstream: Upstream::OpenCodeGo,
            upstream_model: id.to_owned(),
            family: String::new(),
            declared: crate::sources::empty_declared(),
            providers: Vec::new(),
        }
    }

    #[test]
    fn only_the_named_provider_is_kept() {
        let d = ModelsDev::parse(DOC, OPENCODE_GO_PROVIDER).unwrap();
        assert_eq!(d.len(), 2);
        assert!(ModelsDev::parse(DOC, "nope").is_err());
    }

    /// The gap this exists to close: a bare listing leaves the window at zero, and zero is read as
    /// "never learned", so an oversized request routes to the model anyway and fails upstream.
    #[test]
    fn a_bare_listing_gains_a_real_context_window() {
        let mut ms = vec![raw("qwen3.8-max"), raw("glm-5.2")];
        assert_eq!(ms[0].declared.context_window, 0);
        let d = ModelsDev::parse(DOC, OPENCODE_GO_PROVIDER).unwrap();
        assert_eq!(d.enrich(&mut ms), 2);
        assert_eq!(ms[0].declared.context_window, 1_000_000);
        assert_eq!(ms[0].declared.max_output_tokens, 131_072);
        assert!(ms[0].declared.supports_tools);
        assert!(ms[0].declared.supports_reasoning);
        assert!(ms[0].declared.supports_structured_output);
    }

    #[test]
    fn vision_follows_the_input_modalities() {
        let mut ms = vec![raw("qwen3.8-max"), raw("glm-5.2")];
        ModelsDev::parse(DOC, OPENCODE_GO_PROVIDER)
            .unwrap()
            .enrich(&mut ms);
        assert!(ms[0].declared.supports_vision, "declares image input");
        assert!(!ms[1].declared.supports_vision, "text only");
    }

    /// A subscription upstream must not acquire per-token prices from a source describing someone
    /// else's billing. `cost` is present in the document above and must not reach the card, or the
    /// switch arithmetic gains a money term for a decision where no money changes hands.
    #[test]
    fn per_token_cost_is_not_imported() {
        let mut ms = vec![raw("qwen3.8-max")];
        ModelsDev::parse(DOC, OPENCODE_GO_PROVIDER)
            .unwrap()
            .enrich(&mut ms);
        assert!(
            !ms[0].declared.pricing.known,
            "subscription pricing must stay unknown, got {:?}",
            ms[0].declared.pricing
        );
    }

    /// A model the upstream lists but models.dev does not know keeps its unknowns rather than
    /// acquiring another model's facts.
    #[test]
    fn an_unlisted_model_is_left_alone() {
        let mut ms = vec![raw("hy3-preview")];
        let n = ModelsDev::parse(DOC, OPENCODE_GO_PROVIDER)
            .unwrap()
            .enrich(&mut ms);
        assert_eq!(n, 0);
        assert_eq!(ms[0].declared.context_window, 0);
    }
}
