//! `models.overlay.toml` — curated facts no upstream API exposes.
//!
//! Three layers, each overriding the last: `[defaults]`, then `[family.<name>]`,
//! then `[model."<id>"]`. Family-level entries exist so that a newly released
//! sibling inherits sane values instead of silently falling through to
//! `[defaults]` — which is deliberately pessimistic and would make the new model
//! look uncacheable and non-compliant.
//!
//! Every field is optional at every layer, so a layer can correct one fact
//! without restating the rest.

use std::collections::BTreeMap;

use coderoute_core::{CacheParams, DataPolicy, Error, ModelId, Pricing, Result};
use serde::{Deserialize, Serialize};

/// One layer's worth of curated facts. All optional — absent means "inherit".
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct OverlayLayer {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data_policy: Option<DataPolicy>,
    /// Empirical grade (`a`/`b`/`c`/`unknown`) for tool-call well-formedness.
    /// Advisory: it informs scoring, never feasibility.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_reliability: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer_family: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_window: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache: Option<CacheParams>,
    /// Explicit rates. Supplying these sets [`Pricing::known`], which is what
    /// makes a model cost-comparable at all.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_per_mtok: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_per_mtok: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_read_per_mtok: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write_per_mtok: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supports_tools: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supports_vision: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supports_structured_output: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supports_reasoning: Option<bool>,
}

impl OverlayLayer {
    /// Overlay `other` on top of `self`; `other`'s present fields win.
    fn overlay(&self, other: &OverlayLayer) -> OverlayLayer {
        macro_rules! pick {
            ($f:ident) => {
                other.$f.clone().or_else(|| self.$f.clone())
            };
        }
        OverlayLayer {
            data_policy: other.data_policy.or(self.data_policy),
            tool_call_reliability: pick!(tool_call_reliability),
            tokenizer_family: pick!(tokenizer_family),
            context_window: other.context_window.or(self.context_window),
            max_output_tokens: other.max_output_tokens.or(self.max_output_tokens),
            cache: other.cache.or(self.cache),
            input_per_mtok: other.input_per_mtok.or(self.input_per_mtok),
            output_per_mtok: other.output_per_mtok.or(self.output_per_mtok),
            cache_read_per_mtok: other.cache_read_per_mtok.or(self.cache_read_per_mtok),
            cache_write_per_mtok: other.cache_write_per_mtok.or(self.cache_write_per_mtok),
            supports_tools: other.supports_tools.or(self.supports_tools),
            supports_vision: other.supports_vision.or(self.supports_vision),
            supports_structured_output: other
                .supports_structured_output
                .or(self.supports_structured_output),
            supports_reasoning: other.supports_reasoning.or(self.supports_reasoning),
        }
    }

    /// Pricing implied by this layer.
    ///
    /// Both input and output rates must be present to count as known — a half-
    /// specified price would silently value output tokens at zero, which is where
    /// most of the spend on an agentic turn actually is.
    pub fn pricing(&self) -> Pricing {
        match (self.input_per_mtok, self.output_per_mtok) {
            (Some(inp), Some(out)) => Pricing {
                known: true,
                free_tier: inp <= 0.0 && out <= 0.0,
                input_per_mtok: inp,
                output_per_mtok: out,
                cache_read_per_mtok: self.cache_read_per_mtok,
                cache_write_per_mtok: self.cache_write_per_mtok,
            },
            _ => Pricing::unknown(),
        }
    }
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Overlay {
    #[serde(default)]
    pub defaults: OverlayLayer,
    #[serde(default)]
    pub family: BTreeMap<String, OverlayLayer>,
    #[serde(default)]
    pub model: BTreeMap<String, OverlayLayer>,
}

impl Overlay {
    pub fn from_toml(s: &str) -> Result<Self> {
        toml::from_str(s).map_err(|e| Error::Config(format!("models.overlay.toml: {e}")))
    }

    pub fn load(path: &std::path::Path) -> Result<Self> {
        // A missing overlay is not an error — it means every model takes the
        // pessimistic defaults, which is safe if unhelpful.
        if !path.exists() {
            tracing::warn!(path = %path.display(), "no model overlay; using built-in defaults");
            return Ok(Self::default());
        }
        let text = std::fs::read_to_string(path)
            .map_err(|e| Error::Config(format!("{}: {e}", path.display())))?;
        Self::from_toml(&text)
    }

    /// Resolve the effective layer for a model: defaults → family → exact id.
    pub fn resolve(&self, id: &ModelId, family: &str) -> OverlayLayer {
        let mut out = self.defaults.clone();
        if let Some(f) = self.family.get(family) {
            out = out.overlay(f);
        }
        if let Some(m) = self.model.get(id.as_str()) {
            out = out.overlay(m);
        }
        out
    }

    /// Data policy for a model, defaulting to the fail-closed `Unknown`.
    pub fn data_policy(&self, id: &ModelId, family: &str) -> DataPolicy {
        self.resolve(id, family).data_policy.unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"
        [defaults]
        data_policy = "unknown"

        [defaults.cache]
        supported = false
        min_prefix_tokens = 4294967295
        write_multiplier = 1.0
        read_multiplier = 1.0
        max_breakpoints = 0
        lookback_blocks = 0

        [family.anthropic]
        data_policy = "deny"
        tool_call_reliability = "a"

        [family.anthropic.cache]
        supported = true
        min_prefix_tokens = 1024
        write_multiplier = 1.25
        read_multiplier = 0.1
        max_breakpoints = 4
        lookback_blocks = 20

        [model."openrouter:anthropic/claude-opus-4-8"]
        input_per_mtok = 5.0
        output_per_mtok = 25.0
        tokenizer_family = "claude-opus-47"
    "#;

    #[test]
    fn the_real_overlay_file_parses() {
        // Guards against the shipped file and this parser drifting apart — the
        // file is the documentation of its own schema.
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models.overlay.toml");
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("reading {}: {e}", path.display()));
        let overlay = Overlay::from_toml(&text).expect("shipped overlay must parse");
        assert!(
            !overlay.family.is_empty(),
            "the shipped overlay should carry family entries"
        );
    }

    #[test]
    fn layers_apply_in_precedence_order() {
        let o = Overlay::from_toml(SAMPLE).unwrap();
        let id = ModelId::new("openrouter:anthropic/claude-opus-4-8");
        let l = o.resolve(&id, "anthropic");

        // From family, overriding defaults.
        assert_eq!(l.data_policy, Some(DataPolicy::Deny));
        assert!(l.cache.unwrap().supported);
        assert_eq!(l.cache.unwrap().min_prefix_tokens, 1024);
        // From the exact-id layer.
        assert_eq!(l.tokenizer_family.as_deref(), Some("claude-opus-47"));
        assert!(l.pricing().known);
        // Inherited through two layers without being restated.
        assert_eq!(l.tool_call_reliability.as_deref(), Some("a"));
    }

    #[test]
    fn unknown_family_falls_back_to_pessimistic_defaults() {
        let o = Overlay::from_toml(SAMPLE).unwrap();
        let l = o.resolve(&ModelId::new("ollama:mystery-model"), "nonexistent");

        assert_eq!(l.data_policy, Some(DataPolicy::Unknown));
        assert!(
            !l.cache.unwrap().supported,
            "an unmapped model must not be credited with a cache it may not have"
        );
        assert!(
            !l.pricing().known,
            "and must not be treated as cost-comparable"
        );
    }

    #[test]
    fn half_specified_pricing_counts_as_unknown() {
        // Valuing output at zero would understate an agentic turn badly — most of
        // the spend on a long turn is output tokens.
        let o = Overlay::from_toml(
            r#"
            [model."x:y"]
            input_per_mtok = 1.0
            "#,
        )
        .unwrap();
        let l = o.resolve(&ModelId::new("x:y"), "none");
        assert!(!l.pricing().known);
    }

    #[test]
    fn missing_overlay_file_is_not_an_error() {
        let o = Overlay::load(std::path::Path::new("/nonexistent/overlay.toml")).unwrap();
        assert_eq!(
            o.data_policy(&ModelId::new("anything"), "any"),
            DataPolicy::Unknown,
            "no overlay must fail closed rather than fail open"
        );
    }

    #[test]
    fn unknown_overlay_keys_are_rejected() {
        // A typo in `min_prefix_tokens` would silently leave a model looking
        // uncacheable, so the parser refuses rather than ignoring.
        let err = Overlay::from_toml(
            r#"
            [family.anthropic]
            data_polcy = "deny"
            "#,
        )
        .unwrap_err();
        assert!(err.to_string().contains("data_polcy"), "got: {err}");
    }
}
