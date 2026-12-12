//! Hard requirements a candidate model must satisfy.
//!
//! These are derived from the request, not chosen by policy. A model that fails
//! any of them is *infeasible* — it cannot serve this request at all — which is
//! categorically different from being expensive or slow. Keeping the two apart
//! is what lets the router explain a rejection precisely.

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Constraints {
    /// Estimated input tokens under the *target* model's tokenizer. Populated
    /// per candidate, since tokenizers differ by up to ~35% for the same text.
    pub estimated_input_tokens: u32,

    /// Output tokens that must be reservable. A model whose context window
    /// cannot hold input plus this reservation is infeasible even if the input
    /// alone would fit.
    pub reserved_output_tokens: u32,

    pub required: Vec<RequiredCapability>,

    /// Latency ceiling in milliseconds, if the tenant sets one.
    pub latency_budget_ms: Option<u32>,

    /// Tenant demands providers that do not retain data.
    pub zdr_required: bool,
}

impl Constraints {
    pub fn requires(&self, cap: RequiredCapability) -> bool {
        self.required.contains(&cap)
    }

    pub fn require(&mut self, cap: RequiredCapability) {
        if !self.required.contains(&cap) {
            self.required.push(cap);
        }
    }

    /// Total context a candidate must be able to hold.
    ///
    /// `provider_overhead` covers tokens the provider adds that never appear in
    /// the request body (envelope, injected markers). Ignoring it is how you get
    /// a request that passes preflight and then fails upstream at the boundary.
    pub fn total_context_needed(&self, provider_overhead: u32) -> u32 {
        self.estimated_input_tokens
            .saturating_add(self.reserved_output_tokens)
            .saturating_add(provider_overhead)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RequiredCapability {
    /// Request carries tool schemas, so the model must support tool calling.
    Tools,
    /// Request carries image content.
    Vision,
    /// Request demands a JSON Schema-constrained response.
    StructuredOutput,
    /// Request carries reasoning blocks that must be echoed back.
    Reasoning,
    /// Request uses `cache_control` breakpoints, so prompt caching must exist
    /// for the routing to be economically sound.
    PromptCache,
}

impl RequiredCapability {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Tools => "tools",
            Self::Vision => "vision",
            Self::StructuredOutput => "structured_output",
            Self::Reasoning => "reasoning",
            Self::PromptCache => "prompt_cache",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_reservation_counts_against_the_context_window() {
        let c = Constraints {
            estimated_input_tokens: 100_000,
            reserved_output_tokens: 32_000,
            ..Default::default()
        };
        assert_eq!(c.total_context_needed(1_000), 133_000);
    }

    #[test]
    fn context_arithmetic_saturates_rather_than_overflowing() {
        let c = Constraints {
            estimated_input_tokens: u32::MAX,
            reserved_output_tokens: 1_000,
            ..Default::default()
        };
        assert_eq!(c.total_context_needed(1_000), u32::MAX);
    }

    #[test]
    fn requiring_a_capability_is_idempotent() {
        let mut c = Constraints::default();
        c.require(RequiredCapability::Tools);
        c.require(RequiredCapability::Tools);
        assert_eq!(c.required.len(), 1);
        assert!(c.requires(RequiredCapability::Tools));
        assert!(!c.requires(RequiredCapability::Vision));
    }
}
