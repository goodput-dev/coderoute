//! What a request *requires* of a model, derived once.
//!
//! ## Why this exists as a function rather than as code at each call site
//!
//! Three places need it: the Anthropic ingress path, the OpenAI chat ingress path, and
//! `coderoute explain`. Each had its own copy, and they had already drifted three times:
//!
//! - `explain` never applied measured facts, so it described decisions the service would not make.
//! - `explain` set `Tools` and `Vision` but not `StructuredOutput`, so a schema-constrained request
//!   looked feasible on models that cannot honour a schema.
//! - `RequiredCapability::Reasoning` was set by *no* path at all — defined, matched in
//!   `ModelCard::satisfies`, covered by tests, and never applied to a real request.
//!
//! The third is the instructive one. A capability that nothing requires is not a dormant feature, it is
//! a silent misroute: a request carrying reasoning could be sent to a model that cannot produce any, and
//! the only symptom would be a worse answer.
//!
//! A shared derivation cannot drift from itself. That is the entire argument for this module.

use coderoute_core::{Constraints, RequiredCapability};
use serde_json::Value;

use crate::Fingerprint;

/// Everything a request demands, plus the facts a caller needs alongside it.
pub struct Requirements {
    /// Capabilities a candidate model must declare.
    pub required: Vec<RequiredCapability>,
    /// The thinking mode, which is both a requirement and part of the learning class.
    pub thinking: &'static str,
    /// Whether the client offered tools at all.
    ///
    /// Not a requirement — it is needed to tell "answered in prose" from "had nothing to call", which
    /// is the difference between a capability failure and a normal turn.
    pub tools_offered: bool,
}

impl Requirements {
    /// Fold these requirements into a `Constraints`, leaving its other fields alone.
    pub fn apply_to(&self, constraints: &mut Constraints) {
        for cap in &self.required {
            constraints.require(*cap);
        }
    }
}

/// Derive what a request requires.
///
/// `fingerprint` supplies the structural image check. It is optional because a body that failed to
/// fingerprint still has to be routed, and in that case vision is simply not required — the alternative,
/// a substring search for `image_url`, is what this deliberately replaced: it matched any request whose
/// *text* mentioned images and struck every non-vision model from the feasible set.
pub fn derive(body: &Value, fingerprint: Option<&Fingerprint>, raw: &[u8]) -> Requirements {
    let mut required = Vec::new();

    let has_tools = body
        .get("tools")
        .and_then(Value::as_array)
        .is_some_and(|a| !a.is_empty());
    if has_tools {
        required.push(RequiredCapability::Tools);
    }

    if fingerprint.is_some_and(|f| f.has_images) {
        required.push(RequiredCapability::Vision);
    }

    // OpenAI's `response_format`. Anthropic has no equivalent — it constrains output through tools —
    // so an absent field correctly requires nothing rather than being treated as a divergence.
    if body
        .get("response_format")
        .and_then(|f| f.get("type"))
        .and_then(Value::as_str)
        == Some("json_schema")
    {
        required.push(RequiredCapability::StructuredOutput);
    }

    let thinking = crate::thinking::detect(body, raw);
    if crate::thinking::wants_reasoning(thinking) {
        required.push(RequiredCapability::Reasoning);
    }

    Requirements {
        required,
        thinking,
        tools_offered: has_tools,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn caps(body: Value) -> Vec<RequiredCapability> {
        let raw = body.to_string();
        derive(&body, None, raw.as_bytes()).required
    }

    #[test]
    fn a_reasoning_request_requires_a_reasoning_model() {
        // The dormant constraint, activated. Before this, every spelling below produced an empty
        // requirement set, and a request carrying reasoning could be routed to a model that cannot
        // produce any — with no symptom beyond a worse answer.
        for body in [
            json!({"reasoning_effort": "high"}),
            json!({"thinking": {"type": "adaptive"}}),
            json!({"reasoning": {"effort": "medium"}}),
            json!({"thinking": {"type": "enabled", "budget_tokens": 8_192}}),
        ] {
            assert!(
                caps(body.clone()).contains(&RequiredCapability::Reasoning),
                "{body} did not require reasoning"
            );
        }
    }

    #[test]
    fn a_request_that_disables_thinking_requires_nothing_of_it() {
        // The constraint must not become universal. Requiring reasoning of every request would strike
        // every non-reasoning model from every feasible set, which is a worse failure than the one being
        // fixed — it is unroutable rather than merely suboptimal.
        assert!(!caps(json!({"messages": []})).contains(&RequiredCapability::Reasoning));
        assert!(
            !caps(json!({"thinking": {"type": "disabled"}}))
                .contains(&RequiredCapability::Reasoning)
        );
    }

    #[test]
    fn a_schema_constrained_request_requires_structured_output() {
        // `explain` set Tools and Vision but not this, so a schema request looked feasible on models
        // that cannot honour a schema — and `explain` is the command whose entire purpose is to say what
        // the service would do.
        assert!(
            caps(json!({"response_format": {"type": "json_schema", "json_schema": {}}}))
                .contains(&RequiredCapability::StructuredOutput)
        );
        // `json_object` is the weaker mode and is not a schema.
        assert!(
            !caps(json!({"response_format": {"type": "json_object"}}))
                .contains(&RequiredCapability::StructuredOutput)
        );
    }

    #[test]
    fn an_empty_tools_array_is_not_an_offer_of_tools() {
        // Harnesses send `tools: []` when they have disabled tool use for a turn. Requiring tool support
        // on that basis would narrow the feasible set for no reason.
        assert!(!caps(json!({"tools": []})).contains(&RequiredCapability::Tools));
        let offered = json!({"tools": [{"type": "function", "function": {"name": "x"}}]});
        assert!(caps(offered).contains(&RequiredCapability::Tools));
    }

    #[test]
    fn vision_comes_from_the_fingerprint_and_not_from_the_text() {
        // The regression this guards is a real one: a substring search for `image_url` matched requests
        // that merely *discussed* images and struck every non-vision model, and a comment claimed the
        // false positive "fails safe". It does not — if none remain, the request fails outright.
        let body = json!({"messages": [{"role": "user", "content": "explain image_url handling"}]});
        let raw = body.to_string();
        assert!(
            !derive(&body, None, raw.as_bytes())
                .required
                .contains(&RequiredCapability::Vision)
        );
    }

    #[test]
    fn tools_offered_is_reported_separately_from_being_required() {
        // They are the same fact today, but they answer different questions, and collapsing them is how
        // `declined_tools` became invisible: a model asked outright to call a tool and replying in prose
        // read as `tool_calls=0, malformed=0` — indistinguishable from a turn with no tools on offer.
        let body = json!({"tools": [{"type": "function", "function": {"name": "x"}}]});
        let raw = body.to_string();
        let r = derive(&body, None, raw.as_bytes());
        assert!(r.tools_offered);
        assert!(r.required.contains(&RequiredCapability::Tools));
    }
}
