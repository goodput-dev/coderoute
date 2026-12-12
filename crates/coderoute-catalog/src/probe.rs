//! Capability probing for upstreams that publish no capability metadata.
//!
//! OpenRouter states per-model `supported_parameters`, and Ollama Cloud answers a capabilities
//! endpoint. OpenCode publishes an OpenAI-shaped `/models` list carrying an id and nothing else — no
//! parameters, no capabilities, no context window. [`Declared::supports_tools`] is a `bool`, so the
//! absence of a statement is indistinguishable from a statement of `false`, and the router refuses
//! every model on that upstream as unable to use tools. For an agentic router that is the entire
//! fleet, declined on missing metadata rather than on any stated limitation.
//!
//! A probe replaces the guess with an observation: send the smallest request that carries a tool and
//! see whether the API accepts it. It costs one request per model, runs only where the listing was
//! silent, and writes to [`Measured::supports_tools`] — never to the declared facts, which remain
//! what the provider actually said.
//!
//! **What a pass means.** Acceptance is the claim being tested, not tool-calling quality: a model that
//! accepts tools and then emits a malformed call is feasible *and* bad, and the router already has a
//! channel for the second half of that. Conflating them here would make a weak model invisible rather
//! than expensive, which is exactly the confusion `declares()` exists to prevent.

use std::time::Duration;

use coderoute_core::{ModelId, Upstream};
use serde_json::json;

/// Outcome of one probe.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolProbe {
    /// The upstream accepted a request carrying tools.
    Accepted,
    /// The upstream rejected the request in a way that names tools as the reason.
    Refused(String),
    /// Nothing was learned — a throttle, a timeout, an unreachable model.
    ///
    /// Deliberately distinct from `Refused`: an upstream that is throttling says nothing about
    /// capability, and recording a 429 as "no tool support" would let a bad minute permanently
    /// remove a model from the fleet.
    Inconclusive(String),
}

impl ToolProbe {
    /// The value to store, or `None` when the probe taught us nothing.
    pub fn verdict(&self) -> Option<bool> {
        match self {
            Self::Accepted => Some(true),
            Self::Refused(_) => Some(false),
            Self::Inconclusive(_) => None,
        }
    }
}

/// Upstreams whose listing carries no capability data, so a probe is the only evidence available.
pub fn needs_probing(upstream: Upstream) -> bool {
    match upstream {
        // Both publish per-model capability data; taking their word is correct and free.
        Upstream::OpenRouter | Upstream::OllamaCloud => false,
        Upstream::OpenCodeGo | Upstream::Hetzner => true,
    }
}

/// The smallest request that exercises tool acceptance.
///
/// One token of output: the answer is in the status code, and paying for generation would make
/// probing a whole fleet cost real money for information the response header already carries.
pub fn probe_body(upstream_model: &str) -> serde_json::Value {
    json!({
        "model": upstream_model,
        "max_tokens": 1,
        "stream": false,
        "messages": [{"role": "user", "content": "ping"}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "ping",
                "description": "Probe for tool support.",
                "parameters": {
                    "type": "object",
                    "properties": {"x": {"type": "string"}},
                    "required": ["x"]
                }
            }
        }]
    })
}

/// Classify an upstream response into a probe outcome.
///
/// Split out from the request so the classification is testable without a network.
pub fn classify(status: u16, body: &str) -> ToolProbe {
    if (200..300).contains(&status) {
        return ToolProbe::Accepted;
    }
    // A throttle or an upstream fault is not evidence about capability.
    if status == 429 || status >= 500 {
        return ToolProbe::Inconclusive(format!("http {status}"));
    }
    let lower = body.to_ascii_lowercase();
    // A 4xx that names tools is the upstream telling us it will not take them. A 4xx that does not —
    // a deprecated model, a bad key, an unavailable endpoint — is about something else entirely, and
    // reading it as "no tool support" would blame the model for the upstream's problem.
    if lower.contains("tool") || lower.contains("function") {
        ToolProbe::Refused(format!("http {status}: {}", snippet(body)))
    } else {
        ToolProbe::Inconclusive(format!("http {status}: {}", snippet(body)))
    }
}

fn snippet(body: &str) -> String {
    body.chars()
        .take(120)
        .collect::<String>()
        .replace('\n', " ")
}

/// Probe one model's tool support against a live upstream.
pub async fn probe_tools(
    client: &reqwest::Client,
    base_url: &str,
    api_key: &str,
    upstream_model: &str,
) -> ToolProbe {
    let url = format!("{}/chat/completions", base_url.trim_end_matches('/'));
    let sent = client
        .post(url)
        .bearer_auth(api_key)
        .json(&probe_body(upstream_model))
        .timeout(Duration::from_secs(60))
        .send()
        .await;

    match sent {
        Ok(resp) => {
            let status = resp.status().as_u16();
            let body = resp.text().await.unwrap_or_default();
            classify(status, &body)
        }
        Err(e) => ToolProbe::Inconclusive(format!("transport: {e}")),
    }
}

/// One probe result, ready to merge into a card.
#[derive(Clone, Debug)]
pub struct ProbedModel {
    pub id: ModelId,
    pub outcome: ToolProbe,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silent_upstreams_are_probed() {
        assert!(needs_probing(Upstream::OpenCodeGo));
        assert!(needs_probing(Upstream::Hetzner));
        assert!(!needs_probing(Upstream::OpenRouter));
        assert!(!needs_probing(Upstream::OllamaCloud));
    }

    #[test]
    fn acceptance_is_a_pass() {
        assert_eq!(classify(200, "{}"), ToolProbe::Accepted);
    }

    /// The case that motivated the split: OpenCode answers an unservable model with a 404 that says
    /// "This model has been deprecated" and never mentions tools. Reading that as a capability
    /// verdict would write `supports_tools: false` onto a model whose tool support is simply unknown,
    /// and unlike an absent value that record would outrank the declaration forever.
    #[test]
    fn a_four_hundred_that_is_not_about_tools_teaches_nothing() {
        let p = classify(
            404,
            "{\"error\":{\"message\":\"This model has been deprecated\"}}",
        );
        assert!(matches!(p, ToolProbe::Inconclusive(_)), "got {p:?}");
        assert_eq!(p.verdict(), None);
    }

    #[test]
    fn a_four_hundred_naming_tools_is_a_refusal() {
        let p = classify(400, "{\"error\":\"tools are not supported by this model\"}");
        assert!(matches!(p, ToolProbe::Refused(_)), "got {p:?}");
        assert_eq!(p.verdict(), Some(false));
    }

    /// Ollama Cloud throttled 100% of requests for long stretches of this project. If a probe run
    /// happened to land in such a window, a 429 recorded as a refusal would delete the whole fleet
    /// from the router's options and nothing would ever put it back.
    #[test]
    fn a_throttle_is_never_a_refusal() {
        assert_eq!(classify(429, "rate limited").verdict(), None);
        assert_eq!(classify(503, "upstream down").verdict(), None);
    }

    #[test]
    fn the_probe_body_carries_exactly_one_tool_and_one_output_token() {
        let b = probe_body("qwen3.8-max");
        assert_eq!(b["tools"].as_array().unwrap().len(), 1);
        assert_eq!(b["max_tokens"], 1);
        assert_eq!(b["model"], "qwen3.8-max");
        assert_eq!(b["stream"], false);
    }
}
