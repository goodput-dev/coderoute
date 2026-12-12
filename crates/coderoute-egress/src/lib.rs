//! Upstream clients.
//!
//! Both upstreams speak OpenAI-shaped chat completions, so one client covers the
//! primary path for each. What differs is the awkward part of each vendor:
//!
//! * **OpenRouter** fans a single model across several serving providers, each with
//!   its own prompt cache. Requests must pin a provider or the cache thrashes — see
//!   `docs/cache-economics.md`.
//! * **Ollama Cloud** authenticates differently per host: a key works against
//!   `ollama.com/v1/chat/completions`, but the `api.ollama.com` host accepts only the
//!   native `/api/chat` shape. Both paths are needed, and which one applies is not a
//!   preference.
//! * **Hetzner** and **OpenCode Go** use the ordinary OpenAI-compatible path; their catalogues are
//!   namespaced separately so identically named weights served by two vendors never share evidence.
//!
//! The module deliberately does *not* re-serialise a request it does not have to.
//! When the inbound dialect matches the outbound one, [`rewrite_model`] edits the
//! single field that must change and leaves every other byte alone, because the
//! upstream prompt cache is keyed on an exact prefix-byte match.

pub mod passthrough;

use std::time::Duration;

use coderoute_core::{Error, ModelCard, Result, Upstream};

pub use passthrough::{RewriteOutcome, rewrite_model};

/// Where and how to send one request.
#[derive(Clone, Debug)]
pub struct Target {
    pub upstream: Upstream,
    /// Base URL including any `/v1` prefix, e.g. `https://ollama.com/v1`.
    pub base_url: String,
    /// Native-shape fallback origin, for Ollama Cloud's `api.ollama.com`.
    pub native_fallback_url: Option<String>,
    pub api_key: Option<String>,
    /// Model name as the upstream expects it — not coderoute's internal id.
    pub upstream_model: String,
    /// Serving provider to pin, where the upstream supports it.
    pub pinned_provider: Option<String>,
}

impl Target {
    /// Build a target for `card` from configuration.
    pub fn for_card(card: &ModelCard, config: &coderoute_core::Config) -> Result<Self> {
        let name = card.upstream.as_str();
        let up = config
            .upstreams
            .get(name)
            .ok_or_else(|| Error::Config(format!("upstream `{name}` is not configured")))?;

        if !up.enabled {
            return Err(Error::Config(format!("upstream `{name}` is disabled")));
        }

        // Resolving the credential here, rather than at request time, means a
        // missing key names the env var instead of surfacing as an opaque 401.
        let api_key = std::env::var(&up.api_key_env).ok();
        if api_key.is_none() {
            return Err(Error::Config(format!(
                "{} is not set — cannot reach upstream `{name}`",
                up.api_key_env
            )));
        }

        Ok(Self {
            upstream: card.upstream,
            base_url: up.base_url.clone(),
            native_fallback_url: up.native_fallback_url.clone(),
            api_key,
            upstream_model: card.upstream_model.clone(),
            pinned_provider: card.pinned_provider.clone(),
        })
    }

    /// Chat-completions URL on the OpenAI-compatible surface.
    pub fn chat_url(&self) -> String {
        format!("{}/chat/completions", self.base_url.trim_end_matches('/'))
    }

    /// Native `/api/chat` URL, where the vendor has one.
    pub fn native_chat_url(&self) -> Option<String> {
        self.native_fallback_url
            .as_ref()
            .map(|origin| format!("{}/api/chat", origin.trim_end_matches('/')))
    }
}

/// User-Agent sent to every upstream.
///
/// reqwest sends no User-Agent unless told to, and at least one upstream (OpenCode) sits behind
/// Cloudflare, which answers an unrecognised signature with `403 error code: 1010` — a browser-integrity
/// block that looks nothing like an auth or quota failure and mentions neither the model nor the key.
/// A probe of all 25 OpenCode models returned 1010 for every one of them until a User-Agent was set,
/// at which point 20 answered normally. Identifying ourselves is also the courteous default for a
/// client that fans traffic across third-party APIs.
pub const USER_AGENT: &str = concat!("coderoute/", env!("CARGO_PKG_VERSION"));

/// Build an HTTP client suited to agentic traffic.
///
/// No total timeout: an agent turn at high effort legitimately runs for many
/// minutes, and a request cut off at 60s is a failure coderoute manufactured rather
/// than observed. A connect timeout still catches a genuinely unreachable upstream.
pub fn build_client() -> Result<reqwest::Client> {
    reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .connect_timeout(Duration::from_secs(30))
        .pool_idle_timeout(Duration::from_secs(90))
        .build()
        .map_err(|e| Error::Config(format!("building HTTP client: {e}")))
}

/// Whether a status warrants trying the native fallback surface.
///
/// Narrow on purpose. Ollama Cloud rejects the OpenAI-compatible endpoint on the
/// `api.ollama.com` host with an auth-shaped error, which is exactly what the
/// fallback exists for. A 429 must *not* trigger it — that is a quota condition, and
/// replaying the same load against a second surface makes it worse.
pub fn should_try_native_fallback(status: u16) -> bool {
    matches!(status, 401 | 403 | 404 | 405)
}

/// Whether a status is a throttle rather than a fault.
///
/// Kept distinct from an error throughout: a 429 is a *pool* condition under pooled
/// credentials, not evidence that a model is unreliable. Conflating them would route
/// traffic away from a working model because the shared key was busy.
pub fn is_throttle(status: u16) -> bool {
    status == 429
}

#[cfg(test)]
mod tests {
    use super::*;
    use coderoute_core::{CacheParams, Config, DataPolicy, Declared, Measured, ModelId, Pricing};

    /// A missing User-Agent is invisible locally and fatal in front of Cloudflare, which answers with
    /// a 403 that names neither the header nor the model. Assert the bytes on the wire rather than the
    /// builder call, because only the wire is what the upstream judges.
    #[tokio::test]
    async fn the_client_identifies_itself_on_the_wire() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 4096];
            let n = sock.read(&mut buf).await.unwrap();
            sock.write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\n\r\n{}")
                .await
                .unwrap();
            String::from_utf8_lossy(&buf[..n]).into_owned()
        });

        let client = build_client().unwrap();
        let _ = client
            .post(format!("http://{addr}/v1/chat/completions"))
            .send()
            .await;

        let request = server.await.unwrap().to_ascii_lowercase();
        assert!(
            request.contains(&format!("user-agent: {}", USER_AGENT.to_ascii_lowercase())),
            "no User-Agent on the wire; request was:\n{request}"
        );
    }

    fn card(upstream: Upstream, upstream_model: &str) -> ModelCard {
        ModelCard {
            id: ModelId::new(format!("{}:{upstream_model}", upstream.as_str())),
            upstream,
            upstream_model: upstream_model.to_owned(),
            pinned_provider: None,
            family: "test".into(),
            declared: Declared {
                context_window: 200_000,
                max_output_tokens: 8_192,
                supports_tools: true,
                supports_vision: false,
                supports_structured_output: false,
                supports_reasoning: false,
                pricing: Pricing::known(1.0, 5.0),
                cache: CacheParams::default(),
                data_policy: DataPolicy::Unknown,
                moderated: false,
                tokenizer_family: String::new(),
            },
            measured: Measured::default(),
            health: 1.0,
        }
    }

    #[test]
    fn ollama_target_carries_both_surfaces() {
        // The two-host quirk is not optional: a key works on ollama.com/v1 and the
        // api.ollama.com host takes only the native shape.
        unsafe { std::env::set_var("OLLAMA_API_KEY", "test-key") };
        let t =
            Target::for_card(&card(Upstream::OllamaCloud, "glm-5.2"), &Config::default()).unwrap();

        assert_eq!(t.chat_url(), "https://ollama.com/v1/chat/completions");
        assert_eq!(
            t.native_chat_url().as_deref(),
            Some("https://api.ollama.com/api/chat")
        );
    }

    #[test]
    fn openrouter_target_has_no_native_surface() {
        unsafe { std::env::set_var("OPENROUTER_API_KEY", "test-key") };
        let t = Target::for_card(
            &card(Upstream::OpenRouter, "anthropic/claude-opus-4-8"),
            &Config::default(),
        )
        .unwrap();

        assert_eq!(
            t.chat_url(),
            "https://openrouter.ai/api/v1/chat/completions"
        );
        assert!(t.native_chat_url().is_none());
    }

    #[test]
    fn hetzner_target_uses_its_openai_surface() {
        unsafe { std::env::set_var("HETZNER_API_KEY", "test-key") };
        let t = Target::for_card(
            &card(Upstream::Hetzner, "Kimi-K2.7-Code"),
            &Config::default(),
        )
        .unwrap();

        assert_eq!(
            t.chat_url(),
            "https://inference.hetzner.com/api/v1/chat/completions"
        );
        assert!(t.native_chat_url().is_none());
    }

    #[test]
    fn a_missing_credential_is_reported_before_the_request() {
        unsafe { std::env::remove_var("CODEROUTE_TEST_ABSENT_KEY") };
        let mut config = Config::default();
        config.upstreams.get_mut("openrouter").unwrap().api_key_env =
            "CODEROUTE_TEST_ABSENT_KEY".into();

        let err = Target::for_card(&card(Upstream::OpenRouter, "x"), &config)
            .unwrap_err()
            .to_string();
        assert!(err.contains("CODEROUTE_TEST_ABSENT_KEY"), "got: {err}");
    }

    #[test]
    fn a_disabled_upstream_is_refused() {
        unsafe { std::env::set_var("OPENROUTER_API_KEY", "test-key") };
        let mut config = Config::default();
        config.upstreams.get_mut("openrouter").unwrap().enabled = false;
        assert!(Target::for_card(&card(Upstream::OpenRouter, "x"), &config).is_err());
    }

    #[test]
    fn trailing_slashes_do_not_double_up() {
        unsafe { std::env::set_var("OLLAMA_API_KEY", "k") };
        let mut config = Config::default();
        let up = config.upstreams.get_mut("ollama_cloud").unwrap();
        up.base_url = "https://ollama.com/v1/".into();
        up.native_fallback_url = Some("https://api.ollama.com/".into());

        let t = Target::for_card(&card(Upstream::OllamaCloud, "m"), &config).unwrap();
        assert_eq!(t.chat_url(), "https://ollama.com/v1/chat/completions");
        assert_eq!(
            t.native_chat_url().as_deref(),
            Some("https://api.ollama.com/api/chat")
        );
    }

    #[test]
    fn only_auth_shaped_failures_trigger_the_native_fallback() {
        for status in [401, 403, 404, 405] {
            assert!(should_try_native_fallback(status), "{status}");
        }
        assert!(
            !should_try_native_fallback(429),
            "a throttle must not be retried against a second surface — that adds \
             load to an upstream that just asked for less"
        );
        for status in [200, 400, 500, 503] {
            assert!(!should_try_native_fallback(status), "{status}");
        }
    }

    #[test]
    fn throttles_are_distinguished_from_errors() {
        assert!(is_throttle(429));
        assert!(!is_throttle(500));
        assert!(!is_throttle(503));
    }
}
