//! Wire dialects coderoute speaks.
//!
//! Each variant is both an ingress surface (a harness points its base URL at
//! it) and — for the two OpenAI-shaped ones — a potential egress format.
//! Recording the ingress dialect on every [`crate::TurnIR`] is what makes
//! byte-preserving passthrough possible: when ingress and egress agree, the
//! original body can be forwarded with only the `model` field rewritten, which
//! is the only path that keeps an upstream prefix cache perfectly intact.

use std::{fmt, str::FromStr};

use serde::{Deserialize, Serialize};

/// The wire dialect of a request.
///
/// Variants carry explicit `serde(rename)` values rather than relying on
/// `rename_all = "snake_case"`, which would derive `open_ai_chat` from
/// `OpenAiChat` and disagree with [`Dialect::as_str`]. The two must match: the
/// same string names a capture directory, a JSON field, and a `--forward` flag
/// argument, and a mismatch shows up as fixtures that quietly fail to line up
/// rather than as an error.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Dialect {
    /// OpenAI `POST /v1/chat/completions`.
    ///
    /// Used by tokenworm (via its `openai`/`ollama_native` providers) and by
    /// Codex when configured with `wire_api = "chat"`.
    #[serde(rename = "openai_chat")]
    OpenAiChat,
    /// Anthropic `POST /v1/messages` (+ `/v1/messages/count_tokens`).
    ///
    /// Used by headless Claude Code via `ANTHROPIC_BASE_URL`.
    #[serde(rename = "anthropic_messages")]
    AnthropicMessages,
    /// OpenAI `POST /v1/responses`.
    ///
    /// Codex's native wire API. Stateful: carries `previous_response_id`, which
    /// no upstream provides, so coderoute holds that conversation state itself.
    #[serde(rename = "openai_responses")]
    OpenAiResponses,
}

impl Dialect {
    /// The canonical request path for this dialect.
    pub fn path(self) -> &'static str {
        match self {
            Self::OpenAiChat => "/v1/chat/completions",
            Self::AnthropicMessages => "/v1/messages",
            Self::OpenAiResponses => "/v1/responses",
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::OpenAiChat => "openai_chat",
            Self::AnthropicMessages => "anthropic_messages",
            Self::OpenAiResponses => "openai_responses",
        }
    }

    /// Whether this dialect keeps server-side conversation state that coderoute
    /// must store on the upstream's behalf.
    pub fn is_stateful(self) -> bool {
        matches!(self, Self::OpenAiResponses)
    }

    /// Whether a body in this dialect can be forwarded to `target` unchanged
    /// apart from the model field.
    ///
    /// Only exact matches qualify. Anything else needs translation, which is
    /// structurally lossless but not byte-identical — and therefore must be
    /// deterministic to avoid silently destroying the upstream prefix cache.
    pub fn is_byte_preserving_to(self, target: Dialect) -> bool {
        self == target
    }

    pub const ALL: [Dialect; 3] = [
        Self::OpenAiChat,
        Self::AnthropicMessages,
        Self::OpenAiResponses,
    ];
}

impl fmt::Display for Dialect {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Dialect {
    type Err = crate::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "openai_chat" | "chat" => Ok(Self::OpenAiChat),
            "anthropic_messages" | "messages" | "anthropic" => Ok(Self::AnthropicMessages),
            "openai_responses" | "responses" => Ok(Self::OpenAiResponses),
            other => Err(crate::Error::UnknownDialect(other.to_owned())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrips_through_str() {
        for d in Dialect::ALL {
            assert_eq!(d.as_str().parse::<Dialect>().unwrap(), d);
        }
    }

    #[test]
    fn serde_and_as_str_agree_exactly() {
        // The same token names a capture directory (`as_str`), a field in the
        // capture JSON (serde), and a `--forward` argument (`FromStr`). If serde
        // derived `open_ai_chat` while `as_str` gave `openai_chat`, fixtures
        // would silently fail to match the directory they live in.
        for d in Dialect::ALL {
            let via_serde = serde_json::to_string(&d).unwrap();
            assert_eq!(
                via_serde,
                format!("\"{}\"", d.as_str()),
                "serde and as_str disagree for {d:?}"
            );
            let back: Dialect = serde_json::from_str(&via_serde).unwrap();
            assert_eq!(back, d);
            assert_eq!(d.as_str().parse::<Dialect>().unwrap(), d);
        }
    }

    #[test]
    fn only_identical_dialects_are_byte_preserving() {
        assert!(Dialect::OpenAiChat.is_byte_preserving_to(Dialect::OpenAiChat));
        assert!(
            !Dialect::AnthropicMessages.is_byte_preserving_to(Dialect::OpenAiChat),
            "Anthropic -> OpenAI needs translation; claiming otherwise would \
             forward an incompatible body"
        );
        assert!(
            !Dialect::OpenAiResponses.is_byte_preserving_to(Dialect::OpenAiChat),
            "Responses and Chat differ structurally despite a shared vendor"
        );
    }

    #[test]
    fn only_responses_is_stateful() {
        assert!(Dialect::OpenAiResponses.is_stateful());
        assert!(!Dialect::OpenAiChat.is_stateful());
        assert!(!Dialect::AnthropicMessages.is_stateful());
    }
}
