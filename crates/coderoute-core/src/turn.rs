//! [`TurnIR`] — the canonical internal request.
//!
//! Every ingress dialect normalises into this shape; every egress dialect
//! renders out of it. The content-block union is the union of what the three
//! dialects can express, so normalising never has to discard structure.
//!
//! Two fields exist purely to protect the upstream prompt cache:
//!
//! * [`TurnIR::raw`] keeps the original bytes so that an ingress-equals-egress
//!   route can forward them untouched.
//! * [`CacheControl`] breakpoints are carried explicitly rather than being
//!   re-derived, because their *placement* is part of the cache key.

use bytes::Bytes;
use serde::{Deserialize, Serialize};

use crate::{
    constraints::Constraints,
    dialect::Dialect,
    ids::{PrefixHash, RequestId, TenantId},
};

/// A single inbound request, dialect-independent.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TurnIR {
    pub request_id: RequestId,
    pub tenant: TenantId,

    /// Dialect this request arrived in. Determines whether byte-preserving
    /// passthrough is available and which dialect the response is rendered in.
    pub dialect: Dialect,

    /// The exact bytes received. Retained for byte-preserving passthrough and
    /// for capture-mode fixtures.
    #[serde(skip)]
    pub raw: Bytes,

    /// The model string the client asked for, verbatim — an alias (`auto`), a
    /// concrete id, or a vendor name. Resolved through the catalog, never
    /// assumed to name a real model.
    pub requested_model: String,

    /// System / developer instructions, in render order.
    pub system: Vec<ContentBlock>,

    /// Conversation turns, oldest first.
    pub messages: Vec<Message>,

    /// Tool schemas in the order the client sent them. Order is preserved
    /// because tools render first in the cached prefix — reordering them
    /// invalidates every downstream cache entry.
    pub tools: Vec<ToolDef>,

    pub tool_choice: Option<ToolChoice>,
    pub response_format: Option<ResponseFormat>,
    pub sampling: Sampling,
    pub stream: bool,

    /// Hard requirements derived from the request body (tools present, images
    /// present, schema demanded, token budget).
    pub constraints: Constraints,

    /// For stateful dialects: the prior response this turn continues.
    pub previous_response_id: Option<String>,

    /// Fields present on the wire that we do not model. Never dropped — carried
    /// through on passthrough and logged so the gap is visible.
    #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub passthrough: serde_json::Map<String, serde_json::Value>,
}

impl TurnIR {
    /// Hash of the invariant head of the prompt: tools, then system.
    ///
    /// Mirrors the provider-side render order (`tools` → `system` → `messages`)
    /// so that this hash changes exactly when the cached prefix would be
    /// invalidated.
    pub fn preamble_hash(&self) -> PrefixHash {
        let mut hasher = blake3::Hasher::new();
        for tool in &self.tools {
            hasher.update(tool.canonical_bytes().as_bytes());
            hasher.update(b"\x00");
        }
        hasher.update(b"\x01");
        for block in &self.system {
            hasher.update(block.canonical_bytes().as_bytes());
            hasher.update(b"\x00");
        }
        PrefixHash::of(hasher.finalize().as_bytes())
    }

    /// Hash of the first user turn, anchoring this conversation among others
    /// that share a preamble.
    pub fn anchor_hash(&self) -> PrefixHash {
        match self.messages.iter().find(|m| m.role == Role::User) {
            Some(first) => PrefixHash::of(first.canonical_bytes().as_bytes()),
            // A request with no user turn cannot be placed in a conversation;
            // give it a distinct anchor rather than colliding every such
            // request into one session.
            None => PrefixHash::of(self.request_id.as_str().as_bytes()),
        }
    }

    /// Cumulative prefix-chain hashes, one per message.
    ///
    /// `chain[i]` identifies the conversation through message `i`. Consecutive
    /// turns of one session share a prefix of this vector, which is how a
    /// session is recognised without any harness cooperation.
    pub fn prefix_chain(&self) -> Vec<PrefixHash> {
        let mut out = Vec::with_capacity(self.messages.len());
        let mut acc = self.preamble_hash();
        for message in &self.messages {
            acc = acc.chain(message.canonical_bytes().as_bytes());
            out.push(acc);
        }
        out
    }

    /// Number of `cache_control` breakpoints the client placed.
    ///
    /// Anthropic permits at most 4 per request; a translation that adds one must
    /// check this first.
    pub fn breakpoint_count(&self) -> usize {
        self.system
            .iter()
            .chain(self.messages.iter().flat_map(|m| m.content.iter()))
            .filter(|b| b.cache_control().is_some())
            .count()
    }

    /// Total content blocks across all messages.
    ///
    /// Relevant because a cache breakpoint only looks back 20 blocks for a prior
    /// entry: a turn that appends more than that in one go needs an intermediate
    /// breakpoint or it silently misses the cache.
    pub fn content_block_count(&self) -> usize {
        self.messages.iter().map(|m| m.content.len()).sum()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    /// Mid-conversation operator instruction. Distinct from `TurnIR::system`,
    /// which is the top-level prompt.
    System,
    User,
    Assistant,
    /// Tool results, where a dialect models them as their own role rather than
    /// as user content.
    Tool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    pub content: Vec<ContentBlock>,
}

impl Message {
    pub fn text(role: Role, text: impl Into<String>) -> Self {
        Self {
            role,
            content: vec![ContentBlock::Text {
                text: text.into(),
                cache_control: None,
            }],
        }
    }

    /// Deterministic serialisation used for hashing.
    ///
    /// Must stay byte-stable across releases: it feeds session identity and
    /// cache keys, so a change here silently invalidates every warm cache.
    pub fn canonical_bytes(&self) -> String {
        let mut out = String::new();
        out.push_str(match self.role {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        });
        out.push('\u{1}');
        for block in &self.content {
            out.push_str(&block.canonical_bytes());
            out.push('\u{0}');
        }
        out
    }
}

/// The union of content shapes across the three dialects.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentBlock {
    Text {
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControl>,
    },
    Image {
        source: ImageSource,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControl>,
    },
    ToolUse {
        id: String,
        name: String,
        input: serde_json::Value,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControl>,
    },
    ToolResult {
        tool_use_id: String,
        content: String,
        #[serde(default)]
        is_error: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControl>,
    },
    /// Reasoning content. Carried so it can be echoed back on the same model;
    /// dropped deliberately (and logged) when routing to a different one.
    Thinking {
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
    },
    /// A block shape we do not model, retained verbatim rather than discarded.
    Opaque { value: serde_json::Value },
}

impl ContentBlock {
    pub fn cache_control(&self) -> Option<&CacheControl> {
        match self {
            Self::Text { cache_control, .. }
            | Self::Image { cache_control, .. }
            | Self::ToolUse { cache_control, .. }
            | Self::ToolResult { cache_control, .. } => cache_control.as_ref(),
            Self::Thinking { .. } | Self::Opaque { .. } => None,
        }
    }

    /// Rough token estimate, used only for ordering decisions before a real
    /// tokenizer runs. Deliberately crude and never used for billing.
    pub fn approx_tokens(&self) -> usize {
        let chars = match self {
            Self::Text { text, .. } | Self::Thinking { text, .. } => text.len(),
            Self::ToolResult { content, .. } => content.len(),
            Self::ToolUse { input, name, .. } => name.len() + input.to_string().len(),
            // A single image costs far more than its JSON envelope suggests;
            // this floor keeps images from looking free during preflight.
            Self::Image { .. } => 4 * 1_500,
            Self::Opaque { value } => value.to_string().len(),
        };
        chars.div_ceil(4)
    }

    /// Deterministic serialisation for hashing. See [`Message::canonical_bytes`].
    pub fn canonical_bytes(&self) -> String {
        match self {
            Self::Text { text, .. } => format!("text:{text}"),
            Self::Image { source, .. } => format!("image:{}", source.canonical_bytes()),
            Self::ToolUse {
                id, name, input, ..
            } => {
                // `serde_json` is built with `preserve_order`, so this is stable
                // for a given input rather than map-iteration dependent.
                format!("tool_use:{id}:{name}:{input}")
            }
            Self::ToolResult {
                tool_use_id,
                content,
                is_error,
                ..
            } => format!("tool_result:{tool_use_id}:{is_error}:{content}"),
            Self::Thinking { text, signature } => {
                format!("thinking:{}:{text}", signature.as_deref().unwrap_or(""))
            }
            Self::Opaque { value } => format!("opaque:{value}"),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ImageSource {
    Base64 { media_type: String, data: String },
    Url { url: String },
}

impl ImageSource {
    fn canonical_bytes(&self) -> String {
        match self {
            // Hash the payload, not the payload's bytes inline: base64 images
            // are large and this string is only ever used as hash input.
            Self::Base64 { media_type, data } => {
                format!("b64:{media_type}:{}", PrefixHash::of(data.as_bytes()))
            }
            Self::Url { url } => format!("url:{url}"),
        }
    }
}

/// A prompt-cache breakpoint.
///
/// The TTL choice is an economic one: a 5-minute entry costs 1.25× input price
/// to write and breaks even after two reads; a 1-hour entry costs 2× and needs
/// three. Carried through translation verbatim.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum CacheControl {
    Ephemeral {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        ttl: Option<CacheTtl>,
    },
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum CacheTtl {
    /// The provider default, and the cheaper write. Defaulting to the 1-hour TTL would
    /// silently charge 2x instead of 1.25x on every uncontrolled write path.
    #[default]
    #[serde(rename = "5m")]
    FiveMinutes,
    #[serde(rename = "1h")]
    OneHour,
}

impl CacheTtl {
    /// Multiplier on base input price to *write* an entry with this TTL.
    pub fn write_multiplier(self) -> f64 {
        match self {
            Self::FiveMinutes => 1.25,
            Self::OneHour => 2.0,
        }
    }

    /// Reads that must land before the write pays for itself, assuming a read
    /// multiplier of 0.1.
    pub fn break_even_reads(self) -> u32 {
        match self {
            Self::FiveMinutes => 2,
            Self::OneHour => 3,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ToolDef {
    pub name: String,
    #[serde(default)]
    pub description: String,
    pub input_schema: serde_json::Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<CacheControl>,
    /// True for provider-defined tools (bash, text editor, web search) whose
    /// schema lives in the model rather than the request.
    #[serde(default)]
    pub provider_defined: bool,
}

impl ToolDef {
    /// Deterministic serialisation for hashing. Tool *order* is preserved by
    /// the caller; this covers a single definition.
    pub fn canonical_bytes(&self) -> String {
        format!(
            "{}:{}:{}",
            self.name,
            self.description,
            // Stable because serde_json preserves insertion order.
            self.input_schema
        )
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ToolChoice {
    Auto,
    Any,
    None,
    Tool { name: String },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseFormat {
    Text,
    JsonObject,
    JsonSchema {
        name: String,
        schema: serde_json::Value,
        #[serde(default)]
        strict: bool,
    },
}

/// Sampling and effort controls.
///
/// All optional: several current models reject `temperature`/`top_p`/`top_k`
/// outright, so absent must be representable and must not be defaulted to a
/// value on the way out.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Sampling {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop: Option<Vec<String>>,
    /// Reasoning-effort hint, where the target supports one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constraints::Constraints;

    fn turn(messages: Vec<Message>, tools: Vec<ToolDef>) -> TurnIR {
        TurnIR {
            request_id: RequestId::new("req-fixed"),
            tenant: TenantId::local(),
            dialect: Dialect::OpenAiChat,
            raw: Bytes::new(),
            requested_model: "auto".into(),
            system: vec![ContentBlock::Text {
                text: "you are helpful".into(),
                cache_control: None,
            }],
            messages,
            tools,
            tool_choice: None,
            response_format: None,
            sampling: Sampling::default(),
            stream: false,
            constraints: Constraints::default(),
            previous_response_id: None,
            passthrough: Default::default(),
        }
    }

    fn tool(name: &str) -> ToolDef {
        ToolDef {
            name: name.into(),
            description: "d".into(),
            input_schema: serde_json::json!({"type": "object"}),
            cache_control: None,
            provider_defined: false,
        }
    }

    #[test]
    fn tool_order_changes_the_preamble_hash() {
        // Tools render first in the cached prefix, so reordering them
        // invalidates the cache. The hash must reflect that.
        let a = turn(vec![], vec![tool("alpha"), tool("beta")]);
        let b = turn(vec![], vec![tool("beta"), tool("alpha")]);
        assert_ne!(a.preamble_hash(), b.preamble_hash());
    }

    #[test]
    fn appending_a_message_extends_the_prefix_chain() {
        let one = turn(vec![Message::text(Role::User, "first")], vec![]);
        let two = turn(
            vec![
                Message::text(Role::User, "first"),
                Message::text(Role::Assistant, "second"),
            ],
            vec![],
        );

        let (c1, c2) = (one.prefix_chain(), two.prefix_chain());
        assert_eq!(c1.len(), 1);
        assert_eq!(c2.len(), 2);
        assert_eq!(
            c1[0], c2[0],
            "a continued session must share the earlier chain entries, or \
             session identity breaks on every turn"
        );
    }

    #[test]
    fn editing_history_forks_the_chain() {
        let a = turn(vec![Message::text(Role::User, "first")], vec![]);
        let b = turn(vec![Message::text(Role::User, "FIRST")], vec![]);
        assert_ne!(a.prefix_chain()[0], b.prefix_chain()[0]);
    }

    #[test]
    fn anchor_uses_the_first_user_turn_not_the_last() {
        let a = turn(
            vec![
                Message::text(Role::User, "same start"),
                Message::text(Role::Assistant, "reply one"),
            ],
            vec![],
        );
        let b = turn(
            vec![
                Message::text(Role::User, "same start"),
                Message::text(Role::Assistant, "reply two"),
            ],
            vec![],
        );
        assert_eq!(
            a.anchor_hash(),
            b.anchor_hash(),
            "two turns of one conversation must anchor identically"
        );
    }

    #[test]
    fn breakpoints_and_blocks_are_counted_for_cache_limits() {
        let mut t = turn(
            vec![Message {
                role: Role::User,
                content: vec![
                    ContentBlock::Text {
                        text: "a".into(),
                        cache_control: Some(CacheControl::Ephemeral { ttl: None }),
                    },
                    ContentBlock::Text {
                        text: "b".into(),
                        cache_control: None,
                    },
                ],
            }],
            vec![],
        );
        assert_eq!(t.content_block_count(), 2);
        assert_eq!(t.breakpoint_count(), 1);

        t.system[0] = ContentBlock::Text {
            text: "sys".into(),
            cache_control: Some(CacheControl::Ephemeral {
                ttl: Some(CacheTtl::OneHour),
            }),
        };
        assert_eq!(
            t.breakpoint_count(),
            2,
            "system breakpoints count against the 4-per-request limit too"
        );
    }

    #[test]
    fn ttl_economics_match_the_documented_multipliers() {
        assert_eq!(CacheTtl::FiveMinutes.write_multiplier(), 1.25);
        assert_eq!(CacheTtl::OneHour.write_multiplier(), 2.0);
        assert_eq!(CacheTtl::FiveMinutes.break_even_reads(), 2);
        assert_eq!(CacheTtl::OneHour.break_even_reads(), 3);
    }

    #[test]
    fn images_are_not_estimated_as_free() {
        let img = ContentBlock::Image {
            source: ImageSource::Url {
                url: "https://example/x.png".into(),
            },
            cache_control: None,
        };
        assert!(
            img.approx_tokens() > 100,
            "a short image URL must not imply a cheap request"
        );
    }
}
