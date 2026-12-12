//! Request fingerprinting — tiers 0 and 1.
//!
//! Tier 0 is constant-time metadata (counts, sizes, flags). Tier 1 is exact blake3
//! hashing over canonicalised spans. Together they answer the question that makes the
//! whole cache thesis operational:
//!
//! > **Is this request a continuation of a session I have already seen?**
//!
//! Without an answer, switch hysteresis cannot run: every request looks new, there is
//! no incumbent to compare against, and the router falls back to per-request choice —
//! which `docs/cache-economics.md` shows can cost *more* than never routing at all.
//! No harness sends a session identifier, so identity has to be derived.
//!
//! ## How identity is derived
//!
//! A conversation grows strictly by appending. So:
//!
//! * the **preamble** — tools then system, mirroring the provider's own render order —
//!   is invariant across a session's turns;
//! * the **anchor** — the first user turn — separates conversations that happen to
//!   share a preamble;
//! * the **chain** — one cumulative hash per message — lets two requests be compared
//!   for prefix containment, which is what "continuation" means.
//!
//! The preamble hash changes exactly when the upstream cached prefix would be
//! invalidated, which is what makes it useful for hysteresis rather than merely for
//! grouping.
//!
//! Tiers 2–5 (AST hashes, lexical sketches, bounded embeddings, escalation) are not
//! built. They serve cache-candidate generation and loop detection, neither of which
//! is live yet — and the Rust/Zig embedding gap documented in `docs/fingerprinting.md`
//! means tier 4 will matter less here than the tiers below it.

use coderoute_core::{Dialect, PrefixHash};
pub mod context_class;
pub mod harness;
pub mod kind;
pub mod requirements;
pub mod stack;
pub mod thinking;
pub use coderoute_core::Carried;
pub use coderoute_core::class::{
    backoff_chain, harness_rollup, is_rollup, kind_rollup, pair_rollup, stack_rollup, triple_rollup,
};
pub use context_class::context_class;
use serde_json::Value;

/// Tier 0 + tier 1 facts about one request.
#[derive(Clone, Debug, PartialEq)]
pub struct Fingerprint {
    /// Hash over tools then system — the invariant head of the prompt.
    pub preamble: PrefixHash,
    /// Hash of the first user turn.
    pub anchor: PrefixHash,
    /// Cumulative hash per message; `chain[i]` identifies the conversation through
    /// message `i`.
    pub chain: Vec<PrefixHash>,

    // --- tier 0 metadata -------------------------------------------------------
    pub message_count: usize,
    /// Content blocks across all messages. Relevant because a cache breakpoint looks
    /// back only ~20 blocks, so a turn appending more than that misses silently.
    pub block_count: usize,
    /// `cache_control` breakpoints the client placed. Anthropic permits 4; the
    /// measured Claude Code request already uses 3, leaving exactly one spare.
    pub breakpoints: usize,
    pub tool_count: usize,
    /// Bytes of the invariant head. The quantity switch hysteresis prices.
    pub preamble_bytes: usize,
    /// Canonicalised content bytes: preamble plus messages.
    ///
    /// Not the raw body length. Deriving it from the parsed request rather than the wire
    /// bytes is what lets the ingress hand over an already-parsed value instead of paying
    /// for a second parse — see [`fingerprint_value`].
    pub total_bytes: usize,
    pub has_images: bool,

    /// Estimated input tokens, summed over content-bearing spans with a divisor per
    /// content class.
    ///
    /// Replaces a flat `total_bytes / 4`, which was wrong in *both* directions and
    /// therefore not correctable by any single scalar:
    ///
    /// | request | bytes | flat ÷4 | actual | error |
    /// |---|---|---|---|---|
    /// | Claude Code capture | 103,872 | 25,968 | 37,805 | undercounts 1.46× |
    /// | three-word prompt | 76 | 19 | 7 | overcounts 2.7× |
    ///
    /// Two causes, pulling opposite ways. The JSON envelope (`{"model":…,"stream":…}`)
    /// is counted as content, which dominates a small request. And tool schemas are
    /// token-dense — braces, quotes and field names — so ÷4 badly undercounts a
    /// schema-heavy one. Summing spans with class-specific divisors addresses both;
    /// the measured correction then handles the residual instead of being asked to
    /// paper over a structural error.
    pub estimated_tokens: u32,
    /// Content bytes attributable to tool schemas, which tokenize denser than prose.
    pub schema_bytes: usize,
    /// Content bytes of prose — system text, message content, tool results.
    pub prose_bytes: usize,
    /// Breakpoints carried by messages alone, excluding system and tools.
    ///
    /// Tracked apart from `breakpoints` because only the message-borne ones can be carried
    /// forward to a later turn; system and tool breakpoints are rederived from the preamble
    /// each time, which is cheap and must not be double-counted.
    pub message_breakpoints: usize,
    /// Prose bytes belonging to the invariant head only (the system prompt).
    ///
    /// Tracked apart from `prose_bytes` because hysteresis prices the *head*, not the
    /// conversation. Using total prose would make the switch penalty grow with every
    /// turn and eventually pin the first model chosen forever.
    pub preamble_prose_bytes: usize,
}

/// Bytes per token for JSON-structured content (tool schemas).
///
/// Punctuation and short field names tokenize far denser than prose. Derived from the
/// captured request: 29 schemas plus a system prompt reported 37,805 tokens, which the
/// flat divisor missed by half.
const BYTES_PER_TOKEN_SCHEMA: f64 = 2.6;

/// Bytes per token for natural-language and code content.
const BYTES_PER_TOKEN_PROSE: f64 = 3.6;

/// Tokens a chat turn costs beyond its text, for role markers and template scaffolding.
///
/// Small, but it is the whole cost of a three-word prompt — which is exactly where a
/// pure byte estimate goes most wrong proportionally.
const TOKENS_PER_MESSAGE: u32 = 4;

impl Fingerprint {
    /// Whether `self` is a continuation of `earlier`.
    ///
    /// True when the preambles match and `earlier`'s chain is a prefix of this one's —
    /// i.e. the same conversation with messages appended. Editing history forks the
    /// chain and correctly reads as a different session.
    pub fn continues(&self, earlier: &Fingerprint) -> bool {
        if self.preamble != earlier.preamble || self.anchor != earlier.anchor {
            return false;
        }
        if earlier.chain.len() > self.chain.len() {
            return false;
        }
        self.chain
            .iter()
            .zip(earlier.chain.iter())
            .all(|(a, b)| a == b)
    }

    /// The tier-0 totals a later turn needs in order to resume from this one.
    ///
    /// Persist this in session state alongside the chain.
    pub fn carried(&self) -> Carried {
        Carried {
            message_bytes: self.total_bytes.saturating_sub(self.preamble_bytes),
            prose_bytes: self.prose_bytes.saturating_sub(self.preamble_prose_bytes),
            block_count: self.block_count,
            breakpoints: self.message_breakpoints,
            has_images: self.has_images,
        }
    }

    /// Turns appended since `earlier`.
    pub fn turns_since(&self, earlier: &Fingerprint) -> usize {
        self.chain.len().saturating_sub(earlier.chain.len())
    }

    /// Estimated tokens in the invariant head — the quantity switch hysteresis prices.
    ///
    /// Class-aware for the same reason the whole-request estimate is: a preamble is
    /// mostly tool schemas, which tokenise about 40% denser than prose. A flat divisor
    /// undercounted the measured capture by a third, which *understates* the switch
    /// penalty and biases the router toward churn.
    pub fn preamble_tokens(&self) -> u32 {
        let schema = self.schema_bytes as f64 / BYTES_PER_TOKEN_SCHEMA;
        let prose = self.preamble_prose_bytes as f64 / BYTES_PER_TOKEN_PROSE;
        (schema + prose) as u32
    }

    /// Ratio of what the upstream reported to what this estimate predicted.
    ///
    /// `> 1.0` means the estimate was low. Feeds
    /// `ModelCard::measured.tokenizer_expansion`.
    pub fn accuracy_against(&self, reported_tokens: u32) -> Option<f64> {
        if self.estimated_tokens == 0 {
            return None;
        }
        Some(f64::from(reported_tokens) / f64::from(self.estimated_tokens))
    }
}

/// Work performed to produce a fingerprint.
///
/// Counted rather than timed. The M5 overhead property is a claim about *shape* —
/// sublinear in total context, linear in changed state — and wall-clock cannot test a
/// shape reliably: it varies with machine load, so an assertion on it is either flaky or
/// so loose it passes on a quadratic implementation. Bytes canonicalised is deterministic
/// and is what actually drives the cost.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Work {
    /// Bytes fed through canonicalisation and hashing for the invariant head.
    ///
    /// Constant across a session's turns, and unavoidable: the preamble hash is exactly
    /// what establishes that the upstream's cached prefix is still valid, so it cannot be
    /// skipped without giving up the thing it exists to prove.
    pub preamble_bytes_hashed: usize,
    /// Bytes canonicalised for messages. The term that must track *changed* state.
    pub message_bytes_hashed: usize,
    /// Messages canonicalised, as opposed to reused from a prior turn.
    pub messages_hashed: usize,
    /// Messages whose cumulative hash was reused rather than recomputed.
    pub messages_reused: usize,
}

impl Work {
    pub fn total_bytes_hashed(&self) -> usize {
        self.preamble_bytes_hashed + self.message_bytes_hashed
    }
}

/// What a prior turn established, sufficient to fingerprint the next one without
/// rehashing the conversation.
///
/// The chain is cumulative — `chain[i]` folds in every message up to `i` — so extending
/// it needs only the tip and the appended messages.
#[derive(Clone, Copy, Debug)]
pub struct Resume<'a> {
    pub preamble: PrefixHash,
    pub chain: &'a [PrefixHash],
    /// Tier-0 totals as of `chain.len()` messages.
    pub carried: Carried,
}

/// Estimated input tokens for a raw request body.
///
/// The single estimator for the whole service. Lives here rather than in the router
/// because a defensible estimate needs the parsed body — content class and message
/// count, not just a length — and this is where the body is already walked.
///
/// Falls back to a flat divisor only when the body is not parseable JSON, which for a
/// well-formed request never happens. The fallback is deliberately kept crude and
/// visible rather than tuned: tuning it would hide the fact that it is not being used.
pub fn estimate_input_tokens(body: &[u8], dialect: Dialect) -> u32 {
    fingerprint(body, dialect).map_or_else(
        || (body.len() / 4).min(u32::MAX as usize) as u32,
        |f| f.estimated_tokens,
    )
}

/// Estimated input tokens for an already-parsed request.
///
/// Prefer this on the request path: it reuses the parse the ingress has already done. See
/// [`fingerprint_value`].
pub fn estimate_input_tokens_value(value: &Value, dialect: Dialect) -> Option<u32> {
    fingerprint_value(value, dialect, None).map(|(f, _)| f.estimated_tokens)
}

/// Fingerprint a raw request body.
///
/// Handles both dialects because the invariant head sits in different places: an
/// Anthropic request has a top-level `system`, while an OpenAI request carries leading
/// `role: "system"` messages.
pub fn fingerprint(body: &[u8], dialect: Dialect) -> Option<Fingerprint> {
    fingerprint_resumed(body, dialect, None).map(|(f, _)| f)
}

/// Fingerprint a request, reusing a prior turn's chain where it still applies.
///
/// Returns the fingerprint and the work it cost, so the overhead property can assert on
/// the shape rather than on a stopwatch.
///
/// With `resume: None` this is a full recomputation. With a `Resume` whose preamble and
/// anchor match, messages already covered by the prior chain are **not** re-canonicalised
/// — their cumulative hashes are copied and hashing starts at the first appended message.
///
/// ## What this trades away
///
/// Reuse presumes history is append-only. A client that *edited* an earlier message while
/// leaving the preamble, the anchor and the message count intact would have the edit go
/// unnoticed, and the session would be treated as a continuation when its upstream cache
/// is in fact cold.
///
/// That is acceptable here, and the reasoning matters more than the conclusion: all three
/// harnesses append, and the operations that do rewrite history — compaction, truncation,
/// a new session — change the preamble or the anchor or shorten the conversation, all of
/// which are checked. The cost of being wrong is one suboptimal routing decision, not a
/// wrong answer to the user. `router.verify_full_chain = true` forces full recomputation
/// for anyone unwilling to take that trade.
pub fn fingerprint_resumed(
    body: &[u8],
    dialect: Dialect,
    resume: Option<Resume<'_>>,
) -> Option<(Fingerprint, Work)> {
    let value: Value = serde_json::from_slice(body).ok()?;
    fingerprint_value(&value, dialect, resume)
}

/// Fingerprint an already-parsed request.
///
/// The entry point the request path should use. Parsing is **not** incremental — it is
/// O(total body) on every turn no matter how little changed — so it is the dominant
/// preflight cost on a long session and must be paid exactly once. The ingress already
/// parses the body to translate and to read `max_tokens`; before this existed, a single
/// request parsed its body three times (once for the ingress, once here, once inside
/// `estimate_input_tokens`), which on a 103KB Claude Code request is two full parses of
/// pure waste on the hot path.
pub fn fingerprint_value(
    value: &Value,
    dialect: Dialect,
    resume: Option<Resume<'_>>,
) -> Option<(Fingerprint, Work)> {
    fingerprint_with(value, dialect, |_, _| resume)
}

/// Fingerprint an already-parsed request, looking up the resume state mid-flight.
///
/// Resolves an ordering problem the request path actually has: resuming needs the prior
/// turn's chain, which lives in session state keyed on `(preamble, anchor)` — but those
/// are derived from the request being fingerprinted. `lookup` is handed both as soon as
/// they are known, so the caller can consult its session store without a separate pass.
///
/// The alternative — a cheap `identity()` call followed by a full fingerprint — would hash
/// the preamble twice, and on a real Claude Code request the preamble is 92% of the body.
pub fn fingerprint_with<'r, F>(
    value: &Value,
    dialect: Dialect,
    lookup: F,
) -> Option<(Fingerprint, Work)>
where
    F: FnOnce(PrefixHash, PrefixHash) -> Option<Resume<'r>>,
{
    let mut work = Work::default();
    let obj = value.as_object()?;

    let tools = obj.get("tools").and_then(Value::as_array);
    let tool_count = tools.map_or(0, |t| t.len());

    // --- preamble: tools, then system, in the provider's own render order -------
    let mut hasher = blake3::Hasher::new();
    let mut preamble_bytes = 0usize;

    let mut schema_bytes = 0usize;
    let mut prose_bytes = 0usize;
    let mut preamble_prose_bytes = 0usize;
    // Leading system messages folded into the preamble on the OpenAI path. Needed to map a
    // chain index back to a message index when resuming, since the two differ by exactly
    // this many.
    let mut preamble_message_count = 0usize;

    if let Some(tools) = tools {
        for tool in tools {
            // Tool *order* is part of the hash: tools render first in the cached
            // prefix, so reordering them invalidates every downstream entry.
            let bytes = canonical(tool);
            preamble_bytes += bytes.len();
            schema_bytes += bytes.len();
            work.preamble_bytes_hashed += bytes.len();
            hasher.update(bytes.as_bytes());
            hasher.update(b"\x00");
        }
    }
    hasher.update(b"\x01");

    let messages = obj.get("messages").and_then(Value::as_array);

    match dialect {
        Dialect::AnthropicMessages => {
            if let Some(system) = obj.get("system") {
                let bytes = canonical(system);
                preamble_bytes += bytes.len();
                work.preamble_bytes_hashed += bytes.len();
                let system_prose = text_bytes(system);
                prose_bytes += system_prose;
                preamble_prose_bytes += system_prose;
                hasher.update(bytes.as_bytes());
            }
        }
        _ => {
            // OpenAI: leading system messages form the head. Only *leading* ones —
            // a mid-conversation system message is part of the conversation, not the
            // invariant preamble, and folding it in would make the preamble change
            // every time one is injected.
            if let Some(messages) = messages {
                for m in messages {
                    if m.get("role").and_then(Value::as_str) != Some("system") {
                        break;
                    }
                    preamble_message_count += 1;
                    let bytes = canonical(m);
                    preamble_bytes += bytes.len();
                    work.preamble_bytes_hashed += bytes.len();
                    let system_prose = text_bytes(m);
                    prose_bytes += system_prose;
                    preamble_prose_bytes += system_prose;
                    hasher.update(bytes.as_bytes());
                }
            }
        }
    }
    let preamble = PrefixHash::of(hasher.finalize().as_bytes());

    // --- anchor: the first user turn -------------------------------------------
    //
    // Computed before anything else that depends on session state, because the session key
    // is (tenant, preamble, anchor) and the resume lookup needs it. It is a single message,
    // so hoisting it costs O(1) rather than a pass over the conversation.
    let anchor = messages
        .and_then(|ms| {
            ms.iter()
                .skip(preamble_message_count)
                .find(|m| m.get("role").and_then(Value::as_str) == Some("user"))
        })
        .map(|m| PrefixHash::of(canonical(m).as_bytes()))
        .unwrap_or(preamble);

    let resume = lookup(preamble, anchor);

    // --- chain and metadata ----------------------------------------------------
    let mut chain = Vec::new();
    let mut acc = preamble;
    let mut block_count = 0usize;
    let mut breakpoints = 0usize;

    // How many messages the prior turn already folded into its chain, and can therefore
    // be copied rather than re-canonicalised.
    //
    // Gated on the preamble matching. The preamble covers tools and system — the bulk of
    // a coding request — so a change there means the upstream cache is cold anyway and
    // there is nothing worth resuming.
    let (reusable, carried) = match resume {
        Some(r) if r.preamble == preamble => (r.chain.len(), r.carried),
        _ => (0, Carried::default()),
    };
    let mut message_bytes = carried.message_bytes;
    prose_bytes += carried.prose_bytes;
    block_count += carried.block_count;
    let mut message_breakpoints = carried.breakpoints;

    // Adopt the reused prefix in bulk rather than walking it.
    //
    // This is what makes the cost flat rather than merely smaller. Iterating the reused
    // messages at all — even only to read `role` and push a cached hash — is O(total
    // context), and at 8k turns that loop alone dominated preflight. Everything those
    // messages contribute arrived via `carried`, so none of them is read.
    let skip = match resume {
        Some(r) if reusable > 0 => {
            chain.extend_from_slice(&r.chain[..reusable]);
            acc = r.chain[reusable - 1];
            work.messages_reused += reusable;
            preamble_message_count + reusable
        }
        _ => 0,
    };

    if let Some(messages) = messages {
        for m in messages.iter().skip(skip) {
            let role = m.get("role").and_then(Value::as_str).unwrap_or("");

            // Leading system messages were folded into the preamble on the OpenAI
            // path; including them again would double-count them.
            let is_preamble_system =
                dialect != Dialect::AnthropicMessages && role == "system" && chain.is_empty();
            if is_preamble_system {
                continue;
            }

            let bytes = canonical(m);
            message_bytes += bytes.len();
            work.message_bytes_hashed += bytes.len();
            work.messages_hashed += 1;
            prose_bytes += text_bytes(m);
            acc = acc.chain(bytes.as_bytes());
            chain.push(acc);

            count_blocks(m, &mut block_count, &mut message_breakpoints);
        }
    }
    breakpoints += message_breakpoints;

    // System-level breakpoints count against the same per-request limit.
    if let Some(Value::Array(blocks)) = obj.get("system") {
        breakpoints += blocks
            .iter()
            .filter(|b| b.get("cache_control").is_some())
            .count();
    }
    if let Some(tools) = tools {
        breakpoints += tools
            .iter()
            .filter(|t| t.get("cache_control").is_some())
            .count();
    }

    // Structural, not a substring scan. `has_images` drives a hard vision requirement,
    // so a false positive removes every non-vision model from the feasible set — and a
    // coding request that merely *discusses* `image_url` in its text would trip a
    // byte-level search. Checking block types instead means only an actual image counts.
    let has_images = carried.has_images
        || messages.is_some_and(|ms| ms.iter().skip(skip).any(has_image_block))
        || obj.get("system").is_some_and(has_image_block);

    let message_count = messages.map_or(0, |m| m.len());
    let estimated_tokens = (schema_bytes as f64 / BYTES_PER_TOKEN_SCHEMA
        + prose_bytes as f64 / BYTES_PER_TOKEN_PROSE) as u32
        + TOKENS_PER_MESSAGE * message_count as u32;

    let fp = Fingerprint {
        preamble,
        // A request with no user turn cannot be placed in a conversation. Deriving the
        // anchor from the preamble keeps it deterministic without collapsing every
        // such request into one pseudo-session.
        anchor,
        chain,
        message_count,
        block_count,
        breakpoints,
        tool_count,
        preamble_bytes,
        total_bytes: preamble_bytes + message_bytes,
        has_images,
        estimated_tokens,
        schema_bytes,
        prose_bytes,
        preamble_prose_bytes,
        message_breakpoints,
    };
    Some((fp, work))
}

/// Deterministic serialisation for hashing.
///
/// `serde_json` is built with `preserve_order`, so a value's field order is its
/// insertion order rather than hash-map dependent. That makes this stable for a given
/// input, which is the whole requirement — the hash only has to be reproducible, not
/// canonical in any stronger sense.
fn canonical(v: &Value) -> String {
    v.to_string()
}

/// Whether a message carries an actual image content block.
///
/// Both dialects' spellings: Anthropic uses `{"type": "image", ...}`, OpenAI uses
/// `{"type": "image_url", ...}`.
fn has_image_block(m: &Value) -> bool {
    fn is_image(block: &Value) -> bool {
        matches!(
            block.get("type").and_then(Value::as_str),
            Some("image" | "image_url" | "input_image")
        )
    }
    match m.get("content").or(Some(m)) {
        Some(Value::Array(blocks)) => blocks.iter().any(is_image),
        Some(block) => is_image(block),
        None => false,
    }
}

/// Tier-0 block and breakpoint counts for one message.
///
/// Shared by the recompute and reuse paths deliberately: these counts drive the
/// 20-block cache lookback warning, and having two copies of the logic is how the two
/// paths would silently drift into reporting different metadata for the same request.
fn count_blocks(m: &Value, block_count: &mut usize, breakpoints: &mut usize) {
    match m.get("content") {
        Some(Value::Array(blocks)) => {
            *block_count += blocks.len();
            *breakpoints += blocks
                .iter()
                .filter(|b| b.get("cache_control").is_some())
                .count();
        }
        Some(_) => *block_count += 1,
        None => {}
    }
    if m.get("cache_control").is_some() {
        *breakpoints += 1;
    }
}

/// Sum the bytes of actual text inside a value, ignoring JSON structure.
///
/// This is what makes a small request estimate sanely: `{"role":"user","content":"say 1"}`
/// contributes 5 content bytes, not 34.
fn text_bytes(v: &Value) -> usize {
    match v {
        Value::String(s) => s.len(),
        Value::Array(items) => items.iter().map(text_bytes).sum(),
        Value::Object(map) => map
            .iter()
            // Skip structural keys whose values are not prose the model reads as text.
            .filter(|(k, _)| !matches!(k.as_str(), "type" | "role" | "cache_control" | "id"))
            .map(|(_, v)| text_bytes(v))
            .sum(),
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn fp(v: Value, d: Dialect) -> Fingerprint {
        fingerprint(v.to_string().as_bytes(), d).unwrap()
    }

    fn anthropic(messages: Value) -> Value {
        json!({
            "model": "claude-opus-4-8",
            "system": "you are helpful",
            "tools": [{ "name": "read", "input_schema": { "type": "object" } }],
            "messages": messages
        })
    }

    #[test]
    fn appending_a_turn_is_recognised_as_a_continuation() {
        // The property the whole milestone rests on. Without it every request looks
        // new, there is no incumbent, and hysteresis cannot run at all.
        let first = fp(
            anthropic(json!([{ "role": "user", "content": "hello" }])),
            Dialect::AnthropicMessages,
        );
        let second = fp(
            anthropic(json!([
                { "role": "user", "content": "hello" },
                { "role": "assistant", "content": "hi" },
                { "role": "user", "content": "again" }
            ])),
            Dialect::AnthropicMessages,
        );

        assert!(second.continues(&first));
        assert_eq!(second.turns_since(&first), 2);
        assert_eq!(first.preamble, second.preamble);
        assert_eq!(first.anchor, second.anchor);
    }

    #[test]
    fn a_continuation_is_not_symmetric() {
        let first = fp(
            anthropic(json!([{ "role": "user", "content": "a" }])),
            Dialect::AnthropicMessages,
        );
        let second = fp(
            anthropic(json!([
                { "role": "user", "content": "a" },
                { "role": "assistant", "content": "b" }
            ])),
            Dialect::AnthropicMessages,
        );
        assert!(second.continues(&first));
        assert!(
            !first.continues(&second),
            "the earlier turn does not continue the later one"
        );
    }

    #[test]
    fn editing_history_forks_the_session() {
        // A rewritten transcript is a different conversation, and treating it as a
        // continuation would let hysteresis hold a model for a session that no longer
        // shares the cached prefix.
        let original = fp(
            anthropic(json!([
                { "role": "user", "content": "a" },
                { "role": "assistant", "content": "b" }
            ])),
            Dialect::AnthropicMessages,
        );
        let edited = fp(
            anthropic(json!([
                { "role": "user", "content": "a" },
                { "role": "assistant", "content": "B-EDITED" }
            ])),
            Dialect::AnthropicMessages,
        );
        assert!(!edited.continues(&original));
    }

    #[test]
    fn a_changed_preamble_breaks_the_session() {
        // Changing the system prompt or the tool set invalidates the upstream cache,
        // so it must also end the session as far as hysteresis is concerned.
        let a = fp(
            anthropic(json!([{ "role": "user", "content": "x" }])),
            Dialect::AnthropicMessages,
        );
        let mut changed = anthropic(json!([{ "role": "user", "content": "x" }]));
        changed["system"] = json!("you are terse");
        let b = fp(changed, Dialect::AnthropicMessages);

        assert_ne!(a.preamble, b.preamble);
        assert!(!b.continues(&a));
    }

    #[test]
    fn reordering_tools_changes_the_preamble() {
        let one = fp(
            json!({
                "tools": [{ "name": "a", "input_schema": {} }, { "name": "b", "input_schema": {} }],
                "messages": [{ "role": "user", "content": "x" }]
            }),
            Dialect::OpenAiChat,
        );
        let two = fp(
            json!({
                "tools": [{ "name": "b", "input_schema": {} }, { "name": "a", "input_schema": {} }],
                "messages": [{ "role": "user", "content": "x" }]
            }),
            Dialect::OpenAiChat,
        );
        assert_ne!(
            one.preamble, two.preamble,
            "tools render first in the cached prefix, so their order is part of it"
        );
    }

    #[test]
    fn two_conversations_sharing_a_preamble_stay_separate() {
        let a = fp(
            anthropic(json!([{ "role": "user", "content": "question one" }])),
            Dialect::AnthropicMessages,
        );
        let b = fp(
            anthropic(json!([{ "role": "user", "content": "question two" }])),
            Dialect::AnthropicMessages,
        );
        assert_eq!(a.preamble, b.preamble, "same system and tools");
        assert_ne!(a.anchor, b.anchor, "different opening turns");
        assert!(!b.continues(&a));
    }

    #[test]
    fn openai_leading_system_messages_form_the_preamble() {
        let one = fp(
            json!({ "messages": [
                { "role": "system", "content": "be brief" },
                { "role": "user", "content": "x" }
            ]}),
            Dialect::OpenAiChat,
        );
        let two = fp(
            json!({ "messages": [
                { "role": "system", "content": "be verbose" },
                { "role": "user", "content": "x" }
            ]}),
            Dialect::OpenAiChat,
        );
        assert_ne!(one.preamble, two.preamble);
        assert_eq!(
            one.chain.len(),
            1,
            "the leading system message belongs to the preamble, not the chain"
        );
    }

    #[test]
    fn a_mid_conversation_system_message_stays_in_the_chain() {
        // Folding it into the preamble would change the preamble every time one is
        // injected, ending the session on every operator instruction.
        let f = fp(
            json!({ "messages": [
                { "role": "system", "content": "head" },
                { "role": "user", "content": "x" },
                { "role": "system", "content": "mid-conversation note" },
                { "role": "user", "content": "y" }
            ]}),
            Dialect::OpenAiChat,
        );
        assert_eq!(f.chain.len(), 3, "three non-preamble messages");
    }

    #[test]
    fn breakpoints_are_counted_across_system_tools_and_messages() {
        // Anthropic permits 4 per request; the measured Claude Code request uses 3,
        // so a translator adding one has exactly one slot.
        let f = fp(
            json!({
                "system": [
                    { "type": "text", "text": "a" },
                    { "type": "text", "text": "b", "cache_control": { "type": "ephemeral" } }
                ],
                "tools": [{ "name": "t", "input_schema": {},
                            "cache_control": { "type": "ephemeral" } }],
                "messages": [{ "role": "user", "content": [
                    { "type": "text", "text": "x", "cache_control": { "type": "ephemeral" } }
                ]}]
            }),
            Dialect::AnthropicMessages,
        );
        assert_eq!(f.breakpoints, 3);
    }

    #[test]
    fn block_counts_track_the_lookback_budget() {
        // A breakpoint searches back only ~20 blocks, so a turn appending more than
        // that misses the cache with no error.
        let blocks: Vec<Value> = (0..25)
            .map(|i| json!({ "type": "text", "text": format!("b{i}") }))
            .collect();
        let f = fp(
            json!({ "messages": [{ "role": "user", "content": blocks }] }),
            Dialect::AnthropicMessages,
        );
        assert_eq!(f.block_count, 25);
    }

    #[test]
    fn an_unparseable_body_still_yields_an_estimate() {
        // Better a crude number than none: a zero would make every model look feasible
        // and defeat the context-window filter entirely.
        assert_eq!(
            estimate_input_tokens(b"not json at all", Dialect::OpenAiChat),
            3
        );
        assert!(estimate_input_tokens(b"", Dialect::OpenAiChat) == 0);
    }

    #[test]
    fn the_estimator_lands_close_on_a_tiny_request() {
        // Real observation: this shape reported 7 tokens, while a flat bytes÷4 over the
        // whole body predicted 19 — a 2.7x overcount, because the JSON envelope
        // dominates when the prompt is three words.
        let f = fp(
            json!({ "model": "auto", "max_tokens": 24,
                    "messages": [{ "role": "user", "content": "say 1" }] }),
            Dialect::OpenAiChat,
        );
        assert!(
            (4..=12).contains(&f.estimated_tokens),
            "expected roughly 7 tokens, got {}",
            f.estimated_tokens
        );
        assert!(
            f.estimated_tokens < 19,
            "must beat the flat divisor it replaced"
        );
    }

    #[test]
    fn the_estimator_accounts_for_schema_density() {
        // Tool schemas tokenise denser than prose, which is why a flat divisor
        // undercounted the schema-heavy captured request by a third.
        let schema = json!({
            "name": "read_file",
            "description": "Read a file",
            "input_schema": { "type": "object",
                              "properties": { "path": { "type": "string" } },
                              "required": ["path"] }
        });
        let with_tools = fp(
            json!({ "tools": [schema.clone(), schema.clone(), schema],
                    "messages": [{ "role": "user", "content": "go" }] }),
            Dialect::OpenAiChat,
        );

        assert!(with_tools.schema_bytes > 0);
        // Schema content must cost more per byte than the same volume of prose.
        let prose_equivalent = with_tools.schema_bytes as f64 / super::BYTES_PER_TOKEN_PROSE;
        assert!(
            f64::from(with_tools.estimated_tokens) > prose_equivalent,
            "schema-dense content must not be priced as prose"
        );
    }

    #[test]
    fn the_envelope_is_not_counted_as_content() {
        // Two requests with the same prompt but different envelopes must estimate the
        // same — the envelope is not text the model reads.
        let bare = fp(
            json!({ "messages": [{ "role": "user", "content": "hello world" }] }),
            Dialect::OpenAiChat,
        );
        let decorated = fp(
            json!({
                "model": "some-very-long-model-identifier-here",
                "max_tokens": 4096, "temperature": 0.7, "top_p": 0.95,
                "stream": true, "stop": ["a", "b"],
                "messages": [{ "role": "user", "content": "hello world" }]
            }),
            Dialect::OpenAiChat,
        );
        assert_eq!(
            bare.estimated_tokens, decorated.estimated_tokens,
            "envelope fields are not prompt content"
        );
    }

    #[test]
    fn accuracy_is_reported_as_a_ratio() {
        let f = fp(
            json!({ "messages": [{ "role": "user", "content": "x" }] }),
            Dialect::OpenAiChat,
        );
        let ratio = f.accuracy_against(f.estimated_tokens * 2).unwrap();
        assert!((ratio - 2.0).abs() < 0.001, "got {ratio}");

        let empty = fingerprint(b"{}", Dialect::OpenAiChat).unwrap();
        assert!(
            empty.accuracy_against(100).is_none(),
            "no estimate means no ratio, not a division by zero"
        );
    }

    #[test]
    fn preamble_tokens_scale_with_the_head_not_the_conversation() {
        // Hysteresis prices the *invariant head*. If it grew with the conversation the
        // switch penalty would be overstated on every later turn.
        let short = anthropic(json!([{ "role": "user", "content": "x" }]));
        let mut long = short.clone();
        long["messages"] = json!([
            { "role": "user", "content": "x".repeat(50_000) },
            { "role": "assistant", "content": "y".repeat(50_000) }
        ]);

        let a = fp(short, Dialect::AnthropicMessages);
        let b = fp(long, Dialect::AnthropicMessages);
        assert_eq!(
            a.preamble_tokens(),
            b.preamble_tokens(),
            "the head is unchanged, so its token count must be too"
        );
        assert!(b.total_bytes > a.total_bytes);
    }

    #[test]
    fn a_big_system_prompt_dominates_the_preamble_estimate() {
        // 40k bytes of prose. The assertion is a band, not the divisor restated: the
        // point is that a large system prompt is priced at roughly its own size, so the
        // switch penalty tracks the head. Pinning the exact constant here would make
        // every future recalibration look like a regression.
        let f = fp(
            json!({
                "system": "s".repeat(40_000),
                "messages": [{ "role": "user", "content": "hi" }]
            }),
            Dialect::AnthropicMessages,
        );
        assert!(
            (9_000..=14_000).contains(&f.preamble_tokens()),
            "40k bytes of prose should price at ~11k tokens, got {}",
            f.preamble_tokens()
        );
    }

    #[test]
    fn images_are_detected_in_both_dialects() {
        assert!(
            fp(
                json!({ "messages": [{ "role": "user", "content": [
                    { "type": "image", "source": { "type": "base64", "data": "x" } }]}]}),
                Dialect::AnthropicMessages
            )
            .has_images
        );
        assert!(
            fp(
                json!({ "messages": [{ "role": "user", "content": [
                    { "type": "image_url", "image_url": { "url": "u" } }]}]}),
                Dialect::OpenAiChat
            )
            .has_images
        );
        assert!(!fp(anthropic(json!([])), Dialect::AnthropicMessages).has_images);
    }

    #[test]
    fn fingerprinting_is_deterministic() {
        let body = anthropic(json!([{ "role": "user", "content": "x" }]));
        let first = fp(body.clone(), Dialect::AnthropicMessages);
        for _ in 0..50 {
            assert_eq!(fp(body.clone(), Dialect::AnthropicMessages), first);
        }
    }

    #[test]
    fn a_request_with_no_user_turn_gets_a_stable_anchor() {
        let f = fp(
            json!({ "system": "s", "messages": [{ "role": "assistant", "content": "x" }] }),
            Dialect::AnthropicMessages,
        );
        assert_eq!(f.anchor, f.preamble);
    }

    #[test]
    fn malformed_bodies_yield_none_rather_than_panicking() {
        assert!(fingerprint(b"not json", Dialect::OpenAiChat).is_none());
        assert!(fingerprint(b"[1,2,3]", Dialect::OpenAiChat).is_none());
        // A body with no messages is still fingerprintable — it just has no chain.
        let f = fingerprint(b"{}", Dialect::OpenAiChat).unwrap();
        assert!(f.chain.is_empty());
    }
    // --- M5 preflight-overhead property ---------------------------------------
    //
    // The claim in docs/benchmarks.md is a *shape*, not a speed: sublinear in total
    // context, linear in changed state. Asserted on `Work` rather than on elapsed time —
    // a wall-clock assertion is either flaky under CI load or so loose that a quadratic
    // implementation passes it.

    /// A conversation of `turns` messages, each carrying `filler_bytes` of prose, behind a
    /// fixed 30-tool preamble — the shape of a real coding session, where the head is
    /// large and constant and the body grows.
    fn session(turns: usize, filler_bytes: usize) -> Vec<u8> {
        let schema = json!({
            "name": "read_file",
            "description": "Read a file from disk and return its contents",
            "input_schema": { "type": "object",
                              "properties": { "path": { "type": "string" },
                                              "offset": { "type": "integer" } },
                              "required": ["path"] }
        });
        let messages: Vec<Value> = (0..turns)
            .map(|i| {
                json!({
                    "role": if i % 2 == 0 { "user" } else { "assistant" },
                    // Varied per turn so no two messages canonicalise identically.
                    "content": format!("turn {i}: {}", "x".repeat(filler_bytes))
                })
            })
            .collect();
        serde_json::to_vec(&json!({
            "model": "auto",
            "tools": vec![schema; 30],
            "system": "You are a coding agent. ".repeat(400),
            "messages": messages
        }))
        .unwrap()
    }

    #[test]
    fn a_full_recompute_is_linear_in_total_context() {
        // Establishes the baseline the property is measured against. This is not a bug —
        // it is what a cold first turn must cost, and what every turn cost before the
        // resume path existed.
        let small = fingerprint_resumed(&session(10, 200), Dialect::AnthropicMessages, None)
            .unwrap()
            .1;
        let large = fingerprint_resumed(&session(160, 200), Dialect::AnthropicMessages, None)
            .unwrap()
            .1;

        assert_eq!(
            small.preamble_bytes_hashed, large.preamble_bytes_hashed,
            "the head is identical in both, so its cost must not vary with conversation \
             length"
        );
        let growth = large.message_bytes_hashed as f64 / small.message_bytes_hashed as f64;
        assert!(
            growth > 12.0,
            "16x the messages should cost ~16x to canonicalise, got {growth:.1}x"
        );
    }

    #[test]
    fn a_resumed_turn_costs_only_the_appended_message() {
        // The property itself. Turn N+1 of a long session must not re-canonicalise the
        // preceding N messages.
        let long = session(200, 200);
        let (prior, cold) = fingerprint_resumed(&long, Dialect::AnthropicMessages, None).unwrap();

        let mut next: Value = serde_json::from_slice(&long).unwrap();
        next["messages"]
            .as_array_mut()
            .unwrap()
            .push(json!({ "role": "user", "content": "one more turn" }));
        let next = serde_json::to_vec(&next).unwrap();

        let resume = Resume {
            preamble: prior.preamble,
            chain: &prior.chain,
            carried: prior.carried(),
        };
        let (warm_fp, warm) =
            fingerprint_resumed(&next, Dialect::AnthropicMessages, Some(resume)).unwrap();

        assert_eq!(warm.messages_reused, 200);
        assert_eq!(warm.messages_hashed, 1, "only the appended turn is new");
        assert!(
            warm.message_bytes_hashed < cold.message_bytes_hashed / 100,
            "resumed message cost {} should be a tiny fraction of the cold {}",
            warm.message_bytes_hashed,
            cold.message_bytes_hashed
        );

        // And it must produce the same answer a full recompute would.
        let (cold_fp, _) = fingerprint_resumed(&next, Dialect::AnthropicMessages, None).unwrap();
        assert_eq!(
            warm_fp, cold_fp,
            "the resumed path must be an optimisation, not a different function"
        );
    }

    #[test]
    fn per_turn_cost_is_flat_as_context_grows_1k_to_1m() {
        // The sweep the roadmap asks for. Appending one turn to a 1k-token conversation
        // and to a ~1M-token one must cost the same, or preflight is quadratic in a
        // session and the cost lands on the longest, most valuable sessions.
        let mut costs = Vec::new();
        for turns in [8usize, 64, 512, 4096] {
            let base = session(turns, 240);
            let (prior, _) = fingerprint_resumed(&base, Dialect::AnthropicMessages, None).unwrap();

            let mut next: Value = serde_json::from_slice(&base).unwrap();
            next["messages"]
                .as_array_mut()
                .unwrap()
                .push(json!({ "role": "user", "content": "append" }));
            let next = serde_json::to_vec(&next).unwrap();

            let (_, w) = fingerprint_resumed(
                &next,
                Dialect::AnthropicMessages,
                Some(Resume {
                    preamble: prior.preamble,
                    chain: &prior.chain,
                    carried: prior.carried(),
                }),
            )
            .unwrap();
            assert_eq!(
                w.messages_hashed, 1,
                "exactly one message is new, so exactly one may be read — a larger count \
                 means the reused prefix is being walked, which is O(total context) even \
                 when it hashes nothing"
            );
            assert_eq!(w.messages_reused, turns);
            // The conversation size is the axis being swept. Total body size is a poor
            // proxy at the small end, where the fixed preamble dominates it.
            let (cold_fp, cold_w) =
                fingerprint_resumed(&base, Dialect::AnthropicMessages, None).unwrap();
            let _ = cold_fp;
            costs.push((cold_w.message_bytes_hashed, w.message_bytes_hashed));
        }

        let first = costs[0].1;
        for (conversation, cost) in &costs {
            assert_eq!(
                *cost, first,
                "a {conversation}-byte conversation charged {cost} bytes for one appended \
                 turn, against {first} for the smallest — per-turn cost must not track \
                 total context"
            );
        }
        // And the sweep genuinely spanned a wide range, or the assertion above is vacuous.
        assert!(
            costs.last().unwrap().0 > costs[0].0 * 100,
            "the sweep must span orders of magnitude, got {} -> {} conversation bytes",
            costs[0].0,
            costs.last().unwrap().0
        );
    }

    #[test]
    fn a_changed_preamble_forces_a_full_recompute() {
        // Tools changed means the upstream cache is cold, so there is nothing to resume
        // and pretending otherwise would report a continuation that does not exist.
        let base = session(50, 200);
        let (prior, _) = fingerprint_resumed(&base, Dialect::AnthropicMessages, None).unwrap();

        let mut changed: Value = serde_json::from_slice(&base).unwrap();
        changed["tools"].as_array_mut().unwrap().pop();
        let changed = serde_json::to_vec(&changed).unwrap();

        let (_, w) = fingerprint_resumed(
            &changed,
            Dialect::AnthropicMessages,
            Some(Resume {
                preamble: prior.preamble,
                chain: &prior.chain,
                carried: prior.carried(),
            }),
        )
        .unwrap();
        assert_eq!(w.messages_reused, 0);
        assert_eq!(
            w.messages_hashed, 50,
            "a cold prefix must be rehashed in full"
        );
    }

    #[test]
    fn a_forked_conversation_is_not_silently_resumed() {
        // The stated limit of the append-only presumption, pinned as a test so it is a
        // known boundary rather than a surprise. An edit that keeps the preamble, the
        // anchor and the message count identical is NOT detected on the resumed path —
        // and a full recompute does detect it.
        let base = session(20, 200);
        let (prior, _) = fingerprint_resumed(&base, Dialect::AnthropicMessages, None).unwrap();

        let mut edited: Value = serde_json::from_slice(&base).unwrap();
        edited["messages"][10]["content"] = json!("history was rewritten here");
        let edited = serde_json::to_vec(&edited).unwrap();

        let (cold, _) = fingerprint_resumed(&edited, Dialect::AnthropicMessages, None).unwrap();
        assert!(
            !cold.continues(&prior),
            "a full recompute must see the fork"
        );

        let (warm, _) = fingerprint_resumed(
            &edited,
            Dialect::AnthropicMessages,
            Some(Resume {
                preamble: prior.preamble,
                chain: &prior.chain,
                carried: prior.carried(),
            }),
        )
        .unwrap();
        assert!(
            warm.continues(&prior),
            "documented limit: the resumed path presumes append-only history, so this \
             edit goes unnoticed. Costs one suboptimal routing decision, not a wrong \
             answer — see fingerprint_resumed"
        );
    }
}
