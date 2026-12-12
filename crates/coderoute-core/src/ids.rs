//! Identifier newtypes.
//!
//! These are newtypes rather than bare `String`s specifically so that a
//! [`TenantId`] cannot be silently omitted from, or transposed within, a cache
//! or session key. The compiler is the enforcement mechanism for tenant
//! isolation.

use std::fmt;

use serde::{Deserialize, Serialize};

macro_rules! string_id {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct $name(String);

        impl $name {
            pub fn new(s: impl Into<String>) -> Self {
                Self(s.into())
            }

            pub fn as_str(&self) -> &str {
                &self.0
            }

            pub fn into_inner(self) -> String {
                self.0
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(&self.0)
            }
        }

        impl fmt::Debug for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, concat!(stringify!($name), "({:?})"), self.0)
            }
        }

        impl From<&str> for $name {
            fn from(s: &str) -> Self {
                Self(s.to_owned())
            }
        }

        impl From<String> for $name {
            fn from(s: String) -> Self {
                Self(s)
            }
        }
    };
}

string_id! {
    /// Owner of a request. Present in every cache, session, and trace key.
    TenantId
}

string_id! {
    /// A model as coderoute names it internally, e.g. `openrouter:anthropic/claude-opus-4-8`.
    ///
    /// Distinct from the alias a client asked for (`auto`, `claude-opus-4-8`),
    /// which is resolved through the catalog.
    ModelId
}

string_id! {
    /// One inbound HTTP request. Ties a trace row to its response.
    RequestId
}

impl TenantId {
    /// The tenant used when running single-tenant (local, eval rig).
    pub fn local() -> Self {
        Self::new("local")
    }
}

impl RequestId {
    pub fn generate() -> Self {
        Self(uuid::Uuid::new_v4().to_string())
    }
}

/// A blake3 hash of a canonicalised byte span, rendered lowercase hex.
///
/// Used for exact-identity comparisons: prompt prefixes, tool schemas, system
/// blocks, file contents.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PrefixHash(#[serde(with = "hex_bytes")] [u8; 32]);

impl PrefixHash {
    pub fn of(bytes: &[u8]) -> Self {
        Self(*blake3::hash(bytes).as_bytes())
    }

    /// Chain this hash with the next span, yielding the hash of the extended
    /// prefix.
    ///
    /// A conversation grows strictly by appending, so chaining lets us identify
    /// a session by longest-common-prefix against previously seen requests
    /// without re-hashing the whole transcript on every turn.
    pub fn chain(self, next: &[u8]) -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(&self.0);
        hasher.update(next);
        Self(*hasher.finalize().as_bytes())
    }

    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Reconstruct from raw bytes.
    ///
    /// For deserialising a packed chain out of shared session state. Not a hashing operation —
    /// the bytes must already be a hash — so it is deliberately named to make a caller that
    /// meant `of` notice.
    pub fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    pub fn to_hex(self) -> String {
        hex_encode(&self.0)
    }
}

impl fmt::Display for PrefixHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

impl fmt::Debug for PrefixHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Short form; full hashes make traces unreadable.
        write!(f, "PrefixHash({})", &self.to_hex()[..16])
    }
}

/// Identity of a logical agent session.
///
/// No harness sends a session identifier, so we derive one: the tenant, plus a
/// hash over the parts of the request that stay stable across a conversation
/// (system blocks and tool schemas), plus the root of the message prefix chain.
/// Two consecutive turns of the same Claude Code or Codex session land on the
/// same key; two unrelated conversations do not.
#[derive(Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SessionKey {
    pub tenant: TenantId,
    /// Hash over `tools` then `system` — the invariant head of the prompt.
    pub preamble: PrefixHash,
    /// Hash of the first user turn, anchoring this conversation against others
    /// that share the same preamble.
    pub anchor: PrefixHash,
}

impl SessionKey {
    pub fn new(tenant: TenantId, preamble: PrefixHash, anchor: PrefixHash) -> Self {
        Self {
            tenant,
            preamble,
            anchor,
        }
    }
}

impl fmt::Display for SessionKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}/{}/{}",
            self.tenant,
            &self.preamble.to_hex()[..12],
            &self.anchor.to_hex()[..12]
        )
    }
}

impl fmt::Debug for SessionKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SessionKey({self})")
    }
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push(char::from_digit((b >> 4) as u32, 16).unwrap());
        out.push(char::from_digit((b & 0x0f) as u32, 16).unwrap());
    }
    out
}

mod hex_bytes {
    use serde::{Deserialize, Deserializer, Serializer, de::Error as _};

    pub fn serialize<S: Serializer>(bytes: &[u8; 32], s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&super::hex_encode(bytes))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[u8; 32], D::Error> {
        let s = String::deserialize(d)?;
        if s.len() != 64 {
            return Err(D::Error::custom(format!(
                "expected 64 hex chars, got {}",
                s.len()
            )));
        }
        let mut out = [0u8; 32];
        for (i, chunk) in s.as_bytes().chunks(2).enumerate() {
            let hi = (chunk[0] as char)
                .to_digit(16)
                .ok_or_else(|| D::Error::custom("invalid hex"))?;
            let lo = (chunk[1] as char)
                .to_digit(16)
                .ok_or_else(|| D::Error::custom("invalid hex"))?;
            out[i] = ((hi << 4) | lo) as u8;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_hash_is_stable_and_hex_roundtrips() {
        let h = PrefixHash::of(b"hello");
        assert_eq!(h, PrefixHash::of(b"hello"));
        assert_ne!(h, PrefixHash::of(b"hellp"));

        let json = serde_json::to_string(&h).unwrap();
        let back: PrefixHash = serde_json::from_str(&json).unwrap();
        assert_eq!(h, back);
        assert_eq!(h.to_hex().len(), 64);
    }

    #[test]
    fn chaining_is_order_sensitive() {
        let a = PrefixHash::of(b"a").chain(b"b");
        let b = PrefixHash::of(b"b").chain(b"a");
        assert_ne!(a, b, "chain must not be commutative");
    }

    #[test]
    fn chaining_differs_from_concatenated_hash() {
        // Guards against a refactor that "optimises" chaining into hashing the
        // concatenation, which would let two different turn splits collide.
        assert_ne!(PrefixHash::of(b"a").chain(b"b"), PrefixHash::of(b"ab"));
    }

    #[test]
    fn session_keys_separate_tenants() {
        let p = PrefixHash::of(b"preamble");
        let a = PrefixHash::of(b"anchor");
        let one = SessionKey::new(TenantId::new("t1"), p, a);
        let two = SessionKey::new(TenantId::new("t2"), p, a);
        assert_ne!(one, two, "identical prompts must not share a session key");
    }
}

/// Tier-0 accumulators for a prefix of the conversation, carried between turns.
///
/// Every field here is *exact*, not approximated. Re-deriving any of them would mean
/// walking all previously-seen messages, which is precisely the O(total context) work the
/// resumed path exists to avoid — and approximating one made `total_bytes` depend on how
/// the fingerprint was computed rather than on the request, so two callers disagreed about
/// the same bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Carried {
    /// Canonicalised message bytes.
    pub message_bytes: usize,
    /// Prose bytes from messages only, excluding the preamble's.
    pub prose_bytes: usize,
    /// Content blocks across those messages.
    pub block_count: usize,
    /// `cache_control` breakpoints carried by those messages, excluding system and tools.
    pub breakpoints: usize,
    /// Whether any of those messages carried an image.
    ///
    /// Carried because `any()` short-circuits only on a *hit*: the common case is a
    /// request with no images, where the scan walks the entire conversation. That single
    /// predicate was the last O(total context) term in a resumed preflight.
    pub has_images: bool,
}
