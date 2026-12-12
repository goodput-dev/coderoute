//! Wire-dialect translation.
//!
//! Only the paths that need translation live here. `openai_chat` in and `openai_chat`
//! out needs none — it takes the byte-preserving path in `coderoute-egress`, which is
//! the only route that keeps an upstream prompt cache perfectly intact.
//!
//! Everything in this module is therefore, by definition, the *lossy-but-structural*
//! mode. Two rules apply throughout:
//!
//! 1. **Determinism.** Two turns that share a prefix must translate to identical
//!    bytes, or the upstream cache misses silently and expensively.
//! 2. **Nothing dropped in silence.** A field that cannot be expressed is reported,
//!    so the gap shows up in a log rather than in a behaviour change nobody can
//!    explain.

pub mod anthropic;
pub mod sse;
