//! Core types shared by every coderoute crate.
//!
//! Three ideas carry most of the weight here:
//!
//! 1. [`TurnIR`] is the single canonical request representation. Every ingress
//!    dialect normalises *into* it and every egress dialect renders *from* it,
//!    so translation cost is `ingress + egress`, not `ingress × egress`.
//!
//! 2. [`ModelCard`] keeps what a provider *declares* strictly separate from
//!    what we have *measured*. They are never averaged into one number — a
//!    declared context window is a contract, a measured latency is a sample.
//!
//! 3. Every cache, session, and trace key carries a [`TenantId`]. This is load
//!    bearing even while running single-tenant: a cross-tenant cache hit is a
//!    data leak rather than a wrong answer, and retrofitting the identifier
//!    into key construction later is the highest-risk change in the system.

pub mod class;
pub mod config;
pub mod constraints;
pub mod decision;
pub mod dialect;
pub mod error;
pub mod ids;
pub mod model;
pub mod turn;

pub use config::Config;
pub use constraints::{Constraints, RequiredCapability};
pub use decision::{Candidate, CostBasis, Decision, RejectReason, SwitchArithmetic};
pub use dialect::Dialect;
pub use error::{Error, Result};
pub use ids::{Carried, ModelId, PrefixHash, RequestId, SessionKey, TenantId};
pub use model::{
    CacheParams, DataPolicy, Declared, Measured, ModelCard, Pricing, Reliability, Upstream,
};
pub use turn::{
    CacheControl, ContentBlock, ImageSource, Message, ResponseFormat, Role, Sampling, ToolChoice,
    ToolDef, TurnIR,
};

pub use class::{backoff_chain, is_rollup, kind_rollup, pair_rollup, stack_rollup};
