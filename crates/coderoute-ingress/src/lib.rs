//! HTTP ingress.
//!
//! Two modes share one router shape:
//!
//! * [`capture`] — a transparent recording proxy. Milestone M0.
//! * routing — normalise into `TurnIR`, route, render back. Milestones M2–M3.
//!
//! Capture comes first deliberately: it harvests what the harnesses actually put
//! on the wire, and those recordings are what the translators get built and
//! tested against.

pub mod capture;
pub mod dialects;
pub mod headers;
pub mod implicit;
pub mod newest_turn;
pub mod quality;
pub mod route;

pub use capture::{CaptureConfig, ForwardTargets, build_router, serve};
pub use route::{RouteState, build_route_router, serve_routed};
