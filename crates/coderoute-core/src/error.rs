//! Error type shared across crates.

use crate::ids::ModelId;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("unknown wire dialect: {0}")]
    UnknownDialect(String),

    #[error("unknown model: {0}")]
    UnknownModel(ModelId),

    #[error("no model satisfies the request's constraints ({considered} considered)")]
    NoFeasibleModel { considered: usize },

    #[error("request is malformed for the {dialect} dialect: {detail}")]
    MalformedRequest {
        dialect: &'static str,
        detail: String,
    },

    /// A field arrived that we do not model. Never silently dropped: either the
    /// request is refused or the field is logged and carried through verbatim.
    #[error("unsupported field `{field}` in {dialect} request")]
    UnsupportedField {
        dialect: &'static str,
        field: String,
    },

    #[error("upstream {upstream} returned {status}: {body}")]
    Upstream {
        upstream: String,
        status: u16,
        body: String,
    },

    #[error("configuration error: {0}")]
    Config(String),

    #[error("authentication failed")]
    Unauthenticated,

    #[error("tenant {0} is over quota")]
    OverQuota(String),

    #[error(transparent)]
    Json(#[from] serde_json::Error),

    #[error(transparent)]
    Io(#[from] std::io::Error),
}

impl Error {
    /// HTTP status this error should surface as.
    ///
    /// Deliberately conservative: an internal routing failure must not be
    /// reported to a harness as a 4xx, or the harness will "fix" its request
    /// and retry a request that was never wrong.
    pub fn status(&self) -> u16 {
        match self {
            Self::UnknownDialect(_)
            | Self::MalformedRequest { .. }
            | Self::UnsupportedField { .. } => 400,
            Self::UnknownModel(_) => 404,
            Self::Unauthenticated => 401,
            Self::OverQuota(_) => 429,
            Self::NoFeasibleModel { .. } => 422,
            Self::Upstream { status, .. } => *status,
            Self::Config(_) | Self::Json(_) | Self::Io(_) => 500,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn internal_failures_are_not_reported_as_client_errors() {
        assert_eq!(Error::Config("bad".into()).status(), 500);
        assert_eq!(Error::Unauthenticated.status(), 401);
        assert_eq!(Error::NoFeasibleModel { considered: 7 }.status(), 422);
    }

    #[test]
    fn upstream_status_is_passed_through() {
        let e = Error::Upstream {
            upstream: "openrouter".into(),
            status: 503,
            body: "overloaded".into(),
        };
        assert_eq!(e.status(), 503);
    }
}
