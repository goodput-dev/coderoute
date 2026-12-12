//! Prometheus-format metrics over the trace store.
//!
//! ## Why this exists
//!
//! Six alarms were built across earlier milestones — cache preservation, unsafe-hit rate, loop
//! flag rate, billing gaps, admission refusals, invoice drift — and **not one of them was
//! watchable**. Each was a log line or a CLI invocation, which means each depends on somebody
//! remembering to look. An alarm nobody can subscribe to is documentation, not monitoring.
//!
//! ## What this endpoint leaks, and why it is authenticated
//!
//! Prometheus convention is an unauthenticated `/metrics`. For a **multi-tenant hosted** service
//! that convention is wrong: per-tenant labels expose customer names, request volumes and spend
//! to anyone who can reach the port. That is competitive intelligence about your customers, and
//! it is the same category of mistake as the cross-tenant cache oracle — a side channel created
//! by a design decision that looked purely operational.
//!
//! So two rules, and the defaults are the safe ones:
//!
//! * The endpoint requires the same bearer credential as the API.
//! * **Per-tenant labels are opt-in** (`metrics.per_tenant`, default `false`). Aggregates are
//!   always available, because an operator watching for a billing gap does not need to know
//!   *whose* it is to know there is one.
//!
//! ## `NaN` rather than a fabricated zero
//!
//! Several of these figures are `Option` on purpose: "no cache-eligible traffic" and "caching is
//! perfect" are opposite facts, and every earlier milestone had to fix a place where they
//! rendered identically. Prometheus has no null, so an absent measurement is emitted as `NaN` —
//! which a query treats as missing rather than as a healthy zero. Emitting `0` would turn a
//! carefully-preserved distinction into a green dashboard with nothing behind it.

use std::fmt::Write as _;

use crate::trace::{Result, TraceStore};

/// A rendered metrics document.
pub struct Metrics {
    body: String,
}

impl Metrics {
    pub fn into_body(self) -> String {
        self.body
    }

    pub fn as_str(&self) -> &str {
        &self.body
    }
}

/// Escape a Prometheus label value.
///
/// Backslash, quote and newline must be escaped or the document is malformed. Tenant names come
/// from configuration, so this is reachable input rather than a theoretical concern — and a
/// single unescaped quote makes the *whole* scrape unparseable, taking down every metric
/// including the ones that would have shown the problem.
fn escape(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for c in value.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            other => out.push(other),
        }
    }
    out
}

/// A value that may be absent.
fn number(value: Option<f64>) -> String {
    match value {
        Some(v) => format!("{v}"),
        // Prometheus has no null. NaN is treated as missing by queries; 0 would read as healthy.
        None => "NaN".to_owned(),
    }
}

struct Doc {
    out: String,
}

impl Doc {
    fn new() -> Self {
        Self { out: String::new() }
    }

    fn metric(&mut self, name: &str, kind: &str, help: &str) -> &mut Self {
        let _ = writeln!(self.out, "# HELP {name} {help}");
        let _ = writeln!(self.out, "# TYPE {name} {kind}");
        self
    }

    fn value(&mut self, name: &str, labels: &[(&str, &str)], value: &str) {
        if labels.is_empty() {
            let _ = writeln!(self.out, "{name} {value}");
            return;
        }
        let rendered: Vec<String> = labels
            .iter()
            .map(|(k, v)| format!("{k}=\"{}\"", escape(v)))
            .collect();
        let _ = writeln!(self.out, "{name}{{{}}} {value}", rendered.join(","));
    }
}

/// Render metrics from a trace store.
///
/// `per_tenant` gates the labels that identify customers. Everything else is aggregate.
pub fn render(store: &TraceStore, per_tenant: bool) -> Result<Metrics> {
    let mut doc = Doc::new();

    // --- routing ------------------------------------------------------------
    doc.metric(
        "coderoute_decisions_total",
        "counter",
        "Routing decisions, by chosen model and the policy layer that chose.",
    );
    for (model, policy, count) in store.decisions_by_model_policy()? {
        doc.value(
            "coderoute_decisions_total",
            &[("model", &model), ("policy", &policy)],
            &count.to_string(),
        );
    }

    doc.metric(
        "coderoute_upstream_responses_total",
        "counter",
        "Upstream responses by HTTP status. A rising 429 count is a pool condition, \
         not a model fault.",
    );
    for (status, count) in store.responses_by_status()? {
        doc.value(
            "coderoute_upstream_responses_total",
            &[("status", &status.to_string())],
            &count.to_string(),
        );
    }

    // --- the cache-preservation alarm ---------------------------------------
    let alarm = store.cache_alarm()?;
    doc.metric(
        "coderoute_cache_eligible_total",
        "counter",
        "Requests that should have read a cached prefix: a recognised continuation, on a \
         cache-capable model, above its minimum prefix.",
    );
    doc.value(
        "coderoute_cache_eligible_total",
        &[],
        &alarm.eligible.to_string(),
    );

    doc.metric(
        "coderoute_cache_missed_total",
        "counter",
        "Eligible requests that reported no cache read. A rising ratio means prefix \
         stability broke, most likely in translation.",
    );
    doc.value(
        "coderoute_cache_missed_total",
        &[],
        &alarm.missed.to_string(),
    );

    doc.metric(
        "coderoute_cache_miss_ratio",
        "gauge",
        "missed/eligible. NaN when nothing was eligible — which is NOT the same as zero, and \
         is the current state on subscription upstreams with no prompt cache.",
    );
    doc.value(
        "coderoute_cache_miss_ratio",
        &[],
        &number(alarm.miss_rate()),
    );

    doc.metric(
        "coderoute_cache_prefix_tokens_read_total",
        "counter",
        "Prefix tokens served from an upstream cache.",
    );
    doc.value(
        "coderoute_cache_prefix_tokens_read_total",
        &[],
        &alarm.tokens_read.to_string(),
    );

    // --- billing integrity --------------------------------------------------
    doc.metric(
        "coderoute_unreconciled_decisions",
        "gauge",
        "Metered decisions with no cost attached. With pooled credentials the trace log is \
         the only per-tenant cost record, so this is unattributable spend.",
    );
    let gaps = store.unreconciled_by_tenant()?;
    let total_gaps: u64 = gaps.iter().map(|(_, n)| *n).sum();
    doc.value(
        "coderoute_unreconciled_decisions",
        &[],
        &total_gaps.to_string(),
    );

    doc.metric(
        "coderoute_subscription_decisions",
        "gauge",
        "Decisions on subscription routes, which have no per-token cost to attribute. \
         Distinguishes 'nothing to bill' from 'no traffic'.",
    );
    let subs = store.subscription_by_tenant()?;
    let total_subs: u64 = subs.iter().map(|(_, n)| *n).sum();
    doc.value(
        "coderoute_subscription_decisions",
        &[],
        &total_subs.to_string(),
    );

    // --- per-tenant, only on request ----------------------------------------
    if per_tenant {
        doc.metric(
            "coderoute_tenant_spend_usd",
            "gauge",
            "Attributed metered spend per tenant. Enabled by metrics.per_tenant; off by \
             default because tenant names and volumes are customer data.",
        );
        for (tenant, usd) in store.spend_by_tenant()? {
            doc.value(
                "coderoute_tenant_spend_usd",
                &[("tenant", &tenant)],
                &format!("{usd}"),
            );
        }

        doc.metric(
            "coderoute_tenant_unreconciled_decisions",
            "gauge",
            "Unattributable metered decisions per tenant.",
        );
        for (tenant, n) in &gaps {
            doc.value(
                "coderoute_tenant_unreconciled_decisions",
                &[("tenant", tenant)],
                &n.to_string(),
            );
        }
    }

    Ok(Metrics { body: doc.out })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Outcome;
    use coderoute_core::{
        CostBasis, Decision, ModelId, PrefixHash, RequestId, SessionKey, TenantId,
        decision::PolicySource,
    };

    fn store() -> TraceStore {
        TraceStore::in_memory().unwrap()
    }

    fn decision(id: &str, tenant: &str, model: &str) -> Decision {
        Decision::minimal(
            RequestId::new(id),
            SessionKey::new(
                TenantId::new(tenant),
                PrefixHash::of(b"p"),
                PrefixHash::of(b"a"),
            ),
            ModelId::new(model),
        )
    }

    #[test]
    fn the_document_is_well_formed_prometheus() {
        let s = store();
        s.insert_decision(&decision("a", "acme", "m"), "2026-08-04T00:00:00Z")
            .unwrap();
        let body = render(&s, false).unwrap().into_body();

        // Every metric must be preceded by HELP and TYPE, or a scrape rejects it.
        let mut declared = std::collections::HashSet::new();
        for line in body.lines() {
            if let Some(rest) = line.strip_prefix("# TYPE ") {
                declared.insert(rest.split_whitespace().next().unwrap().to_owned());
                continue;
            }
            if line.starts_with('#') || line.is_empty() {
                continue;
            }
            let name = line
                .split(['{', ' '])
                .next()
                .expect("a sample line has a name");
            assert!(
                declared.contains(name),
                "sample `{name}` appeared without a TYPE declaration"
            );
        }
        assert!(!declared.is_empty());
    }

    #[test]
    fn an_unmeasured_ratio_is_nan_not_zero() {
        // The distinction every earlier milestone had to fix somewhere. Prometheus has no null,
        // and emitting 0 would turn "no cache-eligible traffic" into a healthy dashboard with
        // nothing behind it.
        let s = store();
        let body = render(&s, false).unwrap().into_body();
        let line = body
            .lines()
            .find(|l| l.starts_with("coderoute_cache_miss_ratio "))
            .expect("the ratio must be emitted even when unmeasured");
        assert!(
            line.ends_with("NaN"),
            "unmeasured must be NaN so a query treats it as missing: {line}"
        );
    }

    #[test]
    fn per_tenant_labels_are_absent_by_default() {
        // Tenant names and volumes are customer data. An unauthenticated-by-convention endpoint
        // exposing them is the same class of leak as the cross-tenant cache oracle.
        let s = store();
        let mut d = decision("a", "acme-corporation", "m");
        d.cost_basis = CostBasis::Metered;
        s.insert_decision(&d, "2026-08-04T00:00:00Z").unwrap();
        s.record_outcome(
            &RequestId::new("a"),
            &Outcome {
                cost_usd: Some(1.23),
                upstream_status: Some(200),
                ..Default::default()
            },
        )
        .unwrap();

        let without = render(&s, false).unwrap().into_body();
        assert!(
            !without.contains("acme-corporation"),
            "a tenant name leaked with per_tenant disabled"
        );

        let with = render(&s, true).unwrap().into_body();
        assert!(
            with.contains("acme-corporation"),
            "opt-in must actually opt in"
        );
        assert!(with.contains("coderoute_tenant_spend_usd"));
    }

    #[test]
    fn aggregate_billing_gaps_are_visible_without_tenant_labels() {
        // An operator watching for unattributable spend does not need to know whose it is to
        // know there is some — so the safe default must still be useful.
        let s = store();
        for i in 0..3 {
            let mut d = decision(&format!("g{i}"), "acme", "m");
            d.cost_basis = CostBasis::Metered;
            s.insert_decision(&d, "2026-08-04T00:00:00Z").unwrap();
        }
        let body = render(&s, false).unwrap().into_body();
        assert!(
            body.contains("coderoute_unreconciled_decisions 3"),
            "the aggregate gap must be reported: {body}"
        );
        assert!(!body.contains("acme"));
    }

    #[test]
    fn label_values_are_escaped() {
        // A single unescaped quote makes the WHOLE scrape unparseable, taking down every metric
        // including the ones that would have shown the problem. Tenant names come from config,
        // so this is reachable input.
        assert_eq!(escape(r#"a"b"#), r#"a\"b"#);
        assert_eq!(escape(r"a\b"), r"a\\b");
        assert_eq!(escape("a\nb"), r"a\nb");
        assert_eq!(escape("ollama_cloud:glm-5.2"), "ollama_cloud:glm-5.2");
    }

    #[test]
    fn a_hostile_tenant_name_cannot_break_the_document() {
        let s = store();
        let mut d = decision("a", r#"evil","injected="1"#, "m");
        d.cost_basis = CostBasis::Metered;
        s.insert_decision(&d, "2026-08-04T00:00:00Z").unwrap();

        let body = render(&s, true).unwrap().into_body();
        for line in body.lines().filter(|l| l.contains("tenant=")) {
            // Every quote inside the value must be escaped, so the label block has exactly the
            // opening and closing pair unescaped.
            let unescaped = line
                .char_indices()
                .filter(|(i, c)| *c == '"' && (*i == 0 || line.as_bytes()[i - 1] != b'\\'))
                .count();
            assert_eq!(
                unescaped % 2,
                0,
                "unbalanced unescaped quotes would make the scrape unparseable: {line}"
            );
        }
    }

    #[test]
    fn decisions_are_labelled_by_model_and_policy() {
        // Policy attribution is what makes a regression after enabling a new layer separable
        // from hysteresis pinning an incumbent.
        let s = store();
        let mut a = decision("a", "t", "model-a");
        a.policy = PolicySource::Rules;
        let mut b = decision("b", "t", "model-a");
        b.policy = PolicySource::Sticky;
        s.insert_decision(&a, "2026-08-04T00:00:00Z").unwrap();
        s.insert_decision(&b, "2026-08-04T00:00:00Z").unwrap();

        let body = render(&s, false).unwrap().into_body();
        assert!(
            body.contains(r#"model="model-a",policy="Rules"} 1"#),
            "{body}"
        );
        assert!(
            body.contains(r#"model="model-a",policy="Sticky"} 1"#),
            "{body}"
        );
    }

    #[test]
    fn upstream_statuses_are_reported_separately() {
        // A 429 is a pool condition, not a model fault. Merging them into one error count would
        // route traffic away from a working model.
        let s = store();
        for (id, status) in [("a", 200u16), ("b", 429), ("c", 429), ("d", 500)] {
            s.insert_decision(&decision(id, "t", "m"), "2026-08-04T00:00:00Z")
                .unwrap();
            s.record_outcome(
                &RequestId::new(id),
                &Outcome {
                    upstream_status: Some(status),
                    ..Default::default()
                },
            )
            .unwrap();
        }
        let body = render(&s, false).unwrap().into_body();
        assert!(body.contains(r#"status="429"} 2"#), "{body}");
        assert!(body.contains(r#"status="200"} 1"#), "{body}");
        assert!(body.contains(r#"status="500"} 1"#), "{body}");
    }
}
