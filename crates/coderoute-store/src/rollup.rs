//! Cluster-wide cost attribution across per-instance traces.
//!
//! ## Why this needs care
//!
//! With pooled upstream credentials the provider bills **one number** for the whole pool. The
//! trace log is therefore the only per-tenant cost record that exists — there is nothing else
//! to fall back on and nothing else to check it against. In a cluster those traces are
//! per-instance, so any per-tenant figure means summing across instances.
//!
//! ## The trap that shapes the design
//!
//! The obvious implementation walks a directory, sums whatever trace databases it finds, and
//! reports the total. That is wrong in a way that is worse than being merely incomplete.
//!
//! If one instance's database is missing, unreadable, or on a full disk, its spend silently
//! vanishes from the sum. Reconciliation compares *our* attributed total against the upstream's
//! reported usage — so a missing instance makes attributed spend go **down**, which reads as
//! *under*-attribution against the upstream figure. The drift metric moves in the direction of
//! "we are attributing less than the provider charged", which is the same signature as an
//! ordinary billing gap. The one condition you most need to notice — a whole instance's records
//! gone — is disguised as the condition you are already watching for.
//!
//! So [`Rollup::across`] takes the instances it **expects** and reports each one it could not
//! read, and [`Rollup::is_complete`] is false whenever any is missing. A partial total is
//! available, because refusing to report anything during an outage is unhelpful, but it is
//! never presented as if it were whole.

use std::collections::BTreeMap;

use crate::trace::{Result, TraceStore};

/// Per-tenant spend, and whether the figure can be trusted.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Rollup {
    /// Attributed metered spend per tenant, in USD.
    pub per_tenant_usd: BTreeMap<String, f64>,
    /// Metered decisions with no cost attached, per tenant. The billing gap.
    pub unreconciled: BTreeMap<String, u64>,
    /// Decisions on subscription routes, per tenant.
    ///
    /// Tracked so an empty spend table is distinguishable from no traffic at all. A
    /// subscription upstream publishes no per-token rate, so there is genuinely nothing to
    /// attribute — but "nothing to attribute" and "nobody used the service" are opposite facts,
    /// and a report that renders them identically is the mistake that pegged the billing alarm
    /// at 100% in M2 before `CostBasis` existed.
    pub subscription: BTreeMap<String, u64>,
    /// Instances successfully read.
    pub instances_read: usize,
    /// Instances expected but unreadable, with the reason.
    ///
    /// Never empty-and-ignored: an unread instance means the totals below are a floor, not a
    /// total, and every consumer has to be able to tell the difference.
    pub missing: Vec<(String, String)>,
}

impl Rollup {
    /// Whether every expected instance was read.
    ///
    /// The only safe basis for comparing against an upstream invoice. An incomplete rollup
    /// under-reports attributed spend, which looks exactly like a billing gap.
    pub fn is_complete(&self) -> bool {
        self.missing.is_empty()
    }

    /// Total attributed spend across tenants.
    pub fn total_usd(&self) -> f64 {
        let total: f64 = self.per_tenant_usd.values().sum();
        // Rust's `Sum` for f64 yields **negative zero** over an empty iterator, so an empty
        // rollup renders as `-0.000000`. Cosmetic, but a negative total in a billing report
        // reads as a bug and costs the reader their trust in every other number on the page.
        if total == 0.0 { 0.0 } else { total }
    }

    pub fn total_unreconciled(&self) -> u64 {
        self.unreconciled.values().sum()
    }

    pub fn total_subscription(&self) -> u64 {
        self.subscription.values().sum()
    }

    /// Whether any traffic was seen at all, priced or not.
    ///
    /// The distinction a zero total cannot make on its own.
    pub fn saw_traffic(&self) -> bool {
        !self.per_tenant_usd.is_empty()
            || !self.unreconciled.is_empty()
            || !self.subscription.is_empty()
    }

    /// Drift against an upstream invoice, as a signed fraction of the invoice.
    ///
    /// Positive means we attributed more than the provider charged; negative means less.
    /// `None` when the rollup is incomplete or the invoice is zero — a drift figure computed
    /// from a partial rollup is not a small error, it is a number that points at the wrong
    /// cause, so it is refused rather than qualified.
    pub fn drift_against(&self, upstream_invoice_usd: f64) -> Option<f64> {
        if !self.is_complete() || upstream_invoice_usd <= 0.0 {
            return None;
        }
        Some((self.total_usd() - upstream_invoice_usd) / upstream_invoice_usd)
    }
}

/// One instance's contribution: attributed spend and unattributed decisions, per tenant.
type InstanceSpend = (Vec<(String, f64)>, Vec<(String, u64)>, Vec<(String, u64)>);

/// One instance's trace database.
#[derive(Clone, Debug)]
pub struct Instance {
    /// Stable name for the instance, so a missing one can be identified rather than counted.
    pub name: String,
    pub path: std::path::PathBuf,
}

impl Rollup {
    /// Aggregate across the instances the caller expects to exist.
    ///
    /// The expected set is a parameter rather than something discovered by globbing a directory,
    /// and that is the whole point: discovery cannot tell "this instance has no traces yet" from
    /// "this instance's traces are gone", and those have opposite billing meanings.
    pub fn across(instances: &[Instance]) -> Self {
        let mut out = Self::default();

        for instance in instances {
            match Self::read_one(&instance.path) {
                Ok((spend, gaps, subs)) => {
                    out.instances_read += 1;
                    for (tenant, usd) in spend {
                        *out.per_tenant_usd.entry(tenant).or_insert(0.0) += usd;
                    }
                    for (tenant, n) in gaps {
                        *out.unreconciled.entry(tenant).or_insert(0) += n;
                    }
                    for (tenant, n) in subs {
                        *out.subscription.entry(tenant).or_insert(0) += n;
                    }
                }
                Err(e) => out.missing.push((instance.name.clone(), e.to_string())),
            }
        }
        out
    }

    fn read_one(path: &std::path::Path) -> Result<InstanceSpend> {
        // An absent file is an error, not an empty result. A fresh instance that has served
        // nothing still has a database, because `TraceStore::open` creates one — so a missing
        // file means records were lost, which is exactly what must not be summed as zero.
        if !path.exists() {
            return Err(crate::trace::Error::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("no trace database at {}", path.display()),
            )));
        }
        let store = TraceStore::open(path)?;
        Ok((
            store.spend_by_tenant()?,
            store.unreconciled_by_tenant()?,
            store.subscription_by_tenant()?,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Outcome;
    use coderoute_core::{CostBasis, Decision, RequestId, TenantId};

    fn dir() -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!(
            "coderoute-rollup-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// Write one instance's trace database with the given per-tenant metered spend.
    fn instance(dir: &std::path::Path, name: &str, spend: &[(&str, f64)]) -> Instance {
        let path = dir.join(format!("{name}.sqlite"));
        let _ = std::fs::remove_file(&path);
        let store = TraceStore::open(&path).unwrap();
        for (i, (tenant, usd)) in spend.iter().enumerate() {
            let id = format!("{name}-{i}");
            let mut d = Decision::minimal(
                RequestId::new(&id),
                coderoute_core::SessionKey::new(
                    TenantId::new(*tenant),
                    coderoute_core::PrefixHash::of(b"p"),
                    coderoute_core::PrefixHash::of(b"a"),
                ),
                coderoute_core::ModelId::new("m"),
            );
            d.cost_basis = CostBasis::Metered;
            store.insert_decision(&d, "2026-08-04T00:00:00Z").unwrap();
            store
                .record_outcome(
                    &RequestId::new(&id),
                    &Outcome {
                        cost_usd: Some(*usd),
                        upstream_status: Some(200),
                        ..Default::default()
                    },
                )
                .unwrap();
        }
        Instance {
            name: name.to_owned(),
            path,
        }
    }

    #[test]
    fn spend_sums_across_instances() {
        let d = dir();
        let a = instance(&d, "node-a", &[("acme", 1.50), ("globex", 0.25)]);
        let b = instance(&d, "node-b", &[("acme", 2.00)]);

        let r = Rollup::across(&[a, b]);
        assert!(r.is_complete());
        assert_eq!(r.instances_read, 2);
        assert!((r.per_tenant_usd["acme"] - 3.50).abs() < 1e-9);
        assert!((r.per_tenant_usd["globex"] - 0.25).abs() < 1e-9);
        assert!((r.total_usd() - 3.75).abs() < 1e-9);
    }

    #[test]
    fn a_missing_instance_is_named_rather_than_summed_as_zero() {
        // THE trap. A vanished instance lowers attributed spend, which against an upstream
        // invoice reads as under-attribution — the same signature as an ordinary billing gap.
        // The condition you most need to notice would be disguised as the one you are watching.
        let d = dir();
        let present = instance(&d, "node-a", &[("acme", 1.00)]);
        let absent = Instance {
            name: "node-b".into(),
            path: d.join("does-not-exist.sqlite"),
        };

        let r = Rollup::across(&[present, absent]);
        assert!(
            !r.is_complete(),
            "an unread instance must make the rollup incomplete"
        );
        assert_eq!(r.instances_read, 1);
        assert_eq!(r.missing.len(), 1);
        assert_eq!(
            r.missing[0].0, "node-b",
            "the instance must be named, not counted"
        );
        // The partial total is still available, because refusing to report during an outage is
        // unhelpful — but it must never be mistaken for the whole.
        assert!((r.total_usd() - 1.00).abs() < 1e-9);
    }

    #[test]
    fn drift_is_refused_on_an_incomplete_rollup() {
        // The consequence of the trap, enforced. A drift number from a partial rollup is not
        // slightly wrong — it points at the wrong cause, so no number is better than that one.
        let d = dir();
        let present = instance(&d, "node-a", &[("acme", 1.00)]);
        let absent = Instance {
            name: "node-b".into(),
            path: d.join("gone.sqlite"),
        };
        let r = Rollup::across(&[present, absent]);
        assert_eq!(
            r.drift_against(3.00),
            None,
            "a partial rollup would report -67% drift, which reads as a billing gap rather \
             than as a lost instance"
        );
    }

    #[test]
    fn drift_is_signed_so_over_and_under_attribution_are_distinguishable() {
        // They have opposite causes: over-attribution means double counting, under means lost
        // records. A magnitude alone would not say which.
        let d = dir();
        let only = instance(&d, "node-a", &[("acme", 10.00)]);
        let r = Rollup::across(&[only]);

        let under = r.drift_against(20.00).unwrap();
        assert!(under < 0.0, "attributed less than invoiced: {under}");
        let over = r.drift_against(5.00).unwrap();
        assert!(over > 0.0, "attributed more than invoiced: {over}");
        assert!(
            (r.drift_against(10.00).unwrap()).abs() < 1e-9,
            "exact match is zero drift"
        );
    }

    #[test]
    fn a_zero_invoice_yields_no_drift_figure() {
        // Dividing by it would be infinite, and "we attributed spend against a zero invoice" is
        // a distinct condition that deserves its own reading rather than a nonsense percentage.
        let d = dir();
        let only = instance(&d, "node-a", &[("acme", 1.00)]);
        let r = Rollup::across(&[only]);
        assert_eq!(r.drift_against(0.0), None);
        assert_eq!(r.drift_against(-5.0), None);
    }

    #[test]
    fn an_empty_instance_set_is_complete_but_empty() {
        // No instances expected means nothing missing. Vacuous, and it must not read as an
        // outage — but the totals are zero, so a drift comparison still needs a real invoice.
        let r = Rollup::across(&[]);
        assert!(r.is_complete());
        assert_eq!(r.instances_read, 0);
        assert_eq!(r.total_usd(), 0.0);
    }

    #[test]
    fn unreconciled_counts_aggregate_too() {
        // The billing gap has to roll up as well: metered spend with no cost attached is the
        // number that says how much of the pooled invoice cannot be attributed to anyone.
        let d = dir();
        let path = d.join("gaps.sqlite");
        let _ = std::fs::remove_file(&path);
        let store = TraceStore::open(&path).unwrap();
        for i in 0..3 {
            let id = format!("gap-{i}");
            let mut dec = Decision::minimal(
                RequestId::new(&id),
                coderoute_core::SessionKey::new(
                    TenantId::new("acme"),
                    coderoute_core::PrefixHash::of(b"p"),
                    coderoute_core::PrefixHash::of(b"a"),
                ),
                coderoute_core::ModelId::new("m"),
            );
            dec.cost_basis = CostBasis::Metered;
            store.insert_decision(&dec, "2026-08-04T00:00:00Z").unwrap();
        }
        drop(store);

        let r = Rollup::across(&[Instance {
            name: "node-a".into(),
            path,
        }]);
        assert_eq!(r.unreconciled["acme"], 3);
        assert_eq!(r.total_unreconciled(), 3);
    }
    #[test]
    fn an_empty_rollup_reports_positive_zero() {
        // Rust's `Sum` for f64 gives NEGATIVE zero over an empty iterator, so this printed
        // `-0.000000` in a billing report. Cosmetic, but a negative total costs the reader
        // their trust in every other number on the page.
        let r = Rollup::default();
        assert_eq!(r.total_usd(), 0.0);
        assert!(
            !r.total_usd().is_sign_negative(),
            "an empty total must not be negative zero"
        );
        assert_eq!(format!("{:.6}", r.total_usd()), "0.000000");
    }

    #[test]
    fn subscription_traffic_is_distinguishable_from_no_traffic() {
        // The real case from the live cluster: every decision was a subscription route, so
        // there was nothing to attribute and the spend table was empty. Without this, an empty
        // table reads as "nobody used the service" — the opposite conclusion.
        let d = dir();
        let path = d.join("subs.sqlite");
        let _ = std::fs::remove_file(&path);
        let store = TraceStore::open(&path).unwrap();
        for i in 0..4 {
            let id = format!("sub-{i}");
            let mut dec = Decision::minimal(
                RequestId::new(&id),
                coderoute_core::SessionKey::new(
                    TenantId::new("acme"),
                    coderoute_core::PrefixHash::of(b"p"),
                    coderoute_core::PrefixHash::of(b"a"),
                ),
                coderoute_core::ModelId::new("ollama_cloud:glm-5.2"),
            );
            dec.cost_basis = CostBasis::Subscription;
            store.insert_decision(&dec, "2026-08-04T00:00:00Z").unwrap();
        }
        drop(store);

        let r = Rollup::across(&[Instance {
            name: "node-a".into(),
            path,
        }]);
        assert!(r.per_tenant_usd.is_empty(), "nothing to attribute");
        assert_eq!(r.total_unreconciled(), 0, "and no billing gap either");
        assert_eq!(r.subscription["acme"], 4);
        assert!(
            r.saw_traffic(),
            "four requests were served — a zero total must not read as an idle service"
        );

        let idle = Rollup::across(&[]);
        assert!(!idle.saw_traffic());
    }
}
