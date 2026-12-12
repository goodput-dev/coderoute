//! Catalogue snapshots — the on-disk cache and the drift diff.
//!
//! Two jobs, both about not being surprised:
//!
//! * **Cache.** A failed refresh serves the last good snapshot rather than failing
//!   requests. A stale price is far better than an outage, and the staleness is
//!   reported rather than hidden.
//! * **Diff.** An upstream can change a price, shrink a context window, or withdraw
//!   a model without telling anyone. Undetected, a context-window reduction surfaces
//!   as unexplained request failures and a price rise surfaces as a bill. `--diff`
//!   turns both into something you read on purpose.
//!
//! Stored as pretty-printed JSON with models in sorted order, so a snapshot is
//! itself diffable with ordinary tools.

use std::{collections::BTreeMap, path::Path};

use coderoute_core::{Error, ModelCard, Result};
use serde::{Deserialize, Serialize};

use crate::{Catalog, MergedCatalog};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Snapshot {
    /// RFC 3339 capture time.
    pub fetched_at: String,
    /// Upstreams that failed during this refresh. A snapshot taken while an
    /// upstream was down is *partial*, and a diff against it would otherwise
    /// report every one of that vendor's models as removed.
    #[serde(default)]
    pub errors: Vec<String>,
    pub models: Vec<ModelCard>,
}

impl Snapshot {
    pub fn new(catalog: &MergedCatalog, errors: Vec<String>, fetched_at: String) -> Self {
        Self {
            fetched_at,
            errors,
            models: catalog.all().to_vec(),
        }
    }

    /// Whether this snapshot covered every upstream.
    pub fn is_complete(&self) -> bool {
        self.errors.is_empty()
    }

    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| Error::Config(format!("{}: {e}", path.display())))?;
        serde_json::from_str(&text).map_err(Error::Json)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        // Temp-file-then-rename: a reader must never observe a half-written
        // snapshot, least of all the fallback path that exists for when things are
        // already going wrong.
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_string_pretty(self)?.as_bytes())?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    fn by_id(&self) -> BTreeMap<&str, &ModelCard> {
        self.models.iter().map(|m| (m.id.as_str(), m)).collect()
    }

    /// Compare against a newer snapshot.
    pub fn diff(&self, newer: &Snapshot) -> SnapshotDiff {
        let (old, new) = (self.by_id(), newer.by_id());

        let added = new
            .keys()
            .filter(|k| !old.contains_key(*k))
            .map(|k| k.to_string())
            .collect();

        // A model absent from a *partial* snapshot has not necessarily been
        // withdrawn — the upstream that serves it may simply have failed. Reporting
        // that as a removal would produce a scary and wrong diff.
        let removed = if newer.is_complete() {
            old.keys()
                .filter(|k| !new.contains_key(*k))
                .map(|k| k.to_string())
                .collect()
        } else {
            Vec::new()
        };

        let mut changed = Vec::new();
        for (id, before) in &old {
            let Some(after) = new.get(id) else { continue };
            let mut fields = Vec::new();

            if before.declared.context_window != after.declared.context_window {
                fields.push(FieldChange {
                    field: "context_window".into(),
                    before: before.declared.context_window.to_string(),
                    after: after.declared.context_window.to_string(),
                });
            }
            if before.declared.max_output_tokens != after.declared.max_output_tokens {
                fields.push(FieldChange {
                    field: "max_output_tokens".into(),
                    before: before.declared.max_output_tokens.to_string(),
                    after: after.declared.max_output_tokens.to_string(),
                });
            }
            for (name, b, a) in [
                (
                    "input_per_mtok",
                    before.declared.pricing.input_per_mtok,
                    after.declared.pricing.input_per_mtok,
                ),
                (
                    "output_per_mtok",
                    before.declared.pricing.output_per_mtok,
                    after.declared.pricing.output_per_mtok,
                ),
            ] {
                // Float comparison with a tolerance: a re-serialisation round trip
                // must not be reported as a price change.
                if (b - a).abs() > 1e-9 {
                    fields.push(FieldChange {
                        field: name.into(),
                        before: format!("{b:.4}"),
                        after: format!("{a:.4}"),
                    });
                }
            }
            if before.declared.pricing.known != after.declared.pricing.known {
                fields.push(FieldChange {
                    field: "pricing_known".into(),
                    before: before.declared.pricing.known.to_string(),
                    after: after.declared.pricing.known.to_string(),
                });
            }
            if before.declared.data_policy != after.declared.data_policy {
                fields.push(FieldChange {
                    field: "data_policy".into(),
                    before: format!("{:?}", before.declared.data_policy),
                    after: format!("{:?}", after.declared.data_policy),
                });
            }
            for (name, b, a) in [
                (
                    "supports_tools",
                    before.declared.supports_tools,
                    after.declared.supports_tools,
                ),
                (
                    "supports_vision",
                    before.declared.supports_vision,
                    after.declared.supports_vision,
                ),
                (
                    "cache.supported",
                    before.declared.cache.supported,
                    after.declared.cache.supported,
                ),
            ] {
                if b != a {
                    fields.push(FieldChange {
                        field: name.into(),
                        before: b.to_string(),
                        after: a.to_string(),
                    });
                }
            }
            if before.declared.cache.min_prefix_tokens != after.declared.cache.min_prefix_tokens {
                fields.push(FieldChange {
                    field: "cache.min_prefix_tokens".into(),
                    before: before.declared.cache.min_prefix_tokens.to_string(),
                    after: after.declared.cache.min_prefix_tokens.to_string(),
                });
            }

            if !fields.is_empty() {
                changed.push(ModelChange {
                    id: id.to_string(),
                    fields,
                });
            }
        }

        SnapshotDiff {
            from: self.fetched_at.clone(),
            to: newer.fetched_at.clone(),
            newer_is_partial: !newer.is_complete(),
            added,
            removed,
            changed,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FieldChange {
    pub field: String,
    pub before: String,
    pub after: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelChange {
    pub id: String,
    pub fields: Vec<FieldChange>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SnapshotDiff {
    pub from: String,
    pub to: String,
    /// The newer snapshot was taken while an upstream was failing, so removals
    /// were not computed.
    pub newer_is_partial: bool,
    pub added: Vec<String>,
    pub removed: Vec<String>,
    pub changed: Vec<ModelChange>,
}

impl SnapshotDiff {
    pub fn is_empty(&self) -> bool {
        self.added.is_empty() && self.removed.is_empty() && self.changed.is_empty()
    }

    /// Human-readable rendering for `coderoute models --diff`.
    pub fn render(&self) -> String {
        // The partial note comes first and prints even when nothing changed.
        // Reporting "no changes" from a snapshot that could not check for removals
        // would claim a completeness the diff does not have.
        let note = if self.newer_is_partial {
            "  note: the newer snapshot is partial (an upstream failed), so \
             removals were not computed\n"
        } else {
            ""
        };

        if self.is_empty() {
            return format!("no catalogue changes since {}\n{note}", self.from);
        }

        let mut out = format!("catalogue changes {} -> {}\n{note}", self.from, self.to);
        for id in &self.added {
            out.push_str(&format!("  + {id}\n"));
        }
        for id in &self.removed {
            out.push_str(&format!("  - {id}\n"));
        }
        for change in &self.changed {
            out.push_str(&format!("  ~ {}\n", change.id));
            for f in &change.fields {
                out.push_str(&format!(
                    "      {:<24} {} -> {}\n",
                    f.field, f.before, f.after
                ));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Overlay, RawModel};
    use coderoute_core::{DataPolicy, Declared, ModelId, Pricing, Upstream};

    fn declared(ctx: u32, price: Option<f64>) -> Declared {
        Declared {
            context_window: ctx,
            max_output_tokens: 8192,
            supports_tools: true,
            supports_vision: false,
            supports_structured_output: false,
            supports_reasoning: false,
            pricing: match price {
                Some(p) => Pricing::known(p, p * 5.0),
                None => Pricing::unknown(),
            },
            cache: coderoute_core::CacheParams::default(),
            data_policy: DataPolicy::Unknown,
            moderated: false,
            tokenizer_family: String::new(),
        }
    }

    fn snap(models: &[(&str, u32, Option<f64>)], errors: Vec<String>) -> Snapshot {
        let raw = models
            .iter()
            .map(|(id, ctx, price)| RawModel {
                id: ModelId::new(*id),
                upstream: Upstream::OpenRouter,
                upstream_model: id.to_string(),
                family: "test".into(),
                declared: declared(*ctx, *price),
                providers: Vec::new(),
            })
            .collect();
        let cat = MergedCatalog::build(raw, &Overlay::default());
        Snapshot::new(&cat, errors, "2026-08-04T00:00:00Z".into())
    }

    #[test]
    fn identical_snapshots_diff_empty() {
        let a = snap(&[("a:x", 1000, Some(1.0))], vec![]);
        assert!(a.diff(&a).is_empty());
        assert!(a.diff(&a).render().contains("no catalogue changes"));
    }

    #[test]
    fn a_price_rise_is_reported() {
        // The case this exists for: an upstream raises a price and nothing else
        // surfaces it until the bill arrives.
        let before = snap(&[("a:x", 1000, Some(1.0))], vec![]);
        let after = snap(&[("a:x", 1000, Some(3.0))], vec![]);
        let d = before.diff(&after);

        assert_eq!(d.changed.len(), 1);
        let f = &d.changed[0].fields[0];
        assert_eq!(f.field, "input_per_mtok");
        assert_eq!(f.before, "1.0000");
        assert_eq!(f.after, "3.0000");
    }

    #[test]
    fn a_context_window_shrink_is_reported() {
        // Otherwise this shows up as unexplained request failures.
        let d = snap(&[("a:x", 200_000, Some(1.0))], vec![])
            .diff(&snap(&[("a:x", 128_000, Some(1.0))], vec![]));
        assert!(
            d.changed[0]
                .fields
                .iter()
                .any(|f| f.field == "context_window")
        );
    }

    #[test]
    fn pricing_becoming_unknown_is_reported() {
        let d =
            snap(&[("a:x", 1000, Some(1.0))], vec![]).diff(&snap(&[("a:x", 1000, None)], vec![]));
        assert!(
            d.changed[0]
                .fields
                .iter()
                .any(|f| f.field == "pricing_known"),
            "losing a price is as important as changing one — the model stops \
             being cost-comparable"
        );
    }

    #[test]
    fn additions_and_removals_are_reported() {
        let d = snap(&[("a:x", 1000, Some(1.0))], vec![])
            .diff(&snap(&[("a:y", 1000, Some(1.0))], vec![]));
        assert_eq!(d.added, vec!["a:y"]);
        assert_eq!(d.removed, vec!["a:x"]);
    }

    #[test]
    fn a_partial_snapshot_does_not_report_phantom_removals() {
        // If OpenRouter fails mid-refresh, every one of its models is missing from
        // the new snapshot. Calling those "removed" would be alarming and wrong.
        let before = snap(
            &[("a:x", 1000, Some(1.0)), ("a:y", 1000, Some(1.0))],
            vec![],
        );
        let after = snap(&[("a:x", 1000, Some(1.0))], vec!["openrouter: 503".into()]);
        let d = before.diff(&after);

        assert!(
            d.removed.is_empty(),
            "got phantom removals: {:?}",
            d.removed
        );
        assert!(d.newer_is_partial);
        assert!(d.render().contains("partial"));
    }

    #[test]
    fn a_partial_snapshot_with_no_changes_still_says_so() {
        // The subtle case: nothing appears to have changed, but removals were never
        // checked. Reporting a clean "no changes" would claim a completeness the
        // diff does not have.
        let before = snap(&[("a:x", 1000, Some(1.0))], vec![]);
        let after = snap(&[("a:x", 1000, Some(1.0))], vec!["openrouter: 503".into()]);
        let d = before.diff(&after);

        assert!(d.is_empty());
        let rendered = d.render();
        assert!(rendered.contains("no catalogue changes"));
        assert!(
            rendered.contains("partial"),
            "an empty diff from a partial snapshot must still disclose that \
             removals were not computed; got: {rendered}"
        );
    }

    #[test]
    fn snapshots_round_trip_through_disk_atomically() {
        let dir = std::env::temp_dir().join(format!("coderoute-snap-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("catalog.json");

        let s = snap(&[("a:x", 1000, Some(1.0))], vec![]);
        s.save(&path).unwrap();
        let back = Snapshot::load(&path).unwrap();

        assert_eq!(back.models.len(), 1);
        assert!(back.diff(&s).is_empty(), "round trip must not report drift");
        assert!(
            !dir.read_dir().unwrap().any(|e| e
                .unwrap()
                .path()
                .extension()
                .is_some_and(|x| x == "tmp")),
            "no temp file may be left behind"
        );

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn completeness_is_recorded() {
        assert!(snap(&[], vec![]).is_complete());
        assert!(!snap(&[], vec!["openrouter: key missing".into()]).is_complete());
    }
}
