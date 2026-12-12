//! Evidence admission for learned routing.
//!
//! Outcome storage deliberately preserves verifier and observational signals as separate channels.
//! This crate is the boundary that decides which of those measurements may become a routing input.
//! Keeping that decision outside the store matters: recording evidence and trusting it are different
//! operations, and observational evidence must continue accumulating while it is in shadow mode.

use std::collections::BTreeMap;

use coderoute_core::config::ImplicitOutcomePolicy;
use coderoute_store::outcomes::{LearnedRate, Source};

/// Rates admitted for routing, plus the evidence deliberately kept in shadow.
#[derive(Clone, Debug, Default)]
pub struct EvidenceSelection {
    /// At most one rate per `(model, class)`, in deterministic key order.
    pub rates: Vec<LearnedRate>,
    /// Implicit rates observed but not allowed to influence routing.
    ///
    /// This includes both shadow-mode rates and implicit rates superseded by verifier evidence.
    pub shadowed_implicit: usize,
}

/// Select success rates that may influence routing.
///
/// Verifier evidence always wins for the same `(model, class)`, independent of input order. Implicit
/// evidence is retained by the store regardless; `Shadow` merely keeps it out of the serving catalogue.
pub fn select_routing_rates(
    rates: impl IntoIterator<Item = LearnedRate>,
    implicit: ImplicitOutcomePolicy,
) -> EvidenceSelection {
    let mut selected: BTreeMap<(String, String), LearnedRate> = BTreeMap::new();
    let mut shadowed_implicit = 0;

    for rate in rates {
        if rate.source == Source::Implicit && !implicit.routes() {
            shadowed_implicit += 1;
            continue;
        }

        let key = (rate.model.as_str().to_owned(), rate.class.clone());
        match selected.get(&key) {
            Some(existing) if existing.source == Source::Verifier => {
                if rate.source == Source::Implicit {
                    shadowed_implicit += 1;
                }
            }
            Some(existing)
                if existing.source == rate.source
                    && existing.posterior.observations() >= rate.posterior.observations() => {}
            Some(existing) => {
                if existing.source == Source::Implicit {
                    shadowed_implicit += 1;
                }
                selected.insert(key, rate);
            }
            None => {
                selected.insert(key, rate);
            }
        }
    }

    EvidenceSelection {
        rates: selected.into_values().collect(),
        shadowed_implicit,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use coderoute_core::ModelId;
    use coderoute_store::outcomes::Posterior;

    fn rate(model: &str, class: &str, source: Source, accepted: u32, rejected: u32) -> LearnedRate {
        LearnedRate {
            model: ModelId::new(model),
            class: class.to_owned(),
            posterior: Posterior { accepted, rejected },
            effective: f64::from(accepted) / f64::from((accepted + rejected).max(1)),
            source,
        }
    }

    #[test]
    fn implicit_evidence_is_shadowed_by_default() {
        let selected = select_routing_rates(
            [rate("m", "class", Source::Implicit, 20, 0)],
            ImplicitOutcomePolicy::default(),
        );
        assert!(selected.rates.is_empty());
        assert_eq!(selected.shadowed_implicit, 1);
    }

    #[test]
    fn route_mode_admits_implicit_evidence_when_no_verifier_exists() {
        let selected = select_routing_rates(
            [rate("m", "class", Source::Implicit, 20, 0)],
            ImplicitOutcomePolicy::Route,
        );
        assert_eq!(selected.rates.len(), 1);
        assert_eq!(selected.rates[0].source, Source::Implicit);
        assert_eq!(selected.shadowed_implicit, 0);
    }

    #[test]
    fn verifier_evidence_supersedes_implicit_evidence_in_either_order() {
        let implicit = rate("m", "class", Source::Implicit, 20, 0);
        let verifier = rate("m", "class", Source::Verifier, 5, 15);

        for input in [
            vec![implicit.clone(), verifier.clone()],
            vec![verifier.clone(), implicit.clone()],
        ] {
            let selected = select_routing_rates(input, ImplicitOutcomePolicy::Route);
            assert_eq!(selected.rates.len(), 1);
            assert_eq!(selected.rates[0].source, Source::Verifier);
            assert_eq!(selected.shadowed_implicit, 1);
        }
    }
    #[test]
    fn verifier_outcomes_change_the_next_route_end_to_end() {
        use coderoute_catalog::{Catalog, MergedCatalog};
        use coderoute_core::{
            CacheParams, Constraints, DataPolicy, Decision, Declared, Measured, ModelCard, ModelId,
            PrefixHash, Pricing, RequestId, SessionKey, TenantId, Upstream, config::RouterPolicy,
        };
        use coderoute_router::{Preference, RouteRequest, select};
        use coderoute_store::{
            TraceStore,
            outcomes::{Report, Source, Verdict, session_id},
        };

        const CLASS: &str = "direct/rust/debug/xs/fewtools/first/nothink";
        let store = TraceStore::in_memory().unwrap();

        for (n, model, verdict) in [
            (1u8, "ollama_cloud:a", Verdict::Rejected),
            (2, "ollama_cloud:a", Verdict::Rejected),
            (3, "ollama_cloud:a", Verdict::Rejected),
            (4, "ollama_cloud:a", Verdict::Rejected),
            (5, "ollama_cloud:a", Verdict::Rejected),
            (6, "ollama_cloud:b", Verdict::Accepted),
            (7, "ollama_cloud:b", Verdict::Accepted),
            (8, "ollama_cloud:b", Verdict::Accepted),
            (9, "ollama_cloud:b", Verdict::Accepted),
            (10, "ollama_cloud:b", Verdict::Accepted),
        ] {
            let session = SessionKey::new(
                TenantId::local(),
                PrefixHash::of(&[n]),
                PrefixHash::of(b"anchor"),
            );
            let request_id = RequestId::new(format!("r{n}"));
            store
                .insert_decision(
                    &Decision::minimal(request_id.clone(), session.clone(), ModelId::new(model)),
                    "2026-08-10T00:00:00Z",
                )
                .unwrap();
            store.tag_context_class(&request_id, CLASS).unwrap();
            store
                .record_outcome_report(
                    &Report {
                        session: session_id(&session),
                        run_tag: String::new(),
                        verdict,
                        task_class: CLASS.to_owned(),
                        detail: String::new(),
                        source: Source::Verifier,
                    },
                    "2026-08-10T00:01:00Z",
                )
                .unwrap();
        }

        let card = |id: &str| ModelCard {
            id: ModelId::new(id),
            upstream: Upstream::OllamaCloud,
            upstream_model: id
                .split_once(":")
                .map(|(_, model)| model)
                .unwrap_or(id)
                .to_owned(),
            pinned_provider: None,
            family: "test".to_owned(),
            declared: Declared {
                context_window: 200_000,
                max_output_tokens: 8_192,
                supports_tools: true,
                supports_vision: false,
                supports_structured_output: false,
                supports_reasoning: false,
                pricing: Pricing::unknown(),
                cache: CacheParams::default(),
                data_policy: DataPolicy::Unknown,
                moderated: false,
                tokenizer_family: String::new(),
            },
            measured: Measured::default(),
            health: 1.0,
        };
        let mut catalog =
            MergedCatalog::build_from_cards(vec![card("ollama_cloud:a"), card("ollama_cloud:b")]);
        let request = RouteRequest {
            request_id: RequestId::new("next"),
            session: SessionKey::new(
                TenantId::local(),
                PrefixHash::of(b"route"),
                PrefixHash::of(b"anchor"),
            ),
            requested_model: "auto",
            constraints: Constraints::default(),
            failed: &[],
            preference: Preference::SubscriptionFirst,
            policy: RouterPolicy::Rules,
            health_floor: 0.5,
            provider_overhead_tokens: 512,
            task_class: CLASS,
            domain_classes: &[],
            usable_upstreams: &[],
            incumbent: None,
            switch_hysteresis: true,
        };

        let before = select(catalog.all(), None, &request).unwrap();
        assert_eq!(
            before.chosen.as_str(),
            "ollama_cloud:a",
            "the prior ties on model id"
        );

        let rates = store.success_posteriors(1, 1).unwrap();
        let selected = select_routing_rates(rates, ImplicitOutcomePolicy::Shadow);
        assert_eq!(selected.shadowed_implicit, 0);
        catalog.apply_success(selected.rates);

        let after = select(catalog.all(), None, &request).unwrap();
        assert_eq!(
            after.chosen.as_str(),
            "ollama_cloud:b",
            "stored verifier outcomes must alter the next real routing decision"
        );
        assert!(after.predicted_success > before.predicted_success);
    }
}
