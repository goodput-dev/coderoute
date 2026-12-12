//! How much thinking the request asks for.
//!
//! ## Why this is not a fourth axis
//!
//! Harness, ecosystem and kind are *axes*: each gets its own rollup level, because each isolates a
//! different way a model can fail and you want to ask about it independently. Thinking mode is not like
//! that. It belongs with size and tool count — a fact about the **shape** of the request.
//!
//! The distinction is load-bearing rather than tidy. The first rollup level already drops the entire
//! shape, so adding a shape dimension leaves the backoff hierarchy completely unchanged: no new levels,
//! no wider grid to fill, no bucket made harder to reach. Only the exact class becomes finer. Adding it
//! as an axis instead would have multiplied every rollup level by five for no benefit, because "how does
//! this model do with high reasoning effort, across all ecosystems and all kinds" is a question about
//! the *model*, which [`coderoute_core::Declared::supports_reasoning`] and its measured stats already
//! answer.
//!
//! ## Why detection here is exact rather than inferred
//!
//! The stack and the kind are guessed from wording. The thinking mode is usually *stated*: it is a
//! protocol field, and there is no need to infer what the client has already declared. So this reads the
//! request structure and only falls back to prose for the one case that is genuinely prose — the
//! keyword conventions a harness like Claude Code exposes to its users.
//!
//! ## What the router does and does not do with it
//!
//! Two things it does: a request asking for reasoning is constrained to models that support it, and the
//! mode forms part of the learning class, because a model's success genuinely differs with reasoning on.
//!
//! One thing it does not do, and worth stating plainly: coderoute does not *choose* the thinking budget.
//! When a client leaves it unspecified, that is an opportunity — reasoning tokens are billed as output,
//! so the choice moves cost by a large multiple and success along with it — but choosing would be an
//! action taken on the caller's behalf that changes both their bill and their latency. It needs its own
//! opt-in, and it is not built.

use serde_json::Value;

/// Reasoning budget bucketed by scale, not by vendor spelling.
///
/// Buckets rather than the raw number for the same reason sizes are bucketed: the exact budget is not
/// what varies model behaviour, the order of magnitude is, and a distinct class per budget value would
/// fragment evidence beyond use.
pub const LOW_BUDGET_TOKENS: u64 = 4_096;
/// Above this, treated as a high budget.
pub const MID_BUDGET_TOKENS: u64 = 16_384;

/// No thinking requested, or thinking explicitly disabled.
pub const NONE: &str = "nothink";
/// The model decides how much to think. Anthropic's `{"type": "adaptive"}`.
pub const ADAPTIVE: &str = "adaptive";

/// Prose keywords that harnesses expose to users, mapped to the effort they conventionally mean.
///
/// The one genuinely inferred part of this module. Ordered longest-first so `ultrathink` is not read as
/// `think` — the same prefix hazard that `react` and `react-native` posed for the stack vocabulary, and
/// here the shorter marker is a substring of the longer one in every case.
const KEYWORDS: &[(&str, &str)] = &[
    ("ultrathink", "high"),
    ("think harder", "high"),
    ("think hard", "mid"),
    ("megathink", "mid"),
    ("think step by step", "low"),
    ("think about it", "low"),
];

/// Bucket an explicit token budget.
fn budget_bucket(tokens: u64) -> &'static str {
    match tokens {
        0 => NONE,
        t if t < LOW_BUDGET_TOKENS => "low",
        t if t < MID_BUDGET_TOKENS => "mid",
        _ => "high",
    }
}

/// Normalise a vendor effort string. Unknown values read as adaptive rather than as none, because a
/// client that named an effort we do not recognise is still asking for reasoning.
fn effort_bucket(effort: &str) -> &'static str {
    match effort.to_ascii_lowercase().as_str() {
        "none" | "off" | "disabled" => NONE,
        "minimal" | "low" => "low",
        "medium" | "mid" => "mid",
        "high" | "max" | "maximum" => "high",
        _ => ADAPTIVE,
    }
}

/// The thinking mode a request asks for.
///
/// `body` is the parsed request; `prose` is the text already available for marker scanning, used only
/// for the harness keyword conventions.
pub fn detect(body: &Value, prose: &[u8]) -> &'static str {
    // Anthropic: `thinking: {type, budget_tokens}`. Checked first because it is the most explicit form
    // and the only one that distinguishes adaptive from a fixed budget.
    if let Some(thinking) = body.get("thinking") {
        // A budget wins over the type: `{"type": "enabled", "budget_tokens": 20000}` is a high-effort
        // request, and reporting it as merely "enabled" would lose the scale that matters.
        if let Some(budget) = thinking.get("budget_tokens").and_then(Value::as_u64) {
            return budget_bucket(budget);
        }
        return match thinking.get("type").and_then(Value::as_str) {
            Some("disabled") | Some("none") => NONE,
            Some(_) | None => ADAPTIVE,
        };
    }

    // OpenAI chat: `reasoning_effort`. Responses and OpenRouter: `reasoning: {effort|max_tokens}`.
    if let Some(effort) = body.get("reasoning_effort").and_then(Value::as_str) {
        return effort_bucket(effort);
    }
    if let Some(reasoning) = body.get("reasoning") {
        if reasoning.get("exclude").and_then(Value::as_bool) == Some(true) {
            // `exclude` suppresses the reasoning *output*, not the reasoning itself, so the model still
            // thinks and still bills for it. Reporting this as `nothink` would understate the cost.
            return ADAPTIVE;
        }
        if let Some(budget) = reasoning
            .get("max_tokens")
            .and_then(Value::as_u64)
            .or_else(|| reasoning.get("budget_tokens").and_then(Value::as_u64))
        {
            return budget_bucket(budget);
        }
        if let Some(effort) = reasoning.get("effort").and_then(Value::as_str) {
            return effort_bucket(effort);
        }
        return ADAPTIVE;
    }

    // Nothing declared. Fall back to the keyword conventions, which are the only case where the mode
    // really is expressed in prose.
    let window = &prose[..prose.len().min(crate::stack::SCAN_WINDOW)];
    let text = String::from_utf8_lossy(window).to_lowercase();
    for (keyword, bucket) in KEYWORDS {
        if text.contains(keyword) {
            return bucket;
        }
    }
    NONE
}

/// Whether the request is asking the model to reason at all.
///
/// Drives the feasibility filter: a request that wants reasoning must not be routed to a model that
/// cannot produce it. Before this existed, `RequiredCapability::Reasoning` was defined, matched in
/// `ModelCard::satisfies`, covered by tests — and set by nothing, so the constraint never applied to a
/// real request.
pub fn wants_reasoning(mode: &str) -> bool {
    mode != NONE
}

/// Every mode label. The denominator for coverage.
pub fn all_modes() -> &'static [&'static str] {
    &[NONE, "low", "mid", "high", ADAPTIVE]
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn mode(body: Value) -> &'static str {
        let prose = body.to_string();
        detect(&body, prose.as_bytes())
    }

    #[test]
    fn every_vendor_spelling_maps_to_one_scale() {
        // Three protocols say this three ways. The class has to be comparable across them, or a model's
        // evidence would split by which dialect happened to ask.
        assert_eq!(mode(json!({"thinking": {"type": "adaptive"}})), ADAPTIVE);
        assert_eq!(mode(json!({"reasoning_effort": "high"})), "high");
        assert_eq!(mode(json!({"reasoning": {"effort": "high"}})), "high");
        assert_eq!(
            mode(json!({"thinking": {"type": "enabled", "budget_tokens": 20_000}})),
            "high"
        );
        assert_eq!(mode(json!({"reasoning": {"max_tokens": 20_000}})), "high");
    }

    #[test]
    fn a_budget_beats_a_bare_type() {
        // `{"type": "enabled", "budget_tokens": 32000}` is a very different request from
        // `{"type": "enabled"}`, and collapsing both to "enabled" would lose the scale that matters —
        // reasoning tokens are billed as output, so the budget is most of the cost.
        assert_eq!(mode(json!({"thinking": {"type": "enabled"}})), ADAPTIVE);
        assert_eq!(
            mode(json!({"thinking": {"type": "enabled", "budget_tokens": 1_024}})),
            "low"
        );
        assert_eq!(
            mode(json!({"thinking": {"type": "enabled", "budget_tokens": 8_192}})),
            "mid"
        );
        assert_eq!(
            mode(json!({"thinking": {"type": "enabled", "budget_tokens": 32_768}})),
            "high"
        );
    }

    #[test]
    fn excluding_the_output_is_not_disabling_the_thinking() {
        // `exclude` suppresses reasoning from the response; the model still reasons and still bills for
        // it. Reading this as `nothink` would understate cost and mislabel the class.
        assert_eq!(mode(json!({"reasoning": {"exclude": true}})), ADAPTIVE);
        assert!(wants_reasoning(mode(
            json!({"reasoning": {"exclude": true}})
        )));
    }

    #[test]
    fn absence_and_disabled_are_both_nothink() {
        assert_eq!(mode(json!({"messages": []})), NONE);
        assert_eq!(mode(json!({"thinking": {"type": "disabled"}})), NONE);
        assert_eq!(mode(json!({"reasoning_effort": "none"})), NONE);
        assert_eq!(mode(json!({"thinking": {"budget_tokens": 0}})), NONE);
        assert!(!wants_reasoning(NONE));
    }

    #[test]
    fn an_unrecognised_effort_still_asks_for_reasoning() {
        // A vendor adding a new effort name must not silently become "no reasoning", which would route
        // the request to a model that cannot produce any.
        let m = mode(json!({"reasoning_effort": "extreme"}));
        assert_eq!(m, ADAPTIVE);
        assert!(wants_reasoning(m));
    }

    #[test]
    fn keyword_conventions_are_read_longest_first() {
        // `think` is a substring of `ultrathink`, and `think hard` of `think harder`. Shortest-first
        // matching would read every one of these as the weakest mode — the same prefix hazard that
        // `react` inside `react-native` posed for the stack vocabulary.
        let cases = [
            ("Please ultrathink about this migration.", "high"),
            ("think harder about the locking here", "high"),
            ("think hard about the schema", "mid"),
            ("Let us think step by step.", "low"),
        ];
        for (prose, want) in cases {
            let body = json!({"messages": [{"role": "user", "content": prose}]});
            assert_eq!(
                detect(&body, body.to_string().as_bytes()),
                want,
                "{prose:?}"
            );
        }
    }

    #[test]
    fn a_declared_field_beats_a_keyword() {
        // If the client stated a mode, that is the answer; prose is a fallback for when it did not.
        let body = json!({
            "reasoning_effort": "low",
            "messages": [{"role": "user", "content": "ultrathink about this"}]
        });
        assert_eq!(detect(&body, body.to_string().as_bytes()), "low");
    }

    #[test]
    fn the_output_is_always_from_the_closed_vocabulary() {
        for body in [
            json!({"reasoning_effort": "../../etc/passwd"}),
            json!({"thinking": {"type": "acme-internal-mode-7"}}),
            json!({"reasoning": {"effort": {"nested": "object"}}}),
            json!({"thinking": "not-an-object"}),
            json!({"reasoning_effort": 42}),
        ] {
            let m = mode(body.clone());
            assert!(
                all_modes().contains(&m),
                "{m} escaped the vocabulary for {body}"
            );
        }
    }
}
