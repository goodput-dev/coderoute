//! The M5 preflight-overhead property, printed rather than asserted.
//!
//! The unit tests in `lib.rs` assert the *shape* on deterministic work counters, which is
//! what belongs in CI. This prints the same sweep with wall-clock alongside, because a
//! shape that is technically right and still too slow to sit in front of every request
//! would pass those tests silently.
//!
//! Run with:
//!
//! ```text
//! cargo run --release --example preflight_sweep -p coderoute-fingerprint
//! ```

use std::time::Instant;

use coderoute_core::Dialect;
use coderoute_fingerprint::{Resume, fingerprint_resumed, fingerprint_value};
use serde_json::{Value, json};

/// A coding session's shape: a large fixed head, a conversation that grows.
fn session(turns: usize, filler: usize) -> Vec<u8> {
    let schema = json!({
        "name": "read_file",
        "description": "Read a file from disk and return its contents",
        "input_schema": { "type": "object",
                          "properties": { "path": { "type": "string" },
                                          "offset": { "type": "integer" } },
                          "required": ["path"] }
    });
    let messages: Vec<Value> = (0..turns)
        .map(|i| {
            json!({
                "role": if i % 2 == 0 { "user" } else { "assistant" },
                "content": format!("turn {i}: {}", "x".repeat(filler))
            })
        })
        .collect();
    serde_json::to_vec(&json!({
        "model": "auto",
        "tools": vec![schema; 30],
        "system": "You are a coding agent. ".repeat(400),
        "messages": messages
    }))
    .unwrap()
}

/// Median of several runs. A single timing on a loaded machine is noise.
fn time_it(mut f: impl FnMut()) -> f64 {
    let mut samples: Vec<f64> = (0..9)
        .map(|_| {
            let t = Instant::now();
            f();
            t.elapsed().as_secs_f64() * 1e6
        })
        .collect();
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    samples[samples.len() / 2]
}

fn main() {
    println!("preflight overhead — appending one turn to a session of N turns\n");
    println!(
        "{:>7} {:>12} {:>10} | {:>12} {:>9} | {:>12} {:>9} | {:>9} {:>9}",
        "turns",
        "body bytes",
        "~tokens",
        "cold bytes",
        "cold us",
        "warm bytes",
        "warm us",
        "parse us",
        "marginal"
    );
    println!("{}", "-".repeat(114));

    for turns in [8usize, 32, 128, 512, 2048, 8192] {
        let base = session(turns, 240);
        let (prior, _) = fingerprint_resumed(&base, Dialect::AnthropicMessages, None).unwrap();

        let mut next: Value = serde_json::from_slice(&base).unwrap();
        next["messages"]
            .as_array_mut()
            .unwrap()
            .push(json!({ "role": "user", "content": "append" }));
        let next = serde_json::to_vec(&next).unwrap();

        let (fp, cold) = fingerprint_resumed(&next, Dialect::AnthropicMessages, None).unwrap();
        let resume = Resume {
            preamble: prior.preamble,
            chain: &prior.chain,
            carried: prior.carried(),
        };
        let (_, warm) = fingerprint_resumed(&next, Dialect::AnthropicMessages, Some(resume))
            .expect("resumed fingerprint");

        let cold_us = time_it(|| {
            fingerprint_resumed(&next, Dialect::AnthropicMessages, None).unwrap();
        });
        let warm_us = time_it(|| {
            fingerprint_resumed(
                &next,
                Dialect::AnthropicMessages,
                Some(Resume {
                    preamble: prior.preamble,
                    chain: &prior.chain,
                    carried: prior.carried(),
                }),
            )
            .unwrap();
        });

        // The parse, measured on its own. The ingress performs it regardless — to
        // translate the request and to read `max_tokens` — so charging it to
        // fingerprinting overstates preflight's true cost.
        let parse_us = time_it(|| {
            let _: Value = serde_json::from_slice(&next).unwrap();
        });

        // What preflight actually adds on the request path: a resumed walk over an
        // already-parsed body. This is the number the shape claim is about.
        let parsed: Value = serde_json::from_slice(&next).unwrap();
        let marginal_us = time_it(|| {
            fingerprint_value(
                &parsed,
                Dialect::AnthropicMessages,
                Some(Resume {
                    preamble: prior.preamble,
                    chain: &prior.chain,
                    carried: prior.carried(),
                }),
            )
            .unwrap();
        });

        println!(
            "{:>7} {:>12} {:>10} | {:>12} {:>9.0} | {:>12} {:>9.0} | {:>9.0} {:>8.0}",
            turns,
            next.len(),
            fp.estimated_tokens,
            cold.message_bytes_hashed,
            cold_us,
            warm.message_bytes_hashed,
            warm_us,
            parse_us,
            marginal_us,
        );
    }

    println!(
        "\nThe target is a shape, not a speed: `warm bytes` must stay flat as turns grow.\n\
         A warm column that tracked `body bytes` would mean the resume path is not really\n\
         incremental, however fast it looks at small sizes.\n\
         \n\
         `warm us` still grows, because it includes the JSON parse — which is O(body) and\n\
         cannot be made incremental. `parse us` isolates that, and `marginal` is preflight\n\
         on an already-parsed request: what coderoute actually adds, given that the ingress\n\
         must parse the body anyway to translate it. Compare `marginal` against `parse us`,\n\
         not against zero."
    );
}
