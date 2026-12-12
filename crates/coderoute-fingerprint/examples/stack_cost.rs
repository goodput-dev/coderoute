//! What stack detection costs on the request path, in release.
//!
//! Preflight overhead is a measured property of this system — flat at roughly 40µs across a 129×
//! size range, because analysis is proportional to *changed* state rather than total context. Adding
//! a marker scan to every request could quietly slope that line, so the cost is measured rather than
//! assumed. A unit test can assert the *shape* (bounded, not scaling); only a release run can say
//! whether the constant fits the budget.

use coderoute_fingerprint::stack;

fn main() {
    let realistic = br#"{"model":"auto","tools":[{"type":"function","function":{"name":"apply_patch",
        "description":"Apply a unified diff to a file in the repository"}}],
        "messages":[{"role":"system","content":"You are working in a Terraform monorepo. The aws
        provider is pinned to 5.x in versions.tf and every module uses for_each rather than count."},
        {"role":"user","content":"terraform plan wants to replace the aws_s3_bucket in
        modules/storage/main.tf. Work out why and fix it without destroying the bucket."}]}"#;

    // The window is the worst case: everything past it is free, so a body at or above SCAN_WINDOW
    // costs the most detection can ever cost.
    let mut worst = String::from_utf8_lossy(realistic).into_owned();
    worst.push_str(&"context line that mentions nothing in particular\n".repeat(700));
    assert!(
        worst.len() >= stack::SCAN_WINDOW,
        "worst case must fill the window"
    );

    let mut huge = worst.clone();
    huge.push_str(&"x".repeat(1_000_000));

    // Warm the lazily-built automaton so construction is not charged to the first sample.
    stack::detect(realistic);

    // One println per line: a `\`-continued literal keeps its source indentation and renders wrong.
    println!("stack detection cost (release)");
    println!("  window = {} bytes", stack::SCAN_WINDOW);
    println!("  automaton = {} bytes", stack::automaton_heap_bytes());
    println!();
    println!(
        "  {:<24} {:>8}  {:>10}  {:>8}",
        "body", "bytes", "per call", "verdict"
    );

    for (label, body) in [
        ("realistic request", realistic.as_slice()),
        ("at the window", worst.as_bytes()),
        ("1MB past the window", huge.as_bytes()),
    ] {
        let runs = 2_000;
        let start = std::time::Instant::now();
        for _ in 0..runs {
            std::hint::black_box(stack::detect(std::hint::black_box(body)));
        }
        let per_call = start.elapsed() / runs;
        println!(
            "  {label:<24} {:>8} {per_call:>12.2?}  {:>8}",
            body.len(),
            stack::detect(body)
        );
    }

    println!();
    println!(
        "The last two rows are the claim: everything past the window is free, so a repository"
    );
    println!("dump costs no more than a 32KB request. Compare against the ~40µs preflight budget.");
}
