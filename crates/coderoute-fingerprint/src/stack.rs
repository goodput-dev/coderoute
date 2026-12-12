//! Which application-development ecosystem a request is working in.
//!
//! ## Why this is the dimension that matters
//!
//! [`crate::context_class`] began as size, tool count and continuation. Those describe how *large* a
//! problem is. None of them describes what it *is*, and capability does not vary with size nearly as
//! much as it varies with ecosystem: a model fluent in Python and React can be materially worse at
//! Terraform's HCL or at Rust's borrow checker, and pooling those into one success rate averages two
//! unrelated abilities into a number that describes neither.
//!
//! So this adds the axis a developer would actually name first — the stack.
//!
//! ## Why a closed vocabulary, and why it stays content-free
//!
//! The output is always one of the [`STACKS`] labels. Never a substring of the request, never a file
//! path, never a package name the caller invented. That is what keeps the k-anonymous pooling
//! argument intact: `iac` says the request looked like infrastructure-as-code work, which is true of
//! a large fraction of everyone's traffic and identifies no one.
//!
//! Detection is by marker — well-known ecosystem tokens that appear in imports, config filenames and
//! tool descriptions. Markers are evidence, not output. A request whose markers are unrecognised is
//! `other`, which is a real bucket that learns like any other rather than a silent failure.
//!
//! ## Why the scan is bounded
//!
//! Preflight overhead is a measured property of this system: flat, ~40µs, across a 129× size range,
//! because analysis is proportional to *changed* state rather than total context. A marker scan over
//! the whole body would be O(total bytes) and would quietly convert that flat line into a sloped one.
//!
//! So the scan reads at most [`SCAN_WINDOW`] bytes. This is not merely a budget: the markers live in
//! the preamble — system prompt, tool definitions, the first user turn — because that is where a
//! harness states what it is working on. A 900KB repository dump appended to the conversation
//! contains no ecosystem evidence that its first 32KB lacks.

/// How much of the request to examine. See the module docs: the limit exists so cost does not scale
/// with context, and it loses nothing because ecosystem evidence is front-loaded.
pub const SCAN_WINDOW: usize = 32 * 1024;

/// The vocabulary, in tie-break priority order.
///
/// Grouping is a judgement call and worth stating plainly: these are grouped by *what a model has to
/// know*, not by language alone. `pyweb` and `pydata` are both Python and are separated because
/// request-handling and dataframe work draw on different knowledge; `web` spans several frameworks
/// and is not separated because component work looks much the same across them.
///
/// Order matters only for ties — the winner is whichever bucket matches the most distinct markers.
/// Narrower, more distinctive ecosystems come first so that a request mentioning both Terraform and a
/// bit of shell reads as `iac`, and one naming Kubernetes primitives on GKE reads as `k8s`.
pub const STACKS: &[(&str, &[&str])] = &[
    // Kubernetes before the clouds: a GKE or EKS request is Kubernetes work that happens to be hosted,
    // and the container-orchestration knowledge is the binding constraint rather than the provider's.
    // Plurality decides in practice — a request naming three k8s primitives and one cloud service reads
    // as k8s on count alone — and this ordering only settles genuine ties.
    (
        "k8s",
        &[
            "kubernetes",
            "apiversion:",
            "kubectl",
            "helm",
            "kustomize",
            "dockerfile",
            "docker-compose",
            "containerport",
            "kind: deployment",
            "kind: service",
            "poddisruptionbudget",
            "statefulset",
            "networkpolicy",
            "readinessprobe",
            "livenessprobe",
            "hpa",
            "horizontalpodautoscaler",
            "configmap",
            "namespace:",
            "initcontainer",
            "nodepool",
            "node pool",
        ],
    ),
    // The three clouds, each its own ecosystem for the same reason `pyweb` and `pydata` are separate:
    // what a model has to *know* differs. AWS IAM policy documents, GCP's authoritative IAM bindings and
    // Azure's NSG priority rules are three unrelated bodies of knowledge, and one pooled `iac` rate
    // describes none of them. This is the single most common thing people actually ask an agent about.
    (
        "aws",
        &[
            "aws_",
            "arn:aws",
            "s3 bucket",
            "s3://",
            "dynamodb",
            "lambda",
            "sqs",
            "cloudfront",
            "cloudwatch",
            "route53",
            "aws iam",
            "ec2",
            "eks",
            "ecs",
            "rds",
            "aws provider",
            "target group",
            "security group",
            "boto3",
            "aws cli",
        ],
    ),
    (
        "gcp",
        &[
            "google_",
            "gcloud",
            "gke",
            "cloud run",
            "bigquery",
            "pub/sub",
            "pubsub",
            "firestore",
            "cloud sql",
            "workload identity",
            "gcs bucket",
            "app engine",
            "cloud build",
            "google cloud",
            "cloud functions",
            "artifact registry",
        ],
    ),
    (
        "azure",
        &[
            "azurerm_",
            "azure",
            "aks",
            "app service",
            "network security group",
            "managed identity",
            "cosmos db",
            "blob storage",
            "resource group",
            "az cli",
            "key vault",
            "application gateway",
        ],
    ),
    // Cloud-agnostic infrastructure as code: Terraform or Ansible with no provider named, or a question
    // about the tooling itself rather than about what it provisions.
    (
        "iac",
        &[
            "terraform",
            "resource \"aws_",
            "provider \"",
            ".tf",
            "hcl",
            "pulumi",
            "cloudformation",
            "ansible",
            "playbook",
            "bicep",
            "terragrunt",
            "tfstate",
            "for_each",
            "terraform plan",
            "terraform apply",
        ],
    ),
    (
        "ci",
        &[
            "github/workflows",
            "actions/checkout",
            "gitlab-ci",
            "jenkinsfile",
            "runs-on:",
            "circleci",
            "buildkite",
        ],
    ),
    (
        "mobile",
        &[
            "swiftui",
            "uikit",
            "xcodeproj",
            "androidmanifest",
            "jetpack compose",
            "flutter",
            "pubspec",
            "react-native",
            "cocoapods",
        ],
    ),
    (
        "pydata",
        &[
            "import pandas",
            "import numpy",
            "import polars",
            "sklearn",
            "matplotlib",
            "ipynb",
            "dataframe",
            "pytorch",
            "import torch",
            "pyspark",
        ],
    ),
    (
        "pyweb",
        &[
            "django",
            "fastapi",
            "from flask",
            "import flask",
            "sqlalchemy",
            "pydantic",
            "wsgi",
            "asgi",
            "uvicorn",
            "requirements.txt",
            "pyproject.toml",
            "rest framework",
            "rest_framework",
            "apiview",
            "celery",
            "queryset",
            "serializer",
            "manage.py",
            "settings.py",
        ],
    ),
    (
        "web",
        &[
            "react",
            "next.js",
            "usestate",
            "useeffect",
            "jsx",
            "tsx",
            "vue",
            "svelte",
            "angular",
            "tailwind",
            "vite",
        ],
    ),
    (
        "node",
        &[
            "express",
            "nestjs",
            "fastify",
            "package.json",
            "node_modules",
            "require(",
            "npm run",
            "tsconfig",
            "middleware",
        ],
    ),
    (
        "jvm",
        &[
            "springframework",
            "@restcontroller",
            "@springbootapplication",
            "build.gradle",
            "pom.xml",
            "public class",
            "kotlin",
            "maven",
            "spring boot",
            "springboot",
            "@service",
            "@entity",
            "@autowired",
            "@repository",
            "@transactional",
            "jpa",
            "gradle",
            "hibernate",
            "bigdecimal",
        ],
    ),
    (
        "rust",
        &[
            "cargo.toml",
            "fn main()",
            "impl ",
            "&mut ",
            "tokio",
            "axum",
            "serde",
            "unwrap()",
            "-> result<",
        ],
    ),
    (
        "go",
        &[
            "package main",
            "func (",
            "go.mod",
            "gofmt",
            "err != nil",
            "goroutine",
            "gin.",
            "grpc",
            "gin.context",
            ":= ",
            "defer ",
            "interface{}",
            "go 1.",
            "c.json(",
            "gorm",
        ],
    ),
    (
        "ruby",
        &[
            "rails",
            "gemfile",
            "activerecord",
            "def self.",
            "end\nend",
            "rspec",
            "bundler",
        ],
    ),
    (
        "php",
        &[
            "laravel",
            "symfony",
            "composer.json",
            "<?php",
            "$this->",
            "eloquent",
            "artisan",
        ],
    ),
    (
        "dotnet",
        &[
            "asp.net",
            "csproj",
            "namespace ",
            "iactionresult",
            "entityframework",
            "nuget",
            "dotnet ",
            "public async task",
        ],
    ),
    (
        "sql",
        &[
            "create table",
            "alter table",
            "select ",
            "postgres",
            "mysql",
            "migration",
            "primary key",
            "foreign key",
            "prisma",
        ],
    ),
    (
        "shell",
        &[
            "#!/bin/bash",
            "#!/bin/sh",
            "makefile",
            "shellcheck",
            "$(",
            "zsh",
            "systemd",
        ],
    ),
];

/// The label for a request whose ecosystem is unrecognised.
///
/// A real bucket, not an error. Plenty of legitimate traffic is prose, planning or a language not in
/// the vocabulary, and it should accumulate its own success rate rather than be excluded from
/// learning or misfiled into a stack it is not.
pub const OTHER: &str = "other";

/// How many markers a stack needs before it is claimed.
///
/// One marker is too little. `middleware`, `select `, `impl ` and `migration` all occur in prose and
/// in unrelated code; a single hit would misfile requests confidently. Two independent markers is a
/// much weaker coincidence, and the cost of demanding it is only that some genuine requests land in
/// [`OTHER`] — which learns anyway.
pub const MIN_MARKERS: usize = 2;

/// Every marker in one automaton, with the stack each belongs to.
///
/// ## Why an automaton rather than a loop of `contains`
///
/// The obvious implementation — lowercase the window, then `contains` each marker — is a hundred and
/// thirty passes over 32KB, about four megabytes of scanning per request. Against a preflight budget
/// of roughly forty microseconds that is three orders of magnitude too slow, and it is slow in
/// proportion to the *number of markers*, so the vocabulary could never grow.
///
/// Aho-Corasick matches all markers in a single pass, linear in the window and effectively
/// independent of how many patterns there are. Case-insensitivity is handled inside the automaton,
/// which also removes the 32KB lowercase allocation the naive version needed on every request.
///
/// Built once. The construction cost is real (thousands of times a single scan) and belongs at
/// startup, not on the request path.
/// Which axis and which bucket a pattern belongs to.
///
/// Both axes share one automaton because they share one scan. Two automata would mean two passes over
/// the window for no benefit — the markers do not interact, so a single pass can attribute each match
/// to whichever axis owns it.
#[derive(Clone, Copy)]
enum Owner {
    Stack(usize),
    Kind(usize),
}

static MARKERS: std::sync::LazyLock<(aho_corasick::AhoCorasick, Vec<Owner>)> =
    std::sync::LazyLock::new(|| {
        let mut patterns = Vec::new();
        let mut owner = Vec::new();
        for (index, (_, markers)) in STACKS.iter().enumerate() {
            for marker in *markers {
                patterns.push(*marker);
                owner.push(Owner::Stack(index));
            }
        }
        for (index, (_, markers)) in crate::kind::KINDS.iter().enumerate() {
            for marker in *markers {
                patterns.push(*marker);
                owner.push(Owner::Kind(index));
            }
        }
        let automaton = aho_corasick::AhoCorasick::builder()
            .ascii_case_insensitive(true)
            // Leftmost-longest, which buys both correctness and speed.
            //
            // Speed: it permits a DFA and non-overlapping iteration. Overlapping search runs on the
            // NFA instead and measured 113µs over the window — nearly 3x the whole preflight budget.
            //
            // Correctness: one marker in this vocabulary is a prefix of another — `react` sits inside
            // `react-native`, in a different stack. Under the default semantics a React Native request
            // would report `react`, resume past it, never see `react-native`, and lean `web`. Longest
            // -match-wins is exactly the rule that resolves that, so the fast path is also the right
            // one rather than a trade against it.
            .match_kind(aho_corasick::MatchKind::LeftmostLongest)
            .kind(Some(aho_corasick::AhoCorasickKind::DFA))
            .build(&patterns)
            .expect("the marker vocabulary is a compile-time constant");
        (automaton, owner)
    });

/// How much memory the marker automaton occupies.
///
/// Reported rather than assumed: forcing a DFA trades memory for throughput (256 bytes per state
/// against a contiguous NFA's few), and a vocabulary of this size could plausibly cost megabytes. If
/// it ever does, that is a reason to reconsider — so the number is measurable rather than folklore.
pub fn automaton_heap_bytes() -> usize {
    MARKERS.0.memory_usage()
}

/// Identify the ecosystem from the leading bytes of a request.
///
/// Returns one of [`STACKS`]' labels or [`OTHER`]. The return type is `&'static str` on purpose: it
/// is structurally impossible for this function to leak request content into the class.
pub fn detect(body: &[u8]) -> &'static str {
    detect_stack_and_kind(body).0
}

/// Identify the ecosystem *and* the kind of work in one pass.
///
/// The request path wants both, and they are derived from the same scan of the same window, so
/// computing them together costs one traversal instead of two.
/// Kind alone, scanned over text the caller chose.
///
/// Exists because the two axes want *different* windows, which the single front-loaded scan hid.
/// [`detect_stack_and_kind`] reads the head of the body, on the documented and correct reasoning that
/// ecosystem evidence is front-loaded — a harness states what it is working on in the system prompt and
/// tool definitions, and a repository dump appended later adds no ecosystem evidence.
///
/// That reasoning holds for the stack and fails for the kind, because the kind of work is the one thing
/// in a session that *does* change. The newest user turn sits at the end of the body, so a front-loaded
/// scan pins the kind to whatever the session opened with. Measured: a five-turn session
/// architect → plan → implement → debug → review classified every turn as `plan`, the kind of turn two,
/// including the debug turn. The router then looked up planning rates on a debugging turn, preferred the
/// model that plans well, found it was already the incumbent, and held — so the switch it exists to make
/// was never even considered. Mid-session switching was structurally impossible, and nothing in the
/// switch logic was wrong.
///
/// The window still bounds the work, so preflight cost stays flat in total context.
pub fn detect_kind(text: &[u8]) -> &'static str {
    let window = &text[..text.len().min(SCAN_WINDOW)];
    let (automaton, owner) = &*MARKERS;
    let mut seen = vec![false; owner.len()];
    let mut kind_hits = [0usize; crate::kind::KINDS.len()];
    for m in automaton.find_iter(window) {
        let pattern = m.pattern().as_usize();
        if std::mem::replace(&mut seen[pattern], true) {
            continue;
        }
        if let Owner::Kind(i) = owner[pattern] {
            kind_hits[i] += 1;
        }
    }
    resolve_kind(&kind_hits)
}

/// The kind axis resolves by *priority*, not plurality: the first kind that clears the threshold wins,
/// however many markers a later one has.
///
/// This differs from the stack deliberately. For an ecosystem, more markers really is more evidence — a
/// file mentioning Terraform six ways is more likely IaC than one mentioning it twice. For a kind it is
/// not: "write tests for this function, which currently fails and returns the wrong value" carries more
/// debugging vocabulary than testing vocabulary, and it is unambiguously a request for tests. Describing
/// a symptom is how people *motivate* every kind of work, so symptom words are common to all of them and
/// must not outvote the specific ask.
///
/// Plurality was the first implementation and it contradicted the documented ordering, which is why
/// `implement` being checked last only works under priority.
fn resolve_kind(kind_hits: &[usize]) -> &'static str {
    crate::kind::KINDS
        .iter()
        .enumerate()
        .find(|(index, _)| kind_hits[*index] >= crate::kind::MIN_MARKERS)
        .map_or(crate::kind::OTHER, |(_, (label, _))| *label)
}

pub fn detect_stack_and_kind(body: &[u8]) -> (&'static str, &'static str) {
    let window = &body[..body.len().min(SCAN_WINDOW)];
    let (automaton, owner) = &*MARKERS;

    // Which *distinct* markers were seen, per bucket. Distinct matters: a Rust file containing `impl `
    // five hundred times offers one piece of evidence, not five hundred, and counting occurrences
    // would let a single repeated token outvote a genuinely broader match.
    let mut seen = vec![false; owner.len()];
    let mut stack_hits = [0usize; STACKS.len()];
    let mut kind_hits = [0usize; crate::kind::KINDS.len()];
    for m in automaton.find_iter(window) {
        let pattern = m.pattern().as_usize();
        if std::mem::replace(&mut seen[pattern], true) {
            continue;
        }
        match owner[pattern] {
            Owner::Stack(i) => stack_hits[i] += 1,
            Owner::Kind(i) => kind_hits[i] += 1,
        }
    }

    // Strictly greater in both cases, so the first bucket in declaration order wins a tie.
    // Declaration order is most-distinctive-first, which is why an infrastructure request that also
    // mentions shell reads as `iac`, and a review that happens to add an endpoint reads as `review`.
    let mut best_stack: Option<(&'static str, usize)> = None;
    for (index, (label, _)) in STACKS.iter().enumerate() {
        if stack_hits[index] >= MIN_MARKERS && best_stack.is_none_or(|(_, b)| stack_hits[index] > b)
        {
            best_stack = Some((label, stack_hits[index]));
        }
    }
    // See `resolve_kind` for why the kind axis resolves by priority rather than plurality.
    (
        best_stack.map_or(OTHER, |(l, _)| l),
        resolve_kind(&kind_hits),
    )
}

/// Every knowledge domain a request draws on, strongest first.
///
/// ## Why a set and not a winner
///
/// [`detect`] returns the single strongest ecosystem, and for keying a learning bucket that is right —
/// one primary domain keeps cardinality bounded. But it is not the whole truth about the request.
/// Provisioning an EKS cluster with Terraform on AWS needs three separate libraries of knowledge, and a
/// model fluent in AWS and weak at Kubernetes will fail it however good its AWS rate looks.
///
/// Capability across domains is **conjunctive**: the request succeeds only if the model knows enough of
/// each. So the domains a request touches are worth knowing separately from the one it is filed under,
/// and [`coderoute_core::ModelCard::predicted_success_across`] takes the minimum rather than the rate of
/// whichever domain happened to score highest.
///
/// Ordered by marker count, so the first element is the same answer [`detect`] gives. Ties resolve by
/// declaration order, keeping the result deterministic.
pub fn detect_domains(body: &[u8]) -> Vec<&'static str> {
    let window = &body[..body.len().min(SCAN_WINDOW)];
    let (automaton, owner) = &*MARKERS;
    let mut seen = vec![false; owner.len()];
    let mut hits = [0usize; STACKS.len()];
    for m in automaton.find_iter(window) {
        let pattern = m.pattern().as_usize();
        if std::mem::replace(&mut seen[pattern], true) {
            continue;
        }
        if let Owner::Stack(i) = owner[pattern] {
            hits[i] += 1;
        }
    }

    let mut domains: Vec<(&'static str, usize, usize)> = STACKS
        .iter()
        .enumerate()
        .filter(|(i, _)| hits[*i] >= MIN_MARKERS)
        .map(|(i, (label, _))| (*label, hits[i], i))
        .collect();
    // Strongest first; declaration order breaks ties so the list cannot reorder run to run.
    domains.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.2.cmp(&b.2)));
    domains.into_iter().map(|(l, _, _)| l).collect()
}

/// Which markers in the vocabulary a body exercises, as `(axis, bucket, marker)` triples.
///
/// For the coverage map rather than for routing. A marker that no corpus entry ever matches is
/// unverified vocabulary: it might be correct, or it might be a typo or an obsolete package name that
/// silently never fires. Only enumerating actual matches can tell the difference, and guessing from
/// the list cannot.
pub fn matched_markers(body: &[u8]) -> Vec<(&'static str, &'static str, &'static str)> {
    let window = &body[..body.len().min(SCAN_WINDOW)];
    let (automaton, owner) = &*MARKERS;
    let mut seen = vec![false; owner.len()];
    let mut out = Vec::new();
    for m in automaton.find_iter(window) {
        let pattern = m.pattern().as_usize();
        if std::mem::replace(&mut seen[pattern], true) {
            continue;
        }
        out.push(match owner[pattern] {
            Owner::Stack(i) => (
                "stack",
                STACKS[i].0,
                STACKS[i].1[marker_offset(pattern, i, true)],
            ),
            Owner::Kind(i) => (
                "kind",
                crate::kind::KINDS[i].0,
                crate::kind::KINDS[i].1[marker_offset(pattern, i, false)],
            ),
        });
    }
    out
}

/// Recover a pattern's position within its own bucket's marker list.
///
/// Patterns are concatenated across buckets when the automaton is built, so a global pattern id has to
/// be rebased to index the bucket it belongs to.
fn marker_offset(pattern: usize, bucket: usize, is_stack: bool) -> usize {
    let mut base = 0;
    if is_stack {
        for (_, markers) in STACKS.iter().take(bucket) {
            base += markers.len();
        }
    } else {
        for (_, markers) in STACKS.iter() {
            base += markers.len();
        }
        for (_, markers) in crate::kind::KINDS.iter().take(bucket) {
            base += markers.len();
        }
    }
    pattern - base
}

/// Every marker in the vocabulary, as `(axis, bucket, marker)`. The denominator of lexical coverage.
pub fn all_markers() -> Vec<(&'static str, &'static str, &'static str)> {
    let mut out = Vec::new();
    for (label, markers) in STACKS {
        out.extend(markers.iter().map(|m| ("stack", *label, *m)));
    }
    for (label, markers) in crate::kind::KINDS {
        out.extend(markers.iter().map(|m| ("kind", *label, *m)));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_common_setups_are_recognised() {
        // One case per ecosystem, written the way a harness would actually present it, because a
        // marker list that only matches its own test strings is worthless.
        let cases: &[(&str, &str)] = &[
            (
                "web",
                "In src/components/Cart.tsx the useState hook resets on every render; \
                 the Vite build also warns about a missing key prop in the JSX list.",
            ),
            (
                "pyweb",
                "Our FastAPI service returns 500 on POST /orders. The Pydantic model rejects \
                 the payload before SQLAlchemy is reached.",
            ),
            (
                "pydata",
                "import pandas as pd — the dataframe join in etl.py drops rows silently, \
                 and the numpy dtype changes to object.",
            ),
            (
                "iac",
                "terraform plan shows the aws_s3_bucket being replaced. \
                 The provider \"aws\" block pins 5.x and main.tf uses a for_each.",
            ),
            (
                "k8s",
                "The Deployment never becomes ready. kubectl describe shows the containerPort \
                 mismatched against the Service, and the Helm values omit the probe.",
            ),
            (
                "go",
                "package main — the handler in server.go ignores err != nil and the \
                 goroutine leaks on cancel. go.mod pins 1.22.",
            ),
            (
                "rust",
                "Cargo.toml has tokio with rt-multi-thread. The axum handler takes &mut self \
                 and will not compile.",
            ),
            (
                "jvm",
                "The @RestController in OrderService throws on null. \
                 build.gradle pulls springframework 6 and the public class is not annotated.",
            ),
            (
                "ci",
                "The job fails at actions/checkout. .github/workflows/ci.yml sets runs-on: \
                 ubuntu-latest but the cache key never hits.",
            ),
            (
                "mobile",
                "The SwiftUI view does not update when the model changes, \
                 and the Xcodeproj build fails on the UIKit bridge.",
            ),
            (
                "sql",
                "The migration adds a foreign key before the primary key exists, \
                 so Postgres rejects the ALTER TABLE.",
            ),
            (
                "node",
                "The Express middleware calls next() twice. package.json runs tsc and \
                 tsconfig has strict off.",
            ),
            (
                "php",
                "<?php the Laravel Eloquent relation returns null; \
                 composer.json pins 10.x and $this->user is unset.",
            ),
            (
                "ruby",
                "The Rails ActiveRecord scope N+1s on index. \
                 Gemfile locks rspec at 3.12.",
            ),
            (
                "dotnet",
                "The ASP.NET IActionResult returns 204 instead of 200. \
                 The csproj targets net8.0 and EntityFramework tracks the entity.",
            ),
            (
                "shell",
                "#!/bin/bash — the Makefile target fails because $(shell git rev-parse) \
                 is empty in CI.",
            ),
        ];
        for (want, text) in cases {
            assert_eq!(detect(text.as_bytes()), *want, "misidentified: {text:?}");
        }
    }

    #[test]
    fn a_request_can_draw_on_several_knowledge_domains() {
        // The case a single winner cannot express. Provisioning EKS with Terraform on AWS needs three
        // separate libraries of knowledge, and a model fluent in AWS and weak at Kubernetes will fail it
        // whatever its AWS rate says.
        let body = b"terraform apply on the EKS cluster: main.tf provisions aws_eks_cluster and                      aws_iam_role, then kubectl applies the Deployment and its readinessProbe against                      the new nodepool.";
        let domains = detect_domains(body);
        assert!(
            domains.len() >= 3,
            "expected several domains, got {domains:?}"
        );
        for want in ["k8s", "aws", "iac"] {
            assert!(domains.contains(&want), "{want} missing from {domains:?}");
        }
        // The first element is the same answer `detect` gives, so the two cannot disagree.
        assert_eq!(domains[0], detect(body));
    }

    #[test]
    fn a_single_domain_request_yields_exactly_one() {
        let body = b"The Rails ActiveRecord scope N+1s on index. Gemfile locks rspec at 3.12.";
        assert_eq!(detect_domains(body), vec!["ruby"]);
    }

    #[test]
    fn a_request_with_no_recognised_domain_yields_none() {
        // Empty rather than `["other"]`: there is no knowledge domain to be conjunctive over, and
        // inventing one would make every unrecognised request look like it needed something specific.
        assert!(detect_domains(b"Write a haiku about the sea.").is_empty());
    }

    #[test]
    fn domains_are_ordered_by_strength_and_are_deterministic() {
        // A list that reordered on identical input would make the primary domain — and so the learning
        // bucket — vary run to run, splitting one bucket's evidence across two.
        let body = b"terraform plan on the EKS cluster; kubectl get pods shows CrashLoop, the Helm                      chart and main.tf both set the containerPort, aws_eks_node_group is unchanged";
        let first = detect_domains(body);
        for _ in 0..30 {
            assert_eq!(detect_domains(body), first);
        }
    }

    #[test]
    fn frameworks_are_recognised_as_people_write_them() {
        // These three all read as `other` on the first pass over the benchmark corpus, and all three
        // failed the same way: the vocabulary named config *filenames* and canonical package paths
        // rather than the words that appear when someone describes their work.
        //
        // `springframework` is in the import path and never in the sentence "a Spring Boot 3 service,
        // Gradle build, JPA over Postgres". `func (` needs a method receiver, so it misses every
        // plain `func GetUser(`. And Django's ecosystem is DRF and Celery, neither of which was
        // listed at all.
        assert_eq!(
            detect(
                b"A Spring Boot 3 service, Gradle build, JPA over Postgres. \
                  The @Service class transfers a BigDecimal between accounts."
            ),
            "jvm"
        );
        assert_eq!(
            detect(
                b"A Go 1.22 service using gin and sqlx. \
                  func GetUser(c *gin.Context) { var u User; defer rows.Close() }"
            ),
            "go"
        );
        assert_eq!(
            detect(
                b"A Django 5 project with Django REST Framework and Celery. \
                  The APIView posts to send_invite.delay(email)."
            ),
            "pyweb"
        );
    }

    #[test]
    fn a_longer_marker_wins_over_a_prefix_of_itself() {
        // `react` is a prefix of `react-native`, in a different stack. Under leftmost-*first*
        // semantics this reports `react`, resumes past it, never sees `react-native`, and a React
        // Native request leans `web`. Longest-match-wins is what prevents that, and it is the same
        // setting that allows the fast DFA path — so this test guards both at once.
        assert_eq!(
            detect(
                b"The react-native FlatList rerenders every row. \
                  Metro also fails to resolve the Cocoapods dependency."
            ),
            "mobile"
        );
        // And a genuine web request is unaffected.
        assert_eq!(
            detect(b"The React component leaks a useEffect subscription; Vite HMR masks it."),
            "web"
        );
    }

    #[test]
    fn the_automaton_is_not_large() {
        // Forcing a DFA trades memory for throughput. 47µs against 86µs at the window is worth
        // roughly half a megabyte, but only if it stays roughly half a megabyte — a vocabulary that
        // grew until this was tens of megabytes would be a different trade, silently made.
        assert!(
            automaton_heap_bytes() < 4 * 1024 * 1024,
            "the marker automaton is {} bytes",
            automaton_heap_bytes()
        );
    }

    #[test]
    fn a_single_marker_is_not_enough() {
        // `middleware`, `select ` and `impl ` all occur in ordinary prose. Confidently misfiling
        // those would corrupt the very buckets this exists to sharpen.
        assert_eq!(
            detect(b"Please select the best approach and explain it."),
            OTHER
        );
        assert_eq!(
            detect(b"Add a middleware layer, conceptually speaking."),
            OTHER
        );
        assert_eq!(detect(b"Write a haiku about the sea."), OTHER);
    }

    #[test]
    fn the_output_is_always_from_the_closed_vocabulary() {
        // The property that keeps cross-tenant pooling defensible. Content goes in; a label from a
        // fixed list comes out. The `&'static str` return makes it structurally impossible to leak
        // a substring, and this asserts the value too.
        let vocabulary: Vec<&str> = STACKS
            .iter()
            .map(|(l, _)| *l)
            .chain(std::iter::once(OTHER))
            .collect();
        let secrets = [
            "internal-billing-svc.acme.corp",
            "sk-live-4f9a2b8c1d",
            "/home/alice/Code/private/main.rs",
            "SELECT * FROM users WHERE email = 'ceo@globex.com'",
            "terraform apply -target=module.acme_prod_vpc",
        ];
        for secret in secrets {
            let label = detect(secret.as_bytes());
            assert!(
                vocabulary.contains(&label),
                "{label} is not in the vocabulary"
            );
            assert!(
                !secret.to_lowercase().contains(label) || vocabulary.contains(&label),
                "the label must come from the list, not from the input"
            );
        }
    }

    #[test]
    fn detection_does_not_scale_with_context() {
        // Guards the measured preflight property: routing overhead is flat across a 129x size range
        // because analysis is proportional to changed state, not total context.
        //
        // The comparison is deliberately window-sized against far-larger, not tiny against large. A
        // 110-byte body has a 110-byte window, so it *should* be cheaper — comparing against it would
        // measure the window size rather than the bound. Boundedness is the claim that everything past
        // SCAN_WINDOW is free, and the honest test of that is 32KB versus 1MB.
        let preamble = "The Deployment never becomes ready. kubectl describe shows the \
                        containerPort mismatched against the Service.";
        let at_window = format!("{preamble}{}", "x".repeat(SCAN_WINDOW));
        let far_over = format!("{preamble}{}", "x".repeat(32 * SCAN_WINDOW));
        assert_eq!(detect(at_window.as_bytes()), "k8s");
        assert_eq!(
            detect(far_over.as_bytes()),
            "k8s",
            "evidence inside the window must still be found in a huge body"
        );

        let time = |body: &[u8]| {
            let start = std::time::Instant::now();
            for _ in 0..50 {
                std::hint::black_box(detect(body));
            }
            start.elapsed()
        };
        time(at_window.as_bytes()); // warm the automaton, which is built once and lazily
        let windowed = time(at_window.as_bytes());
        let huge = time(far_over.as_bytes());

        // 32x the bytes must not cost meaningfully more. Loose enough for a debug build and a noisy
        // machine, tight enough that removing the window — which would make this 32x — fails it.
        assert!(
            huge < windowed * 3 + std::time::Duration::from_millis(2),
            "32x the body cost {huge:?} against {windowed:?} at the window — the scan is not bounded"
        );
    }

    #[test]
    fn markers_beyond_the_window_are_not_read() {
        // States the trade explicitly rather than leaving it implicit: evidence past the window is
        // genuinely invisible. It is a deliberate cost, and a test that names it will fail loudly if
        // someone later widens the window without understanding why it was narrow.
        let mut late = "y".repeat(SCAN_WINDOW);
        late.push_str("terraform plan shows the aws_s3_bucket being replaced by provider \"aws\"");
        assert_eq!(detect(late.as_bytes()), OTHER);
    }

    #[test]
    fn detection_is_deterministic() {
        // Ties resolve by declaration order, not by hash iteration. A class that varied run to run
        // would split one bucket's evidence across two and neither would reach the k-anonymity floor.
        let mixed = "terraform apply on the EKS cluster; kubectl get pods shows CrashLoop, \
                     the Helm chart and main.tf both set the containerPort";
        let first = detect(mixed.as_bytes());
        for _ in 0..50 {
            assert_eq!(detect(mixed.as_bytes()), first);
        }
    }

    #[test]
    fn invalid_utf8_does_not_panic() {
        // Bodies arrive as bytes and a truncation at the window boundary can split a codepoint.
        assert_eq!(detect(&[0xff, 0xfe, 0x00, 0x80]), OTHER);
        let mut split = "café ".repeat(8_000).into_bytes();
        split.truncate(SCAN_WINDOW + 1);
        let _ = detect(&split);
    }
}
