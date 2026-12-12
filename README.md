<div align="center">

# coderoute

**Route coding agents across models per session, without throwing away the prompt cache you already paid for.**

[![CI](https://github.com/goodput-dev/coderoute/actions/workflows/ci.yml/badge.svg)](https://github.com/goodput-dev/coderoute/actions/workflows/ci.yml)
[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue.svg)](LICENSE)

[Website](https://goodput.dev) · [Docs](docs/README.md) · [Quickstart](#quickstart-in-60-seconds) · [Part of Goodput](https://github.com/goodput-dev)

</div>

> **coderoute is an earlier Goodput project.** Its session-level, cache-aware routing is being carried
> into the Goodput router (api-goodput-dev); this
> repository is kept as an archive and is no longer developed.

coderoute sits between a coding harness (Claude Code, Codex, tokenworm) and the inference fleets
(Hetzner Inference, Ollama Cloud, OpenCode Go, OpenRouter). It speaks each harness's native wire
protocol, so nothing downstream changes, and it picks a model per *session* under hard capability
constraints. One objective drives the design:

> **minimise expected cost per accepted patch**, not cost per token.

## Why coderoute

- **Don't lose money by routing.** Prompt caches are model-scoped and keyed on an exact prefix match,
  so switching models mid-session forfeits a prefix you already paid to write. coderoute decides per
  session, with explicit stay-or-switch arithmetic and hysteresis.
- **Never send a request a model can't serve.** Context window, tool calling, vision, structured
  output and data policy are hard filters applied before any scoring.
- **Explain every decision.** `coderoute explain` prints the fingerprint, the feasible set, every
  rejection with its reason and the switch arithmetic, without sending the request anywhere.
- **Learn from verified outcomes, not self-reports.** Verifier-backed success rates update routing
  without a restart; noisier implicit signals stay in shadow mode until they are measured.
- **Keep tenants apart by construction.** Every cache, session and trace key carries a tenant in its
  type, so a cross-tenant hit is a compile error rather than a data leak.

## The finding that shaped the design

The obvious design, sending each request to the cheapest capable model, can cost more than never
routing at all. A captured real Claude Code session answering *"reply with the word PONG"* sent a
**103,872-byte** request with **29 tool schemas** and wrote **37,805 tokens** of cached prefix at
1-hour TTL: **$0.38 for a one-word reply**, almost all of it the cache write.

| With that 37,805-token prefix, $5/MTok → $1/MTok | prefix cost, this turn |
|---|---|
| **Stay**: cache read on the $5 model | 37,805 × $5 × 0.1 = **$0.0189** |
| **Switch**: cache write on the $1 model | 37,805 × $1 × 2.0 = **$0.0756** |

The 5× cheaper model costs **4× more** on the switching turn and takes about 3.75 further turns to
repay. [docs/cache-economics.md](docs/cache-economics.md) works through the full arithmetic.

## Quickstart in 60 seconds

You need Rust 1.85 or newer (edition 2024). Nothing below needs an API key or the network beyond
fetching crates.

```bash
git clone https://github.com/goodput-dev/coderoute.git && cd coderoute
cargo build -p coderoute-cli

# Print the effective configuration after defaults and validation.
cargo run -q -p coderoute-cli -- config | head -5

# Classify a request offline: this is the key routing evidence is learned under.
echo '{"model":"auto","messages":[{"role":"user","content":"Fix the failing pytest in tests/test_queue.py"}]}' > /tmp/req.json
cargo run -q -p coderoute-cli -- classify /tmp/req.json
```

What you get:

```text
[server]
bind = "127.0.0.1:8787"
auth_token_env = "CODEROUTE_API_KEY"
max_body_bytes = 67108864
request_timeout_secs = 1800
request   harness      stack    kind      think      tokens tools  class
req.json  direct       other    debug     nothink        16     0  direct/other/debug/xs/notools/first/nothink
            backoff: direct/other/debug/* -> */*/debug/* -> direct/other/*/* -> direct/*/*/* -> */other/*/* -> */*/*/*
```

To route real traffic, set at least one upstream credential (`HETZNER_API_KEY`, `OLLAMA_API_KEY`,
`OPENCODE_API_KEY` or `OPENROUTER_API_KEY`) plus `CODEROUTE_API_KEY`, fetch the catalogue with
`coderoute models`, then run `coderoute serve` and point a harness at `http://127.0.0.1:8787`
([docs/harnesses.md](docs/harnesses.md)). `coderoute explain <request.json>` needs that catalogue
snapshot (`data/catalog.json`).

## Features

| Area | What exists |
|---|---|
| Ingress | `coderoute serve` routes OpenAI Chat and Anthropic Messages (including `count_tokens`), also under per-run path prefixes `/r/{run_tag}/…`; OpenAI Responses returns 501 |
| Capture | `coderoute capture`: a transparent recording proxy for every dialect (and Ollama `/api/tags`, `/api/show`), with credentials redacted |
| Catalogue | models.dev and provider sources merged with `models.overlay.toml`; declared and measured facts kept apart |
| Routing | hard feasibility filters, expected cost per success, session stickiness and switch arithmetic; `rules` (default) and opt-in `ucb` policies |
| Learning | verifier outcomes via `POST /v1/outcomes`; implicit tool-result outcomes collected in `shadow` mode |
| Loop detection | trajectory-based loop detection, off or shadow by default |
| Tenancy | tenant API keys (`coderoute keys`), per-tenant policy (`coderoute tenant`), spend roll-ups |
| Storage | SQLite traces for a single node; Redis-backed shared sessions for a cluster |
| Operations | `/healthz`, Prometheus `/metrics`, `coderoute traces`, `coderoute regret` |

The repository has 677 automated Rust tests, including an end-to-end test that proves a stored
verifier outcome changes the next routing decision.

### Status

The machinery works when exploitable structure exists, but the real fleet has not yet shown enough of
it. On the well-powered real-fleet sample, per-class routing underperformed the best fixed model; on a
held-out deterministic control with planted per-kind capability differences, mid-session routing
reached the achievable ceiling. A preliminary four-model Hetzner run showed the live loop changing a
decision after verifier training (`n=5`, one task kind), tying the two best fixed arms rather than
beating them. The protocol and counts are in [docs/benchmarks.md](docs/benchmarks.md), and every
claim with its `n`, including retracted conclusions, is in [paper/claims.md](paper/claims.md).

### Roadmap

- `router.policy = "gbdt"` is rejected until loading a trained artefact exists.
- The rest is tracked in [docs/roadmap.md](docs/roadmap.md) and
  [docs/learned-router.md](docs/learned-router.md).

## How it fits

coderoute is archived. The active open-source Goodput tools are:

| Project | What it does |
|---|---|
| [ultrallm](https://github.com/goodput-dev/ultrallm) | Every LLM provider behind one gateway: OpenAI-compatible, virtual keys, budgets, caching, guardrails, audit |
| [LMStore](https://github.com/goodput-dev/lmstore) | Store every trace over OTLP and query it with LMQL |
| [simllm](https://github.com/goodput-dev/simllm) | A synthetic, offline LLM provider for tests |
| [lmdistill](https://github.com/goodput-dev/lmdistill) | Automated distillation from traces to a smaller student model |
| [route-switch](https://github.com/goodput-dev/route-switch) | An OpenAI-compatible router with prompt optimisation |
| [goodput](https://github.com/goodput-dev/goodput) | The `goodput` CLI |

Its session-level routing, cache economics and verifier-outcome learning are being carried into the
Goodput router in api-goodput-dev, which ultrallm can send traffic to for outcome-based routing.

## Docs and configuration

- [docs/README.md](docs/README.md) is the index: architecture, routing, cache economics, model
  awareness, session identity, multi-tenancy, providers, security and operations.
- [coderoute.toml](coderoute.toml) is the annotated configuration. API keys are never values in it,
  only the names of the environment variables that hold them, and unknown keys are rejected.
- [AGENTS.md](AGENTS.md) holds the working rules for agents editing this repository.
- [paper/](paper/) holds the draft write-up of the selection-bias finding and why it is not yet
  submittable.

### Design conventions

1. **Declared and measured facts never merge.** A declared context window is a contract; a measured
   latency is a sample.
2. **Behaviour-changing features default to off or shadow mode.** An unsafe cache hit returns a wrong
   answer; a false-positive loop kill destroys a working run.
3. **Every cache, session and trace key carries a tenant.**

## Development

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
```

The same steps run in [.github/workflows/ci.yml](.github/workflows/ci.yml). The benchmark rig in
`bench/` drives the tokenworm eval harness from a sibling
`../tokenworm` checkout (or `TOKENWORM_EVALS`) with no modifications; success is decided by its
objective verifier, never by an agent's self-report.

## Contributing, security, licence

This repository is an archive and does not take contributions; new routing work happens in the
Goodput router. Report security issues privately to the Goodput team via [goodput.dev](https://goodput.dev)
rather than in a public issue.

Apache-2.0. © Goodput. See [LICENSE](LICENSE).
