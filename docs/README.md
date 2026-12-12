# coderoute documentation

A model-aware routing engine that sits between coding/agent harnesses and two
upstreams (Ollama Cloud, OpenRouter), speaks each harness's native wire protocol
so nothing downstream needs modification, and chooses a model per *session* under
hard capability constraints.

One objective drives every design decision:

> **minimise expected cost per accepted patch** — not cost per token.

## Start here

| If you want to… | Read |
|---|---|
| Understand the system in one pass | [architecture.md](architecture.md) |
| Understand *why* routing is session-level | [cache-economics.md](cache-economics.md) — the most important document here |
| Know what coderoute knows about a model | [model-awareness.md](model-awareness.md) |
| Know how a model gets picked | [routing.md](routing.md) |
| Point a harness at coderoute | [harnesses.md](harnesses.md) |
| Know which HTTP surfaces exist | [api.md](api.md) |
| Understand upstream quirks | [providers.md](providers.md) |
| Understand how sessions are identified | [session-identity.md](session-identity.md) |
| See what is built and what is not | [roadmap.md](roadmap.md) |

## The one-paragraph version

Every harness today is pinned to one model, so cheap steps pay frontier prices
while hard steps get whatever happened to be configured — and nobody measures
whether a cheaper model would have succeeded. coderoute makes the model a
decision. It normalises three wire dialects into one internal representation,
filters models by hard feasibility (context window, tool calling, vision,
structured output, data policy), scores the survivors by expected cost to a
*successful* outcome, and records every decision so the choice can be explained,
trained on, and billed against.

## The finding that shaped the design

Prompt caches are model-scoped and keyed on an exact prefix-byte match. Switching
models mid-session forfeits a prefix you already paid to write. With a
~15k-token stable prefix, moving from a $5/MTok model to a $1/MTok one costs
**2.5× more** on the switching turn.

So routing is a session-level decision, not a per-request one, and the naive
design — "route every step to the cheapest capable model" — can cost *more* than
never routing at all. [cache-economics.md](cache-economics.md) works through the
arithmetic and the hysteresis rule that follows from it.

## What is actually built today

Milestone M0. `coderoute capture` runs as a transparent recording proxy and has
been verified relaying non-streaming, streaming (SSE), and GET traffic to Ollama
Cloud with credentials redacted from the records.

Everything else is scaffolded with its milestone marked in the source. The CLI
refuses unimplemented subcommands with the milestone that will deliver them,
rather than printing plausible-looking empty output. See
[roadmap.md](roadmap.md).

## Design conventions

Three rules recur throughout, and each exists because its violation fails
*silently*:

1. **Declared and measured facts never merge.** A declared context window is a
   contract; a measured latency is a sample. Averaging them produces a number
   that is neither, and hides the disagreements that matter most.

2. **Behaviour-changing features default to off or shadow mode.** Cache serving
   and loop interruption can each corrupt a run. They are measured first and
   enabled once the data justifies it.

3. **Every cache, session, and trace key carries a tenant.** A cross-tenant cache
   hit is a data leak, not a wrong answer. The tenant is part of the key *type*,
   so the compiler enforces it rather than a code review.
