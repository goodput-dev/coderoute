# Fingerprinting

**Milestone M4.**

Turning an arbitrarily large agent request into a small, stable decision
fingerprint — without reprocessing the whole context on every turn.

## Tiers

| Tier | Technique | Cost |
|---|---|---|
| 0 | metadata: message count, byte size, tool count, image presence, requested model, streaming flag | constant |
| 1 | blake3 exact hashes over canonicalised components | ~free |
| 2 | structural: tree-sitter AST hashes, canonical JSON, normalised UUIDs / timestamps / temp paths | cheap |
| 3 | lexical sketches: SimHash, MinHash, Count-Min over recurring error patterns | cheap |
| 4 | bounded static embeddings over *selected* spans | moderate |
| 5 | escalation to a contextual model, only when lower tiers disagree | expensive, rare |

Tier 0 alone settles some routes outright: images require vision, a strict schema
requires structured output, a large context rules out small windows. No embedding
needed.

## Per-channel budgets are the point

An agent request is not homogeneous. A 50k-token repository dump and a three-line
instruction are both "input", but only one determines the route. Without per-channel
budgets, mean-pooling drowns the instruction in the dump — the failure is silent
and looks like a router that ignores intent.

So each channel gets a fixed budget independent of total request size, and the
budget bounds only the *local analysis*. The request forwarded upstream is never
truncated.

## Incremental by construction

Session state is keyed by exact hashes and updated by delta: new messages, new
tool results, changed files, changed tool schema. Analysing a request is therefore
proportional to **changed** state, not total history — verified by the M5
preflight-overhead sweep and now **measured flat** at 38–50µs across a 129× range of
context sizes (see [benchmarks.md](benchmarks.md#4-preflight-overhead--measured)).

Hashes are the anchor: if the exact hashes do not match, the incremental state is
discarded rather than trusted. State that can silently desynchronise from the
request it describes is worse than no state.

### How resuming works

The chain is cumulative — `chain[i]` folds in every message up to `i` — so extending it
needs only the tip and the appended messages. `SessionState` therefore stores the whole
chain (eight bytes per turn; a 1,000-turn session holds 8KB) plus a `Carried` struct of
tier-0 totals as of that chain length.

`Carried` exists because "incremental" has to mean *everything*, not just the expensive
part. Each of its fields was, at some point, being recomputed by walking the whole
conversation:

| field | what re-deriving it cost |
|---|---|
| `message_bytes` | re-canonicalising every message |
| `prose_bytes` | a text walk per message, for the token estimate |
| `block_count`, `breakpoints` | a block walk per message |
| `has_images` | a predicate that short-circuits only on a hit, so the common no-image case scanned everything |

Every field is **exact**, never approximated. An early version estimated
`message_bytes` from text length on the resumed path, which made `total_bytes` depend on
*how* the fingerprint was computed rather than on the request — two callers disagreeing
about the same bytes, which is the class of bug that makes a cache look correct right up
until it isn't. A test comparing the resumed and cold fingerprints for equality caught it.

Resuming is also *bulk*: the reused prefix is adopted with one `extend_from_slice` and
the message loop skips it entirely. Iterating those messages at all — even only to read
`role` and push a cached hash — is O(total context), and at 8k turns that loop alone
dominated preflight.

### What resuming presumes, and why that is acceptable

Reuse presumes history is **append-only**. A client that edited an earlier message while
leaving the preamble, the anchor and the message count intact would have the edit go
unnoticed, and the session would be treated as a continuation when its upstream cache is
in fact cold.

The reasoning matters more than the conclusion. All three harnesses append; the
operations that genuinely rewrite history — compaction, truncation, a new session —
change the preamble or the anchor or shorten the conversation, and all three are checked.
The cost of being wrong is one suboptimal routing decision, not a wrong answer to the
user. The limit is pinned by a test (`a_forked_conversation_is_not_silently_resumed`) so
it stays a known boundary rather than a surprise, and a changed preamble forces a full
recompute because a cold prefix has nothing worth resuming.

## The Rust/Zig gap, designed around rather than hidden

The available code embedding model covers Python, Java, JavaScript, Go, PHP and
Ruby. It does **not** cover Rust or Zig — which is most of this author's own work,
including coderoute and tokenworm themselves.

Pretending otherwise would produce confident, meaningless vectors. Instead:

- tier 4 weight drops for unsupported languages;
- tiers 2–3 (AST structure, lexical sketches, compiler diagnostics) carry the
  signal;
- per-language tier-4 confidence is **reported**, so a weak signal is visible
  rather than assumed away.

## Three fingerprints, three jobs

Deliberately not one representation, because the three questions have different
tolerances:

| Fingerprint | Question | Tolerance |
|---|---|---|
| routing | what kind of task, how hard, what capabilities? | approximate is fine |
| cache | is this output safely reusable? | strict — hashes and structural equivalence; embeddings only propose candidates |
| loop | is the agent repeating an equivalent action without progress? | trajectory comparison, not document similarity |

Using one representation for all three would force the loosest tolerance on the
strictest question, and an unsafe cache hit returns a wrong answer.
