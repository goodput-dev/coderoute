# AGENTS.md — resuming work on coderoute

Written for a session arriving with no context. Read this, then `docs/roadmap.md` and `paper/claims.md`.

## What this is

A Rust router that sits in front of several LLM upstreams and speaks each harness's native dialect, so
nothing downstream changes. It tests **one claim**:

> A long agentic session is not one kind of work. It plans, makes mechanical edits, hits a hard bug,
> writes tests — and the right model differs at each step. Switching model *within* a session should
> therefore beat staying with one.

Success is **cost per accepted patch** against fixed-model baselines. Not tokens, not latency.

## Status, honestly

**Established.** The mechanism works and the benchmark can see both presence and absence of an effect.
On a deterministic upstream with a *planted* per-kind capability structure, held-out items, ~360 judged
turns per arm:

| planted gap | auto | best fixed | gain | achievable headroom |
|---|---|---|---|---|
| 0.00 | 0.628 | 0.617 | +0.011 | 0.006 |
| 0.65 | 0.922 | 0.758 | **+0.164** | 0.164 |

At a large gap `auto` lands exactly on the ceiling a perfect per-kind router reaches. At zero gap it
finds nothing, which is what a control must do.

**Not established: any gain on a real fleet.** And the reason now looks structural rather than fixable.
On OpenCode Go, `minimax-m2.7` is ≥ every other model on all nine task kinds — no crossover. On Hetzner,
`auto` tied the best fixed arm. Switching pays only when the argmax *changes* with the work; a uniform
capability gap creates model-*selection* value, not switching value. **Finding a fleet with genuine
crossover is the open question**, not tuning the router.

**Retracted — five figures, every one a rig fault, not a router fault.** −0.127, −0.214, −0.027, one
power figure, and a +0.203 switching gain that was train/test leakage. Read `paper/claims.md` before
quoting any number.

## The rigs

All of these live in `bench/`. **`stub_upstream.py` and `gap_sweep.py` need no credentials at all** —
that is the entry point when quota is exhausted.

```bash
# Serve. Builds first, and kills the old server BEFORE building.
CODEROUTE_CONFIG=path/to.toml bench/serve.sh &
bench/wait_ready.sh 127.0.0.1:8787 40 400     # never poll /healthz yourself; see Traps

# Accumulate evidence. --split train|test keeps evaluation honest.
python3 bench/grind.py --models 'opencode_go:a,opencode_go:b' \
  --kinds architect,review,plan,test --split train --rounds 200 --pace 1
#   --no-report-outcomes  when driving held-out traffic (no verifier-label leakage)

# The crux: does switching within a session beat staying with one?
python3 bench/session.py --models '<fixed arms>' --split test --rounds 20 --out out.json
#   Sessions are ARCS of changing work. Reports the best-fixed-per-kind ceiling; a per-item
#   oracle is deliberately NOT reported — it uses future luck no router can observe.

# The positive control: plant a capability gap and sweep it. No credentials needed.
python3 bench/stub_upstream.py --port 8899 --gap 0.65 &
python3 bench/gap_sweep.py --config <stub.toml> --scratch <dir> --gaps 0,0.1,0.65 --rounds 20

# Every number in the paper, regenerated with its n and a provenance hash.
python3 paper/figures/export.py
```

## Upstreams and credentials

Env var names only — **never put a key in config or in the repo.**

| upstream | env var | notes |
|---|---|---|
| OpenCode Go | `OPENCODE_API_KEY` | **weekly** quota |
| Hetzner | `HETZNER_API_KEY` | experimental models, no published price |
| Ollama Cloud | `OLLAMA_API_KEY` | |
| OpenRouter | `OPENROUTER_API_KEY` | catalogue is public, inference needs a key |

When OpenCode returns 429, read the body: `GoUsageLimitError` carries a real `retry-after`. It is a
weekly limit, not a rate limit — waiting a minute does nothing. Budget before grinding.

## Traps — each of these has already cost a wrong conclusion

1. **Train/test leakage.** The stub decides success per `(model, setup)`. Evaluate on the setups you
   trained on and the router scores by recalling items, not learning kinds. This produced a +0.203 gain
   where no structure existed. Always pass `--split`.
2. **Racing the learning loop.** Learned rates are re-applied on a 60s timer. A session run started right
   after a grind scored a router that had not learned yet. Restart the server after grinding so rates
   load at startup.
3. **Inflated ceilings.** "Best arm per turn" is a maximum over arms *per item* and includes luck no
   policy can predict — it claimed 0.233 of headroom where the truth was 0.006. Use the per-kind ceiling.
4. **`serve.sh` / healthz races.** A `/healthz` poll can be answered by the server that is about to be
   killed. Always use `bench/wait_ready.sh`, which waits for the port to go *down* first.
5. **Unequal n across arms.** `session.py` returns early on an inconclusive turn, so arms can be scored
   on different samples. If `auto` beats its own ceiling, this is why.
6. **Logs that lie to `grep`.** Server logs carry ANSI escapes (`field` ESC `=` ESC `value`) and truncated
   logs can carry NUL bytes, which make `grep` treat the file as binary and report *nothing*. Always
   `tr -d '\000' < log | sed -r 's/\x1b\[[0-9;]*m//g'` first.

## House rules

- **Never commit `fixtures/raw`.** It is gitignored; keep it that way. `/data` is ignored too, so
  databases and catalogue snapshots stay out.
- **No number reaches the paper by hand.** `paper/figures/export.py` generates every table with its `n`
  and a database hash. A figure without an `n` beside it does not go in.
- **Retract loudly.** When a number turns out to be an artifact, say so in
  `paper/claims.md` rather than quietly replacing it. Five have been retracted; the credibility of the
  negative results rests on that record.
- Verify with `cargo test --workspace --all-targets --locked` and
  `cargo clippy --workspace --all-targets -- -D warnings`. CI runs both.

## Where things are

| | |
|---|---|
| `docs/roadmap.md` | milestones and what remains |
| `paper/claims.md` | every claim with its `n` and what would falsify it |
| `paper/experiments.md` | E1–E6, each naming the result that would be *bad news* |
| `crates/coderoute-ingress/src/newest_turn.rs` | why kind and domains read the newest turn, not the session |
| `crates/coderoute-core/src/class.rs` | the backoff chain and why kind outranks ecosystem |
| `bench/stub_upstream.py` | the positive control, and why it is quota'd per split half |

## Next steps, in order

1. **Powered multi-kind and agreement experiments on Hetzner** — the fleet most likely to contain the
   crossover OpenCode lacks.
2. **E3/E4** — whether decline-aware correction restores verifier ordering out of sample. Implicit
   evidence stays `shadow` until it does; it ranked one fleet nearly backwards (Spearman −0.657).
3. **A second usable upstream** — the only thing that separates a model effect from a vendor effect.
4. Fix `session.py`'s unequal-n and out-of-set-routing problems before re-running the live session
   benchmark; re-running it as-is only reproduces a known artifact.
