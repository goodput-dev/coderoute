# Loop detection

**Milestone M4.**

## Off by default, shadowed first

```toml
[loop_detector]
interrupt = false   # a false positive kills a WORKING run
shadow    = true    # detect and record without acting
repeat_threshold = 3
window = 12
```

The asymmetry again, in the other direction from caching. A missed loop wastes
spend, which is recoverable. A false positive kills a run that was about to
succeed — and in an eval that corrupts the measurement far more thoroughly than the
spend it saved. So detection is measured before it is trusted to act.

`config.validate()` rejects `interrupt` and `shadow` together.

## Two detectors, chosen by profile

**`hermes` — repeated tool action.** Compares tool name, normalised argument hash,
and the resulting observation. Catches repeated searches, repeated file reads,
reformulations that return the same thing.

**`coding` — patch/error cycle.** The failure modes are more specific:

- the same diff reapplied,
- the same compiler or test error recurring unchanged,
- edit → revert → edit on the same span,
- a diff that produces no net change.

The distinguishing signal is not repetition but **repetition without progress**.
An agent legitimately reads a file several times while working; an agent applying
byte-identical patches against an unchanged repository state is stuck. So the
comparison is over `(intent, tool, args_hash, error_fingerprint, repo_state_hash,
output_hash)` — repository state is what separates the two cases, and omitting it
would flag ordinary work as a loop.

## This is a trajectory problem

Not document similarity. Two requests can be textually near-identical and represent
genuine progress (a file was edited between them), or textually different and
represent none (two phrasings of the same failing search). Comparing the sequence
is the only thing that distinguishes them, which is why loop detection has its own
fingerprint rather than reusing the routing one.

## Measuring it

**Loop-detection recall**, one of the five M5 properties: what fraction of runaway
sequences get caught before excess spend. Measured against traces where a loop
demonstrably occurred, with false-positive rate reported alongside — recall alone
is trivially gamed by flagging everything.

## The distinction everything rests on

**Repetition is not a loop. Repetition without progress is.**

An agent reading the same file twice is working. Running the test suite five times while the
failures change is working. Running it five times with byte-identical output is stuck. So
every detector keys on a repeated action whose *result* also repeats, and a repeated action
with changing results is explicitly not flagged.

## Three detectors, checked most-specific first

| Kind | Shape | Why it needs its own detector |
|---|---|---|
| `RepeatedAction` | same tool, same args, same result, N times | the general case |
| `Oscillation` | A, B, A, B with unchanging results | an edit/revert cycle never repeats one action *consecutively*, so a run-length test misses it entirely |
| `ErrorCycle` | same failure across ≥2 *different* actions | the agent is varying its approach and getting nowhere — a different situation to report, and a different one to interrupt |

An error cycle is a kind of repetition, so reporting both would double-count one situation.
Most-specific-first ordering is what avoids that.

The trajectory is read out of the request body rather than tracked across requests. Harnesses
send the full conversation every turn, so there is no cross-request state to desynchronise
and a restarted proxy loses nothing.

## Normalisation, and the bug it caused

A step is identified by hashing tool, arguments and result. Done naively the detector never
fires, because real tool results carry per-run noise — a duration, a temp path, a
timestamp — so two results describing the *same* failure hash differently and the loop stays
invisible. Results are therefore normalised before hashing.

The first version collapsed every run of digits to a placeholder. That made

```
5 failed   →   <N> failed
3 failed   →   <N> failed
1 failed   →   <N> failed
```

identical, so a run whose failures were **falling** — success in progress — was flagged as a
loop. The recall corpus caught it; the unit tests did not, because they built trajectories
directly without normalising, while the corpus normalises exactly as production does.

Normalisation is now narrow, and each rule is justified individually:

| collapsed | left alone |
|---|---|
| hex runs ≥ 8 chars (shas, uuids, request ids) | short integers — failure counts, exit codes, line numbers |
| decimal fractions (`1.23s` — durations, rates) | anything else |
| digit runs ≥ 10 (timestamps, pids) | |
| `/tmp/...` paths | |

Erring this way costs a little sensitivity when an error drifts by a line number. That is the
safe direction: **a missed loop wastes spend, a false positive kills a working run.**

## Measured

`cargo test -p coderoute-loop --test recall -- --nocapture` over 13 hand-labelled cases:

```
recall              100%  (5 of 5 loops caught)
false-positive rate   0%  (0 of 8 productive runs flagged)
```

Reported together, always. Recall alone is trivially gamed by flagging everything — a
detector at 100% recall and 100% false positives is one that always says yes — so a separate
test asserts the corpus is weighted toward the negatives, or the gate would measure nothing.

**What that score does and does not claim.** The corpus is synthetic and hand-labelled: these
are the loop and progress shapes that could be enumerated, not a sample of real agent
behaviour. It shows the detector does what it was designed to do. Whether those designs match
reality needs the M0 bootstrap corpus, so the honest reading of 100% is "no known case is
mishandled", not "the detector works".

## Interruption is off by default

`loop_detector.interrupt = false`, `loop_detector.shadow = true`. Detection runs on every
request before the upstream call — a loop caught after the tokens are spent has saved
nothing — and in shadow mode logs its verdict with the evidence, then lets the request
through. Every verdict names what repeated, because with interruption off a human reads it to
judge whether the detector can be trusted, and a bare "loop detected" is unreviewable.

The decision to act is taken from configuration, not from the detector, for the same reason as
the response cache: the measurement has to be obtainable without taking the risk it measures.

Verified live through the running service: a request carrying three identical test failures
with drifting timings was flagged `repeated_action / occurrences=3 / interrupting=false` and
still answered 200, while a request whose failure count fell 5 → 3 → 1 was not flagged at all.
