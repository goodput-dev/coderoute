# Profiles

Two routing profiles. Same public API; different feature set, loop detector, and
success signal. Selected per tenant or by `router.profile`.

| | `coding` (default) | `hermes` |
|---|---|---|
| central object | the evolving repository state | the agent trajectory |
| primary state | repository + build state | goal + tool trajectory |
| optimised sequence | inspect → edit → build → test → diagnose | plan → tool → observation → next action |
| semantic budget | 8192 | 4096 |
| strongest non-embedding signal | git / AST / lockfile fingerprints | tool-call sequence |
| cache scope | repo-state-specific outputs | tool and reasoning steps |
| loop detector | patch / error cycle, reverts | repeated tool action |
| success signal | verifier, tests, patch applied | goal completion |
| main risk | incorrect code modification | endless agent loop |
| cost metric | **cost per accepted patch** | cost per completed task |

## Why `coding` is first

Its feedback is objective. A patch applies or it does not; a verifier passes or it
does not; a compiler succeeds or it does not. That yields high-quality labels for
the learned router with no judgement call involved — which is why `bench/` decides
success with tokenworm's `run_verifier` rather than any agent self-report.

`hermes`-style general agents are broader, but "did it achieve the goal?" is
harder to define and much harder to label at scale. Building the learned router
against the profile with clean labels first, then extending, is the difference
between training on signal and training on opinion.

## What a profile does not change

The wire API. Profiles are deployment configuration, not a new inference surface —
a harness cannot tell which profile is active, and switching profiles never
requires a harness change.
