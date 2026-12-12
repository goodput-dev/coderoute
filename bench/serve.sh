#!/usr/bin/env bash
# Build, then serve. In that order, always.
#
# Why this script exists: three separate times during development I diagnosed a bug that was really a
# stale binary. `cargo test --release` compiles test harnesses and does not necessarily refresh
# `target/release/coderoute`, so a server started after a passing test run can be running older code
# than the tests just verified. The symptom is the worst kind — the tests agree with you and the
# service does not — and each time it cost a round of investigating the wrong thing.
#
# The fix is not to remember. It is to make starting the server without building impossible.
set -euo pipefail

cd "$(dirname "$0")/.."

CONFIG="${CODEROUTE_CONFIG:-coderoute.toml}"
BIND="${CODEROUTE_BIND:-127.0.0.1:8787}"

# Stop the old server BEFORE building, not after.
#
# Building first leaves the previous process answering on the port for the whole compile. Callers wait
# for `/healthz` to decide the new server is ready, that probe succeeds against the doomed old process,
# and the request that follows is served by the binary this script exists to replace. It cost a wrong
# conclusion once already: a routing fix was declared not to work when the fixed binary had not yet
# started. Killing first makes the port genuinely unavailable until the new server owns it, so a
# successful health check means what callers assume it means.
for pid in $(pgrep -x coderoute || true); do
    kill "$pid" 2>/dev/null || true
done
sleep 1

# `cargo build` is itself the guarantee, and it is the only one available.
#
# The first version of this script also compared the binary's mtime against the newest source file and
# refused if any source was newer. That check does not work: cargo hard-links the release binary from
# `target/release/deps/`, so its mtime tracks the link rather than the compilation, and the assertion
# both failed to fire when it should and would have fired when it should not. A guard that is wrong in
# both directions is worse than none — it invites trusting it.
cargo build --release --quiet

exec ./target/release/coderoute serve --bind "$BIND" --config "$CONFIG"
