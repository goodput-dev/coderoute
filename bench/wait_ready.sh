#!/usr/bin/env bash
# Wait until a *newly started* coderoute is serving, not the one being replaced.
#
# Why this is not just `curl /healthz` in a loop. `serve.sh` kills the previous server, builds, then
# execs. A caller that starts serve.sh in the background and immediately polls can have its first poll
# answered by the old process in the instant before the kill lands — the poll succeeds, the caller starts
# work, and the next request hits the gap while cargo is still building. The symptom is
# `Connection refused` from a server that is demonstrably alive by the time anyone investigates.
#
# That has cost three runs in this project under two different disguises. The fix is to wait for the port
# to go *down* first, so a success can only come from the replacement, and only then wait for it to come
# back up.
#
#   bench/wait_ready.sh [host:port] [down_timeout_s] [up_timeout_s]
set -euo pipefail

ORIGIN="${1:-127.0.0.1:8787}"
DOWN_TIMEOUT="${2:-30}"
UP_TIMEOUT="${3:-300}"
HOST="${ORIGIN%%:*}"
PORT="${ORIGIN##*:}"

listening() { (exec 3<>"/dev/tcp/$HOST/$PORT") 2>/dev/null; }

# Phase 1 — the old server must go away. If nothing was listening to begin with this returns at once,
# which is the correct behaviour for a cold start.
for _ in $(seq 1 $((DOWN_TIMEOUT * 4))); do
    listening || break
    sleep 0.25
done
if listening; then
    echo "wait_ready: $ORIGIN still held after ${DOWN_TIMEOUT}s -- the old server did not exit" >&2
    exit 1
fi

# Phase 2 — the replacement comes up. Generous, because it is waiting on a release build.
for _ in $(seq 1 $((UP_TIMEOUT * 2))); do
    if curl -sf -o /dev/null "http://$ORIGIN/healthz" 2>/dev/null; then
        echo "wait_ready: $ORIGIN serving"
        exit 0
    fi
    sleep 0.5
done

echo "wait_ready: $ORIGIN did not come up within ${UP_TIMEOUT}s" >&2
exit 1
