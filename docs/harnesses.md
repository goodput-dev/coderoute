# Wiring the harnesses

Three harnesses point at coderoute. None of them needs a code change — each is
configured entirely through environment variables and its own config file.

`../tokenworm` is the eval harness, and it needs **zero modifications**:
`evals/harness/base.py:77` already overlays `CommandSpec.env` onto `os.environ`,
and `TokenwormAdapter.__init__` already accepts `base_url` / `api_key_env` through
its `config` dict. So the bench subclasses the three existing adapters and injects
environment only.

## Capture mode (M0) — each harness keeps its own credential

In capture mode coderoute is a transparent relay: it forwards the client's own
credential to the vendor the harness already talks to, and records the exchange.
No coderoute credential is needed and no routing decision is taken, so the
recordings are exactly what the harness sent.

```bash
coderoute capture --dir captures
```

| Dialect | Default forward origin | Override |
|---|---|---|
| `openai_chat` | `https://ollama.com` | `--forward openai_chat=https://openrouter.ai` |
| `anthropic_messages` | `https://api.anthropic.com` | `--forward anthropic_messages=…` |
| `openai_responses` | `https://api.openai.com` | `--forward openai_responses=…` |

Forward targets are **origins**, not base paths. The inbound path is appended
verbatim, which is what keeps the capture faithful — a rewritten path would
produce a fixture of a request nobody actually sent. A trailing slash is trimmed
for the same reason.

## Claude Code

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8787 \
ANTHROPIC_AUTH_TOKEN="$CODEROUTE_API_KEY" \
  claude -p "fix the failing test" \
    --output-format stream-json --verbose \
    --dangerously-skip-permissions
```

Notes:

- `tokenworm/evals/harness/adapters/claude_code.py` already passes
  `--dangerously-skip-permissions`, so the bench adapter only injects env.
- Coderoute must serve `/v1/messages` **and** `/v1/messages/count_tokens`. The
  latter is a probe: without it the harness fails before producing the traffic
  worth capturing.
- **`ANTHROPIC_SMALL_FAST_MODEL` is the clearest early win.** Those requests are
  short, separate, and prefix-independent, so routing them to a cheap model
  carries no cache-switch penalty at all (see
  [cache-economics.md](cache-economics.md)).
- Claude Code's parser needs a `result` event in the `stream-json` output. Dialect
  conformance tests assert this against captured fixtures.

## Codex

Codex reads `~/.codex/config.toml`. **Never edit that file** — it holds real
trust-level and auth state. Point `CODEX_HOME` at a generated directory instead:

```toml
# $CODEX_HOME/config.toml
model = "auto"
model_provider = "coderoute"

[model_providers.coderoute]
name = "coderoute"
base_url = "http://127.0.0.1:8787/v1"
env_key = "CODEROUTE_API_KEY"
wire_api = "responses"   # or "chat" — see below
```

```bash
CODEX_HOME=/path/to/generated codex exec --json \
  --cd "$WORKSPACE" --skip-git-repo-check \
  --dangerously-bypass-approvals-and-sandbox \
  "fix the failing test"
```

On `wire_api`:

- **`responses`** is Codex's native surface. It is stateful — `store: true` plus
  `previous_response_id` — and **no upstream provides that**, so coderoute has to
  hold the conversation state itself. A real cost, not a formality.
- **`chat`** targets the simpler OpenAI-chat surface.

### `chat` is the practical default, not just a fallback

Measured in development (2026-08-03): Codex authenticates via **ChatGPT OAuth** —
`~/.codex/auth.json` holds `tokens.access_token` and its `OPENAI_API_KEY` field is
empty. Pointed at a custom `model_provider` with `base_url` + `env_key`,
`codex exec` **issued no HTTP request at all** before being killed at 45s and again
at 90s. It blocks before the first call. Adding
`preferred_auth_method = "apikey"` changed nothing.

So on a ChatGPT-auth box, the Responses surface cannot be exercised — or even
captured — without an `OPENAI_API_KEY`. `wire_api = "chat"` is therefore the
default `bench/adapters.py` uses, and Responses support is gated on obtaining an
API-key credential rather than on implementation effort alone.

Codex's parser needs `turn.completed` events carrying usage. Conformance tests
assert this.

## tokenworm

No subclass strictly needed — the existing adapter takes config:

```python
TokenwormAdapter(
    model="auto",
    config={
        "base_url": "http://127.0.0.1:8787/v1",
        "api_key_env": "CODEROUTE_API_KEY",
    },
)
```

The adapter generates a throwaway `config.json` per run pointing its
`ollama_native` provider at that `base_url`, so coderoute receives OpenAI-shaped
chat completions. tokenworm's parser needs a `trace.json` containing an
`agent_complete` event.

This is also why **Ollama-native `/api/chat` ingress was deliberately not built**:
tokenworm reaches coderoute through its OpenAI-compatible provider, so the native
surface would be a fourth dialect with no consumer.

## Verifying a wiring works

```bash
# 1. Proxy is up
curl -s http://127.0.0.1:8787/healthz          # -> ok

# 2. Model discovery reaches the upstream
curl -s -H "Authorization: Bearer $OLLAMA_API_KEY" \
  http://127.0.0.1:8787/v1/models | head -c 200

# 3. A real completion round-trips
curl -s -H "Authorization: Bearer $OLLAMA_API_KEY" \
     -H "Content-Type: application/json" \
     -d '{"model":"glm-5.2","messages":[{"role":"user","content":"Reply: PONG"}]}' \
  http://127.0.0.1:8787/v1/chat/completions

# 4. Streaming relays event-by-event and preserves the terminator
curl -sN -H "Authorization: Bearer $OLLAMA_API_KEY" \
     -H "Content-Type: application/json" \
     -d '{"model":"glm-5.2","messages":[{"role":"user","content":"count to 3"}],"stream":true}' \
  http://127.0.0.1:8787/v1/chat/completions | tail -2   # -> data: [DONE]

# 5. Captures landed, partitioned by dialect
find captures -name '*.json' | head
```

## Ollama Cloud throttling

Ollama Cloud intermittently returns `{"error":"too many concurrent requests"}`,
unrelated to anything the agent did. This is expected and already handled:
tokenworm's `evals/harness/runner.py:35-46` detects the signature and retries on a
fresh workspace with env-tunable backoff (`EVAL_MAX_ATTEMPTS`,
`EVAL_RETRY_BACKOFF_S`, `EVAL_PACING_S`).

Do not mistake it for a coderoute fault — it surfaces identically with or without
the proxy in the path.
