# HTTP surfaces

coderoute speaks three wire dialects. Each is an ingress surface a harness points
its base URL at; the two OpenAI-shaped ones are also egress formats.

| Dialect | Path | Consumer |
|---|---|---|
| `openai_chat` | `POST /v1/chat/completions` | tokenworm; Codex with `wire_api = "chat"` |
| `anthropic_messages` | `POST /v1/messages`, `POST /v1/messages/count_tokens` | headless Claude Code |
| `openai_responses` | `POST /v1/responses` | Codex, native |

Plus probes and operational endpoints:

| Path | Purpose |
|---|---|
| `GET /healthz` | liveness |
| `GET /v1/models` | model discovery — harnesses call this before doing real work |
| `GET /api/tags`, `POST /api/show` | Ollama-native discovery, relayed in capture mode |

A missing probe endpoint makes a harness fail at startup, before it produces any
of the traffic worth routing or capturing. They are not optional.

## Authentication

All three harnesses converge on one bearer scheme, so ingress auth is uniform:

| Harness | Sends |
|---|---|
| Claude Code | `Authorization: Bearer <ANTHROPIC_AUTH_TOKEN>` |
| Codex | `Authorization: Bearer <env_key>` |
| tokenworm | `Authorization: Bearer <api_key_env>` |

`x-api-key` is also accepted. `Authorization` wins when both are present.
Comparison is constant-time even in the single-tenant build — a timing oracle on
the eval rig's token is still a timing oracle, and the same code path graduates to
production.

In **capture mode** there is no coderoute credential: the client's own token is
forwarded verbatim to the vendor, which is what lets each harness do real work
with no setup.

## Dialects are not interchangeable

`Dialect::is_byte_preserving_to()` returns true only for exact matches. In
particular `OpenAiResponses` and `OpenAiChat` are **not** compatible despite the
shared vendor — Responses uses `input` items rather than `messages`, and carries
`store` / `previous_response_id`.

`OpenAiResponses` is the only stateful dialect. `store: true` plus
`previous_response_id` implies server-side conversation state that **no upstream
provides**, so coderoute holds it. That is a real implementation cost of choosing
the Responses surface, not a formality.

## Dialect naming is one token everywhere

The same string names a capture directory, a field in the capture JSON, and a
`--forward` argument:

```
openai_chat   anthropic_messages   openai_responses
```

`Dialect` variants carry explicit `serde(rename)` values rather than relying on
`rename_all = "snake_case"`, which would derive `open_ai_chat` from `OpenAiChat`
and disagree with `as_str()`. A test asserts the two agree exactly — a mismatch
here shows up as fixtures that quietly fail to line up with the directory they
live in, rather than as an error.

## Streaming

All three dialects stream via SSE, and the shapes differ in ways that matter:

- **OpenAI chat** — `data:` lines with no `event:` names, terminated by a literal
  `data: [DONE]` which is **not** JSON.
- **Anthropic messages** — named events: `message_start`, `content_block_start`,
  `content_block_delta`, `content_block_stop`, `message_delta`, `message_stop`.
- **OpenAI responses** — `response.*` event names.

Synthesising the Anthropic sequence from OpenAI chunks is the hardest single piece
of M3, which is why capture mode records streams as an **ordered event list with
boundaries preserved** rather than a concatenated string. A concatenated capture
would be untestable for exactly the property that is hard.

Capture-mode relay is chunk-by-chunk: buffering a whole stream before replying
would hide latency regressions and change the harness's own timing behaviour.

## Errors

`Error::status()` maps deliberately conservatively — an internal routing failure is
never reported as a 4xx, because a harness that receives a 4xx will "fix" its
request and retry something that was never wrong.

| Condition | Status |
|---|---|
| malformed request, unknown dialect, unsupported field | 400 |
| authentication failed | 401 |
| unknown model | 404 |
| tenant over quota | 429 |
| no feasible model | 422 |
| upstream error | passed through verbatim |
| config / serialisation / IO | 500 |

`UnsupportedField` exists so an unmodelled field is either refused or carried
through and logged — never silently dropped.

## Fidelity guarantees

- **No semantic modification** in either fidelity mode: no summarisation, no
  truncation, no history rewriting. That stays behind an explicit per-tenant
  opt-in and is off.
- **Byte-preserving where possible**: ingress dialect == egress dialect means the
  original body is forwarded with only the `model` field rewritten.
- **Deterministic where translation is required**: canonical key order, stable
  tool order, no incidental whitespace. Non-determinism here silently destroys the
  upstream prefix cache — see [cache-economics.md](cache-economics.md).

## Status

Capture mode (M0) serves all of the above as a transparent relay and is verified
against Ollama Cloud for GET, non-streaming POST, and streaming POST. The routing
implementations land in M2 (`openai_chat`) and M3 (`anthropic_messages`,
`openai_responses`).
