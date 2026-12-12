"""coderoute-flavoured adapters over tokenworm's eval harness.

Design constraint: **tokenworm is not modified.** Every adapter here subclasses one
of tokenworm's and overrides `command()` only to inject environment variables. That
is possible because `tokenworm/evals/harness/base.py:77` already overlays
`CommandSpec.env` onto `os.environ`, and `TokenwormAdapter.__init__` already accepts
`base_url` / `api_key_env` through its `config` dict.

Each adapter exists in two routings, and the pair is the whole point of the rig:

* ``direct``    — straight to the upstream. The fixed-model baseline, and the source
                  of the bootstrap corpus.
* ``coderoute`` — through the proxy, which picks the model.

A measurement of the second without the first is unfalsifiable, so both are
first-class rather than one being a debug mode.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Optional

# tokenworm's harness is imported, not vendored: it owns the metric schema and the
# verifier, and a copy here would drift from the thing it is meant to match.
TOKENWORM_EVALS = Path(
    os.environ.get(
        "TOKENWORM_EVALS",
        Path(__file__).resolve().parents[2] / "tokenworm" / "evals",
    )
).resolve()

if not (TOKENWORM_EVALS / "harness").is_dir():
    raise SystemExit(
        f"tokenworm eval harness not found at {TOKENWORM_EVALS}\n"
        f"Set TOKENWORM_EVALS to the path of tokenworm/evals."
    )

sys.path.insert(0, str(TOKENWORM_EVALS))

from harness.base import Adapter, CommandSpec  # noqa: E402
from harness.adapters.claude_code import ClaudeCodeAdapter  # noqa: E402
from harness.adapters.codex import CodexAdapter  # noqa: E402
from harness.adapters.tokenworm import TokenwormAdapter  # noqa: E402

DEFAULT_BASE_URL = "http://127.0.0.1:8787"
DEFAULT_KEY_ENV = "CODEROUTE_API_KEY"

# `auto` asks coderoute to choose. Any other value pins a model and turns the run
# into a baseline measurement instead of a routing one.
AUTO = "auto"


def _key(config: dict) -> str:
    """Resolve the coderoute ingress token, or explain what is missing."""
    env_name = config.get("api_key_env", DEFAULT_KEY_ENV)
    token = os.environ.get(env_name)
    if not token:
        raise SystemExit(
            f"{env_name} is not set — coderoute ingress requires a bearer token.\n"
            f"  export {env_name}=$(openssl rand -hex 16)\n"
            f"and start the proxy with the same value."
        )
    return token


# --------------------------------------------------------------------------- #
# Claude Code
# --------------------------------------------------------------------------- #

class CoderouteClaudeCode(ClaudeCodeAdapter):
    """Claude Code routed through coderoute's Anthropic Messages surface.

    Inherits the parent's argv entirely — including
    ``--dangerously-skip-permissions`` and ``--output-format stream-json`` — and adds
    only the two environment variables that redirect it.
    """

    name = "claude-code@coderoute"

    def __init__(self, model: str = AUTO, config: Optional[dict] = None) -> None:
        super().__init__(model, config)
        self.base_url = self.config.get("base_url", DEFAULT_BASE_URL)

    def is_available(self) -> tuple[bool, str]:
        ok, reason = super().is_available()
        if not ok:
            return ok, reason
        env_name = self.config.get("api_key_env", DEFAULT_KEY_ENV)
        if not os.environ.get(env_name):
            return False, f"{env_name} not set (needed for coderoute ingress)"
        return True, ""

    def command(self, prompt: str, workspace: str, run_dir: str) -> CommandSpec:
        spec = super().command(prompt, workspace, run_dir)
        spec.env.update(
            {
                "ANTHROPIC_BASE_URL": self.base_url,
                "ANTHROPIC_AUTH_TOKEN": _key(self.config),
                # Route the small-fast model too. Those requests are short and
                # prefix-independent, so they carry no cache-switch penalty — the
                # cheapest available win in the whole system.
                "ANTHROPIC_SMALL_FAST_MODEL": self.config.get(
                    "small_fast_model", AUTO
                ),
            }
        )
        return spec


# --------------------------------------------------------------------------- #
# Codex
# --------------------------------------------------------------------------- #

class CoderouteCodex(CodexAdapter):
    """Codex routed through coderoute.

    Codex reads ``$CODEX_HOME/config.toml``. The user's real ``~/.codex/config.toml``
    holds live trust-level and auth state, so it is **never touched** — a throwaway
    CODEX_HOME is generated per run instead.

    ``wire_api`` selects the surface: ``responses`` is Codex's native stateful API
    (and the harder implementation, since ``previous_response_id`` has no upstream
    equivalent); ``chat`` is the escape hatch against the simpler OpenAI-chat
    surface.
    """

    name = "codex@coderoute"

    def __init__(self, model: str = AUTO, config: Optional[dict] = None) -> None:
        super().__init__(model, config)
        self.base_url = self.config.get("base_url", DEFAULT_BASE_URL)
        self.wire_api = self.config.get("wire_api", "chat")
        if self.wire_api not in ("chat", "responses"):
            raise SystemExit(
                f"wire_api must be 'chat' or 'responses', got {self.wire_api!r}"
            )

    def is_available(self) -> tuple[bool, str]:
        ok, reason = super().is_available()
        if not ok:
            return ok, reason
        env_name = self.config.get("api_key_env", DEFAULT_KEY_ENV)
        if not os.environ.get(env_name):
            return False, f"{env_name} not set (needed for coderoute ingress)"
        return True, ""

    def command(self, prompt: str, workspace: str, run_dir: str) -> CommandSpec:
        spec = super().command(prompt, workspace, run_dir)

        codex_home = Path(run_dir) / "codex-home"
        codex_home.mkdir(parents=True, exist_ok=True)
        (codex_home / "config.toml").write_text(
            "\n".join(
                [
                    f'model = "{self.model}"',
                    'model_provider = "coderoute"',
                    "",
                    "[model_providers.coderoute]",
                    'name = "coderoute"',
                    f'base_url = "{self.base_url}/v1"',
                    f'env_key = "{self.config.get("api_key_env", DEFAULT_KEY_ENV)}"',
                    f'wire_api = "{self.wire_api}"',
                    "",
                    # The eval workspace is disposable and already isolated; the
                    # parent adapter also passes
                    # --dangerously-bypass-approvals-and-sandbox.
                    f'[projects."{os.path.abspath(workspace)}"]',
                    'trust_level = "trusted"',
                    "",
                ]
            )
        )

        spec.env.update(
            {
                "CODEX_HOME": str(codex_home),
                self.config.get("api_key_env", DEFAULT_KEY_ENV): _key(self.config),
            }
        )
        return spec


# --------------------------------------------------------------------------- #
# tokenworm
# --------------------------------------------------------------------------- #

class CoderouteTokenworm(TokenwormAdapter):
    """tokenworm routed through coderoute's OpenAI-chat surface.

    The parent already writes a throwaway ``config.json`` pointing its
    ``ollama_native`` provider at ``base_url``, so this needs no override at all —
    only different construction arguments. Subclassed purely to carry a distinct
    ``name``, which keeps the two routings apart in the report.

    This is also why coderoute has no Ollama-native ``/api/chat`` ingress: tokenworm
    arrives over the OpenAI-compatible surface, so a native one would have no
    consumer.
    """

    name = "tokenworm@coderoute"

    def __init__(self, model: str = AUTO, config: Optional[dict] = None) -> None:
        cfg = dict(config or {})
        cfg.setdefault("base_url", f"{DEFAULT_BASE_URL}/v1")
        cfg.setdefault("api_key_env", DEFAULT_KEY_ENV)
        if binary := os.environ.get("TOKENWORM_BINARY"):
            cfg.setdefault("binary", binary)
        super().__init__(model, cfg)

    def command(self, prompt: str, workspace: str, run_dir: str) -> CommandSpec:
        spec = super().command(prompt, workspace, run_dir)
        config_path = Path(run_dir) / "tw-config" / "config.json"
        tokenworm_config = json.loads(config_path.read_text())
        # The current tokenworm checkout can double-free when a model returns
        # parallel tool calls. Serial execution is also the fairer measurement:
        # every fleet arm sees the same ordering and filesystem state.
        tokenworm_config["agent"] = {
            "parallel_tools": bool(self.config.get("parallel_tools", False))
        }
        config_path.write_text(json.dumps(tokenworm_config, indent=2))
        return spec

    def is_available(self) -> tuple[bool, str]:
        ok, reason = super().is_available()
        # The parent attributes a missing key to Ollama Cloud, which is wrong here
        # and sends anyone debugging it to the wrong credential.
        if not ok and self.api_key_env in reason:
            return False, f"{self.api_key_env} not set (needed for coderoute ingress)"
        return ok, reason


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #

#: Adapters that route through coderoute (model chosen by the router).
VIA_CODEROUTE: dict[str, type[Adapter]] = {
    CoderouteTokenworm.name: CoderouteTokenworm,
    CoderouteCodex.name: CoderouteCodex,
    CoderouteClaudeCode.name: CoderouteClaudeCode,
}

#: Unmodified adapters, straight to the upstream. The baselines.
VIA_DIRECT: dict[str, type[Adapter]] = {
    TokenwormAdapter.name: TokenwormAdapter,
    CodexAdapter.name: CodexAdapter,
    ClaudeCodeAdapter.name: ClaudeCodeAdapter,
}

#: Default models for direct runs. Deliberately explicit: a baseline with an
#: implicit model is not a baseline.
DIRECT_MODELS: dict[str, str] = {
    "tokenworm": "glm-5.2",
    "codex": "gpt-5-codex",
    "claude-code": "claude-opus-4-8",
}


def build(
    harness: str,
    via: str = "coderoute",
    model: Optional[str] = None,
    config: Optional[dict[str, Any]] = None,
) -> Adapter:
    """Construct an adapter.

    ``harness`` is a short name (``tokenworm``, ``codex``, ``claude-code``);
    ``via`` is ``coderoute`` or ``direct``.
    """
    if via == "coderoute":
        key = f"{harness}@coderoute"
        if key not in VIA_CODEROUTE:
            raise KeyError(
                f"unknown harness {harness!r}; known: "
                f"{', '.join(sorted(h.split('@')[0] for h in VIA_CODEROUTE))}"
            )
        return VIA_CODEROUTE[key](model=model or AUTO, config=config)

    if via == "direct":
        if harness not in VIA_DIRECT:
            raise KeyError(
                f"unknown harness {harness!r}; known: {', '.join(sorted(VIA_DIRECT))}"
            )
        return VIA_DIRECT[harness](
            model=model or DIRECT_MODELS.get(harness, "default"), config=config
        )

    raise KeyError(f"via must be 'coderoute' or 'direct', got {via!r}")


HARNESSES = ("tokenworm", "codex", "claude-code")


def describe_availability() -> list[tuple[str, str, bool, str]]:
    """(harness, via, ok, reason) for every combination — a preflight check.

    Run this before a long matrix: discovering a missing binary or an unset token
    after an hour of billed runs is an avoidable waste.
    """
    out = []
    for harness in HARNESSES:
        for via in ("direct", "coderoute"):
            try:
                adapter = build(harness, via)
                ok, reason = adapter.is_available()
            except SystemExit as e:
                ok, reason = False, str(e).splitlines()[0]
            except Exception as e:  # noqa: BLE001 - preflight must never abort
                ok, reason = False, f"{type(e).__name__}: {e}"
            out.append((harness, via, ok, reason))
    return out


if __name__ == "__main__":
    print(f"tokenworm harness: {TOKENWORM_EVALS}")
    print()
    for harness, via, ok, reason in describe_availability():
        status = "available" if ok else f"UNAVAILABLE: {reason}"
        print(f"  {harness:14s} via {via:10s} {status}")
