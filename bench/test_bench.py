"""Offline regression tests for benchmark attribution and methodology."""

from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent))

import grind  # noqa: E402
import gap_sweep  # noqa: E402
import run as bench_run  # noqa: E402
import session  # noqa: E402


class RunTagTests(unittest.TestCase):
    def test_long_names_keep_model_identity_in_the_hash(self) -> None:
        setup = "a-very-long-setup-name-" * 8
        qwen = grind.run_tag("g1", setup, "hetzner:Qwen/Qwen3.6-35B-A3B-FP8")
        kimi = grind.run_tag("g1", setup, "hetzner:Kimi-K2.7-Code")

        self.assertNotEqual(qwen, kimi)
        self.assertLessEqual(len(qwen), grind.MAX_RUN_TAG_LEN)
        self.assertRegex(qwen, r"^[A-Za-z0-9_-]+$")
        self.assertEqual(
            qwen,
            grind.run_tag("g1", setup, "hetzner:Qwen/Qwen3.6-35B-A3B-FP8"),
        )

    def test_turn_suffix_stays_within_ingress_limit(self) -> None:
        base = grind.run_tag("sess", "x" * 200, "model/with/slashes")
        self.assertLessEqual(len(f"{base}-t9"), 64)
        self.assertIsNotNone(re.fullmatch(r"[A-Za-z0-9_-]+", base))


class CeilingTests(unittest.TestCase):
    def test_ceiling_does_not_use_per_item_future_luck(self) -> None:
        # Each model gets one of two debug items right. A per-item oracle scores 1.0, but no policy
        # observing only `debug` can predict which model will be lucky on which item: the ceiling is .5.
        records = []
        for arm, verdicts in (("a", ("accepted", "rejected")), ("b", ("rejected", "accepted"))):
            for turn, verdict in enumerate(verdicts):
                records.append(
                    {
                        "arm": arm,
                        "kind": "debug",
                        "arc": 0,
                        "round": 0,
                        "turn": turn,
                        "verdict": verdict,
                    }
                )

        self.assertEqual(session.best_fixed_per_kind_ceiling(records), (0.5, 2))

    def test_auto_is_excluded_from_the_fixed_ceiling(self) -> None:
        records = [
            {"arm": "auto", "kind": "review", "arc": 0, "round": 0, "turn": 0,
             "verdict": "accepted"},
            {"arm": "fixed", "kind": "review", "arc": 0, "round": 0, "turn": 0,
             "verdict": "rejected"},
        ]
        self.assertEqual(session.best_fixed_per_kind_ceiling(records), (0.0, 1))

    def test_gap_sweep_reads_the_achievable_ceiling_label(self) -> None:
        summary = gap_sweep.parse_summary(
            """--- summary -------------------------------------------------------
  auto                               0.800  (n=10)
  opencode_go:alpha                  0.600  (n=10)
  ceiling (best fixed per kind)      0.900  (n=10)
"""
        )
        self.assertEqual(summary["ceiling (best fixed per kind)"], 0.9)
        self.assertNotIn("oracle (best fixed per turn)", summary)


class FrozenOutcomeTests(unittest.TestCase):
    def test_tokenworm_coderoute_adapter_serializes_tools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            "os.environ", {"TOKENWORM_BINARY": "/bin/true"}
        ):
            adapter = bench_run.ca.build("tokenworm", "coderoute", model="auto")
            workspace = Path(tmp) / "workspace"
            workspace.mkdir()
            run_dir = Path(tmp) / "run"
            adapter.command("work", str(workspace), str(run_dir))
            config = json.loads((run_dir / "tw-config" / "config.json").read_text())
            self.assertEqual(config["agent"], {"parallel_tools": False})
            self.assertEqual(adapter.binary, "/bin/true")

    def test_frozen_run_keeps_trace_tag_but_does_not_report(self) -> None:
        adapter = SimpleNamespace(
            name="tokenworm@coderoute",
            model="auto",
            base_url="http://127.0.0.1:8787/v1",
        )
        task = SimpleNamespace(id="project")
        metric = SimpleNamespace(
            success=True,
            error=None,
            wall_time_s=1.0,
            total_tokens=10,
            tool_calls_total=2,
        )

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            bench_run, "run_one", return_value=metric
        ), mock.patch.object(bench_run, "_report_outcome") as report, mock.patch.object(
            bench_run, "PACING_S", 0
        ):
            bench_run.run_matrix_reporting(
                task, [adapter], 1, tmp, report_outcomes=False
            )
            report.assert_not_called()
            self.assertEqual(adapter.base_url, "http://127.0.0.1:8787/v1")
            tag = (
                Path(tmp)
                / "project"
                / "tokenworm@coderoute"
                / "trial-1"
                / "coderoute_run_tag.txt"
            ).read_text().strip()
            self.assertRegex(tag, r"^t[0-9a-f]{16}$")


if __name__ == "__main__":
    unittest.main()
