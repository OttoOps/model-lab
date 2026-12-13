"""Tests for Harness-powered routing in benchmark.py.

benchmark.py uses Harness from prehend for context-length routing and
multi-trajectory selection. These tests verify CLI flags, parameter
propagation, and dispatch behavior.
"""

import pytest

pytest.importorskip("prehend")

import json
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

from model_lab.rlm import benchmark

# ---------------------------------------------------------------------------
# CLI flags
# ---------------------------------------------------------------------------


class TestCLIFlags:
    def _help(self) -> str:
        return subprocess.run(
            [sys.executable, "-m", "model_lab.rlm.benchmark", "--help"],
            capture_output=True,
            text=True,
        ).stdout

    def test_help_lists_direct_threshold(self) -> None:
        assert "--direct-threshold" in self._help()

    def test_help_lists_candidates(self) -> None:
        assert "--candidates" in self._help()

    def test_help_lists_candidate_temperature(self) -> None:
        assert "--candidate-temperature" in self._help()

    def test_help_lists_confidence(self) -> None:
        assert "--confidence" in self._help()

    def test_help_lists_candidate_parallel(self) -> None:
        assert "--candidate-parallel" in self._help()

    def test_defaults(self) -> None:
        stdout_lower = self._help().lower()
        assert "default: 0" in stdout_lower or "default 0" in stdout_lower
        assert "default: 1" in stdout_lower or "default 1" in stdout_lower


# ---------------------------------------------------------------------------
# _run_one_task dispatch: Harness handles routing internally
# ---------------------------------------------------------------------------


class TestRunOneTaskDispatch:
    """Verify _run_one_task creates a Harness with the right params."""

    def _base_params(
        self, context_len: int, direct_threshold: int = 0, n_candidates: int = 1
    ) -> dict[str, Any]:
        return {
            "task": {
                "id": "routing_test",
                "context": "x" * context_len,
                "query": "what?",
                "type": "test",
                "expected_answer": "42",
            },
            "idx": 0,
            "model_name": "test-model",
            "base_url": "http://localhost:9999/v1",
            "max_iterations": 5,
            "max_depth": 2,
            "timeout": 30,
            "log_dir": "/tmp/test_bench_routing",
            "direct_threshold": direct_threshold,
            "n_candidates": n_candidates,
        }

    @patch("model_lab.rlm.benchmark.Harness")
    @patch("model_lab.rlm.benchmark.RLMLogger")
    def test_creates_srlm_with_threshold(
        self, mock_logger_cls: MagicMock, mock_harness_cls: MagicMock
    ) -> None:
        mock_response = MagicMock()
        mock_response.response = "42"
        mock_response.metadata = {"mode": "rlm"}
        mock_harness_cls.return_value.completion.return_value = mock_response
        benchmark._run_one_task(self._base_params(50000, direct_threshold=30000))
        call_kwargs = mock_harness_cls.call_args.kwargs
        assert call_kwargs["direct_threshold"] == 30000

    @patch("model_lab.rlm.benchmark.Harness")
    @patch("model_lab.rlm.benchmark.RLMLogger")
    def test_creates_srlm_with_candidates(
        self, mock_logger_cls: MagicMock, mock_harness_cls: MagicMock
    ) -> None:
        mock_response = MagicMock()
        mock_response.response = "42"
        mock_response.metadata = {"mode": "rlm"}
        mock_harness_cls.return_value.completion.return_value = mock_response
        benchmark._run_one_task(self._base_params(50000, n_candidates=4))
        call_kwargs = mock_harness_cls.call_args.kwargs
        assert call_kwargs["n_candidates"] == 4

    @patch("model_lab.rlm.benchmark.Harness")
    @patch("model_lab.rlm.benchmark.RLMLogger")
    def test_result_has_mode_field(
        self, mock_logger_cls: MagicMock, mock_harness_cls: MagicMock
    ) -> None:
        mock_response = MagicMock()
        mock_response.response = "42"
        mock_response.metadata = {"mode": "direct"}
        mock_harness_cls.return_value.completion.return_value = mock_response
        result = benchmark._run_one_task(self._base_params(500, direct_threshold=30000))
        assert result["mode"] == "direct"

    @patch("model_lab.rlm.benchmark.Harness")
    @patch("model_lab.rlm.benchmark.RLMLogger")
    def test_defaults_to_rlm_mode(
        self, mock_logger_cls: MagicMock, mock_harness_cls: MagicMock
    ) -> None:
        mock_response = MagicMock()
        mock_response.response = "42"
        mock_response.metadata = {"mode": "rlm"}
        mock_harness_cls.return_value.completion.return_value = mock_response
        result = benchmark._run_one_task(self._base_params(100, direct_threshold=0))
        call_kwargs = mock_harness_cls.call_args.kwargs
        assert call_kwargs["direct_threshold"] == 0
        assert result["mode"] == "rlm"

    @patch("model_lab.rlm.benchmark.Harness")
    @patch("model_lab.rlm.benchmark.RLMLogger")
    def test_passes_candidate_temperature(
        self, mock_logger_cls: MagicMock, mock_harness_cls: MagicMock
    ) -> None:
        mock_response = MagicMock()
        mock_response.response = "42"
        mock_response.metadata = {"mode": "rlm"}
        mock_harness_cls.return_value.completion.return_value = mock_response
        params = self._base_params(100)
        params["candidate_temperature"] = 0.7
        benchmark._run_one_task(params)
        call_kwargs = mock_harness_cls.call_args.kwargs
        assert call_kwargs["candidate_temperature"] == 0.7

    @patch("model_lab.rlm.benchmark.Harness")
    @patch("model_lab.rlm.benchmark.RLMLogger")
    def test_passes_confidence_elicitation(
        self, mock_logger_cls: MagicMock, mock_harness_cls: MagicMock
    ) -> None:
        mock_response = MagicMock()
        mock_response.response = "42"
        mock_response.metadata = {"mode": "rlm"}
        mock_harness_cls.return_value.completion.return_value = mock_response
        params = self._base_params(100)
        params["confidence_elicitation"] = True
        benchmark._run_one_task(params)
        call_kwargs = mock_harness_cls.call_args.kwargs
        assert call_kwargs["confidence_elicitation"] is True

    @patch("model_lab.rlm.benchmark.Harness")
    @patch("model_lab.rlm.benchmark.RLMLogger")
    def test_passes_candidate_parallel(
        self, mock_logger_cls: MagicMock, mock_harness_cls: MagicMock
    ) -> None:
        mock_response = MagicMock()
        mock_response.response = "42"
        mock_response.metadata = {"mode": "rlm"}
        mock_harness_cls.return_value.completion.return_value = mock_response
        params = self._base_params(100)
        params["candidate_parallel"] = 2
        benchmark._run_one_task(params)
        call_kwargs = mock_harness_cls.call_args.kwargs
        assert call_kwargs["candidate_parallel"] == 2

    @patch("model_lab.rlm.benchmark.Harness")
    @patch("model_lab.rlm.benchmark.RLMLogger")
    def test_candidate_parallel_defaults_to_sequential(
        self, mock_logger_cls: MagicMock, mock_harness_cls: MagicMock
    ) -> None:
        mock_response = MagicMock()
        mock_response.response = "42"
        mock_response.metadata = {"mode": "rlm"}
        mock_harness_cls.return_value.completion.return_value = mock_response
        benchmark._run_one_task(self._base_params(100))
        call_kwargs = mock_harness_cls.call_args.kwargs
        assert call_kwargs["candidate_parallel"] == 1

    @patch("model_lab.rlm.benchmark.Harness")
    @patch("model_lab.rlm.benchmark.RLMLogger")
    def test_error_returns_mode_error(
        self, mock_logger_cls: MagicMock, mock_harness_cls: MagicMock
    ) -> None:
        mock_harness_cls.return_value.completion.side_effect = RuntimeError("boom")
        result = benchmark._run_one_task(self._base_params(100))
        assert result["correct"] is False
        assert result["mode"] == "error"
        assert "boom" in result["error"]


# ---------------------------------------------------------------------------
# run_benchmark -> common dict wiring
# ---------------------------------------------------------------------------


class TestRunBenchmarkWiring:
    """A param accepted by run_benchmark but missing from the common dict is
    silently swallowed by params.get defaults in _run_one_task."""

    @patch("model_lab.rlm.benchmark._run_tasks_parallel")
    def test_common_dict_threads_candidate_parallel(
        self, mock_run: MagicMock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mock_run.return_value = iter([])
        tasks_dir = tmp_path / "tasks"
        tasks_dir.mkdir()
        (tasks_dir / "t.json").write_text(
            json.dumps({"id": "t1", "context": "c", "query": "q", "type": "test"})
        )
        monkeypatch.setattr(benchmark, "RESULTS_DIR", tmp_path / "results")
        benchmark.run_benchmark(
            "test-model",
            "http://localhost:9999/v1",
            tasks_dir=tasks_dir,
            candidate_parallel=2,
        )
        common = mock_run.call_args[0][1]
        assert common["candidate_parallel"] == 2
