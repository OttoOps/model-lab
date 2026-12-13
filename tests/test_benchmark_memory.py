"""Tests for the optional experience-memory opt-in in benchmark.py.

When --memory-bank is set, _run_one_task builds a prehend MemoryConfig from the
params and passes it to Harness(memory=...), which wraps the solve in the
experience-memory layer (retrieve -> inject -> solve -> collect) so each solve
grows the bank. When unset, memory=None and the path is byte-identical to a
bare SRLM solve (ADR-0005 no-memory baseline integrity). These tests assert the
param -> MemoryConfig mapping without a live server by patching benchmark.Harness
and inspecting the memory= kwarg -- construction does not touch the network.
"""

import pytest

pytest.importorskip("prehend")

import json
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

from prehend import MemoryConfig

from model_lab.rlm import benchmark


def _params(**extra: Any) -> dict[str, Any]:
    """Minimal _run_one_task params; extra overrides/adds (e.g. memory_bank)."""
    p: dict[str, Any] = {
        "task": {
            "id": "m1",
            "context": "CTX",
            "query": "Q",
            "type": "test",
            "expected_answer": "42",
        },
        "idx": 0,
        "model_name": "test-model",
        "base_url": "http://localhost:8080/v1",
        "max_iterations": 5,
        "max_depth": 2,
        "timeout": 30,
        "log_dir": "/tmp/test_bench_memory",
    }
    p.update(extra)
    return p


def _memory_arg(mock_harness_cls: MagicMock) -> Any:
    """The memory= kwarg passed to the Harness constructed by _run_one_task."""
    return mock_harness_cls.call_args.kwargs["memory"]


def _run_with_harness(params: dict[str, Any]) -> MagicMock:
    """Run _run_one_task with Harness + RLMLogger patched; return the Harness mock."""
    with (
        patch("model_lab.rlm.benchmark.Harness") as mock_harness_cls,
        patch("model_lab.rlm.benchmark.RLMLogger"),
    ):
        mock_response = MagicMock()
        mock_response.response = "42"
        mock_response.metadata = {"mode": "rlm"}
        mock_harness_cls.return_value.completion.return_value = mock_response
        benchmark._run_one_task(params)
    return mock_harness_cls


# ---------------------------------------------------------------------------
# param -> MemoryConfig mapping (memory=... passed to Harness)
# ---------------------------------------------------------------------------


def test_no_memory_bank_passes_memory_none() -> None:
    # Baseline integrity: memory off (explicit None) -> Harness(memory=None).
    mock_harness_cls = _run_with_harness(_params(memory_bank=None))
    assert _memory_arg(mock_harness_cls) is None


def test_missing_memory_bank_key_passes_memory_none() -> None:
    # memory_bank key absent entirely -> Harness(memory=None).
    mock_harness_cls = _run_with_harness(_params())
    assert _memory_arg(mock_harness_cls) is None


def test_memory_bank_builds_memory_config(tmp_path: Path) -> None:
    bank_dir = tmp_path / "bank"
    mock_harness_cls = _run_with_harness(
        _params(
            memory_bank=str(bank_dir),
            embed_model="embed-model",
            reflect_model="reflect-model",
        )
    )
    mem = _memory_arg(mock_harness_cls)
    assert isinstance(mem, MemoryConfig)
    assert mem.bank_dir == str(bank_dir)
    assert mem.embed_model == "embed-model"
    assert mem.reflect_model == "reflect-model"


def test_memory_passes_separate_embed_url(tmp_path: Path) -> None:
    mock_harness_cls = _run_with_harness(
        _params(
            memory_bank=str(tmp_path / "bank"),
            embed_url="http://localhost:8081/v1",
            embed_model="bge-m3",
            reflect_model="gemma",
        )
    )
    mem = _memory_arg(mock_harness_cls)
    assert mem.embed_url == "http://localhost:8081/v1"


def test_memory_passes_retrieval_tightness(tmp_path: Path) -> None:
    mock_harness_cls = _run_with_harness(
        _params(
            memory_bank=str(tmp_path / "bank"),
            embed_model="bge-m3",
            reflect_model="gemma",
            memory_k_max=1,
            memory_min_cosine=0.75,
        )
    )
    mem = _memory_arg(mock_harness_cls)
    assert mem.k_max == 1
    assert mem.min_cosine == 0.75


def test_memory_retrieval_tightness_omitted_when_unset(tmp_path: Path) -> None:
    # Unset -> MemoryConfig leaves k_max/min_cosine None, so prehend's defaults
    # (k_max=3, min_cosine=0.65) apply downstream.
    mock_harness_cls = _run_with_harness(
        _params(
            memory_bank=str(tmp_path / "bank"),
            embed_model="bge-m3",
            reflect_model="gemma",
        )
    )
    mem = _memory_arg(mock_harness_cls)
    assert mem.k_max is None
    assert mem.min_cosine is None


def test_memory_passes_freeze_retrieval(tmp_path: Path) -> None:
    # The cold/warm driver's cold phase sets freeze_retrieval so a cold task can't
    # read memories written by earlier cold tasks (write-only baseline).
    mock_harness_cls = _run_with_harness(
        _params(
            memory_bank=str(tmp_path / "bank"),
            embed_model="bge-m3",
            reflect_model="gemma",
            freeze_retrieval=True,
        )
    )
    mem = _memory_arg(mock_harness_cls)
    assert mem.freeze_retrieval is True


def test_memory_freeze_retrieval_defaults_false(tmp_path: Path) -> None:
    mock_harness_cls = _run_with_harness(
        _params(
            memory_bank=str(tmp_path / "bank"),
            embed_model="bge-m3",
            reflect_model="gemma",
        )
    )
    mem = _memory_arg(mock_harness_cls)
    assert mem.freeze_retrieval is False


def test_memory_config_carries_observer(tmp_path: Path) -> None:
    # The eval reaches prehend's memory metrics only through MemoryConfig, so
    # _run_one_task must attach the process-wide PrometheusMemoryObserver when
    # prometheus_client is importable (it is, in this venv).
    mock_harness_cls = _run_with_harness(
        _params(
            memory_bank=str(tmp_path / "bank"),
            embed_model="bge-m3",
            reflect_model="gemma",
        )
    )
    mem = _memory_arg(mock_harness_cls)
    assert mem.observer is not None
    assert type(mem.observer).__name__ == "PrometheusMemoryObserver"


def test_pushes_memory_group_per_task_when_gateway_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # With PREHEND_PUSHGATEWAY set, a completed memory task pushes its registry
    # keyed by {phase, task_id} so the gateway keeps one group per task.
    monkeypatch.setenv("PREHEND_PUSHGATEWAY", "127.0.0.1:9091")
    monkeypatch.setenv("PREHEND_EVAL_PHASE", "warm")
    with patch("prometheus_client.pushadd_to_gateway") as mock_push:
        _run_with_harness(
            _params(
                task={
                    "id": "kb_multihop_007",
                    "context": "CTX",
                    "query": "Q",
                    "type": "test",
                    "expected_answer": "42",
                },
                memory_bank=str(tmp_path / "bank"),
                embed_model="bge-m3",
                reflect_model="gemma",
            )
        )
    assert mock_push.call_count == 1
    _, kwargs = mock_push.call_args
    assert mock_push.call_args[0][0] == "127.0.0.1:9091"
    assert kwargs["job"] == "prehend-eval"
    assert kwargs["grouping_key"] == {"phase": "warm", "task_id": "kb_multihop_007"}


def test_no_push_without_gateway(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # No PREHEND_PUSHGATEWAY -> the push is a no-op even with memory configured.
    monkeypatch.delenv("PREHEND_PUSHGATEWAY", raising=False)
    with patch("prometheus_client.pushadd_to_gateway") as mock_push:
        _run_with_harness(
            _params(
                memory_bank=str(tmp_path / "bank"),
                embed_model="bge-m3",
                reflect_model="gemma",
            )
        )
    mock_push.assert_not_called()


# ---------------------------------------------------------------------------
# Periodic pusher: a SIGKILL'd (hard-timeout) task skips its finally, so a
# one-shot end push loses every timed-out task. A background thread pushes
# while the solve runs, leaving recent state on the gateway even if killed.
# ---------------------------------------------------------------------------


def test_periodic_pusher_no_gateway_is_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PREHEND_PUSHGATEWAY", raising=False)
    with (
        patch("model_lab.rlm.benchmark._push_eval_metrics") as push,
        benchmark._eval_metrics_pusher("t1"),
    ):
        pass
    push.assert_not_called()


def test_periodic_pusher_final_push_on_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    # Even with no tick (long interval), a final push captures the completed task.
    monkeypatch.setenv("PREHEND_PUSHGATEWAY", "127.0.0.1:9091")
    monkeypatch.setenv("PREHEND_PUSH_INTERVAL", "30")
    with (
        patch("model_lab.rlm.benchmark._push_eval_metrics") as push,
        benchmark._eval_metrics_pusher("t1"),
    ):
        pass
    push.assert_called_once_with("t1")


def test_periodic_pusher_ticks_during_solve(monkeypatch: pytest.MonkeyPatch) -> None:
    # Short interval -> the background thread pushes repeatedly while the body
    # is "running", so a task killed mid-solve still left groups on the gateway.
    import time as _time

    monkeypatch.setenv("PREHEND_PUSHGATEWAY", "127.0.0.1:9091")
    monkeypatch.setenv("PREHEND_PUSH_INTERVAL", "0.05")
    with (
        patch("model_lab.rlm.benchmark._push_eval_metrics") as push,
        benchmark._eval_metrics_pusher("t1"),
    ):
        _time.sleep(0.22)  # ~4 ticks
    # several periodic ticks + one final push, all for this task
    assert push.call_count >= 3
    assert all(c.args == ("t1",) for c in push.call_args_list)


def test_periodic_pusher_final_push_runs_on_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # An errored task still pushes its final state (the with-exit runs on raise).
    monkeypatch.setenv("PREHEND_PUSHGATEWAY", "127.0.0.1:9091")
    monkeypatch.setenv("PREHEND_PUSH_INTERVAL", "30")
    with patch("model_lab.rlm.benchmark._push_eval_metrics") as push:
        try:
            with benchmark._eval_metrics_pusher("t1"):
                raise RuntimeError("boom")
        except RuntimeError:
            pass
    push.assert_called_once_with("t1")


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

    def test_help_lists_memory_bank(self) -> None:
        assert "--memory-bank" in self._help()

    def test_help_lists_embed_model(self) -> None:
        assert "--embed-model" in self._help()

    def test_help_lists_reflect_model(self) -> None:
        assert "--reflect-model" in self._help()

    def test_help_lists_embed_url(self) -> None:
        assert "--embed-url" in self._help()


# ---------------------------------------------------------------------------
# _run_one_task routes through the memory seam
# ---------------------------------------------------------------------------


class TestRunOneTaskMemory:
    def _params(self, **extra: Any) -> dict[str, Any]:
        p: dict[str, Any] = {
            "task": {
                "id": "m1",
                "context": "CTX",
                "query": "Q",
                "type": "test",
                "expected_answer": "42",
            },
            "idx": 0,
            "model_name": "test-model",
            "base_url": "http://localhost:9999/v1",
            "max_iterations": 5,
            "max_depth": 2,
            "timeout": 30,
            "log_dir": "/tmp/test_bench_memory",
        }
        p.update(extra)
        return p

    @patch("model_lab.rlm.benchmark.Harness")
    @patch("model_lab.rlm.benchmark.RLMLogger")
    def test_solves_via_harness_with_memory(
        self, mock_logger_cls: MagicMock, mock_harness_cls: MagicMock
    ) -> None:
        # memory_bank set -> Harness built with a MemoryConfig and its completion
        # drives the solve, invoked with (context, query).
        mock_response = MagicMock()
        mock_response.response = "42"
        mock_response.metadata = {"mode": "rlm"}
        mock_harness_cls.return_value.completion.return_value = mock_response
        benchmark._run_one_task(
            self._params(
                memory_bank="/tmp/bank",
                embed_model="embed-model",
                reflect_model="reflect-model",
            )
        )
        mem = mock_harness_cls.call_args.kwargs["memory"]
        assert isinstance(mem, MemoryConfig)
        assert mem.bank_dir == "/tmp/bank"
        mock_harness_cls.return_value.completion.assert_called_once_with("CTX", "Q")

    @patch("model_lab.rlm.benchmark.Harness")
    @patch("model_lab.rlm.benchmark.RLMLogger")
    def test_memory_off_solves_via_harness_memory_none(
        self, mock_logger_cls: MagicMock, mock_harness_cls: MagicMock
    ) -> None:
        # No memory_bank -> Harness(memory=None), and the Harness completion
        # drives the solve (byte-identical no-memory path).
        mock_response = MagicMock()
        mock_response.response = "42"
        mock_response.metadata = {"mode": "rlm"}
        mock_harness_cls.return_value.completion.return_value = mock_response
        result = benchmark._run_one_task(self._params())
        assert mock_harness_cls.call_args.kwargs["memory"] is None
        mock_harness_cls.return_value.completion.assert_called_once_with("CTX", "Q")
        assert result["correct"] is True


# ---------------------------------------------------------------------------
# run_benchmark -> common dict wiring
# ---------------------------------------------------------------------------


class TestRunBenchmarkWiring:
    @patch("model_lab.rlm.benchmark._run_tasks_parallel")
    def test_common_dict_threads_memory_params(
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
            memory_bank=str(tmp_path / "bank"),
            embed_model="embed-model",
            reflect_model="reflect-model",
            embed_url="http://localhost:8081/v1",
        )
        common = mock_run.call_args[0][1]
        assert common["memory_bank"] == str(tmp_path / "bank")
        assert common["embed_model"] == "embed-model"
        assert common["reflect_model"] == "reflect-model"
        assert common["embed_url"] == "http://localhost:8081/v1"

    @patch("model_lab.rlm.benchmark._run_tasks_parallel")
    def test_memory_off_by_default_in_common(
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
            "test-model", "http://localhost:9999/v1", tasks_dir=tasks_dir
        )
        common = mock_run.call_args[0][1]
        assert common["memory_bank"] is None
