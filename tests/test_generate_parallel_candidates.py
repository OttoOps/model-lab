"""TDD tests for --parallel-candidates in generate.py.

Candidates of one corpus_niah task run in a fork-context ProcessPoolExecutor;
tests monkeypatch generate.run_corpus_task BEFORE run_all creates the pool, so
forked workers inherit the patched attribute (no pickling of the stub occurs -
only the module-level worker wrapper and its args cross the pipe).
"""

import pytest

pytest.importorskip("prehend")

import inspect
import json
import multiprocessing
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, cast

from model_lab.rlm import generate

REPO_ROOT = Path(__file__).resolve().parent.parent
FORK = multiprocessing.get_context("fork")


@pytest.fixture
def iso(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolate run_all's filesystem side effects (SCRATCH_DIR is rmtree'd)."""
    monkeypatch.setattr(generate, "TRAJECTORIES_DIR", tmp_path / "trajectories")
    monkeypatch.setattr(generate, "TASKS_DIR", tmp_path / "tasks")
    monkeypatch.setattr(generate, "SCRATCH_DIR", tmp_path / "trajectories" / "scratch")
    (tmp_path / "tasks").mkdir()
    return tmp_path


def write_tasks(tmp_path: Path, n_tasks: int = 1) -> None:
    tasks = [
        {
            "id": f"corpus_niah_t{i}",
            "type": "corpus_niah",
            "query": "q",
            "expected_answer": "a",
            "corpus": {"docs": {}, "manifest": []},
            "needle": {"part_id": "d1"},
        }
        for i in range(n_tasks)
    ]
    (tmp_path / "tasks" / "corpus_niah_test.json").write_text(json.dumps(tasks))


def stub_result(candidate_name: str) -> dict[str, Any]:
    return {
        "task_id": candidate_name,
        "base_task_id": candidate_name.rsplit("_c", 1)[0],
        "query": "q",
        "expected_answer": "a",
        "rlm_response": "a",
        "correct": True,
        "outcome": "grounded_correct",
        "grounded": True,
        "refused": False,
        "arm": "baseline",
        "trace": ["d1"],
    }


def read_results(tmp_path: Path) -> list[dict[str, Any]]:
    with open(tmp_path / "trajectories" / "results" / "run_results.json") as f:
        return cast(list[dict[str, Any]], json.load(f))


def test_cli_flag_exists() -> None:
    out = subprocess.run(
        [sys.executable, "-m", "model_lab.rlm.generate", "--help"],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=120,
    )
    assert "--parallel-candidates" in out.stdout


def test_run_all_parallel_candidates_defaults_to_1() -> None:
    param = inspect.signature(generate.run_all).parameters["parallel_candidates"]
    assert param.default == 1


def test_serial_path_runs_in_parent_process(
    iso: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """parallel_candidates=1 keeps the existing in-process loop (no pool)."""
    calls: list[str] = []

    def stub(
        task: dict[str, Any], candidate_name: str, *, timeout: int
    ) -> dict[str, Any]:
        calls.append(candidate_name)  # only visible if called in THIS process
        return stub_result(candidate_name)

    monkeypatch.setattr(generate, "run_corpus_task", stub)
    write_tasks(iso)
    generate.run_all(
        verbose=False, filter_type="corpus_niah", candidates=2, parallel_candidates=1
    )

    assert calls == ["corpus_niah_t0_c0", "corpus_niah_t0_c1"]
    results = read_results(iso)
    assert [r["candidate"] for r in results] == [0, 1]


def test_parallel_candidates_run_concurrently(
    iso: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both candidates must be in flight at once to pass the barrier."""
    barrier = FORK.Barrier(2, timeout=30)

    def stub(
        task: dict[str, Any], candidate_name: str, *, timeout: int
    ) -> dict[str, Any]:
        barrier.wait()  # BrokenBarrierError -> error entry if run serially
        return stub_result(candidate_name)

    monkeypatch.setattr(generate, "run_corpus_task", stub)
    write_tasks(iso)
    generate.run_all(
        verbose=False, filter_type="corpus_niah", candidates=2, parallel_candidates=2
    )

    results = read_results(iso)
    assert len(results) == 2
    assert all(r.get("outcome") == "grounded_correct" for r in results), results


def test_results_deterministic_order_despite_finish_order(
    iso: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """c0 finishes last; run_results.json is still ordered c0, c1."""

    def stub(
        task: dict[str, Any], candidate_name: str, *, timeout: int
    ) -> dict[str, Any]:
        if candidate_name.endswith("_c0"):
            time.sleep(0.6)
        return stub_result(candidate_name)

    monkeypatch.setattr(generate, "run_corpus_task", stub)
    write_tasks(iso)
    generate.run_all(
        verbose=False, filter_type="corpus_niah", candidates=2, parallel_candidates=2
    )

    results = read_results(iso)
    assert [r["candidate"] for r in results] == [0, 1]
    assert [r["task_id"] for r in results] == ["corpus_niah_t0_c0", "corpus_niah_t0_c1"]


def test_error_in_one_candidate_does_not_lose_sibling(
    iso: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def stub(
        task: dict[str, Any], candidate_name: str, *, timeout: int
    ) -> dict[str, Any]:
        if candidate_name.endswith("_c1"):
            raise ValueError("boom")
        return stub_result(candidate_name)

    monkeypatch.setattr(generate, "run_corpus_task", stub)
    write_tasks(iso)
    generate.run_all(
        verbose=False, filter_type="corpus_niah", candidates=2, parallel_candidates=2
    )

    results = read_results(iso)
    assert [r["candidate"] for r in results] == [0, 1]
    assert results[0]["outcome"] == "grounded_correct"
    assert "boom" in results[1]["error"]
    assert results[1]["correct"] is False
    assert results[1]["task_id"] == "corpus_niah_t0"  # serial error-entry shape


def test_candidate_worker_enforces_wall_clock_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Worker wrapper installs its own SIGALRM (timeout+60); called in-process
    with timeout=-59 so the alarm fires after 1s over a sleeping stub."""

    def stub(
        task: dict[str, Any], candidate_name: str, *, timeout: int
    ) -> dict[str, Any]:
        time.sleep(5)
        return stub_result(candidate_name)

    monkeypatch.setattr(generate, "run_corpus_task", stub)
    t0 = time.monotonic()
    entry = generate._candidate_worker(
        {"id": "corpus_niah_t0"}, "corpus_niah_t0", "corpus_niah_t0_c0", -59
    )
    elapsed = time.monotonic() - t0

    assert elapsed < 4, "alarm did not interrupt the candidate"
    assert entry["task_id"] == "corpus_niah_t0"
    assert entry["correct"] is False
    assert "error" in entry
    assert signal.alarm(0) == 0  # wrapper cleared its alarm


def test_terminate_pool_children_kills_live_workers() -> None:
    proc = FORK.Process(target=time.sleep, args=(30,))
    proc.start()
    try:
        generate._terminate_pool_children()
        proc.join(timeout=10)
        assert proc.exitcode is not None, "child still alive after terminate"
        assert proc.exitcode != 0  # terminated, not clean exit
    finally:
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=5)
