"""A hung task must NOT hang the benchmark.

A CPU-bound / GIL-holding task, like a catastrophic-backtracking regex in model
REPL code, has its per-task subprocess hard-killed (SIGKILL) past its wall-clock
deadline and yields a timeout record, while sibling tasks still complete.
Regression for the multihop_kb_062 1.5h worker hang."""

import pytest

pytest.importorskip("prehend")

import time
from typing import Any

from model_lab.rlm import benchmark


def _worker(params: dict[str, Any]) -> dict[str, Any]:
    """Module-level so a forked child can run it.

    Hangs forever on the 'hang' task (busy CPU loop, the analog of a GIL-holding
    regex - SIGKILL is the only escape), echoes otherwise."""
    tid = params["task"]["id"]
    if tid == "hang":
        while True:
            pass
    return {"task_id": tid, "type": "test", "correct": True, "seconds": 0.0}


def test_hung_task_is_killed_others_complete() -> None:
    pending = [(0, {"id": "fast_a"}), (1, {"id": "hang"}), (2, {"id": "fast_b"})]
    start = time.time()
    results = list(
        benchmark._run_tasks_parallel(
            pending, common={}, concurrency=3, hard_timeout=2, worker=_worker, poll=0.1
        )
    )
    elapsed = time.time() - start

    # The hung worker (would loop forever) must have been killed, so the whole
    # run returns quickly.
    assert elapsed < 20, f"manager did not kill the hung worker (took {elapsed:.0f}s)"

    by_id = {r["task_id"]: r for r in results}
    assert set(by_id) == {"fast_a", "hang", "fast_b"}
    assert by_id["fast_a"]["correct"] is True
    assert by_id["fast_b"]["correct"] is True
    assert by_id["hang"]["error"] == "timeout"
    assert by_id["hang"]["correct"] is False


def test_concurrency_one_is_serial_but_killable() -> None:
    """concurrency=1 routes through the same killable path.

    The old sequential SIGALRM guard could not interrupt a GIL-holding C call;
    a hang must still be killed."""
    pending = [(0, {"id": "hang"}), (1, {"id": "fast_a"})]
    start = time.time()
    results = list(
        benchmark._run_tasks_parallel(
            pending, common={}, concurrency=1, hard_timeout=2, worker=_worker, poll=0.1
        )
    )
    assert time.time() - start < 20
    by_id = {r["task_id"]: r for r in results}
    assert by_id["hang"]["error"] == "timeout"
    assert by_id["fast_a"]["correct"] is True
