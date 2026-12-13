from typing import Any

import pytest

pytest.importorskip("prehend")

from model_lab.rlm.benchmark import summarize_accuracy


def test_infra_failures_separated_and_in_denominator() -> None:
    # real record shape: correct bool + optional error
    results: list[dict[str, Any]] = [
        {"correct": True},
        {"correct": True},
        {"correct": False, "error": "timeout"},
        {"correct": False, "error": "context overflow"},
        {"correct": False},  # a genuine wrong answer
    ]
    s = summarize_accuracy(results)
    assert s["attempted"] == 5
    assert s["correct"] == 2
    assert s["infra_fail"] == 2  # timeout + ctx-overflow
    assert s["wrong"] == 1  # NOT inflated by infra failures
    assert s["accuracy_pct"] == 40.0  # 2/5, not 2/3-of-scored
    assert s["infra_fail_pct"] == 40.0


def test_worker_crash_counts_as_infra_not_wrong() -> None:
    results: list[dict[str, Any]] = [
        {"correct": True},
        {"correct": False, "error": "worker crash: boom"},
    ]
    s = summarize_accuracy(results)
    assert s["infra_fail"] == 1 and s["wrong"] == 0
    assert s["accuracy_pct"] == 50.0


def test_empty_results_no_divide_by_zero() -> None:
    s = summarize_accuracy([])
    assert s["attempted"] == 0 and s["accuracy_pct"] == 0.0
