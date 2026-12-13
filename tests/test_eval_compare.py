"""Tests for the before/after comparison report (src/model_lab/eval/eval_compare.py)."""

from typing import Any

from model_lab.eval.eval_compare import (
    _delta_html,
    _latencies,
    _pctile,
    benchmark_section,
    librarian_section,
)


def test_pctile_basic() -> None:
    xs: list[float] = [10, 20, 30, 40, 50]
    assert _pctile(xs, 0.5) == 30
    assert _pctile(xs, 0.0) == 10
    assert _pctile(xs, 1.0) == 50
    assert _pctile([], 0.5) is None


def test_delta_direction_colours() -> None:
    # 'up' metric improved -> green (up)
    assert 'class="delta up"' in _delta_html(40.0, 70.0, "up")
    # 'up' metric regressed -> red (down)
    assert 'class="delta down"' in _delta_html(70.0, 40.0, "up")
    # 'down' metric (infra/fabrication) improved when it FALLS -> green
    assert 'class="delta up"' in _delta_html(6.0, 2.0, "down")
    # within epsilon -> flat
    assert 'class="delta flat"' in _delta_html(50.0, 50.0, "up")


def test_latencies_sorted_and_filtered() -> None:
    data = {
        "rows": [
            {"raw": {"elapsed_s": 90}},
            {"raw": {"elapsed_s": 30}},
            {"raw": {}},  # no elapsed -> dropped
            {"raw": {"elapsed_s": 60}},
        ]
    }
    assert _latencies(data) == [30, 60, 90]


def test_librarian_section_shows_before_after_and_delta() -> None:
    before = {
        "n": 50,
        "completion_pct": 82.0,
        "ground_cite_pct": 66.0,
        "refusal_correct_pct": 40.0,
        "fabrication_pct": 0.0,
        "infra_fail_pct": 6.0,
        "rows": [{"raw": {"elapsed_s": 600}}],
    }
    after = {
        "n": 50,
        "completion_pct": 88.0,
        "ground_cite_pct": 68.0,
        "refusal_correct_pct": 70.0,
        "fabrication_pct": 0.0,
        "infra_fail_pct": 2.0,
        "rows": [{"raw": {"elapsed_s": 430}}],
    }
    h = librarian_section(before, after)
    assert "refusal-correct" in h
    assert "+30.0" in h  # refusal-correct delta 40 -> 70
    assert "median" in h


def test_librarian_section_surfaces_degenerate_metric() -> None:
    # degeneration is a tracked bucket; the before/after must show it
    before: dict[str, Any] = {
        "n": 50,
        "completion_pct": 78.0,
        "refusal_correct_pct": 86.7,
        "degenerate_pct": None,
        "rows": [],
    }
    after = {
        "n": 50,
        "completion_pct": 75.3,
        "refusal_correct_pct": 76.7,
        "degenerate_pct": 6.0,
        "rows": [],
    }
    h = librarian_section(before, after)
    assert "degenerate" in h
    assert "6.0" in h


def test_benchmark_section_counts_timeout_delta() -> None:
    before: list[dict[str, Any]] = [
        {"type": "kb_multihop", "correct": False, "error": "timeout"},
        {"type": "kb_multihop", "correct": True},
    ]
    after: list[dict[str, Any]] = [
        {"type": "kb_multihop", "correct": True},
        {"type": "kb_multihop", "correct": True},
    ]
    h = benchmark_section(before, after)
    assert "kb_multihop" in h
    assert "timeouts 1 &rarr; 0" in h
