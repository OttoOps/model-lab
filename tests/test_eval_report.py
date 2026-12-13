"""Tests for the single-file HTML eval report (src/model_lab/eval/eval_report.py)."""

from model_lab.eval.eval_report import librarian_section


def test_degenerate_metric_and_taxonomy_rendered() -> None:
    # a degeneration row must show as its own DEGEN outcome and be
    # counted in the failure taxonomy, not silently dropped.
    data = {
        "n": 3,
        "completion_pct": 33.3,
        "ground_cite_pct": 33.3,
        "refusal_correct_pct": 0.0,
        "fabrication_pct": 0.0,
        "infra_fail_pct": 0.0,
        "degenerate_pct": 33.3,
        "rows": [
            {
                "completed": True,
                "ground_cited": True,
                "refusal_correct": None,
                "raw": {"citations": ["140"], "elapsed_s": 12},
            },
            {
                "degenerate": True,
                "completed": False,
                "refused": False,
                "refusal_correct": False,
                "raw": {"answer": "[reasoning-only response]", "elapsed_s": 300},
            },
            {
                "completed": False,
                "refused": True,
                "refusal_correct": True,
                "raw": {"elapsed_s": 8},
            },
        ],
    }
    h = librarian_section(data)
    assert "degenerate" in h  # headline bar
    assert "DEGEN" in h  # per-row outcome label
