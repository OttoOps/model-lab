from typing import Any

from model_lab.eval.v05_gate_verdict import verdict


def _agg(
    gc: float,
    rc: float,
    fab: float,
    deg: float,
    cov_done: int,
    cov_total: int,
) -> dict[str, Any]:
    return {
        "ground_cite_pct": gc,
        "refusal_correct_pct": rc,
        "fabrication_pct": fab,
        "degenerate_pct": deg,
        "covered_completed": cov_done,
        "covered_total": cov_total,
    }


def test_pass_requires_all_criteria() -> None:
    assert verdict(_agg(63.3, 80.0, 0.0, 0.0, 19, 20))["pass"] is True
    assert verdict(_agg(60.0, 100.0, 0.0, 0.0, 20, 20))["pass"] is False
    assert verdict(_agg(70.0, 60.0, 0.0, 0.0, 20, 20))["pass"] is False
    assert verdict(_agg(70.0, 80.0, 3.3, 0.0, 20, 20))["pass"] is False
    assert verdict(_agg(70.0, 80.0, 0.0, 0.0, 18, 20))["pass"] is False
