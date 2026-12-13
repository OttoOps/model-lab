"""Gate logic for the scaffold-optimization loop.

Covers src/model_lab/scaffold_loop/acceptance.py.
"""

from typing import Any

from model_lab.scaffold_loop.acceptance import (
    decide,
    eval_invalid,
    holdout_verdict,
    knowledge_cap_violation,
    path_violations,
)


def _rows(n_covered: int, n_uncovered: int) -> list[dict[str, Any]]:
    rows = [{"completed": True, "refusal_correct": None} for _ in range(n_covered)]
    rows += [{"completed": False, "refusal_correct": True} for _ in range(n_uncovered)]
    return rows


def _agg(
    gc: float | None,
    comp: float | None,
    ref: float | None,
    rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "ground_cite_pct": gc,
        "completion_pct": comp,
        "refusal_correct_pct": ref,
        "rows": rows if rows is not None else _rows(10, 5),
    }


def test_accepts_strict_primary_improvement_with_floors_held() -> None:
    d = decide(_agg(50.0, 60.0, 80.0), _agg(56.0, 60.0, 80.0))
    assert d.accepted and d.reasons == ()


def test_rejects_equal_primary() -> None:
    d = decide(_agg(50.0, 60.0, 80.0), _agg(50.0, 70.0, 90.0))
    assert not d.accepted
    assert any("strictly improve" in r for r in d.reasons)


def test_rejects_primary_regression() -> None:
    assert not decide(_agg(50.0, 60.0, 80.0), _agg(40.0, 60.0, 80.0)).accepted


def test_completion_floor_one_ask_tolerated_two_rejected() -> None:
    # 15 completion rows -> one ask = 6.67pp of slack.
    base = _agg(50.0, 60.0, 80.0)
    assert decide(base, _agg(56.0, 60.0 - 6.6, 80.0)).accepted
    d = decide(base, _agg(56.0, 60.0 - 13.4, 80.0))
    assert not d.accepted and any(
        "completion_pct fell past floor" in r for r in d.reasons
    )


def test_refusal_floor_uses_uncovered_denominator() -> None:
    # 5 uncovered rows -> one ask = 20pp of slack there, NOT 6.67pp.
    base = _agg(50.0, 60.0, 80.0)
    assert decide(base, _agg(56.0, 60.0, 61.0)).accepted
    d = decide(base, _agg(56.0, 60.0, 39.0))
    assert not d.accepted and any("refusal_correct_pct" in r for r in d.reasons)


def test_missing_refusal_metric_skips_that_floor() -> None:
    # All-covered subset: refusal_correct_pct is None on both sides.
    rows = _rows(15, 0)
    d = decide(_agg(50.0, 60.0, None, rows), _agg(56.0, 60.0, None, rows))
    assert d.accepted


def test_none_primary_rejects() -> None:
    assert not decide(_agg(None, 60.0, 80.0), _agg(56.0, 60.0, 80.0)).accepted


def test_eval_invalid_thresholds() -> None:
    assert eval_invalid({"infra_fail_pct": 33.3}) is not None
    assert eval_invalid({"infra_fail_pct": 6.7}) is None
    assert eval_invalid({}) is None


def test_path_violations() -> None:
    paths = ["librarian/ask.py", "librarian/citations.py", "scripts/run_eval.py"]
    assert path_violations(paths) == ["scripts/run_eval.py"]
    assert path_violations(["librarian/ask.py"]) == []


def test_knowledge_cap_boundary() -> None:
    assert knowledge_cap_violation(None) is None  # file absent at HEAD
    assert knowledge_cap_violation(4095) is None
    assert knowledge_cap_violation(4096) is None  # at cap = ok
    v = knowledge_cap_violation(4097)
    assert v is not None and "4097" in v and "4096" in v


def test_holdout_pass_on_equal_primary() -> None:
    v, reasons = holdout_verdict(_agg(60.0, 60.0, 80.0), _agg(60.0, 60.0, 80.0))
    assert v == "PASS" and not reasons


def test_holdout_flag_on_primary_regression() -> None:
    v, reasons = holdout_verdict(_agg(60.0, 60.0, 80.0), _agg(53.3, 60.0, 80.0))
    assert v == "FLAG" and any("ground_cite" in r for r in reasons)


def test_holdout_floor_one_ask_tolerated_two_flagged() -> None:
    # completion denominator = 15 rows -> one ask = 6.67pp
    base = _agg(60.0, 60.0, 80.0)
    assert holdout_verdict(base, _agg(60.0, 53.4, 80.0))[0] == "PASS"
    assert holdout_verdict(base, _agg(60.0, 46.0, 80.0))[0] == "FLAG"
