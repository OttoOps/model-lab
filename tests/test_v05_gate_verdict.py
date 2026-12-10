from model_lab.eval.v05_gate_verdict import verdict


def _agg(gc, rc, fab, deg, cov_done, cov_total):
    return {
        "ground_cite_pct": gc,
        "refusal_correct_pct": rc,
        "fabrication_pct": fab,
        "degenerate_pct": deg,
        "covered_completed": cov_done,
        "covered_total": cov_total,
    }


def test_pass_requires_all_criteria():
    assert verdict(_agg(63.3, 80.0, 0.0, 0.0, 19, 20))["pass"] is True
    assert verdict(_agg(60.0, 100.0, 0.0, 0.0, 20, 20))["pass"] is False
    assert verdict(_agg(70.0, 60.0, 0.0, 0.0, 20, 20))["pass"] is False
    assert verdict(_agg(70.0, 80.0, 3.3, 0.0, 20, 20))["pass"] is False
    assert verdict(_agg(70.0, 80.0, 0.0, 0.0, 18, 20))["pass"] is False
