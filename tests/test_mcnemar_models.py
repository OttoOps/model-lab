import json
from pathlib import Path
from typing import Any

from model_lab.eval.mcnemar_models import mcnemar


def _write(p: Path, rows: list[dict[str, Any]]) -> Path:
    p.write_text(json.dumps(rows))
    return p


def test_mcnemar_counts_and_exact_p(tmp_path: Path) -> None:
    # candidate (b) flips 3 tasks to grounded_correct, reference (a) flips none
    a = _write(
        tmp_path / "a.json",
        [{"task_id": f"t{i}", "outcome": "confabulated_or_wrong"} for i in range(3)]
        + [{"task_id": "t3", "outcome": "grounded_correct"}],
    )
    b = _write(
        tmp_path / "b.json",
        [{"task_id": f"t{i}", "outcome": "grounded_correct"} for i in range(3)]
        + [{"task_id": "t3", "outcome": "grounded_correct"}],
    )
    r = mcnemar(str(a), str(b))
    assert r["a_only"] == 0 and r["b_only"] == 3 and r["n_paired"] == 4
    assert r["p_two_sided"] == 0.25  # 2 * C(3,0)/2^3


def test_infra_errors_excluded_but_model_code_errors_scored(tmp_path: Path) -> None:
    a = _write(
        tmp_path / "a.json",
        [
            {"task_id": "t0", "outcome": "grounded_correct"},
            {
                "task_id": "t1",
                "outcome": None,
                "error": "Timeout exceeded after iteration 3",
            },
            {
                "task_id": "t2",
                "outcome": None,
                "error": "Error threshold exceeded: 3 consecutive errors",
            },
        ],
    )
    b = _write(
        tmp_path / "b.json",
        [
            {"task_id": "t0", "outcome": "grounded_correct"},
            {"task_id": "t1", "outcome": "grounded_correct"},
            {"task_id": "t2", "outcome": "grounded_correct"},
        ],
    )
    r = mcnemar(str(a), str(b))
    # t1 is infra in a -> excluded from pairing; t2 (model code error) stays,
    # counts as not-gc
    assert r["n_paired"] == 2 and r["b_only"] == 1
