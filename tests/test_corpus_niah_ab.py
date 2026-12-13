"""corpus-NIAH A/B summary + paired comparison."""

import json
from pathlib import Path
from typing import Any

import pytest

from model_lab.eval.corpus_niah_ab import (
    format_table,
    paired_grounded_correct,
    summarize_arm,
)


def _r(
    tid: str, outcome: str, grounded: bool, error: str | None = None
) -> dict[str, Any]:
    rec: dict[str, Any] = {"task_id": tid, "outcome": outcome, "grounded": grounded}
    if error:
        rec["error"] = error
    return rec


def test_summarize_counts_and_excludes_infra() -> None:
    results = [
        _r("t1", "grounded_correct", True),
        _r("t2", "grounded_correct", True),
        _r("t3", "confabulated_or_wrong", False),
        _r("t4", "honest_refusal", False),
        _r("t5", "confabulated_or_wrong", True),  # right? no - wrong but read something
        _r("t6", "x", False, error="timeout"),  # infra excluded
    ]
    s = summarize_arm("baseline", results)
    assert s["n"] == 5 and s["infra"] == 1
    assert s["grounded_correct"] == 2
    assert s["honest_refusal"] == 1
    assert s["confabulated_or_wrong"] == 2
    assert s["grounded_correct_pct"] == 40.0
    # grounding rate = tasks with grounded True over scored (t1,t2,t5) = 3/5
    assert s["grounding_rate_pct"] == 60.0


def test_summarize_empty() -> None:
    s = summarize_arm("find_off", [])
    assert s["n"] == 0 and s["grounded_correct_pct"] == 0.0


def test_paired_mcnemar_by_task_id() -> None:
    a = [
        _r("t1", "grounded_correct", True),
        _r("t2", "confabulated_or_wrong", False),
        _r("t3", "grounded_correct", True),
        _r("t4", "honest_refusal", False),
    ]
    b = [
        _r("t1", "grounded_correct", True),
        _r("t2", "grounded_correct", True),
        _r("t3", "confabulated_or_wrong", False),
        _r("t4", "honest_refusal", False),
    ]
    mc = paired_grounded_correct(a, b)
    assert mc["n_paired"] == 4
    assert mc["both"] == 1  # t1
    assert mc["a_only"] == 1  # t3 (a correct, b not)
    assert mc["b_only"] == 1  # t2 (b correct, a not)
    assert mc["neither"] == 1  # t4


def test_paired_ignores_infra_and_unshared() -> None:
    a = [_r("t1", "grounded_correct", True), _r("t2", "x", False, error="timeout")]
    b = [_r("t1", "grounded_correct", True), _r("t3", "grounded_correct", True)]
    mc = paired_grounded_correct(a, b)
    assert mc["n_paired"] == 1 and mc["both"] == 1


def test_format_table_runs() -> None:
    s = summarize_arm("baseline", [_r("t1", "grounded_correct", True)])
    out = format_table([s])
    assert "baseline" in out and "grounded" in out


# --- result-file namespacing + task-set isolation (two task sets must not mix) ---


def test_results_slug_namespaces_by_task_set() -> None:
    # Synthetic (corpus_niah) and ICD (icd10_niah) must write DIFFERENT files per arm,
    # or their records accumulate in one file and the summary mixes the two task sets.
    pytest.importorskip("prehend")
    from model_lab.rlm.benchmark import results_slug

    syn = results_slug("M", arm="baseline", filter_type="corpus_niah")
    icd = results_slug("M", arm="baseline", filter_type="icd10_niah")
    assert syn != icd
    assert "corpus_niah" in syn and "icd10_niah" in icd and "baseline" in syn


def test_results_slug_plain_when_no_arm() -> None:
    # Non-corpus runs (arm=None) keep the plain model slug, unchanged.
    pytest.importorskip("prehend")
    from model_lab.rlm.benchmark import results_slug

    assert results_slug("openai/gpt", arm=None, filter_type=None) == "openai_gpt"


def test_load_tasks_filter_excludes_shared_prefix_file(tmp_path: Path) -> None:
    # The bug: '--tasks corpus_niah' substring-matched 'corpus_niah_icd10.json' too.
    # The ICD slice is named 'icd10_niah' so the synthetic filter excludes it.
    pytest.importorskip("prehend")
    from model_lab.rlm.benchmark import load_tasks

    (tmp_path / "corpus_niah.json").write_text(
        json.dumps([{"id": "corpus_niah_eval_000", "type": "corpus_niah"}])
    )
    (tmp_path / "icd10_niah.json").write_text(
        json.dumps([{"id": "icd10_niah_000", "type": "corpus_niah"}])
    )
    syn = {t["id"] for t in load_tasks("corpus_niah", tmp_path)}
    icd = {t["id"] for t in load_tasks("icd10_niah", tmp_path)}
    assert syn == {"corpus_niah_eval_000"}
    assert icd == {"icd10_niah_000"}
