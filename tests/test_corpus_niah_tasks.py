"""Invariants for the corpus-NIAH task generator (the failure-mode reproduction)."""

import random
from pathlib import Path
from typing import Any

from pytest import MonkeyPatch

from model_lab.tasks.make_corpus_niah_tasks import (
    _build_codeset,
    _pick_col,
    make_corpus_niah,
    make_corpus_niah_from_pool,
)


def _one(**kw: Any) -> dict[str, Any]:
    return make_corpus_niah(1, seed=7, **kw)[0]


def test_task_shape_and_corpus_present() -> None:
    t = _one()
    assert t["type"] == "corpus_niah"
    assert set(t["corpus"]) == {"manifest", "docs"}
    assert t["needle"]["code"] and t["needle"]["label"] and t["needle"]["part_id"]
    # manifest and docs cover the same ids
    ids = {r["id"] for r in t["corpus"]["manifest"]}
    assert ids == set(t["corpus"]["docs"])


def test_answer_is_withheld_from_the_question() -> None:
    # The discriminator: the LABEL (expected answer) must NOT appear in the query;
    # only the CODE does. So a correct answer cannot be rubber-stamped from the prompt.
    t = _one()
    assert t["needle"]["code"] in t["query"]
    assert t["expected_answer"] == t["needle"]["label"]
    assert t["needle"]["label"].lower() not in t["query"].lower()


def test_synthetic_labels_carry_no_unit_token() -> None:
    # The grading artifact: an unnatural "Unit-XX" suffix was bolted on for uniqueness.
    # The model rationally drops it, grounding the right row but grading wrong. Labels
    # must now be natural (no synthetic discriminator token the model would strip).
    t = _one()
    for body in t["corpus"]["docs"].values():
        assert "Unit-" not in body


def test_synthetic_labels_unique_across_full_codeset() -> None:
    # Uniqueness must hold from the natural vocab alone (no Unit- token), so the needle
    # label is unambiguous and grades against exactly one source row.
    _, pairs = _build_codeset(random.Random(7), n_rows=900)
    labels = [label for _code, label in pairs]
    assert len(set(labels)) == len(labels) == 900


def test_needle_label_present_only_in_its_part() -> None:
    t = _one()
    label, part_id = t["needle"]["label"], t["needle"]["part_id"]
    docs = t["corpus"]["docs"]
    holding = [i for i, body in docs.items() if label in body]
    assert holding == [part_id]  # label is unique to exactly the needle's part


def test_code_absent_from_filler_docs() -> None:
    t = _one()
    code = t["needle"]["code"]
    fillers = [i for i in t["corpus"]["docs"] if not i.startswith("300.")]
    assert all(code not in t["corpus"]["docs"][i] for i in fillers)


def test_summaries_are_non_indicative() -> None:
    # No part summary may mention the needle's code or label, or triage could
    # locate it without find() - defeating the failure-mode reproduction.
    t = _one()
    code, label = t["needle"]["code"], t["needle"]["label"]
    for row in t["corpus"]["manifest"]:
        assert code not in row["summary"]
        assert label not in row["summary"]


def test_needle_in_a_middle_part_when_enough_parts() -> None:
    t = _one(n_parts=8)
    part_ids = [r["id"] for r in t["corpus"]["manifest"] if r["id"].startswith("300.")]
    assert t["needle"]["part_id"] not in (part_ids[0], part_ids[-1])


def test_deterministic_for_seed() -> None:
    a = make_corpus_niah(3, seed=42)
    b = make_corpus_niah(3, seed=42)
    assert [x["needle"] for x in a] == [x["needle"] for x in b]


# --- ICD-10 loader column detection (offline; the live HF set has Code/Description) ---


def test_pick_col_is_case_insensitive() -> None:
    # The Neural-Nook/icd10-codes-data set ships capitalized "Code"/"Description";
    # best-effort detection must match candidates regardless of case.
    assert (
        _pick_col(["Code", "Description", "Unnamed: 2"], ("code", "icd10_code"))
        == "Code"
    )
    assert (
        _pick_col(["Code", "Description"], ("description", "long_description"))
        == "Description"
    )


def test_pick_col_returns_none_when_absent() -> None:
    assert _pick_col(["foo", "bar"], ("code", "icd10_code")) is None


def test_pick_col_prefers_candidate_order() -> None:
    # First matching candidate wins, even if a later candidate also matches.
    assert (
        _pick_col(
            ["code", "long_description", "description"],
            ("description", "long_description"),
        )
        == "description"
    )


# --- real-slice (pool) builder: same invariants from a (code, label) pool, offline ---


def _pool(n: int = 60) -> list[tuple[str, str]]:
    return [(f"A{i:02d}.{i % 10}", f"Real Disorder Number {i}") for i in range(n)]


def test_from_pool_shape_and_withholding() -> None:
    t = make_corpus_niah_from_pool(
        _pool(),
        1,
        seed=3,
        id_prefix="icd",
        title="the ICD-10-CM code set",
        n_rows=40,
        n_parts=8,
    )[0]
    assert t["type"] == "corpus_niah"
    assert t["needle"]["code"] in t["query"]
    assert t["expected_answer"] == t["needle"]["label"]
    assert t["needle"]["label"].lower() not in t["query"].lower()


def test_from_pool_needle_in_its_part_and_summaries_clean() -> None:
    t = make_corpus_niah_from_pool(
        _pool(),
        1,
        seed=3,
        id_prefix="icd",
        title="the ICD-10-CM code set",
        n_rows=40,
        n_parts=8,
    )[0]
    code = t["needle"]["code"]
    holding = [i for i, b in t["corpus"]["docs"].items() if code in b]
    assert holding == [t["needle"]["part_id"]]
    for row in t["corpus"]["manifest"]:
        assert code not in row["summary"] and t["needle"]["label"] not in row["summary"]


def test_eval_needle_codes_reads_needles(tmp_path: Path) -> None:
    import json

    import model_lab.tasks.make_corpus_niah_tasks as mct

    f = tmp_path / "ev.json"
    f.write_text(
        json.dumps([{"needle": {"code": "A10.1"}}, {"needle": {"code": "B20"}}])
    )
    assert mct.eval_needle_codes([f]) == {"A10.1", "B20"}


def test_eval_needle_codes_missing_file_fails_loud(tmp_path: Path) -> None:
    import pytest

    import model_lab.tasks.make_corpus_niah_tasks as mct

    with pytest.raises(FileNotFoundError):
        mct.eval_needle_codes([tmp_path / "nope.json"])


def test_pool_exclusion_removes_eval_needles() -> None:
    import model_lab.tasks.make_corpus_niah_tasks as mct

    pool = [("A10.1", "x"), ("B20", "y"), ("C30", "z")]
    assert mct.exclude_codes(pool, {"A10.1", "B20"}) == [("C30", "z")]


def test_icd10_count_zero_skips_eval_slice(monkeypatch: MonkeyPatch) -> None:
    import model_lab.tasks.make_corpus_niah_tasks as mct

    written: list[str] = []
    monkeypatch.setattr(mct, "_write", lambda d, n, t: written.append(n))
    monkeypatch.setattr(
        mct, "load_icd10_pairs", lambda: [(f"A{i}", "x") for i in range(50)]
    )
    monkeypatch.setattr(mct, "eval_needle_codes", lambda p: set())
    mct.main(icd10_only=True, icd10_count=0, icd10_train=2)
    assert written == ["icd10train_niah"]
