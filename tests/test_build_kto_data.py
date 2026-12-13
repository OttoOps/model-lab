import pytest

pytest.importorskip("prehend")

import json
from pathlib import Path
from typing import Any

import model_lab.data.build_kto_data as bk

# Raw-trajectory jsonl shape mirrors tests/test_confab_span_pairs.py (verified
# there against a real corpus_niah raw file and
# convert_to_dpo.load_trajectory/trajectory_to_turns).


def _write_traj(raw_dir: Path, tid: str) -> None:
    traj = raw_dir / f"{tid}_2026-07-03_00-00-00_deadbeef.jsonl"
    lines: list[dict[str, Any]] = [
        {
            "type": "metadata",
            "timestamp": "2026-07-03T00:00:00",
            "root_model": "gnosis-medpolicy",
        },
        {
            "type": "iteration",
            "iteration": 1,
            "timestamp": "2026-07-03T00:00:01",
            "prompt": [
                {"role": "system", "content": "SYSTEM PROMPT TEXT"},
                {
                    "role": "user",
                    "content": f"Which document covers Policy {tid}? Context: <ctx>",
                },
            ],
            "response": "```repl\nprint(find('Policy X'))\n```",
            "code_blocks": [
                {
                    "code": "print(find('Policy X'))",
                    "result": {"stdout": "doc id: 142.7 title: Policy X", "stderr": ""},
                },
            ],
        },
    ]
    with open(traj, "w") as f:
        for line in lines:
            f.write(json.dumps(line) + "\n")


def _results(path: Path, rows: list[tuple[str, str]]) -> None:
    path.write_text(
        json.dumps([{"task_id": tid, "outcome": outcome} for tid, outcome in rows])
    )


def test_build_consumes_both_prefixes_with_labels(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    _write_traj(raw, "corpus_niah_000_c0")
    _write_traj(raw, "icd10train_niah_000_c0")
    res = tmp_path / "run_results.json"
    _results(
        res,
        [
            ("corpus_niah_000_c0", "grounded_correct"),
            ("icd10train_niah_000_c0", "confabulated_or_wrong"),
        ],
    )
    examples, audit = bk.build(
        res, raw, 20000, None, 0, prefixes=("corpus_niah", "icd10train_niah")
    )
    assert audit["grounded"] == 1 and audit["confab"] == 1
    labels = sorted(e["label"] for e in examples)
    assert labels == [False, True]


def test_build_default_prefixes_stays_corpus_only(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    _write_traj(raw, "corpus_niah_000_c0")
    _write_traj(raw, "icd10train_niah_000_c0")
    res = tmp_path / "run_results.json"
    _results(
        res,
        [
            ("corpus_niah_000_c0", "grounded_correct"),
            ("icd10train_niah_000_c0", "confabulated_or_wrong"),
        ],
    )
    examples, audit = bk.build(res, raw, 20000, None, 0)
    assert audit["grounded"] == 1 and audit["confab"] == 0
    assert len(examples) == 1


def test_weight_guidance_paper_window() -> None:
    # Ethayarajh 2402.01306 Eq 9: lambda_D * n_D / (lambda_U * n_U) in [1, 3/2].
    g = bk.weight_guidance(211, 1900)
    assert g["desirable_weight_window"] == [9.0, 13.51]
    assert g["recommend_desirable_weight"] == 11.26


def test_weight_guidance_no_undesirable() -> None:
    assert bk.weight_guidance(5, 0) == {}
