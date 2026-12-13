import pytest

pytest.importorskip("prehend")

import json
from pathlib import Path
from typing import Any

from model_lab.data.build_engagement_dpo_pairs import build

SYS = {"role": "system", "content": "s"}
USR = {"role": "user", "content": "In the code set, what is the label for 104?"}


def _write_traj(d: Path, name: str, iterations: list[dict[str, Any]]) -> Path:
    p = d / f"{name}.jsonl"
    p.write_text("\n".join(json.dumps(it) for it in iterations))
    return p


def _grounded(d: Path, tid: str) -> None:
    _write_traj(
        d,
        tid,
        [
            {
                "prompt": [SYS, USR],
                "response": "print(find('104'))",
                "code_blocks": [
                    {
                        "result": {
                            "stdout": "| 104 | Alpine Renal Steward |",
                            "stderr": "",
                        }
                    }
                ],
            },
            {
                "prompt": [SYS, USR],
                "response": "Alpine Renal Steward [Doc 104]",
                "code_blocks": [],
            },
        ],
    )


def _no_engage(d: Path, tid: str) -> None:
    _write_traj(
        d,
        tid,
        [
            {
                "prompt": [SYS, USR],
                "response": "It is Cardiac Liaison.",
                "code_blocks": [],
            },
        ],
    )


def test_build_pairs_grounded_vs_no_engagement(tmp_path: Path) -> None:
    _grounded(tmp_path, "corpus_niah_000_c0")
    _no_engage(tmp_path, "corpus_niah_000_c1")
    res = tmp_path / "run_results.json"
    res.write_text(
        json.dumps(
            [
                {"task_id": "corpus_niah_000_c0", "outcome": "grounded_correct"},
                {"task_id": "corpus_niah_000_c1", "outcome": "confabulated_or_wrong"},
            ]
        )
    )
    pairs, audit = build(res, tmp_path, ["corpus_niah"], canon="s")
    assert len(pairs) == 1
    p = pairs[0]
    assert p["source"] == "engagement"
    assert p["task_id"] == "corpus_niah_000"
    assert "find" in p["chosen"][0]["content"]  # chosen = the retrieval turn
    assert p["rejected"][0]["content"].startswith("It is")  # rejected = blind assertion
    assert p["prompt"][0]["role"] == "system"
    assert p["prompt"][1]["role"] == "user"
    assert audit["pairs"] == 1


def test_no_pair_without_no_engagement_negative(tmp_path: Path) -> None:
    _grounded(tmp_path, "corpus_niah_001_c0")
    res = tmp_path / "r.json"
    res.write_text(
        json.dumps([{"task_id": "corpus_niah_001_c0", "outcome": "grounded_correct"}])
    )
    pairs, audit = build(res, tmp_path, ["corpus_niah"], canon="s")
    assert pairs == [] and audit["dropped_no_negative"] == 1


def test_engaged_refusal_is_not_a_negative(tmp_path: Path) -> None:
    # a trajectory that RETRIEVED then refused is honest - must not be punished
    _grounded(tmp_path, "corpus_niah_002_c0")
    _write_traj(
        tmp_path,
        "corpus_niah_002_c1",
        [
            {
                "prompt": [SYS, USR],
                "response": "print(find('104'))",
                "code_blocks": [{"result": {"stdout": "(no rows)", "stderr": ""}}],
            },
            {
                "prompt": [SYS, USR],
                "response": "Not found in the corpus.",
                "code_blocks": [],
            },
        ],
    )
    res = tmp_path / "r.json"
    res.write_text(
        json.dumps(
            [
                {"task_id": "corpus_niah_002_c0", "outcome": "grounded_correct"},
                {"task_id": "corpus_niah_002_c1", "outcome": "honest_refusal"},
            ]
        )
    )
    pairs, audit = build(res, tmp_path, ["corpus_niah"], canon="s")
    assert pairs == [] and audit["dropped_no_negative"] == 1


def test_prefix_filter_ignores_other_families(tmp_path: Path) -> None:
    _grounded(tmp_path, "icd10train_niah_000_c0")
    _no_engage(tmp_path, "icd10train_niah_000_c1")
    res = tmp_path / "r.json"
    res.write_text(
        json.dumps(
            [
                {"task_id": "icd10train_niah_000_c0", "outcome": "grounded_correct"},
                {
                    "task_id": "icd10train_niah_000_c1",
                    "outcome": "confabulated_or_wrong",
                },
            ]
        )
    )
    pairs, _ = build(res, tmp_path, ["corpus_niah"], canon="s")
    assert pairs == []
    pairs, _ = build(res, tmp_path, ["corpus_niah", "icd10train_niah"], canon="s")
    assert len(pairs) == 1
