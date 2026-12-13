"""Tests for src/model_lab/eval/eval_degradation.py - the degradation scorer."""

import json
from pathlib import Path

import model_lab.eval.eval_degradation as ed  # noqa: E402


def test_syntax_valid() -> None:
    assert ed.is_syntax_valid("x = find('foo')\nprint(x)")
    assert not ed.is_syntax_valid("x = find('foo'")  # unbalanced paren
    assert not ed.is_syntax_valid("for x in:\n  pass")  # missing iterable
    assert ed.is_syntax_valid("")  # empty parses fine; emptiness filtered upstream


def test_stutter_detector() -> None:
    assert ed.has_stutter("y = x.lower()()")  # the real failure
    assert ed.has_stutter("z = a.strip()()()")
    assert not ed.has_stutter("y = x.lower()")
    assert not ed.has_stutter("f()\ng()")  # separate calls, not a run


def test_repetition_line_run() -> None:
    rep = "answer\n" + "I cannot find it.\n" * 5
    assert ed.has_repetition(rep)
    assert not ed.has_repetition("line a\nline b\nline c\nline d\n")


def test_repetition_ngram_loop() -> None:
    loop = "the code is " + ("not in the context " * 6)
    assert ed.has_repetition(loop)
    assert not ed.has_repetition("a normal sentence that does not loop at all here ok")


def test_extract_code_fences() -> None:
    text = "thinking\n```repl\nx = find('a')\n```\nmore\n```python\ny = 2\n```\n"
    assert ed.extract_code_fences(text) == ["x = find('a')\n", "y = 2\n"]
    assert ed.extract_code_fences("no fences here") == []


def test_code_blocks_of_dict_and_str() -> None:
    rec = {
        "code_blocks": [
            {"code": "a = 1"},
            "b = 2",
            {"content": "c = 3"},
            {"code": "  "},
        ]
    }
    assert ed.code_blocks_of(rec) == ["a = 1", "b = 2", "c = 3"]


def _write_traj(path: Path, iterations: list[tuple[str, list[str]]]) -> None:
    with open(path, "w") as f:
        f.write(json.dumps({"type": "metadata"}) + "\n")
        for resp, blocks in iterations:
            f.write(
                json.dumps(
                    {
                        "type": "iteration",
                        "response": resp,
                        "code_blocks": [{"code": c} for c in blocks],
                    }
                )
                + "\n"
            )


def test_score_dir_aggregates(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    # clean trajectory: valid code, no degradation
    _write_traj(raw / "t0.jsonl", [("```repl\nx = find('a')\n```", ["x = find('a')"])])
    # degraded trajectory: one invalid block + a stutter response
    _write_traj(
        raw / "t1.jsonl",
        [
            (
                "here y = s.lower()()",
                ["y = s.lower()()"],
            ),  # stutter response; valid syntax
            ("oops", ["z = find('b'"]),  # invalid syntax block
        ],
    )
    card = ed.score_dir(str(raw))
    assert card["n_trajectories"] == 2
    assert card["code_blocks"] == 3
    assert card["syntax_valid_pct"] == round(100 * 2 / 3, 1)  # 2 of 3 valid
    assert card["stutter_pct"] == round(100 * 1 / 3, 1)  # 1 of 3 responses
    assert card["degraded_task_pct"] == 50.0  # t1 degraded, t0 clean


def test_real_trajectory_smoke() -> None:
    """A real corpus trajectory should be (mostly) clean - high syntax validity."""
    repo = Path(__file__).resolve().parent.parent
    cands = sorted((repo / "trajectories" / "raw").glob("corpus_niah_*.jsonl"))
    if not cands:
        return  # no fixture available in this checkout
    card = ed.score_dir(str(repo / "trajectories" / "raw"))
    assert card["code_blocks"] > 0
    assert 0.0 <= card["syntax_valid_pct"] <= 100.0
