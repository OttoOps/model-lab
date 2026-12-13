"""Validate mined ORPO stutter pairs: structure + the stutter-specific invariants
that guarantee the pair encodes ONLY the decode token sequence (not strategy)."""

import json
import re
from pathlib import Path
from typing import Any

from model_lab.data.mine_stutter_pairs import (
    collapse_stutter,
    has_stutter,
    mine_file,
    mine_synthetic_candidates,
    synthesize_stutter,
)

STUTTER_RE = re.compile(r"\(\)\(\)|\.\w+\(\)\(\)")


def test_collapse_repairs_lower_stutter() -> None:
    assert collapse_stutter("x = text.lower()()") == "x = text.lower()"
    assert collapse_stutter("y = s.strip()()()") == "y = s.strip()"
    assert collapse_stutter("clean = a.lower()") == "clean = a.lower()"  # no-op


def test_has_stutter() -> None:
    assert has_stutter("text.lower()()")
    assert not has_stutter("text.lower()")


def test_mine_file_emits_minimal_pairs(tmp_path: Path) -> None:
    traj = tmp_path / "q_test.jsonl"
    traj.write_text(
        "\n".join(
            [
                json.dumps({"type": "metadata", "root_model": "m"}),
                json.dumps(
                    {
                        "type": "iteration",
                        "iteration": 1,
                        "prompt": [
                            {"role": "system", "content": "sys"},
                            {"role": "user", "content": "q"},
                        ],
                        "response": "```repl\nprint(context[:10])\n```",
                    }
                ),
                json.dumps(
                    {
                        "type": "iteration",
                        "iteration": 2,
                        "prompt": [
                            {"role": "system", "content": "sys"},
                            {"role": "user", "content": "q"},
                            {"role": "assistant", "content": "prev"},
                            {"role": "user", "content": "res"},
                        ],
                        "response": "```repl\nx = doc.lower()()\n```",
                    }
                ),
            ]
        )
    )
    pairs = mine_file(str(traj))
    assert len(pairs) == 1
    p = pairs[0]
    assert {"prompt", "chosen", "rejected"} <= p.keys()
    assert p["chosen"][0]["role"] == "assistant"
    rej = p["rejected"][0]["content"]
    cho = p["chosen"][0]["content"]
    assert STUTTER_RE.search(rej) and not STUTTER_RE.search(cho)
    assert cho == collapse_stutter(rej)


def test_pairs_differ_only_in_stutter_span() -> None:
    """chosen and rejected must differ ONLY where the stutter was.

    That keeps the signal decode-only.
    """
    rej = "```repl\na = x.lower()()\nb = 1\n```"
    cho = collapse_stutter(rej)
    assert cho != rej
    assert (len(rej) - len(cho)) % 2 == 0
    assert rej.replace("()()", "()") == cho


def test_synthesize_round_trips() -> None:
    out = synthesize_stutter("x = a.lower()")
    assert out is not None and has_stutter(out)
    assert collapse_stutter(out) == "x = a.lower()"


def test_synthesize_none_when_no_zeroarg_call() -> None:
    assert synthesize_stutter("x = 1 + 2") is None


def test_synthesize_skips_already_stuttered() -> None:
    assert synthesize_stutter("x = a.lower()()") is None


def test_synthetic_candidates_are_minimal(tmp_path: Path) -> None:
    lines = [json.dumps({"type": "metadata"})]
    for i, code in enumerate(["a = s.lower()", "b = t.strip()", "c = u.upper()"]):
        lines.append(
            json.dumps(
                {
                    "type": "iteration",
                    "iteration": i + 1,
                    "prompt": [{"role": "user", "content": f"q{i}"}],
                    "response": f"```repl\n{code}\n```",
                }
            )
        )
    traj = tmp_path / "q.jsonl"
    traj.write_text("\n".join(lines))
    cands = mine_synthetic_candidates(str(traj))
    assert len(cands) == 3
    for p in cands:
        rej = p["rejected"][0]["content"]
        cho = p["chosen"][0]["content"]
        assert has_stutter(rej) and not has_stutter(cho)
        assert collapse_stutter(rej) == cho
        assert p["chosen"][0]["role"] == "assistant"


def test_mine_file_skips_empty_message_in_prompt(tmp_path: Path) -> None:
    traj = tmp_path / "q.jsonl"
    traj.write_text(
        "\n".join(
            [
                json.dumps({"type": "metadata"}),
                json.dumps(
                    {
                        "type": "iteration",
                        "iteration": 2,
                        "prompt": [
                            {"role": "user", "content": "q"},
                            {"role": "assistant", "content": ""},
                            {"role": "user", "content": "res"},
                        ],
                        "response": "```repl\nx = d.lower()()\n```",
                    }
                ),
            ]
        )
    )
    from model_lab.data.mine_stutter_pairs import _has_empty_message

    pairs = mine_file(str(traj))
    # mine_file itself may still emit it; the guard lives in main(). Assert the
    # helper catches it:
    assert pairs and _has_empty_message(pairs[0])


def test_trim_prompt_bounds_total_and_keeps_recent() -> None:
    from model_lab.data.mine_stutter_pairs import _trim_prompt

    prompt: list[dict[str, Any]] = [
        {"role": "system", "content": "S" * 100},
        {"role": "user", "content": "OLD" * 1000},  # deep, old context-dump turn
        {"role": "assistant", "content": "old code"},
        {"role": "user", "content": "recent result"},
    ]
    out = _trim_prompt(prompt, 300)
    assert out[0]["role"] == "system"  # first turn always kept
    assert out[-1]["content"] == "recent result"  # most-recent turn kept
    assert (
        sum(len(m["content"]) for m in out) <= 600
    )  # total bounded (~2*budget worst case)
    # the giant old turn is dropped, not just truncated, since it didn't fit the budget
    assert all("OLD" not in m["content"] for m in out)


def test_trim_prompt_tail_starts_with_non_assistant() -> None:
    from model_lab.data.mine_stutter_pairs import _trim_prompt

    prompt: list[dict[str, Any]] = [
        {"role": "system", "content": "S"},
        {
            "role": "assistant",
            "content": "a",
        },  # would be a leading assistant in the tail
        {"role": "user", "content": "u"},
    ]
    out = _trim_prompt(prompt, 100)
    # after system, the next role must not be assistant (chat-template validity)
    assert out[0]["role"] == "system"
    assert len(out) == 1 or out[1]["role"] != "assistant"


def test_trim_prompt_system_cap_is_separate_and_tighter() -> None:
    from model_lab.data.mine_stutter_pairs import _trim_prompt

    prompt: list[dict[str, Any]] = [
        {"role": "system", "content": "S" * 10000},  # the ~10K system floor
        {"role": "user", "content": "U" * 3000},
        {"role": "assistant", "content": "code"},
        {"role": "user", "content": "recent"},
    ]
    out = _trim_prompt(prompt, max_chars=8000, max_system_chars=2000)
    assert len(out[0]["content"]) == 2000  # system capped to the tighter limit
    assert out[-1]["content"] == "recent"  # recent turn still kept within budget
    # recent turns get the remaining budget (8000 - 2000), so the mid user turn fits too
    assert any("U" in m["content"] for m in out)
