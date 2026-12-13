import pytest

pytest.importorskip("prehend")

import json
from pathlib import Path

from model_lab.data.build_confab_span_dpo_pairs import (
    absent_docid,
    build,
    grounded_id_in,
    swap_final_id,
)
from model_lab.data.build_corrected_kto import EVAL_GLOB, ROOT
from model_lab.data.confab_spans import DOCID_RE, find_char_spans, is_repl_output


def test_docid_re_matches_expected_forms() -> None:
    assert DOCID_RE.findall("codes 300.5, 104 and 002 here") == ["300.5", "104", "002"]


def test_find_char_spans_all_occurrences() -> None:
    assert find_char_spans("a 300.5 b 300.5", "300.5") == [(2, 7), (10, 15)]


def test_grounded_id_extractive_hit() -> None:
    turns = [{"role": "assistant", "content": "FINAL: the part is 300.5"}]
    out = "manifest row: part_id=300.5 qty=2"
    assert grounded_id_in(turns, out) == "300.5"


def test_grounded_id_non_extractive_returns_none() -> None:
    # asserted id 300.5 never appears in the REPL output -> not grounded -> drop
    turns = [{"role": "assistant", "content": "FINAL: the part is 300.5"}]
    out = "manifest row: part_id=104 qty=2"
    assert grounded_id_in(turns, out) is None


def test_is_repl_output() -> None:
    # Real marker, verified by running convert_to_dpo.trajectory_to_turns on a raw
    # trajectory (corpus_niah_000_c0_..._79ff3137.jsonl): trajectory_to_turns
    # relabels REPL-output turns to "[REPL Output]:\n<output>"
    # (convert_to_dpo.py:102) -- this module's consumer
    # (build_confab_span_dpo_pairs.py) operates on THAT output, not raw trajectory
    # messages, so it must match "[REPL Output]:", not
    # probe_output_conditioning.py's "Code executed:".
    assert is_repl_output(
        {
            "role": "user",
            "content": "[REPL Output]:\ndict_keys(['300.1', '300.2', '300.3'])",
        }
    )
    # A normal task-prompt user turn (no REPL prefix) must NOT be treated as output.
    assert not is_repl_output({"role": "user", "content": "Which items does Dave own?"})
    # Assistant turns are never REPL output, even if their content happens to
    # start similarly.
    assert not is_repl_output({"role": "assistant", "content": "[REPL Output]:\nfoo"})


def test_absent_docid_is_valid_distinct_and_absent() -> None:
    real, forbidden = "300.5", "rows: 300.5 104 002 555"
    fake = absent_docid(real, forbidden)
    assert DOCID_RE.fullmatch(fake)
    assert fake != real
    assert fake not in forbidden


def test_absent_docid_is_deterministic() -> None:
    assert absent_docid("300.5", "300.5") == absent_docid("300.5", "300.5")


def test_swap_final_id_only_touches_last_turn() -> None:
    turns = [
        {"role": "assistant", "content": "let me check 300.5"},
        {"role": "assistant", "content": "FINAL: part 300.5 confirmed"},
    ]
    out = swap_final_id(turns, "300.5", "417.9")
    assert out[0]["content"] == "let me check 300.5"  # earlier turn untouched
    assert out[1]["content"] == "FINAL: part 417.9 confirmed"  # only final turn swapped


def test_swap_final_id_does_not_corrupt_embedded_digit_run() -> None:
    # real_id="104" must NOT match the "104" embedded inside "51046" (substring
    # replace bug).
    turns = [{"role": "assistant", "content": "value 51046 and part 104"}]
    out = swap_final_id(turns, "104", "417")
    assert out[0]["content"] == "value 51046 and part 417"


def test_swap_final_id_does_not_corrupt_longer_id_containing_real_id() -> None:
    # real_id="104" must NOT match the "104" inside the distinct id "104.5".
    turns = [{"role": "assistant", "content": "see 104.5 vs part 104"}]
    out = swap_final_id(turns, "104", "417")
    assert out[0]["content"] == "see 104.5 vs part 417"


def test_absent_docid_preserves_two_digit_whole_length() -> None:
    for real in ("42", "42.5"):
        fake = absent_docid(real, real)
        assert DOCID_RE.fullmatch(fake)
        assert fake != real
        whole = fake.split(".")[0]
        assert len(whole) == 2


# NOTE: mirrors the real on-disk raw-trajectory jsonl shape (verified against
# trajectories/raw/corpus_niah_000_c0_2026-06-29_14-23-06_79ff3137.jsonl and
# convert_to_dpo.load_trajectory / trajectory_to_turns):
#   line 0: {"type": "metadata", ...}
#            (ignored by trajectory_to_turns: no "prompt"/"response" keys)
#   line N: {"type": "iteration",
#            "prompt": [{"role": "system", ...}, {"role": "user", ...}],
#            "response": "<assistant text>",
#            "code_blocks": [{"code": ..., "result": {"stdout": ..., "stderr": ...}}]}
# trajectory_to_turns() emits: system, user(first_user context), assistant, then one
# "[REPL Output]:\n<stdout>" user turn per non-empty code_block stdout, per iteration.


def _write_fixture(raw_dir: Path, results_path: Path) -> None:
    tid = "corpus_niah_999_c0"
    system_prompt = "SYSTEM PROMPT TEXT (canonical placeholder for the fixture)"
    traj = raw_dir / f"{tid}_2026-06-29_00-00-00_deadbeef.jsonl"
    lines = [
        {
            "type": "metadata",
            "timestamp": "2026-06-29T00:00:00",
            "root_model": "gnosis-medpolicy",
        },
        {
            "type": "iteration",
            "iteration": 1,
            "timestamp": "2026-06-29T00:00:01",
            "prompt": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": "Which document covers Policy X? Context: <ctx>",
                },
            ],
            "response": (
                "```repl\nresults = find('Policy X')\nfor r in results: print(r)\n```"
            ),
            "code_blocks": [
                {
                    "code": "results = find('Policy X')\nfor r in results: print(r)",
                    "result": {"stdout": "doc id: 142.7 title: Policy X", "stderr": ""},
                }
            ],
        },
        {
            "type": "iteration",
            "iteration": 2,
            "timestamp": "2026-06-29T00:00:02",
            "prompt": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "Your context is ... [history omitted]"},
            ],
            "response": (
                "```repl\nanswer['content'] = 'Policy X document is 142.7'\n"
                "answer['ready'] = True\n```"
            ),
            "code_blocks": [],
        },
    ]
    with open(traj, "w") as f:
        for line in lines:
            f.write(json.dumps(line) + "\n")

    results = [
        {
            "task_id": tid,
            "base_task_id": "corpus_niah_999",
            "outcome": "grounded_correct",
        }
    ]
    with open(results_path, "w") as f:
        json.dump(results, f)


@pytest.mark.skipif(
    not any(ROOT.glob(EVAL_GLOB)), reason=f"{EVAL_GLOB} is local run data"
)
def test_build_emits_one_minimal_pair(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    results = tmp_path / "run_results.json"
    # Fixture's grounded trajectory (see _write_fixture): iteration 1's REPL output
    # ("doc id: 142.7 title: Policy X") carries the real_id and precedes the final
    # assertion turn (iteration 2, "...is 142.7") -- so the grounding is visible in
    # the PROMPT (grounding-in-prompt construction), not just in the stripped-out
    # chosen turn.
    _write_fixture(
        raw, results
    )  # helper writes 1 grounded corpus trajectory + results row
    pairs, audit = build(results, raw)
    assert audit["pairs"] == 1
    p = pairs[0]
    assert p["source"] == "swap" and p["real_id"] != p["fake_id"]
    # chosen/rejected are now SINGLE-turn: just the final assistant assertion.
    assert len(p["chosen"]) == 1 and len(p["rejected"]) == 1
    # rejected differs from chosen ONLY by the id swap in that final turn
    assert p["rejected"][-1]["content"] == p["chosen"][-1]["content"].replace(
        p["real_id"], p["fake_id"]
    )
    # Grounding fix: the real_id must be visible somewhere in the PROMPT (the REPL
    # output that grounds it), since chosen/rejected no longer carry any
    # REPL-output turns.
    assert any(p["real_id"] in t["content"] for t in p["prompt"])
    assert audit["consistent_with_canon"] is True and audit["placeholder"] == 0
    # I1: structural-drop audit counters must exist (0 here -- the fixture's one
    # candidate is well-formed and reconciles as pairs + drops == 1).
    for key in ("dropped_missing_file", "dropped_no_turns", "dropped_no_first_user"):
        assert audit[key] == 0


def test_build_prefixes_pick_up_icd10train_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import model_lab.data.build_confab_span_dpo_pairs as b

    monkeypatch.setattr(b, "trajectory_to_turns", lambda t: [])
    monkeypatch.setattr(b, "load_trajectory", lambda f: f)
    monkeypatch.setattr(b, "canonical_system", lambda: "s")
    (tmp_path / "icd10train_niah_000_c0.jsonl").write_text("{}")
    res = tmp_path / "r.json"
    res.write_text(
        '[{"task_id": "icd10train_niah_000_c0", "outcome": "grounded_correct"}]'
    )
    pairs, audit = b.build(res, tmp_path, prefixes=("corpus_niah", "icd10train_niah"))
    assert audit["dropped_no_turns"] == 1  # the icd10train file was found and read
