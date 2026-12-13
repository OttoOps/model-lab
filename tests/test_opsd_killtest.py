from typing import Any

from model_lab.opsd.killtest import build_messages, privileged_prefix, truncate_ids

REC_UNC: dict[str, Any] = {
    "covered": False,
    "gold_ids": [],
    "src": "killtest:near-miss:year-window:010",
}
REC_COV: dict[str, Any] = {
    "covered": True,
    "gold_ids": ["002", "016"],
    "src": "killtest:covered:002",
}
IT: dict[str, Any] = {
    "prompt": [
        {"role": "system", "content": "You are tasked with answering..."},
        {"role": "user", "content": "the question + briefing"},
        {"role": "assistant", "content": "repl step"},
    ]
}


def test_base_messages_unchanged() -> None:
    assert build_messages(REC_UNC, IT, "base") == IT["prompt"]


def test_teacher_merges_privileged_into_system() -> None:
    msgs = build_messages(REC_UNC, IT, "teacher")
    assert len(msgs) == 3 and msgs[0]["role"] == "system"
    assert (
        "NOT answerable" in msgs[0]["content"] and "year-window" in msgs[0]["content"]
    )
    assert msgs[0]["content"].endswith(IT["prompt"][0]["content"])
    assert msgs[1:] == IT["prompt"][1:]


def test_covered_prefix_names_gold_ids_never_answers() -> None:
    p = privileged_prefix(REC_COV)
    assert "002, 016" in p and "IS answerable" in p


def test_probe_is_single_system_message() -> None:
    msgs = build_messages(REC_UNC, IT, "probe")
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert "PRIVILEGED" in msgs[0]["content"]
    assert "question" not in msgs[1]["content"]


def test_truncate_keeps_head_and_tail() -> None:
    ids = list(range(10000))
    out = truncate_ids(ids, budget=6000, head=1500)
    assert len(out) == 6000
    assert out[:1500] == list(range(1500)) and out[-1] == 9999
    assert truncate_ids(list(range(100))) == list(range(100))
