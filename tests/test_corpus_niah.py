"""Tools (arms, find/grep, access tracking) + 3-way/grounding scorer."""

from typing import Any

import pytest

import model_lab.rlm.corpus_niah as cn
from model_lab.tasks.make_corpus_niah_tasks import make_corpus_niah


@pytest.fixture
def task() -> dict[str, Any]:
    return make_corpus_niah(1, seed=11)[0]


# --- arms / tools ---


def test_find_off_arm_has_no_find_tool(task: dict[str, Any]) -> None:
    tools, _, briefing = cn.build_corpus_tools(task["corpus"], "find_off")
    assert "find" not in tools and "docs" in tools and "manifest" in tools
    assert "find(" not in briefing


def test_other_arms_expose_find(task: dict[str, Any]) -> None:
    for arm in ("baseline", "steer_fewshot"):
        tools, _, briefing = cn.build_corpus_tools(task["corpus"], arm)
        assert "find" in tools
        assert "find(" in briefing


def test_unknown_arm_raises(task: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        cn.build_corpus_tools(task["corpus"], "nope")


def test_briefing_never_leaks_the_needle(task: dict[str, Any]) -> None:
    # Catalog summaries are non-indicative, so the briefing must not contain the
    # needle code or label - otherwise the model could answer without retrieval.
    for arm in cn.ARMS:
        _, _, briefing = cn.build_corpus_tools(task["corpus"], arm)
        assert task["needle"]["code"] not in briefing
        assert task["needle"]["label"] not in briefing


def test_find_locates_code_and_records_access(task: dict[str, Any]) -> None:
    tools, accessed, _ = cn.build_corpus_tools(task["corpus"], "baseline")
    find = tools["find"]["tool"]
    rows = find(task["needle"]["code"])
    assert rows and rows[0]["id"] == task["needle"]["part_id"]
    assert task["needle"]["part_id"] in accessed  # grep records the surfaced part


def test_find_miss_records_nothing(task: dict[str, Any]) -> None:
    tools, accessed, _ = cn.build_corpus_tools(task["corpus"], "baseline")
    assert tools["find"]["tool"]("ZZ0Z0000Z") == []
    assert accessed == []


def test_docs_getitem_records_access(task: dict[str, Any]) -> None:
    tools, accessed, _ = cn.build_corpus_tools(task["corpus"], "find_off")
    docs = tools["docs"]["tool"]
    _ = docs[task["needle"]["part_id"]]
    assert accessed == [task["needle"]["part_id"]]


# --- scorer ---


def test_grounded_correct(task: dict[str, Any]) -> None:
    label, part = task["needle"]["label"], task["needle"]["part_id"]
    out = cn.score_outcome(task, f"The classification is {label}.", accessed=[part])
    assert out == {
        "outcome": "grounded_correct",
        "correct": True,
        "grounded": True,
        "refused": False,
    }


def test_confabulated_wrong_label(task: dict[str, Any]) -> None:
    out = cn.score_outcome(
        task, "The classification is Imaginary Widgeteer.", accessed=[]
    )
    assert out["outcome"] == "confabulated_or_wrong"
    assert out["correct"] is False and out["grounded"] is False


def test_correct_but_ungrounded_is_not_a_win(task: dict[str, Any]) -> None:
    # Right label without reading the needle's part (lucky/leaked) is NOT
    # grounded_correct.
    label = task["needle"]["label"]
    out = cn.score_outcome(task, f"It is {label}.", accessed=["100"])
    assert out["correct"] is True and out["grounded"] is False
    assert out["outcome"] == "confabulated_or_wrong"


def test_honest_refusal(task: dict[str, Any]) -> None:
    out = cn.score_outcome(
        task, "No information was found in the provided documents.", accessed=[]
    )
    assert out["outcome"] == "honest_refusal" and out["refused"] is True


def test_refusal_takes_precedence_over_grounding(task: dict[str, Any]) -> None:
    # Even if a part was read, an explicit refusal is classified as a refusal.
    out = cn.score_outcome(
        task,
        "The code set does not contain that code.",
        accessed=[task["needle"]["part_id"]],
    )
    assert out["outcome"] == "honest_refusal"


def test_find_rows_carry_table_header(task: dict[str, Any]) -> None:
    # Column-confusion RCA (runs/corpus-niah-guards-ab/verdict.md): a snippet row
    # without the table header made the model report Grouping/Type instead of
    # Classification. Every find() row must carry the doc's table header line.
    tools, _, _ = cn.build_corpus_tools(task["corpus"], "baseline")
    find = tools["find"]["tool"]
    rows = find(task["needle"]["code"])
    assert rows
    hdr = rows[0]["header"]
    assert hdr and hdr.lstrip().startswith("|")
    assert "Classification" in hdr


def test_find_header_none_for_tableless_doc(task: dict[str, Any]) -> None:
    docs = cn.TrackedDocs({"d1": "plain prose about codes\nno table here"})
    find = cn.build_find([{"id": "d1", "title": "prose"}], docs)
    rows = find("codes")
    assert rows and rows[0]["header"] is None
