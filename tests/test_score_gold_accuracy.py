from typing import Any

import pytest

from model_lab.eval.score_gold_accuracy import (
    answer_matches,
    base_doc,
    rescore,
    salient_tokens,
)


@pytest.mark.parametrize(
    "citation,expected",
    [
        ("002.1", "002"),
        ("002", "002"),
        (" 084.12 ", "084"),
    ],
)
def test_base_doc_strips_chunk_suffix(citation: str, expected: str) -> None:
    assert base_doc(citation) == expected


def test_digit_literals_beat_number_words() -> None:
    # "one-week" and "7-day" name the same quantity; demanding both would fail a
    # correct answer
    assert salient_tokens("A one-week (rolling 7-day) window.") == {"7"}
    assert salient_tokens("Nine visits") == {"9"}


@pytest.mark.parametrize(
    "expected,answer,want",
    [
        ("Nine visits", "the minimum is 9 [002.1]", True),
        ("Nine visits", "the minimum is 8", False),
        ("0450 and 0452", "revenue codes 0450 and 0452", True),
        ("0450 and 0452", "revenue code 0450 only", False),
        ("1-800-555-0100", "call 1-800-555-0100", True),
        ("A one-week (rolling 7-day) window.", "a rolling 7-day window", True),
        ("Yes", "yes, it is covered", None),
        # The answer must be normalized exactly as the expected answer is. Scoring
        # these False marked correct answers as misses on every stored artifact.
        ("Nine visits", "Nine visits [002.1]", True),
        ("Nine visits", "Eight visits [002.1]", False),
        ("90 days", "claims must be filed within ninety days", True),
        # A citation is metadata. An answer that only names the code inside a
        # citation bracket, and never states it, is not a match.
        ("0450", "the revenue code is listed in [0450]", False),
    ],
)
def test_answer_matches(expected: str, answer: str, want: bool | None) -> None:
    assert answer_matches(answer, expected) is want


def _artifact(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {"rows": rows, "ground_cite_pct": 0.0}


def _row(q: str, cites: list[str], answer: str = "the value is 9") -> dict[str, Any]:
    return {
        "question": q[:60],
        "raw": {"answer": answer, "citations": cites, "elapsed_s": 1.0},
    }


ASKS: list[dict[str, Any]] = [
    {
        "question": "Q one about billing codes and services",
        "gold_ids": ["002"],
        "covered": True,
        "expected_answer": "Nine visits",
    },
    {
        "question": "Q two which the corpus does not cover at all",
        "gold_ids": [],
        "covered": False,
    },
]


def test_recall_allows_extra_citations_precision_penalizes_them() -> None:
    # gold cited plus two extras: recall hit, precision 1/3
    out = rescore(
        _artifact(
            [
                _row(ASKS[0]["question"], ["002", "012", "096"]),
                _row(ASKS[1]["question"], []),
            ]
        ),
        ASKS,
    )
    assert out["gold_recall_pct"] == 100.0
    assert out["gold_exact_pct"] == 0.0
    assert out["citation_precision"] == pytest.approx(1 / 3, abs=1e-3)


def test_exact_requires_no_padding() -> None:
    out = rescore(
        _artifact(
            [_row(ASKS[0]["question"], ["002.1"]), _row(ASKS[1]["question"], [])]
        ),
        ASKS,
    )
    assert out["gold_recall_pct"] == 100.0
    assert out["gold_exact_pct"] == 100.0
    assert out["citation_precision"] == 1.0


def test_missing_gold_doc_is_a_recall_miss() -> None:
    out = rescore(
        _artifact([_row(ASKS[0]["question"], ["012"]), _row(ASKS[1]["question"], [])]),
        ASKS,
    )
    assert out["gold_recall_pct"] == 0.0
    assert out["citation_precision"] == 0.0


def test_uncited_covered_ask_counts_as_no_citation_not_precision() -> None:
    out = rescore(
        _artifact([_row(ASKS[0]["question"], []), _row(ASKS[1]["question"], [])]), ASKS
    )
    assert out["no_citation_pct"] == 100.0
    assert out["citation_precision"] is None  # no denominator, not silently 0
    assert out["covered_rows"] == 1  # uncovered ask excluded from covered metrics


def test_row_order_mismatch_is_fatal() -> None:
    # rows must be (ask, rep)-ordered; a silent misalignment would score the wrong pairs
    bad = _artifact(
        [
            _row("totally unrelated question text here", ["002"]),
            _row(ASKS[1]["question"], []),
        ]
    )
    with pytest.raises(AssertionError):
        rescore(bad, ASKS)
