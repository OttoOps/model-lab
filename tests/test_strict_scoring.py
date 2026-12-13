"""Tests for the opt-in strict scorer (benchmark.strict_check_answer).

Guards both directions: it must KILL the enumeration false-positive the loose
substring scorer admits, while PRESERVING verbose-but-correct true positives.
"""

import pytest

pytest.importorskip("prehend")

from model_lab.rlm.benchmark import check_answer, strict_check_answer

# --- the failure the strict scorer exists to fix -----------------------------


def test_enumeration_false_positive_killed() -> None:
    # The loose scorer admits this (both candidates appear); strict rejects the
    # hedge because the committed answer still offers alternatives.
    resp = "Hmm, it could be a jade ring or a golden key based on the clues."
    assert check_answer(resp, "golden key") is True  # loose: false positive
    assert strict_check_answer(resp, "golden key") is False


def test_candidate_mentioned_midtrace_not_counted() -> None:
    # "denied" appears in the reasoning, but the committed answer is "approved".
    resp = "It is not denied.\nAnswer: approved"
    assert strict_check_answer(resp, "denied") is False
    assert strict_check_answer(resp, "approved") is True


# --- true positives must survive ---------------------------------------------


def test_verbose_but_committed_correct() -> None:
    assert strict_check_answer("Answer: non-compliant", "non-compliant") is True
    assert strict_check_answer("The answer is non-compliant.", "non-compliant") is True
    # last-line fallback when there is no explicit marker
    assert strict_check_answer("Reasoning...\n\nnon-compliant", "non-compliant") is True


def test_numeric_match_tolerates_units_and_words() -> None:
    assert strict_check_answer("Answer: 90 days", "90") is True
    assert strict_check_answer("The limit is 90 days.", "90 days") is True
    assert strict_check_answer("Final answer: 7", "9") is False


def test_categorical_exact_and_contained() -> None:
    assert strict_check_answer("denied", "denied") is True
    assert strict_check_answer("Answer: the claim was denied", "denied") is True
    assert strict_check_answer("approved", "denied") is False


# --- edge / robustness --------------------------------------------------------


def test_empty_inputs() -> None:
    assert strict_check_answer("", "denied") is False
    assert strict_check_answer("denied", "") is False


def test_expected_containing_or_is_not_hedge_rejected() -> None:
    # When the expected answer legitimately contains "or", the hedge guard is
    # skipped so it can still match.
    assert strict_check_answer("Answer: cash or check", "cash or check") is True
