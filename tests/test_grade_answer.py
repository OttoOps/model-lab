from pathlib import Path
from typing import Any

from model_lab.rlm import grading


def test_normalize_match_number_and_unit() -> None:
    assert grading.normalize_match("90 days", "90") is True
    assert grading.normalize_match("3 units", "3") is True


def test_normalize_match_number_word() -> None:
    assert grading.normalize_match("Nine visits", "nine") is True


def test_normalize_match_trailing_punct_and_case() -> None:
    assert (
        grading.normalize_match(
            "A one-week (rolling 7-day) window.",
            "a one-week (rolling 7-day) window",
        )
        is True
    )


def test_normalize_match_rejects_wrong() -> None:
    assert (
        grading.normalize_match(
            "Under the FQHC section.", "https://www.cchpca.org/topic/pps-rate/"
        )
        is False
    )
    assert grading.normalize_match("38-52 minutes", '{"box_2d": [696, 39]}') is False


def test_normalize_match_rejects_substring_word() -> None:
    assert grading.normalize_match("Within a 25-mile drive.", "drive") is False
    assert (
        grading.normalize_match(
            "The billing period is 90 days per contract year", "per"
        )
        is False
    )


def test_extract_answer_unwraps_json() -> None:
    assert grading._extract_answer('```json\n{"answer": "90"}\n```') == "90"
    assert grading._extract_answer("25-mile") == "25-mile"


def test_extract_answer_stops_at_value_boundary() -> None:
    assert (
        grading._extract_answer('{"answer": "compliant", "confidence": 0.9}')
        == "compliant"
    )
    assert grading._extract_answer('```json\n{"answer": 352}\n```') == "352"


def test_cache_roundtrip(tmp_path: Path) -> None:
    p = tmp_path / "judge_cache.json"
    assert grading._load_cache(p) == {}
    k = grading._cache_key("realism_demo_062", "ref text", "ans text")
    cache = {k: True}
    grading._save_cache(p, cache)
    assert grading._load_cache(p) == {k: True}


def test_cache_key_stable_and_distinct() -> None:
    a = grading._cache_key("realism_demo_001", "90 days", "ninety")
    b = grading._cache_key("realism_demo_001", "90 days", "ninety")
    c = grading._cache_key("realism_demo_001", "90 days", "different")
    assert a == b and a != c


def test_grade_answer_nonrealism_delegates_to_grade() -> None:
    assert grading.grade_answer("niah_kb_001", "q", "353", "The answer is 353.") is True
    assert (
        grading.grade_answer("policy_kb_001", "q", "compliant", "This is non-compliant")
        is False
    )


def test_grade_answer_realism_normalize_hit_skips_judge(tmp_path: Path) -> None:
    def boom(*a: str) -> bool | None:
        raise AssertionError("judge must not be called on a normalize hit")

    out = grading.grade_answer(
        "realism_demo_001",
        "q",
        "90 days",
        '```json\n{"answer": "90"}\n```',
        judge_fn=boom,
        cache_path=tmp_path / "c.json",
    )
    assert out is True


def test_grade_answer_realism_paraphrase_routes_to_judge(tmp_path: Path) -> None:
    calls: list[Any] = []

    def fake(query: str, expected: str, answer: str) -> bool:
        calls.append((query, expected, answer))
        return True

    out = grading.grade_answer(
        "realism_demo_062",
        "what is a summary of benefits?",
        "They spell out what the health plan covers and the patient's "
        "responsibilities.",
        "clear and concise, detailing plan coverage and patient cost-sharing",
        judge_fn=fake,
        cache_path=tmp_path / "c.json",
    )
    assert out is True and len(calls) == 1


def test_grade_answer_cache_prevents_second_judge_call(tmp_path: Path) -> None:
    calls: list[Any] = []

    def fake(query: str, expected: str, answer: str) -> bool:
        calls.append(1)
        return True

    p = tmp_path / "c.json"
    args = (
        "realism_demo_062",
        "q",
        "long reference phrase here",
        "totally different wording that needs the judge",
    )
    a = grading.grade_answer(*args, judge_fn=fake, cache_path=p)
    b = grading.grade_answer(*args, judge_fn=fake, cache_path=p)
    assert a is True and b is True and len(calls) == 1


def test_grade_answer_offline_degrades_to_deterministic(tmp_path: Path) -> None:
    out = grading.grade_answer(
        "realism_demo_062",
        "q",
        "long reference phrase here",
        "different wording",
        judge_fn=None,
        cache_path=tmp_path / "c.json",
    )
    assert out is False


def test_grade_answer_judge_error_degrades(tmp_path: Path) -> None:
    def boom(*a: str) -> bool | None:
        raise RuntimeError("endpoint down")

    out = grading.grade_answer(
        "realism_demo_062",
        "q",
        "long reference phrase here",
        "different wording",
        judge_fn=boom,
        cache_path=tmp_path / "c.json",
    )
    assert out is False


def test_grade_answer_judge_none_not_cached(tmp_path: Path) -> None:
    calls: list[Any] = []

    def fake(*a: str) -> bool | None:
        calls.append(1)
        return None

    p = tmp_path / "c.json"
    args = ("realism_demo_062", "q", "long reference phrase here", "different wording")
    grading.grade_answer(*args, judge_fn=fake, cache_path=p)
    grading.grade_answer(*args, judge_fn=fake, cache_path=p)
    assert len(calls) == 2


def test_grade_answer_accepts_str_cache_path(tmp_path: Path) -> None:
    # a string cache_path (not a Path) must not crash _save_cache
    calls: list[Any] = []

    def fake(query: str, expected: str, answer: str) -> bool:
        calls.append(1)
        return True

    p = str(tmp_path / "c.json")  # deliberately a str, not a Path
    out = grading.grade_answer(
        "realism_demo_062",
        "q",
        "long reference phrase here",
        "totally different wording that needs the judge",
        judge_fn=fake,
        cache_path=p,  # type: ignore[arg-type]  # str cache_path is the case under test
    )
    assert out is True and len(calls) == 1
