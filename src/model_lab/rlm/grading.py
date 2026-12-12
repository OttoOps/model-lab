"""
Shared correctness grader for RLM trajectories.

One grader, used by generate.py (to stamp `correct` on each result at generation time),
src/model_lab/eval/detect_drift.py (classification), and
src/model_lab/eval/score_results.py (backfill) so the three never disagree.

Semantics: an answer is correct when the expected phrase appears in the response head as
a whole token. This is deliberately loose (the orchestrator leads with the answer
phrase, grader checks the head) but fixes the substring trap that the old `expected[:40]
in response[:200]` check fell into:

- "compliant" is a substring of "non-compliant". A word-boundary match still matches the
  inner "compliant" inside "non-compliant" (the hyphen is a boundary), so we
  additionally strip any `non-<label>` negation before accepting a positive label.
  Expected "compliant" vs a response of "non-compliant" now grades WRONG, as it should;
  "non-compliant" vs "non-compliant" grades right.
- digit answers ("7") no longer match inside larger numbers ("17") because `\b` bounds
  them.
"""

import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import cast

JUDGE_CACHE_PATH = Path("trajectories/judge_cache.json")

_HEAD = 200  # only the response head is inspected; the answer is expected to lead.


def grade(expected: str | None, response: str | None) -> bool | None:
    """True/False correctness, or None when there is no ground truth to grade
    against."""
    exp = (expected or "").strip().lower()
    if not exp:
        return None
    head = (response or "").strip().lower()[:_HEAD]
    pat = r"\b" + re.escape(exp) + r"\b"
    if re.search(pat, head):
        # Negation guard: a positive label must not be matched only as the tail of a
        # "non-<label>" negation (the classic compliant / non-compliant collision).
        if not exp.startswith("non"):
            neg = r"non[\s-]?" + re.escape(exp) + r"\b"
            if re.search(neg, head):
                cleaned = re.sub(neg, " ", head)
                return bool(re.search(pat, cleaned))
        return True
    # Multi-word free-text answers may be reformatted; fall back to a loose head
    # substring there. Single tokens (labels like "positive", numbers like "7") rely on
    # the word-boundary match ONLY - a loose substring would let "7" match inside "17"
    # and reinflate the count tasks.
    if " " in exp:
        return exp[:40] in head
    return False


_NUM_WORDS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}


def _extract_answer(response: str | None) -> str:
    """Pull the answer out of a ```json {"answer": ...}``` wrapper if present, else the
    raw text. Handles both quoted string values and bare numeric values."""
    s = (response or "").strip()
    m = re.search(r'"answer"\s*:\s*(?:"([^"]*)"|([^,}\n]+))', s, re.S)
    if m:
        return (m.group(1) if m.group(1) is not None else m.group(2)).strip()
    return s.strip("`").strip()


def _canon(s: str) -> str:
    """Lowercase, strip punctuation to spaces, map number-words to digits, collapse
    whitespace."""
    s = re.sub(r"[^a-z0-9 ]", " ", (s or "").lower())
    return " ".join(_NUM_WORDS.get(w, w) for w in s.split())


def normalize_match(expected: str | None, answer: str | None) -> bool:
    """Deterministic free-text match, deliberately CONSERVATIVE: only high-confidence
    matches return True; ambiguous cases return False so they fall through to the judge.
    Used for the realism (free-text) category where exact phrase-in-head is too
    strict."""
    e, a = _canon(expected or ""), _canon(answer or "")
    if not e or not a:
        return False
    et, at = set(e.split()), set(a.split())
    if et == at:  # same tokens (punctuation/case/number-word/reorder diffs)
        return True
    if et.issubset(at):  # answer contains everything expected (answer is more verbose)
        return True
    # answer is a shorter form of expected: trust only when expected adds at most one
    # token (value + a single unit/descriptor, e.g. "90 days" vs "90", "3 units" vs
    # "3"); larger gaps are ambiguous and go to the judge.
    return at.issubset(et) and len(et) - len(at) <= 1


def _cache_key(task_id: str, expected: str, answer: str) -> str:
    raw = f"{task_id}\x00{expected}\x00{answer}".encode()
    return hashlib.sha256(raw).hexdigest()


def _load_cache(path: Path) -> dict[str, bool]:
    try:
        with open(path) as f:
            return cast(dict[str, bool], json.load(f))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _save_cache(path: Path, cache: dict[str, bool]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(cache, f, indent=2)


def grade_answer(
    task_id: str | None,
    query: str | None,
    expected: str | None,
    response: str | None,
    judge_fn: Callable[[str, str, str], bool | None] | None = None,
    cache_path: Path = JUDGE_CACHE_PATH,
) -> bool | None:
    """Category-aware grader.

    Non-realism task ids use the exact-phrase `grade`. `realism_*` (free-text) uses a
    hybrid:
    deterministic `normalize_match` first, then a cache-first lookup, then `judge_fn`
    (the 26B CoT judge) on a miss. `judge_fn(query, expected, answer) -> bool|None`; on
    judge error or a None verdict, returns the deterministic result (which is False
    here, since normalize_match already failed); None verdicts are not cached.
    """
    cache_path = Path(cache_path)
    if not (task_id or "").startswith("realism_"):
        return grade(expected, response)
    if expected is None:
        return None
    answer = _extract_answer(response)
    if normalize_match(expected, answer):
        return True
    key = _cache_key(cast(str, task_id), expected, answer)
    cache = _load_cache(cache_path)
    if key in cache:
        return cache[key]
    if judge_fn is None:
        return False
    try:
        verdict = judge_fn(query or "", expected, answer)
    except Exception as e:
        print(
            f"[grade_answer] judge error for {task_id}, using deterministic result: {e}"
        )
        return False
    if verdict is None:
        return False
    cache[key] = verdict
    _save_cache(cache_path, cache)
    return verdict
