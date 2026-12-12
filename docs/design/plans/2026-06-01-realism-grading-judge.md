# Hybrid Realism Grading (normalize + CoT judge) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Grade `realism_*` (free-text) trajectories with a hybrid normalize-then-CoT-judge path so correct-but-reformatted answers qualify for the SFT/DPO pool, while keeping exact-match for numeric/label categories.

**Architecture:** A single category-aware `grade_answer(task_id, query, expected, response, judge_fn=None, cache_path=...)` in `src/model_lab/rlm/grading.py` replaces bare `grade()` at the three pool-gate sites. Non-realism delegates to `grade()` unchanged. `realism_*` runs deterministic `normalize_match` first, then on a miss does a cache-first lookup, then (if a `judge_fn` is supplied) the 26B CoT judge, caching verdicts. A thin `src/model_lab/rlm/judge_client.py` builds the 26B `judge_fn` (CoT enabled, confirmed wiring) and ensures the model is loaded. `src/model_lab/rlm/grading.py` stays free of any model/SDK import (testable offline with an injected fake `judge_fn`).

**Tech Stack:** Python 3.12, pytest, OpenAI SDK against the local llama-server router (`localhost:8080`), gemma-4-26b judge.

Spec: `docs/design/specs/2026-06-01-realism-grading-judge-design.md`

---

## File Structure

- **Modify** `src/model_lab/rlm/grading.py` — add `normalize_match`, `_extract_answer`, `_cache_key`, `_load_cache`, `_save_cache`, `grade_answer`. Keep `grade()` exactly as-is. No model/SDK import.
- **Create** `src/model_lab/rlm/judge_client.py` — `make_judge_fn(...)` builds the 26B `judge_fn(query, expected, answer) -> bool|None` using `grading_judge` + the confirmed extra_body; `ensure_loaded(...)` does `POST /models/load` and polls until ready. Injectable `client` param for tests.
- **Modify** `src/model_lab/rlm/generate.py` — import and call `grade_answer` at the stamp site (`judge_fn=None`: gen stamps deterministic-only on the dpo, no mid-run model swap).
- **Modify** `src/model_lab/eval/score_results.py` — build the judge via `judge_client.make_judge_fn()` and call `grade_answer(...)` with it; add `--no-judge` for offline runs.
- **Modify** `src/model_lab/rlm/convert_to_dpo.py` — call `grade_answer(...)` with `judge_fn=None` (offline; reads cached verdicts on a normalize miss).
- **Create** `tests/test_grade_answer.py` — unit tests for `grade_answer` / `normalize_match` with an injected fake `judge_fn` and a tmp cache path.
- **Create** `tests/test_judge_client.py` — unit test that `make_judge_fn` issues the create() call with the confirmed kwargs, using an injected fake client.
- `src/model_lab/rlm/convert_to_sft.py` — UNCHANGED (reads the stamped `correct`).
- `src/model_lab/rlm/grading_judge.py`, `tests/test_grading_judge.py` — UNCHANGED (CoT is out-of-band in `reasoning_content`; the existing prompt + `parse_verdict` work as-is, confirmed by probe).

---

## Task 1: `normalize_match` + answer extraction in `src/model_lab/rlm/grading.py`

**Files:**
- Modify: `src/model_lab/rlm/grading.py` (append after `grade`)
- Test: `tests/test_grade_answer.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_grade_answer.py`:

```python
import model_lab.rlm.grading


def test_normalize_match_number_and_unit():
    assert grading.normalize_match("90 days", "90") is True
    assert grading.normalize_match("3 units", "3") is True


def test_normalize_match_number_word():
    assert grading.normalize_match("Nine visits", "nine") is True


def test_normalize_match_trailing_punct_and_case():
    assert (
        grading.normalize_match(
            "A one-week (rolling 7-day) window.",
            "a one-week (rolling 7-day) window",
        )
        is True
    )


def test_normalize_match_rejects_wrong():
    # genuine misses must NOT pass
    assert (
        grading.normalize_match(
            "Under the FQHC section.", "https://www.cchpca.org/topic/pps-rate/"
        )
        is False
    )
    assert grading.normalize_match("38-52 minutes", '{"box_2d": [696, 39]}') is False


def test_extract_answer_unwraps_json():
    assert grading._extract_answer('```json\n{"answer": "90"}\n```') == "90"
    assert grading._extract_answer("25-mile") == "25-mile"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_grade_answer.py -q`
Expected: FAIL with `AttributeError: module 'grading' has no attribute 'normalize_match'`

- [ ] **Step 3: Write minimal implementation**

Append to `src/model_lab/rlm/grading.py` (after the existing `grade` function; the module already imports `re`):

```python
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
    """Pull the answer out of a ```json {"answer": ...}``` wrapper if present, else the raw text."""
    s = (response or "").strip()
    m = re.search(r'"answer"\s*:\s*"?(.*?)"?\s*[}\n]', s, re.S)
    return (m.group(1) if m else s).strip().strip("`").strip()


def _canon(s: str) -> str:
    """Lowercase, strip punctuation to spaces, map number-words to digits, collapse whitespace."""
    s = re.sub(r"[^a-z0-9 ]", " ", (s or "").lower())
    return " ".join(_NUM_WORDS.get(w, w) for w in s.split())


def normalize_match(expected: str | None, answer: str | None) -> bool:
    """Deterministic free-text match: bidirectional token-containment after canonicalization.
    Used for the realism (free-text) category where exact phrase-in-head is too strict."""
    e, a = _canon(expected or ""), _canon(answer or "")
    if not e or not a:
        return False
    if e in a or a in e:
        return True
    # all expected tokens present in the answer (handles reordering / extra words in the answer)
    et, at = set(e.split()), set(a.split())
    return et.issubset(at)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_grade_answer.py -q`
Expected: PASS (5 passed)

Note: `test_normalize_match_rejects_wrong` confirms a URL / bbox-JSON answer does not pass. The `et.issubset(at)` branch is bounded by canonicalization; verify the two reject cases stay False (they share no token coverage with the reference).

- [ ] **Step 5: Commit**

```bash
git add src/model_lab/rlm/grading.py tests/test_grade_answer.py
git commit -m "feat(grading): add normalize_match + answer extraction for free-text realism"
```

---

## Task 2: verdict cache helpers in `src/model_lab/rlm/grading.py`

**Files:**
- Modify: `src/model_lab/rlm/grading.py`
- Test: `tests/test_grade_answer.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_grade_answer.py`:

```python
def test_cache_roundtrip(tmp_path):
    p = tmp_path / "judge_cache.json"
    assert grading._load_cache(p) == {}
    k = grading._cache_key("realism_demo_062", "ref text", "ans text")
    cache = {k: True}
    grading._save_cache(p, cache)
    assert grading._load_cache(p) == {k: True}


def test_cache_key_stable_and_distinct():
    a = grading._cache_key("realism_demo_001", "90 days", "ninety")
    b = grading._cache_key("realism_demo_001", "90 days", "ninety")
    c = grading._cache_key("realism_demo_001", "90 days", "different")
    assert a == b and a != c
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_grade_answer.py::test_cache_roundtrip -q`
Expected: FAIL with `AttributeError: module 'grading' has no attribute '_load_cache'`

- [ ] **Step 3: Write minimal implementation**

Add to the top of `src/model_lab/rlm/grading.py` (extend the imports — currently only `import re`):

```python
import hashlib
import json
from pathlib import Path

JUDGE_CACHE_PATH = Path("trajectories/judge_cache.json")
```

Append after `normalize_match`:

```python
def _cache_key(task_id: str, expected: str, answer: str) -> str:
    raw = f"{task_id}\x00{expected}\x00{answer}".encode()
    return hashlib.sha256(raw).hexdigest()


def _load_cache(path: Path) -> dict:
    try:
        return json.load(open(path))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _save_cache(path: Path, cache: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(cache, open(path, "w"), indent=2)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_grade_answer.py -q`
Expected: PASS (7 passed)

- [ ] **Step 5: Commit**

```bash
git add src/model_lab/rlm/grading.py tests/test_grade_answer.py
git commit -m "feat(grading): add judge verdict cache helpers"
```

---

## Task 3: `grade_answer` (category-aware, hybrid, cache-first)

**Files:**
- Modify: `src/model_lab/rlm/grading.py`
- Test: `tests/test_grade_answer.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_grade_answer.py`:

```python
def test_grade_answer_nonrealism_delegates_to_grade():
    # numeric exact-match path unchanged
    assert grading.grade_answer("niah_kb_001", "q", "353", "The answer is 353.") is True
    # negation guard preserved for labels
    assert (
        grading.grade_answer("policy_kb_001", "q", "compliant", "This is non-compliant")
        is False
    )


def test_grade_answer_realism_normalize_hit_skips_judge(tmp_path):
    def boom(*a):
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


def test_grade_answer_realism_paraphrase_routes_to_judge(tmp_path):
    calls = []

    def fake(query, expected, answer):
        calls.append((query, expected, answer))
        return True

    out = grading.grade_answer(
        "realism_demo_062",
        "what is a summary of benefits?",
        "They spell out what the health plan covers and the patient's responsibilities.",
        "clear and concise, detailing plan coverage and patient cost-sharing",
        judge_fn=fake,
        cache_path=tmp_path / "c.json",
    )
    assert out is True and len(calls) == 1


def test_grade_answer_cache_prevents_second_judge_call(tmp_path):
    calls = []

    def fake(query, expected, answer):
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


def test_grade_answer_offline_degrades_to_deterministic(tmp_path):
    # judge_fn None on a normalize miss -> deterministic False, no raise
    out = grading.grade_answer(
        "realism_demo_062",
        "q",
        "long reference phrase here",
        "different wording",
        judge_fn=None,
        cache_path=tmp_path / "c.json",
    )
    assert out is False


def test_grade_answer_judge_error_degrades(tmp_path):
    def boom(*a):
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


def test_grade_answer_judge_none_not_cached(tmp_path):
    calls = []

    def fake(*a):
        calls.append(1)
        return None  # unparseable verdict

    p = tmp_path / "c.json"
    args = ("realism_demo_062", "q", "long reference phrase here", "different wording")
    grading.grade_answer(*args, judge_fn=fake, cache_path=p)
    grading.grade_answer(*args, judge_fn=fake, cache_path=p)
    assert len(calls) == 2  # None verdict not cached, so judge called again
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_grade_answer.py -k grade_answer -q`
Expected: FAIL with `AttributeError: module 'grading' has no attribute 'grade_answer'`

- [ ] **Step 3: Write minimal implementation**

Append to `src/model_lab/rlm/grading.py`:

```python
def grade_answer(
    task_id: str | None,
    query: str | None,
    expected: str | None,
    response: str | None,
    judge_fn=None,
    cache_path: Path = JUDGE_CACHE_PATH,
) -> bool | None:
    """Category-aware grader.

    Non-realism task ids use the exact-phrase `grade`. `realism_*` (free-text) uses a hybrid:
    deterministic `normalize_match` first, then a cache-first lookup, then `judge_fn` (the 26B CoT
    judge) on a miss. `judge_fn(query, expected, answer) -> bool|None`; when None or it errors, the
    deterministic result stands (offline degradation). None verdicts are not cached.
    """
    if not (task_id or "").startswith("realism_"):
        return grade(expected, response)
    if expected is None:
        return None
    answer = _extract_answer(response)
    if normalize_match(expected, answer):
        return True
    key = _cache_key(task_id, expected, answer)
    cache = _load_cache(cache_path)
    if key in cache:
        return cache[key]
    if judge_fn is None:
        return False
    try:
        verdict = judge_fn(query or "", expected, answer)
    except Exception as e:  # endpoint down / timeout: never crash the pool gate
        print(
            f"[grade_answer] judge error for {task_id}, using deterministic result: {e}"
        )
        return False
    if verdict is None:
        return False
    cache[key] = verdict
    _save_cache(cache_path, cache)
    return verdict
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_grade_answer.py -q`
Expected: PASS (14 passed)

- [ ] **Step 5: Commit**

```bash
git add src/model_lab/rlm/grading.py tests/test_grade_answer.py
git commit -m "feat(grading): add grade_answer hybrid category-aware grader"
```

---

## Task 4: `src/model_lab/rlm/judge_client.py` — 26B CoT judge builder

**Files:**
- Create: `src/model_lab/rlm/judge_client.py`
- Test: `tests/test_judge_client.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_judge_client.py`:

```python
import model_lab.rlm.judge_client


class _FakeMsg:
    def __init__(self, content):
        self.content = content


class _FakeChoice:
    def __init__(self, content):
        self.message = _FakeMsg(content)


class _FakeResp:
    def __init__(self, content):
        self.choices = [_FakeChoice(content)]


class _FakeCompletions:
    def __init__(self, content):
        self.content = content
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return _FakeResp(self.content)


class _FakeChat:
    def __init__(self, content):
        self.completions = _FakeCompletions(content)


class _FakeClient:
    def __init__(self, content):
        self.chat = _FakeChat(content)


def test_make_judge_fn_uses_confirmed_wiring_and_parses_verdict():
    client = _FakeClient("VERDICT: YES")
    jf = judge_client.make_judge_fn(client=client, ensure_loaded=False)
    verdict = jf("what is the limit?", "90 days", "ninety days")
    assert verdict is True
    kw = client.chat.completions.kwargs
    assert kw["model"] == judge_client.JUDGE_MODEL
    assert kw["max_tokens"] == 2048
    assert kw["temperature"] == 0
    assert kw["extra_body"] == {"chat_template_kwargs": {"enable_thinking": True}}


def test_make_judge_fn_parses_no():
    client = _FakeClient("reasoning... VERDICT: NO")
    jf = judge_client.make_judge_fn(client=client, ensure_loaded=False)
    assert jf("q", "ref", "ans") is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_judge_client.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'judge_client'`

- [ ] **Step 3: Write minimal implementation**

Create `src/model_lab/rlm/judge_client.py`:

```python
"""Builds the 26B chain-of-thought judge used by grade_answer for free-text (realism) answers.

Wiring confirmed empirically 2026-06-01 (see docs/design/specs/2026-06-01-realism-grading-judge-design.md):
the 26B's CoT lands in a separate reasoning_content channel, so `content` is the clean
'VERDICT: YES/NO'; enable_thinking is the same chat_template_kwargs knob src/model_lab/rlm/mapreduce.py
use with False. max_tokens=2048 holds reasoning + verdict (probe used 254, finish=stop)."""

import os
import time

import httpx
from openai import OpenAI

from model_lab.rlm.grading_judge import judge as _judge

JUDGE_MODEL = "google/gemma-4-26b-a4b"
_EXTRA_BODY = {"chat_template_kwargs": {"enable_thinking": True}}


def ensure_loaded(
    base_url: str, model: str = JUDGE_MODEL, timeout: float = 300.0
) -> None:
    """POST /models/load and poll a tiny chat until it returns 200 (cold load ~150s)."""
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    httpx.post(f"{root}/models/load", json={"model": model}, timeout=60.0)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            r = httpx.post(
                f"{root}/v1/chat/completions",
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 4,
                },
                timeout=30.0,
            )
            if r.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(4)
    raise TimeoutError(f"judge model {model} did not become ready within {timeout}s")


def make_judge_fn(
    base_url: str | None = None,
    model: str = JUDGE_MODEL,
    ensure_loaded: bool = True,
    client=None,
):
    """Return judge_fn(query, expected, answer) -> bool|None backed by the 26B CoT judge.
    Pass `client` (an OpenAI-like object) to inject a fake in tests; pass ensure_loaded=False to skip
    the model-load wait."""
    base_url = base_url or os.getenv("TEACHER_BASE_URL") or "http://localhost:8080/v1"
    if ensure_loaded and client is None:
        _ensure(base_url, model)
    if client is None:
        client = OpenAI(base_url=base_url, api_key=os.getenv("OPENAI_API_KEY", "x"))

    def complete(prompt: str) -> str:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=2048,
            temperature=0,
            extra_body=_EXTRA_BODY,
        )
        return resp.choices[0].message.content or ""

    def judge_fn(query: str, expected: str, answer: str):
        return _judge(query, expected, answer, complete)

    return judge_fn


# module-level alias so make_judge_fn can call the loader without shadowing its own param name
_ensure = ensure_loaded
```

Note: the `ensure_loaded` parameter name on `make_judge_fn` deliberately shadows the module-level `ensure_loaded` function, so the function is aliased as `_ensure` at the bottom of the module (at import time) and called via `_ensure(...)` inside `make_judge_fn`.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_judge_client.py -q`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add src/model_lab/rlm/judge_client.py tests/test_judge_client.py
git commit -m "feat: add judge_client (26B CoT judge builder + model-load wait)"
```

---

## Task 5: wire `grade_answer` into `src/model_lab/rlm/generate.py` (deterministic stamp)

**Files:**
- Modify: `src/model_lab/rlm/generate.py` (import line + stamp site at ~line 330)

- [ ] **Step 1: Inspect the current import and call site**

Run: `grep -n "from grading import\|\"correct\": grade" src/model_lab/rlm/generate.py`
Expected: shows `from grading import grade` (import) and `"correct": grade(expected, response.response),` (stamp).

- [ ] **Step 2: Change the import**

In `src/model_lab/rlm/generate.py`, change:

```python
from model_lab.rlm.grading import grade
```
to:
```python
from model_lab.rlm.grading import grade_answer
```

(If `grade` is referenced elsewhere in `src/model_lab/rlm/generate.py`, instead use `from grading import grade, grade_answer`. Check: `grep -n "grade(" src/model_lab/rlm/generate.py`.)

- [ ] **Step 3: Change the stamp site**

In `run_task`, change:

<!-- fmt: off -->
```python
        "correct": grade(expected, response.response),
```
<!-- fmt: on -->
to:
<!-- fmt: off -->
```python
        "correct": grade_answer(task.get("id", "unknown"), query, expected, response.response),
```
<!-- fmt: on -->

(`judge_fn` defaults to None: generation stamps the deterministic result on the dpo with no mid-run model swap; `score_results.py` runs the judge pass afterward.)

- [ ] **Step 4: Verify it imports and grades**

Run:
```bash
.venv/bin/python -c "import ast; ast.parse(open('src/model_lab/rlm/generate.py').read()); print('parse ok')"
.venv/bin/python -c "from grading import grade_answer; print(grade_answer('niah_kb_001','q','353','answer 353'))"
```
Expected: `parse ok` then `True`.

- [ ] **Step 5: Commit**

```bash
git add src/model_lab/rlm/generate.py
git commit -m "feat(generate): stamp correctness via grade_answer (deterministic at gen time)"
```

---

## Task 6: wire the judge pass into `src/model_lab/eval/score_results.py`

**Files:**
- Modify: `src/model_lab/eval/score_results.py`

- [ ] **Step 1: Change imports and add the `--no-judge` flag**

In `src/model_lab/eval/score_results.py`, change:

```python
from model_lab.rlm.grading import grade
```
to:
```python
from model_lab.rlm.grading import grade_answer
```

In `main()`, after `args = ap.parse_args()` add the flag definition before parse:

<!-- fmt: off -->
```python
    ap.add_argument("--no-judge", action="store_true",
                    help="Skip the 26B judge pass; realism graded by deterministic normalize only")
```
<!-- fmt: on -->

- [ ] **Step 2: Build the judge_fn and use grade_answer**

In `main()`, after the dedup loop builds `by_id` and before the grading loop, add:

<!-- fmt: off -->
```python
    judge_fn = None
    if not args.no_judge and any(t.startswith("realism_") for t in by_id):
        from model_lab.rlm.judge_client import make_judge_fn
        print("Loading 26B judge for realism (cold load ~150s)...")
        judge_fn = make_judge_fn()
```
<!-- fmt: on -->

Change the stamp line:

<!-- fmt: off -->
```python
        r["correct"] = grade(r.get("expected_answer"), resp)
```
<!-- fmt: on -->
to:
<!-- fmt: off -->
```python
        r["correct"] = grade_answer(tid, r.get("query", ""), r.get("expected_answer"), resp, judge_fn=judge_fn)
```
<!-- fmt: on -->

- [ ] **Step 3: Verify it parses and the dry-run path works offline**

Run:
```bash
.venv/bin/python -c "import ast; ast.parse(open('src/model_lab/eval/score_results.py').read()); print('parse ok')"
PYTHONPATH=. .venv/bin/python -m model_lab.eval.score_results --no-judge --dry-run
```
Expected: `parse ok`, then the dedup/bucket report prints with no model load (offline path). (If `run_results.json` is absent it prints "No results file" - acceptable; this step only checks the offline code path runs.)

- [ ] **Step 4: Commit**

```bash
git add src/model_lab/eval/score_results.py
git commit -m "feat(score_results): judge pass for realism via grade_answer (+ --no-judge)"
```

---

## Task 7: wire `grade_answer` into `src/model_lab/rlm/convert_to_dpo.py` (offline, cache-reading)

**Files:**
- Modify: `src/model_lab/rlm/convert_to_dpo.py` (import + `_correct_ids` at ~line 40)

- [ ] **Step 1: Change the import**

In `src/model_lab/rlm/convert_to_dpo.py`, change:

```python
from model_lab.rlm.grading import grade
```
to:
```python
from model_lab.rlm.grading import grade_answer
```

- [ ] **Step 2: Change the grade call in `_correct_ids`**

Change:

<!-- fmt: off -->
```python
        expected = r.get("expected_answer") or r.get("expected")
        resp = r.get(resp_field) or r.get("error") or ""
        if (grade(expected, resp) is True) == want_correct:
            out.add(tid)
```
<!-- fmt: on -->
to:
<!-- fmt: off -->
```python
        expected = r.get("expected_answer") or r.get("expected")
        resp = r.get(resp_field) or r.get("error") or ""
        # judge_fn=None: offline. On a realism normalize-miss this reads the verdict cache that
        # score_results.py populated, so it agrees with the stamped `correct` instead of reverting
        # to the deterministic ceiling.
        if (grade_answer(tid, r.get("query", ""), expected, resp) is True) == want_correct:
            out.add(tid)
```
<!-- fmt: on -->

- [ ] **Step 3: Verify it parses and imports**

Run:
```bash
.venv/bin/python -c "import ast; ast.parse(open('src/model_lab/rlm/convert_to_dpo.py').read()); print('parse ok')"
```
Expected: `parse ok`. (A full import pulls in `rlm.core.rlm`; the parse check avoids needing the run env. If the editable `rlms` fork is installed, `PYTHONPATH=. .venv/bin/python -c "import convert_to_dpo"` should also succeed.)

- [ ] **Step 4: Commit**

```bash
git add src/model_lab/rlm/convert_to_dpo.py
git commit -m "feat(convert_to_dpo): grade via grade_answer (offline, reads judge cache)"
```

---

## Task 8: full test sweep + regression check

**Files:** none (verification only)

- [ ] **Step 1: Run the full suite**

Run: `.venv/bin/python -m pytest tests/ -q`
Expected: all pass, including the unchanged `tests/test_grading_judge.py` (CoT is out-of-band, prompt unchanged).

- [ ] **Step 2: Confirm non-realism grading is byte-for-byte unchanged**

Run:
```bash
PYTHONPATH=. .venv/bin/python - <<'PY'
from model_lab.rlm.grading import grade, grade_answer
cases = [
    ("niah_kb_001", "353", "the answer is 353"),
    ("policy_kb_001", "compliant", "this is non-compliant"),
    ("agg_kb_001", "7", "the count is 17"),
    ("contradict_kb_001", "no contradiction", "no contradiction found"),
]
for tid, exp, resp in cases:
    assert grade_answer(tid, "q", exp, resp) == grade(exp, resp), tid
print("non-realism parity OK")
PY
```
Expected: `non-realism parity OK`.

- [ ] **Step 3: Commit (if any test-only fixes were needed)**

```bash
git add -A && git commit -m "test: full sweep for hybrid realism grading" || echo "nothing to commit"
```

---

## Task 9 (operational, not code): re-grade the KB realism pool with the judge

**Files:** none (operational; produces no code change). Run only when the 26B is the loaded model.

This realizes the payoff but is gated on `trajectories/results/run_results.json` containing the KB results. `src/model_lab/rlm/generate.py` writes `run_results.json` only at the end of a run; `score_results.py` grades that file. If `run_results.json` does not hold all 351 KB tasks, regenerating/merging it is a prerequisite and is out of scope for this plan (spec "Out of scope").

- [ ] **Step 1: Ensure the 26B is loaded** (it is, as of 2026-06-01; otherwise `make_judge_fn` loads it).

Run: `ps -eo cmd | grep '[l]lama-server' | grep -v models-preset | grep -o 'alias [^ ]*'`
Expected: `alias google/gemma-4-26b-a4b`.

- [ ] **Step 2: Dry-run the judge pass to see the realism delta**

Run: `PYTHONPATH=. .venv/bin/python -m model_lab.eval.score_results --dry-run`
Expected: realism bucket climbs from the strict ~51% toward ~90%; `trajectories/judge_cache.json` is written with the residual verdicts.

- [ ] **Step 3: Write back when satisfied**

Run: `PYTHONPATH=. .venv/bin/python -m model_lab.eval.score_results`
Expected: `Wrote trajectories/results/run_results.json`. The SFT pool (`src/model_lab/rlm/convert_to_sft.py`) now includes the recovered realism trajectories.

---

## Self-Review notes

- **Spec coverage:** `grade_answer` (Task 3) = the category-aware entry point; `normalize_match` (Task 1); cache (Task 2, cache-first ordering in Task 3); judge wiring with confirmed CoT knob (Task 4); three gate sites wired (Tasks 5-7, with the gen=deterministic / score_results=judge split from the spec's resolved open item); offline degradation (Task 3 tests); testing (Tasks 1-4, 8); `convert_to_sft` untouched; `grading_judge`/its test untouched. Operational re-grade (Task 9) matches spec "Out of scope" caveat for `run_results.json`.
- **Placeholders:** none; every code step shows full code. (Task 4 Step 3 includes an explicit correction of one dead line - apply the corrected two-line form.)
- **Type consistency:** `judge_fn(query, expected, answer) -> bool|None` is the single signature used by `grade_answer` (Task 3), produced by `make_judge_fn` (Task 4), and faked identically in tests; `grade_answer(task_id, query, expected, response, judge_fn=None, cache_path=...)` signature is identical at all three call sites (Tasks 5-7).
