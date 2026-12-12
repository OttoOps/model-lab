# Realism grading: hybrid normalize + CoT judge

Date: 2026-06-01
Branch: `feat/kb-grounded-retrain`
Status: design approved, pending spec review

## Problem

The KB teacher trajectory run (Task 12) is complete: 351/351 raws in `trajectories/raw/`.
Strict grading (`grading.grade`, exact phrase-in-head match) scores most categories 82-100% but
realism only 51% (36/71). Inspection shows the realism failures are overwhelmingly a GRADING
ARTIFACT, not teacher error: realism has free-text expected answers, and `grade()` requires the
expected phrase to appear verbatim in the response head. Correct answers fail on:

- numeric/unit format: expected `"90 days"` vs answer `"90"`; `"3 units"` vs `"3"`
- number words: expected `"Nine visits"` vs `"nine"`
- trailing punctuation / case: `"A one-week (rolling 7-day) window."` vs the same without the period
- correct paraphrase of a long sentence: realism_demo_062, 064, 070 (semantic match, not lexical)

A normalized-containment re-grade puts realism at ~59/71 (~83%); the residual ~6-8 are correct
paraphrases that only a semantic judge can confirm. True teacher quality is ~85-90%+ across all
categories, in line with the rest.

This matters because the **pool gate is `grading.grade`**, not just the smoke script:

- `src/model_lab/rlm/generate.py:330` stamps `correct` on each result at generation time.
- `src/model_lab/eval/score_results.py:47` backfills `correct`.
- `src/model_lab/rlm/convert_to_dpo.py:40` filters chosen/rejected.
- `src/model_lab/rlm/convert_to_sft.py` reads the stamped `correct` field (no direct grade call).

So strict realism grading silently discards ~23 correct realism trajectories from the SFT/DPO
training pool. `src/model_lab/rlm/grading_judge.py` (LLM judge) was built and unit-tested for exactly this free-form
case but was never wired into the pipeline (only its test references it).

## Goal

Recover the correct-but-strict-fail realism trajectories for the training pool by grading realism
(free-text) with a relaxed, semantically-aware path, while keeping exact-match for the numeric/label
categories where it is correct. No behavior change for non-realism tasks.

## Approach: hybrid (deterministic normalize, then CoT judge on residual)

A single category-aware entry point, `grade_answer(task_id, query, expected, response)`, that the
three gate sites call instead of bare `grade()`:

- **Non-realism** (`task_id` does not start with `realism_`): delegate to existing `grade()`
  unchanged. Exact-match is correct for numbers and labels (`grade` already guards the
  `7`-inside-`17` and `compliant`/`non-compliant` traps).
- **realism_\***: hybrid
  1. **Deterministic normalized match** first (offline, fast, no model): lowercase, strip
     punctuation, canonicalize number words 0-10 to digits, collapse whitespace, then bidirectional
     containment (expected-core in answer or answer in expected-core). Pass -> `True`, no model call.
  2. **LLM judge on the residual only** (~12 cases): `grading_judge.judge(query, expected, answer,
     complete_fn)` against the 26B with chain-of-thought enabled. Verdict cached.

### Judge wiring (confirmed empirically 2026-06-01)

The judge calls `google/gemma-4-26b-a4b` (the model `src/model_lab/rlm/grading_judge.py` documents) on
`localhost:8080` with:

<!-- fmt: off -->
```python
extra_body={"chat_template_kwargs": {"enable_thinking": True}}
max_tokens=2048
temperature=0
```
<!-- fmt: on -->

Confirmed by probe on realism_demo_062's paraphrase case:

- The knob `chat_template_kwargs.enable_thinking` is accepted (same knob `src/model_lab/rlm/mapreduce.py:82`
  uses with `False`; the rlm fork plumbs it via `default_extra_body`).
- With thinking ON, the 26B's CoT lands in a SEPARATE `reasoning_content` channel (1014 chars on the
  probe); the `content` field is the clean `VERDICT: YES`. CoT does NOT pollute content.
- `parse_verdict(content)` returns the correct bool. completion_tokens 254, finish=stop -> the 2048
  budget comfortably holds reasoning + verdict (the gemma "thinking shares max_tokens" hazard from
  `reference_gemma-thinking-token-budget` is covered by the generous cap).

Consequences for the design:

- **No change to `JUDGE_INSTRUCTIONS` or `tests/test_grading_judge.py`.** The existing
  "Reply exactly 'VERDICT: YES' or 'VERDICT: NO'" prompt works as-is with thinking on, because
  reasoning is out-of-band. `parse_verdict` already takes the LAST verdict, so even if a verdict
  string ever leaked inline it would still parse.
- `complete_fn` returns `message.content` (the clean verdict line).
- The 26B must be loaded before a judge call fires (`--models-max 1` evicts the dpo). The grading
  pass does `POST /models/load {"model":"google/gemma-4-26b-a4b"}` and waits for HTTP 200 (~150s
  cold load) before invoking the judge.

### Verdict cache

To keep the pool gate stable across re-runs (and skip recompute / the cold model-load cost), judge
verdicts are cached. Key: a hash of `(task_id, expected, answer)`. Store as JSON at
`trajectories/judge_cache.json` (under the gitignored `trajectories/`). On a judge call: look up the
key; on miss, call the judge and write the verdict back. temp 0 already makes the judge effectively
deterministic; the cache guarantees stability and avoids reloading the 26B on every
`score_results.py` run.

### Degradation (offline safety)

`src/model_lab/rlm/convert_to_dpo.py` and `score_results.py` are currently fully offline. The hybrid preserves that for
the common case (the deterministic layer needs no model) and degrades gracefully when the judge
endpoint is unreachable: if a judge call is needed but the endpoint errors / times out / the 26B will
not load, log a warning and fall back to the deterministic result for that answer (never crash). The
run then sits at the ~83% deterministic ceiling for realism instead of ~90%+, and a later run with
the endpoint up upgrades the residuals (cache fills in).

## Components

- `src/model_lab/rlm/grading.py`
  - keep `grade()` as-is.
  - add `normalize_match(expected, answer) -> bool` (the deterministic realism layer).
  - add `grade_answer(task_id, query, expected, response, judge_fn=None) -> bool | None`.
    `judge_fn` is an injectable `complete_fn`-style callable so the function stays unit-testable
    offline; when `None` and a judge is needed, fall back to the deterministic result (degradation).
- `src/model_lab/rlm/grading_judge.py`: unchanged logic. (Prompt and verdict parsing already correct.)
- a small judge-client builder (location TBD in the plan: likely a helper in `src/model_lab/rlm/grading.py` or a new
  `src/model_lab/rlm/judge_client.py`) that constructs the 26B `complete_fn` with the confirmed extra_body/max_tokens,
  ensures the 26B is loaded, and wraps the verdict cache.
- `src/model_lab/rlm/generate.py:330`, `src/model_lab/eval/score_results.py:47`, `src/model_lab/rlm/convert_to_dpo.py:40`: call `grade_answer(...)`.
  All three have `task_id`, `expected`, `response`, and `query` in scope.
- `src/model_lab/rlm/convert_to_sft.py`: unchanged (reads stamped `correct`).

## Data flow

```
result/record (task_id, query, expected_answer, response)
  -> grade_answer(task_id, query, expected, response, judge_fn)
       task_id not realism_*  -> grade(expected, response)                 [exact]
       task_id realism_*      -> normalize_match(expected, response)       [offline]
                                   pass -> True
                                   fail -> judge cache lookup (cache-FIRST)
                                             hit                       -> cached verdict
                                             miss + judge_fn available -> judge_fn (26B, CoT) -> cache -> verdict
                                             miss + judge_fn None/down  -> normalize_match result (False) + warn
```

Cache-first ordering matters: `score_results.py` runs the judge pass (judge_fn set) and fills the
cache; `src/model_lab/rlm/convert_to_dpo.py` then runs offline (judge_fn None) but still reads the cached verdicts on a
normalize miss, so it agrees with the stamped `correct` instead of reverting to the deterministic
ceiling. A normalize miss with an empty cache and no judge_fn is the only case that returns the
deterministic `False`.

## Error handling

- Judge endpoint unreachable / 503 won't clear / timeout: catch, warn, return deterministic result.
- Judge returns unparseable text (`parse_verdict` -> None): treat as not-confirmed, return
  deterministic result, warn (do not cache a None).
- Missing `query` on a record (older benchmark records): the judge prompt still functions with an
  empty question; normalize layer is unaffected.

## Testing

- `grade_answer`: numeric/label tasks still exact-match (regression: `agg_*`, `niah_*`, `policy_*`,
  `sentiment_*`, `contradict_*`, `multihop_*` unchanged vs `grade()`).
- `normalize_match`: the format/number-word/punctuation cases pass; a genuinely wrong answer
  (realism_demo_032 URL, realism_demo_014 bbox JSON) does NOT pass.
- realism paraphrase routed to judge: with an injected fake `judge_fn` returning a canned verdict,
  confirm `grade_answer` consults it only on normalize miss and honors its bool.
- cache: a second `grade_answer` call with the same key does not invoke `judge_fn` again.
- degradation: `judge_fn=None` on a normalize-miss returns the deterministic `False` and does not
  raise.
- `grading_judge` parse/prompt tests: unchanged, still green.

## Out of scope

- Re-grading the existing 351 raws is an operational follow-up (run `score_results.py` over the KB
  results with the 26B loaded), not part of this code change.
- No change to the numeric/label grading semantics.
- No new judge model bake-off; the 26B is the designed judge.

## Open items for the plan

- Exact home of the judge-client builder + cache (helper in `src/model_lab/rlm/grading.py` vs new `src/model_lab/rlm/judge_client.py`).
- Whether `src/model_lab/rlm/generate.py` should run the judge inline at generation time (slower gen, needs 26B loaded
  during gen) or stamp deterministic-only at gen time and let `score_results.py` do the judge pass
  afterward. Leaning: gen stamps deterministic (keeps gen on the dpo, no mid-run model swap);
  `score_results.py` runs the judge pass with the 26B. This keeps one model loaded per phase.
