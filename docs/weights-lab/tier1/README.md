# Tier 1

Tier 1 measures whether a candidate GGUF keeps stock hcq8's accuracy on reasoning, coding, instruction following, tool calls and long context. `src/model_lab/weights_lab/tier1/` runs it; `src/model_lab/weights_lab/README.md` has the commands. This directory holds the grader checks and the smoke run on stock. Full tier-1 runs and the A/A noise floor come later.

## Suites

| Suite | Harness | Smoke | Full | Score | Effort |
| --- | --- | --- | --- | --- | --- |
| LiveCodeBench v6 | EvalScope `live_code_bench` | 3 hard items (3744, arc195_b, abc400_e) | every item dated 2024-08-01 or later | execution, all tests pass | xhigh |
| GPQA Diamond | EvalScope `gpqa_diamond` | 3 | 198 | exact letter | high |
| MMLU-Pro | EvalScope `mmlu_pro` | 1 each of math, law, history | first 25 of each of 14 subjects (350) | exact letter A-J, zero-shot | high |
| IFBench | EvalScope generates, upstream IFBench grades | keys 1, 14, 17 | 300 | prompt-level loose (strict recorded) | high |
| BFCL v4 | EvalScope `bfcl_v4`, native tool calls | 1 each of simple_python, multiple, live_simple, irrelevance, multi_turn_base | 13 AST categories and 4 multi-turn categories | BFCL's AST and state checkers | high |
| MRCR | EvalScope `openai_mrcr` | 2-needle, one row each in 4k-8k, 64k-128k and 128k-256k | 2, 4 and 8 needles, 25 rows in each of 6 bins up to 256k | SequenceMatcher ratio, zero without the hash prefix | high |
| RULER | lm-eval `ruler` | niah_single_1, niah_single_2 and vt, one each at 32k, 128k and 262k | 13 tasks, 25 each, at 32k, 128k and 262k | substring recall | high |

Every multiple-choice suite generates its answer and is graded on the extracted letter. None uses log-likelihood scoring. The full tier sizes each suite at 100 or more items, so the run as a whole has well over 300.

## Sampling

Every suite samples the way the model card's thinking mode says: temperature 1.0, top_p 0.95, top_k 20, min_p 0, presence_penalty 0. The budget is 262,144 reasoning tokens plus 131,072 for the answer (393,216 max tokens). LiveCodeBench runs at `reasoning_effort` `xhigh`, every other suite at `high`.

When a prompt is long, the proxy lowers max tokens to the room left in the 282,624-token context, and the reasoning budget to that room less an answer reserve: 16,384 tokens for the short-prompt suites, 8,192 for MRCR, 1,024 for RULER. Every call records the values it was sent with, so a capped call can always be found. The full 393,216 never fits in the stock profile's context: a short prompt gets the whole 262,144-token reasoning budget and about 20,000 tokens for the answer. Exhaustion counts a generation that stopped on `length` or used its whole capped allowance.

The harness never sets the seed. The proxy derives each request's seed from the run seed, a hash of the prompt and tools, and the repeat number, so repeats of one item draw different samples and a rerun with the same run seed sends the same seeds.

## Verification at the server

- The proxy checks every request's sampler fields before forwarding it and returns 400 on any difference, so a harness that drops a field fails instead of falling back to a server default. BFCL found one: `bfcl_eval`'s OpenAI handler forwards only the temperature, so the runner sends every sampler field in `extra_body` as well.
- After each response the proxy reads `/slots` and compares what the server actually ran: temperature, top_p, top_k, min_p, presence_penalty, `n_predict` (the capped max tokens) and the seed. It checks that the samplers the profile leaves off are off (mirostat, typical_p, XTC, DRY, top-n-sigma, repeat and frequency penalties, dynamic temperature), and that top_k, top_p, min_p and temperature are in the server's sampler chain. It also checks the reasoning effort in the prompt the server rendered (`Reasoning effort is set to <effort>.`), and that the slot is the request just answered. `/slots` includes that prompt only when the server runs with `LLAMA_SERVER_SLOTS_DEBUG=1`, which the runner sets; without it every call fails the check.
- llama-server reads `reasoning_budget_tokens` per request but does not echo it, so each run starts with a probe: a prompt that needs long reasoning, sent with a 64-token budget. The probe passes when the reasoning stops within 16 tokens of the budget. Anything else stops the run: reasoning that runs past the budget, or reasoning that ends sooner and so proves nothing.
- `summary.json` reports, per suite, how many calls were verified and every distinct value sent.

## Item identity

GPQA shuffles its options with a hash of each question, the selection lists are fixed, and RULER's generators take a fixed data seed (20261210), so stock and a candidate answer the same items with the same keys. That is what makes item-level flips meaningful. The data seed is not RULER's published 42, so the haystacks are fresh; `--data-seed` draws another set, which then no longer pairs with stock. The sampling seed is separate and varies by run.

## Grader hygiene

- Generation and grading never overlap. EvalScope predicts and reviews each sample together; the driver replaces that step so generation only predicts and saves, then grading reruns from the saved predictions with `rerun_review` after the server has stopped. The grading driver cannot call the model: an item with no saved prediction stops the grade. lm-eval's RULER run saves its samples, and the driver scores them afterwards with RULER's own `process_results`.
- `check-graders` checks every grader on the smoke items: gold answers must score 100% and empty answers 0%. The gold answers are the keyed letter for GPQA and MMLU-Pro, a stock PASS trace's code for LiveCodeBench, hand-written responses for IFBench, the reference text for MRCR, the reference values for RULER, and calls built from BFCL's ground truth. On BFCL's irrelevance category an empty answer is the right one, so its 0% check submits a function call instead.
- A grader error never passes as a zero. If the grader returns no score for an item, or reports an error (LiveCodeBench returns `acc: false` with an `error` when its evaluator fails), the run stops.
- LiveCodeBench grading runs model-written code. It runs inside `bwrap` with every namespace unshared (no network), a cleared environment, a private `/tmp` and home, and only `/usr`, `/etc`, the venv, its Python, the drivers and the pinned data mounted read-only. Only the job's `work/` directory is writable, so model code could still alter that job's own predictions and scores; the runner reads the scores back without following links. Without `bwrap` the grade refuses to run.
- No tier-1 suite uses `math_verify`.

## Where the harness departs from upstream

- **IFBench.** EvalScope's vendored IFBench verifiers predate upstream's fixes, so grading calls upstream's `evaluation_lib` at the pinned commit. It passes the upstream jsonl row for each key, and runs strict before loose the way upstream's `run_eval.py` does, since loose relies on strict having dropped the unset arguments. Preparation checks that every Hugging Face row matches the upstream jsonl. The NLTK data the verifiers load is pinned by sha256.
- **LiveCodeBench.** The items come from the official `code_generation_lite` jsonl files instead of EvalScope's parquet mirror. EvalScope's date filter expects a string, but the local loader parses `contest_date` into a timestamp, so the driver converts it back.
- **GPQA.** The Hugging Face original is gated, so the data is EvalScope's ModelScope mirror, pinned by commit and sha256. It has not yet been compared row by row with the Hugging Face csv.
- **MMLU-Pro.** EvalScope defaults to 5-shot; tier 1 runs zero-shot.
- **MRCR.** Preparation bins rows by the o200k token count of the prompt (EvalScope's report bins prompt plus answer) and drops any row whose prompt tokenizes past the 262,144-token window with the Qwen4 tokenizer. EvalScope strips leading `\r\n ` from the answer before it checks the hash prefix; OpenAI's reference grader does not.
- **RULER.** lm-eval's generators download their sources at run time and always make 500 samples with seed 42. The driver loads the pinned essays, SQuAD and HotpotQA files instead, makes only as many samples as the selection uses, and seeds every generator with the data seed. It also drops RULER's `gen_prefix`, which lm-eval sends as an assistant prefill and which would skip the model's thinking. 262,144 is not one of lm-eval's default lengths and is passed through `metadata`. Repeats are one per run, and `run` refuses `--repeats` above 1 when RULER is in the suites; more RULER samples come from more runs.
- **BFCL.** As upstream does, `bfcl_eval` drops `reasoning_content` from the assistant turns it sends back in a multi-step tool loop, so the model does not see its earlier reasoning within a turn. The call log keeps the reasoning.
- **Server.** The eval server adds `--ctx-checkpoints 0` to the `serve-262k` profile. With checkpoints on, the pinned llama.cpp fork aborts with `checkpoint size mismatch` when a BFCL multi-turn request reuses part of the cached prompt with the DFlash2 drafter. Without checkpoints the hybrid model reprocesses a prompt it cannot extend. That costs prefill time and does not change the outputs.

## Pins

`src/model_lab/weights_lab/manifest.yaml` pins every dataset (`datasets`, by Hugging Face revision or URL plus size and sha256) and every harness (`harnesses`, ids starting `tier1-`): EvalScope v1.15.1, lm-evaluation-harness v0.4.13, bfcl-eval 2026.3.23, IFBench and RULER by commit, and the drivers and lock files by sha256. Tier-2 harnesses (`tier2-`) are pinned by commit ahead of use.

## Smoke run on stock

Stock Q4_K_S-hcq8 with the dflash2-q8_0-mv48k drafter, run seed 1210, one sample per item, run on 2026-12-10. Every suite ran end to end, and the server confirmed the sampler settings on all 58 calls. The reasoning-budget probe (budget 64) produced exactly 64 reasoning tokens. Three items per suite is a pipeline check, not a measurement, so these means are not accuracy estimates.

| Suite | Items | Samples | Mean | SE | Sampler checks | Rushing | Exhaustion | Tokens/solve | Wall s/solve |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lcb | 3 | 3 | 1.000 | 0.000 | 3/3 | 0.00 | 0.00 | 14548 | 20 |
| gpqa | 3 | 3 | 1.000 | 0.000 | 3/3 | 1.00 | 0.00 | 556 | 1 |
| mmlu-pro | 3 | 3 | 0.333 | 0.333 | 3/3 | 1.00 | 0.00 | 2107 | 3 |
| ifbench | 3 | 3 | 0.667 | 0.333 | 3/3 | 0.33 | 0.00 | 3636 | 6 |
| bfcl | 5 | 5 | 1.000 | 0.000 | 29/29 | 1.00 | 0.00 | 705 | 2 |
| mrcr | 3 | 3 | 1.000 | 0.000 | 3/3 | 1.00 | 0.00 | 503 | 11 |
| ruler | 9 | 9 | 1.000 | 0.000 | 9/9 | 1.00 | 0.00 | 108 | 21 |

## Files

- `grader-checks.json`: the gold and empty results for every suite.
- `smoke/`: the smoke run on stock Q4_K_S-hcq8. `report.md` is the table, `summary.json` the full summary with pins and sampler verification, and each suite directory holds `scores.jsonl` and `calls.jsonl` (the proxy's record of every call, without the reasoning text).
