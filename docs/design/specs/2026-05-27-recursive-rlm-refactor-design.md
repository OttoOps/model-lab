# Design: Recursive RLM Training Pipeline Refactor

**Date:** 2026-05-27
**Scope:** Code changes + validation run (full trajectory regeneration and benchmarking deferred)
**Approach:** In-place refactor of existing files (no new modules)

---

## Problem

The training pipeline teaches the opposite of the RLM paper (arXiv:2512.24601). Three compounding errors:

1. `max_depth=1` in `src/model_lab/rlm/generate.py` and `src/model_lab/rlm/benchmark.py` - `rlm_query()` degrades to plain LM completion
2. `ORCHESTRATOR_PROMPT` teaches context-stuffing via `llm_query` - the exact anti-pattern RLMs avoid
3. All existing trajectories demonstrate chunked-RAG, not recursive sub-RLM behavior

Result: NIAH accuracy 0%, model tries crypto decryption instead of `re.search()`.

## Design Decisions

- **max_depth=3** - Root (depth=0) spawns children (depth=1) that can spawn grandchildren (depth=2). Depth=3 falls back to plain LM.
- **Teach both rlm_query and llm_query** - Prompt distinguishes when to use each: `rlm_query` for chunks needing programmatic analysis, `llm_query` for short text (summaries, parsing small results). Matches acceptance criteria.
- **CLI flags** for `--max-depth` and `--max-iterations` on both `src/model_lab/rlm/generate.py` and `src/model_lab/rlm/benchmark.py`.
- **Structured output (Outlines)** noted as future enhancement - doesn't fit cleanly into RLM library's internal call chain without forking. Recursion fix is the urgent priority.

---

## Section 1: src/model_lab/rlm/generate.py

### ORCHESTRATOR_PROMPT rewrite

Replace the current prompt (lines 41-63) that teaches `llm_query` context-stuffing. The new prompt must:

- Teach `rlm_query(prompt)` as the primary delegation tool - sub-RLMs get their own REPL with `context` variable
- Teach `llm_query(prompt)` as lightweight tool for short text only - explicitly warn against passing large chunks
- Include "try simple tools first" heuristic - regex/find before spawning sub-RLMs for search tasks
- Frame sub-queries neutrally ("search this text for X") not with leading hypotheses ("decode this cipher")
- Keep the `{custom_tools_section}` placeholder

### max_depth default

`make_rlm()` line 87: change `max_depth=1` to `max_depth=3`.

### CLI flags

Replace manual `sys.argv` parsing with `argparse`. Add:
- `--max-depth` (default 3)
- `--max-iterations` (default 10)
- `--quiet`
- `--tasks` (filter by task type, for consistency with src/model_lab/rlm/benchmark.py)

### make_rlm signature

Add `max_depth` parameter so CLI value flows through.

### force_subcalls removal

The custom prompt and `max_output_chars=500` should always be applied - they're the correct behavior, not an override. Remove `force_subcalls` gating. `max_output_chars=500` prevents the model from printing full context into its conversation history.

---

## Section 2: src/model_lab/rlm/benchmark.py

### max_depth default

Line 104: change `max_depth=1` to `max_depth=3`.

### CLI flags

Add to existing argparse:
- `--max-depth` (default 3)
- `--max-iterations` (default 10)

Pass through to RLM constructor.

### No prompt changes

Benchmark uses the RLM library's default `RLM_SYSTEM_PROMPT` (no `custom_system_prompt`). This is correct - the fine-tuned model should use the prompt it was trained with (the library's built-in).

---

## Section 3: SFT/DPO Pipeline Compatibility

### src/model_lab/rlm/convert_to_sft.py - No changes expected

Iterates JSONL entries looking for `prompt`/`response` pairs. Child RLM trajectories at `max_depth>1` are captured in the logger's metadata, not as top-level entries in the parent's JSONL. Converter should work as-is. Verify during validation run.

### src/model_lab/rlm/convert_to_dpo.py - No changes expected

Same iteration-based parsing logic. Unaffected by deeper recursion.

### src/model_lab/rlm/fix_trajectories.py - Minor update

`has_subcalls()` only checks for `llm_query` in responses. Update to also check for `rlm_query`. Low priority since it operates on old benchmark data.

### System prompt in training data

Both converters import `RLM_SYSTEM_PROMPT` from the library for the system turn. This is the library's default, not our custom `ORCHESTRATOR_PROMPT`. Correct behavior - the model will see the library's default prompt at inference time. No change needed.

---

## Section 4: Validation Run

### Task selection

Pick 5-6 tasks exercising recursion:
- 2-3 NIAH tasks (failed at 0% under max_depth=1, need programmatic search)
- 2-3 aggregation tasks (80% baseline, regression check)

### Execution

Run trajectory generation on the subset with `--max-depth 3` and the new prompt. Use the new `--tasks` flag to filter.

### JSONL Inspection (acceptance criteria verification method)

1. Find an iteration where the root model calls `rlm_query()`
2. Verify child RLM trajectory shows multiple iterations with code blocks
3. Verify child's code references `context` variable with programmatic ops (regex, slicing, find)
4. Verify child does NOT receive full chunk as inline text in system/user message

### Anti-pattern absence check

- No `llm_query(f"question\n\n{chunk}")` with large chunks
- No leading hypotheses in sub-query framing
- Sub-RLM results flow back as strings through REPL stdout

### SFT converter check

Run `src/model_lab/rlm/convert_to_sft.py` on validation trajectories. Spot-check training data format handles the new trajectory structure.

---

## Future Enhancement: Structured Output (Outlines)

The RLM library's OpenAI client (`rlm/clients/openai.py`) makes raw `chat.completions.create()` calls with no `response_format` support. Outlines could guarantee valid FINAL() calls and structured code blocks, solving the brittle returns problem noted by the paper authors.

Integration options (for later):
- Wrap the OpenAI client with Outlines' `from_openai()` - requires RLM library changes
- Add `response_format` passthrough to RLM's backend kwargs
- Define FINAL as a structured tool call instead of text pattern
- Use llama-server's GBNF grammar support for local model inference

This should be a separate effort after the recursion fix is validated.

---

## Files Changed

| File | Change |
|------|--------|
| `src/model_lab/rlm/generate.py` | Prompt rewrite, max_depth=3, argparse, remove force_subcalls gating |
| `src/model_lab/rlm/benchmark.py` | max_depth=3, add --max-depth/--max-iterations flags |
| `src/model_lab/rlm/main.py` | Update generate/benchmark branches to forward new argparse args |
| `src/model_lab/rlm/fix_trajectories.py` | Update `has_subcalls()` to check for `rlm_query` (minor) |

## Files Verified (no changes expected)

| File | Verification |
|------|-------------|
| `src/model_lab/rlm/convert_to_sft.py` | JSONL parsing handles deeper trajectories |
| `src/model_lab/rlm/convert_to_dpo.py` | Turn extraction unaffected |
| `src/model_lab/rlm/evaluate.py` | Answer checking unaffected |
| `src/model_lab/rlm/main.py` | (moved to changed files) |
