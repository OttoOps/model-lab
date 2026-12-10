# SRLM Training Pipeline Transition Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Transition the training data pipeline to use SRLM strategy: multi-trajectory generation with best-of-K selection for SFT, quality-ranked DPO pairs, and confidence elicitation in orchestrator prompts.

**Architecture:** src/model_lab/rlm/generate.py gains `--candidates N` to produce N trajectories per task (saved as separate JSONL files with candidate index suffix). src/model_lab/rlm/convert_to_sft.py ranks candidates by (correctness, trace_length) and picks the best per task. src/model_lab/rlm/convert_to_dpo.py gains an intra-quality mode that pairs best-correct vs worst-correct trajectories. Orchestrator prompts get a confidence elicitation suffix appended.

**Tech Stack:** Python 3.12, existing generate/convert/grading pipeline

---

## Task 1: Multi-trajectory generation in src/model_lab/rlm/generate.py

Add `--candidates N` flag. For each task, run N times. Each candidate trajectory gets its own JSONL file with a `_cN` suffix (e.g., `niah_001_c0_2026-...jsonl`, `niah_001_c1_2026-...jsonl`). The results file records all candidates with their candidate index.

**Files:**
- Modify: `src/model_lab/rlm/generate.py`

### Changes

1. Add `--candidates` CLI arg (default 1, backward-compatible).
2. In `run_all()`, wrap the per-task block in a `for ci in range(candidates):` loop.
3. Each candidate uses a unique task name: `f"{task_id}_c{ci}"` so the logger writes separate JSONL files.
4. `completed_task_ids()` must recognize candidate suffixes - a task is "done" only when all N candidates exist.
5. Results entries get a `"candidate"` field.
6. After all candidates for a task, print a summary line showing how many were correct.

---

## Task 2: Confidence elicitation suffix in orchestrator prompts

Append a confidence instruction to ORCHESTRATOR_PROMPT, COMPREHENSION_PROMPT, MULTIHOP_PROMPT, and COMPREHENSION_NOSUB_PROMPT so every step includes a parseable confidence score.

**Files:**
- Modify: `src/model_lab/rlm/generate.py`

### Changes

Add a constant:
```python
CONFIDENCE_SUFFIX = (
    "\n\nCONFIDENCE REPORTING (required at end of EVERY response):\n"
    "After your code block or reasoning, report your confidence in this "
    "step's correctness on one line:\n"
    '{"confidence": N}\n'
    "where N is 0-100. Be precise and honest - 100 means certain, "
    "50 means guessing. This MUST appear after every response."
)
```

In `make_rlm()`, if a `confidence` flag is True, append CONFIDENCE_SUFFIX to the orchestrator prompt before passing it to the RLM constructor.

Add `--confidence` flag to CLI (default False). Pass through to `run_all()` and `make_rlm()`.

---

## Task 3: Best-of-K selection in src/model_lab/rlm/convert_to_sft.py

When multiple candidate trajectories exist per task, rank them and use only the best for SFT data.

**Files:**
- Modify: `src/model_lab/rlm/convert_to_sft.py`

### Changes

1. When scanning `trajectories/raw/*.jsonl`, group files by base task_id (strip `_cN` suffix and timestamp).
2. For each task_id with multiple candidates, rank by:
   - Correctness (correct > incorrect) from run_results.json
   - Trace length (shorter > longer, measured by JSONL file size or iteration count)
3. Pick the rank-1 candidate's trajectory for SFT conversion.
4. Print stats: "N tasks with multiple candidates, selected best-of-K for M".

---

## Task 4: Quality-ranked DPO pairs from multi-trajectory data

Add an intra-quality DPO mode: within correct teacher trajectories, pair best-quality vs worst-quality.

**Files:**
- Modify: `src/model_lab/rlm/convert_to_dpo.py`

### Changes

1. Add `--quality-pairs` flag (default False).
2. When enabled, for tasks with multiple correct candidates: chosen = shortest correct trajectory, rejected = longest correct trajectory (trace-length quality signal).
3. These quality pairs are ADDED to the existing correct-vs-incorrect pairs, not replacing them.
4. Quality pairs teach the model about trajectory efficiency, not just answer correctness.

---

## Unresolved questions

1. **Temperature for multi-trajectory in src/model_lab/rlm/generate.py**: Should candidates use different temperatures? The teacher llama-server defaults to temp=0. We'd need to explicitly set temperature > 0 for diverse candidates. Options: (a) pass `--temperature 0.7` to src/model_lab/rlm/generate.py and inject into TEACHER env vars, (b) alternate temp=0 for candidate 0 and temp=0.7 for candidates 1+.

2. **Cost**: K=4 candidates means 4x the teacher compute per task. With ~350 tasks and 600s timeout each, that's ~16 hours at K=4 vs ~4 hours at K=1. Manageable but worth noting.

3. **Candidate count per task type**: Some tasks (NIAH) are deterministic at temp=0 - multiple candidates would be identical. Could vary K by task type: K=1 for NIAH, K=4 for comprehension/multihop.
