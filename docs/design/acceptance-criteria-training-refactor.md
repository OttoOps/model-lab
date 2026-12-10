# Acceptance Criteria: RLM Training Pipeline Refactor

Reviewer checklist for verifying the refactored training pipeline correctly implements recursive RLM behavior as described in arXiv:2512.24601.

---

## MUST: Required Properties

### Recursion Depth

- [ ] `src/model_lab/rlm/generate.py` sets `max_depth >= 2` so that `rlm_query()` spawns child RLMs with their own REPL environments
- [ ] `src/model_lab/rlm/benchmark.py` sets `max_depth >= 2` to match training conditions
- [ ] Child RLMs receive the prompt as a `context` REPL variable, not as inline text in their context window
- [ ] At the deepest level (`depth >= max_depth`), sub-calls correctly fall back to plain LM completion - this is the intended leaf behavior

### System Prompt / Orchestrator Instructions

- [ ] The orchestrator prompt teaches `rlm_query()` as the primary mechanism for delegating analysis of context chunks
- [ ] The prompt explains that sub-RLMs get their own REPL and `context` variable
- [ ] The prompt distinguishes when to use `rlm_query` (chunk needs programmatic analysis) vs `llm_query` (short text that fits in context, e.g. summarizing a small result)
- [ ] The prompt does not prescribe stuffing raw context into `llm_query` prompts
- [ ] Sub-query framing guidance is neutral: "search this text" not "decode this cipher"

### Trajectory Quality

- [ ] Generated trajectories demonstrate the model using `rlm_query()` to delegate chunk processing
- [ ] In at least some trajectories, the root model slices context and dispatches sub-RLM calls via loops or list comprehensions
- [ ] Sub-RLM trajectories show the child model writing code to interact with its own `context` variable (slicing, regex, string ops)
- [ ] Trajectories for NIAH-type tasks show programmatic search behavior (regex, find, string matching) rather than reading raw text
- [ ] Correct trajectories used for SFT contain the recursive pattern, not the chunked-RAG pattern

### Benchmark Evaluation

- [ ] Benchmark runs with the same `max_depth` used during training
- [ ] NIAH tasks show improved accuracy over the 0% baseline from the max_depth=1 runs
- [ ] Aggregation accuracy remains at or above the 80% baseline
- [ ] Raw trajectory logs are saved for post-hoc analysis of model behavior

### Data Flow Integrity

- [ ] The root model's context window never contains the full prompt text - only metadata (length, prefix, type)
- [ ] `max_output_chars` or equivalent truncation is applied to REPL stdout so the model doesn't backdoor full context into its own conversation history via print statements
- [ ] Sub-RLM results flow back to the parent as strings through the REPL, not injected into the parent's message history

---

## MUST NOT: Unacceptable Properties

### Anti-Pattern: Context Stuffing

- [ ] The orchestrator prompt must NOT instruct the model to pass raw context chunks as arguments to `llm_query()`
- [ ] Training trajectories must NOT contain patterns like `llm_query(f"question\n\n{chunk}")` where `chunk` is thousands of characters of raw context
- [ ] The system prompt must NOT say "ALWAYS use llm_query(text) to analyze text"

### Anti-Pattern: Flat Depth

- [ ] `max_depth` must NOT be set to 1 in src/model_lab/rlm/generate.py or src/model_lab/rlm/benchmark.py unless there is an explicit, documented reason (e.g. a control experiment)
- [ ] `rlm_query()` must NOT silently degrade to a plain LM completion during training trajectory generation

### Anti-Pattern: Leading Sub-Queries

- [ ] The orchestrator prompt must NOT teach the model to embed hypotheses in sub-call prompts (e.g. "analyze this cipher", "decode this encoding")
- [ ] Training trajectories must NOT contain sub-calls where the parent's unverified assumption is baked into the child's prompt framing

### Anti-Pattern: Training/Eval Mismatch

- [ ] The benchmark must NOT run at a different `max_depth` than what was used during training
- [ ] The benchmark must NOT use a different system prompt philosophy than training (e.g. training with rlm_query but benchmarking in a way that prevents it)

### Regression Guards

- [ ] The refactor must NOT remove resume support from the benchmark runner
- [ ] The refactor must NOT break the existing SFT/DPO conversion pipeline (src/model_lab/rlm/convert_to_sft.py, src/model_lab/rlm/convert_to_dpo.py) - or must update them to handle the new trajectory format
- [ ] The refactor must NOT hard-code the teacher model or sub-call model - these must remain configurable via environment variables or arguments
- [ ] Existing task definitions in `tasks/` must NOT be modified unless there is a documented reason

---

## SHOULD: Strongly Recommended

- [ ] The orchestrator prompt should include a "try simple tools first" heuristic - regex/find before delegating to sub-RLMs for search tasks
- [ ] `max_depth`, `max_iterations`, and timeout values should be configurable from the command line, not just hardcoded
- [ ] A small validation run (5-10 tasks) should be performed before generating the full trajectory set to verify sub-RLMs are actually spawning
- [ ] The handoff document at `/tmp/handoff-model-lab-refactor.md` should be consulted for architectural context
- [ ] Trajectory logs should be spot-checked to confirm child RLMs are writing REPL code (not just receiving flat completions)

---

## Verification Method

To confirm recursion is working correctly, inspect a raw trajectory JSONL file from a generated run:

1. Find an iteration where the model calls `rlm_query()`
2. Verify the child RLM's trajectory (captured in metadata) shows multiple iterations with code blocks
3. Verify the child's code blocks reference a `context` variable and use programmatic operations on it
4. Verify the child does NOT receive the full chunk as inline text in its system/user message

If the child trajectory shows a single-shot LM completion with the chunk in the prompt, recursion is not working.
