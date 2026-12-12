# Recursive RLM Training Pipeline Refactor - Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix the training pipeline so it generates recursive RLM trajectories (max_depth=3, correct orchestrator prompt) instead of chunked-RAG anti-patterns.

**Architecture:** In-place refactor of 4 files. No new modules. Rewrite the orchestrator prompt, change max_depth defaults, add CLI flags, remove force_subcalls gating. Validate with a small trajectory generation run.

**Tech Stack:** Python, `rlm` library (installed in .venv), argparse, JSONL trajectory format.

**Spec:** `docs/design/specs/2026-05-27-recursive-rlm-refactor-design.md`
**Acceptance criteria:** `docs/design/acceptance-criteria-training-refactor.md`

---

### Task 1: Rewrite ORCHESTRATOR_PROMPT in src/model_lab/rlm/generate.py

**Files:**
- Modify: `src/model_lab/rlm/generate.py:41-63`

- [ ] **Step 1: Replace the ORCHESTRATOR_PROMPT constant**

Replace the entire `ORCHESTRATOR_PROMPT` string (lines 41-63) with:

```python
ORCHESTRATOR_PROMPT = (
    "You are an RLM (Recursive Language Model) orchestrator. You solve tasks by "
    "writing Python code in a REPL environment.\n\n"
    "Your REPL has a `context` variable containing the full input text. "
    "You NEVER see this text directly - only metadata (length, type, prefix). "
    "You must write code to interact with it programmatically.\n\n"
    "AVAILABLE FUNCTIONS:\n"
    "- rlm_query(prompt) - Delegate work to a sub-RLM that gets its own REPL "
    "with the prompt set as its `context` variable. The sub-RLM writes code to "
    "analyze its context programmatically. Use this for chunks that need "
    "programmatic analysis (searching, extracting, computing over text).\n"
    "- llm_query(prompt) - Quick LM completion for SHORT text only. Good for "
    "summarizing a small result or answering a simple question about a brief "
    "string. Do NOT pass large context chunks to this - use rlm_query instead.\n"
    "- FINAL(answer) - Return your final answer. Always print the value first "
    "to verify it.\n"
    "- SHOW_VARS() - Display all REPL variables.\n\n"
    "WORKFLOW:\n"
    "1. Check len(context) to understand the size.\n"
    "2. Try simple tools first: regex, string find, slicing. For search tasks, "
    "try re.search() or context.find() before delegating.\n"
    "3. If the context is too large for simple tools, divide it into chunks "
    "(e.g. 50000 chars each) and delegate each to rlm_query() with a neutral, "
    "factual prompt describing what to look for.\n"
    "4. Frame sub-queries neutrally: 'Search this text for X' not 'Decode this "
    "cipher' or 'Analyze this encrypted data'. Do not embed hypotheses.\n"
    "5. Aggregate results from sub-calls, then call FINAL(value).\n\n"
    "RULES:\n"
    "- NEVER print or read large portions of context directly into your "
    "conversation. Your token budget is limited.\n"
    "- NEVER pass large text chunks to llm_query(). Use rlm_query() for chunks "
    "that need analysis - it gives the sub-model its own REPL to work with.\n"
    "- NEVER embed unverified assumptions in sub-call prompts.\n\n"
    "{custom_tools_section}"
)
```

- [ ] **Step 2: Verify the prompt compiles**

Run: `python -c "from generate import ORCHESTRATOR_PROMPT; print(len(ORCHESTRATOR_PROMPT))"`
Expected: prints a number (the prompt length), no errors.

- [ ] **Step 3: Commit**

```bash
git add src/model_lab/rlm/generate.py
git commit -m "feat: rewrite orchestrator prompt to teach rlm_query delegation

Replace the chunked-RAG anti-pattern prompt that taught context stuffing
via llm_query with a prompt that teaches recursive sub-RLM delegation via
rlm_query. Includes try-simple-tools-first heuristic and neutral
sub-query framing guidance."
```

---

### Task 2: Fix max_depth and remove force_subcalls in src/model_lab/rlm/generate.py

**Files:**
- Modify: `src/model_lab/rlm/generate.py:69-97` (make_rlm function)
- Modify: `src/model_lab/rlm/generate.py:146` (run_all function signature)
- Modify: `src/model_lab/rlm/generate.py:175-176` (run_all loop body)

- [ ] **Step 1: Update make_rlm signature and body**

Change `make_rlm` (line 69) from:

```python
def make_rlm(task_name: str, verbose: bool = True, force_subcalls: bool = False, max_iterations: int = 10) -> tuple[RLM, RLMLogger]:
```

to:

```python
def make_rlm(task_name: str, verbose: bool = True, max_iterations: int = 10, max_depth: int = 3) -> tuple[RLM, RLMLogger]:
```

Then update the RLM constructor call (lines 72-95) to always use the custom prompt and max_output_chars. Change:

<!-- fmt: off -->
```python
        max_depth=1,
```
<!-- fmt: on -->
to:
<!-- fmt: off -->
```python
        max_depth=max_depth,
```
<!-- fmt: on -->

Change:
<!-- fmt: off -->
```python
        custom_system_prompt=ORCHESTRATOR_PROMPT if force_subcalls else None,
        environment_kwargs={"max_output_chars": 500} if force_subcalls else None,
```
<!-- fmt: on -->
to:
<!-- fmt: off -->
```python
        custom_system_prompt=ORCHESTRATOR_PROMPT,
        environment_kwargs={"max_output_chars": 500},
```
<!-- fmt: on -->

- [ ] **Step 2: Update run_all to remove force_subcalls**

Change `run_all` signature (line 146) from:

```python
def run_all(verbose: bool = True, force_subcalls: bool = False):
```

to:

```python
def run_all(verbose: bool = True, filter_type: str | None = None, max_depth: int = 3, max_iterations: int = 10):
```

Update `load_tasks()` call (line 151) to support filtering. Change:

<!-- fmt: off -->
```python
    tasks = load_tasks()
```
<!-- fmt: on -->

to:

<!-- fmt: off -->
```python
    tasks = load_tasks(filter_type)
```
<!-- fmt: on -->

Update `load_tasks` function (line 100) to accept and apply a filter, matching src/model_lab/rlm/benchmark.py's approach:

```python
def load_tasks(filter_type: str | None = None) -> list[dict]:
    tasks = []
    for task_file in sorted(TASKS_DIR.glob("*.json")):
        if filter_type and filter_type not in task_file.stem:
            continue
        with open(task_file) as f:
            data = json.load(f)
        if isinstance(data, list):
            for item in data:
                item.setdefault("source_file", task_file.name)
            tasks.extend(data)
        else:
            data.setdefault("source_file", task_file.name)
            tasks.append(data)
    return tasks
```

Update the make_rlm call inside run_all's loop (line 176). Change:

<!-- fmt: off -->
```python
        iters = 20 if task_id.startswith(REASONING_PREFIXES) else 10
        rlm, logger = make_rlm(task_id, verbose=verbose, force_subcalls=force_subcalls, max_iterations=iters)
```
<!-- fmt: on -->

to:

<!-- fmt: off -->
```python
        iters = max_iterations
        if max_iterations == 10 and task_id.startswith(REASONING_PREFIXES):
            iters = 20
        rlm, logger = make_rlm(task_id, verbose=verbose, max_iterations=iters, max_depth=max_depth)
```
<!-- fmt: on -->

- [ ] **Step 3: Verify make_rlm imports cleanly**

Run: `python -c "from generate import make_rlm; print('OK')"`
Expected: `OK`

- [ ] **Step 4: Commit**

```bash
git add src/model_lab/rlm/generate.py
git commit -m "fix: set max_depth=3 and always apply orchestrator prompt

Remove force_subcalls gating - the custom prompt and max_output_chars=500
are now always applied. Add max_depth parameter (default 3) and
filter_type support to run_all and load_tasks."
```

---

### Task 3: Add argparse CLI to src/model_lab/rlm/generate.py

**Files:**
- Modify: `src/model_lab/rlm/generate.py:211-214` (\_\_main\_\_ block)

- [ ] **Step 1: Replace the \_\_main\_\_ block**

Replace lines 211-214:

```python
if __name__ == "__main__":
    verbose = "--quiet" not in sys.argv
    force_subcalls = "--force-subcalls" in sys.argv
    run_all(verbose=verbose, force_subcalls=force_subcalls)
```

with:

```python
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate RLM training trajectories")
    parser.add_argument("--quiet", action="store_true", help="Suppress verbose output")
    parser.add_argument(
        "--tasks", default=None, help="Filter tasks by type: niah, agg, multihop, etc."
    )
    parser.add_argument(
        "--max-depth", type=int, default=3, help="Max recursion depth (default: 3)"
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=10,
        help="Max REPL iterations (default: 10)",
    )
    args = parser.parse_args()
    run_all(
        verbose=not args.quiet,
        filter_type=args.tasks,
        max_depth=args.max_depth,
        max_iterations=args.max_iterations,
    )
```

- [ ] **Step 2: Verify argparse works**

Run: `python -m model_lab.rlm.generate --help`
Expected output includes `--max-depth`, `--max-iterations`, `--tasks`, `--quiet` flags.

- [ ] **Step 3: Commit**

```bash
git add src/model_lab/rlm/generate.py
git commit -m "feat: add argparse CLI with --max-depth, --max-iterations, --tasks flags"
```

---

### Task 4: Add CLI flags to src/model_lab/rlm/benchmark.py

**Files:**
- Modify: `src/model_lab/rlm/benchmark.py:56` (run_benchmark signature)
- Modify: `src/model_lab/rlm/benchmark.py:94-109` (RLM constructor)
- Modify: `src/model_lab/rlm/benchmark.py:196-204` (\_\_main\_\_ block)

- [ ] **Step 1: Update run_benchmark signature**

Change line 56 from:

```python
def run_benchmark(model_name: str, base_url: str, filter_type: str | None = None, verbose: bool = True):
```

to:

```python
def run_benchmark(model_name: str, base_url: str, filter_type: str | None = None, verbose: bool = True, max_depth: int = 3, max_iterations: int = 10):
```

- [ ] **Step 2: Update the RLM constructor call**

Change the RLM instantiation inside the loop (lines 94-109). Change:

<!-- fmt: off -->
```python
            max_iterations=10,
            max_depth=1,
```
<!-- fmt: on -->

to:

<!-- fmt: off -->
```python
            max_iterations=max_iterations,
            max_depth=max_depth,
```
<!-- fmt: on -->

- [ ] **Step 3: Update argparse in \_\_main\_\_**

Add two arguments to the existing parser (after line 202):

<!-- fmt: off -->
```python
    parser.add_argument("--max-depth", type=int, default=3, help="Max recursion depth (default: 3)")
    parser.add_argument("--max-iterations", type=int, default=10, help="Max REPL iterations (default: 10)")
```
<!-- fmt: on -->

Update the `run_benchmark` call (line 204). Change:

<!-- fmt: off -->
```python
    run_benchmark(args.model, args.url, args.tasks, verbose=not args.quiet)
```
<!-- fmt: on -->

to:

<!-- fmt: off -->
```python
    run_benchmark(args.model, args.url, args.tasks, verbose=not args.quiet, max_depth=args.max_depth, max_iterations=args.max_iterations)
```
<!-- fmt: on -->

- [ ] **Step 4: Verify argparse works**

Run: `python -m model_lab.rlm.benchmark --help`
Expected output includes `--max-depth` and `--max-iterations` flags alongside existing flags.

- [ ] **Step 5: Commit**

```bash
git add src/model_lab/rlm/benchmark.py
git commit -m "fix: set max_depth=3 default and add --max-depth/--max-iterations CLI flags"
```

---

### Task 5: Update src/model_lab/rlm/main.py to forward new args

**Files:**
- Modify: `src/model_lab/rlm/main.py:1-15` (docstring)
- Modify: `src/model_lab/rlm/main.py:35-39` (generate branch)
- Modify: `src/model_lab/rlm/main.py:58-71` (benchmark branch)
- Modify: `src/model_lab/rlm/main.py:73-91` (all branch)

- [ ] **Step 1: Update the docstring**

Replace lines 1-15 with:

```python
"""
RLM Trainer - full pipeline entry point.

Usage:
    python -m model_lab.rlm.main tasks            - Generate synthetic long-context tasks
    python -m model_lab.rlm.main reasoning-tasks  - Generate tasks requiring llm_query() sub-calls
    python -m model_lab.rlm.main generate         - Run teacher model on tasks, collect trajectories
    python -m model_lab.rlm.main generate --tasks niah  - Generate for specific task type only
    python -m model_lab.rlm.main evaluate         - Score results against expected answers
    python -m model_lab.rlm.main convert          - Convert correct trajectories to SFT format
    python -m model_lab.rlm.main fix              - Fix up 8B model trajectories for SFT
    python -m model_lab.rlm.main dpo              - Build DPO preference pairs from good/bad trajectories
    python -m model_lab.rlm.main benchmark --model MODEL --url URL  - Benchmark a model on the task set
    python -m model_lab.rlm.main all              - Run the full pipeline
"""
```

- [ ] **Step 2: Update generate branch**

Replace lines 35-39:

<!-- fmt: off -->
```python
    elif cmd == "generate":
        from model_lab.rlm.generate import run_all
        quiet = "--quiet" in sys.argv
        force_subcalls = "--force-subcalls" in sys.argv
        run_all(verbose=not quiet, force_subcalls=force_subcalls)
```
<!-- fmt: on -->

with:

<!-- fmt: off -->
```python
    elif cmd == "generate":
        import argparse
        from model_lab.rlm.generate import run_all
        parser = argparse.ArgumentParser()
        parser.add_argument("--quiet", action="store_true")
        parser.add_argument("--tasks", default=None)
        parser.add_argument("--max-depth", type=int, default=3)
        parser.add_argument("--max-iterations", type=int, default=10)
        args = parser.parse_args(sys.argv[2:])
        run_all(
            verbose=not args.quiet,
            filter_type=args.tasks,
            max_depth=args.max_depth,
            max_iterations=args.max_iterations,
        )
```
<!-- fmt: on -->

- [ ] **Step 3: Update benchmark branch**

Replace lines 58-71:

<!-- fmt: off -->
```python
    elif cmd == "benchmark":
        from model_lab.rlm.benchmark import run_benchmark
        model = url = task_filter = None
        for i, arg in enumerate(sys.argv[2:], 2):
            if arg == "--model" and i + 1 < len(sys.argv):
                model = sys.argv[i + 1]
            if arg == "--url" and i + 1 < len(sys.argv):
                url = sys.argv[i + 1]
            if arg == "--tasks" and i + 1 < len(sys.argv):
                task_filter = sys.argv[i + 1]
        if not model or not url:
            print("Usage: python -m model_lab.rlm.main benchmark --model MODEL --url URL [--tasks TYPE]")
            sys.exit(1)
        run_benchmark(model, url, task_filter)
```
<!-- fmt: on -->

with:

<!-- fmt: off -->
```python
    elif cmd == "benchmark":
        import argparse
        from model_lab.rlm.benchmark import run_benchmark
        parser = argparse.ArgumentParser()
        parser.add_argument("--model", required=True)
        parser.add_argument("--url", required=True)
        parser.add_argument("--tasks", default=None)
        parser.add_argument("--quiet", action="store_true")
        parser.add_argument("--max-depth", type=int, default=3)
        parser.add_argument("--max-iterations", type=int, default=10)
        args = parser.parse_args(sys.argv[2:])
        run_benchmark(args.model, args.url, args.tasks, verbose=not args.quiet, max_depth=args.max_depth, max_iterations=args.max_iterations)
```
<!-- fmt: on -->

- [ ] **Step 4: Update all branch**

Replace lines 83-84:

<!-- fmt: off -->
```python
        print("\n=== Step 2: Generate trajectories ===")
        run_all(verbose=True)
```
<!-- fmt: on -->

with:

<!-- fmt: off -->
```python
        print("\n=== Step 2: Generate trajectories ===")
        run_all(verbose=True, max_depth=3)
```
<!-- fmt: on -->

- [ ] **Step 5: Verify src/model_lab/rlm/main.py syntax**

Run: `python -c "import main; print('OK')"`
Expected: `OK`

- [ ] **Step 6: Commit**

```bash
git add src/model_lab/rlm/main.py
git commit -m "refactor: update src/model_lab/rlm/main.py to forward new CLI args to generate/benchmark"
```

---

### Task 6: Update src/model_lab/rlm/fix_trajectories.py has_subcalls check

**Files:**
- Modify: `src/model_lab/rlm/fix_trajectories.py:49-50`

- [ ] **Step 1: Update has_subcalls function**

Change line 49-50 from:

```python
def has_subcalls(entries: list[dict]) -> bool:
    return any("llm_query" in e.get("response", "") for e in entries if "response" in e)
```

to:

```python
def has_subcalls(entries: list[dict]) -> bool:
    return any(
        "llm_query" in e.get("response", "") or "rlm_query" in e.get("response", "")
        for e in entries
        if "response" in e
    )
```

- [ ] **Step 2: Also update the error-skip check in fix_trajectory**

Line 84 skips error iterations only if they don't contain `llm_query`. Update to also check `rlm_query`. Change:

<!-- fmt: off -->
```python
        if "Error code: 400" in response and "llm_query" not in response:
```
<!-- fmt: on -->

to:

<!-- fmt: off -->
```python
        if "Error code: 400" in response and "llm_query" not in response and "rlm_query" not in response:
```
<!-- fmt: on -->

- [ ] **Step 3: Verify syntax**

Run: `python -c "from fix_trajectories import has_subcalls; print('OK')"`
Expected: `OK`

- [ ] **Step 4: Commit**

```bash
git add src/model_lab/rlm/fix_trajectories.py
git commit -m "fix: detect rlm_query sub-calls in src/model_lab/rlm/fix_trajectories.py"
```

---

### Task 7: Validation run - generate trajectories on small subset

**Files:**
- None (execution task, no code changes)

**Prerequisites:** Tasks 1-6 committed. DeepInfra API key configured in `.env` or `.env.secrets`. Local llama-server running with Qwen3.5-9B at `LOCAL_LLM_BASE_URL`.

- [ ] **Step 1: Verify environment is configured**

Run: `python -c "from generate import DEEPINFRA_API_KEY, LOCAL_LLM_BASE_URL; print(f'API key: {\"set\" if DEEPINFRA_API_KEY else \"MISSING\"}'); print(f'LLM URL: {LOCAL_LLM_BASE_URL}')"`
Expected: API key is set, LLM URL shows a valid endpoint.

- [ ] **Step 2: Clear any previous validation trajectories**

If there are existing trajectories from the old max_depth=1 runs, move them aside so the validation starts fresh:

```bash
# Only if trajectories/raw/ has old files
mv trajectories/raw trajectories/raw_old_depth1 2>/dev/null || true
mkdir -p trajectories/raw trajectories/results
```

- [ ] **Step 3: Run trajectory generation on NIAH tasks only**

Run: `python -m model_lab.rlm.generate --tasks niah --max-depth 3 --max-iterations 10`

This processes all 20 NIAH tasks. Monitor output for:
- Evidence of `rlm_query` calls in verbose output
- Tasks completing (not all timing out)
- Sub-RLM spawning messages (if the rlm library prints them)

If the first few tasks are timing out or showing no recursion, stop (`Ctrl+C`) and inspect before burning API credits on all 20.

- [ ] **Step 4: Run trajectory generation on a few aggregation tasks**

Run: `python -m model_lab.rlm.generate --tasks agg --max-depth 3 --max-iterations 10`

Monitor for regression - aggregation tasks should still complete successfully.

- [ ] **Step 5: Commit validation state**

No code to commit, but note the validation was run. Results are in gitignored directories.

---

### Task 8: Validate trajectory JSONL structure

**Files:**
- None (inspection task, no code changes)

- [ ] **Step 1: Find a NIAH trajectory that completed**

```bash
ls -la trajectories/raw/niah_*.jsonl | head -5
```

Pick one that has a non-trivial file size (> 1KB).

- [ ] **Step 2: Inspect for rlm_query calls**

```bash
# Check if any iteration response contains rlm_query
python3 -c "
import json, sys
from pathlib import Path

for f in sorted(Path('trajectories/raw').glob('niah_*.jsonl'))[:3]:
    entries = [json.loads(l) for l in open(f) if l.strip()]
    has_rlm = any('rlm_query' in e.get('response','') for e in entries if 'response' in e)
    has_llm_stuff = any('llm_query' in e.get('response','') and '+ chunk' in e.get('response','') or 'llm_query' in e.get('response','') and '+ piece' in e.get('response','') for e in entries if 'response' in e)
    iters = sum(1 for e in entries if 'response' in e)
    print(f'{f.name}: {iters} iterations, rlm_query={has_rlm}, llm_stuffing={has_llm_stuff}')
"
```

Expected:
- `rlm_query=True` for at least some trajectories
- `llm_stuffing=False` for all (no context chunks passed to llm_query)

- [ ] **Step 3: Verify child RLM trajectories (acceptance criteria verification method)**

```bash
# Detailed inspection of one trajectory
python3 -c "
import json
from pathlib import Path

f = next(Path('trajectories/raw').glob('niah_000*.jsonl'))
entries = [json.loads(l) for l in open(f) if l.strip()]

for i, e in enumerate(entries):
    if 'response' not in e:
        continue
    resp = e['response']
    if 'rlm_query' in resp:
        print(f'=== Iteration {i}: root calls rlm_query ===')
        # Show the rlm_query call (first 500 chars of response)
        print(resp[:500])
        print()
        # Check code block results for sub-RLM output
        for cb in e.get('code_blocks', []):
            stdout = cb.get('result', {}).get('stdout', '')
            print(f'  REPL stdout ({len(stdout)} chars): {stdout[:200]}')
        print()
"
```

Verify:
1. Root model calls `rlm_query()` with a neutral prompt (no leading hypotheses)
2. Code block results show sub-RLM returned a string result
3. The sub-RLM prompt does NOT contain large inline text chunks

- [ ] **Step 4: Verify root context window doesn't contain full prompt text**

```bash
# Check the first iteration's prompt - should have metadata, not full context
python3 -c "
import json
from pathlib import Path

f = next(Path('trajectories/raw').glob('niah_000*.jsonl'))
entries = [json.loads(l) for l in open(f) if l.strip()]

for e in entries:
    if 'prompt' not in e or 'response' not in e:
        continue
    prompt = e['prompt']
    if isinstance(prompt, list):
        for msg in prompt:
            content = msg.get('content', '')
            print(f'  role={msg.get(\"role\")}, length={len(content)}, preview={content[:150]}')
    elif isinstance(prompt, str):
        print(f'  prompt length={len(prompt)}, preview={prompt[:150]}')
    break
"
```

Expected: The prompt contains metadata about the context (length, type, prefix) but NOT the full 500K+ character context text.

---

### Task 9: Verify SFT converter handles new trajectories

**Files:**
- None (verification task, no code changes)

- [ ] **Step 1: Run SFT conversion on validation trajectories**

Run: `python -m model_lab.rlm.convert_to_sft`

Expected output: Converts N trajectories, skips some (those without FINAL answers). No crashes.

- [ ] **Step 2: Spot-check the SFT output**

```bash
python3 -c "
import json
from pathlib import Path

sft = json.load(open('trajectories/sft/training_data.json'))
print(f'{len(sft)} conversations converted')

if sft:
    conv = sft[0]
    print(f'\nFirst conversation ({conv[\"source\"]}):')
    for turn in conv['conversations'][:6]:
        role = turn['role']
        content = turn['content'][:120]
        print(f'  {role}: {content}')
"
```

Verify:
- Conversations have system/user/assistant turns
- No crashes from unexpected trajectory structure
- System turn uses the library's `RLM_SYSTEM_PROMPT` (not our custom `ORCHESTRATOR_PROMPT`)

- [ ] **Step 3: Document validation results**

If all checks pass, the refactor is validated. Note the results for the future full-generation session.

If any check fails, the specific failure tells you what to fix:
- No `rlm_query` in trajectories -> prompt issue or max_depth not taking effect
- `llm_stuffing=True` -> prompt still teaches the anti-pattern
- Root context contains full text -> RLM library issue (not our bug)
- SFT converter crashes -> trajectory format changed in a way the converter can't handle
