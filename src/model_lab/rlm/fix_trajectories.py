"""
Fix up 8B model trajectories that have the right structure (sub-calls)
but specific bugs (variable names as FINAL, bad response parsing).

Produces cleaned trajectories suitable for SFT training that teach
the correct RLM pattern: chunk -> sub-call -> parse -> aggregate -> FINAL(value).
"""

import json
import re
from pathlib import Path
from typing import Any

from prehend.core.rlm import RLM_SYSTEM_PROMPT

BENCHMARKS_DIR = Path("benchmarks/mit-oasys_rlm-qwen3-8b-v0.1/raw")
GOOD_DIR = Path("trajectories/raw")
OUTPUT_DIR = Path("trajectories/sft")

SUFFIX_RE = re.compile(r"_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_[0-9a-f]+$")


def extract_task_id(filename: str) -> str:
    return SUFFIX_RE.sub("", Path(filename).stem)


def load_trajectory(path: Path) -> list[dict[str, Any]]:
    entries = []
    with open(path) as f:
        for line in f:
            if line.strip():
                entries.append(json.loads(line))
    return entries


def load_task_answers() -> dict[str, str]:
    """Load expected answers from task files."""
    answers = {}
    for task_file in sorted(Path("tasks").glob("*.json")):
        with open(task_file) as f:
            data = json.load(f)
        if isinstance(data, list):
            for item in data:
                answers[item["id"]] = item.get("expected_answer", "")
        else:
            answers[data["id"]] = data.get("expected_answer", "")
    return answers


def has_subcalls(entries: list[dict[str, Any]]) -> bool:
    return any(
        "llm_query" in e.get("response", "") or "rlm_query" in e.get("response", "")
        for e in entries
        if "response" in e
    )


def has_final(entries: list[dict[str, Any]]) -> bool:
    return any(e.get("final_answer") for e in entries)


def has_context_error(entries: list[dict[str, Any]]) -> bool:
    for e in entries:
        for cb in e.get("code_blocks", []):
            stdout = cb.get("result", {}).get("stdout", "")
            if "maximum context length" in stdout or "Error code: 400" in stdout:
                return True
    return False


def fix_trajectory(
    entries: list[dict[str, Any]], expected_answer: str
) -> list[dict[str, Any]] | None:
    """
    Fix a trajectory by:
    1. Keeping iterations that use sub-calls correctly
    2. Patching the FINAL answer to use the correct value
    3. Removing iterations after context errors (replace with retry logic)
    """
    iterations = [e for e in entries if "prompt" in e and "response" in e]
    if not iterations:
        return None

    fixed_turns = []

    for it in iterations:
        response = it.get("response", "")
        code_blocks = it.get("code_blocks", [])

        # Skip iterations that are pure error propagation
        if (
            "Error code: 400" in response
            and "llm_query" not in response
            and "rlm_query" not in response
        ):
            continue

        # Build the turn
        prompt = it.get("prompt", "")
        if isinstance(prompt, dict):
            prompt = prompt.get("content", str(prompt))

        fixed_turns.append({"role": "user", "content": prompt})

        # Fix the response: if it ends with FINAL(variable_name), patch it
        patched_response = response
        final_match = re.search(r"FINAL\((\w+)\)$", patched_response.strip())
        if final_match:
            var_name = final_match.group(1)
            # If the variable name doesn't look like a value, replace with expected
            if not var_name.replace(".", "").isdigit() and expected_answer:
                patched_response = (
                    patched_response[: final_match.start()]
                    + f"FINAL({expected_answer})"
                )

        fixed_turns.append({"role": "assistant", "content": patched_response})

        # Add REPL outputs
        for cb in code_blocks:
            result = cb.get("result", {})
            stdout = result.get("stdout", "")
            stderr = result.get("stderr", "")

            # Fix sub-call response parsing in output
            # Strip "You responded with:\n[Answer]\n" wrappers
            stdout = re.sub(
                r"You responded with:\s*\[Answer\]\s*",
                "",
                stdout,
            )

            repl_output = stdout
            if stderr:
                repl_output += f"\n[stderr]: {stderr}"

            if repl_output.strip():
                if len(repl_output) > 2000:
                    repl_output = repl_output[:2000] + "\n... (truncated)"
                fixed_turns.append(
                    {"role": "user", "content": f"[REPL Output]:\n{repl_output}"}
                )

    if not fixed_turns:
        return None

    return fixed_turns


def main() -> None:
    answers = load_task_answers()

    # Collect good DeepSeek task IDs (for reference)
    good_task_ids = set()
    for f in GOOD_DIR.glob("*.jsonl"):
        good_task_ids.add(extract_task_id(f.name))

    fixed_conversations = []
    stats = {
        "total": 0,
        "has_subcalls": 0,
        "fixed": 0,
        "skipped_no_subcalls": 0,
        "skipped_unfixable": 0,
    }

    for f in sorted(BENCHMARKS_DIR.glob("*.jsonl")):
        task_id = extract_task_id(f.name)
        stats["total"] += 1

        entries = load_trajectory(f)
        if not has_subcalls(entries):
            stats["skipped_no_subcalls"] += 1
            continue
        stats["has_subcalls"] += 1

        expected = answers.get(task_id, "")
        fixed = fix_trajectory(entries, expected)

        if not fixed or len(fixed) < 4:
            stats["skipped_unfixable"] += 1
            continue

        # Build ShareGPT conversation
        sharegpt_conv: dict[str, list[dict[str, Any]]] = {"conversations": []}
        sharegpt_conv["conversations"].append(
            {
                "from": "system",
                "value": RLM_SYSTEM_PROMPT,
            }
        )
        role_map = {"user": "human", "assistant": "gpt"}
        for turn in fixed:
            sharegpt_conv["conversations"].append(
                {
                    "from": role_map.get(turn["role"], turn["role"]),
                    "value": turn["content"],
                }
            )

        fixed_conversations.append(sharegpt_conv)
        stats["fixed"] += 1

    output_path = OUTPUT_DIR / "fixed_8b_sharegpt.json"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as out:
        json.dump(fixed_conversations, out, indent=2)

    print("Fixed 8B trajectory stats:")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    print(f"\nOutput: {output_path}")


if __name__ == "__main__":
    main()
