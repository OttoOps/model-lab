"""
Convert RLM trajectory JSONL logs into SFT chat-turn format for Unsloth Studio.

The RLM harness is STATELESS: at every orchestration step it rebuilds the entire
running transcript into the prompt and makes a fresh call shaped as:

  system: orchestrator system prompt
  user:   context metadata + step prompt (which already re-embeds all prior
          code blocks and REPL outputs)
  -> assistant: the next code block (or final answer)

So the faithful SFT unit is ONE (system, user, assistant) example PER STEP - exactly
the message list the model sees at inference - not one stitched mega-conversation.
Stitching trajectories duplicated the system prompt every step and re-embedded each
REPL output quadratically, and produced consecutive same-role turns that the Gemma
chat template rejects. Emitting per-step triples avoids all of that and matches the
inference distribution the orchestrator is actually called with.
"""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

TRAJECTORIES_DIR = Path("trajectories")

_CANDIDATE_RE = re.compile(r"_c\d+$")


def _base_task_id(task_id: str) -> str:
    """Strip _cN candidate suffix to get the base task id."""
    return _CANDIDATE_RE.sub("", task_id)


def load_trajectory(jsonl_path: Path) -> list[dict[str, Any]]:
    entries = []
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def _normalize_prompt(prompt: object) -> tuple[str, str]:
    """Split a harness prompt (list of role messages) into (system, user).

    The harness sends one system message plus one or more user messages. Gemma's
    chat template requires strict alternation, so consecutive user messages are
    merged into a single user turn. Phantom turns are never added.
    """
    system_parts: list[str] = []
    user_parts: list[str] = []

    if isinstance(prompt, list):
        for msg in prompt:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if not content:
                continue
            if role == "system":
                system_parts.append(content)
            else:
                user_parts.append(content)
    elif isinstance(prompt, dict):
        user_parts.append(prompt.get("content", str(prompt)))
    else:
        user_parts.append(str(prompt))

    return "\n\n".join(system_parts), "\n\n".join(user_parts)


def trajectory_to_examples(
    entries: list[dict[str, Any]],
) -> list[list[dict[str, Any]]]:
    """Convert a trajectory's JSONL entries into one SFT example per step.

    Each example is the exact (system, user, assistant) message list the stateless
    orchestrator is called with at that step. Returns [] for trajectories with no
    usable iterations.
    """
    if not entries:
        return []

    iterations = [
        e
        for e in entries
        if "prompt" in e and "response" in e and "root_model" not in e
    ]

    examples: list[list[dict[str, Any]]] = []
    for it in iterations:
        response = it.get("response", "")
        if not response:
            continue
        system, user = _normalize_prompt(it.get("prompt", ""))
        if not user:
            continue
        turns = []
        if system:
            turns.append({"role": "system", "content": system})
        turns.append({"role": "user", "content": user})
        turns.append({"role": "assistant", "content": response})
        examples.append(turns)

    return examples


def convert_all(results_path: Path | None = None) -> None:
    raw_dir = TRAJECTORIES_DIR / "raw"
    sft_dir = TRAJECTORIES_DIR / "sft"
    sft_dir.mkdir(parents=True, exist_ok=True)

    # Load results to filter for correct trajectories
    correct_task_ids = set()
    if results_path and results_path.exists():
        with open(results_path) as f:
            results = json.load(f)
        for r in results:
            if r.get("correct") is True:
                correct_task_ids.add(r.get("task_id"))
        print(f"Filtering to {len(correct_task_ids)} verified-correct trajectories")

    all_conversations: list[dict[str, Any]] = []
    skipped = 0
    trajectories_used = 0

    # Group candidates by base task id for best-of-K selection
    candidates_by_task: dict[str, list[tuple[Path, list[dict[str, Any]], int]]] = (
        defaultdict(list)
    )
    for jsonl_file in sorted(raw_dir.glob("*.jsonl")):
        task_id = jsonl_file.stem.split("_202")[0]  # strip timestamp
        if correct_task_ids and task_id not in correct_task_ids:
            skipped += 1
            continue

        entries = load_trajectory(jsonl_file)
        if not entries:
            skipped += 1
            continue

        n_iterations = len(
            [
                e
                for e in entries
                if "prompt" in e and "response" in e and "root_model" not in e
            ]
        )
        base = _base_task_id(task_id)
        candidates_by_task[base].append((jsonl_file, entries, n_iterations))

    # Select best candidate per task (shortest trace among correct)
    multi_candidate_tasks = 0
    for _base, cands in candidates_by_task.items():
        if len(cands) > 1:
            multi_candidate_tasks += 1
            cands.sort(key=lambda x: x[2])  # sort by iteration count ascending
        best_file, best_entries, best_iters = cands[0]

        examples = trajectory_to_examples(best_entries)
        if not examples:
            skipped += 1
            continue

        trajectories_used += 1
        for i, turns in enumerate(examples):
            all_conversations.append(
                {
                    "source": best_file.name,
                    "step": i,
                    "conversations": turns,
                }
            )

    # Write in Unsloth's expected format (list of conversation objects)
    output_path = sft_dir / "training_data.json"
    with open(output_path, "w") as f:
        json.dump(all_conversations, f, indent=2)

    print(
        f"Converted {trajectories_used} trajectories -> {len(all_conversations)} "
        f"per-step examples ({skipped} trajectories skipped)"
    )
    if multi_candidate_tasks:
        print(
            f"Best-of-K selection: {multi_candidate_tasks} tasks with multiple "
            f"candidates, selected shortest trace for each"
        )
    print(f"Output: {output_path}")

    # Also write in ShareGPT format (common for Unsloth)
    sharegpt = []
    for conv in all_conversations:
        sharegpt_conv: dict[str, list[dict[str, Any]]] = {"conversations": []}
        for turn in conv["conversations"]:
            role_map = {"system": "system", "user": "human", "assistant": "gpt"}
            sharegpt_conv["conversations"].append(
                {
                    "from": role_map.get(turn["role"], turn["role"]),
                    "value": turn["content"],
                }
            )
        sharegpt.append(sharegpt_conv)

    sharegpt_path = sft_dir / "training_data_sharegpt.json"
    with open(sharegpt_path, "w") as f:
        json.dump(sharegpt, f, indent=2)
    print(f"ShareGPT format: {sharegpt_path}")


if __name__ == "__main__":
    results_path = None
    if len(sys.argv) > 1:
        results_path = Path(sys.argv[1])

    results_default = TRAJECTORIES_DIR / "results" / "run_results.json"
    if results_path is None and results_default.exists():
        results_path = results_default

    convert_all(results_path)
