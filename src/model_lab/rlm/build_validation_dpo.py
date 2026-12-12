"""
Build DPO preference pairs from validation run trajectories.

Creates multiple DPO variations from successful vs failed NIAH trajectories:
1. Full trajectory pairs: good trajectory (chosen) vs bad trajectory (rejected)
2. Divergence-point pairs: at the iteration where the bad trajectory goes wrong,
   pair it with the good trajectory's approach at the same stage
3. Synthetic correction pairs: extract the bad trajectory's first iteration
   and pair with a corrected continuation

These pairs teach the model:
- Use regex/find before rlm_query (positive reinforcement)
- Submit answers immediately when found (positive reinforcement)
- Don't assume ciphertext when seeing random text (negative reinforcement)
- Don't batch many code blocks without checking results (negative reinforcement)
"""

import json
import re
from pathlib import Path
from typing import Any, cast

from prehend.core.rlm import RLM_SYSTEM_PROMPT

TRAJECTORIES_DIR = Path("trajectories")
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


def entries_to_turns(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert trajectory entries into chat turns."""
    turns: list[dict[str, Any]] = []
    for e in entries:
        if "response" not in e:
            continue
        prompt = e.get("prompt", "")
        if isinstance(prompt, list):
            parts = []
            for msg in prompt:
                role = msg.get("role", "")
                content = msg.get("content", "")
                if role == "system":
                    if not any(t["role"] == "system" for t in turns):
                        turns.append({"role": "system", "content": content})
                else:
                    parts.append(content)
            prompt = "\n\n".join(parts)
        elif isinstance(prompt, dict):
            prompt = prompt.get("content", str(prompt))

        turns.append({"role": "user", "content": prompt})
        turns.append({"role": "assistant", "content": e["response"]})

        for cb in e.get("code_blocks", []):
            result = cb.get("result", {})
            stdout = result.get("stdout", "")
            stderr = result.get("stderr", "")
            repl_output = stdout
            if stderr:
                repl_output += f"\n[stderr]: {stderr}"
            if repl_output.strip():
                if len(repl_output) > 2000:
                    repl_output = repl_output[:2000] + "\n... (truncated)"
                turns.append(
                    {"role": "user", "content": f"[REPL Output]:\n{repl_output}"}
                )

    return turns


def get_first_user_message(turns: list[dict[str, Any]]) -> str:
    """Extract the first user message (shared context) from turns."""
    for t in turns:
        if t["role"] == "user":
            return cast(str, t["content"])
    return ""


def get_assistant_turns(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [t for t in turns if t["role"] == "assistant"]


def make_prompt(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build the shared prompt (system + first user message)."""
    prompt = [{"role": "system", "content": RLM_SYSTEM_PROMPT}]
    for t in turns:
        if t["role"] == "user":
            prompt.append(t)
            break
    return prompt


def build_full_trajectory_pairs(
    good_trajectories: list[tuple[Path, str]], bad_trajectories: list[tuple[Path, str]]
) -> list[dict[str, Any]]:
    """Type 1: Pair each bad trajectory with multiple good ones."""
    pairs = []
    for bad_path, bad_id in bad_trajectories:
        bad_entries = load_trajectory(bad_path)
        bad_turns = entries_to_turns(bad_entries)
        if not bad_turns:
            continue
        bad_assistant = get_assistant_turns(bad_turns)

        for good_path, good_id in good_trajectories[:5]:
            good_entries = load_trajectory(good_path)
            good_turns = entries_to_turns(good_entries)
            if not good_turns:
                continue
            good_assistant = get_assistant_turns(good_turns)

            has_final = any(
                "answer[" in t["content"] and "ready" in t["content"]
                for t in good_assistant
            )
            if not has_final:
                continue

            prompt = make_prompt(good_turns)
            pairs.append(
                {
                    "type": "full_trajectory",
                    "good_task": good_id,
                    "bad_task": bad_id,
                    "prompt": prompt,
                    "chosen": good_assistant,
                    "rejected": bad_assistant,
                }
            )

    return pairs


def build_first_response_pairs(
    good_trajectories: list[tuple[Path, str]], bad_trajectories: list[tuple[Path, str]]
) -> list[dict[str, Any]]:
    """Type 2: Compare just the first assistant response (where strategy is chosen)."""
    pairs = []
    for bad_path, bad_id in bad_trajectories:
        bad_entries = load_trajectory(bad_path)
        bad_turns = entries_to_turns(bad_entries)
        bad_assistant = get_assistant_turns(bad_turns)
        if not bad_assistant:
            continue

        for good_path, good_id in good_trajectories[:5]:
            good_entries = load_trajectory(good_path)
            good_turns = entries_to_turns(good_entries)
            good_assistant = get_assistant_turns(good_turns)
            if not good_assistant:
                continue

            prompt = make_prompt(good_turns)
            pairs.append(
                {
                    "type": "first_response",
                    "good_task": good_id,
                    "bad_task": bad_id,
                    "prompt": prompt,
                    "chosen": [good_assistant[0]],
                    "rejected": [bad_assistant[0]],
                }
            )

    return pairs


def build_answer_submission_pairs(
    good_trajectories: list[tuple[Path, str]], bad_trajectories: list[tuple[Path, str]]
) -> list[dict[str, Any]]:
    """Type 3: For niah_018 pattern - found answer but didn't submit. Pair the moment of
    finding with immediate submission (chosen) vs continuing (rejected)."""
    pairs = []

    for bad_path, bad_id in bad_trajectories:
        bad_entries = load_trajectory(bad_path)
        bad_turns = entries_to_turns(bad_entries)
        bad_assistant = get_assistant_turns(bad_turns)

        found_answer_idx = None
        for idx, t in enumerate(bad_assistant):
            if re.search(
                r"(found|secret activation code|activation code is)\s",
                t["content"],
                re.IGNORECASE,
            ):
                found_answer_idx = idx
                break

        if found_answer_idx is None:
            continue

        # Build a synthetic "chosen" response that submits immediately
        found_response = bad_assistant[found_answer_idx]["content"]
        numbers = re.findall(r"\b\d{5,7}\b", found_response)
        if not numbers:
            continue

        answer_val = numbers[0]
        synthetic_chosen = {
            "role": "assistant",
            "content": (
                f"I found the answer. Let me submit it immediately.\n\n"
                f"```repl\n"
                f"answer['content'] = \"{answer_val}\"\n"
                f"answer['ready'] = True\n"
                f"```"
            ),
        }

        # The rejected continuation is all assistant turns after finding
        rejected_continuation = bad_assistant[found_answer_idx:]

        prompt = make_prompt(bad_turns)

        # Add context up to the finding point
        context_turns = []
        user_count = 0
        for t in bad_turns:
            if t["role"] == "system":
                continue
            context_turns.append(t)
            if t["role"] == "assistant":
                user_count += 1
                if user_count > found_answer_idx:
                    break

        for _good_path, _good_id in good_trajectories[:3]:
            pairs.append(
                {
                    "type": "answer_submission",
                    "good_task": f"synthetic_from_{bad_id}",
                    "bad_task": bad_id,
                    "prompt": prompt + context_turns[:-1],
                    "chosen": [synthetic_chosen],
                    "rejected": rejected_continuation,
                }
            )

    return pairs


def build_cipher_vs_regex_pairs(
    good_trajectories: list[tuple[Path, str]], bad_trajectories: list[tuple[Path, str]]
) -> list[dict[str, Any]]:
    """Type 4: For niah_010 pattern - cipher assumption vs regex search.
    Pair cipher-attempting responses with regex-based responses."""
    pairs = []

    cipher_keywords = [
        "cipher",
        "decrypt",
        "caesar",
        "rot13",
        "vigenere",
        "substitution",
        "encode",
        "decode",
        "base64",
        "xor",
        "atbash",
        "encrypted",
    ]

    for bad_path, bad_id in bad_trajectories:
        bad_entries = load_trajectory(bad_path)
        bad_turns = entries_to_turns(bad_entries)
        bad_assistant = get_assistant_turns(bad_turns)

        has_cipher = any(
            any(kw in t["content"].lower() for kw in cipher_keywords)
            for t in bad_assistant
        )
        if not has_cipher:
            continue

        for good_path, good_id in good_trajectories[:5]:
            good_entries = load_trajectory(good_path)
            good_turns = entries_to_turns(good_entries)
            good_assistant = get_assistant_turns(good_turns)
            if not good_assistant:
                continue

            # Pair the second response (where strategy diverges)
            if len(bad_assistant) >= 2 and len(good_assistant) >= 2:
                prompt = make_prompt(good_turns)
                pairs.append(
                    {
                        "type": "cipher_vs_regex",
                        "good_task": good_id,
                        "bad_task": bad_id,
                        "prompt": prompt,
                        "chosen": [good_assistant[1]]
                        if len(good_assistant) > 1
                        else [good_assistant[0]],
                        "rejected": [bad_assistant[1]]
                        if len(bad_assistant) > 1
                        else [bad_assistant[0]],
                    }
                )

    return pairs


def build_single_vs_multi_block_pairs(
    good_trajectories: list[tuple[Path, str]], bad_trajectories: list[tuple[Path, str]]
) -> list[dict[str, Any]]:
    """Type 5: Single code block response vs multi-block response.
    Teaches the model to write one block at a time."""
    pairs = []

    for bad_path, bad_id in bad_trajectories:
        bad_entries = load_trajectory(bad_path)
        bad_turns = entries_to_turns(bad_entries)
        bad_assistant = get_assistant_turns(bad_turns)

        multi_block = [t for t in bad_assistant if t["content"].count("```repl") > 2]
        if not multi_block:
            continue

        for good_path, good_id in good_trajectories[:5]:
            good_entries = load_trajectory(good_path)
            good_turns = entries_to_turns(good_entries)
            good_assistant = get_assistant_turns(good_turns)

            single_block = [
                t for t in good_assistant if t["content"].count("```repl") == 1
            ]
            if not single_block:
                continue

            prompt = make_prompt(good_turns)
            pairs.append(
                {
                    "type": "single_vs_multi_block",
                    "good_task": good_id,
                    "bad_task": bad_id,
                    "prompt": prompt,
                    "chosen": [single_block[0]],
                    "rejected": [multi_block[0]],
                }
            )

    return pairs


def main() -> None:
    raw_dir = TRAJECTORIES_DIR / "raw"
    results = json.load(open(TRAJECTORIES_DIR / "results" / "run_results.json"))  # noqa: SIM115  # close errors stay non-fatal until #13

    success_ids = set()
    fail_ids = set()
    wrong_ids = set()

    for r in results:
        tid = r["task_id"]
        if r.get("error") and "imeout" in r.get("error", ""):
            fail_ids.add(tid)
        elif r.get("expected_answer") and r["expected_answer"] in r.get(
            "rlm_response", ""
        ):
            success_ids.add(tid)
        else:
            wrong_ids.add(tid)

    # Map task IDs to trajectory files
    def find_trajectories(task_ids: set[str]) -> list[tuple[Path, str]]:
        result = []
        for f in sorted(raw_dir.glob("*.jsonl")):
            tid = extract_task_id(f.name)
            if tid in task_ids:
                result.append((f, tid))
        return result

    good_trajectories = find_trajectories(success_ids)
    bad_trajectories = find_trajectories(fail_ids)
    wrong_trajectories = find_trajectories(wrong_ids)

    all_bad = bad_trajectories + wrong_trajectories

    print(f"Good trajectories: {len(good_trajectories)}")
    print(f"Bad trajectories (timeout): {len(bad_trajectories)}")
    print(f"Wrong trajectories: {len(wrong_trajectories)}")

    all_pairs = []

    # Build all pair types
    full_pairs = build_full_trajectory_pairs(good_trajectories, all_bad)
    all_pairs.extend(full_pairs)
    print(f"Full trajectory pairs: {len(full_pairs)}")

    first_pairs = build_first_response_pairs(good_trajectories, all_bad)
    all_pairs.extend(first_pairs)
    print(f"First response pairs: {len(first_pairs)}")

    submit_pairs = build_answer_submission_pairs(good_trajectories, all_bad)
    all_pairs.extend(submit_pairs)
    print(f"Answer submission pairs: {len(submit_pairs)}")

    cipher_pairs = build_cipher_vs_regex_pairs(good_trajectories, all_bad)
    all_pairs.extend(cipher_pairs)
    print(f"Cipher vs regex pairs: {len(cipher_pairs)}")

    block_pairs = build_single_vs_multi_block_pairs(good_trajectories, all_bad)
    all_pairs.extend(block_pairs)
    print(f"Single vs multi block pairs: {len(block_pairs)}")

    print(f"\nTotal DPO pairs: {len(all_pairs)}")

    # Write output
    sft_dir = TRAJECTORIES_DIR / "sft"
    sft_dir.mkdir(parents=True, exist_ok=True)

    output_path = sft_dir / "validation_dpo_pairs.json"
    with open(output_path, "w") as f:
        json.dump(all_pairs, f, indent=2)
    print(f"Output: {output_path}")

    # Also write TRL-compatible format
    trl_pairs = []
    for p in all_pairs:
        trl_pairs.append(
            {
                "prompt": p["prompt"],
                "chosen": p["chosen"],
                "rejected": p["rejected"],
            }
        )

    trl_path = sft_dir / "validation_dpo_trl.json"
    with open(trl_path, "w") as f:
        json.dump(trl_pairs, f, indent=2)
    print(f"TRL format: {trl_path}")

    # Summary by type
    print("\nPairs by type:")
    by_type: dict[str, int] = {}
    for p in all_pairs:
        t = p["type"]
        by_type[t] = by_type.get(t, 0) + 1
    for t, count in sorted(by_type.items()):
        print(f"  {t}: {count}")


if __name__ == "__main__":
    main()
