"""
Build DPO preference pairs from good (DeepSeek) and bad (pretrained 8B) trajectories.

For each task that has both a correct DeepSeek trajectory and a failed 8B trajectory,
creates a preference pair: chosen = DeepSeek approach, rejected = 8B approach.

Output format is compatible with Unsloth/TRL DPO training:
  {
    "prompt": [system + user messages],
    "chosen": [assistant turns from correct trajectory],
    "rejected": [assistant turns from failed trajectory]
  }
"""

import json
import re
from pathlib import Path
from typing import Any

from prehend.core.rlm import RLM_SYSTEM_PROMPT as RLM_SYSTEM_PROMPT

from model_lab.rlm.grading import grade_answer

TRAJECTORIES_DIR = Path("trajectories")
BENCHMARKS_DIR = Path("benchmarks")

_CANDIDATE_RE = re.compile(r"_c\d+$")


def _base_task_id(task_id: str) -> str:
    """Strip candidate suffix (_c0, _c1, ...) to get the base task id."""
    return _CANDIDATE_RE.sub("", task_id)


def _correct_ids(results_path: Path, resp_field: str, want_correct: bool) -> set[str]:
    """Task ids whose trajectory grades correct==want_correct, via the shared grader.
    resp_field is the response key in the records ('rlm_response' for generate,
    'response' for benchmark); expected is read from 'expected_answer' or 'expected'."""
    if not results_path.exists():
        return set()
    out = set()
    for r in json.load(open(results_path)):  # noqa: SIM115  # close errors stay non-fatal until #13
        tid = r.get("task_id")
        if not tid:
            continue
        expected = r.get("expected_answer") or r.get("expected")
        resp = r.get(resp_field) or r.get("error") or ""
        # judge_fn=None: offline. On a realism normalize-miss this reads the verdict
        # cache that score_results.py populated, so it agrees with the stamped `correct`
        # instead of reverting to the deterministic ceiling.
        if (
            grade_answer(tid, r.get("query", ""), expected, resp) is True
        ) == want_correct:
            out.add(tid)
    return out


def load_trajectory(jsonl_path: Path) -> list[dict[str, Any]]:
    entries = []
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def extract_task_id(filename: str) -> str:
    return re.sub(
        r"_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_[0-9a-f]+$", "", Path(filename).stem
    )


def trajectory_to_turns(entries: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    iterations = [e for e in entries if "prompt" in e and "response" in e]
    if not iterations:
        return None

    turns = []
    for it in iterations:
        prompt = it.get("prompt", "")
        if isinstance(prompt, list):
            parts = []
            for msg in prompt:
                role = msg.get("role", "")
                content = msg.get("content", "")
                if role == "system":
                    turns.append({"role": "system", "content": content})
                else:
                    parts.append(content)
            prompt = "\n\n".join(parts)
        elif isinstance(prompt, dict):
            prompt = prompt.get("content", str(prompt))
        turns.append({"role": "user", "content": prompt})
        turns.append({"role": "assistant", "content": it.get("response", "")})

        for cb in it.get("code_blocks", []):
            result = cb.get("result", {})
            stdout = result.get("stdout", "")
            stderr = result.get("stderr", "")
            repl_output = stdout
            if stderr:
                repl_output += f"\n[stderr]: {stderr}"
            if repl_output.strip():
                if len(repl_output) > 2000:
                    repl_output = (
                        repl_output[:2000]
                        + f"\n... (truncated, {len(repl_output)} chars total)"
                    )
                turns.append(
                    {"role": "user", "content": f"[REPL Output]:\n{repl_output}"}
                )

    return turns


def build_dpo_pairs(
    good_dir: Path,
    bad_dir: Path,
    good_ok_ids: set[str] | None = None,
    bad_fail_ids: set[str] | None = None,
    max_rejected_chars: int | None = 20000,
) -> list[dict[str, Any]]:
    # chosen must be a CORRECT teacher trajectory; rejected must be an INCORRECT student
    # one. Without these filters, pairing by task_id alone mislabels student successes
    # as "rejected" and teacher failures as "chosen".
    good_by_task = {}
    for f in good_dir.glob("*.jsonl"):
        task_id = extract_task_id(f.name)
        if good_ok_ids is not None and task_id not in good_ok_ids:
            continue
        if task_id not in good_by_task:
            good_by_task[task_id] = f

    bad_by_task = {}
    for f in bad_dir.glob("*.jsonl"):
        task_id = extract_task_id(f.name)
        if bad_fail_ids is not None and task_id not in bad_fail_ids:
            continue
        if task_id not in bad_by_task:
            bad_by_task[task_id] = f

    pairs = []
    dropped_runaway = []
    matched = set(good_by_task.keys()) & set(bad_by_task.keys())

    for task_id in sorted(matched):
        good_entries = load_trajectory(good_by_task[task_id])
        bad_entries = load_trajectory(bad_by_task[task_id])

        good_turns = trajectory_to_turns(good_entries)
        bad_turns = trajectory_to_turns(bad_entries)

        if not good_turns or not bad_turns:
            continue

        # Check that good trajectory reaches a final answer. Old string-protocol
        # trajectories print a "FINAL" marker; the typed-tool orchestrator instead sets
        # answer['ready']=True.
        def _has_final(turns: list[dict[str, Any]]) -> bool:
            return any(
                ("FINAL" in t["content"])
                or ("answer['ready']" in t["content"])
                or ('answer["ready"]' in t["content"])
                for t in turns
                if t["role"] == "assistant"
            )

        if not _has_final(good_turns):
            continue

        # The prompt is the system message + first user message (shared context)
        prompt = [
            {"role": "system", "content": RLM_SYSTEM_PROMPT},
            good_turns[0],  # first user message with context
        ]

        # Chosen = all assistant turns from the good trajectory
        chosen = [t for t in good_turns if t["role"] == "assistant"]
        # Rejected = all assistant turns from the bad trajectory
        rejected = [t for t in bad_turns if t["role"] == "assistant"]

        # Drop runaway rejecteds: a student spiral (non-termination) ballooning the
        # rejected to tens of thousands of chars (~13K-30K tokens) is a useless DPO
        # negative - train_dpo.py drops any pair over --max-length (8192 tok) outright,
        # and any consumer that TRUNCATES instead keeps only the spiral's SANE early
        # iterations, teaching the model to DISPREFER reasonable reasoning. Either way
        # it never trains; filtering here keeps the on-disk pool clean for inspection.
        # Runaway is better suppressed via SFT termination data. The default cleanly
        # separates the 90 normal failures (<=20K chars) from the 8 spirals (>44K).
        if max_rejected_chars is not None:
            rej_chars = len("\n\n".join(t["content"] for t in rejected))
            if rej_chars > max_rejected_chars:
                dropped_runaway.append((task_id, rej_chars))
                continue

        pairs.append(
            {
                "task_id": task_id,
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected,
            }
        )

    if dropped_runaway:
        print(
            f"Dropped {len(dropped_runaway)} runaway-rejected pairs "
            f"(>{max_rejected_chars} chars): "
            + ", ".join(
                f"{t}({n})" for t, n in sorted(dropped_runaway, key=lambda x: -x[1])
            )
        )

    return pairs


def build_quality_pairs(
    good_dir: Path,
    good_ok_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Build DPO pairs from multi-candidate correct trajectories.

    For tasks with 2+ correct candidates, chosen = shortest trajectory,
    rejected = longest trajectory. Teaches trajectory efficiency.
    """
    from collections import defaultdict

    # Group correct trajectories by base task id
    candidates_by_task = defaultdict(list)
    for f in good_dir.glob("*.jsonl"):
        task_id = extract_task_id(f.name)
        if good_ok_ids is not None and task_id not in good_ok_ids:
            continue
        base = _base_task_id(task_id)
        entries = load_trajectory(f)
        turns = trajectory_to_turns(entries)
        if not turns:
            continue
        n_chars = sum(len(t["content"]) for t in turns if t["role"] == "assistant")
        candidates_by_task[base].append((task_id, f, turns, n_chars))

    pairs = []
    for base, cands in sorted(candidates_by_task.items()):
        if len(cands) < 2:
            continue
        cands.sort(key=lambda x: x[3])  # sort by assistant char count
        best_tid, best_f, best_turns, best_chars = cands[0]
        worst_tid, worst_f, worst_turns, worst_chars = cands[-1]

        if best_chars == worst_chars:
            continue  # identical length, no signal

        prompt = [
            {"role": "system", "content": RLM_SYSTEM_PROMPT},
            best_turns[0],  # first user message
        ]
        chosen = [t for t in best_turns if t["role"] == "assistant"]
        rejected = [t for t in worst_turns if t["role"] == "assistant"]

        pairs.append(
            {
                "task_id": base,
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected,
                "pair_type": "quality",
            }
        )

    return pairs


def convert_dpo(
    bad_dir: Path | None = None,
    good_dir: Path | None = None,
    max_rejected_chars: int | None = 20000,
    quality_pairs: bool = False,
) -> None:
    good_dir = good_dir or (TRAJECTORIES_DIR / "raw")
    bad_dir = bad_dir or (BENCHMARKS_DIR / "mit-oasys_rlm-qwen3-8b-v0.1" / "raw")

    if not bad_dir.exists():
        print(f"No benchmark trajectories at {bad_dir}")
        print(
            "Run benchmark.py first to generate the STUDENT (rejected) trajectories, "
            "e.g.:"
        )
        print(
            "  python -m model_lab.rlm.benchmark --model <student-id> --url http://localhost:1234/v1"
        )
        return

    # chosen = teacher trajectories that are CORRECT
    # (trajectories/results/run_results.json); rejected = student benchmark trajectories
    # that are INCORRECT (benchmarks/<slug>.json).
    good_ok_ids = _correct_ids(
        TRAJECTORIES_DIR / "results" / "run_results.json",
        "rlm_response",
        want_correct=True,
    )
    bad_results = bad_dir.parent.parent / f"{bad_dir.parent.name}.json"
    bad_fail_ids = _correct_ids(bad_results, "response", want_correct=False)
    print(
        f"chosen pool: {len(good_ok_ids)} correct teacher; rejected pool: "
        f"{len(bad_fail_ids)} failed student"
    )

    pairs = build_dpo_pairs(
        good_dir,
        bad_dir,
        good_ok_ids=good_ok_ids,
        bad_fail_ids=bad_fail_ids,
        max_rejected_chars=max_rejected_chars,
    )

    if quality_pairs:
        qp = build_quality_pairs(good_dir, good_ok_ids=good_ok_ids)
        print(f"Quality pairs: {len(qp)} (best-vs-worst correct trajectories)")
        pairs.extend(qp)

    sft_dir = TRAJECTORIES_DIR / "sft"
    sft_dir.mkdir(parents=True, exist_ok=True)

    output_path = sft_dir / "dpo_pairs.json"
    with open(output_path, "w") as f:
        json.dump(pairs, f, indent=2)

    print(f"Created {len(pairs)} DPO preference pairs")
    print(f"Output: {output_path}")

    # Also output in the simpler format TRL expects
    trl_pairs = []
    for p in pairs:
        trl_pairs.append(
            {
                "prompt": p["prompt"],
                "chosen": p["chosen"],
                "rejected": p["rejected"],
            }
        )

    trl_path = sft_dir / "dpo_pairs_trl.json"
    with open(trl_path, "w") as f:
        json.dump(trl_pairs, f, indent=2)
    print(f"TRL format: {trl_path}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(
        description="Build DPO pairs: chosen=teacher (good_dir), rejected=student "
        "benchmark (bad_dir)"
    )
    ap.add_argument(
        "--bad-dir",
        help="Student benchmark raw dir (rejected), e.g. benchmarks/<slug>/raw",
    )
    ap.add_argument(
        "--good-dir", help="Teacher trajectories dir (chosen); default trajectories/raw"
    )
    ap.add_argument(
        "--max-rejected-chars",
        type=int,
        default=20000,
        help="Drop pairs whose rejected trajectory exceeds this many chars (runaway "
        "spirals that would truncate to misleading negatives). 0 disables.",
    )
    ap.add_argument(
        "--quality-pairs",
        action="store_true",
        help="Also generate quality-ranked pairs from multi-trajectory candidates "
        "(chosen=shortest correct, rejected=longest correct)",
    )
    a = ap.parse_args()
    convert_dpo(
        bad_dir=Path(a.bad_dir) if a.bad_dir else None,
        good_dir=Path(a.good_dir) if a.good_dir else None,
        max_rejected_chars=a.max_rejected_chars or None,
        quality_pairs=a.quality_pairs,
    )
