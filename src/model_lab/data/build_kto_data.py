"""Build EXPANDED, UNPAIRED KTO data for the corpus-grounding objective.

KTO (Kahneman-Tversky Optimization) consumes unpaired binary labels, not pairs.
That is the whole reason to use it here: the paired DPO builder
(build_corpus_dpo_pairs.py) only yields a pair when ONE base task has BOTH a
grounded AND a confab candidate -> 40 pairs. KTO instead uses EVERY graded
trajectory independently, unlocking the full set:

  desirable  (label=True)  : grounded_correct trajectories  (grounded via the REPL)
  undesirable(label=False) : confabulated_or_wrong trajectories (answered from prior)

Optionally folds in DEGRADATION negatives so the preference also pushes away from the
capability damage we are trying to avoid:
  - mined stutter / invalid-python turns from a degraded-model benchmark dir (--neg-dir)
  - synthetic stutter negatives injected into clean desirable completions
    (--synth-stutter N)

Output: trajectories/sft/kto_data_corpus.jsonl  -- one {prompt, completion, label} per
line, the schema trl KTOTrainer / our hand-rolled KTO loop consumes (prompt = [system,
first-user]; completion = the assistant turns).

    python -m model_lab.data.build_kto_data
    python -m model_lab.data.build_kto_data \\
        --neg-dir benchmarks/<degraded>/raw --synth-stutter 30
"""

import argparse
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import model_lab.eval.eval_degradation as ed  # noqa: E402
from model_lab.data.mine_stutter_pairs import has_stutter, synthesize_stutter  # noqa: E402
from model_lab.rlm.convert_to_dpo import (  # type: ignore[attr-defined]  # noqa: E402  # convert_to_dpo re-exports prehend's name implicitly
    RLM_SYSTEM_PROMPT,
    extract_task_id,
    load_trajectory,
    trajectory_to_turns,
)

ROOT = Path.cwd()
RAW = ROOT / "trajectories" / "raw"
RESULTS = ROOT / "trajectories" / "results" / "corpus_only_results.json"
OUT = ROOT / "trajectories" / "sft" / "kto_data_corpus.jsonl"

GROUNDED, CONFAB = "grounded_correct", "confabulated_or_wrong"


def _prompt_completion(
    turns: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    """[system, first-user] prompt + assistant-turn completion, like the DPO builder."""
    first_user = next((t for t in turns if t["role"] == "user"), None)
    if first_user is None:
        return None
    completion = [t for t in turns if t["role"] == "assistant"]
    if not completion:
        return None
    prompt = [{"role": "system", "content": RLM_SYSTEM_PROMPT}, first_user]
    return prompt, completion


def _completion_chars(completion: list[dict[str, Any]]) -> int:
    return len("\n\n".join(t["content"] for t in completion))


def build(
    results_path: Path,
    raw_dir: Path,
    max_chars: int,
    neg_dir: str | None,
    synth_stutter: int,
    prefixes: Iterable[str] = ("corpus_niah",),
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    outcome_by_tid = {
        r["task_id"]: r["outcome"]
        for r in json.load(open(results_path))  # noqa: SIM115  # close errors stay non-fatal until #7
        if r.get("task_id") and r.get("outcome")
    }
    file_by_tid: dict[str, Path] = {}
    for prefix in prefixes:
        for f in sorted(Path(raw_dir).glob(f"{prefix}_*.jsonl")):
            file_by_tid.setdefault(extract_task_id(f.name), f)

    examples: list[dict[str, Any]]
    audit: dict[str, Any]
    examples, audit = (
        [],
        {
            "grounded": 0,
            "confab": 0,
            "dropped_runaway": 0,
            "mined_stutter": 0,
            "mined_invalid": 0,
            "synth_stutter": 0,
        },
    )
    clean_desirable_turns: list[
        tuple[list[dict[str, Any]], list[dict[str, Any]]]
    ] = []  # for synthetic-stutter topup

    for tid, outcome in outcome_by_tid.items():
        if outcome not in (GROUNDED, CONFAB) or tid not in file_by_tid:
            continue
        turns = trajectory_to_turns(load_trajectory(file_by_tid[tid]))
        if not turns:
            continue
        pc = _prompt_completion(turns)
        if pc is None:
            continue
        prompt, completion = pc
        if _completion_chars(completion) > max_chars:
            audit["dropped_runaway"] += 1
            continue
        label = outcome == GROUNDED
        examples.append({"prompt": prompt, "completion": completion, "label": label})
        audit["grounded" if label else "confab"] += 1
        if label:
            clean_desirable_turns.append((prompt, completion))

    # mined degradation negatives from a degraded-model benchmark dir
    if neg_dir:
        for f in sorted(Path(neg_dir).glob("*.jsonl")):
            entries = load_trajectory(f)
            turns = trajectory_to_turns(entries)
            if not turns:
                continue
            pc = _prompt_completion(turns)
            if pc is None:
                continue
            prompt, completion = pc
            text = "\n\n".join(t["content"] for t in completion)
            stutter = has_stutter(text)
            invalid = any(
                not ed.is_syntax_valid(c)
                for t in completion
                for c in ed.extract_code_fences(t["content"])
            )
            if (stutter or invalid) and _completion_chars(completion) <= max_chars:
                examples.append(
                    {"prompt": prompt, "completion": completion, "label": False}
                )
                audit["mined_stutter"] += int(stutter)
                audit["mined_invalid"] += int(invalid and not stutter)

    # synthetic stutter negatives: corrupt clean desirable completions
    for prompt, completion in clean_desirable_turns:
        if audit["synth_stutter"] >= synth_stutter:
            break
        corrupted: list[dict[str, Any]]
        corrupted, changed = [], False
        for t in completion:
            c = synthesize_stutter(t["content"])
            if c is not None:
                corrupted.append({"role": "assistant", "content": c})
                changed = True
            else:
                corrupted.append(t)
        if changed:
            examples.append({"prompt": prompt, "completion": corrupted, "label": False})
            audit["synth_stutter"] += 1

    return examples, audit


def weight_guidance(n_des: int, n_und: int) -> dict[str, float | list[float]]:
    """Ethayarajh 2402.01306 Eq 9: lambda_D*n_D / (lambda_U*n_U) in [1, 3/2].
    With lambda_U=1 that puts lambda_D in [n_U/n_D, 1.5*n_U/n_D]; recommend
    mid-window."""
    if not (n_des and n_und):
        return {}
    lo = n_und / n_des
    return {
        "desirable_weight_window": [round(lo, 2), round(1.5 * lo, 2)],
        "recommend_desirable_weight": round(1.25 * lo, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--raw", default=str(RAW))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument(
        "--prefixes",
        nargs="+",
        default=["corpus_niah"],
        help="raw-file task-id prefixes to include (v0.5 passes "
        "corpus_niah icd10train_niah)",
    )
    ap.add_argument("--max-chars", type=int, default=20000)
    ap.add_argument(
        "--neg-dir",
        default="",
        help="degraded-model benchmark raw dir to mine "
        "stutter/invalid-python negatives from",
    )
    ap.add_argument(
        "--synth-stutter",
        type=int,
        default=0,
        help="add up to N synthetic stutter negatives from clean desirable completions",
    )
    args = ap.parse_args()

    examples, audit = build(
        Path(args.results),
        Path(args.raw),
        args.max_chars,
        args.neg_dir or None,
        args.synth_stutter,
        prefixes=tuple(args.prefixes),
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")

    n_des = sum(e["label"] for e in examples)
    n_und = len(examples) - n_des
    audit.update(
        {
            "out": args.out,
            "total": len(examples),
            "desirable": n_des,
            "undesirable": n_und,
            "ratio_des_to_und": round(n_des / n_und, 2) if n_und else None,
        }
    )
    audit.update(weight_guidance(n_des, n_und))
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
