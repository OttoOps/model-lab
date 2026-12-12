"""Build self-distillation DPO pairs for the corpus-NIAH grounding objective.

Unlike convert_to_dpo.py (chosen=teacher file vs rejected=student file, paired by
task_id), this pairs WITHIN ONE model's own candidates: for each base task that produced
both a grounded_correct candidate and a confabulated_or_wrong candidate, chosen = the
grounded trajectory, rejected = the confab trajectory. Same base task, same model -> the
only thing the preference teaches is "ground via the REPL instead of answering from the
parametric prior".

Source of truth for outcomes: trajectories/results/corpus_only_results.json
(per-candidate outcome). Trajectories themselves:
trajectories/raw/<task_id>_<ts>_<hash>.jsonl. Reuses convert_to_dpo's verified
trajectory_to_turns + the runaway-rejected filter so the on-disk pair schema matches
what model_lab.gemma4_unified.train_dpo consumes ({prompt, chosen, rejected} message
lists; prompt = [system, first-user-with-context]).

    .venv/bin/python -m model_lab.data.build_corpus_dpo_pairs
    # -> trajectories/sft/dpo_pairs_corpus.json
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from model_lab.rlm.convert_to_dpo import (  # type: ignore[attr-defined]  # convert_to_dpo re-exports prehend's name implicitly
    RLM_SYSTEM_PROMPT,
    _base_task_id,
    extract_task_id,
    load_trajectory,
    trajectory_to_turns,
)

ROOT = Path.cwd()
RAW = ROOT / "trajectories" / "raw"
RESULTS = ROOT / "trajectories" / "results" / "corpus_only_results.json"
OUT = ROOT / "trajectories" / "sft" / "dpo_pairs_corpus.json"

GROUNDED = "grounded_correct"
CONFAB = "confabulated_or_wrong"


def _has_final(turns: list[dict[str, Any]]) -> bool:
    return any(
        ("FINAL" in t["content"])
        or ("answer['ready']" in t["content"])
        or ('answer["ready"]' in t["content"])
        for t in turns
        if t["role"] == "assistant"
    )


def _traj_len(path: Path) -> int:
    return len(load_trajectory(path))


def build(
    results_path: Path, raw_dir: Path, max_rejected_chars: int = 20000
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    outcome_by_tid: dict[str, str] = {}
    for r in json.load(open(results_path)):  # noqa: SIM115  # close errors stay non-fatal until #7
        tid = r.get("task_id")
        if tid and r.get("outcome"):
            outcome_by_tid[tid] = r["outcome"]

    # map each corpus task_id -> its raw trajectory file (first match wins)
    file_by_tid: dict[str, Path] = {}
    for f in sorted(raw_dir.glob("corpus_niah_*.jsonl")):
        tid = extract_task_id(f.name)
        file_by_tid.setdefault(tid, f)

    # group candidate task_ids by base
    cands_by_base: defaultdict[str, dict[str, list[str]]] = defaultdict(
        lambda: {"grounded": [], "confab": []}
    )
    for tid, outcome in outcome_by_tid.items():
        if tid not in file_by_tid:
            continue
        if outcome == GROUNDED:
            cands_by_base[_base_task_id(tid)]["grounded"].append(tid)
        elif outcome == CONFAB:
            cands_by_base[_base_task_id(tid)]["confab"].append(tid)

    pairs: list[dict[str, Any]]
    dropped_runaway: list[tuple[str, int]]
    pairs, dropped_runaway, no_final = [], [], 0
    for base in sorted(cands_by_base):
        g_ids, b_ids = cands_by_base[base]["grounded"], cands_by_base[base]["confab"]
        if not g_ids or not b_ids:
            continue
        # chosen = shortest grounded trajectory (cleanest); rejected = shortest confab
        g_file = min((file_by_tid[t] for t in g_ids), key=_traj_len)
        b_file = min((file_by_tid[t] for t in b_ids), key=_traj_len)

        good_turns = trajectory_to_turns(load_trajectory(g_file))
        bad_turns = trajectory_to_turns(load_trajectory(b_file))
        if not good_turns or not bad_turns:
            continue
        if not _has_final(good_turns):
            no_final += 1
            continue

        # The corpus trajectories carry their own system turn, so good_turns[0] is
        # system, not the first user turn (unlike the teacher data convert_to_dpo's
        # build_dpo_pairs assumed). Grab the first USER turn (context) for the shared
        # DPO prompt.
        first_user = next((t for t in good_turns if t["role"] == "user"), None)
        if first_user is None:
            continue
        prompt = [{"role": "system", "content": RLM_SYSTEM_PROMPT}, first_user]
        chosen = [t for t in good_turns if t["role"] == "assistant"]
        rejected = [t for t in bad_turns if t["role"] == "assistant"]
        if not chosen or not rejected:
            continue

        rej_chars = len("\n\n".join(t["content"] for t in rejected))
        if rej_chars > max_rejected_chars:
            dropped_runaway.append((base, rej_chars))
            continue

        pairs.append(
            {"task_id": base, "prompt": prompt, "chosen": chosen, "rejected": rejected}
        )

    return pairs, {
        "bases_total": len(cands_by_base),
        "bases_with_both": sum(
            1 for b in cands_by_base.values() if b["grounded"] and b["confab"]
        ),
        "pairs": len(pairs),
        "dropped_runaway": len(dropped_runaway),
        "dropped_no_final": no_final,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--raw", default=str(RAW))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--max-rejected-chars", type=int, default=20000)
    args = ap.parse_args()

    pairs, audit = build(Path(args.results), Path(args.raw), args.max_rejected_chars)
    Path(args.out).write_text(json.dumps(pairs, indent=2))
    audit["out"] = args.out
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
