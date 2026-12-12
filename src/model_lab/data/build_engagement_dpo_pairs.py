"""Build first-turn engagement DPO pairs (v0.5).

Targets the never-retrieves failure class at its decision point:
chosen   = the FIRST assistant turn of a grounded-correct trajectory that goes on to
           retrieve (turn immediately followed by a [REPL Output] turn);
rejected = the FIRST assistant turn of a same-base NO-ENGAGEMENT trajectory (zero REPL
           outputs; the model answered or refused blind).
Cross-trajectory -> LOW-CHES -> plain DPO (no span mask); source="engagement" routes the
loss in train_dpo. ONE pair per base task (topic diversity over pair multiplicity),
deterministic candidate choice (lowest _c index first).

    .venv/bin/python -m model_lab.data.build_engagement_dpo_pairs \
        --results trajectories/results/run_results.json \
        --prefixes corpus_niah icd10train_niah
"""

import argparse
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from model_lab.data.confab_spans import is_repl_output
from model_lab.data.engagement_turns import first_engaged_turn, is_no_engagement

ROOT = Path.cwd()
from model_lab.data.build_corrected_kto import canonical_system, sha  # noqa: E402
from model_lab.rlm.convert_to_dpo import (  # noqa: E402
    _base_task_id,
    extract_task_id,
    load_trajectory,
    trajectory_to_turns,
)

OUT = ROOT / "trajectories" / "sft" / "dpo_pairs_engagement.json"
NEGATIVE_OUTCOMES = ("confabulated_or_wrong", "honest_refusal")


def build(
    results_path: Path,
    raw_dir: Path,
    prefixes: Iterable[str],
    canon: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    canon = canonical_system() if canon is None else canon
    outcome = {
        r["task_id"]: r["outcome"]
        for r in json.load(open(results_path))  # noqa: SIM115  # close errors stay non-fatal until #7
        if r.get("task_id") and r.get("outcome")
    }
    files: dict[str, Path] = {}
    for prefix in prefixes:
        for f in sorted(Path(raw_dir).glob(f"{prefix}_*.jsonl")):
            files.setdefault(extract_task_id(f.name), f)

    by_base: dict[str, list[tuple[str, Path]]] = {}
    for tid, f in files.items():
        by_base.setdefault(_base_task_id(tid), []).append((tid, f))

    pairs: list[dict[str, Any]] = []
    audit: dict[str, Any] = {
        "dropped_no_positive": 0,
        "dropped_no_negative": 0,
        "dropped_no_first_user": 0,
    }
    chosen_turn: dict[str, Any] | None
    rejected_turn: dict[str, Any] | None
    first_user: dict[str, Any] | None
    for base, cands in sorted(by_base.items()):
        chosen_turn = rejected_turn = first_user = None
        for tid, f in sorted(cands):  # deterministic: lowest _c first
            turns = trajectory_to_turns(load_trajectory(f))
            if not turns:
                continue
            fu = next(
                (t for t in turns if t["role"] == "user" and not is_repl_output(t)),
                None,
            )
            flow = [t for t in turns if t["role"] == "assistant" or is_repl_output(t)]
            if chosen_turn is None and outcome.get(tid) == "grounded_correct":
                et = first_engaged_turn(flow)
                if et is not None and fu is not None:
                    chosen_turn, first_user = et, fu
            if (
                rejected_turn is None
                and outcome.get(tid) in NEGATIVE_OUTCOMES
                and is_no_engagement(turns)
            ):
                ft = next((t for t in flow if t["role"] == "assistant"), None)
                if ft is not None:
                    rejected_turn = ft
        if chosen_turn is None:
            audit["dropped_no_positive"] += 1
            continue
        if rejected_turn is None:
            audit["dropped_no_negative"] += 1
            continue
        if first_user is None:
            audit["dropped_no_first_user"] += 1
            continue
        pairs.append(
            {
                "task_id": base,
                "prompt": [{"role": "system", "content": canon}, first_user],
                "chosen": [chosen_turn],
                "rejected": [rejected_turn],
                "source": "engagement",
            }
        )
    audit.update(
        {
            "pairs": len(pairs),
            "distinct_contexts": len({p["prompt"][1]["content"][:200] for p in pairs}),
            "placeholder": sum(
                "{custom_tools_section}" in p["prompt"][0]["content"] for p in pairs
            ),
            "consistent_with_canon": all(
                sha(p["prompt"][0]["content"]) == sha(canon) for p in pairs
            ),
        }
    )
    return pairs, audit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--results", default=str(ROOT / "trajectories/results/run_results.json")
    )
    ap.add_argument("--raw", default=str(ROOT / "trajectories/raw"))
    ap.add_argument("--prefixes", nargs="+", default=["corpus_niah", "icd10train_niah"])
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    pairs, audit = build(Path(args.results), Path(args.raw), args.prefixes)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(pairs, indent=2))
    audit["out"] = args.out
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
