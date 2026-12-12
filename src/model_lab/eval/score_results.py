"""
Backfill `correct` on trajectory results using the shared grader.

run_task historically wrote `correct: None`, which made convert_to_sft's
verified-correct filter a no-op (it silently included every trajectory, good or bad).
This re-grades run_results.json with grading.grade, dedups by task_id (keeping the
latest run), and writes the result back so SFT conversion trains only on
verified-correct trajectories.

Usage: python -m model_lab.eval.score_results [--dry-run]
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from model_lab.rlm.grading import grade_answer

RESULTS_PATH = Path("trajectories/results/run_results.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dry-run", action="store_true", help="Report without writing back"
    )
    ap.add_argument(
        "--no-judge",
        action="store_true",
        help="Skip the 26B judge pass; realism graded by deterministic normalize only",
    )
    args = ap.parse_args()

    if not RESULTS_PATH.exists():
        print(f"No results file at {RESULTS_PATH}")
        return

    results = json.load(open(RESULTS_PATH))  # noqa: SIM115  # close errors stay non-fatal until #10

    # Dedup by task_id, keeping the latest entry (results are appended in run order).
    by_id: dict[str, dict[str, Any]] = {}
    for r in results:
        tid = r.get("task_id")
        if tid:
            by_id[tid] = r

    judge_fn = None
    if not args.no_judge and any(t.startswith("realism_") for t in by_id):
        from model_lab.rlm.judge_client import make_judge_fn

        print("Loading 26B judge for realism (cold load ~150s)...")
        judge_fn = make_judge_fn()

    graded = []
    buckets: Counter[tuple[str, bool | None]] = Counter()
    for tid in sorted(by_id):
        r = by_id[tid]
        resp = r.get("rlm_response") or r.get("error") or ""
        r["correct"] = grade_answer(
            tid, r.get("query", ""), r.get("expected_answer"), resp, judge_fn=judge_fn
        )
        graded.append(r)
        typ = tid.rsplit("_", 1)[0] if "_" in tid else tid
        buckets[(typ, r["correct"])] += 1

    print(f"Deduped {len(results)} -> {len(graded)} unique task_ids")
    types = sorted({t for t, _ in buckets})
    for typ in types:
        ok = buckets[(typ, True)]
        wrong = buckets[(typ, False)]
        none = buckets[(typ, None)]
        total = ok + wrong + none
        print(
            f"  {typ:12s} {ok}/{total} correct"
            + (f"  ({none} ungraded)" if none else "")
        )
    total_ok = sum(v for (_, c), v in buckets.items() if c is True)
    print(f"TOTAL verified-correct: {total_ok}/{len(graded)}")

    if args.dry_run:
        print("(dry run, not written)")
        return
    json.dump(graded, open(RESULTS_PATH, "w"), indent=2)  # noqa: SIM115  # close errors stay non-fatal until #10
    print(f"Wrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
