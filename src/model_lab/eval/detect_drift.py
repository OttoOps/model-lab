"""
Drift detector for RLM trajectories.

Sub-call drift = a sub-RLM was handed an instruction with an EMPTY data slot,
so it replies asking for the missing text ("Please provide the text..."). Even
when the orchestrator lands the correct final answer, every drifted sub-call
means a chunk of the context was never truly analyzed - the answer was reached
on a subset of the data.

This scans raw trajectory JSONL files and classifies each by drift severity so
clean trajectories, contaminated-but-correct trajectories, and drift-dominated
failures can be routed differently in training (e.g. negative reinforcement).

Usage:
  python -m model_lab.eval.detect_drift                  # scan all, print table
  python -m model_lab.eval.detect_drift --json out.json  # also write the report
"""

import argparse
import json
import re
from pathlib import Path
from typing import Any

from model_lab.rlm.grading import grade

RAW_DIR = Path("trajectories/raw")
RESULTS_PATH = Path("trajectories/results/run_results.json")

# A worker only emits these when its `context` data slot arrived empty.
DRIFT_PATTERNS = [
    r"provide the text",
    r"haven't pasted",
    r"haven't included",
    r"didn't paste",
    r"didn't include",
    r"haven't provided",
    r"did not include",
    r"didn't provide",
    r"you haven't pasted",
    r"once you (paste|provide|share)",
    r"paste (the|your) (text|document|content)",
]
DRIFT_RE = re.compile("|".join(DRIFT_PATTERNS), re.IGNORECASE)

# Count actual delegation calls so drift can be expressed as a ratio.
SUBCALL_RE = re.compile(r"rlm_query(_batched)?\s*\(")

# Logger appends _YYYY-MM-DD_HH-MM-SS_hexhash to the task name.
SUFFIX_RE = re.compile(r"_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_[0-9a-f]+$")


def task_id_from_file(path: Path) -> str:
    return SUFFIX_RE.sub("", path.stem)


def load_correctness() -> dict[str, tuple[str, str]]:
    """Map task_id -> (response_str, expected_str) from the results file."""
    out: dict[str, tuple[str, str]] = {}
    if not RESULTS_PATH.exists():
        return out
    for r in json.load(open(RESULTS_PATH)):  # noqa: SIM115  # close errors stay non-fatal until #10
        tid = r.get("task_id")
        if not tid:
            continue
        resp = r.get("rlm_response") or r.get("error") or ""
        out[tid] = (resp, r.get("expected_answer") or "")
    return out


def scan_trajectory(path: Path) -> dict[str, Any]:
    """Parse one JSONL trajectory and tally drift signals."""
    drift_hits = 0
    subcall_calls = 0
    iterations = 0
    got_answer = False

    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("type") != "iteration":
                continue
            iterations += 1

            # Count delegation calls the orchestrator wrote this iteration.
            for cb in rec.get("code_blocks", []):
                code = cb.get("code", "") if isinstance(cb, dict) else ""
                subcall_calls += len(SUBCALL_RE.findall(code))
                # Drift surfaces in the printed stdout of sub-call results.
                result = cb.get("result", "") if isinstance(cb, dict) else ""
                stdout = ""
                if isinstance(result, dict):
                    stdout = str(result.get("stdout", ""))
                else:
                    stdout = str(result)
                drift_hits += len(DRIFT_RE.findall(stdout))

            fa = str(rec.get("final_answer", "None"))
            if fa and fa != "None":
                got_answer = True

    return {
        "iterations": iterations,
        "subcall_calls": subcall_calls,
        "drift_hits": drift_hits,
        "got_answer": got_answer,
    }


def classify(stats: dict[str, Any], response: str, expected: str) -> str:
    """Bucket a trajectory by drift severity and outcome."""
    resp_l = (response or "").strip().lower()
    is_error = resp_l.startswith("error") or "timeout" in resp_l
    # Shared grader (word-boundary + negation guard; handles compliant/non-compliant).
    correct = grade(expected, response) is True

    drift = stats["drift_hits"]
    if is_error or DRIFT_RE.search(resp_l or ""):
        return "FAILED_DRIFT" if drift else "FAILED_OTHER"
    if drift == 0:
        return "CLEAN_CORRECT" if correct else "CLEAN_WRONG"
    # Drift present but a final answer was produced -> contaminated.
    return "CONTAMINATED_CORRECT" if correct else "CONTAMINATED_WRONG"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="Write per-trajectory report to this path")
    ap.add_argument("--filter", help="Only scan task ids containing this string")
    args = ap.parse_args()

    correctness = load_correctness()
    files = sorted(RAW_DIR.glob("*.jsonl"))
    if args.filter:
        files = [f for f in files if args.filter in f.stem]

    rows = []
    for path in files:
        tid = task_id_from_file(path)
        stats = scan_trajectory(path)
        resp, exp = correctness.get(tid, ("", ""))
        bucket = classify(stats, resp, exp)
        rows.append(
            {
                "task_id": tid,
                "file": path.name,
                "iterations": stats["iterations"],
                "subcalls": stats["subcall_calls"],
                "drift_hits": stats["drift_hits"],
                "classification": bucket,
            }
        )

    # Table
    print(f"{'task_id':22s} {'iters':>5s} {'subq':>5s} {'drift':>5s}  classification")
    print("-" * 70)
    from collections import Counter

    buckets: Counter[str] = Counter()
    for r in sorted(rows, key=lambda x: (x["classification"], x["task_id"])):
        buckets[r["classification"]] += 1
        print(
            f"{r['task_id']:22s} {r['iterations']:5d} {r['subcalls']:5d} "
            f"{r['drift_hits']:5d}  {r['classification']}"
        )

    print("\n=== Summary ===")
    total = len(rows)
    for b, c in sorted(buckets.items()):
        print(f"  {b:22s} {c:3d}  ({100 * c / total:.0f}%)")
    drifted = sum(1 for r in rows if r["drift_hits"] > 0)
    print(f"\n  {drifted}/{total} trajectories show sub-call drift")

    if args.json:
        json.dump(rows, open(args.json, "w"), indent=2)  # noqa: SIM115  # close errors stay non-fatal until #10
        print(f"\nWrote per-trajectory report to {args.json}")


if __name__ == "__main__":
    main()
