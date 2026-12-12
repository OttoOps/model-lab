"""
Evaluate trajectory results against expected answers.

Marks each result as correct/incorrect so the SFT converter
can filter to only successful trajectories.
"""

import json
import sys
from pathlib import Path

TRAJECTORIES_DIR = Path("trajectories")


def normalize(text: str) -> str:
    return text.strip().lower().replace(",", "").replace(".", "")


def check_answer(response: str, expected: str) -> bool:
    """Check if the expected answer appears in the response."""
    resp = normalize(response)
    exp = normalize(expected)
    return exp in resp


def evaluate(results_path: Path) -> None:
    with open(results_path) as f:
        results = json.load(f)

    correct = 0
    incorrect = 0
    no_expected = 0

    for r in results:
        if r.get("error"):
            r["correct"] = False
            incorrect += 1
            continue

        expected = r.get("expected_answer")
        if not expected:
            no_expected += 1
            continue

        response = r.get("rlm_response", "")
        is_correct = check_answer(response, expected)
        r["correct"] = is_correct

        if is_correct:
            correct += 1
        else:
            incorrect += 1
            print(f"WRONG: {r['task_id']}")
            print(f"  Expected: {expected}")
            print(f"  Got:      {response[:200]}")
            print()

    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    total = correct + incorrect
    pct = (correct / total * 100) if total > 0 else 0
    print(f"Results: {correct}/{total} correct ({pct:.1f}%)")
    if no_expected:
        print(f"  ({no_expected} tasks had no expected answer)")
    print(f"Updated {results_path}")


if __name__ == "__main__":
    path = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else TRAJECTORIES_DIR / "results" / "run_results.json"
    )
    if not path.exists():
        print(f"No results file at {path}. Run generate.py first.")
        sys.exit(1)
    evaluate(path)
