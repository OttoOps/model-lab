"""
Append more synthetic instances to the reasoning task files WITHOUT disturbing existing
ones.

The make_*_tasks generators are unseeded and rewrite each file from id 000, so
regenerating with a higher count would reshuffle every instance and strand the
trajectories already produced for the current ids. Instead, this generates
`goal - have` fresh instances per type and renumbers them to continue after the
existing ids, then appends - so existing verified trajectories stay valid and
`generate.py` (via completed_task_ids) only runs the new ids.

Usage: python -m model_lab.tasks.augment_tasks [--goal 40]
"""

import argparse
import json
from pathlib import Path

from model_lab.tasks.make_reasoning_tasks import (
    make_contradiction_tasks,
    make_policy_tasks,
    make_sentiment_tasks,
)
from model_lab.tasks.make_tasks import make_multihop_tasks

TASKS_DIR = Path("tasks")

# file stem -> (generator, id prefix)
TYPES = {
    "contradiction": (make_contradiction_tasks, "contradict"),
    "multihop": (make_multihop_tasks, "multihop"),
    "policy": (make_policy_tasks, "policy"),
    "sentiment": (make_sentiment_tasks, "sentiment"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--goal", type=int, default=40, help="Target instance count per reasoning type"
    )
    ap.add_argument(
        "--types", default=None, help="Comma-separated subset of: " + ",".join(TYPES)
    )
    args = ap.parse_args()

    want = set(args.types.split(",")) if args.types else set(TYPES)
    for stem, (gen, prefix) in TYPES.items():
        if stem not in want:
            continue
        path = TASKS_DIR / f"{stem}.json"
        existing = []
        if path.exists():
            with open(path) as f:
                existing = json.load(f)
        have = len(existing)
        need = args.goal - have
        if need <= 0:
            print(f"{stem}: have {have} >= goal {args.goal}, skipping")
            continue
        new = gen(count=need)
        for k, t in enumerate(new):  # continue ids after the existing ones
            t["id"] = f"{prefix}_{have + k:03d}"
        existing.extend(new)
        with open(path, "w") as f:
            json.dump(existing, f, indent=2)
        print(
            f"{stem}: {have} -> {len(existing)} (+{need}, "
            f"new ids {prefix}_{have:03d}..{have + need - 1:03d})"
        )


if __name__ == "__main__":
    main()
