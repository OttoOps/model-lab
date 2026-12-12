"""Build the frozen pilot ask subset for a scaffold-loop campaign.

Stratified, deterministic draw from the full kb_ask_eval ask set
(asks file schema: [{question, gold_ids, covered, ...}]).
--pin substrings force-include known-flaky asks before the seeded sample
fills the remaining covered/uncovered quotas. Prints the sha256 the campaign
driver records in its freeze manifest.
"""

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any


def build_subset(
    asks: list[dict[str, Any]],
    n_covered: int,
    n_uncovered: int,
    seed: int,
    pins: list[str],
) -> list[dict[str, Any]]:
    picked, remaining = [], []
    for a in sorted(asks, key=lambda a: a["question"]):
        if any(p.lower() in a["question"].lower() for p in pins):
            picked.append(a)
        else:
            remaining.append(a)
    rng = random.Random(seed)
    for covered, quota in ((True, n_covered), (False, n_uncovered)):
        have = sum(1 for a in picked if a["covered"] is covered)
        pool = [a for a in remaining if a["covered"] is covered]
        need = max(0, quota - have)
        if need > len(pool):
            raise SystemExit(
                f"need {need} covered={covered} asks, pool has {len(pool)}"
            )
        picked.extend(rng.sample(pool, need))
    # Stable output order: covered block then uncovered, alphabetical inside.
    return sorted(picked, key=lambda a: (not a["covered"], a["question"]))


def build_split(
    asks: list[dict[str, Any]],
    n_covered: int,
    n_uncovered: int,
    h_covered: int,
    h_uncovered: int,
    seed: int,
    pins: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Disjoint train/holdout draw; the holdout polices scaffold generalization
    (knowledge-file scaffold spec)."""
    train = build_subset(asks, n_covered, n_uncovered, seed, pins)
    picked = {a["question"] for a in train}
    pool = [a for a in asks if a["question"] not in picked]
    holdout = build_subset(pool, h_covered, h_uncovered, seed + 1, [])
    return train, holdout


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-covered", type=int, default=10)
    ap.add_argument("--n-uncovered", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--pin",
        action="append",
        default=[],
        help="question substring to force-include (repeatable)",
    )
    ap.add_argument("--holdout-out")
    ap.add_argument("--holdout-covered", type=int, default=0)
    ap.add_argument("--holdout-uncovered", type=int, default=0)
    args = ap.parse_args()

    asks = json.loads(Path(args.asks).read_text())
    if args.holdout_out:
        train, holdout = build_split(
            asks,
            args.n_covered,
            args.n_uncovered,
            args.holdout_covered,
            args.holdout_uncovered,
            args.seed,
            args.pin,
        )
        pairs = [(Path(args.out), train), (Path(args.holdout_out), holdout)]
    else:
        pairs = [
            (
                Path(args.out),
                build_subset(
                    asks, args.n_covered, args.n_uncovered, args.seed, args.pin
                ),
            )
        ]
    for out, subset in pairs:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(subset, indent=1))
        n_cov = sum(1 for a in subset if a["covered"])
        print(
            f"{out}: {len(subset)} asks ({n_cov} covered, "
            f"{len(subset) - n_cov} uncovered)"
        )
        print(f"sha256 {hashlib.sha256(out.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
