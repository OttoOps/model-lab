"""Build a FRESH held-out synthetic corpus-NIAH eval set for the gnosis-medpolicy-0.2
power eval: new random needle codes, GUARANTEED disjoint from (a) the 60 codes in the
current eval set and (b) the 44 B2-burned codes the model saw paired during KTO.

Why a new file instead of reusing eval_tasks/corpus_niah.json: the two trained arms
(esp. kto-b2) may have seen the current needles' pairings, so measuring on them leaks.
A fresh seed regenerates all codes independently; we still assert disjointness because
"astronomically unlikely" is not "impossible", and the whole point of the arm is to
measure grounding on codes the model provably cannot have memorized.

Run:  .venv/bin/python -m model_lab.tasks.make_fresh_eval_niah --count 200
"""

import argparse
import json
from pathlib import Path
from typing import Any

from model_lab.tasks.make_corpus_niah_tasks import (
    EVAL_TASKS_DIR,
    _write,
    make_corpus_niah,
)


def _load_excluded() -> set[str]:
    excluded: set[str] = set()
    cur = EVAL_TASKS_DIR / "corpus_niah.json"
    if cur.exists():
        tasks = json.loads(cur.read_text())
        excluded |= {t["needle"]["code"] for t in tasks}
        print(f"  current eval needles: {len(tasks)}")
    burned = Path("trajectories/sft/kto_b2_burned_codes.json")
    if burned.exists():
        codes = json.loads(burned.read_text())
        excluded |= set(codes)
        print(f"  B2 burned codes: {len(codes)}")
    print(f"  total excluded: {len(excluded)}")
    return excluded


def main(count: int, seed: int, out_name: str) -> None:
    excluded = _load_excluded()
    kept: list[dict[str, Any]] = []
    attempt_seed = seed
    # Generate in buffered batches and drop any task whose needle collides with the
    # excluded set, until we have `count` clean tasks. Collisions are near-zero, so
    # one batch almost always suffices; the loop is correctness insurance.
    while len(kept) < count:
        batch = make_corpus_niah(
            count + 50, seed=attempt_seed, id_prefix="corpus_niah_fresh"
        )
        for t in batch:
            if t["needle"]["code"] in excluded:
                print(f"  COLLISION dropped: {t['needle']['code']}")
                continue
            excluded.add(
                t["needle"]["code"]
            )  # keep fresh needles unique among themselves too
            kept.append(t)
            if len(kept) >= count:
                break
        attempt_seed += 1000

    # Re-id sequentially so ids are contiguous after any drops.
    for i, t in enumerate(kept):
        t["id"] = f"corpus_niah_fresh_{i:03d}"

    needles = {t["needle"]["code"] for t in kept}
    assert len(needles) == count, f"needle dup: {len(needles)} unique of {count}"
    assert not (needles & _load_excluded()), "fresh needles overlap excluded set!"
    _write(EVAL_TASKS_DIR, out_name, kept)
    print(f"OK: {count} fresh tasks, all needles disjoint from current+burned.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20260629)
    ap.add_argument("--out-name", default="corpus_niah_fresh")
    a = ap.parse_args()
    main(a.count, a.seed, a.out_name)
