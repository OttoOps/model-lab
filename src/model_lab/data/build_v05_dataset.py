"""Combine swap-id confab pairs + engagement pairs into the v0.5 DPO dataset.

Engagement is capped at cap_ratio x swap count (spec: ~1:1 so neither population swamps
the other) with a deterministic seeded sample, then round-robin interleaved so every
grad-accum window sees both populations.

    .venv/bin/python -m model_lab.data.build_v05_dataset
"""

import argparse
import json
import random
from pathlib import Path
from typing import Any

ROOT = Path.cwd()


def combine(
    swap_pairs: list[dict[str, Any]],
    engagement_pairs: list[dict[str, Any]],
    cap_ratio: float = 1.0,
    seed: int = 71,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cap = int(cap_ratio * len(swap_pairs))
    dropped = max(0, len(engagement_pairs) - cap)
    eng = engagement_pairs
    if dropped:
        eng = random.Random(seed).sample(engagement_pairs, cap)
    combined: list[dict[str, Any]] = []
    for i in range(max(len(swap_pairs), len(eng))):
        if i < len(swap_pairs):
            combined.append(swap_pairs[i])
        if i < len(eng):
            combined.append(eng[i])
    audit: dict[str, Any] = {
        "swap": len(swap_pairs),
        "engagement": len(eng),
        "engagement_dropped_by_cap": dropped,
        "total": len(combined),
    }
    return combined, audit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--swap", default=str(ROOT / "trajectories/sft/dpo_pairs_confab_span_v05.json")
    )
    ap.add_argument(
        "--engagement", default=str(ROOT / "trajectories/sft/dpo_pairs_engagement.json")
    )
    ap.add_argument("--out", default=str(ROOT / "trajectories/sft/dpo_pairs_v05.json"))
    ap.add_argument("--cap-ratio", type=float, default=1.0)
    args = ap.parse_args()
    swap = json.load(open(args.swap))  # noqa: SIM115  # close errors stay non-fatal until #7
    eng = json.load(open(args.engagement))  # noqa: SIM115  # close errors stay non-fatal until #7
    combined, audit = combine(swap, eng, args.cap_ratio)
    Path(args.out).write_text(json.dumps(combined, indent=2))
    audit["out"] = args.out
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
