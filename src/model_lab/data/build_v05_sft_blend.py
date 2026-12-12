from __future__ import annotations

import argparse
import json
import random
import re
from typing import Any, cast

_ID = re.compile(r"\[\s*(\d{2,3}(?:\.\d+)?)\s*\]")


def is_hard_positive(rec: dict[str, Any]) -> bool:
    return cast(str, rec["prompt"]).count("REPL output:") >= 3


def is_id_fidelity(rec: dict[str, Any]) -> bool:
    ids = _ID.findall(rec["completion"])
    return bool(ids) and all(i in rec["prompt"] for i in ids)


def mix(
    new: list[dict[str, Any]],
    anchor: list[dict[str, Any]],
    replay_frac: float,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    n_replay = round(len(new) * replay_frac / (1 - replay_frac))
    hard = [r for r in anchor if is_hard_positive(r)]
    fidelity = [r for r in anchor if is_id_fidelity(r) and not is_hard_positive(r)]
    rest = [r for r in anchor if not is_hard_positive(r) and not is_id_fidelity(r)]
    replay = hard * 2
    for pool in (fidelity, rest):
        rng.shuffle(pool)
        replay += pool[: max(0, n_replay - len(replay))]
    blend = new + replay[:n_replay] if len(replay) > n_replay else new + replay
    rng.shuffle(blend)
    return blend


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True)
    ap.add_argument("--anchor", required=True)
    ap.add_argument("--out", default="trajectories/sft/training_data_v05_blend.jsonl")
    ap.add_argument(
        "--smoke-out",
        default="trajectories/sft/training_data_v05_smoke.jsonl",
    )
    ap.add_argument("--replay-frac", type=float, default=0.45)
    ap.add_argument("--anchor-all", action="store_true")
    ap.add_argument("--seed", type=int, default=505)
    args = ap.parse_args()

    def load(p: str) -> list[dict[str, Any]]:
        with open(p) as f:
            return [json.loads(line) for line in f]

    new, anchor = load(args.new), load(args.anchor)
    blend = (
        new + anchor
        if args.anchor_all
        else mix(new, anchor, args.replay_frac, args.seed)
    )
    with open(args.out, "w") as f:
        for r in blend:
            f.write(json.dumps(r) + "\n")
    smoke = sorted(
        blend,
        key=lambda r: len(r["prompt"]) + len(r["completion"]),
        reverse=True,
    )
    with open(args.smoke_out, "w") as f:
        for r in smoke:
            f.write(json.dumps(r) + "\n")
    lens = sorted(len(r["prompt"]) + len(r["completion"]) for r in blend)
    print(
        f"blend {len(blend)} (new {len(new)}, replay {len(blend) - len(new)}) "
        f"chars p50 {lens[len(lens) // 2]} p95 {lens[int(len(lens) * 0.95)]} "
        f"max {lens[-1]}"
    )


if __name__ == "__main__":
    main()
