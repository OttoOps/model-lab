"""id-shuffle augmentation on ShareGPT training_data (in-place format).

Same id-remap logic as src/model_lab/data/build_v13_sft_data.py, but operates on the
ShareGPT record shape produced by convert_to_sft.py:

  {"conversations": [{"from":"system","value":"..."}, {"from":"human","value":"..."},
                     {"from":"gpt","value":"..."}]}

Per the v13 spec: doc-ids ARE the lever the model learns to cite from. Remapping
them per example ensures the only learnable citation strategy is "copy the id from
the context you were handed" - not any content <-> id association memorized during
training. Bracket / quoted / Doc-prefixed forms are the id-bearing contexts; bare
prose numbers (quantities like `15 sessions`) are untouched. See build_v13_sft_data
for the pattern rationale.
"""

import argparse
import json
from pathlib import Path
from typing import Any

from model_lab.data.build_v13_sft_data import (
    _ID_PATTERNS,
    apply_id_remap,
    build_id_remap,
)


def shuffle_example(ex: dict[str, Any], seed: int) -> dict[str, Any]:
    """Return a copy of ex with a per-example id-remap applied to every
    conversations.value."""
    joined = "\n".join(t.get("value", "") for t in ex["conversations"])
    remap = build_id_remap(joined, seed=seed)
    if not remap:
        return {"conversations": [dict(t) for t in ex["conversations"]]}
    out = []
    for t in ex["conversations"]:
        t2 = dict(t)
        t2["value"] = apply_id_remap(t.get("value", ""), remap)
        out.append(t2)
    return {"conversations": out}


def build(
    src: list[dict[str, Any]], variants: int = 2, seed: int = 0
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    out, leak = [], 0
    for i, ex in enumerate(src):
        joined = "\n".join(t.get("value", "") for t in ex["conversations"])
        has_id = any(pat.search(joined) for pat in _ID_PATTERNS)
        for v in range(variants):
            s = shuffle_example(ex, seed=seed + 1000 * i + v)
            if has_id:
                new_joined = "\n".join(t["value"] for t in s["conversations"])
                if new_joined == joined:
                    leak += 1
            out.append(s)
    audit = {
        "src_n": len(src),
        "n": len(out),
        "variants": variants,
        "true_id_leak": leak,
    }
    return out, audit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="trajectories/sft/training_data_sharegpt.json")
    ap.add_argument(
        "--out", default="trajectories/sft/training_data_sharegpt_shuffled.json"
    )
    ap.add_argument("--variants", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    src = json.loads(Path(args.src).read_text())
    out, audit = build(src, variants=args.variants, seed=args.seed)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(audit, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
