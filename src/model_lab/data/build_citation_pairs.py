"""Build ORPO citation-discrimination pairs (v9), string-prompt form.

chosen = a real cited REDUCE completion (answer content with [id] brackets);
rejected = the SAME completion with every [id] bracket stripped. Minimal-contrast:
chosen and rejected differ ONLY by the bracket tokens, so the pair encodes "cite vs
don't cite" and nothing else (the structural guard against preference-opt collapse).

Source is the already-rendered SFT data (training_data_v5.jsonl: prompt is a rendered
string, completion is raw text incl. turn-end). We keep that string form and rely on
train_orpo._encode_pair's string-prompt path (no fragile think-marker round-trip). All
77 cited-reduce pairs are <=6205 tok, so no trimming is needed (train with
max_length>=6656).

    python -m model_lab.data.build_citation_pairs --src SFT.jsonl --out PAIRS.json
"""

import argparse
import json
import re
from typing import Any

_BRK = re.compile(r"\s?\[\d{3}\]")  # bracket + optional leading space
_READY = 'answer["ready"] = True'
# DEFENSIVE (v10, 2026-06-14): drop pairs whose (prompt+chosen) exceeds this token
# budget. v9 used the full 77 pairs (up to 6205 tok); at max_length 6656 the longest
# pairs OOM'd on the LAST step -> incomplete checkpoint-12 -> the model never
# consolidated the citation objective (0 brackets at decode). We DROP over-length
# pairs rather than truncate them: truncating the map-note turns would strip the
# [id]-grounded bullets and risk teaching ungrounded (hallucinated) citations.
# Cap 5120 keeps 53/77 with full grounding and trains fully at max_length 5120.
MAX_TOK = 5120


def comp(r: dict[str, Any]) -> str:
    return r.get("completion") or r.get("response") or ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = [json.loads(line) for line in open(args.src)]  # noqa: SIM115  # close errors stay non-fatal until #7
    pairs: list[dict[str, str]]
    seen: set[tuple[str, str]]
    pairs, seen = [], set()
    n_cited = n_dropped = 0
    for r in rows:
        c = comp(r)
        if _READY not in c or not re.search(r"\[\d{3}\]", c):
            continue  # only cited reduce-steps
        rejected = _BRK.sub("", c)
        if rejected == c:
            continue
        n_cited += 1
        if (len(r["prompt"]) + len(c)) // 4 > MAX_TOK:
            n_dropped += (
                1  # defensive: drop over-length (don't truncate -> keep grounding)
            )
            continue
        key = (r["prompt"], c)
        if key in seen:
            continue
        seen.add(key)
        pairs.append({"prompt": r["prompt"], "chosen": c, "rejected": rejected})
    json.dump(pairs, open(args.out, "w"), indent=1)  # noqa: SIM115  # close errors stay non-fatal until #7
    print(f"cited reduce-steps: {n_cited} | dropped (> {MAX_TOK} tok): {n_dropped}")

    seq = sorted((len(p["prompt"]) + len(p["chosen"])) // 4 for p in pairs)
    n = len(seq)
    print(f"wrote {n} citation pairs -> {args.out}")
    print(
        f"seq tok ~: min {seq[0]} p50 {seq[n // 2]} max {seq[-1]} | over 6656: "
        f"{sum(1 for x in seq if x > 6656)}"
    )
    p = pairs[0]
    print("chosen tail:  ", repr(p["chosen"][-90:]))
    print("rejected tail:", repr(p["rejected"][-90:]))


if __name__ == "__main__":
    main()
