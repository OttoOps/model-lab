"""Build ORPO SLICING-discrimination pairs (v11).

Observed failure: at decode the model sends WHOLE documents into the extraction
sub-call (`content = docs[id]`), and large docs (300k+ chars) blow the sub-call
context -> the call returns an error string instead of notes -> the model gives up.
The briefing tells it to slice; it ignores that (prompt-fragile), so we teach the
preference directly.

chosen = a real SFT map step that SLICES (`docs[i][:20000]`); rejected = the SAME
step with the slice stripped (`docs[i]` -> whole doc). Minimal-contrast: they differ
only by the `[:20000]` slice. Teaches "slice docs before extraction, never send whole."

    python -m model_lab.data.build_slicing_pairs --src SFT.jsonl --out PAIRS.json
"""

import argparse
import json
import re
from typing import Any

MAX_TOK = 5120
_SLICE = re.compile(r"(docs\[[^\]]+\])\[:\d+\]")  # docs[i][:20000] -> group(1)=docs[i]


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
    for r in rows:
        c = comp(r)
        if "llm_query_batched" not in c or not _SLICE.search(c):
            continue  # only map/extraction steps that slice
        rejected = _SLICE.sub(r"\1", c)  # strip the [:N] -> whole-doc extraction
        if rejected == c:
            continue
        if (len(r["prompt"]) + len(c)) // 4 > MAX_TOK:
            continue
        key = (r["prompt"], c)
        if key in seen:
            continue
        seen.add(key)
        pairs.append({"prompt": r["prompt"], "chosen": c, "rejected": rejected})
    json.dump(pairs, open(args.out, "w"), indent=1)  # noqa: SIM115  # close errors stay non-fatal until #7
    seq = sorted((len(p["prompt"]) + len(p["chosen"])) // 4 for p in pairs)
    n = len(seq)
    print(f"wrote {n} slicing pairs -> {args.out}")
    if n:
        print(f"seq tok: min {seq[0]} p50 {seq[n // 2]} max {seq[-1]}")
        p = pairs[0]
        cs = re.search(r"docs\[[^\]]+\]\[:\d+\]", p["chosen"])
        rs = re.search(r"docs\[[^\]]+\](?!\[)", p["rejected"])
        print(
            "chosen has slice:",
            cs.group(0) if cs else None,
            "| rejected full:",
            rs.group(0) if rs else None,
        )


if __name__ == "__main__":
    main()
