"""Build the v13 SFT set: id-shuffle augmentation over the existing per-step examples.

Per the v13 SFT lever spec (corrected 2026-06-15):

  (b) id-shuffle: remap the doc-id namespace per example so content <-> id is
      decorrelated and the only learnable citation strategy is "copy the id from the
      context you were handed". shuffle-all (no example keeps true ids), 2 variants
      per source example.
  (c) refusal/uncovered examples are carried through unchanged.

Transform (a) (deterministic delegate+cite reshape) was DROPPED after verification
showed the "delegation/citation overlap = 0" was a per-step splitting artifact and the
verbosity it targeted was CPT-induced, not present in the SFT data. See the spec for the
refutation.

Doc-ids must be remapped ONLY where they appear as ids, never as bare prose numbers. The
real data (measured 2026-06-15) presents a doc-id in exactly three syntactic forms:
  - bracket citation: `[094]`, `[094.3]`, `[Doc 094]`       (1003 occurrences)
  - quoted string:    `'094'` / `"094"` (manifest dict values, code id-lists)  (2196)
  - Doc-prefixed:     `Doc 094` / `Document 094`            (rare)
Bare 1-3 digit numbers in prose (8692 of them: `15 sessions`, `60 days`, `365-day`) are
QUANTITIES, not ids, and are left untouched - remapping them corrupts the facts.

An id is a 1-3 digit base, optionally a dotted part (`094`, `094.3`). The base is
remapped; the dotted suffix rides along so sibling parts stay siblings under the new
base.
"""

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

# The three id-bearing contexts. Each captures the surrounding syntax + the base id +
# dot, so the replacement can swap only the base and rebuild the token verbatim.
_BRACKET = re.compile(
    r"(?P<pre>\[(?:Doc\s+)?)(?P<base>\d{1,3})(?P<dot>\.\d+)?(?P<post>\])"
)
_QUOTED = re.compile(r"(?P<q>['\"])(?P<base>\d{1,3})(?P<dot>\.\d+)?(?P=q)")
_DOCPREF = re.compile(r"(?P<pre>\bDoc(?:ument)?\s+)(?P<base>\d{1,3})(?P<dot>\.\d+)?\b")
_ID_PATTERNS = (_BRACKET, _QUOTED, _DOCPREF)
_REFUSAL = re.compile(r"no information was found", re.I)


def build_id_remap(text: str, seed: int) -> dict[str, str]:
    """Bijective remap of every base doc-id (in an id-bearing context) to a fresh
    3-digit id."""
    bases: set[str] = set()
    for pat in _ID_PATTERNS:
        bases.update(m.group("base") for m in pat.finditer(text))
    rng = random.Random(seed)
    pool = [f"{n:03d}" for n in range(100, 1000)]
    rng.shuffle(pool)
    return {b: pool[i] for i, b in enumerate(sorted(bases))}


def apply_id_remap(text: str, remap: dict[str, str]) -> str:
    """Swap every id-context base for its remap, preserving quotes/brackets and dotted
    suffix."""

    def repl(m: re.Match[str]) -> str:
        gd = m.groupdict(default="")
        base = remap.get(gd["base"], gd["base"]) + (gd.get("dot") or "")
        if "q" in gd and gd.get("q"):  # quoted form
            return gd["q"] + base + gd["q"]
        return (
            gd.get("pre", "") + base + gd.get("post", "")
        )  # bracket / Doc-prefixed form

    for pat in _ID_PATTERNS:
        text = pat.sub(repl, text)
    return text


def shuffle_example(ex: dict[str, Any], seed: int) -> dict[str, Any]:
    """Apply one consistent id remap across the whole example (prompt + completion)."""
    joined = ex["prompt"] + "\n" + ex["completion"]
    remap = build_id_remap(joined, seed=seed)
    return {
        **ex,
        "prompt": apply_id_remap(ex["prompt"], remap),
        "completion": apply_id_remap(ex["completion"], remap),
    }


def classify(ex: dict[str, Any]) -> dict[str, bool]:
    """Bucket an example by the behavior its completion demonstrates (for the audit)."""
    c = ex["completion"]
    return {
        "delegates": "llm_query" in c,
        "cites": bool(re.search(r"\[(?:Doc\s*)?\d{1,3}(?:\.\d+)?\]", c)),
        "raw_python": bool(re.search(r"re\.|\.split\(|\.find\(|for .+ in ", c)),
        "refusal": bool(_REFUSAL.search(c)),
    }


def build_dataset(
    src: list[dict[str, Any]], variants: int = 2, seed: int = 0
) -> tuple[list[dict[str, str]], dict[str, float]]:
    """id-shuffle every source example into `variants` copies; refusals carried through.

    Returns (out_examples, audit). `true_id_leak` counts variants whose
    prompt+completion came out byte-identical to the source despite the source
    containing ids - i.e. the shuffle failed to change anything (should be 0).
    """
    out: list[dict[str, str]]
    out, leak = [], 0
    for i, ex in enumerate(src):
        joined = ex["prompt"] + ex["completion"]
        has_id = any(pat.search(joined) for pat in _ID_PATTERNS)
        for v in range(variants):
            s = shuffle_example(ex, seed=seed + 1000 * i + v)
            if (
                has_id
                and s["prompt"] == ex["prompt"]
                and s["completion"] == ex["completion"]
            ):
                leak += 1
            out.append({"prompt": s["prompt"], "completion": s["completion"]})

    tags = [classify(e) for e in out]
    n = len(out) or 1
    src_tags = [classify(e) for e in src]
    audit: dict[str, float] = {
        "src_n": len(src),
        "n": len(out),
        "variants": variants,
        # disjointness in the SOURCE (documents the per-step artifact, not a target to
        # fix)
        "src_delegates": sum(t["delegates"] for t in src_tags),
        "src_cites": sum(t["cites"] for t in src_tags),
        "src_delegate_and_cite": sum(t["delegates"] and t["cites"] for t in src_tags),
        # output distribution
        "cite_pct": round(100 * sum(t["cites"] for t in tags) / n, 1),
        "delegate_pct": round(100 * sum(t["delegates"] for t in tags) / n, 1),
        "raw_python_pct": round(100 * sum(t["raw_python"] for t in tags) / n, 1),
        "refusal_n": sum(t["refusal"] for t in tags),
        "true_id_leak": leak,
    }
    return out, audit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="trajectories/sft/training_data_v13.jsonl")
    ap.add_argument("--variants", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    src = [
        json.loads(line)
        for line in Path(args.src).read_text().splitlines()
        if line.strip()
    ]
    out, audit = build_dataset(src, variants=args.variants, seed=args.seed)
    Path(args.out).write_text("\n".join(json.dumps(e) for e in out) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
