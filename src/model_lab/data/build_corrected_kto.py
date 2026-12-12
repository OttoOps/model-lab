"""Emit prompt-CONSISTENT KTO datasets with the correctly-rendered system prompt.

The original 218 (trajectories/sft/kto_data_corpus.jsonl) were built by
build_kto_data.py, which injects the RAW RLM_SYSTEM_PROMPT template -> all 218
carry the literal "{custom_tools_section}" placeholder and never document
docs/manifest/find (a train/inference mismatch). This script rewrites ONLY the
system message; completions and labels are byte-identical to the originals.

CANONICAL system prompt = exactly what EVAL serves. We source it verbatim from
the kto-s27 corpus eval transcripts (identical across s25 and s27: sha1
50cc142d50d6, len 13384, subcall budget 128,000, documents docs/manifest/find as
item #6, no placeholder). This is the output of prehend.build_rlm_system_prompt
with the corpus_niah custom_tools for the served config; we take the served bytes
directly to be bulletproof. Justification for choosing the EVAL-served prompt over
each trajectory's own recorded one: the raw GENERATION trajectories were rendered
with a different subcall budget (65,536, sha1 81ab552687a7) -- a generation-time
artifact. The whole point is to match INFERENCE, and eval IS inference, so we
normalise every example to the eval-served system prompt.

Outputs (CPU-only; no training, no GPU; originals untouched):
  trajectories/sft/kto_data_corpus_fixed.jsonl     = corrected-218 (system fixed)
  trajectories/sft/kto_data_corpus_b2_fixed.jsonl  = corrected-218 + the 75 mined

  python -m model_lab.data.build_corrected_kto
"""

import argparse
import glob
import hashlib
import json
from pathlib import Path
from typing import Any

from model_lab.experiments.probe_output_conditioning import assert_heldout  # noqa: E402

ROOT = Path.cwd()
ORIG = ROOT / "trajectories" / "sft" / "kto_data_corpus.jsonl"
B2 = ROOT / "trajectories" / "sft" / "kto_data_corpus_b2.jsonl"
OUT_218 = ROOT / "trajectories" / "sft" / "kto_data_corpus_fixed.jsonl"
OUT_293 = ROOT / "trajectories" / "sft" / "kto_data_corpus_b2_fixed.jsonl"
# canonical_system() pins to a CURRENT eval raw dir - the canon must be the prompt eval
# serves NOW, not a historical one. Repointed 2026-07-01 (was kto-s27__corpus_niah,
# whose raw dir got archived AND whose prompt predates the prehend
# solver->inference-server wording change; v04-late raw dirs all agree on the new
# prompt, sha b63bf1c44470-era). If this dir is ever archived, repoint to the newest
# kept baseline raw dir and re-verify all its transcripts agree.
EVAL_GLOB = "benchmarks/v04-late__icd10_niah__baseline/raw/*.jsonl"


def sha(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()[:12]


def canonical_system() -> str:
    """The exact system string EVAL serves; assert all eval transcripts agree."""
    seen: dict[str, str] = {}
    for f in sorted(glob.glob(str(ROOT / EVAL_GLOB))):
        for line in open(f):  # noqa: SIM115  # close errors stay non-fatal until #7
            d = json.loads(line)
            if d.get("type") == "iteration" and isinstance(d.get("prompt"), list):
                s = d["prompt"][0]["content"]
                seen.setdefault(sha(s), s)
                break
    if len(seen) != 1:
        raise SystemExit(f"eval transcripts disagree on system prompt: {list(seen)}")
    canon = next(iter(seen.values()))
    assert "{custom_tools_section}" not in canon, "canonical still has placeholder!"
    assert "find(" in canon and "docs" in canon, "canonical does not document tools!"
    print(f"[canon] eval-served system sha={sha(canon)} len={len(canon)}")
    return canon


def rewrite_system(example: dict[str, Any], canon: str) -> dict[str, Any]:
    """Return a copy with prompt[0] (system) replaced by canon; everything else
    identical."""
    msgs = example["prompt"]
    new_prompt = [{"role": "system", "content": canon}] + msgs[1:]
    return {
        "prompt": new_prompt,
        "completion": example["completion"],
        "label": example["label"],
    }


def verify(path: Path, canon: str) -> dict[str, Any]:
    rows = [json.loads(line) for line in open(path) if line.strip()]  # noqa: SIM115  # close errors stay non-fatal until #7
    ph = sum("{custom_tools_section}" in r["prompt"][0]["content"] for r in rows)
    nondoc = sum(
        not (
            "find(" in r["prompt"][0]["content"] and "docs" in r["prompt"][0]["content"]
        )
        for r in rows
    )
    sys_hashes = {sha(r["prompt"][0]["content"]) for r in rows}
    des = sum(1 for r in rows if r["label"])
    und = len(rows) - des
    ok = ph == 0 and nondoc == 0 and sys_hashes == {sha(canon)}
    return {
        "path": str(path),
        "rows": len(rows),
        "placeholder": ph,
        "missing_tooldoc": nondoc,
        "distinct_system_hashes": sorted(sys_hashes),
        "desirable": des,
        "undesirable": und,
        "rec_desirable_weight": round(und / des, 2) if des else None,
        "consistent_with_canon": ok,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="/tmp/build_corrected_kto.log")
    args = ap.parse_args()
    log = open(args.log, "a")  # noqa: SIM115  # close errors stay non-fatal until #7

    def say(m: str) -> None:
        print(m, flush=True)
        log.write(m + "\n")
        log.flush()

    # originals still disjoint from current eval
    assert_heldout()  # type: ignore[no-untyped-call]  # probe_output_conditioning stays in the mypy baseline until #3 clears it
    canon = canonical_system()

    orig = [json.loads(line) for line in open(ORIG) if line.strip()]  # noqa: SIM115  # close errors stay non-fatal until #7
    assert all(
        len(e["prompt"]) == 2 and e["prompt"][0]["role"] == "system" for e in orig
    ), "unexpected original prompt structure (expected [system, first_user])"
    corrected_218 = [rewrite_system(e, canon) for e in orig]
    with open(OUT_218, "w") as fh:
        for e in corrected_218:
            fh.write(json.dumps(e) + "\n")

    # mined 75 = b2 file minus the original 218; normalise their system to canon too
    b2 = [json.loads(line) for line in open(B2) if line.strip()]  # noqa: SIM115  # close errors stay non-fatal until #7
    mined = [rewrite_system(e, canon) for e in b2[len(orig) :]]
    corrected_293 = corrected_218 + mined
    with open(OUT_293, "w") as fh:
        for e in corrected_293:
            fh.write(json.dumps(e) + "\n")

    say("================ CORRECTED KTO ================")
    for p in (OUT_218, OUT_293):
        v = verify(p, canon)
        say(json.dumps(v, indent=1))
    say(f"\nsample corrected system prompt (first 600 chars):\n{canon[:600]}")


if __name__ == "__main__":
    main()
