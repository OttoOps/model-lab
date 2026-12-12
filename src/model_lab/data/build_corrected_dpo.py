"""Emit a prompt-CONSISTENT DPO pair set with the correctly-rendered system prompt.

The 41 corpus DPO pairs (trajectories/sft/dpo_pairs_corpus.json) were built by
build_corpus_dpo_pairs.py, which uses the RAW RLM_SYSTEM_PROMPT template -> every
pair's prompt[0] carries the literal "{custom_tools_section}" placeholder and never
documents docs/manifest/find. That is the SAME train/inference mismatch that
build_corrected_kto.py fixed for the KTO data (project_kto-data-broken-system-prompt),
and it was a confound in the gnosis-medpolicy-0.2-dpo run (which also discarded the
prompt-fix by training on raw v13).

This script rewrites ONLY the system message (prompt[0]); task_id / first-user /
chosen / rejected are byte-identical to the originals. The canonical system prompt is
exactly what EVAL serves, sourced verbatim from the kto-s27 eval transcripts via
build_corrected_kto.canonical_system (sha 50cc142d50d6, len 13384, documents the tools).

  python -m model_lab.data.build_corrected_dpo
  # -> trajectories/sft/dpo_pairs_corpus_fixed.json
"""

import argparse
import json
from pathlib import Path
from typing import Any

from model_lab.data.build_corrected_kto import canonical_system, sha  # noqa: E402

ROOT = Path.cwd()
ORIG = ROOT / "trajectories" / "sft" / "dpo_pairs_corpus.json"
OUT = ROOT / "trajectories" / "sft" / "dpo_pairs_corpus_fixed.json"


def rewrite_system(pair: dict[str, Any], canon: str) -> dict[str, Any]:
    """Copy with prompt[0] (system) replaced by canon; everything else identical."""
    new_prompt = [{"role": "system", "content": canon}] + pair["prompt"][1:]
    return {
        "task_id": pair["task_id"],
        "prompt": new_prompt,
        "chosen": pair["chosen"],
        "rejected": pair["rejected"],
    }


def verify(pairs: list[dict[str, Any]], canon: str) -> dict[str, Any]:
    ph = sum("{custom_tools_section}" in p["prompt"][0]["content"] for p in pairs)
    nondoc = sum(
        not (
            "find(" in p["prompt"][0]["content"] and "docs" in p["prompt"][0]["content"]
        )
        for p in pairs
    )
    sys_hashes = {sha(p["prompt"][0]["content"]) for p in pairs}
    return {
        "pairs": len(pairs),
        "placeholder": ph,
        "missing_tooldoc": nondoc,
        "distinct_system_hashes": sorted(sys_hashes),
        "consistent_with_canon": (
            ph == 0 and nondoc == 0 and sys_hashes == {sha(canon)}
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", default=str(ORIG))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    canon = canonical_system()
    orig = json.load(open(args.orig))  # noqa: SIM115  # close errors stay non-fatal until #7
    assert all(
        len(p["prompt"]) == 2 and p["prompt"][0]["role"] == "system" for p in orig
    ), "unexpected DPO prompt structure (expected [system, first_user])"
    corrected = [rewrite_system(p, canon) for p in orig]
    Path(args.out).write_text(json.dumps(corrected, indent=2))

    print("================ CORRECTED DPO ================")
    print(json.dumps(verify(corrected, canon), indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
