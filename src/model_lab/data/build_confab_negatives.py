"""Mine TURN-LEVEL KTO examples that target the BEHAVIORAL confabulation the
output-conditioning probe isolated, and emit an augmented KTO dataset.

================================================================================
WHY (probe result -> B2)
================================================================================
The teacher-forcing probe (src/model_lab/experiments/probe_output_conditioning.py)
REFUTED RC1's "output-blind training -> output-blind model" hypothesis: the Gnosis model
conditions strongly on REPL output (copied-token NLL 0.112 with output vs 3.218
without). So confabulation is BEHAVIORAL -- the model asserts an id/value from its
parametric prior instead of reading output it could use -- not a representational
inability. B1 (masked-interleave retrain) was shelved.

B2 targets the behavior directly with a contrastive turn-level signal:

  UNDESIRABLE (label=False): a turn that ASSERTS a doc-id ABSENT from the
      immediately-available prior REPL output (the textbook confab, e.g.
      "candidates: 002, 015" then docs['002'] -> KeyError). The asserted id is
      not in any output the model has seen.
  DESIRABLE  (label=True):  a turn that USES a doc-id PRESENT in prior output
      (genuine grounding: read the id from find()/manifest output, then index it).

Crucially the example PROMPT includes the REPL outputs (inference format) and the
correctly-rendered system prompt, so the contrast is learnable: "given you can
see the real ids in the output, indexing a fabricated one is bad." (The probe
proved the model can read those outputs; KTO just has to make it choose to.)

================================================================================
SOURCE SET + HELD-OUT (read this -- there is a real tension)
================================================================================
The confab behavior lives in the CANDIDATE's eval transcripts, NOT in the teacher
trajectories: trajectories/raw is teacher-generated and clean (literal-id confab
~0; it uses find()/programmatic access). So high-precision confab negatives can
only be mined from the s25/s27 benchmark transcripts.

  --source eval  (DEFAULT, recommended): mine confab + grounding turns from the
      s25+s27 corpus arms (all outcomes, for volume). These transcripts use the
      CURRENT 60 eval codes -> those codes enter training PROMPTS.
        * Undesirable COMPLETIONS assert WRONG ids -> no code->answer leak.
        * Grounding desirables can carry code->answer; acceptable ONLY because the
          current 60 eval codes are being RETIRED.
      => B2 MUST be validated on a FRESHLY GENERATED eval (new random codes),
         which the power-redesign already requires (the old n=60 sweep is
         ranking-invalid/underpowered anyway). This script writes burned_codes.json
         (the codes now in training) for the new-eval generator to exclude.

  --source raw   (strict held-out, low yield): mine from trajectories/raw only
      (119 codes, DISJOINT from eval, verified by assert_heldout). Zero eval
      contamination, but the teacher is clean so the confab-negative yield is
      tiny -- of limited use for B2. Provided for completeness.

assert_heldout() (reused from the probe) confirms the ORIGINAL 218 training set
stays disjoint from the current eval, and enumerates the eval codes so we know
exactly what --source eval burns.

================================================================================
GRANULARITY + FORMAT
================================================================================
One example == one model turn, in the existing KTO schema {prompt, completion,
label}:
  prompt     = the turn's recorded prompt (system + metadata + interleaved
               assistant/[Code executed] history + standing prompt) -- faithful
               inference context, correctly-rendered system prompt.
  completion = [the single assistant turn].
  label      = True (grounding) / False (confab).

NOTE (flag for review): the original 218 examples were built by build_kto_data.py
with a BROKEN system prompt -- it injects the raw RLM_SYSTEM_PROMPT template, so
the on-disk 218 contain the LITERAL "{custom_tools_section}" placeholder and never
document docs/manifest/find (verified). The B2 turns mined here use the correct
RENDERED system prompt from the transcripts. The augmented file is therefore
system-prompt-INCONSISTENT across its two halves. Recommend (separately) rebuilding
the 218 with the renderer fix (use the trajectory's own system prompt, or call
prehend build_rlm_system_prompt) before the B2 run. This script does NOT modify
build_kto_data.py.

================================================================================
OUTPUT (no GPU; CPU-only mining)
================================================================================
  trajectories/sft/kto_data_corpus_b2.jsonl   = original 218 (verbatim) + mined
  trajectories/sft/kto_b2_burned_codes.json   = eval codes now present in training
  trajectories/sft/kto_b2_sample.jsonl        = a small human-review sample
  stdout/--log: counts (orig/new desirable+undesirable), totals, ratio,
                recommended --desirable-weight.

  python -m model_lab.data.build_confab_negatives               # default --source eval
  python -m model_lab.data.build_confab_negatives --source raw  # strict held-out
"""

import argparse
import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from model_lab.experiments.probe_output_conditioning import (  # noqa: E402  (no torch at import time)
    CODE_RE,
    assert_heldout,
    is_repl_output,
)

ROOT = Path.cwd()
ORIG = ROOT / "trajectories" / "sft" / "kto_data_corpus.jsonl"
OUT = ROOT / "trajectories" / "sft" / "kto_data_corpus_b2.jsonl"
BURNED = ROOT / "trajectories" / "sft" / "kto_b2_burned_codes.json"
SAMPLE = ROOT / "trajectories" / "sft" / "kto_b2_sample.jsonl"

RAW_GLOB = "trajectories/raw/corpus_niah_*.jsonl"
EVAL_GLOBS = [
    "benchmarks/kto-s25__corpus_niah__baseline/raw/*.jsonl",
    "benchmarks/kto-s25__corpus_niah__find_off/raw/*.jsonl",
    "benchmarks/kto-s25__corpus_niah__steer_fewshot/raw/*.jsonl",
    "benchmarks/kto-s27__corpus_niah__baseline/raw/*.jsonl",
]

# A literal doc-id index/get with a STRING key: docs['300.5'] / docs.get("002").
DOCID_ACCESS = re.compile(r"""docs(?:\.get\(|\[)\s*['"]([^'"]+)['"]""")


def out_portion(msg: dict[str, Any]) -> str:
    """The stdout the model actually saw: text AFTER the closing code fence of a
    'Code executed:' message (excludes the echoed code, so an id the model just
    TYPED last turn is not miscounted as 'seen in output')."""
    c: str = msg["content"]
    i = c.rfind("```")
    return c[i + 3 :] if i >= 0 else ""


def prior_output(prompt_msgs: list[dict[str, Any]]) -> str:
    return "\n".join(
        out_portion(m)
        for m in prompt_msgs
        if is_repl_output(m)  # type: ignore[no-untyped-call]  # probe_output_conditioning stays in the mypy baseline until #3 clears it
    )


def classify_turn(it: dict[str, Any]) -> tuple[str, list[str]] | None:
    """Return 'confab' (False), 'ground' (True), or None for one iteration, using
    the high-precision literal-id signal: asserted doc-ids absent vs present in the
    prior REPL output the model has already seen."""
    R = it.get("response", "")
    prior = prior_output(it.get("prompt", []))
    ids: list[str] = DOCID_ACCESS.findall(R)
    if not ids:
        return None
    absent = [x for x in ids if x not in prior]
    present = [x for x in ids if x in prior]
    if absent and not present:
        return ("confab", absent)
    if present and not absent:
        return ("ground", present)
    return None  # mixed -> ambiguous, drop for precision


def mine_file(
    path: Path, eval_codes: set[str], want_labels: set[str]
) -> Iterator[tuple[dict[str, Any], str | None, str]]:
    """Yield (example, code, kind) for qualifying turns in one transcript.
    want_labels: subset of {'confab','ground'} to emit."""
    with open(path) as fh:
        lines = [json.loads(line) for line in fh if line.strip()]
    its = [
        rec
        for rec in lines
        if rec.get("type") == "iteration" and isinstance(rec.get("prompt"), list)
    ]
    if not its:
        return
    code_m = CODE_RE.search(" ".join(m["content"] for m in its[0]["prompt"]))
    code: str | None = code_m.group(0) if code_m else None
    for it in its:
        res = classify_turn(it)
        if res is None:
            continue
        kind = res[0]
        if kind not in want_labels:
            continue
        ex = {
            "prompt": it["prompt"],
            "completion": [{"role": "assistant", "content": it["response"]}],
            "label": (kind == "ground"),
        }
        yield ex, code, kind


def dedupe(examples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str, bool]]
    out: list[dict[str, Any]]
    seen, out = set(), []
    for ex in examples:
        key = (
            json.dumps(ex["prompt"], sort_keys=True),
            ex["completion"][0]["content"],
            ex["label"],
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(ex)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["eval", "raw", "both"], default="eval")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument(
        "--max-desirable",
        type=int,
        default=0,
        help="cap mined desirables to rebalance (0 = keep all)",
    )
    ap.add_argument("--log", default="/tmp/build_confab_negatives.log")
    args = ap.parse_args()
    with open(args.log, "a") as log:

        def say(m: str) -> None:
            print(m, flush=True)
            log.write(m + "\n")
            log.flush()

        # confirms ORIGINAL 218 train vs current eval disjoint
        by_code = assert_heldout()  # type: ignore[no-untyped-call]  # probe_output_conditioning stays in the mypy baseline until #3 clears it
        eval_codes: set[str] = set(by_code.keys())

        globs: list[str] = []
        if args.source in ("eval", "both"):
            globs += EVAL_GLOBS
        if args.source in ("raw", "both"):
            globs += [RAW_GLOB]

        import glob as _glob

        files = sorted({Path(p) for g in globs for p in _glob.glob(str(ROOT / g))})

        confab: list[dict[str, Any]]
        ground: list[dict[str, Any]]
        confab, ground = [], []
        burned: set[str] = set()
        for f in files:
            for ex, code, kind in mine_file(f, eval_codes, {"confab", "ground"}):
                (confab if kind == "confab" else ground).append(ex)
                if code in eval_codes:
                    burned.add(code)
        confab = dedupe(confab)
        ground = dedupe(ground)
        if args.max_desirable and len(ground) > args.max_desirable:
            ground = ground[: args.max_desirable]

        # original 218, verbatim
        with open(ORIG) as fh:
            orig = [json.loads(line) for line in fh if line.strip()]
        o_des = sum(1 for e in orig if e["label"])
        o_und = len(orig) - o_des

        augmented = orig + confab + ground
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as fh:
            for e in augmented:
                fh.write(json.dumps(e) + "\n")
        with open(BURNED, "w") as fh:
            json.dump(sorted(burned), fh, indent=1)
        with open(SAMPLE, "w") as fh:
            for e in confab[:10] + ground[:6]:
                fh.write(json.dumps(e) + "\n")

        n_des = o_des + len(ground)
        n_und = o_und + len(confab)
        rec_w = round(n_und / n_des, 2) if n_des else None
        say("================ B2 MINING ================")
        say(f"source={args.source}  files_scanned={len(files)}")
        say(
            f"mined confab (undesirable) = {len(confab)}   "
            f"mined grounding (desirable) = {len(ground)}"
        )
        say(f"original: desirable={o_des} undesirable={o_und} (total {len(orig)})")
        say(
            f"AUGMENTED: desirable={n_des} undesirable={n_und} "
            f"(total {len(augmented)})  "
            f"ratio des:und={round(n_des / n_und, 2) if n_und else None}"
        )
        say(
            f"recommended --desirable-weight for ~1:1 = {rec_w}   (was 2.52 on the 218)"
        )
        say(f"burned eval codes (exclude from the NEW eval): {len(burned)} -> {BURNED}")
        if args.source in ("eval", "both"):
            say(
                "HELD-OUT NOTE: --source eval puts current-eval codes into training "
                "PROMPTS; VALIDATE B2 on a freshly generated eval (new codes), NOT the "
                "old n=60 sweep."
            )
        say(f"wrote {args.out}  (+ sample {SAMPLE})")


if __name__ == "__main__":
    main()
