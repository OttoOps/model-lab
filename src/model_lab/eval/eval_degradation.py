"""Score capability DEGRADATION in a model's REPL trajectories, alongside the
grounding eval (src/model_lab/eval/corpus_niah_ab.py).

Preference tuning (DPO/KTO) on this line has historically damaged the model's
ability to write valid Python and induced "stutter" (repetition degeneration) in
its REPL programs. The grounding eval does not see this. This module scores it from
the SAME raw trajectories the grounding eval already writes (benchmarks/<slug>/raw/
*.jsonl or trajectories/raw/*.jsonl) - no extra model run.

Three signals (the two the study gates on, plus exec-errors best-effort):
  - syntax_valid_pct : fraction of emitted code blocks that `ast.parse` cleanly.
  - stutter_pct      : fraction of assistant responses containing the `()()`-run
                       empty-call stutter (the real `.lower()()` decode failure;
                       detector shared with src/model_lab/data/mine_stutter_pairs.py).
  - repetition_pct   : fraction of responses with general repeated-line/ngram
                       degeneration (broader than the `()` stutter).

A v13 baseline run sets the no-degradation reference; a candidate is gated by NOT
regressing syntax_valid_pct / (stutter|repetition)_pct beyond tolerance vs v13.

    python -m model_lab.eval.eval_degradation --raw benchmarks/<slug>/raw
    python -m model_lab.eval.eval_degradation --raw benchmarks/<slug>/raw \\
        --json out.json
"""

import argparse
import ast
import glob
import json
import os
import re
from collections.abc import Iterator
from typing import Any

# Shared with mine_stutter_pairs.py: a stutter is a run of >=2 consecutive empty calls.
_STUTTER = re.compile(r"\(\)(?:\(\))+")


def has_stutter(text: str) -> bool:
    return _STUTTER.search(text) is not None


def has_repetition(
    text: str, min_line_run: int = 4, min_ngram_repeat: int = 4, max_period: int = 8
) -> bool:
    """General repetition-degeneration detector (broader than the `()` stutter).

    Fires on either:
      - a run of >= min_line_run identical non-empty stripped lines, or
      - any short token period (2..max_period) whose block repeats back-to-back
        >= min_ngram_repeat times (catches token loops of unknown period within a
        line, e.g. "not in the context not in the context ...").
    """
    # consecutive identical lines
    run = 1
    prev = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            run, prev = 1, None
            continue
        if line == prev:
            run += 1
            if run >= min_line_run:
                return True
        else:
            run, prev = 1, line
    # back-to-back repeated token block of any period 2..max_period
    toks = text.split()
    n = len(toks)
    for i in range(n):
        for p in range(2, max_period + 1):
            if i + p * min_ngram_repeat > n:
                break  # not enough tokens left for min repeats at this period
            block = toks[i : i + p]
            reps = 1
            j = i + p
            while j + p <= n and toks[j : j + p] == block:
                reps += 1
                j += p
            if reps >= min_ngram_repeat:
                return True
    return False


def is_syntax_valid(code: str) -> bool:
    try:
        ast.parse(code)
        return True
    except (SyntaxError, ValueError):
        return False


_FENCE = re.compile(r"```(?:repl|python|py)?[ \t]*\n(.*?)```", re.DOTALL)


def extract_code_fences(text: str) -> list[str]:
    """Extract code from ```repl / ```python fenced blocks in raw generated text.

    Used to score degradation on raw generations (the snapshot probe), where the
    harness has not yet split code_blocks for us.
    """
    return [m.group(1) for m in _FENCE.finditer(text) if m.group(1).strip()]


def code_blocks_of(rec: dict[str, Any]) -> list[str]:
    """Extract emitted program strings from an iteration record's code_blocks.

    Harness writes code_blocks as a list of {'code': ...} dicts; tolerate bare
    strings too.
    """
    out = []
    for b in rec.get("code_blocks") or []:
        if isinstance(b, str):
            s = b
        elif isinstance(b, dict):
            s = b.get("code") or b.get("content") or ""
        else:
            s = ""
        if s.strip():
            out.append(s)
    return out


def _iterations(path: str) -> Iterator[dict[str, Any]]:
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("type") == "iteration":
                yield rec


def score_trajectory(path: str) -> dict[str, Any]:
    """Per-file counts: code blocks (valid/total) and responses (stutter/repetition)."""
    blocks = valid = responses = stutter = repetition = 0
    for rec in _iterations(path):
        for code in code_blocks_of(rec):
            blocks += 1
            valid += is_syntax_valid(code)
        resp = rec.get("response") or ""
        if resp.strip():
            responses += 1
            stutter += has_stutter(resp)
            repetition += has_repetition(resp)
    return {
        "file": os.path.basename(path),
        "code_blocks": blocks,
        "syntax_valid": valid,
        "responses": responses,
        "stutter_responses": stutter,
        "repetition_responses": repetition,
    }


def _pct(n: int, d: int) -> float:
    return round(100.0 * n / d, 1) if d else 0.0


def score_dir(raw_dir: str) -> dict[str, Any]:
    """Aggregate degradation scorecard over all *.jsonl trajectories in a dir."""
    files = sorted(glob.glob(os.path.join(raw_dir, "*.jsonl")))
    per_file = [score_trajectory(f) for f in files]
    agg = {
        k: sum(r[k] for r in per_file)
        for k in (
            "code_blocks",
            "syntax_valid",
            "responses",
            "stutter_responses",
            "repetition_responses",
        )
    }
    # task-level: a trajectory is "degraded" if it has any invalid block, stutter,
    # or repetition
    degraded_tasks = sum(
        1
        for r in per_file
        if (r["code_blocks"] - r["syntax_valid"])
        or r["stutter_responses"]
        or r["repetition_responses"]
    )
    return {
        "raw_dir": raw_dir,
        "n_trajectories": len(per_file),
        "code_blocks": agg["code_blocks"],
        "syntax_valid_pct": _pct(agg["syntax_valid"], agg["code_blocks"]),
        "stutter_pct": _pct(agg["stutter_responses"], agg["responses"]),
        "repetition_pct": _pct(agg["repetition_responses"], agg["responses"]),
        "degraded_task_pct": _pct(degraded_tasks, len(per_file)),
        "per_file": per_file,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="dir of *.jsonl raw trajectories")
    ap.add_argument("--json", default="", help="write full scorecard JSON here")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    card = score_dir(args.raw)
    if args.json:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        json.dump(card, open(args.json, "w"), indent=2)  # noqa: SIM115  # close errors stay non-fatal until #10
    if not args.quiet:
        print(
            f"{card['raw_dir']}  ({card['n_trajectories']} trajectories, "
            f"{card['code_blocks']} code blocks)"
        )
        print(f"  syntax_valid : {card['syntax_valid_pct']:5.1f}%")
        print(f"  stutter      : {card['stutter_pct']:5.1f}%  (of responses)")
        print(f"  repetition   : {card['repetition_pct']:5.1f}%  (of responses)")
        print(f"  degraded     : {card['degraded_task_pct']:5.1f}%  (of trajectories)")


if __name__ == "__main__":
    main()
