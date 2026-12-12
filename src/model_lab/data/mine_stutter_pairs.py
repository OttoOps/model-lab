"""Mine real .lower()() decode stutters from traced trajectories into ORPO pairs.

rejected = the real stuttered assistant turn (verbatim); chosen = the same turn with
the stutter minimally repaired (collapse runs of '()' to a single '()'). chosen and
rejected differ ONLY within the stutter span, so the pair encodes the decode token
sequence and CANNOT encode strategy - the structural guard against the DPO collapse
('avoid everything the 12B does').

Runaway spirals (response > --max-chars) are skipped: they can't be cleanly repaired
and would teach length preference, not stutter discrimination.

    python -m model_lab.data.mine_stutter_pairs \
        --globs '/tmp/kb-ask-tests/traj/*.jsonl' \
        --out trajectories/orpo/stutter_pairs.json
"""

import argparse
import glob
import json
import os
import re
from typing import Any

# A stutter is one or more empty-call '()' immediately following an empty call.
_STUTTER = re.compile(r"\(\)(?:\(\))+")

_ZEROARG = re.compile(r"\.\w+\(\)")
# prefer string-ish zero-arg methods so the synthetic stutter matches the real
# .lower()() failure
_STRING_METHODS = (
    "lower",
    "upper",
    "strip",
    "lstrip",
    "rstrip",
    "title",
    "split",
    "splitlines",
    "keys",
    "values",
    "items",
)


def has_stutter(text: str) -> bool:
    return _STUTTER.search(text) is not None


def collapse_stutter(text: str) -> str:
    """Collapse any run of consecutive empty calls '()()...' down to a single '()'."""
    return _STUTTER.sub("()", text)


def mine_file(path: str, max_chars: int = 20_000) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("type") != "iteration":
                continue
            resp = rec.get("response") or ""
            if not has_stutter(resp) or len(resp) > max_chars:
                continue
            repaired = collapse_stutter(resp)
            if repaired == resp or has_stutter(repaired):
                continue  # repair was a no-op or left residual markers
            prompt = rec.get("prompt") or []
            if not prompt:
                continue
            pairs.append(
                {
                    "prompt": prompt,
                    "chosen": [{"role": "assistant", "content": repaired}],
                    "rejected": [{"role": "assistant", "content": resp}],
                }
            )
    return pairs


def synthesize_stutter(text: str) -> str | None:
    """Inject one '()' after a real zero-arg method call to mimic the decode stutter.

    Returns the corrupted text (minimal-contrast: differs from `text` by exactly '()'),
    or None if `text` has no zero-arg method call or is already stuttered. Prefers a
    string-method call (matching the real .lower()() failure) when one is present.
    """
    if has_stutter(text):
        return None
    chosen: re.Match[str] | None = None
    for m in _ZEROARG.finditer(text):
        name = m.group(0)[1:-2]  # strip leading '.' and trailing '()'
        if name in _STRING_METHODS:
            chosen = m
            break
    if chosen is None:
        chosen = _ZEROARG.search(text)
    if chosen is None:
        return None
    return text[: chosen.end()] + "()" + text[chosen.end() :]


def mine_synthetic_candidates(
    path: str, max_chars: int = 20_000
) -> list[dict[str, Any]]:
    """From CLEAN (non-stuttered) turns, synthesize minimal-contrast negatives."""
    out: list[dict[str, Any]] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("type") != "iteration":
                continue
            resp = rec.get("response") or ""
            if has_stutter(resp) or len(resp) > max_chars:
                continue
            corrupted = synthesize_stutter(resp)
            if corrupted is None:
                continue
            prompt = rec.get("prompt") or []
            if not prompt:
                continue
            out.append(
                {
                    "prompt": prompt,
                    "chosen": [{"role": "assistant", "content": resp}],
                    "rejected": [{"role": "assistant", "content": corrupted}],
                }
            )
    return out


def _trim_prompt(
    prompt: list[dict[str, Any]], max_chars: int, max_system_chars: int = 0
) -> list[dict[str, Any]]:
    """Bound a prompt to ~max_chars by keeping the first (system/task) turn plus the
    most-recent turns that fit in the budget.

    Deep-iteration REPL prompts carry many turns of document-dump tool results, pushing
    sequences past the 32GB-VRAM backward ceiling. The stutter-discrimination signal is
    in the (untrimmed) completion, and the relevant conditioning is the *recent* code +
    tool results, so dropping older turns is lossless for the objective - and it also
    matches the real failure, which always occurs at shallow (iteration-2) contexts.
    Leading assistant turns in the kept tail are dropped so it begins with a user turn
    (valid after the system turn for the chat template).

    max_system_chars (if > 0) caps the first turn separately and more aggressively than
    max_chars: the ~10K-char system prompt is a fixed ~3400-token floor on every
    sequence that alone makes long-context ORPO OOM on 32GB. Keeping its functional head
    (the REPL/code-format contract) and dropping the verbose tail brings sequences into
    a trainable range while leaving budget for diverse recent turns. (Train/inference
    note: inference sends the full system prompt; the .lower()() discrimination is a
    local token-level behavior expected to transfer, validated by the traced-q1 gate.)
    """
    if not prompt:
        return prompt
    first = prompt[0]
    head_cap = max_system_chars if max_system_chars > 0 else max_chars
    head = {**first, "content": (first.get("content") or "")[:head_cap]}
    budget = max_chars - len(head["content"])
    kept_rev: list[dict[str, Any]] = []
    for m in reversed(prompt[1:]):
        c = m.get("content") or ""
        if kept_rev and len(c) > budget:
            break
        kept_rev.append({**m, "content": c[:max_chars]})
        budget -= len(c)
        if budget <= 0:
            break
    tail = list(reversed(kept_rev))
    while tail and tail[0].get("role") == "assistant":
        tail = tail[1:]
    return [head] + tail


def _has_empty_message(pair: dict[str, Any]) -> bool:
    """True if any message in prompt/chosen/rejected has empty or whitespace-only
    content."""
    for key in ("prompt", "chosen", "rejected"):
        for m in pair[key]:
            c = m.get("content")
            if c is None or not str(c).strip():
                return True
    return False


def _dedup(pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str]]
    out: list[dict[str, Any]]
    seen, out = set(), []
    for p in pairs:
        key = (json.dumps(p["prompt"], sort_keys=True), p["rejected"][0]["content"])
        if key in seen:
            continue
        seen.add(key)
        out.append(p)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--globs", nargs="+", default=["/tmp/kb-ask-tests/traj/*.jsonl"])
    ap.add_argument("--out", default="trajectories/orpo/stutter_pairs.json")
    ap.add_argument("--max-chars", type=int, default=20_000)
    ap.add_argument(
        "--synthetic-topup",
        type=int,
        default=0,
        help="add up to N synthetic minimal-contrast pairs from clean turns (0=off)",
    )
    ap.add_argument(
        "--max-prompt-chars",
        type=int,
        default=0,
        help=(
            "bound each prompt to ~N chars (system turn + most-recent turns) to fit "
            "VRAM (0=off)"
        ),
    )
    ap.add_argument(
        "--max-system-chars",
        type=int,
        default=0,
        help=(
            "cap the first (system) turn to N chars separately - drops the verbose "
            "tail of the ~10K-char system floor while keeping its functional head "
            "(0=use --max-prompt-chars)"
        ),
    )
    args = ap.parse_args()

    files = sorted({f for g in args.globs for f in glob.glob(g)})
    print(f"scanning {len(files)} trajectory files")
    all_pairs: list[dict[str, Any]] = []
    for path in files:
        got = mine_file(path, args.max_chars)
        if got:
            print(f"  {os.path.basename(path)}: {len(got)} stutter turns")
        all_pairs.extend(got)
    pairs = _dedup(all_pairs)
    # drop pairs with empty/whitespace-only messages (DPO pre-flight + gemma role
    # alternation)
    pairs = [p for p in pairs if not _has_empty_message(p)]
    n_real = len(pairs)
    n_syn = 0

    if args.synthetic_topup > 0:
        # gather synthetic candidates per file for round-robin diversity
        per_file: list[list[dict[str, Any]]] = []
        for path in files:
            cands = [
                c
                for c in mine_synthetic_candidates(path, args.max_chars)
                if not _has_empty_message(c)
            ]
            if cands:
                per_file.append(cands)
        # build dedup key set from real pairs
        seen = {
            (json.dumps(p["prompt"], sort_keys=True), p["chosen"][0]["content"])
            for p in pairs
        }
        # round-robin across files until topup target or candidates exhausted
        indices = [0] * len(per_file)
        needed = args.synthetic_topup
        added = True
        while needed > 0 and added:
            added = False
            for fi, cands in enumerate(per_file):
                if needed <= 0:
                    break
                while indices[fi] < len(cands):
                    c = cands[indices[fi]]
                    indices[fi] += 1
                    key = (
                        json.dumps(c["prompt"], sort_keys=True),
                        c["chosen"][0]["content"],
                    )
                    if key not in seen:
                        seen.add(key)
                        pairs.append(c)
                        n_syn += 1
                        needed -= 1
                        added = True
                        break

    if args.max_prompt_chars > 0:
        pairs = [
            {
                **p,
                "prompt": _trim_prompt(
                    p["prompt"], args.max_prompt_chars, args.max_system_chars
                ),
            }
            for p in pairs
        ]
        pairs = [p for p in pairs if not _has_empty_message(p)]
        pairs = _dedup(pairs)  # trimming may merge previously-distinct contexts

    n_ctx = len({json.dumps(p["prompt"], sort_keys=True) for p in pairs})
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(pairs, open(args.out, "w"), indent=1)  # noqa: SIM115  # close errors stay non-fatal until #7
    print(
        f"wrote {len(pairs)} pairs ({n_real} real + {n_syn} synthetic, "
        f"{n_ctx} distinct prompt contexts) -> {args.out}"
    )


if __name__ == "__main__":
    main()
