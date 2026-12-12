"""Build single-turn FORMAT/STRUCTURE DPO pairs to fix the prompt-phrasing /
response-structure brittleness of the KB DPO.

The content pairs (dpo_pairs_trl.json) contrast only on task content; both sides usually
share the ```repl format, so DPO learned content prefs and eroded format robustness -
checkpoint-13 emits an unparseable `<|tool_call>call:repl{...}` first move under the
rlms DEFAULT prompt (which only differs from the training prompt by dropping the second
`ORCHESTRATOR_PROMPT` system message and being more verbose). These pairs put the ENTIRE
DPO gradient on the first move:

    chosen   = a well-formed single ```repl block (harvested from real teacher first
               moves)
    rejected = the SAME move corrupted into a structure failure, OR a real harvested
               degenerate move

across several prompt PHRASINGS (system-message compositions + paraphrases), so the
model learns to emit ```repl regardless of how the orchestrator prompt is worded. Output
is the TRL schema {prompt, chosen, rejected}, single assistant turn per side; blended
~1:1 with the content pairs.

    # writes format + combined pools, prints QC
    python -m model_lab.rlm.build_format_dpo

Approach A from the spec: corruption + harvest, positives reused from trajectories/raw.
"""

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

from prehend.utils.prompts import RLM_SYSTEM_PROMPT

# Orchestrator/comprehension prompts the model was trained with (import to avoid
# copy-drift).
from model_lab.rlm.generate import COMPREHENSION_PROMPT, ORCHESTRATOR_PROMPT

ROOT = Path.cwd()
RAW_DIR = ROOT / "trajectories" / "raw"
CONTENT_PAIRS = ROOT / "trajectories" / "sft" / "dpo_pairs_trl.json"
HARVEST_DIR = ROOT / "benchmarks" / "gemma-4-19b-reap-dpo-kb" / "raw"
OUT_FORMAT = ROOT / "trajectories" / "sft" / "dpo_pairs_format_trl.json"
OUT_COMBINED = ROOT / "trajectories" / "sft" / "dpo_pairs_combined_trl.json"

SEED = 13  # checkpoint-13, for memorable determinism

# A couple of short hand-written paraphrases that still demand the ```repl contract, so
# the model learns the RULE (one repl block, wait for output) is invariant to wording,
# not tied to one prompt.
PARAPHRASE_TERSE = (
    "You solve tasks by writing Python in a REPL over a `context` variable. Each "
    "turn: write EXACTLY ONE ```repl code block and nothing else, then stop and wait "
    "for the printed output before continuing. Only ```repl fences are executed. Give "
    "your final answer when ready."
)
PARAPHRASE_VERBOSE = (
    "You are an analyst working a large `context` interactively in a Python REPL. "
    "Think briefly, then emit a single fenced ```repl block to run code; the system "
    "runs it and returns the output, then you continue. Rules: one ```repl block per "
    "message, use print() to inspect, never use ```python (it is not executed), and "
    "stop after each block to await results."
)

# Prompt PHRASINGS = system-message compositions the model must be robust to. The first
# is the rlms DEFAULT (what benchmark.py sends - the one that exposed the bug); others
# vary composition/wording.
PHRASINGS: dict[str, list[str]] = {
    "default_rlm_only": [RLM_SYSTEM_PROMPT],  # benchmark.py default (breaker)
    "train_rlm_plus_orch": [
        RLM_SYSTEM_PROMPT,
        ORCHESTRATOR_PROMPT,
    ],  # training composition
    "orch_only": [ORCHESTRATOR_PROMPT],
    "rlm_plus_comprehension": [RLM_SYSTEM_PROMPT, COMPREHENSION_PROMPT],
    "paraphrase_terse": [PARAPHRASE_TERSE],
    "paraphrase_verbose": [PARAPHRASE_VERBOSE],
}

_REPL_BLOCK = re.compile(r"```repl[ \t]*\n(.*?)\n```", re.DOTALL)


def parse_repl_blocks(text: str) -> list[str]:
    """Return the code bodies of well-formed ```repl fenced blocks in `text`."""
    return _REPL_BLOCK.findall(text)


def is_valid_first_move(text: str) -> bool:
    """A valid first move is EXACTLY one ```repl block and no stray second fence /
    tool-call syntax."""
    blocks = parse_repl_blocks(text)
    if len(blocks) != 1:
        return False
    if "<|tool_call" in text or "call:repl{" in text or "```python" in text:
        return False
    # nothing but optional short prose may precede; reject if there is a second ```
    # fence of any kind
    return text.count("```") == 2


# ---- Negatives ----
# Corrupt a valid `code` body / its ```repl block into each structure failure.


def neg_tool_call_wrap(code: str) -> str:
    one = " ".join(code.split())
    return f'<|tool_call>call:repl{{code: "{one}"}}<tool_call|>'


def neg_python_fence(code: str) -> str:
    return f"```python\n{code}\n```"


def neg_duplicate_block(code: str) -> str:
    b = f"```repl\n{code}\n```"
    return b + "\n\n" + b


def neg_no_fence(code: str) -> str:
    return code  # raw code, no fence at all


def neg_thinking_only(code: str) -> str:
    return (
        "Let me think about how to approach this. I should examine the structure of "
        "the context first and decide on a chunking strategy before writing any code."
    )


# NOTE: "block + trailing chatter" is intentionally NOT a negative - the harness still
# extracts and runs the single ```repl block, so it is not a structure FAILURE (the
# selfcheck flags it as a valid chosen-like response). Every corruption below genuinely
# breaks the ```repl parse.
CORRUPTIONS = {
    "tool_call_wrap": neg_tool_call_wrap,
    "python_fence": neg_python_fence,
    "duplicate_block": neg_duplicate_block,
    "no_fence": neg_no_fence,
    "thinking_only": neg_thinking_only,
}


def harvest_positives(
    limit_per_task: int = 1, raw_dir: Path | None = None
) -> list[tuple[str, str]]:
    """Return (task_id, code_body) for valid first ```repl moves in teacher
    trajectories."""
    raw_dir = raw_dir or RAW_DIR
    out: list[tuple[str, str]] = []
    if not raw_dir.exists():
        return out
    for f in sorted(raw_dir.glob("*.jsonl")):
        task_id = f.name.split("_2026")[0]
        try:
            recs = [json.loads(line) for line in f.open()]
        except Exception:
            continue
        for r in recs[1:]:  # rec0 is metadata
            resp = r.get("response", "")
            if is_valid_first_move(resp):
                out.append((task_id, parse_repl_blocks(resp)[0]))
                break
    return out


def harvest_real_negatives() -> list[str]:
    """Extract real degenerate/<|tool_call> first moves from the failed-eval raw
    trajectories."""
    negs: list[str] = []
    seen: set[str] = set()
    if not HARVEST_DIR.exists():
        return negs
    for f in sorted(HARVEST_DIR.glob("*.jsonl")):
        try:
            recs = [json.loads(line) for line in f.open()]
        except Exception:
            continue
        for r in recs[1:]:
            resp = str(r.get("response", "")).strip()
            if not resp or is_valid_first_move(resp):
                continue
            if (
                "<|tool_call" in resp
                or "call:repl{" in resp
                or len(parse_repl_blocks(resp)) != 1
            ):
                key = resp[:200]
                if key not in seen:
                    seen.add(key)
                    negs.append(resp[:2000])  # cap runaway repeats
                break
    return negs


def make_pair(
    phrasing: list[str], chosen_text: str, rejected_text: str
) -> dict[str, Any]:
    return {
        "prompt": [{"role": "system", "content": p} for p in phrasing],
        "chosen": [{"role": "assistant", "content": chosen_text}],
        "rejected": [{"role": "assistant", "content": rejected_text}],
    }


def _sample_round_robin(
    rng: random.Random, cands: list[tuple[str, dict[str, Any]]], budget: int
) -> list[dict[str, Any]]:
    """Round-robin across sub-strata (cat|negative-type) within one phrasing to fill
    `budget`."""
    sub: dict[str, list[dict[str, Any]]] = {}
    for key, pair in cands:
        sub.setdefault(key, []).append(pair)
    for v in sub.values():
        rng.shuffle(v)
    subkeys = sorted(sub)
    rng.shuffle(subkeys)
    out: list[dict[str, Any]] = []
    n = 0
    while n < budget and any(sub.values()):
        for k in subkeys:
            if sub[k]:
                out.append(sub[k].pop())
                n += 1
                if n >= budget:
                    break
    return out


def build(target: int, default_frac: float = 0.6) -> list[dict[str, Any]]:
    """default_frac of the format pairs use the bare RLM_SYSTEM_PROMPT
    (default_rlm_only) - the ONLY prompt benchmark.py actually sends and the one v2
    still failed; the rest spread over the other phrasings for generalization (v2
    already nailed those)."""
    rng = random.Random(SEED)
    positives = harvest_positives()
    real_negs = harvest_real_negatives()
    if not positives:
        raise SystemExit(f"no valid teacher first moves found in {RAW_DIR}")
    print(
        f"positives: {len(positives)} teacher first-moves | real harvested negatives: "
        f"{len(real_negs)}"
    )

    # Enumerate candidates per phrasing (positive x negative-type), tagged by
    # cat|negative-type.
    by_phrasing: dict[str, list[tuple[str, dict[str, Any]]]] = {
        p: [] for p in PHRASINGS
    }
    for task_id, code in positives:
        chosen_text = f"```repl\n{code}\n```"
        cat = task_id.split("_")[0]
        for pname, phrasing in PHRASINGS.items():
            for cname, fn in CORRUPTIONS.items():
                rej = fn(code)
                if rej.strip() == chosen_text.strip():
                    continue
                by_phrasing[pname].append(
                    (f"{cat}|{cname}", make_pair(phrasing, chosen_text, rej))
                )
            if real_negs:  # one real harvested negative per (task,phrasing), rotated
                rej = real_negs[(hash(task_id) ^ hash(pname)) % len(real_negs)]
                by_phrasing[pname].append(
                    (f"{cat}|harvested", make_pair(phrasing, chosen_text, rej))
                )

    # Phrasing budgets: default_rlm_only gets default_frac; the other phrasings split
    # the remainder.
    n_default = round(target * default_frac)
    others = [p for p in PHRASINGS if p != "default_rlm_only"]
    n_each = max(1, (target - n_default) // len(others))
    budgets = {"default_rlm_only": n_default, **{p: n_each for p in others}}

    picked = []
    for pname, budget in budgets.items():
        picked += _sample_round_robin(rng, by_phrasing.get(pname, []), budget)
    rng.shuffle(picked)
    return picked


def selfcheck(pairs: list[dict[str, Any]]) -> None:
    """Every chosen is one valid ```repl block; every rejected FAILS that; no
    chosen==rejected."""
    bad = 0
    for p in pairs:
        c = p["chosen"][0]["content"]
        r = p["rejected"][0]["content"]
        if not is_valid_first_move(c):
            print("  BAD chosen (not a single valid ```repl):", repr(c[:80]))
            bad += 1
        if is_valid_first_move(r):
            print("  BAD rejected (parses as valid ```repl):", repr(r[:80]))
            bad += 1
        if c.strip() == r.strip():
            print("  BAD chosen==rejected")
            bad += 1
    if bad:
        raise SystemExit(f"selfcheck FAILED: {bad} bad pairs")
    print(
        f"selfcheck OK: {len(pairs)} pairs, all chosen valid / rejected invalid / "
        "distinct"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--target",
        type=int,
        default=90,
        help="number of format pairs to emit (~content count)",
    )
    args = ap.parse_args()

    pairs = build(args.target)

    # Strata report (phrasing x negative-type) for balance review.
    from collections import Counter

    phr: Counter[tuple[int, str]] = Counter()
    neg: Counter[str] = Counter()
    for p in pairs:
        nsys = len(p["prompt"])
        first = p["prompt"][0]["content"][:40]
        phr[(nsys, first[:24])] += 1
        rc = p["rejected"][0]["content"]
        if "<|tool_call" in rc and "code:" in rc and rc.startswith("<|tool_call"):
            neg["tool_call/harvested"] += 1
        elif "```python" in rc:
            neg["python_fence"] += 1
        elif rc.count("```repl") >= 2:
            neg["duplicate_block"] += 1
        elif "```" not in rc and "<|tool_call" not in rc:
            neg["no_fence_or_thinking"] += 1
        elif "wait for the output" in rc:
            neg["trailing_chatter"] += 1
        else:
            neg["other"] += 1
    print("=== negative-type strata ===")
    [print(f"  {k}: {v}") for k, v in neg.most_common()]
    print("=== phrasing strata (n_sys_msgs, head) ===")
    [print(f"  {k}: {v}") for k, v in phr.most_common()]

    selfcheck(pairs)
    OUT_FORMAT.write_text(json.dumps(pairs, indent=2))
    print(f"wrote {len(pairs)} format pairs -> {OUT_FORMAT}")

    content = json.loads(CONTENT_PAIRS.read_text())
    combined = content + pairs
    random.Random(SEED).shuffle(combined)
    OUT_COMBINED.write_text(json.dumps(combined, indent=2))
    print(
        f"wrote {len(combined)} combined pairs ({len(content)} content + {len(pairs)} "
        f"format) -> {OUT_COMBINED}"
    )


if __name__ == "__main__":
    main()
