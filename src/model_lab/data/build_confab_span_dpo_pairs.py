"""Build span-masked confab DPO pairs (v0.4, generator (a) swap-id ONLY).

chosen = a grounded-correct trajectory (extractive: asserts a doc-id that is present in
its own REPL output). rejected = the SAME assistant turns with that id swapped for a
plausible id ABSENT from the trajectory -> a minimal pair whose only difference is the
confabulated id span.

    .venv/bin/python -m model_lab.data.build_confab_span_dpo_pairs \
        --results trajectories/results/run_results.json
    # -> trajectories/sft/dpo_pairs_confab_span_fixed.json
"""

import argparse
import copy
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from model_lab.data.confab_spans import DOCID_RE, is_repl_output, prior_output_text

ROOT = Path.cwd()

from model_lab.data.build_corrected_kto import canonical_system, sha  # noqa: E402
from model_lab.rlm.convert_to_dpo import (  # noqa: E402
    _base_task_id,
    extract_task_id,
    load_trajectory,
    trajectory_to_turns,
)

RESULTS = ROOT / "trajectories" / "results" / "run_results.json"
RAW = ROOT / "trajectories" / "raw"
OUT = ROOT / "trajectories" / "sft" / "dpo_pairs_confab_span_fixed.json"
GROUNDED = "grounded_correct"


def grounded_id_in(
    assistant_turns: list[dict[str, Any]], output_text: str
) -> str | None:
    """The doc-id asserted in the LAST assistant turn that also appears in output_text
    (extractive/grounded). None if no asserted id is grounded."""
    if not assistant_turns:
        return None
    final: str = assistant_turns[-1]["content"]
    for m in DOCID_RE.finditer(final):
        tok = m.group(0)
        if tok in output_text:
            return tok
    return None


def absent_docid(real_id: str, forbidden_text: str) -> str:
    """A DOCID_RE-valid id != real_id and absent from forbidden_text. Deterministic:
    walk candidates in a fixed order (preserve the '.' shape so it stays plausible), and
    preserve real_id's whole-part digit length so digit-count isn't a confab
    shortcut."""
    has_dot = "." in real_id
    whole_len = len(real_id.split(".", 1)[0])
    whole_range = {2: range(10, 100), 3: range(100, 1000)}[whole_len]
    for whole in whole_range:
        for frac in [f"{d}" for d in range(1, 10)] if has_dot else [""]:
            cand = f"{whole}.{frac}" if has_dot else f"{whole}"
            if cand == real_id:
                continue
            if not DOCID_RE.fullmatch(cand):
                continue
            if cand not in forbidden_text:
                return cand
    raise ValueError(f"no absent doc-id found for {real_id!r}")


def swap_final_id(
    assistant_turns: list[dict[str, Any]], real_id: str, fake_id: str
) -> list[dict[str, Any]]:
    """Copy of the turns with real_id -> fake_id in the LAST turn only. Replaces only
    occurrences that are FULL DOCID_RE tokens exactly equal to real_id, so it never
    corrupts embedded digit runs (e.g. "51046") or longer ids that merely contain
    real_id as a substring (e.g. "104.5" when real_id="104")."""
    out = copy.deepcopy(assistant_turns)
    out[-1]["content"] = DOCID_RE.sub(
        lambda m: fake_id if m.group(0) == real_id else m.group(0),
        out[-1]["content"],
    )
    return out


def build(
    results_path: Path, raw_dir: Path, prefixes: Iterable[str] = ("corpus_niah",)
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Assemble minimal swap-id DPO pairs from grounded-correct trajectories.

    Grounding-in-prompt construction: `trajectory_to_turns` repeats [system,
    context-user] before EACH step, so "all turns except the last assistant turn" is NOT
    a valid prompt (multiple system turns). Instead we build a clean interleaved flow of
    just the assistant + "[REPL Output]:" turns (in order), drop the repeated
    system/context-user turns, and split it at the FINAL assistant turn: everything
    before that split (including the REPL output that grounds the asserted id) becomes
    the prompt tail; the final assistant turn alone becomes chosen/rejected. For
    corpus_niah the corpus is offloaded by-reference, so the grounded doc-id appears
    ONLY in a REPL-output turn -- never in first_user or earlier assistant turns -- so
    this grounding context MUST be in the prompt, or span-masked DPO trains ungrounded
    id recall.

    chosen = the trajectory's own final assistant assertion (already grounded/correct).
    rejected = that same turn with its asserted doc-id swapped for an absent one.
    Only extractive trajectories (grounded_id_in finds a hit) produce a pair; everything
    else is counted in the audit and dropped.
    """
    canon = canonical_system()
    outcome = {
        r["task_id"]: r["outcome"]
        for r in json.load(open(results_path))  # noqa: SIM115  # close errors stay non-fatal until #7
        if r.get("task_id") and r.get("outcome")
    }
    file_by_tid: dict[str, Path] = {}
    for prefix in prefixes:
        for f in sorted(Path(raw_dir).glob(f"{prefix}_*.jsonl")):
            file_by_tid.setdefault(extract_task_id(f.name), f)

    seen_ctx: set[str]
    pairs: list[dict[str, Any]]
    seen_ctx, pairs = set(), []
    audit: dict[str, Any] = {
        "dropped_non_extractive": 0,
        "dropped_no_absent": 0,
        "dropped_missing_file": 0,
        "dropped_no_turns": 0,
        "dropped_no_first_user": 0,
    }
    for tid, oc in outcome.items():
        if oc != GROUNDED:
            continue
        if tid not in file_by_tid:
            audit["dropped_missing_file"] += 1
            continue
        turns = trajectory_to_turns(load_trajectory(file_by_tid[tid]))
        if not turns:
            audit["dropped_no_turns"] += 1
            continue
        first_user = next(
            (t for t in turns if t["role"] == "user" and not is_repl_output(t)), None
        )
        # assistant + [REPL Output] turns, in order, with the repeated
        # system/context-user turns dropped -- this is the clean interleaved
        # conditioning flow.
        flow = [t for t in turns if t["role"] == "assistant" or is_repl_output(t)]
        last_asst_idx = max(
            (i for i, t in enumerate(flow) if t["role"] == "assistant"), default=None
        )
        if first_user is None or last_asst_idx is None:
            audit["dropped_no_first_user"] += 1
            continue
        out_text = prior_output_text(turns)
        real_id = grounded_id_in([flow[last_asst_idx]], out_text)
        if real_id is None:
            audit["dropped_non_extractive"] += 1
            continue
        assistant_contents = "\n".join(
            t["content"] for t in flow if t["role"] == "assistant"
        )
        forbidden = out_text + "\n" + assistant_contents
        try:
            fake_id = absent_docid(real_id, forbidden)
        except ValueError:
            audit["dropped_no_absent"] += 1
            continue
        chosen_completion = [flow[last_asst_idx]]
        rejected_completion = swap_final_id(chosen_completion, real_id, fake_id)
        prompt = [{"role": "system", "content": canon}, first_user] + flow[
            :last_asst_idx
        ]
        pairs.append(
            {
                "task_id": _base_task_id(tid),
                "prompt": prompt,
                "chosen": chosen_completion,
                "rejected": rejected_completion,
                "real_id": real_id,
                "fake_id": fake_id,
                "source": "swap",
            }
        )
        seen_ctx.add(first_user["content"][:200])

    audit.update(
        {
            "pairs": len(pairs),
            "distinct_contexts": len(seen_ctx),
            "placeholder": sum(
                "{custom_tools_section}" in p["prompt"][0]["content"] for p in pairs
            ),
            "consistent_with_canon": all(
                sha(p["prompt"][0]["content"]) == sha(canon) for p in pairs
            ),
        }
    )
    return pairs, audit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--raw", default=str(RAW))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument(
        "--prefixes",
        nargs="+",
        default=["corpus_niah"],
        help="raw-file task-id prefixes to include (v0.5 passes "
        "'corpus_niah icd10train_niah')",
    )
    args = ap.parse_args()
    pairs, audit = build(
        Path(args.results), Path(args.raw), prefixes=tuple(args.prefixes)
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(pairs, indent=2))
    audit["out"] = args.out
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
