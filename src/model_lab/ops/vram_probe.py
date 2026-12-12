"""Worst-case VRAM probe for the SFT pipeline.

WHY THIS EXISTS: a short N-step smoke that samples the *head* of a long-tailed length
distribution measures the memory FLOOR, not the peak. Peak per-step VRAM (batch=1) is
set by the single LONGEST sequence's activations. A smoke that never feeds a long
example cannot catch a spill that only happens at high token counts -- it returns a
confident false "plenty of headroom". This probe feeds the LONGEST example(s) through
one real training step (identical model/loss/optimizer setup, reused from train_sft)
and reports the true high-water mark, so "will this fit?" is decided BEFORE an
overnight run instead of 30% into one.

The honest metric is torch.cuda.max_memory_reserved(): the CUDA caching allocator's
high-water mark. On WSL2 the allocator can oversubscribe into shared system memory (a
"spill") that nvidia-smi cannot see -- but the allocator still counts it as reserved,
so reserved > device total is an unambiguous spill signal. We gate on reserved, not
nvidia-smi.

Usage:
    # Full GPU probe (needs a FREE GPU + the CUDA libs on the path):
    LD_LIBRARY_PATH=/usr/local/cuda-13/lib64 \
        .venv/bin/python -m model_lab.ops.vram_probe \
        --model .models/gemma-4-19B-REAP-fused \
        --data trajectories/sft/training_data_sharegpt.json \
        --max-length 7168 [--n-longest 1] [--headroom-gb 1.5]

    # CPU-only length analysis (no model load, safe to run anytime, even in training):
    .venv/bin/python -m model_lab.ops.vram_probe --data ... --max-length 7168 --dry-run

Exit code: 0 if peak reserved <= (device total - headroom); 1 if it would spill / lacks
headroom; 2 on a hard CUDA OOM during the step (definitive "does not fit").
"""

import argparse
import shutil
import sys as _sys
import tempfile
from argparse import Namespace
from typing import Any

from datasets import Dataset, load_dataset

# Importing train_sft sets TORCHDYNAMO_DISABLE and gives us the EXACT production
# builders, so the probe can never drift from what train_sft actually runs. --arch
# picks the trainer module (gemma4 = model_lab.gemma4_moe_fused.train_sft, qwen35 =
# model_lab.qwen35_moe_fused.train_sft); the builder signatures are identical.
_ARCH = (
    "qwen35"
    if "--arch" in _sys.argv and _sys.argv[_sys.argv.index("--arch") + 1] == "qwen35"
    else "gemma4"
)
if _ARCH == "qwen35":
    from model_lab.qwen35_moe_fused.train_sft import (
        build_model,
        build_sft_config,
    )
else:
    from model_lab.gemma4_moe_fused.train_sft import (
        build_model,
        build_sft_config,
    )
from model_lab.gemma4_moe_fused.train_sft import (  # noqa: E402
    _to_prompt_completion,
    tokenized_length,
)


def _percentile(sorted_vals: list[int], q: float) -> int:
    if not sorted_vals:
        return 0
    i = min(len(sorted_vals) - 1, int(len(sorted_vals) * q))
    return sorted_vals[i]


def _length_report(
    data_path: str, tokenizer: Any, max_length: int
) -> tuple[list[tuple[int, Any]], list[int]]:
    """Return (examples_with_len_sorted_desc, lengths_sorted_asc).

    Prints a distribution summary.
    """
    ds = load_dataset("json", data_files=data_path, split="train")
    ds = ds.map(_to_prompt_completion, remove_columns=ds.column_names)
    pairs = [(tokenized_length(tokenizer, ex), ex) for ex in ds]
    lens = sorted(p[0] for p in pairs)
    n = len(lens)
    kept = sum(1 for length in lens if length <= max_length)
    print(f"examples: {n}")
    print(
        f"  min={lens[0]}  median={_percentile(lens, 0.5)}  "
        f"p90={_percentile(lens, 0.9)}  "
        f"p99={_percentile(lens, 0.99)}  max={lens[-1]}"
    )
    print(f"  at --max-length {max_length}: keep {kept}/{n}  (drop {n - kept})")
    print(f"  longest 8: {lens[-8:]}")
    pairs.sort(key=lambda p: p[0], reverse=True)
    return pairs, lens


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--arch",
        choices=["gemma4", "qwen35"],
        default="gemma4",
        help="which trainer module supplies the builders "
        "(must be first parsed via sys.argv)",
    )
    ap.add_argument(
        "--model",
        default=".models/gemma-4-19B-REAP-fused"
        if _ARCH == "gemma4"
        else ".models/qwen36-35b-a3b-text-fused",
    )
    ap.add_argument("--data", default="trajectories/sft/training_data_sharegpt.json")
    ap.add_argument("--max-length", type=int, default=7168)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--expert-rank", type=int, default=16)
    ap.add_argument(
        "--n-longest",
        type=int,
        default=1,
        help="how many of the longest examples to push through (each as its own step). "
        "1 is enough for the worst-case single-sequence peak.",
    )
    ap.add_argument(
        "--headroom-gb",
        type=float,
        default=1.5,
        help="required free VRAM margin; fail if peak reserved exceeds (total - this).",
    )
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="CPU-only: print the length distribution and exit; do not load the model.",
    )
    args = ap.parse_args()

    # --- length analysis (CPU only) ---
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    pairs, _ = _length_report(args.data, tokenizer, args.max_length)

    if args.dry_run:
        print(
            "\n[dry-run] no model loaded, no GPU touched. Re-run without --dry-run "
            "on a free GPU for the real peak-VRAM measurement."
        )
        return 0

    # --- worst-case GPU probe ---
    import torch

    if not torch.cuda.is_available():
        print(
            "CUDA not available; cannot run the GPU probe. "
            "Use --dry-run for length analysis."
        )
        return 2

    fitting = [ex for (length, ex) in pairs if length <= args.max_length]
    if not fitting:
        print(
            f"no examples fit under --max-length {args.max_length}; nothing to probe."
        )
        return 1
    worst = fitting[: max(1, args.n_longest)]
    worst_lens = [tokenized_length(tokenizer, ex) for ex in worst]
    print(
        f"\nprobing {len(worst)} longest example(s), lengths={worst_lens} "
        f"at max_length={args.max_length}"
    )

    tmp = tempfile.mkdtemp(prefix="vram_probe_")
    try:
        # Namespace mirroring train_sft args: 1 example per step, grad_accum=1 so an
        # optimizer step (paged_adamw_8bit) actually fires within max_steps. Peak is
        # captured across the whole short run, so the longest example's footprint is
        # included regardless of sampler order.
        targs = Namespace(
            model=args.model,
            data=args.data,
            output=tmp,
            epochs=1.0,
            max_steps=len(worst),
            batch_size=1,
            grad_accum=1,
            lr=args.lr,
            max_length=args.max_length,
            rank=args.rank,
            alpha=args.alpha,
            expert_rank=args.expert_rank,
            resume_from_checkpoint=None,
        )

        model, _ = build_model(targs)  # type: ignore[no-untyped-call]  # train_sft stays in the mypy baseline until #3 clears it
        ds = Dataset.from_list(
            [{"prompt": ex["prompt"], "completion": ex["completion"]} for ex in worst]
        )
        sft_config = build_sft_config(targs)

        from trl import SFTTrainer

        trainer = SFTTrainer(
            model=model, args=sft_config, train_dataset=ds, processing_class=tokenizer
        )

        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.reset_peak_memory_stats()
        try:
            trainer.train()
        except torch.cuda.OutOfMemoryError as e:
            gib = 1024**3
            print("\n" + "=" * 64)
            print(
                f"VERDICT: HARD OOM at max_length={args.max_length}, "
                f"longest={worst_lens[0]} tok"
            )
            print(f"  device total: {total / gib:.2f} GiB")
            print(f"  {type(e).__name__}: {str(e)[:200]}")
            print(
                "  => this max_length does NOT fit. "
                "Lower --max-length (drops the longest examples)."
            )
            print("=" * 64)
            return 2

        gib = 1024**3
        reserved = torch.cuda.max_memory_reserved()
        alloc = torch.cuda.max_memory_allocated()
        limit = total - args.headroom_gb * gib
        spilled = reserved > total
        ok = reserved <= limit
        print("\n" + "=" * 64)
        print(
            f"VERDICT: {'PASS' if ok else 'FAIL'}  "
            f"(max_length={args.max_length}, longest={worst_lens[0]} tok)"
        )
        print(
            f"  peak reserved : {reserved / gib:6.2f} GiB   "
            f"<- gate on this (allocator high-water mark)"
        )
        print(f"  peak allocated: {alloc / gib:6.2f} GiB")
        print(f"  device total  : {total / gib:6.2f} GiB")
        print(
            f"  required free : {args.headroom_gb:.2f} GiB  "
            f"-> limit {limit / gib:.2f} GiB"
        )
        if spilled:
            print(
                "  ** reserved EXCEEDS device total: the allocator spilled into shared "
                "sysmem (invisible to nvidia-smi). Training will run but crawl on "
                "long-sequence steps."
            )
        elif not ok:
            print(
                "  insufficient headroom: real runs fragment/grow "
                "and will likely spill."
            )
        else:
            print("  fits with the requested headroom.")
        print("=" * 64)
        return 0 if ok else 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
