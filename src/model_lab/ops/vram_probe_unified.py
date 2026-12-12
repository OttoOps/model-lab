"""Worst-case peak-VRAM probe for the gemma4_unified (12B dense) QLoRA SFT path.

src/model_lab/ops/vram_probe.py is wired to gemma4_moe_fused (the 19B MoE). This is
its dense twin: it imports the EXACT production builders from
model_lab.gemma4_unified.train_sft, pushes the N longest fitting examples each as a
batch=1 / grad_accum=1 optimizer step, and reports the allocator high-water mark so we
can pick --max-length that fits the 32GB 5090 with headroom.

    LD_LIBRARY_PATH=/usr/local/cuda-13/lib64 \
        .venv/bin/python -m model_lab.ops.vram_probe_unified \
        --model .models/gemma-4-12B-it-sft-kb-v13-merged \
        --data trajectories/sft/training_data_corpus_blend.jsonl \
        --max-length 12288 [--dry-run]
"""

import argparse
import shutil
import tempfile
from argparse import Namespace

from datasets import Dataset

from model_lab.gemma4_unified.train_sft import (
    build_model,
    build_sft_config,
    tokenized_length,
)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", default=".models/gemma-4-12B-it-sft-kb-v13-merged")
    ap.add_argument("--data", required=True)
    ap.add_argument("--max-length", type=int, default=12288)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument(
        "--n-longest",
        type=int,
        default=2,
        help="how many of the longest fitting examples to push through "
        "(each its own step)",
    )
    ap.add_argument("--headroom-gb", type=float, default=1.5)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    import json

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    rows = [json.loads(line) for line in open(args.data) if line.strip()]  # noqa: SIM115  # see #4
    lens = sorted(
        ((tokenized_length(tokenizer, r), r) for r in rows), key=lambda t: t[0]
    )
    fitting = [(length, r) for (length, r) in lens if length <= args.max_length]
    n = len(rows)
    print(
        f"length filter (<= {args.max_length} tok): keep {len(fitting)}/{n}  "
        f"longest fitting: {[length for length, _ in fitting[-5:]]}"
    )

    if args.dry_run:
        print("[dry-run] no model loaded, no GPU touched.")
        return 0

    import torch

    if not torch.cuda.is_available():
        print("CUDA not available; use --dry-run for length analysis.")
        return 2
    if not fitting:
        print(f"no examples fit under --max-length {args.max_length}.")
        return 1

    worst = [r for _, r in fitting[-max(1, args.n_longest) :]]
    worst_lens = [tokenized_length(tokenizer, r) for r in worst]
    print(
        f"probing {len(worst)} longest example(s), lengths={worst_lens} "
        f"at max_length={args.max_length}"
    )

    tmp = tempfile.mkdtemp(prefix="vram_probe_unified_")
    try:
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
            resume_from_checkpoint=None,
        )
        model, _ = build_model(targs)  # type: ignore[no-untyped-call]  # train_sft stays in the mypy baseline until #3 clears it
        ds = Dataset.from_list(
            [{"prompt": r["prompt"], "completion": r["completion"]} for r in worst]
        )
        sft_config = build_sft_config(targs)

        from trl import SFTTrainer

        trainer = SFTTrainer(
            model=model, args=sft_config, train_dataset=ds, processing_class=tokenizer
        )

        total = torch.cuda.get_device_properties(0).total_memory
        gib = 1024**3
        torch.cuda.reset_peak_memory_stats()
        try:
            trainer.train()
        except torch.cuda.OutOfMemoryError as e:
            print("\n" + "=" * 64)
            print(
                f"VERDICT: HARD OOM at max_length={args.max_length}, "
                f"longest={worst_lens[-1]} tok"
            )
            print(
                f"  device total: {total / gib:.2f} GiB  | "
                f"{type(e).__name__}: {str(e)[:160]}"
            )
            print("  => lower --max-length (drops the longest examples).")
            print("=" * 64)
            return 2

        reserved = torch.cuda.max_memory_reserved()
        alloc = torch.cuda.max_memory_allocated()
        limit = total - args.headroom_gb * gib
        spilled = reserved > total
        ok = reserved <= limit
        print("\n" + "=" * 64)
        print(
            f"VERDICT: {'PASS' if ok else 'FAIL'}  "
            f"(max_length={args.max_length}, longest={worst_lens[-1]} tok)"
        )
        print(f"  peak reserved : {reserved / gib:6.2f} GiB   <- gate on this")
        print(f"  peak allocated: {alloc / gib:6.2f} GiB")
        print(
            f"  device total  : {total / gib:6.2f} GiB   "
            f"(limit {limit / gib:.2f} GiB, headroom {args.headroom_gb})"
        )
        if spilled:
            print(
                "  ** reserved EXCEEDS device total: allocator spilled into shared "
                "sysmem; runs will crawl."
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
