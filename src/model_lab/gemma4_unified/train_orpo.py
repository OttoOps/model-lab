"""Hand-rolled QLoRA ORPO for dense gemma-4 12B on a single 32GB GPU.

ORPO (Hong et al.) is reference-model-free, so unlike train_dpo.py there is NO
reference-logp precompute pass - we never disable the adapter. The loss depends
only on the policy's own length-normalized log-probs of chosen/rejected. We reuse
the DPO separate-backward trick: get the two scalar coefficients (dL/ds_c, dL/ds_r)
from orpo_coeffs, then backward each side's differentiable sum-logp scaled by its
coefficient. This avoids materialising the [seq x 262144] logits tensor.

    python -m model_lab.gemma4_unified.train_orpo \
        --model .models/gemma-4-12B-it-cpt-sft-kb-v7-merged \
        --data trajectories/orpo/stutter_pairs.json \
        --output .models/gemma-4-12B-it-cpt-sft-orpo-kb-v7
        [--max-pairs 4]   # smoke

HARD RULES: gradient checkpointing mandatory; never set expandable_segments.
"""

import os

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import argparse
import json
from collections.abc import Callable

import bitsandbytes as bnb
import torch
from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
from transformers import get_linear_schedule_with_warmup

from model_lab.gemma4_moe_fused.vram_watchdog import VRAMWatchdog
from model_lab.gemma4_unified.orpo_loss import orpo_coeffs, orpo_loss
from model_lab.gemma4_unified.train_dpo import (
    SOFTCAP,
    TRAINING_LOG,
    MetricsWatchdog,
    _encode_pair,
    _rotate_checkpoints,
    _save_checkpoint,
    _selfcheck_flce,
    _seq_logp,
    build_model,
)


def make_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=".models/gemma-4-12B-it-cpt-sft-kb-v7-merged")
    ap.add_argument("--data", default="trajectories/orpo/stutter_pairs.json")
    ap.add_argument("--output", default=".models/gemma-4-12B-it-cpt-sft-orpo-kb-v7")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--max-pairs", type=int, default=-1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument(
        "--lam", type=float, default=0.1, help="ORPO odds-ratio weight (lambda)."
    )
    ap.add_argument("--max-length", type=int, default=8192)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--empty-cache-pairs", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=4)
    ap.add_argument("--keep-last", type=int, default=5)
    ap.add_argument("--resume", default="")
    ap.add_argument("--device-gb", type=float, default=31.84)
    ap.add_argument("--spill-limit-gb", type=float, default=8.0)
    return ap


def main() -> None:
    args = make_parser().parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    device = torch.device("cuda:0")

    with open(TRAINING_LOG, "a") as training_log:

        def _log(msg: str) -> None:
            print(msg, flush=True)
            training_log.write(msg + "\n")
            training_log.flush()

        _train(args, device, _log)


def _train(
    args: argparse.Namespace, device: "torch.device", _log: Callable[[str], None]
) -> None:
    watchdog = VRAMWatchdog(
        device_gb=args.device_gb,
        spill_limit_gb=args.spill_limit_gb,
        log_fn=lambda m: _log(f"[watchdog] {m}"),
    )
    metrics_wd = MetricsWatchdog(log_fn=_log)

    model, tokenizer = build_model(args)
    lm_head_w = model.get_output_embeddings().weight
    flce = LigerFusedLinearCrossEntropyLoss(
        reduction="sum", ignore_index=-100, softcap=SOFTCAP
    )
    _selfcheck_flce(model, lm_head_w, flce, device)

    with open(args.data) as f:
        raw = json.load(f)
    data: list[dict[str, tuple[list[int], int, int]]]
    data, dropped = [], 0
    for x in raw:
        ce = _encode_pair(tokenizer, x["prompt"], x["chosen"], args.max_length)
        re = _encode_pair(tokenizer, x["prompt"], x["rejected"], args.max_length)
        if ce is None or re is None:
            dropped += 1
            continue
        data.append(
            {
                "chosen": (ce[0], ce[1], len(ce[0]) - ce[1]),
                "rejected": (re[0], re[1], len(re[0]) - re[1]),
            }
        )
    print(
        f"dataset: {len(data)} pairs kept, {dropped} dropped (>{args.max_length} tok)"
    )
    if args.max_pairs > 0:
        data = data[: args.max_pairs]
        print(f"smoke: capped to {len(data)} pairs")

    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = bnb.optim.AdamW8bit(params, lr=args.lr, weight_decay=0.0)
    steps_per_epoch = max(1, len(data) // args.grad_accum)
    total_steps = (
        args.max_steps if args.max_steps > 0 else int(steps_per_epoch * args.epochs)
    )
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)

    step, micro, done = 0, 0, False
    opt.zero_grad()
    for _epoch in range(int(args.epochs) + 1 if args.max_steps <= 0 else 10**9):
        if done:
            break
        for ex in data:
            c_ids, c_plen, c_len = ex["chosen"]
            r_ids, r_plen, r_len = ex["rejected"]
            with torch.no_grad():
                s_c = _seq_logp(model, lm_head_w, flce, c_ids, c_plen, device).item()
                s_r = _seq_logp(model, lm_head_w, flce, r_ids, r_plen, device).item()
            g_c, g_r = orpo_coeffs(s_c, s_r, c_len, r_len, args.lam)
            g_c /= args.grad_accum
            g_r /= args.grad_accum
            pc = _seq_logp(model, lm_head_w, flce, c_ids, c_plen, device)
            (pc * g_c).backward()
            pr = _seq_logp(model, lm_head_w, flce, r_ids, r_plen, device)
            (pr * g_r).backward()
            loss = orpo_loss(
                torch.tensor(s_c), torch.tensor(s_r), c_len, r_len, args.lam
            ).item()
            margin = (s_c / c_len) - (s_r / r_len)
            micro += 1
            if args.empty_cache_pairs and micro % args.empty_cache_pairs == 0:
                # synchronize first: freeing the allocator while async kernels are
                # still in flight faults cublas (CUBLAS_STATUS_EXECUTION_FAILED) on the
                # sm_120/WSL2/torch-2.10 stack. sync drains in-flight work, then
                # empty_cache is safe.
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            if watchdog.check(step=micro) == "stop":
                _save_checkpoint(
                    os.path.join(args.output, f"checkpoint-{step}"),
                    model,
                    tokenizer,
                    opt,
                    sched,
                    step,
                    micro,
                    [],
                )
                _log(
                    f"[watchdog] emergency stop at micro {micro}, step {step}. "
                    f"{watchdog.summary()}"
                )
                done = True
                break
            if micro % args.grad_accum == 0:
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
                acc = 1.0 if margin > 0 else 0.0
                _log(
                    f"orpo step {step}/{total_steps} loss {loss:.4f} "
                    f"margin {margin:.3f} "
                    f"chosen>rejected {acc:.0f} lr {sched.get_last_lr()[0]:.2e} "
                    f"vram_reserved {torch.cuda.memory_reserved() / 1e9:.2f}"
                )
                if args.save_every and step % args.save_every == 0:
                    _save_checkpoint(
                        os.path.join(args.output, f"checkpoint-{step}"),
                        model,
                        tokenizer,
                        opt,
                        sched,
                        step,
                        micro,
                        [],
                    )
                    _rotate_checkpoints(args.output, args.keep_last)
                metrics_wd.feed(step, loss, margin, acc)
                if step >= total_steps:
                    done = True
                    break

    os.makedirs(args.output, exist_ok=True)
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    print(f"Saved ORPO adapter to {args.output}")


if __name__ == "__main__":
    main()
