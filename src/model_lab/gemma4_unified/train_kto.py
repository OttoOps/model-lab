"""Hand-rolled QLoRA KTO for dense gemma-4 models (e.g. 12B) on a single 32GB GPU.

KTO (Kahneman-Tversky Optimization, Ethayarajh et al. 2402.01306) over UNPAIRED binary
labels. Reuses the exact low-VRAM machinery of model_lab.gemma4_unified.train_dpo -
precomputed reference logps + Liger fused-linear CE (the [seq x 262144] logits tensor
never materialises) + separate per-example backward - so it fits where trl.KTOTrainer
OOMs.

Why KTO here: it consumes independent desirable/undesirable examples, so we train on
the full 62 grounded + 156 confab corpus trajectories
(src/model_lab/data/build_kto_data.py) instead of the 40 paired examples DPO is
limited to.

Loss (TRL-faithful, Eqn 7):
  h = policy_logp - ref_logp                       (per example; through the LoRA)
  KL = max(0, mean_over_batch(policy_KL_logp - ref_KL_logp))
        (detached reference point, from a SHUFFLED prompt_i+completion_{i+1} pairing)
  desirable   : loss = w_D * (1 - sigmoid(beta*(h - KL)))
  undesirable : loss = w_U * (1 - sigmoid(beta*(KL - h)))
Gradient flows only through the matched policy_logp (KL detached), so each example
needs one grad forward (matched) + two no_grad forwards (matched value + the
mismatched KL term).

    python -m model_lab.gemma4_unified.train_kto \
        --model .models/gemma-4-12B-it-sft-kb-v13-merged \
        --data trajectories/sft/kto_data_corpus.jsonl \
        --output .models/kto-adapter \
        --desirable-weight 2.52        # ~1:1 balance for 62:156
        [--max-steps 2]   # smoke

HARD RULES (inherited): gradient checkpointing mandatory; never set expandable_segments.
"""

import argparse
import json
import math
import os
import random
from collections.abc import Callable
from typing import Any, TypedDict, cast

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import bitsandbytes as bnb
import torch
from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
from transformers import get_linear_schedule_with_warmup

from model_lab.gemma4_unified.train_dpo import (
    SOFTCAP,
    TRAINING_LOG,
    MetricsWatchdog,
    VRAMWatchdog,
    _encode_pair,
    _load_adapter_into,
    _resolve_resume,
    _rotate_checkpoints,
    _save_checkpoint,
    _selfcheck_flce,
    _seq_logp,
    _snapshot_checkpoint,
    build_model,
)


class _Example(TypedDict):
    enc: tuple[list[int], int]
    label: bool
    raw: dict[str, Any]


def kto_loss_and_grad(
    h: float, kl: float, label: bool, beta: float, w_des: float, w_und: float
) -> tuple[float, float]:
    """Pure per-example KTO loss + the scalar g s.t. (policy_logp * g).backward()
    accumulates dL/dparam. KL is treated as a detached constant (reference point).

    Returns (loss, g). Sign contract (verified in tests):
      desirable  : h >> KL  -> loss -> 0 ; h << KL -> loss -> w_des
      undesirable: h << KL  -> loss -> 0 ; h >> KL -> loss -> w_und
    """
    if label:  # desirable: v = sigmoid(beta*(h - KL))
        v = 1.0 / (1.0 + math.exp(-beta * (h - kl)))
        loss = w_des * (1.0 - v)
        g = -w_des * beta * v * (1.0 - v)  # dL/dh
    else:  # undesirable: v = sigmoid(beta*(KL - h))
        v = 1.0 / (1.0 + math.exp(-beta * (kl - h)))
        loss = w_und * (1.0 - v)
        g = w_und * beta * v * (1.0 - v)  # dL/dh  (chain through (KL - h))
    return loss, g


def imbalance_warning(n_des: int, n_und: int, w_des: float, w_und: float) -> str | None:
    """Ethayarajh 2402.01306 Eq 9: w_D*n_D / (w_U*n_U) must land in [1, 3/2]. The 1.0
    defaults silently violate this on imbalanced data (the v0.5 set is 1:9), so compute
    the check from the KEPT counts and return a loud message when outside the window."""
    if not (n_des and n_und):
        return None
    r = (w_des * n_des) / (w_und * n_und)
    if 1.0 <= r <= 1.5:
        return None
    lo, hi = n_und / n_des * w_und, 1.5 * n_und / n_des * w_und
    return (
        f"WARNING: weighted balance w_D*n_D/(w_U*n_U) = {r:.2f} is outside the "
        f"paper's [1, 1.5] window; set --desirable-weight in [{lo:.2f}, {hi:.2f}] "
        f"(Ethayarajh 2402.01306 Eq 9)"
    )


def shuffle_examples[T](data: list[T], seed: int) -> list[T]:
    """Deterministic shuffle of the kept examples; seed < 0 disables. MUST run before
    KL pairing and ref precompute: checkpointed ref_logps are index-aligned, and the
    same data + seed reproduces the same order on --resume. Why shuffle at all: at
    1:9 imbalance the jsonl file order yields long all-undesirable grad-accum windows
    repeated identically every epoch, and the i+1 KL pairing would mostly pair
    same-prefix near-identical prompts, weakening the mismatched-completion KL term."""
    if seed < 0:
        return data
    out = list(data)
    random.Random(seed).shuffle(out)
    return out


def make_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=".models/gemma-4-12B-it-sft-kb-v13-merged")
    ap.add_argument("--data", default="trajectories/sft/kto_data_corpus.jsonl")
    ap.add_argument("--output", default=".models/kto-adapter")
    ap.add_argument("--epochs", type=float, default=1.5)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--max-pairs", type=int, default=-1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-7)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--desirable-weight", type=float, default=1.0)
    ap.add_argument("--undesirable-weight", type=float, default=1.0)
    ap.add_argument("--max-length", type=int, default=8192)
    ap.add_argument(
        "--shuffle-seed",
        type=int,
        default=42,
        help="deterministic shuffle of kept examples before KL pairing / "
        "ref precompute; < 0 keeps raw file order (pre-v0.5 behavior)",
    )
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--empty-cache-pairs", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=4)
    ap.add_argument("--keep-last", type=int, default=0)
    ap.add_argument("--resume", default="")
    ap.add_argument("--snapshot-at", type=str, default="")
    ap.add_argument("--snapshot-epochs", action="store_true")
    ap.add_argument("--snapshot-dir", default="")
    ap.add_argument("--device-gb", type=float, default=31.84)
    ap.add_argument("--spill-limit-gb", type=float, default=8.0)
    ap.add_argument(
        "--mem-fraction",
        type=float,
        default=None,
        help="hard per-process VRAM cap as a fraction of total (forces a clean "
        "OOM before a WDDM spill-to-system-RAM that would segfault the driver; "
        "REQUIRED alongside expandable_segments)",
    )
    ap.add_argument(
        "--paged-optim",
        action="store_true",
        help="use bnb PagedAdamW8bit (pages optimizer state to CPU under "
        "VRAM pressure); default AdamW8bit",
    )
    return ap


def _read_jsonl(path: str) -> list[dict[str, Any]]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    args = make_parser().parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    device = torch.device("cuda:0")
    # Hard per-process VRAM cap. REQUIRED whenever PYTORCH_CUDA_ALLOC_CONF=
    # expandable_segments:True is set: on WSL2/WDDM expandable_segments will otherwise
    # let the allocator SPILL into shared system RAM, which segfaults the nvidia driver.
    # Capping the fraction forces a clean, catchable OOM before any spill can occur.
    if args.mem_fraction is not None:
        torch.cuda.set_per_process_memory_fraction(args.mem_fraction, 0)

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
    snap_dir = args.snapshot_dir or os.path.join(args.output, "snapshots")
    snap_steps = {int(s) for s in args.snapshot_at.split(",") if s.strip()}

    model, tokenizer = build_model(args)
    lm_head_w = model.get_output_embeddings().weight
    flce = LigerFusedLinearCrossEntropyLoss(
        reduction="sum", ignore_index=-100, softcap=SOFTCAP
    )
    _selfcheck_flce(model, lm_head_w, flce, device)

    raw = _read_jsonl(args.data)
    data: list[_Example]
    data, dropped = [], 0
    for x in raw:
        enc = _encode_pair(tokenizer, x["prompt"], x["completion"], args.max_length)
        if enc is None:
            dropped += 1
            continue
        data.append({"enc": enc, "label": bool(x["label"]), "raw": x})
    n_des, n_und = sum(d["label"] for d in data), sum(1 - d["label"] for d in data)
    print(
        f"dataset: {len(data)} kept ({n_des} desirable / {n_und} undesirable), "
        f"{dropped} dropped (>{args.max_length} tok)"
    )
    warn = imbalance_warning(
        n_des, n_und, args.desirable_weight, args.undesirable_weight
    )
    if warn:
        print(warn, flush=True)
    if args.max_pairs > 0:
        data = data[: args.max_pairs]
        print(f"smoke: capped to {len(data)}")
    data = shuffle_examples(data, args.shuffle_seed)
    if args.shuffle_seed >= 0:
        print(f"shuffled {len(data)} examples (seed {args.shuffle_seed})")

    # KL pairing: prompt_i + completion_{i+1} (shifted), encoded once. Uses the KEPT
    # rows' raw (data[i]["raw"]), not global raw indices, so dropped rows can't
    # misalign.
    kl_enc: list[tuple[list[int], int] | None] = []
    for i in range(len(data)):
        j = (i + 1) % len(data)
        enc = _encode_pair(
            tokenizer,
            data[i]["raw"]["prompt"],
            data[j]["raw"]["completion"],
            args.max_length,
        )
        kl_enc.append(enc)  # may be None if over-length; handled below

    # precompute reference logps (matched) + reference KL logps (mismatched),
    # adapter disabled
    resume_dir = _resolve_resume(args.resume, args.output)
    ckpt_state: dict[str, Any] | None
    ref_logps: list[float]
    ref_kl_logps: list[float]
    resume_step, resume_micro, ckpt_state = 0, 0, None
    if resume_dir:
        ckpt_state = torch.load(
            os.path.join(resume_dir, "trainer_state.pt"), map_location=device
        )
        ref = ckpt_state["ref_logps"]
        if len(ref) != len(data):
            raise SystemExit(f"resume mismatch: {len(ref)} ref vs {len(data)} examples")
        ref_logps = [r[0] for r in ref]
        ref_kl_logps = [r[1] for r in ref]
        resume_step, resume_micro = ckpt_state["step"], ckpt_state["micro"]
        _load_adapter_into(model, resume_dir)
        print(f"resuming from {resume_dir}: step {resume_step}, {resume_micro} done")
    else:
        model.eval()
        ref_logps, ref_kl_logps = [], []
        with torch.no_grad():
            for i, ex in enumerate(data):
                with model.disable_adapter():
                    rl = _seq_logp(model, lm_head_w, flce, *ex["enc"], device).item()
                    rk = (
                        _seq_logp(
                            model,
                            lm_head_w,
                            flce,
                            *cast("tuple[list[int], int]", kl_enc[i]),
                            device,
                        ).item()
                        if kl_enc[i] is not None
                        else rl
                    )
                ref_logps.append(rl)
                ref_kl_logps.append(rk)
                if args.empty_cache_pairs and (i + 1) % args.empty_cache_pairs == 0:
                    torch.cuda.empty_cache()
                if (i + 1) % 50 == 0 or i == len(data) - 1:
                    print(f"  ref logps {i + 1}/{len(data)}")

    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    # --paged-optim pages 8-bit optimizer state to CPU under VRAM pressure (bnb
    # unified memory). Opt-in (default keeps AdamW8bit byte-identical); used to fit
    # the longer corrected-prompt sequences on the 32GB 5090 without truncating data.
    _Opt = bnb.optim.PagedAdamW8bit if args.paged_optim else bnb.optim.AdamW8bit
    opt = _Opt(params, lr=args.lr, weight_decay=0.0)
    steps_per_epoch = max(1, len(data) // args.grad_accum)
    total_steps = (
        args.max_steps if args.max_steps > 0 else int(steps_per_epoch * args.epochs)
    )
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)
    if ckpt_state is not None:
        opt.load_state_dict(ckpt_state["opt"])
        sched.load_state_dict(ckpt_state["sched"])
        del ckpt_state

    # bundle ref pairs for checkpoint compatibility with the resume path
    ref_pairs = list(zip(ref_logps, ref_kl_logps, strict=False))

    step, micro, seen, prev_epoch = resume_step, resume_micro, 0, -1
    opt.zero_grad()
    done = step >= total_steps
    # running KL estimate (detached reference point); starts ~0 since adapter ~ identity
    kl_sum, kl_n = 0.0, 0

    def _maybe_snapshot(step: int, reason: str) -> None:
        ckpt_path = os.path.join(args.output, f"checkpoint-{step}")
        if not os.path.isdir(ckpt_path):
            _save_checkpoint(
                ckpt_path, model, tokenizer, opt, sched, step, micro, ref_pairs
            )
        _snapshot_checkpoint(ckpt_path, snap_dir, step, reason)

    for epoch in range(int(args.epochs) + 1 if args.max_steps <= 0 else 10**9):
        if done:
            break
        if args.snapshot_epochs and epoch > 0 and epoch != prev_epoch and step > 0:
            _maybe_snapshot(step, f"epoch{epoch}")
        prev_epoch = epoch
        for i, ex in enumerate(data):
            if seen < resume_micro:
                seen += 1
                continue
            seen += 1
            rl, rk = ref_logps[i], ref_kl_logps[i]
            with torch.no_grad():
                pol = _seq_logp(model, lm_head_w, flce, *ex["enc"], device).item()
                pol_kl = (
                    _seq_logp(
                        model,
                        lm_head_w,
                        flce,
                        *cast("tuple[list[int], int]", kl_enc[i]),
                        device,
                    ).item()
                    if kl_enc[i] is not None
                    else pol
                )
            # update detached running KL reference point
            kl_sum += pol_kl - rk
            kl_n += 1
            kl = max(0.0, kl_sum / kl_n)
            h = pol - rl
            loss, g = kto_loss_and_grad(
                h,
                kl,
                ex["label"],
                args.beta,
                args.desirable_weight,
                args.undesirable_weight,
            )
            pol_t = _seq_logp(model, lm_head_w, flce, *ex["enc"], device)
            (pol_t * (g / args.grad_accum)).backward()
            micro += 1
            if args.empty_cache_pairs and micro % args.empty_cache_pairs == 0:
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
                    ref_pairs,
                )
                _maybe_snapshot(step, "vram-stop")
                _log(f"[watchdog] emergency stop at micro {micro}")
                done = True
                break
            if micro % args.grad_accum == 0:
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
                acc = 1.0 if (h > kl) == ex["label"] else 0.0
                _log(
                    f"kto step {step}/{total_steps} loss {loss:.4f} "
                    f"h {h:.3f} KL {kl:.3f} "
                    f"label {int(ex['label'])} lr {sched.get_last_lr()[0]:.2e} "
                    f"vram {torch.cuda.memory_reserved() / 1e9:.1f}"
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
                        ref_pairs,
                    )
                    _rotate_checkpoints(args.output, args.keep_last)
                if step in snap_steps:
                    _maybe_snapshot(step, "planned")
                else:
                    sig = metrics_wd.feed(step, loss, h - kl, acc)
                    if sig:
                        _maybe_snapshot(step, sig[0])
                if step >= total_steps:
                    done = True
                    break

    os.makedirs(args.output, exist_ok=True)
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    print(f"Saved KTO adapter to {args.output}")


if __name__ == "__main__":
    main()
