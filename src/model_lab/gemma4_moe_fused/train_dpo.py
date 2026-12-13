"""Manual QLoRA DPO for the fused gemma-4 19B on a single 32GB GPU.

Why NOT trl.DPOTrainer: it runs the model TWICE per step (policy + an adapter-disabled
reference on the same model) and that double forward destabilises the fused-MoE
gradient-checkpointing recompute - the router re-runs, bf16 near-tie flips reroute
tokens, the grouped-GEMM `m_offsets` / saved-tensor layout diverges between forward and
recompute -> CheckpointError (determinism check on) or a non-int `m_offsets` crash deep
in the grouped-GEMM backward (check off). SFT - a SINGLE forward - is stable, so we keep
that shape:

  PRECOMPUTE the reference logps once (adapter disabled == the frozen SFT base, no_grad,
  single forward). Liger's fused-linear cross-entropy computes them straight from hidden
  states + the tied lm_head, so the [seq x 262144] logits never materialise (the ~30GB
  spill we hit otherwise). softcap=30 reproduces gemma's final_logit_softcapping; this
  custom loop applies it explicitly (SFT instead rides trl 1.5.1's
  loss_type="chunked_nll", which applies the softcap natively - but DPO bypasses
  SFTTrainer's loss path, so we pass softcap here ourselves).

  TRAIN with one forward per side (chosen, then rejected) - the stable SFT shape,
  adapter always on, never toggled mid-step - FLCE for the policy logps, sigmoid DPO
  loss vs the stored ref logps.

A hard VRAM cap (set_per_process_memory_fraction) makes us OOM CLEANLY instead of
spilling into Windows shared memory (the PCIe-thrash crawl).

    python -m model_lab.gemma4_moe_fused.train_dpo \
        --model .models/gemma-4-19B-REAP-sft-fused \
        --data trajectories/sft/dpo_pairs_trl.json \
        --output .models/gemma-4-19B-REAP-dpo
        [--max-pairs 2 --max-steps 1]   # smoke

This loop is hand-rolled (no HF Trainer), so it does its OWN checkpointing: every
--save-every optimizer steps it writes a resumable checkpoint-<step>/ under --output
(adapter + optimizer + scheduler + step/pair counters + the precomputed ref-logps). A
killed run resumes with --resume auto (latest checkpoint) or --resume <dir>; resume
RESTORES the optimizer/scheduler/step and REUSES the stored ref-logps, so it skips the
~3min precompute and continues the exact training trajectory (verified bit-identical).
Resume requires the SAME --data/--max-length/--max-pairs.
"""

import os

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import argparse  # noqa: I001  # _kernels puts the kernel repo on sys.path, see #26
import glob
import json
import shutil
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, TypedDict

import bitsandbytes as bnb
import torch
import torch.nn.functional as F
from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from peft.utils import set_peft_model_state_dict
from safetensors.torch import load_file as _load_safetensors
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_linear_schedule_with_warmup,
)

from model_lab.gemma4_moe_fused import patch_gemma4_fused_moe
from model_lab.gemma4_moe_fused.vram_watchdog import VRAMWatchdog
from qwen3_moe_fused.lora import patch_lora_config

if TYPE_CHECKING:
    from peft import PeftModel
    from torch.optim import Optimizer
    from torch.optim.lr_scheduler import LambdaLR
    from transformers import PreTrainedTokenizerBase

SOFTCAP = 30.0  # gemma-4 config.final_logit_softcapping
TRAINING_LOG = "/tmp/training.log"


class _Pair(TypedDict):
    chosen: tuple[list[int], int]
    rejected: tuple[list[int], int]


def _collapse(x: Mapping[str, list[dict[str, str]]]) -> tuple[str, str, str]:
    """Trajectory pair -> (prompt_text, chosen_text, rejected_text). Multi-turn
    assistant lists are joined; the prompt's (two) system messages are joined into one
    block."""
    return (
        "\n\n".join(m["content"] for m in x["prompt"]),
        "\n".join(m["content"] for m in x["chosen"]),
        "\n".join(m["content"] for m in x["rejected"]),
    )


def _encode(
    tokenizer: "PreTrainedTokenizerBase",
    prompt_text: str,
    completion_text: str,
    role: str,
    max_length: int,
) -> tuple[list[int], int] | None:
    """-> (input_ids, prompt_len) or None if over-length / empty completion. prompt_len
    marks where the completion begins (via longest common prefix, robust to boundary
    retokenisation). The completion keeps the template's turn-end tokens so DPO also
    shapes termination."""
    p_text = tokenizer.apply_chat_template(
        [{"role": role, "content": prompt_text}],
        tokenize=False,
        add_generation_prompt=True,
    )
    f_text = tokenizer.apply_chat_template(
        [
            {"role": role, "content": prompt_text},
            {"role": "assistant", "content": completion_text},
        ],
        tokenize=False,
    )
    p_ids = tokenizer(p_text, add_special_tokens=False)["input_ids"]
    f_ids = tokenizer(f_text, add_special_tokens=False)["input_ids"]
    n = 0
    for a, b in zip(p_ids, f_ids, strict=False):
        if a != b:
            break
        n += 1
    if len(f_ids) > max_length or n >= len(f_ids):
        return None
    return f_ids, n


def _seq_logp(
    model: "PeftModel",
    lm_head_w: "torch.Tensor",
    flce: "LigerFusedLinearCrossEntropyLoss",
    ids: list[int],
    prompt_len: int,
    device: "torch.device",
) -> "torch.Tensor":
    """Sum of log p(token_t | <t) over the completion tokens, via Liger fused-linear CE
    (no logits)."""
    input_ids = torch.tensor([ids], device=device)
    hidden = model.get_decoder()(
        input_ids=input_ids, use_cache=False
    ).last_hidden_state[0]  # (T, H)
    shift_hidden = hidden[:-1]  # (T-1, H): position i predicts token i+1
    labels = input_ids[0, 1:].clone()  # (T-1,)
    labels[: prompt_len - 1] = -100  # mask positions that predict prompt tokens
    loss_sum = flce(
        lm_head_w, shift_hidden, labels
    )  # reduction="sum" => -logp(completion)
    return -loss_sum


def _selfcheck_flce(
    model: "PeftModel",
    lm_head_w: "torch.Tensor",
    flce: "LigerFusedLinearCrossEntropyLoss",
    device: "torch.device",
) -> None:
    """FLCE logp must match an explicit softcapped-logits logp (short seq, so logits are
    cheap)."""
    ids = list(range(10, 26))  # 16 tokens
    plen = 8
    with torch.no_grad(), model.disable_adapter():
        fused = _seq_logp(model, lm_head_w, flce, ids, plen, device).item()
        hidden = model.get_decoder()(
            input_ids=torch.tensor([ids], device=device), use_cache=False
        ).last_hidden_state[0]
        logits = hidden[:-1].float() @ lm_head_w.float().T
        logits = SOFTCAP * torch.tanh(logits / SOFTCAP)
        logp = torch.log_softmax(logits, dim=-1)
        tgt = torch.tensor(ids[1:], device=device)
        ref = logp[plen - 1 :].gather(1, tgt[plen - 1 :].unsqueeze(1)).sum().item()
    ok = abs(fused - ref) < 1e-2 * (abs(ref) + 1)
    print(
        f"selfcheck FLCE logp={fused:.4f} vs explicit={ref:.4f}  "
        f"{'OK' if ok else 'MISMATCH'}"
    )
    if not ok:
        raise SystemExit(
            "FLCE logp does not match explicit softcapped logp - fix before training"
        )


def _save_checkpoint(
    path: str,
    model: "PeftModel",
    tokenizer: "PreTrainedTokenizerBase",
    opt: "Optimizer",
    sched: "LambdaLR",
    step: int,
    micro: int,
    ref_logps: list[tuple[float, float]],
) -> None:
    """Write a fully resumable checkpoint: the LoRA adapter (save_pretrained ->
    adapter_config.json + adapter_model.safetensors, also standalone-mergeable like the
    SFT checkpoints), plus optimizer + scheduler state, the step/pair counters, and the
    precomputed ref-logps so a resume SKIPS the ~3min precompute. Written atomically
    (tmp dir -> rename) so a kill mid-write never corrupts it."""
    tmp = path + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)
    model.save_pretrained(tmp)
    tokenizer.save_pretrained(tmp)
    torch.save(
        {
            "step": step,
            "micro": micro,
            "ref_logps": ref_logps,
            "opt": opt.state_dict(),
            "sched": sched.state_dict(),
        },
        os.path.join(tmp, "trainer_state.pt"),
    )
    shutil.rmtree(path, ignore_errors=True)
    os.rename(tmp, path)
    print(f"  [checkpoint] saved step {step} ({micro} pairs) -> {path}", flush=True)


def _rotate_checkpoints(output: str, keep_last: int) -> None:
    """Keep only the keep_last most recent checkpoint-<step> dirs (0 = keep all)."""
    if keep_last <= 0:
        return
    ckpts = [
        c
        for c in glob.glob(os.path.join(output, "checkpoint-*"))
        if c.rsplit("-", 1)[-1].isdigit()
    ]
    for old in sorted(ckpts, key=lambda p: int(p.rsplit("-", 1)[-1]))[:-keep_last]:
        shutil.rmtree(old, ignore_errors=True)
        print(f"  [checkpoint] pruned {old}", flush=True)


def _resolve_resume(resume: str, output: str) -> str | None:
    """Resolve --resume: '' -> None (fresh run); 'auto' -> latest checkpoint-<step>
    under output (or None if none exist, i.e. a first run with --resume auto starts
    fresh); else the literal path."""
    if not resume:
        return None
    if resume == "auto":
        ckpts = [
            c
            for c in glob.glob(os.path.join(output, "checkpoint-*"))
            if c.rsplit("-", 1)[-1].isdigit()
        ]
        return max(ckpts, key=lambda p: int(p.rsplit("-", 1)[-1])) if ckpts else None
    return resume


def _load_adapter_into(model: "PeftModel", ckpt_dir: str) -> None:
    """Load a saved LoRA adapter's weights into an already-built PeftModel (no
    adapter-name churn)."""
    sfile = os.path.join(ckpt_dir, "adapter_model.safetensors")
    sd = (
        _load_safetensors(sfile)
        if os.path.exists(sfile)
        else torch.load(os.path.join(ckpt_dir, "adapter_model.bin"), map_location="cpu")
    )
    set_peft_model_state_dict(model, sd)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=".models/gemma-4-19B-REAP-sft-fused")
    ap.add_argument("--data", default="trajectories/sft/dpo_pairs_trl.json")
    ap.add_argument("--output", default=".models/gemma-4-19B-REAP-dpo")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--max-pairs", type=int, default=-1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--beta", type=float, default=0.1)
    # 8192 matches the SFT ctx (sft-runbook.md) and the MoE-port VRAM envelope
    # (moe-4bit-port.md). The KB prompts are ~3200-3731 tok; at 4096 nearly every pair's
    # prompt+completion exceeds the cap and gets DROPPED (only 5/90 survive). 8192 keeps
    # 88/90; the 2 dropped have rejecteds >8192 tok (long wrong answers, not runaway
    # spirals - those are filtered in convert_to_dpo.py).
    ap.add_argument("--max-length", type=int, default=8192)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--expert-rank", type=int, default=8)
    ap.add_argument("--prompt-role", default="user", choices=["user", "system"])
    ap.add_argument(
        "--mem-fraction",
        type=float,
        default=0.90,
        help="hard cap on torch VRAM (fraction of total) so we OOM instead of "
        "spilling; set 0 (or >=1) to DISABLE the cap and allow the WSL sysmem spill - "
        "needed for long DPO pairs (chosen+rejected graphs both live -> >32GB peak). "
        "Do NOT combine with PYTORCH_CUDA_ALLOC_CONF=expandable_segments - it faults "
        "'device not ready' the instant it spills; use --empty-cache-pairs to shrink "
        "the spill.",
    )
    ap.add_argument(
        "--empty-cache-pairs",
        type=int,
        default=0,
        help="call torch.cuda.empty_cache() every N pairs in BOTH the ref-logp "
        "precompute and training loops, so the default allocator does not fragment up "
        "to the 32GB ceiling - then only pairs whose TRUE peak exceeds VRAM spill. "
        "0=off, 1=every pair.",
    )
    ap.add_argument(
        "--save-every",
        type=int,
        default=2,
        help="write a resumable checkpoint-<step> (adapter + optimizer + scheduler + "
        "ref-logps + counters) every N optimizer steps. The hand-rolled loop has NO "
        "Trainer, so this is the only intra-run save - without it a kill loses the "
        "whole run (only the final adapter is written at the end). 0 disables "
        "intra-run saves.",
    )
    ap.add_argument(
        "--keep-last",
        type=int,
        default=3,
        help="keep only the K most recent checkpoint-<step> dirs (older pruned). 0 = "
        "keep all.",
    )
    ap.add_argument(
        "--resume",
        default="",
        help="resume training: a checkpoint-<step> dir, or 'auto' to pick the latest "
        "under --output. Restores adapter/optimizer/scheduler/step and REUSES stored "
        "ref-logps (skips the precompute). Must use the SAME "
        "--data/--max-length/--max-pairs as the original run (a ref-logp count "
        "mismatch aborts).",
    )
    ap.add_argument(
        "--device-gb",
        type=float,
        default=31.84,
        help="dedicated VRAM in GB for watchdog thresholds (RTX 5090 = 31.84)",
    )
    ap.add_argument(
        "--spill-limit-gb",
        type=float,
        default=8.0,
        help="max tolerated sysmem spill in GB AFTER empty_cache; exceeding this "
        "triggers emergency stop with checkpoint save",
    )
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    # Clean OOM instead of the WSL/WDDM shared-memory spill (PCIe-thrash crawl) - UNLESS
    # the cap is disabled (mem_fraction 0 or >=1), in which case we deliberately allow
    # the spill so long pairs complete (slow on the longest pairs) rather than hard-OOM.
    # expandable_segments keeps the spill small by avoiding fragmentation (the spilled
    # overage for our pairs is only ~2-4GB).
    if 0 < args.mem_fraction < 1.0:
        torch.cuda.set_per_process_memory_fraction(args.mem_fraction, 0)
        print(f"VRAM cap: {args.mem_fraction:.2f} of total (clean-OOM mode)")
    else:
        print(
            f"VRAM cap DISABLED (--mem-fraction {args.mem_fraction:.2f}): "
            "allowing sysmem spill for long pairs"
        )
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
        log_fn=lambda msg: _log(f"[watchdog] {msg}"),
    )

    patch_gemma4_fused_moe()
    patch_lora_config()

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb_config,
        device_map={"": 0},
        dtype=torch.bfloat16,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
            "gate_up_proj",
        ],
        rank_pattern={
            "experts.gate_up_proj": args.expert_rank,
            "experts.down_proj": args.expert_rank,
        },
        alpha_pattern={
            "experts.gate_up_proj": 2 * args.expert_rank,
            "experts.down_proj": 2 * args.expert_rank,
        },
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    lm_head_w = model.get_output_embeddings().weight  # tied embedding, frozen bf16
    flce = LigerFusedLinearCrossEntropyLoss(
        reduction="sum", ignore_index=-100, softcap=SOFTCAP
    )

    _selfcheck_flce(model, lm_head_w, flce, device)

    # Build + length-filter the dataset (prompt is ~3200 tok; never truncate it -> drop
    # over-long).
    with open(args.data) as f:
        raw = json.load(f)
    data: list[_Pair]
    data, dropped = [], 0
    for x in raw:
        p, c, r = _collapse(x)
        ce = _encode(tokenizer, p, c, args.prompt_role, args.max_length)
        re = _encode(tokenizer, p, r, args.prompt_role, args.max_length)
        if ce is None or re is None:
            dropped += 1
            continue
        data.append({"chosen": ce, "rejected": re})
    print(
        f"dataset: {len(data)} pairs kept, {dropped} dropped (>{args.max_length} tok)"
    )
    if args.max_pairs > 0:
        data = data[: args.max_pairs]
        print(f"smoke: capped to {len(data)} pairs")

    # ---- Resolve resume + obtain reference logps ----
    resume_dir = _resolve_resume(args.resume, args.output)
    resume_step, resume_micro, ckpt_state = 0, 0, None
    if resume_dir:
        ckpt_state = torch.load(
            os.path.join(resume_dir, "trainer_state.pt"), map_location=device
        )
        ref_logps = ckpt_state["ref_logps"]
        if len(ref_logps) != len(data):
            raise SystemExit(
                f"resume mismatch: {resume_dir} has {len(ref_logps)} ref-logps but the "
                "current dataset "
                f"has {len(data)} pairs - use the SAME --data/--max-length/--max-pairs "
                "as the original run"
            )
        resume_step, resume_micro = ckpt_state["step"], ckpt_state["micro"]
        _load_adapter_into(model, resume_dir)
        print(
            f"resuming from {resume_dir}: step {resume_step}, {resume_micro} pairs "
            "done; "
            f"{len(ref_logps)} ref-logps reused (precompute SKIPPED)"
        )
    else:
        # ---- Precompute reference logps (adapter disabled = frozen SFT base,
        # no_grad, single forward) ----
        model.eval()
        ref_logps = []
        with torch.no_grad():
            for i, ex in enumerate(data):
                with model.disable_adapter():
                    rc = _seq_logp(model, lm_head_w, flce, *ex["chosen"], device).item()
                    rr = _seq_logp(
                        model, lm_head_w, flce, *ex["rejected"], device
                    ).item()
                ref_logps.append((rc, rr))
                if args.empty_cache_pairs and (i + 1) % args.empty_cache_pairs == 0:
                    # keep the allocator from fragmenting to the ceiling
                    torch.cuda.empty_cache()
                if (i + 1) % 20 == 0 or i == len(data) - 1:
                    print(f"  ref logps {i + 1}/{len(data)}")

    # ---- Train the DPO LoRA (adapter on, one forward per side) ----
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = bnb.optim.AdamW8bit(params, lr=args.lr, weight_decay=0.0)
    steps_per_epoch = max(1, len(data) // args.grad_accum)
    total_steps = (
        args.max_steps if args.max_steps > 0 else int(steps_per_epoch * args.epochs)
    )
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)
    if ckpt_state is not None:
        opt.load_state_dict(ckpt_state["opt"])
        sched.load_state_dict(ckpt_state["sched"])
        del ckpt_state

    step, micro = resume_step, resume_micro
    # pairs replayed this run; fast-forward (deterministic file order) past those
    # done pre-resume
    seen = 0
    opt.zero_grad()
    done = step >= total_steps
    for _epoch in range(int(args.epochs) if args.max_steps <= 0 else 10**9):
        if done:
            break
        for i, ex in enumerate(data):
            if (
                seen < resume_micro
            ):  # replay deterministic order; skip pairs already trained pre-resume
                seen += 1
                continue
            seen += 1
            rc, rr = ref_logps[i]
            # Separate-backward: hold only ONE forward graph at a time so long pairs fit
            # in VRAM (the combined path kept both chosen+rejected graphs live -> >50GB
            # peak -> OOM). The DPO loss decomposes exactly: dL/dpc =
            # beta*(sigmoid(margin)-1) =: g (scalar), dL/dpr = -g. Get g from cheap
            # no_grad logps, then backward each side with its scalar grad. PROVEN
            # identical to the combined backward up to fp noise
            # (src/model_lab/experiments/verify_dpo_grad.py: |A1-B| == noise floor).
            with torch.no_grad():
                pcv = _seq_logp(model, lm_head_w, flce, *ex["chosen"], device).item()
                prv = _seq_logp(model, lm_head_w, flce, *ex["rejected"], device).item()
            margin = args.beta * ((pcv - rc) - (prv - rr))
            g = (
                args.beta * (torch.sigmoid(torch.tensor(margin)).item() - 1.0)
            ) / args.grad_accum
            pc = _seq_logp(model, lm_head_w, flce, *ex["chosen"], device)
            (pc * g).backward()
            pr = _seq_logp(model, lm_head_w, flce, *ex["rejected"], device)
            (pr * (-g)).backward()
            loss = (-F.logsigmoid(torch.tensor(margin))).item()
            micro += 1
            if args.empty_cache_pairs and micro % args.empty_cache_pairs == 0:
                # defrag between pairs (cheap insurance; peak now ~one seq)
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
                    ref_logps,
                )
                _rotate_checkpoints(args.output, args.keep_last)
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
                vram_res = torch.cuda.memory_reserved() / 1e9
                vram_alloc = torch.cuda.memory_allocated() / 1e9
                _log(
                    f"dpo step {step}/{total_steps} loss {loss:.4f} "
                    f"margin {margin:.3f} chosen>rejected {acc:.0f} "
                    f"lr {sched.get_last_lr()[0]:.2e} "
                    f"vram_reserved {vram_res:.2f} vram_allocated {vram_alloc:.2f}"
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
                        ref_logps,
                    )
                    _rotate_checkpoints(args.output, args.keep_last)
                if args.max_steps > 0 and step >= args.max_steps:
                    done = True
                    break

    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    print(f"Saved DPO adapter to {args.output}")


if __name__ == "__main__":
    main()
