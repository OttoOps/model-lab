"""Hand-rolled QLoRA DPO for dense gemma-4 models (e.g. 12B) on a single 32GB GPU.

Adapted from src/model_lab/gemma4_moe_fused/train_dpo.py which proved the approach on
the 19B MoE. TRL's DPOTrainer OOMs on the 12B because it materialises the full
[2, seq, 262144] logits tensor (~7.6 GiB in bf16) plus ref+policy activations
simultaneously. This loop avoids that:

  PRECOMPUTE reference logps once (adapter disabled, no_grad). Liger FLCE computes them
  from hidden states + tied lm_head - the [seq x 262144] logits tensor never
  materialises. softcap=30 reproduces gemma's final_logit_softcapping.

  TRAIN with one forward per side (chosen, then rejected) via separate-backward: hold
  only ONE side's computation graph at a time. The DPO loss decomposes exactly: get the
  scalar gradient from cheap no_grad logps, then backward each side with its scalar.
  Proven identical to the combined backward up to fp noise
  (src/model_lab/experiments/verify_dpo_grad.py).

    python -m model_lab.gemma4_unified.train_dpo \
        --model .models/gemma-4-12B-sft \
        --data trajectories/sft/dpo_pairs_12b_combined.json \
        --output .models/gemma-4-12B-dpo
        [--max-steps 2]   # smoke

HARD RULES: gradient checkpointing is mandatory; never set expandable_segments
(device-not-ready on spill).
"""

import os

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import argparse
import collections
import glob
import json
import shutil
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol, TypedDict, cast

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

from model_lab.gemma4_moe_fused.vram_watchdog import VRAMWatchdog as VRAMWatchdog
from model_lab.gemma4_unified.confab_dpo_loss import diff_span, dpop_coeffs, pair_spans  # noqa: F401 (diff_span re-exported for tests)

if TYPE_CHECKING:
    from peft import PeftModel
    from torch.optim import Optimizer
    from torch.optim.lr_scheduler import LambdaLR
    from transformers import PreTrainedTokenizerBase

SOFTCAP = 30.0  # gemma-4 config.final_logit_softcapping
TRAINING_LOG = "/tmp/training.log"


class _ModelArgs(Protocol):
    model: str
    rank: int
    alpha: int


class _Pair(TypedDict):
    chosen: tuple[list[int], int]
    rejected: tuple[list[int], int]
    c_span: tuple[int, int] | None
    r_span: tuple[int, int] | None


def _encode_pair(
    tokenizer: "PreTrainedTokenizerBase",
    prompt_msgs: str | list[dict[str, str]],
    completion_msgs: str | list[dict[str, str]],
    max_length: int,
) -> tuple[list[int], int] | None:
    """Encode a multi-turn DPO pair. Returns (input_ids, prompt_len) or None if
    over-length.

    prompt_len marks where the completion begins (via longest common prefix, robust to
    boundary retokenisation). The completion keeps turn-end tokens so DPO also shapes
    termination.

    Two input forms are accepted per pair:
      - message lists (default): prompt_msgs/completion_msgs are [{role, content}] and
        the chat template is applied.
      - pre-rendered strings: prompt_msgs is the full rendered prompt (ending at the
        open generation turn) and completion_msgs is the raw completion text (incl.
        turn-end). Used for citation pairs sourced from the already-rendered SFT data,
        avoiding a fragile think-marker round-trip. f_text is plain concatenation,
        exactly as SFT trains."""
    if isinstance(prompt_msgs, str):
        comp_text = (
            completion_msgs
            if isinstance(completion_msgs, str)
            else completion_msgs[0]["content"]
        )
        p_text = prompt_msgs
        f_text = prompt_msgs + comp_text
    else:
        p_text = tokenizer.apply_chat_template(
            prompt_msgs, tokenize=False, add_generation_prompt=True
        )
        f_text = tokenizer.apply_chat_template(
            prompt_msgs + cast("list[dict[str, str]]", completion_msgs), tokenize=False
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
    flce: LigerFusedLinearCrossEntropyLoss,
    ids: list[int],
    prompt_len: int,
    device: "torch.device",
    span: tuple[int, int] | None = None,
) -> "torch.Tensor":
    """Sum of log p(token_t | <t) over the completion tokens (or, if span given, only
    over predicted-token indices in [span[0], span[1])), via Liger fused-linear CE (no
    logits)."""
    input_ids = torch.tensor([ids], device=device)
    hidden = model.get_decoder()(
        input_ids=input_ids, use_cache=False
    ).last_hidden_state[0]
    shift_hidden = hidden[:-1]
    labels = input_ids[0, 1:].clone()
    labels[: prompt_len - 1] = -100
    if span is not None:
        start, end = span
        keep = torch.zeros_like(labels, dtype=torch.bool)
        # labels[j] predicts token index j+1;
        # keep only predicted indices inside the span
        lo = max(start - 1, prompt_len - 1)
        hi = min(end - 1, labels.shape[0])
        if hi > lo:
            keep[lo:hi] = True
        labels[~keep] = -100
    loss_sum = flce(lm_head_w, shift_hidden, labels)
    return -loss_sum


def _selfcheck_flce(
    model: "PeftModel",
    lm_head_w: "torch.Tensor",
    flce: LigerFusedLinearCrossEntropyLoss,
    device: "torch.device",
) -> None:
    """FLCE logp must match an explicit softcapped-logits logp (short seq, so logits
    are cheap)."""
    ids = list(range(10, 26))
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
    """Atomic resumable checkpoint: adapter + optimizer + scheduler + ref-logps +
    counters."""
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


def _snapshot_checkpoint(
    ckpt_path: str, snapshot_dir: str, step: int, reason: str
) -> str:
    """Copy a checkpoint to a named snapshot that survives --keep-last rotation."""
    name = f"snapshot-{step:04d}-{reason}"
    dest = os.path.join(snapshot_dir, name)
    if os.path.exists(dest):
        return dest
    os.makedirs(snapshot_dir, exist_ok=True)
    shutil.copytree(ckpt_path, dest)
    print(f"  [snapshot] {name} <- {ckpt_path}", flush=True)
    return dest


class MetricsWatchdog:
    """Detect training inflection points and signal snapshot-worthy moments.

    Tracks a rolling window of DPO metrics (loss, margin, accuracy) and fires
    a snapshot signal when the training trajectory changes character - the "fork
    in the road" moments where a checkpoint is worth preserving.

    Triggers:
      - margin_trend_reversal: smoothed margin derivative changes sign
      - accuracy_regime_shift: rolling accuracy jumps or drops by >= shift_threshold
      - loss_inflection: smoothed loss stops decreasing (derivative crosses zero)
    """

    def __init__(
        self,
        window: int = 10,
        cooldown: int = 8,
        shift_threshold: float = 0.25,
        log_fn: Callable[[str], None] = print,
    ) -> None:
        self.window = window
        self.cooldown = cooldown
        self.shift_threshold = shift_threshold
        self.log_fn = log_fn
        self._losses: collections.deque[float] = collections.deque(maxlen=window)
        self._margins: collections.deque[float] = collections.deque(maxlen=window)
        self._accs: collections.deque[float] = collections.deque(maxlen=window)
        self._steps_since_snapshot = cooldown
        self._prev_margin_slope: float | None = None
        self._prev_loss_slope: float | None = None
        self._prev_acc_mean: float | None = None

    def _slope(self, vals: list[float]) -> float:
        if len(vals) < 3:
            return 0.0
        n = len(vals)
        xs = range(n)
        x_mean = (n - 1) / 2.0
        y_mean = sum(vals) / n
        num = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, vals, strict=False))
        den = sum((x - x_mean) ** 2 for x in xs)
        return num / den if den > 0 else 0.0

    def feed(
        self, step: int, loss: float, margin: float, acc: float
    ) -> tuple[str, str] | None:
        """Feed one optimizer step's metrics. Returns (reason, detail) or None."""
        self._losses.append(loss)
        self._margins.append(margin)
        self._accs.append(acc)
        self._steps_since_snapshot += 1

        if (
            len(self._losses) < self.window
            or self._steps_since_snapshot < self.cooldown
        ):
            self._update_baselines()
            return None

        reason = self._check_signals(step)
        if reason:
            self._steps_since_snapshot = 0
        self._update_baselines()
        return reason

    def _update_baselines(self) -> None:
        if len(self._margins) >= 3:
            self._prev_margin_slope = self._slope(list(self._margins))
        if len(self._losses) >= 3:
            self._prev_loss_slope = self._slope(list(self._losses))
        if len(self._accs) >= 3:
            self._prev_acc_mean = sum(self._accs) / len(self._accs)

    def _check_signals(self, step: int) -> tuple[str, str] | None:
        margin_slope = self._slope(list(self._margins))
        loss_slope = self._slope(list(self._losses))
        acc_mean = sum(self._accs) / len(self._accs)

        if self._prev_margin_slope is not None:
            prev, curr = self._prev_margin_slope, margin_slope
            if prev > 0.05 and curr < -0.05:
                detail = f"margin slope {prev:+.3f} -> {curr:+.3f}"
                self.log_fn(f"[metrics] margin trend reversal at step {step}: {detail}")
                return ("margin_reversal", detail)
            if prev < -0.05 and curr > 0.05:
                detail = f"margin slope {prev:+.3f} -> {curr:+.3f}"
                self.log_fn(f"[metrics] margin trend reversal at step {step}: {detail}")
                return ("margin_reversal", detail)

        if self._prev_loss_slope is not None:
            prev, curr = self._prev_loss_slope, loss_slope
            if prev < -0.005 and curr > 0.005:
                detail = f"loss slope {prev:+.4f} -> {curr:+.4f}"
                self.log_fn(f"[metrics] loss inflection at step {step}: {detail}")
                return ("loss_inflection", detail)

        if self._prev_acc_mean is not None:
            delta = acc_mean - self._prev_acc_mean
            if abs(delta) >= self.shift_threshold:
                detail = (
                    f"accuracy {self._prev_acc_mean:.2f} -> {acc_mean:.2f} "
                    f"(delta={delta:+.2f})"
                )
                self.log_fn(f"[metrics] accuracy regime shift at step {step}: {detail}")
                return ("accuracy_shift", detail)

        return None


def _resolve_resume(resume: str, output: str) -> str | None:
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
    sfile = os.path.join(ckpt_dir, "adapter_model.safetensors")
    sd = (
        _load_safetensors(sfile)
        if os.path.exists(sfile)
        else torch.load(os.path.join(ckpt_dir, "adapter_model.bin"), map_location="cpu")
    )
    set_peft_model_state_dict(model, sd)


def make_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=".models/gemma-4-12B-sft")
    ap.add_argument("--data", required=True)
    ap.add_argument("--output", default=".models/gemma-4-12B-dpo")
    ap.add_argument("--epochs", type=float, default=1.5)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--max-pairs", type=int, default=-1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-7)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--max-length", type=int, default=8192)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument(
        "--empty-cache-pairs",
        type=int,
        default=0,
        help="call empty_cache() every N pairs to limit allocator fragmentation. "
        "0=off.",
    )
    ap.add_argument(
        "--save-every",
        type=int,
        default=4,
        help="checkpoint every N optimizer steps. 0 disables intra-run saves.",
    )
    ap.add_argument(
        "--keep-last",
        type=int,
        default=5,
        help="keep only the K most recent checkpoints. 0 = keep all.",
    )
    ap.add_argument(
        "--resume",
        default="",
        help="checkpoint dir, or 'auto' for latest under --output.",
    )
    ap.add_argument(
        "--snapshot-at",
        type=str,
        default="",
        help="comma-separated step numbers to snapshot (e.g. '20,40,80')",
    )
    ap.add_argument(
        "--snapshot-epochs",
        action="store_true",
        help="auto-snapshot at each epoch boundary",
    )
    ap.add_argument(
        "--snapshot-dir",
        default="",
        help="snapshot directory (default: <output>/snapshots)",
    )
    ap.add_argument("--device-gb", type=float, default=31.84)
    ap.add_argument("--spill-limit-gb", type=float, default=8.0)
    ap.add_argument(
        "--span-mask",
        action="store_true",
        help="mask the DPO loss to the token-diff span between chosen and rejected "
        "(Mask-DPO). Requires minimal pairs. Default off = whole-completion DPO.",
    )
    ap.add_argument(
        "--dpop-lambda",
        type=float,
        default=0.0,
        help="DPOP anchor strength: penalize log P(chosen) dropping below reference. "
        "0 = vanilla DPO. Neutralizes likelihood displacement on minimal pairs.",
    )
    ap.add_argument(
        "--fdpo-margin",
        action="store_true",
        help="(reserved, ablation fallback) response-level F-DPO factuality margin; "
        "not wired into the loss in the first 0.4 cut.",
    )
    ap.add_argument(
        "--route-by-source",
        action="store_true",
        help="per-pair loss routing by pair['source'] (v0.5 dual-population): "
        "'swap' -> span-masked, anything else -> full-response. Legacy "
        "runs leave this off (span-mask then governs all pairs uniformly).",
    )
    return ap


def build_model(args: _ModelArgs) -> "tuple[PeftModel, PreTrainedTokenizerBase]":
    """Load the 4-bit dense model + attach the LoRA adapter exactly as training does."""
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
        ],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model, tokenizer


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
        log_fn=lambda msg: _log(f"[watchdog] {msg}"),
    )
    metrics_wd = MetricsWatchdog(log_fn=_log)
    snap_dir = args.snapshot_dir or os.path.join(args.output, "snapshots")
    snap_steps: set[int] = set()
    if args.snapshot_at:
        snap_steps = {int(s.strip()) for s in args.snapshot_at.split(",") if s.strip()}
        _log(f"[snapshot] pre-planned at steps: {sorted(snap_steps)}")

    model, tokenizer = build_model(args)
    lm_head_w = model.get_output_embeddings().weight
    flce = LigerFusedLinearCrossEntropyLoss(
        reduction="sum", ignore_index=-100, softcap=SOFTCAP
    )
    _selfcheck_flce(model, lm_head_w, flce, device)

    with open(args.data) as f:
        raw = json.load(f)
    data: list[_Pair]
    data, dropped, dropped_span = [], 0, 0
    for x in raw:
        ce = _encode_pair(tokenizer, x["prompt"], x["chosen"], args.max_length)
        re = _encode_pair(tokenizer, x["prompt"], x["rejected"], args.max_length)
        if ce is None or re is None:
            dropped += 1
            continue
        c_ids, c_plen = ce
        r_ids, r_plen = re
        c_span: tuple[int, int] | None
        r_span: tuple[int, int] | None
        c_span = r_span = None
        if args.span_mask or args.route_by_source:
            act, c_span, r_span = pair_spans(
                c_ids,
                r_ids,
                x.get("source", "swap"),
                args.span_mask,
                args.route_by_source,
            )
            if act == "drop":  # empty diff -> not a usable minimal pair
                dropped_span += 1
                continue
        data.append({"chosen": ce, "rejected": re, "c_span": c_span, "r_span": r_span})
    print(
        f"dataset: {len(data)} pairs kept, {dropped} dropped (>{args.max_length} tok), "
        f"{dropped_span} dropped (empty diff span)"
    )
    if args.max_pairs > 0:
        data = data[: args.max_pairs]
        print(f"smoke: capped to {len(data)} pairs")

    resume_dir = _resolve_resume(args.resume, args.output)
    ckpt_state: dict[str, Any] | None
    ref_logps: list[tuple[float, float]]
    resume_step, resume_micro, ckpt_state = 0, 0, None
    if resume_dir:
        ckpt_state = torch.load(
            os.path.join(resume_dir, "trainer_state.pt"), map_location=device
        )
        ref_logps = ckpt_state["ref_logps"]
        if len(ref_logps) != len(data):
            raise SystemExit(
                f"resume mismatch: {resume_dir} has {len(ref_logps)} ref-logps but "
                f"the current dataset has {len(data)} pairs - use the SAME "
                "--data/--max-length/--max-pairs as the original run"
            )
        resume_step, resume_micro = ckpt_state["step"], ckpt_state["micro"]
        _load_adapter_into(model, resume_dir)
        print(
            f"resuming from {resume_dir}: step {resume_step}, "
            f"{resume_micro} pairs done; "
            f"{len(ref_logps)} ref-logps reused (precompute SKIPPED)"
        )
    else:
        model.eval()
        ref_logps = []
        with torch.no_grad():
            for i, ex in enumerate(data):
                with model.disable_adapter():
                    rc = _seq_logp(
                        model, lm_head_w, flce, *ex["chosen"], device, span=ex["c_span"]
                    ).item()
                    rr = _seq_logp(
                        model,
                        lm_head_w,
                        flce,
                        *ex["rejected"],
                        device,
                        span=ex["r_span"],
                    ).item()
                ref_logps.append((rc, rr))
                if args.empty_cache_pairs and (i + 1) % args.empty_cache_pairs == 0:
                    torch.cuda.empty_cache()
                if (i + 1) % 50 == 0 or i == len(data) - 1:
                    print(f"  ref logps {i + 1}/{len(data)}")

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
    seen = 0
    prev_epoch = -1
    opt.zero_grad()
    done = step >= total_steps

    def _maybe_snapshot(step: int, reason: str) -> None:
        ckpt_path = os.path.join(args.output, f"checkpoint-{step}")
        if not os.path.isdir(ckpt_path):
            _save_checkpoint(
                ckpt_path, model, tokenizer, opt, sched, step, micro, ref_logps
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
            rc, rr = ref_logps[i]
            with torch.no_grad():
                pcv = _seq_logp(
                    model, lm_head_w, flce, *ex["chosen"], device, span=ex["c_span"]
                ).item()
                prv = _seq_logp(
                    model, lm_head_w, flce, *ex["rejected"], device, span=ex["r_span"]
                ).item()
            margin = args.beta * ((pcv - rc) - (prv - rr))
            g_c, g_r = dpop_coeffs(pcv, rc, prv, rr, args.beta, args.dpop_lambda)
            pc = _seq_logp(
                model, lm_head_w, flce, *ex["chosen"], device, span=ex["c_span"]
            )
            (pc * (g_c / args.grad_accum)).backward()
            pr = _seq_logp(
                model, lm_head_w, flce, *ex["rejected"], device, span=ex["r_span"]
            )
            (pr * (g_r / args.grad_accum)).backward()
            loss = (-F.logsigmoid(torch.tensor(margin))).item()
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
                    ref_logps,
                )
                _rotate_checkpoints(args.output, args.keep_last)
                _maybe_snapshot(step, "vram-stop")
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
                snap_reason: str | None = None
                if step in snap_steps:
                    snap_reason = "planned"
                else:
                    signal = metrics_wd.feed(step, loss, margin, acc)
                    if signal:
                        snap_reason = signal[0]
                if snap_reason:
                    _maybe_snapshot(step, snap_reason)
                if step >= total_steps:
                    done = True
                    break

    os.makedirs(args.output, exist_ok=True)
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    print(f"Saved DPO adapter to {args.output}")


if __name__ == "__main__":
    main()
