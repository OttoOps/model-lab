"""QLoRA Continued Pre-Training for dense gemma-4 models on a single 32GB GPU.

Raw causal LM training on domain text - no chat template, no completion masking.
Embeds domain knowledge (BH billing KB) into the model BEFORE task-specific SFT.

    python -m model_lab.gemma4_unified.train_cpt \
        --model google/gemma-4-12B \
        --data trajectories/cpt/cpt_dataset.jsonl \
        --output .models/gemma-4-12B-cpt-kb
        [--max-steps 2]   # tiny smoke run

CPT vs SFT differences:
  - Trains on raw text (next-token prediction), not instruction pairs
  - No completion_only_loss, no chat template
  - Higher LoRA rank (64) with embed_tokens + lm_head in targets
  - Cosine LR schedule, higher peak LR than SFT
  - Separate (lower) learning rate for embedding layers

HARD RULES (proven the expensive way): gradient checkpointing is mandatory; never set
PYTORCH_CUDA_ALLOC_CONF=expandable_segments (causes "CUDA device not ready").
"""

import os

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import argparse
import collections
import math
import time
from collections.abc import Callable, Mapping
from typing import IO, TYPE_CHECKING, Any, cast

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainerCallback,
)
from trl import SFTConfig, SFTTrainer

from model_lab.gemma4_moe_fused.vram_watchdog import VRAMWatchdog

if TYPE_CHECKING:
    from datasets import Dataset
    from peft import PeftModel
    from torch.optim import Optimizer
    from transformers import (
        PreTrainedTokenizerBase,
        TrainerControl,
        TrainerState,
        TrainingArguments,
    )

TRAINING_LOG = "logs/cpt_training.log"


def _fmt_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{int(seconds) // 60}m{int(seconds) % 60}s"
    h = int(seconds) // 3600
    m = (int(seconds) % 3600) // 60
    return f"{h}h{m}m"


class _PrintMetricsCallback(TrainerCallback):  # type: ignore[misc]  # transformers resolves as Any
    """Print structured metric lines with perplexity and throughput."""

    def __init__(self, log: IO[str] | None = None) -> None:
        self._f = log
        self._t0 = time.monotonic()
        self._losses: collections.deque[float] = collections.deque(maxlen=20)

    def _emit(self, msg: str) -> None:
        print(msg, flush=True)
        if self._f:
            self._f.write(msg + "\n")
            self._f.flush()

    def on_log(
        self,
        args: "TrainingArguments",
        state: "TrainerState",
        control: "TrainerControl",
        logs: dict[str, float] | None = None,
        **kwargs: Any,
    ) -> None:
        if logs is None:
            return
        eval_loss = logs.get("eval_loss")
        if eval_loss is not None:
            self._emit(
                f"cpt eval step {state.global_step} "
                f"eval_loss {eval_loss:.4f} eval_ppl {math.exp(min(eval_loss, 20)):.2f}"
            )
            return
        loss = logs.get("loss")
        if loss is None:
            return

        self._losses.append(loss)
        avg_loss = sum(self._losses) / len(self._losses)
        ppl = math.exp(min(loss, 20))
        avg_ppl = math.exp(min(avg_loss, 20))

        elapsed = time.monotonic() - self._t0
        step = state.global_step
        total = state.max_steps if state.max_steps > 0 else 0

        tail = ""
        if total > 0 and step > 0:
            eta_s = elapsed * (total - step) / step
            tail = f" steps/s {step / elapsed:.2f} eta {_fmt_duration(eta_s)}"

        lr = logs.get("learning_rate", 0)
        epoch = logs.get("epoch", 0)
        grad_norm = logs.get("grad_norm", 0)
        vram_res = logs.get("vram/reserved_gb", 0)
        vram_alloc = logs.get("vram/allocated_gb", 0)

        self._emit(
            f"cpt step {step}/{total} "
            f"loss {loss:.4f} ppl {ppl:.2f} "
            f"avg_loss {avg_loss:.4f} avg_ppl {avg_ppl:.2f} "
            f"lr {lr:.2e} epoch {epoch:.2f} "
            f"grad_norm {grad_norm:.3f} "
            f"vram_reserved {vram_res:.2f} vram_allocated {vram_alloc:.2f}"
            f"{tail}"
        )


class CPTLossWatchdog(TrainerCallback):  # type: ignore[misc]  # transformers resolves as Any
    """Detect loss plateau and overfitting during CPT.

    Triggers checkpoint saves at inflection points so the best state
    survives even if training continues past the optimum.
    """

    def __init__(
        self,
        window: int = 20,
        cooldown: int = 15,
        spike_factor: float = 3.0,
        log_fn: Callable[[str], None] = print,
    ) -> None:
        self.window = window
        self.cooldown = cooldown
        self.spike_factor = spike_factor
        self.log_fn = log_fn
        self._losses: collections.deque[float] = collections.deque(maxlen=window)
        self._grad_norms: collections.deque[float] = collections.deque(maxlen=window)
        self._steps_since_signal = cooldown
        self._prev_slope: float | None = None
        self._min_loss = float("inf")
        self._signals: list[tuple[int, tuple[str, str]]] = []

    @staticmethod
    def _slope(vals: list[float]) -> float:
        n = len(vals)
        if n < 3:
            return 0.0
        x_mean = (n - 1) / 2.0
        y_mean = sum(vals) / n
        num = sum(
            (x - x_mean) * (y - y_mean) for x, y in zip(range(n), vals, strict=False)
        )
        den = sum((x - x_mean) ** 2 for x in range(n))
        return num / den if den > 0 else 0.0

    def on_log(
        self,
        args: "TrainingArguments",
        state: "TrainerState",
        control: "TrainerControl",
        logs: dict[str, float] | None = None,
        **kwargs: Any,
    ) -> None:
        if logs is None:
            return
        loss = logs.get("loss")
        if loss is None:
            return

        step = state.global_step
        grad_norm = logs.get("grad_norm", 0)

        self._losses.append(loss)
        self._grad_norms.append(grad_norm)
        self._steps_since_signal += 1
        self._min_loss = min(self._min_loss, loss)

        if len(self._losses) < self.window or self._steps_since_signal < self.cooldown:
            self._update_baseline()
            return

        signal = self._check(step, loss, grad_norm)
        if signal:
            self._steps_since_signal = 0
            self._signals.append((step, signal))
            control.should_save = True
        self._update_baseline()

    def _update_baseline(self) -> None:
        if len(self._losses) >= 3:
            self._prev_slope = self._slope(list(self._losses))

    def _check(
        self, step: int, loss: float, grad_norm: float
    ) -> tuple[str, str] | None:
        slope = self._slope(list(self._losses))
        if self._prev_slope is not None and self._prev_slope < -0.005 and slope > 0.005:
            msg = f"loss slope {self._prev_slope:+.4f} -> {slope:+.4f}"
            self.log_fn(f"[cpt-watchdog] loss inflection at step {step}: {msg}")
            return ("loss_inflection", msg)

        if slope > 0.01 and loss > self._min_loss * 1.05:
            msg = f"loss {loss:.4f} > min {self._min_loss:.4f} (slope {slope:+.4f})"
            self.log_fn(f"[cpt-watchdog] overfitting signal at step {step}: {msg}")
            return ("overfitting", msg)

        items = list(self._grad_norms)
        if len(items) > 5 and grad_norm > 0:
            prev_5 = items[-6:-1]
            mean = sum(prev_5) / len(prev_5)
            if mean > 0 and grad_norm > mean * self.spike_factor:
                msg = (
                    f"grad_norm {grad_norm:.3f} > {self.spike_factor}x mean {mean:.3f}"
                )
                self.log_fn(f"[cpt-watchdog] grad norm spike at step {step}: {msg}")
                return ("grad_spike", msg)

        return None

    def summary(self) -> str:
        parts = [f"min_loss={self._min_loss:.4f}"]
        if self._signals:
            parts.append(f"signals={len(self._signals)}")
            for s, (reason, detail) in self._signals:
                parts.append(f"  step {s}: {reason} ({detail})")
            return "\n  ".join(parts)
        parts.append("no_signals")
        return " | ".join(parts)


def make_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-4-12B")
    ap.add_argument("--data", required=True)
    ap.add_argument(
        "--eval-data",
        default=None,
        help="held-out JSONL (e.g. trajectories/cpt/cpt_eval.jsonl) for eval "
        "perplexity every --eval-steps; off when omitted",
    )
    ap.add_argument("--eval-steps", type=int, default=50)
    ap.add_argument("--output", default=".models/gemma-4-12B-cpt-kb")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument(
        "--max-steps", type=int, default=-1, help="override epochs for a smoke run"
    )
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument(
        "--embedding-lr",
        type=float,
        default=2e-6,
        help="separate LR for embed_tokens/lm_head (2-10x smaller than --lr)",
    )
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--alpha", type=int, default=128)
    ap.add_argument("--device-gb", type=float, default=31.84)
    ap.add_argument("--watchdog-cache", type=float, default=0.90)
    ap.add_argument("--spill-limit-gb", type=float, default=8.0)
    ap.add_argument("--resume-from-checkpoint", default=None)
    return ap


def build_model(
    args: argparse.Namespace,
) -> "tuple[PeftModel, PreTrainedTokenizerBase]":
    """Load 4-bit model + LoRA adapter with embed_tokens and lm_head for CPT."""
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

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
        attn_implementation="sdpa",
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
            "embed_tokens",
            "lm_head",
        ],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model, tokenizer


def _build_optimizer(model: "PeftModel", args: argparse.Namespace) -> "Optimizer":
    """AdamW with a separate (lower) LR for embedding parameters."""
    embed_params: list[torch.nn.Parameter] = []
    other_params: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "embed_tokens" in name or "lm_head" in name:
            embed_params.append(param)
        else:
            other_params.append(param)

    print(
        f"Optimizer groups: {len(other_params)} main params (lr={args.lr}), "
        f"{len(embed_params)} embedding params (lr={args.embedding_lr})"
    )

    from bitsandbytes.optim import PagedAdamW8bit

    return PagedAdamW8bit(
        [
            {"params": other_params, "lr": args.lr},
            {"params": embed_params, "lr": args.embedding_lr},
        ],
        weight_decay=0.1,
    )


def build_dataset(
    args: argparse.Namespace,
    tokenizer: "PreTrainedTokenizerBase",
    data_file: str | None = None,
) -> "Dataset":
    """Load JSONL CPT data. Each row has a 'text' field with raw domain/replay text."""
    dataset = load_dataset("json", data_files=data_file or args.data, split="train")

    def _fits(example: Mapping[str, Any]) -> bool:
        return len(tokenizer.encode(example["text"], add_special_tokens=False)) <= cast(
            int, args.max_length
        )

    n_before = len(dataset)
    dataset = dataset.filter(_fits, num_proc=4)
    dropped = n_before - len(dataset)
    if dropped:
        print(
            f"length filter (<= {args.max_length} tok): kept {len(dataset)}/{n_before} "
            f"(dropped {dropped})"
        )
    else:
        print(f"All {len(dataset)} examples fit within {args.max_length} tokens")

    sources: dict[str, int] = {}
    for ex in dataset:
        s = ex.get("source", "unknown")
        sources[s] = sources.get(s, 0) + 1
    for s, c in sorted(sources.items()):
        print(f"  {s}: {c} examples")

    return dataset


def build_cpt_config(args: argparse.Namespace) -> SFTConfig:
    eval_kwargs: dict[str, str | int] = {}
    if args.eval_data:
        eval_kwargs = {
            "eval_strategy": "steps",
            "eval_steps": args.eval_steps,
            "per_device_eval_batch_size": args.batch_size,
        }
    return SFTConfig(
        **eval_kwargs,
        output_dir=args.output,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=20,
        weight_decay=0.1,
        max_length=args.max_length,
        packing=False,
        dataset_text_field="text",
        loss_type="nll",
        bf16=True,
        logging_steps=1,
        save_strategy="steps",
        save_steps=50,
        save_total_limit=5,
        gradient_checkpointing=False,  # already enabled on the model
        torch_compile=False,
        report_to=["tensorboard"],
        dataset_num_proc=4,
    )


def _log_run_config(args: argparse.Namespace) -> None:
    print(f"\n{'=' * 60}")
    print("CPT Training Configuration")
    print(f"{'=' * 60}")
    for k, v in sorted(vars(args).items()):
        print(f"  {k}: {v}")
    print(f"{'=' * 60}\n")


def _log_run_summary(
    trainer: SFTTrainer,
    watchdog: VRAMWatchdog,
    loss_wd: CPTLossWatchdog,
    elapsed: float,
    args: argparse.Namespace,
) -> None:
    state = trainer.state
    final_loss = None
    for entry in reversed(state.log_history):
        if "loss" in entry:
            final_loss = entry["loss"]
            break

    print(f"\n{'=' * 60}")
    print("CPT Training Complete")
    print(f"{'=' * 60}")
    print(f"  output:        {args.output}")
    print(f"  steps:         {state.global_step}")
    print(f"  elapsed:       {_fmt_duration(elapsed)}")
    if final_loss is not None:
        print(f"  final_loss:    {final_loss:.4f}")
        print(f"  final_ppl:     {math.exp(min(final_loss, 20)):.2f}")
    print(f"  vram:          {watchdog.summary()}")
    print(f"  loss_watchdog: {loss_wd.summary()}")
    print(f"{'=' * 60}\n")


def main() -> None:
    args = make_parser().parse_args()

    _log_run_config(args)
    t0 = time.monotonic()

    model, tokenizer = build_model(args)
    dataset = build_dataset(args, tokenizer)
    eval_dataset = None
    if args.eval_data:
        print(f"Loading held-out eval set from {args.eval_data}")
        eval_dataset = build_dataset(args, tokenizer, data_file=args.eval_data)
    cpt_config = build_cpt_config(args)

    optimizer = _build_optimizer(model, args)

    with open(TRAINING_LOG, "a") as training_log:

        def _log(msg: str) -> None:
            print(msg, flush=True)
            training_log.write(msg + "\n")
            training_log.flush()

        watchdog = VRAMWatchdog(
            device_gb=args.device_gb,
            cache_frac=args.watchdog_cache,
            spill_limit_gb=args.spill_limit_gb,
        )
        metrics_cb = _PrintMetricsCallback(log=training_log)
        loss_wd = CPTLossWatchdog(log_fn=_log)

        trainer = SFTTrainer(
            model=model,
            args=cpt_config,
            train_dataset=dataset,
            eval_dataset=eval_dataset,
            processing_class=tokenizer,
            optimizers=(optimizer, None),
            callbacks=[watchdog.as_trainer_callback(), metrics_cb, loss_wd],  # type: ignore[no-untyped-call]  # gemma4_moe_fused stays in the mypy baseline until #3 clears it
        )
        resume = args.resume_from_checkpoint
        if resume in ("auto", "latest", "true", "True"):
            resume = True
        if resume:
            print(
                "Resuming from checkpoint: "
                f"{resume if resume is not True else 'latest in ' + args.output}"
            )
        trainer.train(resume_from_checkpoint=resume)
        trainer.save_model(args.output)

        elapsed = time.monotonic() - t0
        _log_run_summary(trainer, watchdog, loss_wd, elapsed, args)
        print(f"Saved adapter to {args.output}")


if __name__ == "__main__":
    main()
