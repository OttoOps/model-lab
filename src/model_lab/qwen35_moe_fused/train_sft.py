"""QLoRA SFT for Qwen3.6-35B-A3B (arch qwen3_5_moe_text) over the fused 4-bit experts.

Port of src/model_lab/gemma4_moe_fused/train_sft.py; see its comments for the why of
every knob. Deltas:
  * patches: qwen35_moe_fused (experts swap + bnb quantizer) instead of gemma4.
  * LoRA targets add the Gated DeltaNet projections (in_proj_qkv/z/a/b, out_proj) - half
    the layers are linear_attention and would otherwise train nothing there.
  * defaults: the text-fused Qwen checkpoint, 1 epoch (the v13 line showed ep2
    overfits).

Loss uses TRL's loss_type="chunked_nll": the lm_head projection is computed only on the
completion tokens, chunk by chunk, so the [seq x 151k-vocab] logits tensor never
materializes.
"""

import os

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import argparse  # noqa: I001  # _kernels puts the kernel repo on sys.path, see #26
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

from model_lab.gemma4_moe_fused.train_sft import (
    _PrintMetricsCallback,
    _to_prompt_completion,
    tokenized_length,
)
from model_lab.gemma4_moe_fused.vram_watchdog import VRAMWatchdog
from model_lab.qwen35_moe_fused import patch_qwen35_fused_moe
from qwen3_moe_fused.lora import patch_lora_config

if TYPE_CHECKING:
    from datasets import Dataset
    from peft import PeftModel
    from transformers import PreTrainedTokenizerBase


TRAINING_LOG = "/tmp/training.log"


def make_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=".models/qwen36-35b-a3b-text-fused")
    ap.add_argument("--data", default="trajectories/sft/training_data_sharegpt.json")
    ap.add_argument("--output", default=".models/qwen36-35b-a3b-sft-kb-v1")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument(
        "--max-steps", type=int, default=-1, help="override epochs for a smoke run"
    )
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-length", type=int, default=7168)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--expert-rank", type=int, default=16)
    ap.add_argument(
        "--device-gb",
        type=float,
        default=31.84,
        help="dedicated VRAM in GB for watchdog thresholds (RTX 5090 = 31.84)",
    )
    ap.add_argument(
        "--watchdog-cache",
        type=float,
        default=0.90,
        help="watchdog empty_cache threshold as fraction of --device-gb",
    )
    ap.add_argument(
        "--spill-limit-gb",
        type=float,
        default=8.0,
        help="max tolerated sysmem spill in GB AFTER empty_cache; exceeding this "
        "triggers emergency stop (saves checkpoint)",
    )
    ap.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help="checkpoint dir path, or 'auto' for the latest in --output",
    )
    return ap


def build_model(
    args: argparse.Namespace,
) -> "tuple[PeftModel, PreTrainedTokenizerBase]":
    """Load the 4-bit fused model + attach the LoRA adapter exactly as training does."""
    patch_qwen35_fused_moe()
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

    # Tune grouped-GEMM configs NOW, while VRAM holds only weights. First-touch
    # autotune inside a training step benches ~400 configs/key at 10-100x slowdown
    # (up to ~56s/config observed at <3GB free) and reads as a hang; results
    # persist in triton's disk cache so this is a no-op after the first run.
    from qwen3_moe_fused.grouped_gemm.warmup import warmup_autotune

    warmup_autotune(
        hidden_size=model.config.hidden_size,
        moe_intermediate_size=model.config.moe_intermediate_size,
        num_experts=model.config.num_experts,
        m_tokens=args.max_length * model.config.num_experts_per_tok,
        fused_gate_up=True,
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
            "in_proj_qkv",
            "in_proj_z",
            "in_proj_a",
            "in_proj_b",
            "out_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
            "gate_up_proj",
        ],
        # Routed experts dominate params; give them a smaller rank (keep alpha/r = 2:1).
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
    return model, tokenizer


def build_dataset(
    args: argparse.Namespace, tokenizer: "PreTrainedTokenizerBase"
) -> "Dataset":
    """ShareGPT -> prompt/completion; DROP over-length examples (never truncate
    them)."""
    dataset = load_dataset("json", data_files=args.data, split="train")
    dataset = dataset.map(_to_prompt_completion, remove_columns=dataset.column_names)

    def _fits(example: Mapping[str, Any]) -> bool:
        return tokenized_length(tokenizer, example) <= cast(int, args.max_length)

    n_before = len(dataset)
    dataset = dataset.filter(_fits, num_proc=4)
    print(f"length filter (<= {args.max_length} tok): kept {len(dataset)}/{n_before}")
    return dataset


def build_sft_config(args: argparse.Namespace) -> SFTConfig:
    return SFTConfig(
        output_dir=args.output,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="linear",
        warmup_steps=20,
        weight_decay=0.01,
        max_length=args.max_length,
        packing=False,
        completion_only_loss=True,
        loss_type="chunked_nll",
        bf16=True,
        optim="paged_adamw_8bit",
        logging_steps=1,
        save_strategy="steps",
        save_steps=30,
        save_total_limit=3,
        # already enabled on the model above; don't double-toggle
        gradient_checkpointing=False,
        torch_compile=False,
        report_to=["tensorboard"],
        dataset_num_proc=4,
    )


def main() -> None:
    args = make_parser().parse_args()

    model, tokenizer = build_model(args)
    dataset = build_dataset(args, tokenizer)
    sft_config = build_sft_config(args)

    watchdog = VRAMWatchdog(
        device_gb=args.device_gb,
        cache_frac=args.watchdog_cache,
        spill_limit_gb=args.spill_limit_gb,
    )
    with open(TRAINING_LOG, "a") as training_log:
        metrics_cb = _PrintMetricsCallback(log=training_log)
        trainer = SFTTrainer(
            model=model,
            args=sft_config,
            train_dataset=dataset,
            processing_class=tokenizer,
            callbacks=[watchdog.as_trainer_callback(), metrics_cb],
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
        print(f"Saved adapter to {args.output}")


if __name__ == "__main__":
    main()
