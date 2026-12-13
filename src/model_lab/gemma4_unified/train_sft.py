"""QLoRA SFT for dense gemma-4 models (gemma4_unified architecture, e.g. 12B) on a
single 32GB GPU.

Separate from src/model_lab/gemma4_moe_fused/train_sft.py which targets the 19B MoE
and requires fused-MoE patches, expert rank patterns, and gate_up_proj targets - none
of which apply to dense models.

    python -m model_lab.gemma4_unified.train_sft \
        --model google/gemma-4-12B-it-qat-q4_0-unquantized \
        --data trajectories/sft/training_data_sharegpt.json \
        --output .models/gemma-4-12B-sft
        [--max-steps 2]   # tiny smoke run

The model/dataset/config builders are factored into module-level functions
(build_model, build_dataset, build_sft_config) so src/model_lab/ops/vram_probe.py can
construct the IDENTICAL training setup and measure true peak VRAM on the worst-case
(longest) example. Any change to the training setup MUST go through these functions
so the probe never drifts from what actually runs.

HARD RULES (proven the expensive way): gradient checkpointing is mandatory; never set
PYTORCH_CUDA_ALLOC_CONF=expandable_segments (causes "CUDA device not ready").
"""

import os

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import argparse
from collections.abc import Mapping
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
    from transformers import (
        PreTrainedTokenizerBase,
        TrainerControl,
        TrainerState,
        TrainingArguments,
    )

_ROLE = {"system": "system", "human": "user", "gpt": "assistant"}
TRAINING_LOG = "/tmp/training.log"


class _PrintMetricsCallback(TrainerCallback):  # type: ignore[misc]  # transformers resolves as Any
    """Print structured metric lines for Promtail/Loki ingestion."""

    def __init__(self, log: IO[str] | None = None) -> None:
        self._f = log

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
        loss = logs.get("loss")
        if loss is None:
            return
        lr = logs.get("learning_rate", 0)
        epoch = logs.get("epoch", 0)
        grad_norm = logs.get("grad_norm", 0)
        vram_res = logs.get("vram/reserved_gb", 0)
        vram_alloc = logs.get("vram/allocated_gb", 0)
        self._emit(
            f"sft step {state.global_step}/{state.max_steps} "
            f"loss {loss:.4f} lr {lr:.2e} epoch {epoch:.2f} "
            f"grad_norm {grad_norm:.3f} "
            f"vram_reserved {vram_res:.2f} vram_allocated {vram_alloc:.2f}"
        )


def _to_prompt_completion(
    example: Mapping[str, Any],
) -> dict[str, list[dict[str, str]]]:
    """ShareGPT conversation [system, human, gpt] ->
    {prompt:[system,user], completion:[assistant]}."""
    msgs = [
        {"role": _ROLE[t["from"]], "content": t["value"]}
        for t in example["conversations"]
    ]
    return {"prompt": msgs[:-1], "completion": msgs[-1:]}


def tokenized_length(
    tokenizer: "PreTrainedTokenizerBase", example: Mapping[str, Any]
) -> int:
    """Tokenized length of a {prompt, completion} example, matching the SFT length
    filter exactly."""
    if isinstance(example["prompt"], str):
        # Pre-rendered raw-string format: TRL tokenizes prompt+completion directly.
        return len(tokenizer(example["prompt"] + example["completion"])["input_ids"])
    text = tokenizer.apply_chat_template(
        example["prompt"] + example["completion"], tokenize=False
    )
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def make_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-4-12B-it-qat-q4_0-unquantized")
    ap.add_argument("--data", default="trajectories/sft/training_data_sharegpt.json")
    ap.add_argument("--output", default=".models/gemma-4-12B-sft")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument(
        "--max-steps", type=int, default=-1, help="override epochs for a smoke run"
    )
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-length", type=int, default=7168)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=32)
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
        help="max tolerated sysmem spill in GB AFTER empty_cache",
    )
    ap.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help="Resume training from a checkpoint: pass a checkpoint dir path, "
        "or 'auto' to use the latest checkpoint in --output. Omit for a fresh run.",
    )
    return ap


def build_model(
    args: argparse.Namespace,
) -> "tuple[PeftModel, PreTrainedTokenizerBase]":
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
        lora_dropout=0.05,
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


def build_dataset(
    args: argparse.Namespace, tokenizer: "PreTrainedTokenizerBase"
) -> "Dataset":
    """Load the SFT data, map to prompt/completion, and drop over-length examples.

    Two on-disk formats are supported:
    - ShareGPT (`conversations` column): mapped through the chat template by TRL.
    - Pre-rendered raw strings (`prompt`/`completion` string columns): passed through
      verbatim. Used for examples that need thought-channel markup, which the chat
      template's strip_thinking would otherwise remove, and to keep the completion
      mask exactly aligned (the conversational path's generation prompt adds channel
      tokens that are absent from the prompt+completion render, shifting the mask).
    """
    dataset = load_dataset("json", data_files=args.data, split="train")
    if "conversations" in dataset.column_names:
        dataset = dataset.map(
            _to_prompt_completion, remove_columns=dataset.column_names
        )
    else:
        assert {"prompt", "completion"} <= set(dataset.column_names), (
            f"expected 'prompt'/'completion' columns, got {dataset.column_names}"
        )
        first = dataset[0]
        assert isinstance(first["prompt"], str) and isinstance(
            first["completion"], str
        ), "prompt/completion must be pre-rendered strings in the raw format"
        extra = [c for c in dataset.column_names if c not in ("prompt", "completion")]
        if extra:
            dataset = dataset.remove_columns(extra)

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
            callbacks=[watchdog.as_trainer_callback(), metrics_cb],  # type: ignore[no-untyped-call]  # gemma4_moe_fused stays in the mypy baseline until #3 clears it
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
